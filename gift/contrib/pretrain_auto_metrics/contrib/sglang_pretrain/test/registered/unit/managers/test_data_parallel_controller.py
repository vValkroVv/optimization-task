"""DPBudget + DataParallelController dispatch tests.

`total_tokens` (the most complex algorithm) is exercised end-to-end in
test/registered/disaggregation/test_disaggregation_dp_attention.py; its
tie-break on `total_requests` transitively covers that state.

Fragility: scheduler tests bypass `DataParallelController.__init__` via
`__new__` and inject only the attrs the schedulers read (`workers`,
`status`, `round_robin_counter`, `dp_budget`). Update `_make_controller`
if a scheduler starts reading another attr. `maybe_external_dp_rank_routing`
is exercised as the real method, no mock.
"""

import unittest
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec.structs

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.data_parallel_controller import (
    DataParallelController,
    DPBudget,
    LoadBalanceMethod,
)
from sglang.srt.managers.io_struct import TokenizedEmbeddingReqInput
from sglang.srt.managers.load_snapshot import LoadSnapshot

register_cpu_ci(est_time=14, suite="base-a-test-cpu")


_BASE_LOAD = msgspec.structs.replace(
    LoadSnapshot(dp_rank=0),
    max_total_num_tokens=4096,
    max_running_requests=128,
)


def _load(**overrides) -> LoadSnapshot:
    return msgspec.structs.replace(_BASE_LOAD, **overrides)


def _fresh_budget(dp_size):
    budget = DPBudget(dp_size)
    budget.last_timestamp = [0.0] * dp_size
    budget.last_update = [time.monotonic()] * dp_size
    return budget


def _make_controller(dp_size: int) -> DataParallelController:
    """Bypass __init__; inject only the attrs dispatch methods read."""
    ctl = DataParallelController.__new__(DataParallelController)
    ctl.workers = [MagicMock(name=f"worker_{i}") for i in range(dp_size)]
    ctl.status = [True] * dp_size
    ctl.round_robin_counter = 0
    ctl.dp_budget = _fresh_budget(dp_size=dp_size)
    ctl._sticky_dp_ranks = {}
    ctl._last_refresh_time = 0.0
    ctl.load_snapshot_reader = MagicMock()
    ctl.load_snapshot_reader.read_all.return_value = []
    ctl.dispatching = ctl.total_tokens_scheduler
    return ctl


def _req(routed_dp_rank=None, bootstrap_room=None, input_ids=None):
    """Req stand-in; SimpleNamespace avoids pinning to the Req dataclass schema."""
    return SimpleNamespace(
        routed_dp_rank=routed_dp_rank,
        bootstrap_room=bootstrap_room,
        input_ids=input_ids or [],
    )


class TestDPBudgetUpdateBudget(CustomTestCase):
    def test_dispatch_preserves_minimum_tie_rotation_and_stale_fallback(self):
        for method in (
            LoadBalanceMethod.TOTAL_REQUESTS,
            LoadBalanceMethod.TOTAL_TOKENS,
        ):
            for active in (None, [True] * 4, [False] * 4, [True, False, True, True]):
                for stale in (None, 0, 1, 3):
                    for cursor in range(4):
                        with self.subTest(
                            method=method, active=active, stale=stale, cursor=cursor
                        ):
                            budget = _fresh_budget(4)
                            budget.total_tokens = [2, 0, 2, 2]
                            budget.total_requests = [1, 0, 2, 1]
                            budget.next_rank = cursor
                            if stale is not None:
                                budget.last_update[stale] = 0
                            enabled = active if active and any(active) else [True] * 4
                            order = [
                                rank
                                for rank in list(range(cursor, 4)) + list(range(cursor))
                                if enabled[rank]
                            ]
                            if stale in order:
                                expected = order[0]
                            else:
                                expected = min(
                                    order,
                                    key=lambda rank: (
                                        budget.total_tokens[rank]
                                        if method == LoadBalanceMethod.TOTAL_TOKENS
                                        else budget.total_requests[rank],
                                        budget.total_requests[rank],
                                    ),
                                )
                            self.assertEqual(
                                budget.dispatch(method, 7, active), expected
                            )
                            self.assertEqual(budget.next_rank, (expected + 1) % 4)
                            self.assertEqual(budget.sent_tokens[expected], 7)
                            self.assertEqual(budget.sent_requests[expected], 1)

    def test_maps_running_plus_waiting_to_total_requests(self):
        budget = _fresh_budget(dp_size=2)
        budget.update_budget(
            [
                _load(dp_rank=0, timestamp=1.0, num_running_reqs=3, num_waiting_reqs=2),
                _load(dp_rank=1, timestamp=1.0, num_running_reqs=5, num_waiting_reqs=1),
            ]
        )
        self.assertEqual(budget.total_requests, [5, 6])

    def test_maps_num_total_tokens_not_num_used_tokens(self):
        budget = _fresh_budget(dp_size=2)
        budget.update_budget(
            [
                _load(
                    dp_rank=0, timestamp=1.0, num_used_tokens=100, num_total_tokens=150
                ),
                _load(
                    dp_rank=1, timestamp=1.0, num_used_tokens=80, num_total_tokens=80
                ),
            ]
        )
        self.assertEqual(budget.total_tokens, [150, 80])

    def test_partial_update_only_affects_reported_rank(self):
        budget = _fresh_budget(dp_size=3)
        budget.update_budget(
            [
                _load(
                    dp_rank=0, timestamp=1.0, num_running_reqs=10, num_total_tokens=100
                ),
                _load(
                    dp_rank=1, timestamp=1.0, num_running_reqs=20, num_total_tokens=200
                ),
                _load(
                    dp_rank=2, timestamp=1.0, num_running_reqs=30, num_total_tokens=300
                ),
            ]
        )
        budget.update_budget(
            [
                _load(
                    dp_rank=1,
                    timestamp=2.0,
                    num_running_reqs=1,
                    num_waiting_reqs=1,
                    num_total_tokens=50,
                )
            ]
        )
        self.assertEqual(budget.total_requests, [10, 2, 30])
        self.assertEqual(budget.total_tokens, [100, 50, 300])


class TestDPBudgetDispatch(CustomTestCase):
    """DPBudget.dispatch picks a rank from current state and updates counters."""

    def test_total_requests_dispatch_picks_min_and_increments(self):
        budget = _fresh_budget(dp_size=3)
        budget.total_requests = [4, 2, 7]
        rank = budget.dispatch(LoadBalanceMethod.TOTAL_REQUESTS)
        self.assertEqual(rank, 1)
        self.assertEqual(
            budget.total_requests[1],
            3,
            "dispatch should increment chosen worker's request count",
        )

    def test_total_tokens_dispatch_applies_estimated_tokens(self):
        budget = _fresh_budget(dp_size=3)
        budget.total_tokens = [100, 50, 200]
        budget.total_requests = [0, 0, 0]
        rank = budget.dispatch(LoadBalanceMethod.TOTAL_TOKENS, estimated_tokens=30)
        self.assertEqual(rank, 1, "should pick worker with min total_tokens")
        self.assertEqual(
            budget.total_tokens[1],
            80,
            "dispatch should add estimated_tokens to chosen worker",
        )
        self.assertEqual(
            budget.total_requests[1],
            1,
            "dispatch should also increment request count",
        )

    def test_total_tokens_tie_breaks_on_total_requests(self):
        budget = _fresh_budget(dp_size=3)
        budget.total_tokens = [50, 50, 50]
        budget.total_requests = [4, 2, 7]
        rank = budget.dispatch(LoadBalanceMethod.TOTAL_TOKENS, estimated_tokens=10)
        self.assertEqual(
            rank, 1, "tie on total_tokens should fall back to min total_requests"
        )

    def test_dispatch_returns_none_for_methods_not_handled(self):
        """Round-robin and follow_bootstrap_room dispatch elsewhere; DPBudget
        only handles the load-aware variants."""
        budget = _fresh_budget(dp_size=3)
        self.assertIsNone(budget.dispatch(LoadBalanceMethod.ROUND_ROBIN))
        self.assertIsNone(budget.dispatch(LoadBalanceMethod.FOLLOW_BOOTSTRAP_ROOM))


class TestRoundRobinScheduler(CustomTestCase):
    def test_cycles_through_active_workers_in_order(self):
        ctl = _make_controller(dp_size=4)
        for _ in range(8):
            ctl.round_robin_scheduler(_req())
        # 8 reqs across 4 active workers — 2 each, in round-robin order
        for i, worker in enumerate(ctl.workers):
            self.assertEqual(worker.send_pyobj.call_count, 2, f"worker {i} call count")

    def test_first_dispatch_picks_worker_zero(self):
        ctl = _make_controller(dp_size=4)
        ctl.round_robin_scheduler(_req())
        ctl.workers[0].send_pyobj.assert_called_once()
        for i in (1, 2, 3):
            ctl.workers[i].send_pyobj.assert_not_called()

    def test_skips_inactive_workers(self):
        ctl = _make_controller(dp_size=4)
        ctl.status[1] = False
        ctl.status[3] = False
        for _ in range(6):
            ctl.round_robin_scheduler(_req())
        # Only workers 0 and 2 are active — should split 6 reqs evenly
        self.assertEqual(ctl.workers[0].send_pyobj.call_count, 3)
        ctl.workers[1].send_pyobj.assert_not_called()
        self.assertEqual(ctl.workers[2].send_pyobj.call_count, 3)
        ctl.workers[3].send_pyobj.assert_not_called()

    def test_routed_dp_rank_bypasses_counter(self):
        """External dp-rank routing must not advance the counter."""
        ctl = _make_controller(dp_size=4)
        ctl.round_robin_scheduler(_req(routed_dp_rank=2))
        ctl.workers[2].send_pyobj.assert_called_once()
        self.assertEqual(
            ctl.round_robin_counter,
            0,
            "external routing must not advance the round-robin counter",
        )
        # Subsequent round-robin req still lands on worker 0
        ctl.round_robin_scheduler(_req())
        ctl.workers[0].send_pyobj.assert_called_once()


class TestFollowBootstrapRoomScheduler(CustomTestCase):
    def test_dispatches_by_bootstrap_room_modulo(self):
        ctl = _make_controller(dp_size=4)
        for room, expected_rank in [
            (0, 0),
            (1, 1),
            (4, 0),
            (5, 1),
            (100, 0),
            (101, 1),
        ]:
            ctl.follow_bootstrap_room_scheduler(_req(bootstrap_room=room))
            ctl.workers[expected_rank].send_pyobj.assert_called()

    def test_requires_bootstrap_room(self):
        ctl = _make_controller(dp_size=4)
        with self.assertRaises(AssertionError):
            ctl.follow_bootstrap_room_scheduler(_req(bootstrap_room=None))

    def test_routed_dp_rank_bypasses_bootstrap_room(self):
        ctl = _make_controller(dp_size=4)
        ctl.follow_bootstrap_room_scheduler(_req(routed_dp_rank=3, bootstrap_room=1))
        ctl.workers[3].send_pyobj.assert_called_once()
        ctl.workers[1].send_pyobj.assert_not_called()


class TestTotalRequestsScheduler(CustomTestCase):
    def test_dispatches_to_min_request_worker(self):
        ctl = _make_controller(dp_size=4)
        ctl.dp_budget.total_requests = [5, 3, 1, 4]
        ctl.total_requests_scheduler(_req())
        ctl.workers[2].send_pyobj.assert_called_once()
        for i in (0, 1, 3):
            ctl.workers[i].send_pyobj.assert_not_called()
        self.assertEqual(
            ctl.dp_budget.total_requests[2],
            2,
            "DPBudget must record the dispatch by incrementing the counter",
        )

    def test_routed_dp_rank_keeps_destination_and_reserves_load(self):
        ctl = _make_controller(dp_size=4)
        ctl.dp_budget.total_requests = [5, 3, 1, 4]
        ctl.total_requests_scheduler(_req(routed_dp_rank=0))
        ctl.workers[0].send_pyobj.assert_called_once()
        # Explicit destinations must still be visible to subsequent automatic selections.
        self.assertEqual(
            ctl.dp_budget.total_requests,
            [6, 3, 1, 4],
            "external routing must reserve DPBudget load",
        )


class TestLoadAwareRoutingRegressions(CustomTestCase):
    def test_idle_controller_refreshes_load_without_generation_requests(self):
        import zmq

        ctl = _make_controller(2)
        ctl.poll_loads_on_idle = True
        ctl.soft_watchdog = MagicMock()
        ctl.recv_from_tokenizer = MagicMock()
        ctl.recv_from_tokenizer.recv_pyobj.side_effect = [
            zmq.Again(),
            zmq.Again(),
            RuntimeError("stop loop"),
        ]
        ctl.recv_from_tokenizer.poll.side_effect = [None, RuntimeError("stop loop")]
        ctl._request_dispatcher = MagicMock()
        ctl.load_snapshot_reader.read_all.side_effect = [
            [_load(timestamp=1.0, num_total_tokens=100000)],
            [_load(timestamp=2.0, num_total_tokens=0)],
        ]
        with patch(
            "sglang.srt.managers.data_parallel_controller.time.perf_counter",
            side_effect=[1.0, 1.03],
        ):
            with self.assertRaisesRegex(RuntimeError, "stop loop"):
                ctl.event_loop()
        self.assertEqual(ctl.dp_budget.total_tokens[0], 0)
        self.assertEqual(ctl.load_snapshot_reader.read_all.call_count, 2)
        ctl._request_dispatcher.assert_not_called()
        ctl.recv_from_tokenizer.poll.assert_called_with(timeout=20)

    def test_excludes_inactive_rank_for_both_load_policies(self):
        for method in ("total_requests_scheduler", "total_tokens_scheduler"):
            ctl = _make_controller(4)
            ctl.dp_budget.total_requests = [5, 3, 1, 4]
            ctl.dp_budget.total_tokens = [50, 30, 0, 40]
            ctl.status[2] = False
            getattr(ctl, method)(_req(input_ids=[1, 2]))
            ctl.workers[1].send_pyobj.assert_called_once()
            ctl.workers[2].send_pyobj.assert_not_called()

    def test_all_inactive_preserves_existing_all_rank_fallback(self):
        ctl = _make_controller(2)
        ctl.status = [False, False]
        for _ in range(4):
            ctl.total_tokens_scheduler(_req(input_ids=[1, 2]))
        self.assertEqual([w.send_pyobj.call_count for w in ctl.workers], [2, 2])

    def test_input_embeds_only_reserves_embedding_length(self):
        ctl = _make_controller(2)
        req = SimpleNamespace(
            routed_dp_rank=None, input_ids=None, input_embeds=[[1.0]] * 3
        )
        ctl.total_tokens_scheduler(req)
        self.assertEqual(ctl.dp_budget.total_tokens, [3, 0])
        self.assertEqual(req.dp_budget_tokens, 3)

    def test_snapshot_preserves_unacknowledged_reservations(self):
        b = DPBudget(2)
        with patch(
            "sglang.srt.managers.data_parallel_controller.time.monotonic",
            return_value=100.0,
        ):
            b.update_budget(
                [
                    _load(dp_rank=0, timestamp=99.0),
                    _load(dp_rank=1, timestamp=99.0, num_total_tokens=50),
                ]
            )
            self.assertEqual(b.dispatch(LoadBalanceMethod.TOTAL_TOKENS, 100), 0)
            b.update_budget([_load(dp_rank=0, timestamp=99.5)])
            self.assertEqual(b.total_tokens, [100, 50])
            self.assertEqual(b.dispatch(LoadBalanceMethod.TOTAL_TOKENS, 100), 1)
            b.update_budget(
                [
                    _load(
                        dp_rank=0,
                        timestamp=100.0,
                        num_total_tokens=100,
                        num_running_reqs=1,
                        dp_received_requests=1,
                        dp_received_tokens=100,
                    )
                ]
            )
            self.assertEqual(b.total_tokens, [100, 150])
            self.assertEqual(b.total_requests, [1, 1])

    def test_out_of_order_admission_and_completed_requests(self):
        b = DPBudget(1)
        b.reserve(0, 100)
        b.reserve(0, 20)
        b.update_budget(
            [
                _load(
                    timestamp=1.0,
                    num_total_tokens=20,
                    num_running_reqs=1,
                    dp_received_requests=1,
                    dp_received_tokens=20,
                )
            ]
        )
        self.assertEqual((b.total_requests, b.total_tokens), ([2], [120]))
        b.update_budget(
            [_load(timestamp=2.0, dp_received_requests=2, dp_received_tokens=120)]
        )
        self.assertEqual((b.total_requests, b.total_tokens), ([0], [0]))
        b.update_budget([_load(timestamp=1.5, num_total_tokens=999)])
        self.assertEqual(b.total_tokens, [0])

    def test_missing_and_stale_reports_round_robin_over_active_ranks(self):
        for timestamps in ([0, 0, 0], [1, 100, 100]):
            b = DPBudget(3)
            b.total_tokens = [0, 100, 500]
            b.last_update = list(timestamps)
            with patch(
                "sglang.srt.managers.data_parallel_controller.time.monotonic",
                return_value=100.0,
            ):
                ranks = [
                    b.dispatch(LoadBalanceMethod.TOTAL_TOKENS, 10, [True, False, True])
                    for _ in range(6)
                ]
            self.assertEqual(ranks, [0, 2, 0, 2, 0, 2])

    def test_fresh_ties_rotate_and_bursts_reserve(self):
        b = DPBudget(4)
        with patch(
            "sglang.srt.managers.data_parallel_controller.time.monotonic",
            return_value=100.0,
        ):
            b.update_budget([_load(dp_rank=i, timestamp=100.0) for i in range(4)])
            ranks = [b.dispatch(LoadBalanceMethod.TOTAL_TOKENS, 100) for _ in range(80)]
        self.assertEqual([ranks.count(i) for i in range(4)], [20] * 4)
        self.assertEqual(b.total_tokens, [2000] * 4)

    def test_remote_clock_ahead_does_not_force_round_robin(self):
        b = DPBudget(2)
        with patch(
            "sglang.srt.managers.data_parallel_controller.time.monotonic",
            return_value=100.0,
        ):
            b.update_budget(
                [
                    _load(dp_rank=0, timestamp=1e12, num_total_tokens=100),
                    _load(dp_rank=1, timestamp=1e12, num_total_tokens=0),
                ]
            )
            self.assertEqual(b.dispatch(LoadBalanceMethod.TOTAL_TOKENS, 10), 1)

    def test_delayed_retired_generation_cannot_reset_new_reservations(self):
        b = DPBudget(1)
        b.update_budget([_load(timestamp=1.0, dp_receiver_id="old")])
        b.update_budget([_load(timestamp=2.0, dp_receiver_id="new")])
        b.reserve(0, 100)
        b.update_budget([_load(timestamp=3.0, dp_receiver_id="old")])
        self.assertEqual(b.receiver_id, ["new"])
        self.assertEqual(b.total_tokens, [100])
        b.update_budget([_load(timestamp=4.0, dp_receiver_id="new")])
        self.assertEqual(b.total_tokens, [100])
        b.update_budget(
            [
                _load(
                    timestamp=5.0,
                    dp_receiver_id="new",
                    dp_received_requests=1,
                    dp_received_tokens=100,
                )
            ]
        )
        self.assertEqual(b.total_tokens, [0])

    def test_pending_grammar_and_chunked_tokens_affect_selection(self):
        b = DPBudget(2)
        b.update_budget(
            [
                _load(
                    dp_rank=0,
                    timestamp=1.0,
                    dp_pending_tokens=1000,
                    dp_pending_requests=2,
                ),
                _load(dp_rank=1, timestamp=1.0, num_total_tokens=20),
            ]
        )
        self.assertEqual(b.dispatch(LoadBalanceMethod.TOTAL_TOKENS, 10), 1)
        self.assertEqual(b.total_requests, [2, 1])

    def test_report_sequence_survives_clock_rollback(self):
        b = DPBudget(1)
        b.update_budget([_load(timestamp=100.0, dp_report_seq=1, num_total_tokens=100)])
        b.update_budget([_load(timestamp=90.0, dp_report_seq=2, num_total_tokens=20)])
        self.assertEqual(b.total_tokens, [20])
        b.update_budget([_load(timestamp=101.0, dp_report_seq=1, num_total_tokens=200)])
        self.assertEqual(b.total_tokens, [20])

    def test_scheduler_restart_discards_old_reservations(self):
        b = DPBudget(1)
        b.update_budget([_load(timestamp=1.0, dp_receiver_id="old")])
        b.reserve(0, 100)
        b.update_budget([_load(timestamp=2.0, dp_receiver_id="new")])
        self.assertEqual((b.total_requests, b.total_tokens), ([0], [0]))
        b.reserve(0, 20)
        b.update_budget(
            [
                _load(
                    timestamp=3.0,
                    dp_receiver_id="new",
                    dp_received_requests=1,
                    dp_received_tokens=20,
                )
            ]
        )
        self.assertEqual((b.total_requests, b.total_tokens), ([0], [0]))


class TestSchedulerLoadAcknowledgements(CustomTestCase):
    def _scheduler(self):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.load_snapshot import CORE_METRIC_FIELDS

        scheduler = Scheduler.__new__(Scheduler)
        scheduler.load_snapshot_writer = MagicMock(
            publish_counter=0, publish_interval=15
        )
        scheduler.dp_receiver_id = "test-receiver"
        scheduler.dp_received_requests = 0
        scheduler.dp_received_tokens = 0
        scheduler._last_load_publish_time = 0.0
        scheduler._load_report_seq = 0
        scheduler._load_publish_retry_at = 0.0
        scheduler._last_load_was_idle = False
        scheduler.chunked_req = None
        scheduler.ps = SimpleNamespace(pp_size=1)
        scheduler.enable_hisparse = True
        scheduler.invariant_checker = MagicMock()
        scheduler.metrics_reporter = MagicMock()
        scheduler.kv_events_publisher = MagicMock()
        scheduler.new_token_ratio_tracker = MagicMock()
        scheduler.grammar_manager = SimpleNamespace(grammar_queue=[])
        scheduler.load_inquirer = MagicMock()
        scheduler.load_inquirer.get_loads.return_value = SimpleNamespace(
            **{name: getattr(_BASE_LOAD, name) for name in CORE_METRIC_FIELDS}
        )
        return scheduler

    def test_slow_decode_publishes_before_snapshot_ttl(self):
        scheduler = self._scheduler()
        scheduler._last_load_publish_time = 100.0
        with patch("sglang.srt.managers.scheduler.time.monotonic", return_value=104.99):
            scheduler.publish_load_snapshot()
        scheduler.load_snapshot_writer.write.assert_not_called()
        with patch("sglang.srt.managers.scheduler.time.monotonic", return_value=105.0):
            self.assertTrue(scheduler.publish_load_snapshot())
        scheduler.load_snapshot_writer.write.assert_called_once()

    def test_acknowledges_zero_token_and_original_estimate(self):
        scheduler = self._scheduler()
        for tokens in (0, 100):
            req = TokenizedEmbeddingReqInput(
                input_text="",
                input_ids=[1],
                image_inputs={},
                token_type_ids=[],
                sampling_params=None,
                dp_budget_tokens=tokens,
                dp_budget_receiver_id="test-receiver",
            )
            scheduler.acknowledge_dp_request(req)
        scheduler.acknowledge_dp_request(SimpleNamespace())
        scheduler.publish_load_snapshot(force=True)
        snapshot = scheduler.load_snapshot_writer.write.call_args.args[0]
        self.assertEqual(
            (snapshot.dp_received_requests, snapshot.dp_received_tokens), (2, 100)
        )
        self.assertEqual(snapshot.dp_receiver_id, "test-receiver")

    def test_grammar_queue_remains_in_report_after_admission(self):
        scheduler = self._scheduler()
        scheduler.grammar_manager.grammar_queue = [
            SimpleNamespace(seqlen=30),
            SimpleNamespace(seqlen=70),
        ]
        scheduler.publish_load_snapshot(force=True)
        snapshot = scheduler.load_snapshot_writer.write.call_args.args[0]
        self.assertEqual(
            (snapshot.dp_pending_requests, snapshot.dp_pending_tokens), (2, 100)
        )

    def test_old_generation_ack_does_not_cancel_new_reservations(self):
        scheduler = self._scheduler()
        req = TokenizedEmbeddingReqInput(
            input_text="",
            input_ids=[1],
            image_inputs={},
            token_type_ids=[],
            sampling_params=None,
            dp_budget_tokens=100,
            dp_budget_receiver_id="old-receiver",
        )
        scheduler.acknowledge_dp_request(req)
        self.assertEqual(
            (scheduler.dp_received_requests, scheduler.dp_received_tokens), (0, 0)
        )
        req.dp_budget_receiver_id = "test-receiver"
        scheduler.acknowledge_dp_request(req)
        self.assertEqual(
            (scheduler.dp_received_requests, scheduler.dp_received_tokens), (1, 100)
        )

    def test_other_pp_microbatches_remain_in_request_count(self):
        scheduler = self._scheduler()
        scheduler.ps.pp_size = 2
        scheduler.running_batch = SimpleNamespace(reqs=[object()])
        scheduler.running_mbs = [
            scheduler.running_batch,
            SimpleNamespace(reqs=[object(), object()]),
        ]
        scheduler.publish_load_snapshot(force=True)
        snapshot = scheduler.load_snapshot_writer.write.call_args.args[0]
        self.assertEqual(snapshot.dp_pending_requests, 2)

    def test_chunked_tail_stays_in_internal_load(self):
        scheduler = self._scheduler()
        scheduler.chunked_req = SimpleNamespace(seqlen=64000, fill_len=4000)
        scheduler.publish_load_snapshot(force=True)
        snapshot = scheduler.load_snapshot_writer.write.call_args.args[0]
        self.assertEqual(snapshot.dp_pending_tokens, 60000)
        self.assertEqual(snapshot.num_total_tokens, 0)

    def test_first_fully_idle_snapshot_bypasses_throttle(self):
        scheduler = self._scheduler()
        scheduler._last_load_publish_time = 100.0
        scheduler.is_fully_idle = lambda: True
        scheduler.enable_hisparse = True
        scheduler.invariant_checker = MagicMock()
        scheduler.metrics_reporter = MagicMock()
        scheduler.kv_events_publisher = MagicMock()
        scheduler.new_token_ratio_tracker = MagicMock()
        scheduler.maybe_sleep_on_idle = MagicMock()
        with patch(
            "sglang.srt.managers.scheduler.time.monotonic", return_value=100.001
        ):
            scheduler.on_idle()
            scheduler.on_idle()
        self.assertEqual(scheduler.load_snapshot_writer.write.call_count, 1)

    def test_failed_first_idle_write_retries_before_long_sleep(self):
        scheduler = self._scheduler()
        scheduler.is_fully_idle = lambda: True
        scheduler.load_snapshot_writer.write.return_value = False
        scheduler.maybe_sleep_on_idle = MagicMock()
        with patch(
            "sglang.srt.managers.scheduler.time.monotonic",
            side_effect=[100.0, 100.001, 100.021],
        ):
            scheduler.on_idle()
            scheduler.on_idle()
            scheduler.on_idle()
        scheduler.maybe_sleep_on_idle.assert_called_with(timeout_ms=20)
        self.assertEqual(scheduler.load_snapshot_writer.write.call_count, 2)
        self.assertEqual(scheduler.kv_events_publisher.publish_kv_events.call_count, 3)
        self.assertFalse(scheduler._last_load_was_idle)
        self.assertEqual(scheduler._last_load_publish_time, 0.0)

    def test_no_batch_pending_queue_publishes_at_most_every_20ms(self):
        scheduler = self._scheduler()
        scheduler.is_fully_idle = lambda: False
        with patch(
            "sglang.srt.managers.scheduler.time.monotonic",
            side_effect=[100.0, 100.001, 100.025],
        ):
            scheduler.on_idle()
            scheduler.on_idle()
            scheduler.on_idle()
        self.assertEqual(scheduler.load_snapshot_writer.write.call_count, 2)


# ==== prefix_affinity tests (feat/dp-prefix-affinity) ====
#
# Same fixture philosophy as above: bypass __init__ via __new__ and inject only
# what prefix_affinity_scheduler reads. Beyond the base attrs it also reads the
# four _affinity_* config attrs and req.routing_key, so _make_affinity_controller
# and _areq add those. Update them if the scheduler starts reading more.


def _make_affinity_controller(
    dp_size: int,
    fallback: str = "total_tokens",
    max_load_skew: float = 1.5,
    hash_tokens: int = 4096,
    disable_token_fallback: bool = False,
) -> DataParallelController:
    ctl = _make_controller(dp_size)
    ctl._affinity_fallback = LoadBalanceMethod.from_str(fallback)
    ctl._affinity_max_load_skew = max_load_skew
    ctl._affinity_hash_tokens = hash_tokens
    ctl._affinity_disable_token_fallback = disable_token_fallback
    return ctl


def _areq(routing_key=None, input_ids=None, routed_dp_rank=None):
    """Req stand-in that also carries routing_key (read by prefix_affinity)."""
    return SimpleNamespace(
        routed_dp_rank=routed_dp_rank,
        bootstrap_room=None,
        input_ids=input_ids or [],
        routing_key=routing_key,
    )


def _dispatched_rank(ctl) -> int:
    """Index of the single worker whose send_pyobj was called once."""
    called = [i for i, w in enumerate(ctl.workers) if w.send_pyobj.call_count == 1]
    assert len(called) == 1, f"expected exactly one dispatch, got {called}"
    return called[0]


class TestStickyLeastLoaded(CustomTestCase):
    def test_new_key_chooses_least_loaded_active_rank(self):
        ctl = _make_controller(3)
        ctl.status = [True, False, True]
        ctl.dp_budget.total_requests = [5, 0, 2]
        req = _areq(routing_key="session", input_ids=[1, 2])

        ctl.sticky_least_loaded_scheduler(req)

        ctl.workers[2].send_pyobj.assert_called_once_with(req)
        self.assertEqual(ctl.dp_budget.total_requests, [5, 0, 3])
        self.assertEqual(ctl.dp_budget.total_tokens, [0, 0, 2])

    def test_followup_stays_when_another_rank_becomes_less_loaded(self):
        ctl = _make_controller(2)
        ctl.dp_budget.total_requests = [0, 2]
        ctl.sticky_least_loaded_scheduler(_areq(routing_key="session"))
        ctl.dp_budget.total_requests = [100, 0]
        followup = _areq(routing_key="session", input_ids=[1, 2, 3])

        ctl.sticky_least_loaded_scheduler(followup)

        self.assertEqual(ctl.workers[0].send_pyobj.call_count, 2)
        ctl.workers[0].send_pyobj.assert_called_with(followup)
        ctl.workers[1].send_pyobj.assert_not_called()

    def test_failover_does_not_return_to_recovered_rank(self):
        ctl = _make_controller(3)
        ctl.dp_budget.total_requests = [5, 0, 1]
        ctl.sticky_least_loaded_scheduler(_areq(routing_key="session"))
        ctl.status[1] = False
        ctl.sticky_least_loaded_scheduler(_areq(routing_key="session"))
        ctl.status[1] = True
        ctl.dp_budget.total_requests = [0, 0, 100]
        followup = _areq(routing_key="session")

        ctl.sticky_least_loaded_scheduler(followup)

        ctl.workers[0].send_pyobj.assert_not_called()
        self.assertEqual(ctl.workers[1].send_pyobj.call_count, 1)
        self.assertEqual(ctl.workers[2].send_pyobj.call_count, 2)
        ctl.workers[2].send_pyobj.assert_called_with(followup)

    def test_new_sessions_spread_before_next_load_snapshot(self):
        ctl = _make_controller(2)
        for key in ("a", "b", "c", "d"):
            ctl.sticky_least_loaded_scheduler(_areq(routing_key=key))
        self.assertEqual(ctl.dp_budget.total_requests, [2, 2])
        for worker in ctl.workers:
            self.assertEqual(worker.send_pyobj.call_count, 2)

    def test_equal_request_counts_use_token_load(self):
        ctl = _make_controller(2)
        ctl.dp_budget.total_tokens = [100, 10]
        ctl.sticky_least_loaded_scheduler(_areq(routing_key="session"))
        self.assertEqual(_dispatched_rank(ctl), 1)

    def test_keyless_requests_do_not_pin_identical_prefixes(self):
        ctl = _make_controller(2)
        for _ in range(2):
            ctl.sticky_least_loaded_scheduler(_areq(input_ids=[1, 2, 3]))
        for worker in ctl.workers:
            self.assertEqual(worker.send_pyobj.call_count, 1)
        self.assertEqual(ctl._sticky_dp_ranks, {})

    def test_embeddings_without_routing_key_use_least_load(self):
        ctl = _make_controller(2)
        ctl.dp_budget.total_requests = [3, 0]
        req = TokenizedEmbeddingReqInput(
            input_text="text",
            input_ids=[1, 2],
            image_inputs={},
            token_type_ids=[],
            sampling_params=None,
        )
        ctl.sticky_least_loaded_scheduler(req)
        ctl.workers[1].send_pyobj.assert_called_once_with(req)
        self.assertEqual(ctl._sticky_dp_ranks, {})

    def test_external_rank_overrides_saved_assignment_for_one_request(self):
        ctl = _make_controller(2)
        ctl.sticky_least_loaded_scheduler(_areq(routing_key="session"))
        ctl.sticky_least_loaded_scheduler(
            _areq(routing_key="session", routed_dp_rank=1)
        )
        ctl.sticky_least_loaded_scheduler(_areq(routing_key="session"))
        self.assertEqual(ctl.workers[0].send_pyobj.call_count, 2)
        self.assertEqual(ctl.workers[1].send_pyobj.call_count, 1)

    def test_assignments_are_local_to_controller_lifetime(self):
        previous = _make_controller(2)
        previous.sticky_least_loaded_scheduler(_areq(routing_key="session"))
        restarted = _make_controller(2)
        restarted.dp_budget.total_requests = [10, 0]
        restarted.sticky_least_loaded_scheduler(_areq(routing_key="session"))
        self.assertEqual(_dispatched_rank(previous), 0)
        self.assertEqual(_dispatched_rank(restarted), 1)


class TestPrefixAffinityRoutingKey(CustomTestCase):
    def test_same_routing_key_pins_to_same_rank(self):
        """Cache-affinity: identical routing_key must always co-locate."""
        ctl = _make_affinity_controller(dp_size=8)
        ranks = set()
        for _ in range(20):
            c = _make_affinity_controller(dp_size=8)
            c.prefix_affinity_scheduler(_areq(routing_key="session-A"))
            ranks.add(_dispatched_rank(c))
        self.assertEqual(len(ranks), 1, "same routing_key must be deterministic")

    def test_distinct_routing_keys_spread_across_ranks(self):
        """The headline fix: many sessions sharing a giant prefix but with
        distinct routing_keys must spread across ranks, NOT collapse to one
        (the failure mode of first-N-token hashing in #26612)."""
        ctl = _make_affinity_controller(dp_size=8)
        shared_prefix = list(range(8192))  # identical huge system prompt
        used = set()
        for i in range(256):
            ctl.prefix_affinity_scheduler(
                _areq(routing_key=f"session-{i}", input_ids=shared_prefix)
            )
            # find which worker got THIS req (cumulative counts)
        used = {i for i, w in enumerate(ctl.workers) if w.send_pyobj.call_count > 0}
        self.assertEqual(
            used, set(range(8)), "distinct routing_keys must cover all live ranks"
        )

    def test_identical_key_under_load_spills_instead_of_hotspotting(self):
        """The overload guard's reason for existing: even when every request
        maps to the SAME key (here via the token-prefix fallback, no
        routing_key), accumulating load on the preferred rank makes the guard
        spill subsequent requests to other ranks instead of hotspotting one --
        the concurrency failure mode of plain hash routing (#26612)."""
        ctl = _make_affinity_controller(dp_size=8)
        shared_prefix = list(range(8192))
        for _ in range(64):
            ctl.prefix_affinity_scheduler(_areq(input_ids=shared_prefix))
        used = {i for i, w in enumerate(ctl.workers) if w.send_pyobj.call_count > 0}
        self.assertGreater(
            len(used), 1, "overload guard must spill a hot shared key across ranks"
        )
        # ...but the first request (no load yet) lands on the HRW-preferred rank,
        # so affinity still holds at low load.
        fresh = _make_affinity_controller(dp_size=8)
        fresh.prefix_affinity_scheduler(_areq(input_ids=shared_prefix))
        preferred = ctl._rendezvous_ranked(
            ctl._token_prefix_key(_areq(input_ids=shared_prefix), 4096), list(range(8))
        )[0]
        self.assertEqual(_dispatched_rank(fresh), preferred)


class TestPrefixAffinityHRWStability(CustomTestCase):
    def test_dropping_a_rank_only_moves_its_keys(self):
        """Rendezvous hashing invariant: taking one rank offline must not
        remap keys that were not on it (unlike hash % dp_size)."""
        keys = [f"session-{i}" for i in range(500)]

        full = _make_affinity_controller(dp_size=8)
        before = {}
        for k in keys:
            c = _make_affinity_controller(dp_size=8)
            c.prefix_affinity_scheduler(_areq(routing_key=k))
            before[k] = _dispatched_rank(c)

        dropped = 3
        after = {}
        for k in keys:
            c = _make_affinity_controller(dp_size=8)
            c.status[dropped] = False
            c.prefix_affinity_scheduler(_areq(routing_key=k))
            after[k] = _dispatched_rank(c)

        for k in keys:
            if before[k] != dropped:
                self.assertEqual(
                    after[k], before[k], f"key {k} moved but its rank was up"
                )
            else:
                self.assertNotEqual(after[k], dropped, "dropped rank still used")


class TestPrefixAffinityOverloadGuard(CustomTestCase):
    def test_overloaded_preferred_rank_spills_to_next_candidate(self):
        """When the HRW-preferred rank is over the load-skew threshold, the
        request must go to the next-best rank, not hotspot the preferred one."""
        ctl = _make_affinity_controller(dp_size=4, max_load_skew=1.5)
        key = "session-hot"
        order = ctl._rendezvous_ranked(key, [0, 1, 2, 3])
        preferred = order[0]
        # Make only the preferred rank overloaded (>1.5x average).
        loads = [0, 0, 0, 0]
        loads[preferred] = 100
        ctl.dp_budget.total_requests = list(loads)

        ctl.prefix_affinity_scheduler(_areq(routing_key=key, input_ids=[1, 2, 3]))

        ctl.workers[preferred].send_pyobj.assert_not_called()
        chosen = _dispatched_rank(ctl)
        self.assertEqual(chosen, order[1], "should spill to the next HRW candidate")
        self.assertEqual(
            ctl.dp_budget.total_requests[chosen], 1, "budget must record the dispatch"
        )

    def test_single_live_rank_is_never_overloaded(self):
        """Overload guard must not deadlock when only one rank is live."""
        ctl = _make_affinity_controller(dp_size=4)
        for r in (1, 2, 3):
            ctl.status[r] = False
        ctl.dp_budget.total_tokens = [10_000, 0, 0, 0]
        ctl.prefix_affinity_scheduler(_areq(routing_key="k", input_ids=[1]))
        ctl.workers[0].send_pyobj.assert_called_once()

    def test_huge_token_footprint_zero_requests_keeps_affinity(self):
        """Regression: a rank decoding one long-context session (huge resident
        KV tokens, zero active requests) must NOT be treated as overloaded.
        Using total_tokens for the load signal would reroute the session's
        next turn and evict the very prefix affinity preserves."""
        ctl = _make_affinity_controller(dp_size=8)
        key = "long-context-session"
        order = ctl._rendezvous_ranked(key, list(range(8)))
        preferred = order[0]
        # Huge resident KV footprint on the preferred rank, but zero requests.
        ctl.dp_budget.total_tokens[preferred] = 800_000
        ctl.dp_budget.total_requests = [0] * 8

        ctl.prefix_affinity_scheduler(_areq(routing_key=key, input_ids=[1, 2, 3]))
        ctl.workers[preferred].send_pyobj.assert_called_once()


class TestPrefixAffinityFallback(CustomTestCase):
    def test_token_prefix_fallback_is_deterministic(self):
        """No routing_key but token fallback enabled: identical leading tokens
        must co-locate."""
        prefix = list(range(4096))
        ranks = set()
        for _ in range(10):
            c = _make_affinity_controller(dp_size=8)
            c.prefix_affinity_scheduler(_areq(input_ids=prefix))
            ranks.add(_dispatched_rank(c))
        self.assertEqual(len(ranks), 1)

    def test_req_without_routing_key_attribute_does_not_raise(self):
        """Regression: TokenizedEmbeddingReqInput does not declare routing_key
        (unlike TokenizedGenerateReqInput) yet it reaches this scheduler via
        dispatching_with_trace. A bare req.routing_key would raise
        AttributeError in the dispatcher; the getattr guard must route it
        through the token/load fallback instead. Mirrors the embedding path."""
        ctl = _make_affinity_controller(dp_size=8)
        # Deliberately omit routing_key, like TokenizedEmbeddingReqInput.
        req = SimpleNamespace(
            routed_dp_rank=None,
            bootstrap_room=None,
            input_ids=list(range(4096)),
        )
        ctl.prefix_affinity_scheduler(req)  # must not raise
        self.assertEqual(
            sum(w.send_pyobj.call_count for w in ctl.workers),
            1,
            "keyless req without a routing_key attribute must dispatch exactly once",
        )

    def test_keyless_with_token_fallback_disabled_uses_load_balancer(self):
        """No key + token fallback disabled -> defer to the load-aware fallback
        (total_tokens picks the least-loaded rank) rather than pinning."""
        ctl = _make_affinity_controller(
            dp_size=4, fallback="total_tokens", disable_token_fallback=True
        )
        ctl.dp_budget.total_tokens = [5, 1, 3, 4]
        ctl.dp_budget.total_requests = [0, 0, 0, 0]
        ctl.prefix_affinity_scheduler(_areq(input_ids=[]))
        ctl.workers[1].send_pyobj.assert_called_once()

    def test_external_routed_dp_rank_bypasses_affinity(self):
        ctl = _make_affinity_controller(dp_size=4)
        ctl.prefix_affinity_scheduler(
            _areq(routed_dp_rank=2, routing_key="ignored", input_ids=[1, 2])
        )
        ctl.workers[2].send_pyobj.assert_called_once()
        self.assertEqual(
            ctl.dp_budget.total_requests,
            [0, 0, 0, 0],
            "external routing must not touch affinity budget",
        )


if __name__ == "__main__":
    unittest.main()
