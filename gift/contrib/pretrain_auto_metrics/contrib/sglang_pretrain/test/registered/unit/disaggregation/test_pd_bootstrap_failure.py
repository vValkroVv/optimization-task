import asyncio
import json as jsonlib
import threading
import time
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from test_decode_prealloc_bypass import make_decode_req, make_queue
from test_pd_keepalive import ROOM, make_kv_mgr

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
)
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    SchedulerDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVSender
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import FINISH_ABORT
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBootstrapFailure(unittest.TestCase):
    def setUp(self):
        self.server = CommonKVBootstrapServer.__new__(CommonKVBootstrapServer)
        self.server.lock = asyncio.Lock()
        self.server.room_to_dp_rank = {}
        self.server.entry_cleanup_interval = 120

    def post(self, url, json, timeout):
        handler = (
            self.server._handle_register_dp_rank
            if url.endswith("/register_dp_rank")
            else self.server._handle_query_dp_ranks
        )
        response = asyncio.run(
            handler(SimpleNamespace(json=AsyncMock(return_value=json)))
        )
        return SimpleNamespace(
            status_code=response.status,
            text=response.text,
            json=lambda: jsonlib.loads(response.text),
        )

    def sender(self):
        sender = CommonKVSender.__new__(CommonKVSender)
        sender.kv_mgr = make_kv_mgr(attn_dp_rank=7)
        sender.kv_mgr._bootstrap_failures = {}
        sender.kv_mgr._bootstrap_failure_condition = threading.Condition()
        sender.kv_mgr.notify_bootstrap_failure = MethodType(
            CommonKVManager.notify_bootstrap_failure, sender.kv_mgr
        )
        sender.kv_mgr._retry_bootstrap_failures = MethodType(
            CommonKVManager._retry_bootstrap_failures, sender.kv_mgr
        )
        sender.bootstrap_server_url = "prefill:8998"
        sender.bootstrap_room = ROOM
        sender.init_time = time.time() - 301
        return sender

    def waiter(self):
        dr = make_decode_req("waiting-for-memory", 1024)
        dr.req.bootstrap_room = ROOM
        dr.req.bootstrap_host = "prefill"
        dr.req.bootstrap_port = 8998
        receiver = dr.kv_receiver
        receiver.conclude_state = None
        receiver.abort.side_effect = lambda: setattr(
            receiver, "conclude_state", KVPoll.Failed
        )
        receiver.poll.side_effect = lambda: (
            receiver.conclude_state
            if receiver.conclude_state is not None
            else KVPoll.WaitingForInput
        )
        receiver.failure_exception.side_effect = RuntimeError(
            "Prefill bootstrap timed out"
        )
        queue = make_queue([dr], budget=0)
        queue.tp_rank = 0
        queue.gloo_group = None
        queue._last_prefill_failure_check = 0.0
        queue._ensure_retry_interval = 1.0
        queue.kv_manager.max_wait = 21600
        queue._prefill_failure_future = None
        queue._prefill_rank_future = None
        queue._prefill_dp_ranks = {}
        queue._last_handshake_waiter_check = 0.0
        queue.scheduler.ps.attn_tp_size = 2
        queue._prefill_failure_executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(queue._prefill_failure_executor.shutdown)
        queue._prefill_rank_executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(queue._prefill_rank_executor.shutdown)
        queue._refresh_handshake_waiters = MethodType(
            DecodePreallocQueue._refresh_handshake_waiters, queue
        )
        queue._update_handshake_waiters = MethodType(
            DecodePreallocQueue._update_handshake_waiters, queue
        )
        return dr, receiver, queue

    def test_timeout_reaches_initialized_decode_waiter_despite_retraction(self):
        dr, receiver, queue = self.waiter()
        queue.retracted_queue = [object()]
        queue.pending_reqs = [dr]
        sender = self.sender()
        with (
            patch(
                "sglang.srt.disaggregation.common.conn.requests.post",
                side_effect=self.post,
            ),
            patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                side_effect=lambda receivers, group: [r.poll() for r in receivers],
            ),
        ):
            self.assertEqual(sender._check_bootstrap_timeout(), KVPoll.Failed)
            sender.kv_mgr._retry_bootstrap_failures()
            queue.pop_preallocated()
            queue._prefill_failure_future.result(timeout=2)
            preallocated, failed = queue.pop_preallocated()

        self.assertEqual(preallocated, [])
        self.assertEqual(failed, [dr])
        self.assertIsInstance(dr.req.finished_reason, FINISH_ABORT)
        self.assertEqual(dr.req.finished_reason.status_code, 500)
        queue.scheduler.output_streamer.stream_output.assert_called_once_with(
            [dr.req], False
        )
        receiver.clear.assert_called_once()
        receiver.send_metadata.assert_not_called()
        queue._pre_alloc.assert_not_called()
        self.assertEqual(queue.queue, [])
        self.assertEqual(queue.pending_reqs, [])

    def test_healthy_waiter_below_max_wait_and_checks_are_throttled(self):
        dr, receiver, queue = self.waiter()
        queue.retracted_queue = [object()]
        with (
            patch(
                "sglang.srt.disaggregation.common.conn.requests.post",
                side_effect=self.post,
            ) as post,
            patch(
                "sglang.srt.disaggregation.decode.time.monotonic", return_value=100000
            ),
            patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                return_value=[KVPoll.WaitingForInput],
            ),
        ):
            queue.pop_preallocated()
            queue._prefill_failure_future.result(timeout=2)
            queue.pop_preallocated()
        self.assertEqual(post.call_count, 1)
        self.assertIsNone(dr.req.finished_reason)
        self.assertEqual(queue.queue, [dr])
        queue._pre_alloc.assert_not_called()
        receiver.abort.assert_not_called()

    def test_failed_rank_is_not_used_to_initialize_pending_receiver(self):
        dr, receiver, queue = self.waiter()
        queue.pending_reqs = [dr]
        queue._ensure_prefill_info = Mock(return_value=({"prefill:8998": [dr]}, []))
        queue._resolve_prefill_dp_rank = Mock(return_value=None)
        queue._prefill_dp_ranks = {receiver: -1}
        DecodePreallocQueue._resolve_pending_reqs(queue)
        self.assertEqual(receiver.conclude_state, KVPoll.Failed)
        receiver.abort.assert_not_called()
        receiver.init.assert_not_called()
        self.assertEqual(queue.pending_reqs, [])

    def test_pending_rank_query_never_waits_on_scheduler_thread(self):
        dr, receiver, queue = self.waiter()
        queue.pending_reqs = [dr]
        dr.waiting_for_input = False
        queue._resolve_pending_reqs = MethodType(
            DecodePreallocQueue._resolve_pending_reqs, queue
        )
        queue._ensure_prefill_info = Mock(
            side_effect=lambda _: ({"prefill:8998": [dr]}, [])
        )
        queue._resolve_prefill_dp_rank = Mock(return_value=None)
        queue._last_prefill_failure_check = time.monotonic()
        receiver.poll.side_effect = lambda: (
            KVPoll.WaitingForInput if receiver.init.called else KVPoll.Bootstrapping
        )
        started, release = threading.Event(), threading.Event()
        scheduler_thread = threading.get_ident()

        def query(*args):
            self.assertNotEqual(threading.get_ident(), scheduler_thread)
            started.set()
            if not release.wait(5):
                raise RuntimeError("HTTP worker was not released")
            return {str(ROOM): 7}

        with (
            patch.object(
                CommonKVReceiver, "query_prefill_dp_ranks", side_effect=query
            ) as query_mock,
            patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                side_effect=lambda receivers, group: [r.poll() for r in receivers],
            ),
        ):
            try:
                queue.pop_preallocated()
                self.assertTrue(started.wait(2))
                future = queue._prefill_rank_future
                for _ in range(3):
                    self.assertEqual(queue.pop_preallocated(), ([], []))
                receiver.init.assert_not_called()
                self.assertEqual(query_mock.call_count, 1)
            finally:
                release.set()
            future.result(timeout=2)
            queue.pop_preallocated()
            queue.pop_preallocated()
        receiver.init.assert_called_once_with(7)
        self.assertEqual(queue.pending_reqs, [])
        self.assertTrue(dr.waiting_for_input)

    def test_pending_rank_does_not_wait_for_initialized_host_failure_check(self):
        _, _, queue = self.waiter()
        pending, receiver, _ = self.waiter()
        pending.req.bootstrap_host = "healthy-prefill"
        pending.waiting_for_input = False
        queue.queue.append(pending)
        queue.pending_reqs = [pending]
        queue._resolve_pending_reqs = MethodType(
            DecodePreallocQueue._resolve_pending_reqs, queue
        )
        queue._ensure_prefill_info = lambda addrs: (addrs, [])
        queue._resolve_prefill_dp_rank = Mock(return_value=None)
        receiver.poll.side_effect = lambda: (
            KVPoll.WaitingForInput if receiver.init.called else KVPoll.Bootstrapping
        )
        blocked, release, healthy = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )

        def query(addr, rooms):
            if addr == "prefill:8998":
                blocked.set()
                if not release.wait(5):
                    raise RuntimeError("failure check was not released")
                return {}
            healthy.set()
            return {str(room): 7 for room in rooms}

        with (
            patch.object(CommonKVReceiver, "query_prefill_dp_ranks", side_effect=query),
            patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                side_effect=lambda receivers, group: [r.poll() for r in receivers],
            ),
        ):
            try:
                queue.pop_preallocated()
                self.assertTrue(blocked.wait(2))
                self.assertTrue(
                    healthy.wait(2), "rank discovery waited for failure scan"
                )
                queue._prefill_rank_future.result(timeout=2)
                queue.pop_preallocated()
                receiver.init.assert_called_once_with(7)
                self.assertFalse(queue._prefill_failure_future.done())
            finally:
                release.set()
                queue._prefill_failure_future.result(timeout=2)

    def test_single_rank_ready_waiter_skips_poll_until_deadline_check(self):
        dr, receiver, queue = self.waiter()
        queue.scheduler.ps.attn_tp_size = 1
        queue._last_handshake_waiter_check = 100
        queue._prefill_failure_future = Future()
        dr.prealloc_start_time = 100
        queue.kv_manager.max_wait = 1
        with (
            patch(
                "sglang.srt.disaggregation.decode.time.monotonic", return_value=100.5
            ),
            patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                side_effect=lambda receivers, group: [r.poll() for r in receivers],
            ) as collective,
        ):
            for _ in range(5):
                self.assertEqual(queue.pop_preallocated(), ([], []))
            collective.assert_not_called()
            self.assertEqual(queue._last_handshake_waiter_check, 100)
            with patch(
                "sglang.srt.disaggregation.decode.time.monotonic", return_value=101
            ):
                self.assertEqual(queue.pop_preallocated(), ([], [dr]))
            collective.assert_called_once()

    def test_single_rank_failure_bypasses_ready_waiter_shortcut(self):
        for http_failure in (True, False):
            with self.subTest(http_failure=http_failure):
                dr, receiver, queue = self.waiter()
                queue.scheduler.ps.attn_tp_size = 1
                queue._last_handshake_waiter_check = time.monotonic()
                queue._last_prefill_failure_check = time.monotonic()
                if http_failure:
                    queue._prefill_failure_future = Future()
                    queue._prefill_failure_future.set_result({receiver: -1})
                else:
                    receiver.conclude_state = KVPoll.Failed
                with patch(
                    "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                    side_effect=lambda receivers, group: [r.poll() for r in receivers],
                ):
                    self.assertEqual(queue.pop_preallocated(), ([], [dr]))

    def test_single_rank_new_waiter_bypasses_shortcut(self):
        dr, receiver, queue = self.waiter()
        dr.waiting_for_input = False
        queue.scheduler.ps.attn_tp_size = 1
        queue._last_handshake_waiter_check = time.monotonic()
        queue._last_prefill_failure_check = time.monotonic()
        with patch(
            "sglang.srt.disaggregation.decode.poll_and_all_reduce",
            side_effect=lambda receivers, group: [r.poll() for r in receivers],
        ) as collective:
            queue.pop_preallocated()
        collective.assert_called_once()
        self.assertTrue(dr.waiting_for_input)

    def test_timed_out_sender_cannot_be_revived_by_late_metadata(self):
        sender = self.sender()
        sender.conclude_state = None
        sender.trace_ctx = Mock()
        mgr = sender.kv_mgr
        mgr.check_status = MethodType(CommonKVManager.check_status, mgr)
        mgr.update_status = MethodType(CommonKVManager.update_status, mgr)
        mgr.request_status[ROOM] = KVPoll.Bootstrapping
        self.assertEqual(MooncakeKVSender.poll(sender), KVPoll.Failed)
        mgr.update_status(ROOM, KVPoll.WaitingForInput)
        self.assertEqual(mgr.check_status(ROOM), KVPoll.Failed)
        self.assertEqual(MooncakeKVSender.poll(sender), KVPoll.Failed)
        sender.trace_ctx.trace_req_finish.assert_called_once()

    def test_prefill_pp_bad_consensus_overrides_local_ready_sender(self):
        dr = make_decode_req("failed-on-other-stage", 1024)
        sender = self.sender()
        sender.conclude_state = None
        sender.trace_ctx = Mock()
        sender.kv_mgr.request_status[ROOM] = KVPoll.WaitingForInput
        sender.kv_mgr.check_status = MethodType(
            CommonKVManager.check_status, sender.kv_mgr
        )
        sender.poll = MethodType(MooncakeKVSender.poll, sender)
        dr.req.disagg_kv_sender = sender
        scheduler = SimpleNamespace(
            enable_priority_scheduling=False,
            attn_cp_cpu_group=None,
            attn_tp_cpu_group=None,
            waiting_queue=[],
            handle_bootstrap_failure=Mock(),
        )
        queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        queue.pp_size = 4
        queue.queue = [dr.req]
        queue.scheduler = scheduler
        queue.finalize_bootstrap = Mock(return_value=True)
        scheduler.disagg_prefill_bootstrap_queue = queue
        with patch(
            "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
            side_effect=lambda senders, *groups: [s.poll() for s in senders],
        ):
            result = SchedulerPPMixin.process_bootstrapped_queue(
                scheduler, [[dr.req.rid], [dr.req.rid]]
            )
        self.assertEqual(result, [[], [dr.req.rid]])
        self.assertEqual(scheduler.waiting_queue, [])
        self.assertEqual(queue.queue, [])
        queue.finalize_bootstrap.assert_not_called()
        scheduler.handle_bootstrap_failure.assert_called_once_with(dr.req)

    def test_waiter_participates_when_only_another_tp_rank_observed_failure(self):
        dr, receiver, queue = self.waiter()
        queue._last_handshake_waiter_check = time.monotonic()
        with (
            patch.object(CommonKVReceiver, "query_prefill_dp_ranks", return_value={}),
            patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                return_value=[KVPoll.Failed],
            ) as collective,
        ):
            _, failed = queue.pop_preallocated()
        collective.assert_called_once()
        self.assertEqual(failed, [dr])
        self.assertEqual(dr.req.finished_reason.status_code, 500)
        receiver.clear.assert_called_once()

    def test_late_tp_registration_cannot_overwrite_failure(self):
        sender = self.sender()
        with patch(
            "sglang.srt.disaggregation.common.conn.requests.post", side_effect=self.post
        ):
            sender._register_prefill_dp_rank()
            sender._check_bootstrap_timeout()
            sender.kv_mgr._retry_bootstrap_failures()
            sender._register_prefill_dp_rank()
            for _ in range(2):
                self.assertEqual(
                    CommonKVReceiver.query_prefill_dp_ranks("prefill:8998", [ROOM]),
                    {str(ROOM): -1},
                )

    def test_failure_retention_is_longer_than_rank_cache_but_finite(self):
        async def cleanup_once(now):
            with (
                patch(
                    "sglang.srt.disaggregation.common.conn.asyncio.sleep",
                    new=AsyncMock(side_effect=[None, asyncio.CancelledError]),
                ),
                patch(
                    "sglang.srt.disaggregation.common.conn.time.time", return_value=now
                ),
            ):
                with self.assertRaises(asyncio.CancelledError):
                    await self.server._cleanup_expired_entries()

        self.server.room_to_dp_rank = {
            ROOM: {"dp_rank": -1, "timestamp": 0},
            ROOM + 1: {"dp_rank": 7, "timestamp": 0},
        }
        with envs.SGLANG_DISAGGREGATION_MAX_WAIT.override(21600):
            asyncio.run(cleanup_once(121))
            self.assertEqual(list(self.server.room_to_dp_rank), [ROOM])
            asyncio.run(cleanup_once(21601))
            self.assertEqual(self.server.room_to_dp_rank, {})

    def test_failed_publication_is_retried_after_sender_is_cleared(self):
        sender = self.sender()
        with patch(
            "sglang.srt.disaggregation.common.conn.requests.post",
            side_effect=[
                OSError("offline"),
                SimpleNamespace(status_code=503, text="busy"),
            ],
        ) as post:
            self.assertEqual(sender._check_bootstrap_timeout(), KVPoll.Failed)
            post.assert_not_called()
            sender.clear()
            for _ in range(2):
                sender.kv_mgr._retry_bootstrap_failures()
                self.assertEqual(len(sender.kv_mgr._bootstrap_failures), 1)
        with patch(
            "sglang.srt.disaggregation.common.conn.requests.post", side_effect=self.post
        ) as post:
            sender.kv_mgr._retry_bootstrap_failures()
            sender.kv_mgr._retry_bootstrap_failures()
            self.assertEqual(post.call_count, 1)
        self.assertEqual(sender.kv_mgr._bootstrap_failures, {})
        self.assertEqual(self.server.room_to_dp_rank[ROOM]["dp_rank"], -1)

    def test_retry_retention_is_bounded_and_duplicates_do_not_extend_it(self):
        sender = self.sender()
        with patch(
            "sglang.srt.disaggregation.common.conn.time.monotonic", return_value=10
        ):
            sender._check_bootstrap_timeout()
        with patch(
            "sglang.srt.disaggregation.common.conn.time.monotonic", return_value=20
        ):
            sender.kv_mgr.notify_bootstrap_failure(sender.bootstrap_server_url, ROOM)
        self.assertEqual(list(sender.kv_mgr._bootstrap_failures.values()), [21610])
        with (
            patch(
                "sglang.srt.disaggregation.common.conn.time.monotonic",
                return_value=21610,
            ),
            patch("sglang.srt.disaggregation.common.conn.requests.post") as post,
        ):
            sender.kv_mgr._retry_bootstrap_failures()
        post.assert_not_called()
        self.assertEqual(sender.kv_mgr._bootstrap_failures, {})

    def test_blocked_http_does_not_block_scheduler_or_queue_more_checks(self):
        dr, receiver, queue = self.waiter()
        started, release = threading.Event(), threading.Event()

        def query(*args):
            started.set()
            if not release.wait(5):
                raise RuntimeError("test did not release HTTP worker")
            return {str(ROOM): -1}

        with (
            patch.object(
                CommonKVReceiver, "query_prefill_dp_ranks", side_effect=query
            ) as query_mock,
            patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                side_effect=lambda receivers, group: [r.poll() for r in receivers],
            ),
        ):
            try:
                self.assertEqual(queue.pop_preallocated(), ([], []))
                self.assertTrue(started.wait(2))
                future = queue._prefill_failure_future
                for _ in range(10):
                    queue._last_prefill_failure_check = 0
                    self.assertEqual(queue.pop_preallocated(), ([], []))
                    self.assertIs(queue._prefill_failure_future, future)
                self.assertEqual(query_mock.call_count, 1)
            finally:
                release.set()
            future.result(timeout=2)
            self.assertEqual(queue.pop_preallocated(), ([], [dr]))
        receiver.abort.assert_not_called()

    def test_stale_failure_does_not_abort_replacement_with_same_room(self):
        dr, receiver, queue = self.waiter()
        _, old_receiver, _ = self.waiter()
        queue._prefill_failure_future = Future()
        queue._prefill_failure_future.set_result({old_receiver: -1})
        queue._last_prefill_failure_check = time.monotonic()
        with patch(
            "sglang.srt.disaggregation.decode.poll_and_all_reduce",
            side_effect=lambda receivers, group: [r.poll() for r in receivers],
        ):
            self.assertEqual(queue.pop_preallocated(), ([], []))
        self.assertIsNone(receiver.conclude_state)
        self.assertIsNone(dr.req.finished_reason)

    def test_late_failure_reaches_receiver_that_already_started_transfer(self):
        dr, receiver, queue = self.waiter()
        queue.queue = []
        queue.transfer_queue.queue = [dr]
        queue._prefill_failure_future = Future()
        queue._prefill_failure_future.set_result({receiver: -1})
        queue._update_handshake_waiters()
        self.assertEqual(receiver.conclude_state, KVPoll.Failed)
        self.assertIsNone(queue._prefill_failure_future)
        receiver.abort.assert_not_called()

    def test_healthy_allocation_does_not_wait_for_http_check(self):
        dr, receiver, queue = self.waiter()
        queue._allocatable_token_budgets.return_value = 8192
        queue._prefill_failure_future = Future()
        queue.scheduler.ps.attn_tp_size = 1
        queue._last_handshake_waiter_check = time.monotonic()
        with (
            patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                side_effect=lambda receivers, group: [r.poll() for r in receivers],
            ) as collective,
            patch(
                "sglang.srt.disaggregation.decode.kv_to_page_indices", return_value=[]
            ),
        ):
            self.assertEqual(queue.pop_preallocated(), ([dr], []))
        self.assertEqual(queue.queue, [])
        collective.assert_not_called()
        receiver.send_metadata.assert_called_once()
        receiver.abort.assert_not_called()

    def test_preallocation_has_hard_deadline_even_if_http_never_completes(self):
        dr, receiver, queue = self.waiter()
        dr.prealloc_start_time = time.monotonic() - queue.kv_manager.max_wait - 1
        queue._prefill_failure_future = Future()
        queue.retracted_queue = [object()]
        with patch(
            "sglang.srt.disaggregation.decode.poll_and_all_reduce",
            side_effect=lambda receivers, group: [r.poll() for r in receivers],
        ):
            self.assertEqual(queue.pop_preallocated(), ([], [dr]))
        self.assertEqual(dr.req.finished_reason.status_code, 500)
        receiver.abort.assert_not_called()
        receiver.send_metadata.assert_not_called()
        queue._pre_alloc.assert_not_called()

    def test_fake_backend_needs_no_network_or_common_manager_timeout(self):
        dr, receiver, queue = self.waiter()
        dr.req.bootstrap_host = None
        queue.scheduler.server_args.disaggregation_transfer_backend = "fake"
        queue.kv_manager = SimpleNamespace()
        with (
            patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                side_effect=lambda receivers, group: [r.poll() for r in receivers],
            ),
            patch.object(CommonKVReceiver, "query_prefill_dp_ranks") as query,
        ):
            self.assertEqual(queue.pop_preallocated(), ([], []))
        query.assert_not_called()
        self.assertIsNone(queue._prefill_failure_future)
        self.assertIsNone(receiver.conclude_state)

    def test_pp_failure_wins_over_local_readiness_and_pending_initialization(self):
        for retracted in (False, True):
            with self.subTest(retracted=retracted):
                dr, receiver, queue = self.waiter()
                queue.pp_size = 4
                queue.pending_reqs = [dr]
                queue._resolve_pending_reqs = MethodType(
                    DecodePreallocQueue._resolve_pending_reqs, queue
                )
                queue._allocatable_token_budgets.return_value = 8192
                if retracted:
                    queue.retracted_queue = [object()]
                other = make_decode_req(dr.req.rid + "-other", 1024)
                other.req.bootstrap_room = ROOM + 1
                other.req.bootstrap_host = "prefill"
                other.req.bootstrap_port = 8998
                other.kv_receiver.conclude_state = None
                other.kv_receiver.poll.return_value = KVPoll.WaitingForInput
                queue.queue.append(other)
                queue._last_prefill_failure_check = time.monotonic()
                scheduler = queue.scheduler
                scheduler.disagg_decode_prealloc_queue = queue
                with patch(
                    "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                    side_effect=lambda receivers, group: [r.poll() for r in receivers],
                ):
                    result = SchedulerPPMixin.process_prealloc_queue(
                        scheduler, [[dr.req.rid], [dr.req.rid]]
                    )
                self.assertEqual(result, [[], [dr.req.rid]])
                self.assertEqual(dr.req.finished_reason.status_code, 500)
                self.assertEqual(queue.queue, [other])
                self.assertEqual(queue.pending_reqs, [])
                self.assertIsNone(other.kv_receiver.conclude_state)
                receiver.init.assert_not_called()
                receiver.abort.assert_not_called()
                receiver.send_metadata.assert_not_called()
                queue._pre_alloc.assert_not_called()
                receiver.clear.assert_called_once()

    def test_scheduler_callers_drain_failures_while_retracted(self):
        for pp in (False, True):
            with self.subTest(pp=pp):
                scheduler = SimpleNamespace(
                    enable_decode_hicache=False,
                    enable_hisparse=False,
                    server_args=SimpleNamespace(
                        disaggregation_decode_enable_offload_kvcache=False,
                        disaggregation_decode_polling_interval=1,
                    ),
                    waiting_queue=[],
                    disagg_decode_prealloc_queue=Mock(retracted_queue=[object()]),
                    disagg_decode_transfer_queue=Mock(),
                )
                queue = scheduler.disagg_decode_prealloc_queue
                queue.resume_retracted_reqs.return_value = []
                queue.pop_preallocated.return_value = ([], [])
                scheduler.disagg_decode_transfer_queue.pop_transferred.return_value = []
                if pp:
                    SchedulerPPMixin.process_prealloc_queue(scheduler, [[], []])
                else:
                    SchedulerDisaggregationDecodeMixin.process_decode_queue(scheduler)
                queue.pop_preallocated.assert_called_once()


if __name__ == "__main__":
    unittest.main()
