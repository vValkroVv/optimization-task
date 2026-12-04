"""PP admission must apply the agreed result despite late local state changes."""

import unittest
from concurrent.futures import Future
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

from test_decode_prealloc_bypass import make_decode_req, make_queue

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.srt.disaggregation.utils import poll_and_all_reduce_pp
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPPAdmissionConsensus(unittest.TestCase):
    def test_consensus_mapping_preserves_local_order_and_failure_wins(self):
        self.assertEqual(
            poll_and_all_reduce_pp(
                ["pending", "bad", "good", "both"],
                KVPoll.WaitingForInput,
                ["both", "good"],
                ["bad", "both"],
            ),
            [None, KVPoll.Failed, KVPoll.WaitingForInput, KVPoll.Failed],
        )

    def test_prefill_priority_sort_preserves_consensus_and_pending_cleanup(self):
        for low_first in (True, False):
            with self.subTest(low_first=low_first):
                requests = [
                    SimpleNamespace(
                        rid=rid,
                        priority=priority,
                        disagg_kv_sender=Mock(),
                        time_stats=Mock(),
                    )
                    for priority, rid in enumerate(("low", "high", "failed", "pending"))
                ]
                for req in requests:
                    req.disagg_kv_sender.poll.side_effect = AssertionError(
                        "second poll"
                    )
                queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
                queue.pp_size = 4
                queue.queue = requests.copy()
                queue.finalize_bootstrap = Mock(return_value=True)
                queue.scheduler = SimpleNamespace(
                    enable_priority_scheduling=True,
                    schedule_low_priority_values_first=low_first,
                    handle_bootstrap_failure=Mock(),
                    attn_cp_cpu_group=None,
                    attn_tp_cpu_group=None,
                )
                with patch(
                    "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
                    return_value=[KVPoll.Bootstrapping],
                ) as poll:
                    good, bad = queue.pop_bootstrapped(
                        True, ["high", "low"], ["failed"]
                    )
                self.assertEqual(
                    [req.rid for req in good],
                    ["low", "high"] if low_first else ["high", "low"],
                )
                self.assertEqual(bad, [requests[2]])
                self.assertEqual(queue.queue, [requests[3]])
                poll.assert_called_once_with([requests[3].disagg_kv_sender], None, None)

    def test_prefill_late_abort_keeps_all_pp_stages_in_agreement(self):
        for state in [None, KVPoll.Failed]:
            with self.subTest(local_state=state):
                sender = Mock(conclude_state=state)
                sender.poll.side_effect = AssertionError("second poll after consensus")
                req = SimpleNamespace(rid="ready", disagg_kv_sender=sender)
                queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
                queue.pp_size = 4
                queue.queue = [req]
                queue.finalize_bootstrap = Mock(return_value=True)
                queue.scheduler = SimpleNamespace(
                    enable_priority_scheduling=False, handle_bootstrap_failure=Mock()
                )
                req.time_stats = Mock()
                result = queue.pop_bootstrapped(
                    return_failed_reqs=True, pp_good_rids=["ready"], pp_bad_rids=[]
                )
                self.assertEqual(result, ([req], []))
                self.assertEqual(queue.queue, [])
                self.assertEqual(sender.conclude_state, state)
                queue.scheduler.handle_bootstrap_failure.assert_not_called()

    def test_prefill_consensus_failure_overrides_local_ready(self):
        req = SimpleNamespace(rid="bad", disagg_kv_sender=Mock())
        req.disagg_kv_sender.poll.side_effect = AssertionError("second poll")
        queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        queue.pp_size = 4
        queue.queue = [req]
        queue.scheduler = SimpleNamespace(
            enable_priority_scheduling=False, handle_bootstrap_failure=Mock()
        )
        self.assertEqual(queue.pop_bootstrapped(True, [], ["bad"]), ([], [req]))
        self.assertEqual(queue.queue, [])
        queue.scheduler.handle_bootstrap_failure.assert_called_once_with(req)

    def test_prefill_only_cleans_local_failures_outside_consensus(self):
        requests = [
            SimpleNamespace(rid=rid, disagg_kv_sender=Mock())
            for rid in ["ready", "pending", "cancelled"]
        ]
        queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        queue.pp_size = 4
        queue.queue = requests.copy()
        queue.finalize_bootstrap = Mock(return_value=True)
        requests[0].time_stats = Mock()
        queue.scheduler = SimpleNamespace(
            enable_priority_scheduling=False,
            handle_bootstrap_failure=Mock(),
            attn_cp_cpu_group=None,
            attn_tp_cpu_group=None,
        )
        with patch(
            "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
            return_value=[KVPoll.Bootstrapping, KVPoll.Failed],
        ) as poll:
            result = queue.pop_bootstrapped(True, ["ready"], [])
        self.assertEqual(result, ([requests[0]], [requests[2]]))
        self.assertEqual(queue.queue, [requests[1]])
        poll.assert_called_once_with(
            [requests[1].disagg_kv_sender, requests[2].disagg_kv_sender], None, None
        )

    def test_non_pp_prefill_still_reads_local_failure(self):
        req = SimpleNamespace(rid="bad", disagg_kv_sender=Mock())
        queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        queue.pp_size = 1
        queue.queue = [req]
        queue.scheduler = SimpleNamespace(
            enable_priority_scheduling=False,
            handle_bootstrap_failure=Mock(),
            attn_cp_cpu_group=None,
            attn_tp_cpu_group=None,
        )
        with patch(
            "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
            return_value=[KVPoll.Failed],
        ) as poll:
            self.assertEqual(queue.pop_bootstrapped(True), ([], [req]))
        self.assertEqual(queue.queue, [])
        poll.assert_called_once()

    def test_decode_late_abort_does_not_change_agreed_handshake(self):
        for state in [None, KVPoll.Failed]:
            with self.subTest(local_state=state):
                receiver = Mock(conclude_state=state)
                receiver.poll.side_effect = AssertionError("second poll")
                req = SimpleNamespace(rid="ready", time_stats=Mock())
                dr = SimpleNamespace(
                    req=req, kv_receiver=receiver, waiting_for_input=False
                )
                queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
                queue.pp_size = 4
                queue.queue = [dr]
                queue._refresh_handshake_waiters = Mock(
                    side_effect=AssertionError("refresh after consensus")
                )
                queue._update_handshake_waiters(pp_good_rids=["ready"], pp_bad_rids=[])
                self.assertTrue(dr.waiting_for_input)
                self.assertEqual(receiver.conclude_state, state)

    def test_decode_consensus_failure_overrides_local_ready(self):
        receiver = Mock(conclude_state=None)
        receiver.poll.side_effect = AssertionError("second poll")
        dr = SimpleNamespace(
            req=SimpleNamespace(rid="bad", bootstrap_room=1), kv_receiver=receiver
        )
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.pp_size = 4
        queue.tp_rank = 0
        queue.queue = [dr]
        queue.scheduler = SimpleNamespace(
            metrics_reporter=SimpleNamespace(enable_metrics=False)
        )
        with patch("sglang.srt.disaggregation.decode.prepare_abort") as abort:
            queue._update_handshake_waiters(pp_good_rids=[], pp_bad_rids=["bad"])
        abort.assert_called_once()
        receiver.poll.assert_not_called()

    def test_decode_consensus_controls_preallocation_and_transfer_queue(self):
        ready, bad, pending = [
            make_decode_req(rid, 1024) for rid in ["ready", "bad", "pending"]
        ]
        ready.waiting_for_input = False
        ready.kv_receiver.conclude_state = KVPoll.Failed
        bad.req.bootstrap_room = 1
        bad_receiver = bad.kv_receiver
        queue = make_queue([ready, bad, pending])
        queue.pp_size = 4
        queue.tp_rank = 0
        queue.scheduler.metrics_reporter.enable_metrics = False
        queue._update_handshake_waiters = MethodType(
            DecodePreallocQueue._update_handshake_waiters, queue
        )
        queue._resolve_pending_reqs.side_effect = AssertionError(
            "resolve after consensus"
        )
        queue._refresh_handshake_waiters = Mock(
            side_effect=AssertionError("refresh after consensus")
        )
        for dr in queue.queue:
            dr.kv_receiver.poll.side_effect = AssertionError("second poll")
        queue.scheduler.disagg_decode_prealloc_queue = queue
        queue.scheduler.disagg_decode_transfer_queue = queue.transfer_queue

        with patch(
            "sglang.srt.disaggregation.decode.kv_to_page_indices", return_value=[]
        ):
            result = SchedulerPPMixin.process_prealloc_queue(
                queue.scheduler, [["ready"], ["bad"]]
            )

        self.assertEqual(result, [["ready"], ["bad"]])
        self.assertEqual(queue.queue, [pending])
        queue.transfer_queue.extend.assert_called_once_with([ready])
        queue._pre_alloc.assert_called_once_with(ready.req, None, 0, 0)
        ready.kv_receiver.send_metadata.assert_called_once()
        self.assertEqual(ready.kv_receiver.conclude_state, KVPoll.Failed)
        self.assertIsNone(ready.req.finished_reason)
        self.assertEqual(bad.req.finished_reason.status_code, 500)
        bad_receiver.clear.assert_called_once()
        self.assertIsNone(bad.kv_receiver)
        pending.kv_receiver.send_metadata.assert_not_called()

    def test_completed_http_failure_is_collected_before_pp_snapshot(self):
        receiver = Mock(conclude_state=None)
        req = SimpleNamespace(
            rid="failed",
            bootstrap_host="prefill",
            bootstrap_port=8998,
            bootstrap_room=1,
        )
        dr = SimpleNamespace(req=req, kv_receiver=receiver, prealloc_start_time=0)
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.pp_size = 4
        queue.queue = [dr]
        queue.transfer_queue = SimpleNamespace(queue=[])
        queue._prefill_failure_future = Future()
        queue._prefill_failure_future.set_result({receiver: -1})
        queue._ensure_retry_interval = 1.0
        queue._last_handshake_waiter_check = 0
        queue._last_prefill_failure_check = float("inf")
        queue.kv_manager = Mock(max_wait=float("inf"))
        queue.scheduler = Mock()
        queue._refresh_handshake_waiters = MethodType(
            DecodePreallocQueue._refresh_handshake_waiters, queue
        )
        queue._resolve_pending_reqs = Mock()
        scheduler = SimpleNamespace(
            disagg_decode_prealloc_queue=queue,
            pp_group=SimpleNamespace(is_first_rank=True),
        )

        def snapshot(*args):
            self.assertEqual(receiver.conclude_state, KVPoll.Failed)
            return [], ["failed"]

        scheduler.get_rids = snapshot
        self.assertEqual(
            SchedulerPPMixin._pp_pd_get_prealloc_ids(scheduler), [[], ["failed"]]
        )

    def test_non_pp_decode_still_refreshes_and_polls(self):
        dr = SimpleNamespace(
            req=SimpleNamespace(rid="ready", time_stats=Mock()),
            waiting_for_input=False,
            kv_receiver=Mock(),
        )
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.pp_size = 1
        queue.queue = [dr]
        queue.gloo_group = None
        queue._refresh_handshake_waiters = Mock(return_value=True)
        with patch(
            "sglang.srt.disaggregation.decode.poll_and_all_reduce",
            return_value=[KVPoll.WaitingForInput],
        ) as poll:
            queue._update_handshake_waiters()
        self.assertTrue(dr.waiting_for_input)
        queue._refresh_handshake_waiters.assert_called_once()
        poll.assert_called_once_with([dr.kv_receiver], None)


if __name__ == "__main__":
    unittest.main()
