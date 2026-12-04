import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.srt.disaggregation.utils import ReqToMetadataIdxAllocator
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def request(rid, priority, state=KVPoll.WaitingForInput):
    sender = Mock()
    sender.poll.return_value = state
    sender.pop_decode_prefix_len.return_value = 0
    return SimpleNamespace(
        rid=rid,
        priority=priority,
        metadata_buffer_index=-1,
        pending_bootstrap=True,
        origin_input_ids=[1, 2, 3, 4],
        is_retracted=False,
        disagg_kv_sender=sender,
        time_stats=Mock(prefill_retry_count=0),
    )


def queue(*requests, size=1, enabled=True, low_first=False, optimistic=0):
    q = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
    q.pp_size = 1
    q.queue = list(requests)
    q.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(size)
    q.token_to_kv_pool = SimpleNamespace(page_size=1)
    q.scheduler = SimpleNamespace(
        enable_priority_scheduling=enabled,
        schedule_low_priority_values_first=low_first,
        attn_cp_cpu_group=None,
        attn_tp_cpu_group=None,
        server_args=SimpleNamespace(optimistic_prefill_retries=optimistic),
        handle_bootstrap_failure=Mock(),
    )
    return q


def pop(q, **kwargs):
    with patch(
        "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
        side_effect=lambda senders, *groups: [sender.poll() for sender in senders],
    ):
        return q.pop_bootstrapped(**kwargs)


class TestPrefillBootstrapPriority(unittest.TestCase):
    def test_latency_gets_scarce_slot_and_bulk_progresses_after_release(self):
        bulk, latency = request("bulk", 0), request("latency", 1)
        q = queue(bulk, latency)
        self.assertEqual(pop(q), [latency])
        self.assertEqual(
            (latency.metadata_buffer_index, bulk.metadata_buffer_index), (0, -1)
        )
        self.assertEqual(q.req_to_metadata_buffer_idx_allocator.available_size(), 0)
        self.assertEqual(q.queue, [bulk])
        q.req_to_metadata_buffer_idx_allocator.free(latency.metadata_buffer_index)
        self.assertEqual(pop(q), [bulk])
        self.assertEqual(q.queue, [])

    def test_equal_priority_and_disabled_scheduling_preserve_fifo(self):
        for enabled, later_priority in [(True, 0), (False, 1)]:
            with self.subTest(enabled=enabled):
                first, later = request("first", 0), request("later", later_priority)
                q = queue(first, later, enabled=enabled)
                self.assertEqual(pop(q), [first])
                self.assertEqual(later.metadata_buffer_index, -1)

    def test_low_value_priority_direction(self):
        low, high = request("low", 10), request("high", -1)
        q = queue(low, high, low_first=True)
        self.assertEqual(pop(q), [high])
        self.assertEqual(q.queue, [low])

    def test_ready_and_optimistic_requests_share_the_same_slot_budget(self):
        for high_state, low_state in [
            (KVPoll.Bootstrapping, KVPoll.WaitingForInput),
            (KVPoll.WaitingForInput, KVPoll.Bootstrapping),
        ]:
            with self.subTest(high_state=high_state):
                low, high = request("low", 0, low_state), request("high", 1, high_state)
                q = queue(low, high, optimistic=1)
                self.assertEqual(pop(q), [high])
                self.assertEqual(low.metadata_buffer_index, -1)
                self.assertEqual(
                    q.req_to_metadata_buffer_idx_allocator.available_size(), 0
                )

    def test_not_ready_priority_request_does_not_block_ready_work(self):
        pending, ready = (
            request("pending", 2, KVPoll.Bootstrapping),
            request("ready", 1),
        )
        q = queue(ready, pending)
        self.assertEqual(pop(q), [ready])
        self.assertEqual(q.queue, [pending])
        self.assertEqual(pending.metadata_buffer_index, -1)

    def test_pp_consensus_filter_does_not_reserve_for_other_requests(self):
        bulk, latency, other = (
            request("bulk", 0),
            request("latency", 1),
            request("other", 2),
        )
        q = queue(bulk, other, latency)
        q.pp_size = 4
        self.assertEqual(
            pop(
                q,
                pp_good_rids=[bulk.rid, latency.rid],
                pp_bad_rids=[],
                return_failed_reqs=True,
            ),
            ([latency], []),
        )
        self.assertEqual(other.metadata_buffer_index, -1)
        self.assertEqual(q.queue, [other, bulk])

    def test_failure_is_drained_after_sort_even_outside_pp_consensus(self):
        bulk, failed, latency = (
            request("bulk", 0),
            request("failed", 2, KVPoll.Failed),
            request("latency", 1),
        )
        q = queue(bulk, failed, latency)
        q.pp_size = 4
        self.assertEqual(
            pop(
                q,
                pp_good_rids=[bulk.rid, latency.rid],
                pp_bad_rids=[],
                return_failed_reqs=True,
            ),
            ([latency], [failed]),
        )
        self.assertEqual(q.queue, [bulk])
        q.scheduler.handle_bootstrap_failure.assert_called_once_with(failed)

    def test_existing_metadata_holder_is_not_preempted(self):
        holder, latency = request("holder", 0), request("latency", 1)
        q = queue(holder, latency)
        holder.metadata_buffer_index = q.req_to_metadata_buffer_idx_allocator.alloc()
        self.assertEqual(pop(q), [holder])
        self.assertEqual(q.queue, [latency])
        self.assertEqual(latency.metadata_buffer_index, -1)

    def test_full_pool_preserves_queue_and_release_unblocks_it(self):
        bulk, latency = request("bulk", 0), request("latency", 1)
        q = queue(bulk, latency)
        occupied = q.req_to_metadata_buffer_idx_allocator.alloc()
        self.assertEqual(pop(q), [])
        self.assertEqual({req.rid for req in q.queue}, {"bulk", "latency"})
        q.req_to_metadata_buffer_idx_allocator.free(occupied)
        self.assertEqual(pop(q), [latency])

    def test_available_slots_are_filled_and_equal_priorities_stay_fifo(self):
        bulk, first, second = (
            request("bulk", 0),
            request("first", 1),
            request("second", 1),
        )
        q = queue(bulk, first, second, size=2)
        self.assertEqual(pop(q), [first, second])
        self.assertEqual(
            {first.metadata_buffer_index, second.metadata_buffer_index}, {0, 1}
        )
        self.assertEqual(q.queue, [bulk])


if __name__ == "__main__":
    unittest.main()
