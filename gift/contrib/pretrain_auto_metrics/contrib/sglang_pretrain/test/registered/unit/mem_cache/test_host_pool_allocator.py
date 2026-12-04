import random
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import torch

from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool, MambaPoolHost
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def make_pool(size=128, page_size=1):
    # Exercise allocation without allocating a model's host KV buffers.
    with mock.patch.object(HostKVCache, "__abstractmethods__", set()):
        pool = HostKVCache.__new__(HostKVCache)
    pool.size = size
    pool.page_size = page_size
    pool.device = "cpu"
    pool.lock = threading.RLock()
    pool.clear()
    return pool


class TestHostPoolAllocator(unittest.TestCase):
    def test_freed_slots_are_available_immediately_in_fifo_order(self):
        pool = make_pool(8)
        first = pool.alloc(4)
        self.assertEqual(pool.free(first), 4)
        self.assertEqual(pool.available_size(), 8)
        self.assertEqual(pool.alloc(8).tolist(), [4, 5, 6, 7, 0, 1, 2, 3])
        self.assertEqual(pool.available_size(), 0)

    def test_many_leaf_evictions_need_one_concatenation(self):
        pool = make_pool(128)
        indices = pool.alloc(128)
        with mock.patch.object(torch, "cat", wraps=torch.cat) as cat:
            for leaf in indices.split(1):
                pool.free(leaf)
            self.assertEqual(pool.available_size(), 128)
            self.assertEqual(cat.call_count, 0)
            self.assertEqual(pool.alloc(128).tolist(), list(range(128)))
            self.assertEqual(cat.call_count, 1)

    def test_allocation_uses_existing_slots_before_coalescing(self):
        pool = make_pool(8)
        pool.free(pool.alloc(2))
        with mock.patch.object(torch, "cat", wraps=torch.cat) as cat:
            self.assertEqual(pool.alloc(6).tolist(), list(range(2, 8)))
            self.assertEqual(cat.call_count, 0)
            self.assertEqual(pool.alloc(2).tolist(), [0, 1])
            self.assertEqual(cat.call_count, 0)

    def test_insufficient_allocation_keeps_pending_slots(self):
        pool = make_pool(8)
        indices = pool.alloc(8)
        pool.free(indices[:3])
        self.assertIsNone(pool.alloc(4))
        self.assertEqual(pool.available_size(), 3)
        self.assertEqual(pool.alloc(3).tolist(), [0, 1, 2])

    def test_clear_discards_pending_frees(self):
        pool = make_pool(8)
        pool.free(pool.alloc(8))
        pool.clear()
        self.assertEqual(pool.available_size(), 8)
        self.assertEqual(pool.alloc(8).tolist(), list(range(8)))
        self.assertIsNone(pool.alloc(1))

    def test_empty_free_and_zero_allocation(self):
        pool = make_pool(8)
        self.assertEqual(pool.free(torch.empty(0, dtype=torch.int64)), 0)
        self.assertEqual(pool.alloc(0).numel(), 0)
        self.assertEqual(pool.alloc(8).tolist(), list(range(8)))

    def test_page_alignment_is_preserved(self):
        pool = make_pool(16, page_size=4)
        pool.free(pool.alloc(8))
        with self.assertRaises(AssertionError):
            pool.alloc(3)
        self.assertEqual(pool.alloc(16).tolist(), list(range(8, 16)) + list(range(8)))

    def test_concurrent_frees_do_not_lose_or_duplicate_slots(self):
        pool = make_pool(128)
        chunks = pool.alloc(128).split(32)
        barrier = threading.Barrier(4)

        def free_chunk(chunk):
            barrier.wait()
            for leaf in chunk.split(1):
                pool.free(leaf)

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(free_chunk, chunks))
        self.assertEqual(pool.available_size(), 128)
        self.assertEqual(sorted(pool.alloc(128).tolist()), list(range(128)))
        self.assertIsNone(pool.alloc(1))

    def test_random_alloc_free_matches_eager_fifo_allocator(self):
        for page in (1, 2, 16):
            with self.subTest(page=page):
                rng = random.Random(37)
                pool = make_pool(128, page_size=page)
                available = list(range(128))
                live = []
                for _ in range(1000):
                    if live and rng.random() < 0.5:
                        indices = live.pop(rng.randrange(len(live)))
                        pool.free(indices)
                        available.extend(indices.tolist())
                    else:
                        count = rng.randrange(1, 9) * page
                        actual = pool.alloc(count)
                        if count > len(available):
                            self.assertIsNone(actual)
                        else:
                            self.assertEqual(actual.tolist(), available[:count])
                            del available[:count]
                            live.append(actual)
                    self.assertEqual(pool.available_size(), len(available))

    def test_overlapping_alloc_free_never_reuses_live_slots(self):
        pool = make_pool(8)
        active = set()
        lock = threading.Lock()
        barrier = threading.Barrier(4, timeout=5)

        def allocate_and_release(_):
            barrier.wait()
            for _ in range(100):
                indices = pool.alloc(2)
                self.assertIsNotNone(indices)
                slots = set(indices.tolist())
                with lock:
                    self.assertTrue(slots.isdisjoint(active))
                    active.update(slots)
                self.assertEqual(indices.unique().numel(), 2)
                with lock:
                    active.difference_update(slots)
                pool.free(indices)

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(allocate_and_release, range(4)))
        self.assertFalse(active)
        self.assertEqual(sorted(pool.alloc(8).tolist()), list(range(8)))


class TestLazyHostPoolRelease(unittest.TestCase):
    @staticmethod
    def _make_mamba_pool():
        pool = MambaPoolHost.__new__(MambaPoolHost)
        pool.size = 8
        pool.page_size = 1
        pool.device = "cpu"
        pool.lock = threading.RLock()
        pool.clear()
        return pool

    @staticmethod
    def _make_deepseek_v4_pool():
        pool = DeepSeekV4PagedHostPool.__new__(DeepSeekV4PagedHostPool)
        pool.size = 8
        pool.slot_page_size = 2
        pool.lock = threading.RLock()
        pool.clear()
        return pool

    def _assert_lazy_release(self, pool):
        self.assertEqual(pool.free(torch.empty(0, dtype=torch.int64)), 0)
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.release_slots, [])

        allocated = pool.alloc(6)
        free_slots_before = pool.free_slots

        pool.free(allocated[:2])

        # free() should keep the primary free-list untouched and only record
        # the released chunk for a later merge.
        self.assertIs(pool.free_slots, free_slots_before)
        self.assertEqual(pool.num_release_slots, 2)
        self.assertEqual(len(pool.release_slots), 1)
        self.assertEqual(pool.available_size(), 4)

        # Consume the primary free-list first without merging pending slots.
        self.assertTrue(torch.equal(pool.alloc(2), torch.tensor([6, 7])))
        self.assertEqual(pool.num_release_slots, 2)

        # Once the primary free-list is exhausted, alloc() merges and reuses
        # the pending slots.
        self.assertTrue(torch.equal(pool.alloc(2), torch.tensor([0, 1])))
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.release_slots, [])
        self.assertEqual(pool.available_size(), 0)

        pool.free(torch.tensor([0, 1]))
        pool.clear()
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.release_slots, [])
        self.assertEqual(pool.available_size(), 8)

        # Exercise the general merge path with multiple released chunks.
        allocated = pool.alloc(8)
        pool.free(allocated[:2])
        pool.free(allocated[2:4])
        self.assertEqual(len(pool.release_slots), 2)
        self.assertTrue(torch.equal(pool.alloc(4), torch.tensor([0, 1, 2, 3])))
        self.assertEqual(pool.num_release_slots, 0)
        self.assertEqual(pool.release_slots, [])

    def test_mamba_pool_lazy_release(self):
        self._assert_lazy_release(self._make_mamba_pool())

    def test_deepseek_v4_pool_lazy_release(self):
        pool = self._make_deepseek_v4_pool()
        self._assert_lazy_release(pool)

        # Preserve the pool's page-aligned allocation behavior.
        pool.clear()
        self.assertEqual(len(pool.alloc(1)), 2)


if __name__ == "__main__":
    unittest.main()
