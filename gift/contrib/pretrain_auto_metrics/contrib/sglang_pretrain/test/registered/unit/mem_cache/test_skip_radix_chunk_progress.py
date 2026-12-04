import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.chunk_cache import ChunkCache
from sglang.srt.mem_cache.common import maybe_cache_unfinished_req
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSkipRadixChunkProgress(unittest.TestCase):
    def make_cache(self, length):
        table = torch.arange(1000, 1000 + 2 * length, dtype=torch.int32).reshape(
            2, length
        )
        freed = []
        cache = ChunkCache.__new__(ChunkCache)
        cache.req_to_token_pool = SimpleNamespace(req_to_token=table)
        cache.token_to_kv_pool_allocator = SimpleNamespace(
            free=lambda indices: freed.extend(indices.tolist())
        )
        return cache, table, freed

    def test_cold_chunks_advance_and_release_every_private_slot(self):
        length = 33792
        cache, table, freed = self.make_cache(length)
        req = SimpleNamespace(
            skip_radix_cache_insert=True,
            req_pool_idx=1,
            prefix_indices=torch.empty(0, dtype=torch.int64),
            cache_protected_len=0,
            pop_committed_kv_cache=lambda: length,
        )
        remaining = []
        for end in (16384, 32768, length):
            req.fill_len = end
            maybe_cache_unfinished_req(req, cache, chunked=True)
            self.assertEqual(req.prefix_indices.tolist(), table[1, :end].tolist())
            self.assertEqual(req.prefix_indices.dtype, torch.int64)
            self.assertEqual(req.cache_protected_len, 0)
            remaining.append(length - len(req.prefix_indices))
        self.assertEqual(remaining, [17408, 1024, 0])
        cache.cache_finished_req(req, is_insert=False)
        self.assertEqual(freed, table[1].tolist())
        self.assertEqual(len(set(freed)), length)

    def test_private_prefix_is_a_snapshot_and_does_not_become_cache_owned(self):
        cache, table, _ = self.make_cache(32)
        req = SimpleNamespace(
            skip_radix_cache_insert=True,
            req_pool_idx=1,
            prefix_indices=table[1, :4].to(torch.int64),
            fill_len=16,
            cache_protected_len=4,
        )
        maybe_cache_unfinished_req(req, cache, chunked=True)
        self.assertEqual(len(req.prefix_indices), 16)
        expected = req.prefix_indices.clone()
        table[1, :16].fill_(-1)
        self.assertEqual(req.prefix_indices.tolist(), expected.tolist())
        self.assertEqual(req.cache_protected_len, 4)

    def test_normal_chunk_cache_retains_identical_progress(self):
        cache, table, _ = self.make_cache(32)
        req = SimpleNamespace(
            skip_radix_cache_insert=False,
            req_pool_idx=1,
            prefix_indices=torch.empty(0, dtype=torch.int64),
            fill_len=16,
        )
        maybe_cache_unfinished_req(req, cache, chunked=True)
        self.assertEqual(req.prefix_indices.tolist(), table[1, :16].tolist())


if __name__ == "__main__":
    unittest.main()
