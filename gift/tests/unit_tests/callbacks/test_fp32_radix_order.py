"""Compare distributed FP32 order statistics with a sorted FP64 reference."""

from datetime import timedelta
import math
import weakref
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torchtitan.callbacks.metrics.order_histogram import build_order_histogram
from torchtitan.callbacks.metrics.stats import apply_stat_op
from torchtitan.callbacks.metrics.utils import radix_order
from torchtitan.config.schema.callbacks.metrics.sample import AxisSpec, StatOpConfig


def _check_cancellation(rank, rendezvous, device):
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    try:
        inputs = [-65536.0, 2**-38, 2**-38, 2**-38, 65536.0]
        n = len(inputs)
        weighted = math.fsum(i * x for i, x in enumerate(inputs, 1))
        reference = 2 * weighted / (n * math.fsum(inputs)) - (n + 1) / n
        stat = StatOpConfig(op="gini")
        for dtype in (torch.float32, torch.float64, torch.bfloat16):
            full = torch.tensor(inputs, dtype=dtype, device=device)
            part = full[:2] if rank == 0 else full[2:]
            source_refs = []
            sort = radix_order._sort_keys

            def checked_sort(keys, *, scratch=None):
                if source_refs and scratch is None:
                    assert source_refs[0]() is None, (
                        "outgoing keys overlap the second sort"
                    )
                sorted_keys = sort(keys, scratch=scratch)
                source_refs.append(weakref.ref(sorted_keys))
                return sorted_keys

            with patch.object(radix_order, "_sort_keys", checked_sort):
                cp = build_order_histogram(part, group=dist.group.WORLD).compute(stat)
            local = build_order_histogram(full).compute(stat)
            assert cp.item() == pytest.approx(reference, rel=1e-14)
            assert local.item() == pytest.approx(reference, rel=1e-14)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gini_retains_signed_residual_across_cp(tmp_path, device):
    if device == "cuda" and (
        torch.cuda.device_count() < 2 or not dist.is_nccl_available()
    ):
        pytest.skip("requires two CUDA devices and NCCL")
    if device == "cpu" and not dist.is_gloo_available():
        pytest.skip("requires Gloo")
    mp.spawn(_check_cancellation, args=(str(tmp_path / "rendezvous"), device), nprocs=2)


def _check(rank, rendezvous, device, peers):
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=peers,
        timeout=timedelta(seconds=120),
    )
    try:
        # Multiple rows, tails crossing radix tiles, duplicates at splitters and
        # floats with the same top 24 bits. Include an entirely empty shard.
        width = 4099
        x = torch.arange(width, device=device)
        narrow = (0x3F800000 + (x * 53) % 127).int().view(torch.float32)
        values = torch.stack(
            (
                narrow,
                torch.where(x % 5 == 0, -narrow, narrow),
                torch.ones_like(narrow),
                narrow.clone(),
                narrow.clone(),
                narrow.clone(),
            )
        )
        valid = (x % 11 != 0).expand_as(values).clone()
        valid[3].zero_()
        values[4, 5] = torch.nan
        values[5, 5] = -torch.inf
        values.masked_fill_(~valid, torch.nan)
        stats = [StatOpConfig(op="quantile", q=q) for q in (0.0, 0.5, 0.99, 1.0)]
        stats.extend((StatOpConfig(op="gini"), StatOpConfig(op="min_median_ratio")))
        for bounds in (
            [0, 0, *[width * i // (peers - 1) for i in range(1, peers)]],
            [width * i // peers for i in range(peers + 1)],
        ):
            part = slice(bounds[rank], bounds[rank + 1])
            for data, mask in ((values, valid), (values[:, :1], valid[:, :1])):
                local = data[:, part]
                result = build_order_histogram(
                    local,
                    token_mask=mask[:, part],
                    per_sequence=True,
                    group=dist.group.WORLD,
                )
                assert result.keys.shape == (
                    len(data),
                    data.size(1) * (rank + 1) // peers - data.size(1) * rank // peers,
                )
                for stat in stats:
                    actual = result.compute(stat)
                    for i, (row, keep) in enumerate(zip(data, mask, strict=True)):
                        if not keep.any():
                            expected = {
                                "gini": 0.0,
                                "quantile": float("nan"),
                                "min_median_ratio": float("inf"),
                            }[stat.op]
                            reference = actual.new_tensor(expected)
                        else:
                            samples = row[keep].double()
                            reference = apply_stat_op(
                                samples,
                                AxisSpec(),
                                StatOpConfig(op=stat.op, q=stat.q, use_allgather=True),
                            )
                        torch.testing.assert_close(
                            actual[i], reference, rtol=1e-12, atol=1e-14, equal_nan=True
                        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_radix_order_exact_with_unequal_and_empty_shards(tmp_path, device):
    peers = 3
    if device == "cuda" and (
        torch.cuda.device_count() < peers or not dist.is_nccl_available()
    ):
        pytest.skip("requires three CUDA devices and NCCL")
    if device == "cpu" and not dist.is_gloo_available():
        pytest.skip("requires Gloo")
    mp.spawn(_check, args=(str(tmp_path / "rendezvous"), device, peers), nprocs=peers)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_radix_sort_all_four_bytes_and_block_tails():
    from torchtitan.callbacks.metrics.utils.radix_kernels import sort_fp32_keys

    generator = torch.Generator(device="cuda").manual_seed(42)
    info = torch.iinfo(torch.int32)
    for width in (1, 1023, 1024, 1025, 32769):
        keys = torch.randint(
            info.min,
            info.max,
            (3, width),
            generator=generator,
            dtype=torch.int32,
            device="cuda",
        )
        keys[:, ::7] = info.max
        keys[0, 0] = info.min
        expected = keys.sort(-1).values
        scratch = torch.empty_like(keys) if width >= 1025 else None
        torch.testing.assert_close(
            sort_fp32_keys(keys, scratch=scratch), expected, rtol=0, atol=0
        )
