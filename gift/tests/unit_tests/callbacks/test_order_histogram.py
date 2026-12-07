from collections import Counter
from dataclasses import replace
from functools import cache
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from torchtitan.callbacks.metrics import order_histogram, stats
from torchtitan.callbacks.metrics.reducers import ParallelReducer
from torchtitan.callbacks.metrics.sample import Sample
from torchtitan.callbacks.metrics.stats import apply_stat_op
from torchtitan.callbacks.metrics.utils import bit_histogram, radix_order
from torchtitan.config.configurable import to_plain
from torchtitan.config.decode import decode
from torchtitan.config.errors import ConfigSchemaError
from torchtitan.config.schema.callbacks.metrics.sample import (
    AxisSpec,
    MetricConfig,
    StatOpConfig,
    StatOpName,
)


@pytest.mark.parametrize("masked", [False, True])
def test_local_order_metrics_share_histogram_by_input(monkeypatch, masked):
    value = torch.tensor([[[-3, 1], [4, -6], [2, 8]]], dtype=torch.bfloat16)
    mask = torch.tensor([[True, False, True]]) if masked else None
    order = [
        StatOpConfig(op="gini"),
        StatOpConfig(op="quantile", q=0.9),
        StatOpConfig(op="min_median_ratio"),
    ]
    absolute = StatOpConfig(op="abs")
    metrics = [
        MetricConfig(
            name=f"{apply_abs}_{stat.op}",
            pipeline=[absolute, stat] if apply_abs else [stat],
        )
        for apply_abs in (False, True)
        for stat in order
    ]
    reducer = ParallelReducer(SimpleNamespace(get_optional_mesh=lambda _: None))
    sample = Sample(
        name="activation",
        value=value,
        metrics=metrics,
        token_mask=mask,
        token_batch_dim=0 if masked else None,
        num_valid_tokens=2 if masked else None,
    )
    expected = [
        stats.MetricPipeline(
            metric,
            reducer,
            token_mask=sample.token_mask,
            token_batch_dim=sample.token_batch_dim,
            num_valid_tokens=sample.num_valid_tokens,
        ).compute_stats(value, sample.axes, accumulate=True)
        for metric in metrics
    ]
    builds = []
    build = stats.build_order_histogram

    def count_builds(*args, **kwargs):
        builds.append(args[0].dtype)
        return build(*args, **kwargs)

    monkeypatch.setattr(stats, "build_order_histogram", count_builds)
    actual, _, _ = stats.compute_sample_stats(sample, reducer=reducer, accumulate=True)
    assert builds == [value.dtype] * 2
    for index, reference in enumerate(expected):
        assert reference is not None
        torch.testing.assert_close(actual[index].value, reference.value, rtol=0, atol=0)
        assert actual[index].pending == reference.pending


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("absolute", [False, True])
def test_sequence_metrics_share_one_short_local_sort(masked, absolute):
    value = torch.arange(-16, 16, dtype=torch.bfloat16).reshape(2, 4, 4)
    mask = torch.tensor([[False] * 4, [True, False, True, True]]) if masked else None
    axes = AxisSpec(names=("batch", "sequence", "hidden"))
    metrics = [
        MetricConfig(
            name=op,
            pipeline=[
                *([StatOpConfig(op="abs")] if absolute else []),
                StatOpConfig(op=op, dim="sequence"),
                StatOpConfig(op="mean"),
            ],
        )
        for op in ("gini", "quantile", "min_median_ratio")
    ]
    sample = Sample(
        name="activation",
        value=value,
        axes=axes,
        metrics=metrics,
        token_mask=mask,
        token_batch_dim=0 if masked else None,
        num_valid_tokens=int(mask.sum()) if masked else None,
    )
    reducer = ParallelReducer(SimpleNamespace(get_optional_mesh=lambda _: None))
    with patch.object(radix_order, "_sort_keys", wraps=radix_order._sort_keys) as sort:
        actual, _, _ = stats.compute_sample_stats(
            sample, reducer=reducer, accumulate=True
        )
    assert sort.call_count == 1
    for i, metric in enumerate(metrics):
        reference = replace(metric.pipeline[-2], dim=0, use_allgather=True)
        rows = [value[1, mask[1]]] if masked else list(value)
        results = [
            apply_stat_op(
                row.double().abs() if absolute else row.double(), AxisSpec(), reference
            )
            for row in rows
        ]
        torch.testing.assert_close(actual[i].value, torch.stack(results).mean().float())


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
    ],
)
def test_raw_fp8_order_metrics_with_padding(dtype):
    metrics = [
        MetricConfig(name=op, pipeline=[StatOpConfig(op=op)])
        for op in ("gini", "quantile", "min_median_ratio")
    ]
    value = torch.tensor([[1.0, 2.0, float("nan"), 4.0]]).to(dtype)
    mask = torch.tensor([[True, True, False, True]])
    sample = Sample(
        name="input",
        value=value,
        metrics=metrics,
        token_mask=mask,
        token_batch_dim=0,
        num_valid_tokens=3,
    )
    reducer = ParallelReducer(SimpleNamespace(get_optional_mesh=lambda _: None))
    actual, _, _ = stats.compute_sample_stats(sample, reducer=reducer, accumulate=True)
    for i, metric in enumerate(metrics):
        reference = apply_stat_op(
            value.float()[mask],
            AxisSpec(),
            replace(metric.pipeline[0], use_allgather=True),
        )
        torch.testing.assert_close(actual[i].value, reference)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_partitioned_exact_counts_match_single_histogram(dtype, device):
    value = torch.zeros((3, 2**17 + 1), device=device, dtype=dtype)
    value[:, :5] = value.new_tensor([-2, -0.0, float("inf"), float("nan"), 4])
    codes = value.T.view(torch.int16)
    mask = torch.tensor([[True, False, True]], device=device).expand(codes.shape)
    partitions = torch.zeros(
        (bit_histogram._EXACT_COUNT_PARTITIONS, 2**16),
        device=device,
        dtype=torch.int32,
    )
    if device == "cuda":
        counts = order_histogram.build_order_histogram(value.T, token_mask=mask).counts
    else:
        bit_histogram._accumulate_exact(
            partitions.flatten(), codes, mask, partitioned=True
        )
        counts = partitions.sum(dim=0, dtype=torch.int64)
    expected = counts.new_zeros(counts.shape)
    bit_histogram._accumulate_exact(expected, codes, mask)
    torch.testing.assert_close(counts, expected, rtol=0, atol=0)


def test_gini_constant_fp16_agrees_with_exact_histogram():
    value = torch.ones(1024, dtype=torch.float16)
    for gather in (True, False):
        stat = StatOpConfig(op="gini", use_allgather=gather)
        assert apply_stat_op(value, AxisSpec(), stat).item() == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("offset", [0, -10])
def test_exact_order_histogram_matches_full_tensor(monkeypatch, dtype, offset):
    monkeypatch.setattr(
        bit_histogram, "_histogram_block_elements", lambda *args, **kwargs: 5
    )
    value = torch.tensor([[-1, 5, 5, 6, 6, 9], [2, 4, 6, 8, 12, 7]], dtype=dtype).T
    value = value + offset
    histogram = order_histogram.build_order_histogram(value)
    assert histogram.counts.dtype == torch.int64
    assert histogram.counts.sum().item() == value.numel()
    for stat in (
        StatOpConfig(op="quantile", q=0.8),
        StatOpConfig(op="min_median_ratio"),
        StatOpConfig(op="gini"),
    ):
        expected = apply_stat_op(
            value.double(), AxisSpec(), replace(stat, use_allgather=True)
        )
        actual = apply_stat_op(value, AxisSpec(), stat)
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(("deterministic", "expected"), [(False, 58), (True, 22)])
def test_histogram_block_size_accounts_for_workspace(
    monkeypatch, deterministic, expected
):
    monkeypatch.setattr(bit_histogram, "_WORKSPACE_BUDGET_BYTES", 4096)
    monkeypatch.setattr(bit_histogram, "_WORKSPACE_RESERVE_BYTES", 1024)
    monkeypatch.setattr(
        torch, "are_deterministic_algorithms_enabled", lambda: deterministic
    )
    device = torch.device("cuda")

    assert bit_histogram._histogram_block_elements(device, num_bins=4) == expected

    with pytest.raises(ValueError, match="workspace"):
        bit_histogram._histogram_block_elements(device, num_bins=48)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_histogram_quantile_rank_above_fp32_integer_range(device):
    counts = torch.tensor([2**24 + 1, 1], dtype=torch.int64, device=device)
    values = torch.tensor([0, 1], dtype=torch.float64, device=device)
    histogram = bit_histogram.OrderHistogram(
        counts,
        counts * values,
        values=values,
    )
    numel = 2**24 + 2
    q = (numel - 1.5) / (numel - 1)
    stat = StatOpConfig(op="quantile", q=q)
    assert histogram.compute(stat).item() == pytest.approx(0.5, rel=0, abs=1e-12)


def test_histogram_finalizers_reuse_graphs_for_shapes_bins_and_quantiles(monkeypatch):
    graphs = Counter()
    native_compile = torch.compile

    def counted_compile(function, **options):
        def backend(graph, _inputs):
            graphs[function.__name__] += 1
            return graph.forward

        return native_compile(function, backend=backend, **options)

    monkeypatch.setattr(torch, "compile", counted_compile)
    monkeypatch.setattr(
        bit_histogram,
        "compile_kernel",
        cache(bit_histogram.compile_kernel.__wrapped__),
    )

    def check(shape, num_bins, q):
        counts = torch.ones((*shape, num_bins), dtype=torch.int64)
        values = torch.arange(1, num_bins + 1, dtype=torch.float64)
        histogram = bit_histogram.OrderHistogram(counts, counts * values, values)
        cumulative = counts.cumsum(-1)
        for op in ("gini", "quantile", "min_median_ratio"):
            stat = StatOpConfig(op=op, q=q if op == "quantile" else None)
            actual = histogram._compute(stat, cumulative, compile_kernels=True)
            torch.testing.assert_close(actual, histogram._compute(stat, cumulative))

    check((), 17, 0.75)
    check((2, 3), 17, 0.75)
    warmed = graphs.copy()
    check((), 17, 0.99)
    check((3, 4), 17, 0.999)
    assert graphs == warmed
    assert graphs["_rank_metrics"] <= 4
    assert graphs["_gini"] <= 3


@pytest.mark.parametrize("partitioned", [False, True])
def test_histogram_chunk_lengths_reuse_graphs_and_enforce_limit(
    monkeypatch, partitioned
):
    compiled_graphs = 0
    native_compile = torch.compile

    def counted_compile(function, **options):
        def backend(graph, _inputs):
            nonlocal compiled_graphs
            compiled_graphs += 1
            return graph.forward

        return native_compile(function, backend=backend, **options)

    monkeypatch.setattr(torch, "compile", counted_compile)
    accumulate = bit_histogram.compile_kernel.__wrapped__(
        bit_histogram._accumulate_exact
    )

    def check(length, mask=None):
        codes = torch.arange(3 * length, dtype=torch.int16).reshape(3, length)
        if partitioned:
            counts = torch.zeros(
                bit_histogram._EXACT_COUNT_PARTITIONS * 2**16, dtype=torch.int32
            )
        else:
            counts = torch.zeros((3, 2**16), dtype=torch.int64)
        accumulate(counts, codes, mask, partitioned=partitioned)
        assert counts.sum() == 3 * length

    try:
        with torch._dynamo.config.patch(recompile_limit=2):
            for length in (11, 1, 37, 1024, 1, 2048):
                check(length)
            assert compiled_graphs == 2
            with pytest.raises(torch._dynamo.exc.FailOnRecompileLimitHit):
                check(11, torch.ones((3, 11), dtype=torch.bool))
    finally:
        torch._dynamo.reset()


def test_sequence_histograms_tile_independent_features(monkeypatch):
    # At most two output histograms fit in a tile. Sequence is an interior
    # dimension, so flattening this input would also mix unrelated features.
    num_bins = 65536
    monkeypatch.setattr(bit_histogram, "_WORKSPACE_RESERVE_BYTES", 0)
    monkeypatch.setattr(bit_histogram, "_WORKSPACE_BUDGET_BYTES", 2 * 2 * 64 * num_bins)
    shape = (2, 7, 3)
    values = (torch.arange(42).reshape(shape) % 13 - 2).to(torch.float16)
    values[0, 0, 0] = torch.nan
    values[1, 0, 1] = torch.inf
    mask = torch.tensor(
        [[1, 0, 1, 1, 0, 1, 1], [1, 1, 0, 1, 1, 0, 0]], dtype=torch.bool
    )
    values.masked_fill_(~mask[..., None], torch.nan)
    stats = tuple(
        StatOpConfig(op=op, dim="sequence")
        for op in ("gini", "min_median_ratio", "quantile")
    )
    buffers = []

    def record_collective(part, *, group):
        buffers.append(part.numel())

    cumulative_sizes = []
    cumsum = torch.Tensor.cumsum

    def record_cumsum(counts, dim):
        cumulative_sizes.append(counts.numel())
        return cumsum(counts, dim)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cumsum", record_cumsum)
        patch.setattr(torch.distributed, "all_reduce", record_collective)
        results = order_histogram.sequence_histogram_stats(
            values, 1, stats, token_mask=mask[..., None], group=object()
        )
    # Each tile computes the prefix counts once for the three metrics.
    assert cumulative_sizes == buffers
    assert max(buffers) <= 2 * num_bins
    assert len(buffers) > 1
    for result, stat in zip(results, stats, strict=True):
        expected = torch.stack(
            [
                torch.stack(
                    [
                        order_histogram.build_order_histogram(channel).compute(stat)
                        for channel in row[valid].T
                    ]
                )
                for row, valid in zip(values, mask, strict=True)
            ]
        )
        torch.testing.assert_close(result, expected, equal_nan=True)


@pytest.mark.parametrize("shape", [(3, 5, 4), (7,), (), (4, 0, 3)])
def test_bounded_slices_cover_strided_values_once(shape):
    # Transposing the capture makes logical tiles non-contiguous in storage.
    seen = torch.zeros(tuple(reversed(shape)), dtype=torch.int32)
    seen = seen.permute(tuple(reversed(range(len(shape)))))
    for tile in bit_histogram.bounded_slices(seen.shape, max_elements=3):
        assert 0 < seen[tile].numel() <= 3
        seen[tile].add_(1)
    torch.testing.assert_close(seen, torch.ones_like(seen))


def test_histogram_skips_padding_in_each_block(monkeypatch):
    monkeypatch.setattr(
        bit_histogram, "_histogram_block_elements", lambda *args, **kwargs: 5
    )
    values = torch.arange(24, dtype=torch.bfloat16).view(2, 4, 3).transpose(1, 2)
    mask = torch.tensor([[True, False, True], [False, True, False]]).unsqueeze(-1)
    values.masked_fill_(~mask, torch.nan)

    expected = order_histogram.build_order_histogram(values.masked_select(mask))

    def reject_masked_select(*args, **kwargs):
        raise AssertionError("histogram blocks must have a fixed number of elements")

    monkeypatch.setattr(torch.Tensor, "masked_select", reject_masked_select)
    actual = order_histogram.build_order_histogram(values, token_mask=mask)
    torch.testing.assert_close(actual.counts, expected.counts)
    torch.testing.assert_close(actual.sums, expected.sums)
    torch.testing.assert_close(actual.values, expected.values, equal_nan=True)
    assert actual.counts.sum().item() == 12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_accumulators_match_eager_on_finite_and_masked_chunks(monkeypatch, dtype):
    monkeypatch.setattr(
        bit_histogram, "_histogram_block_elements", lambda *args, **kwargs: 11
    )
    values = (torch.arange(42).reshape(2, 7, 3) % 17 - 4).to(dtype).transpose(1, 2)
    valid = torch.tensor([[1, 0, 1], [1, 1, 0]], dtype=torch.bool)[..., None]
    stats = (
        StatOpConfig(op="gini"),
        StatOpConfig(op="quantile", q=0.99),
        StatOpConfig(op="min_median_ratio"),
    )
    for per_sequence in (False, True):
        for mask in (None, valid):
            block_values = (
                values if mask is None else values.masked_fill(~mask, torch.nan)
            )
            expected = order_histogram.build_order_histogram(
                block_values, token_mask=mask, per_sequence=per_sequence
            )
            actual = order_histogram.build_order_histogram(
                block_values.cuda(),
                token_mask=mask.cuda() if mask is not None else None,
                per_sequence=per_sequence,
            )
            assert type(actual) is type(expected)
            if isinstance(expected, bit_histogram.OrderHistogram):
                torch.testing.assert_close(
                    actual.counts.cpu(), expected.counts, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    actual.sums.cpu(), expected.sums, equal_nan=True
                )
            else:
                torch.testing.assert_close(
                    actual.keys.cpu(), expected.keys, rtol=0, atol=0
                )
            for stat in stats:
                torch.testing.assert_close(
                    actual.compute(stat).cpu(), expected.compute(stat), equal_nan=True
                )


def test_allgather_config():
    order_ops = {"gini", "min_median_ratio", "quantile"}
    metric = decode(
        MetricConfig,
        {"name": "test", "pipeline": [{"op": op.value} for op in StatOpName]},
    )
    saved = to_plain(metric)
    assert decode(MetricConfig, saved) == metric
    for stat, entry in zip(metric.pipeline, saved["pipeline"], strict=True):
        assert stat.uses_order_histogram == (stat.op in order_ops)
        if stat.op in order_ops:
            assert entry["use_allgather"] is False
            for enabled in (True, False):
                configured = decode(
                    StatOpConfig, {"op": stat.op, "use_allgather": enabled}
                )
                assert configured.uses_order_histogram == (not enabled)
                assert to_plain(configured)["use_allgather"] is enabled
        else:
            assert "use_allgather" not in entry
            for enabled in (True, False):
                with pytest.raises(ConfigSchemaError, match="use_allgather"):
                    decode(StatOpConfig, {"op": stat.op, "use_allgather": enabled})
    with pytest.raises(ValueError, match="use_allgather"):
        StatOpConfig(op="gini", use_allgather="false")
    with pytest.raises(TypeError, match="histogram_bins"):
        StatOpConfig(op="gini", histogram_bins=2048)
