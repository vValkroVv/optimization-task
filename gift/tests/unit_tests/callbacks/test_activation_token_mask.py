from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from torchtitan.callbacks.metrics.reducers import (
    finalize_pending_reductions,
    ParallelReducer,
)
from torchtitan.callbacks.sources.modelling_source import ModellingSource
from torchtitan.callbacks.metrics.stats import apply_post_stats
from torchtitan.config.schema.callbacks.metrics.sample import (
    MetricConfig,
    MetricStepConfig,
    ReduceConfig,
    ReduceStageConfig,
    StatOpConfig,
)
from torchtitan.distributed import ParallelDims
from torchtitan.protocols.batch import (
    BatchMetadata,
    microbatch_metadata_scope,
    sequence_chunk_scope,
    SequenceShard,
)


def _source(dims, *, metrics=None):
    source = ModellingSource(
        ModellingSource.Config(
            metrics=metrics
            or [
                MetricConfig(
                    name="mean",
                    pipeline=[StatOpConfig(op="mean")],
                    reduce=ReduceConfig(group="loss", op="mean"),
                ),
                MetricConfig(
                    name="norm_mean",
                    pipeline=[StatOpConfig(op="norm", dim=-1), StatOpConfig(op="mean")],
                    reduce=ReduceConfig(group="loss", op="mean"),
                ),
                MetricConfig(
                    name="amax",
                    pipeline=[StatOpConfig(op="abs_max")],
                    reduce=ReduceConfig(group="loss", op="max"),
                ),
                MetricConfig(
                    name="p100",
                    pipeline=[StatOpConfig(op="quantile", q=1)],
                    reduce=ReduceConfig(group="loss", op="max"),
                ),
                MetricConfig(
                    name="p100_full",
                    pipeline=[StatOpConfig(op="quantile", q=1)],
                    reduce=ReduceConfig(group="loss", op="max"),
                ),
            ]
        )
    )
    source.reducer = ParallelReducer(dims)
    source.active = True
    return source


def _metadata(mask, *, sequence_shard=None, cp_full_token_mask=None):
    local_mask = mask
    count_mask = mask
    if sequence_shard is not None:
        start = sequence_shard.offset
        local_mask = cp_full_token_mask[:, start : start + sequence_shard.length]
        count_mask = cp_full_token_mask.reshape(-1, sequence_shard.length)
    return BatchMetadata(
        token_mask=local_mask,
        sequence_shape=tuple(mask.shape),
        sequence_shard=sequence_shard,
        cp_full_token_mask=cp_full_token_mask,
        num_valid_tokens=int(mask.sum()),
        token_count_mask=count_mask,
    )


def _record(source, value, metadata, *, chunk=None):
    with (
        microbatch_metadata_scope(metadata),
        sequence_chunk_scope(*chunk, metadata=metadata)
        if chunk is not None
        else nullcontext(),
    ):
        source._capture(
            nn.Identity(), "module", value, role="output", metadata=metadata
        )


def _assert_records(source, expected):
    source._flush_captures()
    records = apply_post_stats(
        finalize_pending_reductions(source.drain(), source.reducer)
    )
    actual = {record.name: record.value for record in records}
    for metric, value in expected.items():
        torch.testing.assert_close(
            actual[f"activations_{metric}/module_output.0"].cpu(), torch.tensor(value)
        )


def _masked_pipeline_source(dims):
    return _source(
        dims,
        metrics=[
            MetricConfig(
                name=name,
                pipeline=steps,
                reduce=ReduceConfig(group=("loss",), op="mean"),
            )
            for name, steps in (
                ("mean", [StatOpConfig(op="mean")]),
                ("zeros", [StatOpConfig(op="zero_ratio")]),
                ("relative", [StatOpConfig(op="actrel", threshold=1.0)]),
                (
                    "relative_by_row",
                    [
                        StatOpConfig(op="abs"),
                        StatOpConfig(op="actrel", dim="hidden", threshold=1.0),
                        StatOpConfig(op="mean", dim="sequence"),
                        StatOpConfig(op="mean"),
                    ],
                ),
                (
                    "rows",
                    [StatOpConfig(op="mean", dim="sequence"), StatOpConfig(op="mean")],
                ),
                (
                    "columns",
                    [StatOpConfig(op="mean", dim="batch"), StatOpConfig(op="mean")],
                ),
            )
        ],
    )


def test_mask_applies_before_reducing_sequence():
    source = _masked_pipeline_source(SimpleNamespace(get_optional_mesh=lambda _: None))
    mask = torch.tensor([[True, False], [False, False]])
    value = torch.tensor([[2.0, 98.0], [98.0, 98.0]])
    _record(source, value.unsqueeze(-1), _metadata(mask))
    _assert_records(
        source,
        {
            "mean": 2.0,
            "zeros": 0.0,
            "relative": 0.0,
            "relative_by_row": 0.0,
            "rows": 2.0,
            "columns": 2.0,
        },
    )


def test_masked_batch_axis_requires_a_supported_statistic():
    source = _source(
        SimpleNamespace(get_optional_mesh=lambda _: None),
        metrics=[
            MetricConfig(
                name="median_by_column",
                pipeline=[StatOpConfig(op="quantile", dim="batch")],
                reduce=ReduceConfig(group="loss", op="mean"),
            )
        ],
    )
    with pytest.raises(ValueError, match="quantile.*masked batch or sequence"):
        _record(
            source,
            torch.tensor([[[2.0], [98.0]]]),
            _metadata(torch.tensor([[True, False]])),
        )


def test_activation_mask_filters_padding_before_local_stats():
    source = _source(SimpleNamespace(get_optional_mesh=lambda _: None))
    for data, mask in (
        ([[10, 100, 100], [100, 100, 100]], [[True, False, False], [False] * 3]),
        ([[1, 100, 3], [5, 100, 100]], [[True, False, True], [True, False, False]]),
        ([[100, 100, 100], [100, 100, 100]], [[False] * 3, [False] * 3]),
    ):
        _record(
            source,
            torch.tensor(data, dtype=torch.bfloat16).unsqueeze(-1),
            _metadata(torch.tensor(mask)),
        )
    _assert_records(
        source,
        {
            "mean": 19 / 4,
            "norm_mean": 19 / 4,
            "amax": 10.0,
            "p100": 10.0,
            "p100_full": 10.0,
        },
    )


def test_activation_mask_uses_sequence_chunk_for_multiple_rows():
    source = _source(SimpleNamespace(get_optional_mesh=lambda _: None))
    values = torch.tensor([[2, 100], [100, 6]], dtype=torch.bfloat16).unsqueeze(-1)
    metadata = _metadata(
        torch.tensor([[False, True, False, True], [True, False, True, True]])
    )
    _record(source, values, metadata, chunk=(1, 3))
    _assert_records(
        source,
        {"mean": 4.0, "norm_mean": 4.0, "amax": 6.0, "p100": 6.0, "p100_full": 6.0},
    )


def _check_activation_mask_cp_dp(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        dims = ParallelDims(
            dp_replicate=1, dp_shard=2, cp=2, tp=1, pp=1, ep=1, world_size=4
        )
        with patch("torchtitan.distributed.parallel_dims.device_type", "cpu"):
            dims.build_mesh()
        source = _source(dims)
        cp_rank = dims.get_mesh("cp").get_local_rank()
        dp_rank = dims.get_mesh("batch").get_local_rank()
        data = (
            (
                ([1, 100, 3, 100, 100, 100], [True, False, True, False, False, False]),
                ([100] * 6, [False] * 6),
            ),
            (
                ([9, 11, 100, 13, 15, 100], [True, True, False, True, True, False]),
                ([17, 18, 19, 20, 21, 22], [True] * 6),
            ),
        )
        local = slice(cp_rank * 3, (cp_rank + 1) * 3)
        for values, mask in data[dp_rank]:
            width = 6 if all(mask) else 5
            shard = SequenceShard(cp_rank * 3, 3, min(3, width - cp_rank * 3))
            full = torch.tensor([mask])
            metadata = (
                BatchMetadata(sequence_shape=(1, width), sequence_shard=shard)
                if all(mask)
                else _metadata(
                    full[:, :width], sequence_shard=shard, cp_full_token_mask=full
                )
            )
            _record(
                source,
                torch.tensor(values[local], dtype=torch.bfloat16).view(1, 3, 1),
                metadata,
            )
        _assert_records(
            source,
            {
                "mean": 169 / 12,
                "norm_mean": 169 / 12,
                "amax": 22.0,
                "p100": 22.0,
                "p100_full": 22.0,
            },
        )

        values = torch.tensor([[[2 + 4 * cp_rank], [100]]], dtype=torch.bfloat16)
        full = torch.tensor([[False, True, False, False, True, False]])
        metadata = _metadata(
            full[:, :5],
            sequence_shard=SequenceShard(cp_rank * 3, 3, 3 - cp_rank),
            cp_full_token_mask=full,
        )
        _record(source, values, metadata, chunk=(1, 3))
        _assert_records(
            source,
            {"mean": 4.0, "norm_mean": 4.0, "amax": 6.0, "p100": 6.0, "p100_full": 6.0},
        )

        source = _masked_pipeline_source(dims)
        # Each CP shard crosses a row boundary. DP replicas have one and
        # three valid tokens, respectively, in equally sized captures.
        mask = torch.tensor(
            [[True, False, False], [False, False, False], [False, False, False]]
            if dp_rank == 0
            else [[False, True, False], [False, True, True], [False, False, False]]
        )
        values = torch.full(mask.shape, torch.nan)
        values[mask] = torch.tensor([0.0] if dp_rank == 0 else [1.0, 1.0, 4.0])
        padded_mask = torch.nn.functional.pad(mask.reshape(1, -1), (0, 1))
        padded_values = torch.nn.functional.pad(values.reshape(1, -1), (0, 1))
        local = slice(cp_rank * 5, (cp_rank + 1) * 5)
        metadata = _metadata(
            mask,
            sequence_shard=SequenceShard(cp_rank * 5, 5, 5 - cp_rank),
            cp_full_token_mask=padded_mask,
        )
        local_values = padded_values[:, local].unsqueeze(-1).expand(-1, -1, 2)
        _record(source, local_values, metadata)
        _assert_records(
            source,
            {
                "mean": 1.5,
                "zeros": 0.25,
                "relative": 0.25,
                "relative_by_row": (0 + 0 + 0.5) / 3,
                "rows": (0 + 1 + 2.5) / 3,
                "columns": (0 + 1 + 4) / 3,
            },
        )
        _record(source, local_values, metadata)
        second = torch.zeros_like(mask)
        second[-1, -1] = dp_rank == 0
        _record(
            source,
            torch.full_like(local_values, 2.0),
            _metadata(
                second,
                sequence_shard=metadata.sequence_shard,
                cp_full_token_mask=torch.nn.functional.pad(
                    second.reshape(1, -1), (0, 1)
                ),
            ),
        )
        _assert_records(
            source,
            {
                "mean": 8 / 5,
                "zeros": 1 / 5,
                "relative": 1 / 5,
                "relative_by_row": (0 + 0 + 0.5 + 0) / 4,
                "rows": (0 + 1 + 2.5 + 2) / 4,
                "columns": (0 + 1 + 4 + 2) / 4,
            },
        )

        source = _source(
            dims,
            metrics=[
                MetricConfig(
                    name="mean_over_axes",
                    pipeline=[
                        StatOpConfig(op="mean", dim=("batch", "sequence", "hidden"))
                    ],
                    reduce=ReduceConfig(group="loss", op="mean"),
                )
            ],
        )
        _record(source, local_values, metadata)
        _assert_records(source, {"mean_over_axes": 1.5})
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_activation_mask_reduces_valid_sum_and_count_over_cp_and_dp(tmp_path):
    mp.spawn(
        _check_activation_mask_cp_dp,
        args=(str(tmp_path / "rendezvous"),),
        nprocs=4,
        join=True,
    )


def _check_token_loss_means(rank, path, cp_degree, device):
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=f"file://{path}",
        rank=rank,
        world_size=2 * cp_degree,
        timeout=timedelta(seconds=30),
    )
    try:
        dims = ParallelDims(
            dp_replicate=2,
            dp_shard=1,
            cp=cp_degree,
            pp=1,
            tp=1,
            ep=1,
            world_size=2 * cp_degree,
        )
        with patch("torchtitan.distributed.parallel_dims.device_type", device):
            dims.build_mesh()
        dp = dims.get_mesh("batch").get_local_rank()
        cp = rank % cp_degree
        width = 4 // cp_degree
        local = slice(cp * width, (cp + 1) * width)
        shard = SequenceShard(cp * width, width, width) if cp_degree > 1 else None

        def record(source, values, valid):
            mask = torch.arange(4, device=device).view(1, 4) < valid
            metadata = (
                BatchMetadata(sequence_shape=(1, 4), sequence_shard=shard)
                if valid == 4
                else _metadata(
                    mask,
                    sequence_shard=shard,
                    cp_full_token_mask=mask if shard else None,
                )
            )
            value = torch.tensor(values, device=device).view(1, 4, -1).expand(-1, -1, 2)
            _record(
                source,
                value.masked_fill(~mask.unsqueeze(-1), torch.nan)[:, local],
                metadata,
            )

        loss = ReduceConfig(group="loss", op="mean")
        stage = MetricStepConfig(
            kind="reduce", reduce=ReduceStageConfig(group="loss", op="mean")
        )

        def interleaved(name, first, last):
            return MetricConfig(
                name=name,
                steps=[
                    MetricStepConfig(kind="stat", stat=first),
                    stage,
                    MetricStepConfig(kind="stat", stat=last),
                ],
            )

        mean = StatOpConfig(op="mean")
        mean_all = StatOpConfig(op="mean", dim=("batch", "sequence", "hidden"))
        metrics = [
            MetricConfig(name="mean", pipeline=[mean], reduce=loss),
            MetricConfig(name="all_axes", pipeline=[mean_all], reduce=loss),
            interleaved("scalar", mean, mean),
            interleaved("all_axes_post", mean_all, mean),
            interleaved(
                "features",
                StatOpConfig(op="mean", dim=(0, 1)),
                StatOpConfig(op="mean", dim="hidden"),
            ),
        ]
        source = _source(dims, metrics=metrics)
        record(source, [4.0 * dp] * 4, 4 if dp else 1)
        record(source, [2.0] * 4, 0 if dp else 1)
        for _ in range(30):
            record(source, [3.0] * 4, 4)
        assert all(
            len(accum.weighted_results) == 1 for accum in source._capture_accum.values()
        )
        _assert_records(source, {metric.name: 3.0 for metric in metrics})

        metrics = [
            MetricConfig(name=name, pipeline=[StatOpConfig(op=name)], reduce=loss)
            for name in ("rms", "std", "quantile")
        ]

        metrics.append(
            interleaved("post", StatOpConfig(op="quantile"), StatOpConfig(op="abs"))
        )
        source = _source(dims, metrics=metrics)
        for valid, values in (
            (0, [99.0] * 4),
            (2 if dp else 0, [2.0, 6.0, 99.0, 99.0]),
        ):
            record(source, values, valid)
        _assert_records(
            source, {"rms": 20**0.5, "std": 2.0, "quantile": 4.0, "post": 4.0}
        )
        record(source, [99.0] * 4, 0)
        _assert_records(source, {metric.name: 0.0 for metric in metrics})
        record(source, [4.0 * dp] * 4, 3 if dp else 1)
        _assert_records(source, {"rms": 2.0, "std": 0.0, "quantile": 2.0, "post": 2.0})

        source = _source(
            dims,
            metrics=[
                interleaved(
                    "feature_max",
                    StatOpConfig(op="mean", dim=(-2, -3)),
                    StatOpConfig(op="max", dim="hidden"),
                ),
            ],
        )
        record(source, [[9.0, 5.0] if dp else [1.0, -3.0]] * 4, 3 if dp else 1)
        _assert_records(source, {"feature_max": 7.0})

        for dim in ("hidden", "batch"):
            source = _source(
                dims,
                metrics=[
                    interleaved(
                        "by_position",
                        StatOpConfig(op="mean", dim=dim),
                        StatOpConfig(op="mean"),
                    ),
                ],
            )
            with pytest.raises(
                ValueError, match="reduce padded batch and sequence axes"
            ):
                record(source, [4.0 * dp] * 4, 1 if dp else 4)
            record(source, [4.0 * dp] * 4, 4)
            _assert_records(source, {"by_position": 2.0})
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("cp_degree,device", [(1, "cpu"), (2, "cpu"), (2, "cuda")])
def test_token_loss_mean_plans(tmp_path, cp_degree, device):
    if device == "cpu" and not dist.is_gloo_available():
        pytest.skip("requires Gloo")
    if device == "cuda" and (
        not dist.is_nccl_available() or torch.cuda.device_count() < 4
    ):
        pytest.skip("CP2 × DP2 requires NCCL and four GPUs")
    mp.spawn(
        _check_token_loss_means,
        args=(str(tmp_path / "rendezvous"), cp_degree, device),
        nprocs=2 * cp_degree,
    )
