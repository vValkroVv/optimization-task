from datetime import timedelta
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchtitan.callbacks.metrics.reducers import (
    finalize_pending_reductions,
    ParallelReducer,
)
from torchtitan.callbacks.metrics.sample import CPShard, Sample
from torchtitan.callbacks.metrics.stats import apply_stat_op
from torchtitan.callbacks.sources.base import MonitorSource
from torchtitan.config.schema.callbacks.metrics.sample import (
    AxisSpec,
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


def _check_cp_order_metrics(rank, rendezvous, device):
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        dims = ParallelDims(
            dp_replicate=1, dp_shard=1, cp=2, tp=1, pp=1, ep=1, world_size=2
        )
        with patch("torchtitan.distributed.parallel_dims.device_type", device):
            dims.build_mesh()
        source = MonitorSource(MonitorSource.Config())
        source.active = True
        source.reducer = ParallelReducer(dims)
        activation = torch.tensor([[-2.0, 4.0, 8.0, 16.0, 32.0, 1024.0]], device=device)
        full = activation[:, :5]
        metadata = BatchMetadata(
            sequence_shape=(1, 5),
            sequence_shard=SequenceShard(
                offset=rank * 3, length=3, valid_length=3 - rank
            ),
        )
        quantile = StatOpConfig(use_allgather=True, op="quantile", q=0.99)
        gini = StatOpConfig(use_allgather=True, op="gini")
        ratio = StatOpConfig(use_allgather=True, op="min_median_ratio")
        sample = Sample(
            name="activation",
            value=activation[:, rank * 3 : (rank + 1) * 3],
            metrics=[
                MetricConfig(name="quantile", pipeline=[quantile]),
                MetricConfig(name="gini", pipeline=[gini]),
                MetricConfig(name="min_median_ratio", pipeline=[ratio]),
            ],
            cp_shard=CPShard(dim=1, batch_dim=0),
        )

        with (
            microbatch_metadata_scope(metadata),
            patch.object(
                dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor
            ) as gather,
        ):
            source._record(sample)
            gather.assert_called_once()
            records = {record.name: record.value for record in source.drain()}
            assert torch.equal(
                records["activation/quantile"], torch.quantile(full, 0.99)
            )
            torch.testing.assert_close(
                records["activation/min_median_ratio"], full.min() / full.median()
            )
            assert torch.equal(
                records["activation/gini"], apply_stat_op(full, AxisSpec(), gini)
            )
            with patch("torchtitan.callbacks.metrics.stats._ORDER_STAT_LIMIT", 4):
                gather.reset_mock()
                with pytest.raises(ValueError, match="5 elements"):
                    source._record(sample)
                gather.assert_not_called()

            activation.mul_(2)
            sample.metrics.append(
                MetricConfig(
                    name="abs_quantile", pipeline=[StatOpConfig(op="abs"), quantile]
                )
            )
            gather.reset_mock()
            source._record(sample)
            assert gather.call_count == 2
            records = {record.name: record.value for record in source.drain()}
            assert torch.equal(
                records["activation/quantile"], torch.quantile(full, 0.99)
            )
            assert torch.equal(
                records["activation/abs_quantile"], torch.quantile(full.abs(), 0.99)
            )

            valid = torch.tensor(
                [[True, False, True, False, True, False]], device=device
            )
            sample.metrics.pop()
            sample.token_batch_dim = 0
            sample.token_mask = valid[:, rank * 3 : (rank + 1) * 3]
            sample.num_valid_tokens = 3
            gather.reset_mock()
            source._record(sample)
            assert [call.args[1].dtype for call in gather.call_args_list] == [
                torch.int64,
                activation.dtype,
            ]
            records = {record.name: record.value for record in source.drain()}
            selected = activation[valid]
            for stat in (quantile, gini, ratio):
                torch.testing.assert_close(
                    records[f"activation/{stat.op}"],
                    apply_stat_op(selected, AxisSpec(), stat).float(),
                )
    finally:
        dist.destroy_process_group()


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    device = request.param
    if device == "cpu" and not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    if device == "cuda" and (
        not dist.is_nccl_available() or torch.cuda.device_count() < 2
    ):
        pytest.skip("requires NCCL and two GPUs")
    return device


def test_cp_order_metrics_share_materialization(tmp_path, device):
    mp.spawn(
        _check_cp_order_metrics,
        args=(str(tmp_path / "rendezvous"), device),
        nprocs=2,
        join=True,
    )


def _check_cp_order_histograms(rank, rendezvous, device):
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        dims = ParallelDims(
            dp_replicate=1, dp_shard=1, cp=2, tp=1, pp=1, ep=1, world_size=2
        )
        with patch("torchtitan.distributed.parallel_dims.device_type", device):
            dims.build_mesh()
        source = MonitorSource(MonitorSource.Config())
        source.active = True
        source.reducer = ParallelReducer(dims)
        metadata = BatchMetadata(
            sequence_shape=(1, 5),
            sequence_shard=SequenceShard(
                offset=rank * 3, length=3, valid_length=3 - rank
            ),
        )
        activation = torch.tensor(
            [[-1, 2, -4, 8, -9, 1024]], dtype=torch.bfloat16, device=device
        )
        absolute = StatOpConfig(op="abs")
        expected = (5.6, 0.25, 44 / 120)
        for dtype in (torch.bfloat16, torch.float32):
            value = activation[:, rank * 3 : (rank + 1) * 3].to(dtype)
            ops = (
                StatOpConfig(op="quantile", q=0.6),
                StatOpConfig(op="min_median_ratio"),
                StatOpConfig(op="gini"),
            )
            sample = Sample(
                name="activation",
                value=value,
                metrics=[
                    MetricConfig(name=op.op, pipeline=[absolute, op]) for op in ops
                ],
                cp_shard=CPShard(dim=1, batch_dim=0),
            )
            with (
                microbatch_metadata_scope(metadata),
                patch.object(dist, "all_gather_into_tensor") as gather_tensor,
                patch.object(dist, "all_gather") as gather,
                patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
            ):
                source._record(sample)
                gather_tensor.assert_not_called()
                gather.assert_not_called()
                collectives = [
                    (
                        call.args[0].dtype,
                        call.args[0].numel(),
                        call.kwargs.get("op", dist.ReduceOp.SUM),
                    )
                    for call in reduce.call_args_list
                ]
                if dtype == torch.bfloat16:
                    assert collectives == [(torch.int64, 2**16, dist.ReduceOp.SUM)]
                else:
                    assert (
                        sum(n == 256 and dt == torch.int64 for dt, n, _ in collectives)
                        == 4
                    )
            records = {record.name: record.value for record in source.drain()}
            for op, expected_value in zip(ops, expected, strict=True):
                torch.testing.assert_close(
                    records[f"activation/{op.op}"],
                    torch.tensor(expected_value, device=device),
                )

        activation = torch.tensor(
            [[1, 1024, 3, 2048, 8192, 16384]], dtype=torch.bfloat16, device=device
        )
        valid = torch.tensor([[True, False, True, False, False, False]], device=device)
        local = slice(rank * 3, (rank + 1) * 3)
        quantile = StatOpConfig(op="quantile", q=1)
        terminal = MetricConfig(name="terminal", pipeline=[quantile])
        interleaved = MetricConfig(
            name="interleaved",
            steps=[
                MetricStepConfig(kind="stat", stat=quantile),
                MetricStepConfig(
                    kind="reduce", reduce=ReduceStageConfig(group="loss", op="max")
                ),
                MetricStepConfig(kind="stat", stat=StatOpConfig(op="abs")),
            ],
        )
        for metrics in ([terminal, interleaved], [interleaved, terminal]):
            sample = Sample(
                name="masked",
                value=activation[:, local],
                metrics=metrics,
                cp_shard=CPShard(dim=1, batch_dim=0),
                token_batch_dim=0,
                token_mask=valid[:, local],
                num_valid_tokens=2,
            )
            with (
                microbatch_metadata_scope(metadata),
                patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
            ):
                source._record(sample)
                assert (
                    sum(call.args[0].numel() == 2**16 for call in reduce.call_args_list)
                    == 1
                )
            records = {record.name: record.value for record in source.drain()}
            expected = torch.tensor(3.0, device=device)
            torch.testing.assert_close(records["masked/terminal"], expected)
            torch.testing.assert_close(records["masked/interleaved"], expected)

        values = -activation[:, local, None].expand(-1, -1, 2)
        values = values.masked_fill(~valid[:, local, None], torch.nan)
        expected = {"sum": -8.0, "abs_max": 3.0, "min": -3.0, "max": -1.0}
        sample = replace(
            sample,
            name="masked_reductions",
            value=values,
            metrics=[
                MetricConfig(name=op, pipeline=[StatOpConfig(op=op)]) for op in expected
            ],
        )
        with (
            microbatch_metadata_scope(metadata),
            patch.object(torch.Tensor, "masked_select", side_effect=AssertionError),
        ):
            source._record(sample)
        for record in source.drain():
            op = record.name.rsplit("/", 1)[-1]
            torch.testing.assert_close(
                record.value, torch.tensor(expected.pop(op), device=device)
            )
        assert not expected
    finally:
        dist.destroy_process_group()


def test_cp_order_histograms_reduce_counts_without_gather(tmp_path, device):
    mp.spawn(
        _check_cp_order_histograms,
        args=(str(tmp_path / "histogram_rendezvous"), device),
        nprocs=2,
        join=True,
    )


def _check_sequence_order(rank, path, device):
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        init_method=f"file://{path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        dims = ParallelDims(
            dp_replicate=1, dp_shard=1, cp=2, tp=1, pp=1, ep=1, world_size=2
        )
        with patch("torchtitan.distributed.parallel_dims.device_type", device):
            dims.build_mesh()
        source = MonitorSource(MonitorSource.Config())
        source.active = True
        source.reducer = ParallelReducer(dims)
        axes = AxisSpec(names=("batch", "sequence", "hidden"))
        values = (torch.arange(45, device=device).reshape(3, 5, 3) + 1).bfloat16()
        values[1] = values[1].flip((0,))
        valid = torch.tensor(
            [[1, 0, 1, 0, 1], [1, 0, 1, 1, 1], [0, 0, 0, 0, 0]],
            device=device,
            dtype=torch.bool,
        )
        values.masked_fill_(~valid[..., None], torch.nan)
        shard = SequenceShard(8 * rank, 8, 8 - rank)
        span = slice(shard.offset, shard.offset + shard.length)
        samples = torch.nn.functional.pad(values.flatten(0, 1), (0, 0, 0, 1))[
            span
        ].unsqueeze(0)
        mask = torch.nn.functional.pad(valid.flatten(), (0, 1))[span].unsqueeze(0)
        metadata = BatchMetadata(sequence_shape=(3, 5), sequence_shard=shard)

        for gather in (False, True):
            prefix = [StatOpConfig(op="abs")] if not gather else []
            ops = tuple(
                StatOpConfig(
                    op=name,
                    dim="sequence",
                    use_allgather=gather,
                    q=0.75 if name == "quantile" else None,
                )
                for name in ("quantile", "min_median_ratio", "gini")
            )
            sample = Sample(
                name="rows",
                value=-samples if prefix else samples,
                axes=axes,
                token_batch_dim=0,
                token_mask=mask,
                num_valid_tokens=7,
                cp_shard=CPShard(1, batch_dim=0),
                metrics=[
                    MetricConfig(
                        name=op.op,
                        pipeline=[*prefix, op, StatOpConfig(op="mean")],
                        reduce=ReduceConfig(group="loss", op="mean"),
                    )
                    for op in ops
                ],
            )
            with (
                microbatch_metadata_scope(metadata),
                patch.object(
                    dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor
                ) as gather_tensor,
                patch.object(dist, "all_gather", wraps=dist.all_gather) as gather,
                patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
            ):
                source._record(sample, accumulate=True)
                source._flush_captures()
                records = {
                    r.name: r.value
                    for r in finalize_pending_reductions(source.drain(), source.reducer)
                }
                if not gather:
                    gather_tensor.assert_not_called()
                    gather.assert_not_called()
                    # One histogram per logical row, shared by the three metrics.
                    assert (
                        sum(
                            call.args[0].dtype == torch.int64
                            and call.args[0].numel() >= 3 * 65536
                            for call in reduce.call_args_list
                        )
                        == 3
                    )
            reference = {}
            for op in ops:
                scalar = replace(op, dim=None)
                parts = []
                for row, keep in zip(values[:2], valid[:2], strict=True):
                    for column in row[keep].T:
                        result = apply_stat_op(
                            column.double(),
                            AxisSpec(),
                            replace(scalar, use_allgather=True),
                        )
                        parts.append(result)
                reference["rows/" + op.op] = torch.stack(parts).mean().float()
            for key, expected in reference.items():
                torch.testing.assert_close(records[key], expected)
            source._record(
                replace(
                    sample,
                    value=-values if prefix else values,
                    cp_shard=None,
                    token_mask=valid,
                ),
                accumulate=True,
            )
            source._flush_captures()
            for record in finalize_pending_reductions(source.drain(), source.reducer):
                torch.testing.assert_close(record.value, reference[record.name])

        # An unmasked capture can shard either sequence or features. Reducing
        # sequence on a feature shard leaves the feature placement for mean().
        full = torch.arange(60, device=device).reshape(3, 5, 4).bfloat16()
        op = StatOpConfig(op="quantile", q=0.75, dim="sequence")
        packed = torch.nn.functional.pad(full.flatten(0, 1), (0, 0, 0, 1))[
            span
        ].unsqueeze(0)
        for local, placement in (
            (packed, CPShard(1, batch_dim=0)),
            (full.chunk(2, dim=-1)[rank], CPShard(2, logical_shape=full.shape)),
        ):
            sample = Sample(
                name="unmasked",
                value=local,
                axes=axes,
                cp_shard=placement,
                token_batch_dim=0,
                metrics=[
                    MetricConfig(name="p75", pipeline=[op, StatOpConfig(op="mean")])
                ],
            )
            with (
                microbatch_metadata_scope(metadata),
                patch.object(
                    dist,
                    "all_gather_into_tensor",
                    side_effect=AssertionError("unexpected activation gather"),
                ),
                patch.object(
                    dist,
                    "all_gather",
                    side_effect=AssertionError("unexpected activation gather"),
                ),
            ):
                source._record(sample)
            (record,) = source.drain()
            torch.testing.assert_close(
                record.value, torch.quantile(full.float(), 0.75, dim=1).mean()
            )

        # Each rank's local [0:2] chunk belongs to a different logical row.
        # Pooling them would publish a median of 5 instead of row medians 0 and 10.
        metadata = BatchMetadata(
            sequence_shape=(2, 4), sequence_shard=SequenceShard(4 * rank, 4, 4)
        )
        chunk = torch.full((1, 2, 1), 10 * rank, device=device, dtype=torch.bfloat16)
        with (
            microbatch_metadata_scope(metadata),
            sequence_chunk_scope(0, 2, metadata=metadata),
        ):
            for gather in (False, True):
                median = StatOpConfig(
                    op="quantile", dim="sequence", q=0.5, use_allgather=gather
                )
                metric = MetricConfig(
                    name="max_row_median", pipeline=[median, StatOpConfig(op="max")]
                )
                sample = Sample(
                    name="chunk",
                    value=chunk,
                    axes=axes,
                    cp_shard=CPShard(1, batch_dim=0),
                    metrics=[metric],
                )
                with pytest.raises(ValueError, match="without its logical row layout"):
                    source._record(sample)
    finally:
        dist.destroy_process_group()


def test_sequence_order_on_padded_rows(tmp_path, device):
    mp.spawn(
        _check_sequence_order, args=(str(tmp_path / "rendezvous"), device), nprocs=2
    )
