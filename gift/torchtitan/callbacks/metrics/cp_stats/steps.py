"""Apply statistics and prepare rank reductions on explicit CP shards."""

from dataclasses import replace
from functools import partial
from typing import cast

import torch

from torchtitan.callbacks.metrics.reducers import CP_SUM, ParallelReducer
from torchtitan.callbacks.metrics.sample import CPShard
from torchtitan.callbacks.metrics.stat_ops import _count, _normalized_dims, ResolvedDims
from torchtitan.callbacks.metrics.stats import (
    _check_order_stat_size,
    _remaining_axes,
    _resolve_stat_dims,
    apply_stat_op,
    histogram,
)
from torchtitan.callbacks.metrics.cp_stats.capture_layout import CPCapture
from torchtitan.callbacks.metrics.cp_stats.stat_shards import cp_stat_reduction
from torchtitan.config.schema.callbacks.metrics.sample import (
    ORDER_STAT_OPS,
    AxisSpec,
    ReduceOp,
    ReduceStageConfig,
    StatOpConfig,
    StatOpName,
)
from torchtitan.protocols.batch import SequenceChunk


def resolve_cp_stat(
    stat: StatOpConfig, *, value: torch.Tensor, axes: AxisSpec, placement: CPShard
) -> StatOpConfig:
    if stat.dim is None or stat.uses_order_histogram:
        return stat
    dim = _resolve_stat_dims(axes, stat, value.ndim)
    # Keep the native reduction's error for a known empty tensor.
    if (
        value.ndim == 1
        and dim in (0, -1, (0,), (-1,))
        and placement.logical_shape != (0,)
    ):
        dim = None
    return stat if dim == stat.dim else replace(stat, dim=dim)


def prepare_cp_reduction(
    value: torch.Tensor,
    placement: CPShard,
    *,
    capture: CPCapture,
    stages: tuple[ReduceStageConfig, ...],
) -> tuple[torch.Tensor, CPShard | None] | None:
    """Prepare a shard for rank reductions, or skip a run within its CP replicas."""
    reducer = capture.reducer
    cp_ranks = reducer.group_ranks("cp")
    assert cp_ranks is not None
    if all(
        (group := reducer._resolve_stage(stage)) is None or group.ranks <= cp_ranks
        for stage in stages
    ):
        return None
    if (
        len(stages) == 1
        and stages[0].group == "batch"
        and capture.sequence_shard is not None
    ):
        return value, placement
    return capture.materialize(value, placement), None


def apply_cp_stat(
    value: torch.Tensor,
    axes: AxisSpec,
    stat: StatOpConfig,
    capture: CPCapture,
    placement: CPShard,
    *,
    following_stages: tuple[ReduceStageConfig, ...],
    token_mask: torch.Tensor | None = None,
    token_batch_dim: int | None = None,
) -> tuple[torch.Tensor, AxisSpec, CPShard | None]:
    """Apply one stat and track the placement of its output."""
    if stat.op == StatOpName.ABS:
        return apply_stat_op(value, axes, stat), axes, placement

    dim = (
        _resolve_stat_dims(axes, stat, value.ndim)
        if stat.uses_order_histogram
        else cast("ResolvedDims | None", stat.dim)
    )
    if stat.op == StatOpName.BINCOUNT:
        result = _cp_histogram(value, stat.minlength, following_stages, capture.reducer)
        return result, AxisSpec(), None

    shape = placement.logical_shape
    if shape is not None and 0 in shape:
        # Packing may leave a singleton physical batch dimension when the
        # logical batch is empty. Its exact shape can be restored without data.
        empty = value.new_empty(shape)
        return apply_stat_op(empty, axes, stat), _remaining_axes(axes, dim), None

    dims = _normalized_dims(dim, value.ndim) if dim is not None else ()
    touches_shard = placement.dim in dims or placement.batch_dim in dims
    if touches_shard and isinstance(capture.sequence_layout, SequenceChunk):
        raise ValueError(
            "Cannot reduce batch or sequence of a CP sequence chunk without its logical row layout"
        )
    output_axes = _remaining_axes(axes, dims if dim is not None else None)

    if stat.uses_order_histogram and isinstance(dim, int):
        result = capture.sequence_histogram(
            value,
            placement,
            stat,
            dim,
            token_mask=token_mask,
            token_batch_dim=token_batch_dim,
        )
        return (
            result,
            output_axes,
            None if dim == placement.dim else placement.after_reduction(dims),
        )
    if stat.uses_order_histogram:
        histogram = capture.order_histogram(
            value,
            placement,
            token_mask=token_mask,
            token_batch_dim=token_batch_dim,
        )
        return histogram.compute(stat), output_axes, None

    if dim is not None and not touches_shard and stat.op != StatOpName.ACTREL:
        result = apply_stat_op(value, axes, stat)
        return result, output_axes, placement.after_reduction(dims)
    sequence_shard = capture.sequence_shard
    batch_dim = placement.batch_dim if sequence_shard is not None else None
    sequence_reduced = placement.dim < value.ndim and placement.dim in dims
    crosses_cp = dim is None or sequence_reduced or batch_dim in dims
    if crosses_cp and stat.op == StatOpName.COUNT and shape is not None:
        return _count(value, dim, shape=shape), output_axes, None
    if not crosses_cp or stat.op not in ORDER_STAT_OPS:
        build_reduction = partial(
            cp_stat_reduction,
            placement=placement,
            sequence_shard=sequence_shard,
            all_reduce=capture.reduce_cp,
        )
        result = apply_stat_op(value, axes, stat, build_reduction=build_reduction)
        result_placement = None if crosses_cp else placement.after_reduction(dims)
        return result, output_axes, result_placement

    if (
        dim is None
        or batch_dim is not None
        or all(size != 0 or index in dims for index, size in enumerate(value.shape))
    ):
        numel = capture.logical_numel(placement, local_value=value)
        _check_order_stat_size(stat, numel)
        value = capture.materialize(value, placement, allow_flat=dim is None)

    if (
        stat.op == StatOpName.GINI
        and dim is not None
        and batch_dim is not None
        and batch_dim not in dims
    ):
        # Sort each logical batch row separately to bound temporary storage.
        rows = value.split(1, dim=batch_dim)
        result = torch.cat(
            [apply_stat_op(row, axes, stat) for row in rows],
            dim=batch_dim - sum(d < batch_dim for d in dims),
        )
        return result, output_axes, None
    return apply_stat_op(value, axes, stat), output_axes, None


def _cp_histogram(
    value: torch.Tensor,
    minlength: int | None,
    following_stages: tuple[ReduceStageConfig, ...],
    reducer: ParallelReducer,
) -> torch.Tensor:
    width = minlength
    if not width:
        value = value.to(torch.long).flatten()
        bounds = value.new_tensor([-1, 0])
        if value.numel():
            low, high = torch.aminmax(value)
            bounds = torch.stack((high, low < 0))
        bounds = reducer.reduce_stage(bounds, replace(CP_SUM, op=ReduceOp.max))
        maxima = (replace(stage, op=ReduceOp.max) for stage in following_stages)
        bounds = reducer.reduce_stages(bounds, maxima, replica_group="cp")
        high, has_negative = bounds.tolist()
        if has_negative:
            raise ValueError("bincount without minlength requires nonnegative indices")
        width = high + 1
    return reducer.reduce_stage(histogram(value, width)[:-1], CP_SUM)
