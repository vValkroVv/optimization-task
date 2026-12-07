import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import takewhile
from operator import attrgetter

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.distributed.tensor.placement_types import Partial, Replicate, Shard

try:  # torch >= 2.13: StridedShard is public and no longer subclasses Shard
    from torch.distributed.tensor.placement_types import StridedShard
except ImportError:  # older torch: _StridedShard is a Shard subclass
    from torch.distributed.tensor.placement_types import _StridedShard as StridedShard

from torchtitan.callbacks.metrics.cp_stats.capture_layout import CPCapture
from torchtitan.callbacks.metrics.order_histogram import (
    build_order_histogram,
    PreparedOrder,
    sequence_histogram_stats,
)
from torchtitan.callbacks.metrics.reducers import LOSS_SUM, ParallelReducer
from torchtitan.callbacks.metrics.sample import (
    CPShard,
    MetricRecord,
    MetricValue,
    Sample,
)
from torchtitan.callbacks.metrics.stat_ops import (
    _ACC_DTYPE,
    _broadcast_token_mask,
    _count,
    _COUNT_MASKS,
    _dim_numel,
    _entropy,
    _EPS,
    _EXTREMA_REDUCE_OPS,
    _max_min,
    _max_vio,
    _moment_stat,
    _MOMENT_STATS,
    _norm,
    _normalized_dims,
    _ratio_mask,
    _RATIO_STATS,
    _raw_entropy_norm,
    _rms,
    _stat_numerator,
    _SUM_COUNT_STATS,
    _threshold_hits,
    ResolvedDims,
    StatReduction,
)
from torchtitan.config.schema.callbacks.metrics.sample import (
    ORDER_STAT_OPS,
    DTensorMode,
    MetricStepKind,
    ReduceMode,
    ReduceOp,
    AxisSpec,
    MetricConfig,
    MetricStepConfig,
    ReduceStageConfig,
    StatOpConfig,
    StatOpName,
)
from torchtitan.protocols.sharding_backend import ShardStats
from torchtitan.tools.logging import logger

from torchtitan.ops.float8.fp8_tensor import (
    Float8BlockwiseQTensor,
    InputLayoutType,
)

_ORDER_STAT_LIMIT = 2**24


# Every placement type that shards a tensor dimension. isinstance(p, Shard)
# alone is NOT enough: FSDP2 x TP produces strided shards, and their class
# stopped subclassing Shard in torch 2.13.
SHARD_PLACEMENTS = (Shard, StridedShard)

# Composite groups can include shard axes under a different mesh name.
_GROUP_SHARD_AXES = {
    "batch": ("dp_replicate", "dp_shard", "fsdp", "efsdp"),
    "loss": ("dp_replicate", "dp_shard", "cp", "fsdp", "efsdp"),
    "fsdp": ("dp_shard", "cp", "fsdp", "efsdp"),
    "cp": ("cp", "fsdp"),
}


def _is_shard_placement(placement: object, stats: ShardStats | None = None) -> bool:
    """Whether ``placement`` shards a tensor, ragged placements included."""
    if isinstance(placement, SHARD_PLACEMENTS):
        return True
    return stats is not None and isinstance(placement, stats.placement_types)


def _replicate_partials(value: DTensor | torch.Tensor) -> DTensor | torch.Tensor:
    """Reduce Partial placements to Replicate, leaving other axes untouched.

    A ragged shard tensor never carries Partial placements and passes through.
    """
    if not any(isinstance(placement, Partial) for placement in value.placements):
        return value
    return value.redistribute(
        placements=[
            Replicate() if isinstance(placement, Partial) else placement
            for placement in value.placements
        ]
    )


def _reconstruct_full_tensor(value: DTensor) -> torch.Tensor:
    """Exact logical tensor for layouts DTensor.full_tensor() reorders wrong.

    full_tensor() of _StridedShard placements (FSDP2 x TP dim-0 nesting)
    reassembles through a strided all-gather that misplaces padding on uneven
    shards. But each strided local shard still covers a contiguous logical
    slice — only the gather order is interleaved — so the tensor can be
    rebuilt from first principles: every rank writes its local shard at the
    global offset (the same computation DCP checkpoints rely on), then the
    shard axes are all-reduce summed. Shards are disjoint, so the sum is
    exact and padding never enters.
    """
    value = _replicate_partials(value)
    local = value.to_local()
    local_shape, global_offset = compute_local_shape_and_global_offset(
        value.shape, value.device_mesh, value.placements
    )
    full = torch.zeros(tuple(value.shape), dtype=local.dtype, device=local.device)
    if all(size > 0 for size in local_shape):
        region = tuple(
            slice(offset, offset + size)
            for offset, size in zip(global_offset, local_shape)
        )
        full[region] = local
    for axis, placement in enumerate(value.placements):
        if isinstance(placement, SHARD_PLACEMENTS):
            dist.all_reduce(full, group=value.device_mesh.get_group(axis))
    return full


def dequantize_fp8(value: Float8BlockwiseQTensor) -> torch.Tensor:
    if value._input_layout_type != InputLayoutType.ROWWISE:
        raise NotImplementedError(
            "monitoring dequantizes ROWWISE fp8 only; "
            f"{value._input_layout_type} stores its data transposed relative to "
            "orig_shape and would come out as plausible, wrong magnitudes"
        )
    if value._scale.dtype != torch.float32:
        raise ValueError(f"expected fp32 scales, got {value._scale.dtype}")
    from cudacherry import dequantize_blk128x128, dequantize_vec128

    if value._block_scaling_dim == 1:
        dequantize = dequantize_vec128
    elif value._block_scaling_dim == 2:
        dequantize = dequantize_blk128x128
    else:
        raise ValueError(f"Unsupported block_scaling_dim: {value._block_scaling_dim}")
    return dequantize(
        value._data,
        value._scale,
        scale_block_first=value._scale_block_first,
        out_dtype=value._orig_dtype,
        out_shape=tuple(value.orig_shape),
    )


def _local_tensor(
    value: MetricValue,
    *,
    full_tensor: bool = False,
    dtype: torch.dtype | None = None,
    shard_stats: ShardStats | None = None,
) -> torch.Tensor:
    """A detached tensor: the local shard by default, or the full logical one.

    Returns ``value`` itself when there is nothing to do, which is the common
    case: every metric of a capture, and every step of every metric, re-enters
    here on a tensor the first call already normalized.
    """
    if not isinstance(value, torch.Tensor):
        return torch.tensor(
            float(value), dtype=torch.float32 if dtype is None else dtype
        )
    if isinstance(value, Float8BlockwiseQTensor):
        value = dequantize_fp8(value)
    elif shard_stats is not None and isinstance(value, shard_stats.tensor_types):
        value = (
            shard_stats.to_full_tensor(value)
            if full_tensor
            else shard_stats.to_local(value)
        )
    elif isinstance(value, DTensor):
        if not full_tensor:
            value = value.to_local()
        elif any(isinstance(p, StridedShard) for p in value.placements):
            value = _reconstruct_full_tensor(value)
        else:
            value = value.full_tensor()
    if value.requires_grad:
        value = value.detach()
    if value.is_complex():
        value = value.abs()
    if dtype is not None and value.dtype != dtype:
        value = value.to(dtype)
    return value


def _dtensor_reduce_groups(
    value: DTensor | torch.Tensor, shard_stats: ShardStats | None = None
) -> tuple[str, ...] | None:
    """Mesh axis names a partial stat must reduce over; None when it cannot."""
    mesh_names = tuple(value.device_mesh.mesh_dim_names or ())
    groups: list[str] = []
    for idx, placement in enumerate(value.placements):
        if not _is_shard_placement(placement, shard_stats):
            continue
        if idx >= len(mesh_names):
            return None
        groups.append(mesh_names[idx])
    return tuple(groups)


def _remaining_axes(axis: AxisSpec, dim: ResolvedDims | None) -> AxisSpec:
    if dim is None:
        return AxisSpec()
    normalized = set(_normalized_dims(dim, len(axis.names)))
    return AxisSpec(
        names=tuple(name for i, name in enumerate(axis.names) if i not in normalized)
    )


def _amin(value: torch.Tensor, dim: ResolvedDims | None) -> torch.Tensor:
    return value.min() if dim is None else value.amin(dim=dim)


def histogram(
    values: torch.Tensor, nbins: int, *, ignore_index: int | None = None
) -> torch.Tensor:
    """Count indices without a device sync: ``(nbins + 1,)``, including overflow.

    ``ignore_index`` contributes zero to every bin.
    """
    flat = values.detach().to(torch.long).flatten()
    weights = (
        torch.ones_like(flat, dtype=torch.float32)
        if ignore_index is None
        else (flat != ignore_index).to(torch.float32)
    )
    flat = flat.masked_fill((flat < 0) | (flat >= nbins), nbins)
    out = torch.zeros(nbins + 1, dtype=torch.float32, device=flat.device)
    return out.scatter_add_(0, flat, weights)


def _check_order_stat_size(stat: StatOpConfig, numel: int) -> None:
    if (
        stat.op in ORDER_STAT_OPS
        and not stat.uses_order_histogram
        and numel > _ORDER_STAT_LIMIT
    ):
        raise ValueError(
            f"{stat.op} received {numel} elements; the exact sort-based monitoring "
            f"limit is {_ORDER_STAT_LIMIT} (2**24). Select a smaller capture or "
            "set use_allgather=false with dim=None or dim='sequence'."
        )


def _quantile(value: torch.Tensor, q: float, dim: ResolvedDims | None) -> torch.Tensor:
    if value.dtype not in (torch.float32, torch.float64):
        value = value.float()
    if not value.numel() and isinstance(dim, int) and value.size(dim):
        # An empty outer dimension produces no quantiles on this shard.
        return value.select(dim, 0)
    return torch.quantile(value, q, dim=dim)


def _gini(tensor: torch.Tensor, dim: ResolvedDims | None) -> torch.Tensor:
    """Gini coefficient over one axis, or over the flattened tensor for None."""
    if dim is None:
        moved = tensor.flatten()
    elif isinstance(dim, int):
        # transpose(dim, -1) also moves the last axis to `dim`, so reducing
        # over -1 afterwards leaves the two swapped relative to any torch
        # reduction over the same axis. movedim only takes the reduced axis
        # out.
        moved = tensor.movedim(dim, -1)
    else:
        raise ValueError(f"gini supports a single axis, got {dim}")

    n = moved.shape[-1]
    if n == 0:
        return torch.zeros(moved.shape[:-1], device=tensor.device, dtype=torch.float32)

    sorted_values = moved.sort(dim=-1).values
    dtype = torch.promote_types(tensor.dtype, torch.float32)
    weights = torch.arange(1, n + 1, device=tensor.device, dtype=dtype)
    # In half precision even n * sum(ones(1024)) overflows.
    denom = n * sorted_values.sum(dim=-1, dtype=dtype).abs().clamp_min(_EPS)
    return 2 * (sorted_values * weights).sum(dim=-1) / denom - (n + 1) / n


def _resolve_stat_dims(
    axis: AxisSpec, op: StatOpConfig, ndim: int
) -> ResolvedDims | None:
    named = isinstance(op.dim, str) or (
        isinstance(op.dim, (list, tuple))
        and any(isinstance(entry, str) for entry in op.dim)
    )
    if named and len(axis.names) != ndim:
        raise ValueError(
            f"Stat '{op.op}' selects dim {op.dim!r} by axis name, but the "
            f"tensor is {ndim}-D while the configured axes name "
            f"{len(axis.names)} dims ({axis.names}) — a name would land on "
            "the wrong dimension. Fix the source's `axes`, capture fewer "
            "tensor shapes, or use an integer dim."
        )
    return axis.resolve(op.dim)


def _local_reduction(value: torch.Tensor, dim: ResolvedDims | None) -> StatReduction:
    return StatReduction((value,), dim)


def apply_stat_op(
    value: torch.Tensor,
    axis: AxisSpec,
    op: StatOpConfig,
    *,
    build_reduction: Callable[[torch.Tensor, ResolvedDims | None], StatReduction]
    | None = None,
) -> torch.Tensor:
    """Evaluate a statistic using reductions over the capture's logical values."""
    dim = _resolve_stat_dims(axis, op, value.ndim)
    name = op.op

    _check_order_stat_size(op, value.numel())
    if name == StatOpName.ABS:
        return value.abs()
    if op.uses_order_histogram:
        if isinstance(dim, int):
            (result,) = sequence_histogram_stats(value, dim, (op,))
            return result
        return build_order_histogram(value).compute(op)
    if name == StatOpName.MEAN:
        if build_reduction is None:
            return value.mean(dim=dim, dtype=_ACC_DTYPE)
        return build_reduction(value, dim).mean()

    reduce = _local_reduction if build_reduction is None else build_reduction

    if name in _RATIO_STATS:
        mask = _ratio_mask(
            value, op, mean_absolute=lambda magnitudes: reduce(magnitudes, None).mean()
        )
        return reduce(mask, dim).mean(zero_if_empty=True)
    if name in _COUNT_MASKS:
        return reduce(_COUNT_MASKS[name](value), dim).sum()

    reduction = reduce(value, dim)
    if name == StatOpName.SUM:
        return reduction.sum()
    if name in _EXTREMA_REDUCE_OPS:
        (result,) = reduction.extrema(
            _EXTREMA_REDUCE_OPS[name], absolute=name == StatOpName.ABS_MAX
        )
        return result
    if name == StatOpName.RMS:
        return _rms(reduction)
    if name == StatOpName.NORM:
        return _norm(reduction, p=2.0 if op.p is None else op.p)
    if name == StatOpName.COUNT:
        return reduction.combine(_count(row, dim) for row in reduction.rows)
    if name in _MOMENT_STATS:
        return _moment_stat(value, reduction, name)
    if name == StatOpName.ENTROPY:
        return _entropy(value, reduction)
    if name == StatOpName.RAW_ENTROPY_NORM:
        return _raw_entropy_norm(value, reduction)
    if name == StatOpName.MAX_VIO:
        return _max_vio(value, reduction)
    if name in (StatOpName.MAX_MIN, StatOpName.MAX_MIN_RATIO):
        return _max_min(reduction, ratio=name == StatOpName.MAX_MIN_RATIO)

    if reduction.all_reduce is not None:
        raise ValueError(
            f"Stat '{name}' requires an explicit strategy for sharded inputs"
        )
    if name == StatOpName.QUANTILE:
        return _quantile(value, 0.5 if op.q is None else op.q, dim)
    if name == StatOpName.MIN_MEDIAN_RATIO:
        low = _amin(value, dim)
        median = _quantile(value, 0.5, dim)
        return torch.where(median > 0, low / median, torch.full_like(low, float("inf")))
    if name == StatOpName.GINI:
        return _gini(value, dim)
    if name == StatOpName.BINCOUNT:
        if op.minlength:
            return histogram(value, op.minlength)[: op.minlength]
        return torch.bincount(value.to(torch.long).flatten()).to(torch.float32)

    raise ValueError(f"Unknown monitoring stat op: {name}")


def _masked_extrema_input(
    value: torch.Tensor, token_mask: torch.Tensor, batch_dim: int, op: StatOpName
) -> torch.Tensor:
    if not value.numel():
        return value
    features = tuple(
        d for d in range(value.ndim) if d not in (batch_dim, batch_dim + 1)
    )
    if features:
        if op == StatOpName.ABS_MAX:
            value = torch.linalg.vector_norm(
                value, ord=math.inf, dim=features, keepdim=True
            )
        elif op == StatOpName.MIN:
            value = value.amin(dim=features, keepdim=True)
        else:
            value = value.amax(dim=features, keepdim=True)
    identity = {
        StatOpName.MIN: math.inf,
        StatOpName.MAX: -math.inf,
        StatOpName.ABS_MAX: 0,
    }[op]
    return value.masked_fill(
        ~_broadcast_token_mask(token_mask, batch_dim, value.ndim), identity
    )


def _masked_sequence_order(
    value: torch.Tensor, mask: torch.Tensor, batch_dim: int, stat: StatOpConfig
) -> torch.Tensor:
    _check_order_stat_size(stat, value.numel())
    rows = value.movedim((batch_dim, batch_dim + 1), (0, 1))
    row_stat = replace(stat, dim=0)
    empty = {StatOpName.GINI: 0.0, StatOpName.MIN_MEDIAN_RATIO: math.inf}.get(
        StatOpName(stat.op), math.nan
    )
    dtype = torch.promote_types(value.dtype, torch.float32)
    parts = []
    for row, valid in zip(rows.unbind(), mask.unbind(), strict=True):
        tokens = row[valid]
        parts.append(
            apply_stat_op(tokens, AxisSpec(), row_stat)
            if tokens.size(0)
            else row.new_full(row.shape[1:], empty, dtype=dtype)
        )
    if not parts:
        return value.new_empty(
            value.shape[: batch_dim + 1] + value.shape[batch_dim + 2 :],
            dtype=dtype,
        )
    return torch.stack(parts).movedim(0, batch_dim)


def _elements_per_token(shape: tuple[int, ...], batch_dim: int) -> int:
    return math.prod(shape[:batch_dim] + shape[batch_dim + 2 :])


def _empty_stat_value(value: torch.Tensor, op: ReduceOp | None) -> torch.Tensor:
    identity = {ReduceOp.min: math.inf, ReduceOp.max: -math.inf}.get(op, 0.0)
    return value.new_full((), identity, dtype=torch.float32)


def _token_geometry(
    axes: AxisSpec,
    shape: tuple[int, ...],
    steps: tuple[MetricStepConfig, ...],
    batch_dim: int | None = None,
) -> tuple[AxisSpec, tuple[int, ...], tuple[int, ...]]:
    """Track axes that still index input tokens, independent of local padding."""
    tokens: tuple[int, ...] = () if batch_dim is None else (batch_dim, batch_dim + 1)
    for step in steps:
        stat = step.stat
        if stat is None or stat.op == StatOpName.ABS:
            continue
        if stat.op == StatOpName.BINCOUNT:
            axes, shape, tokens = AxisSpec(), (stat.minlength or -1,), ()
        elif stat.dim is None:
            axes, shape, tokens = AxisSpec(), (), ()
        else:
            dim = _resolve_stat_dims(axes, stat, len(shape))
            assert dim is not None
            dims = _normalized_dims(dim, len(shape))
            tokens = tuple(
                t - sum(d < t for d in dims) for t in tokens if t not in dims
            )
            axes = _remaining_axes(axes, dim)
            shape = tuple(size for d, size in enumerate(shape) if d not in dims)
    return axes, shape, tokens


def is_loss_mean(stage: ReduceStageConfig) -> bool:
    return stage.group in ("loss", ("loss",)) and stage.op == ReduceOp.mean


def _compute_local_stats(
    value: MetricValue, axes: AxisSpec, steps: tuple[MetricStepConfig, ...]
) -> torch.Tensor:
    value = _local_tensor(value)
    for step in steps:
        stat = step.stat
        if stat is None:
            raise ValueError("Metric step kind='stat' requires a stat config")
        value = apply_stat_op(value, axes, stat)
        if stat.dim is not None:
            axes = _remaining_axes(axes, axes.resolve(stat.dim))
    return value.float()


def _partial_stat_op(
    value: DTensor | torch.Tensor,
    axis: AxisSpec,
    op: StatOpConfig,
    reducer: ParallelReducer,
) -> torch.Tensor | None:
    """Compute simple sharding-aware stats without materializing the full tensor.

    This handles reductions over the whole logical tensor. Axis-local stats
    return None and the caller falls back to the full tensor, because logical
    tensor axes are not mapped to mesh placements here. The accumulator math
    runs on the local shard and reduces fixed-size scalars, so it is exact for
    registered ragged shard tensors too, whose flat local shards differ in
    size per rank.
    """
    if op.dim is not None:
        dim = axis.resolve(op.dim)
        if (
            op.op == StatOpName.NORM
            and (op.p is None or float(op.p) == 2.0)
            and isinstance(value, reducer.ragged_tensor_types)
            and isinstance(dim, int)
            and value.ndim >= 1
            and -value.ndim <= dim < value.ndim
            and (dim % value.ndim) in (0, value.ndim - 1)
        ):
            groups = _dtensor_reduce_groups(value, reducer.shard_stats)
            if groups is None:
                return None
            assert reducer.shard_stats is not None
            squared = reducer.shard_stats.local_squared_norms(value, dim % value.ndim)
            if groups:
                squared = reducer.reduce_over_groups(squared, groups, ReduceOp.sum)
            return squared.sqrt_()
        return None

    value = _replicate_partials(value)

    if op.op == StatOpName.ABS:
        # Elementwise: the result stays a DTensor with the same placements.
        return value.abs()

    groups = _dtensor_reduce_groups(value, reducer.shard_stats)
    if groups is None:
        return None

    local = _local_tensor(value, shard_stats=reducer.shard_stats)
    if not groups:
        return apply_stat_op(local, axis, op)

    name = op.op
    if name == StatOpName.ENTROPY and isinstance(value, reducer.ragged_tensor_types):
        total = reducer.reduce_over_groups(
            local.sum(dtype=torch.float32), groups, ReduceOp.sum
        )
        probs = local.to(dtype=torch.float32, copy=True).div_(total.clamp_min(_EPS))
        log_probs = probs.clamp_min(_EPS).log_()
        local_entropy = -log_probs.mul_(probs).sum()
        return reducer.reduce_over_groups(local_entropy, groups, ReduceOp.sum)
    if name == StatOpName.RAW_ENTROPY_NORM and isinstance(
        value, reducer.ragged_tensor_types
    ):
        terms = local.to(dtype=torch.float32, copy=True)
        terms.clamp_min_(_EPS).log_().mul_(local)
        entropy = reducer.reduce_over_groups(-terms.sum(), groups, ReduceOp.sum)
        count = value.numel()
        return entropy / math.log(count) if count > 1 else entropy

    if name in _SUM_COUNT_STATS:
        numerator = _stat_numerator(local, op)
        total, count = reducer.reduce_over_groups(
            torch.stack((numerator, numerator.new_full((), local.numel()))),
            groups,
            ReduceOp.sum,
        ).unbind()
        if name == StatOpName.SUM:
            return total.float()
        mean = total / count.clamp_min(1.0)
        if name == StatOpName.RMS:
            return mean.sqrt().float()
        return mean.float() if name == StatOpName.MEAN else mean

    if name in (StatOpName.MAX_MIN, StatOpName.MAX_MIN_RATIO, StatOpName.MAX_VIO):
        local_max = (
            local.max().to(_ACC_DTYPE)
            if local.numel()
            else torch.full((), float("-inf"), device=local.device, dtype=_ACC_DTYPE)
        )
        global_max = reducer.reduce_over_groups(local_max, groups, ReduceOp.max)
        if name == StatOpName.MAX_VIO:
            count = torch.tensor(local.numel(), device=local.device, dtype=_ACC_DTYPE)
            packed = reducer.reduce_over_groups(
                torch.stack((local.sum(dtype=_ACC_DTYPE), count)),
                groups,
                ReduceOp.sum,
            )
            mean = packed[0] / packed[1].clamp_min(1.0)
            return ((global_max - mean) / mean.clamp_min(1.0)).float()
        local_min = (
            local.min().to(_ACC_DTYPE)
            if local.numel()
            else torch.full((), float("inf"), device=local.device, dtype=_ACC_DTYPE)
        )
        global_min = reducer.reduce_over_groups(local_min, groups, ReduceOp.min)
        if name == StatOpName.MAX_MIN:
            return (global_max - global_min).float()
        return torch.where(
            global_min > 0,
            global_max / global_min,
            torch.full_like(global_max, float("inf")),
        ).float()

    if name == StatOpName.NORM or name in _MOMENT_STATS:
        reduction = StatReduction(
            (local,),
            None,
            lambda part, op: reducer.reduce_over_groups(part, groups, op),
            logical_count=value.numel(),
        )
        if name in _MOMENT_STATS:
            return _moment_stat(local, reduction, name, cv_use_center=True).float()
        p = 2.0 if op.p is None else float(op.p)
        if p == float("inf"):
            # Uneven sharding can leave a rank with an empty local shard.
            local_value = (
                local.abs().amax().to(_ACC_DTYPE)
                if local.numel()
                else torch.zeros((), device=local.device, dtype=_ACC_DTYPE)
            )
            return reducer.reduce_over_groups(local_value, groups, ReduceOp.max)
        if p == float("-inf"):
            # min |x|; an empty shard contributes the identity of min.
            local_value = (
                local.abs().amin().to(_ACC_DTYPE)
                if local.numel()
                else torch.full((), float("inf"), device=local.device, dtype=_ACC_DTYPE)
            )
            return reducer.reduce_over_groups(local_value, groups, ReduceOp.min)
        return _norm(reduction, p=p)
    if name in (StatOpName.MIN, StatOpName.MAX, StatOpName.ABS_MAX):
        if local.numel() == 0:
            fill = {"min": float("inf"), "max": float("-inf"), "abs_max": 0.0}[name]
            local_value = torch.full((), fill, device=local.device, dtype=_ACC_DTYPE)
        else:
            local_value = apply_stat_op(local, axis, op).to(_ACC_DTYPE)
        reduce_op = (
            ReduceOp.max
            if name in (StatOpName.MAX, StatOpName.ABS_MAX)
            else ReduceOp.min
        )
        return reducer.reduce_over_groups(local_value, groups, reduce_op)
    if name in _COUNT_MASKS:
        return reducer.reduce_over_groups(
            apply_stat_op(local, axis, op), groups, ReduceOp.sum
        )
    count = torch.tensor(local.numel(), device=local.device, dtype=_ACC_DTYPE)
    if name == StatOpName.COUNT:
        return reducer.reduce_over_groups(count, groups, ReduceOp.sum)
    if name in (StatOpName.ACTABS, StatOpName.ACTREL):
        if op.threshold is None:
            raise ValueError(f"{name} requires a threshold")
        abs_local = local.abs()
        if name == StatOpName.ACTREL:
            packed = reducer.reduce_over_groups(
                torch.stack((count, abs_local.sum(dtype=_ACC_DTYPE))),
                groups,
                ReduceOp.sum,
            )
            global_count = packed[0].clamp_min(1.0)
            bar = float(op.threshold) * packed[1] / global_count
            hits = _threshold_hits(abs_local, bar, op.cmp)
            global_hits = reducer.reduce_over_groups(hits, groups, ReduceOp.sum)
            return (global_hits / global_count).float()
        bar = torch.tensor(float(op.threshold), device=local.device, dtype=_ACC_DTYPE)
        hits = _threshold_hits(abs_local, bar, op.cmp)
        packed = reducer.reduce_over_groups(
            torch.stack((count, hits)), groups, ReduceOp.sum
        )
        return (packed[1] / packed[0].clamp_min(1.0)).float()

    return None


def apply_post_stats(records: list[MetricRecord]) -> list[MetricRecord]:
    """Finish ``[reduce..., stat...]`` records once their reductions resolved.

    Runs right after ``finalize_pending_reductions`` (the caller pairs them),
    so the values here are plain reduced tensors — the stats are rank-local
    arithmetic, no collectives. Purely positional work: every rank computes
    the same thing, so nothing here can deadlock.
    """
    for index, record in enumerate(records):
        if not record.post_stats or record.pending_stages:
            continue
        value = _compute_local_stats(record.value, record.post_axes, record.post_stats)
        records[index] = replace(
            record, value=value, post_stats=(), post_axes=AxisSpec()
        )
    return records


# (metric, stat, dim) already warned about; process-wide so the warning comes
# once per run, not once per capture (pipelines are rebuilt for every sample).
_WARNED_FULL_TENSOR_FALLBACKS: set[tuple[str, str, str]] = set()


def _warn_full_tensor_fallback(
    metric: MetricConfig, op: StatOpConfig, value: torch.Tensor
) -> None:
    """Say once that a ``partial_stats`` metric silently gathers the full tensor.

    The fallback keeps the value exact, but costs a full-tensor gather per
    capture: under sequence/tensor parallelism that is a whole activation per
    module, microbatch and logged step (e.g. ``norm`` with a ``dim``).
    """
    key = (metric.name, op.op, str(op.dim))
    if key in _WARNED_FULL_TENSOR_FALLBACKS:
        return
    _WARNED_FULL_TENSOR_FALLBACKS.add(key)
    placements = tuple(str(p) for p in getattr(value, "placements", ()))
    logger.warning(
        "Monitoring metric '%s': stat '%s' (dim=%s) has no shard-local path for "
        "a %s with placements %s, so every capture gathers the full tensor "
        "(%d elements) on each rank.",
        metric.name,
        op.op,
        op.dim,
        type(value).__name__,
        placements,
        value.numel(),
    )


def _validate_reduce_mode(metric: MetricConfig) -> None:
    """Reject the unimplemented offline reduction pipeline."""
    if metric.reduce.mode != ReduceMode.online:
        raise ValueError(
            f"Metric '{metric.name}' requests reduce mode "
            f"'{metric.reduce.mode}', but only ReduceMode.online is "
            "supported: the offline reduction pipeline is untested."
        )


_TERMINAL_REDUCTIONS = _EXTREMA_REDUCE_OPS | dict.fromkeys(
    (StatOpName.COUNT, *_COUNT_MASKS), ReduceOp.sum
)


@dataclass(frozen=True, slots=True)
class CPContribution:
    """A local numerator awaiting a CP sum and optional finalization."""

    # None normalizes by capture weight, which can already include earlier captures.
    divisor: int | None = 1
    finish: Callable[[torch.Tensor], torch.Tensor] | None = None
    # Keep eligible numerators in accumulator precision through the loss reduction.
    fuse_loss_mean: bool = False


@dataclass(slots=True)
class MetricStats:
    value: torch.Tensor
    pending: tuple[ReduceStageConfig, ...] = ()
    post: tuple[MetricStepConfig, ...] = ()
    cp_contribution: CPContribution | None = None
    replica_ranks: frozenset[int] | None = None
    sum_count: bool = False
    post_axes: AxisSpec | None = None


@dataclass(slots=True)
class MetricPipeline:
    """Runs one metric's stat steps and distributed reductions over a value."""

    metric: MetricConfig
    reducer: ParallelReducer
    cp_capture: "CPCapture | None" = None
    source_replica_group: str | None = None
    token_batch_dim: int | None = None
    token_mask: torch.Tensor | None = None
    num_valid_tokens: int | None = None
    _sequence_prefix: tuple[int, torch.Tensor] | None = field(
        default=None, init=False, repr=False
    )
    _replica_stages: Mapping[ReduceStageConfig, ReduceStageConfig] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        replica_group = (
            "cp" if self.cp_capture is not None else self.source_replica_group
        )
        if replica_group is not None:
            self._replica_stages = self.reducer.replica_reductions(
                self.metric.effective_plan().reductions,
                replica_group=replica_group,
            )

    def _masked_cp_stat_input(
        self,
        value: torch.Tensor,
        capture: CPCapture,
        placement: CPShard,
        batch_dim: int,
        stat: StatOpConfig,
    ) -> tuple[torch.Tensor, CPCapture, CPShard]:
        assert self.token_mask is not None and self.num_valid_tokens is not None
        count = self.num_valid_tokens * _elements_per_token(
            placement.logical_shape or value.shape, batch_dim
        )
        if stat.op == StatOpName.SUM:
            total, _ = self._sum_count(value, batch_dim)
            return total, capture, CPShard(0, logical_shape=(count,))
        if stat.op in _EXTREMA_REDUCE_OPS and value.is_floating_point():
            values = (
                _masked_extrema_input(value, self.token_mask, batch_dim, stat.op)
                if count
                else value.new_empty((0,))
            )
            return values, capture, CPShard(0, logical_shape=(count,))
        mask = _broadcast_token_mask(self.token_mask, batch_dim, value.ndim)
        values, compact = capture.masked_values(value, mask, numel=count)
        return values, compact, compact.placement

    def _token_loss_stats(
        self, value: torch.Tensor, axes: AxisSpec, replica_ranks: frozenset[int] | None
    ) -> MetricStats | None:
        """Preserve token counts through a loss mean, then apply its consumers."""
        plan = self.metric.effective_plan()
        if (
            not plan.stat_prefix
            or len(plan.reductions) != 1
            or not is_loss_mean(plan.reductions[0])
        ):
            return None
        prefix = plan.stat_prefix[:-1]
        stat = plan.stat_prefix[-1].stat
        assert stat is not None and self.token_batch_dim is not None
        post = plan.steps[len(plan.stat_prefix) + 1 :]
        additive = stat.op == StatOpName.MEAN or stat.op in _RATIO_STATS
        if not additive and (
            not post or stat.op in (StatOpName.ABS, StatOpName.BINCOUNT)
        ):
            return None
        dims = None
        post_axes = AxisSpec()
        if stat.dim is not None:
            input_axes, shape, tokens = _token_geometry(
                axes, value.shape, prefix, self.token_batch_dim
            )
            ndim = len(shape)
            dim = _resolve_stat_dims(input_axes, stat, ndim)
            assert dim is not None
            selected = _normalized_dims(dim, ndim)
            if tuple(sorted(selected)) != tuple(range(ndim)):
                if len(tokens) != 2 or not set(tokens).issubset(selected):
                    return None
                dims = selected
                post_axes = _remaining_axes(input_axes, dim)
        _validate_reduce_mode(self.metric)
        capture = self.cp_capture
        placement = capture.placement if capture else None
        mask_dim = self.token_batch_dim if self.token_mask is not None else None
        if not additive:
            prefix = plan.stat_prefix
        first = prefix[0].stat if len(prefix) == 1 else None
        numerator = None
        if not additive and dims is None and self.num_valid_tokens == 0:
            value, placement = value.new_zeros(()), None
        elif (
            capture is not None
            and mask_dim is None
            and dims is None
            and stat.op == StatOpName.MEAN
            and first is not None
            and first.op == StatOpName.ABS
            and first.dim is None
        ):
            numerator = torch.linalg.vector_norm(value, ord=1, dtype=_ACC_DTYPE)
        elif prefix:
            result = self._run_steps(
                value,
                axes,
                steps=prefix,
                placement=placement,
                mask_batch_dim=mask_dim,
                defer_full_tensor=False,
                copies=replica_ranks,
                has_following_stat=True,
            )
            assert result is not None
            current, _, placement, mask_dim = result
            assert isinstance(current, torch.Tensor)
            value = current
        if not additive:
            if placement is not None:
                assert capture is not None
                value = capture.materialize(value, placement)
            pending = self._active_reductions(plan.reductions)
            self._check_cp_post_shape(value, post_axes, post)
            return MetricStats(
                value.float(),
                pending,
                post=post,
                post_axes=post_axes,
                replica_ranks=self.reducer.cp_result_replicas(pending)
                if capture
                else replica_ranks,
            )
        if stat.op in _RATIO_STATS:
            value = _ratio_mask(
                value,
                stat,
                mean_absolute=partial(
                    self._mean_magnitude, mask_dim, placement is not None
                ),
            )
        total, count = self._sum_count(
            value,
            mask_dim,
            dims=dims,
            sharded=placement is not None,
            numerator=numerator,
        )
        if dims is not None and placement is not None and placement.dim not in dims:
            assert capture is not None
            total = capture.materialize(total, placement.after_reduction(dims))
            placement = None
        if capture is not None and placement is None:
            replica_ranks = self.reducer.group_ranks("cp")
        parts = torch.stack((total, count.expand_as(total)), dim=-1)
        if self.num_valid_tokens == 0 or (
            replica_ranks
            and len(replica_ranks) > 1
            and dist.get_rank() != min(replica_ranks)
        ):
            parts.zero_()
        self._check_cp_post_shape(total, post_axes, post)
        return MetricStats(
            parts, (LOSS_SUM,), post=post, post_axes=post_axes, sum_count=True
        )

    def _check_cp_post_shape(
        self, value: torch.Tensor, axes: AxisSpec, post: tuple[MetricStepConfig, ...]
    ) -> None:
        if self.cp_capture is not None and (value.ndim or post):
            _, shape, _ = _token_geometry(axes, value.shape, post)
            if math.prod(shape) != 1:
                raise ValueError(
                    f"Metric '{self.metric.name}' must reduce CP activations to a scalar."
                )

    def _sum_count(
        self,
        value: torch.Tensor,
        batch_dim: int | None,
        *,
        dims: tuple[int, ...] | None = None,
        sharded: bool = False,
        numerator: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if batch_dim is None:
            total = (
                value.sum(dim=dims, dtype=_ACC_DTYPE)
                if numerator is None
                else numerator
            )
            return total, total.new_full((), _dim_numel(value, dims))

        mask = self.token_mask
        assert mask is not None
        feature_dims = tuple(
            d
            for d in (range(value.ndim) if dims is None else dims)
            if d not in (batch_dim, batch_dim + 1)
        )
        per_token = (
            value.sum(dim=feature_dims, keepdim=True, dtype=_ACC_DTYPE)
            if feature_dims
            else value
        )
        total = per_token.masked_fill(
            ~_broadcast_token_mask(mask, batch_dim, value.ndim), 0
        ).sum(dim=dims, dtype=_ACC_DTYPE)
        elements = _dim_numel(value, feature_dims)
        # The prepared count spans CP. For a shard we need its local contribution.
        if sharded or self.num_valid_tokens is None:
            return total, mask.sum(dtype=_ACC_DTYPE) * elements
        return total, total.new_full((), self.num_valid_tokens * elements)

    def _mean_magnitude(
        self, batch_dim: int | None, sharded: bool, magnitudes: torch.Tensor
    ) -> torch.Tensor:
        total, count = self._sum_count(magnitudes, batch_dim, sharded=sharded)
        if sharded:
            assert self.cp_capture is not None
            total, count = self.cp_capture.reduce_cp(
                torch.stack((total, count)), ReduceOp.sum
            ).unbind()
        return total / count.clamp_min(1)

    def _reduce_masked_token_axes(
        self,
        value: torch.Tensor,
        axes: AxisSpec,
        stat: StatOpConfig,
        placement: CPShard | None,
        batch_dim: int,
        *,
        dim: ResolvedDims,
        drop_empty: bool,
        computed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, AxisSpec, CPShard | None]:
        """Reduce a token axis while retaining each logical row or column."""
        from torchtitan.callbacks.metrics.cp_stats.steps import apply_cp_stat

        assert self.token_mask is not None
        dims = _normalized_dims(dim, value.ndim)
        mask_fill: dict[str, float] = {
            StatOpName.SUM: 0,
            StatOpName.MEAN: 0,
            StatOpName.NORM: math.inf if stat.p is not None and stat.p < 0 else 0,
            StatOpName.MAX: -math.inf,
            StatOpName.ABS_MAX: 0,
            StatOpName.MIN: math.inf,
        }
        sequence_order = stat.op in ORDER_STAT_OPS and dims == (batch_dim + 1,)
        if not sequence_order and stat.op not in mask_fill:
            raise ValueError(
                f"Metric '{self.metric.name}': {stat.op} with dim={stat.dim!r} "
                "does not support reducing a masked batch or sequence axis"
            )
        mask = _broadcast_token_mask(self.token_mask, batch_dim, value.ndim)
        sum_stat = StatOpConfig(op=StatOpName.SUM, dim=dim)

        def reduce_axis(tensor: torch.Tensor, op: StatOpConfig):
            if placement is None:
                return apply_stat_op(tensor, axes, op), _remaining_axes(axes, dim), None
            assert self.cp_capture is not None
            return apply_cp_stat(
                tensor, axes, op, self.cp_capture, placement, following_stages=()
            )

        mean = stat.op == StatOpName.MEAN
        if computed is not None:
            result, axes_out, placement_out = computed, _remaining_axes(axes, dim), None
        elif sequence_order and stat.uses_order_histogram:
            if placement is not None:
                assert self.cp_capture is not None
                result, axes_out, placement_out = apply_cp_stat(
                    value,
                    axes,
                    stat,
                    self.cp_capture,
                    placement,
                    following_stages=(),
                    token_mask=self.token_mask,
                    token_batch_dim=batch_dim,
                )
            else:
                (result,) = sequence_histogram_stats(
                    value, batch_dim + 1, (stat,), token_mask=mask
                )
                axes_out, placement_out = _remaining_axes(axes, dim), None
        elif sequence_order:
            values, valid = value, self.token_mask
            placement_out = (
                placement.after_reduction(dims) if placement is not None else None
            )
            if placement is not None and placement.dim in dims:
                assert self.cp_capture is not None
                _check_order_stat_size(
                    stat, self.cp_capture.logical_numel(placement, local_value=value)
                )
                values = self.cp_capture.materialize(value, placement)
                full_mask = self.cp_capture.materialize(mask, placement)
                valid = full_mask.movedim((batch_dim, batch_dim + 1), (0, 1)).reshape(
                    values.size(batch_dim), values.size(batch_dim + 1)
                )
                placement_out = None
            result = _masked_sequence_order(values, valid, batch_dim, stat)
            axes_out = _remaining_axes(axes, dim)
        else:
            result, axes_out, placement_out = reduce_axis(
                value.masked_fill(~mask, mask_fill[stat.op]),
                sum_stat if mean else replace(stat, dim=dim),
            )
        surviving_axes = [
            axis for axis in (batch_dim, batch_dim + 1) if axis not in dims
        ]
        if not mean and not (drop_empty and surviving_axes):
            return result, axes_out, placement_out
        feature_dims = tuple(d for d in dims if d not in (batch_dim, batch_dim + 1))
        shape = value.shape if placement is None else placement.logical_shape
        # The prepared count spans CP and gives one denominator for both token axes.
        if (
            not surviving_axes
            and self.num_valid_tokens is not None
            and shape is not None
        ):
            count = self.num_valid_tokens * math.prod(shape[d] for d in feature_dims)
            return result / count, axes_out, placement_out

        # Count in token space. Features broadcast after the reduction.
        features = math.prod(value.size(d) for d in feature_dims)
        count, _, _ = reduce_axis(mask if features == 1 else mask * features, sum_stat)
        if mean:
            result = result / count
        # A later statistic must exclude an entirely padded row (or column).
        if drop_empty and surviving_axes:
            (axis,) = surviving_axes
            surviving = axis - sum(d < axis for d in dims)
            valid = count.reshape(-1).nonzero().flatten()
            result = result.index_select(surviving, valid)
            if placement_out is not None and placement_out.logical_shape is not None:
                shape = list(placement_out.logical_shape)
                shape[surviving] = valid.numel()
                placement_out = replace(placement_out, logical_shape=tuple(shape))
        return result, axes_out, placement_out

    def _reductions_in(
        self, steps: Iterable[MetricStepConfig]
    ) -> tuple[ReduceStageConfig, ...]:
        return self._active_reductions(
            step.reduce for step in steps if step.reduce is not None
        )

    def _active_reductions(
        self, stages: Iterable[ReduceStageConfig]
    ) -> tuple[ReduceStageConfig, ...]:
        resolved = self._replica_stages
        if resolved is None:
            return tuple(stages)
        return tuple(
            active for stage in stages if (active := resolved.get(stage)) is not None
        )

    def collect_leading_reductions(self) -> tuple[ReduceStageConfig, ...]:
        """Return the rank reductions before the first statistic, if any."""
        plan = self.metric.effective_plan()
        return self._active_reductions(plan.reductions[: plan.num_leading_reductions])

    def compute_after_reductions(
        self,
        value: torch.Tensor,
        axes: AxisSpec,
        *,
        copies: frozenset[int] | None = None,
    ) -> torch.Tensor:
        """Finish a reduce-first metric after its shared leading stages."""
        plan = self.metric.effective_plan()
        remaining = plan.steps[plan.num_leading_reductions :]
        result = self._compute(
            value, axes, defer_full_tensor=False, steps=remaining, copies=copies
        )
        assert result is not None
        return result

    def compute(self, value: MetricValue, axes: AxisSpec) -> torch.Tensor:
        """Run every step inline, collectives included."""
        pending = self._active_reductions(self.metric.effective_plan().reductions)
        self._guard_double_reduction(value, pending)
        result = self._compute(value, axes, defer_full_tensor=False)
        assert result is not None
        return result

    def _compute(
        self,
        value: MetricValue,
        axes: AxisSpec,
        *,
        defer_full_tensor: bool,
        steps: tuple[MetricStepConfig, ...] | None = None,
        copies: frozenset[int] | None = None,
    ) -> torch.Tensor | None:
        result = self._run_steps(
            value,
            axes,
            defer_full_tensor=defer_full_tensor,
            steps=self.metric.effective_steps() if steps is None else steps,
            copies=copies,
            mask_batch_dim=self.token_batch_dim
            if self.token_mask is not None
            else None,
        )
        if result is None:
            return None
        current, _, _, _ = result
        # A surviving sharded value represents a whole-tensor metric.
        if defer_full_tensor and isinstance(current, self.reducer.ragged_tensor_types):
            return None
        return _local_tensor(
            current,
            full_tensor=isinstance(current, self.reducer.sharded_tensor_types),
            dtype=torch.float32,
            shard_stats=self.reducer.shard_stats,
        )

    def _run_steps(
        self,
        value: MetricValue,
        axes: AxisSpec,
        *,
        defer_full_tensor: bool,
        steps: tuple[MetricStepConfig, ...],
        copies: frozenset[int] | None,
        placement: CPShard | None = None,
        mask_batch_dim: int | None = None,
        has_following_stat: bool = False,
    ) -> tuple[MetricValue, AxisSpec, CPShard | None, int | None] | None:
        capture = self.cp_capture if placement is not None else None
        current, current_axes = value, axes
        index = 0
        if self._sequence_prefix is not None:
            length, result = self._sequence_prefix
            prefix = self.metric.effective_plan().stat_prefix[:length]
            if steps[:length] == prefix:
                stat = prefix[-1].stat
                assert stat is not None and isinstance(value, torch.Tensor)
                dim = _resolve_stat_dims(axes, stat, value.ndim)
                assert isinstance(dim, int)
                if mask_batch_dim is None:
                    current, current_axes = result, _remaining_axes(axes, dim)
                else:
                    current, current_axes, placement = self._reduce_masked_token_axes(
                        value,
                        axes,
                        stat,
                        placement,
                        mask_batch_dim,
                        dim=dim,
                        drop_empty=has_following_stat or length < len(steps),
                        computed=result,
                    )
                    mask_batch_dim = None
                index = length
        while index < len(steps):
            step = steps[index]
            index += 1
            if step.kind == MetricStepKind.stat:
                stat = step.stat
                assert stat is not None
                if (
                    capture is not None
                    and index == 1
                    and stat.op == StatOpName.ABS
                    and stat.dim is None
                ):
                    assert isinstance(current, torch.Tensor)
                    current = capture.absolute_values(current, self.metric)
                    continue
                whole_tensor_mask_dim = None
                if stat.dim is None:
                    if stat.op != StatOpName.ABS:
                        whole_tensor_mask_dim, mask_batch_dim = mask_batch_dim, None
                elif mask_batch_dim is not None and stat.op != StatOpName.ABS:
                    assert isinstance(current, torch.Tensor)
                    dim = _resolve_stat_dims(current_axes, stat, current.ndim)
                    assert dim is not None
                    batch_dim = mask_batch_dim
                    if stat.op in _RATIO_STATS:
                        mean_absolute = partial(
                            self._mean_magnitude, batch_dim, placement is not None
                        )
                        current = _ratio_mask(
                            current, stat, mean_absolute=mean_absolute
                        )
                        stat = StatOpConfig(op=StatOpName.MEAN, dim=dim)
                    dims = _normalized_dims(dim, current.ndim)
                    if batch_dim in dims or batch_dim + 1 in dims:
                        current, current_axes, placement = (
                            self._reduce_masked_token_axes(
                                current,
                                current_axes,
                                stat,
                                placement,
                                batch_dim,
                                dim=dim,
                                drop_empty=has_following_stat or index < len(steps),
                            )
                        )
                        mask_batch_dim = None
                        continue
                    mask_batch_dim = batch_dim - sum(d < batch_dim for d in dims)
                if placement is None:
                    result = self._apply_stat(
                        current,
                        current_axes,
                        stat,
                        defer_full_tensor=defer_full_tensor,
                        mask_batch_dim=whole_tensor_mask_dim,
                    )
                    if result is None:
                        return None
                    current = result
                    if stat.dim is not None and stat.op != StatOpName.ABS:
                        current_axes = _remaining_axes(
                            current_axes, current_axes.resolve(stat.dim)
                        )
                    continue

                from torchtitan.callbacks.metrics.cp_stats.steps import (
                    apply_cp_stat,
                    resolve_cp_stat,
                )

                assert capture is not None
                assert isinstance(current, torch.Tensor)
                if whole_tensor_mask_dim is not None and not stat.uses_order_histogram:
                    current, capture, placement = self._masked_cp_stat_input(
                        current, capture, placement, whole_tensor_mask_dim, stat
                    )
                following_stages = ()
                if stat.op == StatOpName.BINCOUNT and not stat.minlength:
                    following_stages = self._reductions_in(
                        takewhile(attrgetter("reduce"), steps[index:])
                    )
                stat = resolve_cp_stat(
                    stat, value=current, axes=current_axes, placement=placement
                )
                current, current_axes, placement = apply_cp_stat(
                    current,
                    current_axes,
                    stat,
                    capture,
                    placement,
                    following_stages=following_stages,
                    token_mask=self.token_mask
                    if whole_tensor_mask_dim is not None
                    else None,
                    token_batch_dim=whole_tensor_mask_dim,
                )
            elif step.kind == MetricStepKind.reduce:
                start = index - 1
                while index < len(steps) and steps[index].kind == MetricStepKind.reduce:
                    index += 1
                stages = self._reductions_in(steps[start:index])
                if (
                    self.token_batch_dim is not None
                    and isinstance(value, torch.Tensor)
                    and isinstance(current, torch.Tensor)
                    and current.ndim
                ):
                    _, _, token_axes = _token_geometry(
                        axes, value.shape, steps[:start], self.token_batch_dim
                    )
                    replicas = (
                        self.reducer.group_ranks("cp")
                        if capture is not None
                        else copies
                    )
                    checks = tuple(
                        replace(stage, op=ReduceOp.max)
                        for stage in stages
                        if (group := self.reducer._resolve_stage(stage)) is not None
                        and (replicas is None or not group.ranks <= replicas)
                    )
                    if not checks and token_axes:
                        continue
                    if checks and token_axes:
                        padded = current.new_tensor(
                            self.token_mask is not None, dtype=torch.int32
                        )
                        if self.reducer.reduce_stages(padded, checks).item():
                            raise ValueError(
                                f"Metric '{self.metric.name}': reduce padded batch and sequence axes before a rank reduction"
                            )
                if defer_full_tensor and isinstance(
                    current, self.reducer.ragged_tensor_types
                ):
                    return None
                if placement is not None:
                    from torchtitan.callbacks.metrics.cp_stats.steps import (
                        prepare_cp_reduction,
                    )

                    assert capture is not None and isinstance(current, torch.Tensor)
                    prepared = prepare_cp_reduction(
                        current, placement, capture=capture, stages=stages
                    )
                    if prepared is None:
                        current = current.float()
                        continue
                    current, placement = prepared
                mask_batch_dim = None
                local = _local_tensor(
                    current,
                    dtype=torch.float32,
                    shard_stats=self.reducer.shard_stats,
                )
                replica_group = self.source_replica_group
                if capture is not None:
                    replica_group = "cp" if placement is None else None
                if copies is None or replica_group is not None:
                    current = self.reducer.reduce_stages(
                        local, stages, replica_group=replica_group
                    )
                else:
                    current, copies = self.reducer.reduce_counting_copies(
                        local, stages, copies
                    )
            else:
                raise ValueError(f"Unknown metric pipeline step kind: {step.kind}")
        return current, current_axes, placement, mask_batch_dim

    def _compute_cp_stats(
        self,
        value: torch.Tensor,
        axes: AxisSpec,
        *,
        accumulate: bool,
    ) -> MetricStats:
        """Execute CP steps and complete or defer the terminal statistic."""
        from torchtitan.callbacks.metrics.cp_stats.accumulation import defer_cp_stat
        from torchtitan.callbacks.metrics.cp_stats.steps import (
            apply_cp_stat,
            resolve_cp_stat,
        )

        capture = self.cp_capture
        assert capture is not None
        _validate_reduce_mode(self.metric)

        plan = self.metric.effective_plan()
        configured = plan.reductions
        reductions = self._active_reductions(configured)
        pending = () if plan.interleaved else reductions
        capture_mean = accumulate and plan.capture_op == ReduceOp.mean
        if capture_mean and capture.logical_weight is None:
            raise ValueError(f"CP capture {capture.name!r} requires a logical shape")
        stat_prefix = plan.stat_prefix
        stat = stat_prefix[-1].stat if stat_prefix and not plan.interleaved else None
        placement = capture.placement
        intermediate = plan.steps if plan.interleaved else stat_prefix[:-1]
        mask_batch_dim = self.token_batch_dim if self.token_mask is not None else None
        if mask_batch_dim is not None and stat is not None and stat.dim is not None:
            intermediate, stat = stat_prefix, None
        numerator = None
        if (
            mask_batch_dim is None
            and accumulate
            and stat is not None
            and len(intermediate) == 1
        ):
            first = intermediate[0].stat
            assert first is not None
            if (
                first.op == StatOpName.ABS
                and first.dim is None
                and stat.op == StatOpName.MEAN
                and stat.dim is None
                and value.is_floating_point()
            ):
                # The L1 norm sums magnitudes without materializing the abs output.
                numerator = torch.linalg.vector_norm(value, ord=1, dtype=_ACC_DTYPE)
                intermediate = ()

        if intermediate:
            result = self._run_steps(
                value,
                axes,
                defer_full_tensor=False,
                steps=intermediate,
                copies=None,
                placement=placement,
                mask_batch_dim=mask_batch_dim,
                has_following_stat=stat is not None,
            )
            assert result is not None
            current, axes, placement, mask_batch_dim = result
            assert isinstance(current, torch.Tensor)
            value = current

        if stat is not None:
            if placement is not None:
                stat = resolve_cp_stat(
                    stat, value=value, axes=axes, placement=placement
                )
            if (
                placement is not None
                and mask_batch_dim is not None
                and not stat.uses_order_histogram
            ):
                assert self.token_mask is not None and self.num_valid_tokens is not None
                if stat.op == StatOpName.MEAN and accumulate:
                    numerator, _ = self._sum_count(value, mask_batch_dim)
                    count = self.num_valid_tokens * _elements_per_token(
                        placement.logical_shape or value.shape, mask_batch_dim
                    )
                    placement = CPShard(0, logical_shape=(count,))
                else:
                    value, capture, placement = self._masked_cp_stat_input(
                        value, capture, placement, mask_batch_dim, stat
                    )
            loss_stage = None
            if accumulate and stat.dim is None and len(configured) == len(pending) == 1:
                (configured_stage,) = configured
                (active_stage,) = pending
                # A composite group can also resolve to loss, so check the configured group.
                uses_loss_group = configured_stage.group in ("loss", ("loss",))
                if uses_loss_group and active_stage.op == _TERMINAL_REDUCTIONS.get(
                    stat.op
                ):
                    loss_stage = active_stage
            if placement is not None and accumulate:
                # Capture weights refer to the input, even after a feature reduction.
                assert self.cp_capture is not None
                deferred = defer_cp_stat(
                    value,
                    stat,
                    self.cp_capture,
                    placement,
                    pending=pending,
                    loss=loss_stage,
                    capture_mean=capture_mean,
                    numerator=numerator,
                )
                if deferred is not None:
                    return deferred
            if capture.empty_tokens and stat.dim is None:
                value = _empty_stat_value(value, plan.capture_op)
                placement = None
            elif placement is None:
                result = self._apply_stat(
                    value, axes, stat, mask_batch_dim=mask_batch_dim
                )
                assert result is not None
                value = result
            else:
                value, _, placement = apply_cp_stat(
                    value,
                    axes,
                    stat,
                    capture,
                    placement,
                    following_stages=pending,
                    token_mask=self.token_mask if mask_batch_dim is not None else None,
                    token_batch_dim=mask_batch_dim,
                )

        if placement is not None or value.numel() != 1:
            raise ValueError(
                f"Metric '{self.metric.name}' must reduce CP activations to a "
                "scalar. Add a statistic that reduces the remaining axes."
            )
        return MetricStats(
            value.float(),
            pending,
            replica_ranks=self.reducer.cp_result_replicas(pending),
        )

    def compute_stats(
        self,
        value: MetricValue,
        axes: AxisSpec,
        *,
        full_value: torch.Tensor | None = None,
        defer_full_tensor: bool = False,
        replica_ranks: frozenset[int] | None = None,
        accumulate: bool = False,
        local_histograms: dict[bool, PreparedOrder] | None = None,
    ) -> MetricStats | None:
        """Run what can run now; return the deferred remainder of the chain.

        With ``defer_full_tensor``, return None if a ragged input needs the
        full tensor. The caller can finish shard-only metrics first, then
        rerun this metric with a shared ``full_value``.

        Three shapes, in the order they are tried:

        - ``[stat..., reduce...]`` (the shorthand form): stats run eagerly,
          the trailing reductions come back as pending stages. They act on
          the computed scalar, so ``finalize_pending_reductions`` fuses them
          across records — one collective per (group, op) chain.
        - ``[reduce..., stat...]``: ordinary tensors run the chain at capture
          time when accumulating, so each capture contributes its final stat.
          Otherwise the chain is deferred to batch_end to fuse reductions
          across records. Sharded tensors return None.
        - anything else (a reduce between stats): the fully inline
          ``compute``, nothing deferred.
        """
        plan = self.metric.effective_plan()
        first = plan.first_stat
        if (
            first is not None
            and first.op in ORDER_STAT_OPS
            and isinstance(value, torch.Tensor)
        ):
            shape = value.shape
            if self.cp_capture is not None:
                shape = self.cp_capture.placement.logical_shape
            if shape is not None:
                numel = math.prod(shape)
                if (
                    self.num_valid_tokens is not None
                    and self.token_batch_dim is not None
                    and first.dim is None
                ):
                    numel = self.num_valid_tokens * _elements_per_token(
                        shape, self.token_batch_dim
                    )
                _check_order_stat_size(first, numel)
        if (
            self.token_batch_dim is not None
            and type(value) is torch.Tensor
            and full_value is None
        ):
            pooled = self._token_loss_stats(value, axes, replica_ranks)
            if pooled is not None:
                return pooled
        if (
            self.cp_capture is not None
            and full_value is None
            and isinstance(value, torch.Tensor)
        ):
            return self._compute_cp_stats(value, axes, accumulate=accumulate)

        steps = plan.steps
        pending = self._active_reductions(plan.reductions)
        current_value = full_value if full_value is not None else value
        if (
            type(value) is torch.Tensor
            and full_value is None
            and not plan.interleaved
            and not isinstance(value, self.reducer.ragged_tensor_types)
        ):
            _validate_reduce_mode(self.metric)
            stat = plan.stat_prefix[-1].stat if plan.stat_prefix else None
            order = plan.order_stat
            if (
                local_histograms is not None
                and order is not None
                and len(plan.stat_prefix) == (2 if plan.order_uses_abs else 1)
                and order.dim is None
            ):
                if self.token_mask is not None and self.num_valid_tokens == 0:
                    return MetricStats(
                        _empty_stat_value(value, plan.capture_op), pending
                    )
                absolute = plan.order_uses_abs
                histogram = local_histograms.get(absolute)
                if histogram is None:
                    mask = None
                    if self.token_mask is not None:
                        assert self.token_batch_dim is not None
                        mask = _broadcast_token_mask(
                            self.token_mask, self.token_batch_dim, value.ndim
                        )
                    histogram = build_order_histogram(
                        value.abs() if absolute else value,
                        token_mask=mask,
                    )
                    local_histograms[absolute] = histogram
                return MetricStats(histogram.compute(order).float(), pending)
            if stat is not None and self.token_mask is not None:
                scalar_stat = stat.dim is None and stat.op != StatOpName.ABS
                prefix = self._run_steps(
                    value,
                    axes,
                    defer_full_tensor=False,
                    steps=plan.stat_prefix[:-1] if scalar_stat else plan.stat_prefix,
                    copies=None,
                    mask_batch_dim=self.token_batch_dim
                    if self.token_mask is not None
                    else None,
                    has_following_stat=scalar_stat,
                )
                assert prefix is not None
                value, axes, _, mask_batch_dim = prefix
                assert isinstance(value, torch.Tensor)
                if not scalar_stat:
                    return MetricStats(value.float(), pending)
                if self.num_valid_tokens == 0:
                    return MetricStats(
                        _empty_stat_value(value, plan.capture_op), pending
                    )
                result = self._apply_stat(
                    value, axes, stat, mask_batch_dim=mask_batch_dim
                )
                assert result is not None
                return MetricStats(result.float(), pending)
            if self._sequence_prefix is not None:
                output = self._run_steps(
                    current_value,
                    axes,
                    steps=plan.stat_prefix,
                    copies=None,
                    defer_full_tensor=False,
                )
                assert output is not None and isinstance(output[0], torch.Tensor)
                return MetricStats(output[0].float(), pending)
            return MetricStats(
                _compute_local_stats(current_value, axes, plan.stat_prefix), pending
            )

        sharded = isinstance(value, self.reducer.sharded_tensor_types)
        self._guard_double_reduction(value, pending)
        if (
            len(steps) == 2
            and isinstance(value, self.reducer.ragged_tensor_types)
            and self.metric.dtensor_mode == DTensorMode.partial_stats
            and steps[0].stat is not None
            and steps[0].stat.op == StatOpName.NORM
            and steps[0].stat.dim is not None
            and steps[1].stat is not None
            and steps[1].stat.op == StatOpName.MEAN
            and steps[1].stat.dim is None
        ):
            norms = _partial_stat_op(value, axes, steps[0].stat, self.reducer)
            if norms is not None:
                return MetricStats(norms.mean(dtype=torch.float32))

        if steps and steps[0].kind == MetricStepKind.reduce and sharded:
            if self.metric.reduce.mode != ReduceMode.online:
                raise ValueError(
                    f"Metric '{self.metric.name}' requests reduce mode "
                    f"'{self.metric.reduce.mode}', but only ReduceMode.online "
                    "is supported for reduce-first metrics of sharded tensors."
                )
            assert full_value is None
            return None

        if plan.interleaved:
            if self.metric.reduce.mode != ReduceMode.online:
                raise ValueError(
                    f"Metric '{self.metric.name}' interleaves a stat after a "
                    "reduce; that requires the online collective and cannot "
                    f"run with reduce mode '{self.metric.reduce.mode}'."
                )
            prefix = plan.num_leading_reductions
            if (
                not accumulate
                and prefix == len(plan.reductions)
                and self.token_batch_dim is None
            ):
                # Sharded tensors are routed away above: the copies of their
                # gathered value must be counted once, which these fused
                # deferred collectives cannot do.
                return MetricStats(
                    _local_tensor(
                        value,
                        full_tensor=sharded,
                        dtype=torch.float32,
                        shard_stats=self.reducer.shard_stats,
                    ),
                    pending,
                    tuple(steps[prefix:]),
                )
            result = self._compute(
                current_value,
                axes,
                defer_full_tensor=defer_full_tensor,
                copies=replica_ranks,
            )
            return MetricStats(result) if result is not None else None

        _validate_reduce_mode(self.metric)
        result = self._compute(
            current_value,
            axes,
            steps=plan.stat_prefix,
            defer_full_tensor=defer_full_tensor,
            copies=replica_ranks,
        )
        if result is None:
            return None
        return MetricStats(result, pending)

    def _guard_double_reduction(
        self, value: MetricValue, pending: tuple[ReduceStageConfig, ...]
    ) -> None:
        """Refuse a sum over shard axes already combined by partial_stats."""
        if (
            not pending
            or self.metric.dtensor_mode != DTensorMode.partial_stats
            or not isinstance(value, self.reducer.sharded_tensor_types)
            or self.metric.effective_steps()[0].reduce is not None
        ):
            return
        shard_axes = set(_dtensor_reduce_groups(value, self.reducer.shard_stats) or ())
        if not shard_axes:
            return
        for stage in pending:
            if stage.op != ReduceOp.sum:
                continue
            group = self.reducer._resolve_stage(stage)
            if group is not None and any(
                axis == "world"
                or shard_axes.intersection(_GROUP_SHARD_AXES.get(axis, (axis,)))
                for axis in group.axes
            ):
                raise ValueError(
                    f"Metric '{self.metric.name}': partial_stats already combined "
                    f"shard axes {sorted(shard_axes)}, and sum over group "
                    f"{stage.group!r} would count the result again."
                )

    def _apply_stat(
        self,
        value: MetricValue,
        axes: AxisSpec,
        op: StatOpConfig,
        *,
        defer_full_tensor: bool = False,
        mask_batch_dim: int | None = None,
    ) -> torch.Tensor | None:
        full_tensor = False
        if self.metric.dtensor_mode == DTensorMode.partial_stats and isinstance(
            value, self.reducer.sharded_tensor_types
        ):
            result = _partial_stat_op(value, axes, op, self.reducer)
            if result is not None:
                return result
            _warn_full_tensor_fallback(self.metric, op, value)
            if defer_full_tensor and isinstance(
                value, self.reducer.ragged_tensor_types
            ):
                return None
            full_tensor = True
        local = _local_tensor(
            value,
            full_tensor=full_tensor,
            shard_stats=self.reducer.shard_stats,
        )
        if mask_batch_dim is not None:
            assert self.token_mask is not None
            if op.op in (StatOpName.MEAN, StatOpName.SUM):
                total, count = self._sum_count(local, mask_batch_dim)
                return total / count if op.op == StatOpName.MEAN else total
            if (
                self.num_valid_tokens
                and op.op in _EXTREMA_REDUCE_OPS
                and local.is_floating_point()
            ):
                local = _masked_extrema_input(
                    local, self.token_mask, mask_batch_dim, op.op
                )
                return apply_stat_op(local, axes, op)
            mask = _broadcast_token_mask(self.token_mask, mask_batch_dim, local.ndim)
            if op.uses_order_histogram:
                return build_order_histogram(local, token_mask=mask).compute(op)
            local = local.masked_select(mask)
        return apply_stat_op(local, axes, op)


def _share_local_sequence_stats(
    value: torch.Tensor,
    axes: AxisSpec,
    pipelines: list[MetricPipeline],
    token_mask: torch.Tensor | None,
    batch_dim: int | None,
) -> None:
    groups: dict[bool, dict[StatOpConfig, list[MetricPipeline]]] = {}
    for pipeline in pipelines:
        plan = pipeline.metric.effective_plan()
        stat = plan.order_stat
        if stat is not None and stat.dim == "sequence":
            groups.setdefault(plan.order_uses_abs, {}).setdefault(stat, []).append(
                pipeline
            )

    for absolute, compatible in groups.items():
        if sum(map(len, compatible.values())) < 2:
            continue
        dim = _resolve_stat_dims(axes, next(iter(compatible)), value.ndim)
        assert isinstance(dim, int)
        mask = None
        if token_mask is not None:
            assert batch_dim is not None
            if dim != batch_dim + 1:
                continue
            mask = _broadcast_token_mask(token_mask, batch_dim, value.ndim)
        results = sequence_histogram_stats(
            value.abs() if absolute else value, dim, tuple(compatible), token_mask=mask
        )
        for consumers, result in zip(compatible.values(), results, strict=True):
            for pipeline in consumers:
                pipeline._sequence_prefix = (1 + int(absolute), result)


def compute_sample_stats(
    sample: Sample,
    *,
    reducer: ParallelReducer,
    accumulate: bool,
) -> tuple[dict[int, MetricStats], float, frozenset[int] | None]:
    """Evaluate the sample's metrics with shared fallback materialization."""
    value = sample.value
    cp_capture = None
    weight = 1.0
    token_mask, batch_dim, num_valid_tokens = (
        sample.token_mask,
        sample.token_batch_dim,
        sample.num_valid_tokens,
    )
    if isinstance(value, torch.Tensor):
        if isinstance(value, Float8BlockwiseQTensor):
            value = _local_tensor(value)
        value = value.detach()
        if not value.is_floating_point():
            value = value.float()
        if sample.cp_shard is not None:
            value, cp_capture = CPCapture.from_sample(sample, value, reducer=reducer)
        weight = float(value.numel())
        shape: tuple[int, ...] = value.shape
        if cp_capture is not None:
            shape = cp_capture.placement.logical_shape or shape
            if cp_capture.logical_weight is not None:
                weight = cp_capture.logical_weight
        if token_mask is not None:
            assert batch_dim is not None and num_valid_tokens is not None
            weight = num_valid_tokens * _elements_per_token(shape, batch_dim)
            if cp_capture is not None:
                if cp_capture.placement.batch_dim is not None:
                    token_mask = token_mask[:, : value.size(batch_dim + 1)]
                cp_capture.logical_weight = weight
                cp_capture.empty_tokens = weight == 0
    replica_ranks = None
    if sample.replica_group is not None:
        replica_ranks = reducer.group_ranks(sample.replica_group)
    stats = reducer.shard_stats
    ragged = isinstance(value, reducer.ragged_tensor_types)
    source_replica_group = (
        sample.replica_group
        if replica_ranks is not None
        and not isinstance(value, reducer.sharded_tensor_types)
        else None
    )
    pipelines = [
        MetricPipeline(
            metric,
            reducer,
            cp_capture=cp_capture,
            source_replica_group=source_replica_group,
            token_batch_dim=batch_dim,
            token_mask=token_mask,
            num_valid_tokens=num_valid_tokens,
        )
        for metric in sample.metrics
    ]

    if (
        type(value) is torch.Tensor
        and cp_capture is None
        and len(pipelines) > 1
        and "sequence" in sample.axes.names
    ):
        _share_local_sequence_stats(
            value, sample.axes, pipelines, token_mask, batch_dim
        )

    results: dict[int, MetricStats] = {}
    # All pipelines below see the same local tensor and token mask.
    local_histograms: dict[bool, PreparedOrder] = {}
    deferred = []
    for index, pipeline in enumerate(pipelines):
        result = pipeline.compute_stats(
            value,
            sample.axes,
            defer_full_tensor=ragged,
            replica_ranks=replica_ranks,
            accumulate=accumulate,
            local_histograms=local_histograms,
        )
        if result is None:
            deferred.append(index)
        else:
            results[index] = result
    if deferred:
        assert isinstance(value, torch.Tensor)
        reduce_first: dict[tuple[ReduceStageConfig, ...], list[int]] = {}
        other_deferred = []
        for index in deferred:
            prefix = pipelines[index].collect_leading_reductions()
            if prefix:
                reduce_first.setdefault(prefix, []).append(index)
            else:
                other_deferred.append(index)
        full_value = _local_tensor(
            value, full_tensor=True, dtype=torch.float32, shard_stats=stats
        )
        try:
            for index in other_deferred:
                pipeline = pipelines[index]
                result = pipeline.compute_stats(
                    value,
                    sample.axes,
                    full_value=full_value,
                    replica_ranks=replica_ranks,
                    accumulate=accumulate,
                )
                assert result is not None
                results[index] = result
            # Share each leading reduction within this sample, then
            # release its full-sized result before the next prefix.
            copies = reducer.ranks_of(value.device_mesh)
            if replica_ranks is not None:
                copies = copies | replica_ranks
            for prefix, indices in reduce_first.items():
                reduced, reduced_copies = reducer.reduce_counting_copies(
                    full_value, prefix, copies
                )
                for index in indices:
                    pipeline = pipelines[index]
                    results[index] = MetricStats(
                        pipeline.compute_after_reductions(
                            reduced, sample.axes, copies=reduced_copies
                        ),
                    )
                del reduced
        finally:
            del full_value
    return results, weight, replica_ranks
