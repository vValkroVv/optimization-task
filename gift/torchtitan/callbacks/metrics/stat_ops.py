"""Tensor reductions and statistic formulas for local and sharded captures."""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from torchtitan.config.schema.callbacks.metrics.sample import (
    ReduceOp,
    StatOpConfig,
    StatOpName,
    ThresholdCmp,
)


if TYPE_CHECKING:
    from torchtitan.callbacks.metrics.cp_stats.stat_shards import _SequenceAlignment

ResolvedDims = int | tuple[int, ...]
_ACC_DTYPE = torch.float64
_EPS = 1e-12

_COUNT_MASKS = {
    StatOpName.NONZERO_COUNT: lambda value: value != 0,
    StatOpName.NAN_COUNT: torch.isnan,
    StatOpName.INF_COUNT: torch.isinf,
}
_RATIO_MASKS = {
    StatOpName.ZERO_RATIO: lambda value: value == 0,
    StatOpName.FINITE_RATIO: torch.isfinite,
    StatOpName.POSITIVE_RATIO: lambda value: value > 0,
}
_RATIO_STATS = {*_RATIO_MASKS, StatOpName.ACTABS, StatOpName.ACTREL}
_EXTREMA_REDUCE_OPS = {
    StatOpName.MIN: ReduceOp.min,
    StatOpName.MAX: ReduceOp.max,
    StatOpName.ABS_MAX: ReduceOp.max,
}

_SUM_COUNT_STATS = frozenset(
    {StatOpName.SUM, StatOpName.MEAN, StatOpName.RMS, *_RATIO_MASKS}
)
_MOMENT_STATS = frozenset(
    {StatOpName.STD, StatOpName.VAR, StatOpName.KURTOSIS, StatOpName.CV}
)


def _normalized_dims(dim: ResolvedDims, ndim: int) -> tuple[int, ...]:
    dims = (dim,) if isinstance(dim, int) else dim
    return tuple(d if d >= 0 else ndim + d for d in dims)


def _broadcast_token_mask(
    mask: torch.Tensor, batch_dim: int, ndim: int
) -> torch.Tensor:
    return mask.view((1,) * batch_dim + mask.shape + (1,) * (ndim - batch_dim - 2))


def _dim_numel(value: torch.Tensor, dim: ResolvedDims | None) -> int:
    if dim is None:
        return value.numel()
    dims = (dim,) if isinstance(dim, int) else dim
    return math.prod(value.shape[d] for d in dims)


def _abs_max(value: torch.Tensor, dim: ResolvedDims | None) -> torch.Tensor:
    if (
        dim is None
        and value.is_floating_point()
        and not value.requires_grad
        and value.numel()
    ):
        return torch.linalg.vector_norm(value, ord=math.inf)
    return value.abs().amax(dim=dim)


def pack_extremum(
    values: tuple[torch.Tensor, ...], op: ReduceOp, *, check_empty: bool = False
) -> torch.Tensor:
    """Carry a shared NaN flag for extrema of the same input."""
    minimum = op == ReduceOp.min
    identity = math.inf if minimum else -math.inf
    nan = values[0].isnan()
    flag = nan.to(values[0].dtype)
    if check_empty:
        # The scalar flag distinguishes empty (0), valid (1), and NaN (2).
        flag.add_(1)
    parts = [value.masked_fill(nan, identity) for value in values]
    return torch.stack((*parts, -flag if minimum else flag), dim=-1)


def unpack_extremum(packed: torch.Tensor) -> torch.Tensor:
    values, flags = packed.unbind(-1)
    return values.masked_fill(flags != 0, math.nan)


@dataclass(frozen=True, slots=True)
class StatReduction:
    """A reduction over the selected logical dimensions of a capture."""

    rows: tuple[torch.Tensor, ...]
    dim: ResolvedDims | None
    all_reduce: Callable[[torch.Tensor, ReduceOp], torch.Tensor] | None = None
    alignment: "_SequenceAlignment | None" = None
    logical_count: int | None = None

    def combine(
        self,
        parts: Iterable[torch.Tensor],
        op: ReduceOp = ReduceOp.sum,
        *,
        divisor: int = 1,
    ) -> torch.Tensor:
        parts = tuple(parts)
        local = parts[0] if self.alignment is None else self.alignment.merge(parts, op)
        if divisor != 1:
            local = local / divisor
        return local if self.all_reduce is None else self.all_reduce(local, op)

    def sum(self, *, dtype: torch.dtype = _ACC_DTYPE) -> torch.Tensor:
        return self.combine(row.sum(dim=self.dim, dtype=dtype) for row in self.rows)

    def element_count(self) -> int:
        if self.all_reduce is None:
            return _dim_numel(self.rows[0], self.dim)
        if self.logical_count is None:
            raise ValueError(
                "A CP statistic with a denominator requires a logical shape"
            )
        return self.logical_count

    def average(
        self, numerator: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        divisor = max(1, self.element_count())
        return self.combine((numerator(row) for row in self.rows), divisor=divisor)

    def mean(
        self, *, dtype: torch.dtype = _ACC_DTYPE, zero_if_empty: bool = False
    ) -> torch.Tensor:
        if self.all_reduce is None:
            row = self.rows[0]
            if zero_if_empty and not row.numel():
                return row.sum(dim=self.dim, dtype=dtype)
            return row.mean(dim=self.dim, dtype=dtype)
        count = self.element_count()
        return self.combine(
            (row.sum(dim=self.dim, dtype=dtype) for row in self.rows),
            divisor=max(1, count) if zero_if_empty else count,
        )

    def extrema(
        self, *ops: ReduceOp, absolute: bool = False
    ) -> tuple[torch.Tensor, ...]:
        dim = self.dim
        row = self.rows[0]

        def local(row: torch.Tensor, op: ReduceOp) -> torch.Tensor:
            if absolute and op == ReduceOp.max:
                return _abs_max(row, dim)
            if absolute:
                row = row.abs()
            return row.amin(dim=dim) if op == ReduceOp.min else row.amax(dim=dim)

        if self.all_reduce is None:
            return tuple(local(row, op) for op in ops)

        # A pair uses MAX for both the negated minimum and the maximum.
        collective = ops[0] if len(ops) == 1 else ReduceOp.max
        minimum = collective == ReduceOp.min
        identity = math.inf if minimum else -math.inf
        count = self.logical_count
        check_empty = count is None and dim is None
        if count is None and not check_empty:
            local_count = row.new_tensor(_dim_numel(row, dim), dtype=torch.int64)
            count = int(self.all_reduce(local_count, ReduceOp.sum).item())

        def pack(row: torch.Tensor) -> torch.Tensor:
            if count != 0 and not _dim_numel(row, dim):
                dims = (
                    _normalized_dims(dim, row.ndim)
                    if dim is not None
                    else range(row.ndim)
                )
                shape = tuple(size for d, size in enumerate(row.shape) if d not in dims)
                packed = row.new_full((*shape, len(ops) + 1), identity)
                packed[..., -1].zero_()
                return packed
            values = tuple(
                local(row, op) if op == collective else -local(row, op) for op in ops
            )
            return pack_extremum(values, collective, check_empty=check_empty)

        *values, flag = self.combine(map(pack, self.rows), collective).unbind(-1)
        if check_empty and not row.numel() and flag.item() == 0:
            # Every rank was empty. Preserve the native reduction error.
            return tuple(local(row, op) for op in ops)
        nan = flag.abs() > 1 if check_empty else flag != 0
        return tuple(
            (value if op == collective else -value).masked_fill(nan, math.nan)
            for op, value in zip(ops, values, strict=True)
        )

    def broadcast(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return one broadcastable copy of a reduced tensor for each local row."""
        if self.dim is None:
            return (value,)
        dims = sorted(_normalized_dims(self.dim, self.rows[0].ndim))
        parts = (value,) if self.alignment is None else self.alignment.split(value)
        expanded = []
        for part in parts:
            for dim in dims:
                part = part.unsqueeze(dim)
            expanded.append(part)
        return tuple(expanded)


def _threshold_mask(
    abs_values: torch.Tensor, bar: torch.Tensor | float, cmp: ThresholdCmp
) -> torch.Tensor:
    return abs_values.gt(bar) if cmp == ThresholdCmp.gt else abs_values.lt(bar)


def _threshold_hits(
    abs_values: torch.Tensor, bar: torch.Tensor, cmp: ThresholdCmp
) -> torch.Tensor:
    """Count of |x| beyond ``bar`` in fp64; 0 for an empty local shard."""
    return _threshold_mask(abs_values, bar, cmp).sum(dtype=_ACC_DTYPE)


def _ratio_mask(
    value: torch.Tensor,
    op: StatOpConfig,
    *,
    mean_absolute: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    if op.op in _RATIO_MASKS:
        return _RATIO_MASKS[op.op](value)
    if op.threshold is None:
        raise ValueError(f"{op.op} requires a threshold")
    magnitudes = value.abs()
    threshold = op.threshold
    if op.op == StatOpName.ACTREL:
        assert mean_absolute is not None
        threshold = threshold * mean_absolute(magnitudes)
    return _threshold_mask(magnitudes, threshold, op.cmp)


def _sum_squares(value: torch.Tensor, dim: ResolvedDims | None = None) -> torch.Tensor:
    return torch.linalg.vector_norm(value, ord=2, dim=dim, dtype=_ACC_DTYPE).square()


def _stat_numerator(
    value: torch.Tensor,
    op: StatOpConfig,
    *,
    mean_absolute: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute one shard's additive contribution to a whole-tensor statistic."""
    if op.op == StatOpName.RMS:
        return _sum_squares(value)
    if op.op in (StatOpName.SUM, StatOpName.MEAN):
        return value.sum(dtype=_ACC_DTYPE)
    return _ratio_mask(value, op, mean_absolute=mean_absolute).sum(dtype=_ACC_DTYPE)


def _norm(reduction: StatReduction, *, p: float) -> torch.Tensor:
    dim = reduction.dim
    if reduction.all_reduce is None:
        return torch.linalg.vector_norm(
            reduction.rows[0], ord=p, dim=dim, dtype=_ACC_DTYPE
        )
    if math.isinf(p):
        op = ReduceOp.min if p < 0 else ReduceOp.max
        (extreme,) = reduction.extrema(op, absolute=True)
        return extreme.to(_ACC_DTYPE)

    def power_sum(row: torch.Tensor) -> torch.Tensor:
        if p == 0:
            return torch.count_nonzero(row, dim=dim).to(_ACC_DTYPE)
        if p < 0:
            # A negative-order vector norm rejects an empty local shard.
            return row.abs().to(_ACC_DTYPE).pow(p).sum(dim=dim)
        return torch.linalg.vector_norm(row, ord=p, dim=dim, dtype=_ACC_DTYPE).pow(p)

    powers = reduction.combine(power_sum(row) for row in reduction.rows)
    return powers if p == 0 else powers.pow(1.0 / p)


def _rms(reduction: StatReduction) -> torch.Tensor:
    return reduction.average(lambda row: _sum_squares(row, reduction.dim)).sqrt()


def _entropy(value: torch.Tensor, reduction: StatReduction) -> torch.Tensor:
    dim = reduction.dim
    if reduction.all_reduce is None:
        probs = value / value.sum(dim=dim, keepdim=True).clamp_min(_EPS)
        return -(probs * probs.clamp_min(_EPS).log()).sum(dim=dim)
    total = reduction.sum().to(value.dtype).clamp_min(_EPS)
    parts = []
    for row, normalizer in zip(reduction.rows, reduction.broadcast(total), strict=True):
        probs = row / normalizer
        parts.append(
            -(probs * probs.clamp_min(_EPS).log()).sum(dim=dim, dtype=_ACC_DTYPE)
        )
    return reduction.combine(parts).to(value.dtype)


def _raw_entropy_norm(value: torch.Tensor, reduction: StatReduction) -> torch.Tensor:
    dim = reduction.dim
    count = reduction.element_count()
    if reduction.all_reduce is None:
        entropy = -(value * value.clamp_min(_EPS).log()).sum(dim=dim)
        return entropy / math.log(count) if count > 1 else entropy
    entropy = reduction.combine(
        -(row * row.clamp_min(_EPS).log()).sum(dim=dim, dtype=_ACC_DTYPE)
        for row in reduction.rows
    ).to(value.dtype)
    if count > 1:
        entropy = (entropy.to(_ACC_DTYPE) / math.log(count)).to(value.dtype)
    return entropy


def _max_vio(value: torch.Tensor, reduction: StatReduction) -> torch.Tensor:
    (high,) = reduction.extrema(ReduceOp.max)
    mean = _native_mean(value, reduction)
    return (high - mean) / mean.clamp_min(1.0)


def _max_min(reduction: StatReduction, *, ratio: bool) -> torch.Tensor:
    low, high = reduction.extrema(ReduceOp.min, ReduceOp.max)
    if not ratio:
        return high - low
    return torch.where(low > 0, high / low, torch.full_like(high, float("inf")))


def _count(
    value: torch.Tensor,
    dim: ResolvedDims | None,
    *,
    shape: tuple[int, ...] | None = None,
) -> torch.Tensor:
    shape = value.shape if shape is None else shape
    if dim is None:
        return value.new_full((), math.prod(shape), dtype=_ACC_DTYPE)
    dims = (dim,) if isinstance(dim, int) else dim
    count = math.prod(shape[d] for d in dims)
    reduced = _normalized_dims(dims, len(shape))
    output_shape = tuple(size for d, size in enumerate(shape) if d not in reduced)
    return value.new_full(output_shape, count, dtype=_ACC_DTYPE)


def _native_mean(value: torch.Tensor, reduction: StatReduction) -> torch.Tensor:
    if reduction.all_reduce is None:
        return value.mean(dim=reduction.dim)
    dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
    return reduction.mean(dtype=dtype).to(value.dtype)


def _moment_stat(
    value: torch.Tensor,
    reduction: StatReduction,
    name: str,
    *,
    cv_use_center: bool = False,
) -> torch.Tensor:
    dim = reduction.dim
    orders = (2, 4) if name == StatOpName.KURTOSIS else (2,)
    count = reduction.element_count()
    denominator = max(1, count)
    # Center before summing powers to preserve small deviations from a large mean.
    if reduction.all_reduce is None:
        total = center = value.mean(dim=dim, dtype=_ACC_DTYPE)
    else:
        total = reduction.sum()
        center = total / denominator
    parts = (
        _centered_moment_sums(row, mean, dim, orders)
        for row, mean in zip(reduction.rows, reduction.broadcast(center), strict=True)
    )
    moments = reduction.combine(parts) / denominator
    variance = moments[..., 0]
    if name == StatOpName.VAR:
        return variance
    if name == StatOpName.KURTOSIS:
        return _kurtosis(moments)
    std = variance.sqrt()
    if name == StatOpName.STD:
        return std
    if cv_use_center:
        # DTensor CV uses the FP64 center and returns zero for empty tensors.
        mean = center
    elif reduction.all_reduce is not None:
        mean = (total / count).to(value.dtype)
    else:
        mean = value.mean(dim=dim)
    return std / mean.abs().clamp_min(_EPS)


def _kurtosis(moments: torch.Tensor) -> torch.Tensor:
    variance, fourth = moments.unbind(-1)
    return fourth / variance.square().clamp_min(_EPS**2)


def _centered_moment_sums(
    value: torch.Tensor,
    center: torch.Tensor,
    dim: ResolvedDims | None,
    orders: tuple[int, ...],
) -> torch.Tensor:
    centered = _centered_residual(value, center)
    return torch.stack(
        [
            torch.linalg.vector_norm(
                centered, ord=order, dim=dim, dtype=_ACC_DTYPE
            ).pow(order)
            for order in orders
        ],
        dim=-1,
    )


def _centered_residual(value: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """``value - mean`` as a fresh fp32 tensor, without mutating ``value``."""
    mean32 = mean.to(torch.float32)
    if value.dtype == torch.float32:
        return value - mean32
    centered = value.to(torch.float32)
    centered.sub_(mean32)
    return centered
