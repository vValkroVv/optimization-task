"""Prepare and finish deferred statistics for context-parallel captures."""

import math
from collections import defaultdict
from itertools import chain

import torch

from torchtitan.callbacks.metrics.reducers import (
    CP_SUM,
    LOSS_MEAN,
    LOSS_SUM,
    ParallelReducer,
    sum_cp_buffer_,
)
from torchtitan.callbacks.metrics.sample import CPShard
from torchtitan.callbacks.metrics.stat_ops import (
    _ACC_DTYPE,
    _RATIO_STATS,
    _stat_numerator,
    _SUM_COUNT_STATS,
)
from torchtitan.callbacks.metrics.stats import (
    apply_stat_op,
    CPContribution,
    MetricStats,
)
from torchtitan.callbacks.metrics.cp_stats.capture_layout import CPCapture
from torchtitan.config.schema.callbacks.metrics.sample import (
    AxisSpec,
    ReduceOp,
    ReduceStageConfig,
    StatOpConfig,
    StatOpName,
)

_DEFERRED_STATS = _SUM_COUNT_STATS | _RATIO_STATS


def defer_cp_stat(
    value: torch.Tensor,
    stat: StatOpConfig,
    capture: CPCapture,
    placement: CPShard,
    *,
    pending: tuple[ReduceStageConfig, ...],
    loss: ReduceStageConfig | None,
    capture_mean: bool,
    numerator: torch.Tensor | None = None,
) -> MetricStats | None:
    if loss is not None and (
        loss.op == ReduceOp.sum
        or capture.empty_tokens
        or (placement.logical_shape is not None and 0 not in placement.logical_shape)
    ):
        if value.numel() or loss.op == ReduceOp.sum:
            value = apply_stat_op(value, AxisSpec(), stat)
        else:
            value = value.new_tensor(math.inf if loss.op == ReduceOp.min else -math.inf)
        return MetricStats(value, (loss,))
    eligible = _DEFERRED_STATS if capture_mean else (StatOpName.SUM, StatOpName.MEAN)
    if stat.op not in eligible or stat.dim is not None:
        return None
    capture_size = capture.logical_numel(capture.placement)
    denominator = capture_size
    if stat.op == StatOpName.SUM:
        denominator = 1
    elif placement is not capture.placement:
        denominator = capture.logical_numel(placement)

    if numerator is None:

        def mean_absolute(magnitudes: torch.Tensor) -> torch.Tensor:
            total = capture.reducer.reduce_stage(
                magnitudes.sum(dtype=_ACC_DTYPE), CP_SUM
            )
            return total / max(1, denominator)

        numerator = _stat_numerator(value, stat, mean_absolute=mean_absolute)

    is_mean = stat.op == StatOpName.MEAN
    fuse_loss_mean = stat.op in _RATIO_STATS or (
        is_mean and capture_mean and pending == (LOSS_MEAN,)
    )
    divisor = denominator if is_mean else max(1, denominator)
    if not divisor:
        numerator = numerator / divisor
    use_capture_weight = (is_mean or fuse_loss_mean) and divisor == capture_size
    return MetricStats(
        numerator,
        pending,
        cp_contribution=CPContribution(
            divisor=None if use_capture_weight else max(1, divisor),
            finish=torch.Tensor.sqrt_ if stat.op == StatOpName.RMS else None,
            fuse_loss_mean=fuse_loss_mean,
        ),
    )


def finish_cp_captures(
    captures: list[list[tuple[MetricStats, float]]],
    reducer: ParallelReducer,
) -> None:
    """Complete CP contributions or defer them to the loss collective."""
    if not captures:
        return
    cp_mesh = reducer.parallel_dims.get_optional_mesh("cp")
    assert cp_mesh is not None
    loss_mesh = reducer.parallel_dims.get_optional_mesh("loss")
    num_dp_replicas = (
        loss_mesh.size() // cp_mesh.size() if loss_mesh is not None else None
    )
    cp_groups = defaultdict(lambda: defaultdict(list))
    divisions = defaultdict(list)
    for weighted_results in captures:
        first, _ = weighted_results[0]
        contribution = first.cp_contribution
        loss_replicas = (
            num_dp_replicas
            if len(weighted_results) == 1
            and contribution is not None
            and contribution.fuse_loss_mean
            and first.pending == (LOSS_MEAN,)
            else None
        )
        for result, weight in weighted_results:
            contribution = result.cp_contribution
            if contribution is None:
                continue
            divisor = (
                max(1, weight) if contribution.divisor is None else contribution.divisor
            )
            if loss_replicas is not None:
                divisor *= loss_replicas
            if divisor != 1:
                divisions[result.value.device].append((result.value, divisor))
            if loss_replicas is not None:
                result.pending = (LOSS_SUM,)
                result.replica_ranks = None
                result.cp_contribution = None
            else:
                cp_groups[result.value.device][
                    contribution.finish, contribution.fuse_loss_mean
                ].append(result)
        if loss_replicas is None:
            first.replica_ranks = (
                reducer.cp_result_replicas(first.pending) or first.replica_ranks
            )

    for entries in divisions.values():
        values, divisors = zip(*entries, strict=True)
        torch._foreach_div_(values, divisors)

    for groups in cp_groups.values():
        packed = torch.stack(
            [result.value for result in chain.from_iterable(groups.values())]
        )
        packed = sum_cp_buffer_(packed, cp_mesh=cp_mesh)
        sizes = tuple(map(len, groups.values()))
        parts = packed.split(sizes) if len(sizes) > 1 else (packed,)
        for (key, group), part in zip(groups.items(), parts, strict=True):
            finish, keep_precision = key
            if finish is not None:
                part = finish(part)
            if not keep_precision:
                part = part.float()
            assert part.shape == (len(group),)
            for result, value in zip(group, part.unbind(), strict=True):
                result.value = value
                result.cp_contribution = None
