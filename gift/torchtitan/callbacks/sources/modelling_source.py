import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from functools import cache, partial
from typing import Any, Literal, NamedTuple, TypeAlias, TypeVar

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Replicate, Shard

from torchtitan.config.schema.callbacks.sources.modelling_source import (
    ModellingSourceConfig,
)
from torchtitan.config.schema.callbacks.sources.modelling_source import MoECaptureConfig
from torchtitan.config.schema.callbacks.sources.modelling_source import (
    CaptureOutput,
)
from torchtitan.protocols.batch import (
    BatchMetadata,
    current_batch_metadata,
    current_microbatch_metadata,
    current_sequence_chunk,
    current_sequence_chunk_tokens,
)
from torchtitan.protocols.cp_layout import (
    CPInputLookahead,
    CPModuleLayout,
    CPPlacement,
    CPProjectionLayout,
    CPTensorLayout,
)
from torchtitan.protocols.sharding_backend import ShardStats

from torchtitan.callbacks.base import ObserverState
from torchtitan.callbacks.metrics.reducers import LOSS_SUM, ParallelReducer, sum_cp_values
from torchtitan.callbacks.metrics.sample import CPShard, MetricRecord, Sample
from torchtitan.config.schema.callbacks.metrics.sample import (
    DTensorMode,
    MetricStepKind,
    ReduceOp,
    AxisSpec,
    MetricConfig,
    MetricStepConfig,
    ReduceConfig,
    ReduceMode,
    ReduceStageConfig,
    StatOpConfig,
    StatOpName,
    ThresholdCmp,
)
from torchtitan.callbacks.metrics.stat_ops import (
    _COUNT_MASKS,
    _EPS,
    _RATIO_MASKS,
    _RATIO_STATS,
)
from torchtitan.callbacks.metrics.stats import (
    _local_tensor,
    _ACC_DTYPE,
    _warn_full_tensor_fallback,
    apply_stat_op,
    histogram,
    is_loss_mean,
    MetricStats,
)
from torchtitan.callbacks.metrics.timers import callback_timer
from torchtitan.callbacks.sources.base import (
    MonitorSource,
    canonical_fqn,
)
from torchtitan.callbacks.sources.moe_units import (
    MoEMonitorUnit,
    iter_moe_monitor_units,
)
from torchtitan.distributed.pipeline_parallel import in_metadata_probe
from torchtitan.models.common.attention.base import BaseAttention
from torchtitan.models.common.decoder_blocks.mtp import MTP, MTPBlock
from torchtitan.models.common.decoder_blocks.transformer_block import (
    ResidualTransformerBlock,
)
from torchtitan.models.common.ffn import FeedForward
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.ops.cuda_ce import bf16_modelling_stats, bf16_modelling_stats_supported
from torchtitan.ops.float8.fp8_tensor import Float8BlockwiseQTensor
from torchtitan.tools.logging import logger

__all__ = [
    "CaptureOutput",
    "materialize",
    "ModellingSource",
    "MoECaptureConfig",
    "RouterOutput",
]


class RouterOutput(NamedTuple):
    """The callback-side declaration of ``TokenChoiceTopKRouter.forward``'s return.

    The router itself returns a bare tuple -- a module in the net returns
    tensors, full stop. This names the positions for the one consumer that
    hooks the router, so the read below is by field, and a widened return
    fails the arity check instead of being silently reinterpreted. Kept in
    sync with the router by that check and by the unit tests on the hook.
    """

    topk_scores_BLK: torch.Tensor  # noqa: N815
    topk_expert_ids_BLK: torch.Tensor  # noqa: N815
    # Full routing scores ``(B, L, E)`` (post sigmoid/softmax).
    scores_BLE: torch.Tensor  # noqa: N815
    # Raw pre-activation gate logits ``(B, L, E)`` (float32), for the z-loss.
    logits_BLE: torch.Tensor  # noqa: N815


_POOL_OVER_BATCH = ReduceStageConfig(group="batch", op=ReduceOp.sum)
_POOL_OVER_LOSS = ReduceStageConfig(group="loss", op=ReduceOp.sum)


# CUDA returns the additive slots as FP64 numerators so loss-mesh means can
# combine exact counts and sums across captures.
_HEAD_STATS = (
    ("min", (StatOpConfig(op="min"),)),
    ("max", (StatOpConfig(op="max"),)),
    ("amax", (StatOpConfig(op="abs_max"),)),
    ("mean", (StatOpConfig(op="mean"),)),
    ("amean", (StatOpConfig(op="abs"), StatOpConfig(op="mean"))),
    ("rms", (StatOpConfig(op="rms"),)),
    ("l2norm", (StatOpConfig(op="norm", dim=-1), StatOpConfig(op="mean"))),
    ("std", (StatOpConfig(op="std"),)),
    ("kurtosis", (StatOpConfig(op="kurtosis"),)),
    ("zero_ratio", (StatOpConfig(op="zero_ratio"),)),
    ("finite_ratio", (StatOpConfig(op="finite_ratio"),)),
    ("actabs_gt_1000", (StatOpConfig(op="actabs", threshold=1000.0),)),
    ("actrel_gt_100", (StatOpConfig(op="actrel", threshold=100.0),)),
)


@dataclass(frozen=True, slots=True)
class _HeadMetric:
    index: int
    metric: MetricConfig
    denominator: Literal["elements", "rows"] | None
    pending: tuple[ReduceStageConfig, ...]
    pooled: bool


@dataclass(slots=True)
class _RouterAccum:
    """One MoE layer's router statistics over the forwards of one batch"""

    counts: torch.Tensor
    score_totals: torch.Tensor  # Sum of each expert's scores, followed by token count.
    bias: torch.Tensor | None = None


_MetricName = str | tuple[str, ...]
_Name = TypeVar("_Name")


def materialize(
    pending: list[tuple[_Name, torch.Tensor]],
    *,
    full_precision: frozenset[int] = frozenset(),
) -> None:
    """Normalize ``pending`` in place: full logical tensor, detached, fp32.

    Entries sharing a placement travel in one all-gather. Explicit
    ``full_precision`` entries retain the accumulator dtype. ``None`` passes through.
    """
    groups: dict[tuple, list[int]] = {}
    for index, (name, tensor) in enumerate(pending):
        dtype = _ACC_DTYPE if index in full_precision else torch.float32
        if not isinstance(tensor, DTensor):
            if tensor is not None:
                pending[index] = (name, _local_tensor(tensor, dtype=dtype))
            continue
        key = (
            tuple(tensor.shape),
            tensor.dtype,
            str(tensor.device),
            tuple(tensor.placements),
            tensor.device_mesh,
            dtype,
        )
        groups.setdefault(key, []).append(index)
    for key, indices in groups.items():
        stacked = torch.stack([pending[i][1] for i in indices])
        full = _local_tensor(stacked, full_tensor=True, dtype=key[-1])
        for position, index in enumerate(indices):
            pending[index] = (pending[index][0], full[position])


def _segment_expert_stat(
    support: ShardStats,
    vector: torch.Tensor,
    op: StatOpConfig,
    metric_name: str,
    *,
    mean: torch.Tensor | None = None,
    num_segments: int | None = None,
    num_groups: int = 1,
) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor] | None]:
    """Reduce equal flat segments, defaulting to one segment per expert.

    Packed weights use one segment per (expert, logical weight). ``num_groups``
    identifies interleaved logical weights for their separate actrel thresholds.
    """
    num_segments = vector.shape[0] if num_segments is None else num_segments
    if num_segments == 0:
        raise ValueError(f"Segment metric '{metric_name}': no experts")
    if num_groups <= 0 or num_segments % num_groups or vector.numel() % num_segments:
        raise ValueError("Segments must evenly divide the parameter and groups")
    segment_numel = vector.numel() // num_segments
    if segment_numel == 0:
        raise ValueError(f"Segment metric '{metric_name}': expert parameters are empty")
    name = op.op
    if name == StatOpName.NORM:
        p = 2.0 if op.p is None else float(op.p)
        if p == 0:
            return (
                support.sum_flat_segments(
                    vector, num_segments, transform=lambda rows, _: rows != 0
                ),
                None,
            )
        if math.isnan(p):
            raise NotImplementedError(
                f"Segment metric '{metric_name}': norm with p={p} "
                "requires a non-NaN order."
            )
        if p == -math.inf:
            return support.min_flat_segments(vector.abs(), num_segments), None
        if p == math.inf:
            return support.abs_max_flat_segments(vector, num_segments), None
        if p < 0:
            return (
                support.sum_flat_segments(
                    vector,
                    num_segments,
                    transform=lambda rows, _: rows.abs().to(_ACC_DTYPE).pow(p),
                    sum_dtype=_ACC_DTYPE,
                ),
                lambda sums: sums.pow(1.0 / p),
            )
        if p == 2.0:
            # fp64 squares keep their range for |x| down to ~1e-154.
            return (
                support.sum_flat_segments(
                    vector,
                    num_segments,
                    transform=lambda rows, _: rows.to(_ACC_DTYPE).square(),
                    sum_dtype=_ACC_DTYPE,
                ),
                lambda sums: sums.sqrt(),
            )
        scale = _local_tensor(
            support.abs_max_flat_segments(vector, num_segments),
            full_tensor=True,
            dtype=_ACC_DTYPE,
        )
        divisor = torch.where(scale > 0, scale, torch.ones_like(scale))
        return (
            support.sum_flat_segments(
                vector,
                num_segments,
                transform=lambda rows, segments: (
                    rows.abs().to(_ACC_DTYPE) / divisor[segments].unsqueeze(1)
                ).pow(p),
                sum_dtype=_ACC_DTYPE,
            ),
            lambda sums: scale * sums.pow(1.0 / p),
        )
    if name == StatOpName.SUM:
        return support.sum_flat_segments(vector, num_segments), None
    if name == StatOpName.MEAN:
        return (
            support.sum_flat_segments(vector, num_segments),
            lambda sums: sums / segment_numel,
        )
    if name == StatOpName.RMS:
        return (
            support.sum_flat_segments(vector * vector, num_segments),
            lambda sums: (sums / segment_numel).sqrt(),
        )
    if name == StatOpName.ABS_MAX:
        return support.abs_max_flat_segments(vector, num_segments), None
    if name == StatOpName.MAX:
        return support.max_flat_segments(vector, num_segments), None
    if name == StatOpName.MIN:
        return support.min_flat_segments(vector, num_segments), None
    if name == StatOpName.COUNT:
        return torch.full(
            (num_segments,), segment_numel, device=vector.device, dtype=_ACC_DTYPE
        ), None
    if name in (StatOpName.MAX_MIN, StatOpName.MAX_MIN_RATIO, StatOpName.MAX_VIO):
        high = _local_tensor(
            support.max_flat_segments(vector, num_segments),
            full_tensor=True,
            dtype=_ACC_DTYPE,
        )
        if name == StatOpName.MAX_VIO:
            average = (
                _local_tensor(
                    support.sum_flat_segments(vector, num_segments),
                    full_tensor=True,
                    dtype=_ACC_DTYPE,
                )
                / segment_numel
            )
            return (high - average) / average.clamp_min(1.0), None
        low = _local_tensor(
            support.min_flat_segments(vector, num_segments),
            full_tensor=True,
            dtype=_ACC_DTYPE,
        )
        if name == StatOpName.MAX_MIN:
            return high - low, None
        return torch.where(
            low > 0, high / low, torch.full_like(high, float("inf"))
        ), None
    if name in (StatOpName.ACTABS, StatOpName.ACTREL):
        if op.threshold is None:
            raise ValueError(f"{name} requires a threshold")
        threshold: float | torch.Tensor = op.threshold
        if name == StatOpName.ACTREL:
            abs_sums = _local_tensor(
                support.sum_flat_segments(vector.abs(), num_segments),
                full_tensor=True,
                dtype=_ACC_DTYPE,
            )
            threshold = (
                threshold
                * abs_sums.reshape(-1, num_groups).sum(dim=0)
                / (vector.numel() // num_groups)
            )

        def active_mask(rows: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
            bound = (
                threshold[segments % num_groups].unsqueeze(1)
                if isinstance(threshold, torch.Tensor)
                else threshold
            )
            return (
                rows.abs().gt(bound)
                if op.cmp == ThresholdCmp.gt
                else rows.abs().lt(bound)
            )

        partial = support.sum_flat_segments(
            vector,
            num_segments,
            transform=active_mask,
        )
        return partial, lambda sums: sums / segment_numel
    if name == StatOpName.ENTROPY:
        totals = _local_tensor(
            support.sum_flat_segments(vector, num_segments, sum_dtype=torch.float32),
            full_tensor=True,
            dtype=_ACC_DTYPE,
        ).clamp_min(_EPS)

        def entropy_terms(rows: torch.Tensor, segments: torch.Tensor) -> torch.Tensor:
            probs = rows / totals[segments].to(rows.dtype).unsqueeze(1)
            return probs.mul_(probs.clamp_min(_EPS).log_()).neg_()

        return support.sum_flat_segments(
            vector, num_segments, transform=entropy_terms, sum_dtype=torch.float32
        ), None
    if name == StatOpName.RAW_ENTROPY_NORM:
        partial = support.sum_flat_segments(
            vector,
            num_segments,
            transform=lambda rows, _: rows.clamp_min(_EPS).log_().mul_(rows).neg_(),
            sum_dtype=torch.float32,
        )
        if segment_numel > 1:
            return partial, lambda sums: sums / math.log(segment_numel)
        return partial, None
    mask = _COUNT_MASKS.get(name) or _RATIO_MASKS.get(name)
    if mask is not None:
        partial = support.sum_flat_segments(
            vector, num_segments, transform=lambda rows, _: mask(rows)
        )
        if name in _RATIO_MASKS:
            return partial, lambda sums: sums / segment_numel
        return partial, None
    if name in (StatOpName.STD, StatOpName.VAR, StatOpName.CV, StatOpName.KURTOSIS):
        if mean is None:
            mean = (
                _local_tensor(
                    support.sum_flat_segments(vector, num_segments),
                    full_tensor=True,
                    dtype=_ACC_DTYPE,
                )
                / segment_numel
            )

        second = support.moment_flat_segments(vector, num_segments, mean, 2)
        if name == StatOpName.KURTOSIS:
            moments = (
                _local_tensor(
                    torch.stack(
                        (
                            second,
                            support.moment_flat_segments(vector, num_segments, mean, 4),
                        )
                    ),
                    full_tensor=True,
                    dtype=_ACC_DTYPE,
                )
                / segment_numel
            )
            return moments[1] / moments[0].square().clamp_min(_EPS**2), None

        def finish(sums: torch.Tensor) -> torch.Tensor:
            variance = (sums / segment_numel).clamp_min(0.0)
            if name == StatOpName.VAR:
                return variance
            std = variance.sqrt()
            return (
                std / mean.float().abs().clamp_min(_EPS)
                if name == StatOpName.CV
                else std
            )

        return second, finish
    raise NotImplementedError(
        f"Segment metric '{metric_name}': stat '{name}' does not "
        "decompose into the backend's per-segment sums and maxima, which is "
        "all a flat shard computes."
    )


def _split_packed_metrics(
    metrics: Iterable[tuple[_MetricName, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Split a materialized (E, 2) result into the two logical weight vectors."""
    for names, value in metrics:
        if isinstance(names, str):
            yield names, value
            continue
        yield from zip(names, value.reshape(-1, 2).unbind(1))


_TOKEN_SHARDED_LAYOUT = CPModuleLayout()
_STATIC_ACTIVATION_LAYOUTS: dict[type, CPModuleLayout] = {
    BaseAttention: CPModuleLayout(inputs={1: Replicate()}),  # RoPE cache
    ResidualTransformerBlock: CPModuleLayout(inputs={1: Replicate()}),
    MTPBlock: CPModuleLayout(inputs={2: Replicate()}),
    MTP: CPModuleLayout(
        inputs={2: Replicate()},
        input_lookahead=CPInputLookahead(window_slot=1, reference_slot=0, tail_slot=4),
        output_leading_axes=("head",),
    ),
    GroupedExperts: CPModuleLayout(sum_inputs=(3,)),  # Per-expert token counts
}


@cache
def _static_activation_layout(module_type: type[nn.Module]) -> CPModuleLayout:
    for base in module_type.__mro__:
        if (layout := _STATIC_ACTIVATION_LAYOUTS.get(base)) is not None:
            return layout
    return _TOKEN_SHARDED_LAYOUT


def _activation_layout(module: nn.Module) -> CPModuleLayout:
    # CP adapters can override placements when they transform a module's inputs.
    return getattr(module, "_cp_activation_layout", None) or _static_activation_layout(
        type(module)
    )


@torch.no_grad()
def restore_cp_token_rows(
    value: torch.Tensor, metadata: BatchMetadata | None
) -> torch.Tensor:
    """Restore the original batch rows after gathering the padded sequence."""
    if metadata is not None and metadata.sequence_shape is not None:
        rows, width = metadata.sequence_shape
        value = value[:, : rows * width].reshape(rows, width, *value.shape[2:])
    return value


def _full_activation_mask(metadata: BatchMetadata | None) -> torch.Tensor | None:
    if metadata is None or metadata.num_valid_tokens is None:
        return None
    mask = metadata.cp_full_token_mask
    if mask is not None:
        mask = restore_cp_token_rows(mask, metadata)
        if mask.numel() != metadata.num_valid_tokens:
            return mask
    return None


def mtp_embedding_input_grad(
    value: torch.Tensor,
    tail: torch.Tensor | None,
    reducer: ParallelReducer,
) -> torch.Tensor:
    """Restore the gradient for the selected MTP embedding input."""
    if tail is not None:
        return fold_mtp_grad(value, tail, reducer)
    metadata = current_microbatch_metadata()
    if metadata is None or metadata.sequence_shard is None:
        return value
    length = metadata.sequence_shard.length
    return fold_mtp_grad(value[:, :length], value[:, length:], reducer)


def fold_mtp_grad(
    local: torch.Tensor, tail: torch.Tensor, reducer: ParallelReducer
) -> torch.Tensor:
    """Add each lookahead gradient to the rank that owns that token."""
    tail_length = tail.size(1)
    if not tail_length:
        return local
    length = local.size(1)
    mesh = reducer.parallel_dims.get_mesh("cp")
    rank = mesh.get_local_rank()
    gathered = tail.new_empty((mesh.size() * tail.size(0), *tail.shape[1:]))
    dist.all_gather_into_tensor(gathered, tail.contiguous(), group=mesh.get_group())
    if rank == 0:
        return local
    tails = gathered.view(mesh.size(), *tail.shape)
    received_length = min(rank * length, tail_length)
    # Each upstream shard contributes to the same prefix. Round overlapping
    # BF16/FP16 contributions once, as in the P2P backward.
    if received_length > length and local.dtype in (torch.float16, torch.bfloat16):
        accumulator = local.float()
    else:
        accumulator = local.clone()
    for offset in range(0, received_length, length):
        upstream = tails[rank - 1 - offset // length, :, offset : offset + length]
        accumulator[:, : upstream.size(1)].add_(upstream)
    return accumulator.to(local.dtype)


class ModellingSource(MonitorSource):
    """Statistics of the model's own tensors, read at module boundaries.

    Three families, captured via ``nn.Module`` hooks. MoE layers are discovered by type
    (``iter_moe_monitor_units``):

    - activations and activation gradients, emitted as
      ``activations_{metric.name}/{fqn}_{role}.{i}`` and
      ``activations_gradients_*`` (the llm-f tag layout);
    - MoE router load balance, from a hook on each router (see
      :class:`MoECaptureConfig`);
    - per-expert weight statistics, walked off the experts module.

    Example:
        listed as ``sources.modelling`` of the preset's ``monitoring`` callback;
        its fields are then addressable as
        ``--callbacks.monitoring.sources.modelling.capture_backward``.
    """

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = ModellingSourceConfig

    config: Config

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        # Static per-config values, hoisted out of the per-tensor hook path.
        self._axes = AxisSpec(names=tuple(config.axes))
        # Hook targets resolved once in fit_start: (fqn, module) per module.
        self._targets: list[tuple[str, nn.Module]] = []
        self._units: list[MoEMonitorUnit] = []
        # unit name -> its router statistics for the batch in progress
        self._router_accum: dict[str, _RouterAccum] = {}
        self._cp_sum_samples: list[tuple[str, torch.Tensor]] = []
        self._warned_dtensor_token_mask = False
        # SwiGLU modules whose clamp counts are captured, and per fqn this
        # batch's float64 [gate clamped, up clamped, elements scanned].
        self._clip_targets: list[tuple[str, nn.Module]] = []
        self._clip_accum: dict[str, torch.Tensor] = {}
        self._partial_units_warned: set[str] = set()
        self._head_plan: tuple[_HeadMetric, ...] = ()

    def fit_start(self, state: ObserverState) -> None:
        units = iter_moe_monitor_units(state.model_parts)
        router_ids = {id(unit.router) for unit in units}

        candidates: list[tuple[str, nn.Module]] = []
        seen_fqns: set[str] = set()
        for model_part in state.model_parts:
            for module_name, module in model_part.named_modules():
                fqn = canonical_fqn(module_name)
                if (
                    not fqn
                    or fqn in seen_fqns
                    or id(module) in router_ids
                    or getattr(module, "_skip_activation_capture", False)
                ):
                    continue
                seen_fqns.add(fqn)
                candidates.append((fqn, module))
        kept = self._filter_fqns([fqn for fqn, _ in candidates], "modules")
        self._targets = [(fqn, module) for fqn, module in candidates if fqn in kept]
        if type(self) is ModellingSource and all(
            getattr(state.parallel_dims, axis, None) == 1 for axis in ("pp", "cp", "tp")
        ):
            self._head_plan = self._head_stats_plan()
        else:
            self._head_plan = ()
        self._clip_targets = []
        if self.config.capture_swiglu_clips:
            self._clip_targets = self._resolve_clip_targets()
        self._units = []
        if self.config.moe.requested:
            kept_units = self._filter_fqns([unit.name for unit in units], "MoE units")
            self._units = [unit for unit in units if unit.name in kept_units]

    def _attach_hooks(self) -> None:
        """Register the module hooks."""
        for fqn, module in self._targets:
            layout = getattr(module, "_cp_projection_layout", None)
            if isinstance(layout, CPProjectionLayout):
                self._attach_projection_hooks(module, fqn, layout)
                continue
            layout = _activation_layout(module)
            window = layout.window_reference_kwarg is not None
            capture_backward = self.config.capture_grad_inputs or (
                self.config.capture_backward and not window
            )
            if (
                self._head_plan
                and fqn.rsplit(".", 1)[-1] == "lm_head"
                and layout is _TOKEN_SHARDED_LAYOUT
                and (
                    self.config.capture_forward
                    or self.config.capture_inputs
                    or capture_backward
                )
            ):
                hook = HeadModellingHook(self, fqn, self._head_plan)
                self._handles.append(module.register_forward_hook(hook, with_kwargs=True))
                if capture_backward:
                    self._handles.append(module.register_full_backward_hook(hook.backward))
                continue
            if (
                self.config.capture_forward
                or self.config.capture_inputs
                or (self.config.capture_backward and window)
            ):
                self._handles.append(
                    module.register_forward_hook(
                        self._forward_hook(fqn), with_kwargs=True
                    )
                )
            if capture_backward:
                self._handles.append(
                    module.register_full_backward_hook(self._backward_hook(fqn))
                )
        if self.config.moe.needs_router:
            for unit in self._units:
                pre_hook, router_hook = self._router_hooks(unit)
                self._handles.append(
                    unit.module.register_forward_pre_hook(pre_hook, with_kwargs=True)
                )
                self._handles.append(unit.router.register_forward_hook(router_hook))
        for fqn, module in self._clip_targets:
            self._handles.append(
                module.register_forward_pre_hook(self._clip_pre_hook())
            )
            self._handles.append(module.register_forward_hook(self._clip_hook(fqn)))

    def _head_stats_plan(self) -> tuple[_HeadMetric, ...]:
        if self._axes.names != ("batch", "sequence", "hidden"):
            return ()
        by_name = {
            name: (index, stats) for index, (name, stats) in enumerate(_HEAD_STATS)
        }
        captures = []
        for metric in self.config.metrics:
            entry = by_name.get(metric.name)
            if entry is None or metric.reduce.mode != ReduceMode.online:
                return ()
            index, stats = entry
            plan = metric.effective_plan()
            if (
                plan.interleaved
                or tuple(step.stat for step in plan.stat_prefix) != stats
                or any(step.kind != MetricStepKind.stat for step in plan.stat_prefix)
                or any(
                    step.kind != MetricStepKind.reduce or step.stat is not None
                    for step in plan.steps[len(stats) :]
                )
            ):
                return ()
            denominator = None
            if stats[-1].op == StatOpName.MEAN or stats[-1].op in _RATIO_STATS:
                denominator = "rows" if stats[0].op == StatOpName.NORM else "elements"
            pooled = (
                denominator is not None
                and len(plan.reductions) == 1
                and is_loss_mean(plan.reductions[0])
            )
            captures.append(
                _HeadMetric(
                    index,
                    metric,
                    denominator,
                    (LOSS_SUM,) if pooled else plan.reductions,
                    pooled,
                )
            )
        return tuple(captures)

    def batch_start(self, state: ObserverState) -> None:
        super().batch_start(state)
        self._router_accum.clear()
        self._cp_sum_samples.clear()
        self._clip_accum.clear()
        self._detach_hooks()
        if self.active:
            self._attach_hooks()
            for _fqn, module in self._clip_targets:
                module.swiglu_clip_counts = torch.zeros(
                    3, dtype=torch.int64, device=state.device
                )

    def batch_end(self, state: ObserverState) -> None:
        super().batch_end(state)
        if self.active and self.config.moe.requested:
            self._record_moe(state)
        if self.active and self._clip_targets:
            self._record_swiglu_clips(state)
        self._release_clip_slots()
        self._detach_hooks()

    def close(self) -> None:
        self._cp_sum_samples.clear()
        self._release_clip_slots()
        super().close()

    def _flush_captures(self) -> None:
        if self._cp_sum_samples:
            assert self.reducer is not None
            samples, self._cp_sum_samples = self._cp_sum_samples, []
            names, counts = zip(*samples, strict=True)
            values = sum_cp_values(counts, self.reducer)
            for name, value in zip(names, values, strict=True):
                self._record(
                    Sample(
                        name=name,
                        value=value,
                        axes=self._axes,
                        metrics=self.config.metrics,
                        replica_group="cp",
                    ),
                    accumulate=True,
                )
        super()._flush_captures()

    def _usable_activation_mask(
        self,
        value: torch.Tensor,
        *,
        batch_dim: int,
        mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if mask is None or value.shape[batch_dim : batch_dim + 2] != mask.shape:
            return None
        if isinstance(value, DTensor):
            if not self._warned_dtensor_token_mask:
                logger.warning(
                    "Activation monitoring cannot apply token_mask to DTensor "
                    "captures without a token placement for the mask."
                )
                self._warned_dtensor_token_mask = True
            return None

        return mask

    def _resolve_clip_targets(self) -> list[tuple[str, nn.Module]]:
        """The kept modules whose SwiGLU clamps, hence has clamp counts."""
        targets = [
            (fqn, module)
            for fqn, module in self._targets
            if isinstance(module, (FeedForward, GroupedExperts))
            and module.swiglu_limit > 0.0
        ]
        if not targets:
            logger.warning(
                "ModellingSource: capture_swiglu_clips is set but no kept "
                "FeedForward / GroupedExperts has swiglu_limit > 0."
            )
        return targets

    def _release_clip_slots(self) -> None:
        """Stop the modules counting: an unmonitored step pays nothing."""
        for _fqn, module in self._clip_targets:
            module.swiglu_clip_counts = None

    def _clip_pre_hook(self):
        def hook(module: nn.Module, inputs: tuple[Any, ...]) -> None:
            if in_metadata_probe():
                return
            del inputs
            # A recompute's counts land in the slot too; the next forward
            # clears them here before they are ever read.
            if not self.active or self._is_recompute():
                return
            counts = module.swiglu_clip_counts
            if counts is not None:
                counts.zero_()

        return hook

    def _clip_hook(self, fqn: str):
        def hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            if in_metadata_probe():
                return
            del inputs, output
            if not self.active or self._is_recompute() or torch.compiler.is_compiling():
                return
            counts = module.swiglu_clip_counts
            if counts is None:
                return
            with torch.no_grad():
                sample = counts.to(torch.float64)
                accum = self._clip_accum.get(fqn)
                self._clip_accum[fqn] = sample if accum is None else accum + sample

        return hook

    def _record_swiglu_clips(self, state: ObserverState) -> None:
        """Publish the batch's clamp counts and shares, one collective for all."""
        assert self.reducer is not None, "MonitorSource records before fit_start"
        names = [fqn for fqn, _ in self._clip_targets]
        zero = torch.zeros(3, dtype=torch.float64, device=state.device)
        # Every count is this rank's own scan, tp shards included, so one sum
        # over both meshes is exact under any parallelism.
        pooled = self.reducer.reduce_over_groups(
            torch.stack([self._clip_accum.get(name, zero) for name in names]),
            ("loss", "tp"),
            ReduceOp.sum,
        )
        scanned = pooled[:, 2].clamp_min(1.0)
        namespace = self.config.swiglu_clip_namespace
        for index, fqn in enumerate(names):
            # Named after the projections, as the other per-projection stats.
            for column, half in enumerate(("w1", "w3")):
                count = pooled[index, column]
                for leaf, value in (
                    (f"{half}_count", count),
                    (f"{half}_share", count / scanned[index]),
                ):
                    self._records.append(
                        MetricRecord(
                            name=f"{namespace}/{fqn}/{leaf}",
                            value=value.to(torch.float32),
                            step=self._step,
                            reduce=ReduceConfig(),
                        )
                    )

    def _forward_hook(self, fqn: str):
        def hook(
            module: nn.Module,
            inputs: tuple[Any, ...],
            kwargs: dict[str, Any],
            output: Any,
        ) -> None:
            if in_metadata_probe():
                return
            if not self.active or self._is_recompute():
                return
            metadata = current_batch_metadata()
            layout = _activation_layout(module)
            if layout.window_reference_kwarg is not None:
                reference = kwargs.get(layout.window_reference_kwarg)
                assert isinstance(output, torch.Tensor)
                length = output.size(1) if reference is None else reference.size(1)
                if self.config.capture_backward and output.requires_grad:
                    output.register_hook(
                        self._embedding_grad_hook(
                            module, fqn, length, metadata=metadata
                        )
                    )
                if reference is not None:
                    inputs = (reference, *inputs[1:])
                    output = output[:, :length]
            if self.config.capture_inputs:
                self._capture(module, fqn, inputs, role="input", metadata=metadata)
            if self.config.capture_forward:
                self._capture(module, fqn, output, role="output", metadata=metadata)

        return hook

    def _embedding_grad_hook(
        self,
        module: nn.Module,
        fqn: str,
        length: int,
        *,
        metadata: BatchMetadata | None,
    ):
        def hook(grad: torch.Tensor) -> None:
            if (
                self.active
                and self.config.metrics
                and not grad.is_complex()
                and not in_metadata_probe()
                and not torch.compiler.is_compiling()
            ):
                assert self.reducer is not None
                grad = fold_mtp_grad(grad[:, :length], grad[:, length:], self.reducer)
                self._capture(module, fqn, grad, role="grad_output", metadata=metadata)

        return hook

    def _attach_projection_hooks(
        self,
        module: nn.Module,
        fqn: str,
        layout: CPProjectionLayout,
    ) -> None:
        if (
            self.config.capture_inputs
            or self.config.capture_forward
            or self.config.capture_backward
        ):
            self._handles.append(
                module.register_forward_hook(self._projection_forward_hook(fqn, layout))
            )
        if self.config.capture_grad_inputs:
            self._handles.append(
                layout.grad_input_module.register_forward_pre_hook(
                    self._projection_input_grad_hook(fqn, layout.grad_input)
                )
            )

    def _projection_capture_active(self) -> bool:
        return (
            self.active
            and bool(self.config.metrics)
            and not in_metadata_probe()
            and not torch.compiler.is_compiling()
        )

    def _bind_projection_layout(
        self,
        value: torch.Tensor,
        placement: CPPlacement,
        *,
        metadata: BatchMetadata | None,
    ) -> CPTensorLayout:
        assert self.reducer is not None
        return CPTensorLayout.from_projection(
            placement,
            tuple(value.shape),
            metadata=metadata,
            cp_degree=self.reducer.parallel_dims.get_mesh("cp").size(),
        )

    def _projection_forward_hook(self, fqn: str, layout: CPProjectionLayout):
        def hook(
            _module: nn.Module, inputs: tuple[Any, ...], output: torch.Tensor
        ) -> None:
            if not self._projection_capture_active():
                return
            metadata = current_batch_metadata()
            if self.config.capture_backward and output.requires_grad:
                output.register_hook(
                    self._projection_grad_hook(
                        fqn,
                        "grad_output",
                        self._bind_projection_layout(
                            output, layout.grad_output, metadata=metadata
                        ),
                        metadata=metadata,
                    )
                )
            if self._is_recompute():
                return
            if self.config.capture_inputs:
                self._capture_projection(
                    fqn,
                    "input",
                    inputs[0],
                    self._bind_projection_layout(
                        inputs[0], layout.input, metadata=metadata
                    ),
                    metadata=metadata,
                )
            if self.config.capture_forward:
                self._capture_projection(
                    fqn,
                    "output",
                    output,
                    self._bind_projection_layout(
                        output, layout.output, metadata=metadata
                    ),
                    metadata=metadata,
                )

        return hook

    def _projection_input_grad_hook(self, fqn: str, placement: CPPlacement):
        def hook(_module: nn.Module, inputs: tuple[Any, ...]):
            value = inputs[0]
            if not (
                self._projection_capture_active()
                and torch.is_grad_enabled()
                and value.requires_grad
            ):
                return None
            metadata = current_batch_metadata()
            layout = self._bind_projection_layout(value, placement, metadata=metadata)
            # Give this invocation its own edge when other modules share its input.
            value = value.view_as(value)
            value.register_hook(
                self._projection_grad_hook(fqn, "grad_input", layout, metadata=metadata)
            )
            return (value, *inputs[1:])

        return hook

    def _projection_grad_hook(
        self,
        fqn: str,
        role: str,
        layout: CPTensorLayout,
        *,
        metadata: BatchMetadata | None,
    ):
        def hook(grad: torch.Tensor) -> None:
            if self._projection_capture_active():
                self._capture_projection(fqn, role, grad, layout, metadata=metadata)

        return hook

    @callback_timer(timer_level=2)
    @torch.no_grad()
    def _capture_projection(
        self,
        fqn: str,
        role: str,
        value: torch.Tensor,
        layout: CPTensorLayout,
        *,
        metadata: BatchMetadata | None,
    ) -> None:
        placement = layout.placement
        sequence_shard = None
        cp_shard = None
        if placement == Shard(1):
            sequence_shard = layout.tokens
            cp_shard = CPShard(1, batch_dim=0, logical_shape=layout.logical_shape)
        else:
            rows, width, _ = layout.logical_shape
            value = value[:, : layout.tokens.valid_length].reshape(
                rows, width, value.shape[-1]
            )
            if isinstance(placement, Shard):
                cp_shard = CPShard(placement.dim, logical_shape=layout.logical_shape)
        prefix = "activations_gradients" if role.startswith("grad_") else "activations"
        mask = None
        num_valid_tokens = None
        if metadata is not None and metadata.num_valid_tokens is not None:
            num_valid_tokens = metadata.num_valid_tokens
            mask = (
                metadata.token_mask
                if sequence_shard is not None
                else _full_activation_mask(metadata)
            )
            mask = self._usable_activation_mask(value, batch_dim=0, mask=mask)
        self._record(
            Sample(
                name=f"{prefix}_{{metric}}/{fqn}_{role}.0",
                value=value,
                axes=self._axes,
                metrics=self.config.metrics,
                replica_group="cp" if cp_shard is None else None,
                cp_shard=cp_shard,
                cp_sequence_shard=sequence_shard,
                token_batch_dim=0,
                token_mask=mask,
                num_valid_tokens=num_valid_tokens if mask is not None else None,
            ),
            accumulate=True,
        )

    def _backward_hook(self, fqn: str):
        def hook(
            module: nn.Module,
            grad_input: torch.Tensor | tuple[torch.Tensor | None, ...],
            grad_output: torch.Tensor | tuple[torch.Tensor | None, ...],
        ) -> None:
            if in_metadata_probe():
                return
            if not self.active or torch.compiler.is_compiling():
                return
            metadata = current_microbatch_metadata()
            if self.config.capture_grad_inputs:
                self._capture(
                    module, fqn, grad_input, role="grad_input", metadata=metadata
                )
            layout = _activation_layout(module)
            if self.config.capture_backward and layout.window_reference_kwarg is None:
                self._capture(
                    module, fqn, grad_output, role="grad_output", metadata=metadata
                )

        return hook

    @callback_timer(timer_level=2)
    def _capture(
        self,
        module: nn.Module,
        fqn: str,
        tensors: Any,
        *,
        role: Literal["input", "output", "grad_input", "grad_output"],
        metadata: BatchMetadata | None,
    ) -> None:
        """Record one hook payload's tensors.

        Captures accumulate (a module may run several times per batch) and are
        combined into one record per tag when the batch ends.
        """
        if not self.active or not self.config.metrics or torch.compiler.is_compiling():
            return
        assert self.reducer is not None, "MonitorSource records before fit_start"
        tag_prefix = (
            "activations_gradients" if role.startswith("grad_") else "activations"
        )
        captures_input = role in ("input", "grad_input")
        layout = _activation_layout(module)
        lookahead = layout.input_lookahead if captures_input else None
        leading_axes = () if captures_input else layout.output_leading_axes
        batch_dim = len(leading_axes)
        axes = self._axes
        if (
            leading_axes
            and len(axes.names) == 3
            and axes.names[:2] == ("batch", "sequence")
        ):
            axes = AxisSpec(names=(*leading_axes, *axes.names))
        placements = layout.inputs if captures_input else layout.outputs
        cp = self.reducer.parallel_dims.get_optional_mesh("cp")
        local_mask = None
        local_valid_tokens = num_valid_tokens = None
        if metadata is not None and metadata.num_valid_tokens is not None:
            local_mask = metadata.token_mask
            local_valid_tokens = num_valid_tokens = metadata.num_valid_tokens
        if current_sequence_chunk() is not None:
            tokens = current_sequence_chunk_tokens()
            local_mask, local_valid_tokens = (
                tokens if tokens is not None else (None, None)
            )

        slots = tensors
        if lookahead is not None and lookahead.tail_slot < len(tensors):
            slot = lookahead.tail_slot
            slots = (*tensors[:slot], None, *tensors[slot + 1 :])
        for index, tensor in self._iter_capture_tensors(slots):
            placement = placements.get(index)
            replicated = isinstance(placement, Replicate)
            if lookahead is not None and index == lookahead.window_slot:
                if role == "input":
                    tensor = tensor[:, : tensors[lookahead.reference_slot].size(1)]
                else:
                    slot = lookahead.tail_slot
                    tail = tensors[slot] if slot < len(tensors) else None
                    tensor = mtp_embedding_input_grad(tensor, tail, self.reducer)
            if isinstance(placement, Shard):
                tensor = restore_cp_token_rows(tensor, metadata)
            cp_shard = None
            sum_across_cp = (
                cp is not None and captures_input and index in layout.sum_inputs
            )
            if cp is not None and not replicated:
                if isinstance(placement, Shard):
                    shard_dim = placement.dim
                    shape = list(tensor.shape)
                    shape[shard_dim] *= cp.size()
                    cp_shard = CPShard(shard_dim, logical_shape=tuple(shape))
                elif not sum_across_cp:
                    cp_shard = (
                        CPShard(batch_dim + 1, batch_dim=batch_dim)
                        if tensor.ndim > 1
                        else CPShard(0)
                    )
            name = f"{tag_prefix}_{{metric}}/{fqn}_{role}.{index}"
            if sum_across_cp and not isinstance(
                tensor, self.reducer.sharded_tensor_types
            ):
                self._cp_sum_samples.append((name, tensor.detach().clone()))
                continue
            mask = None
            valid_tokens = None
            if not replicated:
                full_tokens = cp is not None and isinstance(placement, Shard)
                mask = self._usable_activation_mask(
                    tensor,
                    batch_dim=batch_dim,
                    mask=_full_activation_mask(metadata) if full_tokens else local_mask,
                )
                if mask is not None:
                    valid_tokens = (
                        num_valid_tokens if full_tokens else local_valid_tokens
                    )
            self._record(
                Sample(
                    name=name,
                    value=tensor,
                    axes=axes,
                    metrics=self.config.metrics,
                    replica_group="cp" if cp is not None and replicated else None,
                    cp_shard=cp_shard,
                    token_batch_dim=None if replicated else batch_dim,
                    token_mask=mask,
                    num_valid_tokens=valid_tokens,
                ),
                accumulate=True,
            )

    def _iter_capture_tensors(self, tensors: Any) -> Iterable[tuple[int, torch.Tensor]]:
        if isinstance(tensors, torch.Tensor):
            tensors = (tensors,)
        if isinstance(tensors, tuple):
            for index, tensor in enumerate(tensors):
                if isinstance(tensor, torch.Tensor) and not tensor.is_complex():
                    yield index, tensor
                    if self.config.output == CaptureOutput.first_tensor:
                        return

    def _router_hooks(self, unit: MoEMonitorUnit):
        num_experts = int(unit.router.num_experts)
        # The router sees dense tokens; physical validity belongs to its MoE input.
        batch_metadata = None

        def pre_hook(module: nn.Module, inputs: tuple[Any, ...], kwargs: dict) -> None:
            nonlocal batch_metadata
            batch_metadata = None
            if in_metadata_probe() or not self.active or self._is_recompute():
                return
            batch_metadata = kwargs["batch_metadata"]

        def hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            nonlocal batch_metadata
            if in_metadata_probe():
                return
            del module, inputs
            if not self.active or self._is_recompute():
                return
            assert batch_metadata is not None, "MoE forward must bind batch_metadata"
            self._accumulate_router(
                unit, num_experts, output, batch_metadata.token_mask
            )
            batch_metadata = None

        return pre_hook, hook

    @callback_timer(timer_level=2)
    def _accumulate_router(
        self,
        unit: MoEMonitorUnit,
        num_experts: int,
        output: Any,
        token_mask: torch.Tensor | None,
    ) -> None:
        """Add one router forward to this batch's accumulator."""
        # The exact TokenChoiceTopKRouter.forward contract, not an arity
        # floor: a widened return must fail here, not be silently truncated.
        # RouterOutput names the positions so the reads below are by field.
        if not isinstance(output, tuple) or len(output) != len(RouterOutput._fields):
            raise ValueError(
                f"ModellingSource: router '{unit.name}' is expected to return "
                f"{RouterOutput._fields}, got {type(output).__name__} of arity "
                f"{len(output) if isinstance(output, tuple) else 'n/a'} — the "
                "router contract changed; update RouterOutput with it."
            )
        out = RouterOutput(*output)
        with torch.no_grad():
            ids = out.topk_expert_ids_BLK
            scores = out.scores_BLE
            if token_mask is None:
                count = scores.new_full(
                    (1,), math.prod(scores.shape[:2]), dtype=_ACC_DTYPE
                )
            else:
                padding = ~token_mask.unsqueeze(-1)
                ids = ids.masked_fill(padding, -1)
                scores = scores.masked_fill(padding, 0)
                count = token_mask.sum(dtype=_ACC_DTYPE).reshape(1)
            counts = histogram(ids, num_experts, ignore_index=-1)
            score_totals = torch.cat((scores.sum(dim=(0, 1), dtype=_ACC_DTYPE), count))
            accum = self._router_accum.get(unit.name)
            if accum is None:
                bias = unit.module.expert_bias_E
                self._router_accum[unit.name] = _RouterAccum(
                    counts=counts,
                    score_totals=score_totals,
                    bias=bias.detach().clone() if bias is not None else None,
                )
            else:
                accum.counts.add_(counts)
                accum.score_totals.add_(score_totals)

    def _router_buffers(self, have_data: list[bool]) -> dict[str, torch.Tensor]:
        assert self.reducer is not None
        buffers = {}
        for unit, present in zip(self._units, have_data, strict=True):
            if present:
                capture = self._router_accum[unit.name]
                buffers[unit.name] = torch.stack((capture.counts, capture.score_totals))
        pooled = sum_cp_values(tuple(buffers.values()), self.reducer)
        return dict(zip(buffers, pooled, strict=True))

    def _record_moe(self, state: ObserverState) -> None:
        """Publish the batch's router statistics, and the expert weights."""

        assert self.reducer is not None, "MonitorSource records before fit_start"
        config = self.config.moe
        have_data = [unit.name in self._router_accum for unit in self._units]
        if self._units and config.needs_router:
            have_data = self._units_with_data_everywhere(state, have_data)
        router_buffers = self._router_buffers(have_data)
        pending: list[tuple[_MetricName, torch.Tensor]] = []
        spreads: list[tuple[_MetricName, int]] = []
        post_ops: list[tuple[int, Callable[[torch.Tensor], torch.Tensor]]] = []
        router_inputs: dict[
            torch.device, list[tuple[str, torch.Tensor, torch.Tensor]]
        ] = {}
        for unit, unit_has_data in zip(self._units, have_data):
            if not unit_has_data:
                # No router data (none asked for, or none on some rank — the
                # gate above is rank-uniform): only what is read off the module.
                if config.bias_metrics and unit.module.expert_bias_E is not None:
                    vectors = [("bias", unit.module.expert_bias_E)]
                    materialize(vectors)
                    self._record(
                        Sample(
                            name=f"{config.namespace}/{unit.name}/expert_bias",
                            value=vectors[0][1],
                            axes=AxisSpec(names=("expert",)),
                            metrics=config.bias_metrics,
                        )
                    )
                if config.expert_weights:
                    self._record_expert_weights(unit, pending, spreads, post_ops)
                continue
            accum = self._router_accum[unit.name]
            prefix = f"{config.namespace}/{unit.name}"
            buffer = router_buffers[unit.name]
            tokens, score_totals = buffer[0, :-1], buffer[1]
            if accum.bias is not None:
                score_totals[:-1].add_(accum.bias * score_totals[-1])
            vectors = [
                ("tokens", tokens),
                ("score_totals", score_totals),
                ("bias", unit.module.expert_bias_E),
            ]
            materialize(vectors, full_precision=frozenset({1}))
            raw_tokens, raw_score_totals, bias = (value for _, value in vectors)
            pending.append((f"{prefix}/tokens_out_of_range", buffer[0, -1]))

            for leaf, vector, vector_metrics in (
                ("tokens_per_expert", raw_tokens, config.token_metrics),
                ("expert_bias", bias, config.bias_metrics),
            ):
                if vector is None or vector.numel() == 0 or not vector_metrics:
                    continue
                self._record(
                    Sample(
                        name=f"{prefix}/{leaf}",
                        value=vector,
                        axes=AxisSpec(names=("expert",)),
                        metrics=vector_metrics,
                        replica_group="cp" if leaf == "tokens_per_expert" else None,
                    )
                )

            if raw_tokens.numel() > 0:
                router_inputs.setdefault(raw_tokens.device, []).append(
                    (prefix, raw_tokens, raw_score_totals)
                )
            if config.expert_weights:
                self._record_expert_weights(unit, pending, spreads, post_ops)

        # The router buffers already contain the complete CP input.
        pool_stage = (
            _POOL_OVER_BATCH
            if self.reducer.parallel_dims.get_optional_mesh("cp") is not None
            else _POOL_OVER_LOSS
        )
        for inputs in router_inputs.values():
            vectors = [
                value for _, tokens, totals in inputs for value in (tokens, totals)
            ]
            pooled = self.reducer.reduce_stage(torch.cat(vectors), pool_stage)
            parts = iter(pooled.split([value.numel() for value in vectors]))
            for prefix, _, _ in inputs:
                pooled_tokens, totals = next(parts), next(parts)
                pooled_scores = (totals[:-1] / totals[-1].clamp_min(1)).float()
                self._record(
                    Sample(
                        name=f"{prefix}/scores_per_expert",
                        value=pooled_scores,
                        axes=AxisSpec(names=("expert",)),
                        metrics=config.score_metrics,
                        replica_group="loss",
                    )
                )
                fraction = pooled_tokens / pooled_tokens.sum().clamp_min(1.0)
                if config.per_expert_tokens:
                    pending.append(
                        (f"{prefix}/tokens_per_expert/expert_{{e}}", fraction)
                    )
                if pooled_scores.numel() == pooled_tokens.numel():
                    pending.append(
                        (
                            f"{prefix}/load_balance",
                            pooled_tokens.numel() * (fraction * pooled_scores).sum(),
                        )
                    )
                    if pooled_tokens.numel() > 1:
                        pending.append(
                            (
                                f"{prefix}/h_utilization_norm",
                                apply_stat_op(
                                    pooled_scores,
                                    AxisSpec(),
                                    StatOpConfig(op="raw_entropy_norm"),
                                ),
                            )
                        )

        materialize(pending, full_precision=frozenset(index for index, _ in post_ops))
        for index, finish in post_ops:
            finished = finish(pending[index][1]).to(torch.float32)
            pending[index] = (pending[index][0], finished)
        for prefix, norms in _split_packed_metrics(
            (prefixes, pending[index][1]) for prefixes, index in spreads
        ):
            for metric in config.weight_spread:
                # No implied dims here: the input is already the (E,) norm
                # vector, and AxisSpec() is empty, so a configured axis name
                # fails to resolve on its own rather than being silently
                # replaced.
                value = norms
                for step in self._stat_steps(metric, "weight_spread"):
                    value = apply_stat_op(value, AxisSpec(), step.stat)
                pending.append((f"{prefix}_{metric.name}", value))

        for name, tensor in _split_packed_metrics(pending):
            flat = tensor.detach().reshape(-1)
            if tensor.ndim == 0:
                self._records.append(
                    MetricRecord(
                        name=name,
                        value=flat[0],
                        step=self._step,
                        reduce=ReduceConfig(),
                    )
                )
                continue
            for expert in range(flat.numel()):
                self._records.append(
                    MetricRecord(
                        name=name.format(e=expert),
                        value=flat[expert],
                        step=self._step,
                        reduce=ReduceConfig(),
                    )
                )

    def _units_with_data_everywhere(
        self, state: ObserverState, have_data: list[bool]
    ) -> list[bool]:
        """Which units have router data on EVERY rank of the reduce groups."""
        assert self.reducer is not None
        mask = torch.tensor([1.0 if x else 0.0 for x in have_data], device=state.device)
        everywhere = [
            bool(value)
            for value in self.reducer.reduce_over_groups(
                mask, ("loss", "tp", "ep"), ReduceOp.min
            )
            .cpu()
            .tolist()
        ]
        for unit, mine, everyone in zip(self._units, have_data, everywhere):
            if mine and not everyone and unit.name not in self._partial_units_warned:
                self._partial_units_warned.add(unit.name)
                logger.warning(
                    "ModellingSource: MoE unit '%s' has router data on this "
                    "rank but not on every rank of the reduce groups; its "
                    "MoE statistics are skipped on such steps (in lockstep, "
                    "so nothing hangs). An empty batch on part of the ranks "
                    "does this transiently; rank-dependent include_patterns "
                    "do it permanently.",
                    unit.name,
                )
        return everywhere

    @staticmethod
    def _stat_steps(
        metric: MetricConfig, field_name: str
    ) -> tuple[MetricStepConfig, ...]:
        """The metric's steps, rejecting anything that is not a stat.

        Both expert-weight families run over a rank-local tensor — an expert
        parameter, or the norm vector derived from it — so a reduce step would
        have nothing to reduce and would quietly be a no-op.
        """
        steps = tuple(metric.effective_steps())
        if not steps:
            raise ValueError(
                f"MoE {field_name} metric '{metric.name}' has no steps; give it "
                "a pipeline of stat ops."
            )
        if any(step.kind != MetricStepKind.stat or step.stat is None for step in steps):
            raise ValueError(
                f"MoE {field_name} metric '{metric.name}' has a non-stat step; "
                "these run over a rank-local tensor and take stat steps only."
            )
        return steps

    def _iter_expert_weights(
        self, unit: MoEMonitorUnit
    ) -> Iterator[tuple[str, torch.Tensor, int, tuple[str, ...]]]:
        """Yield logical weights; packed ragged parameters stay whole."""
        assert self.reducer is not None
        param_names = {
            id(param): name for name, param in unit.experts.named_parameters()
        }
        slices = unit.experts.named_weight_slices()
        for param, num_experts in unit.experts.grouped_param_axes():
            param_name = param_names.get(id(param))
            if param_name is None:
                continue
            if isinstance(param, Float8BlockwiseQTensor):
                param = _local_tensor(param)
            parts = slices.get(param_name)
            if parts is None:
                yield param_name, param, num_experts, ()
            elif isinstance(param, self.reducer.ragged_tensor_types):
                if param.ndim != 4 or param.shape[1] != 2:
                    raise ValueError(
                        "Packed GFSDP statistics require shape (E, 2, F, D)"
                    )
                if [index for _, index in parts] != [
                    (slice(None), slice(0, 1)),
                    (slice(None), slice(1, 2)),
                ]:
                    raise ValueError(
                        "Packed GFSDP statistics require two contiguous weight halves"
                    )
                yield param_name, param, num_experts, tuple(name for name, _ in parts)
            else:
                for name, index in parts:
                    yield name, param[index], num_experts, ()

    @torch.no_grad()
    def _record_expert_weights(
        self,
        unit: MoEMonitorUnit,
        pending: list[tuple[_MetricName, torch.Tensor]],
        spreads: list[tuple[_MetricName, int]],
        post_ops: list[tuple[int, Callable[[torch.Tensor], torch.Tensor]]],
    ) -> None:
        """Per-expert statistics of every expert parameter.

        Decomposable statistics reduce small per-segment vectors across EP/FSDP
        shards. Order statistics share one full-weight gather per parameter.
        The ``weight_spread`` statistics summarise the norm vector as a whole,
        so they are not computed here: this method only points ``spreads`` at
        the vector, and the caller runs them once it is materialized.
        """
        assert self.reducer is not None
        support = self.reducer.shard_stats
        config = self.config.moe
        if not config.weight_stats:
            return
        for param_name, param, num_experts, packed_names in self._iter_expert_weights(
            unit
        ):
            packed = bool(packed_names)
            # Dim 0 is the expert index, so a statistic of an expert parameter
            # reduces every OTHER dimension and comes out as one value per
            # expert.
            axes = AxisSpec(names=("expert",) + ("",) * (max(param.ndim, 1) - 1))
            expert_dims = tuple(range(1, param.ndim))
            base = f"{unit.name}.{param_name}"
            num_segments = num_experts * (2 if packed else 1)
            wide = param.detach().float()
            norms: int | None = None
            base_mean: torch.Tensor | None = None
            full_stats: list[
                tuple[str, _MetricName, tuple[MetricStepConfig, ...], StatOpConfig]
            ] = []
            for metric in config.weight_stats:
                *leading, last = self._stat_steps(metric, "weight_stats")
                if any(step.stat.dim is not None for step in (*leading, last)):
                    raise ValueError(
                        f"MoE weight_stats metric '{metric.name}' sets a dim, "
                        "but the dims are implied here and the setting would be "
                        "discarded: dim 0 is the expert index and the final step "
                        "reduces everything else onto it."
                    )

                names: _MetricName = f"{metric.name}/{base}__expert_idx_{{e}}"
                if packed:
                    names = tuple(
                        f"{metric.name}/{unit.name}.{name}__expert_idx_{{e}}"
                        for name in packed_names
                    )
                if last.stat.op in (
                    StatOpName.QUANTILE,
                    StatOpName.MIN_MEDIAN_RATIO,
                    StatOpName.GINI,
                ):
                    if packed and metric.dtensor_mode == DTensorMode.partial_stats:
                        _warn_full_tensor_fallback(metric, last.stat, param)
                    full_stats.append((metric.name, names, tuple(leading), last.stat))
                    continue

                vector = wide
                for step in leading:
                    vector = apply_stat_op(vector, axes, step.stat)
                if vector.shape != param.shape:
                    raise ValueError(
                        f"MoE weight_stats metric '{metric.name}': every step but "
                        "the last must be elementwise, so that the last one is "
                        "what reduces onto the expert axis. This pipeline already "
                        f"reduced {tuple(param.shape)} to {tuple(vector.shape)} "
                        "before reaching its last step."
                    )
                if support is not None and isinstance(
                    vector, self.reducer.ragged_tensor_types
                ):
                    if expert_dims:
                        if (
                            vector is wide
                            and last.stat.op
                            in (
                                StatOpName.STD,
                                StatOpName.VAR,
                                StatOpName.CV,
                                StatOpName.KURTOSIS,
                            )
                            and base_mean is None
                            and wide.shape[0]
                            and wide.numel()
                        ):
                            base_mean = _local_tensor(
                                support.sum_flat_segments(wide, num_segments),
                                full_tensor=True,
                                dtype=_ACC_DTYPE,
                            ) / (wide.numel() // num_segments)
                        vector, finish = _segment_expert_stat(
                            support,
                            vector,
                            last.stat,
                            metric.name,
                            mean=base_mean if vector is wide else None,
                            num_segments=num_segments,
                            num_groups=2 if packed else 1,
                        )
                    else:
                        vector, finish = (
                            support.sum_flat_segments(vector, vector.shape[0]),
                            None,
                        )
                    if finish is not None:
                        post_ops.append((len(pending), finish))
                elif expert_dims:
                    vector = apply_stat_op(
                        vector, axes, replace(last.stat, dim=expert_dims)
                    )

                pending.append((names, vector))
                if metric.name == config.norm_metric_name:
                    norms = len(pending) - 1

            if full_stats:
                full = _local_tensor(
                    wide, full_tensor=True, dtype=torch.float32, shard_stats=support
                )
                for name, names, leading, op in full_stats:
                    vector = full
                    for step in leading:
                        vector = apply_stat_op(vector, axes, step.stat)
                    if vector.shape != full.shape:
                        raise ValueError(
                            f"MoE weight_stats metric '{name}': every step but "
                            "the last must be elementwise."
                        )
                    if not vector.shape[0] or not vector.numel():
                        raise ValueError(
                            f"MoE weight_stats metric '{name}': expert "
                            "parameters are empty"
                        )
                    matrix = vector.reshape(num_segments, -1)
                    result = apply_stat_op(matrix, AxisSpec(), replace(op, dim=1))
                    pending.append((names, result))
                    if name == config.norm_metric_name:
                        norms = len(pending) - 1
                del matrix, vector, full

            if norms is None or num_experts <= 1:
                continue
            prefixes: _MetricName = (
                f"{config.namespace}/{unit.name}/expert_weights/{param_name}"
            )
            if packed:
                prefixes = tuple(
                    f"{config.namespace}/{unit.name}/expert_weights/{name}"
                    for name in packed_names
                )
            spreads.append((prefixes, norms))


class HeadModellingHook:
    """Capture a stock head's public tensors or their equivalent CUDA parts."""

    def __init__(
        self, source: ModellingSource, fqn: str, plan: tuple[_HeadMetric, ...]
    ) -> None:
        self.source = source
        self.fqn = fqn
        self.plan = plan
        self._forward_hook = source._forward_hook(fqn)
        self._backward_hook = source._backward_hook(fqn)
        self.deferred = False
        self.projection: torch.Tensor | None = None
        self.grad_output: tuple[torch.Tensor, torch.Size | None] | None = None

    @property
    def output_stats(self) -> bool:
        return self.source.config.capture_forward

    @property
    def grad_stats(self) -> bool:
        return self.source.config.capture_backward

    def should_capture(self) -> bool:
        return (
            not self.deferred
            and self.source.active
            and not in_metadata_probe()
            and not torch.compiler.is_compiling()
            and not self.source._is_recompute()
        )

    def __call__(
        self, module: nn.Module, inputs: tuple[Any, ...], kwargs: dict[str, Any], output: Any
    ) -> None:
        if not self.deferred:
            self._forward_hook(module, inputs, kwargs, output)
            return
        self.projection = output
        hidden = inputs[0]
        if self.source.config.capture_inputs:
            self._capture_hidden(module, "input", hidden, current_batch_metadata())
        # This is the input after the head's pre-hooks and their autograd edges.
        if self.source.config.capture_grad_inputs or self.grad_stats:
            hidden.register_hook(partial(self._capture_gradients, module))

    def _capture_gradients(self, module: nn.Module, grad: torch.Tensor) -> None:
        metadata = current_microbatch_metadata()
        if self.source.config.capture_grad_inputs:
            self._capture_hidden(module, "grad_input", grad, metadata)
        # Preserve the order of the native full-backward hook's records.
        if self.grad_output is not None:
            value, shape = self.grad_output
            self.grad_output = None
            if shape is None:
                self.source._capture(
                    module, self.fqn, value, role="grad_output", metadata=metadata
                )
            else:
                self._capture_ready("grad_output", value, shape)

    def backward(
        self, module: nn.Module, grad_input: tuple, grad_output: tuple
    ) -> None:
        if not self.deferred:
            self._backward_hook(module, grad_input, grad_output)

    def _capture_ready(
        self, role: str, values: torch.Tensor, shape: torch.Size
    ) -> None:
        prefix = "activations_gradients" if role.startswith("grad_") else "activations"
        elements = math.prod(shape)
        counts = {"elements": elements, "rows": elements // shape[-1]}
        parts: dict[str, torch.Tensor] = {}
        for entry in self.plan:
            value = values[entry.index]
            denominator = entry.denominator
            if entry.pooled:
                assert denominator is not None
                if denominator not in parts:
                    count = values.new_full((), counts[denominator])
                    parts[denominator] = torch.stack(
                        (values, count.expand_as(values)), dim=-1
                    )
                value = parts[denominator][entry.index]
            else:
                if denominator is not None:
                    value = value / counts[denominator]
                value = value.float()
            self.source._accumulate(
                f"{prefix}_{entry.metric.name}/{self.fqn}_{role}.0",
                entry.metric,
                MetricStats(value, entry.pending, sum_count=entry.pooled),
                float(elements),
                token_capture=True,
            )

    def _capture_hidden(
        self,
        module: nn.Module,
        role: Literal["input", "grad_input"],
        tensor: torch.Tensor,
        metadata: BatchMetadata | None,
    ) -> None:
        if bf16_modelling_stats_supported(tensor):
            values = bf16_modelling_stats(tensor.detach(), raw_stats=True)
            self._capture_ready(role, values, tensor.shape)
        else:
            self.source._capture(module, self.fqn, tensor, role=role, metadata=metadata)

    def emit(
        self,
        logits: torch.Tensor,
        output: torch.Tensor | None,
        grad_output: torch.Tensor | None,
    ) -> None:
        if self.output_stats:
            assert output is not None
            self._capture_ready("output", output, logits.shape)
        if self.grad_stats:
            assert grad_output is not None
            self.grad_output = grad_output, logits.shape

    def capture_output(self, module: nn.Module, logits: torch.Tensor) -> None:
        if self.output_stats:
            self.source._capture(
                module, self.fqn, logits, role="output", metadata=current_batch_metadata()
            )
        if self.grad_stats and logits.requires_grad:
            logits.register_hook(self._capture_output_gradient)

    def _capture_output_gradient(self, grad: torch.Tensor) -> None:
        self.grad_output = grad, None
