import operator
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import reduce

import torch
from torch.utils._python_dispatch import _disable_current_modes

from typing import TypeAlias

from torchtitan.config.schema.callbacks.sources.base import (
    FqnFilterConfig,
    MonitorSourceConfig,
)
from torchtitan.config.schema.callbacks.sources.base import FilteredSourceConfig
from torchtitan.callbacks.base import Observer, ObserverState
from torchtitan.config import Configurable
from torchtitan.callbacks.metrics.reducers import LOSS_SUM, ParallelReducer
from torchtitan.callbacks.metrics.sample import MetricRecord, Sample
from torchtitan.callbacks.metrics.stat_ops import _ACC_DTYPE
from torchtitan.config.schema.callbacks.metrics.sample import (
    ReduceOp,
    AxisSpec,
    MetricConfig,
)
from torchtitan.callbacks.metrics.stats import (
    compute_sample_stats,
    is_loss_mean,
    MetricStats,
)
from torchtitan.callbacks.metrics.cp_stats.accumulation import finish_cp_captures
from torchtitan.tools.logging import logger
from torchtitan.tools.parameter_names import canonical_fqn

__all__ = [
    "canonical_fqn",
    "FilteredSourceConfig",
    "MonitorSource",
]


def iter_logical_weights(
    model_parts: Iterable[torch.nn.Module],
) -> Iterator[tuple[str, torch.nn.Parameter, tuple]]:
    """``(fqn, parameter, index)`` per logical weight: a packed parameter once
    per seam it declares, every other parameter once with ``...``."""
    for model_part in model_parts:
        declare = getattr(model_part, "named_weight_slices", None)
        slices = declare() if declare is not None else {}
        for name, param in model_part.named_parameters():
            for view_name, index in slices.get(name, [(name, ...)]):
                fqn = canonical_fqn(view_name)
                if fqn:
                    yield fqn, param, index


@dataclass(slots=True)
class _CaptureAccum:
    """One tag's captures within a batch, combined when the batch ends."""

    # None disallows combining captures.
    op: ReduceOp | None
    metric: MetricConfig
    token_capture: bool
    weighted_results: list[tuple[MetricStats, float]] = field(default_factory=list)

    def add(self, result: MetricStats, weight: float) -> None:
        if result.sum_count and self.weighted_results:
            first, previous_weight = self.weighted_results[0]
            assert first.sum_count
            first.value.add_(result.value)
            self.weighted_results[0] = first, previous_weight + weight
            return
        contribution = result.cp_contribution
        # A single capture can use its original divisor at flush.
        if (
            self.op == ReduceOp.mean
            and contribution is not None
            and len(self.weighted_results) == 1
            and (contribution.divisor is None or contribution.fuse_loss_mean)
        ):
            first, total_weight = self.weighted_results[0]
            previous = first.cp_contribution
            if previous is not None and (
                previous.divisor is None or previous.fuse_loss_mean
            ):
                if weight:
                    if total_weight:
                        if previous.divisor is not None:
                            first.value.mul_(total_weight / previous.divisor)
                            first.cp_contribution = replace(previous, divisor=None)
                        divisor = contribution.divisor
                        scale = 1.0 if divisor is None else weight / divisor
                        first.value.add_(result.value, alpha=scale)
                        result = first
                    self.weighted_results[0] = (result, total_weight + weight)
                return
        self.weighted_results.append((result, weight))

    def combine(self) -> torch.Tensor:
        results = self.weighted_results
        first, _ = results[0]
        if len(results) == 1:
            return first.value
        values = (result.value for result, _ in results)
        if self.op == ReduceOp.max:
            return reduce(torch.maximum, values)
        if self.op == ReduceOp.min:
            return reduce(torch.minimum, values)
        if self.op == ReduceOp.sum:
            return reduce(operator.add, values)
        nonempty = [(result.value, weight) for result, weight in results if weight]
        if not nonempty:
            return first.value
        used_values, used_sizes = zip(*nonempty, strict=True)
        if len(used_values) == 1:
            return used_values[0]
        stacked = torch.stack(torch.broadcast_tensors(*used_values), dim=-1)
        total = sum(used_sizes)
        weighted = stacked.to(_ACC_DTYPE)
        # Scalar coefficients avoid a blocking host-to-device copy per tag.
        torch._foreach_mul_(weighted.unbind(-1), [size / total for size in used_sizes])
        return weighted.sum(-1).to(stacked.dtype)


class MonitorSource(Configurable, Observer):
    """A monitoring source: an Observer that produces MetricRecords.

    Being an Observer is the invariant a source cannot opt out of: it reads
    the step and never changes it. Being ``Configurable`` is what puts it in
    the same config system as everything else: one ``Config`` per source,
    ``build()`` instead of a hand-written constructor call.

    ``active`` is assigned by MonitoringCallback immediately before batch_start,
    which is what lets batch_start keep Callback's one-argument signature.
    """

    Config: TypeAlias = MonitorSourceConfig

    def __init__(self, config: Config) -> None:
        self.config = config
        self.active = False
        self._active_before_validation = False
        self.reducer: ParallelReducer | None = None
        self._step = 0
        self._records: list[MetricRecord] = []
        self._capture_accum: dict[str, _CaptureAccum] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        if isinstance(config, FqnFilterConfig):
            self._include = [self._segment_regex(p) for p in config.include_patterns]
            self._exclude = [self._segment_regex(p) for p in config.exclude_patterns]
            self._raw_patterns = [*config.include_patterns, *config.exclude_patterns]
        else:
            self._include = []
            self._exclude = []
            self._raw_patterns = []

    def batch_start(self, state: ObserverState) -> None:
        self._step = state.step
        self._records.clear()
        self._capture_accum.clear()

    def validation_start(self, state: ObserverState) -> None:
        del state
        self._active_before_validation = self.active
        self.active = False

    def validation_end(self, state: ObserverState) -> None:
        del state
        self.active = self._active_before_validation

    def batch_end(self, state: ObserverState) -> None:
        del state
        self._flush_captures()

    def drain(self) -> list[MetricRecord]:
        records = self._records
        self._records = []
        return records

    def close(self) -> None:
        self._detach_hooks()

    def _detach_hooks(self) -> None:
        """Remove every hook this source registered."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _record(self, sample: Sample, *, accumulate: bool = False) -> None:
        """Compute every metric of the sample and emit one record per metric.

        With ``accumulate=True`` the computed values are stashed instead of
        recorded and combined into one record per tag when the batch ends —
        for hook-driven sources whose modules run several times per batch.
        """
        # Stats are computed at capture time: recorded tensors (grads, params,
        # activations) are mutated in place or freed later in the step, and
        # keeping them alive until batch_end would retain every captured
        # tensor of every microbatch in memory.
        if not self.active or torch.compiler.is_compiling() or not sample.metrics:
            return
        assert self.reducer is not None, "MonitorSource records before fit_start"
        with _disable_current_modes(), torch.no_grad():
            results, weight, replica_ranks = compute_sample_stats(
                sample, reducer=self.reducer, accumulate=accumulate
            )
            for index, metric in enumerate(sample.metrics):
                name = self._resolve_tag(sample.name, metric.name)
                result = results[index]
                result.replica_ranks = (
                    None if result.sum_count else result.replica_ranks or replica_ranks
                )
                token_capture = sample.token_batch_dim is not None
                if accumulate:
                    self._accumulate(
                        name, metric, result, weight, token_capture=token_capture
                    )
                else:
                    self._publish(
                        name,
                        metric,
                        result,
                        token_capture=token_capture,
                        nonempty=bool(weight),
                        axes=sample.axes,
                    )

    def _publish(
        self,
        name: str,
        metric: MetricConfig,
        result: MetricStats,
        *,
        token_capture: bool,
        nonempty: bool,
        axes: AxisSpec = AxisSpec(),
        output_dtype: torch.dtype | None = None,
    ) -> None:
        value, pending, sum_count = result.value, result.pending, result.sum_count
        stages = metric.effective_plan().reductions
        if (
            token_capture
            and len(pending) == 1
            and pending[0].op == ReduceOp.mean
            and not sum_count
            and len(stages) == 1
            and is_loss_mean(stages[0])
        ):
            # A nonlinear statistic has already been combined within the replica.
            # Each nonempty replica contributes one vote to the loss mean.
            value = torch.stack(
                (
                    value if nonempty else torch.zeros_like(value),
                    torch.full_like(value, int(nonempty)),
                ),
                dim=-1,
            )
            pending, sum_count = (LOSS_SUM,), True
        self._records.append(
            MetricRecord(
                name=name,
                value=value,
                step=self._step,
                reduce=metric.reduce,
                pending_stages=pending,
                replica_ranks=result.replica_ranks,
                sum_count=sum_count,
                post_stats=result.post,
                post_axes=result.post_axes or axes,
                output_dtype=output_dtype,
            )
        )

    @staticmethod
    def _is_recompute() -> bool:
        """Whether this call is an activation-checkpoint recompute, not a forward."""
        if torch.compiler.is_compiling():
            return False
        task_id = getattr(torch._C, "_current_graph_task_id", None)
        return task_id is not None and task_id() != -1

    @staticmethod
    def _resolve_tag(template: str, metric_name: str) -> str:
        if "{metric}" in template:
            return template.replace("{metric}", metric_name)
        return f"{template}/{metric_name}"

    def _accumulate(
        self,
        name: str,
        metric: MetricConfig,
        result: MetricStats,
        weight: float,
        *,
        token_capture: bool = False,
    ) -> None:
        """Add one capture to the tag's accumulator.

        ``metric`` is carried on the accumulator rather than re-read at flush
        time because a tag is captured by exactly one metric.
        """
        accum = self._capture_accum.get(name)
        if accum is None:
            op = metric.effective_plan().capture_op
            accum = self._capture_accum[name] = _CaptureAccum(
                op=op, metric=metric, token_capture=token_capture
            )
        accum.add(result, weight)

    def _flush_captures(self) -> None:
        """Combine each tag's captures into one record."""
        if self._capture_accum and self.reducer is not None:
            finish_cp_captures(
                [
                    accum.weighted_results
                    for accum in self._capture_accum.values()
                    if any(
                        result.cp_contribution is not None
                        for result, _ in accum.weighted_results
                    )
                ],
                self.reducer,
            )
        for name, accum in self._capture_accum.items():
            weighted_results = accum.weighted_results
            first, _ = weighted_results[0]
            if len(weighted_results) > 1 and accum.op is None:
                raise ValueError(
                    f"MonitorSource: '{name}' was captured {len(weighted_results)} times "
                    f"in one batch, but metric '{accum.metric.name}' declares "
                    "no reduce stages, so there is no operator to combine the "
                    "captures with. Give the metric a reduce op, or stop "
                    "hooking a module that runs several times per microbatch."
                )
            value = accum.combine()
            first.value = value if first.pending else value.float()
            self._publish(
                name,
                accum.metric,
                first,
                token_capture=accum.token_capture,
                nonempty=any(weight for _, weight in weighted_results),
                output_dtype=torch.float32
                if first.pending
                and value.dtype in (torch.float64, torch.bfloat16, torch.float16)
                else None,
            )
        self._capture_accum.clear()

    def _matches(self, name: str) -> bool:
        if self._include and not any(pattern.search(name) for pattern in self._include):
            return False
        return not any(pattern.search(name) for pattern in self._exclude)

    @staticmethod
    def _segment_regex(pattern: str) -> re.Pattern:
        """The pattern, anchored to whole dot-segments of the FQN.

        A bare ``re.search`` made ``layers.1`` drop layers 1, 10 AND 11 — a
        substring match plus the unescaped dot. Both ends are pinned to a
        segment boundary instead, so a pattern matches a whole run of
        segments: ``layers.1`` matches ``layers.1.attention.wq`` and
        ``mtp.layers.1.f`` but not ``layers.10``; ``wq`` does not match
        ``wq_norm``. Everything inside is still a regex, and ``^`` keeps
        working — ``^layers\\.1`` pins to the top level, which is how the MTP
        head's ``mtp.layers.1`` is kept while ``layers.1`` is dropped.
        """
        return re.compile(rf"(?:^|(?<=\.))(?:{pattern})(?=\.|$)")

    def _filter_fqns(self, names: Sequence[str], what: str) -> set[str]:
        """The names the patterns keep, saying out loud what the filter did.

        Silence is how a typo'd pattern hides: one that matched nothing and
        one that dropped a third of the model would otherwise look identical.
        A configured filter therefore logs its kept/total count, and every
        pattern that matched no name at all warns.
        """
        if not self._include and not self._exclude:
            return set(names)
        kept = {name for name in names if self._matches(name)}
        for raw, compiled in zip(self._raw_patterns, [*self._include, *self._exclude]):
            if not any(compiled.search(name) for name in names):
                logger.warning(
                    "%s: pattern %r matched none of the %d %s — likely a typo, "
                    "or a substring of a segment (patterns match whole "
                    "dot-segments; use e.g. '.*proj' for a partial one).",
                    type(self).__name__,
                    raw,
                    len(names),
                    what,
                )
        logger.info(
            "%s: include/exclude patterns keep %d of %d %s",
            type(self).__name__,
            len(kept),
            len(names),
            what,
        )
        return kept
