from dataclasses import dataclass, field

import torch

from torchtitan.config.schema.callbacks.metrics.sample import (
    AxisSpec,
    DTensorMode,
    MetricConfig,
    MetricStepConfig,
    ReduceConfig,
    ReduceStageConfig,
    StatOpConfig,
)
from torchtitan.protocols.batch import SequenceShard

__all__ = [
    "AxisSpec",
    "DTensorMode",
    "MetricConfig",
    "MetricRecord",
    "MetricStepConfig",
    "MetricValue",
    "ReduceConfig",
    "ReduceStageConfig",
    "Sample",
    "StatOpConfig",
]


@dataclass(frozen=True, slots=True)
class CPShard:
    """Physical tensor dimensions of a CP shard and the logical tensor shape."""

    dim: int
    # A sequence shard has a singleton physical batch dim before materialization.
    batch_dim: int | None = None
    logical_shape: tuple[int, ...] | None = None

    def after_reduction(self, dims: tuple[int, ...]) -> "CPShard":
        """Project the placement through a reduction on local dimensions."""
        shard_dim, batch_dim, shape = self.dim, self.batch_dim, self.logical_shape
        # Removing higher dimensions first keeps the remaining indices valid.
        for dim in sorted(dims, reverse=True):
            shard_dim -= dim < shard_dim
            if batch_dim is not None:
                batch_dim = None if dim == batch_dim else batch_dim - (dim < batch_dim)
            if shape is not None:
                shape = shape[:dim] + shape[dim + 1 :]
        return CPShard(shard_dim, batch_dim, shape)


MetricValue = torch.Tensor | int | float


@dataclass(kw_only=True, slots=True)
class Sample:
    """Mutable in-flight payload: a value plus the metric plans to run on it."""

    name: str
    value: MetricValue
    axes: AxisSpec = field(default_factory=AxisSpec)
    metrics: list[MetricConfig] = field(default_factory=list)
    replica_group: str | None = None
    cp_shard: CPShard | None = None
    cp_sequence_shard: SequenceShard | None = None
    # Token captures retain their layout even when every token is valid.
    token_batch_dim: int | None = None
    token_mask: torch.Tensor | None = None
    # The mask is local to the capture, while the count covers the CP group.
    num_valid_tokens: int | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class MetricRecord:
    """Immutable computed metric awaiting reduction and logging.

    ``pending_stages`` holds reductions deferred to
    ``finalize_pending_reductions``. ``post_stats`` holds the stat steps of a
    ``[reduce..., stat...]`` metric, which by definition run on the REDUCED
    value: they are applied by ``apply_post_stats`` right after the pending
    reductions resolve, on ``post_axes``. Deferring the whole chain is what
    lets the reductions of many such records fuse into one collective instead
    of one inline collective per metric per layer.
    """

    name: str
    value: MetricValue
    step: int
    reduce: ReduceConfig
    pending_stages: tuple[ReduceStageConfig, ...] = ()
    post_stats: tuple[MetricStepConfig, ...] = ()
    post_axes: AxisSpec = AxisSpec()
    # Ranks already holding the same value before the deferred reductions.
    replica_ranks: frozenset[int] | None = None
    # A deferred contribution may require higher precision than its final metric.
    output_dtype: torch.dtype | None = None
    sum_count: bool = False
