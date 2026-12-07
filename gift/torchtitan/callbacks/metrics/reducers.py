import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import cache

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from torchtitan.callbacks.metrics.sample import MetricRecord
from torchtitan.callbacks.metrics.stat_ops import pack_extremum, unpack_extremum
from torchtitan.config.schema.callbacks.metrics.sample import (
    REDUCE_GROUP_ALIASES,
    ReduceGroup,
    ReduceOp,
    ReduceStageConfig,
)
from torchtitan.callbacks.metrics.timers import gigatimer
from torchtitan.distributed import ParallelDims
from torchtitan.protocols.sharding_backend import ShardStats
from torchtitan.tools.logging import logger

STEP_SEP = "\x1f"
CP_SUM = ReduceStageConfig(group="cp", op=ReduceOp.sum)
LOSS_SUM = ReduceStageConfig(group="loss", op=ReduceOp.sum)
LOSS_MEAN = ReduceStageConfig(group="loss", op=ReduceOp.mean)

# "mean" maps onto SUM: it is a SUM collective followed by a division by the
# group size, which happens in _reduce_tensor_.
_REDUCE_OPS = {
    ReduceOp.sum: dist.ReduceOp.SUM,
    ReduceOp.mean: dist.ReduceOp.SUM,
    ReduceOp.max: dist.ReduceOp.MAX,
    ReduceOp.min: dist.ReduceOp.MIN,
}

_CP_EP_UNSUPPORTED_AXES_BY_REPLICA = {
    "cp": frozenset({"ep", "efsdp"}),
    "ep": frozenset({"cp", "batch", "dp_shard", "fsdp", "loss"}),
}


def _dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def _reduce_tensor_(
    value: torch.Tensor,
    *,
    group: dist.ProcessGroup | None,
    op: ReduceOp,
) -> None:
    """Reduce a private buffer in place on one process group."""
    reduce_op = _REDUCE_OPS.get(op)
    if reduce_op is None:
        raise ValueError(f"Unsupported monitoring reduce op: {op}")

    dist.all_reduce(value, op=reduce_op, group=group)

    if op == ReduceOp.mean:
        value /= dist.get_world_size(group)


@dataclass(frozen=True, slots=True)
class _ResolvedGroup:
    name: ReduceGroup
    mesh: DeviceMesh | None
    ranks: frozenset[int]

    @property
    def axes(self) -> frozenset[str]:
        return frozenset((self.name,) if isinstance(self.name, str) else self.name)


def _redundant_sum_copy(
    group: _ResolvedGroup, replica_ranks: frozenset[int] | None
) -> bool:
    if replica_ranks is None:
        return False
    shared = group.ranks & replica_ranks
    return len(shared) > 1 and dist.get_rank() != min(shared)


@dataclass(slots=True)
class ParallelReducer:
    parallel_dims: ParallelDims
    shard_stats: ShardStats | None = None
    ragged_tensor_types: tuple[type[torch.Tensor], ...] = field(init=False, repr=False)
    sharded_tensor_types: tuple[type[torch.Tensor], ...] = field(init=False, repr=False)
    _resolved_groups: dict[ReduceGroup, _ResolvedGroup | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _replica_stage_maps: dict[
        tuple[str, tuple[ReduceStageConfig, ...]],
        Mapping[ReduceStageConfig, ReduceStageConfig],
    ] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.ragged_tensor_types = (
            self.shard_stats.tensor_types if self.shard_stats is not None else ()
        )
        self.sharded_tensor_types = (DTensor, *self.ragged_tensor_types)

    def reduce_stages(
        self,
        value: torch.Tensor,
        stages: Iterable[ReduceStageConfig],
        *,
        replica_group: str | None = None,
    ) -> torch.Tensor:
        """Apply a sequence of reduction stages in order."""
        replica_ranks = (
            self.group_ranks(replica_group) if replica_group is not None else None
        )
        result = value
        for stage in stages:
            result = self.reduce_stage(result, stage, replica_ranks=replica_ranks)
        return result

    @staticmethod
    def ranks_of(mesh: DeviceMesh) -> frozenset[int]:
        """The global ranks of ``mesh`` (this rank's slice of it, for a submesh)."""
        return frozenset(int(r) for r in mesh.mesh.flatten().tolist())

    def group_ranks(self, group: ReduceGroup) -> frozenset[int] | None:
        """Return the global ranks in this rank's reduction group."""
        resolved = self._resolve_group(group)
        return None if resolved is None else resolved.ranks

    def replica_reductions(
        self,
        stages: tuple[ReduceStageConfig, ...],
        *,
        replica_group: str,
    ) -> Mapping[ReduceStageConfig, ReduceStageConfig]:
        """Resolve a plan's active stages and validate them for the source replicas."""
        key = (replica_group, stages)
        if (active := self._replica_stage_maps.get(key)) is not None:
            return active
        if not stages or not _dist_ready():
            return {}
        dims = self.parallel_dims
        unsupported_axes = (
            _CP_EP_UNSUPPORTED_AXES_BY_REPLICA.get(replica_group)
            if dims.get_optional_mesh("cp") is not None
            and dims.get_optional_mesh("ep") is not None
            else None
        )
        resolved_stages = {}
        for stage in stages:
            resolved = self._resolve_stage(stage)
            if resolved is None:
                continue
            if replica_group == "cp" and stage.group in ("cp", ("cp",)):
                raise ValueError(
                    "The metric already combines the CP shards. "
                    "Use a reduce stage with group: null for microbatch aggregation."
                )
            if unsupported_axes and resolved.axes & unsupported_axes:
                raise ValueError(
                    f"Monitoring reduction {stage.group!r} on {replica_group.upper()} "
                    "replicas is unsupported with both CP and EP enabled."
                )
            resolved_stages[stage] = (
                stage
                if stage.group == resolved.name
                else replace(stage, group=resolved.name)
            )
        self._replica_stage_maps[key] = resolved_stages
        return resolved_stages

    def reduce_counting_copies(
        self,
        value: torch.Tensor,
        stages: Iterable[ReduceStageConfig],
        copies: frozenset[int],
    ) -> tuple[torch.Tensor, frozenset[int]]:
        """Reduce a value that the ranks in ``copies`` hold identically."""
        result = value
        for stage in stages:
            resolved = self._resolve_stage(stage)
            if resolved is None:
                continue
            result = self._reduce_resolved(
                result, resolved, stage.op, replica_ranks=copies
            )
            copies = copies | resolved.ranks
        return result, copies

    def cp_result_replicas(
        self, stages: tuple[ReduceStageConfig, ...]
    ) -> frozenset[int] | None:
        """Keep CP replicas when a later stage sees more than one copy."""
        if not stages:
            return None
        cp_ranks = self.group_ranks("cp")
        assert cp_ranks is not None
        for stage in stages:
            resolved = self._resolve_stage(stage)
            if resolved is not None and len(resolved.ranks & cp_ranks) > 1:
                return cp_ranks
        return None

    def _resolve_stage(self, stage: ReduceStageConfig) -> _ResolvedGroup | None:
        if stage.group is None or not _dist_ready():
            return None
        return self._resolve_group(stage.group)

    def _resolve_group(self, group: ReduceGroup) -> _ResolvedGroup | None:
        if group not in self._resolved_groups:
            name = self._normalize_group(group)
            if name not in self._resolved_groups:
                self._validate_group(name, group)
                self._resolved_groups[name] = self._build_group(name)
            self._resolved_groups[group] = self._resolved_groups[name]
        return self._resolved_groups[group]

    def _build_group(self, group: ReduceGroup) -> _ResolvedGroup | None:
        if group == "world":
            return _ResolvedGroup(group, None, frozenset(range(dist.get_world_size())))
        mesh = self._get_mesh(group)
        if mesh is None or mesh.size() <= 1:
            return None
        if isinstance(group, tuple) and mesh.mesh_dim_names:
            active_axes = tuple(
                "loss" if axis == "loss_mesh" else axis for axis in mesh.mesh_dim_names
            )
            group = active_axes[0] if len(active_axes) == 1 else active_axes
        resolved = self._resolved_groups.get(group)
        if resolved is None:
            resolved = self._resolved_groups[group] = _ResolvedGroup(
                group, mesh, self.ranks_of(mesh)
            )
        return resolved

    def reduce_stage(
        self,
        value: torch.Tensor,
        stage: ReduceStageConfig,
        *,
        replica_ranks: frozenset[int] | None = None,
    ) -> torch.Tensor:
        """Apply one configured reduction stage.

        No-op stages return ``value`` unchanged; a new detached tensor is
        produced only when a collective actually runs.
        """
        resolved = self._resolve_stage(stage)
        if resolved is None:
            return value
        return self._reduce_resolved(
            value, resolved, stage.op, replica_ranks=replica_ranks
        )

    def _reduce_resolved(
        self,
        value: torch.Tensor,
        resolved: _ResolvedGroup,
        op: ReduceOp,
        *,
        replica_ranks: frozenset[int] | None,
        inplace: bool = False,
    ) -> torch.Tensor:
        if replica_ranks is not None and resolved.ranks <= replica_ranks:
            return value
        redundant_copy = op == ReduceOp.sum and _redundant_sum_copy(
            resolved, replica_ranks
        )
        result = value.detach()
        if redundant_copy:
            result = result.zero_() if inplace else torch.zeros_like(result)
        elif not inplace:
            result = result.clone()

        mesh = resolved.mesh
        if mesh is None or mesh.ndim == 1:
            _reduce_tensor_(
                result, group=None if mesh is None else mesh.get_group(), op=op
            )
        else:
            axes = tuple(mesh.mesh_dim_names or ())
            if len(axes) != mesh.ndim:
                raise ValueError(
                    f"Monitoring reduce group {resolved.name!r} resolves to a "
                    f"{mesh.ndim}-axis mesh whose axes are unnamed ({axes!r}), "
                    "so they cannot be reduced one at a time. Use one axis per "
                    "ReduceStageConfig, or a pre-flattened axis such as 'loss'."
                )
            for axis in axes:
                _reduce_tensor_(result, group=mesh.get_group(axis), op=op)
        return result

    def reduce_over_groups(
        self,
        value: torch.Tensor,
        groups: tuple[str, ...],
        op: ReduceOp,
    ) -> torch.Tensor:
        """Apply the same reduction operation over several groups."""
        stages = (ReduceStageConfig(group=group, op=op) for group in groups)
        return self.reduce_stages(value, stages)

    def _normalize_group(
        self,
        group: str | tuple[str, ...],
    ) -> str | tuple[str, ...]:
        if isinstance(group, str):
            return REDUCE_GROUP_ALIASES.get(group, group)

        normalized = tuple(REDUCE_GROUP_ALIASES.get(name, name) for name in group)

        if normalized == ("world",):
            return "world"

        if "world" in normalized:
            raise ValueError(
                "Monitoring reducer cannot mix 'world' with mesh dimensions"
            )

        return normalized

    def _validate_group(
        self,
        group_name: str | tuple[str, ...],
        configured_group: ReduceGroup,
    ) -> None:
        """Reject reductions that cross pipeline stages."""
        axes = (group_name,) if isinstance(group_name, str) else tuple(group_name)

        crosses_pp = "pp" in axes or (
            "world" in axes and getattr(self.parallel_dims, "pp_enabled", False)
        )

        if crosses_pp:
            raise ValueError(
                f"Monitoring reduce group {configured_group!r} spans the pipeline "
                "axis. Records are per model part, so the stages do not agree "
                "on how many values to reduce. Reduce over data axes (dp, cp) "
                "or ep instead; metrics reach the logging stage through "
                "gather_metrics_over_pp, not through a collective."
            )

    def _get_mesh(self, group: str | tuple[str, ...]) -> DeviceMesh | None:
        """Resolve a configured reduction group to a distributed mesh."""
        if not isinstance(group, str):
            # get_activated_mesh is required here: get_optional_mesh returns
            # None when any axis in a multi-axis group is disabled.
            return self.parallel_dims.get_activated_mesh(list(group))

        try:
            return self.parallel_dims.get_optional_mesh(group)
        except ValueError:
            if group == "fsdp":
                return self.parallel_dims.get_activated_mesh(["dp_shard", "cp"])
            raise


def sum_cp_buffer_(buffer: torch.Tensor, *, cp_mesh: DeviceMesh) -> torch.Tensor:
    """Sum a caller-owned buffer in place and return its detached result."""
    if _dist_ready() and cp_mesh.size() > 1:
        buffer = buffer.detach()
        _reduce_tensor_(buffer, group=cp_mesh.get_group(), op=ReduceOp.sum)
    return buffer


def sum_cp_values(
    values: tuple[torch.Tensor, ...], reducer: ParallelReducer
) -> tuple[torch.Tensor, ...]:
    """Pool a group of independent buffers with one CP collective."""
    if not values or (cp_mesh := reducer.parallel_dims.get_optional_mesh("cp")) is None:
        return values
    if len(values) == 1:
        (value,) = values
        return (reducer.reduce_stage(value.flatten(), CP_SUM).view_as(value),)
    packed = sum_cp_buffer_(
        torch.cat([value.flatten() for value in values]), cp_mesh=cp_mesh
    )
    parts = packed.split([value.numel() for value in values])
    return tuple(part.view_as(value) for part, value in zip(parts, values, strict=True))


@dataclass(frozen=True, slots=True)
class _ReductionGroup:
    stages: tuple[ReduceStageConfig, ...]
    replica_ranks: frozenset[int] | None
    output_dtype: torch.dtype
    device: torch.device
    shape: torch.Size
    sum_count: bool


@gigatimer.timer("timers_callback.finalize_pending_reductions", 1)
def finalize_pending_reductions(
    records: list[MetricRecord],
    reducer: ParallelReducer,
) -> list[MetricRecord]:
    """Batch deferred reductions and update ``records`` in place.

    With CP enabled, loss means are prescaled and redundant CP copies are
    zeroed so they can share a loss SUM. Scalar floating-point extrema carry
    a NaN flag in the same collective.

    Ranks must agree on record order and fuse-key partitioning so each group
    issues the same collectives in the same order.
    """

    @cache
    def resolve(
        stages: tuple[ReduceStageConfig, ...], replica_ranks: frozenset[int] | None
    ) -> tuple[tuple[tuple[ReduceStageConfig, _ResolvedGroup], ...], int | None]:
        active = tuple(
            (stage, group)
            for stage in stages
            if (group := reducer._resolve_stage(stage)) is not None
            and (replica_ranks is None or not group.ranks <= replica_ranks)
        )
        if len(stages) == 1 and active:
            stage, group = active[0]
            if (
                stage.op == ReduceOp.mean
                and stage.group in ("loss", ("loss",))
                and reducer.group_ranks("cp") is not None
            ):
                return active, len(group.ranks)
        return active, None

    groups: dict[_ReductionGroup, list[tuple[int, torch.Tensor, int]]] = {}
    cp_replicas: dict[_ReductionGroup, list[tuple[int, torch.Tensor, int]]] = {}

    for index, record in enumerate(records):
        if not record.pending_stages:
            continue

        value = record.value
        if not isinstance(value, torch.Tensor):
            records[index] = _reduce_non_tensor_record(record, reducer)
            continue

        stages, divisor = resolve(record.pending_stages, record.replica_ranks)
        if not stages:
            value = value.detach()
            if record.sum_count:
                total, count = value.unbind(-1)
                value = total / count.clamp_min(1)
            if record.output_dtype is not None:
                value = value.to(record.output_dtype)
            records[index] = replace(
                record,
                value=value,
                pending_stages=(),
                output_dtype=None,
                sum_count=False,
            )
            continue
        if divisor is not None and not value.is_floating_point():
            divisor = None
        cp_replicated_sum = (
            record.replica_ranks is not None
            and len(record.pending_stages) == 1
            and stages[0][0].op == ReduceOp.sum
            and stages[0][0].group in ("loss", ("loss",))
            and record.replica_ranks == reducer.group_ranks("cp")
        )
        fuse_loss_sum = divisor is not None or cp_replicated_sum
        group = _ReductionGroup(
            stages=(LOSS_SUM,) if fuse_loss_sum else record.pending_stages,
            replica_ranks=None if fuse_loss_sum else record.replica_ranks,
            output_dtype=record.output_dtype or value.dtype,
            device=value.device,
            shape=value.shape,
            sum_count=record.sum_count,
        )
        members = groups.setdefault(group, [])
        if cp_replicated_sum:
            members = cp_replicas.setdefault(group, [])
        members.append((index, value.detach(), divisor or 1))

    for group, members in groups.items():
        replicas = cp_replicas.get(group)
        if replicas is not None:
            members.extend(replicas)
        indices, values, divisors = zip(*members, strict=True)
        stages, _ = resolve(group.stages, group.replica_ranks)
        stacked = torch.stack(values)
        if replicas is not None and _redundant_sum_copy(
            stages[0][1], reducer.group_ranks("cp")
        ):
            stacked[-len(replicas) :].zero_()
        divisor = max(divisors)
        if divisor > 1:
            if min(divisors) == divisor:
                stacked.div_(divisor)
            else:
                shape = (len(divisors),) + (1,) * (stacked.ndim - 1)
                stacked.div_(stacked.new_tensor(divisors).view(shape))
        scalar_metrics = stacked.ndim == 1 and stacked.is_floating_point()
        for stage, resolved in stages:
            preserve_nan = scalar_metrics and stage.op in (ReduceOp.min, ReduceOp.max)
            payload = pack_extremum((stacked,), stage.op) if preserve_nan else stacked
            payload = reducer._reduce_resolved(
                payload,
                resolved,
                stage.op,
                replica_ranks=group.replica_ranks,
                inplace=replicas is not None,
            )
            stacked = unpack_extremum(payload) if preserve_nan else payload

        if group.sum_count:
            total, count = stacked.unbind(-1)
            stacked = total / count.clamp_min(1)
        for index, value in zip(
            indices, stacked.to(group.output_dtype).unbind(), strict=True
        ):
            records[index] = replace(
                records[index],
                value=value,
                pending_stages=(),
                replica_ranks=group.replica_ranks,
                output_dtype=None,
                sum_count=False,
            )
    return records


def _reduce_non_tensor_record(
    record: MetricRecord,
    reducer: ParallelReducer,
) -> MetricRecord:
    """Reduce a pending record whose value is a bare Python number."""
    value = reducer.reduce_stages(
        torch.tensor(float(record.value)), record.pending_stages
    )
    return replace(record, value=value, pending_stages=())


@dataclass(slots=True)
class PPGatherCache:
    """One caller's memory of which rank sends which tags."""

    layout: tuple[int, ...] | None = None
    names: list[list[str]] | None = None
    warned_conflicts: set[str] | None = None


def gather_metrics_over_pp(
    metrics: dict[str, float],
    parallel_dims: ParallelDims,
    cache: PPGatherCache | None = None,
) -> dict[str, float]:
    """Deliver per-stage metrics to whichever PP rank owns the logger.

    With a ``cache`` the values travel as one tensor on steps whose tag sets
    are unchanged (see ``_gather_pp_metrics``); without one, every step takes
    the object path — correct, just slower.

    ``parallel_dims`` may be absent where a callback publishes outside a
    trainer (tests, tooling): there are no stages to gather across.
    """
    if parallel_dims is None:
        return metrics
    mesh = parallel_dims.get_optional_mesh("pp")

    if mesh is None or mesh.size() <= 1 or not _dist_ready():
        return metrics

    gathered = _gather_pp_metrics(metrics, mesh.get_group(), cache)
    merged, conflicting = _merge_pp_metrics(gathered)

    if conflicting:
        clean = {key.partition(STEP_SEP)[2] or key for key in conflicting}
        if cache.warned_conflicts is None:
            cache.warned_conflicts = set()
        fresh = sorted(clean - cache.warned_conflicts)
        if fresh:
            cache.warned_conflicts.update(fresh)
            logger.warning(
                "Monitoring: %d tag(s) differ between pipeline stages and were "
                "split per stage rather than overwritten: %s",
                len(fresh),
                ", ".join(fresh[:8]),
            )

    return merged


def _names_fingerprint(names: list[str]) -> tuple[int, int]:
    """(count, 64-bit digest) of an ordered tag list.

    blake2b rather than ``hash()``: the fingerprint is compared ACROSS ranks,
    and ``hash()`` is salted per process.
    """
    digest = hashlib.blake2b("\x00".join(names).encode(), digest_size=8).digest()
    return len(names), int.from_bytes(digest, "little", signed=True)


def _collective_device(group: dist.ProcessGroup) -> torch.device:
    if dist.get_backend(group) == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _gather_pp_metrics(
    metrics: dict[str, float],
    group: dist.ProcessGroup,
    cache: PPGatherCache | None,
) -> list[dict[str, float] | None]:
    """Gather metrics from all ranks participating in the PP group."""
    world = dist.get_world_size(group)

    if cache is None:
        # No memory to compare against: plain object path, no extra exchange.
        gathered: list[dict[str, float] | None] = [None] * world
        dist.all_gather_object(gathered, metrics, group=group)
        return gathered

    device = _collective_device(group)
    names = list(metrics)

    fingerprint = torch.tensor(
        _names_fingerprint(names), dtype=torch.int64, device=device
    )
    fingerprints = [torch.empty_like(fingerprint) for _ in range(world)]
    dist.all_gather(fingerprints, fingerprint, group=group)
    layout = tuple(torch.stack(fingerprints).cpu().reshape(-1).tolist())

    if layout == cache.layout and cache.names is not None:
        lengths = [len(rank_names) for rank_names in cache.names]
        width = max(lengths)
        values = torch.zeros(width, dtype=torch.float64, device=device)
        if names:
            values[: len(names)] = torch.tensor(
                [metrics[name] for name in names], dtype=torch.float64
            )
        parts = [torch.empty_like(values) for _ in range(world)]
        dist.all_gather(parts, values, group=group)
        return [
            dict(zip(cache.names[rank], parts[rank][: lengths[rank]].tolist()))
            for rank in range(world)
        ]

    gathered = [None] * world
    dist.all_gather_object(gathered, metrics, group=group)
    cache.layout = layout
    cache.names = [list(part or {}) for part in gathered]
    return gathered


def _merge_pp_metrics(
    gathered: list[dict[str, float] | None],
) -> tuple[dict[str, float], set[str]]:
    """Merge per-stage metrics and identify conflicting tags."""
    seen: dict[str, float] = {}
    conflicting: set[str] = set()

    for part in gathered:
        for tag, value in (part or {}).items():
            if tag not in seen:
                seen[tag] = value
            elif seen[tag] != value:
                conflicting.add(tag)

    merged: dict[str, float] = {}
    for pp_rank, part in enumerate(gathered):
        for tag, value in (part or {}).items():
            merged[f"{tag}/pp_rank{pp_rank}" if tag in conflicting else tag] = value

    return merged, conflicting
