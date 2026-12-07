from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from typing import TypeAlias

from torchtitan.config.schema.callbacks.sources.dispatcher_source import (
    DispatcherSourceConfig,
)
from torchtitan.config.schema.callbacks.sources.dispatcher_source import MaxVioConfig
from torchtitan.config.schema.callbacks.sources.dispatcher_source import (
    MaxVioLevel,
    MaxVioWindow,
)
from torchtitan.callbacks.base import ObserverState
from torchtitan.callbacks.metrics.reducers import (
    _ResolvedGroup,
    CP_SUM,
    LOSS_MEAN,
    LOSS_SUM,
)
from torchtitan.callbacks.metrics.sample import MetricRecord, Sample
from torchtitan.config.schema.callbacks.metrics.sample import (
    AxisSpec,
    ReduceConfig,
    ReduceOp,
    ReduceStageConfig,
    StatOpConfig,
)
from torchtitan.callbacks.metrics.stats import (
    _local_tensor,
    apply_stat_op,
)
from torchtitan.callbacks.sources.base import (
    MonitorSource,
)
from torchtitan.callbacks.sources.moe_units import (
    MoEMonitorUnit,
    iter_moe_monitor_units,
)
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.distributed.pipeline_context import is_pipeline_metadata_inference
from torchtitan.distributed.pipeline_parallel import in_metadata_probe
from torchtitan.protocols.moe_monitoring import DispatchObservation

__all__ = [
    "DispatcherSource",
    "MaxVioConfig",
    "MaxVioLevel",
    "MaxVioWindow",
]

_MAX_VIO_REDUCTIONS = {
    MaxVioLevel.microbatch: ReduceStageConfig(group="batch", op=ReduceOp.mean),
    MaxVioLevel.ep_group: LOSS_MEAN,
}


def _gather_concat(
    tensor: torch.Tensor,
    mesh: DeviceMesh | None,
    dim: int = 0,
) -> torch.Tensor:
    """Concatenate per-rank tensors over a mesh (per-local-expert loads over ep)."""
    if mesh is None or mesh.size() <= 1:
        return tensor
    parts = [torch.empty_like(tensor) for _ in range(mesh.size())]
    dist.all_gather(parts, tensor.contiguous(), group=mesh.get_group())
    return torch.cat(parts, dim=dim)


@dataclass(slots=True)
class _UnitAccum:
    """One MoE unit's counters for the batch in progress."""

    # window key -> running histogram sum of this batch's forwards
    sums: dict[str, torch.Tensor]
    # window key -> (forwards_per_batch, E) block, one row per forward
    rows: dict[str, torch.Tensor]
    # Next row to write; doubles as the forward count the log step verifies.
    cursor: torch.Tensor
    # This rank's tokens per expert, summed over the batch's forwards.
    local: torch.Tensor
    drop: torch.Tensor | None = None

    def zero_(self) -> None:
        self.drop = None
        torch._foreach_zero_(
            [*self.sums.values(), *self.rows.values(), self.cursor, self.local]
        )


@dataclass(slots=True)
class _UnitWindow:
    """One MoE unit's logging window, preallocated to ``log_interval`` batches."""

    # window key -> (log_interval, E): one summed histogram per batch
    sums: dict[str, torch.Tensor]
    # window key -> (log_interval, forwards_per_batch, E)
    rows: dict[str, torch.Tensor]
    # Batches folded since the last consumer
    filled: int = 0

    def capacity(self) -> int:
        return next((t.shape[0] for t in (*self.sums.values(), *self.rows.values())), 0)

    def batches(self, buf: torch.Tensor) -> torch.Tensor:
        return buf[: min(self.filled, buf.shape[0])]

    def fold(self, accum: _UnitAccum) -> None:
        capacity = self.capacity()
        if capacity == 0:
            return
        slot = self.filled % capacity
        for key, buf in self.sums.items():
            buf[slot].copy_(accum.sums[key])
        for key, buf in self.rows.items():
            buf[slot].copy_(accum.rows[key])
        self.filled += 1


class DispatcherSource(MonitorSource):
    """Token-dispatcher load statistics of every MoE layer.

    A dispatcher is not an ``nn.Module``, so ``dispatch()`` cannot carry a
    forward hook; ``fit_start`` assigns its ``dispatch_monitor`` slot instead,
    and ``close`` clears it. Nothing accumulates model-side. Counts are
    collected on every batch — not only logged ones — because max_vio averages
    the whole logging window. Per-expert loads are gathered over ep, and
    metrics of every pipeline stage reach the logging stage through the
    emitter, so the logged values describe the full expert set. Histograms,
    batch accumulators, window buffers, and count collectives use int64;
    max_vio converts to float64 only after the count reductions.
    """

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = DispatcherSourceConfig

    config: Config

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.units: list[MoEMonitorUnit] = []
        self._input_group: _ResolvedGroup | None = None
        self._accum: dict[str, _UnitAccum] = {}
        self._window: dict[str, _UnitWindow] = {}
        # Batches one logging window spans; MonitoringCallback assigns it
        # before fit_start. Sizes the window buffers.
        self.log_interval = 1
        # The forwards derivation is checked once, on the process's first
        # batch: the check is a host sync.
        self._forwards_checked = False
        # Forwards one optimizer batch runs on this rank; sizes the row
        # blocks. Resolved in fit_start.
        self._forwards_per_batch = 1
        # Window keys required by the configured series.
        self._needs_sums: set[str] = set()
        self._needs_rows: set[str] = set()
        # Compiled dispatch reads one mask row per prepared PP microbatch.
        self._padding_mask_T: torch.Tensor | None = None
        self._prefix_mask_T: torch.Tensor | None = None
        self._masks_enabled = False
        # Step the cached max_vio below was computed for; -1 means "no cache".
        self._max_vio_step = -1
        self._max_vio_cache: dict[str, dict[str, float]] = {}

    def fit_start(self, state: ObserverState) -> None:
        units = iter_moe_monitor_units(state.model_parts)
        kept = self._filter_fqns([unit.name for unit in units], "MoE units")
        self.units = [unit for unit in units if unit.name in kept]

        self._masks_enabled = any(
            series.window != MaxVioWindow.global_ for series in self.config.max_vio
        )
        self._padding_mask_T = None
        self._prefix_mask_T = None

        pp_splits = 1
        if state.parallel_dims.pp_enabled:
            pp_splits = (
                state.config.training.local_batch_size
                // state.config.parallelism.pipeline_parallel_microbatch_size
            )
        self._forwards_per_batch = state.gradient_accumulation_steps * pp_splits
        self._forwards_checked = False

        self._needs_sums = {MaxVioWindow.global_}
        self._needs_rows = set()
        for series in self.config.max_vio:
            if series.level == MaxVioLevel.batch:
                self._needs_sums.add(series.window)
            else:
                self._needs_rows.add(series.window)

        dims = state.parallel_dims
        ep_mesh = dims.get_optional_mesh("ep")
        self._input_group = None
        if dims.get_optional_mesh("cp") is not None:
            assert self.reducer is not None
            if ep_mesh is None:
                self._input_group = self.reducer._resolve_group("cp")
            elif dims.tp == 1:
                self._input_group = self.reducer._resolve_group("expert_loss")
        ep_size = ep_mesh.size() if ep_mesh is not None else 1
        self._accum.clear()
        self._window.clear()
        for unit in self.units:
            if unit.dispatcher is not None:
                accum = self._allocate(unit, ep_size=ep_size, device=state.device)
                self._accum[unit.name] = accum
                self._window[unit.name] = _UnitWindow(
                    sums={
                        key: t.new_zeros(self.log_interval, *t.shape)
                        for key, t in accum.sums.items()
                    },
                    rows={
                        key: t.new_zeros(self.log_interval, *t.shape)
                        for key, t in accum.rows.items()
                    },
                )
                unit.dispatcher.dispatch_monitor = self._observe(accum)

    def close(self) -> None:
        super().close()
        for unit in self.units:
            if unit.dispatcher is not None:
                unit.dispatcher.dispatch_monitor = None
        self.units = []
        self._accum.clear()
        self._window.clear()

    def _masked_histogram(
        self, observation: DispatchObservation, mask_T: torch.Tensor
    ) -> torch.Tensor:
        """The global histogram with the masked-out tokens removed."""
        ids_TK = observation.topk_expert_ids_TK
        if mask_T.numel() != ids_TK.shape[0]:
            raise ValueError(
                f"DispatcherSource: token mask has {mask_T.numel()} entries but "
                f"the routing map has {ids_TK.shape[0]} tokens; the mask must be "
                "one entry per dispatched token."
            )
        num_experts = int(observation.local_tokens_per_expert.numel())
        flat = ids_TK.detach().to(torch.long).reshape(-1)
        flat = flat.masked_fill((flat < 0) | (flat >= num_experts), num_experts)
        weights = mask_T.reshape(-1, 1).to(torch.int64).expand(ids_TK.shape).reshape(-1)
        out = torch.zeros(num_experts + 1, dtype=torch.int64, device=flat.device)
        return out.scatter_add_(0, flat, weights)[:num_experts]

    def _observe(self, accum: _UnitAccum):
        """Fold one ``dispatch()`` into the batch in progress."""
        sums = accum.sums
        rows = accum.rows
        cursor, local = accum.cursor, accum.local

        def observe(observation: DispatchObservation) -> None:
            if self._is_recompute() or in_metadata_probe():
                return
            if not torch.compiler.is_compiling() and is_pipeline_metadata_inference():
                return
            with torch.no_grad():
                hists = {
                    # Keep routed counts exact when accumulating microbatches.
                    MaxVioWindow.global_: _local_tensor(
                        observation.global_tokens_per_local_expert,
                        full_tensor=True,
                        dtype=torch.int64,
                    )
                }
                pad = self._padding_mask_T
                if (
                    pad is not None
                    and pad.shape[-1] == observation.topk_expert_ids_TK.shape[0]
                ):
                    # This forward's PP chunk; a single row when pp_splits=1.
                    row = (cursor % pad.shape[0]).reshape(1)
                    pad_T = pad.index_select(0, row).reshape(-1)
                    prefix_T = self._prefix_mask_T.index_select(0, row).reshape(-1)
                    hists[MaxVioWindow.no_pad] = self._masked_histogram(
                        observation, pad_T
                    )
                    hists[MaxVioWindow.no_pad_no_prefix] = self._masked_histogram(
                        observation, pad_T & prefix_T
                    )
                elif self._masks_enabled:
                    keep_all = torch.ones_like(
                        observation.topk_expert_ids_TK[:, 0], dtype=torch.bool
                    )
                    full = self._masked_histogram(observation, keep_all)
                    hists[MaxVioWindow.no_pad] = full
                    hists[MaxVioWindow.no_pad_no_prefix] = full

                for key, total in sums.items():
                    total.add_(hists[key])
                if rows:
                    # One row per forward; clamped so the traced index stays in
                    # range, the first batch's check catches a wrong count.
                    index = cursor.reshape(1).clamp(max=self._forwards_per_batch - 1)
                    for key, block in rows.items():
                        block.index_copy_(0, index, hists[key].unsqueeze(0))
                cursor.add_(1)
                local.add_(
                    _local_tensor(
                        observation.local_tokens_per_expert,
                        full_tensor=True,
                        dtype=torch.int64,
                    )
                )
                if not torch.compiler.is_compiling() and self.active:
                    scores = observation.requested_topk_scores
                    keep = observation.capacity_keep_mask
                    if scores is not None and keep is not None:
                        requested = scores != 0
                        retained = requested & keep
                        tokens = requested.any(-1)
                        drop = torch.stack(
                            (
                                requested.sum(),
                                retained.sum(),
                                tokens.sum(),
                                (tokens & ~retained.any(-1)).sum(),
                                scores.sum(dtype=torch.float64),
                                (scores * ~keep).sum(dtype=torch.float64),
                            )
                        ).double()
                        if accum.drop is None:
                            accum.drop = drop
                        else:
                            accum.drop.add_(drop)

        return observe

    def _allocate(self, unit: MoEMonitorUnit, *, ep_size: int, device) -> _UnitAccum:
        """One unit's accumulators, sized from the routing contract."""
        num_experts = int(unit.router.num_experts)
        sizes = dict.fromkeys(self._needs_sums | self._needs_rows, num_experts)
        sizes[MaxVioWindow.global_] = num_experts // ep_size

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(*shape, dtype=torch.int64, device=device)

        return _UnitAccum(
            sums={key: zeros(sizes[key]) for key in self._needs_sums},
            rows={
                key: zeros(self._forwards_per_batch, sizes[key])
                for key in self._needs_rows
            },
            cursor=torch.zeros((), dtype=torch.long, device=device),
            local=zeros(num_experts),
        )

    def batch_prepared(self, state: ObserverState) -> None:
        """Install the prepared local masks before the pipeline runs its forwards."""
        if not self._masks_enabled or not self._accum:
            return
        parts = state.prepared_tokens
        labels = parts[0].labels
        shape = (len(parts), labels.numel())
        if self._padding_mask_T is None or self._padding_mask_T.shape != shape:
            self._padding_mask_T = labels.new_empty(shape, dtype=torch.bool)
            self._prefix_mask_T = torch.empty_like(self._padding_mask_T)
        assert self._prefix_mask_T is not None
        for index, (labels, token_mask) in enumerate(parts):
            if token_mask is None:
                self._padding_mask_T[index].fill_(True)
            else:
                self._padding_mask_T[index].copy_(token_mask.reshape(-1))
            torch.ne(labels.reshape(-1), IGNORE_INDEX, out=self._prefix_mask_T[index])

    def batch_start(self, state: ObserverState) -> None:
        super().batch_start(state)
        for accum in self._accum.values():
            accum.zero_()

    def _max_vio(
        self,
        stacked: torch.Tensor,
        *,
        ep_mesh: DeviceMesh | None,
        level: MaxVioLevel,
    ) -> torch.Tensor | None:
        """Evaluate imbalance on the window's expert histograms."""
        batch = level == MaxVioLevel.batch
        reducer = self.reducer
        assert reducer is not None
        if level == MaxVioLevel.ep_group:
            ep_size = ep_mesh.size() if ep_mesh is not None else 1
            if ep_size <= 1:
                return None
            rows, num_experts = stacked.shape
            stacked = stacked.reshape(rows, ep_size, num_experts // ep_size).sum(-1)
        elif not batch:
            replicas = reducer.group_ranks("ep") if ep_mesh is not None else None
            if self._input_group is not None:
                stacked = reducer._reduce_resolved(
                    stacked, self._input_group, ReduceOp.sum, replica_ranks=replicas
                )
            else:
                stacked = reducer.reduce_stage(stacked, CP_SUM, replica_ranks=replicas)

        vio = apply_stat_op(
            stacked.double(), AxisSpec(), StatOpConfig(op="max_vio", dim=-1)
        )
        return vio.mean()

    def after_optimizer_step(self, state: ObserverState) -> None:
        del state
        if not self._forwards_checked and self._accum:
            self._forwards_checked = True
            cursors = torch.stack([accum.cursor for accum in self._accum.values()])
            for name, forwards in zip(self._accum, cursors.tolist(), strict=True):
                # A unit switched off by the gate dispatches nothing.
                if forwards and forwards != self._forwards_per_batch:
                    raise ValueError(
                        f"DispatcherSource: unit '{name}' dispatched {forwards} "
                        "times this batch, but fit_start derived "
                        f"{self._forwards_per_batch} forwards per batch (gradient "
                        "accumulation x pipeline microbatches); fix the "
                        "derivation, then rerun."
                    )

        for unit_name, accum in self._accum.items():
            self._window[unit_name].fold(accum)

    def _read_counters(self) -> dict[str, tuple[int, int]]:
        """``{unit: (forwards, routed)}`` — one host sync for every unit."""
        names = list(self._accum)
        if not names:
            return {}
        forwards = torch.stack([self._accum[name].cursor for name in names])
        routed = torch.stack(
            [self._accum[name].sums[MaxVioWindow.global_].sum() for name in names]
        )
        if self._input_group is not None and self._input_group.name == "cp":
            assert self.reducer is not None
            routed = self.reducer.reduce_stage(routed, CP_SUM)
        stacked = torch.stack((forwards, routed), dim=1)
        return {n: (int(f), int(r)) for n, (f, r) in zip(names, stacked.cpu().tolist())}

    def max_vio_by_unit(self, state: ObserverState) -> dict[str, dict[str, float]]:
        """``{unit name: {leaf: value}}`` for this step, computed once."""
        if self._max_vio_step == state.step:
            return self._max_vio_cache

        parallel_dims = state.parallel_dims
        ep_mesh = parallel_dims.get_optional_mesh("ep")
        ep_size = ep_mesh.size() if ep_mesh is not None else 1
        pack_scalars = parallel_dims.get_optional_mesh("cp") is not None
        reducer = self.reducer
        assert reducer is not None
        by_window: dict[tuple[str, bool], list[MaxVioConfig]] = {}
        for variant in self.config.max_vio:
            key = (variant.window, variant.level == MaxVioLevel.batch)
            by_window.setdefault(key, []).append(variant)
        result: dict[str, dict[str, float]] = {}
        pending: dict[
            tuple[str, str], tuple[ReduceStageConfig | None, torch.Tensor]
        ] = {}
        for unit in self.units:
            if unit.dispatcher is None:
                continue
            window = self._window.get(unit.name)
            values: dict[str, float] = {}
            if window is not None and window.filled:
                for (key, batch), variants in by_window.items():
                    buf = (window.sums if batch else window.rows).get(key)
                    if buf is None:
                        continue
                    stacked = window.batches(buf).reshape(-1, buf.shape[-1])
                    ep_multiplier = 1
                    if ep_mesh is not None and ep_size > 1:
                        if key == MaxVioWindow.global_:
                            stacked = _gather_concat(stacked, ep_mesh, dim=-1)
                        elif batch and not parallel_dims.tp_enabled:
                            # At TP=1, LOSS spans each EP block. Preserve one
                            # copy of the block's histogram per EP rank.
                            ep_multiplier = ep_size
                        else:
                            stacked = stacked.clone(
                                memory_format=torch.contiguous_format
                            )
                            dist.all_reduce(stacked, group=ep_mesh.get_group())
                    if batch:
                        stacked = reducer.reduce_stage(stacked, LOSS_SUM)
                        if ep_multiplier > 1:
                            stacked = stacked * ep_multiplier
                    for variant in variants:
                        value = self._max_vio(
                            stacked, ep_mesh=ep_mesh, level=variant.level
                        )
                        if value is None:
                            continue
                        stage = _MAX_VIO_REDUCTIONS.get(variant.level)
                        if pack_scalars:
                            pending[unit.name, variant.name] = (stage, value)
                        else:
                            if stage is not None:
                                value = reducer.reduce_stage(value, stage)
                            values[variant.name] = float(value.item())
                window.filled = 0
            result[unit.name] = values

        if pending:
            by_stage: dict[
                ReduceStageConfig | None, list[tuple[tuple[str, str], torch.Tensor]]
            ] = {}
            for name, (stage, value) in pending.items():
                by_stage.setdefault(stage, []).append((name, value))
            packed_names = []
            packed_values = []
            for stage, entries in by_stage.items():
                names, scalars = zip(*entries, strict=True)
                packed = torch.stack(scalars)
                if stage is not None:
                    packed = reducer.reduce_stage(packed, stage)
                packed_names.extend(names)
                packed_values.append(packed)
            packed = (
                packed_values[0]
                if len(packed_values) == 1
                else torch.cat(packed_values)
            )
            for (unit_name, series), scalar in zip(
                packed_names, packed.tolist(), strict=True
            ):
                result[unit_name][series] = float(scalar)

        result = {
            unit_name: {
                variant.name: values[variant.name]
                for variant in self.config.max_vio
                if variant.name in values
            }
            for unit_name, values in result.items()
        }

        self._max_vio_step = state.step
        self._max_vio_cache = result
        return result

    def batch_end(self, state: ObserverState) -> None:
        super().batch_end(state)
        if not self.active:
            return

        parallel_dims = state.parallel_dims
        ep_mesh = parallel_dims.get_optional_mesh("ep")
        max_vio = self.max_vio_by_unit(state)
        metrics: dict[str, float] = {}
        model_level: dict[str, float] = {}
        model_level_layers: dict[str, int] = {}
        # EP peers share the model's unit order within a pipeline stage, even
        # when their observation dictionaries were populated in a different order.
        drop_names = [
            unit.name
            for unit in self.units
            if unit.name in self._accum and self._accum[unit.name].drop is not None
        ]
        drop_by_unit: dict[str, list[float]] = {}
        if drop_names:
            drop_totals = torch.stack([self._accum[name].drop for name in drop_names])
            mesh = self._input_group.mesh if self._input_group is not None else ep_mesh
            if mesh is not None and mesh.size() > 1:
                dist.all_reduce(drop_totals, group=mesh.get_group())
            drop_by_unit = dict(zip(drop_names, drop_totals.tolist(), strict=True))

        counters = self._read_counters()
        for unit in self.units:
            accum = self._accum.get(unit.name)
            forwards, routed = counters.get(unit.name, (0, 0))
            if accum is None or forwards == 0:
                # Rank-symmetric: every rank of the stage skips in lockstep.
                continue
            local_sum = accum.local
            glob_sum = accum.sums[MaxVioWindow.global_]
            prefix = f"{self.config.namespace}/{unit.name}"
            drop = drop_by_unit.get(unit.name)
            if drop is not None:
                requested, retained, tokens, lost, mass, lost_mass = drop
                for leaf, value in {
                    "requested_assignments": requested,
                    "retained_assignments": retained,
                    "dropped_assignments": requested - retained,
                    "assignment_drop_fraction": (requested - retained)
                    / max(requested, 1),
                    "fully_dropped_token_fraction": lost / max(tokens, 1),
                    "dropped_score_mass_fraction": lost_mass / mass if mass else 0.0,
                }.items():
                    metrics[f"{prefix}/token_drop/{leaf}"] = value

            for leaf, vector, vector_metrics, replica_group in (
                (
                    "local_tokens_per_expert",
                    local_sum,
                    self.config.local_tokens_metrics,
                    None,
                ),
                (
                    "global_tokens_per_local_expert",
                    glob_sum,
                    self.config.global_tokens_metrics,
                    "ep",
                ),
            ):
                if not vector_metrics or vector.numel() == 0:
                    continue
                if replica_group == "ep":
                    vector = _gather_concat(vector, ep_mesh)
                self._record(
                    Sample(
                        name=f"{prefix}/{leaf}",
                        value=vector.double(),
                        axes=AxisSpec(names=("expert",)),
                        metrics=vector_metrics,
                        replica_group=replica_group,
                    )
                )

            for leaf, value in max_vio.get(unit.name, {}).items():
                metrics[f"{prefix}/{leaf}"] = value
                model_level[leaf] = model_level.get(leaf, 0.0) + value
                model_level_layers[leaf] = model_level_layers.get(leaf, 0) + 1

            # Counts, not routed_input.shape[0]: fp8/HybridEP pad the rows.
            metrics[f"{prefix}/routed_tokens"] = float(routed)

        pp_mesh = parallel_dims.get_optional_mesh("pp")
        leaves = tuple(variant.name for variant in self.config.max_vio)
        if leaves and pp_mesh is not None and pp_mesh.size() > 1:
            pooled = torch.tensor(
                [model_level.get(leaf, 0.0) for leaf in leaves]
                + [float(model_level_layers.get(leaf, 0)) for leaf in leaves],
                dtype=torch.float64,
                device=state.device,
            )
            dist.all_reduce(pooled, group=pp_mesh.get_group())
            totals_list = pooled[: len(leaves)].tolist()
            counts = pooled[len(leaves) :].tolist()
            model_level = {
                leaf: totals_list[i] for i, leaf in enumerate(leaves) if counts[i] > 0
            }
            model_level_layers = {
                leaf: int(counts[i]) for i, leaf in enumerate(leaves) if counts[i] > 0
            }
        for leaf, total in model_level.items():
            name = f"{self.config.namespace}/{self.config.model_level_leaf}/{leaf}"
            metrics[name] = total / model_level_layers[leaf]

        for name, value in metrics.items():
            self._records.append(
                MetricRecord(
                    name=name,
                    value=float(value),
                    step=self._step,
                    reduce=ReduceConfig(),
                )
            )
