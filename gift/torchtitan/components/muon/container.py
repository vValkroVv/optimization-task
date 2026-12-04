"""Optimizer container for Muon.

The base ``OptimizersContainer`` builds ``optimizer_cls(param_groups)`` and nothing
else, which is not enough for Muon: it needs each parameter's FQN (to decide what Muon
owns and how it decomposes into items) and it must see final DTensor placements. This
subclass supplies both.

Muon and AdamW live in one optimizer with the model's parameter groups, so
the LR scheduler stays shared and ``get_optimizer_state_dict`` sees one object
per model part -- which is what keeps DCP resharding working.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from pickle import UnpicklingError
from typing import Any, TypeAlias, TYPE_CHECKING

import torch
import torch.nn as nn
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.checkpoint.stateful import Stateful

from torchtitan.components.muon.contract import collect_optim_plan, OptimPlan
from torchtitan.components.muon.muon import Muon
from torchtitan.components.optimizer import OptimizersContainer
from torchtitan.config.schema.components.muon import MuonOptimizersContainerConfig
from torchtitan.protocols.optim import MatrixSplitOptions
from torchtitan.tools.logging import logger
from torchtitan.tools.parameter_names import canonical_fqn

if TYPE_CHECKING:
    from torch.distributed.checkpoint.metadata import Metadata

    from torchtitan.distributed.parallel_dims import ParallelDims

__all__ = ["MuonOptimizersContainer"]


def _adam_parameter_names(metadata: Metadata, state_key: str) -> set[str]:
    names = set()
    prefix = state_key + "."
    for key in metadata.state_dict_metadata:
        if key.startswith(prefix):
            section, _, field = key[len(prefix) :].partition(".")
            if section in ("state", "param_groups"):
                names.add(field.rpartition(".")[0])
    return names


class AdamWarmStartState:
    """Load-only Adam fields, adapted by the backend before checkpoint loading."""

    restore_scheduler_position_only = True

    def __init__(
        self,
        container: MuonOptimizersContainer,
        *,
        read_metadata: Callable[[], Metadata] | None,
        state_key: str,
    ) -> None:
        self.container = container
        self.buffers: dict[str, Any] = {}
        self._source_error: str | None = None
        self._source_dtype_known = read_metadata is not None
        metadata = None
        if read_metadata is not None:
            try:
                metadata = read_metadata()
            except (OSError, EOFError, UnpicklingError, ValueError) as exc:
                self._source_error = (
                    f"Cannot read Adam source metadata for {state_key!r}: {exc}"
                )
                return
        try:
            self._build_buffers(metadata, state_key)
        except ValueError as exc:
            # Coordinate rank-local manifest errors before any state is committed.
            self._source_error = str(exc)
            self.buffers.clear()

    def _build_buffers(self, metadata: Metadata | None, state_key: str) -> None:
        source_names = (
            _adam_parameter_names(metadata, state_key) if metadata is not None else None
        )
        for optimizer in self.container.optimizers:
            assert isinstance(optimizer, Muon)
            aliases: dict[str, set[str]] = defaultdict(set)
            for alias, owner in optimizer.selection.aliases.items():
                aliases[owner].add(canonical_fqn(alias))
            groups = {
                id(param): group
                for group in optimizer.param_groups
                for param in group["params"]
            }
            for idx, param in enumerate(optimizer._param_of_index):
                fqn = optimizer._fqns[idx]
                candidates = aliases[optimizer.selection.aliases[fqn]]
                name = canonical_fqn(fqn)
                if len(candidates) > 1:
                    if source_names is None:
                        raise ValueError(
                            "Adam import for tied parameters requires source metadata. "
                            "Pass read_metadata=reader.read_metadata and state_key "
                            "matching the optimizer key passed to dcp.load."
                        )
                    matches = candidates.intersection(source_names)
                    if len(matches) != 1:
                        raise ValueError(
                            f"Expected one Adam history for tied aliases {sorted(candidates)} "
                            f"under state_key={state_key!r}, found {sorted(matches)}. "
                            "Use a single saved history and the optimizer key "
                            "passed to dcp.load."
                        )
                    name = matches.pop()
                group = groups[id(param)]
                self.buffers[f"state.{name}.step"] = torch.zeros(
                    (), dtype=torch.float64
                )
                self.buffers[f"param_groups.{name}.betas"] = group["betas"]
                fields = (
                    ("exp_avg",)
                    if optimizer._is_muon[idx]
                    else ("exp_avg", "exp_avg_sq")
                )
                for field in fields:
                    key = f"state.{name}.{field}"
                    # DCP copies into the provided dtype. Preserve every source bit
                    # until import validates both the history and the target cast.
                    dtype = torch.float64
                    if metadata is not None:
                        entry = metadata.state_dict_metadata.get(f"{state_key}.{key}")
                        if (
                            not isinstance(entry, TensorStorageMetadata)
                            or not entry.properties.dtype.is_floating_point
                        ):
                            raise ValueError(
                                f"{name}: source {field} must be a floating tensor under state_key={state_key!r}"
                            )
                        dtype = entry.properties.dtype
                    self.buffers[key] = optimizer._zeros_like_param(param, dtype=dtype)
                self.buffers[f"param_groups.{name}.amsgrad"] = False
                self.buffers[f"param_groups.{name}.maximize"] = False

    def state_dict(self) -> dict[str, Any]:
        return self.buffers

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.container._load_adam_flattened(
            state_dict,
            owned_buffers=True,
            source_error=self._source_error,
            source_dtype_known=self._source_dtype_known,
        )
        self.buffers = {}


class MuonOptimizersContainer(OptimizersContainer):
    """``OptimizersContainer`` that builds :class:`Muon` instead of AdamW."""

    @classmethod
    def runtime_kwargs(cls, parallel_dims: ParallelDims) -> dict[str, Any]:
        if parallel_dims.world_size == parallel_dims.pp:
            return {}
        return {"routing_group": parallel_dims.get_optimizer_mesh().get_group()}

    @classmethod
    def validate_model(
        cls, model: nn.Module, config: OptimizersContainer.Config
    ) -> None:
        if not isinstance(config, MuonOptimizersContainer.Config):
            raise ValueError("Muon model validation requires a Muon optimizer config")
        cls._build_selection(config, model)

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = MuonOptimizersContainerConfig

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[nn.Module],
        routing_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        self._adam_import_pending = config.init_from_adam
        self.model_parts = model_parts
        self.optimizers = []

        optimizer_kwargs = self._build_optimizer_kwargs(config)
        # `fused`/`foreach` are AdamW kernel-selection knobs with no Muon analogue.
        # Warn rather than drop silently, so a user who set `implementation` gets told
        # it had no effect.
        dropped = [k for k in ("fused", "foreach") if optimizer_kwargs.pop(k, False)]
        if dropped:
            logger.warning(
                "[Muon] ignoring optimizer implementation=%r: %s apply only to the "
                "Adam/AdamW kernels.",
                config.implementation,
                " and ".join(dropped),
            )

        all_params = []
        for model in self.model_parts:
            param_groups = self._build_param_groups(model, config, optimizer_kwargs)
            fqns = self._fqns_in_group_order(model, param_groups)
            selection = self._build_selection(config, model)
            self.optimizers.append(
                Muon(
                    param_groups,
                    fqns=fqns,
                    selection=selection,
                    init_from_adam=config.init_from_adam,
                    routing_group=routing_group,
                    muon_momentum=config.muon_momentum,
                    cautious_weight_decay=config.cautious_weight_decay,
                    use_normuon=config.use_normuon,
                    normuon_row_only=config.normuon_row_only,
                    renorm_update_rms=config.renorm_update_rms,
                    renorm_max_scale=config.renorm_max_scale,
                    num_iters=config.num_iters,
                    num_waves=config.num_waves,
                    router_weight_norm_scale=config.router_weight_norm_scale,
                    wire_dtype=getattr(torch, config.wire_dtype),
                    ortho_dtype=getattr(torch, config.ortho_dtype),
                    nonfinite_policy=config.nonfinite_policy,
                    nonfinite_input_policy=config.nonfinite_input_policy,
                    nonfinite_check_every=config.nonfinite_check_every,
                    diag_log_every=config.diag_log_every,
                    diag_first_n=config.diag_first_n,
                    diag_max_logs=config.diag_max_logs,
                    **optimizer_kwargs,
                )
            )
            for group in param_groups:
                all_params.extend(group["params"])

        self._validate_length(len(self.model_parts))
        self._post_init(all_params, optimizer_kwargs)

    def checkpoint_load_state(
        self,
        *,
        read_metadata: Callable[[], Metadata] | None = None,
        state_key: str = "optimizer",
    ) -> Stateful:
        if self._adam_import_pending:
            return AdamWarmStartState(
                self, read_metadata=read_metadata, state_key=state_key
            )
        return self

    def state_dict(self) -> dict[str, Any]:
        if self._adam_import_pending:
            raise ValueError(
                "init_from_adam must load Adam history before saving optimizer state"
            )
        self._initialize_native_checkpoint_state()
        return super().state_dict()

    def _initialize_native_checkpoint_state(self) -> None:
        # DCP otherwise calls step() with synthetic zero gradients on a fresh
        # optimizer; that changes the counters and is undefined for Adam eps=0.
        for optimizer in self.optimizers:
            assert isinstance(optimizer, Muon)
            optimizer.initialize_checkpoint_state()

    def load_adam_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Import flattened Adam fields by FQN, retaining target groups and weights."""
        self._load_adam_flattened(state_dict, owned_buffers=False)

    def _load_adam_flattened(
        self,
        state_dict: dict[str, Any],
        *,
        owned_buffers: bool,
        source_error: str | None = None,
        source_dtype_known: bool = True,
    ) -> None:
        states: dict[str, dict[str, Any]] = {}
        groups: dict[str, dict[str, Any]] = {}
        first = self.optimizers[0]
        assert isinstance(first, Muon)
        validated = []
        error = None
        try:
            if source_error is not None:
                raise ValueError(source_error)
            for key, value in state_dict.items():
                if key.startswith("state."):
                    name, _, field = key.removeprefix("state.").rpartition(".")
                    states.setdefault(name, {})[field] = value
                elif key.startswith("param_groups."):
                    name, _, field = key.removeprefix("param_groups.").rpartition(".")
                    groups.setdefault(name, {"params": [name]})[field] = value
            if not states or not groups:
                raise ValueError(
                    "Adam import requires flattened state and param_groups fields"
                )
            payload = {"state": states, "param_groups": list(groups.values())}
            for optimizer in self.optimizers:
                assert isinstance(optimizer, Muon)
                validated.append((optimizer, optimizer._validate_adam_state(payload)))
        except (ValueError, TypeError, AttributeError, KeyError) as exc:
            error = str(exc)
        first._agree_adam_import(error)
        prepared = []
        try:
            for optimizer, records in validated:
                prepared.append(
                    (
                        optimizer,
                        optimizer._stage_adam_state(
                            records,
                            owned_buffers=owned_buffers,
                            source_dtype_known=source_dtype_known,
                        ),
                    )
                )
        except (ValueError, TypeError, KeyError) as exc:
            error = str(exc)
        first._agree_adam_import(error)
        # Every local PP chunk has validated before any optimizer is changed.
        for optimizer, state in prepared:
            optimizer._commit_adam_state(state)
        self._adam_import_pending = False

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self._adam_import_pending:
            self.load_adam_state_dict(state_dict)
        else:
            self._initialize_native_checkpoint_state()
            super().load_state_dict(state_dict)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _fqns_in_group_order(
        model: nn.Module, param_groups: list[dict[str, Any]]
    ) -> list[str]:
        """FQN per parameter, in the exact order Muon will iterate the groups.

        Keyed by ``id`` because parameters are not hashable-by-value and a DTensor
        parameter compares elementwise.
        """
        by_id = {id(p): name for name, p in model.named_parameters()}
        fqns: list[str] = []
        for group in param_groups:
            for p in group["params"]:
                name = by_id.get(id(p))
                if name is None:
                    raise ValueError(
                        "a parameter in the optimizer groups is not in "
                        "model.named_parameters(); Muon needs an FQN for every parameter"
                    )
                fqns.append(name)
        return fqns

    @staticmethod
    def _build_selection(config: Config, model: nn.Module) -> OptimPlan:
        return collect_optim_plan(
            model,
            options=MatrixSplitOptions(
                head_split_grouping=config.head_split_grouping,
                head_split_group_size=config.head_split_group_size,
                head_split_output_projection=config.head_split_output_projection,
                split_kv_up_projection=config.split_kv_up_projection,
            ),
            unsupported_module_policy=config.unsupported_module_policy,
        )
