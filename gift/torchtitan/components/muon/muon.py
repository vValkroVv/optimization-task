"""Muon for 2-D weight matrices, AdamW for everything else.

Ported from llm-foundry (``composer/optim/muon.py``); see ``docs/muon_design.md``.

The matrix-resident path orthogonalizes each matrix on one rank and returns updates
to its owners. The reference path redundantly materializes complete matrices; it is
placement-agnostic and provides a numerical oracle for routed updates.

Optimizer state is DTensor-native so ``get_optimizer_state_dict`` handles checkpointing
and resharding with no custom code:

- ``momentum`` carries the parameter's own placements,
- ``exp_avg`` / ``exp_avg_sq`` likewise for AdamW parameters,
- ``normuon_v`` is ``Replicate()``-placed: on the reference path every rank computes
  identical second moments, so replication is exactly true. On the resident path,
  live EMAs are synchronized into this shadow before checkpoint serialization.
"""

from __future__ import annotations

import hashlib
import math
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, cast, overload, TYPE_CHECKING, TypeGuard

import torch
import torch.distributed as dist
from torch.distributed.tensor import (
    distribute_tensor,
    DTensor,
    Partial,
    Replicate,
)
from torch.optim import Optimizer
from torchtitan.components.muon.storage import is_ragged, local_buffer
from torchtitan.components.muon.telemetry import segment_prefix_ndim, UpdateMetrics

from torchtitan.components.muon.joint import (
    JointMatrix,
    validate_joint_matrices,
)
from torchtitan.components.muon.kernels import (
    cautious_parameter_update,
    HAS_TRITON,
    finite_gradient,
    count_nonfinite_batch_,
    repair_state_,
    try_apply_finite_update_,
)
from torchtitan.components.muon.items import (
    head_split_signature,
    ItemSpec,
    MuonSelection,
)
from torchtitan.components.muon.memory import (
    estimate_rank_memory,
    format_estimate,
    MuonMemoryEstimate,
)
from torchtitan.components.muon.ortho import (
    ns_coefficients,
    orthogonalize,
    SAFE_ORTHO_DTYPE,
)
from torchtitan.components.muon.routing import (
    build_wave_tables,
    Piece,
    RankSlab,
    WaveTable,
)
from torchtitan.components.muon.schedule import (
    assign_residents,
    assign_waves,
    build_scheduled_items,
    schedule_fingerprint,
)
from torchtitan.components.muon.shard_updates import (
    piece_view,
    ShardUpdateBatch,
    ShardUpdatePlan,
)
from torchtitan.components.muon.streams import MuonStreams
from torchtitan.components.muon.sharding import (
    gather_param_slabs,
    local_slab,
    routing_group_of,
)
from torchtitan.tools.logging import logger
from torchtitan.tools.parameter_names import canonical_fqn

if TYPE_CHECKING:
    from torchtitan.components.muon.contract import OptimPlan

__all__ = ["Muon"]

# The Muon update is scaled to a fixed RMS: 0.2 * sqrt(long side) keeps the total
# update norm of an orthogonal factor independent of the matrix shape.
MUON_SCALE = 0.2


def _is_dtensor(t: torch.Tensor) -> TypeGuard[DTensor]:
    return isinstance(t, DTensor)


def _full(t: torch.Tensor) -> torch.Tensor:
    """Logical (unsharded) view of a tensor that may be a DTensor.

    ``grad_placements`` is deliberately not passed: every caller here runs inside the
    optimizer's ``no_grad`` step on optimizer state and gradient buffers, none of which
    are autograd leaves, so no backward ever traverses this all-gather. If this helper
    is ever reused on a tensor that requires grad, the placement must be stated.
    """
    return t.full_tensor() if _is_dtensor(t) or is_ragged(t) else t


def _like_param(full: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
    """Re-shard a logically-complete tensor to the parameter's own layout.

    Every rank passes an identical ``full``; ``distribute_tensor`` then takes each
    rank's slice of it. On a plain tensor this is the identity.
    """
    if not _is_dtensor(param):
        if is_ragged(param):
            from torchtitan.distributed.gfsdp._tensor import (
                get_ragged_shard_placement,
                replace_ragged_shard,
            )
            from torch.distributed.tensor._utils import (
                compute_local_shape_and_global_offset,
            )

            shape, offsets = compute_local_shape_and_global_offset(
                param.shape,
                param.device_mesh,
                replace_ragged_shard(param._spec, Replicate()),
            )
            partition = (
                full[
                    tuple(
                        slice(offset, offset + size)
                        for offset, size in zip(offsets, shape)
                    )
                ]
                .contiguous()
                .flatten()
            )
            placement = get_ragged_shard_placement(param._spec)
            local = partition.narrow(0, placement.global_offset, placement.local_numel)
            return _wrap_ragged_local(local, param)
        return full
    # src_data_rank=None means "every rank already holds the full tensor, just take
    # your own slice" -- no collective. The default (0) scatters from rank 0, which is
    # a pointless collective for a tensor every rank computed identically.
    return distribute_tensor(
        full,
        param.device_mesh,
        param.placements,
        # Production PyTorch supports this; older local stubs omit the keyword.
        src_data_rank=None,  # pyrefly: ignore[unexpected-keyword]
    )


def _to_local(t: torch.Tensor) -> torch.Tensor:
    """This rank's local storage. No grad_placements: optimizer state and gradient
    buffers are never autograd leaves, so no backward traverses this."""
    return local_buffer(t)


def _agree_checkpoint_load(
    group: dist.ProcessGroup | None, world: int, error: str | None, *, operation: str
) -> None:
    errors = [error]
    if world > 1:
        errors = [None] * world
        dist.all_gather_object(errors, error, group=group)
    if any(message is not None for message in errors):
        details = "; ".join(message for message in errors if message is not None)
        raise ValueError(f"{operation} failed: {details}")


def _validate_half_adam_variance(
    name: str,
    mean: torch.Tensor,
    variance: torch.Tensor,
    *,
    beta2: float,
    source_dtype_known: bool = True,
) -> None:
    if not bool(
        (torch.isfinite(mean) & torch.isfinite(variance) & (variance >= 0)).all()
    ):
        raise ValueError(
            f"{name}: FP16 Adam history must have finite moments and nonnegative variance"
        )
    if beta2 and bool((variance.eq(0) & mean.ne(0)).any()):
        if not source_dtype_known:
            raise ValueError(
                f"{name}: Adam variance is zero for a nonzero first moment with unknown "
                "source dtype; pass read_metadata=reader.read_metadata to distinguish FP16 history"
            )
        raise ValueError(
            f"{name}: FP16 Adam variance is zero for a nonzero first moment; "
            "resume from higher-precision history or start fresh optimizer state"
        )


def _wrap_ragged_local(local: torch.Tensor, template: torch.Tensor) -> torch.Tensor:
    """Preserve flat ownership while updating state tensor dtype metadata."""
    from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
    from torchtitan.distributed.gfsdp import RaggedShardDTensor

    assert is_ragged(template)
    spec = template._spec
    return RaggedShardDTensor.__new__(
        RaggedShardDTensor,
        local,
        DTensorSpec(
            spec.mesh,
            spec.placements,
            TensorMeta(
                shape=template.shape,
                stride=template.stride(),
                dtype=local.dtype,
            ),
        ),
        requires_grad=False,
    )


def _validate_tensor_storage(value: torch.Tensor, name: str) -> None:
    """Muon kernels require strided storage consistent with distributed metadata."""
    local = _to_local(value)
    if local.layout != torch.strided:
        raise ValueError(f"{name}: Muon requires strided storage, got {local.layout}")
    if not (_is_dtensor(value) or is_ragged(value)):
        return
    meta = value._spec.tensor_meta
    if (
        meta is None
        or meta.dtype != value.dtype
        or meta.dtype != local.dtype
        or tuple(meta.shape) != tuple(value.shape)
    ):
        raise ValueError(
            f"{name}: distributed tensor metadata shape or dtype differs from its storage"
        )


def _item_extent(item: ItemSpec) -> tuple[int, ...]:
    """The item's own shape, per dim, in item-local coordinates.

    A 3-D expert item carries a leading singleton (one expert selected out of the
    stack); the piece ranges are expressed against this shape, so views use it rather
    than the 2-D block shape Newton-Schulz sees.
    """
    return (
        item.block_shape
        if item.sources
        else tuple(sl.stop - sl.start for sl in item.slices)
    )


class Muon(Optimizer):
    """Muon on matrices, AdamW on everything else, sharing one set of hyperparameters.

    Module-owned ``OptimPlan`` declarations select and split independent matrices;
    ``joint_specs`` assemble declared pieces for joint orthogonalization. AdamW
    handles parameters declared for that policy. Legacy direct callers may still
    use ``MuonSelection`` name-based rules instead of a module plan.

    Distributed module plans require matching gradient presence on every rank.
    Locally unused parameters must receive zero gradients rather than rank-varying
    ``None`` gradients, because routing and diagnostic collectives run in lockstep.

    ``muon_momentum`` is deliberately decoupled from AdamW's ``beta1``: 0.95 is the
    canonical Muon value, 0.9 the canonical AdamW one.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor | dict[str, Any]],
        *,
        fqns: Sequence[str],
        selection: MuonSelection | OptimPlan | None = None,
        joint_specs: Sequence[JointMatrix] = (),
        plan_signature: str | None = None,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        muon_momentum: float = 0.95,
        cautious_weight_decay: bool = False,
        use_normuon: bool = False,
        normuon_row_only: bool = False,
        renorm_update_rms: bool = False,
        renorm_max_scale: float = 1.5,
        num_iters: int = 5,
        router_weight_norm_scale: float | None = None,
        state_dtype: torch.dtype = torch.float32,
        wire_dtype: torch.dtype | None = None,
        route: bool = True,
        num_waves: int = 4,
        routing_group: dist.ProcessGroup | None = None,
        init_from_adam: bool = False,
        diag_log_every: int = 0,
        diag_first_n: int = 0,
        diag_max_logs: int = 200,
        nonfinite_policy: str = "raise",
        nonfinite_input_policy: str = "inherit",
        nonfinite_check_every: int = 1,
        ortho_dtype: torch.dtype = SAFE_ORTHO_DTYPE,
    ) -> None:
        if type(init_from_adam) is not bool:
            raise ValueError("init_from_adam must be a boolean")
        supplied = list(params)
        normalized: list[torch.Tensor] | list[dict[str, Any]]
        if supplied and isinstance(supplied[0], dict):
            if not all(isinstance(group, dict) for group in supplied):
                raise ValueError("Muon cannot mix tensors and parameter groups")
            normalized = [
                dict(group, params=list(group["params"]))
                for group in cast(list[dict[str, Any]], supplied)
            ]
            identities = [
                id(param) for group in normalized for param in group["params"]
            ]
        else:
            if not all(isinstance(param, torch.Tensor) for param in supplied):
                raise ValueError("Muon cannot mix tensors and parameter groups")
            normalized = cast(list[torch.Tensor], supplied)
            identities = [id(param) for param in normalized]
        if len(set(identities)) != len(identities):
            raise ValueError(
                "Muon requires distinct parameter objects; duplicate parameter identities are unsupported"
            )

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            muon_momentum=muon_momentum,
            cautious_weight_decay=cautious_weight_decay,
        )
        super().__init__(normalized, defaults)
        self._validate_parameter_groups()

        original_selection = selection or MuonSelection()
        # renorm_update_rms defaults False on purpose: forcing a full-magnitude step
        # when the momentum is low-rank noise random-walks sparsely-routed MoE experts
        # outward until a forward overflows. See docs/muon_design.md, Numerical behavior.
        self.renorm_update_rms = renorm_update_rms
        self.renorm_max_scale = renorm_max_scale
        self.num_iters = num_iters
        self._streams = MuonStreams()
        self.use_normuon = use_normuon
        self.normuon_row_only = normuon_row_only
        self.router_weight_norm_scale = router_weight_norm_scale
        self.state_dtype = state_dtype
        self._bound_state_layout = (use_normuon, normuon_row_only, state_dtype)
        # Dtype on the wire. Momentum pieces are the dominant Muon traffic (~805 MB per
        # rank each way per step at 100B/512 GPUs), and Newton-Schulz normalizes its
        # input before casting to the body dtype anyway, so bf16 on the wire halves the traffic
        # for a rounding error well below the iteration's own approximation. Defaults to
        # state_dtype, i.e. off, because it is a numerics change: routed and reference
        # then differ, and the bitwise gate only holds when they match.
        self.wire_dtype = state_dtype if wire_dtype is None else wire_dtype
        # Newton-Schulz body dtype defaults to bf16. Routed and reference paths
        # read this one attribute so they use the same numerical precision.
        self.ortho_dtype = ortho_dtype
        # Matrix-resident routing. When False, or when the parameters are not sharded,
        # every rank redundantly orthogonalizes every matrix (the reference path):
        # placement-agnostic, O(world) wasteful, and the oracle the routed path is
        # diffed against.
        self.route = route
        self.num_waves = num_waves
        self._routing_ready = False
        self._adam_import_pending = init_from_adam
        self._explicit_routing_group = routing_group
        # Parameter indices the schedule was built from; the step asserts against it.
        self._scheduled_params: set[int] = set()
        self._routing_group: dist.ProcessGroup | None = None
        self._local_update_buffer: torch.Tensor | None = None
        self._routing_world = 1
        self._routing_rank = 0
        self._wave_tables: list[WaveTable] = []
        self._slabs: dict[int, Sequence[RankSlab]] = {}
        self._routing_combined: dict[int, torch.Tensor] | None = None
        self._routing_options: tuple[bool, int] | None = None
        self._expected_geometry: dict[int, tuple] = {}
        # On-device tripwire counter, one slot per FQN; lazily allocated on the first
        # step. Deliberately NOT optimizer state: it is a diagnostic, and
        # non-tensor/per-optimizer entries do not survive the state-dict flattener.
        # Counting per FQN rather than globally costs nothing (the accumulate is
        # already on device) and turns "something went non-finite" into a name.
        self._nonfinite_events: torch.Tensor | None = None
        self._nonfinite_counters: torch.Tensor | None = None
        self._input_counts: torch.Tensor | None = None
        self._strict_input_counts: torch.Tensor | None = None
        self.nonfinite_input_policy = nonfinite_input_policy
        # What to do when the tripwire fires. Default "raise": zeroing a non-finite
        # update keeps the weights clean but lets a run train on through a numerical
        # failure, and with diagnostics off by default the counter was never read at
        # all. On a run that cannot be repeated, silence is the expensive outcome.
        self.nonfinite_policy = nonfinite_policy
        # Reading the counter costs one host sync plus one small collective per step
        # (not per parameter). Set to 0 to check only when diagnostics flush.
        self.nonfinite_check_every = nonfinite_check_every
        self._nonfinite_since_flush: list[int] = []
        # The resume guard needs loaded state, so it runs on the first step rather
        # than at construction.
        self._resume_checked = False
        # Diagnostics: on selected steps, collect per-FQN update RMS and orthogonality
        # ratio and log them from rank 0. Everything is accumulated on device and read
        # only at flush, so an inactive step costs nothing and an active one costs one
        # reduction rather than a host sync per parameter.
        self._diag_log_every = diag_log_every
        self._diag_first_n = diag_first_n
        self._diag_max_logs = diag_max_logs
        self._diag_logs_done = 0
        self._diag: dict[str, dict[str, Any]] | None = None
        # Rank-independent row order for the diagnostics reduction (see
        # _flush_diagnostics). Sorted so every rank builds the identical table.
        self._diag_fqns: list[str] = []
        self._diag_device: torch.device | None = None
        # item_id -> resident-owned live NorMuon EMA (see _resident_normuon_buf)
        self._resident_normuon: dict[int, torch.Tensor] = {}
        # FQN attributed to the update currently being applied, for diagnostics.
        self._diag_fqn: str | None = None
        self._metric_step: int | None = None
        self._metric_prefix_ndims: dict[torch.Tensor, int] = {}
        self._update_metrics: dict[str, UpdateMetrics] = {}
        # Per-parameter hyperparameters for the current step, set by _step_muon_batch.
        self._hypers_by_param: dict[int, dict] = {}
        self._shard_updates: ShardUpdatePlan | None = None
        self._local_views: dict[int, torch.Tensor] = {}

        flat_params = [p for group in self.param_groups for p in group["params"]]
        if len(fqns) != len(flat_params):
            raise ValueError(
                f"got {len(fqns)} FQNs for {len(flat_params)} parameters; the container "
                "must pass one FQN per parameter in param-group order"
            )
        self._fqns: list[str] = list(fqns)
        self._param_of_index: list[torch.Tensor] = flat_params
        self._metric_parameter_names = {
            id(param): name for param, name in zip(flat_params, fqns)
        }

        from torchtitan.components.muon.contract import OptimPlan, prepare_optim_plan

        if (
            isinstance(original_selection, MuonSelection)
            and plan_signature is None
            and joint_specs
        ):
            legacy_joint_signature = repr(
                (
                    tuple(
                        zip(self._fqns, (tuple(param.shape) for param in flat_params))
                    ),
                    tuple(joint_specs),
                )
            )
        else:
            legacy_joint_signature = None
        self._legacy_raw_plan = (
            isinstance(original_selection, MuonSelection)
            and plan_signature is None
            and not joint_specs
        )
        legacy_signature = (
            original_selection.legacy_signature
            if isinstance(original_selection, OptimPlan)
            and (
                plan_signature is None or plan_signature == original_selection.signature
            )
            else plan_signature or legacy_joint_signature
        )
        self._legacy_head_split_hash = zlib.crc32(
            (
                original_selection.legacy_signature
                if isinstance(original_selection, OptimPlan)
                else head_split_signature(original_selection)
            ).encode()
        )
        self.selection = prepare_optim_plan(
            original_selection,
            self._fqns,
            [tuple(param.shape) for param in flat_params],
            joint_specs=joint_specs,
        )
        joint_specs = self.selection.joint_specs
        # An explicit signature remains an additional identity constraint.
        explicit_signature = (
            plan_signature
            if plan_signature is not None and plan_signature != self.selection.signature
            else None
        )
        plan_signature = (
            self.selection.signature
            if plan_signature is None or plan_signature == self.selection.signature
            else repr((plan_signature, self.selection.signature))
        )
        self._validate_runtime_options()

        # Item lowering is a pure function of (fqn, logical shape, config), so it runs
        # once at construction. Requires that parallelization has already happened --
        # DTensor.shape is the logical shape, which is what items are defined against.
        self._joint_specs = tuple(joint_specs)
        validate_joint_matrices(
            self._joint_specs, [tuple(param.shape) for param in flat_params], self._fqns
        )
        self._joint_params = {
            piece.param_idx for matrix in self._joint_specs for piece in matrix.pieces
        }
        for matrix in self._joint_specs:
            sources = [flat_params[piece.param_idx] for piece in matrix.pieces]
            if len({param.device for param in sources}) != 1:
                raise ValueError(
                    f"Joint Muon matrix {matrix.name!r} requires sources on the same device"
                )
            if len({(_is_dtensor(param), is_ragged(param)) for param in sources}) != 1:
                raise ValueError(
                    f"Joint Muon matrix {matrix.name!r} cannot mix distributed tensor representations"
                )
            if _is_dtensor(sources[0]) or is_ragged(sources[0]):
                rank_sets = {
                    tuple(sorted(param.device_mesh.mesh.flatten().tolist()))
                    for param in sources
                }
                if len(rank_sets) != 1:
                    raise ValueError(
                        f"Joint Muon matrix {matrix.name!r} requires sources whose meshes cover the same ranks"
                    )
        self._validate_joint_hyperparameters()
        self._joint_warned = False
        self._plan_signature = plan_signature
        self._plan_distributed_checked = False
        self._plan_group: dist.ProcessGroup | None = None
        self._plan_world = 1
        self._preflight_gather: tuple[torch.Tensor, list[torch.Tensor]] | None = None
        self._plan_hash = (
            int.from_bytes(
                hashlib.sha256(
                    repr(
                        (
                            plan_signature,
                            self.use_normuon,
                            self.normuon_row_only,
                            str(self.state_dtype),
                        )
                    ).encode()
                ).digest()[:8],
                "big",
            )
            & ((1 << 63) - 1)
            if plan_signature is not None
            else None
        )
        legacy_plan_hash = (
            int.from_bytes(
                hashlib.sha256(
                    repr(
                        (
                            legacy_signature,
                            self.use_normuon,
                            self.normuon_row_only,
                            str(self.state_dtype),
                        )
                    ).encode()
                ).digest()[:8],
                "big",
            )
            & ((1 << 63) - 1)
            if legacy_signature is not None
            else None
        )
        self._plan_hash_by_param: list[int | None] = []
        self._legacy_plan_hash_by_param: list[int | None] = []
        for fqn in self._fqns:
            owner = self.selection.aliases[fqn]
            for hashes, plan_hash in (
                (self._plan_hash_by_param, self._plan_hash),
                (self._legacy_plan_hash_by_param, legacy_plan_hash),
            ):
                hashes.append(
                    int.from_bytes(
                        hashlib.sha256(
                            repr((plan_hash, canonical_fqn(owner))).encode()
                        ).digest()[:8],
                        "big",
                    )
                    & ((1 << 63) - 1)
                    if plan_hash is not None
                    else None
                )
        self._v2_plan_hash_by_param = self._plan_hash_by_param
        self._plan_hash_by_param = [
            int.from_bytes(
                hashlib.sha256(
                    repr(
                        (
                            self.selection.parameter_signature(
                                idx, joint_state_slots=use_normuon
                            ),
                            explicit_signature,
                            use_normuon,
                            normuon_row_only,
                            str(state_dtype),
                        )
                    ).encode()
                ).digest()[:8],
                "big",
            )
            & ((1 << 63) - 1)
            for idx in range(len(self._fqns))
        ]
        self._items_by_param = {
            idx: list(items) for idx, items in enumerate(self.selection.items_by_param)
        }
        self._is_muon = [
            bool(items) or idx in self._joint_params
            for idx, items in self._items_by_param.items()
        ]

        self._head_split_signature = self.selection.signature
        # Stored per-param as an int so it survives the state-dict flattener, which
        # accepts only tensor/int/float. crc32 rather than hash(): hash() is salted
        # per process and would differ across a restart.
        self._head_split_hash = zlib.crc32(self._head_split_signature.encode())

        # item_id -> (offset, reduced shape) into that parameter's flat NorMuon buffer.
        self._normuon_slot: dict[int, tuple[int, tuple[int, ...]]] = {}
        for items in self._items_by_param.values():
            for it, slot in zip(items, self._normuon_layout(items)):
                self._normuon_slot[it.item_id] = slot

        self._item_by_id: dict[int, ItemSpec] = {
            it.item_id: it for items in self._items_by_param.values() for it in items
        }
        joint_items = self.selection.joint_items
        self._joint_item_index = {
            item.item_id: index for index, item in enumerate(joint_items)
        }
        self._item_by_id.update((item.item_id, item) for item in joint_items)
        self._routed_items = list(self._item_by_id.values())

        self._diag_fqns = sorted(
            {fqn for fqn, is_muon in zip(self._fqns, self._is_muon) if is_muon}
        )
        # Tripwire rows cover *every* parameter, Muon and AdamW alike -- a non-finite
        # AdamW update is just as fatal. Sorted so every rank in the routing group
        # builds an identically-ordered table for the reduction.
        self._tripwire_fqns: list[str] = sorted(set(self._fqns))
        self._tripwire_row: dict[str, int] = {
            fqn: i for i, fqn in enumerate(self._tripwire_fqns)
        }
        self._nonfinite_since_flush = [0] * len(self._tripwire_fqns)

        n_muon = sum(self._is_muon)
        logger.info(
            "[Muon] %d/%d parameters on the Muon path, %d items, %.3e total NS MACs",
            n_muon,
            len(flat_params),
            len(self._item_by_id),
            float(sum(it.cost for its in self._items_by_param.values() for it in its)),
        )

    # Older torch stubs model hook-wrapped methods as writable callable attributes.
    def add_param_group(  # pyrefly: ignore[bad-override]
        self, param_group: dict[str, Any]
    ) -> None:
        """Rejected: the FQN and item maps are fixed at construction.

        ``step`` walks the param groups with a running index into ``_fqns`` /
        ``_is_muon`` / ``_items_by_param``, all built once from the constructor's group
        layout. Adding a group later shifts that indexing and silently misattributes
        parameters, and under routing the schedule is fixed at the first step anyway.
        """
        if getattr(self, "_fqns", None) is not None:
            raise NotImplementedError(
                "Muon does not support add_param_group: parameter FQNs and the item "
                "decomposition are resolved once at construction. Build the optimizer "
                "with all parameter groups."
            )
        super().add_param_group(param_group)

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    def _moment_dtype(self, idx: int) -> torch.dtype:
        # Adam's squared gradients can underflow in FP16.
        if not self._is_muon[idx] and self.state_dtype == torch.float16:
            return torch.float32
        return self.state_dtype

    def _zeros_like_param(
        self, param: torch.Tensor, *, dtype: torch.dtype
    ) -> torch.Tensor:
        if is_ragged(param):
            return _wrap_ragged_local(
                torch.zeros_like(_to_local(param), dtype=dtype), param
            )
        return torch.zeros_like(param, dtype=dtype)

    def _normuon_layout(
        self, items: Sequence[ItemSpec]
    ) -> list[tuple[int, tuple[int, ...]]]:
        """``(offset, reduced_shape)`` per item inside the parameter's flat buffer."""
        layout, off = [], 0
        for it in items:
            shape = self._normuon_shape(it.block_shape)
            layout.append((off, shape))
            off += math.prod(shape)
        return layout

    def _normuon_shape(self, block: tuple[int, int]) -> tuple[int, ...]:
        h, w = block
        if self.normuon_row_only:
            return (h, 1)
        return (h, 1) if h >= w else (1, w)

    def _ensure_state(self, param: torch.Tensor, idx: int) -> dict[str, Any]:
        state = self.state[param]
        if state:
            return state
        state.update(self._new_state(param, idx))
        return state

    def initialize_checkpoint_state(self) -> None:
        """Allocate native DCP slots at step zero without running an optimizer step."""
        for idx, param in enumerate(self._param_of_index):
            if param.requires_grad:
                self._ensure_state(param, idx)

    def _new_state(
        self, param: torch.Tensor, idx: int, *, moments: bool = True
    ) -> dict[str, Any]:
        """Construct state without mutating the optimizer during checkpoint validation."""
        state: dict[str, Any] = {}

        # Python int, not a device tensor: the flattener accepts int/float/tensor,
        # and reading a device tensor here would cost a host sync per parameter per
        # step -- exactly what the original was written to avoid.
        state["step"] = 0
        if self._plan_hash_by_param[idx] is not None:
            state["muon_plan_hash"] = self._plan_hash_by_param[idx]
        if self._is_muon[idx]:
            state["muon_state_layout_hash"] = zlib.crc32(
                repr(
                    (self.use_normuon, self.normuon_row_only, str(self.state_dtype))
                ).encode()
            )
            if moments:
                state["momentum"] = self._zeros_like_param(
                    param, dtype=self.state_dtype
                )
            if self.use_normuon and idx in self._joint_params:
                # DCP needs the same layout before the first gradient and after
                # an Adam import.
                for item in self.selection.joint_items:
                    if item.param_idx == idx:
                        index = self._joint_item_index[item.item_id]
                        state[f"joint_normuon_{index}"] = self._new_joint_shadow(
                            item, param
                        )
            if self.use_normuon and idx not in self._joint_params:
                items = self._items_by_param[idx]
                layout = self._normuon_layout(items)
                total = sum(math.prod(shape) for _, shape in layout)
                buf = torch.zeros(total, dtype=self.state_dtype, device=param.device)
                if _is_dtensor(param) or is_ragged(param):
                    # Each rank already holds identical zeros.
                    buf = DTensor.from_local(
                        buf,
                        param.device_mesh,
                        [Replicate()] * param.device_mesh.ndim,
                        run_check=False,
                    )
                state["normuon_v"] = buf
                # Only tensor/int/float survive
                # get_optimizer_state_dict(flatten_optimizer_state_dict=True): torch's
                # _flatten_optim_state_dict raises NotImplementedError on anything
                # else. The layout is recomputed from config in __init__
                # (_normuon_slot), and the signature is stored as an int.
                state["head_split_hash"] = self._head_split_hash
        elif moments:
            dtype = self._moment_dtype(idx)
            state["exp_avg"] = self._zeros_like_param(param, dtype=dtype)
            state["exp_avg_sq"] = self._zeros_like_param(param, dtype=dtype)
        return state

    # ------------------------------------------------------------------ #
    # step
    # ------------------------------------------------------------------ #
    def _diag_active(self, step: int) -> bool:
        if self._diag_logs_done >= self._diag_max_logs:
            return False
        if self._diag_first_n and step <= self._diag_first_n:
            return True
        return bool(self._diag_log_every) and step % self._diag_log_every == 0

    def _record_diag(
        self,
        fqn: str,
        *,
        sumsq: torch.Tensor | None = None,
        count: int = 0,
        ortho: torch.Tensor | None = None,
    ) -> None:
        if self._diag is None:
            return
        entry = self._diag.setdefault(fqn, {"sumsq": None, "count": 0, "ortho": []})
        if sumsq is not None:
            entry["sumsq"] = sumsq if entry["sumsq"] is None else entry["sumsq"] + sumsq
            entry["count"] += count
        if ortho is not None:
            entry["ortho"].append(ortho)

    def _flush_diagnostics(self, step: int) -> None:
        """Log one line per parameter: update RMS and how orthogonal its momentum was.

        ``ortho_ratio`` is ``||O||_F / sqrt(min(m, n))`` -- about 1 for full-rank
        momentum and well below 1 when the momentum is noise. It is the number that
        explains a step that looks too small, and the reason ``renorm_update_rms``
        defaults off.

        Every rank must reach the same collective the same number of times, so the
        reduction is over a **fixed, rank-independent** table with one row per Muon-owned
        FQN, not over the keys this rank happened to record. Under routing the ratio is
        known only on the resident and the RMS only on the shard owners; each rank
        contributes zeros where it knows nothing and the sum reassembles the whole.
        """
        group = self._collective_group()
        fqns = self._diag_fqns

        device = self._diag_device or torch.device("cpu")
        # Columns: summed squared update, element count, summed ortho ratios, ratio
        # count. Counts are reduced too -- reducing the numerator but not the
        # denominator inflates the RMS by about sqrt(world).
        table = torch.zeros((len(fqns), 4), dtype=torch.float64, device=device)
        for row, fqn in enumerate(fqns):
            entry = (self._diag or {}).get(fqn)
            if entry is None:
                continue
            if entry["sumsq"] is not None:
                table[row, 0] = entry["sumsq"].reshape(()).double()
                table[row, 1] = float(entry["count"])
            if entry["ortho"]:
                # Sum, not mean: the reduction below sums across ranks and divides by
                # the summed count. Taking a local mean here would divide twice and
                # report ratio/n_items -- wrong for every head-split and expert matrix.
                table[row, 2] = torch.stack(
                    [o.reshape(()).double() for o in entry["ortho"]]
                ).sum()
                table[row, 3] = float(len(entry["ortho"]))

        if group is not None and fqns:
            dist.all_reduce(table, group=group)

        # The budget is advanced on every rank, not just the logging one: gating the
        # next flush on a counter only rank 0 increments desynchronizes the collective
        # above and deadlocks the run once the budget runs out.
        self._diag_logs_done += 1
        nonfinite = list(self._nonfinite_since_flush)
        for i in range(len(self._nonfinite_since_flush)):
            self._nonfinite_since_flush[i] = 0

        if group is not None and dist.get_rank(group) != 0:
            return

        # One device-to-host transfer for the whole diagnostic table.
        rows = table.tolist()
        for fqn, (sumsq, count, ortho_sum, ortho_n) in zip(fqns, rows):
            if count <= 0 and ortho_n <= 0:
                continue
            rms = math.sqrt(sumsq / count) if count > 0 else float("nan")
            ratio = ortho_sum / ortho_n if ortho_n > 0 else float("nan")
            logger.info(
                "[Muon diag step=%d] %s update_rms=%.3e ortho_ratio=%.3f",
                step,
                fqn,
                rms,
                ratio,
            )
        if any(nonfinite):
            detail = ", ".join(
                f"{self._tripwire_fqns[i]} ({n})" for i, n in enumerate(nonfinite) if n
            )
            logger.warning(
                "[Muon diag step=%d] non-finite update entries zeroed since the last "
                "flush: %s",
                step,
                detail,
            )

    def request_metrics(
        self, parameters: Mapping[torch.Tensor, int], *, step: int
    ) -> None:
        """Capture the finest parameter segmentation requested for this update."""
        if self._metric_step != step:
            self._metric_prefix_ndims.clear()
            self._metric_step = step
        for param, num_segments in parameters.items():
            if id(param) in self._metric_parameter_names:
                prefix_ndim = segment_prefix_ndim(param.shape, num_segments)
                self._metric_prefix_ndims[param] = max(
                    prefix_ndim, self._metric_prefix_ndims.get(param, 0)
                )
        self._update_metrics.clear()

    def parameter_metrics(
        self, param: torch.Tensor, *, num_segments: int | None = None
    ) -> Mapping[str, torch.Tensor | int | float]:
        name = self._metric_parameter_names.get(id(param))
        capture = self._update_metrics.get(name) if name is not None else None
        return {} if capture is None else capture.result(num_segments)

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        if self._adam_import_pending:
            raise ValueError(
                "init_from_adam requires loading Adam state before Muon.step"
            )
        if torch.compiler.is_compiling():
            raise RuntimeError(
                "Muon.step cannot be compiled: it performs collectives whose shapes "
                "come from a schedule built at runtime. Remove 'optimizer' from "
                "compile.components."
            )
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if not self._check_distributed_module_plan():
            self._validate_step_configuration()
            self._check_finite_inputs()
        for matrix in self._joint_specs:
            present = [
                self._param_of_index[piece.param_idx].grad is not None
                for piece in matrix.pieces
            ]
            if any(present) and not all(present):
                raise ValueError(
                    f"Joint Muon matrix {matrix.name!r} has partially missing gradients"
                )
        if not self._resume_checked:
            self.check_resume_compatibility()
            self._resume_checked = True

        # Schedule construction can reject geometry or fail allocating its buffers.
        # Complete it before Adam updates, EMA writes, or step counters change.
        if not self._routing_ready:
            self._init_routing(
                [
                    (idx, param)
                    for idx, param in enumerate(self._param_of_index)
                    if self._is_muon[idx] and param.grad is not None
                ]
            )

        # Muon parameters are collected and stepped together: the routed path is a
        # collective over all of them at once, and even the reference path benefits
        # from a single pass. AdamW parameters are stepped inline as we go.
        self._step_count = getattr(self, "_step_count", 0) + 1
        self._diag = {} if self._diag_active(self._step_count) else None
        if self._diag is not None and self._diag_device is None:
            first = next((p for g in self.param_groups for p in g["params"]), None)
            self._diag_device = None if first is None else _to_local(first).device

        # Hyperparameters are per param group, so they are collected per parameter.
        # A single shared dict would silently step every Muon parameter with the last
        # group's lr and weight decay, and because both the routed and reference paths
        # would read the same wrong dict, the bitwise gate could not catch it.
        muon_batch: list[tuple[int, torch.Tensor, dict]] = []
        muon_hypers: dict[int, dict] = {}
        updated_routers: list[int] = []
        prefix_ndims, self._metric_prefix_ndims = self._metric_prefix_ndims, {}
        self._update_metrics.clear()

        idx = 0
        for group in self.param_groups:
            lr = group["lr"]
            # Standard AdamW decay scales with the scheduled learning rate.
            decay_factor = lr
            weight_decay = group["weight_decay"]
            cautious = group["cautious_weight_decay"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            muon_beta = group["muon_momentum"]

            for param in group["params"]:
                this_idx = idx
                idx += 1
                if param.grad is None:
                    continue
                project_router = (
                    self.router_weight_norm_scale is not None
                    and bool(lr)
                    and self.selection.routers[this_idx]
                )
                if project_router:
                    updated_routers.append(this_idx)
                if param in prefix_ndims:
                    assert self._metric_step is not None
                    self._update_metrics[self._fqns[this_idx]] = UpdateMetrics(
                        param,
                        prefix_ndim=prefix_ndims[param],
                        lr=float(lr),
                        decay_factor=float(weight_decay * decay_factor),
                        step=self._metric_step,
                        parameter_step=self.state.get(param, {}).get("step", 0) + 1,
                        project=project_router,
                    )
                state = self._ensure_state(param, this_idx)
                state["step"] += 1
                step_n = state["step"]

                if self._is_muon[this_idx]:
                    muon_batch.append((this_idx, param, state))
                    muon_hypers[this_idx] = dict(
                        lr=lr,
                        weight_decay=weight_decay * decay_factor,
                        cautious=cautious,
                        muon_beta=muon_beta,
                        beta2=beta2,
                    )
                else:
                    self._diag_fqn = self._fqns[this_idx]
                    self._adamw_step(
                        param,
                        state,
                        lr=lr,
                        weight_decay=weight_decay * decay_factor,
                        cautious=cautious,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        step_n=step_n,
                    )

        if muon_batch:
            self._step_muon_batch(muon_batch, muon_hypers)

        # Skipped when lr == 0, which is how torch's _init_optim_state runs its dummy
        # state-materializing step. A projection ignores lr, so without this a
        # checkpoint load would rescale the weights it had just restored.
        if self.router_weight_norm_scale is not None:
            self._project_router_weights(updated_routers)
            for capture in self._update_metrics.values():
                capture.finish_projection()

        # The tripwire check is a collective plus a host sync, so it is once per step
        # for the whole optimizer, not once per parameter.
        if self._diag is not None or (
            self.nonfinite_check_every
            and self._step_count % self.nonfinite_check_every == 0
        ):
            self._react_to_nonfinite(self._consume_nonfinite(), self._step_count)

        if self._diag is not None:
            self._flush_diagnostics(self._step_count)
            self._diag = None
        return loss

    def _check_distributed_module_plan(self) -> bool:
        """Validate rank agreement before any parameter-dependent collective."""
        if not self._plan_distributed_checked:
            params = [
                param
                for param in self._param_of_index
                if _is_dtensor(param) or is_ragged(param)
            ]
            group, world, _, _ = self._routing_group_for(params)
            self._plan_group, self._plan_world = group, world
            if world > 1:
                mine = (
                    self._plan_signature,
                    tuple(self._is_muon),
                    tuple(
                        (fqn, tuple(param.shape))
                        for fqn, param in zip(self._fqns, self._param_of_index)
                    ),
                )
                gathered = [None] * world
                dist.all_gather_object(gathered, mine, group=group)
                if any(value != mine for value in gathered):
                    raise ValueError(
                        "Muon module plans or optimizer configurations differ across ranks"
                    )
            self._plan_distributed_checked = True
        if self._plan_world > 1:
            presence = tuple(param.grad is not None for param in self._param_of_index)
            local_error = None
            group_ends: tuple[int, ...] = ()
            try:
                group_ends = self._validate_live_binding()
                self._validate_state_layout()
                self._validate_parameter_groups()
                self._validate_runtime_options()
                self._validate_joint_hyperparameters()
                self._validate_gradient_layouts()
            except ValueError as exc:
                local_error = ("configuration", str(exc))
            try:
                self._validate_active_schedule()
            except (RuntimeError, ValueError) as exc:
                local_error = ("schedule", str(exc))
            if not self._resume_checked and local_error is None:
                try:
                    self.check_resume_compatibility()
                except RuntimeError as exc:
                    local_error = ("resume", str(exc))
            context = (
                group_ends,
                self._config_fingerprint_context() if local_error is None else (),
                (
                    getattr(self, "_step_count", 0),
                    self._diag_logs_done,
                    tuple(
                        self.state.get(param, {}).get("step", 0)
                        for param in self._param_of_index
                    )
                    if local_error is None
                    else (),
                ),
            )
            input_counts = (
                self._local_nonfinite_input_counts()
                if local_error is None and self._effective_input_policy() == "error"
                else None
            )
            self._check_compact_preflight(presence, context, local_error, input_counts)
            self._resume_checked = True
            return True
        return False

    @staticmethod
    def _preflight_digest(value: tuple) -> tuple[int, int]:
        digest = hashlib.blake2b(repr(value).encode(), digest_size=16).digest()
        return (
            int.from_bytes(digest[:8], "little", signed=True),
            int.from_bytes(digest[8:], "little", signed=True),
        )

    def _check_compact_preflight(
        self,
        presence: tuple[bool, ...],
        context: tuple,
        local_error: tuple[str, str] | None,
        input_counts: torch.Tensor | None = None,
    ) -> None:
        """Exchange fixed-size metadata; gather Python error details only on failure."""
        device = _to_local(self._param_of_index[0]).device
        mine = torch.tensor(
            [
                int(local_error is not None),
                *self._preflight_digest(presence),
                *self._preflight_digest(context),
                0,
                0,
            ],
            device=device,
            dtype=torch.int64,
        )
        if input_counts is not None:
            # Copy tiny device counters into the existing metadata transfer.
            mine[5:7].copy_(input_counts)
        if self._preflight_gather is None:
            table = mine.new_empty((self._plan_world, mine.numel()))
            self._preflight_gather = table, list(table.unbind())
        table, rows = self._preflight_gather
        dist.all_gather(rows, mine, group=self._plan_group)
        records = table.tolist()
        if any(record[0] for record in records):
            errors = [None] * self._plan_world
            dist.all_gather_object(errors, local_error, group=self._plan_group)
            error = next((value for value in errors if value is not None), None)
            if error is not None:
                kind, message = error
                error_type = (
                    RuntimeError if kind in ("resume", "schedule") else ValueError
                )
                raise error_type(f"Muon distributed preflight failed: {message}")
            raise RuntimeError(
                "Muon distributed preflight reported an error without details"
            )
        if any(record[1:3] != records[0][1:3] for record in records):
            raise ValueError(
                "Muon gradient presence differs across ranks; rank-varying missing "
                "gradients are unsupported for a distributed module plan"
            )
        if any(record[3:5] != records[0][3:5] for record in records):
            raise ValueError(
                "Muon optimizer hyperparameters differ across ranks, or parameter-group "
                "boundaries or step counters disagree"
            )
        state_count = sum(record[5] for record in records)
        gradient_count = sum(record[6] for record in records)
        if state_count or gradient_count:
            raise FloatingPointError(
                f"Muon nonfinite inputs: state={state_count}, gradient={gradient_count}"
            )

    def _validate_live_binding(self) -> tuple[int, ...]:
        """Check parameter order and return the offsets where each live group ends."""
        current = []
        group_ends = []
        try:
            for group in self.param_groups:
                current.extend(group["params"])
                group_ends.append(len(current))
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "Muon parameter groups must contain iterable params"
            ) from exc
        if len(current) != len(self._param_of_index) or any(
            actual is not expected
            for actual, expected in zip(current, self._param_of_index)
        ):
            raise ValueError(
                "Muon parameter identities or order changed after construction; "
                "create a new optimizer for the new parameter groups"
            )
        if (
            tuple(self._fqns) != self.selection.fqns
            or tuple(tuple(param.shape) for param in self._param_of_index)
            != self.selection.shapes
        ):
            raise ValueError(
                "Muon parameter name or shape changed after plan preparation"
            )
        return tuple(group_ends)

    def _validate_step_configuration(self) -> None:
        self._validate_live_binding()
        self._validate_state_layout()
        self._validate_parameter_groups()
        self._validate_runtime_options()
        self._validate_joint_hyperparameters()
        self._validate_gradient_layouts()
        self._validate_active_schedule()

    def _validate_gradient_layouts(self) -> None:
        """Require reduced gradients aligned with parameter and moment storage.

        Local elementwise momentum updates do not redistribute DTensors. Reject
        incompatible layouts collectively before a rank mutates optimizer state.
        """
        for index, param in enumerate(self._param_of_index):
            name = self._fqns[index]
            _validate_tensor_storage(param, name)
            distributed = _is_dtensor(param) or is_ragged(param)
            if is_ragged(param):
                # Validate rank-local metadata inside coordinated preflight, before
                # routing initialization performs its first geometry collective.
                local_slab(param, 0)
                local = _to_local(param)
                if local.ndim != 1 or not local.is_contiguous():
                    raise ValueError(
                        f"{self._fqns[index]}: ragged parameter storage must be contiguous and flat"
                    )
            grad = param.grad
            if grad is not None:
                _validate_tensor_storage(grad, f"{name}.grad")
                if (_is_dtensor(grad), is_ragged(grad)) != (
                    _is_dtensor(param),
                    is_ragged(param),
                ):
                    raise ValueError(
                        f"{name}: gradient and parameter must use the same distributed tensor representation"
                    )
                if distributed:
                    assert _is_dtensor(param) or is_ragged(param)
                    assert _is_dtensor(grad) or is_ragged(grad)
                    if any(
                        isinstance(placement, Partial) for placement in grad.placements
                    ):
                        raise ValueError(
                            f"{name}: Partial gradient placements are unsupported; "
                            "reduce and redistribute gradients to the parameter layout "
                            "before Muon.step"
                        )
                    if (
                        grad.device_mesh != param.device_mesh
                        or grad.placements != param.placements
                    ):
                        raise ValueError(
                            f"{name}: gradient mesh and placements must match the "
                            "parameter layout before Muon.step"
                        )
                    if is_ragged(grad) and not _to_local(grad).is_contiguous():
                        raise ValueError(
                            f"{name}: ragged gradient storage must be contiguous"
                        )
                if (
                    grad.shape != param.shape
                    or _to_local(grad).shape != _to_local(param).shape
                ):
                    raise ValueError(
                        f"{name}: gradient shape must match the parameter's logical and local shape"
                    )
            for key in ("momentum", "exp_avg", "exp_avg_sq"):
                moment = self.state.get(param, {}).get(key)
                if moment is None:
                    continue
                if not isinstance(moment, torch.Tensor) or (
                    _is_dtensor(moment),
                    is_ragged(moment),
                ) != (_is_dtensor(param), is_ragged(param)):
                    raise ValueError(
                        f"{name}: {key} layout must match the parameter layout"
                    )
                _validate_tensor_storage(moment, f"{name}.{key}")
                if distributed:
                    assert _is_dtensor(param) or is_ragged(param)
                    assert _is_dtensor(moment) or is_ragged(moment)
                    if (
                        moment.device_mesh != param.device_mesh
                        or moment.placements != param.placements
                    ):
                        raise ValueError(
                            f"{name}: {key} mesh and placements must match the parameter layout"
                        )
                if (
                    moment.shape != param.shape
                    or _to_local(moment).shape != _to_local(param).shape
                ):
                    raise ValueError(
                        f"{name}: {key} shape must match the parameter's logical and local shape"
                    )
                if is_ragged(moment) and not _to_local(moment).is_contiguous():
                    raise ValueError(f"{name}: ragged {key} storage must be contiguous")

    def _validate_parameter_groups(self) -> None:
        """Reject invalid mutable group options before any state or weight changes."""
        for index, group in enumerate(self.param_groups):
            required = (
                "lr",
                "eps",
                "weight_decay",
                "betas",
                "muon_momentum",
                "cautious_weight_decay",
            )
            missing = [name for name in required if name not in group]
            if missing:
                raise ValueError(
                    f"Muon parameter group {index} lacks {', '.join(missing)}"
                )
            for key in ("lr", "eps", "weight_decay"):
                value = group[key]
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(
                        f"Muon parameter group {index}: {key} must be finite and nonnegative"
                    )
            betas = group["betas"]
            if (
                not isinstance(betas, (tuple, list))
                or len(betas) != 2
                or any(
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or not 0 <= value < 1
                    for value in betas
                )
            ):
                raise ValueError(
                    f"Muon parameter group {index}: betas must contain two finite values in [0, 1)"
                )
            momentum = group["muon_momentum"]
            if (
                not isinstance(momentum, (int, float))
                or isinstance(momentum, bool)
                or not math.isfinite(momentum)
                or not 0 <= momentum < 1
            ):
                raise ValueError(
                    f"Muon parameter group {index}: muon_momentum must be finite and in [0, 1)"
                )
            if type(group["cautious_weight_decay"]) is not bool:
                raise ValueError(
                    f"Muon parameter group {index}: cautious_weight_decay must be a boolean"
                )

    def _validate_runtime_options(self) -> None:
        """Validate options before a mutable setting can affect any update."""
        ns_coefficients(self.num_iters)
        for name, value, minimum in (
            ("num_waves", self.num_waves, 1),
            ("nonfinite_check_every", self.nonfinite_check_every, 0),
            ("diag_log_every", self._diag_log_every, 0),
            ("diag_first_n", self._diag_first_n, 0),
            ("diag_max_logs", self._diag_max_logs, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("route", "use_normuon", "normuon_row_only", "renorm_update_rms"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if (
            type(self.renorm_max_scale) not in (int, float)
            or not math.isfinite(self.renorm_max_scale)
            or self.renorm_max_scale < 1
        ):
            raise ValueError("renorm_max_scale must be finite and at least 1")
        if self.router_weight_norm_scale is not None and (
            type(self.router_weight_norm_scale) not in (int, float)
            or not math.isfinite(self.router_weight_norm_scale)
            or self.router_weight_norm_scale <= 0
        ):
            raise ValueError("router_weight_norm_scale must be finite and positive")
        supported = (torch.float16, torch.bfloat16, torch.float32)
        if self.router_weight_norm_scale is not None:
            for idx, router in enumerate(self.selection.routers):
                if not router:
                    continue
                param = self._param_of_index[idx]
                if param.ndim != 2 or min(param.shape) == 0:
                    raise ValueError(
                        f"{self._fqns[idx]}: router norm projection requires a nonempty 2D parameter"
                    )
                if param.dtype not in supported:
                    raise ValueError(
                        f"{self._fqns[idx]}: router norm projection requires float16, bfloat16 or float32 weights"
                    )
        for name in ("state_dtype", "wire_dtype", "ortho_dtype"):
            if getattr(self, name) not in supported:
                raise ValueError(f"{name} must be a supported floating dtype")
        if self.nonfinite_policy not in ("raise", "warn", "zero"):
            raise ValueError("nonfinite_policy must be 'raise', 'warn' or 'zero'")
        if self.nonfinite_input_policy not in ("inherit", "repair", "error"):
            raise ValueError(
                "nonfinite_input_policy must be 'inherit', 'repair' or 'error'"
            )

    @staticmethod
    def _routing_geometry(
        param: torch.Tensor, rank: int, *, mesh_cache: dict[int, tuple] | None = None
    ) -> tuple:
        """Geometry used by cached routing tables, including same-size resharding."""
        slab = local_slab(param, rank)
        mesh = None
        if _is_dtensor(param) or is_ragged(param):
            key = id(param.device_mesh)
            if mesh_cache is None or key not in mesh_cache:
                signature = (
                    tuple(param.device_mesh.mesh.shape),
                    tuple(param.device_mesh.mesh.flatten().tolist()),
                )
                if mesh_cache is not None:
                    mesh_cache[key] = signature
            else:
                signature = mesh_cache[key]
            mesh = (*signature, tuple(str(placement) for placement in param.placements))
        return (
            tuple(param.shape),
            tuple(_to_local(param).shape),
            str(param.device),
            str(param.dtype),
            mesh,
            slab.offsets,
            slab.extents,
            slab.flat_interval,
        )

    def _validate_state_layout(self) -> None:
        for param, state in self.state.items():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    _validate_tensor_storage(value, f"optimizer state.{key}")
        if (
            self.use_normuon,
            self.normuon_row_only,
            self.state_dtype,
        ) != self._bound_state_layout:
            raise ValueError(
                "Muon state layout options changed after construction; rebuild the optimizer"
            )

    def _validate_active_schedule(self) -> None:
        if self._routing_options is not None and self._routing_options != (
            self.route,
            self.num_waves,
        ):
            raise RuntimeError(
                "Muon routing options changed after initialization; rebuild the optimizer"
            )
        if self.routing_active:
            batch = [
                (idx, param, None)
                for idx, param in enumerate(self._param_of_index)
                if self._is_muon[idx] and param.grad is not None
            ]
            self._check_batch_matches_schedule(batch)

    def _collective_group(self) -> dist.ProcessGroup | None:
        """Use the full module-plan domain for common diagnostics and tripwires."""
        if self._plan_group is not None and self._plan_world > 1:
            return self._plan_group
        return self._routing_group if self.routing_active else None

    def _validate_joint_hyperparameters(self) -> None:
        """Reject incompatible joint groups before changing any optimizer state."""
        groups = [group for group in self.param_groups for _ in group["params"]]
        keys = (
            "lr",
            "weight_decay",
            "cautious_weight_decay",
            "muon_momentum",
        )
        for matrix in self._joint_specs:
            first = groups[matrix.pieces[0].param_idx]
            for piece in matrix.pieces:
                group = groups[piece.param_idx]
                if (
                    any(group.get(key) != first.get(key) for key in keys)
                    or group["betas"][1] != first["betas"][1]
                ):
                    raise ValueError(
                        f"Joint Muon matrix {matrix.name!r} requires identical parameter-group hyperparameters"
                    )

    def _step_joint_matrices(
        self, batch: Sequence[tuple[int, torch.Tensor, dict]], hypers: dict[int, dict]
    ) -> None:
        """Assemble, jointly orthogonalize, and scatter declared matrices.

        Joint matrices use the placement-agnostic reference path; their pieces can
        span parameters with different sharding layouts.
        """
        active = {idx: (param, state) for idx, param, state in batch}
        for matrix in self._joint_specs:
            indices = {piece.param_idx for piece in matrix.pieces}
            present = indices.intersection(active)
            if present and present != indices:
                raise ValueError(
                    f"Joint Muon matrix {matrix.name!r} has partially missing gradients"
                )
            if present and any(
                hypers[idx] != hypers[matrix.pieces[0].param_idx] for idx in indices
            ):
                raise ValueError(
                    f"Joint Muon matrix {matrix.name!r} requires identical parameter-group hyperparameters"
                )
        combined = {}
        updates = {}
        for matrix_index, matrix in enumerate(self._joint_specs):
            indices = {piece.param_idx for piece in matrix.pieces}
            present = indices.intersection(active)
            if present and present != indices:
                raise ValueError(
                    f"Joint Muon matrix {matrix.name!r} has partially missing gradients"
                )
            if not present:
                continue
            first = matrix.pieces[0].param_idx
            hyper = hypers[first]
            if any(hypers[idx] != hyper for idx in indices):
                raise ValueError(
                    f"Joint Muon matrix {matrix.name!r} requires identical parameter-group hyperparameters"
                )
            for idx in sorted(indices):
                if idx in combined:
                    continue
                param, state = active[idx]
                if (_is_dtensor(param) or is_ragged(param)) and not self._joint_warned:
                    logger.warning(
                        "[Muon] Joint matrices use full_tensor reference execution; "
                        "distributed resident routing is unavailable for joint assembly"
                    )
                    self._joint_warned = True
                momentum = state["momentum"]
                grad = self._finite_grad(param, momentum)
                beta = hyper["muon_beta"]
                momentum.mul_(beta).add_(grad, alpha=1 - beta)
                combined[idx] = _full(grad.mul_(1 - beta).add_(momentum, alpha=beta))
                updates[idx] = torch.zeros_like(combined[idx])
            source_views = [
                combined[piece.param_idx][piece.slices] for piece in matrix.pieces
            ]
            pieces = [source.reshape(source.shape[-2:]) for source in source_views]
            assembled = torch.cat(pieces, dim=matrix.dim)
            block = self._orthogonalize(assembled.unsqueeze(0))[0]
            variance = None
            if self.use_normuon:
                shadow = self._joint_normuon_shadow(
                    self.selection.joint_items[matrix_index]
                )
                variance = _to_local(shadow)  # Joint variance is replicated.
            block = self._finish_matrix_update(
                block,
                variance=variance,
                beta2=hyper["beta2"],
                fqns=[self._fqns[idx] for idx in sorted(indices)],
            )
            offset = 0
            for piece, source, source_view in zip(matrix.pieces, pieces, source_views):
                length = source.shape[matrix.dim]
                updates[piece.param_idx][piece.slices] = block.narrow(
                    matrix.dim, offset, length
                ).reshape(source_view.shape)
                offset += length
        for idx, update in updates.items():
            param = active[idx][0]
            hyper = hypers[idx]
            self._diag_fqn = self._fqns[idx]
            self._apply_update(
                param,
                _like_param(update, param),
                lr=hyper["lr"],
                weight_decay=hyper["weight_decay"],
                cautious=hyper["cautious"],
            )
        self._diag_fqn = None

    def _project_router_weights(self, param_indices: list[int]) -> None:
        """Pin each router gate's Frobenius norm, in units of sqrt(num_experts).

        Same constraint as rescaling the gate input in the forward pass, but as a
        projection in the optimizer: nothing is added to the forward or the autograd
        graph, and it costs one scalar reduction per router per step instead of one per
        router per microbatch. Note this makes weight decay on the router a no-op.

        Runs after every update has been applied, because it is a constraint on the
        resulting weights rather than on the step.
        """
        target_units = self.router_weight_norm_scale
        assert target_units is not None
        for idx in param_indices:
            param = self._param_of_index[idx]
            expert_scale = math.sqrt(param.shape[0])
            # Even a finite FP32 gate can overflow when squared for the reduction.
            # Materialize only the scalar across shards, including empty ragged shards.
            norm = torch.linalg.vector_norm(param.detach(), dtype=torch.float64)
            if _is_dtensor(norm):
                norm = norm.full_tensor()
            # A zero gate has no direction to project. Every nonzero gate, including
            # subnormal weights, is normalized before the result is rounded for storage.
            local = _to_local(param)
            projected = local.to(dtype=torch.float64, copy=True)
            projected.div_(torch.where(norm == 0, 1.0, norm))
            projected.mul_(target_units).mul_(expert_scale)
            if target_units * expert_scale > torch.finfo(local.dtype).max:
                # Only extreme requested norms can overflow the destination. Preserve
                # the previous entry and report the skipped change via the tripwire.
                projected = projected.to(local.dtype)
                invalid = ~torch.isfinite(projected)
                self._input_counter(local)
                assert self._nonfinite_events is not None
                row = self._tripwire_row[self._fqns[idx]]
                self._nonfinite_events[row] += invalid.sum()
                projected = torch.where(invalid, local, projected)
            local.copy_(projected)

    def _step_muon_batch(
        self, batch: Sequence[tuple[int, torch.Tensor, dict]], hypers: dict[int, dict]
    ) -> None:
        """Step every Muon parameter, routed if the schedule is live.

        ``hypers`` is keyed by parameter index because param groups may carry different
        learning rates and weight decays.
        """
        self._hypers_by_param = hypers

        if not self.routing_active:
            if self._joint_specs:
                self._step_joint_matrices(batch, hypers)
            for idx, param, state in batch:
                if idx in self._joint_params:
                    continue
                self._diag_fqn = self._fqns[idx]
                self._muon_step(param, state, self._items_by_param[idx], **hypers[idx])
            self._diag_fqn = None
            return

        # Momentum preparation: fold this step's gradient into the first moment
        # on the local shard, then form the Nesterov combine. Both are elementwise on
        # the shard, so no communication yet.
        combined: dict[int, torch.Tensor] = {}
        for idx, param, state in batch:
            momentum = state["momentum"]
            grad = self._finite_grad(param, momentum)
            muon_beta = hypers[idx]["muon_beta"]
            momentum.mul_(muon_beta).add_(grad, alpha=1 - muon_beta)
            nesterov = grad.mul_(1 - muon_beta).add_(momentum, alpha=muon_beta)
            combined[idx] = _to_local(nesterov)
            self._local_views[idx] = _to_local(param)

        self._muon_step_routed(combined)

    # ------------------------------------------------------------------ #
    # per-parameter paths
    # ------------------------------------------------------------------ #
    def _adamw_step(
        self,
        param: torch.Tensor,
        state: dict[str, Any],
        *,
        lr: float,
        weight_decay: float,
        cautious: bool,
        beta1: float,
        beta2: float,
        eps: float,
        step_n: int,
    ) -> None:
        exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
        grad = self._finite_grad(param, exp_avg)
        if self._effective_input_policy() != "error":
            self._repair_state(exp_avg_sq)
        if is_ragged(param):
            exp_avg, exp_avg_sq, grad = map(_to_local, (exp_avg, exp_avg_sq, grad))

        exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

        bias_correction1 = 1 - beta1**step_n
        bias_correction2 = 1 - beta2**step_n
        step_size = lr / bias_correction1
        denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
        update = exp_avg / denom
        capture = (
            self._update_metrics.get(self._diag_fqn)
            if self._diag_fqn is not None
            else None
        )
        if capture is not None:
            capture.direction_scale = 1 / bias_correction1

        self._apply_update(
            param, update, lr=step_size, weight_decay=weight_decay, cautious=cautious
        )

    def _muon_step(
        self,
        param: torch.Tensor,
        state: dict[str, Any],
        items: Sequence[ItemSpec],
        *,
        lr: float,
        weight_decay: float,
        cautious: bool,
        muon_beta: float,
        beta2: float,
    ) -> None:
        """Reference path: materialize the whole matrix and orthogonalize it here.

        Every rank does this for every matrix, so it is O(world) redundant. It exists
        as the numerical oracle for the routed path, and for placements the routed path
        does not cover.
        """
        momentum = state["momentum"]

        grad = self._finite_grad(param, momentum)
        momentum.mul_(muon_beta).add_(grad, alpha=1 - muon_beta)
        combined = grad.mul_(1 - muon_beta).add_(momentum, alpha=muon_beta)

        full = _full(combined)
        update_full = torch.zeros_like(full)

        normuon_buf = _full(state["normuon_v"]) if self.use_normuon else None

        for (rows, cols), group_items in self._shape_groups(items):
            self._ortho_group(
                full,
                update_full,
                group_items,
                rows,
                cols,
                normuon_buf=normuon_buf,
                beta2=beta2,
            )

        if normuon_buf is not None:
            _to_local(state["normuon_v"]).copy_(normuon_buf)

        self._apply_update(
            param,
            _like_param(update_full, param),
            lr=lr,
            weight_decay=weight_decay,
            cautious=cautious,
        )

    def _shape_groups(
        self, items: Sequence[ItemSpec]
    ) -> list[tuple[tuple[int, int], list[ItemSpec]]]:
        """Bucket items by block shape so each bucket is one batched Newton-Schulz."""
        buckets: dict[tuple[int, int], list[ItemSpec]] = {}
        for it in items:
            buckets.setdefault(it.block_shape, []).append(it)
        return sorted(buckets.items(), key=lambda kv: kv[0])

    def _ortho_group(
        self,
        full: torch.Tensor,
        out: torch.Tensor,
        items: Sequence[ItemSpec],
        rows: int,
        cols: int,
        *,
        normuon_buf: torch.Tensor | None,
        beta2: float,
    ) -> None:
        """Orthogonalize one shape bucket in a single batched call (reference path)."""
        stacked = torch.empty(
            (len(items), rows, cols), dtype=full.dtype, device=full.device
        )
        for i, it in enumerate(items):
            stacked[i] = full[it.slices].reshape(rows, cols)

        ortho_out = self._orthogonalize(stacked)
        for i, it in enumerate(items):
            variance = None
            if normuon_buf is not None:
                off, red_shape = self._normuon_slot[it.item_id]
                variance = normuon_buf[off : off + math.prod(red_shape)].view(
                    *red_shape
                )
            block = self._finish_matrix_update(
                ortho_out[i], variance=variance, beta2=beta2, fqns=(it.fqn,)
            )
            out[it.slices] = block.reshape(out[it.slices].shape)

    def _orthogonalize(self, matrices: torch.Tensor) -> torch.Tensor:
        """Run the common batched Newton-Schulz transform in the math dtype."""
        return orthogonalize(
            matrices,
            math_dtype=self.ortho_dtype,
            num_iters=self.num_iters,
            split_baddbmm=max(matrices.shape[-2:]) > 1024,
        ).to(matrices.dtype)

    def _finish_matrix_update(
        self,
        block: torch.Tensor,
        *,
        variance: torch.Tensor | None,
        beta2: float,
        fqns: Sequence[str],
    ) -> torch.Tensor:
        """Apply NorMuon, optional RMS renormalization, and shape scaling."""
        rows, cols = block.shape
        if variance is not None:
            block = self._apply_variance_reduction(block, variance, beta2)
        if self.renorm_update_rms or self._diag is not None:
            ratio = torch.linalg.vector_norm(block, dtype=torch.float32) / math.sqrt(
                min(rows, cols)
            )
            for fqn in fqns:
                self._record_diag(fqn, ortho=ratio)
            if self.renorm_update_rms:
                block = block * (1.0 / ratio.clamp_min(1e-4)).clamp(
                    max=self.renorm_max_scale
                ).to(block.dtype)
        return block * self._matrix_scale(rows, cols)

    @staticmethod
    def _matrix_scale(rows: int, cols: int) -> float:
        return MUON_SCALE * max(rows, cols) ** 0.5

    def _apply_variance_reduction(
        self, ortho_out: torch.Tensor, v: torch.Tensor, beta2: float
    ) -> torch.Tensor:
        """NorMuon: Adam-style per-row/col RMS normalization, norm-preserving.

        ``v`` is this item's second moment, already shaped. The reduced axis follows the
        *item's* block shape, not the parameter's, which is why the buffer is laid out
        per item -- the reference path slices it out of the parameter's flat buffer, the
        routed path takes the resident's live copy.
        """
        red_dim = (
            -1
            if self.normuon_row_only or ortho_out.shape[-2] >= ortho_out.shape[-1]
            else -2
        )
        red_dim_size = ortho_out.size(red_dim)

        v_mean = ortho_out.float().square().mean(dim=red_dim, keepdim=True)
        v_norm = v_mean.sum(dim=(-2, -1), keepdim=True).mul(red_dim_size).sqrt_()

        self._repair_state(v)
        v.lerp_(v_mean.to(v.dtype), 1 - beta2)
        step_size = v.float().clamp_min(1e-10).rsqrt()

        scaled_sq_sum = (v_mean * red_dim_size) * step_size.square()
        v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt_()

        final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
        return (ortho_out.float() * final_scale).to(ortho_out.dtype)

    def sync_normuon_shadow(self) -> None:
        """Make the checkpointed NorMuon state complete on every rank.

        Each resident owns the live EMA for its own items, so the per-parameter shadow
        is only partially filled locally. Zeroing and summing works because every slot
        has exactly one resident: the sum is the full buffer, identical on every rank,
        which is what the ``Replicate()`` placement claims.

        Called from ``state_dict`` rather than every step -- the reduced buffers are
        tiny next to the matrices, but a per-parameter collective per step is not free.
        """
        if not (self.use_normuon and self.routing_active):
            return
        # Loading clears live EMAs. Re-seed residents before zeroing shadows so
        # saving again before another step preserves the loaded optimizer history.
        for table in self._wave_tables:
            for item in table.my_items:
                self._resident_normuon_buf(
                    item, self._param_of_index[item.param_idx].device
                )
        for idx, param in enumerate(self._param_of_index):
            state = self.state.get(param)
            if not state or "normuon_v" not in state:
                continue
            local = _to_local(state["normuon_v"])
            local.zero_()
            for item in self._items_by_param.get(idx, []):
                live = self._resident_normuon.get(item.item_id)
                if live is None:
                    continue
                off, shape = self._normuon_slot[item.item_id]
                local[off : off + live.numel()] = live.reshape(-1).to(local.dtype)
            dist.all_reduce(local, group=self._routing_group)

        for item in self._routed_items:
            if item.item_id not in self._joint_item_index:
                continue
            shadow = _to_local(self._joint_normuon_shadow(item))
            shadow.zero_()
            live = self._resident_normuon.get(item.item_id)
            if live is not None:
                shadow.copy_(live)
            dist.all_reduce(shadow, group=self._routing_group)

    # Older torch stubs model hook-wrapped methods as writable callable attributes.
    def _prepare_adam_state(
        self,
        payload: dict[str, Any],
        *,
        source_fqns: Sequence[str] | None = None,
        owned_buffers: bool = False,
    ) -> dict[torch.Tensor, dict[str, Any]]:
        """Stage locally, then coordinate import errors before committing state."""
        validated = None
        error = None
        try:
            validated = self._validate_adam_state(payload, source_fqns=source_fqns)
        except (ValueError, TypeError, KeyError) as exc:
            error = str(exc)
        self._agree_adam_import(error)
        assert validated is not None
        prepared = None
        try:
            prepared = self._stage_adam_state(validated, owned_buffers=owned_buffers)
        except (ValueError, TypeError, KeyError) as exc:
            error = str(exc)
        self._agree_adam_import(error)
        assert prepared is not None
        return prepared

    def _agree_adam_import(self, error: str | None) -> None:
        group, world, _, _ = self._routing_group_for(self._param_of_index)
        _agree_checkpoint_load(group, world, error, operation="Adam import")

    def _validate_adam_state(
        self,
        payload: dict[str, Any],
        *,
        source_fqns: Sequence[str] | None = None,
    ) -> list[tuple[int, torch.Tensor, dict[str, Any], int]]:
        """Validate source history without allocating destination optimizer state."""
        groups = payload.get("param_groups")
        saved = payload.get("state")
        if not isinstance(groups, list) or not isinstance(saved, dict):
            raise ValueError("Adam import requires state and param_groups dictionaries")
        identifiers = [identifier for group in groups for identifier in group["params"]]
        if any(type(identifier) not in (int, str) for identifier in identifiers) or len(
            set(identifiers)
        ) != len(identifiers):
            raise ValueError(
                "Adam source parameter identifiers must be distinct integers or FQNs"
            )
        if source_fqns is None:
            if all(isinstance(identifier, str) for identifier in identifiers):
                names = identifiers
            elif all("param_names" in group for group in groups):
                if any(
                    len(group["param_names"]) != len(group["params"])
                    for group in groups
                ):
                    raise ValueError(
                        "Adam source param_names must align with each parameter group"
                    )
                names = [name for group in groups for name in group["param_names"]]
            else:
                raise ValueError(
                    "Raw Adam state requires explicit source_fqns or param_names"
                )
        else:
            names = list(source_fqns)
        if len(names) != len(identifiers) or any(
            not isinstance(name, str) for name in names
        ):
            raise ValueError("Adam import requires one source FQN per parameter")
        aliases = {
            canonical_fqn(alias): canonical_fqn(owner)
            for alias, owner in self.selection.aliases.items()
        }
        incoming: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        position = 0
        for group in groups:
            if (
                group.get("amsgrad", False)
                or group.get("maximize", False)
                or "muon_momentum" in group
            ):
                raise ValueError(
                    "Adam import requires standard Adam/AdamW without AMSGrad or maximize"
                )
            for identifier in group["params"]:
                name = canonical_fqn(names[position])
                position += 1
                owner = aliases.get(name, name)
                if owner in incoming:
                    raise ValueError(
                        f"Duplicate canonical Adam source identity {owner!r}"
                    )
                state = saved.get(identifier)
                if not isinstance(state, dict) or not state:
                    raise ValueError(
                        f"{name}: Adam source history is missing or uninitialized"
                    )
                if set(state) - {"step", "exp_avg", "exp_avg_sq"}:
                    raise ValueError(f"{name}: unsupported Adam source state fields")
                incoming[owner] = state, group
        target_groups = {
            id(param): group for group in self.param_groups for param in group["params"]
        }
        validated = []
        for idx, param in enumerate(self._param_of_index):
            name = self._fqns[idx]
            _validate_tensor_storage(param, name)
            owner = canonical_fqn(self.selection.aliases[name])
            if owner not in incoming:
                raise ValueError(f"{name}: Adam source parameter identity is missing")
            source, group = incoming[owner]
            required = (
                {"step", "exp_avg"}
                if self._is_muon[idx]
                else {"step", "exp_avg", "exp_avg_sq"}
            )
            if not required.issubset(source):
                raise ValueError(f"{name}: incomplete Adam source history")
            step = source["step"]
            if isinstance(step, torch.Tensor):
                if step.ndim != 0 or _is_dtensor(step) or is_ragged(step):
                    raise ValueError(f"{name}: Adam step must be a scalar")
                step = step.item()
            if (
                type(step) not in (int, float)
                or not math.isfinite(step)
                or step < 0
                or int(step) != step
            ):
                raise ValueError(
                    f"{name}: Adam step must be a finite nonnegative integer"
                )
            betas = group.get("betas")
            if (
                not isinstance(betas, (tuple, list))
                or len(betas) != 2
                or any(
                    type(beta) not in (int, float)
                    or not math.isfinite(beta)
                    or not 0 <= beta < 1
                    for beta in betas
                )
            ):
                raise ValueError(f"{name}: Adam source betas are invalid")
            if not self._is_muon[idx] and tuple(betas) != tuple(
                target_groups[id(param)]["betas"]
            ):
                raise ValueError(
                    f"{name}: Adam betas must match to continue its moments"
                )
            for key in required - {"step"}:
                value = source[key]
                if (
                    not isinstance(value, torch.Tensor)
                    or not value.is_floating_point()
                    or value.shape != param.shape
                ):
                    raise ValueError(
                        f"{name}: {key} must match the parameter logical shape"
                    )
                _validate_tensor_storage(value, f"{name}.{key}")
                if _is_dtensor(value) or is_ragged(value):
                    if (_is_dtensor(value), is_ragged(value)) != (
                        _is_dtensor(param),
                        is_ragged(param),
                    ):
                        raise ValueError(f"{name}: {key} tensor representation differs")
                    assert _is_dtensor(param) or is_ragged(param)
                    if (
                        value.device_mesh != param.device_mesh
                        or value.placements != param.placements
                    ):
                        raise ValueError(f"{name}: {key} mesh and placements differ")
                    if _to_local(value).shape != _to_local(param).shape:
                        raise ValueError(f"{name}: {key} local storage shape differs")
                local = _to_local(value)
                if not bool(torch.isfinite(local).all()) or (
                    key == "exp_avg_sq" and bool((local < 0).any())
                ):
                    raise ValueError(
                        f"{name}: {key} must be finite with nonnegative second moments"
                    )
            validated.append((idx, param, source, int(step)))
        return validated

    def _stage_adam_state(
        self,
        validated: list[tuple[int, torch.Tensor, dict[str, Any], int]],
        *,
        owned_buffers: bool = False,
        source_dtype_known: bool = True,
    ) -> dict[torch.Tensor, dict[str, Any]]:
        """Construct validated state locally, without broadcasts or weight writes."""
        prepared = {}
        beta2_by_param = {
            p: group["betas"][1] for group in self.param_groups for p in group["params"]
        }
        for idx, param, source, step in validated:
            state = self._new_state(param, idx, moments=False)
            fields = [("exp_avg", "momentum" if self._is_muon[idx] else "exp_avg")]
            if not self._is_muon[idx]:
                fields.append(("exp_avg_sq", "exp_avg_sq"))
            for source_key, target_key in fields:
                value = cast(torch.Tensor, source[source_key])
                if not (_is_dtensor(value) or is_ragged(value)) and (
                    _is_dtensor(param) or is_ragged(param)
                ):
                    value = _like_param(value, param)
                value = value.detach()
                if not owned_buffers:
                    value = value.clone()
                converted = value.to(device=param.device, dtype=self._moment_dtype(idx))
                if value.dtype != converted.dtype and not bool(
                    torch.isfinite(_to_local(converted)).all()
                ):
                    raise ValueError(
                        f"{self._fqns[idx]}: {source_key} overflows {converted.dtype}"
                    )
                if (
                    source_key == "exp_avg_sq"
                    and value.dtype != converted.dtype
                    and bool(
                        (_to_local(value).ne(0) & _to_local(converted).eq(0)).any()
                    )
                ):
                    raise ValueError(
                        f"{self._fqns[idx]}: exp_avg_sq underflows {converted.dtype}"
                    )
                state[target_key] = converted
            if not self._is_muon[idx] and (
                source["exp_avg_sq"].dtype == torch.float16 or not source_dtype_known
            ):
                # Metadata-free DCP buffers already share the target layout.
                # Inspect their FP64 values before narrowing can erase the mean.
                moments = state if source_dtype_known else source
                _validate_half_adam_variance(
                    self._fqns[idx],
                    _to_local(moments["exp_avg"]),
                    _to_local(moments["exp_avg_sq"]),
                    beta2=beta2_by_param[param],
                    source_dtype_known=source_dtype_known,
                )
            state["step"] = 0 if self._is_muon[idx] else step
            prepared[param] = state
        return prepared

    def _commit_adam_state(self, prepared: dict[torch.Tensor, dict[str, Any]]) -> None:
        self.state.clear()
        self.state.update(prepared)
        self._resident_normuon.clear()
        self._resume_checked = False
        self._adam_import_pending = False
        self._step_count = 0

    def load_adam_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        source_fqns: Sequence[str] | None = None,
    ) -> None:
        """Warm start explicitly from Adam, retaining target groups and weights.

        Muon copies the biased first moment and starts its step counter and NorMuon
        variance at zero. Adam parameters retain both moments and their step count;
        their beta settings must match. Raw positional checkpoints require source
        names, so reordering same-shaped parameters cannot silently swap moments.
        """
        self._commit_adam_state(
            self._prepare_adam_state(state_dict, source_fqns=source_fqns)
        )

    # Older torch stubs model hook-wrapped methods as writable callable attributes.
    def load_state_dict(  # pyrefly: ignore[bad-override]
        self, state_dict: dict[str, Any]
    ) -> None:
        """Restore native state collectively within the optimizer's routing group."""
        # Optimizer.load_state_dict casts floating buffers to parameter dtype.
        # Capture after user pre-hooks and restore before user post-hooks so their
        # transformations retain the ordinary optimizer loading lifecycle.
        originals: list[dict[str, Any]] = []
        stage_group, world = None, 1
        if dist.is_initialized():
            stage_group, world, _, _ = self._routing_group_for(self._param_of_index)
        needs_agreement = world > 1

        def capture_payload(optimizer: Optimizer, payload: dict[str, Any]) -> None:
            nonlocal needs_agreement
            # Let PyTorch diagnose group-count or size mismatches before any
            # positional alignment of checkpoint moments with target parameters.
            if [len(g["params"]) for g in payload["param_groups"]] != [
                len(g["params"]) for g in optimizer.param_groups
            ]:
                return
            saved = (
                (payload["state"].get(identifier, {}), group)
                for group in payload["param_groups"]
                for identifier in group["params"]
            )
            for name, (original, group) in zip(self._fqns, saved):
                originals.append(original)
                variance, mean = original.get("exp_avg_sq"), original.get("exp_avg")
                if (
                    isinstance(variance, torch.Tensor)
                    and variance.dtype == torch.float16
                    and isinstance(mean, torch.Tensor)
                    and mean.shape == variance.shape
                ):
                    _validate_half_adam_variance(
                        name,
                        _to_local(mean),
                        _to_local(variance),
                        beta2=group["betas"][1],
                    )
            if needs_agreement:
                needs_agreement = False
                _agree_checkpoint_load(
                    stage_group, world, None, operation="Muon native load"
                )

        def restore_precision(optimizer: Optimizer) -> None:
            current_params = [
                param for group in optimizer.param_groups for param in group["params"]
            ]
            for idx, (original, param) in enumerate(zip(originals, current_params)):
                for key, value in original.items():
                    if isinstance(value, torch.Tensor) and value.is_floating_point():
                        optimizer.state[param][key] = (
                            value.detach()
                            .clone()
                            .to(device=param.device, dtype=self._moment_dtype(idx))
                        )
            # Any live EMAs belong to the optimizer state being replaced.
            self._resident_normuon.clear()
            self._resume_checked = False

        pre_handle = self.register_load_state_dict_pre_hook(capture_payload)
        post_handle = self.register_load_state_dict_post_hook(
            restore_precision, prepend=True
        )
        try:
            super().load_state_dict(state_dict)
        except Exception as exc:
            # A user pre-hook or PyTorch's group-size check may fail before the
            # final pre-hook reaches agreement. Peers are still waiting there.
            if needs_agreement:
                _agree_checkpoint_load(
                    stage_group, world, str(exc), operation="Muon native load"
                )
            raise
        finally:
            pre_handle.remove()
            post_handle.remove()

    # Older torch stubs model hook-wrapped methods as writable callable attributes.
    def state_dict(self) -> dict[str, Any]:  # pyrefly: ignore[bad-override]
        # The resident-owned NorMuon EMAs must be folded into the checkpointed shadow
        # before anyone reads the state, or a resume silently starts from zeros.
        self.sync_normuon_shadow()
        return super().state_dict()

    # ------------------------------------------------------------------ #
    # matrix-resident all-to-all
    # ------------------------------------------------------------------ #
    def _routing_group_for(
        self, params: Sequence[torch.Tensor]
    ) -> tuple[dist.ProcessGroup | None, int, int, list[int]]:
        """Reuse the stage group created before per-stage optimizer construction."""
        if self._explicit_routing_group is None:
            return routing_group_of(params)
        return routing_group_of(params, group=self._explicit_routing_group)

    def _init_routing(self, muon_params: list[tuple[int, torch.Tensor]]) -> None:
        """Build the schedule and the per-wave tables. Runs once, on the first step.

        Deferred rather than done in ``__init__`` because it needs the process group
        live, and because it gathers geometry from every rank.
        """
        self._routing_options = (self.route, self.num_waves)
        self._scheduled_params = {idx for idx, _ in muon_params}
        if not self.route:
            self._routing_ready = True
            return
        if not muon_params:
            # An empty first step must not permanently select reference execution
            # for matrices whose gradients arrive on a later step.
            self._routing_ready = not any(self._is_muon)
            return

        params = [p for _, p in muon_params]
        group, world, rank, global_ranks = self._routing_group_for(params)
        if world <= 1:
            # Unsharded: routing would be pure overhead, the local path is exact.
            self._routing_ready = True
            return
        assert group is not None

        expected = {i for i, is_muon in enumerate(self._is_muon) if is_muon}
        if self._scheduled_params != expected:
            missing = sorted(expected - self._scheduled_params)
            names = ", ".join(self._fqns[i] for i in missing[:5])
            raise RuntimeError(
                f"{len(missing)} Muon parameter(s) had no gradient on the first step: "
                f"{names}. Freeze them before constructing the optimizer if intended."
            )

        self._routing_group, self._routing_world, self._routing_rank = (
            group,
            world,
            rank,
        )

        slabs = gather_param_slabs(params, group, world, rank)
        self._slabs = {
            idx: owners for (idx, _), owners in zip(muon_params, slabs, strict=True)
        }

        # The routing tables encode every rank's local extent. If a parameter's local
        # storage is later reshaped -- a mid-run reshard, a `.data` swap, an FSDP2
        # remake -- the tables describe a layout that no longer exists and the
        # all-to-all writes the wrong bytes into the right buffer, which is silent.
        # Record physical padding and logical mesh geometry, not just local shape.
        mesh_cache: dict[int, tuple] = {}
        self._expected_geometry = {
            idx: self._routing_geometry(param, rank, mesh_cache=mesh_cache)
            for idx, param in muon_params
        }

        items = self._routed_items
        scheduled = build_scheduled_items(items)
        assign_residents(scheduled, world=world, slabs_by_param=self._slabs)
        n_waves = assign_waves(scheduled, num_waves=self.num_waves)

        # The schedule is a pure function of metadata that must be identical on every
        # rank; a mismatch would corrupt the all-to-all silently, so verify rather than
        # trust. Cheap: one digest, one broadcast.
        fingerprint = schedule_fingerprint(
            scheduled, global_ranks, self._config_fingerprint_context()
        )
        obj = [fingerprint]
        dist.broadcast_object_list(obj, src=dist.get_global_rank(group, 0), group=group)
        mismatch = torch.tensor(int(obj[0] != fingerprint), device=params[0].device)
        dist.all_reduce(mismatch, op=dist.ReduceOp.MAX, group=group)
        if mismatch.item():
            raise RuntimeError(
                "Muon schedule fingerprint differs across ranks: item lowering is not "
                "deterministic, so the all-to-all tables would not agree."
            )

        self._wave_tables = build_wave_tables(
            scheduled, self._slabs, world, rank, n_waves
        )

        if HAS_TRITON and params[0].device.type == "cuda":
            self._shard_updates = ShardUpdatePlan.build(
                self._wave_tables, {idx: _to_local(param) for idx, param in muon_params}
            )

        logger.info(
            "[Muon] routing: %d matrices over world=%d in %d waves; this rank is "
            "resident for %d",
            len(scheduled),
            world,
            n_waves,
            sum(1 for s in scheduled if s.resident == rank),
        )
        self._log_memory_estimate(muon_params, group)
        self._routing_ready = True

    def _log_memory_estimate(
        self,
        muon_params: Sequence[tuple[int, torch.Tensor]],
        group: dist.ProcessGroup | None,
    ) -> None:
        """Report the modelled peak, reduced to the worst rank.

        The balancer equalizes Newton-Schulz cost, not bytes, so the rank holding the
        largest matrix is not the one the cost balance is watching. Reporting the mean
        would hide exactly the rank that OOMs. One reduction, once, at init.
        """
        est = estimate_rank_memory(
            self._wave_tables,
            local_numels=[_to_local(p).numel() for _, p in muon_params],
            state_itemsize=self.state_dtype.itemsize,
            wire_itemsize=self.wire_dtype.itemsize,
            math_itemsize=self.ortho_dtype.itemsize,
            use_normuon=self.use_normuon,
            normuon_row_only=self.normuon_row_only,
            normuon_shadow_numel=sum(
                math.prod(self._normuon_shape(item.block_shape))
                for item in self._routed_items
            )
            if self.use_normuon
            else 0,
        )
        estimates: list[MuonMemoryEstimate | None] = [None] * self._routing_world
        dist.all_gather_object(estimates, est, group=group)
        if dist.get_rank(group) != 0:
            return
        reported = [value for value in estimates if value is not None]
        assert len(reported) == self._routing_world
        worst_rank, worst = max(enumerate(reported), key=lambda entry: entry[1].peak)
        logger.info(
            "[Muon] modelled peak memory (routing rank %d): %s",
            worst_rank,
            format_estimate(worst),
        )

    def _config_fingerprint_context(self) -> list[tuple[str, object]]:
        """Everything that must agree across ranks but does not shape the tables.

        A param-group pattern that matched differently on different ranks would hand
        one rank a different learning rate or weight decay. The collectives would still
        line up perfectly and every parity test would still pass; the model would just
        train slightly wrong for the whole run. Folding the group values into the
        fingerprint makes that an init failure instead.

        Group values are taken in group order, which is itself part of what must match.
        """
        context: list[tuple[str, object]] = [
            ("state_dtype", str(self.state_dtype)),
            ("wire_dtype", str(self.wire_dtype)),
            ("ortho_dtype", str(self.ortho_dtype)),
            ("num_iters", self.num_iters),
            ("use_normuon", self.use_normuon),
            ("normuon_row_only", self.normuon_row_only),
            ("renorm_update_rms", self.renorm_update_rms),
            ("renorm_max_scale", self.renorm_max_scale),
            ("router_weight_norm_scale", self.router_weight_norm_scale),
            ("route", self.route),
            ("num_waves", self.num_waves),
            ("head_split_hash", self._head_split_hash),
            ("nonfinite_policy", self.nonfinite_policy),
            ("nonfinite_input_policy", self.nonfinite_input_policy),
            ("nonfinite_check_every", self.nonfinite_check_every),
            ("diag_log_every", self._diag_log_every),
            ("diag_first_n", self._diag_first_n),
            ("diag_max_logs", self._diag_max_logs),
        ]
        for i, group in enumerate(self.param_groups):
            for key in (
                "lr",
                "initial_lr",
                "betas",
                "eps",
                "weight_decay",
                "muon_momentum",
                "cautious_weight_decay",
            ):
                context.append((f"g{i}.{key}", group.get(key)))
        return context

    @property
    def routing_active(self) -> bool:
        return bool(self._wave_tables)

    def _check_batch_matches_schedule(
        self, batch: Sequence[tuple[int, torch.Tensor, object]]
    ) -> None:
        """Every scheduled parameter must be present on every step.

        The routing schedule and its all-to-all tables are built once from the first
        step's parameters. A parameter that later loses its gradient still owes its
        pieces to the collective, so skipping it locally desynchronizes the tables --
        previously a ``KeyError`` deep in the pack loop, or, if it was missing on the
        *first* step, permanent silent exclusion with its updates and weight decay
        dropped. Neither is recoverable locally, and the whole rank set has to agree, so
        this is an error rather than a warning.
        """
        present = {idx for idx, _, _ in batch}
        missing = sorted(self._scheduled_params - present)
        if missing:
            names = ", ".join(self._fqns[i] for i in missing[:5])
            raise RuntimeError(
                f"{len(missing)} Muon parameter(s) had no gradient this step but are "
                f"in the routing schedule: {names}"
                f"{' ...' if len(missing) > 5 else ''}. Muon's step is collective, so a "
                "parameter cannot be skipped on one step and not another. Freeze it "
                "before constructing the optimizer, or keep its gradient allocated."
            )
        mesh_cache: dict[int, tuple] = {}
        for idx, param, _ in batch:
            geometry = self._expected_geometry.get(idx)
            if (
                geometry is not None
                and self._routing_geometry(
                    param, self._routing_rank, mesh_cache=mesh_cache
                )
                != geometry
            ):
                raise RuntimeError(
                    f"Muon parameter {self._fqns[idx]!r} changed routing geometry "
                    "after schedule construction; rebuild the optimizer after resharding"
                )

        extra = sorted(present - self._scheduled_params)
        if extra:
            names = ", ".join(self._fqns[i] for i in extra[:5])
            raise RuntimeError(
                f"{len(extra)} Muon parameter(s) gained a gradient after the routing "
                f"schedule was built: {names}"
                f"{' ...' if len(extra) > 5 else ''}. The schedule is fixed at the first "
                "step; a parameter that appears later would never be routed. Ensure "
                "every Muon parameter has a gradient on the first step."
            )

    def _muon_step_routed(self, combined: dict[int, torch.Tensor]) -> None:
        device = next(iter(combined.values())).device
        if any(tensor.device != device for tensor in self._local_views.values()) or any(
            tensor.device != device for tensor in combined.values()
        ):
            raise ValueError("Muon compute tensors must share one device")
        self._routing_combined = combined
        try:
            self._muon_step_routed_compute(combined)
        finally:
            self._routing_combined = None
            self._local_update_buffer = None

    def _muon_step_routed_compute(self, combined: dict[int, torch.Tensor]) -> None:
        """One step of the matrix-resident scheme, wave by wave.

        Per wave: pack this rank's canonical pieces, all-to-all to the residents,
        assemble and orthogonalize once per shape group, all-to-all back to every owner
        (replicas included), apply locally. ``combined`` holds the Nesterov-combined
        momentum for each Muon parameter, already local.
        """
        group = self._routing_group
        wire_dtype = self.wire_dtype
        device = next(iter(combined.values())).device

        plan = self._shard_updates
        buffers = (
            plan.scratch_views(
                self._local_views, combined, self._hypers_by_param, wire_dtype
            )
            if plan is not None and self._diag is None and not self._update_metrics
            else {}
        )

        def forward(table: WaveTable) -> tuple[torch.Tensor, torch.cuda.Event | None]:
            # -- pack: my canonical pieces into a destination-major buffer --
            send = torch.empty(
                max(table.fwd_send_total, 1), dtype=wire_dtype, device=device
            )
            for piece, buf_off in table.fwd_send_copies:
                block = self._piece_view(combined, piece)
                send[buf_off : buf_off + piece.numel].view(block.shape).copy_(block)

            recv = torch.empty(
                max(table.fwd_recv_total, 1), dtype=wire_dtype, device=device
            )
            ready = (
                self._streams.transfer(
                    recv[: table.fwd_recv_total],
                    send[: table.fwd_send_total],
                    table.fwd_recv_splits,
                    table.fwd_send_splits,
                    group=group,
                )
                if table.forward_communication
                else None
            )
            return recv, ready

        pending: tuple[torch.Tensor, torch.cuda.Event | None] | None = forward(
            self._wave_tables[0]
        )
        for wave, table in enumerate(self._wave_tables):
            assert pending is not None
            recv, ready = pending
            pending = None
            self._streams.wait(device, ready)
            # Pack on compute, then enqueue the next wave before this wave's NS.
            # Every rank issues collectives in the same forward/reverse order.
            if wave + 1 < len(self._wave_tables):
                pending = forward(self._wave_tables[wave + 1])

            # -- resident: assemble, orthogonalize per shape group, scale --
            rev_send = torch.empty(
                max(table.rev_send_total, 1), dtype=wire_dtype, device=device
            )
            self._local_update_buffer = torch.empty(
                table.local_reverse_total,
                dtype=wire_dtype,
                device=device,
            )
            self._ortho_resident(table, recv, rev_send)

            # -- reverse: residents -> every owner, so replicas stay in step --
            back = torch.empty(
                max(table.rev_recv_total, 1), dtype=wire_dtype, device=device
            )
            returned = (
                self._streams.transfer(
                    back[: table.rev_recv_total],
                    rev_send[: table.rev_send_total],
                    table.rev_recv_splits,
                    table.rev_send_splits,
                    group=group,
                )
                if table.reverse_communication
                else None
            )
            self._streams.wait(device, returned)

            if buffers:
                assert plan is not None
                self._apply_shard_batch(table, back, plan.batches[2 * wave], buffers)
                self._apply_shard_batch(
                    table,
                    self._local_update_buffer,
                    plan.batches[2 * wave + 1],
                    buffers,
                )
            else:
                self._apply_routed_wave(table, back)
                local_copies = [
                    entry
                    for entries in table.local_reverse.values()
                    for entry in entries
                ]
                self._apply_routed_wave(table, self._local_update_buffer, local_copies)
            self._local_update_buffer = None
            del recv, rev_send, back

    def _apply_shard_batch(
        self,
        table: WaveTable,
        wire: torch.Tensor,
        batch: ShardUpdateBatch,
        buffers: dict[int, torch.Tensor],
    ) -> None:
        separate = batch.unpack(wire, buffers)
        for idx in batch.ready:
            update = buffers.get(idx)
            if update is not None:
                self._apply_local_update(idx, self._local_views[idx].view(-1), update)
        self._apply_routed_wave(table, wire, separate)

    def _apply_routed_wave(
        self,
        table: WaveTable,
        back: torch.Tensor,
        copies: Sequence[tuple[Piece, int]] | None = None,
    ) -> None:
        # -- apply: each returned piece lands on the slab it belongs to --
        for piece, buf_off in table.rev_recv_copies if copies is None else copies:
            assert piece.local is not None
            param_idx = piece.local.param_idx
            target = self._piece_view(self._local_views, piece)
            update = back[buf_off : buf_off + piece.numel].view_as(target)
            self._apply_local_update(param_idx, target, update, piece.local.ranges)

    def _apply_local_update(
        self,
        idx: int,
        target: torch.Tensor,
        update: torch.Tensor,
        local_ranges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        self._diag_fqn = self._fqns[idx]
        hypers = self._hypers_by_param[idx]
        self._apply_update(
            target,
            update,
            lr=hypers["lr"],
            weight_decay=hypers["weight_decay"],
            cautious=hypers["cautious"],
            local_ranges=local_ranges,
        )

    def _piece_view(
        self, source: dict[int, torch.Tensor], piece: Piece
    ) -> torch.Tensor:
        """The sub-block of a local tensor that one piece refers to."""
        assert piece.local is not None
        return piece_view(source[piece.local.param_idx], piece.local)

    def _ortho_resident(
        self, table: WaveTable, recv: torch.Tensor, rev_send: torch.Tensor
    ) -> None:
        """Assemble this rank's resident items, orthogonalize in shape groups, and lay
        the scaled updates into the reverse-direction send buffer.

        The reverse buffer is separate from ``recv`` rather than reused in place: under
        replication it is larger, because the same update goes to every replica.
        """
        if not table.my_items:
            return
        for (rows, cols), items in self._shape_groups(table.my_items):
            self._ortho_resident_group(table, recv, rev_send, rows, cols, items)

    def _ortho_resident_group(
        self,
        table: WaveTable,
        recv: torch.Tensor,
        rev_send: torch.Tensor,
        rows: int,
        cols: int,
        items: Sequence[ItemSpec],
    ) -> None:
        # Assemble in the state dtype even when the wire is narrower: the cast
        # belongs on the wire, not in the iteration.
        stacked = torch.empty(
            (len(items), rows, cols), dtype=self.state_dtype, device=recv.device
        )
        local_pieces = [
            piece
            for item in items
            for piece in table.local_forward.get(item.item_id, [])
        ]
        # Preserve wire rounding on local pieces without allocating casts per piece.
        wire_scratch = (
            torch.empty(
                max(piece.numel for piece in local_pieces),
                dtype=self.wire_dtype,
                device=recv.device,
            )
            if local_pieces and self.wire_dtype != self.state_dtype
            else None
        )
        for i, item in enumerate(items):
            view = stacked[i].view(_item_extent(item))
            for piece in table.local_forward.get(item.item_id, []):
                assert self._routing_combined is not None
                block = self._piece_view(self._routing_combined, piece)
                target = view[tuple(slice(lo, hi) for lo, hi in piece.ranges)]
                if wire_scratch is not None:
                    wire_view = wire_scratch[: piece.numel].view(block.shape)
                    wire_view.copy_(block)
                    target.copy_(wire_view.view(target.shape))
                    del wire_view
                else:
                    target.copy_(block.view(target.shape))
            for piece, buf_off in table.assembly.get(item.item_id, []):
                sub = recv[buf_off : buf_off + piece.numel].view(
                    tuple(hi - lo for lo, hi in piece.ranges)
                )
                view[tuple(slice(lo, hi) for lo, hi in piece.ranges)].copy_(sub)

        del wire_scratch

        ortho_out = self._orthogonalize(stacked)
        plain_muon = (
            not self.use_normuon and not self.renorm_update_rms and self._diag is None
        )
        if plain_muon:
            # The whole resident bucket has the same matrix shape.
            ortho_out.mul_(self._matrix_scale(rows, cols))
        for i, item in enumerate(items):
            block = ortho_out[i]
            if not plain_muon:
                block = self._finish_matrix_update(
                    block,
                    variance=(
                        self._resident_normuon_buf(item, recv.device)
                        if self.use_normuon
                        else None
                    ),
                    beta2=self._hypers_by_param[item.param_idx]["beta2"],
                    fqns=(self._fqns[item.param_idx],),
                )
            view = block.view(_item_extent(item))
            for piece, buf_off in table.rev_send_layout.get(item.item_id, []):
                sub = view[tuple(slice(lo, hi) for lo, hi in piece.ranges)]
                rev_send[buf_off : buf_off + piece.numel].view(sub.shape).copy_(sub)
            for piece, buf_off in table.local_reverse.get(item.item_id, []):
                assert self._local_update_buffer is not None
                sub = view[tuple(slice(lo, hi) for lo, hi in piece.ranges)]
                self._local_update_buffer[buf_off : buf_off + piece.numel].view(
                    sub.shape
                ).copy_(sub)

    def _resident_normuon_buf(
        self, item: ItemSpec, device: torch.device
    ) -> torch.Tensor:
        """Resident-owned live NorMuon second moment for one item.

        The resident owns the EMA because ``lerp_`` needs the previous value where the
        update is computed; the DTensor in optimizer state is a write-through shadow
        for checkpointing (design doc 3.2).
        """
        if item.item_id in self._joint_item_index:
            buf = self._resident_normuon.get(item.item_id)
            if buf is None:
                buf = (
                    _to_local(self._joint_normuon_shadow(item))
                    .detach()
                    .clone()
                    .to(device)
                )
                self._resident_normuon[item.item_id] = buf
            return buf
        off, shape = self._normuon_slot[item.item_id]
        buf = self._resident_normuon.get(item.item_id)
        if buf is None:
            # Seed from the checkpoint shadow rather than from zeros. On a fresh run
            # the shadow is zeros anyway; on a resume this is what re-canonicalizes the
            # resident copy, so no separate load-time scatter is needed.
            shadow = self.state[self._param_of_index[item.param_idx]].get("normuon_v")
            n = math.prod(shape)
            if shadow is not None:
                buf = (
                    _to_local(shadow)[off : off + n]
                    .detach()
                    .clone()
                    .reshape(shape)
                    .to(device)
                )
            else:
                buf = torch.zeros(shape, dtype=self.state_dtype, device=device)
            self._resident_normuon[item.item_id] = buf
        return buf

    def _new_joint_shadow(self, item: ItemSpec, param: torch.Tensor) -> torch.Tensor:
        """Allocate replicated joint variance without a collective."""
        buf = torch.zeros(
            self._normuon_shape(item.block_shape),
            dtype=self.state_dtype,
            device=param.device,
        )
        if _is_dtensor(param) or is_ragged(param):
            buf = DTensor.from_local(
                buf,
                param.device_mesh,
                [Replicate()] * param.device_mesh.ndim,
                run_check=False,
            )
        return buf

    def _joint_normuon_shadow(self, item: ItemSpec) -> torch.Tensor:
        index = self._joint_item_index[item.item_id]
        param = self._param_of_index[item.param_idx]
        state = self.state[param]
        key = f"joint_normuon_{index}"
        if key not in state:
            state[key] = self._new_joint_shadow(item, param)
        return state[key]

    # ------------------------------------------------------------------ #
    def _apply_update(
        self,
        param: torch.Tensor,
        update: torch.Tensor,
        *,
        lr: float,
        weight_decay: float,
        cautious: bool,
        local_ranges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        """Decoupled weight decay, non-finite tripwire, then ``param -= lr * update``."""
        if is_ragged(param):
            param, update = _to_local(param), _to_local(update)
        # Always-on tripwire: count non-finite entries on-device, then zero them so a
        # blowup can never reach the weights. Both halves are host-sync-free; the count
        # is read only when diagnostics flush. nan_to_num is a no-op on finite values.
        self._input_counter(_to_local(update))
        row = self._tripwire_row[self._diag_fqn] if self._diag_fqn is not None else 0
        assert self._nonfinite_events is not None
        if (
            not cautious
            and self._diag is None
            and not self._update_metrics
            and try_apply_finite_update_(
                param,
                update,
                self._nonfinite_events,
                row,
                lr=lr,
                weight_decay=weight_decay,
            )
        ):
            return
        nonfinite = (~torch.isfinite(update)).sum()
        self._nonfinite_events[row] += (
            nonfinite.to_local() if _is_dtensor(nonfinite) else nonfinite
        )
        update = torch.nan_to_num(update, nan=0.0, posinf=0.0, neginf=0.0)

        capture = (
            self._update_metrics.get(self._diag_fqn)
            if self._diag_fqn is not None
            else None
        )
        observed = None
        if capture is not None:
            observed = capture.before(
                param,
                update,
                applied_lr=lr,
                direction_scale=capture.direction_scale,
                local_ranges=local_ranges,
            )

        # Keep the update precision until LR scaling and parameter storage. A
        # finite FP32 update can overflow FP16 before a small LR makes it safe.
        if weight_decay != 0 and cautious:
            # Sign-matched decay: decay only where the parameter and the update agree,
            # so it never fights the update direction. The kernel fuses the decay and
            # the axpy and allocates no mask.
            cautious_parameter_update(
                _to_local(param), _to_local(update), lr, weight_decay
            )
        else:
            if weight_decay != 0:
                param.mul_(1 - weight_decay)
            param.add_(update, alpha=-lr)
        if capture is not None and observed is not None:
            capture.after(observed)

        if self._diag is not None and self._diag_fqn is not None:
            local_update = _to_local(update)
            if _is_dtensor(update):
                slab = local_slab(update, self._routing_rank)
                local_update = local_update[tuple(slice(size) for size in slab.extents)]
            self._record_diag(
                self._diag_fqn,
                sumsq=(lr**2)
                * torch.linalg.vector_norm(
                    local_update.detach(), dtype=torch.float32
                ).square(),
                count=local_update.numel(),
            )

    # ------------------------------------------------------------------ #
    def _input_counter(self, value: torch.Tensor) -> torch.Tensor:
        if self._nonfinite_counters is None:
            counters = torch.zeros(
                len(self._tripwire_fqns) + 2, device=value.device, dtype=torch.long
            )
            if self._nonfinite_events is not None:
                counters[:-2].copy_(self._nonfinite_events)
            self._nonfinite_counters = counters
            self._nonfinite_events = counters[:-2]
            self._input_counts = counters[-2:]
        assert self._input_counts is not None
        return self._input_counts

    def _repair_state(self, value: torch.Tensor) -> None:
        local = _to_local(value)
        repair_state_(local, self._input_counter(local))

    def _finite_grad(self, param: torch.Tensor, moment: torch.Tensor) -> torch.Tensor:
        local_moment = _to_local(moment)
        assert param.grad is not None
        local_grad = _to_local(param.grad)
        # This buffer becomes the Nesterov combine in place. Its caller owns the
        # lifetime: reference/Adam paths release it immediately; routed/joint paths
        # retain it only while their collected matrices are being processed.
        # Caching one per parameter would retain a full extra model between steps.
        scratch = torch.empty_like(local_moment)
        if self._effective_input_policy() == "error":
            # Strict preflight already validated the whole step before mutation.
            # Keep a private copy: Nesterov overwrites it in place.
            scratch.copy_(local_grad)
        else:
            finite_gradient(
                local_grad,
                local_moment,
                scratch,
                self._input_counter(local_moment),
                substitute_momentum=self.nonfinite_input_policy == "repair",
            )
        if _is_dtensor(moment):
            return DTensor.from_local(
                scratch,
                moment.device_mesh,
                moment.placements,
                run_check=False,
                shape=moment.shape,
                stride=moment.stride(),
            )
        if is_ragged(moment):
            return _wrap_ragged_local(scratch, moment)
        return scratch

    def _effective_input_policy(self) -> str:
        if self.nonfinite_input_policy == "error" or (
            self.nonfinite_input_policy == "inherit"
            and self.nonfinite_policy == "raise"
        ):
            return "error"
        return "repair" if self.nonfinite_input_policy == "repair" else "sanitize"

    def _local_nonfinite_input_counts(self) -> torch.Tensor:
        """Read-only local scan; distributed preflight consumes the device counters."""
        first = next((p for g in self.param_groups for p in g["params"]), None)
        device = _to_local(first).device if first is not None else torch.device("cpu")
        if self._strict_input_counts is None:
            self._strict_input_counts = torch.zeros(2, device=device, dtype=torch.long)
        counts = self._strict_input_counts
        counts.zero_()
        gradients = []
        moments = []
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    gradients.append(_to_local(param.grad))
                for value in self.state.get(param, {}).values():
                    if isinstance(value, torch.Tensor):
                        moments.append(_to_local(value))
        moments.extend(self._resident_normuon.values())
        count_nonfinite_batch_(gradients, counts, 1)
        count_nonfinite_batch_(moments, counts, 0)
        return counts

    def _check_finite_inputs(self) -> None:
        """Strict mode checks all ranks before updating any parameter or state."""
        if self._effective_input_policy() != "error":
            return
        counts = self._local_nonfinite_input_counts()
        group = self._collective_group()
        if group is not None:
            dist.all_reduce(counts, group=group)
        state_count, gradient_count = counts.tolist()
        if state_count or gradient_count:
            raise FloatingPointError(
                f"Muon nonfinite inputs: state={state_count}, gradient={gradient_count}"
            )

    def _consume_nonfinite(self) -> list[int]:
        """Reduce, read and reset the per-FQN tripwire counters.

        This tripwire reads counters once per check, rather
        than once per parameter. The reduction matters as much as the read: without
        it, one rank would see a blowup its peers do not, and a raise on that rank
        alone leaves everyone else parked in a collective until the NCCL watchdog
        fires. Reduced over the routing group -- the set of ranks definitionally in
        lockstep with this optimizer instance -- so every rank reaches the same verdict
        on the same step.

        Without routing there is no such group and each rank decides alone. That is
        still strictly better than not looking: the process exits and the launcher
        tears the job down, rather than the run continuing on corrupt weights.
        """
        if self._nonfinite_counters is None:
            # Allocated here rather than only in _apply_update so the reduction below
            # is unconditional: a rank that applied no update this step must still
            # reach the same collective as its peers.
            first = next((p for g in self.param_groups for p in g["params"]), None)
            if first is None:
                return [0] * len(self._tripwire_fqns)
            self._input_counter(_to_local(first))
        counts = self._nonfinite_counters
        assert counts is not None
        group = self._collective_group()
        if group is not None:
            dist.all_reduce(counts, group=group)
        totals = counts.tolist()
        counts.zero_()
        out = totals[:-2]
        state_count, gradient_count = totals[-2:]
        if (state_count or gradient_count) and (
            self.nonfinite_input_policy == "repair" or self.nonfinite_policy == "warn"
        ):
            logger.warning(
                "[Muon] repaired %d nonfinite state entries and substituted %d "
                "nonfinite gradient entries",
                state_count,
                gradient_count,
            )
        return out

    def _react_to_nonfinite(self, counts: list[int], step: int) -> None:
        """Apply ``nonfinite_policy`` to counts already reduced by _consume_nonfinite."""
        total = sum(counts)
        if not total:
            return
        for i, n in enumerate(counts):
            self._nonfinite_since_flush[i] += n
        if self.nonfinite_policy == "zero":
            return
        worst = sorted(
            ((n, self._tripwire_fqns[i]) for i, n in enumerate(counts) if n),
            reverse=True,
        )
        detail = ", ".join(f"{fqn} ({n})" for n, fqn in worst[:5])
        if len(worst) > 5:
            detail += f", and {len(worst) - 5} more"
        message = (
            f"[Muon] step {step}: {total} non-finite entries in the parameter update: "
            f"{detail}. The update was zeroed, so the weights are intact, but the "
            "state that produced it is not."
        )
        if self.nonfinite_policy == "warn":
            logger.warning(message)
            return
        raise RuntimeError(
            message
            + "\n Set nonfinite_policy='warn' to log and continue, or 'zero' for the "
            "silent behaviour."
        )

    # ------------------------------------------------------------------ #
    def _validate_resume_state(self) -> None:
        """Check loaded history before updates or parameter-dependent collectives."""
        for idx, param in enumerate(self._param_of_index):
            state = self.state.get(param, {})
            if not state:
                continue
            name = self._fqns[idx]
            step = state.get("step")
            if type(step) is not int or step < 0:
                raise RuntimeError(
                    f"{name}: Muon checkpoint step must be a nonnegative integer"
                )
            moments = ("momentum",) if self._is_muon[idx] else ("exp_avg", "exp_avg_sq")
            for key in moments:
                value = state.get(key)
                if not isinstance(value, torch.Tensor):
                    raise RuntimeError(
                        f"{name}: Muon checkpoint requires tensor state {key}"
                    )
                if (
                    value.dtype != self._moment_dtype(idx)
                    or value.device != param.device
                ):
                    raise RuntimeError(
                        f"{name}: checkpoint {key} dtype and device must match optimizer state"
                    )
            variances: dict[str, tuple[int, ...]] = {}
            if (
                self.use_normuon
                and self._is_muon[idx]
                and idx not in self._joint_params
            ):
                variances["normuon_v"] = (
                    sum(
                        math.prod(shape)
                        for _, shape in self._normuon_layout(self._items_by_param[idx])
                    ),
                )
            if self.use_normuon:
                for item in self.selection.joint_items:
                    if item.param_idx != idx:
                        continue
                    key = f"joint_normuon_{self._joint_item_index[item.item_id]}"
                    # Older step-zero imports may still have a lazy joint shadow.
                    if step or key in state:
                        variances[key] = self._normuon_shape(item.block_shape)
            for key, shape in variances.items():
                value = state.get(key)
                if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                    raise RuntimeError(
                        f"{name}: checkpoint state layout changed: {key} must be a tensor with shape {shape}"
                    )
                if value.dtype != self.state_dtype or value.device != param.device:
                    raise RuntimeError(
                        f"{name}: checkpoint {key} dtype and device must match optimizer state"
                    )
                if is_ragged(value) or (
                    _is_dtensor(value)
                    and (
                        not (_is_dtensor(param) or is_ragged(param))
                        or value.device_mesh != param.device_mesh
                        or any(not isinstance(p, Replicate) for p in value.placements)
                        or tuple(_to_local(value).shape) != shape
                    )
                ):
                    raise RuntimeError(
                        f"{name}: checkpoint {key} must contain complete replicated statistics"
                    )
        try:
            self._validate_gradient_layouts()
        except ValueError as exc:
            raise RuntimeError(f"Invalid Muon checkpoint layout: {exc}") from exc

    def check_resume_compatibility(self) -> None:
        """Fail loudly when a resume changes what the NorMuon buffers mean.

        The second moments are per-block statistics, so changing head-split blocking
        silently changes the meaning of every slot and no bookkeeping recovers it.
        """
        migrations = []
        for idx, param in enumerate(self._param_of_index):
            state = self.state.get(param, {})
            name = self._fqns[idx]
            if not isinstance(state, dict):
                raise RuntimeError(
                    f"{name}: Muon checkpoint state must be a dictionary"
                )
            for key in ("muon_plan_hash", "muon_state_layout_hash", "head_split_hash"):
                if key in state and type(state[key]) is not int:
                    raise RuntimeError(f"{name}: checkpoint {key} must be an integer")
            expected_plan = self._plan_hash_by_param[idx]
            stored_plan = state.get("muon_plan_hash")
            stored_layout = state.get("muon_state_layout_hash")
            expected_layout = zlib.crc32(
                repr(
                    (self.use_normuon, self.normuon_row_only, str(self.state_dtype))
                ).encode()
            )
            if (
                self._is_muon[idx]
                and stored_layout is not None
                and int(stored_layout) != expected_layout
            ):
                raise RuntimeError(
                    "Muon state layout changed across a resume; optimizer state cannot be reinterpreted"
                )
            legacy_match = (
                stored_plan == self._legacy_plan_hash_by_param[idx]
                and self._legacy_plan_hash_by_param[idx] is not None
            )
            v2_match = stored_plan == self._v2_plan_hash_by_param[idx]
            legacy_raw = (
                stored_plan is None
                and self._legacy_raw_plan
                and (not self._is_muon[idx] or "muon_state_layout_hash" in state)
            )
            if (
                self.use_normuon
                and self._is_muon[idx]
                and idx not in self._joint_params
            ):
                legacy_match = (
                    legacy_match
                    and state.get("head_split_hash") == self._legacy_head_split_hash
                )
                legacy_raw = (
                    legacy_raw
                    and state.get("head_split_hash") == self._legacy_head_split_hash
                )
            if (
                expected_plan is not None
                and state
                and stored_plan is None
                and not legacy_raw
            ):
                raise RuntimeError(
                    "Muon checkpoint lacks a module-plan signature; legacy optimizer "
                    "state requires explicit migration or fresh optimizer state"
                )
            if (
                expected_plan is not None
                and state
                and stored_plan != expected_plan
                and not (legacy_match or legacy_raw or v2_match)
            ):
                raise RuntimeError(
                    "Muon module plan changed across a resume (including parameter identity "
                    "and NorMuon state layout); "
                    "optimizer state cannot be reinterpreted"
                )
            if state and stored_plan != expected_plan:
                migrations.append((idx, state))
            if self._is_muon[idx] and state:
                stored_layout = state.get("muon_state_layout_hash")
                expected_layout = zlib.crc32(
                    repr(
                        (self.use_normuon, self.normuon_row_only, str(self.state_dtype))
                    ).encode()
                )
                if stored_layout is None and expected_plan is None and self.use_normuon:
                    raise RuntimeError(
                        "Raw Muon checkpoint lacks a NorMuon state-layout signature; "
                        "legacy optimizer state requires explicit migration or fresh "
                        "optimizer state"
                    )
                if stored_layout is not None and int(stored_layout) != expected_layout:
                    raise RuntimeError(
                        "Muon state layout changed across a resume (use_normuon, "
                        "normuon_row_only, or state_dtype); optimizer state cannot "
                        "be reinterpreted"
                    )
        self._validate_resume_state()
        # Only commit metadata migration after every parameter has been validated.
        for idx, state in migrations:
            state["muon_plan_hash"] = self._plan_hash_by_param[idx]
            if "head_split_hash" in state:
                state["head_split_hash"] = self._head_split_hash
