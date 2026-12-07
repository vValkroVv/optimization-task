# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import TypeAlias, TypeGuard

import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Placement, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from torchtitan.components._lm_head_observation import select_head_observation
from torchtitan.config import CompileConfig, Configurable
from torchtitan.config.schema.components.loss import (
    BaseLossConfig,
    ChunkedCELossConfig,
    CrossEntropyLossConfig,
    MSELossConfig,
    MTPLossConfig,
)
from torchtitan.config.schema.protocols.types import MeshAxisName
from torchtitan.distributed._lm_head_hooks import (
    bind_fsdp2_head_hooks,
    head_can_defer_softcap,
    head_has_non_native_forward_pre_hooks,
)
from torchtitan.distributed.fsdp import (
    deferred_head_groups,
    get_fsdp_param_groups,
    shares_fsdp_group_outside_head,
)
from torchtitan.ops.cuda_ce import (
    cuda_ce,
    cuda_ce_supported,
    cuda_ce_tp,
    prepare_cuda_ce,
)
from torchtitan.tools.logging import logger
from torchtitan.models.common.aux_loss_math import vocabulary_z_loss_per_token
from torchtitan.models.common.regularization import apply_softcap
from torchtitan.protocols.batch import BatchMetadata
from torchtitan.protocols.sharding import resolve_placement

# PyTorch's default ignore index for cross-entropy loss
IGNORE_INDEX = -100

LossFunction: TypeAlias = Callable[..., torch.Tensor]


def cross_entropy_loss(
    pred: torch.Tensor,
    labels: torch.Tensor,
    valid_target_counts: torch.Tensor,
    z_loss_eps: float = 0.0,
) -> torch.Tensor:
    """Sum row-normalized CE using pre-shift target counts or shifted MTP counts."""
    logits = pred.float()
    token_losses = _cross_entropy_per_token(logits, labels)
    if z_loss_eps != 0.0:
        z_targets = labels
        if _is_tp_vocab_shard(logits) and not isinstance(labels, DTensor):
            z_targets = DTensor.from_local(
                labels, logits.device_mesh, (Replicate(),), run_check=False
            )
        token_losses = token_losses + z_loss_eps * vocabulary_z_loss_per_token(
            logits, z_targets, ignore_index=IGNORE_INDEX
        )
    if (
        _is_tp_vocab_shard(logits)
        and isinstance(token_losses, DTensor)
        and not isinstance(valid_target_counts, DTensor)
    ):
        # Vocabulary reduction replicated the token losses. Weigh each local
        # batch as usual while preserving that placement in CE backward.
        token_losses = token_losses.to_local(grad_placements=(Replicate(),))
    return _sum_row_normalized_losses(token_losses, valid_target_counts)


def _cross_entropy_per_token(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(
        logits.flatten(0, 1),
        labels.flatten(0, 1),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).view_as(labels)


def _sum_row_normalized_losses(
    token_losses: torch.Tensor, valid_target_counts: torch.Tensor
) -> torch.Tensor:
    return (token_losses.sum(dim=-1) / valid_target_counts.clamp_min(1)).sum()


def _ce_gradient_scales(
    valid_target_counts: torch.Tensor, scale: float, mtp_weights: tuple[float, ...]
) -> torch.Tensor:
    counts = valid_target_counts.clamp_min(1).float()
    numerator = counts.new_full((), scale)
    if not mtp_weights:
        return numerator / counts

    # MTPLoss folds heads into the batch axis, with the main rows first.
    main_counts, *mtp_counts = counts.unflatten(0, (len(mtp_weights) + 1, -1)).unbind()
    return torch.cat(
        [numerator / main_counts]
        + [
            numerator * weight / head_counts
            for weight, head_counts in zip(mtp_weights, mtp_counts, strict=True)
        ]
    )


def unpack_language_targets(
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Decode aligned labels, optional packed positions, and raw row counts."""
    if labels.ndim == 3:
        if labels.shape[1] not in (2, 3):
            raise ValueError("Language targets must have two or three dense planes")
        positions = labels[:, 2] if labels.shape[1] == 3 else None
        return labels[:, 0], positions, labels[:, 1, 0]
    return labels, None, None


def _row_counts(labels: torch.Tensor) -> torch.Tensor:
    """Count aligned valid targets per row."""
    return (labels != IGNORE_INDEX).sum(dim=-1)


def _mse_loss(pred: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """MSE loss with sum reduction for Transformer models training."""
    return torch.nn.functional.mse_loss(
        pred.float(), labels.float().detach(), reduction="sum"
    )


class BaseLoss(ABC, Configurable):
    """Abstract base class for all loss functions.

    Returns the raw ``fn`` value; callers own any outer normalization.
    Language losses average local rows, then apply the executor's scale.
    Subclasses must implement ``__init__``, call this one first and set
    ``self.fn``.
    """

    fn: LossFunction

    component_name: str = "loss_ce"
    _components: dict[str, torch.Tensor]

    Config: TypeAlias = BaseLossConfig

    @abstractmethod
    def __init__(
        self, config: Config, *, compile_config: CompileConfig | None = None
    ) -> None:
        del config, compile_config
        self.reset_components()
        self._final_hidden_z_loss_provider: Callable[[], torch.Tensor] | None = None
        self._in_metadata_probe = False
        self.execution_scale = 1.0

    def _maybe_compile(self, compile_config: CompileConfig | None) -> None:
        if (
            compile_config is not None
            and compile_config.enable
            and "loss" in compile_config.components
        ):
            logger.info("Compiling the loss function with torch.compile")
            self.fn = torch.compile(self.fn, backend=compile_config.backend)

    def pack_targets(
        self,
        labels: torch.Tensor,
        positions: torch.Tensor | None = None,
        *,
        pre_shift_target_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fold what this loss needs out of the batch into ``labels``.

        A pipeline schedule microbatches the target tensor and nothing else.
        """
        del pre_shift_target_counts, positions
        return labels

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        *,
        batch_metadata: BatchMetadata | None = None,
    ) -> torch.Tensor:
        self._begin_call()
        loss = self.fn(pred, labels)
        self.add_component(self.component_name, loss.detach())
        return self._finish_call(loss)

    def _begin_call(self) -> None:
        """Open a slot for this call's components.

        Per call, not summed on the spot, because not every call to the loss is
        a microbatch: on its first ``schedule.step`` the pipeline runs the loss
        once more on the last stage to learn the gradient shapes, and that
        value never enters the schedule's ``losses``. Keeping calls apart is
        what lets ``keep_microbatches`` drop the probe.
        """
        self._calls.append({})

    def bind_final_hidden_z_loss(
        self, provider: Callable[[], torch.Tensor] | None
    ) -> None:
        """Bind the model's local final-hidden penalty, already execution-scaled."""
        self._final_hidden_z_loss_provider = provider

    def _finish_call(self, loss: torch.Tensor) -> torch.Tensor:
        """Close the current call, stamped with the identity of its return.

        The stamp is what ``keep_microbatches`` matches against the schedule's
        ``losses``. Closing also separates calls for losses that never open a
        slot themselves: ``add_component`` folds into the last slot only while
        it is unfinished, so the next call starts a fresh one. A weak
        reference, twice over: a strong one would keep every microbatch's
        autograd graph alive until reset on the non-PP path, and a bare
        ``id()`` could alias a freed probe tensor's address with a later real
        loss.
        """
        if len(self._calls) <= len(self._call_outputs):
            self._begin_call()  # a call that recorded no components still counts
        if (
            self._final_hidden_z_loss_provider is not None
            and not self._in_metadata_probe
        ):
            penalty = self._final_hidden_z_loss_provider()
            loss = loss + penalty
            self.add_component(self.component_name, penalty.detach())
        self._call_outputs.append(weakref.ref(loss))
        return loss

    def declared_components(self) -> tuple[str, ...]:
        """The component names this loss can produce, in a fixed order.

        Declared and not discovered because the reduction is positional: under
        pipeline parallelism only the last stage ever calls the loss, so a
        vector built from what happened to accumulate would have a different
        length on every stage. ``AuxLossTracker`` lays out its slots by this.
        """
        return (self.component_name,)

    def add_component(self, name: str, value: torch.Tensor) -> None:
        # A new slot when there is none, or when the last one was already
        # closed by _finish_call: without this, a loss that does not call
        # _begin_call itself (ChunkedCELoss) folded every microbatch of the
        # step into one dict, and nothing could take the pipeline's shape
        # probe back out of it.
        if len(self._calls) <= len(self._call_outputs):
            self._begin_call()
        current = self._calls[-1]
        previous = current.get(name)
        current[name] = value if previous is None else previous + value

    def reset_components(self) -> None:
        """Start a new optimizer step's accounting. Called by the trainer."""
        self._calls: list[dict[str, torch.Tensor]] = []
        self._call_outputs: list[weakref.ref] = []
        self._committed_calls = 0

    def keep_microbatches(self, losses: list[torch.Tensor]) -> None:
        """Keep only the calls whose return entered the schedule's ``losses``.

        The pipeline's first ``schedule.step`` runs the loss once more for
        gradient-shape metadata, and WHERE that call lands among the real
        microbatches depends on the torch release — currently after the first
        forward, so trimming by count from either end keeps the probe and
        drops a real microbatch. Membership in ``losses`` (the very tensors
        the schedule collected) is the release-independent test. Calls kept by
        a previous invocation are behind the watermark and stay: the trainer
        calls this once per ``schedule.step`` under gradient accumulation.
        """
        wanted = {id(loss) for loss in losses}
        mark = self._committed_calls
        calls = self._calls
        outputs = self._call_outputs
        # The schedule's losses are alive here, so a live weakref compares by
        # real identity; the probe's tensor is dead by now and its ref
        # resolves to None instead of a reused address.
        kept = [
            (call, out)
            for call, out in zip(calls[mark:], outputs[mark:])
            if (target := out()) is not None and id(target) in wanted
        ]
        if len(kept) != len(losses):
            raise RuntimeError(
                f"loss bookkeeping out of sync: the schedule returned "
                f"{len(losses)} microbatch losses but {len(kept)} of the "
                f"{len(calls) - mark} loss calls since the last step match "
                "them; components would be wrong."
            )
        self._calls = calls[:mark] + [call for call, _ in kept]
        self._call_outputs = outputs[:mark] + [out for _, out in kept]
        self._committed_calls = len(self._calls)

    @contextmanager
    def metadata_probe(self) -> Iterator[None]:
        """Mark calls used only to infer pipeline gradient shapes."""
        previous = self._in_metadata_probe
        self._in_metadata_probe = True
        try:
            yield
        finally:
            self._in_metadata_probe = previous

    def components(self) -> dict[str, torch.Tensor]:
        """Terms accumulated since the last reset. Must sum to the total loss."""
        totals: dict[str, torch.Tensor] = {}
        for call in self._calls:
            for name, value in call.items():
                previous = totals.get(name)
                totals[name] = value if previous is None else previous + value
        return totals


class CrossEntropyLoss(BaseLoss):
    """Row-averaged CE for aligned targets with optional pre-shift target counts."""

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = CrossEntropyLossConfig

    def __init__(self, config: Config, *, compile_config: CompileConfig | None = None):
        super().__init__(config, compile_config=compile_config)
        self.fn: LossFunction = (
            cross_entropy_loss
            if config.z_loss_eps == 0.0
            else partial(cross_entropy_loss, z_loss_eps=config.z_loss_eps)
        )
        self._maybe_compile(compile_config)

    def _normalization(self, labels, raw_counts):
        if self._in_metadata_probe:
            return labels.new_ones((labels.shape[0],))
        return raw_counts if raw_counts is not None else _row_counts(labels)

    def pack_targets(
        self,
        labels: torch.Tensor,
        positions: torch.Tensor | None = None,
        *,
        pre_shift_target_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Keep row loss metadata in the target tensor across microbatching."""
        if pre_shift_target_counts is None:
            if positions is not None:
                raise ValueError("Packed positions require pre_shift_target_counts")
            return labels
        count_plane = (
            pre_shift_target_counts.to(labels.dtype).unsqueeze(-1).expand_as(labels)
        )
        planes = (labels, count_plane)
        if positions is not None:
            planes += (positions.to(labels.dtype),)
        return torch.stack(planes, dim=1)

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        *,
        batch_metadata: BatchMetadata | None = None,
    ) -> torch.Tensor:
        self._begin_call()
        labels, _, pre_shift_target_counts = unpack_language_targets(labels)
        if batch_metadata is not None:
            pre_shift_target_counts = batch_metadata.pre_shift_target_counts
        counts = self._normalization(labels, pre_shift_target_counts)
        loss = self.fn(pred, labels, counts)
        loss = loss * (self.execution_scale / labels.shape[0])
        self.add_component(self.component_name, loss.detach())
        return self._finish_call(loss)


class MSELoss(BaseLoss):
    """Sum-reduction MSE; callers normalize by element count when needed."""

    component_name = "mse"

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = MSELossConfig

    def __init__(self, config: Config, *, compile_config: CompileConfig | None = None):
        super().__init__(config, compile_config=compile_config)
        self.fn: LossFunction = _mse_loss
        self._maybe_compile(compile_config)


class GradAccumulator:
    """Accumulates chunk gradients into a pre-allocated buffer.

    Instead of collecting chunk gradients in a list and concatenating at the end,
    this uses a pre-allocated buffer with in-place copies for better memory efficiency.

    Args:
        reference: Reference tensor for shape, device, and DTensor-ness. If a
            DTensor, only its device mesh is reused; the placement of the
            returned DTensor is taken from the first added chunk (see add()),
            not from this reference, so the buffer is labeled with the actual
            gradient placement (e.g. Partial(sum) on the TP axis when the
            forward used a Replicate input with a Shard(0) weight, as in
            ColwiseParallel lm_head) rather than the activation placement.
        num_chunks: Number of chunks that will be added.
        seq_dim: The sequence dimension along which chunks are accumulated.
        dtype: Dtype for the buffer.

    Usage:
        accumulator = GradAccumulator(hidden_states, num_chunks=4, dtype=torch.float32)
        for chunk_grad in chunk_grads:
            accumulator.add(chunk_grad)
        full_grad = accumulator.result()
    """

    def __init__(
        self,
        reference: torch.Tensor,
        *,
        num_chunks: int,
        seq_dim: int = 1,
        dtype: torch.dtype,
        chunk_placements: tuple[Placement, ...] | None = None,
    ):
        from torch.distributed.device_mesh import DeviceMesh

        self.num_chunks = num_chunks
        self.seq_dim = seq_dim
        self._next_idx = 0
        self._next_offset = 0
        self._device_mesh: DeviceMesh | None = None
        # Captured from the first added chunk; see __init__ docstring.
        self._placements: tuple[Placement, ...] | None = None

        if isinstance(reference, DTensor):
            self._device_mesh = reference.device_mesh
            if (
                chunk_placements is not None
                and chunk_placements != reference.placements
            ):
                # Splitting sequence-sharded hidden states gathers them first.
                # Size the accumulator for those chunks without another gather.
                local_shape, _ = compute_local_shape_and_global_offset(
                    reference.shape, reference.device_mesh, chunk_placements
                )
                self._buffer = torch.zeros(
                    local_shape, dtype=dtype, device=reference.device
                )
                return
            local = reference.to_local()
        else:
            local = reference

        self._buffer = torch.zeros_like(local, dtype=dtype)

    def add(self, chunk_grad: torch.Tensor) -> None:
        """Add the next chunk gradient sequentially.

        Chunks must be added in order (0, 1, 2, ..., num_chunks - 1).
        """
        from torch.distributed.tensor import DTensor

        if self._next_idx >= self.num_chunks:
            raise ValueError(f"Already added {self.num_chunks} chunks, cannot add more")

        if isinstance(chunk_grad, DTensor):
            if self._placements is None:
                self._placements = chunk_grad.placements
            elif chunk_grad.placements != self._placements:
                # All chunks come from the same op chain and must share a
                # placement. Otherwise the buffer mixes frames and result()
                # would mislabel them.
                raise ValueError(
                    f"chunk_grad placement {chunk_grad.placements} does not "
                    f"match first chunk's placement {self._placements}"
                )
            chunk_grad = chunk_grad.to_local()
        elif self._placements is not None:
            # Earlier chunks were DTensor but this one is a plain tensor;
            # mixing the two would silently drop the implied reduction.
            raise ValueError(
                "chunk_grad is a plain tensor but earlier chunks were "
                f"DTensor with placement {self._placements}"
            )

        if chunk_grad.dtype != self._buffer.dtype:
            chunk_grad = chunk_grad.to(self._buffer.dtype)

        chunk_seq_len = chunk_grad.shape[self.seq_dim]
        start = self._next_offset
        end = start + chunk_seq_len

        slices = [slice(None)] * self._buffer.ndim
        slices[self.seq_dim] = slice(start, end)
        self._buffer[tuple(slices)] = chunk_grad

        self._next_offset = end
        self._next_idx += 1

    def result(self) -> torch.Tensor:
        """Return the accumulated gradient tensor, wrapped as DTensor if needed.

        When the chunks were Partial(sum), the returned DTensor is also
        Partial(sum); autograd performs the implied reduction once when this
        gradient lands on the decoder-side leaf.
        """
        from torch.distributed.tensor import DTensor

        if self._device_mesh is not None:
            if self._placements is None:
                raise ValueError(
                    "No DTensor chunk was added; cannot wrap the buffer as "
                    "DTensor without a known placement. Either pass DTensor "
                    "chunks to add(), or use a plain reference tensor."
                )
            return DTensor.from_local(
                self._buffer,
                device_mesh=self._device_mesh,
                placements=self._placements,
            )
        return self._buffer


def _is_plain_fsdp(module: nn.Module) -> bool:
    """Torch FSDP2, excluding the gfsdp backend: GFSDPModule subclasses
    FSDPModule on purpose, and its buffer lifecycle must stay untouched by
    the head-reduction coalescing below."""
    from torchtitan.distributed.gfsdp import GFSDPModule

    return isinstance(module, FSDPModule) and not isinstance(module, GFSDPModule)


def _head_has_parameter_hooks(head: nn.Module) -> bool:
    # Arbitrary parameter hooks can install module observers during the first
    # backward. Use native projection and CE for the entire multi-chunk call.
    parameters = list(head.parameters(recurse=False))
    if isinstance(head, FSDPModule):
        parameters.extend(
            getattr(param, "unsharded_param", None)
            for group in get_fsdp_param_groups(head, initialize=False)
            for param in group.fsdp_params
        )
    return any(
        param is not None
        and (param._backward_hooks or param._post_accumulate_grad_hooks)
        for param in parameters
    )


def _is_tp_vocab_shard(logits: torch.Tensor) -> TypeGuard[DTensor]:
    return (
        isinstance(logits, DTensor)
        and logits.device_mesh.mesh_dim_names == (MeshAxisName.TP,)
        and logits.placements in ((Shard(-1),), (Shard(logits.ndim - 1),))
    )


def _head_uses_vocab_parallel(head: nn.Module) -> bool:
    contract = getattr(head, "_parallelized_forward_contract", None)
    sharding = getattr(head, "_sharding_config", None)
    if contract is None or sharding is None or sharding.out_dst_shardings is None:
        return False
    parallel_dims = contract[2]
    placement = sharding.out_dst_shardings.get(MeshAxisName.TP)
    vocab = getattr(head, "out_features", 0)
    tp = parallel_dims.tp
    # torch.chunk uses ceil(V / TP) rows. All participating shards must be nonempty.
    return (
        parallel_dims.tp_enabled
        and placement is not None
        and resolve_placement(placement) == Shard(-1)
        and vocab > (tp - 1) * ((vocab + tp - 1) // tp)
    )


def _consume_tp_vocab_ce(
    logits: DTensor,
    labels: torch.Tensor,
    scales: torch.Tensor,
    softcap: float,
    num_heads: int,
) -> tuple[DTensor, torch.Tensor] | None:
    if not _is_tp_vocab_shard(logits):
        return None
    with torch.no_grad():
        local = logits.to_local(grad_placements=logits.placements)
    if not cuda_ce_supported(local, labels):
        return None
    local_shape, offsets = compute_local_shape_and_global_offset(
        logits.shape, logits.device_mesh, logits.placements
    )
    if local.shape != local_shape:
        return None

    # Keep one CE call per head so the collectives match MTPLoss's reference.
    local = local.detach()
    losses = tuple(
        cuda_ce_tp(
            head_logits,
            head_labels,
            head_scales,
            softcap,
            vocab_start=offsets[-1],
            global_vocab=logits.shape[-1],
            group=(logits.device_mesh, 0),
        )
        for head_logits, head_labels, head_scales in zip(
            local.chunk(num_heads, dim=0),
            labels.chunk(num_heads, dim=0),
            scales.chunk(num_heads),
            strict=True,
        )
    )
    grad = DTensor.from_local(
        local,
        logits.device_mesh,
        logits.placements,
        run_check=False,
        shape=logits.shape,
        stride=logits.stride(),
    )
    return grad, losses[0] if num_heads == 1 else torch.cat(losses)


class ChunkedCELoss(CrossEntropyLoss):
    """Chunked cross-entropy loss that splits the sequence dimension to reduce peak memory.

    Instead of materializing the full [B, L, V] logits tensor at once, this splits
    the hidden states into N chunks along the sequence dimension and computes
    lm_head + cross_entropy_loss on each chunk sequentially. This reduces peak memory
    from O(B*L*V) to O(B*L/N*V).

    The flow:
    1. Model forward with _skip_lm_head=True to get hidden states [B, L, D]
    2. Detach hidden states at the boundary
    3. Split detached hidden states into N chunks along seq dim
    4. Disable FSDP reshard on lm_head to keep weight unsharded across chunks
    5. For each chunk: lm_head(chunk) -> ce_loss -> backward()
    6. Assemble chunk gradients into a full gradient [B, L, D] via GradAccumulator
    7. Backward through the decoder via hidden_states.backward(accumulated_grad)

    FSDP2 composability:
        The lm_head's FSDP reshard-after-forward and reshard-after-backward are
        temporarily disabled during the chunked loop so that the weight stays
        unsharded across all chunks (avoiding repeated all-gathers). Reduce-scatter
        fires on the final chunk with the caller reduction policy restored.
        Groups shared with decoder modules reshard after decoder backward.

    Compile: ce_loss can be compiled independently; lm_head is not compiled.
    """

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = ChunkedCELossConfig

    def __init__(
        self,
        config: Config,
        *,
        compile_config: CompileConfig | None = None,
    ):
        super().__init__(config, compile_config=compile_config)
        self.num_chunks = config.num_chunks
        self._use_cuda_ce = config.use_cuda_ce
        self._cuda_ce_direct_dw = config.cuda_ce_direct_dw
        self._cuda_ce_has_vocab_z_loss = config.z_loss_eps != 0.0
        self._cuda_ce_logged = False
        self._cuda_ce_fallback_logged = False
        self._ce_gradient_scales = _ce_gradient_scales
        self._reduce_cuda_ce = _sum_row_normalized_losses
        if (
            self._use_cuda_ce
            and compile_config is not None
            and compile_config.enable
            and "loss" in compile_config.components
        ):
            self._ce_gradient_scales = torch.compile(
                _ce_gradient_scales, backend=compile_config.backend
            )
            self._reduce_cuda_ce = torch.compile(
                _sum_row_normalized_losses, backend=compile_config.backend
            )
        self.lm_head: nn.Module | None = None
        # set by the trainer; only real PP losses use it (probes stay synced)
        self.is_last_accumulation_step = True
        self._head_has_own_fsdp_group = False

    def set_lm_head(self, lm_head: nn.Module) -> None:
        """Set the lm_head module. Must be called before the first __call__."""
        self.lm_head = lm_head
        if _is_plain_fsdp(lm_head):
            # available before lazy init; tied embeddings share the head's group
            self._head_has_own_fsdp_group = lm_head._get_fsdp_state()._modules == (
                lm_head,
            )
            if self._head_has_own_fsdp_group:
                # pipeline_grad_reduce must not drain the loss-deferred partial
                lm_head._loss_managed_grad_reduce = True
            else:
                bind_fsdp2_head_hooks(lm_head)
                logger.warning(
                    "Chunked loss head shares its FSDP group with other modules; "
                    "keeping per-microbatch all-reduce synchronization."
                )
        if isinstance(lm_head, FSDPModule):
            # A shared HSDP group receives partial backwards from head chunks.
            # Keep reduce-scatter layout stable when decoder parameters are unused.
            for group in get_fsdp_param_groups(lm_head, initialize=False):
                if (
                    hasattr(group, "reduce_scatter_unused_params")
                    and getattr(group.mesh_info, "replicate_process_group", None)
                    is not None
                    and shares_fsdp_group_outside_head(group, lm_head)
                ):
                    group.reduce_scatter_unused_params = True

    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        *,
        sync_all_reduce: bool = True,
        batch_metadata: BatchMetadata | None = None,
    ) -> torch.Tensor:
        """Project dense chunks, then graft their accumulated gradient to the decoder."""
        shape_probe = self._in_metadata_probe
        labels, _, pre_shift_target_counts = unpack_language_targets(labels)
        if batch_metadata is not None:
            pre_shift_target_counts = batch_metadata.pre_shift_target_counts
        counts = self._normalization(labels, pre_shift_target_counts)
        total_loss, accumulated_grad = self._chunked_loss_and_grad(
            pred,
            labels,
            component=self.component_name,
            shape_probe=shape_probe,
            valid_target_counts=counts,
            batch_metadata=batch_metadata,
            sync_all_reduce=sync_all_reduce,
        )
        if accumulated_grad is None:
            return self._finish_call(total_loss)
        return self._finish_call(self._finish(pred, accumulated_grad, total_loss))

    def _chunked_loss_and_grad(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        *,
        num_heads: int = 1,
        mtp_weights: tuple[float, ...] = (),
        component: str | None = None,
        argmax_sink: list[torch.Tensor] | None = None,
        shape_probe: bool = False,
        valid_target_counts: torch.Tensor,
        batch_metadata: BatchMetadata | None = None,
        sync_all_reduce: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run chunked ``lm_head`` + cross-entropy over the sequence.

        Returns ``(total_loss, grad w.r.t. hidden_states)``, the gradient
        ``None`` in validation. ``num_heads`` are the heads ``MTPLoss`` folded
        into the batch axis, split back out in ``_chunk_loss``; ``component``
        names the metrics term, ``None`` leaving that to the caller. CE divisors
        can differ from hidden-loss metadata for folded MTP batches. For a
        torch-FSDP head in its own group, ``sync_all_reduce=False`` defers
        the HSDP replica all-reduce across gradient-accumulation steps.
        """
        num_chunks = self.num_chunks
        lm_head = self.lm_head
        assert lm_head is not None, "Set lm_head before calling ChunkedCELoss"
        fsdp_head = lm_head if isinstance(lm_head, FSDPModule) else None
        plain_fsdp = fsdp_head is not None and _is_plain_fsdp(lm_head)
        if not self._head_has_own_fsdp_group:
            sync_all_reduce = True

        # A frozen decoder can still train the head; no_grad remains evaluation.
        needs_input_grad = torch.is_grad_enabled() and hidden_states.requires_grad
        requires_grad = needs_input_grad or (
            torch.is_grad_enabled()
            and not shape_probe
            and lm_head.training
            and any(p.requires_grad for p in lm_head.parameters())
        )

        def _chunk(t):
            return tuple(c.contiguous() for c in torch.chunk(t, num_chunks, dim=1))

        # ``detach`` + ``requires_grad_`` makes each chunk a leaf so it
        # accumulates ``.grad`` for ``GradAccumulator``.
        h_chunks = [
            c.detach().requires_grad_(needs_input_grad) for c in _chunk(hidden_states)
        ]
        label_chunks = list(_chunk(labels))

        optimize_head = self._use_cuda_ce and requires_grad and not shape_probe
        vocab_parallel = optimize_head and _head_uses_vocab_parallel(lm_head)
        # Chunk gradients occupy disjoint sequence slices. For a BF16 local
        # tensor the FP32 round trip only widens values that are already BF16.
        buffer_dtype = (
            torch.bfloat16
            if optimize_head
            and not vocab_parallel
            and hidden_states.dtype == torch.bfloat16
            and not isinstance(hidden_states, DTensor)
            else torch.float32
        )
        grad_accumulator = (
            GradAccumulator(
                hidden_states,
                num_chunks=num_chunks,
                dtype=buffer_dtype,
                chunk_placements=h_chunks[0].placements
                if isinstance(h_chunks[0], DTensor)
                else None,
            )
            if needs_input_grad
            else None
        )

        total_loss = hidden_states.new_zeros((), dtype=torch.float32)

        observation = None
        ce_scales = None
        softcap = 0.0
        if (
            optimize_head
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and (vocab_parallel or not isinstance(hidden_states, DTensor))
            and not self._cuda_ce_has_vocab_z_loss
            and argmax_sink is None
            and num_heads == len(mtp_weights) + 1
            and labels.dtype == torch.int64
        ):
            from torchtitan.distributed.gfsdp._direct_head_dw import (
                has_native_head_forward,
            )
            from torchtitan.models.common.embeddings.token_debeddings import Unembedding
            from torchtitan.models.common.nn_modules import Linear

            head_type = getattr(type(lm_head), "_gfsdp_orig_cls", type(lm_head))
            if plain_fsdp:
                from torch.distributed.fsdp._fully_shard._fully_shard import (
                    get_cls_to_fsdp_cls,
                )

                wrapper_types = get_cls_to_fsdp_cls()
                for stock_type in (Unembedding, Linear):
                    if head_type is wrapper_types.get(stock_type):
                        head_type = stock_type
                        break
            if head_type is Unembedding:
                assert isinstance(lm_head, Unembedding)
                softcap = lm_head.logit_softcap
            fp32 = torch.finfo(torch.float32)
            if (
                head_type in (Linear, Unembedding)
                and has_native_head_forward(
                    lm_head, head_type, allow_pp=True, allow_tp=vocab_parallel
                )
                and (len(label_chunks) == 1 or not _head_has_parameter_hooks(lm_head))
                and not head_has_non_native_forward_pre_hooks(
                    lm_head, allow_hidden_z_loss_input=softcap == 0.0
                )
                and torch.cuda.get_device_capability(hidden_states.device)[0] >= 9
                and (
                    softcap == 0.0
                    or (
                        fp32.tiny <= softcap <= 1.0 / fp32.tiny
                        and "hidden_z_loss"
                        not in getattr(lm_head, "_aux_loss_kinds", ())
                        and head_can_defer_softcap(lm_head, hidden_states.device)
                    )
                )
            ):
                main_batch = hidden_states.shape[0] // num_heads
                compatible, observation = select_head_observation(
                    lm_head,
                    main_batch,
                    allow_modelling=(
                        not vocab_parallel
                        and needs_input_grad
                        and type(hidden_states) is torch.Tensor
                        and type(labels) is torch.Tensor
                        and labels.device == hidden_states.device
                    ),
                )
                if compatible:
                    prepare_cuda_ce()
                    ce_scales = self._ce_gradient_scales(
                        valid_target_counts,
                        self.execution_scale / main_batch,
                        mtp_weights,
                    )

        # Keep the weight unsharded across chunks, coalesce the per-chunk grad
        # syncs into one reduce-scatter, and give back what the caller set.
        fsdp_state = None
        direct_dw = None
        was_last_backward = True
        was_auto_reshard: bool | None = False
        saved_groups = []
        if fsdp_head is not None:
            fsdp_state = fsdp_head._get_fsdp_state()
            was_last_backward = fsdp_state._state_ctx.is_last_backward
            was_auto_reshard = fsdp_state._auto_reshard_after_forward
            saved_groups = [
                (
                    group,
                    group.reduce_grads,
                    getattr(group, "all_reduce_grads", None),
                    group.reshard_after_backward,
                    group.post_forward_mesh_info,
                )
                for group in get_fsdp_param_groups(fsdp_head)
            ]
            if (
                optimize_head
                and self._cuda_ce_direct_dw
                and not plain_fsdp
                and sync_all_reduce
            ):
                from torchtitan.distributed.gfsdp._direct_head_dw import (
                    select_direct_head_dw,
                )

                direct_dw = select_direct_head_dw(
                    lm_head,
                    h_chunks,
                    observed=observation.hooks if observation is not None else ((), ()),
                    allow_tp=vocab_parallel and ce_scales is not None,
                )
        # Exceptions release borrowed weights now; success can defer to decoder.
        from torchtitan.models.common.regularization import hidden_loss_chunk

        row_token_counts = None
        if "hidden_z_loss" in getattr(lm_head, "_aux_loss_kinds", ()):
            physical = batch_metadata.token_mask if batch_metadata is not None else None
            row_token_counts = (
                physical.sum(dim=-1, dtype=torch.int64)
                if physical is not None
                else hidden_states.new_full(
                    (hidden_states.shape[0],), hidden_states.shape[1], dtype=torch.int64
                )
            )
        capture = (
            observation if observation is not None and observation.active else None
        )
        project = capture.project if capture is not None else lm_head
        consume = capture.consume if capture is not None else cuda_ce
        completed = False
        token_offset = 0
        try:
            if fsdp_head is not None:
                fsdp_head.set_reshard_after_forward(False)
                fsdp_head.set_reshard_after_backward(False)
                # Defer reduce-scatter without changing the HSDP all-reduce policy.
                for group, _, _, _, _ in saved_groups:
                    group.reduce_grads = False
                fsdp_head.set_is_last_backward(False)
            with capture or nullcontext(), direct_dw or nullcontext():
                last_idx = len(label_chunks) - 1
                for i, label_chunk in enumerate(label_chunks):
                    h_chunk = h_chunks[i]
                    if fsdp_head is not None and i == last_idx:
                        # One final reduce-scatter; shared norm/tied-embedding groups
                        # must keep gathered weights for the decoder backward.
                        for group, sync, all_reduce, backward, forward in saved_groups:
                            if (
                                requires_grad
                                and not shape_probe
                                and (sync or plain_fsdp)
                                and getattr(
                                    group, "reduce_scatter_unused_params", False
                                )
                            ):
                                # Chunk accumulation uses reduce_dtype; unused siblings
                                # must contribute zeros in that same dtype, not param_dtype.
                                for param in group.fsdp_params:
                                    if (
                                        param.reduce_dtype is not None
                                        and param.unsharded_param.requires_grad
                                        and param.unsharded_accumulated_grad is None
                                        and param.unsharded_param.grad is None
                                    ):
                                        param.unsharded_accumulated_grad = (
                                            torch.zeros_like(
                                                param.unsharded_param,
                                                dtype=param.reduce_dtype,
                                            )
                                        )
                            group.reduce_grads = sync or plain_fsdp
                            if all_reduce is not None:
                                group.all_reduce_grads = (
                                    sync_all_reduce if plain_fsdp else all_reduce
                                )
                            group.reshard_after_backward = backward and not (
                                hidden_states.requires_grad
                                and forward is None
                                and shares_fsdp_group_outside_head(group, fsdp_head)
                            )

                    token_end = token_offset + label_chunk.shape[1]
                    with hidden_loss_chunk(
                        lm_head,
                        token_start=token_offset,
                        token_end=token_end,
                        batch_metadata=batch_metadata,
                        row_token_counts=row_token_counts,
                    ):
                        projection_kwargs: dict[str, object] = {}
                        if direct_dw is not None:
                            projection_kwargs["direct_head_dw"] = direct_dw
                        native_tp_observation = vocab_parallel and capture is not None
                        raw_logits = (
                            ce_scales is not None
                            and softcap > 0.0
                            and not native_tp_observation
                        )
                        if raw_logits:
                            projection_kwargs["raw_logits"] = True
                        logits = project(h_chunk, **projection_kwargs)
                        if capture is not None and vocab_parallel:
                            # Keep the existing distributed top-k over public logits.
                            capture.capture_reference(logits)
                        dlogits = token_losses = None
                        if (
                            ce_scales is not None
                            and logits.requires_grad
                            and logits._base is None
                            and logits.shape[-1] == lm_head.out_features
                        ):
                            if vocab_parallel and isinstance(logits, DTensor):
                                result = _consume_tp_vocab_ce(
                                    logits,
                                    label_chunk,
                                    ce_scales,
                                    softcap if raw_logits else 0.0,
                                    num_heads,
                                )
                                if result is not None:
                                    dlogits, token_losses = result
                                    del result
                            elif cuda_ce_supported(logits, label_chunk):
                                dlogits = logits.detach()
                                token_losses = consume(
                                    dlogits, label_chunk, ce_scales, softcap
                                )
                        if token_losses is None:
                            dlogits = None
                            if raw_logits:
                                logits = apply_softcap(logits, softcap)
                            if capture is not None and not native_tp_observation:
                                capture.capture_reference(logits)
                            if optimize_head and not self._cuda_ce_fallback_logged:
                                logger.warning(
                                    "CUDA CE unavailable for this loss call; using reference CE"
                                )
                                self._cuda_ce_fallback_logged = True
                        elif not self._cuda_ce_logged:
                            logger.info("CUDA CE active (softcap=%g)", softcap)
                            self._cuda_ce_logged = True
                        chunk_loss = self._chunk_loss(
                            logits,
                            label_chunk,
                            num_heads=num_heads,
                            valid_target_counts=valid_target_counts,
                            token_losses=token_losses,
                        )
                        if argmax_sink is not None:
                            # Greedy predictions for the acceptance counters, taken from
                            # the logits this loop already materializes; cat over the
                            # sequence restores the full [B, S] argmax per head.
                            with torch.no_grad():
                                argmax_sink.append(logits.detach().argmax(dim=-1))

                        total_loss = total_loss + chunk_loss.detach()
                        if component is not None:
                            self.add_component(component, chunk_loss.detach())

                        if requires_grad and shape_probe:
                            # PP shape probe runs on garbage activations: take the grad
                            # w.r.t. the input only, so nothing lands in lm_head's grads.
                            (chunk_grad,) = torch.autograd.grad(chunk_loss, h_chunk)
                            assert grad_accumulator is not None
                            grad_accumulator.add(chunk_grad)
                        elif requires_grad:
                            if dlogits is None:
                                chunk_loss.backward()
                            elif plain_fsdp and i == last_idx:
                                from torchtitan.distributed._fsdp2_head_reduce import (
                                    reuse_head_reduce_scatter_input,
                                )

                                with reuse_head_reduce_scatter_input(
                                    lm_head, tuple(group for group, *_ in saved_groups)
                                ):
                                    logits.backward(dlogits)
                            else:
                                logits.backward(dlogits)
                            if grad_accumulator is not None:
                                assert h_chunk.grad is not None
                                grad_accumulator.add(h_chunk.grad)
                                h_chunk.grad = None
                        del dlogits, token_losses, logits, chunk_loss
                    token_offset = token_end
            completed = True
        finally:
            if fsdp_head is not None and fsdp_state is not None:
                fsdp_head.set_is_last_backward(was_last_backward)
                fsdp_state._auto_reshard_after_forward = was_auto_reshard
                for (
                    group,
                    sync,
                    all_reduce,
                    reshard_backward,
                    post_forward_mesh,
                ) in saved_groups:
                    group.reduce_grads = True if plain_fsdp else sync
                    if all_reduce is not None:
                        group.all_reduce_grads = (
                            sync_all_reduce if plain_fsdp else all_reduce
                        )
                    group.reshard_after_backward = reshard_backward
                    group.post_forward_mesh_info = post_forward_mesh
                for group, _, _, backward, forward in saved_groups:
                    defer = (
                        completed
                        and requires_grad
                        and not shape_probe
                        and hidden_states.requires_grad
                        and forward is None
                        and shares_fsdp_group_outside_head(group, fsdp_head)
                    )
                    if (
                        backward if requires_grad else forward is not None
                    ) and not defer:
                        group.reshard()

        if not requires_grad:
            return total_loss, None

        if not hidden_states.requires_grad:
            # The head gradients were accumulated above. Keep backward valid
            # for callers even when the decoder features have no graph.
            return total_loss.requires_grad_(), None

        assert grad_accumulator is not None
        return total_loss, grad_accumulator.result()

    def _chunk_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        *,
        num_heads: int,
        valid_target_counts: torch.Tensor,
        token_losses: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Loss for one chunk of ``lm_head`` output."""
        chunk_loss = (
            self.fn(logits, labels, valid_target_counts)
            if token_losses is None
            else self._reduce_cuda_ce(token_losses, valid_target_counts)
        )
        # Sequence chunks share their invocation's full row and target counts.
        chunk_loss = chunk_loss * (self.execution_scale / labels.shape[0])
        return chunk_loss

    def _finish(
        self,
        hidden_states: torch.Tensor,
        accumulated_grad: torch.Tensor,
        total_loss: torch.Tensor,
    ) -> torch.Tensor:
        """Both ``__call__`` paths end here: fill in this loss's ``lm_head``."""
        assert self.lm_head is not None, "Set lm_head before calling ChunkedCELoss"
        return self._gradient_backprop(
            hidden_states,
            accumulated_grad,
            total_loss,
            self.lm_head,
            isinstance(self.lm_head, FSDPModule),
        )

    @staticmethod
    def _gradient_backprop(
        hidden_states: torch.Tensor,
        accumulated_grad: torch.Tensor,
        total_loss: torch.Tensor,
        lm_head: nn.Module,
        fsdp_enabled: bool,
    ) -> torch.Tensor:
        """Return a differentiable loss via _DecoderOutputGradientBackProp.
        When ``.backward()`` is called (by the trainer or PP schedule),
        autograd calls ``_DecoderOutputGradientBackProp.backward`` which
        returns ``accumulated_grad`` as the gradient for ``hidden_states``,
        propagating through the decoder. Subclasses override to swap in a
        different autograd Function.
        """
        return _DecoderOutputGradientBackProp.apply(
            hidden_states,
            accumulated_grad,
            total_loss,
            deferred_head_groups(lm_head) if fsdp_enabled else (),
        )


class _DecoderOutputGradientBackProp(torch.autograd.Function):
    """Bridges chunked lm_head backward with decoder backward via autograd.

    Forward takes hidden_states (connected to decoder graph), the accumulated
    gradient from chunked lm_head backward, and the loss value. Returns a
    detached loss with this Function as its grad_fn.

    Backward returns accumulated_grad as the gradient for hidden_states.
    Autograd then propagates this through the decoder layers automatically —
    no explicit hidden_states.backward() needed.
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        accumulated_grad: torch.Tensor,
        loss: torch.Tensor,
        deferred_groups: tuple = (),
    ) -> torch.Tensor:
        ctx.save_for_backward(accumulated_grad)
        ctx.deferred_groups = deferred_groups
        return loss.detach()

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        (accumulated_grad,) = ctx.saved_tensors
        if ctx.deferred_groups:
            # Chunk backwards completed the shared groups' earlier phase. Re-arm
            # them so the final callback collects tied embedding gradients too.
            for group in ctx.deferred_groups:
                group.pre_backward(default_prefetch=False)

            # Release shared siblings after autograd finishes the decoder graph.
            def reshard_after_decoder():
                for group in ctx.deferred_groups:
                    # Split PP backward retains these leaves until its weight phase.
                    if group.reshard_after_backward:
                        group.reshard()

            torch.autograd.Variable._execution_engine.queue_callback(
                reshard_after_decoder
            )
        # Return accumulated_grad as the gradient for hidden_states.
        # Autograd then propagates this through hidden_states' existing
        # decoder graph — equivalent to hidden_states.backward(accumulated_grad)
        # but expressed as a return value so autograd handles the traversal
        # in a single pass (no "backward through graph twice" error).
        # Note: this is not safe if downstream accidentally runs tensor ops after
        # the loss returns, which would produce a non-trivial grad_output that we need
        # to properly handle. The complicated part is that grad_output might not be
        # on the same device mesh as accumlated_grad.
        return accumulated_grad, None, None, None


class MTPLoss(ChunkedCELoss):
    """Chunked cross-entropy loss for Multi-Token Prediction (MTP).

    ``pred`` is the stacked hidden states ``[num_mtp + 1, B, S, D]`` produced by
    a ``Decoder`` with MTP enabled (in training): index 0 is the main
    next-token head (post the model's final norm); indices ``1..num_mtp`` are the
    MTP heads (each post its own final norm).

    The heads are folded into the batch axis (``[H, B, S, D]`` -> ``[H*B, S, D]``),
    so the shared ``lm_head`` runs once per chunk for all heads; ``_chunk_loss``
    splits the logits back and applies per-head weights. Chunks are ``H`` times
    bigger: scale ``num_chunks`` accordingly.

    Labels for MTP head ``k`` are the main labels rolled left by ``k``. The
    per-call ``document_aware_loss`` policy uses metadata positions for SFT;
    pretraining ignores those positions for target eligibility. With document
    positions, the input horizon must stay in one
    document, and a target input must also stay in that document when present.
    A known tail label remains eligible when its target input lies beyond the row.
    The total loss is
    ``main_CE + sum_k loss_weights[k] * CE_k``. The next-token head uses
    pre-shift target counts when supplied; MTP heads use valid shifted-target counts.
    The caller supplies the outer microbatch/rank averaging denominator.

    ``batch_metadata`` is required. Pipeline shape probes pass an empty container;
    real calls supply the row counts and any needed masks or document positions.

    The trainer wires ``lm_head`` / ``_skip_lm_head`` for any ``ChunkedCELoss``,
    so MTPLoss is set up automatically.
    """

    component_name = "loss_ce"

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = MTPLossConfig

    def __init__(
        self,
        config: Config,
        *,
        compile_config: CompileConfig | None = None,
    ):
        super().__init__(config, compile_config=compile_config)
        self.loss_weights = list(config.loss_weights)
        self.acceptance_sinks: list[list[dict[str, torch.Tensor]]] = []

    def declared_components(self) -> tuple[str, ...]:
        """``loss_ce``, the weighted MTP mean, and per-head terms when N > 1.

        The conditions are the ones ``__call__`` accumulates under: a head whose
        weight is zero contributes nothing and is not named, so no tag is a
        constant zero.
        """
        names = [self.component_name]
        if sum(self.loss_weights) != 0.0:
            names.append("loss_mtp")
        if len(self.loss_weights) > 1:
            names += [
                f"loss_mtp{head}"
                for head, weight in enumerate(self.loss_weights, start=1)
                if weight != 0.0
            ]
        return tuple(names)

    # MTP requires context; standalone callers of the CE parent may omit it.
    # pyrefly: ignore [bad-override]
    def __call__(
        self,
        pred: torch.Tensor,
        labels: torch.Tensor,
        *,
        sync_all_reduce: bool = True,
        batch_metadata: BatchMetadata,
        document_aware_loss: bool = False,
    ) -> torch.Tensor:
        pre_shift_target_counts = batch_metadata.pre_shift_target_counts
        if pred.ndim == 3:
            return super().__call__(
                pred,
                labels,
                sync_all_reduce=sync_all_reduce,
                batch_metadata=batch_metadata,
            )
        if pred.ndim != 4:
            raise ValueError("MTPLoss expects stacked hidden states [num_mtp+1,B,S,D]")
        num_heads = pred.shape[0]
        self._begin_call()
        shape_probe = self._in_metadata_probe
        labels, _, _ = unpack_language_targets(labels)
        positions = batch_metadata.positions if document_aware_loss else None
        head_labels = [labels] + [
            self._shift_labels(labels, index, positions)
            for index in range(1, num_heads)
        ]
        folded_labels = torch.cat(head_labels, dim=0)
        if batch_metadata.mtp_heads:
            if len(batch_metadata.mtp_heads) != num_heads - 1:
                raise ValueError(
                    "BatchMetadata MTP head count does not match predictions"
                )
            metadata_heads = (batch_metadata, *batch_metadata.mtp_heads)
        else:
            # Direct callers may supply trunk context without prebuilt children.
            metadata_heads = (batch_metadata,) * num_heads
        count_parts = []
        for index, targets in enumerate(head_labels):
            raw = pre_shift_target_counts if index == 0 else _row_counts(targets)
            head_counts = self._normalization(targets, raw)
            count_parts.append(head_counts)
        counts = torch.cat(count_parts)
        folded_metadata = None
        if "hidden_z_loss" in getattr(self.lm_head, "_aux_loss_kinds", ()):
            folded_token_mask = None
            if batch_metadata.token_mask is not None:
                physical_masks: list[torch.Tensor] = []
                for head in metadata_heads:
                    physical_mask = head.token_mask
                    if physical_mask is None:
                        raise ValueError(
                            "MTP heads require physical token masks when the trunk "
                            "has a physical token mask"
                        )
                    physical_masks.append(physical_mask)
                folded_token_mask = torch.cat(physical_masks)
            folded_metadata = batch_metadata._replace(
                token_mask=folded_token_mask,
                input_horizon_mask=None,
                mtp_heads=(),
            )
        sink = [] if self.acceptance_sinks and not shape_probe else None
        total, grad = self._chunked_loss_and_grad(
            pred.flatten(0, 1),
            folded_labels,
            num_heads=num_heads,
            mtp_weights=tuple(self.loss_weights),
            valid_target_counts=counts,
            batch_metadata=folded_metadata,
            argmax_sink=sink,
            shape_probe=shape_probe,
            sync_all_reduce=sync_all_reduce,
        )
        if sink is not None:
            head_argmaxes = list(torch.chunk(torch.cat(sink, dim=1), num_heads, dim=0))
            counters = self._acceptance_counters(head_argmaxes, labels, positions)
            for subscriber in self.acceptance_sinks:
                subscriber.append(counters)
        if grad is None:
            return self._finish_call(total)
        return self._finish_call(
            self._finish(pred, grad.unflatten(0, (num_heads, -1)), total)
        )

    def _chunk_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        *,
        num_heads: int,
        valid_target_counts: torch.Tensor,
        token_losses: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Weighted sum of per-head CEs for one folded chunk; records per-head metrics.

        Main head weight is 1.0, MTP heads use ``loss_weights``.
        """
        if num_heads == 1:
            return super()._chunk_loss(
                logits,
                labels,
                num_heads=num_heads,
                valid_target_counts=valid_target_counts,
                token_losses=token_losses,
            )
        head_weights = [1.0, *self.loss_weights]
        num_mtp = len(self.loss_weights)
        mtp_weight_total = sum(self.loss_weights)
        chunk_loss: torch.Tensor | None = None
        count_chunks = torch.chunk(valid_target_counts, num_heads)
        loss_chunks = (
            None if token_losses is None else token_losses.chunk(num_heads, dim=0)
        )
        for head_idx, (weight, head_logits, head_labels) in enumerate(
            zip(
                head_weights,
                torch.chunk(logits, num_heads, dim=0),
                torch.chunk(labels, num_heads, dim=0),
            )
        ):
            head_loss = (
                super()._chunk_loss(
                    head_logits,
                    head_labels,
                    num_heads=1,
                    valid_target_counts=count_chunks[head_idx],
                    token_losses=None if loss_chunks is None else loss_chunks[head_idx],
                )
                * weight
            )
            detached = head_loss.detach()
            if head_idx == 0:
                self.add_component(self.component_name, detached)
            else:
                # The conditions are the ones ``declared_components`` names
                # under: a zero-weight head contributes nothing and gets no tag.
                if mtp_weight_total != 0.0:
                    self.add_component("loss_mtp", detached / mtp_weight_total)
                if num_mtp > 1 and weight != 0.0:
                    self.add_component(f"loss_mtp{head_idx}", detached / weight)
            chunk_loss = head_loss if chunk_loss is None else chunk_loss + head_loss
        assert chunk_loss is not None
        return chunk_loss

    @staticmethod
    def _shift_labels(
        labels: torch.Tensor,
        k: int,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Shift targets while keeping the available input horizon in-document."""
        if k < 0:
            raise ValueError(f"MTP target offset must be non-negative, got {k}")
        sequence_length = labels.shape[1]
        shifted = torch.full_like(labels, IGNORE_INDEX)
        if k >= sequence_length:
            return shifted

        shifted_width = sequence_length - k
        shifted[:, :shifted_width] = labels[:, k:]
        if positions is not None:
            same_input_document = positions[:, k:] == positions[:, :shifted_width] + k
            shifted[:, :shifted_width] = shifted[:, :shifted_width].masked_fill(
                ~same_input_document, IGNORE_INDEX
            )

            # The shifted label may have a target input at t + k + 1. Check its
            # document only while that input exists; the final known label can
            # remain eligible after warmup removes its input token.
            target_input_width = max(sequence_length - k - 1, 0)
            if target_input_width:
                same_target_document = (
                    positions[:, k + 1 :] == positions[:, :target_input_width] + k + 1
                )
                shifted[:, :target_input_width] = shifted[
                    :, :target_input_width
                ].masked_fill(~same_target_document, IGNORE_INDEX)
        return shifted

    def _acceptance_counters(
        self,
        head_argmaxes: list[torch.Tensor],
        labels: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """One microbatch's acceptance counters from this forward's argmaxes.

        ``head_argmaxes[0]`` is the main head; entry ``h`` is MTP head ``h``.
        ``_vs_gt`` compares a head against its own shifted data labels,
        ``_vs_base`` against the main head's argmax rolled to the same target
        slot (the training-time proxy for spec-decode acceptance). Chains are
        cumulative ANDs over heads 1..h. Counters are rank-local sums; the
        monitor owns their accumulation over microbatches and the reduce over
        the loss mesh.
        """
        with torch.no_grad():
            base = head_argmaxes[0]
            per_gt, per_base, per_valid = [], [], []
            chain_gt, chain_base = [], []
            cum_gt: torch.Tensor | None = None
            cum_base: torch.Tensor | None = None
            for h in range(1, len(head_argmaxes)):
                label_h = self._shift_labels(labels, h, positions)
                valid_h = label_h != IGNORE_INDEX
                # Shift main predictions to the same target slot. Eligibility
                # comes from label_h; applying its document mask twice can drop
                # a valid known tail target.
                base_h = torch.full_like(base, IGNORE_INDEX)
                if h < base.shape[1]:
                    base_h[:, : base.shape[1] - h] = base[:, h:]
                match_gt = (head_argmaxes[h] == label_h) & valid_h
                match_base = (head_argmaxes[h] == base_h) & valid_h
                per_gt.append(match_gt.sum())
                per_base.append(match_base.sum())
                per_valid.append(valid_h.sum())
                cum_gt = match_gt if cum_gt is None else cum_gt & match_gt
                cum_base = match_base if cum_base is None else cum_base & match_base
                chain_gt.append(cum_gt.sum())
                chain_base.append(cum_base.sum())
            return {
                "per_head_correct_gt": torch.stack(per_gt).float(),
                "per_head_correct_base": torch.stack(per_base).float(),
                "per_head_valid": torch.stack(per_valid).float(),
                "chain_correct_gt": torch.stack(chain_gt).float(),
                "chain_correct_base": torch.stack(chain_base).float(),
                "main_valid": (labels != IGNORE_INDEX).sum().float(),
            }
