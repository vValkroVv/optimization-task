"""Write chunked LM-head gradients into the native GFSDP reduction buffer."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch._dynamo import compiled_autograd
from torch.distributed._functional_collectives import AsyncCollectiveTensor
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard

from torchtitan.distributed._lm_head_hooks import (
    HeadHooks,
    head_exposes_logits,
    head_has_non_native_forward_pre_hooks,
)

from ._common import TrainingState
from ._direct_head_dw_writer import _LtPlan, GRAD_ALIGNMENT, HeadDwWriter

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

    from ._param import GFSDPParam
    from ._param_group import GFSDPBufferContext, GFSDPParamGroup


def has_native_head_forward(
    head: torch.nn.Module,
    head_type: type[torch.nn.Module],
    *,
    allow_pp: bool = False,
    allow_tp: bool = False,
) -> bool:
    """Recognize the original projection and its native sharding wrapper."""
    forward = head.forward
    if "forward" not in head.__dict__:
        return getattr(forward, "__func__", None) is head_type.forward
    contract = getattr(head, "_parallelized_forward_contract", None)
    if contract is None:
        return False
    wrapper, original, parallel_dims = contract
    # In ordinary mode the wrapper resolves TP/EP only. CP token ownership
    # is already reflected in each local input chunk and its prepared weights.
    return (
        forward is wrapper
        and getattr(original, "__func__", None) is head_type.forward
        and not parallel_dims.full_dtensor
        and (allow_tp or not parallel_dims.tp_enabled)
        and (allow_pp or not parallel_dims.pp_enabled)
    )


class DirectHeadDw:
    def __init__(
        self,
        group: "GFSDPParamGroup",
        param: "GFSDPParam",
        context: "GFSDPBufferContext",
        slot: torch.Tensor,
        reduction_input: torch.Tensor,
        writer: HeadDwWriter,
        plans: list[_LtPlan | None],
        chunks: Sequence[torch.Tensor],
        *,
        defer_reduction: bool = False,
    ) -> None:
        self.group = group
        assert group.device_handle is not None
        self.device_handle = group.device_handle
        self.param = param
        self.context = context
        self.slot = slot
        self.reduction_input = reduction_input
        self.writer = writer
        self.plans = plans
        self.chunk_shapes = tuple(chunk.shape for chunk in chunks)
        self.chunk_rows = tuple(chunk.numel() // slot.size(1) for chunk in chunks)
        self.defer_reduction = defer_reduction
        self.prior_grad = param.unsharded_accumulated_grad
        self.writes = 0
        self.callbacks = 0
        self.handed_off = False
        self.slot_modified = False
        self.previous_reduce_event = group._post_reduce_event

    def __enter__(self) -> "DirectHeadDw":
        if self.group._direct_head_dw is not None:
            raise RuntimeError("The GFSDP LM head already has a direct dW lease")
        self.group._direct_head_dw = self
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        group = self.group
        group._direct_head_dw = None
        complete = self.callbacks == len(self.plans) and self.handed_off
        if self.defer_reduction:
            complete = (
                complete
                and self.context.owner is group
                and self.context.pending_grad is not None
                and self.param.unsharded_accumulated_grad is self.slot
                and group._post_reduce_event is self.previous_reduce_event
            )
        else:
            complete = (
                complete
                and group._post_reduce_event is not None
                and group._post_reduce_event is not self.previous_reduce_event
                and self.context.release_event is group._post_reduce_event
                and self.param.sharded_param.grad is self.param.sharded_param_grad
            )
        if exc_type is None and complete:
            return

        # A failed preflight leaves any previous microbatch intact. Once a GEMM
        # may have modified the slot, the original gradient cannot be recovered.
        if self.slot_modified and self.defer_reduction:
            self.context.direct_grad_failed = True
        if self.slot_modified and self.context.owner is group:
            self.param.unsharded_accumulated_grad = None
            stream = self.writer.stream
            if self.handed_off and not self.defer_reduction:
                # Native reduction may have submitted work before raising.
                reduction_stream = group.comm_ctx.reduce_scatter_stream
                reduction_stream.wait_stream(stream)
                stream = reduction_stream
            self.context.release(stream.record_event())
        if exc_type is None:
            if self.defer_reduction:
                raise RuntimeError(
                    "GFSDP did not retain the complete direct LM-head dW"
                )
            raise RuntimeError("GFSDP did not reduce the complete direct LM-head dW")

    def linear(self, input: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.writes >= len(self.plans):
            raise RuntimeError("The direct LM head received an unexpected input chunk")
        if input.shape != self.chunk_shapes[self.writes]:
            raise RuntimeError(
                "The direct LM-head input shape changed after GEMM planning"
            )
        return _DirectHeadLinear.apply(input, weight, self)

    def write(self, grad: torch.Tensor, hidden: torch.Tensor) -> None:
        group = self.group
        index = self.writes
        stream = self.writer.stream
        last_chunk = index == len(self.plans) - 1
        if (
            group._direct_head_dw is not self
            or group._training_state != TrainingState.PRE_BACKWARD
            or index >= len(self.plans)
            or index != self.callbacks
            or group.reduce_grads != (last_chunk and not self.defer_reduction)
            or self.param.unsharded_param.grad is not None
            or self.param.unsharded_accumulated_grad is not self.prior_grad
            or self.device_handle.current_stream() != stream
        ):
            raise RuntimeError("Unexpected GFSDP callback state for direct LM-head dW")
        rows = self.chunk_rows[index]
        if grad.shape != (rows, self.slot.size(0)) or hidden.shape != (
            rows,
            self.slot.size(1),
        ):
            raise RuntimeError("The direct LM-head operands do not match the GEMM plan")
        add = self.prior_grad is not None or index > 0
        if not add:
            if self.context.owner is not None:
                raise RuntimeError(
                    "The direct LM-head gradient buffer already has an owner"
                )
            if (event := self.context.release_event) is not None:
                stream.wait_event(event)
                self.context.release_event = None
            self.context.owner = group
        elif self.context.owner is not group:
            raise RuntimeError("The direct LM-head gradient buffer lost its owner")
        elif index == 0:
            self.context.wait_for_pending_grad(stream)
        self.slot_modified = True
        if not add and self.reduction_input.numel() > self.slot.numel():
            self.reduction_input[self.slot.numel() :].zero_()
        self.writer.write(grad, hidden, self.slot, add, self.plans[index])
        self.writes += 1

    def post_backward(self, was_in_backward: bool) -> bool:
        """Keep the buffer for intermediate chunks, then hand it to GFSDP."""
        group = self.group
        if (
            not was_in_backward
            or self.writes != self.callbacks + 1
            or self.context.owner is not group
            or self.device_handle.current_stream() != self.writer.stream
            or self.param.unsharded_param.grad is not None
        ):
            raise RuntimeError("GFSDP did not complete the direct LM-head dW write")
        self.callbacks += 1
        if self.callbacks != len(self.plans):
            if group.reshard_after_backward:
                raise RuntimeError(
                    "GFSDP cannot reshard within a direct LM-head dW lease"
                )
            if group.reduce_grads:
                raise RuntimeError("Every direct LM-head write must precede reduction")
            return True
        if group.reduce_grads == self.defer_reduction:
            raise RuntimeError(
                "The GFSDP LM-head reduction policy changed during backward"
            )

        # Native GFSDP can keep this view across pipeline microbatches or
        # consume it immediately, according to the caller's reduction policy.
        self.param.unsharded_accumulated_grad = self.slot
        self.handed_off = True
        return False


class _DirectHeadLinear(torch.autograd.Function):
    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(ctx, input, weight, lease):
        if (
            weight is not lease.param.unsharded_param
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or input.dtype != torch.bfloat16
            or not input.is_contiguous()
        ):
            raise RuntimeError("The direct LM head did not receive its BF16 operands")
        if isinstance(weight, DTensor) and (
            not isinstance(input, DTensor)
            or input.device_mesh != weight.device_mesh
            or input.placements != (Replicate(),)
        ):
            raise RuntimeError("The direct LM head requires replicated TP activations")
        ctx.save_for_backward(input, weight)
        ctx.lease = lease
        return F.linear(input, weight)

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad):
        input, weight = ctx.saved_tensors
        tp = isinstance(weight, DTensor)
        if tp and (
            not isinstance(grad, DTensor)
            or grad.device_mesh != weight.device_mesh
            or grad.placements not in ((Shard(grad.ndim - 1),), (Shard(-1),))
        ):
            raise RuntimeError("The direct LM head requires vocab-sharded dLogits")
        grad = grad.reshape(-1, weight.shape[0]).contiguous()
        if grad.dtype != torch.bfloat16:
            raise RuntimeError("Direct LM-head dW requires a BF16 logit gradient")
        dx = torch.mm(grad, weight).view_as(input)
        if tp:
            # Keep dH in the native DTensor graph so its existing consumer
            # decides when and how to reduce the TP sum.
            if not isinstance(dx, DTensor) or dx.placements != (Partial(),):
                raise RuntimeError("The direct LM head expected partial TP dH")
            grad = grad._local_tensor
            hidden = input._local_tensor
            if isinstance(grad, AsyncCollectiveTensor):
                grad = grad.trigger_wait()
            if isinstance(hidden, AsyncCollectiveTensor):
                hidden = hidden.trigger_wait()
            if (
                hidden.shape != input.shape
                or not hidden.is_contiguous()
                or grad.shape
                != (hidden.numel() // weight.shape[1], ctx.lease.slot.shape[0])
            ):
                raise RuntimeError("The direct LM-head TP operands changed shape")
            grad = grad.contiguous()
        else:
            hidden = input
        ctx.lease.write(grad, hidden.view(-1, weight.shape[1]))
        return dx, None, None


def _has_chunk_layout(chunk: torch.Tensor, tp_mesh: "DeviceMesh | None") -> bool:
    if any(type(size) is not int for size in chunk.shape):
        return False
    if tp_mesh is None:
        return type(chunk) is torch.Tensor and not chunk.is_neg()
    if not isinstance(chunk, DTensor) or chunk.device_mesh != tp_mesh:
        return False
    local = chunk._local_tensor
    if local.is_neg():
        return False
    if chunk.placements == (Replicate(),):
        return local.shape == chunk.shape
    if chunk.placements == (Shard(1),):
        batch, sequence, *head_and_width = chunk.shape
        world_size = tp_mesh.size()
        return sequence % world_size == 0 and local.shape == (
            batch,
            sequence // world_size,
            *head_and_width,
        )
    return False


def select_direct_head_dw(
    head: torch.nn.Module,
    chunks: Sequence[torch.Tensor],
    *,
    observed: HeadHooks = ((), ()),
    allow_tp: bool = False,
) -> DirectHeadDw | None:
    """Write into the existing GFSDP buffer under the current sync policy."""
    from torchtitan.models.common.embeddings.token_debeddings import Unembedding
    from torchtitan.models.common.nn_modules import Linear

    from .fully_shard import GFSDPModule

    head_type = getattr(type(head), "_gfsdp_orig_cls", type(head))
    if (
        not isinstance(head, GFSDPModule)
        or head_type not in (Linear, Unembedding)
        or getattr(head, "output_in_fp32", False)
        or getattr(head, "bias", None) is not None
        or head._compiled_call_impl is not None
        or not head.training
        or not torch.is_grad_enabled()
        or not torch.version.cuda
        or not chunks
        or "hidden_z_loss" in getattr(head, "_aux_loss_kinds", ())
        or "final_hidden_z_loss" in getattr(head, "_aux_loss_kinds", ())
        or (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") != torch.bfloat16
        )
    ):
        return None

    state = head._get_fsdp_state()
    groups = state._fsdp_param_groups
    if state._is_root is None or state._modules != (head,) or len(groups) != 1:
        return None
    # Lazy initialization puts the root first in the shared state list.
    # Its no-sync policy gives every PP group a private gradient buffer.
    private_stage_buffers = state._state_ctx.all_states[0]._allow_no_grad_reduce
    (group,) = groups
    context = group.grad_buffer_ctx
    defer_reduction = not group.reduce_grads
    if (
        not has_native_head_forward(
            head, head_type, allow_pp=private_stage_buffers, allow_tp=allow_tp
        )
        or (
            not private_stage_buffers
            and (not state._own_grad_buffer or defer_reduction)
        )
        or len(group.fsdp_params) != 1
        or group.orig_dtype != torch.float32
        or group.param_dtype != torch.bfloat16
        or group.reduce_dtype != torch.float32
        or group.mesh_info.mesh.ndim != 1
        or context is None
        or not context.is_exclusive
        or context.yccl_handles.get(None) is not None
        or group._direct_head_dw is not None
        or dist.get_backend(group._reduce_scatter_process_group) != dist.Backend.NCCL
    ):
        return None
    if context.direct_grad_failed:
        raise RuntimeError(
            "An incomplete direct LM-head dW invalidated this accumulation window"
        )

    # Also track native contributions if a hook or a dynamic layout sends
    # this scheduled microbatch through the fallback.
    if defer_reduction:
        context.track_pending_grad = True
    if head_has_non_native_forward_pre_hooks(head) or head_exposes_logits(
        head, observed, allow_output_cast=True
    ):
        return None

    (param,) = group.fsdp_params
    info = param._module_info
    slot = param._unsharded_accumulated_grad
    prior_grad = param.unsharded_accumulated_grad
    reduction_input = group._reduce_scatter_input.get(None)
    weight = param.unsharded_param
    tp_mesh = None
    local_weight = weight
    if param.is_dtensor:
        if (
            not allow_tp
            or not isinstance(weight, DTensor)
            or weight.device_mesh.mesh_dim_names != ("tp",)
            or weight.placements != (Shard(0),)
            or torch.compiler.is_compiling()
            or compiled_autograd.compiled_autograd_enabled
            or compiled_autograd.in_compiled_autograd_region
        ):
            return None
        tp_mesh = weight.device_mesh
        local_weight = weight._local_tensor
        if type(local_weight) is not torch.Tensor or local_weight.is_neg():
            return None
    if (
        info.module is not head
        or info.param_name != "weight"
        or info.shared_modules
        or slot is None
        or not slot.is_cuda
        or slot.dtype != torch.float32
        or slot.ndim != 2
        or slot.shape != local_weight.shape
        or local_weight.dtype != torch.bfloat16
        or not local_weight.is_contiguous()
        or not slot.is_contiguous()
        or reduction_input is None
        or reduction_input.dtype != slot.dtype
        or reduction_input.numel() < slot.numel()
        or reduction_input.data_ptr() != slot.data_ptr()
        or not weight.requires_grad
        or weight._backward_hooks
        or weight._post_accumulate_grad_hooks
        or weight.grad is not None
    ):
        return None
    if prior_grad is None:
        if context.owner is not None:
            return None
    elif (
        not defer_reduction
        or prior_grad is not slot
        or context.owner is not group
        or context.release_event is not None
        or context.pending_grad is None
    ):
        return None

    # GemmEx's M, N, K and leading dimensions are signed 32-bit. Element
    # positions and storage sizes stay Python integers or 64-bit CUDA types.
    max_gemm_dim = 2**31 - 1
    vocab, width = slot.shape
    if not (0 < vocab <= max_gemm_dim and 0 < width <= max_gemm_dim) or any(
        chunk.dtype != torch.bfloat16
        or chunk.device != slot.device
        or chunk.ndim not in (3, 4)
        or chunk.size(-1) != width
        or not 0 < chunk.numel() // width <= max_gemm_dim
        or not _has_chunk_layout(chunk, tp_mesh)
        for chunk in chunks
    ):
        return None

    if tp_mesh is not None and (
        slot.device.index != torch.cuda.current_device()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    stream = torch.cuda.current_stream(slot.device)
    writer = group._direct_head_dw_writer
    if writer is None or writer.stream != stream:
        writer = HeadDwWriter(stream)
        group._direct_head_dw_writer = writer
    # A sequence gather can replace the hidden pointer. Plan for the alignment
    # of a CUDA allocation and let the writer handle unaligned views.
    plans = writer.prepare(
        chunks,
        slot,
        has_prior_grad=prior_grad is not None,
        hidden_alignment=GRAD_ALIGNMENT if tp_mesh is not None else None,
    )
    if plans is None:
        return None
    return DirectHeadDw(
        group,
        param,
        context,
        slot,
        reduction_input,
        writer,
        plans,
        chunks,
        defer_reduction=defer_reduction,
    )
