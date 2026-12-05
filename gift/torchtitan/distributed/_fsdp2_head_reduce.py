"""Reuse a native FSDP2 head's accumulated gradient for reduce-scatter input."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch._dynamo import compiled_autograd
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_api import _ReduceOp, ReduceScatter
from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultReduceScatter
from torch.distributed.fsdp._fully_shard._fsdp_common import FSDPMeshInfo
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.distributed.tensor import DTensor, Shard
from torch.utils._python_dispatch import TorchDispatchMode


class _ReuseHeadReduceScatter(TorchDispatchMode, ReduceScatter):
    def __init__(
        self, native_comm: DefaultReduceScatter, gradient: torch.Tensor, world_size: int
    ) -> None:
        super().__init__()
        self.native_comm = native_comm
        self.gradient = gradient
        self.world_size = world_size
        self.input: torch.Tensor | None = None
        self.copy_skipped = False
        self.chunk_cat = torch.ops.fsdp.chunk_cat.default

    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if (
            self.input is None
            and tuple(size) == (self.gradient.numel(),)
            and dtype == self.gradient.dtype
            and device == self.gradient.device
        ):
            self.input = self.gradient.view(-1)
            return self.input
        return self.native_comm.allocate(size, dtype=dtype, device=device)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is self.chunk_cat and self.input is not None:
            out = kwargs["out"]
            if out.data_ptr() == self.input.data_ptr():
                gradients, dim, world_size = args
                if (
                    self.copy_skipped
                    or len(gradients) != 1
                    or gradients[0] is not self.gradient
                    or dim != 0
                    or world_size != self.world_size
                    or out.device != self.input.device
                    or out.dtype != self.input.dtype
                    or not out.is_contiguous()
                    or out.shape
                    != (self.world_size, self.input.numel() // self.world_size)
                ):
                    raise RuntimeError(
                        "Unexpected FSDP2 pack into the LM-head gradient"
                    )
                self.copy_skipped = True
                return None
        return func(*args, **kwargs)

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        op: _ReduceOp,
        async_op: bool = False,
    ) -> dist.Work | None:
        if input_tensor is self.input and not self.copy_skipped:
            raise RuntimeError("FSDP2 did not confirm the borrowed LM-head gradient")
        return self.native_comm(
            output_tensor=output_tensor,
            input_tensor=input_tensor,
            group=group,
            op=op,
            async_op=async_op,
        )


def _select_head_input(
    head: FSDPModule, groups: Sequence[FSDPParamGroup]
) -> _ReuseHeadReduceScatter | None:
    if (
        not isinstance(head, FSDPModule)
        or len(groups) != 1
        or torch.compiler.is_compiling()
        or compiled_autograd.compiled_autograd_enabled
        or compiled_autograd.in_compiled_autograd_region
    ):
        return None
    (group,) = groups
    native_groups = head._get_fsdp_state()._fsdp_param_groups
    if (
        type(group) is not FSDPParamGroup
        or len(native_groups) != 1
        or native_groups[0] is not group
        or not group.is_unsharded
        or not group.reduce_grads
        or not isinstance(group.mesh_info, FSDPMeshInfo)
        or len(group.fsdp_params) != 1
    ):
        return None
    native_comm = group._reduce_scatter_comm
    if type(native_comm) is not DefaultReduceScatter:
        return None
    (param,) = group.fsdp_params
    weight = param.unsharded_param
    gradient = param.unsharded_accumulated_grad
    if (
        weight is not head.weight
        or param.is_spmd_types
        or param.fsdp_placement.dim != 0
    ):
        return None
    if param.is_dtensor:
        spec = param._unsharded_dtensor_spec
        if (
            spec is None
            or spec.mesh.mesh_dim_names != ("tp",)
            or spec.placements != (Shard(0),)
            or not isinstance(weight, DTensor)
            or not isinstance(gradient, DTensor)
            or weight.device_mesh != spec.mesh
            or gradient.device_mesh != spec.mesh
            or weight.placements != spec.placements
            or gradient.placements != spec.placements
            or gradient.shape != weight.shape
            or weight._backward_hooks
            or weight._post_accumulate_grad_hooks
        ):
            return None
        # Native FSDP consumes this exact local tensor when its placement
        # already matches the unsharded parameter.
        gradient = gradient._local_tensor
        weight = weight._local_tensor
    if (
        type(gradient) is not torch.Tensor
        or gradient.dtype != torch.float32
        or group._reduce_dtype not in (None, torch.float32)
        or gradient.device != group.device
        or not gradient.is_cuda
        or not gradient.is_contiguous()
        or gradient.is_neg()
        or gradient.ndim != 2
        or gradient.shape != weight.shape
        or gradient.numel() == 0
    ):
        return None
    world_size = group._reduce_scatter_process_group.size()
    shard_rows, width = param.padded_sharded_param_size
    if (
        world_size <= 1
        or gradient.shape != (world_size * shard_rows, width)
        or gradient.device.index != torch.cuda.current_device()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    return _ReuseHeadReduceScatter(native_comm, gradient, world_size)


@contextmanager
def reuse_head_reduce_scatter_input(
    head: FSDPModule, groups: Sequence[FSDPParamGroup]
) -> Iterator[None]:
    """Use the FP32 accumulator that native FSDP2 will consume on this backward."""
    reuse = _select_head_input(head, groups)
    if reuse is None:
        yield
        return

    # Native FSDP adds the final chunk to this accumulator in place, takes the
    # flat view, then retains it until its reduce-scatter event. FP32 uses
    # collective or post-reduction scaling, so the input remains read-only.
    head.set_custom_reduce_scatter(reuse)
    try:
        with reuse:
            yield
    finally:
        head.set_custom_reduce_scatter(reuse.native_comm)
