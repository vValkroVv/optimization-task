# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from functools import wraps
from typing import cast

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.experimental._attention import (
    _context_parallel_shard,
    _enable_context_parallel_dispatcher,
    _HeadTailLoadBalancer,
    _PTRRLoadBalancer,
)
from torch.distributed.tensor.experimental._context_parallel._attention import (
    flex_cp_allgather,
    set_rotate_method,
)
from torch.nn.attention.flex_attention import BlockMask

from torchtitan.config.cp_config import CPConfig
from torchtitan.models.common.attention import (
    AttentionMasksType,
    BaseAttention,
    FlexAttention,
    GatedDeltaNet,
    InnerAttentionConfig,
    MLA,
    ScaledDotProductAttention,
    SoftmaxAttention,
    VarlenAttention,
    VarlenMetadata,
)
from torchtitan.tools.logging import logger
from torchtitan.models.common.attention.softmax.kernels.flash_fa3 import (
    FlashVarlenAttention3,
)
from torchtitan.protocols.cp_layout import CPModuleLayout

# Softmax kernels the shared adapters can wrap. Any other standalone kernel must
# raise rather than be skipped, so the set of all kernels is derived from the
# declarative config base instead of listed here — a newly added kernel then
# cannot be silently left unwrapped (which on a mixed stack would mean CP
# silently applied to only some layers).
CP_SUPPORTED_ATTENTION = (
    FlexAttention,
    ScaledDotProductAttention,
    VarlenAttention,
    FlashVarlenAttention3,
)


def _inner_attention_classes() -> tuple[type, ...]:
    """Every inner-kernel module class, via ``InnerAttentionConfig`` subclasses.

    ``InnerAttentionConfig`` exists so callers "never enumerate kernel classes";
    each config's ``_owner`` is its module class.
    """
    classes: dict[type, None] = {}
    stack = [InnerAttentionConfig]
    while stack:
        config_cls = stack.pop()
        stack.extend(config_cls.__subclasses__())
        # Bindings belong to the exact schema class; abstract schema bases have
        # none. Still visit their descendants, and let broken concrete bindings
        # raise from owner() rather than silently dropping their kernels.
        if (
            config_cls.__dict__.get("_owner") is None
            and config_cls.__dict__.get("_owner_spec") is None
        ):
            continue
        owner = config_cls.owner()
        classes[owner] = None
    return tuple(classes)


def sequence_to_heads(
    x: torch.Tensor,
    *,
    group: dist.ProcessGroup,
    scatter_dim: int = 2,
    gather_dim: int = 1,
) -> torch.Tensor:
    """Exchange [B, S/P, H, ...] for [B, S, H/P, ...] with autograd.

    Swapping scatter_dim and gather_dim restores the sequence-sharded layout.
    The third dimension can also contain grouped packed QKV channels or gates.
    All ranks must provide equal local shapes.
    """
    size = dist.get_world_size(group)
    if x.ndim not in (3, 4) or (scatter_dim, gather_dim) not in ((2, 1), (1, 2)):
        raise ValueError("Ulysses expects [B, S, H, ...] and sequence/head dimensions")
    if isinstance(x, DTensor):
        raise ValueError("Ulysses expects local tensors inside the CP boundary")
    if x.shape[scatter_dim] % size:
        raise ValueError(
            f"Ulysses tensor dimension {scatter_dim} ({x.shape[scatter_dim]}) "
            f"must be divisible by CP={size}"
        )
    if size == 1:
        return x
    packed = x.unflatten(scatter_dim, (size, x.shape[scatter_dim] // size))
    packed = packed.movedim(scatter_dim, 0).contiguous()
    received = funcol.all_to_all_single_autograd(packed, None, None, group)
    return received.movedim(0, gather_dim).flatten(gather_dim, gather_dim + 1)


def _apply_ulysses_to_forward(
    module: nn.Module, cp_mesh: DeviceMesh, *, use_latent: bool = False
) -> None:
    group = cp_mesh.get_group()
    size = cp_mesh.size()
    if size == 1:
        return
    original_forward = module.forward

    @wraps(original_forward)
    def cp_forward(q, k, v, **kwargs):
        if isinstance(
            module, (VarlenAttention, FlashVarlenAttention3)
        ) and not isinstance(kwargs.get("attention_masks"), VarlenMetadata):
            raise ValueError("VARLEN a2a requires global document metadata")
        # Validate every input before starting any collective.
        exchanged = (("q", q),) if use_latent else (("q", q), ("k", k), ("v", v))
        for name, value in exchanged:
            if isinstance(value, DTensor) or value.ndim != 4:
                raise ValueError(f"Ulysses {name} must be a local [B, S, H, D] tensor")
            if value.shape[2] % size:
                raise ValueError(
                    f"Ulysses {name} head count {value.shape[2]} "
                    f"must be divisible by CP={size}"
                )
        if not use_latent and (
            q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]
        ):
            raise ValueError(
                "Ulysses Q/K/V must have matching batch and sequence lengths"
            )
        q = sequence_to_heads(q, group=group)
        if not use_latent:
            k = sequence_to_heads(k, group=group)
            v = sequence_to_heads(v, group=group)
        output = original_forward(q, k, v, **kwargs)
        return sequence_to_heads(output, group=group, scatter_dim=1, gather_dim=2)

    module.forward = cp_forward
    if use_latent:
        module._cp_activation_layout = CPModuleLayout(inputs={1: Shard(2), 2: Shard(2)})


def _apply_flex_to_forward(module: nn.Module, cp_mesh: DeviceMesh) -> None:
    original_forward = module.forward
    pg_name = dist._get_process_group_name(cp_mesh.get_group())

    def cp_forward(q, k, v, **kwargs):
        global_k, global_v = flex_cp_allgather(
            k.contiguous(), v.contiguous(), 1, pg_name
        )
        return original_forward(q, global_k, global_v, **kwargs)

    module.forward = cp_forward


def _apply_sdpa_to_forward(module: nn.Module, cp_mesh: DeviceMesh) -> None:
    original_forward = module.forward
    # The wrapper receives [B, S, H, D] before the kernel's transpose.
    placement = [Shard(1)]

    def cp_forward(q, k, v, **kwargs):
        if not isinstance(q, DTensor):
            q = DTensor.from_local(q, cp_mesh, placement, run_check=False)
        if not isinstance(k, DTensor):
            k = DTensor.from_local(k, cp_mesh, placement, run_check=False)
        if not isinstance(v, DTensor):
            v = DTensor.from_local(v, cp_mesh, placement, run_check=False)
        output = original_forward(q, k, v, **kwargs)
        return output.to_local() if isinstance(output, DTensor) else output

    module.forward = cp_forward


def apply_cp_to_forward(
    model: nn.Module,
    cp_mesh: DeviceMesh,
    *,
    config: CPConfig,
) -> None:
    """Install CP attention adapters in one traversal of the model.

    GDN and latent MLA own their subtrees. Other containers expose their
    children. Shared modules are installed once.
    Call before Module.parallelize(), AC and compile; schema validates algorithm
    and model compatibility before installation.
    """
    if cp_mesh.ndim != 1 or cp_mesh.mesh_dim_names != ("cp",):
        raise ValueError("CP requires a one-dimensional mesh with axis 'cp'")
    from torchtitan.models.common.attention.linear.sharding import apply_gdn_cp
    from torchtitan.models.common.attention.softmax.sharding import apply_mla_latent_cp
    from torchtitan.models.common.decoder_blocks.decoder import Decoder

    mode = config.attention_mode
    use_heads = mode in ("a2a", "a2a_ag")
    inner_classes = _inner_attention_classes()
    has_gdn_adapter = False
    sequence_kernel: type | None = None
    # For inner kernels, record whether the installed wrapper uses latent CP.
    seen: dict[int, bool] = {}
    pending = [model]
    while pending:
        module = pending.pop()
        module_id = id(module)
        if module_id in seen:
            continue
        seen[module_id] = False
        if isinstance(module, GatedDeltaNet):
            if config.load_balancer is not None:
                raise ValueError(
                    "GDN CP requires contiguous shards (load_balancer=null)"
                )
            apply_gdn_cp(
                module,
                cp_mesh=cp_mesh,
                mode=config.gdn_mode,
                save_received_qkv=config.save_gdn_received_qkv,
            )
            has_gdn_adapter = True
            continue

        is_softmax = isinstance(module, SoftmaxAttention)
        use_latent = mode == "a2a_ag" and is_softmax
        if use_latent:
            if not isinstance(module, MLA):
                raise ValueError("a2a_ag requires MLA's latent CP adapter")
            inner = module.inner_attention
            previous_mode = seen.get(id(inner))
            if previous_mode is False:
                raise ValueError("Shared kernel already uses a different CP mode")
            apply_mla_latent_cp(module, cp_mesh=cp_mesh)
            if previous_mode:
                continue
            seen[id(inner)] = True
            module = inner
        elif isinstance(module, BaseAttention) and not is_softmax:
            raise NotImplementedError(f"No CP installer for {type(module).__name__}")

        if use_latent or isinstance(module, inner_classes):
            kernel = type(module)
            if not isinstance(module, CP_SUPPORTED_ATTENTION):
                raise NotImplementedError(
                    f"Context Parallel is not implemented for {kernel.__name__}; "
                    "supported kernels are "
                    f"{[cls.__name__ for cls in CP_SUPPORTED_ATTENTION]}."
                )
            if use_heads:
                _apply_ulysses_to_forward(module, cp_mesh, use_latent=use_latent)
                continue

            if sequence_kernel is None:
                sequence_kernel = kernel
                if isinstance(module, ScaledDotProductAttention):
                    set_rotate_method(config.sdpa_rotate_method)
                    _enable_context_parallel_dispatcher()
            elif kernel is not sequence_kernel:
                raise NotImplementedError(
                    "Context Parallel requires one attention kernel family across "
                    f"the model, got "
                    f"{sorted((sequence_kernel.__name__, kernel.__name__))}."
                )
            if isinstance(module, FlexAttention):
                _apply_flex_to_forward(module, cp_mesh)
            elif isinstance(module, ScaledDotProductAttention):
                _apply_sdpa_to_forward(module, cp_mesh)
            else:
                raise NotImplementedError(
                    f"No sequence CP kernel for {kernel.__name__}"
                )
            continue

        pending.extend(reversed(tuple(module.children())))

    # A Decoder pipeline stage can contain only embeddings or the output head.
    if (
        not use_heads
        and not has_gdn_adapter
        and sequence_kernel is None
        and not isinstance(model, Decoder)
    ):
        raise NotImplementedError(f"No sequence CP kernel for {type(model).__name__}")
    logger.info("Applied Context Parallel (forward wrapping) to the model")


def shard_cp_batch(
    tensors: dict[str, torch.Tensor | None],
    attention_masks: AttentionMasksType | None,
    cp_mesh: DeviceMesh,
    load_balancer_type: str | None = None,
) -> tuple[dict[str, torch.Tensor | None], AttentionMasksType | None]:
    """Shard a batch's named token tensors and attention masks across CP ranks.

    Shared tensors are sharded once so MAIN/MTP masks retain their aliases.
    VARLEN document descriptors stay global; block-mask queries follow shards.
    """
    unique = {id(tensor): tensor for tensor in tensors.values() if tensor is not None}
    global_varlen = isinstance(attention_masks, VarlenMetadata)
    sharded, local_masks = cp_shard(
        cp_mesh,
        tuple(unique.values()),
        None if global_varlen else attention_masks,
        load_balancer_type,
    )
    by_id = dict(zip(unique, sharded, strict=True))
    result = {
        name: by_id[id(tensor)] if tensor is not None else None
        for name, tensor in tensors.items()
    }
    return result, attention_masks if global_varlen else local_masks


def cp_shard(
    cp_mesh: DeviceMesh,
    inputs: tuple[torch.Tensor, ...],
    attention_masks: AttentionMasksType | None,
    load_balancer_type: str | None = None,
    input_seq_dim: int = 1,
) -> tuple[tuple[torch.Tensor, ...], AttentionMasksType | None]:
    """
    Shard inputs and attention masks across the context parallel mesh.

    This function distributes input tensors across devices in the CP mesh
    along the sequence dimension, enabling efficient processing. It optionally
    uses a load balancer to handle uneven computation workload.

    Args:
        cp_mesh: Device mesh for context parallel dimension
        inputs: Tuple of input tensors to be sharded along the sequence
            dimension
        attention_masks: Attention masks to be sharded. Supports None,
            BlockMask, or dict[str, BlockMask]
        load_balancer_type: Type of load balancer to use. Options:
            - "headtail": Use HeadTailLoadBalancer (for SDPA)
            - "ptrr": Use PTRRLoadBalancer (for FlexAttention)
            - None: Keep contiguous shards (default)
        input_seq_dim: Sequence dimension index for sharding. Defaults to 1,
            which covers most use cases where tensors have shape
            [batch_size, seq_len]. Can be changed by passing a
            different value if your tensors use a different sequence
            dimension layout.

    Returns:
        Tuple of (sharded_inputs, attention_masks) where:
            - sharded_inputs: Tuple of input tensors sharded along the
              sequence dimension
            - attention_masks: Sharded attention masks (BlockMask or
              dict[str, BlockMask]) or None

    Raises:
        ValueError: If the CP mesh, token layout or load balancer is unsupported.
    """
    if cp_mesh.ndim != 1 or cp_mesh.mesh_dim_names != ("cp",):
        raise ValueError("Context Parallel requires a mesh with one axis 'cp'")
    if not inputs:
        raise ValueError("Context Parallel requires at least one input tensor")
    seq_len = inputs[0].size(input_seq_dim)
    cp_world_size = cp_mesh.size(0)
    if (
        seq_len < 1
        or seq_len % cp_world_size
        or any(tensor.size(input_seq_dim) != seq_len for tensor in inputs)
    ):
        raise ValueError(
            "CP inputs must share a positive sequence length divisible by CP size"
        )

    load_balancer = None
    if load_balancer_type is not None:
        match load_balancer_type:
            case "headtail":
                # For SDPA, we use the _HeadTailLoadBalancer.
                load_balancer = _HeadTailLoadBalancer(
                    seq_len, cp_world_size, cp_mesh.device_type
                )
            case "ptrr":
                # For FlexAttention, we use _PTRRLoadBalancer.
                # _PTRRLoadBalancer requires attention_masks to be a BlockMask.
                # For dict[str, BlockMask], _PTRRLoadBalancer currently doesn't
                # support the case where there are multiple masks.
                if attention_masks is None or isinstance(attention_masks, dict):
                    raise ValueError(
                        "PTRRLoadBalancer requires attention_masks to be a "
                        "BlockMask, but got None or dict[str, BlockMask]"
                    )
                if not isinstance(attention_masks, BlockMask):
                    raise ValueError(
                        f"PTRRLoadBalancer requires attention_masks to be a "
                        f"BlockMask, but got {type(attention_masks)}"
                    )
                load_balancer = _PTRRLoadBalancer(attention_masks, cp_world_size)
            case _:
                raise ValueError(
                    f"Invalid load_balancer_type '{load_balancer_type}'. "
                    f"Must be one of: 'headtail', 'ptrr' or None"
                )

    inputs = cast(
        tuple[torch.Tensor, ...],
        _context_parallel_shard(
            mesh=cp_mesh,
            buffers=inputs,
            seq_dims=tuple(input_seq_dim for _ in inputs),
            load_balancer=load_balancer,
        ),
    )

    # BlockMask, has shape, [B, H, Q, KV], and we can only shard
    # on the Q seq dimension, not KV.
    MASK_Q_SEQ_DIM = 2
    if attention_masks is not None:
        assert isinstance(attention_masks, (BlockMask, dict))
        masks = (
            [attention_masks]
            if isinstance(attention_masks, BlockMask)
            else list(attention_masks.values())
        )
        masks = _context_parallel_shard(
            mesh=cp_mesh,
            buffers=masks,
            seq_dims=(MASK_Q_SEQ_DIM,) * len(masks),
            load_balancer=load_balancer,
        )
        attention_masks = cast(
            (BlockMask | dict[str, BlockMask]),
            (
                masks[0]
                if isinstance(attention_masks, BlockMask)
                else {k: v for k, v in zip(attention_masks.keys(), masks)}
            ),
        )

    return inputs, attention_masks
