# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, cast

import torch
import torch.distributed as dist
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
)
from torch.nn.attention.flex_attention import BlockMask
from torch.utils._pytree import tree_flatten, tree_unflatten

from torchtitan.models.common.attention import (
    AttentionMasksType,
    FlexAttention,
    InnerAttentionConfig,
    ScaledDotProductAttention,
)
from torchtitan.tools.logging import logger

# Kernels CP knows how to wrap. Everything else that *is* an inner kernel must
# raise rather than be skipped, so the set of all kernels is derived from the
# declarative config base instead of listed here — a newly added kernel then
# cannot be silently left unwrapped (which on a mixed stack would mean CP
# silently applied to only some layers).
CP_SUPPORTED_ATTENTION = (FlexAttention, ScaledDotProductAttention)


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


def apply_cp_to_forward(model: nn.Module, cp_mesh: DeviceMesh) -> None:
    """Wrap every inner attention ``forward`` in ``model`` with CP logic.

    Sites are found by type, so nested containers (MTP heads, a tower) and blocks
    with more than one attention (flux double-stream) need no per-model wiring.

    Must be called **before** ``Module.parallelize()`` so the CP wrapper
    is captured inside parallelize's ``local_map`` wrapping.

    TODO: This is a temporary workaround that manually allgathers K/V
    (FlexAttention) or wraps inputs as CP-sharded DTensors (SDPA).
    Once all models adopt config-based sharding with full DTensor,
    CP redistribution should be expressed declaratively via
    ShardingConfig and this function should be removed.

    Args:
        model: The model whose attention kernels get CP forward wrapping.
        cp_mesh: Device mesh for context parallel dimension.
    """
    attention_modules = [
        m for m in model.modules() if isinstance(m, _inner_attention_classes())
    ]
    if not attention_modules:
        raise ValueError(
            "Context Parallel found no inner attention module to wrap in "
            f"{type(model).__name__}."
        )
    kinds = {type(m) for m in attention_modules}
    if unsupported := {k for k in kinds if not issubclass(k, CP_SUPPORTED_ATTENTION)}:
        raise NotImplementedError(
            "Context Parallel is not implemented for "
            f"{sorted(k.__name__ for k in unsupported)}; supported kernels are "
            f"{[c.__name__ for c in CP_SUPPORTED_ATTENTION]}."
        )
    if len(kinds) > 1:
        # Wrapping below is per-family; a mixed stack would silently take the
        # first module's branch for all of them.
        raise NotImplementedError(
            "Context Parallel requires one attention kernel family across the "
            f"model, got {sorted(k.__name__ for k in kinds)}."
        )
    first = attention_modules[0]
    if isinstance(first, FlexAttention):
        for mod in attention_modules:
            original_forward = mod.forward

            def _make_cp_forward(orig_fn, mesh):
                pg_name = dist._get_process_group_name(mesh.get_group())

                def cp_forward(q, k, v, **kwargs):
                    k = k.contiguous()
                    v = v.contiguous()
                    global_k, global_v = flex_cp_allgather(k, v, 1, pg_name)
                    return orig_fn(q, global_k, global_v, **kwargs)

                return cp_forward

            mod.forward = _make_cp_forward(original_forward, cp_mesh)

    elif isinstance(first, ScaledDotProductAttention):
        _enable_context_parallel_dispatcher()

        for mod in attention_modules:
            original_forward = mod.forward

            def _make_cp_forward(orig_fn, mesh):
                # seq axis: the module is wrapped before its own
                # transpose, so it still sees (bs, seq, heads, dim).
                placement = [Shard(1)]

                def cp_forward(q, k, v, **kwargs):
                    if not isinstance(q, DTensor):
                        q = DTensor.from_local(q, mesh, placement, run_check=False)
                    if not isinstance(k, DTensor):
                        k = DTensor.from_local(k, mesh, placement, run_check=False)
                    if not isinstance(v, DTensor):
                        v = DTensor.from_local(v, mesh, placement, run_check=False)
                    output = orig_fn(q, k, v, **kwargs)
                    return output.to_local() if isinstance(output, DTensor) else output

                return cp_forward

            mod.forward = _make_cp_forward(original_forward, cp_mesh)

    logger.info("Applied Context Parallel (forward wrapping) to the model")


# TODO (veveselov): optimize this
def prepare_context_parallel_input(
    inputs: torch.Tensor | None,
    labels: torch.Tensor,
    extra_kwargs: dict[str, Any],
    cp_mesh: DeviceMesh,
    device: torch.device,
    load_balancer_type: str | None = "headtail",
) -> tuple[torch.Tensor | None, torch.Tensor, dict[str, Any]]:
    """
    Shard inputs, labels, and all token-aligned batch metadata for Context Parallel.

    The caller provides positions and optional physical validity through required
    batch metadata. Position resolution (per-document vs sequential) is handled
    upstream in ``post_dataloading_process``.

    Args:
        inputs: Input tensor of shape [batch_size, seq_len], or None on PP ranks w/o first stage.
        labels: Label tensor of shape [batch_size, seq_len]
        extra_kwargs: Required batch metadata and optional attention masks.
        cp_mesh: Device mesh for context parallel dimension
        device: Device for the tensors
        load_balancer_type: Type of load balancer to use for sharding.
            Options: "headtail", "ptrr", or "disable" / None. Defaults to "headtail".

    Returns:
        Tuple of (sharded_inputs, sharded_labels, updated_extra_kwargs) where:
            - sharded_inputs: Inputs sharded along sequence dimension
            - sharded_labels: Labels sharded along sequence dimension
            - updated_extra_kwargs: Sharded root/MTP token tensors, preserving row counts,
              aliases and original int64 [B] source counts.
    """
    attention_masks = extra_kwargs.get("attention_masks", None)
    metadata = extra_kwargs["batch_metadata"]
    metadata_leaves, metadata_spec = tree_flatten(metadata)
    buffers: list[torch.Tensor] = []
    buffer_indices: dict[int, int] = {}

    def add_buffer(tensor: torch.Tensor) -> int:
        index = buffer_indices.get(id(tensor))
        if index is None:
            index = len(buffers)
            buffer_indices[id(tensor)] = index
            buffers.append(tensor)
        return index

    input_index = None if inputs is None else add_buffer(inputs)
    label_index = add_buffer(labels)
    # Metadata tensors are token-aligned [B, S, ...], per-row [B], or scalars.
    # Flattening includes every MTP head; identity deduplication preserves aliases.
    for value in metadata_leaves:
        if isinstance(value, torch.Tensor) and value.ndim >= 2:
            if value.shape[:2] != labels.shape[:2]:
                raise ValueError(
                    "Batch metadata sequence tensors must match labels [B, S]"
                )
            add_buffer(value)
    sharded_buffers, attention_masks = cp_shard(
        cp_mesh,
        tuple(buffers),
        attention_masks,
        load_balancer_type,
    )
    inputs = None if input_index is None else sharded_buffers[input_index]
    labels = sharded_buffers[label_index]
    extra_kwargs["batch_metadata"] = tree_unflatten(
        [
            sharded_buffers[buffer_indices[id(value)]]
            if isinstance(value, torch.Tensor) and value.ndim >= 2
            else value
            for value in metadata_leaves
        ],
        metadata_spec,
    )
    if attention_masks is not None:
        extra_kwargs["attention_masks"] = attention_masks

    return inputs, labels, extra_kwargs


def cp_shard(
    cp_mesh: DeviceMesh,
    inputs: tuple[torch.Tensor, ...],
    attention_masks: AttentionMasksType | None,
    load_balancer_type: str | None = "headtail",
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
            - "disable" or None: Disable load balancing
            Defaults to "headtail".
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
        ValueError: If load_balancer_type is "ptrr" and attention_masks
            is None or a dict
    """
    seq_len = inputs[0].size(input_seq_dim)
    cp_world_size = cp_mesh.size(0)

    load_balancer = None
    if load_balancer_type not in (None, "disable"):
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
                    f"Must be one of: 'headtail', 'ptrr', 'disable' or None"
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
