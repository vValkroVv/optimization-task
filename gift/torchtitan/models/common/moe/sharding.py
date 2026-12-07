# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Config-based sharding helpers for MoE submodules."""

from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING

import torch

from torchtitan.config.schema.protocols.sharding import (
    Partial,
    Placement,
    Replicate,
    Shard,
)
from torchtitan.models.common.decoder_blocks.sharding import (
    dense_activation_placement,
    dense_param_placement,
)
from torchtitan.protocols.sharding import LocalMapConfig, NamedPlacement, ShardingConfig
from torchtitan.config.schema.protocols.types import MeshAxisName

if TYPE_CHECKING:
    from torchtitan.distributed import ParallelDims


DP_REPLICATE = MeshAxisName.DP_REPLICATE
DP_SHARD = MeshAxisName.DP_SHARD
CP = MeshAxisName.CP
TP = MeshAxisName.TP
EP = MeshAxisName.EP
EFSDP = MeshAxisName.EFSDP


# w13_E2FD is (E, 2, F, D) stacked on dim 1, so the colwise shard is a Shard(2)
GROUPED_EXPERTS_PARAM_LAYOUT: Mapping[str, Placement] = {
    "w13_E2FD": Shard(2),
    "w2_EDF": Shard(2),
}


def expert_param_placement_sparse() -> NamedPlacement:
    """Sparse-family placement for routed-expert weights (EP enabled).

    Insertion order matches canonical mesh order ``DP_REPLICATE -> EFSDP ->
    EP`` so ``_needed_axes``'s first-insertion axis order resolves
    to the sparse_mesh.

    DP_REPLICATE / EFSDP are FSDP storage axes: ``Replicate`` at
    ``distribute_tensor`` time, FSDP reshards ``EFSDP`` post-parallelize.
    EP always shards on dim 0 (the expert dim of ``(num_experts, *, *)``
    weights).
    """
    return {
        DP_REPLICATE: Replicate(),
        EFSDP: Replicate(),
        EP: Shard(0),
    }


def expert_param_placement_dense(*, tp_placement: Placement) -> NamedPlacement:
    """Dense-family placement for routed-expert weights (EP disabled, TP > 1).

    Used when expert parallelism is disabled but tensor parallelism shards
    the experts on the dense TP axis.

    Insertion order matches canonical mesh order. ``tp_placement`` is the
    placement on the TP axis: the ``Shard`` of the weight's hidden dim, or
    ``Replicate()`` for a replicated bias.
    """
    return {
        DP_REPLICATE: Replicate(),
        DP_SHARD: Replicate(),
        CP: Replicate(),
        TP: tp_placement,
    }


def _shared_expert_colwise_config(enable_ep: bool, enable_sp: bool) -> ShardingConfig:
    """Colwise shared-expert FFN (w1/w3).

    Mirrors ``ColwiseParallel(input_layouts=...)``: input is all-gathered
    to Replicate for the column-sharded matmul; output is Shard(2)
    (feature dim for 3-D activations from MoE).
    """
    sp_layout = Shard(1) if enable_sp else Replicate()
    input_layout = Replicate() if not enable_ep else sp_layout
    return ShardingConfig(
        state_shardings={
            "weight": dense_param_placement(tp=Shard(0)),
            "bias": dense_param_placement(tp=Shard(0)),
        },
        in_src_shardings={"input": dense_activation_placement(tp=input_layout)},
        in_dst_shardings={"input": dense_activation_placement(tp=Replicate())},
        out_dst_shardings=dense_activation_placement(tp=Shard(2)),
    )


def _shared_expert_rowwise_config(*, enable_ep: bool) -> ShardingConfig:
    """Rowwise shared-expert FFN (w2).

    Input Shard(2) (feature dim of 3-D activation) from upstream colwise; the
    rowwise matmul produces Partial. Without EP that Partial flows to the MoE
    boundary and reduces once there. With EP the routed half is already
    sequence-sharded, so reduce-scattering here keeps the sum in one placement
    -- same collective, moved earlier.
    """
    return ShardingConfig(
        state_shardings={
            "weight": dense_param_placement(tp=Shard(1)),
            # Rowwise bias is Replicate — addmm implicitly converts to
            # Partial to match the rowwise matmul output placement.
            "bias": dense_param_placement(tp=Replicate()),
        },
        in_src_shardings={"input": dense_activation_placement(tp=Shard(2))},
        out_dst_shardings=dense_activation_placement(
            tp=Shard(1) if enable_ep else Partial()
        ),
    )


def _router_gate_config(*, enable_ep: bool) -> ShardingConfig:
    """Router gate: Replicate weights, output stays DTensor.

    EP off: input Replicate, gate computes on all tokens, output DTensor(Replicate).
    EP on:  input Shard(1) (slen dim of 3-D activation), gate computes on
            local shard, output DTensor(Shard(1)).
    """
    state = {
        "weight": dense_param_placement(tp=Replicate()),
        "bias": dense_param_placement(tp=Replicate()),
    }
    if enable_ep:
        return ShardingConfig(
            state_shardings=state,
            in_dst_shardings={"input": dense_activation_placement(tp=Shard(1))},
            out_dst_shardings=dense_activation_placement(tp=Shard(1)),
        )
    else:
        return ShardingConfig(
            state_shardings=state,
            in_dst_shardings={"input": dense_activation_placement(tp=Replicate())},
            out_dst_shardings=dense_activation_placement(tp=Replicate()),
        )


def _tokens_per_expert_placement(*, enable_ep: bool) -> NamedPlacement:
    """Placement for the ``tokens_per_expert_E`` buffer.

    Each DP/CP rank processes different data and accumulates partial token
    counts, so DP/CP axes are ``Partial``. TP is ``Partial`` when EP is
    enabled (TP axis doubles as SP, each rank sees different tokens) or
    ``Replicate`` when EP is disabled (all TP ranks see the same tokens).
    """
    return {
        DP_REPLICATE: Partial(),
        DP_SHARD: Partial(),
        CP: Partial(),
        TP: Partial() if enable_ep else Replicate(),
    }


def _moe_sharding_config(*, enable_ep: bool, enable_sp: bool) -> ShardingConfig:
    """``ShardingConfig`` at the MoE boundary.

    Input arrives at sp_layout, redistributed to desired_input_layouts;
    output is Partial, redistributed to sp_layout. MoE.forward()
    operates on DTensors — the DTensor→local conversion happens at
    the GroupedExperts boundary.
    """
    sp_layout: Placement = Shard(1) if enable_sp else Replicate()
    moe_desired_input_layouts = Replicate() if not enable_ep else sp_layout

    return ShardingConfig(
        state_shardings={
            "expert_bias_E": dense_param_placement(tp=Replicate()),
            "tokens_per_expert_E": _tokens_per_expert_placement(enable_ep=enable_ep),
        },
        # Batch masks stay replicated across TP; the router aligns them to scores.
        in_src_shardings={
            "x_BLD": dense_activation_placement(tp=sp_layout),
            "batch_metadata": dense_activation_placement(tp=Replicate()),
        },
        in_dst_shardings={
            "x_BLD": dense_activation_placement(tp=moe_desired_input_layouts),
            "batch_metadata": dense_activation_placement(tp=Replicate()),
        },
        out_src_shardings=dense_activation_placement(
            tp=Shard(1) if enable_ep else Partial()
        ),
        out_dst_shardings=dense_activation_placement(tp=sp_layout),
    )


def set_moe_sharding_config(
    moe_cfg,
    *,
    enable_ep: bool,
    enable_sp: bool,
    expert_param_layout: Mapping[str, Placement],
) -> None:
    """Populate ``sharding_config`` on every MoE submodule.

    Branches dense vs sparse family per Module:

    - ``moe`` (wrapper): input/output redistribution on ``{TP}``.
      Always set when ``tp_enabled``.
    - ``moe.router.gate``: Replicate weights, output stays DTensor.
    - ``moe.shared_experts.{w1,w2,w3}``: dense-family TP plan with
      Partial-flow grad annotations (when ``moe_cfg.shared_experts is not
      None``).
    - ``moe.experts`` (``GroupedExperts``): sparse-family ``{EP}``
      placements when EP is enabled; dense-family ``{TP}`` placements
      when EP is disabled and TP is enabled; no sharding when both are
      disabled.

    ``expert_param_layout`` maps each routed-expert parameter name to its
    TP placement (used on the EP-disabled + TP-enabled path): the ``Shard``
    of the weight's hidden dim, or ``Replicate()`` for a replicated bias.
    The shared ``GroupedExperts`` (qwen3, llama4, deepseek_v3) passes
    ``GROUPED_EXPERTS_PARAM_LAYOUT`` with the ``(E, 2, F, D)`` w13;
    ``GptOssGroupedExperts`` passes its mlp1/mlp2 layout.

    Args:
        moe_cfg: The ``MoE.Config`` instance to populate.
        enable_ep: Whether expert parallelism is enabled.
        enable_sp: Whether sequence parallelism is enabled (affects the
            wrapper's enter/exit TP layout).
        expert_param_layout: ``{param_name: tp_placement}`` for the
            routed experts' weight params (used on the EP-disabled +
            TP-enabled path).
    """
    # Always set sharding configs regardless of whether TP is enabled.
    # ``resolve_mesh`` filters out disabled axes at runtime.
    moe_cfg.sharding_config = _moe_sharding_config(
        enable_ep=enable_ep, enable_sp=enable_sp
    )

    # Router gate: dense-family TP plan with Partial output grad.
    moe_cfg.router.gate.sharding_config = _router_gate_config(enable_ep=enable_ep)

    # Shared experts: optional. Use Partial-flow variants so the
    # Partial->sp_layout reduce only happens once at the MoE boundary.
    if getattr(moe_cfg, "shared_experts", None) is not None:
        moe_cfg.shared_experts.w1.sharding_config = _shared_expert_colwise_config(
            enable_ep=enable_ep, enable_sp=enable_sp
        )
        moe_cfg.shared_experts.w2.sharding_config = _shared_expert_rowwise_config(
            enable_ep=enable_ep
        )
        moe_cfg.shared_experts.w3.sharding_config = _shared_expert_colwise_config(
            enable_ep=enable_ep, enable_sp=enable_sp
        )

    # Routed experts: local_map converts DTensor inputs to local for
    # dispatch/compute/combine, then wraps local output as DTensor(Partial). What
    # differs between EP and TP-only is state_shardings, input layout, and input
    # grad layout.
    # With EP the reverse all-to-all returns this rank's own tokens, so the
    # output is sequence-sharded. Without EP each rank holds a partial sum
    # over the whole sequence.
    experts_out_layout = dense_activation_placement(
        tp=Shard(1) if enable_ep else Partial()
    )
    if enable_ep:
        state_shardings: dict[str, NamedPlacement] = {
            name: expert_param_placement_sparse() for name in expert_param_layout
        }
        experts_in_layout = dense_activation_placement(tp=Shard(1))
        experts_in_grad_layout = dense_activation_placement(tp=Shard(1))
    else:
        state_shardings = {
            name: expert_param_placement_dense(tp_placement=placement)
            for name, placement in expert_param_layout.items()
        }
        experts_in_layout = dense_activation_placement(tp=Replicate())
        experts_in_grad_layout = dense_activation_placement(tp=Partial())

    moe_cfg.experts.sharding_config = ShardingConfig(
        state_shardings=state_shardings,
        in_dst_shardings={
            "x_BLD": experts_in_layout,
            "token_mask": experts_in_layout,
            "topk_scores_BLK": experts_in_layout,
            "topk_expert_ids_BLK": experts_in_layout,
            "num_local_tokens_per_expert_E": _tokens_per_expert_placement(
                enable_ep=enable_ep
            ),
        },
        out_src_shardings=experts_out_layout,
        out_dst_shardings=experts_out_layout,
        local_map=LocalMapConfig(
            in_grad_placements=(
                experts_in_grad_layout,
                experts_in_grad_layout,
                experts_in_grad_layout,
                # num_local_tokens_per_expert_E is routing metadata, but it is
                # still a DTensor input to local_map and must have placements.
                _tokens_per_expert_placement(enable_ep=enable_ep),
                experts_in_layout,
            ),
        ),
    )


def apply_moe_cp(
    model: torch.nn.Module,
    *,
    parallel_dims: "ParallelDims",
) -> None:
    """Install router CP losses and joint capacity selection before parallelization."""
    from torchtitan.distributed.aux_loss import router_z_loss_cp, sequence_aux_loss_cp
    from torchtitan.distributed.moe_capacity import configure_capacity_parallelism
    from torchtitan.models.common.moe import MoE

    cp_mesh = parallel_dims.get_mesh("cp")
    for module in model.modules():
        if isinstance(module, MoE):
            module.sequence_aux_loss = partial(sequence_aux_loss_cp, cp_mesh=cp_mesh)
            module.router_z_loss = partial(router_z_loss_cp, cp_mesh=cp_mesh)
            configure_capacity_parallelism(
                module.experts.token_dispatcher,
                parallel_dims=parallel_dims,
            )
