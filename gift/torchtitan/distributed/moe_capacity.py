"""Joint route selection over every flattened shard of one CP input."""

from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F

from torchtitan.config.moe import TokenDropConfig
from torchtitan.config.schema.models.common.moe.dispatch.base import (
    BaseTokenDispatcherConfig,
)
from torchtitan.models.common.moe.dispatch.capacity import (
    capacity_group_overloaded,
    prepare_capacity_routes,
    select_capacity_routes,
)
from torchtitan.protocols.batch import current_batch_metadata

if TYPE_CHECKING:
    from torchtitan.config.schema.protocols.model import BaseModelConfig
    from torchtitan.distributed import ParallelDims
    from torchtitan.models.common.moe.dispatch.base import BaseTokenDispatcher


@torch.no_grad()
def cp_capacity_keep_mask(
    scores: torch.Tensor,
    expert_ids: torch.Tensor,
    *,
    num_experts: int,
    policy: TokenDropConfig,
    cp_group: dist.ProcessGroup,
    cp_size: int,
    cp_rank: int,
    expert_loss_group: dist.ProcessGroup | None = None,
    ep_group: dist.ProcessGroup | None = None,
    max_num_tokens: int | None = None,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select routes over a complete CP input and return this rank's keep mask.

    CP inputs are flattened before dispatch, so rank order is original token
    order, including stable score ties. The gate counts each route once and uses
    the same destination budget as local routing for the same source quota.
    Candidate gathering always covers CP, including with EP enabled and with
    the group-capacity gate disabled; only the retained local slice is dispatched.
    """
    if token_mask is not None:
        expert_ids = expert_ids.masked_fill(~token_mask.unsqueeze(-1), -1)
        scores = scores.masked_fill(~token_mask.unsqueeze(-1), 0)
    num_tokens, top_k = scores.shape
    source_scores = funcol.all_gather_single(scores.contiguous(), 0, cp_group)
    source_ids = funcol.all_gather_single(expert_ids.contiguous(), 0, cp_group)
    source_scores = funcol.wait_tensor(source_scores)
    source_ids = funcol.wait_tensor(source_ids)
    metadata = current_batch_metadata()
    assert metadata is not None and metadata.sequence_shape is not None
    batch_size, seq_len = metadata.sequence_shape
    num_source_tokens = batch_size * seq_len
    padding = source_scores.shape[0] - num_source_tokens
    source_scores = source_scores[:num_source_tokens]
    source_ids = source_ids[:num_source_tokens]
    peak = None if max_num_tokens is None else max_num_tokens * cp_size
    ep_size = 1 if ep_group is None else ep_group.size()
    capacity = policy.source_capacity(
        num_tokens=num_source_tokens,
        top_k=top_k,
        num_experts=num_experts,
        ep_size=ep_size,
        max_num_tokens=peak,
    )
    buckets, valid, counts = prepare_capacity_routes(
        source_scores, source_ids, num_experts=num_experts
    )
    drop_allowed: bool | torch.Tensor = True
    if policy.drop_by_group_capacity:
        gate_counts = counts[:num_experts]
        # Every CP rank has the full histogram. Count each input once in the group.
        if expert_loss_group is not None and cp_rank != 0:
            gate_counts = torch.zeros_like(gate_counts)
        drop_allowed = capacity_group_overloaded(
            gate_counts,
            ep_size=ep_size,
            budget=capacity * num_experts,
            ep_group=expert_loss_group,
        )
    keep = select_capacity_routes(
        source_scores,
        buckets,
        valid,
        counts,
        capacity=capacity,
        drop_allowed=drop_allowed,
        branchless_capacity_drop=policy.branchless_capacity_drop,
    )
    if padding:
        keep = F.pad(keep, (0, 0, 0, padding), value=False)
    return keep.view(cp_size, num_tokens, top_k)[cp_rank]


def prepare_capacity_mesh(
    model_config: "BaseModelConfig", *, parallel_dims: "ParallelDims"
) -> None:
    """Create the capacity gate group collectively before splitting PP stages."""
    if (
        parallel_dims.cp_enabled
        and parallel_dims.ep_enabled
        and any(
            (policy := dispatcher.token_drop) is not None
            and policy.drop_by_group_capacity
            for _, dispatcher, _, _ in model_config.traverse(BaseTokenDispatcherConfig)
        )
    ):
        parallel_dims.get_mesh("expert_loss")


def configure_capacity_parallelism(
    dispatcher: "BaseTokenDispatcher",
    *,
    parallel_dims: "ParallelDims",
) -> None:
    """Bind full-input CP selection to the existing CP group."""
    if dispatcher.token_drop is None or not parallel_dims.cp_enabled:
        return
    cp_mesh = parallel_dims.get_mesh("cp")
    if cp_mesh.ndim != 1 or cp_mesh.mesh_dim_names != ("cp",):
        raise ValueError("CP capacity requires a one-dimensional mesh named 'cp'")
    expert_loss_group = None
    if parallel_dims.ep_enabled and dispatcher.token_drop.drop_by_group_capacity:
        expert_loss_group = parallel_dims.get_mesh("expert_loss").get_group()
    dispatcher.prepare_capacity_keep_mask = partial(
        cp_capacity_keep_mask,
        cp_group=cp_mesh.get_group(),
        cp_size=cp_mesh.size(),
        cp_rank=cp_mesh.get_local_rank(),
        expert_loss_group=expert_loss_group,
    )
