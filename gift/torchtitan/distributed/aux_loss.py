"""Parallelism adapters for auxiliary losses over local model activations."""

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

from torchtitan.config.schema.models.common.moe.const import ScoreFunc
from torchtitan.models.common.aux_loss_math import (
    hidden_magnitude,
    hidden_z_loss,
    reduce_token_rows,
    router_z_loss_from_statistics,
    router_z_loss_statistics,
    sequence_aux_loss_from_statistics,
    sequence_aux_loss_statistics,
)

if TYPE_CHECKING:
    from torchtitan.config.schema.models.common.regularization import HiddenZLoss
    from torchtitan.distributed import ParallelDims
    from torchtitan.models.common.moe.experts.gmm import GroupedExperts
    from torchtitan.protocols.batch import BatchMetadata


def _router_cp_row_slices(
    reference: torch.Tensor,
    *,
    cp_mesh: DeviceMesh,
    sequence_shape: tuple[int, int] | None,
) -> tuple[slice, ...] | None:
    if cp_mesh.ndim != 1 or cp_mesh.mesh_dim_names != ("cp",):
        raise ValueError("Router CP requires a mesh with one named axis 'cp'")
    if sequence_shape is None:
        return None
    num_rows, width = sequence_shape
    num_groups, length = reference.shape[:2]
    if num_groups == 0 or num_rows <= 0 or num_rows % num_groups:
        raise ValueError("Original router rows must divide evenly into input groups")
    if width < 0:
        raise ValueError("Router sequence width must be nonnegative")
    offset = cp_mesh.get_local_rank() * length
    return tuple(
        slice(
            min(max(row * width - offset, 0), length),
            min(max((row + 1) * width - offset, 0), length),
        )
        for row in range(num_rows // num_groups)
    )


def sequence_aux_loss_cp(
    scores_BLE: torch.Tensor,
    *,
    top_k: int,
    score_func: ScoreFunc,
    coef: float,
    cp_mesh: DeviceMesh,
    token_mask: torch.Tensor | None = None,
    sequence_shape: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Use complete selection frequencies and local probability contributions.

    CP sums the returned scalar contributions. Only the local probability sum
    carries gradients; reducing it with autograd would count the objective twice.
    """
    row_slices = _router_cp_row_slices(
        scores_BLE,
        cp_mesh=cp_mesh,
        sequence_shape=sequence_shape,
    )
    statistics = sequence_aux_loss_statistics(
        scores_BLE,
        top_k=top_k,
        score_func=score_func,
        token_mask=token_mask,
        row_slices=row_slices,
    )
    group = cp_mesh.get_group()
    # Both buffers count discrete selections. Pack the row denominators with
    # the expert histogram so each router issues one CP collective.
    counts = torch.cat(
        (statistics.expert_counts.to(torch.int64), statistics.token_counts[:, None]),
        dim=1,
    )
    counts = funcol.all_reduce(counts, "sum", group)
    statistics = statistics._replace(
        expert_counts=counts[:, :-1].to(statistics.expert_counts.dtype),
        token_counts=counts[:, -1],
    )
    return sequence_aux_loss_from_statistics(statistics, top_k=top_k, coef=coef)


def router_z_loss_cp(
    router_logits_BLE: torch.Tensor,
    *,
    coef: float,
    cp_mesh: DeviceMesh,
    token_mask: torch.Tensor | None = None,
    sequence_shape: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Reduce local router penalties using complete original-row token counts."""
    row_slices = _router_cp_row_slices(
        router_logits_BLE,
        cp_mesh=cp_mesh,
        sequence_shape=sequence_shape,
    )
    statistics = router_z_loss_statistics(
        router_logits_BLE,
        token_mask=token_mask,
        row_slices=row_slices,
    )
    statistics = statistics._replace(
        token_counts=funcol.all_reduce(
            statistics.token_counts, "sum", cp_mesh.get_group()
        )
    )
    return router_z_loss_from_statistics(statistics, coef=coef)


def hidden_z_loss_for_cp_projection(
    activation: torch.Tensor,
    *,
    metadata: "BatchMetadata",
    spec: "HiddenZLoss",
    cp_group: dist.ProcessGroup,
    cp_rank: int,
    cp_size: int,
) -> torch.Tensor:
    """Penalize a full-sequence projection with a replicated input and sharded output."""
    weights = metadata.hidden_z_weights.intermediate
    local_length = activation.shape[1] // cp_size
    start = cp_rank * local_length
    token_mask = metadata.token_mask
    if spec.on == "input":
        # Only the token owner injects this gradient into the replicated input.
        return hidden_z_loss(
            activation.narrow(1, start, local_length),
            coef=spec.coef,
            token_mask=token_mask,
            weights=weights,
            abs_zero_grad=spec.abs_zero_grad,
        )

    magnitude = hidden_magnitude(activation.float(), abs_zero_grad=spec.abs_zero_grad)
    if token_mask is not None:
        full_mask = metadata.cp_full_token_mask
        # Each head shard holds every position. Mask padding before exp.
        magnitude = magnitude.masked_fill(~full_mask.unsqueeze(-1), 0)
    maximum = funcol.all_reduce(magnitude.detach().amax(dim=-1), "max", cp_group)
    maximum = maximum.masked_fill(torch.isinf(maximum), 0)
    local_exp_sum = (magnitude - maximum.unsqueeze(-1)).exp().sum(dim=-1)
    exp_sum = funcol.reduce_scatter_tensor_autograd(local_exp_sum, "sum", 1, cp_group)
    lse = exp_sum.log() + maximum.narrow(1, start, local_length)
    return reduce_token_rows(spec.coef * lse.square(), token_mask, weights=weights)


def _expert_hidden_z_modules(model: nn.Module) -> list["GroupedExperts"]:
    from torchtitan.models.common.moe.experts.gmm import GroupedExperts

    return [
        module
        for module in model.modules()
        if isinstance(module, GroupedExperts) and any(module._hidden_z_loss_coefs)
    ]


def prepare_expert_hidden_z_mesh(
    model: nn.Module, *, parallel_dims: "ParallelDims"
) -> None:
    """Create the count group collectively before PP removes experts from stages."""
    if (
        parallel_dims.cp_enabled
        and parallel_dims.ep_enabled
        and _expert_hidden_z_modules(model)
    ):
        parallel_dims.get_mesh("expert_loss")


def apply_expert_hidden_z_parallelism(
    model: nn.Module, *, parallel_dims: "ParallelDims"
) -> None:
    """Bind assignment-count reduction and numerator ownership before forward."""
    modules = _expert_hidden_z_modules(model)
    if not modules:
        return
    if parallel_dims.cp_enabled:
        cp_mesh = parallel_dims.get_mesh("cp")
        count_mesh = (
            parallel_dims.get_mesh("expert_loss")
            if parallel_dims.ep_enabled
            else cp_mesh
        )
        # The trainer averages by DP. Each count group represents this many DP inputs.
        ownership_factor = count_mesh.size() / cp_mesh.size()
    else:
        count_mesh = parallel_dims.get_optional_mesh("ep")
        ownership_factor = (
            count_mesh.size() / parallel_dims.tp if count_mesh is not None else 1.0
        )
    group = (
        count_mesh.get_group()
        if count_mesh is not None and count_mesh.size() > 1
        else None
    )

    def prepare_count(assignment_count: torch.Tensor) -> torch.Tensor:
        return (
            assignment_count
            if group is None
            else funcol.all_reduce(assignment_count, "sum", group)
        )

    for module in modules:
        module.prepare_hidden_z_count = prepare_count
        module._hidden_z_ownership_factor = ownership_factor
