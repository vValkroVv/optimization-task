"""Softmax attention adapters for context parallelism."""

from functools import partial, wraps
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.distributed import ProcessGroup
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor.placement_types import Replicate, Shard

from torchtitan.distributed.aux_loss import hidden_z_loss_for_cp_projection
from torchtitan.distributed.utils import all_gather_coalesced
from torchtitan.protocols.cp_layout import CPProjectionLayout

if TYPE_CHECKING:
    from torchtitan.models.common.attention.softmax.mla import MLA


class MLALatentCP(nn.Module):
    """Gather the KV latents and rotary keys across CP sequence shards."""

    _skip_activation_capture = True

    def __init__(self, group: ProcessGroup) -> None:
        super().__init__()
        self.group = group

    def forward(
        self, kv_latent: torch.Tensor, k_pe: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kv_latent, k_pe = all_gather_coalesced(
            [kv_latent.movedim(1, 0), k_pe.movedim(1, 0)],
            group=self.group,
            reduce_dtype=torch.float32,
        )
        return kv_latent.movedim(0, 1), k_pe.movedim(0, 1)


def apply_mla_latent_cp(module: "MLA", *, cp_mesh: DeviceMesh) -> None:
    """Gather normalized KV latents and project only this rank's KV heads."""
    if cp_mesh.ndim != 1 or cp_mesh.mesh_dim_names != ("cp",):
        raise ValueError("MLA a2a_ag requires a mesh with one named CP axis")
    size = cp_mesh.size()
    if size == 1:
        return
    if module.n_heads % size:
        raise ValueError("MLA a2a_ag requires heads divisible by CP")
    projection = module.wkv_b
    original_projection = projection.forward
    # Each projection class opts in to slicing its own output.
    project_slice = vars(type(projection)).get("forward_output_slice")
    width = projection.out_features // size
    cp_rank = cp_mesh.get_local_rank()
    cp_group = cp_mesh.get_group()
    start = cp_rank * width
    if "hidden_z_loss" in getattr(projection, "_aux_loss_kinds", ()):
        projection._needs_cp_full_token_mask = True
        projection._compute_hidden_z_loss = partial(
            hidden_z_loss_for_cp_projection,
            cp_group=cp_group,
            cp_rank=cp_rank,
            cp_size=size,
        )

    def project(x: torch.Tensor) -> torch.Tensor:
        if project_slice is None:
            return original_projection(x).narrow(-1, start, width)
        return project_slice(projection, x, start=start, length=width)

    gather = MLALatentCP(cp_group)
    projection._cp_projection_layout = CPProjectionLayout(
        input=Replicate(),
        output=Shard(2),
        grad_input=Shard(1),
        grad_output=Shard(2),
        grad_input_module=gather,
    )
    original_latents = module.forward_latents

    @wraps(original_latents)
    def forward_latents(q, kv_latent, k_pe, *, attention_masks):
        kv_latent, k_pe = gather(kv_latent, k_pe)
        return original_latents(q, kv_latent, k_pe, attention_masks=attention_masks)

    module.add_module("latent_cp", gather)
    module.forward_latents = forward_latents
    projection.forward = project
