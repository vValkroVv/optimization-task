"""CP MTP embedding windows and acceptance lookahead."""

from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol

from torchtitan.distributed.embedding import apply_embedding_window
from torchtitan.distributed.mtp_sequence_p2p import (
    finish_sequence_p2p,
    start_sequence_p2p,
)
from torchtitan.models.common.embeddings.token_embeddings import mask_embedding_output

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh
    from torchtitan.components.loss import BaseLoss
    from torchtitan.config import ParallelismConfig
    from torchtitan.distributed import ParallelDims


def _extra_tokens(embedding, tokens, batch, *, required):
    if batch.input_ids is None:
        raise ValueError("MTP extra_tokens requires prepared lookahead IDs")
    embeddings = embedding(
        batch.input_ids, reference=tokens, output_length=batch.positions.shape[1]
    )
    embeddings = mask_embedding_output(
        embeddings,
        batch.positions >= 0,
        required=required,
    )
    return embeddings[:, : batch.non_mtp_seq_length], embeddings, None


def _p2p(embedding, tokens, batch, *, cp_mesh, required):
    embeddings = mask_embedding_output(
        embedding(tokens),
        batch.positions[:, : batch.non_mtp_seq_length] >= 0,
        required=required,
    )
    hidden, pending = start_sequence_p2p(embeddings, batch, cp_mesh=cp_mesh)
    # Both local gradient paths must rejoin before adding the remote gradient.
    return hidden, hidden, pending


def configure_mtp_embeddings(
    model: torch.nn.Module,
    *,
    parallel_dims: "ParallelDims",
    parallelism: "ParallelismConfig",
) -> None:
    """Install embedding callbacks before AC/compile."""
    from torchtitan.models.common.decoder_blocks.decoder import Decoder

    if not parallel_dims.cp_enabled:
        return
    decoders = [
        decoder
        for decoder in model.modules()
        if isinstance(decoder, Decoder)
        and decoder.config.mtp is not None
        and decoder.tok_embeddings is not None
    ]
    if not decoders:
        return
    cp_mesh = parallel_dims.get_mesh("cp")
    if cp_mesh.ndim != 1 or cp_mesh.mesh_dim_names != ("cp",):
        raise ValueError("CP MTP requires a mesh with one named CP axis")
    use_p2p = parallelism.context_parallel.mtp_mode == "p2p"
    if use_p2p:
        # Packed document boundaries can make the first batched P2P call
        # involve only a subset of ranks. Initialize the communicator together.
        dist.all_reduce(
            torch.zeros((), device=cp_mesh.device_type, dtype=torch.int32),
            group=cp_mesh.get_group(),
        )
    for decoder in decoders:
        if use_p2p:
            decoder.prepare_mtp_embeddings = partial(
                _p2p, cp_mesh=cp_mesh, required=decoder._requires_embedding_token_mask
            )
        else:
            assert decoder.tok_embeddings is not None
            apply_embedding_window(decoder.tok_embeddings)
            decoder.prepare_mtp_embeddings = partial(
                _extra_tokens, required=decoder._requires_embedding_token_mask
            )
        decoder.finish_mtp_embeddings = finish_sequence_p2p


def configure_mtp_acceptance(
    loss_fn: "BaseLoss", *, parallel_dims: "ParallelDims"
) -> None:
    """Install future MAIN prediction exchange for acceptance consumers."""
    from torchtitan.components.loss import MTPLoss

    if not isinstance(loss_fn, MTPLoss) or not parallel_dims.cp_enabled:
        return
    loss_fn.gather_acceptance_tail = partial(
        gather_mtp_acceptance_tail, cp_mesh=parallel_dims.get_mesh("cp")
    )


def gather_mtp_acceptance_tail(
    base: torch.Tensor, num_mtp_heads: int, *, cp_mesh: "DeviceMesh"
) -> torch.Tensor:
    """Gather future MAIN argmaxes, including when a horizon spans several ranks."""
    if cp_mesh.ndim != 1 or cp_mesh.mesh_dim_names != ("cp",) or base.ndim != 2:
        raise ValueError("MTP acceptance requires [B,S] predictions and named CP mesh")
    rank, size = cp_mesh.get_local_rank(), cp_mesh.size()
    prefix_length = min(num_mtp_heads, base.shape[1])
    prefixes = funcol.all_gather_single(
        base[:, :prefix_length].transpose(0, 1).contiguous(), 0, cp_mesh.get_group()
    )
    prefixes = funcol.wait_tensor(prefixes)
    start = (rank + 1) * prefix_length
    count = min(num_mtp_heads, (size - rank - 1) * prefix_length)
    return prefixes[start : start + count].transpose(0, 1)
