"""Document-aware sequence shifts and CP lookahead planning for MTP."""

from bisect import bisect_right
from typing import Literal

import torch
from torch.distributed.device_mesh import DeviceMesh

from torchtitan.protocols.mtp import MTPBatch, MTPP2PTransfer


def shift_sequence(
    tensor: torch.Tensor,
    offset: int,
    *,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shift left along dim 1, zeroing the tail and document crossings."""
    if offset < 0 or tensor.ndim < 2:
        raise ValueError("Sequence shift requires offset >= 0 and rank >= 2")
    offset = min(offset, tensor.shape[1])
    if offset == 0:
        return tensor
    shifted = tensor[:, offset:]
    if positions is not None and offset < tensor.shape[1]:
        valid = positions[:, offset:] == positions[:, :-offset] + offset
        for _ in range(tensor.ndim - 2):
            valid = valid.unsqueeze(-1)
        shifted = shifted.masked_fill(~valid, 0)
    # Unlike roll followed by fill_, cat composes with DTensor sharding.
    return torch.cat([shifted, torch.zeros_like(tensor[:, :offset])], dim=1)


def prepare_sequence_lookahead(
    inputs: torch.Tensor | None,
    positions: torch.Tensor,
    *,
    cp_mesh: DeviceMesh,
    num_tokens: int,
    token_mask: torch.Tensor | None = None,
    mode: Literal["extra_tokens", "p2p"] = "extra_tokens",
    document_offsets: tuple[int, ...] | None = None,
    device: torch.device | None = None,
) -> MTPBatch:
    """Prepare the local CP window and document-aware MTP lookahead.

    ``extra_tokens`` returns IDs; ``p2p`` plans transfers and requires document
    offsets. Use CPU positions/masks/offsets to avoid a planning-time device sync.
    Output positions use -1 for invalid/missing tokens and move to ``device`` if set.
    """
    if positions.ndim != 2 or (inputs is not None and inputs.shape != positions.shape):
        raise ValueError(
            "Lookahead requires matching input and position tensors [B, S]."
        )
    if token_mask is not None and (
        token_mask.shape != positions.shape or token_mask.dtype != torch.bool
    ):
        raise ValueError("Lookahead token_mask must be boolean and match positions.")
    if cp_mesh.ndim != 1 or cp_mesh.mesh_dim_names != ("cp",):
        raise ValueError("Lookahead requires a one-dimensional CP mesh.")
    if num_tokens < 1:
        raise ValueError("Lookahead length must be positive.")
    if document_offsets is not None and (
        len(document_offsets) < 2
        or document_offsets[0] != 0
        or document_offsets[-1] != positions.numel()
        or any(b <= a for a, b in zip(document_offsets, document_offsets[1:]))
    ):
        raise ValueError("MTP requires increasing complete document offsets.")
    size, rank = cp_mesh.size(), cp_mesh.get_local_rank()
    length = positions.shape[1]
    if not length or length % size:
        raise ValueError("Lookahead requires nonempty, evenly sized CP shards.")
    local_length = length // size
    start = rank * local_length
    end = min(start + local_length + num_tokens, length)
    padding = local_length + num_tokens - (end - start)
    local_positions = torch.nn.functional.pad(
        positions[:, start:end], (0, padding), value=-1
    )
    valid_starts: tuple[int, ...] = ()
    valid_ends: tuple[int, ...] = ()
    if token_mask is not None:
        local_mask = token_mask[:, start:end].to(positions.device)
        window_mask = torch.nn.functional.pad(local_mask, (0, padding), value=False)
        local_positions = local_positions.masked_fill(~window_mask, -1)
        # Pad each row with false so a span can never cross a sample boundary.
        host_mask = torch.nn.functional.pad(token_mask.cpu(), (1, 1), value=False)
        starts = (host_mask[:, 1:] & ~host_mask[:, :-1]).nonzero()
        ends = (host_mask[:, :-1] & ~host_mask[:, 1:]).nonzero()
        valid_starts = tuple((starts[:, 0] * length + starts[:, 1]).tolist())
        valid_ends = tuple((ends[:, 0] * length + ends[:, 1]).tolist())
    input_end = end
    if (
        mode == "extra_tokens"
        and positions.shape[0] == 1
        and document_offsets is not None
    ):
        input_end = min(
            end,
            _lookahead_end(
                start + local_length,
                document_offsets,
                valid_starts if token_mask is not None else None,
                valid_ends,
            ),
        )
    local_inputs = (
        inputs[:, start:input_end]
        if inputs is not None and mode == "extra_tokens"
        else None
    )
    sends = receives = None
    if mode == "p2p":
        if document_offsets is None:
            raise ValueError("MTP p2p requires increasing complete document offsets.")
        sends, receives = [], []
        num_peers = (num_tokens + local_length - 1) // local_length
        for distance in range(1, min(size, num_peers + 1)):
            mtp_offset = (distance - 1) * local_length
            for peer in (rank - distance, rank + distance):
                if not 0 <= peer < size:
                    continue
                # Future tokens flow from higher ranks to lower ranks.
                receiver, sender = sorted((rank, peer))
                transfers = sends if rank == sender else receives
                for batch_index in range(positions.shape[0]):
                    row_start = batch_index * length
                    boundary = row_start + (receiver + 1) * local_length
                    doc_end = _lookahead_end(
                        boundary,
                        document_offsets,
                        valid_starts if token_mask is not None else None,
                        valid_ends,
                    )
                    count = min(
                        local_length,
                        num_tokens - mtp_offset,
                        doc_end - row_start - sender * local_length,
                    )
                    if count > 0:
                        transfers.append(
                            MTPP2PTransfer(peer, mtp_offset, batch_index, count)
                        )
        sends, receives = tuple(sends), tuple(receives)
    return MTPBatch(
        positions=local_positions.to(device) if device is not None else local_positions,
        non_mtp_seq_length=local_length,
        input_ids=local_inputs,
        p2p_sends=sends,
        p2p_receives=receives,
    )


def _lookahead_end(
    boundary: int,
    document_offsets: tuple[int, ...],
    valid_starts: tuple[int, ...] | None,
    valid_ends: tuple[int, ...],
) -> int:
    """End of the real document continuing past a CP shard boundary."""
    end = document_offsets[bisect_right(document_offsets, boundary - 1)]
    if valid_starts is not None:
        span = bisect_right(valid_starts, boundary - 1) - 1
        if span < 0 or boundary - 1 >= valid_ends[span]:
            return boundary
        end = min(end, valid_ends[span])
    return max(boundary, end)
