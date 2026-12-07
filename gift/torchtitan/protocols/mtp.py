"""Batch metadata for obtaining embeddings of future MTP tokens."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MTPP2PTransfer:
    """One contiguous transfer, planned from CPU document boundaries."""

    peer: int
    mtp_offset: int
    batch_index: int
    num_tokens: int


@dataclass(frozen=True)
class MTPBatch:
    """Positions of the extended window and the local trunk's sequence length.

    Document positions start at zero and increment by one; -1 marks padding.
    non_mtp_seq_length excludes the future MTP tokens. Optional input_ids hold
    only real IDs for a lookup; they may be shorter than the padded window.
    Positions encode input validity, including prompts. MTP derives each head's
    router auxiliary mask from these positions and document-aware shifts,
    including across CP boundaries.
    """

    positions: torch.Tensor
    non_mtp_seq_length: int
    input_ids: torch.Tensor | None = None
    p2p_sends: tuple[MTPP2PTransfer, ...] | None = None
    p2p_receives: tuple[MTPP2PTransfer, ...] | None = None
