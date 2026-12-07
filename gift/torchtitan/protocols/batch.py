"""Immutable batch context shared by forwards and deferred losses."""

from contextlib import contextmanager
from typing import NamedTuple

import torch


class HiddenZWeights(NamedTuple):
    """Prepared physical-row and raw-target-row weights on the token layout."""

    intermediate: torch.Tensor | None = None
    final: torch.Tensor | None = None


class MTPLossInputs(NamedTuple):
    """Prepared MAIN and MTP targets/CE weights, both [B,S,H] on local tokens."""

    targets: torch.Tensor
    ce_weights: torch.Tensor


class SequenceShard(NamedTuple):
    """Contiguous token range, aligned across DP replicas at each CP rank."""

    offset: int
    length: int
    valid_length: int


class BatchMetadata(NamedTuple):
    """Per-microbatch context; borrowed tensors must not be mutated.

    Token weights retain complete source-row normalization after CP sharding.
    CP-flatten uses token fields [1,T]; sequence_shape retains the original rows.
    Input horizons select physical origins within one document; CE eligibility
    and row weights are prepared before layout under the batch document policy.
    """

    # Per-MTP-head context; empty during evaluation.
    mtp_heads: tuple["BatchMetadata", ...] = ()
    # Root-only loss inputs; heads share the physical mask and hidden-z weights.
    mtp_loss: MTPLossInputs | None = None
    # [B, S] document-local or sequential input positions.
    positions: torch.Tensor | None = None
    # [B, S] physical inputs; None means every position is real.
    token_mask: torch.Tensor | None = None
    # [B, S] source supervision before shifting and boundary masking.
    token_labels_mask: torch.Tensor | None = None
    # Root-only MAIN weights include the row denominator and outer row mean.
    ce_weights: torch.Tensor | None = None
    hidden_z_weights: HiddenZWeights = HiddenZWeights()
    # [B, S] origins with a complete input horizon within one document.
    input_horizon_mask: torch.Tensor | None = None
    # Original (B, S) after callbacks and PP splitting, before flatten or CP.
    sequence_shape: tuple[int, int] | None = None
    sequence_shard: SequenceShard | None = None
    # [1, T] physical inputs including CP padding, before slicing by rank.
    cp_full_token_mask: torch.Tensor | None = None
    # Monitoring counts across CP, populated only when there is padding.
    num_valid_tokens: int | None = None
    # CPU mask with one row per CP shard, or original rows without CP.
    token_count_mask: torch.Tensor | None = None


# Forward-only context; checkpointed blocks re-enter it from their arguments.
_BATCH_METADATA: BatchMetadata | None = None


@contextmanager
def batch_metadata_scope(metadata: BatchMetadata | None):
    """Expose invocation metadata to nested consumers and restore the caller."""
    global _BATCH_METADATA
    if metadata is _BATCH_METADATA:
        # Avoid a global write inside nested compiled checkpoint graphs.
        yield
        return
    previous = _BATCH_METADATA
    _BATCH_METADATA = metadata
    try:
        yield
    finally:
        _BATCH_METADATA = previous


def current_batch_metadata() -> BatchMetadata | None:
    """Return the metadata of the current forward invocation, if scoped."""
    return _BATCH_METADATA


# The executor holds this scope through backward so autograd workers can read it.
_MICROBATCH_METADATA: BatchMetadata | None = None


@contextmanager
def microbatch_metadata_scope(metadata: BatchMetadata | None):
    """Bind the metadata of the microbatch being executed on this rank."""
    global _MICROBATCH_METADATA
    previous, _MICROBATCH_METADATA = _MICROBATCH_METADATA, metadata
    try:
        yield
    finally:
        _MICROBATCH_METADATA = previous


def current_microbatch_metadata() -> BatchMetadata | None:
    return _MICROBATCH_METADATA


class SequenceChunk(NamedTuple):
    """Slice of the local sequence covered by one head forward and backward."""

    start: int
    end: int


# Backward hooks run inside the same chunk, possibly on an autograd worker.
_SEQUENCE_CHUNK: SequenceChunk | None = None
_SEQUENCE_CHUNK_TOKENS: tuple[torch.Tensor, int] | None = None


@contextmanager
def sequence_chunk_scope(start: int, end: int, *, metadata: BatchMetadata | None):
    global _SEQUENCE_CHUNK, _SEQUENCE_CHUNK_TOKENS
    tokens = None
    if metadata is not None and metadata.token_count_mask is not None:
        positions = metadata.token_count_mask[:, start:end]
        valid = int(positions.sum(dtype=torch.int64).item())
        if valid != positions.numel():
            assert metadata.token_mask is not None
            tokens = metadata.token_mask[:, start:end], valid
    previous, _SEQUENCE_CHUNK = _SEQUENCE_CHUNK, SequenceChunk(start, end)
    previous_tokens, _SEQUENCE_CHUNK_TOKENS = _SEQUENCE_CHUNK_TOKENS, tokens
    try:
        yield
    finally:
        _SEQUENCE_CHUNK = previous
        _SEQUENCE_CHUNK_TOKENS = previous_tokens


def current_sequence_chunk() -> SequenceChunk | None:
    return _SEQUENCE_CHUNK


def current_sequence_chunk_tokens() -> tuple[torch.Tensor, int] | None:
    return _SEQUENCE_CHUNK_TOKENS
