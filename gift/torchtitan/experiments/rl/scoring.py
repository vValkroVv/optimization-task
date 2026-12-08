# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Replicate, Shard

from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.distributed.utils import is_in_batch_invariant_mode
from torchtitan.ops.cuda_ce import (
    cuda_selected_logprobs,
    cuda_selected_logprobs_supported,
)

# Limit each FP32 vocabulary-sized temporary to 16 MiB for normal vocabularies.
_ENTROPY_CHUNK_ELEMENTS = 4 * 1024 * 1024


@torch.no_grad()
def _entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    entropy = logits.new_empty(logits.shape[:-1], dtype=torch.float32)
    rows_per_chunk = max(1, _ENTROPY_CHUNK_ELEMENTS // logits.shape[-1])
    for batch_logits, batch_entropy in zip(logits, entropy, strict=True):
        for start in range(0, batch_logits.shape[0], rows_per_chunk):
            stop = start + rows_per_chunk
            logprobs = F.log_softmax(batch_logits[start:stop], dim=-1, dtype=torch.float32)
            probabilities = logprobs.exp()
            # A class with probability zero contributes zero, even when log p is -inf.
            logprobs.clamp_min_(torch.finfo(torch.float32).min)
            batch_entropy[start:stop] = -probabilities.mul_(logprobs).sum(dim=-1)
    return entropy


def compute_token_scores(
    logits: torch.Tensor, labels: torch.Tensor, *, compute_entropy: bool = False
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return FP32 selected logprobs and optional detached FP32 entropy.

    Logits are [B, S, V] and labels are pre-shifted [B, S] local to this
    rank's batch and sequence slice. Outputs have shape [B, S]. An ignored
    label has zero logprob and gradient. Entropy is defined by the whole
    vocabulary distribution and includes ignored positions.
    """
    if isinstance(logits, DTensor):
        placements = tuple(
            Replicate()
            if placement.is_partial()
            or isinstance(placement, Shard) and placement.dim % logits.ndim == logits.ndim - 1
            else placement
            for placement in logits.placements
        )
        # Replicate only the vocabulary and pending reductions. Batch and
        # sequence shards must stay aligned with the rank-local labels.
        if placements != logits.placements:
            logits = logits.redistribute(placements=placements)
        logits = logits.to_local(grad_placements=placements)

    batch_size, seq_len, vocab_size = logits.shape
    if labels.shape != (batch_size, seq_len) or vocab_size == 0:
        raise ValueError(f"Expected nonempty vocabulary and labels matching logits: {logits.shape=}, {labels.shape=}")

    if (
        compute_entropy
        and not is_in_batch_invariant_mode()
        and cuda_selected_logprobs_supported(logits, labels)
    ):
        return cuda_selected_logprobs(logits, labels, compute_entropy=True)

    # Keep native CE for the default and batch-invariant paths. Compute the
    # fallback entropy before CE so its scratch does not overlap saved CE tensors.
    entropy = _entropy_from_logits(logits) if compute_entropy else None
    logprobs = -F.cross_entropy(
        logits.float().reshape(batch_size * seq_len, vocab_size),
        labels.reshape(batch_size * seq_len),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).reshape(batch_size, seq_len)
    return logprobs, entropy
