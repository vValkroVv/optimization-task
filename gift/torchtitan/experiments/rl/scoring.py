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
            logprobs = F.log_softmax(
                batch_logits[start:stop], dim=-1, dtype=torch.float32
            )
            probabilities = logprobs.exp()
            # A class with probability zero contributes zero, even when log p is -inf.
            logprobs.clamp_min_(torch.finfo(torch.float32).min)
            batch_entropy[start:stop] = -probabilities.mul_(logprobs).sum(dim=-1)
    return entropy


def compute_token_scores(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    compute_entropy: bool = False,
    fp32_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return FP32 selected logprobs and optional detached FP32 entropy.

    Logits are [B, S, V] and labels are pre-shifted [B, S] local to this
    rank's batch and sequence slice. Outputs have shape [B, S]. An ignored
    label has zero logprob. Its gradient is zero for a defined softmax and
    NaN for an undefined distribution, as in native cross-entropy. Entropy
    covers the whole vocabulary, including at ignored positions.

    The actor sets ``fp32_head`` from its unembedding configuration. This
    selects the fused policy scorer when supported, independently of entropy.
    """
    if isinstance(logits, DTensor):
        placements = tuple(
            Replicate()
            if placement.is_partial()
            or isinstance(placement, Shard)
            and placement.dim % logits.ndim == logits.ndim - 1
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
        raise ValueError(
            f"Expected nonempty vocabulary and labels matching logits: {logits.shape=}, {labels.shape=}"
        )

    fused_logprobs = (
        fp32_head and logits.dtype == torch.float32 and not is_in_batch_invariant_mode()
    )
    entropy = None
    if (fused_logprobs or compute_entropy) and cuda_selected_logprobs_supported(
        logits, labels
    ):
        if fused_logprobs:
            return cuda_selected_logprobs(
                logits, labels, compute_entropy=compute_entropy
            )
        # Native CE supplies the policy gradient. The fused kernel reads the
        # same logits for the diagnostic only.
        _, entropy = cuda_selected_logprobs(
            logits.detach(), labels, compute_entropy=True
        )
    elif compute_entropy:
        entropy = _entropy_from_logits(logits)

    # Compute entropy before CE so fallback scratch does not overlap saved CE tensors.
    logprobs = -F.cross_entropy(
        logits.float().reshape(batch_size * seq_len, vocab_size),
        labels.reshape(batch_size * seq_len),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).reshape(batch_size, seq_len)
    return logprobs, entropy
