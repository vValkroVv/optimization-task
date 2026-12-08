# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Iterable

import torch

ACTOR_ENTROPY_METRIC = "actor/entropy"


def sum_response_entropy(
    entropy: torch.Tensor, loss_mask: torch.Tensor
) -> torch.Tensor:
    """Return this rank's response-token entropy numerator."""
    return torch.where(loss_mask, entropy, 0.0).sum()


def aggregate_forward_backward_metrics(
    microbatch_metrics: Iterable[dict[str, float]],
    *,
    num_global_valid_tokens: int,
) -> dict[str, float]:
    """Aggregate rank-reduced actor outputs across the optimizer step."""
    metrics: dict[str, float] = {}
    for microbatch in microbatch_metrics:
        for key, value in microbatch.items():
            if key not in metrics:
                metrics[key] = value
            elif key.endswith("/max"):
                metrics[key] = max(metrics[key], value)
            elif key == ACTOR_ENTROPY_METRIC or key.endswith(("/mean", "/frac")):
                metrics[key] += value

    # Loss and drift shares are already normalized. Entropy is a raw sum
    # until all rank and microbatch contributions have been added.
    if ACTOR_ENTROPY_METRIC in metrics:
        metrics[ACTOR_ENTROPY_METRIC] /= max(num_global_valid_tokens, 1)
    return metrics
