"""Immutable batch context shared by forwards and deferred losses."""

from typing import NamedTuple

import torch


class BatchMetadata(NamedTuple):
    """Per-microbatch context; borrowed tensors must not be mutated.

    Raw source counts remain int64 [B], including after CP sequence sharding.
    Input horizons select physical origins within one document; CE eligibility
    is computed by the loss owner under its explicit document policy.
    """

    # Per-MTP-head context; empty during evaluation.
    mtp_heads: tuple["BatchMetadata", ...] = ()
    # [B, S] document-local or sequential input positions.
    positions: torch.Tensor | None = None
    # [B, S] physical inputs; None means every position is real.
    token_mask: torch.Tensor | None = None
    # [B, S] source supervision before shifting and boundary masking.
    token_labels_mask: torch.Tensor | None = None
    # Int64 [B] supervised source counts before causal alignment.
    pre_shift_target_counts: torch.Tensor | None = None
    # [B, S] origins with a complete input horizon within one document.
    input_horizon_mask: torch.Tensor | None = None
