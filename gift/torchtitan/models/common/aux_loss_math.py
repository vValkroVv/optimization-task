"""Stateless auxiliary loss math shared across model integrations."""

import math

import torch

from torchtitan.config.schema.models.common.moe.const import ScoreFunc


def align_token_mask(
    per_token: torch.Tensor,
    token_mask: torch.Tensor,
    *,
    feature_dim: bool = False,
    num_leading_axes: int = 0,
) -> torch.Tensor:
    """Align physical token axes before any head/feature broadcasting.

    Tokens lead ordinary activations (BLD/BLHD). Stacked MTP outputs declare
    one leading head axis.
    """
    shape = per_token.shape[:-1] if feature_dim else per_token.shape
    token_mask = token_mask.reshape(
        (1,) * num_leading_axes
        + token_mask.shape
        + (1,) * (len(shape) - token_mask.ndim - num_leading_axes)
    )
    return token_mask.broadcast_to(shape)


def logsumexp_square(values: torch.Tensor) -> torch.Tensor:
    """Compute ``logsumexp(values, dim=-1) ** 2`` with FP32 row math.

    ``values`` may have any leading shape, including a dynamic empty row axis;
    its final feature axis must be nonempty. Detaching the row maximum keeps the
    stabilization value out of autograd while preserving the LSE gradient.
    """
    values = values.float()
    maximum = values.amax(dim=-1, keepdim=True).detach()
    maximum = maximum.masked_fill(torch.isinf(maximum), 0)
    lse = (values - maximum).exp().sum(dim=-1).log() + maximum.squeeze(-1)
    return lse.square()


def hidden_z_loss(
    h: torch.Tensor,
    *,
    coef: float,
    token_mask: torch.Tensor | None = None,
    num_leading_axes: int = 0,
    abs_zero_grad: int = 0,
    row_token_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """z-loss on hidden magnitude, averaged over original batch rows.

    Penalizes large activations. Computed in float32 (``logsumexp`` + square can
    round/overflow in bf16 at large feature dims). Positions within each row are
    averaged before rows are averaged; masked positions do not enter its count.
    """
    if token_mask is not None:
        aligned = align_token_mask(
            h, token_mask, feature_dim=True, num_leading_axes=num_leading_axes
        )
        h = torch.where(aligned.unsqueeze(-1), h, 0)
    per_token = hidden_z_loss_per_token(h, coef=coef, abs_zero_grad=abs_zero_grad)
    return reduce_token_rows(
        per_token,
        token_mask,
        num_leading_axes=num_leading_axes,
        row_token_counts=row_token_counts,
    )


def hidden_z_loss_per_token(
    h: torch.Tensor,
    *,
    coef: float,
    abs_zero_grad: int = 0,
    abs_in_fp32: bool = True,
) -> torch.Tensor:
    """Compute the hidden magnitude penalty with FP32 LSE and square math."""
    # Preserve backward rounding: generic abs uses FP32, expert abs stays native.
    if abs_in_fp32:
        h = h.float()
    # The LLMF fused kernel chooses the positive subgradient at exactly zero.
    magnitude = torch.where(h < 0, -h, h) if abs_zero_grad == 1 else h.abs()
    return coef * logsumexp_square(magnitude)


def reduce_token_rows(
    per_token: torch.Tensor,
    token_mask: torch.Tensor | None,
    *,
    num_leading_axes: int = 0,
    row_token_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce positions while retaining the original leading storage-row unit.

    Extra activation axes (attention or MTP heads) average within a physical
    position. Empty rows keep their outer row weight and contribute zero.
    Supplied row counts cover the complete invocation, including all LM-head chunks.
    """
    mask = (
        align_token_mask(per_token, token_mask, num_leading_axes=num_leading_axes)
        if token_mask is not None
        else None
    )
    selected = torch.where(mask, per_token, 0) if mask is not None else per_token
    num_token_axes = (
        token_mask.ndim
        if token_mask is not None
        else min(2, per_token.ndim - num_leading_axes)
    )
    extra_positions = math.prod(
        per_token.shape[:num_leading_axes]
        + per_token.shape[num_leading_axes + num_token_axes :]
    )
    batch_axis = num_leading_axes
    axes = tuple(axis for axis in range(per_token.ndim) if axis != batch_axis)
    row_sums = selected.sum(dim=axes)
    if row_token_counts is None:
        counts = (
            mask.sum(dim=axes, dtype=torch.int64)
            if mask is not None
            else max(math.prod([per_token.shape[axis] for axis in axes]), 1)
        )
    else:
        counts = row_token_counts * max(extra_positions, 1)
    denominator = max(per_token.shape[batch_axis], 1)
    if isinstance(counts, torch.Tensor):
        counts = counts.clamp_min(1)
    return (row_sums / counts).sum() / denominator


def final_hidden_z_loss(
    hidden: torch.Tensor,
    counts: torch.Tensor,
    *,
    coef: float,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean per-row penalties after pre-shift target-count correction."""
    if token_mask is not None:
        aligned = align_token_mask(hidden, token_mask, feature_dim=True)
        hidden = torch.where(aligned.unsqueeze(-1), hidden, 0)
    per_token = hidden_z_loss_per_token(hidden, coef=coef)
    return reduce_token_rows(per_token, token_mask, row_token_counts=counts)


def sequence_aux_loss(
    scores_BLE: torch.Tensor,
    *,
    top_k: int,
    score_func: ScoreFunc,
    coef: float,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """DeepSeek-V3 sequence-wise auxiliary load-balancing loss.

    Args:
        scores_BLE: Router scores ``(B, L, E)`` — the grad-connected, **pre-bias**
            softmax/sigmoid gate output.
        top_k: Experts selected per token.
        score_func: Router scoring function (sigmoid scores are re-normalized per token;
            softmax scores already sum to 1 over experts).
        coef: Loss weight (``router_aux_loss_coef``).
        token_mask: Boolean mask ``(B, L)`` selecting tokens used to compute
            expert selection frequencies ``f_i`` and mean router scores ``P_i``.
            Include all non-padding input tokens, including prompt tokens excluded
            from the main SFT loss: they also pass through the experts.
            ``False`` excludes a position from both statistics and their token
            counts. ``None`` includes every position, including padding.

    Per sequence in the batch::

        f_i = E * (# times expert i is selected) / (L * top_k)   # greedy top-k, unbiased
        P_i = mean_over_L( normalized score of expert i )
        aux = coef * mean_over_B( sum_i f_i * P_i )

    Only ``P`` carries gradient (``f`` comes from discrete top-k indices), so the loss pushes
    the routed probability mass toward balance.
    """

    def _seq_aux_dots(
        scores_BLE: torch.Tensor, token_mask_BL: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Per-sequence ``sum_i f_i * P_i`` on a plain, full-``L`` tensor; returns ``(B,)``."""
        B, L, E = scores_BLE.shape
        scores_f = scores_BLE.float()

        _, aux_ids_BLK = torch.topk(scores_f, k=top_k, dim=-1, sorted=False)
        if score_func == ScoreFunc.SIGMOID:
            probs_BLE = scores_f / (scores_f.sum(dim=-1, keepdim=True) + 1e-20)
        else:  # softmax scores already sum to 1 over experts
            probs_BLE = scores_f

        if token_mask_BL is None:
            weights = torch.ones(
                B, L * top_k, dtype=torch.float32, device=scores_BLE.device
            )
        else:
            mask_BL1 = token_mask_BL.to(torch.float32).unsqueeze(-1)
            weights = mask_BL1.expand(B, L, top_k).reshape(B, L * top_k)
            probs_BLE = probs_BLE * mask_BL1

        ce_BE = torch.zeros(B, E, dtype=torch.float32, device=scores_BLE.device)
        ce_BE.scatter_add_(1, aux_ids_BLK.reshape(B, L * top_k), weights)
        ce_BE = ce_BE / (L * top_k / E)
        probs_mean_BE = probs_BLE.mean(dim=1)

        if token_mask_BL is not None:
            # Rescale both all-L averages to per-real-token. As a rescale rather
            # than a different divisor, an all-true mask scales by exactly 1.0.
            scale_B1 = L / mask_BL1.sum(dim=1).clamp(min=1.0)
            ce_BE = ce_BE * scale_B1
            probs_mean_BE = probs_mean_BE * scale_B1

        return (ce_BE * probs_mean_BE).sum(dim=1)

    seq_dots_B = _seq_aux_dots(scores_BLE, token_mask)

    return coef * seq_dots_B.mean()


def router_z_loss(
    router_logits_BLE: torch.Tensor,
    *,
    coef: float,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Router z-loss: ``coef * logsumexp(router_logits, dim=-1)**2``, mean over tokens.

    Penalizes large router gate logits (the pre-activation gate output, not the
    softmax/sigmoid scores). Computed in float32 for stability (the gate already
    runs under a float32 autocast, so ``.float()`` is a no-op safeguard).
    """
    logits = router_logits_BLE.float()
    if token_mask is not None:
        aligned = align_token_mask(logits, token_mask, feature_dim=True)
        logits = torch.where(aligned.unsqueeze(-1), logits, 0)
    per_token = coef * logsumexp_square(logits)
    return reduce_token_rows(per_token, token_mask)


def expert_hidden_z_loss(
    h_RF: torch.Tensor,
    coef: float,
    *,
    token_mask: torch.Tensor,
    assignment_count: torch.Tensor,
) -> torch.Tensor:
    """Projection penalty over physical routed assignments, in float32."""
    h_RF = torch.where(token_mask.unsqueeze(-1), h_RF, 0)
    per_row = hidden_z_loss_per_token(
        h_RF, coef=coef, abs_zero_grad=0, abs_in_fp32=False
    )
    return torch.where(token_mask, per_row, 0).sum() / assignment_count.clamp_min(1)


def vocabulary_z_loss_per_token(
    logits: torch.Tensor, labels: torch.Tensor, *, ignore_index: int
) -> torch.Tensor:
    ignored = labels == ignore_index
    logits = torch.where(ignored.unsqueeze(-1), 0, logits)
    penalties = logsumexp_square(logits)
    return torch.where(ignored, 0, penalties)
