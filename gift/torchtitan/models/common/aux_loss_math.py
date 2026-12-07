"""Stateless auxiliary loss math shared across model integrations."""

import math
from typing import NamedTuple

import torch

from torchtitan.config.schema.models.common.moe.const import ScoreFunc


class SequenceAuxLossStatistics(NamedTuple):
    """Original-row sums; only probability sums carry local gradients."""

    expert_counts: torch.Tensor
    probability_sums: torch.Tensor
    token_counts: torch.Tensor


class RouterZLossStatistics(NamedTuple):
    """Original-row penalty sums and their token population counts."""

    penalty_sums: torch.Tensor
    token_counts: torch.Tensor


def align_token_mask(
    per_token: torch.Tensor,
    token_mask: torch.Tensor,
    *,
    feature_dim: bool = False,
) -> torch.Tensor:
    """Broadcast physical token axes over trailing head axes."""
    shape = per_token.shape[:-1] if feature_dim else per_token.shape
    token_mask = token_mask.reshape(
        token_mask.shape + (1,) * (len(shape) - token_mask.ndim)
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
    weights: torch.Tensor | None = None,
    num_leading_axes: int = 0,
    abs_zero_grad: int = 0,
    row_token_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """z-loss on hidden magnitude, averaged over original batch rows.

    Penalizes large activations. Computed in float32 (``logsumexp`` + square can
    round/overflow in bf16 at large feature dims). Positions within each row are
    averaged before rows are averaged; masked positions do not enter its count.
    ``token_mask`` selects physical inputs; ``weights`` controls normalization.
    """
    if num_leading_axes:
        h = h.movedim((num_leading_axes, num_leading_axes + 1), (0, 1))
    if token_mask is not None:
        aligned = align_token_mask(h, token_mask, feature_dim=True)
        h = torch.where(aligned.unsqueeze(-1), h, 0)
    per_token = hidden_z_loss_per_token(h, coef=coef, abs_zero_grad=abs_zero_grad)
    if h.ndim > 3:
        per_token = per_token.mean(dim=tuple(range(2, per_token.ndim)))
    return reduce_token_rows(
        per_token,
        token_mask,
        row_token_counts=row_token_counts,
        weights=weights,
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
    return coef * logsumexp_square(hidden_magnitude(h, abs_zero_grad=abs_zero_grad))


def hidden_magnitude(h: torch.Tensor, *, abs_zero_grad: int) -> torch.Tensor:
    # The LLMF fused kernel chooses the positive subgradient at exactly zero.
    return torch.where(h < 0, -h, h) if abs_zero_grad == 1 else h.abs()


def reduce_token_rows(
    per_token: torch.Tensor,
    token_mask: torch.Tensor | None,
    *,
    row_token_counts: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce token penalties with batch/sequence axes already aligned.

    Empty rows keep their outer row weight and contribute zero.
    Supplied row counts cover the complete invocation, including all LM-head chunks.
    """
    selected = (
        torch.where(token_mask, per_token, 0) if token_mask is not None else per_token
    )
    if weights is not None:
        return (selected * weights).sum()
    axes = tuple(range(1, per_token.ndim))
    row_sums = selected.sum(dim=axes)
    if row_token_counts is not None:
        if (
            row_token_counts.dtype != torch.int64
            or row_token_counts.shape != row_sums.shape
        ):
            raise ValueError(
                "row_token_counts must be int64 with one count per input row"
            )
        counts = row_token_counts.clamp_min(1)
    elif token_mask is not None:
        counts = token_mask.sum(dim=axes, dtype=torch.int64).clamp_min(1)
    else:
        counts = max(math.prod(per_token.shape[1:]), 1)
    return (row_sums / counts).sum() / max(per_token.shape[0], 1)


def final_hidden_z_loss(
    hidden: torch.Tensor,
    counts: torch.Tensor,
    *,
    coef: float,
    token_mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean per-row penalties with explicit physical validity and target counts."""
    return hidden_z_loss(
        hidden,
        coef=coef,
        token_mask=token_mask,
        row_token_counts=counts,
        weights=weights,
    )


def router_probabilities(
    scores_BLE: torch.Tensor, *, score_func: ScoreFunc
) -> torch.Tensor:
    """Normalize pre-bias router scores over experts in FP32."""
    scores = scores_BLE.float()
    if score_func == ScoreFunc.SIGMOID:
        return scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
    return scores


def _sum_router_rows(
    values: torch.Tensor, row_slices: tuple[slice, ...] | None
) -> torch.Tensor:
    if row_slices is None:
        return values.sum(dim=1)
    return torch.stack(
        [values[:, row].sum(dim=1) for row in row_slices], dim=1
    ).flatten(0, 1)


def _router_token_mask(
    reference: torch.Tensor, token_mask: torch.Tensor | None
) -> torch.Tensor:
    if reference.ndim != 3 or reference.shape[-1] == 0:
        raise ValueError("Router statistics require inputs shaped [B,S,E] with E > 0")
    if token_mask is None:
        return torch.ones_like(reference[..., 0], dtype=torch.bool)
    if token_mask.shape != reference.shape[:2] or token_mask.dtype != torch.bool:
        raise ValueError("Router statistics require a boolean mask matching [B,S]")
    return token_mask


def expert_selection_counts(
    expert_ids_BLK: torch.Tensor,
    *,
    num_experts: int,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Count top-k selections per input row, excluding masked tokens."""
    num_rows, length, top_k = expert_ids_BLK.shape
    if token_mask is None:
        weights = torch.ones(
            num_rows, length * top_k, dtype=torch.float32, device=expert_ids_BLK.device
        )
    else:
        weights = (
            token_mask.to(torch.float32)
            .unsqueeze(-1)
            .expand(num_rows, length, top_k)
            .reshape(num_rows, length * top_k)
        )
    counts = torch.zeros(
        num_rows, num_experts, dtype=torch.float32, device=expert_ids_BLK.device
    )
    return counts.scatter_add_(
        1, expert_ids_BLK.reshape(num_rows, length * top_k), weights
    )


def sequence_aux_loss_statistics(
    scores_BLE: torch.Tensor,
    *,
    top_k: int,
    score_func: ScoreFunc,
    token_mask: torch.Tensor | None = None,
    row_slices: tuple[slice, ...] | None = None,
) -> SequenceAuxLossStatistics:
    """Prepare local sums, optionally for multiple original rows per input row."""
    mask = _router_token_mask(scores_BLE, token_mask)
    scores = torch.where(mask.unsqueeze(-1), scores_BLE.float(), 0)
    ids = scores.topk(top_k, dim=-1, sorted=False).indices
    num_experts = scores.shape[-1]
    if row_slices is None:
        expert_counts = expert_selection_counts(
            ids, num_experts=num_experts, token_mask=mask
        )
    else:
        counts_by_row = [
            expert_selection_counts(
                ids[:, row], num_experts=num_experts, token_mask=mask[:, row]
            )
            for row in row_slices
        ]
        expert_counts = torch.stack(counts_by_row, dim=1).flatten(0, 1)
    probabilities = router_probabilities(scores, score_func=score_func)
    return SequenceAuxLossStatistics(
        expert_counts,
        _sum_router_rows(probabilities, row_slices),
        _sum_router_rows(mask.to(torch.int64), row_slices),
    )


def _sequence_aux_loss_from_means(
    frequencies: torch.Tensor, means: torch.Tensor, *, coef: float
) -> torch.Tensor:
    return coef * (frequencies * means).sum(dim=-1).mean()


def sequence_aux_loss_from_statistics(
    statistics: SequenceAuxLossStatistics, *, top_k: int, coef: float
) -> torch.Tensor:
    """Normalize local probability sums using complete original-row counts.

    Token and expert counts must cover the complete population. Probability sums
    remain local so summing scalar contributions preserves the objective gradient.
    """
    if (
        statistics.expert_counts.ndim != 2
        or statistics.probability_sums.shape != statistics.expert_counts.shape
        or statistics.token_counts.dtype != torch.int64
        or statistics.token_counts.shape != statistics.expert_counts.shape[:1]
    ):
        raise ValueError(
            "Sequence auxiliary statistics require matching [B,E] sums and int64 [B] counts"
        )
    counts = statistics.token_counts.clamp_min(1).unsqueeze(-1)
    num_experts = statistics.expert_counts.shape[-1]
    frequencies = statistics.expert_counts * (num_experts / top_k) / counts
    means = statistics.probability_sums / counts
    return _sequence_aux_loss_from_means(frequencies, means, coef=coef)


def sequence_aux_loss(
    scores_BLE: torch.Tensor,
    *,
    top_k: int,
    score_func: ScoreFunc,
    coef: float,
    token_mask: torch.Tensor | None = None,
    sequence_shape: tuple[int, int] | None = None,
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
        sequence_shape: Original row shape consumed by parallelism adapters.

    Per sequence in the batch::

        f_i = E * (# times expert i is selected) / (L * top_k)   # greedy top-k, unbiased
        P_i = mean_over_L( normalized score of expert i )
        aux = coef * mean_over_B( sum_i f_i * P_i )

    Only ``P`` carries gradient (``f`` comes from discrete top-k indices), so the loss pushes
    the routed probability mass toward balance.
    """

    _, length, num_experts = scores_BLE.shape
    scores = scores_BLE.float()
    ids = torch.topk(scores, k=top_k, dim=-1, sorted=False).indices
    probabilities = router_probabilities(scores, score_func=score_func)
    mask = None if token_mask is None else token_mask.to(torch.float32).unsqueeze(-1)
    if mask is not None:
        probabilities = probabilities * mask
    frequencies = expert_selection_counts(
        ids, num_experts=num_experts, token_mask=token_mask
    )
    frequencies = frequencies / (length * top_k / num_experts)
    means = probabilities.mean(dim=1)
    if mask is not None:
        # Keep the original rescale order so all-true masks scale by exactly 1.0.
        scale = length / mask.sum(dim=1).clamp(min=1.0)
        frequencies = frequencies * scale
        means = means * scale
    return _sequence_aux_loss_from_means(frequencies, means, coef=coef)


def router_z_loss_per_token(
    router_logits_BLE: torch.Tensor, *, token_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Compute unscaled FP32 router penalties after masking invalid logits."""
    logits = router_logits_BLE.float()
    if token_mask is not None:
        aligned = align_token_mask(logits, token_mask, feature_dim=True)
        logits = torch.where(aligned.unsqueeze(-1), logits, 0)
    return logsumexp_square(logits)


def router_z_loss_statistics(
    router_logits_BLE: torch.Tensor,
    *,
    token_mask: torch.Tensor | None = None,
    row_slices: tuple[slice, ...] | None = None,
) -> RouterZLossStatistics:
    """Prepare local penalties and counts without changing their gradient ownership."""
    mask = _router_token_mask(router_logits_BLE, token_mask)
    values = torch.where(
        mask, router_z_loss_per_token(router_logits_BLE, token_mask=mask), 0
    )
    return RouterZLossStatistics(
        _sum_router_rows(values, row_slices),
        _sum_router_rows(mask.to(torch.int64), row_slices),
    )


def router_z_loss_from_statistics(
    statistics: RouterZLossStatistics, *, coef: float
) -> torch.Tensor:
    """Normalize local penalty sums using complete original-row token counts."""
    if (
        statistics.penalty_sums.ndim != 1
        or statistics.token_counts.dtype != torch.int64
        or statistics.token_counts.shape != statistics.penalty_sums.shape
    ):
        raise ValueError(
            "Router z-loss statistics require [B] sums and int64 [B] counts"
        )
    return (
        coef * (statistics.penalty_sums / statistics.token_counts.clamp_min(1)).mean()
    )


def router_z_loss(
    router_logits_BLE: torch.Tensor,
    *,
    coef: float,
    token_mask: torch.Tensor | None = None,
    sequence_shape: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Router z-loss: ``coef * logsumexp(router_logits, dim=-1)**2``, mean over tokens.

    Penalizes large router gate logits (the pre-activation gate output, not the
    softmax/sigmoid scores). Computed in float32 for stability (the gate already
    runs under a float32 autocast, so ``.float()`` is a no-op safeguard).
    Optional original row shape is consumed by parallelism adapters.
    """
    per_token = coef * router_z_loss_per_token(router_logits_BLE, token_mask=token_mask)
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
