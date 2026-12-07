"""Finalization shared by the bit histogram and sorted radix keys."""

import math
from collections.abc import Callable
from functools import cache

import torch

from torchtitan.callbacks.metrics.stat_ops import _EPS
from torchtitan.config.schema.callbacks.metrics.sample import StatOpConfig, StatOpName


@cache
def compile_kernel(function: Callable) -> Callable:
    return torch.compile(function, fullgraph=True, dynamic=True)


def sum_from_limbs(limbs: torch.Tensor, unit_exponent: int) -> torch.Tensor:
    """Carry signed base-65536 digits before rounding the global sum to FP64."""
    carry = torch.zeros_like(limbs[:, 0])
    digits = []
    for limb in limbs.unbind(-1):
        coefficient = limb + carry
        carry = (coefficient + 32768) >> 16
        digits.append(coefficient - (carry << 16))
    digits = torch.stack([*digits, carry], -1)
    index = torch.arange(digits.size(-1), device=digits.device)
    top = torch.where(digits != 0, index, 0).amax(-1, keepdim=True)
    # Scale relative to the leading digit so the FP64 path also handles
    # subnormals and cancellation near its largest finite exponent.
    scaled = torch.ldexp(digits.double(), ((index - top) * 16).clamp_max(0))
    return torch.ldexp(scaled.sum(-1), top.squeeze(-1) * 16 + unit_exponent)


def quantile_probability(stat: StatOpConfig) -> float:
    q = 0.5 if stat.op == StatOpName.MIN_MEDIAN_RATIO or stat.q is None else stat.q
    if not 0 <= q <= 1:
        raise ValueError("quantile() q must be in the range [0, 1]")
    return q


def quantile_ranks(size: torch.Tensor, q: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the two interpolation ranks, the minimum rank, and the fractional offset."""
    position = (size - 1).clamp_min(0).double() * q
    lower = position.floor()
    ranks = torch.stack(
        (lower.long(), position.ceil().long(), torch.zeros_like(size)), -1
    )
    return ranks, position - lower


def gini_from_sums(
    size: torch.Tensor,
    total: torch.Tensor,
    weighted: torch.Tensor,
    invalid: torch.Tensor,
) -> torch.Tensor:
    result = (
        2 * weighted / (size * total.abs().clamp_min(_EPS)) - (size + 1).double() / size
    )
    return torch.where(size == 0, 0, result).masked_fill(invalid, math.nan)
