"""Choose the exact order-statistic implementation and tile independent sequences."""

import torch
import torch.distributed as dist

from torchtitan.callbacks.metrics.stat_ops import _ACC_DTYPE
from torchtitan.callbacks.metrics.utils.bit_histogram import (
    bounded_slices,
    build_bit_histogram,
    max_histograms_per_tile,
    OrderHistogram,
)
from torchtitan.callbacks.metrics.utils.radix_order import RadixOrder
from torchtitan.config.schema.callbacks.metrics.sample import StatOpConfig

PreparedOrder = OrderHistogram | RadixOrder
_SHORT_LOCAL_SEQUENCE = 1024


def build_order_histogram(
    value: torch.Tensor,
    *,
    group: dist.ProcessGroup | None = None,
    token_mask: torch.Tensor | None = None,
    per_sequence: bool = False,
) -> PreparedOrder:
    if token_mask is not None:
        token_mask = token_mask.expand_as(value)
    if value.dtype in (
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
    ):
        value = value.bfloat16()
    if value.dtype in (torch.bfloat16, torch.float16):
        if not (
            per_sequence and group is None and value.size(-1) <= _SHORT_LOCAL_SEQUENCE
        ):
            return build_bit_histogram(value, group, token_mask, per_sequence)
        # A short local row fits in one sort tile. Widening is exact and
        # avoids initializing 65536 counters for every independent feature.
        value = value.float()
    if value.dtype in (torch.float32, torch.float64):
        return RadixOrder.build(
            value, per_sequence=per_sequence, token_mask=token_mask, group=group
        )
    raise ValueError(
        f"Order histograms require floating-point input, got {value.dtype}"
    )


def sequence_histogram_stats(
    value: torch.Tensor,
    dim: int,
    stats: tuple[StatOpConfig, ...],
    *,
    token_mask: torch.Tensor | None = None,
    group: dist.ProcessGroup | None = None,
) -> tuple[torch.Tensor, ...]:
    """Reduce each sequence independently, sharing bounded histogram tiles across stats."""
    # CP ranks must choose the same tiles even when local sequence lengths differ.
    data = value.movedim(dim, -1)
    if group is None and data.size(-1) <= _SHORT_LOCAL_SEQUENCE:
        max_sequences = max(1, (1 << 19) // max(1, data.size(-1)))
    else:
        max_sequences = max_histograms_per_tile()
    mask = (
        token_mask.expand_as(value).movedim(dim, -1) if token_mask is not None else None
    )
    outputs = tuple(data.new_empty(data.shape[:-1], dtype=_ACC_DTYPE) for _ in stats)

    for tile in bounded_slices(data.shape[:-1], max_sequences):
        order = build_order_histogram(
            data[tile],
            token_mask=mask[tile] if mask is not None else None,
            group=group,
            per_sequence=True,
        )
        for output, stat in zip(outputs, stats, strict=True):
            output[tile].copy_(order.compute(stat))
        del order  # Release this tile before building the next ordering.
    return outputs
