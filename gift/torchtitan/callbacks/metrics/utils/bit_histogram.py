"""Count BF16 and FP16 bit patterns in bounded workspace."""

import math
from collections.abc import Iterator
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from torchtitan.callbacks.metrics.stat_ops import _ACC_DTYPE
from torchtitan.callbacks.metrics.utils.order_statistics import (
    compile_kernel,
    gini_from_sums,
    quantile_probability,
    quantile_ranks,
    sum_from_limbs,
)
from torchtitan.config.schema.callbacks.metrics.sample import StatOpConfig, StatOpName

_NUM_16BIT_CODES = 2**16
_SIGN_BIT = 2**15
_EXACT_COUNT_PARTITIONS = 32
_EXACT_PARTITION_MIN_ELEMENTS = 2**18
_WORKSPACE_BUDGET_BYTES = 2 * 1024**3
# Headroom for allocator rounding and backend scratch space.
_WORKSPACE_RESERVE_BYTES = 128 * 1024**2
_WORKSPACE_BYTES_PER_BIN = 64


def max_histograms_per_tile() -> int:
    # Keep half the available workspace for streaming input blocks.
    available = _WORKSPACE_BUDGET_BYTES - _WORKSPACE_RESERVE_BYTES
    return max(1, available // (2 * _WORKSPACE_BYTES_PER_BIN * _NUM_16BIT_CODES))


def _histogram_block_elements(
    device: torch.device, *, num_bins: int, extra_bytes: int = 0
) -> int:
    # Allow eight 64-bit arrays per bin, including histogram finalization.
    available_bytes = (
        _WORKSPACE_BUDGET_BYTES
        - _WORKSPACE_RESERVE_BYTES
        - _WORKSPACE_BYTES_PER_BIN * num_bins
        - extra_bytes
    )
    # Up to five live 64-bit vectors, boolean masks, and an input packing copy.
    bytes_per_element = 48
    if device.type == "cuda" and torch.are_deterministic_algorithms_enabled():
        # Deterministic scatter_add also materializes and sorts indices.
        bytes_per_element = 128
    block_elements = available_bytes // bytes_per_element
    if block_elements < 1:
        raise ValueError("Histogram tile exceeds the 2 GiB workspace")
    return block_elements


def bounded_slices(
    shape: tuple[int, ...], max_elements: int
) -> Iterator[tuple[slice, ...]]:
    """Tile tensor dimensions with basic slices, preserving strides and bounding each tile."""
    numel = math.prod(shape)
    if numel == 0:
        return
    if numel <= max_elements:
        yield (slice(None),) * len(shape)
        return

    dim = max(range(len(shape)), key=shape.__getitem__)
    width = max(1, max_elements // (numel // shape[dim]))
    rest = shape[:dim] + shape[dim + 1 :]
    for start in range(0, shape[dim], width):
        length = min(width, shape[dim] - start)
        for other in bounded_slices(rest, max_elements // length):
            yield (*other[:dim], slice(start, start + length), *other[dim:])


def _blocks(
    value: torch.Tensor,
    *,
    block_elements: int,
    token_mask: torch.Tensor | None = None,
    per_sequence: bool = False,
) -> Iterator[tuple[torch.Tensor, torch.Tensor | None]]:
    if value.numel() == 0:
        return
    if per_sequence:
        width = max(1, block_elements // math.prod(value.shape[:-1]))
        for start in range(0, value.size(-1), width):
            part = slice(start, start + width)
            yield (
                value[..., part],
                token_mask[..., part] if token_mask is not None else None,
            )
        return
    if token_mask is None and value.is_contiguous():
        for block in value.reshape(-1).split(block_elements):
            yield block, None
        return
    if value.numel() <= block_elements:
        yield value, token_mask
        return
    for tile in bounded_slices(value.shape, block_elements):
        yield value[tile], token_mask[tile] if token_mask is not None else None


@dataclass(slots=True)
class OrderHistogram:
    counts: torch.Tensor
    sums: torch.Tensor
    values: torch.Tensor
    fraction_bits: int | None = None
    _cumulative: torch.Tensor | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def compute(self, stat: StatOpConfig) -> torch.Tensor:
        if self._cumulative is None:
            self._cumulative = self.counts.cumsum(-1)
        return self._compute(
            stat, self._cumulative, compile_kernels=self.counts.is_cuda
        )

    def _compute(
        self,
        stat: StatOpConfig,
        cumulative: torch.Tensor,
        *,
        compile_kernels: bool = False,
    ) -> torch.Tensor:
        shape = self.counts.shape[:-1]
        num_bins = self.counts.size(-1)
        kernel_shape = (-1, num_bins) if self.counts.ndim > 2 else self.counts.shape
        counts = self.counts.reshape(kernel_shape)
        cumulative = cumulative.reshape(kernel_shape)
        values = self.values.flatten(0, -2) if self.values.ndim > 2 else self.values
        if stat.op == StatOpName.GINI:
            compute_gini = compile_kernel(_gini) if compile_kernels else _gini
            sums = self.sums.reshape(kernel_shape)
            if self.fraction_bits is None:
                total = sums.sum(-1)
            else:
                get_total = (
                    compile_kernel(_histogram_total)
                    if compile_kernels
                    else _histogram_total
                )
                total = get_total(counts, self.fraction_bits)
            return compute_gini(counts, cumulative, values, sums, total).reshape(shape)

        ratio = stat.op == StatOpName.MIN_MEDIAN_RATIO
        q = quantile_probability(stat)
        compute_rank = (
            compile_kernel(_rank_metrics) if compile_kernels else _rank_metrics
        )
        if compile_kernels:
            torch._dynamo.mark_static(cumulative, cumulative.ndim - 1)
        quantile, min_median_ratio = compute_rank(counts, cumulative, values, q)
        return (min_median_ratio if ratio else quantile).reshape(shape)


def _histogram_total(counts: torch.Tensor, fraction_bits: int) -> torch.Tensor:
    """Sum equal-magnitude signed counts before scaling by their exponents."""
    negative, positive = counts.reshape(-1, _NUM_16BIT_CODES).chunk(2, dim=-1)
    fractions = 1 << fraction_bits
    net = (positive - negative.flip((-1,))).reshape(len(positive), -1, fractions)
    fraction = torch.arange(fractions, device=counts.device)
    coefficients = (net * fraction).sum(-1)
    normal = coefficients[:, 1:-1] + (net[:, 1:-1].sum(-1) << fraction_bits)
    # Subnormals and the smallest normals have the same unit exponent.
    normal[:, 0] += coefficients[:, 0]
    groups = torch.nn.functional.pad(normal, (0, 2)).reshape(len(positive), -1, 16)
    shift = torch.arange(16, device=counts.device)
    low = (((groups & 65535) << shift) & 65535).sum(-1)
    high = (groups >> (16 - shift)).sum(-1)
    limbs = torch.nn.functional.pad(low, (0, 1)) + torch.nn.functional.pad(high, (1, 0))
    return sum_from_limbs(limbs, -133 if fraction_bits == 7 else -24).reshape(
        counts.shape[:-1]
    )


def _gini(
    counts: torch.Tensor,
    cumulative: torch.Tensor,
    values: torch.Tensor,
    sums: torch.Tensor,
    total: torch.Tensor,
) -> torch.Tensor:
    size = cumulative[..., -1]
    # The mean rank of a bucket is exact when its values are equal.
    rank = cumulative - (counts - 1).to(_ACC_DTYPE) * 0.5
    invalid = ((counts != 0) & ~values.isfinite()).any(-1)
    return gini_from_sums(size, total, (rank * sums).sum(-1), invalid)


def _rank_metrics(
    counts: torch.Tensor,
    cumulative: torch.Tensor,
    values: torch.Tensor,
    q: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    size = cumulative[..., -1]
    ranks, fraction = quantile_ranks(size, q)
    bins = torch.searchsorted(cumulative, ranks, right=True).clamp_max(
        counts.size(-1) - 1
    )
    lower = values.expand_as(cumulative).gather(-1, bins)
    quantile = torch.lerp(lower[..., 0], lower[..., 1], fraction)
    quantile = quantile.masked_fill(
        ((counts != 0) & values.isnan()).any(-1) | (size == 0), math.nan
    )
    return quantile, torch.where(quantile > 0, lower[..., 2] / quantile, math.inf)


def _accumulate_exact(
    counts: torch.Tensor,
    codes: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    partitioned: bool = False,
) -> None:
    if counts.ndim == 1:
        codes = codes.reshape(-1)
        if mask is not None:
            mask = mask.reshape(-1)
    # Reverse the negative encodings and put them before the positive codes.
    bits = codes.to(torch.int32)
    indices = torch.where(bits < 0, -1 - bits, _SIGN_BIT + bits).to(torch.int64)
    if partitioned:
        # Distribute identical keys across counters, including within one warp.
        positions = torch.arange(codes.numel(), device=codes.device)
        indices = (
            indices + positions.remainder(_EXACT_COUNT_PARTITIONS) * _NUM_16BIT_CODES
        )
    counts.scatter_add_(
        -1,
        indices,
        counts.new_ones(()).expand_as(indices)
        if mask is None
        else mask.to(counts.dtype),
    )


def _exact_table(
    counts: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.arange(_NUM_16BIT_CODES, device=counts.device, dtype=torch.int32)
    bits = torch.where(
        indices < _SIGN_BIT, _NUM_16BIT_CODES - 1 - indices, indices - _SIGN_BIT
    ).to(torch.int16)
    values = bits.view(dtype).to(_ACC_DTYPE)
    return counts * values.masked_fill(counts == 0, 0), values


def build_bit_histogram(
    value: torch.Tensor,
    group: dist.ProcessGroup | None,
    token_mask: torch.Tensor | None,
    per_sequence: bool,
) -> OrderHistogram:
    outer = value.shape[:-1] if per_sequence else ()
    partitioned = (
        value.is_cuda
        and not per_sequence
        and value.numel() >= _EXACT_PARTITION_MIN_ELEMENTS
        and not torch.are_deterministic_algorithms_enabled()
    )
    partial_shape = (_EXACT_COUNT_PARTITIONS, _NUM_16BIT_CODES)
    block_elements = _histogram_block_elements(
        value.device,
        num_bins=math.prod(outer) * _NUM_16BIT_CODES,
        extra_bytes=math.prod(partial_shape) * torch.int32.itemsize
        if partitioned
        else 0,
    )
    counts = value.new_zeros((*outer, _NUM_16BIT_CODES), dtype=torch.int64)
    partial = None
    if partitioned:
        # Each block starts fresh, so even one hot bin fits in int32.
        block_elements = min(block_elements, torch.iinfo(torch.int32).max)
        partial = value.new_empty(partial_shape, dtype=torch.int32)
    accumulate = (
        compile_kernel(_accumulate_exact) if value.is_cuda else _accumulate_exact
    )
    for block, mask in _blocks(
        value,
        block_elements=block_elements,
        token_mask=token_mask,
        per_sequence=per_sequence,
    ):
        codes = block.view(torch.int16)
        if partial is None:
            accumulate(counts, codes, mask)
        else:
            partial.zero_()
            accumulate(partial.flatten(), codes, mask, partitioned=True)
            counts.add_(partial.sum(dim=0, dtype=torch.int64))
    if group is not None:
        dist.all_reduce(counts, group=group)
    exact_table = compile_kernel(_exact_table) if value.is_cuda else _exact_table
    sums, values = exact_table(counts, value.dtype)
    return OrderHistogram(
        counts, sums, values, 7 if value.dtype == torch.bfloat16 else 10
    )
