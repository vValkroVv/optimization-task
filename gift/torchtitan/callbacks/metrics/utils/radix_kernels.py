"""Stable LSD radix passes on signed, sortable FP32 keys."""

from collections.abc import Callable

import torch
import triton
import triton.language as tl


@triton.jit
def _radix_pass(
    keys,
    histogram,
    output,
    width,
    num_blocks,
    SHIFT: tl.constexpr,
    SCATTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    row = tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    pos = block.to(tl.int64) * BLOCK + lane
    base = row.to(tl.int64) * width
    key = tl.load(keys + base + pos, mask=pos < width, other=0x7FFFFFFF)
    digit = ((key.to(tl.uint32) ^ 0x80000000) >> SHIFT) & 255
    bins = tl.arange(0, 256)
    counts = tl.histogram(digit.to(tl.int32), 256, mask=pos < width)
    hist_base = histogram + row.to(tl.int64) * 256 * num_blocks
    if SCATTER:
        # Sorting (digit, lane) preserves the incoming order for equal digits.
        ordered = tl.sort(digit * BLOCK + lane.to(tl.uint32), descending=False)
        source = (ordered % BLOCK).to(tl.int32)
        bucket = (ordered // BLOCK).to(tl.int32)
        starts = tl.cumsum(counts, 0) - counts
        ends = tl.load(hist_base + bins.to(tl.int64) * num_blocks + block)
        target = (
            tl.gather(ends - counts, bucket, 0) + lane - tl.gather(starts, bucket, 0)
        )
        tl.store(output + base + target, tl.gather(key, source, 0), mask=pos < width)
    else:
        tl.store(hist_base + bins.to(tl.int64) * num_blocks + block, counts)


def sort_fp32_keys(
    keys: torch.Tensor, *, scratch: torch.Tensor | None = None
) -> torch.Tensor:
    rows, width = keys.shape
    if width < 2 or rows == 0:
        return keys
    block = 1024
    tiles = (width + block - 1) // block
    if scratch is None:
        scratch = torch.empty_like(keys)
    # Prefixes are relative to a row. Use wide offsets for a very long capture.
    dtype = torch.int32 if width <= torch.iinfo(torch.int32).max else torch.int64
    counts = keys.new_empty((rows, 256 * tiles), dtype=dtype)
    with torch.cuda.device(keys.device):
        radix_pass: Callable[..., None] = _radix_pass[(tiles, rows)]
        for shift in (0, 8, 16, 24):
            radix_pass(keys, counts, scratch, width, tiles, shift, False, block)
            counts.cumsum_(-1)
            radix_pass(keys, counts, scratch, width, tiles, shift, True, block)
            keys, scratch = scratch, keys
    return keys


@triton.jit
def _gini_partials(keys, out, limbs, width, offset, num_blocks, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    row = tl.program_id(1)
    pos = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    key = tl.load(keys + row.to(tl.int64) * width + pos, pos < width, other=0x7FFFFFFF)
    bits = tl.where(key < 0, key ^ 0x7FFFFFFF, key)
    finite = (bits & 0x7FFFFFFF) < 0x7F800000
    value = tl.where(finite, bits.to(tl.float32, bitcast=True), 0.0).to(tl.float64)
    base = out + (row.to(tl.int64) * num_blocks + block) * 2
    tl.store(base, tl.sum(value * (pos + offset + 1).to(tl.float64), 0))
    tl.store(base + 1, tl.sum(tl.where(finite | (key == 0x7FFFFFFF), 0, 1), 0))

    exponent = (bits & 0x7FFFFFFF) >> 23
    shift = tl.maximum(exponent - 1, 0)
    slot = shift >> 4
    mantissa = (bits & 0x7FFFFF) | tl.where(exponent != 0, 1 << 23, 0)
    aligned = tl.where(finite, mantissa.to(tl.int64) << (shift % 16), 0)
    row_limbs = limbs + row.to(tl.int64) * 18
    # Sorted tiles usually share an exponent range. Reduce those digits in
    # registers; only tiles crossing a range boundary need per-lane atomics.
    first = tl.min(slot, 0)
    uniform = first == tl.max(slot, 0)
    for k in tl.static_range(3):
        digit = (aligned >> (16 * k)) & 65535
        digit = tl.where(bits < 0, -digit, digit)
        if uniform:
            tl.atomic_add(row_limbs + first + k, tl.sum(digit, 0), sem="relaxed")
        else:
            tl.atomic_add(row_limbs + slot + k, digit, mask=digit != 0, sem="relaxed")


def gini_moments(keys: torch.Tensor, offset: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = keys.shape
    block = 1024
    tiles = (width + block - 1) // block
    partials = keys.new_empty((rows, tiles, 2), dtype=torch.float64)
    limbs = keys.new_zeros((rows, 18), dtype=torch.int64)
    if rows and tiles:
        with torch.cuda.device(keys.device):
            partials_kernel: Callable[..., None] = _gini_partials[(tiles, rows)]
            partials_kernel(keys, partials, limbs, width, offset, tiles, block)
    return partials.sum(1), limbs
