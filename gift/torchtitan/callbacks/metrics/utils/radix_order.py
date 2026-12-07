"""Exact order statistics over rank-partitioned FP32 and FP64 values."""

import math
from dataclasses import dataclass
from functools import cached_property

import torch
import torch.distributed as dist

from torchtitan.callbacks.metrics.utils.order_statistics import (
    compile_kernel,
    gini_from_sums,
    quantile_probability,
    quantile_ranks,
    sum_from_limbs,
)
from torchtitan.config.schema.callbacks.metrics.sample import StatOpConfig, StatOpName


def _sort_keys(
    keys: torch.Tensor, *, scratch: torch.Tensor | None = None
) -> torch.Tensor:
    if keys.is_cuda and keys.dtype == torch.int32 and keys.size(-1) > 1024:
        from torchtitan.callbacks.metrics.utils.radix_kernels import sort_fp32_keys

        return sort_fp32_keys(keys, scratch=scratch)
    return keys.sort(dim=-1).values


def _sum(value: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    if group is not None:
        dist.all_reduce(value, group=group)
    return value


def _check_row_width(width: int) -> None:
    # Each signed 16-bit digit contributes at most 65535. Leave room for
    # the carry when normalizing the int64 sum, including across CP ranks.
    if width >= 1 << 47:
        raise ValueError(
            "Exact radix statistics require fewer than 2**47 elements per row"
        )


def _decode(keys: torch.Tensor) -> torch.Tensor:
    dtype = torch.float32 if keys.dtype == torch.int32 else torch.float64
    sign_mask = torch.iinfo(keys.dtype).max
    bits = torch.where(keys < 0, keys ^ sign_mask, keys)
    return bits.contiguous().view(dtype).masked_fill(keys >= sign_mask - 1, math.nan)


def _repack(data: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Transpose a grid of variable-length runs, preserving order within each run."""
    if 1 in lengths.shape or data.numel() == 0:
        return data.flatten()
    ends = lengths.flatten().cumsum(0)
    starts = (ends - lengths.flatten()).view_as(lengths).T.flatten()
    target_lengths = lengths.T.flatten()
    target_ends = target_lengths.cumsum(0)
    offsets = starts - target_ends + target_lengths
    flat = data.flatten()
    result = torch.empty_like(flat)
    for start in range(0, flat.numel(), 1 << 20):
        target = result[start : start + (1 << 20)]
        index = torch.arange(start, start + target.numel(), device=data.device)
        segment = torch.searchsorted(target_ends, index, right=True)
        torch.index_select(flat, 0, index.add_(offsets[segment]), out=target)
    return result


def _redistribute(
    keys: torch.Tensor, group: dist.ProcessGroup
) -> tuple[torch.Tensor, int]:
    """Cut each sorted row at exact global rank boundaries, including inside ties."""
    rows, width = keys.shape
    peers, rank = dist.get_world_size(group), dist.get_rank(group)
    length = int(_sum(keys.new_tensor(width, dtype=torch.int64), group).item())
    _check_row_width(length)
    cuts = [length * i // peers for i in range(peers + 1)]
    if not length or not rows:
        return keys, 0
    targets = keys.new_tensor(cuts[1:-1], dtype=torch.int64)
    info = torch.iinfo(keys.dtype)
    prefix = keys.new_full((rows, peers - 1), info.min, dtype=torch.int64)
    digits = torch.arange(256, device=keys.device, dtype=torch.int64)
    # Only cumulative counts for the splitter prefixes cross ranks on each pass.
    for shift in reversed(range(0, info.bits, 8)):
        upper = prefix[..., None] + (digits << shift) + ((1 << shift) - 1)
        cdf = torch.searchsorted(keys, upper.to(keys.dtype).flatten(1), right=True)
        cdf = _sum(cdf, group).view_as(upper)
        prefix += (cdf <= targets[:, None]).sum(-1) << shift
    splitters = prefix.to(keys.dtype)
    left = torch.searchsorted(keys, splitters)
    ties = torch.searchsorted(keys, splitters, right=True) - left
    meta = left.new_zeros((peers + 1, *left.shape))
    meta[0] = left
    meta[rank + 1] = ties
    _sum(meta, group)
    preceding = meta[: rank + 1].sum(0)
    local_cuts = left + (targets - preceding).clamp_min(0).minimum(ties)
    ends = torch.nn.functional.pad(local_cuts, (1, 0))
    ends = torch.nn.functional.pad(ends, (0, 1), value=width)
    sends = ends.diff(dim=-1)
    receives = torch.empty_like(sends.T.contiguous())
    dist.all_to_all_single(receives, sends.T.contiguous(), group=group)
    send_sizes, recv_sizes = torch.stack((sends.sum(0), receives.sum(1))).tolist()
    outgoing = _repack(keys, sends)
    local_width = cuts[rank + 1] - cuts[rank]
    incoming = keys.new_empty(rows * local_width)
    dist.all_to_all_single(incoming, outgoing, recv_sizes, send_sizes, group=group)
    del outgoing
    return _repack(incoming, receives).view(rows, local_width), cuts[rank]


@dataclass
class RadixOrder:
    keys: torch.Tensor
    shape: tuple[int, ...]
    offset: int
    group: dist.ProcessGroup | None

    @classmethod
    def build(
        cls,
        value: torch.Tensor,
        *,
        per_sequence: bool,
        token_mask: torch.Tensor | None,
        group: dist.ProcessGroup | None,
    ) -> "RadixOrder":
        shape = tuple(value.shape[:-1]) if per_sequence else ()
        width = value.size(-1) if per_sequence else value.numel()
        if group is None or dist.get_world_size(group) == 1:
            _check_row_width(width)
        rows = math.prod(shape)
        dtype = torch.int32 if value.dtype == torch.float32 else torch.int64
        bits = value.reshape(rows, width).view(dtype)
        limit = torch.iinfo(dtype).max
        keys = torch.empty_like(bits, memory_format=torch.contiguous_format)
        torch.bitwise_right_shift(bits, torch.iinfo(dtype).bits - 1, out=keys)
        keys.bitwise_and_(limit).bitwise_xor_(bits)
        keys.masked_fill_(bits.view(value.dtype).isnan(), limit - 1)
        del bits
        if token_mask is not None:
            keys.masked_fill_(~token_mask.expand_as(value).reshape_as(keys), limit)
        keys = _sort_keys(keys.contiguous())
        offset = 0
        if group is not None and dist.get_world_size(group) > 1:
            incoming, offset = _redistribute(keys, group)
            scratch = None
            if (
                keys.is_cuda
                and dtype == torch.int32
                and incoming.size(1) > 1024
                and keys.numel() >= incoming.numel()
            ):
                # all_to_all_single has ordered the receive on the current stream.
                # Reuse the send storage even if NCCL still holds an allocator event.
                scratch = keys.flatten()[: incoming.numel()].view_as(incoming)
            del keys
            keys = _sort_keys(incoming, scratch=scratch)
        return cls(keys, shape, offset, group)

    @cached_property
    def sizes(self) -> torch.Tensor:
        limit = torch.iinfo(self.keys.dtype).max
        boundaries = (
            self.keys.new_tensor([limit - 1, limit])
            .expand(self.keys.size(0), -1)
            .contiguous()
        )
        return _sum(torch.searchsorted(self.keys, boundaries), self.group)

    def _gini_moments(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.keys.is_cuda and self.keys.dtype == torch.int32:
            from torchtitan.callbacks.metrics.utils.radix_kernels import gini_moments

            return gini_moments(self.keys, self.offset)
        # A slice owns global ranks [offset + 1, offset + width].
        # Bound the FP64 workspace independently of sequence length.
        fp32 = self.keys.dtype == torch.int32
        fraction_bits = 23 if fp32 else 52
        limbs = self.keys.new_zeros(
            (self.keys.size(0), 18 if fp32 else 132), dtype=torch.int64
        )
        moments = self.keys.new_zeros((self.keys.size(0), 2), dtype=torch.float64)
        chunk = max(1, (1 << 19) // max(1, self.keys.size(0)))
        for start in range(0, self.keys.size(1), chunk):
            part = self.keys[:, start : start + chunk]
            values = _decode(part)
            finite = values.isfinite()
            moments[:, 1] += ((part != torch.iinfo(part.dtype).max) & ~finite).any(-1)
            # Each finite value is sign * significand * 2**(unit_exponent + shift).
            # Split before summing: a digit contributes at most 65535 per element.
            bits = values.view(part.dtype).long()
            magnitude = bits & torch.iinfo(part.dtype).max
            exponent = magnitude >> fraction_bits
            significand = (magnitude & ((1 << fraction_bits) - 1)) | (
                (exponent != 0).long() << fraction_bits
            )
            significand.masked_fill_(~finite, 0)
            shift = (exponent - 1).clamp_min(0)
            for digit in range(3 if fp32 else 5):
                # Shift right first: an aligned FP64 significand may span 68 bits.
                right = digit * 16 - shift.remainder(16)
                part_digit = (
                    (significand >> right.clamp_min(0)) << (-right).clamp_min(0)
                ) & 65535
                limbs.scatter_add_(
                    -1,
                    (shift >> 4) + digit,
                    torch.where(bits < 0, -part_digit, part_digit),
                )
            values = values.masked_fill(~finite, 0).double()
            ranks = torch.arange(
                self.offset + start + 1,
                self.offset + start + part.size(1) + 1,
                device=values.device,
                dtype=torch.float64,
            )
            moments[:, 0] += (values * ranks).sum(-1)
        return moments, limbs

    def compute(self, stat: StatOpConfig) -> torch.Tensor:
        size = self.sizes[:, 1]
        has_nan = size != self.sizes[:, 0]
        if stat.op == StatOpName.GINI:
            moments, limbs = self._gini_moments()
            weighted, invalid = _sum(moments, self.group).unbind(-1)
            finish = compile_kernel(sum_from_limbs) if limbs.is_cuda else sum_from_limbs
            total = finish(
                _sum(limbs, self.group),
                -149 if self.keys.dtype == torch.int32 else -1074,
            )
            return gini_from_sums(size, total, weighted, invalid > 0).reshape(
                self.shape
            )

        ratio = stat.op == StatOpName.MIN_MEDIAN_RATIO
        ranks, fraction = quantile_ranks(size, quantile_probability(stat))
        indices = ranks - self.offset
        width = self.keys.size(1)
        if width:
            selected = self.keys.gather(-1, indices.clamp(0, width - 1))
            selected.masked_fill_((indices < 0) | (indices >= width), 0)
        else:
            selected = self.keys.new_zeros(indices.shape)
        low, high, minimum = _decode(_sum(selected, self.group)).double().unbind(-1)
        quantile = torch.lerp(low, high, fraction).masked_fill(
            has_nan | (size == 0), math.nan
        )
        result = (
            torch.where(quantile > 0, minimum / quantile, math.inf)
            if ratio
            else quantile
        )
        return result.reshape(self.shape)
