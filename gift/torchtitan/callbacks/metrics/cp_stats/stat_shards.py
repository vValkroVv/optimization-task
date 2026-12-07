"""Map logical statistic dimensions onto packed CP shards."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from torchtitan.callbacks.metrics.sample import CPShard
from torchtitan.callbacks.metrics.stat_ops import (
    _normalized_dims,
    ResolvedDims,
    StatReduction,
)
from torchtitan.config.schema.callbacks.metrics.sample import ReduceOp
from torchtitan.protocols.batch import SequenceShard


@dataclass(frozen=True, slots=True)
class _SequenceAlignment:
    """Placement of row fragments in the logical statistic output."""

    dim: int
    sequence_width: int | None = None
    spans: tuple[tuple[int, int], ...] = ()

    def merge(self, parts: tuple[torch.Tensor, ...], op: ReduceOp) -> torch.Tensor:
        if self.sequence_width is None:
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=self.dim)
        identity, combine = {
            ReduceOp.sum: (0, torch.add),
            ReduceOp.min: (math.inf, torch.minimum),
            ReduceOp.max: (-math.inf, torch.maximum),
        }[op]
        shape = list(parts[0].shape)
        shape[self.dim] = self.sequence_width
        result = parts[0].new_full(shape, identity)
        for part, (offset, length) in zip(parts, self.spans, strict=True):
            target = result.narrow(self.dim, offset, length)
            combine(target, part, out=target)
        return result

    def split(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self.sequence_width is None:
            return value.split(1, dim=self.dim)
        return tuple(value.narrow(self.dim, start, size) for start, size in self.spans)


def cp_stat_reduction(
    value: torch.Tensor,
    dim: ResolvedDims | None,
    *,
    placement: CPShard,
    sequence_shard: SequenceShard | None,
    all_reduce: Callable[[torch.Tensor, ReduceOp], torch.Tensor],
) -> StatReduction:
    shape = placement.logical_shape
    if dim is None:
        count = None if shape is None else math.prod(shape)
        return StatReduction((value,), dim, all_reduce, logical_count=count)

    dims = _normalized_dims(dim, value.ndim)
    batch_dim = placement.batch_dim if sequence_shard is not None else None
    sequence_dim = placement.dim if placement.dim < value.ndim else None
    if sequence_dim not in dims and batch_dim not in dims:
        return StatReduction((value,), dim)
    count = None if shape is None else math.prod(shape[d] for d in dims)
    if batch_dim is None or (batch_dim in dims and sequence_dim in dims):
        return StatReduction((value,), dim, all_reduce, logical_count=count)

    assert shape is not None and sequence_shard is not None and sequence_dim is not None
    num_rows, width = shape[batch_dim], shape[sequence_dim]
    length = value.size(sequence_dim)
    fragments = []
    offset = sequence_shard.offset
    while length:
        row, sequence_offset = divmod(offset, width)
        size = min(length, width - sequence_offset)
        fragments.append((row, sequence_offset, size))
        offset += size
        length -= size

    if batch_dim in dims:
        spans = tuple((start, size) for _, start, size in fragments) or ((0, 0),)
        lengths = [size for _, size in spans]
        alignment = _SequenceAlignment(
            sequence_dim - sum(d < sequence_dim for d in dims), width, spans
        )
    else:
        lengths = [0] * num_rows
        for row, _, size in fragments:
            lengths[row] = size
        alignment = _SequenceAlignment(batch_dim - sum(d < batch_dim for d in dims))
    rows = value.split(lengths, dim=sequence_dim)
    return StatReduction(
        rows, dim, all_reduce, alignment=alignment, logical_count=count
    )
