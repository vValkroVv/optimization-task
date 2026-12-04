"""Local optimizer storage and partition-relative flat ownership geometry."""

from __future__ import annotations

from math import prod
from collections.abc import Iterator
from typing import TYPE_CHECKING, TypeGuard

if TYPE_CHECKING:
    import torch
    from torchtitan.distributed.gfsdp import RaggedShardDTensor


def interval_rectangles(
    shape: tuple[int, ...], start: int, stop: int
) -> Iterator[tuple[tuple[int, int], ...]]:
    """Yield disjoint row-major rectangles for a flat interval, without element maps.

    Aligned interiors become one rectangle; only interval boundaries recurse.
    Coordinates are relative to the fixed TP/EP partition, not the global tensor.
    """
    if any(size < 0 for size in shape) or not 0 <= start <= stop <= prod(shape):
        raise ValueError("Flat interval lies outside its partition")
    if start == stop:
        return
    if not shape:
        yield ()
        return
    stride = prod(shape[1:])
    first, first_offset = divmod(start, stride)
    last, last_offset = divmod(stop, stride)
    if first == last:
        for tail in interval_rectangles(shape[1:], first_offset, last_offset):
            yield ((first, first + 1), *tail)
        return
    if first_offset:
        for tail in interval_rectangles(shape[1:], first_offset, stride):
            yield ((first, first + 1), *tail)
        first += 1
    if first < last:
        yield ((first, last), *((0, size) for size in shape[1:]))
    if last_offset:
        for tail in interval_rectangles(shape[1:], 0, last_offset):
            yield ((last, last + 1), *tail)


def is_ragged(value: torch.Tensor) -> TypeGuard[RaggedShardDTensor]:
    """Check the optional backend only for its distinctive wrapper layout."""
    from torch.distributed.tensor import DTensor

    if isinstance(value, DTensor) or not (
        hasattr(value, "_spec") and hasattr(value, "_local_tensor")
    ):
        return False
    from torchtitan.distributed.gfsdp import RaggedShardDTensor

    return isinstance(value, RaggedShardDTensor)


def local_buffer(value: torch.Tensor) -> torch.Tensor:
    """Return local storage without gathering distributed parameters."""
    from torch.distributed.tensor import DTensor

    if isinstance(value, DTensor):
        return value.to_local()
    if is_ragged(value):
        return value._local_tensor
    return value
