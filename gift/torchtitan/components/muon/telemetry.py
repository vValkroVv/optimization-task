"""Sampled sufficient statistics of the updates actually applied by Muon.

Only the current update piece is copied. No parameter-sized history survives
the application, except for router weights awaiting their final projection.
"""

from collections.abc import Iterable, Iterator, Mapping
from itertools import product
import math
from types import MappingProxyType

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate

from torchtitan.components.muon.sharding import local_slab
from torchtitan.components.muon.storage import local_buffer


def segment_prefix_ndim(shape: torch.Size, num_segments: int) -> int:
    """Return how many leading dimensions identify one logical update segment."""
    if num_segments == 1:
        return 0
    count = 1
    for ndim, extent in enumerate(shape, start=1):
        count *= extent
        if count == num_segments and count > 0:
            return ndim
    raise ValueError(
        f"Cannot divide parameter shape {tuple(shape)} into {num_segments} "
        "segments along its leading dimensions"
    )


class UpdateMetrics:
    def __init__(
        self,
        param: torch.Tensor,
        *,
        prefix_ndim: int,
        lr: float,
        decay_factor: float,
        step: int,
        parameter_step: int,
        project: bool,
    ) -> None:
        self.param = param
        self.prefix_ndim = prefix_ndim
        self.num_segments = math.prod(param.shape[:prefix_ndim])
        self.lr = lr
        self.decay_factor = decay_factor
        self.step = step
        self.parameter_step = parameter_step
        self.direction_scale = 1.0
        self.slab = local_slab(param, 0)
        self.prefix_strides = tuple(
            math.prod(self.slab.extents[axis + 1 :]) for axis in range(prefix_ndim)
        )
        local = local_buffer(param)
        self.sums = torch.zeros(
            (3, self.num_segments), device=local.device, dtype=torch.float64
        )
        self.project_before = local.detach().clone() if project else None
        self._results: dict[int, Mapping[str, torch.Tensor | int | float]] = {}

    def _segment_index(self, offset: int) -> int:
        """Map a logical row-major offset within the slab to a global segment."""
        index = 0
        for axis, stride in enumerate(self.prefix_strides):
            coordinate, offset = divmod(offset, stride)
            index = (
                index * self.param.shape[axis] + coordinate + self.slab.offsets[axis]
            )
        return index

    def _pieces(
        self,
        target: torch.Tensor,
        direction: torch.Tensor,
        local_ranges: tuple[tuple[int, int], ...] = (),
    ) -> Iterator[tuple[int, torch.Tensor, torch.Tensor]]:
        distributed = isinstance(target, DTensor)
        target, direction = local_buffer(target), local_buffer(direction)
        if distributed:
            selection = tuple(slice(size) for size in self.slab.extents)
            target, direction = target[selection], direction[selection]
        if self.num_segments == 1:
            yield 0, target, direction
            return
        if target.numel() == 0:
            return
        if not local_ranges and self.slab.flat_interval is not None:
            # A ragged interval can begin or end inside a logical matrix.
            block_size = math.prod(self.slab.extents[self.prefix_ndim :])
            numel = int(target.numel())
            position = 0
            while position < numel:
                absolute = position + self.slab.flat_interval[0]
                count = min(block_size - absolute % block_size, numel - position)
                index = self._segment_index(absolute)
                yield (
                    index,
                    target[position : position + count],
                    direction[position : position + count],
                )
                position += count
            return
        # Routed pieces preserve the logical parameter axes even when the local
        # weight has noncontiguous storage or the owner holds a flat ragged shard.
        base = sum(
            lo * stride for (lo, _), stride in zip(local_ranges, self.prefix_strides)
        )
        leading_shape = target.shape[: self.prefix_ndim]
        for coordinates in product(*(range(size) for size in leading_shape)):
            offset = base + sum(
                index * stride
                for index, stride in zip(coordinates, self.prefix_strides)
            )
            yield (
                self._segment_index(offset),
                target[coordinates],
                direction[coordinates],
            )

    def before(
        self,
        target: torch.Tensor,
        direction: torch.Tensor,
        *,
        applied_lr: float,
        direction_scale: float = 1.0,
        local_ranges: tuple[tuple[int, int], ...] = (),
    ) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        pieces = []
        for index, value, update in self._pieces(target, direction, local_ranges):
            norm_sq = update.detach().to(dtype=torch.float64, copy=True).square_().sum()
            self.sums[0, index].add_(norm_sq * direction_scale**2)
            self.sums[1, index].add_(norm_sq * applied_lr**2)
            if self.project_before is None:
                pieces.append((index, value, value.detach().clone()))
        return pieces

    def after(self, pieces: Iterable[tuple[int, torch.Tensor, torch.Tensor]]) -> None:
        for index, value, before in pieces:
            delta = value.detach().to(dtype=torch.float64, copy=True)
            self.sums[2, index].add_(delta.sub_(before).square_().sum())

    def finish_projection(self) -> None:
        if self.project_before is not None:
            after = local_buffer(self.param)
            self.after(self._pieces(after, self.project_before))
            self.project_before = None

    def result(
        self, num_segments: int | None = None
    ) -> Mapping[str, torch.Tensor | int | float]:
        if num_segments is None:
            num_segments = self.num_segments
        if num_segments <= 0 or self.num_segments % num_segments:
            raise ValueError(
                "Requested metrics do not match the captured parameter segments"
            )
        if not self._results:
            # Reduce only ownership shards. Replicated copies contribute once.
            if hasattr(self.param, "placements"):
                assert hasattr(self.param, "device_mesh")
                mesh = self.param.device_mesh
                for axis, placement in enumerate(self.param.placements):
                    if not isinstance(placement, Replicate) and mesh.size(axis) > 1:
                        dist.all_reduce(self.sums, group=mesh.get_group(axis))
        if num_segments not in self._results:
            sums = self.sums
            if num_segments != self.num_segments:
                sums = sums.reshape(3, num_segments, -1).sum(dim=2)
            norms = sums.sqrt()
            self._results[num_segments] = MappingProxyType(
                {
                    "direction_norm": norms[0],
                    "lr_scaled_direction_norm": norms[1],
                    "delta_norm": norms[2],
                    "lr_used": self.lr,
                    "decay_factor": self.decay_factor,
                    "completed_update": self.step,
                    "parameter_step": self.parameter_step,
                }
            )
        return self._results[num_segments]
