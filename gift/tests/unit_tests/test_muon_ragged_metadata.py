"""Backend metadata validation without CUDA or process groups."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Protocol, cast

import pytest
import torch
from torch.distributed.tensor import Partial, Placement, Replicate, Shard
from torch.distributed.tensor._dtensor_spec import TensorMeta

from torchtitan.components.muon.sharding import local_slab
from torchtitan.distributed.gfsdp import RaggedShard as RaggedPlacement
from torchtitan.distributed.gfsdp import RaggedShardDTensor
from torchtitan.distributed.gfsdp import _tensor as tensor_backend


class RaggedFactory(Protocol):
    def __call__(
        self,
        placement: RaggedPlacement = ...,
        *,
        local_numel: int = ...,
        coordinate: tuple[int, ...] | None = ...,
    ) -> RaggedShardDTensor: ...


@pytest.fixture
def ragged_backend(monkeypatch: pytest.MonkeyPatch) -> RaggedFactory:
    class Mesh:
        ndim = 2
        coordinate: tuple[int, ...] | None

        def size(self, axis: int) -> int:
            return (3, 2)[axis]

        def get_coordinate(self) -> tuple[int, ...] | None:
            return self.coordinate

    @dataclass
    class Spec:
        mesh: Mesh
        placements: tuple[object, ...]
        tensor_meta: TensorMeta

    class RaggedTensor:
        shape: tuple[int, ...]
        _spec: Spec
        _local_tensor: torch.Tensor

    backend = ModuleType("torchtitan.distributed.gfsdp")
    backend.__dict__.update(
        RaggedShardDTensor=RaggedTensor, RaggedShard=RaggedPlacement
    )
    internals = ModuleType("torchtitan.distributed.gfsdp._tensor")
    internals.__dict__.update(
        validate_ragged_spec=tensor_backend.validate_ragged_spec,
        get_ragged_shard_placement=tensor_backend.get_ragged_shard_placement,
    )
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setitem(sys.modules, internals.__name__, internals)

    def partition(
        shape: tuple[int, ...], mesh: Mesh, placements: tuple[Placement, ...]
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        assert shape == (4, 6)
        assert isinstance(placements[0], Replicate)
        assert placements[1] == Shard(1)
        return (4, 3), (0, 3)

    monkeypatch.setattr(
        tensor_backend,
        "compute_local_shape_and_global_offset",
        partition,
    )

    def make(
        placement: RaggedPlacement = RaggedPlacement(5, 2, (2, 5, 5)),
        *,
        local_numel: int = 5,
        coordinate: tuple[int, ...] | None = (1, 1),
    ) -> RaggedShardDTensor:
        mesh = Mesh()
        mesh.coordinate = coordinate
        value = RaggedTensor()
        value.shape = (4, 6)
        value._spec = Spec(
            mesh,
            (placement, Shard(1)),
            TensorMeta(torch.Size((4, 6)), (6, 1), torch.float32),
        )
        value._local_tensor = torch.empty(local_numel)
        return cast(RaggedShardDTensor, value)

    return make


def test_ragged_metadata_preserves_column_partition_coordinates(
    ragged_backend: RaggedFactory,
) -> None:
    slab = local_slab(ragged_backend(), 7)
    assert (slab.rank, slab.offsets, slab.extents, slab.flat_interval) == (
        7,
        (0, 3),
        (4, 3),
        (2, 7),
    )


@pytest.mark.parametrize(
    "placement,local_numel",
    [
        (RaggedPlacement(5, 2, (2, 5)), 5),
        (RaggedPlacement(5, 2, (-1, 5, 8)), 5),
        (RaggedPlacement(4, 2, (2, 5, 5)), 4),
        (RaggedPlacement(5, 3, (2, 5, 5)), 5),
        (RaggedPlacement(5, 2, (2, 5, 6)), 5),
        (RaggedPlacement(5, 2, (2, 5, 5)), 4),
    ],
)
def test_malformed_ragged_metadata_rejected(
    ragged_backend: RaggedFactory, placement: RaggedPlacement, local_numel: int
) -> None:
    with pytest.raises(ValueError, match="Invalid ragged"):
        local_slab(ragged_backend(placement, local_numel=local_numel), 7)


def test_rank_outside_mesh_rejected(ragged_backend: RaggedFactory) -> None:
    with pytest.raises(ValueError, match="outside its mesh"):
        local_slab(ragged_backend(coordinate=None), 7)


@pytest.mark.parametrize(
    "placements",
    [
        (Replicate(), Shard(1)),
        (RaggedPlacement(5, 2, (2, 5, 5)), RaggedPlacement(5, 2, (2, 5, 5))),
        (RaggedPlacement(5, 2, (2, 5, 5)),),
        (RaggedPlacement(5, 2, (2, 5, 5)), Shard(2)),
        (RaggedPlacement(5, 2, (2, 5, 5)), Shard(-3)),
        (RaggedPlacement(5, 2, (2, 5, 5)), Partial()),
    ],
)
def test_invalid_placements_fail_before_geometry_query(
    ragged_backend: RaggedFactory,
    monkeypatch: pytest.MonkeyPatch,
    placements: tuple[Placement, ...],
) -> None:
    value = ragged_backend()
    value._spec.placements = placements
    monkeypatch.setattr(
        tensor_backend,
        "compute_local_shape_and_global_offset",
        lambda *args: pytest.fail("Invalid metadata reached tensor geometry"),
    )
    with pytest.raises(ValueError, match="ragged"):
        local_slab(value, 0)


@pytest.mark.parametrize("coordinate", [(3, 1), (-1, 1), (1,), (True, 1)])
def test_invalid_coordinate_rejected_before_geometry(
    ragged_backend: RaggedFactory,
    monkeypatch: pytest.MonkeyPatch,
    coordinate: tuple[int, ...],
) -> None:
    monkeypatch.setattr(
        tensor_backend,
        "compute_local_shape_and_global_offset",
        lambda *args: pytest.fail("Invalid coordinate reached geometry"),
    )
    with pytest.raises(ValueError, match="coordinate"):
        local_slab(ragged_backend(coordinate=coordinate), 0)


def test_backend_empty_rank_partition_end_offset_is_valid(
    ragged_backend: RaggedFactory,
) -> None:
    value = ragged_backend(RaggedPlacement(0, 12, (0, 0, 12)), local_numel=0)
    slab = local_slab(value, 0)
    assert slab.flat_interval == (12, 12)
    assert slab.is_empty


def test_shared_validator_preserves_internal_singleton_assertion(
    ragged_backend: RaggedFactory,
) -> None:
    value = ragged_backend()
    value._spec.placements = (Replicate(), Shard(1))
    with pytest.raises(AssertionError):
        tensor_backend.get_ragged_shard_axis(value._spec)
    with pytest.raises(ValueError, match="exactly one"):
        tensor_backend.validate_ragged_spec(value._spec, local_numel=5)


def test_shared_validator_does_not_impose_muon_companion_restrictions(
    ragged_backend: RaggedFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import MagicMock

    value = ragged_backend()
    mesh = MagicMock()
    mesh.ndim = 3
    mesh.size.side_effect = lambda axis: (3, 2, 2)[axis]
    mesh.get_coordinate.return_value = (1, 0, 0)
    value._spec.mesh = mesh
    value._spec.placements = (
        cast(Placement, RaggedPlacement(5, 2, (2, 5, 5))),
        Shard(0),
        Shard(1),
    )
    monkeypatch.setattr(
        tensor_backend,
        "compute_local_shape_and_global_offset",
        lambda *args: ((4, 3), (0, 0)),
    )
    assert tensor_backend.validate_ragged_spec(value._spec, local_numel=5) == (
        0,
        (4, 3),
        (0, 0),
    )
    with pytest.raises(ValueError, match="at most one"):
        local_slab(value, 0)
