"""Reuse stage-local mesh groups without creating distributed process groups."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from torchtitan.components.muon import sharding


class Mesh:
    def __init__(self, ranks: list[int], shape: tuple[int, ...], group: object) -> None:
        self.mesh = torch.tensor(ranks).reshape(shape)
        self.ndim = len(shape)
        self.group = group

    def get_group(self) -> object:
        return self.group

    def _flatten(self) -> None:
        raise AssertionError("Stage routing must not initialize flattened groups")


class Parameter:
    __slots__ = ("device_mesh",)

    def __init__(self, mesh: Mesh) -> None:
        self.device_mesh = mesh


def _parameter(mesh: Mesh) -> torch.Tensor:
    return cast(torch.Tensor, Parameter(mesh))


def _distributed_environment(
    monkeypatch: pytest.MonkeyPatch, *, rank: int = 2, world: int = 8
) -> None:
    monkeypatch.setattr(sharding, "DTensor", Parameter)
    monkeypatch.setattr(sharding.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(sharding.dist, "get_world_size", lambda: world)
    monkeypatch.setattr(
        sharding.dist, "get_process_group_ranks", lambda group: group.ranks
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Muon must reuse groups, not create them")

    monkeypatch.setattr(sharding.dist, "new_group", forbidden)


def test_pp_ep_meshes_covering_same_stage_reuse_first_mesh_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _distributed_environment(monkeypatch)
    dense_group = SimpleNamespace(ranks=[2, 3, 4, 5])
    expert_group = SimpleNamespace(ranks=[2, 3, 4, 5])
    dense = Mesh([2, 3, 4, 5], (4,), dense_group)
    expert = Mesh([2, 3, 4, 5], (2, 2), expert_group)
    group, world, rank, ranks = sharding.routing_group_of(
        [_parameter(dense), _parameter(expert)]
    )
    assert group is dense_group
    assert (world, rank, ranks) == (4, 0, [2, 3, 4, 5])


def test_stage_covering_mesh_can_include_smaller_parameter_mesh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _distributed_environment(monkeypatch)
    subgroup = SimpleNamespace(ranks=[2, 3])
    stage_group = SimpleNamespace(ranks=[2, 3, 4, 5])
    small = Mesh([2, 3], (2,), subgroup)
    stage = Mesh([2, 3, 4, 5], (4,), stage_group)
    group, _, _, _ = sharding.routing_group_of([_parameter(small), _parameter(stage)])
    assert group is stage_group


def test_disjoint_stage_mesh_union_without_covering_group_still_rejects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _distributed_environment(monkeypatch)
    meshes = [
        Mesh([2, 3], (2,), SimpleNamespace(ranks=[2, 3])),
        Mesh([4, 5], (2,), SimpleNamespace(ranks=[4, 5])),
    ]
    with pytest.raises(NotImplementedError, match="not the whole world"):
        sharding.routing_group_of([_parameter(mesh) for mesh in meshes])


def test_covering_stage_group_still_validates_rank_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _distributed_environment(monkeypatch)
    group = SimpleNamespace(ranks=[3, 2, 4, 5])
    meshes = [Mesh([2, 3, 4, 5], (4,), group), Mesh([2, 3, 4, 5], (2, 2), group)]
    with pytest.raises(RuntimeError, match="rank order"):
        sharding.routing_group_of([_parameter(mesh) for mesh in meshes])


def test_multi_dimensional_stage_meshes_do_not_initialize_flattened_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _distributed_environment(monkeypatch)
    group = SimpleNamespace(ranks=[2, 3, 4, 5])
    meshes = [Mesh([2, 3, 4, 5], (2, 2), group), Mesh([2, 3, 4, 5], (1, 4), group)]
    with pytest.raises(NotImplementedError, match="No existing 1D parameter mesh"):
        sharding.routing_group_of([_parameter(mesh) for mesh in meshes])
