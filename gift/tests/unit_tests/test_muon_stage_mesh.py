"""Prepare optimizer communication groups before independent pipeline work."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from torchtitan.components.muon.container import MuonOptimizersContainer
from torchtitan.components.optimizer import OptimizersContainer
from torchtitan.distributed.parallel_dims import ParallelDims


def test_stage_mesh_spans_dense_axes_and_reuses_prepared_group() -> None:
    dims = ParallelDims(
        dp_replicate=2,
        dp_shard=2,
        cp=2,
        tp=2,
        pp=2,
        ep=2,
        world_size=32,
    )
    dims._world_mesh = MagicMock()
    dense = MagicMock()
    dims._global_meshes = {"dense": dense}
    flattened = dense.__getitem__.return_value._flatten.return_value
    flattened.ndim = 1
    flattened.size.return_value = 16
    result = dims.get_optimizer_mesh()
    assert dims.get_optimizer_mesh() is result
    dense.__getitem__.assert_called_once_with(("dp_replicate", "fsdp", "tp"))
    dense.__getitem__.return_value._flatten.assert_called_once_with("optimizer_mesh")
    assert dims.get_all_one_dimensional_meshes()["optimizer"] is result


def test_runtime_hook_only_prepares_communication_for_muon() -> None:
    dims = MagicMock()
    assert OptimizersContainer.runtime_kwargs(dims) == {}
    dims.get_optimizer_mesh.assert_not_called()
    kwargs = MuonOptimizersContainer.runtime_kwargs(dims)
    assert kwargs == {
        "routing_group": dims.get_optimizer_mesh.return_value.get_group.return_value
    }
    dims.get_optimizer_mesh.assert_called_once_with()


def test_single_rank_stages_do_not_create_optimizer_groups() -> None:
    dims = MagicMock(world_size=4, pp=4)
    assert MuonOptimizersContainer.runtime_kwargs(dims) == {}
    dims.get_optimizer_mesh.assert_not_called()


def test_single_rank_explicit_group_has_no_diagnostic_collectives() -> None:
    import torch

    from torchtitan.components.muon import Muon

    optimizer = Muon([torch.nn.Parameter(torch.ones(2, 2))], fqns=["weight"])
    optimizer._plan_group = MagicMock()
    optimizer._plan_world = 1
    assert optimizer._collective_group() is None


def test_stage_mesh_initializes_root_before_flattening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dims = ParallelDims(
        dp_replicate=1,
        dp_shard=2,
        cp=1,
        tp=1,
        pp=2,
        ep=1,
        world_size=4,
    )
    dense = MagicMock()
    calls = []

    def build() -> None:
        calls.append("root")
        dims._world_mesh = MagicMock()
        dims._global_meshes = {"dense": dense}

    def flatten(name: str) -> MagicMock:
        calls.append(name)
        return MagicMock(ndim=1)

    dense.__getitem__.return_value._flatten.side_effect = flatten
    monkeypatch.setattr(dims, "build_mesh", build)
    dims.get_optimizer_mesh()
    assert calls == ["root", "optimizer_mesh"]
