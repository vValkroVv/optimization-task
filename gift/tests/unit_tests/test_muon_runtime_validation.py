"""Fail-before-update checks for mutable runtime configuration and routing geometry."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import torch

from torchtitan.components.muon import Muon, MuonOptimizersContainer
from torchtitan.components.muon.routing import RankSlab


@pytest.mark.parametrize(
    "key,value",
    [
        ("lr", float("nan")),
        ("lr", float("inf")),
        ("eps", -1.0),
        ("eps", float("nan")),
        ("weight_decay", -0.1),
        ("weight_decay", float("inf")),
        ("betas", (0.9,)),
        ("betas", (0.9, float("nan"))),
        ("muon_momentum", 1.0),
    ],
)
def test_invalid_group_options_fail_before_updates(
    key: str, value: float | tuple[float] | tuple[float, float]
) -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter], fqns=["projection.weight"])
    parameter.grad = torch.ones_like(parameter)
    optimizer.param_groups[0][key] = value
    with pytest.raises(ValueError, match=key):
        optimizer.step()
    assert not optimizer.state
    torch.testing.assert_close(parameter, torch.ones_like(parameter), rtol=0, atol=0)


@pytest.mark.parametrize("key", ["state_dtype", "wire_dtype", "ortho_dtype"])
def test_nonfloating_runtime_dtypes_are_rejected(key: str) -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    with pytest.raises(ValueError, match=key):
        Muon(
            [parameter],
            fqns=["projection.weight"],
            **cast(dict[str, Any], {key: torch.int64}),
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_router_projection_requires_finite_scale(value: float) -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    with pytest.raises(ValueError, match="router_weight_norm_scale"):
        Muon([parameter], fqns=["projection.weight"], router_weight_norm_scale=value)


@pytest.mark.parametrize(
    "name,value",
    [
        ("num_iters", 4),
        ("num_waves", True),
        ("nonfinite_check_every", 1.5),
        ("_diag_log_every", -1),
        ("_diag_first_n", True),
        ("_diag_max_logs", 2.5),
        ("ortho_dtype", torch.int64),
        ("wire_dtype", torch.int32),
        ("route", "yes"),
        ("renorm_update_rms", 1),
        ("renorm_max_scale", float("nan")),
        ("nonfinite_input_policy", "silent"),
    ],
)
def test_mutable_runtime_options_fail_before_updates(
    name: str, value: int | bool | float | torch.dtype | str
) -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter], fqns=["projection.weight"])
    parameter.grad = torch.ones_like(parameter)
    setattr(optimizer, name, value)
    with pytest.raises(ValueError):
        optimizer.step()
    assert not optimizer.state
    torch.testing.assert_close(parameter, torch.ones_like(parameter), rtol=0, atol=0)


def test_cached_routing_geometry_detects_same_shape_placement_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torchtitan.components.muon.muon as runtime

    parameter = torch.nn.Parameter(torch.ones(2, 2))
    mesh = SimpleNamespace(mesh=torch.tensor([0, 1]))
    monkeypatch.setattr(parameter, "device_mesh", mesh, raising=False)
    monkeypatch.setattr(parameter, "placements", ("Shard(0)",), raising=False)
    monkeypatch.setattr(runtime, "_is_dtensor", lambda value: value is parameter)
    monkeypatch.setattr(runtime, "_to_local", lambda value: value)
    monkeypatch.setattr(
        runtime, "local_slab", lambda value, rank: RankSlab(rank, (0, 0), (2, 2))
    )
    before = Muon._routing_geometry(parameter, 0)
    monkeypatch.setattr(parameter, "placements", ("Shard(1)",), raising=False)
    assert Muon._routing_geometry(parameter, 0) != before
    monkeypatch.setattr(parameter, "placements", ("Shard(0)",), raising=False)
    mesh.mesh = torch.tensor([1, 0])
    assert Muon._routing_geometry(parameter, 0) != before


def test_routing_geometry_change_fails_before_state_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.muon.routing import WaveTable

    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter], fqns=["projection.weight"])
    parameter.grad = torch.ones_like(parameter)
    optimizer._wave_tables = [WaveTable(wave=0)]
    optimizer._scheduled_params = {0}
    optimizer._expected_geometry = {0: ("original",)}
    monkeypatch.setattr(
        optimizer, "_routing_geometry", lambda *args, **kwargs: ("changed",)
    )
    with pytest.raises(RuntimeError, match="routing geometry"):
        optimizer.step()
    assert not optimizer.state
    torch.testing.assert_close(parameter, torch.ones_like(parameter), rtol=0, atol=0)


def test_memory_log_selects_real_worst_rank_record(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    import torchtitan.components.muon.muon as runtime
    from torchtitan.components.muon.memory import MuonMemoryEstimate

    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter], fqns=["projection.weight"])
    optimizer._routing_world = 2
    estimates = [
        MuonMemoryEstimate(100, 0, 1, 0, 100, "first.weight"),
        MuonMemoryEstimate(1, 0, 200, 0, 200, "second.weight"),
    ]
    monkeypatch.setattr(
        runtime.dist,
        "all_gather_object",
        lambda output, *args, **kwargs: output.__setitem__(slice(None), estimates),
    )
    monkeypatch.setattr(runtime.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(
        runtime,
        "format_estimate",
        lambda estimate: f"{estimate.peak} {estimate.largest_item_fqn}",
    )
    with caplog.at_level(logging.INFO):
        optimizer._log_memory_estimate([(0, parameter)], None)
    assert any(
        "routing rank 1): 201 second.weight" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("renorm_max_scale", True),
        ("renorm_max_scale", "1.5"),
        ("router_weight_norm_scale", True),
        ("router_weight_norm_scale", "1"),
    ],
)
def test_constructor_scalar_options_do_not_coerce_invalid_types(
    name: str, value: bool | str
) -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    with pytest.raises(ValueError, match=name):
        Muon([parameter], fqns=["weight"], **cast(dict[str, Any], {name: value}))
    with pytest.raises(ValueError, match=name):
        MuonOptimizersContainer.Config(**cast(dict[str, Any], {name: value}))


@pytest.mark.parametrize(
    "name,value",
    [
        ("diag_first_n", True),
        ("diag_log_every", -1),
        ("diag_max_logs", 2.5),
        ("nonfinite_check_every", -1),
        ("use_normuon", "false"),
        ("nonfinite_policy", "ignore"),
    ],
)
def test_config_rejects_invalid_diagnostic_and_policy_options(
    name: str, value: bool | int | float | str
) -> None:
    with pytest.raises(ValueError, match=name):
        MuonOptimizersContainer.Config(**cast(dict[str, Any], {name: value}))


def test_routing_geometry_serializes_shared_mesh_once_per_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torchtitan.components.muon.muon as runtime

    reads = []

    class RankVector:
        shape = (2,)

        def flatten(self) -> RankVector:
            return self

        def tolist(self) -> list[int]:
            reads.append(True)
            return [0, 1]

    parameters = [torch.nn.Parameter(torch.ones(2, 2)) for _ in range(2)]
    mesh = SimpleNamespace(mesh=RankVector())
    for parameter in parameters:
        monkeypatch.setattr(parameter, "device_mesh", mesh, raising=False)
        monkeypatch.setattr(parameter, "placements", ("Shard(0)",), raising=False)
    monkeypatch.setattr(runtime, "_is_dtensor", lambda value: True)
    monkeypatch.setattr(runtime, "_to_local", lambda value: value)
    monkeypatch.setattr(
        runtime, "local_slab", lambda value, rank: RankSlab(rank, (0, 0), (2, 2))
    )
    cache: dict[int, tuple] = {}
    for parameter in parameters:
        Muon._routing_geometry(parameter, 0, mesh_cache=cache)
    assert len(reads) == 1
    # A later validation takes a fresh snapshot, so mesh changes remain detectable.
    Muon._routing_geometry(parameters[0], 0, mesh_cache={})
    assert len(reads) == 2


@pytest.mark.parametrize("key", ["lr", "eps", "betas", "weight_decay", "muon_momentum"])
def test_removed_group_options_fail_before_updates(key: str) -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter], fqns=["weight"])
    parameter.grad = torch.ones_like(parameter)
    del optimizer.param_groups[0][key]
    with pytest.raises(ValueError, match=key):
        optimizer.step()
    assert not optimizer.state
    torch.testing.assert_close(parameter, torch.ones_like(parameter), rtol=0, atol=0)


def test_invalid_group_structure_is_coordinated_before_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.muon import muon as runtime

    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter], fqns=["weight"])
    parameter.grad = torch.ones_like(parameter)
    optimizer._plan_distributed_checked = True
    optimizer._plan_world = 2
    optimizer._plan_group = MagicMock()
    optimizer.param_groups[0] = cast(dict, None)

    def gather(
        output: list[torch.Tensor], value: torch.Tensor, **kwargs: object
    ) -> None:
        for entry in output:
            entry.copy_(value)

    monkeypatch.setattr(runtime.dist, "all_gather", gather)
    monkeypatch.setattr(
        runtime.dist,
        "all_gather_object",
        lambda output, value, **kwargs: output.__setitem__(slice(None), [value, value]),
    )
    with pytest.raises(ValueError, match="iterable params"):
        optimizer.step()
    assert not optimizer.state


@pytest.mark.parametrize("name,value", [("route", True), ("num_waves", 8)])
def test_schedule_options_cannot_silently_change_after_initialization(
    name: str, value: bool | int
) -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter], fqns=["weight"], route=False)
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    before = parameter.detach().clone()
    step = optimizer.state[parameter]["step"]
    setattr(optimizer, name, value)
    with pytest.raises(RuntimeError, match="routing options changed"):
        optimizer.step()
    torch.testing.assert_close(parameter, before, rtol=0, atol=0)
    assert optimizer.state[parameter]["step"] == step


@pytest.mark.parametrize("route", [False, True])
def test_empty_initial_step_preserves_later_local_update(route: bool) -> None:
    initial = torch.arange(12).float().reshape(3, 4)
    parameter = torch.nn.Parameter(initial.clone())
    reference = torch.nn.Parameter(initial.clone())
    optimizer = Muon([parameter], fqns=["weight"], route=route)
    reference_optimizer = Muon([reference], fqns=["weight"], route=route)
    optimizer.step()
    assert not optimizer.state
    assert optimizer._routing_ready is (not route)
    parameter.grad = torch.ones_like(parameter)
    reference.grad = parameter.grad.clone()
    optimizer.step()
    reference_optimizer.step()
    assert optimizer._routing_ready
    assert not optimizer.routing_active
    torch.testing.assert_close(parameter, reference, rtol=0, atol=0)


def _mock_distributed_preflight(
    optimizer: Muon, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchtitan.components.muon import muon as runtime

    optimizer._plan_distributed_checked = True
    optimizer._plan_world = 2
    optimizer._plan_group = MagicMock()
    monkeypatch.setattr(
        optimizer,
        "_routing_group_for",
        lambda params: (optimizer._plan_group, 2, 0, [0, 1]),
    )

    def gather(
        outputs: list[torch.Tensor], value: torch.Tensor, **kwargs: object
    ) -> None:
        for output in outputs:
            output.copy_(value)

    monkeypatch.setattr(runtime.dist, "all_gather", gather)
    monkeypatch.setattr(runtime.dist, "all_reduce", lambda *args, **kwargs: None)


def test_empty_initial_step_keeps_missing_distributed_gradients_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parameters = [torch.nn.Parameter(torch.ones(2, 2)) for _ in range(2)]
    optimizer = Muon(parameters, fqns=["first.weight", "second.weight"])
    _mock_distributed_preflight(optimizer, monkeypatch)
    optimizer.step()
    assert not optimizer._routing_ready
    parameters[0].grad = torch.ones_like(parameters[0])
    with pytest.raises(RuntimeError, match="had no gradient on the first step"):
        optimizer.step()
    assert not optimizer.state
    for parameter in parameters:
        torch.testing.assert_close(
            parameter, torch.ones_like(parameter), rtol=0, atol=0
        )


def test_empty_initial_step_builds_distributed_routing_when_gradients_arrive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.muon import muon as runtime

    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter], fqns=["weight"])
    _mock_distributed_preflight(optimizer, monkeypatch)
    monkeypatch.setattr(
        runtime,
        "gather_param_slabs",
        lambda *args: [[RankSlab(rank, (0, 0), (2, 2)) for rank in range(2)]],
    )
    monkeypatch.setattr(runtime.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(
        runtime.dist, "broadcast_object_list", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(optimizer, "_log_memory_estimate", lambda *args: None)
    routed = []
    monkeypatch.setattr(
        optimizer,
        "_step_muon_batch",
        lambda *args: routed.append(optimizer.routing_active),
    )
    optimizer.step()
    assert not optimizer._routing_ready
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    assert optimizer._routing_ready
    assert optimizer._scheduled_params == {0}
    assert routed == [True]
