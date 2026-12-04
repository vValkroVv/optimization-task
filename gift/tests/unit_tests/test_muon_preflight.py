"""Distributed step agreement with CPU tensors."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import cast
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor.placement_types import Placement

from tests.unit_tests.muon_distributed_test_utils import (
    file_rendezvous,
    init_process_group,
    spawn_with_timeout,
)
from torchtitan.components.muon.muon import Muon
from torchtitan.components.muon.storage import local_buffer


def _group_boundaries_worker(rank: int, rendezvous: str, route: bool) -> None:
    init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        params = [
            torch.nn.Parameter(torch.ones(shape)) for shape in ((2,), (4, 4), (4,))
        ]
        opt = Muon(
            [{"params": params[:1], "lr": 0.01}, {"params": params[1:], "lr": 0.1}],
            fqns=["first.bias", "projection.weight", "last.bias"],
            route=route,
            routing_group=dist.group.WORLD,
        )
        for param in params:
            param.grad = torch.ones_like(param)
        for step in (1, 2):
            # The flattened order and both group LRs still agree on both ranks.
            if rank == 1:
                opt.param_groups[0]["params"] = params[:2]
                opt.param_groups[1]["params"] = params[2:]
            weights = [param.detach().clone() for param in params]
            state = deepcopy(opt.state_dict()["state"])
            with pytest.raises(ValueError, match="parameter-group boundaries"):
                opt.step()
            torch.testing.assert_close(params, weights, atol=0, rtol=0)
            torch.testing.assert_close(opt.state_dict()["state"], state, atol=0, rtol=0)
            if rank == 1:
                opt.param_groups[0]["params"] = params[:1]
                opt.param_groups[1]["params"] = params[1:]
            opt.step()
            assert opt.routing_active == route
            assert all(opt.state[param]["step"] == step for param in params)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("route", [False, True])
def test_group_membership_agrees_before_every_step(route: bool) -> None:
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(_group_boundaries_worker, args=(rendezvous, route), nprocs=2)


def _sparse_gradient_worker(rank: int, rendezvous: str) -> None:
    init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        for policy in ("raise", "warn"):
            bias = torch.nn.Parameter(torch.ones(3))
            embedding = torch.nn.Embedding(8, 3, sparse=True)
            params = [bias, embedding.weight]
            opt = Muon(
                params,
                fqns=["bias", "tok_embeddings.weight"],
                nonfinite_policy=policy,
                routing_group=dist.group.WORLD,
            )
            bias.grad = torch.ones_like(bias)
            if rank == 0:
                embedding(torch.tensor([1, 2])).sum().backward()
            else:
                embedding.weight.grad = torch.ones_like(embedding.weight)
            weights = [p.detach().clone() for p in params]
            with pytest.raises(
                ValueError, match=r"tok_embeddings\.weight\.grad:.*strided"
            ):
                opt.step()
            torch.testing.assert_close(params, weights, atol=0, rtol=0)
            assert not opt.state
            embedding.weight.grad = torch.ones_like(embedding.weight)
            opt.step()
            assert all(opt.state[param]["step"] == 1 for param in params)
    finally:
        dist.destroy_process_group()


def test_sparse_gradient_is_rejected_on_every_rank_before_any_update() -> None:
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(_sparse_gradient_worker, args=(rendezvous,), nprocs=2)


def _optimizer() -> Muon:
    optimizer = Muon([torch.nn.Parameter(torch.ones(1))], fqns=["bias"])
    optimizer._plan_world = 2
    optimizer._plan_group = MagicMock(spec=dist.ProcessGroup)
    return optimizer


def test_healthy_preflight_does_not_pickle_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[torch.Tensor]] = []

    def gather(
        outputs: list[torch.Tensor], value: torch.Tensor, **kwargs: object
    ) -> None:
        assert value.shape == (7,) and value.dtype == torch.int64
        assert kwargs == {"group": optimizer._plan_group}
        calls.append(outputs)
        for output in outputs:
            output.copy_(value)

    objects = MagicMock()
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    monkeypatch.setattr(torch.distributed, "all_gather_object", objects)
    optimizer = _optimizer()
    for step in (4, 5):
        optimizer._check_compact_preflight((True, False), ((0.1, 0.95), step), None)
    assert calls[0] is calls[1]
    first, second = calls[0]
    assert second.data_ptr() - first.data_ptr() == first.numel() * first.element_size()
    objects.assert_not_called()


@pytest.mark.parametrize(
    "column,message", [(1, "gradient presence differs"), (3, "hyperparameters differ")]
)
def test_preflight_detects_remote_disagreement(
    monkeypatch: pytest.MonkeyPatch, column: int, message: str
) -> None:
    def gather(
        outputs: list[torch.Tensor], value: torch.Tensor, **kwargs: object
    ) -> None:
        for output in outputs:
            output.copy_(value)
        outputs[1][column].add_(1)

    objects = MagicMock()
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    monkeypatch.setattr(torch.distributed, "all_gather_object", objects)
    with pytest.raises(ValueError, match=message):
        _optimizer()._check_compact_preflight((True,), (1,), None)
    objects.assert_not_called()


@pytest.mark.parametrize(
    "kind,error_type", [("schedule", RuntimeError), ("binding", ValueError)]
)
def test_remote_error_gathers_details_and_raises_on_every_rank(
    monkeypatch: pytest.MonkeyPatch, kind: str, error_type: type[Exception]
) -> None:
    def gather(
        outputs: list[torch.Tensor], value: torch.Tensor, **kwargs: object
    ) -> None:
        for output in outputs:
            output.copy_(value)
        outputs[1][0] = 1

    def details(
        outputs: list[object], value: tuple[str, str] | None, **kwargs: object
    ) -> None:
        assert value is None
        outputs[:] = [None, (kind, "remote failure")]

    objects = MagicMock(side_effect=details)
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    monkeypatch.setattr(torch.distributed, "all_gather_object", objects)
    with pytest.raises(error_type, match="remote failure"):
        _optimizer()._check_compact_preflight((True,), (1,), None)
    objects.assert_called_once()


def test_digest_is_stable_and_sensitive_to_step_and_presence() -> None:
    assert Muon._preflight_digest((True, False)) == Muon._preflight_digest(
        (True, False)
    )
    assert Muon._preflight_digest((True, False)) != Muon._preflight_digest(
        (False, True)
    )
    assert Muon._preflight_digest(((0.1,), 1)) != Muon._preflight_digest(((0.1,), 2))


@dataclass
class LayoutFixture:
    optimizer: Muon
    parameter: DTensor
    mesh: DeviceMesh


def _distributed(
    local: torch.Tensor, mesh: DeviceMesh, placement: Placement
) -> DTensor:
    spec = DTensorSpec(
        mesh, (placement,), TensorMeta(torch.Size((4, 2)), (2, 1), local.dtype)
    )
    return DTensor.__new__(DTensor, local, spec, requires_grad=False)


def _layout_optimizer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    gradient_placement: Placement | None = None,
    different_mesh: bool = False,
) -> LayoutFixture:
    """Use real CPU DTensor wrappers without initializing process groups."""
    mesh = cast(DeviceMesh, MagicMock())
    parameter = _distributed(torch.ones(2, 2), mesh, Shard(0))
    optimizer = Muon([parameter], fqns=["projection.weight"])
    gradient = _distributed(
        torch.ones(2, 2),
        cast(DeviceMesh, MagicMock()) if different_mesh else mesh,
        gradient_placement or Shard(0),
    )
    parameter.grad = gradient
    return LayoutFixture(optimizer, parameter, mesh)


@pytest.mark.parametrize("layout", ["partial", "placement", "mesh"])
def test_incompatible_gradient_layout_fails_before_any_mutation(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    from torch.distributed.tensor import Partial, Shard

    fixture = _layout_optimizer(
        monkeypatch,
        gradient_placement=Partial()
        if layout == "partial"
        else Shard(1)
        if layout == "placement"
        else Shard(0),
        different_mesh=layout == "mesh",
    )
    fixture.optimizer._plan_distributed_checked = True
    with pytest.raises(ValueError, match="projection.weight:.*gradient"):
        fixture.optimizer.step()
    assert not fixture.optimizer.state
    torch.testing.assert_close(
        local_buffer(fixture.parameter), torch.ones(2, 2), rtol=0, atol=0
    )


def test_matching_gradient_and_momentum_layouts_are_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch.distributed.tensor import Shard

    fixture = _layout_optimizer(monkeypatch)
    moment = _distributed(torch.zeros(2, 2), fixture.mesh, Shard(0))
    fixture.optimizer.state[fixture.parameter]["momentum"] = moment
    fixture.optimizer._validate_gradient_layouts()


def test_matching_gradient_with_incompatible_momentum_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch.distributed.tensor import Shard

    fixture = _layout_optimizer(monkeypatch)
    moment = _distributed(torch.zeros(2, 2), fixture.mesh, Shard(1))
    fixture.optimizer.state[fixture.parameter]["momentum"] = moment
    with pytest.raises(ValueError, match="momentum mesh and placements"):
        fixture.optimizer._validate_gradient_layouts()
    torch.testing.assert_close(local_buffer(moment), torch.zeros(2, 2), rtol=0, atol=0)


@pytest.mark.parametrize("distributed_side", ["parameter", "gradient"])
def test_plain_and_distributed_gradient_mixing_is_rejected(
    monkeypatch: pytest.MonkeyPatch, distributed_side: str
) -> None:
    fixture = _layout_optimizer(monkeypatch)
    if distributed_side == "parameter":
        fixture.parameter.grad = torch.ones(4, 2)
        optimizer = fixture.optimizer
    else:
        plain = torch.nn.Parameter(torch.ones(4, 2))
        plain.grad = fixture.parameter.grad
        optimizer = Muon([plain], fqns=["projection.weight"])
    with pytest.raises(ValueError, match="same distributed tensor representation"):
        optimizer._validate_gradient_layouts()


def test_gradient_layout_failure_is_coordinated_before_state_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch.distributed.tensor import Partial

    fixture = _layout_optimizer(monkeypatch, gradient_placement=Partial())
    optimizer = fixture.optimizer
    optimizer._plan_distributed_checked = True
    optimizer._plan_world = 2
    optimizer._plan_group = MagicMock(spec=dist.ProcessGroup)
    captured = []

    def gather(
        outputs: list[torch.Tensor], value: torch.Tensor, **kwargs: object
    ) -> None:
        assert value[0].item() == 1
        for output in outputs:
            output.copy_(value)

    def details(
        outputs: list[object], value: tuple[str, str] | None, **kwargs: object
    ) -> None:
        captured.append(value)
        outputs[:] = [None, value]

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    monkeypatch.setattr(torch.distributed, "all_gather_object", details)
    with pytest.raises(
        ValueError, match="distributed preflight failed:.*Partial gradient"
    ):
        optimizer.step()
    assert captured and captured[0] is not None and captured[0][0] == "configuration"
    assert not optimizer.state
    torch.testing.assert_close(
        local_buffer(fixture.parameter), torch.ones(2, 2), rtol=0, atol=0
    )


def test_plain_gradients_with_fp32_moments_are_accepted() -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))
    parameter.grad = torch.ones_like(parameter)
    optimizer = Muon([parameter], fqns=["projection.weight"])
    optimizer.state[parameter]["momentum"] = torch.zeros(2, 2, dtype=torch.float32)
    optimizer._validate_gradient_layouts()


@pytest.mark.parametrize(
    "local_counts,remote_counts", [((0, 0), (0, 3)), ((1, 0), (2, 0))]
)
def test_preflight_piggybacks_nonfinite_counts_without_another_collective(
    monkeypatch: pytest.MonkeyPatch,
    local_counts: tuple[int, int],
    remote_counts: tuple[int, int],
) -> None:
    def gather(
        outputs: list[torch.Tensor], value: torch.Tensor, **kwargs: object
    ) -> None:
        assert value.shape == (7,)
        for output in outputs:
            output.copy_(value)
        outputs[1][5:7].copy_(torch.tensor(remote_counts, dtype=torch.int64))

    objects = MagicMock()
    reduction = MagicMock()
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    monkeypatch.setattr(torch.distributed, "all_gather_object", objects)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduction)
    expected_state = local_counts[0] + remote_counts[0]
    expected_gradient = local_counts[1] + remote_counts[1]
    with pytest.raises(
        FloatingPointError,
        match=f"state={expected_state}, gradient={expected_gradient}",
    ):
        _optimizer()._check_compact_preflight(
            (True,),
            ("same policy",),
            None,
            torch.tensor(local_counts, dtype=torch.int64),
        )
    objects.assert_not_called()
    reduction.assert_not_called()


def test_healthy_input_counts_use_the_existing_single_host_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transfers = []
    original = torch.Tensor.tolist

    def host_read(value: torch.Tensor) -> list[int]:
        transfers.append(tuple(value.shape))
        return original(value)

    def gather(
        outputs: list[torch.Tensor], value: torch.Tensor, **kwargs: object
    ) -> None:
        for output in outputs:
            output.copy_(value)

    monkeypatch.setattr(torch.Tensor, "tolist", host_read)
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    _optimizer()._check_compact_preflight(
        (True,), ("error",), None, torch.zeros(2, dtype=torch.int64)
    )
    assert transfers == [(2, 7)]


def test_policy_disagreement_precedes_nonfinite_input_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def gather(
        outputs: list[torch.Tensor], value: torch.Tensor, **kwargs: object
    ) -> None:
        for output in outputs:
            output.copy_(value)
        outputs[1][3].add_(1)
        outputs[1][6] = 4

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    with pytest.raises(ValueError, match="hyperparameters differ"):
        _optimizer()._check_compact_preflight(
            (True,), ("input policy",), None, torch.zeros(2, dtype=torch.int64)
        )


@pytest.mark.parametrize("policy", ["error", "repair", "sanitize"])
def test_distributed_preflight_scans_only_valid_strict_configurations(
    monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    fixture = _layout_optimizer(monkeypatch)
    optimizer = fixture.optimizer
    optimizer._plan_distributed_checked = True
    optimizer._plan_world = 2
    scanner = MagicMock(return_value=torch.zeros(2, dtype=torch.int64))
    monkeypatch.setattr(optimizer, "_effective_input_policy", lambda: policy)
    monkeypatch.setattr(optimizer, "_local_nonfinite_input_counts", scanner)
    preflight = MagicMock()
    monkeypatch.setattr(optimizer, "_check_compact_preflight", preflight)
    assert optimizer._check_distributed_module_plan()
    assert scanner.call_count == (1 if policy == "error" else 0)
    assert preflight.call_args.args[3] is (
        scanner.return_value if policy == "error" else None
    )


def test_invalid_configuration_skips_input_scan_but_still_enters_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _layout_optimizer(monkeypatch)
    optimizer = fixture.optimizer
    optimizer._plan_distributed_checked = True
    optimizer._plan_world = 2
    optimizer.param_groups[0]["betas"] = (0.9,)
    scanner = MagicMock()
    monkeypatch.setattr(optimizer, "_local_nonfinite_input_counts", scanner)
    preflight = MagicMock()
    monkeypatch.setattr(optimizer, "_check_compact_preflight", preflight)
    assert optimizer._check_distributed_module_plan()
    scanner.assert_not_called()
    assert preflight.call_args.args[2][0] == "configuration"
    assert preflight.call_args.args[3] is None
