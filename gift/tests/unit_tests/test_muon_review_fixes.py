"""Regressions for frozen routers, LR import, and pipeline chunk identity."""

from __future__ import annotations

import copy
from typing import cast

import pytest
import torch
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)

from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.muon import Muon
from torchtitan.components.optimizer import OptimizersContainer


@pytest.mark.parametrize("gradient", [None, 0.0, 1.0])
def test_router_with_zero_lr_is_unchanged(gradient: None | float) -> None:
    router = nn.Parameter(torch.full((2, 3), 2.0))
    other = nn.Parameter(torch.ones(3))
    router.grad = None if gradient is None else torch.full_like(router, gradient)
    other.grad = torch.ones_like(other)
    optimizer = Muon(
        [{"params": [router], "lr": 0.0}, {"params": [other], "lr": 0.01}],
        fqns=["moe.router.gate.weight", "bias"],
        router_weight_norm_scale=1.0,
        route=False,
    )
    optimizer.step()
    assert torch.equal(router, torch.full_like(router, 2.0))


def test_router_without_gradient_is_unchanged() -> None:
    router = nn.Parameter(torch.full((2, 3), 2.0))
    optimizer = Muon(
        [router],
        fqns=["moe.router.gate.weight"],
        router_weight_norm_scale=1.0,
        route=False,
        lr=0.01,
    )
    optimizer.step()
    assert torch.equal(router, torch.full_like(router, 2.0))


@pytest.mark.parametrize("base", [0.02, 0.003])
@pytest.mark.parametrize("groups", [1, 2])
def test_scheduler_history_preserves_target_lr_groups(base: float, groups: int) -> None:
    source_optimizer = torch.optim.AdamW([nn.Parameter(torch.ones(2))], lr=0.02)
    source = LRSchedulersContainer(
        cast(OptimizersContainer, [source_optimizer]), lambda step: (step + 1) / 10
    )
    for _ in range(3):
        source_optimizer.step()
        source.step()
    target_optimizer = torch.optim.AdamW(
        [
            {"params": [nn.Parameter(torch.ones(2))], "lr": base * (i + 1)}
            for i in range(groups)
        ]
    )
    target = LRSchedulersContainer(
        cast(OptimizersContainer, [target_optimizer]), lambda step: (step + 1) / 10
    )
    target.position_only_load_state().load_state_dict(source.state_dict())
    assert target.schedulers[0].base_lrs == [base * (i + 1) for i in range(groups)]
    assert [g["lr"] for g in target_optimizer.param_groups] == pytest.approx(
        [base * (i + 1) * 0.4 for i in range(groups)]
    )
    target_optimizer.step()
    target.step()
    assert [g["lr"] for g in target_optimizer.param_groups] == pytest.approx(
        [base * (i + 1) * 0.5 for i in range(groups)]
    )


@pytest.mark.parametrize("normuon", [False, True])
def test_dcp_parameter_identity_survives_pipeline_chunk_split(normuon: bool) -> None:
    model = nn.ModuleDict({"layers": nn.ModuleList([nn.Linear(3, 2), nn.Linear(3, 2)])})
    source = Muon(
        model.parameters(),
        fqns=[n for n, _ in model.named_parameters()],
        route=False,
        use_normuon=normuon,
        ortho_dtype=torch.float32,
    )
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    source.step()
    options = StateDictOptions(flatten_optimizer_state_dict=True)
    payload = copy.deepcopy(get_optimizer_state_dict(model, source, options=options))
    target_model = copy.deepcopy(model)
    layers = target_model["layers"]
    assert isinstance(layers, nn.ModuleList)
    targets = [
        Muon(
            layer.parameters(),
            fqns=[f"layers.{i}.{n}" for n, _ in layer.named_parameters()],
            route=False,
            use_normuon=normuon,
            ortho_dtype=torch.float32,
        )
        for i, layer in enumerate(layers)
    ]
    set_optimizer_state_dict(
        target_model, targets, optim_state_dict=payload, options=options
    )
    for optimizer in targets:
        optimizer.check_resume_compatibility()
    for p in target_model.parameters():
        p.grad = torch.ones_like(p)
    source.step()
    for optimizer in targets:
        optimizer.step()
    for expected, actual in zip(model.parameters(), target_model.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_exact_v2_plan_metadata_migrates_after_validation() -> None:
    model = nn.Linear(3, 2)
    optimizer = Muon(
        model.parameters(), fqns=[n for n, _ in model.named_parameters()], route=False
    )
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    for idx, parameter in enumerate(model.parameters()):
        optimizer.state[parameter]["muon_plan_hash"] = optimizer._v2_plan_hash_by_param[
            idx
        ]
    optimizer.check_resume_compatibility()
    for idx, parameter in enumerate(model.parameters()):
        assert (
            optimizer.state[parameter]["muon_plan_hash"]
            == optimizer._plan_hash_by_param[idx]
        )
