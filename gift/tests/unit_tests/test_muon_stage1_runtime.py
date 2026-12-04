"""Schedule initialization must precede mutations; shared matrix math stays exact."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from torchtitan.components.muon.contract import collect_optim_plan
from torchtitan.components.muon.joint import JointMatrix, JointPiece
from torchtitan.components.muon.muon import MUON_SCALE, Muon
from torchtitan.protocols.optim import MatrixSplitOptions


def test_explicit_signature_remains_constraint_for_declarative_plan() -> None:
    model = nn.Linear(4, 3, bias=False)
    plan = collect_optim_plan(model, options=MatrixSplitOptions())
    source = Muon(
        model.parameters(),
        fqns=["weight"],
        selection=plan,
        plan_signature="custom-v1",
        route=False,
        ortho_dtype=torch.float32,
    )
    model.weight.grad = torch.ones_like(model.weight)
    source.step()
    restored = Muon(
        model.parameters(),
        fqns=["weight"],
        selection=plan,
        plan_signature="custom-v2",
        route=False,
        ortho_dtype=torch.float32,
    )
    restored.load_state_dict(copy.deepcopy(source.state_dict()))
    with pytest.raises(RuntimeError, match="module plan changed"):
        restored.check_resume_compatibility()


def test_raw_legacy_checkpoint_migrates_only_after_every_state_validates() -> None:
    first = nn.Parameter(torch.ones(3, 4))
    second = nn.Parameter(torch.ones(4, 3))
    source = Muon(
        [first, second],
        fqns=["first", "second"],
        use_normuon=True,
        route=False,
        ortho_dtype=torch.float32,
    )
    for param in (first, second):
        param.grad = torch.ones_like(param)
    source.step()
    payload = copy.deepcopy(source.state_dict())
    for state in payload["state"].values():
        del state["muon_plan_hash"]
        state["head_split_hash"] = source._legacy_head_split_hash
    payload["state"][1]["muon_state_layout_hash"] += 1
    source.load_state_dict(payload)
    with pytest.raises(RuntimeError, match="state layout changed"):
        source.check_resume_compatibility()
    assert "muon_plan_hash" not in source.state[first]
    source.state[second]["muon_state_layout_hash"] -= 1
    source.check_resume_compatibility()
    assert source.state[first]["muon_plan_hash"] == source._plan_hash_by_param[0]
    assert source.state[first]["head_split_hash"] == source._head_split_hash


@pytest.mark.parametrize("normuon", [False, True])
def test_raw_joint_legacy_checkpoint_keeps_exact_matrix_identity(normuon: bool) -> None:
    parts = [nn.Parameter(torch.ones(2, 4)), nn.Parameter(torch.ones(3, 4))]
    optimizer = Muon(
        parts,
        fqns=["left", "right"],
        route=False,
        use_normuon=normuon,
        ortho_dtype=torch.float32,
        joint_specs=[JointMatrix("joint", (JointPiece(0), JointPiece(1)))],
    )
    for part in parts:
        part.grad = torch.ones_like(part)
    optimizer.step()
    payload = copy.deepcopy(optimizer.state_dict())
    for idx, state in payload["state"].items():
        legacy_hash = optimizer._legacy_plan_hash_by_param[idx]
        assert legacy_hash is not None
        state["muon_plan_hash"] = legacy_hash
    optimizer.load_state_dict(payload)
    optimizer.check_resume_compatibility()
    for idx, part in enumerate(parts):
        assert (
            optimizer.state[part]["muon_plan_hash"]
            == optimizer._plan_hash_by_param[idx]
        )
    changed = Muon(
        parts,
        fqns=["left", "right"],
        route=False,
        use_normuon=normuon,
        ortho_dtype=torch.float32,
        joint_specs=[JointMatrix("joint", (JointPiece(1), JointPiece(0)))],
    )
    changed.load_state_dict(copy.deepcopy(payload))
    with pytest.raises(RuntimeError, match="module plan changed"):
        changed.check_resume_compatibility()


@pytest.mark.parametrize("warm", [False, True])
def test_routing_initialization_failure_precedes_adam_and_state_mutation(
    monkeypatch: pytest.MonkeyPatch, warm: bool
) -> None:
    bias = nn.Parameter(torch.ones(3))
    matrix = nn.Parameter(torch.ones(3, 4))
    optimizer = Muon(
        [bias, matrix],
        fqns=["bias", "matrix"],
        route=False,
        ortho_dtype=torch.float32,
    )
    for param in (bias, matrix):
        param.grad = torch.ones_like(param)
    if warm:
        optimizer.step()
        optimizer._routing_ready = False
    before = copy.deepcopy(optimizer.state_dict())
    weights = [param.detach().clone() for param in (bias, matrix)]
    step = getattr(optimizer, "_step_count", 0)

    def fail_schedule(params: list[torch.Tensor]) -> None:
        assert params == [(1, matrix)]
        raise ValueError("invalid schedule geometry")

    monkeypatch.setattr(optimizer, "_init_routing", fail_schedule)
    with pytest.raises(ValueError, match="invalid schedule geometry"):
        optimizer.step()
    assert getattr(optimizer, "_step_count", 0) == step
    for param, expected in zip((bias, matrix), weights):
        torch.testing.assert_close(param, expected, rtol=0, atol=0)
    after = optimizer.state_dict()
    assert before["param_groups"] == after["param_groups"]
    assert before["state"].keys() == after["state"].keys()
    for index, expected_state in before["state"].items():
        for key, expected in expected_state.items():
            actual = after["state"][index][key]
            if isinstance(expected, torch.Tensor):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            else:
                assert actual == expected


@pytest.mark.parametrize("shape", [(3, 7), (7, 3)])
@pytest.mark.parametrize("normuon", [False, True])
@pytest.mark.parametrize("renorm", [False, True])
def test_shared_matrix_postprocessing_matches_original_order(
    shape: tuple[int, int], normuon: bool, renorm: bool
) -> None:
    param = nn.Parameter(torch.ones(shape))
    optimizer = Muon(
        [param],
        fqns=["weight"],
        route=False,
        use_normuon=normuon,
        renorm_update_rms=renorm,
        ortho_dtype=torch.float32,
    )
    block = torch.randn(shape, generator=torch.Generator().manual_seed(154))
    variance = torch.zeros(optimizer._normuon_shape(shape)) if normuon else None
    expected_variance = None if variance is None else variance.clone()
    expected = block
    if expected_variance is not None:
        expected = optimizer._apply_variance_reduction(
            expected, expected_variance, 0.95
        )
    if renorm:
        ratio = (
            torch.linalg.vector_norm(expected, dtype=torch.float32) / min(shape) ** 0.5
        )
        expected = expected * (1.0 / ratio.clamp_min(1e-4)).clamp(
            max=optimizer.renorm_max_scale
        ).to(expected.dtype)
    expected = expected * (MUON_SCALE * max(shape) ** 0.5)
    actual = optimizer._finish_matrix_update(
        block, variance=variance, beta2=0.95, fqns=("weight",)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if variance is not None:
        torch.testing.assert_close(variance, expected_variance, rtol=0, atol=0)
