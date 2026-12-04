"""CPU DCP optimizer restoration and NorMuon layout compatibility checks."""

from __future__ import annotations

import copy
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)

from torchtitan.components.muon.muon import Muon


def _optimizer(model: torch.nn.Module, **kwargs: Any) -> Muon:
    optimizer = Muon(
        model.parameters(),
        fqns=[name for name, _ in model.named_parameters()],
        route=False,
        ortho_dtype=torch.float32,
        **kwargs,
    )
    torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    return optimizer


@pytest.mark.parametrize("use_normuon", [False, True])
@pytest.mark.parametrize("flatten", [False, True])
def test_dcp_bf16_parameters_preserve_fp32_state_and_continue_exactly(
    use_normuon: bool, flatten: bool
) -> None:
    generator = torch.Generator().manual_seed(816)
    original_model = nn.Linear(5, 3, dtype=torch.bfloat16)
    original = _optimizer(original_model, use_normuon=use_normuon)
    for _ in range(2):
        for parameter in original_model.parameters():
            parameter.grad = torch.randn(parameter.shape, generator=generator).to(
                parameter.dtype
            )
        original.step()
    options = StateDictOptions(flatten_optimizer_state_dict=flatten)
    payload = copy.deepcopy(
        get_optimizer_state_dict(original_model, original, options=options)
    )
    restored_model = copy.deepcopy(original_model)
    restored = _optimizer(restored_model, use_normuon=use_normuon)
    set_optimizer_state_dict(
        restored_model, restored, optim_state_dict=payload, options=options
    )
    restored.check_resume_compatibility()
    for expected_parameter, actual_parameter in zip(
        original_model.parameters(), restored_model.parameters()
    ):
        expected_state = original.state[expected_parameter]
        actual_state = restored.state[actual_parameter]
        assert set(actual_state) == set(expected_state)
        for name, expected in expected_state.items():
            actual = actual_state[name]
            if isinstance(expected, torch.Tensor):
                assert expected.dtype == torch.float32
                assert actual.dtype == expected.dtype
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            else:
                assert actual == expected
    for _ in range(2):
        for expected_parameter, actual_parameter in zip(
            original_model.parameters(), restored_model.parameters()
        ):
            gradient = torch.randn(expected_parameter.shape, generator=generator).to(
                expected_parameter.dtype
            )
            expected_parameter.grad = gradient.clone()
            actual_parameter.grad = gradient.clone()
        original.step()
        restored.step()
        for expected, actual in zip(
            original_model.parameters(), restored_model.parameters()
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(4, 4), (3, 5)])
@pytest.mark.parametrize("declared", [False, True])
def test_normuon_row_policy_change_rejected_before_update(
    shape: tuple[int, int], declared: bool
) -> None:
    model = nn.Linear(shape[1], shape[0], bias=False)
    options = {"plan_signature": "stable"} if declared else {}
    original = _optimizer(model, use_normuon=True, normuon_row_only=False, **options)
    model.weight.grad = torch.ones_like(model.weight)
    original.step()
    resumed_model = copy.deepcopy(model)
    resumed = _optimizer(
        resumed_model, use_normuon=True, normuon_row_only=True, **options
    )
    resumed.load_state_dict(copy.deepcopy(original.state_dict()))
    before = resumed_model.weight.detach().clone()
    before_momentum = resumed.state[resumed_model.weight]["momentum"].clone()
    resumed_model.weight.grad = torch.ones_like(resumed_model.weight)
    with pytest.raises(
        RuntimeError, match="state layout|state-layout|module plan changed"
    ):
        resumed.step()
    torch.testing.assert_close(resumed_model.weight, before, rtol=0, atol=0)
    torch.testing.assert_close(
        resumed.state[resumed_model.weight]["momentum"], before_momentum, rtol=0, atol=0
    )


@pytest.mark.parametrize("declared", [False, True])
def test_semantic_plan_signature_covers_state_layout_when_redundant_marker_missing(
    declared: bool,
) -> None:
    model = nn.Linear(4, 4, bias=False)
    options = {"plan_signature": "stable"} if declared else {}
    original = _optimizer(model, use_normuon=True, **options)
    model.weight.grad = torch.ones_like(model.weight)
    original.step()
    payload = copy.deepcopy(original.state_dict())
    del payload["state"][0]["muon_state_layout_hash"]
    restored = _optimizer(copy.deepcopy(model), use_normuon=True, **options)
    restored.load_state_dict(payload)
    restored.check_resume_compatibility()


@pytest.mark.parametrize("use_normuon", [False, True])
def test_raw_normuon_enablement_changes_are_not_reinterpreted(
    use_normuon: bool,
) -> None:
    model = nn.Linear(4, 4, bias=False)
    original = _optimizer(model, use_normuon=use_normuon)
    model.weight.grad = torch.ones_like(model.weight)
    original.step()
    restored = _optimizer(copy.deepcopy(model), use_normuon=not use_normuon)
    restored.load_state_dict(copy.deepcopy(original.state_dict()))
    with pytest.raises(RuntimeError, match="state layout changed"):
        restored.check_resume_compatibility()


def _checkpoint_validation_case(
    *, second_is_muon: bool = True
) -> tuple[Muon, list[torch.nn.Parameter]]:
    first = nn.Parameter(torch.ones(2))
    second = nn.Parameter(torch.ones(3, 3))
    optimizer = Muon(
        [first, second],
        fqns=["bias", "weight" if second_is_muon else "output.weight"],
        use_normuon=True,
        route=False,
        ortho_dtype=torch.float32,
    )
    first.grad = torch.ones_like(first)
    second.grad = torch.ones_like(second)
    optimizer.step()
    return optimizer, [first, second]


@pytest.mark.parametrize(
    "field,second_is_muon",
    [
        ("momentum", True),
        ("step", True),
        ("normuon_v", True),
        ("exp_avg", False),
        ("exp_avg_sq", False),
    ],
)
def test_incomplete_checkpoint_fails_before_preceding_parameter_updates(
    field: str, second_is_muon: bool
) -> None:
    optimizer, parameters = _checkpoint_validation_case(second_is_muon=second_is_muon)
    payload = copy.deepcopy(optimizer.state_dict())
    del payload["state"][1][field]
    optimizer.load_state_dict(payload)
    before = [parameter.detach().clone() for parameter in parameters]
    first_moment = optimizer.state[parameters[0]]["exp_avg"].clone()
    with pytest.raises(RuntimeError, match="checkpoint"):
        optimizer.step()
    for parameter, expected in zip(parameters, before):
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        optimizer.state[parameters[0]]["exp_avg"], first_moment, rtol=0, atol=0
    )


@pytest.mark.parametrize("step", [-1, 1.5, True, float("nan"), torch.tensor(1)])
def test_invalid_resume_step_fails_before_updates(step: int) -> None:
    optimizer, parameters = _checkpoint_validation_case(second_is_muon=False)
    payload = copy.deepcopy(optimizer.state_dict())
    payload["state"][1]["step"] = step
    optimizer.load_state_dict(payload)
    before = [parameter.detach().clone() for parameter in parameters]
    with pytest.raises(RuntimeError, match="checkpoint step.*nonnegative integer"):
        optimizer.step()
    for parameter, expected in zip(parameters, before):
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(2,), (4,), (3, 1)])
def test_incompatible_normuon_buffer_shape_fails_before_updates(
    shape: tuple[int, ...],
) -> None:
    optimizer, parameters = _checkpoint_validation_case()
    payload = copy.deepcopy(optimizer.state_dict())
    payload["state"][1]["normuon_v"] = torch.zeros(shape)
    optimizer.load_state_dict(payload)
    before = [parameter.detach().clone() for parameter in parameters]
    with pytest.raises(RuntimeError, match="normuon_v.*shape"):
        optimizer.step()
    for parameter, expected in zip(parameters, before):
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


def test_incomplete_checkpoint_error_joins_distributed_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optimizer, parameters = _checkpoint_validation_case()
    payload = copy.deepcopy(optimizer.state_dict())
    del payload["state"][1]["momentum"]
    optimizer.load_state_dict(payload)
    optimizer._plan_distributed_checked = True
    optimizer._plan_world = 2
    optimizer._plan_group = MagicMock()
    errors = []

    def gather(
        outputs: list[torch.Tensor], value: torch.Tensor, **kwargs: object
    ) -> None:
        assert value[0].item() == 1
        for output in outputs:
            output.copy_(value)

    def details(
        outputs: list[object], value: tuple[str, str] | None, **kwargs: object
    ) -> None:
        errors.append(value)
        outputs[:] = [value, None]

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    monkeypatch.setattr(torch.distributed, "all_gather_object", details)
    before = [parameter.detach().clone() for parameter in parameters]
    with pytest.raises(RuntimeError, match="distributed preflight.*momentum"):
        optimizer.step()
    assert errors and errors[0] is not None and errors[0][0] == "resume"
    for parameter, expected in zip(parameters, before):
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


def test_missing_joint_normuon_history_is_rejected_after_first_step() -> None:
    from torchtitan.components.muon.joint import JointMatrix, JointPiece

    parameters = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    optimizer = Muon(
        parameters,
        fqns=["left", "right"],
        joint_specs=(JointMatrix("joined", (JointPiece(0), JointPiece(1))),),
        use_normuon=True,
        route=False,
        ortho_dtype=torch.float32,
    )
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    payload = copy.deepcopy(optimizer.state_dict())
    del payload["state"][0]["joint_normuon_0"]
    optimizer.load_state_dict(payload)
    before = [parameter.detach().clone() for parameter in parameters]
    with pytest.raises(RuntimeError, match="joint_normuon_0"):
        optimizer.step()
    for parameter, expected in zip(parameters, before):
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


def test_resume_parameter_step_disagreement_is_in_preflight_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optimizer, parameters = _checkpoint_validation_case(second_is_muon=False)
    optimizer._plan_distributed_checked = True
    optimizer._plan_world = 2
    optimizer._plan_group = MagicMock()
    contexts = []

    def capture(
        presence: tuple[bool, ...],
        context: tuple[object, ...],
        error: object,
        input_counts: torch.Tensor | None,
    ) -> None:
        assert error is None
        contexts.append(context)

    monkeypatch.setattr(optimizer, "_check_compact_preflight", capture)
    optimizer._check_distributed_module_plan()
    optimizer.state[parameters[1]]["step"] = 100
    optimizer._check_distributed_module_plan()
    assert optimizer._preflight_digest(contexts[0]) != optimizer._preflight_digest(
        contexts[1]
    )
