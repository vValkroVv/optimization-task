"""CPU checks for finite input preservation and reusable repair scratch."""

import copy
import logging
from typing import Any

import pytest
import torch

from torchtitan.components.muon.kernels import (
    count_nonfinite_,
    finite_gradient,
    repair_state_,
)
from torchtitan.components.muon.muon import Muon


def test_finite_gradient_preserves_small_values_and_repairs_state() -> None:
    grad = torch.tensor([1e-12, float("inf"), float("nan"), -2.0])
    moment = torch.tensor([1e12, 3.0, float("inf"), float("nan")])
    out = torch.empty_like(moment)
    counts = torch.zeros(2, dtype=torch.long)
    result = finite_gradient(grad, moment, out, counts)
    assert result is out
    torch.testing.assert_close(
        out, torch.tensor([1e-12, 3.0, 0.0, -2.0]), rtol=0, atol=0
    )
    torch.testing.assert_close(moment, torch.tensor([1e12, 3.0, 0.0, 0.0]))
    assert counts.tolist() == [2, 2]
    assert grad[1].isinf() and grad[2].isnan()


def test_repair_state_zeros_all_nonfinite_values() -> None:
    state = torch.tensor([float("inf"), -float("inf"), float("nan"), 4.0])
    counts = torch.zeros(2, dtype=torch.long)
    repair_state_(state, counts)
    torch.testing.assert_close(state, torch.tensor([0.0, 0.0, 0.0, 4.0]))
    assert counts.tolist() == [3, 0]


@pytest.mark.parametrize("shape", [(2, 2), (4,)])
@pytest.mark.parametrize("source", ["gradient", "state"])
@pytest.mark.parametrize(
    "policies", [{}, {"nonfinite_input_policy": "error", "nonfinite_policy": "zero"}]
)
def test_strict_inputs_fail_before_any_parameter_or_state_mutation(
    shape: tuple[int, ...], source: str, policies: dict[str, Any]
) -> None:
    first = torch.nn.Parameter(torch.ones(4))
    target = torch.nn.Parameter(torch.ones(shape))
    optimizer = Muon([first, target], fqns=["first.bias", "target.weight"], **policies)
    for parameter in (first, target):
        parameter.grad = torch.ones_like(parameter)
    if source == "state":
        optimizer.step()
        key = "momentum" if target.ndim == 2 else "exp_avg_sq"
        optimizer.state[target][key].flatten()[0] = float("nan")
    else:
        assert target.grad is not None
        target.grad.flatten()[0] = float("nan")
    original_parameters = [parameter.detach().clone() for parameter in (first, target)]
    original_state_count = len(optimizer.state)
    # Snapshot by value rather than copied Parameter keys.
    state_values = [
        copy.deepcopy(optimizer.state.get(parameter, {}))
        for parameter in (first, target)
    ]
    with pytest.raises(FloatingPointError, match="nonfinite inputs"):
        optimizer.step()
    for parameter, original, state in zip(
        (first, target), original_parameters, state_values
    ):
        torch.testing.assert_close(parameter, original, rtol=0, atol=0)
        current = optimizer.state.get(parameter, {})
        assert current.keys() == state.keys()
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(
                    current[key], value, rtol=0, atol=0, equal_nan=True
                )
            else:
                assert current[key] == value
    assert len(optimizer.state) == original_state_count


@pytest.mark.parametrize("output_policy", ["warn", "zero"])
def test_inherited_permissive_policy_sanitizes_and_respects_warning_policy(
    output_policy: str, caplog: pytest.LogCaptureFixture
) -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    parameter.grad = torch.full_like(parameter, float("nan"))
    optimizer = Muon(
        [parameter], fqns=["projection.weight"], nonfinite_policy=output_policy
    )
    assert optimizer.nonfinite_input_policy == "inherit"
    with caplog.at_level(logging.WARNING):
        optimizer.step()
    assert torch.isfinite(parameter).all()
    assert torch.isfinite(optimizer.state[parameter]["momentum"]).all()
    warnings = [
        record
        for record in caplog.records
        if "nonfinite gradient entries" in record.message
    ]
    assert bool(warnings) == (output_policy == "warn")


def test_explicit_repair_overrides_default_raise_and_reports_repair(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    parameter.grad = torch.full_like(parameter, float("inf"))
    optimizer = Muon(
        [parameter], fqns=["projection.weight"], nonfinite_input_policy="repair"
    )
    with caplog.at_level(logging.WARNING):
        optimizer.step()
    assert torch.isfinite(parameter).all()
    assert any(
        "nonfinite gradient entries" in record.message for record in caplog.records
    )


def test_container_schema_defaults_to_inherited_input_policy() -> None:
    from torchtitan.components.muon.container import MuonOptimizersContainer

    assert MuonOptimizersContainer.Config().nonfinite_input_policy == "inherit"


@pytest.mark.parametrize("shape", [(2, 2), (4,)])
@pytest.mark.parametrize("input_policy", ["inherit", "repair"])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_sanitization_zeros_bad_gradients_while_explicit_repair_substitutes_momentum(
    shape: tuple[int, ...], input_policy: str, state_dtype: torch.dtype
) -> None:
    parameter = torch.nn.Parameter(torch.ones(shape))
    parameter.grad = torch.ones_like(parameter)
    optimizer = Muon(
        [parameter],
        fqns=["projection.weight"],
        nonfinite_policy="zero",
        nonfinite_input_policy=input_policy,
        state_dtype=state_dtype,
    )
    optimizer.step()
    key = "momentum" if parameter.ndim == 2 else "exp_avg"
    previous = optimizer.state[parameter][key].clone()
    parameter.grad.fill_(float("inf"))
    optimizer.step()
    beta = (
        optimizer.param_groups[0]["muon_momentum"]
        if parameter.ndim == 2
        else optimizer.param_groups[0]["betas"][0]
    )
    expected = previous if input_policy == "repair" else previous * beta
    torch.testing.assert_close(optimizer.state[parameter][key], expected)


def test_read_only_count_handles_strided_inputs_and_preserves_counter_columns() -> None:
    source = torch.tensor(
        [[float("nan"), 1.0, float("inf")], [2.0, -float("inf"), 3.0]]
    )
    view = source.T
    original = source.clone()
    counts = torch.tensor([7, 0], dtype=torch.int64)
    count_nonfinite_(view, counts, 1)
    assert counts.tolist() == [7, 3]
    torch.testing.assert_close(source, original, rtol=0, atol=0, equal_nan=True)
