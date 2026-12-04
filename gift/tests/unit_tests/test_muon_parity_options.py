"""CPU numerical checks for Composer-compatible Muon options."""

from __future__ import annotations

from typing import cast
from unittest.mock import patch

import pytest
import torch

from torchtitan.components.muon import Muon, MuonOptimizersContainer
from torchtitan.components.muon.ortho import orthogonalize
from torchtitan.components.optimizer import OptimizersContainer


@pytest.mark.parametrize("num_iters", [5, 6, 7, 8])
def test_polishing_iterations_match_scalar_singular_value_recurrence(
    num_iters: int,
) -> None:
    values = torch.tensor([0.8, 0.3, 0.01])
    matrix = torch.diag(values).unsqueeze(0)
    expected = values / (torch.linalg.vector_norm(values) * 1.0125 + 1e-7)
    coefficients = [
        (3.7735, -8.3649, 4.7397),
        (4.1015, -10.5015, 6.8262),
        (3.4766, -8.7202, 5.8348),
        (2.7722, -7.0218, 5.7043),
        (3.2507, -6.2916, 5.2491),
    ] + [(1.875, -1.25, 0.375)] * (num_iters - 5)
    for a, b, c in coefficients:
        expected = a * expected + b * expected**3 + c * expected**5
    actual = orthogonalize(matrix, math_dtype=torch.float32, num_iters=num_iters)
    torch.testing.assert_close(actual[0], torch.diag(expected), atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("num_iters", [4, 9, 5.0, True])
def test_invalid_iteration_counts_rejected(num_iters: int | float | bool) -> None:
    with pytest.raises(ValueError, match="num_iters"):
        MuonOptimizersContainer.Config(num_iters=cast(int, num_iters))
    with pytest.raises(ValueError, match="num_iters"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            fqns=["weight"],
            num_iters=cast(int, num_iters),
        )


@pytest.mark.parametrize("cap", [0.5, float("nan"), float("inf")])
def test_invalid_renormalization_caps_rejected(cap: float) -> None:
    with pytest.raises(ValueError, match="renorm_max_scale"):
        MuonOptimizersContainer.Config(renorm_max_scale=cap)
    with pytest.raises(ValueError, match="renorm_max_scale"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            fqns=["weight"],
            renorm_max_scale=cap,
        )


@pytest.mark.parametrize("cap", [1.0, 1.5, 3.0])
def test_update_renormalization_uses_requested_cap(cap: float) -> None:
    parameter = torch.nn.Parameter(torch.zeros(2, 2))
    optimizer = Muon(
        [parameter],
        fqns=["weight"],
        lr=0.1,
        weight_decay=0,
        renorm_update_rms=True,
        renorm_max_scale=cap,
        route=False,
        ortho_dtype=torch.float32,
    )
    torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    parameter.grad = torch.ones_like(parameter)
    # A low-RMS orthogonalizer result requires amplification above every tested cap.
    with patch(
        "torchtitan.components.muon.muon.orthogonalize",
        side_effect=lambda x, **kw: torch.full_like(x, 0.01),
    ):
        optimizer.step()
    expected = torch.full_like(parameter, -0.1 * 0.2 * 2**0.5 * 0.01 * cap)
    torch.testing.assert_close(parameter, expected)


def test_muon_adam_beta2_inherits_adamw_config_default() -> None:
    assert MuonOptimizersContainer.Config().beta2 == OptimizersContainer.Config().beta2
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = Muon([parameter], fqns=["bias"], route=False)
    assert optimizer.param_groups[0]["betas"][1] == OptimizersContainer.Config().beta2


@pytest.mark.parametrize("lr", [0.0, 0.001, 0.01])
def test_scheduled_group_decay_matches_adamw_for_both_policies(lr: float) -> None:
    matrix = torch.nn.Parameter(torch.ones(2, 2))
    bias = torch.nn.Parameter(torch.ones(2))
    optimizer = Muon(
        [
            {"params": [matrix], "lr": lr, "weight_decay": 0.1},
            {"params": [bias], "lr": 2 * lr, "weight_decay": 0.3},
        ],
        fqns=["weight", "bias"],
        route=False,
        ortho_dtype=torch.float32,
    )
    matrix.grad = torch.zeros_like(matrix)
    bias.grad = torch.zeros_like(bias)
    optimizer.step()
    torch.testing.assert_close(matrix, torch.full_like(matrix, 1 - lr * 0.1))
    torch.testing.assert_close(bias, torch.full_like(bias, 1 - 2 * lr * 0.3))
