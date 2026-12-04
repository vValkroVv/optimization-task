"""Regression coverage for batched diagnostic host reads."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import NoReturn
from unittest.mock import patch

import pytest
import torch

from torchtitan.components.muon import Muon


@pytest.mark.parametrize("projection", [None, 1.0])
def test_step_uses_bound_router_flags_without_searching_names(
    projection: None | float,
) -> None:
    class BoundNames(tuple):
        def index(self, *args: object) -> NoReturn:
            pytest.fail("step searched the bound parameter names")

    router = torch.nn.Parameter(torch.ones(4, 4))
    router.grad = torch.zeros_like(router)
    optimizer = Muon(
        [router],
        fqns=["moe.router.gate.weight"],
        router_weight_norm_scale=projection,
        weight_decay=0.0,
    )
    plan = optimizer.selection
    optimizer.selection = replace(plan, fqns=BoundNames(plan.fqns))
    optimizer.step()
    expected_norm = 4.0 if projection is None else 2.0
    assert torch.linalg.vector_norm(router).item() == pytest.approx(expected_norm)


@pytest.mark.parametrize("change", ["reorder", "replace", "remove"])
def test_mutated_parameter_binding_fails_before_updates(change: str) -> None:
    parameters = [torch.nn.Parameter(torch.ones(2, 2)) for _ in range(2)]
    optimizer = Muon(parameters, fqns=["projection.weight", "gate.weight"])
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    if change == "reorder":
        optimizer.param_groups[0]["params"].reverse()
    elif change == "replace":
        replacement = torch.nn.Parameter(torch.ones(2, 2))
        replacement.grad = torch.ones_like(replacement)
        optimizer.param_groups[0]["params"][0] = replacement
        parameters.append(replacement)
    else:
        optimizer.param_groups[0]["params"].pop()
    with pytest.raises(ValueError, match="identities or order changed"):
        optimizer.step()
    assert not optimizer.state
    for parameter in parameters:
        torch.testing.assert_close(
            parameter, torch.ones_like(parameter), rtol=0, atol=0
        )


def test_diagnostics_never_read_individual_tensor_scalars(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter], fqns=["projection.weight"])
    optimizer._diag_fqns = ["projection.weight"]
    optimizer._diag = {
        "projection.weight": {
            "sumsq": torch.tensor(16.0),
            "count": 4,
            "ortho": [torch.tensor(0.5), torch.tensor(1.5)],
        }
    }

    def reject_scalar_read(tensor: torch.Tensor) -> None:
        raise AssertionError("diagnostics must transfer the whole table together")

    monkeypatch.setattr(torch.Tensor, "__float__", reject_scalar_read)
    with caplog.at_level(logging.INFO):
        optimizer._flush_diagnostics(7)
    assert any(
        "projection.weight update_rms=2.000e+00 ortho_ratio=1.000" in record.message
        for record in caplog.records
    )


def test_periodic_and_diagnostic_checks_share_one_counter_read() -> None:
    bias = torch.nn.Parameter(torch.ones(4))
    bias.grad = torch.ones_like(bias)
    optimizer = Muon([bias], fqns=["bias"], nonfinite_check_every=2, diag_log_every=3)
    with patch.object(
        optimizer, "_consume_nonfinite", wraps=optimizer._consume_nonfinite
    ) as read:
        for step in range(1, 7):
            optimizer.step()
            assert read.call_count == int(step % 2 == 0 or step % 3 == 0)
            read.reset_mock()


def test_sharded_diagnostics_count_local_elements_without_dtensor_reduction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.muon import muon as runtime
    from torchtitan.components.muon.routing import RankSlab

    class ShardUpdate(torch.Tensor):
        @staticmethod
        def __new__(cls) -> ShardUpdate:
            return torch.Tensor._make_subclass(cls, torch.ones(2, 2), False)

        def to_local(self) -> torch.Tensor:
            return self.as_subclass(torch.Tensor)

        def numel(self) -> int:
            return super().numel() * 2

    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter], fqns=["weight"])
    optimizer._diag = {}
    optimizer._diag_fqn = "weight"
    monkeypatch.setattr(
        runtime, "_is_dtensor", lambda value: isinstance(value, ShardUpdate)
    )
    monkeypatch.setattr(
        runtime,
        "local_buffer",
        lambda value: value.to_local() if isinstance(value, ShardUpdate) else value,
    )
    monkeypatch.setattr(
        runtime, "local_slab", lambda value, rank: RankSlab(rank, (0, 0), (2, 2))
    )
    with torch.no_grad():
        optimizer._apply_update(
            parameter, ShardUpdate(), lr=0.25, weight_decay=0, cautious=False
        )
    entry = optimizer._diag["weight"]
    assert entry["count"] == 4
    assert type(entry["sumsq"]) is torch.Tensor
    torch.testing.assert_close(entry["sumsq"], torch.tensor(0.25), rtol=0, atol=0)
