"""Adam initialization rejects ambiguous or invalid history before mutation."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from torchtitan.components.muon.muon import Muon


def histories() -> tuple[
    torch.optim.AdamW, Muon, torch.nn.Parameter, torch.nn.Parameter
]:
    matrix = torch.nn.Parameter(torch.ones(2, 3))
    bias = torch.nn.Parameter(torch.ones(3))
    source = torch.optim.AdamW([matrix, bias], lr=0.02, betas=(0.9, 0.95))
    for _ in range(3):
        matrix.grad = torch.full_like(matrix, 0.25)
        bias.grad = torch.full_like(bias, 0.5)
        source.step()
    target_matrix = torch.nn.Parameter(matrix.detach().clone())
    target_bias = torch.nn.Parameter(bias.detach().clone())
    target = Muon(
        [target_matrix, target_bias],
        fqns=["weight", "bias"],
        lr=0.003,
        weight_decay=0.07,
        betas=(0.9, 0.95),
        route=False,
        use_normuon=True,
    )
    return source, target, target_matrix, target_bias


def test_adam_init_keeps_target_groups_and_copies_biased_first_moment() -> None:
    source, target, matrix, bias = histories()
    before = {
        key: value for key, value in target.param_groups[0].items() if key != "params"
    }
    weights = (matrix.detach().clone(), bias.detach().clone())
    saved = source.state_dict()
    target.load_adam_state_dict(saved, source_fqns=["weight", "bias"])
    assert {
        key: value for key, value in target.param_groups[0].items() if key != "params"
    } == before
    torch.testing.assert_close(
        target.state[matrix]["momentum"], saved["state"][0]["exp_avg"], rtol=0, atol=0
    )
    assert target.state[matrix]["step"] == 0
    assert torch.count_nonzero(target.state[matrix]["normuon_v"]) == 0
    torch.testing.assert_close(
        target.state[bias]["exp_avg_sq"],
        saved["state"][1]["exp_avg_sq"],
        rtol=0,
        atol=0,
    )
    assert int(target.state[bias]["step"]) == 3
    for current, old in zip((matrix, bias), weights):
        torch.testing.assert_close(current, old, rtol=0, atol=0)


@pytest.mark.parametrize(
    "corruption",
    [
        "partial",
        "negative_variance",
        "nonfinite_moment",
        "beta_mismatch",
        "amsgrad",
        "maximize",
        "unknown_state",
    ],
)
def test_adam_init_rejects_bad_later_parameter_atomically(corruption: str) -> None:
    source, target, matrix, bias = histories()
    payload = deepcopy(source.state_dict())
    state = payload["state"][1]
    if corruption == "partial":
        del state["exp_avg_sq"]
    elif corruption == "negative_variance":
        state["exp_avg_sq"].fill_(-1)
    elif corruption == "nonfinite_moment":
        state["exp_avg"].fill_(float("nan"))
    elif corruption == "beta_mismatch":
        payload["param_groups"][0]["betas"] = (0.8, 0.9)
    elif corruption in ("amsgrad", "maximize"):
        payload["param_groups"][0][corruption] = True
    else:
        state["momentum_buffer"] = torch.zeros_like(bias)
    old_weights = (matrix.detach().clone(), bias.detach().clone())
    with pytest.raises(ValueError):
        target.load_adam_state_dict(payload, source_fqns=["weight", "bias"])
    assert not target.state
    for current, old in zip((matrix, bias), old_weights):
        torch.testing.assert_close(current, old, rtol=0, atol=0)


def test_raw_adam_init_requires_parameter_identity() -> None:
    source, target, _, _ = histories()
    with pytest.raises(ValueError, match="(?i)(name|fqn|identity)"):
        target.load_adam_state_dict(source.state_dict())
    assert not target.state


def test_duplicate_canonical_source_names_rejected() -> None:
    source, target, _, _ = histories()
    with pytest.raises(ValueError):
        target.load_adam_state_dict(
            source.state_dict(), source_fqns=["weight", "_orig_mod.weight"]
        )
    assert not target.state


@pytest.mark.parametrize("step", [-1, 1.5, float("inf"), True, torch.tensor([3])])
def test_invalid_adam_step_does_not_replace_existing_state(
    step: int | float | torch.Tensor,
) -> None:
    source, target, matrix, bias = histories()
    old_state = target._ensure_state(matrix, 0)
    old_state["momentum"].fill_(0.75)
    target._resident_normuon[0] = torch.full((1, 3), 0.125)
    cached = target._resident_normuon[0]
    payload = deepcopy(source.state_dict())
    payload["state"][1]["step"] = step
    with pytest.raises(ValueError):
        target.load_adam_state_dict(payload, source_fqns=["weight", "bias"])
    assert target.state[matrix] is old_state
    assert torch.equal(old_state["momentum"], torch.full_like(matrix, 0.75))
    assert bias not in target.state
    assert target._resident_normuon[0] is cached


def test_adam_import_rejects_muon_momentum_overflow_before_replacing_state() -> None:
    weight = torch.nn.Parameter(torch.ones(2, 2))
    source = torch.optim.AdamW([weight], betas=(0.9, 0.95))
    weight.grad = torch.full_like(weight, 1e6)
    source.step()
    target = Muon([weight], fqns=["weight"], state_dtype=torch.float16)
    weight.grad = torch.ones_like(weight)
    target.step()
    original = deepcopy(target.state_dict())
    assert target.state[weight]["momentum"].dtype == torch.float16
    with pytest.raises(ValueError, match="weight: exp_avg overflows torch.float16"):
        target.load_adam_state_dict(source.state_dict(), source_fqns=["weight"])
    torch.testing.assert_close(target.state_dict(), original, atol=0, rtol=0)


def test_source_history_is_not_mutated_or_aliased() -> None:
    source, target, matrix, _ = histories()
    payload = source.state_dict()
    original = payload["state"][0]["exp_avg"].clone()
    target.load_adam_state_dict(payload, source_fqns=["weight", "bias"])
    target.state[matrix]["momentum"].add_(42)
    torch.testing.assert_close(payload["state"][0]["exp_avg"], original, rtol=0, atol=0)


def test_uninitialized_adam_parameter_fails_with_no_partial_conversion() -> None:
    source, target, _, _ = histories()
    payload = deepcopy(source.state_dict())
    del payload["state"][1]
    with pytest.raises(ValueError, match="(?i)(history|uninitialized)"):
        target.load_adam_state_dict(payload, source_fqns=["weight", "bias"])
    assert not target.state


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("empty", [False, True])
def test_actual_ragged_adam_import_and_normal_muon_resume(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, empty: bool
) -> None:
    from typing import cast
    from unittest.mock import MagicMock

    from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
    from torch.distributed.tensor.placement_types import Placement

    from torchtitan.components.muon import muon as runtime
    from torchtitan.distributed.gfsdp import RaggedShard, RaggedShardDTensor

    mesh = MagicMock()
    mesh.ndim = 1
    mesh.mesh = torch.arange(3)
    mesh.size.return_value = 3
    mesh.get_coordinate.return_value = [1]
    count, start, counts = (0, 12, (0, 0, 12)) if empty else (5, 2, (2, 5, 5))

    def wrap(local: torch.Tensor, *, requires_grad: bool = False) -> RaggedShardDTensor:
        spec = DTensorSpec(
            mesh,
            cast(tuple[Placement, ...], (RaggedShard(count, start, counts),)),
            TensorMeta(torch.Size((3, 4)), (4, 1), local.dtype),
        )
        return RaggedShardDTensor.__new__(
            RaggedShardDTensor, local, spec, requires_grad=requires_grad
        )

    # The production wrapper is real; group creation and reduced-state distribution are mocked.
    monkeypatch.setattr(Muon, "_routing_group_for", lambda *args: (None, 1, 0, []))
    monkeypatch.setattr(
        runtime.DTensor, "from_local", lambda value, *args, **kwargs: value
    )
    param = wrap(torch.ones(count, dtype=dtype), requires_grad=True)
    moment = wrap(torch.arange(count, dtype=torch.float32) + 0.125)
    optimizer = Muon(
        [param], fqns=["weight"], route=False, use_normuon=True, init_from_adam=True
    )
    payload = {
        "state": {0: {"exp_avg": moment, "step": torch.tensor(9.0)}},
        "param_groups": [{"params": [0], "betas": (0.9, 0.95)}],
    }
    optimizer.load_adam_state_dict(payload, source_fqns=["weight"])
    imported = optimizer.state[param]["momentum"]
    assert isinstance(imported, RaggedShardDTensor)
    assert imported.dtype == torch.float32
    assert imported._spec.tensor_meta is not None
    assert imported._spec.tensor_meta.dtype == torch.float32
    assert imported.placements == param.placements
    torch.testing.assert_close(
        imported._local_tensor, moment._local_tensor, rtol=0, atol=0
    )
    assert imported._local_tensor.data_ptr() != moment._local_tensor.data_ptr() or empty
    saved = optimizer.state_dict()
    resumed = Muon([param], fqns=["weight"], route=False, use_normuon=True)
    resumed.load_state_dict(saved)
    resumed.check_resume_compatibility()
    restored = resumed.state[param]["momentum"]
    assert isinstance(restored, RaggedShardDTensor)
    torch.testing.assert_close(
        restored._local_tensor, moment._local_tensor, rtol=0, atol=0
    )
