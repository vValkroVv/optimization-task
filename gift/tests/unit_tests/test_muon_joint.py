# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Joint matrix assembly must match optimization of the assembled parameter."""

import copy
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from torchtitan.components.muon.joint import JointMatrix, JointPiece
from torchtitan.components.muon.muon import Muon


def ready(opt: Muon) -> Muon:
    torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    return opt


def _mock_preflight_exchange(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    opt: Muon,
    exchange: Callable[..., None],
) -> None:
    """Express adversarial rank metadata, then encode the real compact wire format."""
    errors: list[tuple[str, str] | None] = []

    def gather(
        output: list[torch.Tensor], value: torch.Tensor, *, group: object
    ) -> None:
        presence = tuple(param.grad is not None for param in opt._param_of_index)
        context = (
            opt._validate_live_binding(),
            opt._config_fingerprint_context(),
            (getattr(opt, "_step_count", 0), opt._diag_logs_done),
        )
        metadata: list[Any] = [None] * opt._plan_world
        exchange(metadata, (presence, context, None), group=group)
        errors[:] = [entry[2] for entry in metadata]
        for index, (rank_presence, rank_context, error) in enumerate(metadata):
            output[index].copy_(
                torch.tensor(
                    [
                        int(error is not None),
                        *opt._preflight_digest(rank_presence),
                        *opt._preflight_digest(rank_context),
                        0,
                        0,
                    ],
                    dtype=value.dtype,
                )
            )
        # Preserve actual local validation verdict instead of synthesizing it.
        output[0][0].copy_(value[0])
        output[0][5:7].copy_(value[5:7])

    def objects(output: list[Any], value: Any, *, group: object) -> None:
        if value is None or (isinstance(value, tuple) and len(value) == 2):
            output[:] = [value, *errors[1:]]
        else:
            exchange(output, value, group=group)

    monkeypatch.setattr(module.dist, "all_gather", gather)
    monkeypatch.setattr(module.dist, "all_gather_object", objects)


def optimizer(
    params: Sequence[torch.Tensor | dict[str, Any]],
    *,
    pieces: tuple[JointPiece, ...] | None = None,
    **kwargs: Any,
) -> Muon:
    if pieces is None:
        pieces = (JointPiece(0), JointPiece(1))
    return ready(
        Muon(
            params,
            fqns=["left", "right"],
            joint_specs=(JointMatrix("joined", pieces),),
            route=False,
            ortho_dtype=torch.float32,
            **kwargs,
        )
    )


@pytest.mark.parametrize("use_normuon", [False, True])
def test_joint_update_matches_single_concatenated_matrix(use_normuon: bool) -> None:
    generator = torch.Generator().manual_seed(42)
    left = nn.Parameter(torch.randn(3, 4, generator=generator))
    right = nn.Parameter(torch.randn(2, 4, generator=generator))
    whole = nn.Parameter(torch.cat([left.detach(), right.detach()]))
    joint = optimizer([left, right], use_normuon=use_normuon)
    reference = ready(
        Muon(
            [whole],
            fqns=["whole"],
            route=False,
            ortho_dtype=torch.float32,
            use_normuon=use_normuon,
        )
    )
    for _ in range(3):
        gradient = torch.randn(5, 4, generator=generator)
        left.grad = gradient[:3].clone()
        right.grad = gradient[3:].clone()
        whole.grad = gradient.clone()
        joint.step()
        reference.step()
        torch.testing.assert_close(torch.cat([left, right]), whole, rtol=0, atol=0)


def test_sliced_joint_sources_scatter_in_declared_order() -> None:
    original = torch.arange(20, dtype=torch.float32).reshape(5, 4) / 10
    left = nn.Parameter(original[:3].clone())
    right = nn.Parameter(original[3:].clone())
    whole = nn.Parameter(
        torch.cat([left.detach()[2:], right.detach(), left.detach()[:2]])
    )
    pieces = (
        JointPiece(0, (slice(2, 3), slice(None))),
        JointPiece(1),
        JointPiece(0, (slice(0, 2), slice(None))),
    )
    joint = optimizer([left, right], pieces=pieces)
    reference = ready(
        Muon([whole], fqns=["whole"], route=False, ortho_dtype=torch.float32)
    )
    left.grad = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 7
    right.grad = torch.ones_like(right)
    whole.grad = torch.cat([left.grad[2:], right.grad, left.grad[:2]])
    joint.step()
    reference.step()
    torch.testing.assert_close(
        torch.cat([left[2:], right, left[:2]]), whole, rtol=0, atol=0
    )


def test_normuon_joint_resume_matches_uninterrupted_updates() -> None:
    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    original = optimizer(params, use_normuon=True, plan_signature="stable")
    for param in params:
        param.grad = torch.ones_like(param)
    original.step()
    restored_params = [nn.Parameter(param.detach().clone()) for param in params]
    restored = optimizer(restored_params, use_normuon=True, plan_signature="stable")
    restored.load_state_dict(copy.deepcopy(original.state_dict()))
    restored.check_resume_compatibility()
    for group in [params, restored_params]:
        for param in group:
            param.grad = torch.full_like(param, 0.3)
    original.step()
    restored.step()
    for actual, expected in zip(restored_params, params):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_partial_joint_gradients_are_rejected() -> None:
    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    opt = optimizer(params)
    params[0].grad = torch.ones_like(params[0])
    with pytest.raises(ValueError, match="missing gradients"):
        opt.step()


@pytest.mark.parametrize(
    "attribute, value",
    [
        ("use_normuon", True),
        ("normuon_row_only", True),
        ("state_dtype", torch.bfloat16),
    ],
)
def test_state_layout_changes_require_rebuilding_optimizer(
    attribute: str, value: object
) -> None:
    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    opt = optimizer(params)
    setattr(opt, attribute, value)
    for param in params:
        param.grad = torch.ones_like(param)
    with pytest.raises(ValueError, match="state layout options changed"):
        opt.step()
    assert not opt.state


@pytest.mark.parametrize(
    "pieces, message",
    [
        ((JointPiece(0), JointPiece(0), JointPiece(1)), "overlap"),
        (
            (JointPiece(0, (slice(0, 2), slice(None))), JointPiece(1)),
            "cover",
        ),
    ],
)
def test_direct_joint_sources_must_partition_parameters(
    pieces: tuple[JointPiece, ...], message: str
) -> None:
    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    with pytest.raises(ValueError, match=message):
        optimizer(params, pieces=pieces)


def test_joint_hyperparameter_mismatch_is_rejected() -> None:
    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    with pytest.raises(ValueError, match="hyperparameters"):
        optimizer(
            [{"params": [params[0]], "lr": 0.01}, {"params": [params[1]], "lr": 0.02}]
        )


def test_plan_change_rejects_resume_without_normuon() -> None:
    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    original = optimizer(params, plan_signature="old")
    for param in params:
        param.grad = torch.ones_like(param)
    original.step()
    changed = optimizer(
        [nn.Parameter(param.detach().clone()) for param in params], plan_signature="new"
    )
    changed.load_state_dict(copy.deepcopy(original.state_dict()))
    with pytest.raises(RuntimeError, match="plan changed|state layout changed"):
        changed.check_resume_compatibility()


def test_singleton_batch_ndim_are_reshaped_and_scattered() -> None:
    left = nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(1, 3, 4) / 10)
    right = nn.Parameter(torch.arange(8, dtype=torch.float32).reshape(1, 2, 4) / 10)
    whole = nn.Parameter(torch.cat([left.detach()[0], right.detach()[0]]))
    joint = optimizer([left, right])
    reference = ready(
        Muon([whole], fqns=["whole"], route=False, ortho_dtype=torch.float32)
    )
    left.grad = torch.ones_like(left)
    right.grad = torch.full_like(right, 0.3)
    whole.grad = torch.cat([left.grad[0], right.grad[0]])
    joint.step()
    reference.step()
    torch.testing.assert_close(torch.cat([left[0], right[0]]), whole, rtol=0, atol=0)


def test_changed_joint_hyperparameters_fail_before_parameter_updates() -> None:
    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    opt = optimizer([{"params": [params[0]]}, {"params": [params[1]]}])
    opt.param_groups[1]["lr"] *= 2
    for param in params:
        param.grad = torch.ones_like(param)
    before = [param.detach().clone() for param in params]
    with pytest.raises(ValueError, match="hyperparameters"):
        opt.step()
    assert not opt.state
    for actual, expected in zip(params, before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_distributed_plan_mismatch_fails_before_state_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.muon import muon as module

    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    opt = optimizer(params, plan_signature="stable")
    monkeypatch.setattr(
        module, "routing_group_of", lambda params: (object(), 2, 0, [0, 1])
    )

    def gather(output: list[Any], value: Any, *, group: object) -> None:
        output[:] = [value, ("different",)]

    _mock_preflight_exchange(monkeypatch, module, opt, gather)
    for param in params:
        param.grad = torch.ones_like(param)
    with pytest.raises(ValueError, match="differ across ranks"):
        opt.step()
    assert not opt.state


def test_distributed_joint_gradient_presence_checked_each_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.muon import muon as module

    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    opt = optimizer(params, plan_signature="stable")
    monkeypatch.setattr(
        module, "routing_group_of", lambda params: (object(), 2, 0, [0, 1])
    )
    mismatch = False
    calls = []

    def gather(output: list[Any], value: Any, *, group: object) -> None:
        calls.append(value)
        output[:] = [
            value,
            ((False, False), value[1], value[2]) if mismatch else value,
        ]

    _mock_preflight_exchange(monkeypatch, module, opt, gather)
    monkeypatch.setattr(module.dist, "all_reduce", lambda counts, *, group: None)
    for param in params:
        param.grad = torch.ones_like(param)
    opt.step()
    assert len(calls) == 2
    before = [param.detach().clone() for param in params]
    mismatch = True
    with pytest.raises(ValueError, match="presence differs across ranks"):
        opt.step()
    assert len(calls) == 3
    for actual, expected in zip(params, before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "changed", [{"normuon_row_only": True}, {"use_normuon": False}]
)
def test_normuon_layout_knob_change_rejects_same_module_plan_resume(
    changed: dict[str, Any],
) -> None:
    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    original = optimizer(params, use_normuon=True, plan_signature="stable")
    for param in params:
        param.grad = torch.ones_like(param)
    original.step()
    options = {"use_normuon": True, **changed}
    resumed = optimizer(
        [nn.Parameter(param.detach().clone()) for param in params],
        plan_signature="stable",
        **options,
    )
    resumed.load_state_dict(copy.deepcopy(original.state_dict()))
    with pytest.raises(RuntimeError, match="plan changed|state layout changed"):
        resumed.check_resume_compatibility()


def test_joint_normuon_dummy_state_materialization_then_load_is_continuous() -> None:
    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    original = optimizer(params, use_normuon=True, plan_signature="stable")
    for param in params:
        param.grad = torch.full_like(param, 0.7)
    original.step()
    saved = copy.deepcopy(original.state_dict())
    restored_params = [nn.Parameter(param.detach().clone()) for param in params]
    restored = optimizer(restored_params, use_normuon=True, plan_signature="stable")
    # DCP materializes optimizer state using a zero-LR, zero-gradient step.
    for group in restored.param_groups:
        group["lr"] = 0.0
    for param in restored_params:
        param.grad = torch.zeros_like(param)
    before = [param.detach().clone() for param in restored_params]
    restored.step()
    for actual, expected in zip(restored_params, before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    restored.load_state_dict(saved)
    for opt, parameters in ((original, params), (restored, restored_params)):
        for param in parameters:
            param.grad = torch.full_like(param, 0.2)
        opt.step()
    for actual, expected in zip(restored_params, params):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_bf16_parameters_keep_fp32_checkpoint_state_and_resume_exactly() -> None:
    torch.manual_seed(42)
    params = [
        nn.Parameter(torch.randn(3, 4, dtype=torch.bfloat16)),
        nn.Parameter(torch.randn(2, 4, dtype=torch.bfloat16)),
    ]
    original = optimizer(params, use_normuon=True, plan_signature="stable")
    for param in params:
        param.grad = torch.randn_like(param)
    original.step()
    restored_params = [nn.Parameter(param.detach().clone()) for param in params]
    restored = optimizer(restored_params, use_normuon=True, plan_signature="stable")
    restored.load_state_dict(copy.deepcopy(original.state_dict()))
    for old_param, new_param in zip(params, restored_params):
        for key, value in original.state[old_param].items():
            if isinstance(value, torch.Tensor):
                assert restored.state[new_param][key].dtype == value.dtype
                torch.testing.assert_close(
                    restored.state[new_param][key], value, rtol=0, atol=0
                )
        gradient = torch.randn_like(old_param)
        old_param.grad = gradient.clone()
        new_param.grad = gradient.clone()
    original.step()
    restored.step()
    for actual, expected in zip(restored_params, params):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_joint_reference_nonfinite_counters_reduce_over_plan_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.muon import muon as module

    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    opt = optimizer(params, plan_signature="stable")
    group = MagicMock(spec=torch.distributed.ProcessGroup)
    opt._plan_group = group
    opt._plan_world = 2
    opt._nonfinite_events = torch.zeros(len(opt._tripwire_fqns), dtype=torch.long)
    called = []

    def reduce(counts: torch.Tensor, *, group: object) -> None:
        called.append(group)
        counts[0] += 1

    monkeypatch.setattr(module.dist, "all_reduce", reduce)
    assert opt._consume_nonfinite()[0] == 1
    assert called == [group]
    assert opt._nonfinite_events.sum() == 0


def test_joint_local_hyperparameter_error_reaches_rank_agreement_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.muon import muon as module

    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    opt = optimizer(
        [{"params": [params[0]]}, {"params": [params[1]]}], plan_signature="stable"
    )
    opt._plan_distributed_checked = True
    opt._plan_group = MagicMock(spec=torch.distributed.ProcessGroup)
    opt._plan_world = 2
    opt.param_groups[1]["lr"] *= 2
    calls = []

    def gather(output: list[Any], value: Any, *, group: object) -> None:
        calls.append(value)
        output[:] = [value, value]

    _mock_preflight_exchange(monkeypatch, module, opt, gather)
    with pytest.raises(ValueError):
        opt.step()
    assert calls, (
        "Rank-local validation must reach coordinated preflight before raising"
    )
    assert not opt.state


@pytest.mark.parametrize("remote_error", [True, False])
def test_remote_joint_hyperparameter_disagreement_fails_valid_local_rank(
    monkeypatch: pytest.MonkeyPatch, remote_error: bool
) -> None:
    from torchtitan.components.muon import muon as module

    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    opt = optimizer(params, plan_signature="stable")
    opt._plan_distributed_checked = True
    opt._plan_group = MagicMock(spec=torch.distributed.ProcessGroup)
    opt._plan_world = 2
    for param in params:
        param.grad = torch.ones_like(param)

    def gather(output: list[Any], value: Any, *, group: object) -> None:
        presence, hypers, error = value
        if remote_error:
            remote = (presence, hypers, ("hyperparameters", "remote groups disagree"))
        else:
            remote = (presence, ("different remote learning rate",), error)
        output[:] = [value, remote]

    _mock_preflight_exchange(monkeypatch, module, opt, gather)
    before = [param.detach().clone() for param in params]
    with pytest.raises(ValueError, match="hyperparameter|groups disagree"):
        opt.step()
    assert not opt.state
    for actual, expected in zip(params, before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_checkpoint_load_hooks_preserve_transformed_payload_and_posthook_edits() -> (
    None
):
    params = [
        nn.Parameter(torch.ones(3, 4, dtype=torch.bfloat16)),
        nn.Parameter(torch.ones(2, 4, dtype=torch.bfloat16)),
    ]
    original = optimizer(params, use_normuon=True)
    for param in params:
        param.grad = torch.ones_like(param)
    original.step()
    saved = copy.deepcopy(original.state_dict())
    restored = optimizer(
        [nn.Parameter(param.detach().clone()) for param in params], use_normuon=True
    )
    seen = []

    def before(opt: torch.optim.Optimizer, payload: dict[str, Any]) -> dict[str, Any]:
        result = copy.deepcopy(payload)
        for state in result["state"].values():
            state["momentum"].fill_(0.125)
        return result

    def after(opt: torch.optim.Optimizer) -> None:
        for state in opt.state.values():
            seen.append(state["momentum"].dtype)
            assert torch.all(state["momentum"] == 0.125)
            state["momentum"].fill_(0.25)

    restored.register_load_state_dict_pre_hook(before)
    restored.register_load_state_dict_post_hook(after)
    counts = (
        len(restored._optimizer_load_state_dict_pre_hooks),
        len(restored._optimizer_load_state_dict_post_hooks),
    )
    restored.load_state_dict(saved)
    assert all(dtype == torch.float32 for dtype in seen)
    assert all(
        torch.all(state["momentum"] == 0.25) for state in restored.state.values()
    )
    assert counts == (
        len(restored._optimizer_load_state_dict_pre_hooks),
        len(restored._optimizer_load_state_dict_post_hooks),
    )
    with pytest.raises(ValueError):
        restored.load_state_dict({"state": {}, "param_groups": []})
    assert counts == (
        len(restored._optimizer_load_state_dict_pre_hooks),
        len(restored._optimizer_load_state_dict_post_hooks),
    )


@pytest.mark.parametrize("kind", ["independent", "adam"])
def test_distributed_nonjoint_missing_gradients_are_coordinated(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    from torchtitan.components.muon import muon as module
    from torchtitan.components.muon.contract import collect_optim_plan
    from torchtitan.protocols.optim import MatrixSplitOptions

    model = nn.Linear(4, 3, bias=False) if kind == "independent" else nn.Embedding(4, 3)
    plan = collect_optim_plan(model, options=MatrixSplitOptions())
    opt = ready(Muon(model.parameters(), fqns=["weight"], selection=plan, route=False))
    opt._plan_distributed_checked = True
    opt._plan_group = MagicMock(spec=torch.distributed.ProcessGroup)
    opt._plan_world = 2
    model.weight.grad = torch.ones_like(model.weight)

    def gather(output: list[Any], value: Any, *, group: object) -> None:
        output[:] = [value, ((False,), value[1], value[2])]

    _mock_preflight_exchange(monkeypatch, module, opt, gather)
    with pytest.raises(ValueError, match="gradient presence differs"):
        opt.step()
    assert not opt.state


@pytest.mark.parametrize(
    "verdict,exception",
    [
        ("schedule", RuntimeError),
        ("binding", ValueError),
        ("hyperparameters", ValueError),
    ],
)
def test_remote_step_validation_verdict_rejects_valid_local_rank(
    monkeypatch: pytest.MonkeyPatch, verdict: str, exception: type[Exception]
) -> None:
    from torchtitan.components.muon import muon as module

    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    opt = optimizer(params, plan_signature="stable")
    opt._plan_distributed_checked = True
    opt._plan_group = MagicMock(spec=torch.distributed.ProcessGroup)
    opt._plan_world = 2
    for param in params:
        param.grad = torch.ones_like(param)

    def gather(output: list[Any], value: Any, *, group: object) -> None:
        output[:] = [
            value,
            (value[0], value[1], (verdict, "remote invalid configuration")),
        ]

    _mock_preflight_exchange(monkeypatch, module, opt, gather)
    with pytest.raises(exception, match="remote invalid"):
        opt.step()
    assert not opt.state


@pytest.mark.parametrize(
    "flag", ["nonfinite_check_every", "diag_log_every", "step_count"]
)
def test_remote_collective_control_divergence_is_rejected(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    from torchtitan.components.muon import muon as module

    params = [nn.Parameter(torch.ones(3, 4)), nn.Parameter(torch.ones(2, 4))]
    opt = optimizer(params, plan_signature="stable")
    opt._plan_distributed_checked = True
    opt._plan_group = MagicMock(spec=torch.distributed.ProcessGroup)
    opt._plan_world = 2

    def gather(output: list[Any], value: Any, *, group: object) -> None:
        group_ends, context, runtime = value[1]
        if flag == "step_count":
            runtime = (runtime[0] + 1, runtime[1])
        else:
            context = [(key, val + 1 if key == flag else val) for key, val in context]
        output[:] = [value, (value[0], (group_ends, context, runtime), value[2])]

    _mock_preflight_exchange(monkeypatch, module, opt, gather)
    with pytest.raises(ValueError, match="hyperparameters differ"):
        opt.step()
    assert not opt.state
