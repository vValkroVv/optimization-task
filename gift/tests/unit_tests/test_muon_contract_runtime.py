# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Declarations preserving legacy layouts preserve optimizer numerics exactly."""

import copy

import pytest
import torch
from torch import nn

from torchtitan.components.muon.contract import OptimPlan, collect_optim_plan
from torchtitan.components.muon.items import HeadSplitSpec, MuonSelection
from torchtitan.components.muon.muon import Muon
from torchtitan.protocols.optim import (
    IOptimSpecProvider,
    MatrixSplitOptions,
    MatrixSplitSpec,
    ModuleOptimSpec,
    OptimParamSpec,
)


class DeclaredModel(nn.Module, IOptimSpecProvider):
    def __init__(self) -> None:
        super().__init__()
        self.wq = nn.Linear(8, 8)
        self.wo = nn.Linear(8, 8, bias=False)
        self.experts = nn.Parameter(torch.randn(3, 12, 8))
        self.norm = nn.LayerNorm(8)
        self.output = nn.Linear(8, 16, bias=False)

    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        return ModuleOptimSpec(
            policies=(
                OptimParamSpec(
                    "wq.weight",
                    "muon",
                    MatrixSplitSpec(
                        num_blocks=4, group_size=options.head_split_group_size
                    ),
                ),
                OptimParamSpec("wq.bias", "adam"),
                OptimParamSpec(
                    "wo.weight",
                    "muon",
                    MatrixSplitSpec(
                        num_blocks=4, dim=1, group_size=options.head_split_group_size
                    ),
                ),
                OptimParamSpec("experts", "muon", MatrixSplitSpec(batch_ndim=1)),
                OptimParamSpec("norm.weight", "adam"),
                OptimParamSpec("norm.bias", "adam"),
                OptimParamSpec("output.weight", "adam"),
            )
        )


def build(
    model: nn.Module, *, declared: bool, use_normuon: bool, dtype: torch.dtype
) -> Muon:
    options = MatrixSplitOptions(
        head_split_grouping="adjacent", head_split_group_size=2
    )
    plan = collect_optim_plan(model, options=options) if declared else None
    selection = plan or MuonSelection(
        head_split_grouping="adjacent",
        head_split_group_size=2,
        head_split_specs={"wq": HeadSplitSpec(4), "wo": HeadSplitSpec(4, dim=1)},
    )
    named = list(model.named_parameters())
    opt = Muon(
        [param for _, param in named],
        fqns=[name for name, _ in named],
        selection=selection,
        plan_signature=plan.signature if plan else None,
        use_normuon=use_normuon,
        ortho_dtype=dtype,
        route=False,
    )
    torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    return opt


@pytest.mark.parametrize("use_normuon", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_module_plan_matches_legacy_multi_step_updates(
    use_normuon: bool, dtype: torch.dtype
) -> None:
    torch.manual_seed(42)
    declared = DeclaredModel()
    legacy = copy.deepcopy(declared)
    new = build(declared, declared=True, use_normuon=use_normuon, dtype=dtype)
    old = build(legacy, declared=False, use_normuon=use_normuon, dtype=dtype)
    assert new._is_muon == old._is_muon
    for _ in range(5):
        for actual, expected in zip(declared.parameters(), legacy.parameters()):
            gradient = torch.randn_like(actual)
            actual.grad = gradient.clone()
            expected.grad = gradient.clone()
        new.step()
        old.step()
        for actual, expected in zip(declared.parameters(), legacy.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for key in ("momentum", "exp_avg", "exp_avg_sq", "normuon_v"):
                if key in new.state[actual]:
                    torch.testing.assert_close(
                        new.state[actual][key], old.state[expected][key], rtol=0, atol=0
                    )


@pytest.mark.parametrize("use_normuon", [False, True])
def test_equivalent_raw_and_declarative_plans_share_checkpoint_semantics(
    use_normuon: bool,
) -> None:
    torch.manual_seed(42)
    model = DeclaredModel()
    old = build(model, declared=False, use_normuon=use_normuon, dtype=torch.float32)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    old.step()
    new = build(
        copy.deepcopy(model),
        declared=True,
        use_normuon=use_normuon,
        dtype=torch.float32,
    )
    new.load_state_dict(copy.deepcopy(old.state_dict()))
    new.check_resume_compatibility()


@pytest.mark.parametrize("use_normuon", [False, True])
def test_deterministic_forward_loss_and_grad_norm_are_identical(
    use_normuon: bool,
) -> None:
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        torch.manual_seed(42)
        declared = DeclaredModel()
        legacy = copy.deepcopy(declared)
        new = build(
            declared, declared=True, use_normuon=use_normuon, dtype=torch.bfloat16
        )
        old = build(
            legacy, declared=False, use_normuon=use_normuon, dtype=torch.bfloat16
        )
        inputs = torch.randn(4, 8)
        targets = torch.randn(4, 16)
        for _ in range(5):
            values = []
            for model, opt in ((declared, new), (legacy, old)):
                opt.zero_grad(set_to_none=True)
                hidden = model.wo(torch.tanh(model.wq(inputs)))
                predictions = model.output(model.norm(hidden))
                expert_predictions = torch.einsum("bi,eoi->beo", inputs, model.experts)
                loss = (
                    predictions - targets
                ).square().mean() + expert_predictions.square().mean()
                loss.backward()
                grad_norm = torch.linalg.vector_norm(
                    torch.stack(
                        [
                            torch.linalg.vector_norm(param.grad)
                            for param in model.parameters()
                        ]
                    )
                )
                values.append((loss.detach(), grad_norm))
                opt.step()
            for actual, expected in zip(values[0], values[1]):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(previous)


@pytest.mark.parametrize("nested", [False, True])
def test_activation_checkpoint_wrapped_plan_accepts_plain_checkpoint(
    nested: bool,
) -> None:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
    )

    torch.manual_seed(42)
    plain = DeclaredModel()
    original = build(plain, declared=True, use_normuon=True, dtype=torch.float32)
    for param in plain.parameters():
        param.grad = torch.ones_like(param)
    original.step()
    wrapped: nn.Module = copy.deepcopy(plain)
    if nested:
        wrapped.register_module("wq", checkpoint_wrapper(wrapped.get_submodule("wq")))
    else:
        wrapped = checkpoint_wrapper(wrapped)
    resumed = build(wrapped, declared=True, use_normuon=True, dtype=torch.float32)
    resumed.load_state_dict(copy.deepcopy(original.state_dict()))
    resumed.check_resume_compatibility()
    for model, opt in ((plain, original), (wrapped, resumed)):
        for param in model.parameters():
            param.grad = torch.full_like(param, 0.3)
        opt.step()
    for actual, expected in zip(wrapped.parameters(), plain.parameters()):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_container_unknown_fallback_runs_actual_adamw_update() -> None:
    from torchtitan.components.muon.container import MuonOptimizersContainer

    class Unknown(nn.Linear):
        pass

    model = Unknown(4, 3)
    reference = copy.deepcopy(model)
    with pytest.raises(ValueError):
        MuonOptimizersContainer(MuonOptimizersContainer.Config(), model_parts=[model])
    config = MuonOptimizersContainer.Config(
        unsupported_module_policy="adam", lr=0.01, weight_decay=0.0
    )
    with pytest.warns(UserWarning):
        container = MuonOptimizersContainer(config, model_parts=[model])
    opt = container.optimizers[0]
    torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    adam = torch.optim.AdamW(
        reference.parameters(),
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
        weight_decay=0.0,
    )
    assert not any(opt._is_muon)
    for actual, expected in zip(model.parameters(), reference.parameters()):
        actual.grad = torch.ones_like(actual)
        expected.grad = torch.ones_like(expected)
    opt.step()
    adam.step()
    for actual, expected in zip(model.parameters(), reference.parameters()):
        # Muon's AdamW path applies bias correction in a different operation order.
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("case", ["missing", "wrong_joint_shape", "duplicate_alias"])
def test_runtime_constructor_validates_joint_plan_binding(case: str) -> None:
    from torchtitan.protocols.optim import MatrixPieceSpec, MatrixSpec

    class JointModule(nn.Module, IOptimSpecProvider):
        def __init__(self) -> None:
            super().__init__()
            self.left = nn.Parameter(torch.ones(3, 4))
            self.right = nn.Parameter(torch.ones(2, 4))
            self.alias = self.left

        def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
            return ModuleOptimSpec(
                policies=(
                    OptimParamSpec("left", "muon"),
                    OptimParamSpec("right", "muon"),
                ),
                matrices=(
                    MatrixSpec(
                        "joint", (MatrixPieceSpec("left"), MatrixPieceSpec("right"))
                    ),
                ),
            )

    model = JointModule()
    plan = collect_optim_plan(model, options=MatrixSplitOptions())
    names = list(plan.policies)
    params = [model.get_parameter(name) for name in names]
    if case == "missing":
        names, params = names[:-1], params[:-1]
    elif case == "wrong_joint_shape":
        params[0] = nn.Parameter(torch.ones(6, 4))
    else:
        names += ["alias"]
        params += [model.alias]
    with pytest.raises(ValueError):
        Muon(
            params,
            fqns=names,
            selection=plan,
            plan_signature=plan.signature,
            route=False,
        )


class RuntimeJointModule(nn.Module, IOptimSpecProvider):
    def __init__(self) -> None:
        super().__init__()
        self.left = nn.Parameter(torch.randn(3, 4))
        self.right = nn.Parameter(torch.randn(2, 4))

    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        from torchtitan.protocols.optim import MatrixPieceSpec, MatrixSpec

        return ModuleOptimSpec(
            policies=(OptimParamSpec("left", "muon"), OptimParamSpec("right", "muon")),
            matrices=(
                MatrixSpec(
                    "joint", (MatrixPieceSpec("left"), MatrixPieceSpec("right"))
                ),
            ),
        )


def test_direct_plan_resolves_joint_execution_without_manual_extras() -> None:
    torch.manual_seed(42)
    model = RuntimeJointModule()
    whole = nn.Parameter(torch.cat([model.left.detach(), model.right.detach()]))
    plan = collect_optim_plan(model, options=MatrixSplitOptions())
    opt = Muon(
        model.parameters(),
        fqns=["left", "right"],
        selection=plan,
        route=False,
        ortho_dtype=torch.float32,
    )
    reference = Muon([whole], fqns=["whole"], route=False, ortho_dtype=torch.float32)
    for optimizer in (opt, reference):
        torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    assert all(opt._is_muon)
    model.left.grad = torch.randn_like(model.left)
    model.right.grad = torch.randn_like(model.right)
    whole.grad = torch.cat([model.left.grad, model.right.grad])
    opt.step()
    reference.step()
    torch.testing.assert_close(
        torch.cat([model.left, model.right]), whole, rtol=0, atol=0
    )


def test_direct_plan_rejects_inconsistent_explicit_joint_mapping() -> None:
    from torchtitan.components.muon.joint import JointMatrix, JointPiece

    model = RuntimeJointModule()
    plan = collect_optim_plan(model, options=MatrixSplitOptions())
    with pytest.raises(ValueError):
        Muon(
            model.parameters(),
            fqns=["left", "right"],
            selection=plan,
            joint_specs=(JointMatrix("different", (JointPiece(0), JointPiece(1))),),
            route=False,
        )


@pytest.mark.parametrize("joint", [False, True])
def test_live_shape_mutation_rejects_step_before_state_updates(joint: bool) -> None:
    model = RuntimeJointModule() if joint else nn.Linear(4, 3)
    plan = collect_optim_plan(model, options=MatrixSplitOptions())
    named = list(model.named_parameters())
    opt = Muon(
        [param for _, param in named],
        fqns=[name for name, _ in named],
        selection=plan,
        route=False,
    )
    torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    named[0][1].data = torch.ones(6, 4)
    for _, param in named:
        param.grad = torch.ones_like(param)
    before = [param.detach().clone() for _, param in named]
    with pytest.raises(ValueError, match="shape changed"):
        opt.step()
    assert not opt.state
    for (_, actual), expected in zip(named, before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_reordered_same_shape_parameters_reject_positional_checkpoint() -> None:
    torch.manual_seed(42)
    first = nn.ModuleDict(
        {"a": nn.Linear(4, 3, bias=False), "b": nn.Linear(4, 3, bias=False)}
    )
    reordered = nn.ModuleDict(
        {"b": copy.deepcopy(first["b"]), "a": copy.deepcopy(first["a"])}
    )
    options = MatrixSplitOptions()
    plan = collect_optim_plan(first, options=options)
    second_plan = collect_optim_plan(reordered, options=options)
    assert plan.signature == second_plan.signature

    def make(model: nn.Module, selection: OptimPlan) -> Muon:
        named = list(model.named_parameters())
        opt = Muon(
            [param for _, param in named],
            fqns=[name for name, _ in named],
            selection=selection,
            route=False,
        )
        torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
        return opt

    old = make(first, plan)
    a = first.get_parameter("a.weight")
    b = first.get_parameter("b.weight")
    a.grad = torch.ones_like(a)
    b.grad = torch.full_like(b, 0.3)
    old.step()
    new = make(reordered, second_plan)
    new.load_state_dict(copy.deepcopy(old.state_dict()))
    with pytest.raises(RuntimeError, match="plan changed"):
        new.check_resume_compatibility()


def test_reordered_tied_aliases_preserve_single_parameter_resume() -> None:
    child = nn.Linear(4, 3, bias=False)
    first = nn.ModuleDict({"a": child, "b": child})
    second = nn.ModuleDict({"b": copy.deepcopy(child)})
    second["a"] = second["b"]
    options = MatrixSplitOptions()
    plan = collect_optim_plan(first, options=options)
    second_plan = collect_optim_plan(second, options=options)
    assert plan.signature == second_plan.signature
    old = Muon(first.parameters(), fqns=["a.weight"], selection=plan, route=False)
    new = Muon(
        second.parameters(), fqns=["b.weight"], selection=second_plan, route=False
    )
    torch.optim.lr_scheduler.LambdaLR(old, lambda step: 1.0)
    child.weight.grad = torch.ones_like(child.weight)
    old.step()
    new.load_state_dict(copy.deepcopy(old.state_dict()))
    new.check_resume_compatibility()
