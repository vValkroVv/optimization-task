"""Declarative policies share the normal Muon contract and runtime."""

from typing import Any, cast

import pytest
import torch
from torch import nn

from torchtitan.components.muon import Muon
from torchtitan.components.muon.contract import OptimPlan, collect_optim_plan
from torchtitan.protocols.optim import (
    DeclarativeOptimSpec,
    IOptimSpecProvider,
    MatrixPieceSpec,
    MatrixSpec,
    MatrixSplitOptions,
    MatrixSplitSpec,
    ModuleOptimSpec,
    OptimParamSpec,
)


class GatedProjection(nn.Module, DeclarativeOptimSpec):
    optim_policies = (
        OptimParamSpec("projection.weight", "muon"),
        OptimParamSpec("gate", "adam"),
    )

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(4, 8, bias=False)
        self.gate = nn.Linear(4, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x) * torch.sigmoid(self.gate(x))


def collect(module: torch.nn.Module) -> OptimPlan:
    return collect_optim_plan(module, options=MatrixSplitOptions())


def test_extend_preserves_parent_matrices_and_precedence() -> None:
    matrix = MatrixSpec("projection", (MatrixPieceSpec("weight"),))
    parent = ModuleOptimSpec(
        policies=(OptimParamSpec("weight", "muon"),),
        matrices=(matrix,),
        generic=True,
    )
    addition = OptimParamSpec("bias", "adam")
    child = parent.extend(addition)
    assert child.policies == parent.policies + (addition,)
    assert child.matrices == parent.matrices
    assert child.generic is True
    assert len(parent.policies) == 1


def test_extend_appends_matrices_without_mutating_parent() -> None:
    parent = ModuleOptimSpec()
    matrix = MatrixSpec("projection", (MatrixPieceSpec("weight"),))
    child = parent.extend(OptimParamSpec("weight", "muon"), matrices=(matrix,))
    assert child.matrices == (matrix,)
    assert not parent.matrices


def test_extended_conflicts_remain_validation_errors() -> None:
    class ConflictingProjection(GatedProjection):
        def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
            return (
                super()
                .optim_spec(options=options)
                .extend(OptimParamSpec("projection.weight", "adam"))
            )

    with pytest.raises(ValueError, match="duplicate custom ownership claims"):
        collect(ConflictingProjection())


def test_declarative_generic_preserves_semantic_parent_precedence() -> None:
    class Projection(nn.Module, DeclarativeOptimSpec):
        optim_policies = (OptimParamSpec("weight", "muon"),)
        optim_generic = True

        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4, 4))

    class Parent(nn.Module, DeclarativeOptimSpec):
        optim_policies = (OptimParamSpec("projection", "adam"),)

        def __init__(self) -> None:
            super().__init__()
            self.projection = Projection()

    assert collect(Parent()).policies["projection.weight"].kind == "adam"


def test_declarative_output_gate_overrides_builtin_linear_policy() -> None:
    model = GatedProjection()
    assert isinstance(model, IOptimSpecProvider)
    plan = collect(model)
    assert plan.policies["projection.weight"].kind == "muon"
    assert plan.policies["gate.weight"].kind == "adam"
    assert plan.policies["gate.bias"].kind == "adam"
    assert not model.optim_spec(options=MatrixSplitOptions()).generic


def test_added_raw_parameter_remains_uncovered() -> None:
    model = GatedProjection()
    model.temperature = nn.Parameter(torch.ones(()))
    with pytest.raises(ValueError, match="temperature"):
        collect(model)


def test_frozen_added_parameter_requires_no_policy() -> None:
    model = GatedProjection()
    model.temperature = nn.Parameter(torch.ones(()), requires_grad=False)
    collect(model)


def test_inherited_tables_do_not_hide_subclass_parameters() -> None:
    class ExtendedProjection(GatedProjection):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.ones(8))

    with pytest.raises(ValueError, match="scale"):
        collect(ExtendedProjection())


def test_dynamic_override_receives_split_options() -> None:
    class HeadProjection(GatedProjection):
        def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
            return ModuleOptimSpec(
                policies=(
                    OptimParamSpec(
                        "projection.weight",
                        "muon",
                        MatrixSplitSpec(
                            num_blocks=2 if options.head_split_grouping else 1
                        ),
                    ),
                    *self.optim_policies[1:],
                )
            )

    spec = HeadProjection().optim_spec(
        options=MatrixSplitOptions(head_split_grouping="adjacent")
    )
    assert spec.policies[0].split is not None
    assert spec.policies[0].split.num_blocks == 2


def test_joint_tables_have_identical_plan_to_explicit_method() -> None:
    class Joined(nn.Module, DeclarativeOptimSpec):
        optim_policies = (
            OptimParamSpec("left", "muon"),
            OptimParamSpec("right", "muon"),
        )
        optim_matrices = (
            MatrixSpec("joined", (MatrixPieceSpec("left"), MatrixPieceSpec("right"))),
        )

        def __init__(self) -> None:
            super().__init__()
            self.left = nn.Parameter(torch.randn(2, 4))
            self.right = nn.Parameter(torch.randn(3, 4))

    class Explicit(Joined):
        def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
            return ModuleOptimSpec(
                policies=self.optim_policies, matrices=self.optim_matrices
            )

    assert collect(Joined()).signature == collect(Explicit()).signature
    plan = collect(Joined())
    assert len(plan.resolve_joints(tuple(plan.policies))) == 1
    assert plan.joint_paths == frozenset(("left", "right"))


@pytest.mark.parametrize(
    "field,value",
    [
        ("optim_policies", [OptimParamSpec("weight", "muon")]),
        ("optim_policies", ("weight",)),
        ("optim_matrices", [MatrixSpec("x", (MatrixPieceSpec("weight"),))]),
    ],
)
def test_invalid_tables_are_rejected(field: str, value: object) -> None:
    model = GatedProjection()
    setattr(model, field, value)
    with pytest.raises(ValueError):
        collect(model)


def test_public_export_is_the_same_class() -> None:
    from torchtitan.protocols import DeclarativeOptimSpec as ExportedMixin

    assert ExportedMixin is DeclarativeOptimSpec


def test_runtime_uses_declared_roles() -> None:
    model = GatedProjection()
    plan = collect(model)
    parameters = dict(model.named_parameters())
    optimizer = Muon(
        parameters.values(),
        fqns=tuple(parameters),
        selection=plan,
        route=False,
        weight_decay=0,
    )
    model(torch.randn(2, 4)).square().sum().backward()
    optimizer.step()
    assert "momentum" in optimizer.state[model.projection.weight]
    assert "exp_avg" in optimizer.state[model.gate.weight]
    assert "exp_avg_sq" in optimizer.state[model.gate.bias]


@pytest.mark.parametrize("value", [None, 0, 1, "false"])
@pytest.mark.parametrize(
    "field",
    ["generic", "router", "head_split_output_projection", "split_kv_up_projection"],
)
def test_flags_require_actual_booleans(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match="boolean"):
        if field == "generic":
            ModuleOptimSpec(generic=value)
        elif field == "router":
            OptimParamSpec("weight", "adam", router=value)
        else:
            MatrixSplitOptions(**{field: value})


@pytest.mark.parametrize("path", [None, 1, "", ".weight", "weight.", "foo..weight"])
@pytest.mark.parametrize("declaration", ["parameter", "piece", "matrix"])
def test_declaration_paths_are_validated_at_construction(
    path: str | int | None, declaration: str
) -> None:
    path = cast(str, path)
    with pytest.raises(ValueError, match="Invalid optimizer specification"):
        if declaration == "parameter":
            OptimParamSpec(path, "muon")
        elif declaration == "piece":
            MatrixPieceSpec(path)
        else:
            MatrixSpec(path, (MatrixPieceSpec("weight"),))


def test_lazy_public_exports_are_discoverable(monkeypatch: pytest.MonkeyPatch) -> None:
    import torchtitan.protocols as protocols

    monkeypatch.delattr(protocols, "DeclarativeOptimSpec", raising=False)
    assert "DeclarativeOptimSpec" not in vars(protocols)
    assert set(protocols.__all__) <= set(dir(protocols))
    assert protocols.DeclarativeOptimSpec is DeclarativeOptimSpec
    with pytest.raises(AttributeError):
        protocols.__getattr__("unknown_protocol")


def test_lazy_runtime_exports_are_discoverable(monkeypatch: pytest.MonkeyPatch) -> None:
    import torchtitan.components.muon as muon

    monkeypatch.delattr(muon, "orthogonalize", raising=False)
    assert set(muon.__all__) <= set(dir(muon))
    from torchtitan.components.muon.ortho import orthogonalize

    assert muon.orthogonalize is orthogonalize
