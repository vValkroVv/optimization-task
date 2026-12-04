# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Coverage and ownership checks for module-owned Muon declarations."""

from typing import cast

import pytest
import torch
from torch import nn

from torchtitan.components.muon.contract import OptimPlan, collect_optim_plan
from torchtitan.protocols.optim import (
    IOptimSpecProvider,
    MatrixSplitOptions,
    MatrixSplitSpec,
    ModuleOptimSpec,
    OptimParamSpec,
)


class UnknownLinear(nn.Linear):
    pass


class DeclaredProjection(nn.Module, IOptimSpecProvider):
    def __init__(self, *, num_heads: int = 2) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.projection = UnknownLinear(4, 8)

    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        return ModuleOptimSpec(
            policies=(
                OptimParamSpec(
                    "projection.weight",
                    "muon",
                    split=MatrixSplitSpec(num_blocks=self.num_heads, dim=0),
                ),
                OptimParamSpec("projection.bias", "adam"),
            )
        )


def collect(model: nn.Module, *, unsupported_module_policy: str = "error") -> OptimPlan:
    return collect_optim_plan(
        model,
        options=MatrixSplitOptions(),
        unsupported_module_policy=unsupported_module_policy,
    )


def test_builtin_linear_and_embedding_have_explicit_policies() -> None:
    plan = collect(
        nn.ModuleDict({"projection": nn.Linear(4, 8), "tokens": nn.Embedding(16, 4)})
    )
    assert plan.policies["projection.weight"].kind == "muon"
    assert plan.policies["projection.bias"].kind == "adam"
    assert plan.policies["tokens.weight"].kind == "adam"


def test_custom_subclass_does_not_inherit_builtin_adapter() -> None:
    with pytest.raises(ValueError, match="weight|UnknownLinear"):
        collect(UnknownLinear(4, 8))


def test_parent_can_explicitly_cover_unknown_child() -> None:
    plan = collect(DeclaredProjection())
    assert plan.policies["projection.weight"].split is not None
    assert plan.policies["projection.weight"].split.num_blocks == 2
    assert plan.policies["projection.bias"].kind == "adam"


def test_parameterless_custom_container_inherits_child_coverage() -> None:
    class Container(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.child = DeclaredProjection()

    assert len(collect(Container()).policies) == 2


def test_frozen_unknown_parameters_need_no_policy() -> None:
    model = UnknownLinear(4, 8)
    model.requires_grad_(False)
    assert not collect(model).policies


def test_uncovered_fallback_is_adam_and_warns() -> None:
    with pytest.warns(UserWarning, match="weight|UnknownLinear"):
        plan = collect(UnknownLinear(4, 8), unsupported_module_policy="adam")
    assert all(policy.kind == "adam" for policy in plan.policies.values())


def test_invalid_fallback_policy_is_rejected() -> None:
    with pytest.raises(ValueError):
        collect(nn.Linear(4, 8), unsupported_module_policy="ignore")


def test_heterogeneous_modules_keep_their_own_splits() -> None:
    model = nn.ModuleDict(
        {
            "first": DeclaredProjection(num_heads=2),
            "second": DeclaredProjection(num_heads=4),
        }
    )
    plan = collect(model)
    assert plan.policies["first.projection.weight"].split is not None
    assert plan.policies["first.projection.weight"].split.num_blocks == 2
    assert plan.policies["second.projection.weight"].split is not None
    assert plan.policies["second.projection.weight"].split.num_blocks == 4


def test_layout_changes_signature_and_repeated_collection_is_stable() -> None:
    model = DeclaredProjection(num_heads=2)
    first = collect(model).signature
    assert collect(model).signature == first
    model.num_heads = 4
    assert collect(model).signature != first


def test_invalid_split_is_not_accepted_by_fallback() -> None:
    with pytest.raises(ValueError):
        collect(DeclaredProjection(num_heads=3), unsupported_module_policy="adam")


def test_two_custom_declarations_cannot_claim_same_parameter() -> None:
    class Parent(nn.Module, IOptimSpecProvider):
        def __init__(self) -> None:
            super().__init__()
            self.child = DeclaredProjection()

        def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
            return ModuleOptimSpec(
                policies=(OptimParamSpec("child.projection.weight", "muon"),)
            )

    with pytest.raises(ValueError, match="claim|owner|duplicate|conflict"):
        collect(Parent())


def test_tied_builtin_aliases_have_one_policy() -> None:
    model = nn.ModuleDict({"first": nn.Embedding(16, 4), "second": nn.Embedding(16, 4)})
    model["second"].weight = model["first"].weight
    assert len(collect(model).policies) == 1


def test_conflicting_tied_builtin_classification_is_rejected() -> None:
    model = nn.ModuleDict(
        {"tokens": nn.Embedding(16, 4), "projection": nn.Linear(4, 16, bias=False)}
    )
    model["projection"].weight = model["tokens"].weight
    with pytest.raises(ValueError, match="tied|alias|conflict"):
        collect(model)


class JointProjection(nn.Module, IOptimSpecProvider):
    def __init__(self, *, overlapping: bool = False, incomplete: bool = False) -> None:
        super().__init__()
        self.left = nn.Parameter(torch.empty(4, 3))
        self.right = nn.Parameter(torch.empty(2, 3))
        self.overlapping = overlapping
        self.incomplete = incomplete

    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        from torchtitan.protocols.optim import MatrixPieceSpec, MatrixSpec

        left = (
            MatrixPieceSpec("left", (slice(0, 2), slice(None)))
            if self.incomplete
            else MatrixPieceSpec("left")
        )
        pieces: tuple[MatrixPieceSpec, ...] = (left, MatrixPieceSpec("right"))
        if self.overlapping:
            pieces += (MatrixPieceSpec("left"),)
        return ModuleOptimSpec(
            policies=(OptimParamSpec("left", "muon"), OptimParamSpec("right", "muon")),
            matrices=(MatrixSpec("joint", pieces, dim=0),),
        )


def test_joint_matrix_keeps_explicit_piece_order() -> None:
    plan = collect(JointProjection())
    assert len(plan.matrices) == 1
    assert [piece.path for piece in plan.matrices[0].pieces] == ["left", "right"]


@pytest.mark.parametrize("kwargs", [{"overlapping": True}, {"incomplete": True}])
def test_joint_sources_require_exact_coverage(kwargs: dict[str, bool]) -> None:
    with pytest.raises(ValueError):
        collect(JointProjection(**kwargs))


def test_joint_dimension_mismatch_is_rejected() -> None:
    model = JointProjection()
    model.right = nn.Parameter(torch.empty(2, 5))
    with pytest.raises(ValueError):
        collect(model)


def test_split_options_validate_grouping() -> None:
    with pytest.raises(ValueError):
        MatrixSplitOptions(head_split_group_size=0)
    with pytest.raises(ValueError):
        MatrixSplitOptions(head_split_grouping="unsupported")


def test_shared_custom_module_has_one_canonical_owner() -> None:
    child = DeclaredProjection()
    model = nn.ModuleDict({"first": child, "second": child})
    plan = collect(model)
    assert len(plan.policies) == 2
    assert (
        plan.aliases["first.projection.weight"]
        == plan.aliases["second.projection.weight"]
    )


def test_fully_frozen_joint_declaration_is_ignored() -> None:
    model = JointProjection()
    model.requires_grad_(False)
    plan = collect(model)
    assert not plan.policies
    assert not plan.matrices


def test_partially_frozen_joint_declaration_is_rejected() -> None:
    model = JointProjection()
    model.left.requires_grad_(False)
    with pytest.raises(ValueError, match="frozen|trainable"):
        collect(model)


@pytest.mark.parametrize("nested", [False, True])
def test_activation_checkpoint_wrapper_preserves_declarations_and_signature(
    nested: bool,
) -> None:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
    )

    model = DeclaredProjection()
    plain = collect(model)
    if nested:
        model.register_module("projection", checkpoint_wrapper(model.projection))
        wrapped: nn.Module = model
    else:
        wrapped = checkpoint_wrapper(model)
    planned = collect(wrapped)
    assert planned.signature == plain.signature
    assert len(planned.policies) == len(plain.policies)


def test_activation_checkpoint_wrapper_resolves_joint_sources() -> None:
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
    )

    model = JointProjection()
    plain = collect(model)
    wrapped = collect(checkpoint_wrapper(model))
    assert wrapped.signature == plain.signature
    resolved = wrapped.resolve_joints(list(wrapped.policies))
    assert len(resolved) == 1
    assert len(resolved[0].pieces) == 2


def test_tied_alias_signature_does_not_depend_on_registration_order() -> None:
    tokens = nn.Embedding(16, 4)
    first = nn.ModuleDict({"a": tokens, "b": tokens})
    second = nn.ModuleDict({"b": tokens, "a": tokens})
    assert collect(first).signature == collect(second).signature


def test_malformed_interface_result_is_rejected_even_with_fallback() -> None:
    class InvalidDeclaration(nn.Module, IOptimSpecProvider):
        def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
            return cast(ModuleOptimSpec, {})

    with pytest.raises(ValueError, match="ModuleOptimSpec"):
        collect(InvalidDeclaration(), unsupported_module_policy="adam")


def test_plan_rejects_parameter_shape_change_after_collection() -> None:
    model = DeclaredProjection()
    plan = collect(model)
    model.projection.weight = nn.Parameter(torch.empty(12, 4))
    with pytest.raises(ValueError, match="shape changed"):
        plan.lower_param("projection.weight", model.projection.weight.shape, 0)


def test_parameter_replacement_preserves_semantic_plan_when_shape_is_same() -> None:
    model = DeclaredProjection()
    early = collect(model)
    model.projection.weight = nn.Parameter(torch.empty_like(model.projection.weight))
    final = collect(model)
    assert final.signature == early.signature
    assert final.lower_param("projection.weight", model.projection.weight.shape, 0)


@pytest.mark.parametrize(
    "slices", [(slice(0, 6), slice(None)), (slice(None, None, 2), slice(None))]
)
def test_invalid_joint_slices_are_rejected(slices: tuple[slice, ...]) -> None:
    from torchtitan.protocols.optim import MatrixPieceSpec, MatrixSpec

    class InvalidPieces(JointProjection):
        def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
            spec = super().optim_spec(options=options)
            return ModuleOptimSpec(
                policies=spec.policies,
                matrices=(
                    MatrixSpec(
                        "joint",
                        (MatrixPieceSpec("left", slices), MatrixPieceSpec("right")),
                    ),
                ),
            )

    with pytest.raises(ValueError):
        collect(InvalidPieces())


def test_joint_cannot_assemble_adamw_parameter() -> None:
    from torchtitan.protocols.optim import MatrixPieceSpec, MatrixSpec

    class InvalidClassification(JointProjection):
        def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
            return ModuleOptimSpec(
                policies=(
                    OptimParamSpec("left", "adam"),
                    OptimParamSpec("right", "muon"),
                ),
                matrices=(
                    MatrixSpec(
                        "joint", (MatrixPieceSpec("left"), MatrixPieceSpec("right"))
                    ),
                ),
            )

    with pytest.raises(ValueError, match="Muon"):
        collect(InvalidClassification())


def test_shared_joint_module_has_one_canonical_matrix() -> None:
    child = JointProjection()
    model = nn.ModuleDict({"first": child, "second": child})
    plan = collect(model)
    assert len(plan.policies) == 2
    assert len(plan.matrices) == 1


def test_shared_joint_alias_registration_order_does_not_change_signature() -> None:
    child = JointProjection()
    first = collect(nn.ModuleDict({"first": child, "second": child}))
    second = collect(nn.ModuleDict({"second": child, "first": child}))
    assert first.signature == second.signature


def test_router_annotation_requires_matrix_even_with_fallback() -> None:
    class ScalarRouter(nn.Module, IOptimSpecProvider):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))

        def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
            return ModuleOptimSpec(
                policies=(OptimParamSpec("weight", "adam", router=True),)
            )

    with pytest.raises(ValueError, match="router|Router"):
        collect(ScalarRouter(), unsupported_module_policy="adam")


@pytest.mark.parametrize("case", ["missing", "alias_duplicate", "wrong_shape"])
def test_plan_binding_rejects_incomplete_duplicate_or_changed_sources(
    case: str,
) -> None:
    model = nn.ModuleDict({"first": JointProjection()})
    model["second"] = model["first"]
    plan = collect(model)
    names = list(plan.policies)
    shapes = [plan.shapes[name] for name in names]
    if case == "missing":
        names, shapes = names[:-1], shapes[:-1]
    elif case == "alias_duplicate":
        names += ["second.left"]
        shapes += [model.get_parameter("second.left").shape]
    else:
        shapes[0] = (6, 3)
    with pytest.raises(ValueError):
        plan.validate_binding(names, shapes)


def test_semantic_signature_ignores_unused_options_and_adam_splits() -> None:
    from torchtitan.components.muon.contract import prepare_optim_plan

    model = nn.Sequential(nn.Linear(4, 8))
    first = collect_optim_plan(model, options=MatrixSplitOptions())
    second = collect_optim_plan(
        model,
        options=MatrixSplitOptions(
            head_split_grouping="adjacent",
            head_split_group_size=4,
            head_split_output_projection=False,
            split_kv_up_projection=False,
        ),
    )
    assert first.signature == second.signature
    assert first.legacy_signature != second.legacy_signature
    bound = prepare_optim_plan(
        first, tuple(first.policies), tuple(first.shapes.values())
    )
    assert bound.signature == first.signature


def test_legacy_and_declared_selection_resolve_same_matrix_semantics() -> None:
    from torchtitan.components.muon.contract import prepare_optim_plan
    from torchtitan.components.muon.items import MuonSelection

    model = nn.Linear(4, 8)
    plan = collect_optim_plan(model, options=MatrixSplitOptions())
    names = tuple(plan.policies)
    shapes = tuple(plan.shapes.values())
    declared = prepare_optim_plan(plan, names, shapes)
    legacy = prepare_optim_plan(MuonSelection(), names, shapes)
    assert declared.signature == legacy.signature
    assert declared.items_by_param == legacy.items_by_param
    assert declared.adam == legacy.adam


def test_legacy_signature_retains_original_dataclass_representation() -> None:
    # Frozen from the original Muon declaration types before the API rename.
    plan = collect(DeclaredProjection())
    assert plan.legacy_signature == (
        "module-plan-v1:"
        "e25cbadf4fab486e35ba7b46a7ebcd8131c52f74bd51d99ed4e0ff4eab04caa0"
    )


def test_joint_signature_preserves_global_variance_slot_indices() -> None:
    from torchtitan.components.muon.contract import prepare_optim_plan
    from torchtitan.components.muon.items import MuonSelection
    from torchtitan.components.muon.joint import JointMatrix, JointPiece

    names = ("a", "b", "c", "d")
    shapes = ((2, 3),) * 4
    joints = (
        JointMatrix("ab", (JointPiece(0), JointPiece(1))),
        JointMatrix("cd", (JointPiece(2), JointPiece(3))),
    )
    first = prepare_optim_plan(MuonSelection(), names, shapes, joint_specs=joints)
    second = prepare_optim_plan(
        MuonSelection(), names, shapes, joint_specs=joints[::-1]
    )
    assert first.signature != second.signature


def test_legacy_joint_signature_retains_original_names() -> None:
    from torchtitan.components.muon.contract import OptimPlan
    from torchtitan.protocols.optim import MatrixPieceSpec, MatrixSpec

    # The frozen hash covers the original matrix and piece dataclass names too.
    plan = OptimPlan(
        {"a": OptimParamSpec("a", "muon"), "b": OptimParamSpec("b", "muon")},
        MatrixSplitOptions(),
        (MatrixSpec("joint", (MatrixPieceSpec("a"), MatrixPieceSpec("b"))),),
        {"a": "a", "b": "b"},
        {"a": (2, 3), "b": (2, 3)},
    )
    assert plan.legacy_signature == (
        "module-plan-v1:"
        "ec01c6aff5f81048ecd89aff3268fe4feee00c35e328a1f7cbc1ca892e90e004"
    )
