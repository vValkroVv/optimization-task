"""Whole-module AdamW policies and generic matrix-batch dimensions."""

from __future__ import annotations

from typing import cast

import pytest
import torch
from torch import nn

from torchtitan.components.muon.contract import OptimPlan, collect_optim_plan
from torchtitan.components.muon.items import lower_declared_param
from torchtitan.protocols.optim import (
    DeclarativeOptimSpec,
    MatrixSplitOptions,
    MatrixSplitSpec,
    OptimParamSpec,
)


def collect(model: torch.nn.Module) -> OptimPlan:
    return collect_optim_plan(model, options=MatrixSplitOptions())


class OutputGate(nn.Module, DeclarativeOptimSpec):
    def __init__(self, *, bias: bool = True) -> None:
        super().__init__()
        self.set_policies((OptimParamSpec("gate", "adam"),))
        self.gate: nn.Module = nn.Linear(4, 8, bias=bias)

    def set_policies(self, policies: tuple[OptimParamSpec, ...]) -> None:
        vars(self)["optim_policies"] = policies


@pytest.mark.parametrize("bias", [True, False])
def test_whole_gate_matches_individual_policies(bias: bool) -> None:
    model = OutputGate(bias=bias)
    shorthand = collect(model)
    model.set_policies(
        tuple(
            OptimParamSpec("gate." + name, "adam")
            for name, _ in model.gate.named_parameters()
        )
    )
    explicit = collect(model)
    assert shorthand.signature == explicit.signature
    assert dict(shorthand.policies) == dict(explicit.policies)


@pytest.mark.parametrize("path", ["gate", "gate.weight"])
def test_adamw_alias_normalizes_to_default_adam_category(path: str) -> None:
    model = OutputGate(bias=False)
    model.set_policies((OptimParamSpec(path, "adamw"),))
    aliased = collect(model)
    model.set_policies((OptimParamSpec(path, "adam"),))
    canonical = collect(model)
    assert aliased.signature == canonical.signature
    assert dict(aliased.policies) == dict(canonical.policies)
    assert canonical.policies["gate.weight"].kind == "adam"


def test_adamw_alias_rejects_splits_and_preserves_router_semantics() -> None:
    with pytest.raises(ValueError, match="AdamW.*splits"):
        OptimParamSpec("weight", "adamw", MatrixSplitSpec(num_blocks=2))
    assert OptimParamSpec("weight", "adamw", router=True) == OptimParamSpec(
        "weight", "adam", router=True
    )


def test_module_policy_includes_nested_and_new_child_parameters() -> None:
    model = OutputGate()
    model.gate = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8))
    model.gate.extra = nn.Parameter(torch.ones(()))
    assert len(collect(model).policies) == 5
    assert all(policy.kind == "adam" for policy in collect(model).policies.values())


def test_module_policy_excludes_frozen_parameters_and_accepts_empty_children() -> None:
    model = OutputGate()
    model.gate.bias.requires_grad_(False)
    assert tuple(collect(model).policies) == ("gate.weight",)
    model.gate = nn.Identity()
    assert not collect(model).policies


def test_module_aliases_share_one_policy() -> None:
    model = OutputGate()
    model.gate.alias = model.gate.weight
    plan = collect(model)
    assert len(plan.policies) == 2
    assert plan.aliases["gate.alias"] == plan.aliases["gate.weight"]


@pytest.mark.parametrize(
    "policy",
    [
        OptimParamSpec("gate", "muon", MatrixSplitSpec(num_blocks=2)),
        OptimParamSpec("gate", "adam", router=True),
    ],
)
def test_module_path_rejects_matrix_or_router_semantics(policy: OptimParamSpec) -> None:
    model = OutputGate()
    model.set_policies((policy,))
    with pytest.raises(ValueError, match="individual parameter"):
        collect(model)


def test_module_muon_matches_explicit_matrix_policy_without_bias() -> None:
    model = OutputGate(bias=False)
    model.set_policies((OptimParamSpec("gate", "muon"),))
    shorthand = collect(model)
    model.set_policies((OptimParamSpec("gate.weight", "muon"),))
    assert shorthand.signature == collect(model).signature
    assert shorthand.policies["gate.weight"].kind == "muon"


def test_module_muon_does_not_implicitly_classify_bias_as_adamw() -> None:
    model = OutputGate()
    model.set_policies((OptimParamSpec("gate", "muon"),))
    with pytest.raises(ValueError, match="gate.bias.*two matrix dimensions"):
        collect(model)
    model.set_policies(
        (
            OptimParamSpec("gate.weight", "muon"),
            OptimParamSpec("gate.bias", "adam"),
        )
    )
    plan = collect(model)
    assert plan.policies["gate.weight"].kind == "muon"
    assert plan.policies["gate.bias"].kind == "adam"


@pytest.mark.parametrize("path", ["missing", "gate.missing", "", "gate..weight"])
def test_unknown_or_invalid_module_paths_are_errors(path: str) -> None:
    model = OutputGate()
    with pytest.raises(ValueError):
        model.set_policies((OptimParamSpec(path, "adam"),))
        collect(model)


def test_overlapping_explicit_module_and_parameter_policies_conflict() -> None:
    model = OutputGate()
    model.set_policies(model.optim_policies + (OptimParamSpec("gate.weight", "adam"),))
    with pytest.raises(ValueError, match="ownership|conflict"):
        collect(model)


def test_explicit_child_policy_conflicts_with_explicit_module_scope() -> None:
    class ExplicitChild(nn.Linear, DeclarativeOptimSpec):
        optim_policies = (OptimParamSpec("weight", "muon"),)

    model = OutputGate(bias=False)
    model.gate = ExplicitChild(4, 8, bias=False)
    with pytest.raises(ValueError, match="ownership|conflict"):
        collect(model)


@pytest.mark.parametrize(
    "batch_ndim,shape,count",
    [
        (0, (4, 5), 1),
        (1, (3, 4, 5), 3),
        (2, (2, 3, 4, 5), 6),
    ],
)
def test_generic_batches_lower_to_independent_matrices(
    batch_ndim: int, shape: tuple[int, ...], count: int
) -> None:
    policy = OptimParamSpec("weight", "muon", MatrixSplitSpec(batch_ndim=batch_ndim))
    items = lower_declared_param("weight", shape, 0, policy, MatrixSplitOptions())
    assert len(items) == count
    assert all(item.block_shape == (4, 5) for item in items)
    visited = torch.zeros(shape, dtype=torch.int)
    for item in items:
        visited[item.slices] += 1
    assert torch.equal(visited, torch.ones_like(visited))


@pytest.mark.parametrize("value", [-1, True, 1.5, "1"])
def test_invalid_batch_dimension_count_is_rejected(
    value: int | bool | float | str,
) -> None:
    with pytest.raises(ValueError):
        MatrixSplitSpec(batch_ndim=cast(int, value))


def test_batch_rename_preserves_existing_checkpoint_signature() -> None:
    class MatrixBatch(nn.Module, DeclarativeOptimSpec):
        optim_policies = (
            OptimParamSpec("weight", "muon", MatrixSplitSpec(batch_ndim=2)),
        )

        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(2, 3, 4, 5))

    assert collect(MatrixBatch()).legacy_signature == (
        "module-plan-v1:"
        "9f88e28c26b82737eaa7e0997663cb77cb6195f1bac4a5dccaa86b8d8d18a394"
    )


@pytest.mark.parametrize("batch_ndim,shape", [(0, (12, 8)), (1, (2, 12, 8))])
def test_literal_split_ignores_global_attention_grouping(
    batch_ndim: int, shape: tuple[int, ...]
) -> None:
    policy = OptimParamSpec("weight", "muon", MatrixSplitSpec(3, batch_ndim=batch_ndim))
    plain = lower_declared_param("weight", shape, 0, policy, MatrixSplitOptions())
    head_options = MatrixSplitOptions(
        head_split_grouping="adjacent", head_split_group_size=2
    )
    assert lower_declared_param("weight", shape, 0, policy, head_options) == plain


@pytest.mark.parametrize(
    "batch_ndim,shape,count", [(0, (12, 8), 2), (1, (3, 12, 8), 6)]
)
def test_explicit_grouping_applies_to_generic_and_batched_splits(
    batch_ndim: int, shape: tuple[int, ...], count: int
) -> None:
    policy = OptimParamSpec(
        "weight", "muon", MatrixSplitSpec(4, batch_ndim=batch_ndim, group_size=2)
    )
    items = lower_declared_param("weight", shape, 0, policy, MatrixSplitOptions())
    assert len(items) == count
    assert all(item.block_shape == (6, 8) for item in items)


@pytest.mark.parametrize("group_size", [None, False, 0, -1, 1.5, 3])
def test_invalid_explicit_group_size_is_rejected(
    group_size: None | bool | int | float,
) -> None:
    with pytest.raises(ValueError, match="group_size"):
        MatrixSplitSpec(4, group_size=cast(int, group_size))


def test_existing_head_grouping_preserves_legacy_policy_signature() -> None:
    from torchtitan.components.muon.contract import _policy_signature

    options = MatrixSplitOptions(
        head_split_grouping="adjacent", head_split_group_size=2
    )
    grouped = OptimParamSpec("weight", "muon", MatrixSplitSpec(4, group_size=2))
    assert _policy_signature(grouped, options) == (
        "MuonParamSpec(path='weight', kind='muon', split=MuonSplitSpec("
        "num_blocks=4, dim=0, sub_splits=(), expert_axes=0), router=False)"
    )
    literal = OptimParamSpec("weight", "muon", MatrixSplitSpec(4))
    assert _policy_signature(literal, options) != _policy_signature(grouped, options)
    assert "group_size=1" in _policy_signature(literal, options)


def test_sub_splits_reject_grouping_at_declaration_time() -> None:
    with pytest.raises(ValueError, match="sub_splits require group_size=1"):
        MatrixSplitSpec(4, sub_splits=(2, 2), group_size=2)
