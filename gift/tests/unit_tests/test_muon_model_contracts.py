"""Strict declarations on actual registered model trees, without allocating weights."""

from typing import Any

import pytest
import torch

from tests.unit_tests.config_helpers import load_model_spec
from tests.unit_tests.muon_model_cases import MODEL_CASES
from torchtitan.components.muon.contract import collect_optim_plan
from torchtitan.protocols.optim import MatrixSplitOptions


@pytest.mark.parametrize("grouping", [None, "adjacent"])
@pytest.mark.parametrize("family,flavor,kwargs", MODEL_CASES)
def test_registered_model_has_complete_muon_plan(
    family: str, flavor: str, kwargs: dict[str, Any], grouping: str | None
) -> None:
    try:
        spec = load_model_spec(flavor, kwargs)
        with torch.device("meta"):
            model = spec.model.build()
    except ModuleNotFoundError as exc:
        if exc.name in ("fla", "torchdata"):
            pytest.skip(f"Optional model dependency unavailable: {exc.name}")
        raise
    plan = collect_optim_plan(
        model, options=MatrixSplitOptions(head_split_grouping=grouping)
    )
    trainable = {
        name: param
        for name, param in model.named_parameters(remove_duplicate=False)
        if param.requires_grad
    }
    assert set(plan.aliases) == set(trainable)
    assert set(plan.policies) == set(plan.aliases.values())
    assert len(plan.policies) == len({id(param) for param in trainable.values()})
    for alias, owner in plan.aliases.items():
        assert trainable[alias] is trainable[owner]
    assert any(policy.kind == "muon" for policy in plan.policies.values())
    joint_paths = {piece.path for matrix in plan.matrices for piece in matrix.pieces}
    if family != "flux":
        assert plan.policies[plan.aliases["lm_head.weight"]].kind == "adam"
    for name, policy in plan.policies.items():
        if policy.router:
            assert policy.kind == "adam"
        if policy.kind == "muon":
            assert name in joint_paths or plan.lower_param(name, plan.shapes[name], 0)
        if name.endswith(
            (
                "gate_proj.weight",
                "z_proj.weight",
                "b_proj.weight",
                "f_proj_in.weight",
                "f_proj_out.weight",
                "g_proj_in.weight",
                "g_proj_out.weight",
            )
        ):
            assert policy.kind == "adam"


def test_router_bias_does_not_receive_weight_norm_projection() -> None:
    from torchtitan.models.common.moe.router import TokenChoiceTopKRouter
    from torchtitan.models.common.nn_modules import Linear

    with torch.device("meta"):
        router = TokenChoiceTopKRouter.Config(
            gate=Linear.Config(in_features=3, out_features=2, bias=True)
        ).build()
    plan = collect_optim_plan(router, options=MatrixSplitOptions())
    assert plan.policies["gate.weight"].kind == "adam"
    assert plan.policies["gate.weight"].router
    assert plan.policies["gate.bias"].kind == "adam"
    assert not plan.policies["gate.bias"].router


def test_sigmoid_output_gate_uses_adamw() -> None:
    from torchtitan.models.common.attention.softmax.gate import SigmoidGate
    from torchtitan.models.common.nn_modules import Linear

    with torch.device("meta"):
        gate = SigmoidGate.Config(
            gate_proj=Linear.Config(in_features=8, out_features=4, bias=True)
        ).build()
    plan = collect_optim_plan(gate, options=MatrixSplitOptions())
    assert all(policy.kind == "adam" for policy in plan.policies.values())


@pytest.mark.parametrize("split_heads", [False, True])
@pytest.mark.parametrize("split_kv", [False, True])
def test_mla_kv_projection_contract(split_heads: bool, split_kv: bool) -> None:
    from torchtitan.models.common.attention.softmax.mla import MLA

    with torch.device("meta"):
        module = MLA.Config(
            dim=8,
            n_heads=4,
            q_lora_rank=0,
            kv_lora_rank=8,
            qk_nope_head_dim=3,
            qk_rope_head_dim=2,
            v_head_dim=2,
        ).build()
    spec = MLA.optim_spec(
        module,
        options=MatrixSplitOptions(
            head_split_grouping="adjacent" if split_heads else None,
            split_kv_up_projection=split_kv,
        ),
    )
    kv_policy = next(p for p in spec.policies if p.path == "wkv_b.weight")
    if split_heads:
        assert kv_policy.split is not None
        assert kv_policy.split.num_blocks == 4
        assert kv_policy.split.sub_splits == ((3, 2) if split_kv else ())
        assert not spec.matrices
    elif split_kv:
        assert kv_policy.split is None
        assert [matrix.name for matrix in spec.matrices] == ["kv_up_k", "kv_up_v"]
        shapes = []
        covered_rows: list[int] = []
        for matrix in spec.matrices:
            rows = 0
            for head, piece in enumerate(matrix.pieces):
                assert piece.path == "wkv_b.weight"
                selection = piece.slices[0]
                rows += selection.stop - selection.start
                covered_rows.extend(range(selection.start, selection.stop))
                offset = 0 if matrix.name == "kv_up_k" else 3
                assert selection.start == head * 5 + offset
            shapes.append((rows, 8))
        # NS scaling must use the complete logical projection, not a head block
        # or the fused K/V storage shape.
        assert shapes == [(12, 8), (8, 8)]
        assert sorted(covered_rows) == list(range(20))
    else:
        assert kv_policy.split is None
        assert not spec.matrices


@pytest.mark.parametrize("bias", [False, True])
def test_kda_all_gating_projections_are_explicit_adam(bias: bool) -> None:
    from torch import nn

    from torchtitan.models.common.attention.linear.kda import KimiDeltaAttention
    from torchtitan.protocols.optim import DeclarativeOptimSpec

    class GateDeclarations(nn.Module, DeclarativeOptimSpec):
        optim_policies = KimiDeltaAttention.optim_policies

        def __init__(self) -> None:
            super().__init__()
            self.A_log = nn.Parameter(torch.zeros(2))
            self.dt_bias = nn.Parameter(torch.zeros(2))
            for name in (
                "b_proj",
                "f_proj_in",
                "f_proj_out",
                "g_proj_in",
                "g_proj_out",
            ):
                setattr(self, name, nn.Linear(4, 4, bias=bias))

    plan = collect_optim_plan(GateDeclarations(), options=MatrixSplitOptions())
    assert all(policy.kind == "adam" for policy in plan.policies.values())


def test_separate_qkv_declarations_preserve_head_grouping() -> None:
    from torchtitan.components.muon.items import lower_declared_param
    from torchtitan.models.common.attention.qkv import QKVLinear
    from torchtitan.models.common.nn_modules import Linear

    with torch.device("meta"):
        module = QKVLinear.Config(
            head_dim=4,
            wq=Linear.Config(in_features=12, out_features=16),
            wkv=Linear.Config(in_features=12, out_features=8),
        ).build()
    options = MatrixSplitOptions(
        head_split_grouping="adjacent", head_split_group_size=2
    )
    spec = QKVLinear.optim_spec(module, options=options)
    for policy, rows, count in zip(spec.policies, (16, 8, 8), (2, 1, 1)):
        assert policy.split is not None
        assert policy.split.group_size == 2
        items = lower_declared_param(policy.path, (rows, 12), 0, policy, options)
        assert len(items) == count
        assert all(item.block_shape == (8, 12) for item in items)
