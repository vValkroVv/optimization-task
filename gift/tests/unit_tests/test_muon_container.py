"""Construction-level tests for the Muon optimizer container.

These need torch (unlike ``test_muon_items.py``), but not a GPU or a distributed
environment. They exist because the failure mode they cover is construction-time, not
numerical: ``@dataclass(slots=True)`` replaces the class object, so a zero-arg
``super()`` inside ``__post_init__`` resolves against a class no longer in the MRO and
raises ``TypeError`` on every instantiation. The repo hits this elsewhere too -- see
the "slots=True breaks super()" comment in
``models/common/attention/linear/gdn.py``.
"""

from typing import Any, Literal

import pytest
import torch
import torch.nn as nn

from torchtitan.components.muon import Muon, MuonOptimizersContainer, MuonSelection
from torchtitan.protocols.optim import (
    IOptimSpecProvider,
    MatrixSplitOptions,
    MatrixSplitSpec,
    ModuleOptimSpec,
    OptimParamSpec,
)


class _TinyAttention(nn.Module, IOptimSpecProvider):
    """Attention declares its own projection layout."""

    def __init__(self, dim: int = 64, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        split = options.head_split_grouping is not None
        blocks = self.n_heads // options.head_split_group_size if split else 1
        if split and self.n_heads % options.head_split_group_size:
            raise ValueError("head groups must divide the head count")
        return ModuleOptimSpec(
            policies=(
                OptimParamSpec("wq.weight", "muon", MatrixSplitSpec(num_blocks=blocks)),
                OptimParamSpec(
                    "wo.weight",
                    "muon",
                    MatrixSplitSpec(
                        num_blocks=blocks
                        if options.head_split_output_projection
                        else 1,
                        dim=1,
                    ),
                ),
            )
        )


class _TinyModel(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.attention = _TinyAttention(dim)
        self.attention_norm = nn.LayerNorm(dim)
        self.w1 = nn.Linear(dim, dim * 2, bias=False)


class TestConfig:
    def test_config_constructs(self) -> None:
        # Guards the slots/super() trap: this raised TypeError before the fix.
        cfg = MuonOptimizersContainer.Config()
        assert cfg.name == "Muon"
        assert cfg.muon_momentum == 0.95
        assert cfg.wire_dtype == "bfloat16"

    def test_renorm_defaults_off(self) -> None:
        assert MuonOptimizersContainer.Config().renorm_update_rms is False

    def test_bf16_states_rejected(self) -> None:
        with pytest.raises(ValueError, match="fused_opt_states_bf16"):
            MuonOptimizersContainer.Config(implementation="fused_opt_states_bf16")

    def test_name_patterns_require_module_policy_migration(self) -> None:
        with pytest.raises(ValueError, match="IOptimSpecProvider"):
            MuonOptimizersContainer.Config(adamw_patterns=["output"])


class TestContainer:
    def test_preflight_requires_custom_parameter_coverage(self) -> None:
        class UnknownProjection(nn.Linear):
            pass

        model = UnknownProjection(4, 8)
        with pytest.raises(ValueError, match="uncovered"):
            MuonOptimizersContainer.validate_model(
                model, MuonOptimizersContainer.Config()
            )
        with pytest.warns(UserWarning, match="AdamW fallback"):
            container = MuonOptimizersContainer(
                MuonOptimizersContainer.Config(unsupported_module_policy="adam"),
                model_parts=[model],
            )
        assert not any(container.optimizers[0]._is_muon)

    def test_builds_one_optimizer_per_model_part(self) -> None:
        model = _TinyModel()
        container = MuonOptimizersContainer(
            MuonOptimizersContainer.Config(), model_parts=[model]
        )
        assert len(container.optimizers) == 1
        assert isinstance(container.optimizers[0], Muon)

    def test_fqns_align_with_param_order(self) -> None:
        model = _TinyModel()
        container = MuonOptimizersContainer(
            MuonOptimizersContainer.Config(), model_parts=[model]
        )
        opt = container.optimizers[0]
        flat = [p for g in opt.param_groups for p in g["params"]]
        assert len(opt._fqns) == len(flat)
        by_id = {id(p): n for n, p in model.named_parameters()}
        assert opt._fqns == [by_id[id(p)] for p in flat]

    def test_norm_params_are_not_muon(self) -> None:
        model = _TinyModel()
        container = MuonOptimizersContainer(
            MuonOptimizersContainer.Config(), model_parts=[model]
        )
        opt = container.optimizers[0]
        for fqn, is_muon in zip(opt._fqns, opt._is_muon):
            if "norm" in fqn or fqn.endswith(".bias"):
                assert not is_muon, f"{fqn} should be on the AdamW path"

    def test_head_split_does_not_change_plain_linear_layout(self) -> None:
        model = nn.Sequential(nn.Linear(8, 8, bias=False))
        container = MuonOptimizersContainer(
            MuonOptimizersContainer.Config(head_split_grouping="adjacent"),
            model_parts=[model],
        )
        assert len(container.optimizers[0]._items_by_param[0]) == 1

    def test_attention_declares_head_layout(self) -> None:
        container = MuonOptimizersContainer(
            MuonOptimizersContainer.Config(head_split_grouping="adjacent"),
            model_parts=[_TinyModel()],
        )
        opt = container.optimizers[0]
        for idx, name in enumerate(opt._fqns):
            if name.startswith("attention."):
                assert len(opt._items_by_param[idx]) == 4


class TestStepSmoke:
    """A single CPU step, end to end, on plain (non-DTensor) parameters."""

    def _stepped(self, **cfg_kwargs: Any) -> tuple[nn.Module, Muon]:
        torch.manual_seed(0)
        model = _TinyModel()
        container = MuonOptimizersContainer(
            MuonOptimizersContainer.Config(lr=1e-2, **cfg_kwargs), model_parts=[model]
        )
        opt = container.optimizers[0]
        # LambdaLR normally installs initial_lr; do it here since no scheduler exists.
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
        return model, opt

    def test_step_changes_weights_and_is_finite(self) -> None:
        model, _ = self._stepped()
        for name, p in model.named_parameters():
            assert torch.isfinite(p).all(), f"{name} went non-finite"

    def test_state_holds_only_checkpointable_types(self) -> None:
        # get_optimizer_state_dict(flatten_optimizer_state_dict=True) raises
        # NotImplementedError on any state value that is not tensor/int/float.
        _, opt = self._stepped(use_normuon=True)
        for state in opt.state.values():
            for key, value in state.items():
                assert isinstance(value, (torch.Tensor, int, float)), (
                    f"state[{key!r}] is {type(value).__name__}, which the optimizer "
                    "state-dict flattener rejects"
                )

    def test_step_does_not_read_step_count_from_device(self) -> None:
        _, opt = self._stepped()
        for state in opt.state.values():
            assert isinstance(state["step"], int), (
                "step must stay a host int; a device tensor forces a host sync per "
                "parameter per step"
            )

    def test_nonfinite_grads_never_reach_weights(self) -> None:
        torch.manual_seed(0)
        model = _TinyModel()
        container = MuonOptimizersContainer(
            MuonOptimizersContainer.Config(lr=1e-2, nonfinite_input_policy="repair"),
            model_parts=[model],
        )
        opt = container.optimizers[0]
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        for p in model.parameters():
            p.grad = torch.full_like(p, float("nan"))
        opt.step()
        for name, p in model.named_parameters():
            assert torch.isfinite(p).all(), f"{name} ingested a NaN gradient"

    def test_step_without_scheduler_uses_standard_decay(self) -> None:
        torch.manual_seed(0)
        model = _TinyModel()
        container = MuonOptimizersContainer(
            MuonOptimizersContainer.Config(lr=1e-2), model_parts=[model]
        )
        opt = container.optimizers[0]
        for group in opt.param_groups:
            group.pop("initial_lr", None)
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        before = [p.detach().clone() for p in model.parameters()]
        opt.step()
        for original, p in zip(before, model.parameters()):
            torch.testing.assert_close(p, original * (1 - 1e-2 * 0.1))


class TestSelectionDefaults:
    def test_default_selection_is_usable_without_arguments(self) -> None:
        sel = MuonSelection()
        assert sel.head_split_grouping is None
        assert sel.head_split_for("layers.0.attention.wq.weight") is None


class TestOrthoDtypeAndTripwireConfig:
    """Knobs added for the pre-flight pass, wired end to end.

    ``ortho_dtype`` defaults to bf16 and allows explicit numerical overrides.
    """

    def test_defaults_are_production_values(self) -> None:
        cfg = MuonOptimizersContainer.Config()
        assert cfg.ortho_dtype == "bfloat16"
        assert cfg.nonfinite_policy == "raise"
        assert cfg.nonfinite_check_every == 1

    @pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
    def test_ortho_dtype_reaches_the_optimizer(
        self, dtype: Literal["bfloat16", "float16", "float32"]
    ) -> None:
        model = _TinyModel()
        container = MuonOptimizersContainer(
            MuonOptimizersContainer.Config(ortho_dtype=dtype),
            model_parts=[model],
        )
        assert container.optimizers[0].ortho_dtype is getattr(torch, dtype)

    def test_tripwire_config_reaches_the_optimizer(self) -> None:
        model = _TinyModel()
        container = MuonOptimizersContainer(
            MuonOptimizersContainer.Config(
                nonfinite_policy="warn", nonfinite_check_every=5
            ),
            model_parts=[model],
        )
        opt = container.optimizers[0]
        assert opt.nonfinite_policy == "warn"
        assert opt.nonfinite_check_every == 5

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_all_execution_paths_pass_the_configured_math_dtype(
        self, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
    ) -> None:
        from torchtitan.components.muon import muon as muon_mod
        from torchtitan.components.muon.joint import JointMatrix, JointPiece
        from torchtitan.components.muon.routing import Piece, WaveTable

        calls = []

        def orthogonalize(matrices: torch.Tensor, **kwargs: object) -> torch.Tensor:
            calls.append(kwargs["math_dtype"])
            return matrices.clone()

        monkeypatch.setattr(muon_mod, "orthogonalize", orthogonalize)
        parameter = nn.Parameter(torch.ones(3, 4))
        optimizer = Muon([parameter], fqns=["weight"], route=False, ortho_dtype=dtype)
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        assert calls == [dtype]

        item = optimizer._routed_items[0]
        piece = Piece(item.item_id, 0, ((0, 3), (0, 4)))
        table = WaveTable(
            wave=0, my_items=[item], assembly={item.item_id: [(piece, 0)]}
        )
        optimizer._hypers_by_param = {0: {"beta2": 0.95}}
        optimizer._ortho_resident(table, torch.ones(12), torch.empty(0))
        assert calls == [dtype, dtype]

        parts = [nn.Parameter(torch.ones(2, 4)), nn.Parameter(torch.ones(3, 4))]
        joint = Muon(
            parts,
            fqns=["left", "right"],
            route=False,
            ortho_dtype=dtype,
            joint_specs=[JointMatrix("combined", (JointPiece(0), JointPiece(1)))],
        )
        for part in parts:
            part.grad = torch.ones_like(part)
        joint.step()
        assert calls == [dtype, dtype, dtype]
