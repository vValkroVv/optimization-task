"""Muon on the real gift_moe debug model -- MLA, MoE, shared experts, MTP.

Complement the constructor/meta model-family checks with CPU updates through the
gift_moe model tree, container, scheduler and gradient clipping.

Models materialize from YAML presets without building the dataloader.
``TestRegisteredConfig`` checks the Muon experiment schemas separately.
"""

from __future__ import annotations

import pytest
import torch

from tests.unit_tests.config_helpers import EXPERIMENT_ROOT, load_model_spec
from tests.utils import make_batch_metadata
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.muon import MuonOptimizersContainer
from torchtitan.config import load_document
from torchtitan.config.build import build_trainer_config
from torchtitan.config.schema.components.muon import MuonOptimizersContainerConfig
from torchtitan.config.schema.trainer import TrainerConfig
from torchtitan.protocols.model_spec import ModelSpec

DEBUG_NUM_MTP = 2


def _experiment_config(filename: str) -> TrainerConfig:
    """Decode the experiment without materializing a model or loading data."""
    document, _ = load_document(str(EXPERIMENT_ROOT / filename))
    return build_trainer_config(document, with_model_spec=False)


def _config() -> MuonOptimizersContainerConfig:
    return MuonOptimizersContainer.Config(
        lr=8e-4,
        head_split_grouping="adjacent",
        # FP32 keeps this CPU plumbing test practical. Low-precision numerical
        # behavior is checked independently in test_muon_precision.py.
        ortho_dtype="float32",
    )


def _build() -> tuple[ModelSpec, torch.nn.Module]:
    spec = load_model_spec(
        "gift_moe/debugmodel.yaml",
        {
            "config": {
                "mtp": {"layers": [{"block": "mla_moe", "repeat": DEBUG_NUM_MTP}]}
            }
        },
    )
    torch.manual_seed(0)
    with torch.device("cpu"):
        model = spec.model.build()
    model.init_weights(buffer_device=torch.device("cpu"))
    return spec, model


@pytest.fixture(scope="module")
def built() -> tuple[ModelSpec, torch.nn.Module, MuonOptimizersContainer]:
    spec, model = _build()
    container = MuonOptimizersContainer(_config(), model_parts=[model])
    return spec, model, container


class TestRegisteredConfig:
    """Validate registered presets when their dependencies are available."""

    def test_gift_moe_debugmodel_muon_selects_muon(self) -> None:
        cfg = _experiment_config("gift_moe_debug_muon.yaml")
        assert isinstance(cfg.optimizer, MuonOptimizersContainer.Config)
        assert cfg.optimizer.head_split_grouping == "adjacent"
        assert cfg.optimizer.ortho_dtype == "bfloat16"
        assert cfg.optimizer.nonfinite_policy == "raise"

    def test_gift_moe_debugmodel_muon_ep_adds_expert_parallelism(self) -> None:
        cfg = _experiment_config("gift_moe_debug_muon_ep.yaml")
        assert isinstance(cfg.optimizer, MuonOptimizersContainer.Config)
        assert cfg.parallelism.expert_parallel_degree == 2


class TestSelectionOnTheRealModule:
    def test_every_parameter_lands_on_exactly_one_path(
        self, built: tuple[ModelSpec, torch.nn.Module, MuonOptimizersContainer]
    ) -> None:
        _, model, container = built
        opt = container.optimizers[0]
        assert len(opt._fqns) == len(list(model.parameters()))
        assert len(opt._is_muon) == len(opt._fqns)

    def test_the_right_families_go_to_adamw(
        self, built: tuple[ModelSpec, torch.nn.Module, MuonOptimizersContainer]
    ) -> None:
        _, _, container = built
        opt = container.optimizers[0]
        adamw = {f for f, m in zip(opt._fqns, opt._is_muon) if not m}
        # Norms, the router gate, the embedding and the LM head. Getting the router
        # onto the Muon path is a known way to destabilize MoE training.
        for needle in (
            "norm.weight",
            "router.gate.weight",
            "tok_embeddings.weight",
            "lm_head.weight",
        ):
            assert any(f.endswith(needle) for f in adamw), f"{needle} is not on AdamW"
        assert not any("experts" in f for f in adamw)

    def test_mla_projections_are_split_the_way_the_design_says(
        self, built: tuple[ModelSpec, torch.nn.Module, MuonOptimizersContainer]
    ) -> None:
        _, model, container = built
        opt = container.optimizers[0]
        blocks = {}
        for idx, items in opt._items_by_param.items():
            fqn = opt._fqns[idx]
            # AdamW parameters are present with an empty item list.
            if not items or not fqn.startswith("layers.0.attention."):
                continue
            blocks[fqn.split(".")[-2]] = (len(items), items[0].block_shape)

        n_heads = model.get_submodule("layers.0.attention").n_heads
        assert isinstance(n_heads, int)
        # Row-split by head on the query up-projection.
        assert blocks["wq"][0] == n_heads
        # Column-split by head on the output projection.
        assert blocks["wo"][0] == n_heads
        # The fused KV up-projection carries K and V per head, so twice as many.
        assert blocks["wkv_b"][0] == 2 * n_heads, (
            "wkv_b should be split per head *and* into its K and V halves"
        )
        # The latent down-projection has no head structure: one whole matrix.
        assert blocks["wkv_a"][0] == 1

    def test_experts_are_split_per_expert_and_mlps_are_not(
        self, built: tuple[ModelSpec, torch.nn.Module, MuonOptimizersContainer]
    ) -> None:
        _, _, container = built
        opt = container.optimizers[0]
        expert_items: int | None = None
        shared_items: int | None = None
        for idx, items in opt._items_by_param.items():
            fqn = opt._fqns[idx]
            if not items:
                continue
            if fqn.endswith("moe.experts.w13_E2FD"):
                expert_items = expert_items or len(items)
                param = [p for g in opt.param_groups for p in g["params"]][idx]
                assert len(items) == 2 * param.shape[0]
                assert all(len(it.slices) == 4 for it in items)
            if fqn.endswith("moe.shared_experts.w1.weight"):
                shared_items = shared_items or len(items)
        assert expert_items and expert_items > 1, "experts were not split per expert"
        assert shared_items == 1, "a shared-expert MLP should be one whole matrix"


class TestRealTrainingSteps:
    def test_three_steps_move_the_weights_and_stay_finite(self) -> None:
        # A fresh model so this does not depend on the module fixture's optimizer
        # having been stepped by another test.
        spec, fresh = _build()
        container = MuonOptimizersContainer(_config(), model_parts=[fresh])
        sched = LRSchedulersContainer.Config(warmup_steps=1, total_steps=3).build(
            optimizers=container, training_steps=3
        )

        from torchtitan.config.schema.models.gift_moe._base.model import (
            GiftMoEModelConfig,
        )

        assert isinstance(spec.model, GiftMoEModelConfig)
        vocab = spec.model.vocab_size
        torch.manual_seed(1)
        tokens = torch.randint(0, vocab, (1, 16))
        before = {n: p.detach().clone() for n, p in fresh.named_parameters()}

        lm_head = fresh.get_submodule("lm_head")
        norm = fresh.get_submodule("norm")
        for _ in range(3):
            hidden = fresh(
                tokens,
                batch_metadata=make_batch_metadata(
                    tokens,
                    num_mtp_heads=len(fresh.mtp.layers) if fresh.mtp is not None else 0,
                ),
            )
            # With MTP the model returns per-head hidden states and the loss owns the
            # norm + head. Mirroring that matters: every parameter must get a
            # gradient on step one or it is never entered into the routing schedule.
            loss = (
                sum(
                    torch.nn.functional.cross_entropy(
                        lm_head(norm(h)).reshape(-1, vocab).float(),
                        tokens.reshape(-1),
                    )
                    for h in hidden
                )
                / hidden.shape[0]
            )
            loss.backward()
            assert torch.isfinite(loss), "loss went non-finite"
            torch.nn.utils.clip_grad_norm_(fresh.parameters(), 1.0)
            container.step()
            container.zero_grad()
            sched.step()

        moved = [
            n
            for n, p in fresh.named_parameters()
            if not torch.equal(p.detach(), before[n])
        ]
        assert len(moved) == len(before), (
            f"{len(before) - len(moved)} parameters never moved: "
            f"{sorted(set(before) - set(moved))[:5]}"
        )
        for n, p in fresh.named_parameters():
            assert torch.isfinite(p.detach()).all(), f"{n} went non-finite"
