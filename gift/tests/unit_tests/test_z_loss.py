"""Router z-loss + hidden z-loss regularizers (CPU).

Covers the router z-loss formula, the grad-only splice (forward value unchanged,
gradient injected), the no-op-when-off invariant, and that the router surfaces
pre-activation logits.
"""

from typing import Any

from dataclasses import dataclass

import pytest
import torch

from torchtitan.config.schema.models.common.moe.const import ScoreFunc
from torchtitan.config.schema.models.common.nn_modules import LinearConfig
from torchtitan.models.common.attention import MLA, MaskType, ScaledDotProductAttention
from torchtitan.models.common.decoder_blocks.transformer_block import (
    ResidualTransformerBlock,
)
from torchtitan.models.common.embeddings.rope import ComplexRoPE
from torchtitan.models.common.ffn import FeedForward
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.common.aux_loss_math import router_z_loss
from torchtitan.models.common.moe.router import TokenChoiceTopKRouter
from torchtitan.models.common.nn_modules import Linear
from torchtitan.models.common.norms import RMSNorm
from torchtitan.models.common.regularization import (
    attach_hidden_z_loss,
    HiddenZLoss,
    set_hidden_z_loss,
)

from tests.utils import make_batch_metadata
from torchtitan.protocols.batch import BatchMetadata


@pytest.mark.parametrize("on", ["input", "output"])
@pytest.mark.parametrize("abs_zero_grad", [0, 1])
def test_hidden_z_zero_subgradient(on, abs_zero_grad):
    x = torch.tensor([[[0.0, -1.0, 2.0], [0.0, 0.0, 0.0]]], requires_grad=True)
    layer = torch.nn.Identity()
    attach_hidden_z_loss(HiddenZLoss(0.02, on=on, abs_zero_grad=abs_zero_grad), layer)
    layer._hidden_token_mask = torch.ones(x.shape[:2], dtype=torch.bool)
    result = layer(x)
    torch.testing.assert_close(result, x, rtol=0, atol=0)
    result.backward(torch.zeros_like(result))
    magnitude = x.detach().abs()
    sign = (
        torch.where(x.detach() < 0, -1.0, 1.0) if abs_zero_grad else x.detach().sign()
    )
    expected = (
        0.04
        / x.shape[1]
        * torch.logsumexp(magnitude, dim=-1, keepdim=True)
        * magnitude.softmax(dim=-1)
        * sign
    )
    torch.testing.assert_close(x.grad, expected)


@pytest.mark.parametrize("value", [-1, 2, float("nan")])
def test_hidden_z_abs_zero_grad_rejects_invalid_config(value):
    with pytest.raises(ValueError, match="abs_zero_grad must be 0 or 1"):
        HiddenZLoss(coef=0.02, abs_zero_grad=value)
    for name in ("q_latent", "kv_latent"):
        with pytest.raises(ValueError, match="abs_zero_grad must be 0 or 1"):
            MLA.Config(n_heads=4, **{f"{name}_hidden_z_loss_abs_zero_grad": value})


def test_mla_projection_abs_choice_preserves_canonical_padding_mapping():
    config = _block_config(0, q_lora_rank=8)
    set_hidden_z_loss(
        config,
        {
            "attention.q_latent": HiddenZLoss(0.02, abs_zero_grad=1),
            "attention.kv_latent": HiddenZLoss(0.03, abs_zero_grad=1),
        },
    )
    assert config.attention.q_latent_hidden_z_loss_abs_zero_grad == 1
    assert config.attention.kv_latent_hidden_z_loss_abs_zero_grad == 1
    set_hidden_z_loss(config, {"attention.q_latent": 0.04})
    assert config.attention.q_latent_hidden_z_loss_abs_zero_grad == 0


@pytest.mark.parametrize("projection", ["w1", "w3"])
def test_expert_projection_rejects_unsupported_abs_choice(projection):
    @dataclass
    class Holder:
        experts: GroupedExperts.Config

    config = Holder(GroupedExperts.Config(dim=8, hidden_dim=16, num_experts=2))
    with pytest.raises(ValueError, match="does not support abs_zero_grad"):
        set_hidden_z_loss(
            config, {f"experts.{projection}": HiddenZLoss(0.02, abs_zero_grad=1)}
        )
    assert getattr(config.experts, f"{projection}_hidden_z_loss_coef") == 0


@pytest.mark.parametrize("projection", ["q_latent", "kv_latent"])
def test_skipped_projection_input_pattern_preserves_existing_policy(projection):
    config = _block_config(0, q_lora_rank=8)
    pattern = f"attention.{projection}"
    set_hidden_z_loss(config, {pattern: HiddenZLoss(0.02, abs_zero_grad=1)})
    set_hidden_z_loss(config, {pattern: HiddenZLoss(0.03, on="input")})
    assert getattr(config.attention, f"{projection}_hidden_z_loss_coef") == 0.02
    assert getattr(config.attention, f"{projection}_hidden_z_loss_abs_zero_grad") == 1


def test_router_z_loss_formula() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 8)
    coef = 1e-3
    expected = (coef * torch.logsumexp(logits.float(), dim=-1).square()).mean()
    assert torch.allclose(router_z_loss(logits, coef=coef), expected)


def test_router_returns_pre_activation_logits() -> None:
    router = TokenChoiceTopKRouter.Config(
        gate=Linear.Config(
            in_features=16,
            out_features=8,
            bias=False,
            param_init={},
        ),
        top_k=3,
        score_func=ScoreFunc.SOFTMAX,
    ).build()
    router.eval()
    x = torch.randn(2, 5, 16)
    out = router(x)
    assert len(out) == 4, "router must return a 4-tuple including logits"
    _topk_scores, _topk_ids, scores_BLE, logits_BLE = out
    # logits are the pre-activation gate output (float32), scores are post-softmax.
    assert logits_BLE.dtype == torch.float32
    assert torch.allclose(torch.softmax(logits_BLE, dim=-1), scores_BLE, atol=1e-5)
    assert not torch.allclose(logits_BLE, scores_BLE)


# --- block-level: the hidden z-loss hooks are wired into ResidualTransformerBlock ---

_DIM = 64
_N_HEADS = 4
_QK_NOPE = 16
_QK_ROPE = 16
_V_HEAD = 16
_KV_LORA = 32
_SEQ_LEN = 8


def _block_config(
    coef: float, *, q_lora_rank: int = 0
) -> ResidualTransformerBlock.Config:
    qk_head_dim = _QK_NOPE + _QK_ROPE
    mla_cfg = MLA.Config(
        dim=_DIM,
        n_heads=_N_HEADS,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=_KV_LORA,
        qk_nope_head_dim=_QK_NOPE,
        qk_rope_head_dim=_QK_ROPE,
        v_head_dim=_V_HEAD,
        wq=(
            Linear.Config(in_features=_DIM, out_features=_N_HEADS * qk_head_dim)
            if q_lora_rank == 0
            else None
        ),
        kv_norm=RMSNorm.Config(normalized_shape=_KV_LORA),
        wkv_a=Linear.Config(in_features=_DIM, out_features=_KV_LORA + _QK_ROPE),
        wkv_b=Linear.Config(
            in_features=_KV_LORA, out_features=_N_HEADS * (_QK_NOPE + _V_HEAD)
        ),
        wo=Linear.Config(in_features=_N_HEADS * _V_HEAD, out_features=_DIM),
        inner_attention=ScaledDotProductAttention.Config(),
        mask_type=MaskType.CAUSAL,
    )
    for projection in (
        mla_cfg.wq,
        mla_cfg.wq_a,
        mla_cfg.wq_b,
        mla_cfg.wkv_a,
        mla_cfg.wkv_b,
        mla_cfg.wo,
        mla_cfg.q_norm,
        mla_cfg.kv_norm,
    ):
        if projection is not None:
            projection.param_init = {}
    config = ResidualTransformerBlock.Config(
        attention=mla_cfg,
        attention_norm=RMSNorm.Config(normalized_shape=_DIM),
        ffn_norm=RMSNorm.Config(normalized_shape=_DIM),
        feed_forward=FeedForward.Config(
            dim=_DIM,
            hidden_dim=128,
            w1=LinearConfig(param_init={}),
            w2=LinearConfig(param_init={}),
            w3=LinearConfig(param_init={}),
        ),
    )
    if coef:
        set_hidden_z_loss(config, {"attention": coef, "feed_forward": coef})
    return config


def test_block_hidden_z_loss_is_grad_only() -> None:
    torch.manual_seed(0)
    block = _block_config(1e-2).build()
    rope = ComplexRoPE.Config(dim=_QK_ROPE, max_seq_len=_SEQ_LEN).build().cache
    x = torch.randn(2, _SEQ_LEN, _DIM)

    # Eval => hooks are no-ops. Train => hooks splice grad but leave forward value
    # unchanged. The two forward values must be bit-identical (no dropout in MLA).
    block.eval()
    with torch.no_grad():
        y_eval = block(
            x,
            rope,
            batch_metadata=make_batch_metadata(x),
        )

    block.train()
    x_on = x.clone().requires_grad_(True)
    y_on = block(
        x_on,
        rope,
        batch_metadata=BatchMetadata(
            token_mask=torch.ones(x.shape[:2], dtype=torch.bool)
        ),
    )
    assert torch.equal(y_eval, y_on)
    y_on.sum().backward()
    assert x_on.grad is not None
    grad_on = x_on.grad.clone()
    y_on_state = block.state_dict()

    # Same weights, no z-loss configured: forward identical, but the injected
    # gradient is gone, so the input gradient must differ.
    block = _block_config(0.0).build()
    block.load_state_dict(y_on_state)
    x_off = x.clone().requires_grad_(True)
    y_off = block(
        x_off,
        rope,
        batch_metadata=make_batch_metadata(x_off),
    )
    assert torch.equal(y_eval, y_off)
    y_off.sum().backward()
    assert x_off.grad is not None
    assert not torch.allclose(grad_on, x_off.grad)


def test_expert_z_loss_is_grad_only_for_all_valid_dispatch_rows() -> None:
    """Gate/up z-loss keeps values and regularizes every valid dispatched row."""
    torch.manual_seed(0)
    coefs = (1e-2, 3e-2)
    experts = GroupedExperts.Config(
        dim=8,
        hidden_dim=4,
        num_experts=2,
        w1_hidden_z_loss_coef=coefs[0],
        w3_hidden_z_loss_coef=coefs[1],
    ).build()
    experts.train()
    h = torch.randn(6, 8, dtype=torch.float64)

    x = h.clone().requires_grad_(True)
    counts = torch.tensor([3, 3])
    y = experts._apply_hidden_z_loss(x, num_tokens_per_expert=counts)
    assert torch.equal(y, h)
    y.sum().backward()

    x_ref = h.clone().requires_grad_(True)
    loss = sum(
        coef * torch.logsumexp(half.float().abs(), dim=-1).square().mean()
        for coef, half in zip(coefs, x_ref.chunk(2, dim=-1))
    )
    (x_ref.sum() + loss).backward()
    assert x.grad is not None
    assert x_ref.grad is not None
    torch.testing.assert_close(x.grad, x_ref.grad)
    assert not torch.equal(x.grad[2], torch.ones(8, dtype=torch.float64))


def test_expert_projection_z_loss_patterns() -> None:
    """Routed-expert gate/up are addressed as ``<experts>.w1`` / ``<experts>.w3``."""

    @dataclass
    class _Holder:
        experts: GroupedExperts.Config

    def holder() -> Any:
        return _Holder(
            experts=GroupedExperts.Config(dim=8, hidden_dim=16, num_experts=2)
        )

    cfg = holder()
    set_hidden_z_loss(cfg, {"experts.w1": 1e-3, "experts.w3": 2e-3})
    assert (cfg.experts.w1_hidden_z_loss_coef, cfg.experts.w3_hidden_z_loss_coef) == (
        1e-3,
        2e-3,
    )
    # The experts' own output hook is a separate, untouched knob.
    assert cfg.experts.hidden_z_loss is None

    with pytest.raises(ValueError, match="match no module"):
        set_hidden_z_loss(holder(), {"experts.w2": 1e-3})
