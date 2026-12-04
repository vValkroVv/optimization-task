from types import SimpleNamespace

import pytest
import torch


def test_default_export_is_exact_noop():
    from mup_norm_export import MuPNormExport

    tensors = {"model.embed_tokens.weight": torch.randn(3, 2)}
    config = {"norm_type": "GatedNorm"}
    export = MuPNormExport(config)

    assert export.apply(tensors) is tensors
    assert export.finish_config(config) is config
    assert config == {"norm_type": "GatedNorm"}


def test_folds_embedding_output_and_gated_norm_scales():
    from mup_norm_export import MuPNormExport

    prefix = "model.layers.3.input_layernorm"
    tensors = {
        "model.embed_tokens.weight": torch.ones(3, 2),
        "lm_head.weight": torch.ones(3, 2),
        "model.layers.4.shared_head.head.weight": torch.ones(3, 2),
        prefix + ".weight": torch.ones(2),
        prefix + ".gate_up_projection.weight": torch.ones(4, 2),
        prefix + ".gate_down_projection.weight": torch.ones(2, 4),
        "unrelated.weight": torch.ones(2, 2),
    }
    config = {
        "norm_type": "GatedNorm",
        "embed_scale": 2.0,
        "alpha_output": 0.25,
        "gated_norm_gain_mult": 3.0,
        "gated_norm_gate_down_mult": 4.0,
    }

    result = MuPNormExport(config).apply(tensors)

    torch.testing.assert_close(
        result["model.embed_tokens.weight"], tensors["model.embed_tokens.weight"] * 2
    )
    torch.testing.assert_close(
        result["lm_head.weight"], tensors["lm_head.weight"] * 0.25
    )
    torch.testing.assert_close(
        result["model.layers.4.shared_head.head.weight"],
        tensors["model.layers.4.shared_head.head.weight"] * 0.25,
    )
    torch.testing.assert_close(
        result[prefix + ".weight"], tensors[prefix + ".weight"] * 3
    )
    torch.testing.assert_close(
        result[prefix + ".gate_down_projection.weight"],
        tensors[prefix + ".gate_down_projection.weight"] * 4,
    )
    assert (
        result[prefix + ".gate_up_projection.weight"]
        is tensors[prefix + ".gate_up_projection.weight"]
    )
    assert result["unrelated.weight"] is tensors["unrelated.weight"]


def test_folded_scales_are_consumed_and_recorded():
    from mup_norm_export import MuPNormExport

    config = SimpleNamespace(
        norm_type="GatedNorm",
        layernorm_type="pre_post",
        num_hidden_layers=4,
        linear_attention_type="Qwen3NextGatedDeltaNet",
        embed_scale=2.0,
        alpha_output=0.25,
        branch_multiplier=0.1,
        linear_attn_output_mult=0.5,
    )
    MuPNormExport(config).finish_config(config)

    assert config.embed_scale == 1.0
    assert config.alpha_output == 1.0
    assert config.branch_multiplier == 1.0
    assert config.linear_attn_output_mult == 1.0
    assert config.mup_export["folded_embed_scale"] == 2.0
    assert config.mup_export["version"] == 2
    assert config.mup_export["folded_branch_multiplier"] == 0.1
    assert config.mup_export["folded_linear_attn_output_mult"] == 0.5
    tensors = {"model.embed_tokens.weight": torch.randn(3, 2)}
    assert MuPNormExport(config).apply(tensors) is tensors


def test_incomplete_gated_norm_chunk_is_rejected():
    from mup_norm_export import MuPNormExport

    export = MuPNormExport({"norm_type": "GatedNorm", "gated_norm_gain_mult": 2.0})
    with pytest.raises(ValueError, match="Incomplete GatedNorm export group"):
        export.apply({"model.layers.0.input_layernorm.weight": torch.ones(2)})


def test_mapper_applies_scales_after_renaming_and_before_bf16():
    from base_mappers import DeepseekV3Mapper

    class IdentityTransformer:
        def rename_and_split(self, tensors):
            return tensors

        def flush_pending(self):
            return {}

    mapper = DeepseekV3Mapper(
        cfg={"embed_scale": 2.0, "alpha_output": 0.5},
        tr=IdentityTransformer(),
    )
    result = mapper.map(
        {"model.embed_tokens.weight": torch.ones(2, dtype=torch.float32)}
    )
    flushed = mapper.flush()

    assert result["model.embed_tokens.weight"].dtype == torch.bfloat16
    torch.testing.assert_close(
        result["model.embed_tokens.weight"],
        torch.full((2,), 2.0, dtype=torch.bfloat16),
    )
    assert flushed == {}


def _branch_config(**overrides):
    return dict(
        norm_type="GatedNorm", layernorm_type="pre_post",
        num_hidden_layers=4, branch_multiplier=2.0,
        **overrides,
    )


@pytest.mark.parametrize("norm_type", ["GatedNorm", "ZeroCenteredGatedNorm"])
@pytest.mark.parametrize("branch", [0.5, 2.0, 3.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_folded_branch_preserves_nonlinear_norm_forward(norm_type, branch, dtype):
    from mup_norm_export import MuPNormExport
    from models.gigachat3_5.modeling_gigachat3_5 import resolve_norm_class

    torch.manual_seed(471)
    norm_cls = resolve_norm_class(norm_type)
    source = norm_cls(32).to(dtype=dtype)
    with torch.no_grad():
        source.weight.uniform_(0.1, 0.4)
    cfg = _branch_config(gated_norm_gain_mult=2.0, gated_norm_gate_down_mult=4.0)
    cfg.update(norm_type=norm_type, branch_multiplier=branch)
    prefix = "model.layers.1.post_self_attn_layernorm."
    tensors = {prefix + k: v for k, v in source.state_dict().items()}
    folded = MuPNormExport(cfg).apply(tensors)
    target = norm_cls(32).to(dtype=dtype)
    target.load_state_dict({k[len(prefix):]: v for k, v in folded.items()})
    # Materialize existing gain/down factors in the independent HF reference;
    # the new branch factor remains an explicit multiplication after its gate.
    with torch.no_grad():
        source.weight.mul_(2.0)
        source.gate_down_projection.weight.mul_(4.0)
    x = torch.randn(2, 7, 32, dtype=dtype)
    expected = source(x) * branch
    actual = target(x)
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=2e-6)
    else:
        relative_rms = (actual.float() - expected.float()).square().mean().sqrt() / expected.float().square().mean().sqrt()
        assert relative_rms < 0.015


@pytest.mark.parametrize("mtp_type,mtp_scale", [("dense", 1.0), ("moe", 2.0)])
def test_only_residual_post_norms_are_branch_scaled(mtp_type, mtp_scale):
    from mup_norm_export import MuPNormExport

    prefixes = [
        "model.layers.1.input_layernorm", "model.layers.1.post_attention_layernorm",
        "model.layers.1.post_self_attn_layernorm", "model.layers.1.post_feedforward_layernorm",
        "model.layers.4.post_self_attn_layernorm", "model.layers.4.enorm", "model.norm",
    ]
    tensors = {}
    for prefix in prefixes:
        tensors.update({
            prefix + ".weight": torch.ones(4),
            prefix + ".gate_up_projection.weight": torch.ones(2, 4),
            prefix + ".gate_down_projection.weight": torch.ones(4, 2),
        })
    result = MuPNormExport(_branch_config(mtp_block_type=mtp_type)).apply(tensors)
    for prefix, scale in zip(prefixes, [1.0, 1.0, 2.0, 2.0, mtp_scale, 1.0, 1.0]):
        torch.testing.assert_close(result[prefix + ".weight"], tensors[prefix + ".weight"] * scale)
        torch.testing.assert_close(result[prefix + ".gate_up_projection.weight"], tensors[prefix + ".gate_up_projection.weight"] / scale)
        assert result[prefix + ".gate_down_projection.weight"] is tensors[prefix + ".gate_down_projection.weight"] or scale != 1


def test_linear_output_scale_excludes_mla_and_scales_bias():
    from mup_norm_export import MuPNormExport

    keys = [
        "model.layers.0.self_attn.out_proj.weight", "model.layers.0.self_attn.out_proj.bias",
        "model.layers.1.self_attn.o_proj.weight", "model.layers.4.linear_attn.out_proj.weight",
    ]
    tensors = {key: torch.randn(4, 4) for key in keys}
    result = MuPNormExport(dict(linear_attn_output_mult=0.5, linear_attention_type="Qwen3NextGatedDeltaNet")).apply(tensors)
    for key, scale in zip(keys, [0.5, 0.5, 1.0, 0.5]):
        torch.testing.assert_close(result[key], tensors[key] * scale)


@pytest.mark.parametrize("multiplier", [0.0, 0.5, 2.0])
def test_kda_nonunit_output_scale_is_rejected_before_config_mutation(multiplier):
    from base_mappers import DeepseekV3Mapper

    cfg = dict(
        hidden_size=4, num_attention_heads=2, qk_rope_head_dim=2,
        qk_nope_head_dim=2, v_head_dim=2, num_hidden_layers=2,
        linear_attention_type="KimiDeltaAttention", full_attention_layers=[1],
        linear_attn_output_mult=multiplier,
    )
    original = cfg.copy()
    with pytest.raises(ValueError, match="supported only for Qwen3NextGatedDeltaNet"):
        DeepseekV3Mapper(cfg)
    assert cfg == original


def test_actual_kda_mapper_with_unit_output_scale_preserves_kda_and_mla():
    from base_mappers import DeepseekV3Mapper

    cfg = dict(
        hidden_size=4, num_attention_heads=2, qk_rope_head_dim=2,
        qk_nope_head_dim=2, v_head_dim=2, num_hidden_layers=2,
        linear_attention_type="KimiDeltaAttention", full_attention_layers=[1],
        linear_attn_output_mult=1.0,
    )
    source = {
        "model.layers.0.self_attn._attn.o_proj.weight": torch.arange(16).reshape(4, 4).float(),
        "model.layers.1.self_attn._attn.o_proj.weight": torch.arange(16, 32).reshape(4, 4).float(),
    }
    result = DeepseekV3Mapper(cfg).map(source)
    expected = {key.replace("._attn", ""): value.bfloat16() for key, value in source.items()}
    assert result.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(result[key], expected[key], rtol=0, atol=0)


@pytest.mark.parametrize("updates,match", [
    ({"layernorm_type": "pre"}, "requires post norms"),
    ({"branch_multiplier": 0.0}, "must be positive"),
    ({"branch_multiplier": float("nan")}, "must be finite"),
    ({"post_norm_type": "LlamaRMSNorm"}, "uniform GatedNorm"),
    ({"num_hidden_layers": 0}, "requires num_hidden_layers"),
])
def test_unsupported_branch_folding_fails_explicitly(updates, match):
    from mup_norm_export import MuPNormExport

    cfg = _branch_config()
    cfg.update(updates)
    with pytest.raises(ValueError, match=match):
        MuPNormExport(cfg)


def test_actual_mapper_renames_before_folding_branch_and_gdn():
    from base_mappers import DeepseekV3Mapper

    cfg = _branch_config(
        hidden_size=4, num_attention_heads=2, qk_rope_head_dim=2,
        qk_nope_head_dim=2, v_head_dim=2,
        linear_attention_type="Qwen3NextGatedDeltaNet", full_attention_layers=[1],
        linear_attn_output_mult=0.5,
    )
    prefix = "model.layers.0.self_attn.post_self_attn_layernorm"
    source = {
        prefix + ".weight": torch.ones(4),
        prefix + ".gate.0.weight": torch.ones(16, 4),
        prefix + ".gate.2.weight": torch.ones(4, 16),
        "model.layers.0.self_attn._attn.o_proj.weight": torch.ones(4, 4),
        "model.layers.1.self_attn._attn.o_proj.weight": torch.ones(4, 4),
    }
    result = DeepseekV3Mapper(SimpleNamespace(**cfg)).map(source)
    expected = {
        "model.layers.0.post_self_attn_layernorm.weight": torch.full((4,), 2.0),
        "model.layers.0.post_self_attn_layernorm.gate_up_projection.weight": torch.full((16, 4), 0.5),
        "model.layers.0.post_self_attn_layernorm.gate_down_projection.weight": torch.ones(4, 16),
        "model.layers.0.self_attn.out_proj.weight": torch.full((4, 4), 0.5),
        "model.layers.1.self_attn.o_proj.weight": torch.ones(4, 4),
    }
    assert result.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(result[key], expected[key].bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("norm_type", ["GatedNorm", "ZeroCenteredGatedNorm"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_combined_linear_norm_branch_export_preserves_residual_path(norm_type, dtype):
    """Exercise the complete order used by a linear-attention residual branch."""
    from models.gigachat3_5.modeling_gigachat3_5 import resolve_norm_class
    from mup_norm_export import MuPNormExport

    torch.manual_seed(913)
    hidden = 32
    branch, linear_mult, gain_mult, down_mult = 2.0, 0.5, 3.0, 4.0
    norm_cls = resolve_norm_class(norm_type)
    source_norm = norm_cls(hidden).to(dtype=dtype)
    target_norm = norm_cls(hidden).to(dtype=dtype)
    projection = torch.nn.Linear(hidden, hidden, bias=True).to(dtype=dtype)
    with torch.no_grad():
        source_norm.weight.uniform_(-0.2, 0.3)
        source_norm.gate_up_projection.weight.uniform_(-0.1, 0.1)
        source_norm.gate_down_projection.weight.uniform_(-0.1, 0.1)
        projection.weight.uniform_(-0.1, 0.1)
        projection.bias.uniform_(-0.1, 0.1)

    prefix = "model.layers.1.post_self_attn_layernorm."
    tensors = {
        prefix + key: value.detach().clone()
        for key, value in source_norm.state_dict().items()
    }
    tensors.update({
        "model.layers.1.self_attn.out_proj.weight": projection.weight.detach().clone(),
        "model.layers.1.self_attn.out_proj.bias": projection.bias.detach().clone(),
    })
    cfg = _branch_config()
    cfg.update(
        norm_type=norm_type,
        gated_norm_gain_mult=gain_mult,
        gated_norm_gate_down_mult=down_mult,
        linear_attention_type="Qwen3NextGatedDeltaNet",
        linear_attn_output_mult=linear_mult,
    )
    folded = MuPNormExport(cfg).apply(tensors)
    target_norm.load_state_dict({
        key.removeprefix(prefix): value
        for key, value in folded.items()
        if key.startswith(prefix)
    })

    x = torch.randn(2, 5, hidden, dtype=dtype)
    residual = torch.randn_like(x)
    projected = torch.nn.functional.linear(x, projection.weight, projection.bias)
    with torch.no_grad():
        source_norm.weight.mul_(gain_mult)
        source_norm.gate_down_projection.weight.mul_(down_mult)
    expected = residual + branch * source_norm(linear_mult * projected)
    actual_projected = torch.nn.functional.linear(
        x,
        folded["model.layers.1.self_attn.out_proj.weight"],
        folded["model.layers.1.self_attn.out_proj.bias"],
    )
    actual = residual + target_norm(actual_projected)
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-6)
    else:
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("mtp_type,scale", [("dense", 1.0), ("moe", 2.0)])
def test_all_mtp_predictors_follow_the_selected_branch_policy(mtp_type, scale):
    from mup_norm_export import MuPNormExport

    cfg = _branch_config(mtp_block_type=mtp_type)
    tensors = {}
    for layer_idx in (4, 5, 6):
        prefix = f"model.layers.{layer_idx}.post_self_attn_layernorm"
        tensors[prefix + ".weight"] = torch.ones(4)
        tensors[prefix + ".gate_up_projection.weight"] = torch.ones(2, 4)
        tensors[prefix + ".gate_down_projection.weight"] = torch.ones(4, 2)
    result = MuPNormExport(cfg).apply(tensors)
    for layer_idx in (4, 5, 6):
        prefix = f"model.layers.{layer_idx}.post_self_attn_layernorm"
        torch.testing.assert_close(result[prefix + ".weight"], torch.full((4,), scale))
        torch.testing.assert_close(
            result[prefix + ".gate_up_projection.weight"],
            torch.full((2, 4), 1.0 / scale),
        )


def test_finished_export_is_idempotent():
    from mup_norm_export import MuPNormExport

    cfg = _branch_config(
        linear_attention_type="Qwen3NextGatedDeltaNet",
        linear_attn_output_mult=0.5,
    )
    first = MuPNormExport(cfg)
    first.finish_config(cfg)
    tensors = {"model.layers.0.self_attn.out_proj.weight": torch.randn(4, 4)}
    second = MuPNormExport(cfg)
    assert second.apply(tensors) is tensors
    assert second.finish_config(cfg) is cfg
    assert cfg["mup_export"]["version"] == 2
