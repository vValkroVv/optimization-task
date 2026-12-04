"""End-to-end check that the export permutes expert weights exactly when it should.

``test_moe_kernel_layout_mappers.py`` covers the permutations themselves. What it cannot see is
the export applying a *correct* permutation where none was called for: a spurious sonic -> ggemm
pass on already-normalized weights keeps every shape and every tensor norm, so only comparing the
exported per-expert matrices against the source catches it.
"""
import pytest
import torch

pytest.importorskip("giga_fsdp", reason="giga_fsdp (contrib/gigafsdp) must be on PYTHONPATH")

from giga_fsdp.moe_expert_layout import AmbiguousExpertLayoutError, convert_expert_weight1, convert_expert_weight2
from transformers_utils.deepseek import _DeepseekPerLayerTransformer

E, H, I = 4, 16, 6
W1_KEY = "model.layers.0.block_sparse_moe.experts.weight1"
W2_KEY = "model.layers.0.block_sparse_moe.experts.weight2"


def _cfg(**overrides):
    cfg = {
        "num_attention_heads": 2, "qk_nope_head_dim": 4, "qk_rope_head_dim": 2,
        "v_head_dim": 4, "hidden_size": H, "n_routed_experts": E,
    }
    cfg.update(overrides)
    return cfg


def _ggemm_weights():
    torch.manual_seed(0)
    return torch.randn(H, 2 * I * E), torch.randn(I * E, H)


def _expected_experts(w1, w2):
    """gate/up/down of every expert read straight out of the ggemm 2D layout."""
    w1v = w1.view(E, H, 2 * I)
    expected = {}
    for e in range(E):
        gate, up = w1v[e].chunk(2, dim=-1)
        expected[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = gate.t()
        expected[f"model.layers.0.mlp.experts.{e}.up_proj.weight"] = up.t()
        expected[f"model.layers.0.mlp.experts.{e}.down_proj.weight"] = w2[e * I:(e + 1) * I, :].t()
    return expected


def _export(cfg, w1, w2):
    return _DeepseekPerLayerTransformer(cfg).rename_and_split({W1_KEY: w1, W2_KEY: w2})


def _assert_experts(out, expected):
    assert set(out) == set(expected)
    for key, want in expected.items():
        torch.testing.assert_close(out[key], want.to(out[key].dtype))


class TestExportKeepsGgemmExpertsAsTheyAre:
    """The layouts the export must pass through untouched."""

    def test_normalized_monolith_of_a_sonic_run(self):
        # The regression this file exists for: build_monolith emits ggemm and says so, but the
        # config still carries moe_impl=SonicGMMMoeBlock and use_new_expert_weight_layout=False,
        # which on their own used to read as "native sonic order".
        w1, w2 = _ggemm_weights()
        cfg = _cfg(moe_impl="SonicGMMMoeBlock", use_new_expert_weight_layout=False,
                   expert_weight_layout="ggemm")
        _assert_experts(_export(cfg, w1, w2), _expected_experts(w1, w2))

    def test_plain_grouped_gemm_run(self):
        w1, w2 = _ggemm_weights()
        _assert_experts(_export(_cfg(moe_impl="DeepseekGMMMoeBlock"), w1, w2), _expected_experts(w1, w2))


class TestExportUndoesTheSonicOrderExactlyOnce:
    def test_declared_sonic_weights_give_the_same_model(self):
        w1, w2 = _ggemm_weights()
        s1 = convert_expert_weight1(w1, "ggemm", "sonic", hidden_size=H, intermediate_size=I)
        s2 = convert_expert_weight2(w2, "ggemm", "sonic", hidden_size=H, intermediate_size=I)
        cfg = _cfg(moe_impl="SonicGMMMoeBlock", use_native_sonic_layout=True,
                   expert_weight_layout="sonic")
        _assert_experts(_export(cfg, s1, s2), _expected_experts(w1, w2))

    def test_legacy_moe_kernel_marker_still_means_sonic(self):
        w1, w2 = _ggemm_weights()
        s1 = convert_expert_weight1(w1, "ggemm", "sonic", hidden_size=H, intermediate_size=I)
        s2 = convert_expert_weight2(w2, "ggemm", "sonic", hidden_size=H, intermediate_size=I)
        _assert_experts(_export(_cfg(moe_kernel="sonic"), s1, s2), _expected_experts(w1, w2))

    def test_a_wrong_declaration_does_change_the_experts(self):
        # Guards the checks above: sonic and ggemm 2D share their shapes, so an export that
        # permuted unconditionally would still pass a shape-only test.
        w1, w2 = _ggemm_weights()
        cfg = _cfg(moe_impl="SonicGMMMoeBlock", use_native_sonic_layout=True,
                   expert_weight_layout="sonic")
        out = _export(cfg, w1, w2)
        expected = _expected_experts(w1, w2)
        assert set(out) == set(expected)
        assert any(not torch.equal(out[k], expected[k].to(out[k].dtype)) for k in expected)


class TestUndeclaredSonicIsRefusedRatherThanGuessed:
    def test_sonic_impl_with_no_layout_marker_raises(self):
        w1, w2 = _ggemm_weights()
        cfg = _cfg(moe_impl="SonicGMMMoeBlock", use_new_expert_weight_layout=False)
        with pytest.raises(AmbiguousExpertLayoutError, match="expert_weight_layout"):
            _export(cfg, w1, w2)

    def test_three_dim_flag_resolves_without_a_declaration(self):
        # The 3D layout has its own shapes, so the flag alone is evidence enough; only the two
        # 2D layouts are indistinguishable. (Splitting 3D tensors is a separate, later error.)
        cfg = _cfg(moe_impl="SonicGMMMoeBlock", use_new_expert_weight_layout=True)
        assert _DeepseekPerLayerTransformer(cfg).use_sonic_moe_layout is False
