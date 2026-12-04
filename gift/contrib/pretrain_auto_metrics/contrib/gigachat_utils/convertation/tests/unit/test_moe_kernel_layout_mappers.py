"""Tests for MoE expert kernel layout mappers (g_gemm <-> sonic), weights + Adam moments."""
import argparse
import json
from collections import OrderedDict

import pytest
import torch

pytest.importorskip("giga_fsdp", reason="giga_fsdp (contrib/gigafsdp) must be on PYTHONPATH")

import importlib
import sys

_REAL_GIGA_FSDP = importlib.import_module("giga_fsdp")
_REAL_LAYOUT = importlib.import_module("giga_fsdp.moe_expert_layout")


@pytest.fixture(autouse=True)
def _real_giga_fsdp(monkeypatch):
    """Other unit tests replace ``sys.modules['giga_fsdp']`` with a MagicMock and do
    not restore it; the mappers import the layout module lazily, so pin the real one."""
    monkeypatch.setitem(sys.modules, "giga_fsdp", _REAL_GIGA_FSDP)
    monkeypatch.setitem(sys.modules, "giga_fsdp.moe_expert_layout", _REAL_LAYOUT)


E, H, I, N = 4, 16, 6, 5
W1_KEY = "model.layers.1.block_sparse_moe.experts.weight1"
W2_KEY = "model.layers.1.block_sparse_moe.experts.weight2"
SHARED_KEY = "model.layers.1.block_sparse_moe.shared_experts.weight1"
EMBED_KEY = "model.embed_tokens.weight"


# --------------------------------------------------------------------------
# reference forward semantics of the two kernels
# --------------------------------------------------------------------------

def _ggemm_forward(w1, w2, x, h, e):
    """GroupedLlamaMLP (old 2D layout): w1.view(E,H,2I)[e], chunked gate|up; w2.view(E,I,H)[e]."""
    fc1 = x @ w1.view(E, H, 2 * I)[e]
    gate, up = torch.chunk(fc1, 2, dim=-1)
    return gate, up, h @ w2.view(E, I, H)[e]


def _sonic_forward(w1, w2, x, h, e):
    """GroupedSonicMLP: w1.view(E,2I,H).permute(1,2,0) -> (2I,H,E) interleaved rows; w2.view(E,H,I)."""
    w1s = w1.view(E, 2 * I, H).permute(1, 2, 0)
    w2s = w2.view(E, H, I).permute(1, 2, 0)
    fc1 = x @ w1s[:, :, e].T
    return fc1[:, 0::2], fc1[:, 1::2], h @ w2s[:, :, e].T


def _make_checkpoint(moe_impl="DeepseekGMMMoeBlock", with_optimizer=True, new_layout=False,
                     optimizer_name="DecoupledAdamW", extra_state=None):
    torch.manual_seed(0)
    w1 = torch.randn(H, 2 * I * E)
    w2 = torch.randn(I * E, H)
    if new_layout:
        from giga_fsdp.moe_expert_layout import convert_expert_weight1, convert_expert_weight2
        w1 = convert_expert_weight1(w1, "ggemm", "ggemm3d", hidden_size=H, intermediate_size=I)
        w2 = convert_expert_weight2(w2, "ggemm", "ggemm3d", hidden_size=H, intermediate_size=I)
    model = OrderedDict([
        (EMBED_KEY, torch.randn(10, H)),
        (W1_KEY, w1),
        (W2_KEY, w2),
        (W1_KEY + "_ema", w1 * 0.5),
        (SHARED_KEY, torch.randn(H, 2 * I)),
    ])
    content = {
        "model_type": "giga_mix",
        "hidden_size": H,
        "num_routed_experts": E,
        "intermediate_size": I,
        "moe_impl": moe_impl,
    }
    if new_layout:
        content["use_new_expert_weight_layout"] = True
    sd = {"state": {
        "model": model,
        "integrations": {"huggingface": {"model": {"config": {"content": content}}}},
    }}
    if with_optimizer:
        params = [k for k in model if not k.endswith("_ema")]
        state = {}
        for k in params:
            v = model[k]
            state[k] = {"step": torch.tensor(7.0), "exp_avg": v * 2, "exp_avg_sq": v * v}
            if extra_state:
                state[k].update({n: f(v) for n, f in extra_state.items()})
        sd["state"]["optimizers"] = {optimizer_name: {
            "state": state,
            "param_groups": [{"lr": 1e-3, "params": params}],
        }}
    return sd


def _args(skip_optimizer=False, **kw):
    ns = argparse.Namespace(skip_optimizer=skip_optimizer, output_tp_size=1, input_tp_size=1)
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


class TestConverterFunctions:
    def test_ggemm_to_sonic_preserves_forward_math(self):
        from mappers import _convert_w1_ggemm_to_sonic, _convert_w2_ggemm_to_sonic
        torch.manual_seed(1)
        w1, w2 = torch.randn(H, 2 * I * E, dtype=torch.float64), torch.randn(I * E, H, dtype=torch.float64)
        x, h = torch.randn(N, H, dtype=torch.float64), torch.randn(N, I, dtype=torch.float64)
        s1, s2 = _convert_w1_ggemm_to_sonic(w1, E, H, I), _convert_w2_ggemm_to_sonic(w2, E, H, I)
        assert s1.shape == w1.shape and s2.shape == w2.shape
        for e in range(E):
            for a, b in zip(_ggemm_forward(w1, w2, x, h, e), _sonic_forward(s1, s2, x, h, e)):
                torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)

    def test_sonic_to_ggemm_preserves_forward_math_and_round_trip(self):
        from mappers import (_convert_w1_ggemm_to_sonic, _convert_w2_ggemm_to_sonic,
                             _convert_w1_sonic_to_ggemm, _convert_w2_sonic_to_ggemm)
        torch.manual_seed(2)
        s1, s2 = torch.randn(H, 2 * I * E, dtype=torch.float64), torch.randn(I * E, H, dtype=torch.float64)
        x, h = torch.randn(N, H, dtype=torch.float64), torch.randn(N, I, dtype=torch.float64)
        g1, g2 = _convert_w1_sonic_to_ggemm(s1, E, H, I), _convert_w2_sonic_to_ggemm(s2, E, H, I)
        for e in range(E):
            for a, b in zip(_sonic_forward(s1, s2, x, h, e), _ggemm_forward(g1, g2, x, h, e)):
                torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        assert torch.equal(_convert_w1_ggemm_to_sonic(g1, E, H, I), s1)
        assert torch.equal(_convert_w2_ggemm_to_sonic(g2, E, H, I), s2)


class TestMapGgemmToSonic:
    def test_weights_ema_and_adam_moments_follow_same_permutation(self):
        from mappers import map_ggemm_to_sonic, _convert_w1_ggemm_to_sonic, _convert_w2_ggemm_to_sonic
        sd = _make_checkpoint()
        orig = {k: v.clone() for k, v in sd["state"]["model"].items()}

        out = map_ggemm_to_sonic(sd, args=_args(skip_optimizer=False))
        model = out["state"]["model"]
        exp_w1 = _convert_w1_ggemm_to_sonic(orig[W1_KEY], E, H, I)
        exp_w2 = _convert_w2_ggemm_to_sonic(orig[W2_KEY], E, H, I)
        assert torch.equal(model[W1_KEY], exp_w1)
        assert torch.equal(model[W2_KEY], exp_w2)
        assert torch.equal(model[W1_KEY + "_ema"], exp_w1 * 0.5)
        # non-expert tensors untouched
        assert torch.equal(model[SHARED_KEY], orig[SHARED_KEY])
        assert torch.equal(model[EMBED_KEY], orig[EMBED_KEY])

        opt_state = out["state"]["optimizers"]["DecoupledAdamW"]["state"]
        for key in (W1_KEY, W2_KEY):
            assert torch.equal(opt_state[key]["exp_avg"], model[key] * 2)
            assert torch.equal(opt_state[key]["exp_avg_sq"], model[key] * model[key])
            assert opt_state[key]["step"] == 7.0
        assert torch.equal(opt_state[EMBED_KEY]["exp_avg"], orig[EMBED_KEY] * 2)
        assert out["state"]["optimizers"]["DecoupledAdamW"]["param_groups"][0]["params"] == [
            EMBED_KEY, W1_KEY, W2_KEY, SHARED_KEY]

        content = out["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
        assert content["moe_impl"] == "SonicGMMMoeBlock"

    def test_round_trip_restores_weights_moments_and_config(self):
        from mappers import map_ggemm_to_sonic, map_sonic_to_ggemm
        sd = _make_checkpoint()
        orig_model = {k: v.clone() for k, v in sd["state"]["model"].items()}
        orig_opt = {k: {n: t.clone() for n, t in s.items()}
                    for k, s in sd["state"]["optimizers"]["DecoupledAdamW"]["state"].items()}

        out = map_sonic_to_ggemm(map_ggemm_to_sonic(sd, args=_args()), args=_args())
        for k, v in orig_model.items():
            assert torch.equal(out["state"]["model"][k], v), k
        for k, s in orig_opt.items():
            for n, t in s.items():
                assert torch.equal(out["state"]["optimizers"]["DecoupledAdamW"]["state"][k][n], t), (k, n)
        content = out["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
        assert content["moe_impl"] == "DeepseekGMMMoeBlock"

    def test_new_3d_layout_source_gives_2d_sonic_output(self):
        from mappers import map_ggemm_to_sonic, _convert_w1_ggemm_to_sonic, _convert_w2_ggemm_to_sonic
        sd2d = _make_checkpoint()
        sd3d = _make_checkpoint(new_layout=True)
        assert sd3d["state"]["model"][W1_KEY].ndim == 3
        out = map_ggemm_to_sonic(sd3d, args=_args())
        assert torch.equal(out["state"]["model"][W1_KEY],
                           _convert_w1_ggemm_to_sonic(sd2d["state"]["model"][W1_KEY], E, H, I))
        assert torch.equal(out["state"]["model"][W2_KEY],
                           _convert_w2_ggemm_to_sonic(sd2d["state"]["model"][W2_KEY], E, H, I))
        assert torch.equal(out["state"]["optimizers"]["DecoupledAdamW"]["state"][W1_KEY]["exp_avg"],
                           out["state"]["model"][W1_KEY] * 2)
        content = out["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
        assert content["use_new_expert_weight_layout"] is False
        assert content["moe_impl"] == "SonicGMMMoeBlock"

    def test_skip_optimizer_drops_optimizer_state(self):
        from mappers import map_ggemm_to_sonic
        out = map_ggemm_to_sonic(_make_checkpoint(), args=_args(skip_optimizer=True))
        assert "optimizers" not in out["state"]

    def test_no_args_defaults_to_skip_optimizer(self):
        from mappers import map_ggemm_to_sonic
        out = map_ggemm_to_sonic(_make_checkpoint(), args=None)
        assert "optimizers" not in out["state"]
        assert out["state"]["integrations"]["huggingface"]["model"]["config"]["content"]["moe_impl"] == "SonicGMMMoeBlock"

    def test_non_adam_optimizer_state_is_rejected(self):
        from mappers import map_ggemm_to_sonic
        sd = _make_checkpoint(optimizer_name="SGD", extra_state={"momentum_buffer": lambda v: v * 3})
        for state in sd["state"]["optimizers"]["SGD"]["state"].values():
            state.pop("exp_avg")
            state.pop("exp_avg_sq")
        with pytest.raises(NotImplementedError, match="Adam"):
            map_ggemm_to_sonic(sd, args=_args())

    def test_legacy_muon_optimizer_requires_dropping_state(self):
        from mappers import map_ggemm_to_sonic
        sd = _make_checkpoint(optimizer_name="Muon", extra_state={"momentum_buffer": lambda v: v * 3})
        with pytest.raises(ValueError, match="Legacy Muon checkpoint"):
            map_ggemm_to_sonic(sd, args=_args())

    def test_muon_with_manifest_cannot_convert_to_sonic(self):
        from mappers import map_ggemm_to_sonic
        sd = _make_checkpoint(optimizer_name="Muon")
        sd["state"]["optimizers"]["Muon"]["muon_meta"] = {
            "manifest": {"version": 1, "settings": {"use_normuon": False}, "groups": []}
        }
        with pytest.raises(ValueError, match="only ggemm <-> ggemm3d"):
            map_ggemm_to_sonic(sd, args=_args())

    def test_direction_mismatching_checkpoint_config_is_refused_unless_overridden(self):
        from mappers import map_ggemm_to_sonic
        sd = _make_checkpoint(moe_impl="SonicGMMMoeBlock")
        with pytest.raises(ValueError, match="already in the target layout"):
            map_ggemm_to_sonic(sd, args=_args())
        out = map_ggemm_to_sonic(_make_checkpoint(moe_impl="SonicGMMMoeBlock"),
                                 args=_args(skip_moe_impl_check=True))
        assert out["state"]["integrations"]["huggingface"]["model"]["config"]["content"]["moe_impl"] == "SonicGMMMoeBlock"

    def test_scmoe_source_is_ggemm_family(self):
        from mappers import map_ggemm_to_sonic, map_sonic_to_ggemm
        out = map_ggemm_to_sonic(_make_checkpoint(moe_impl="ScMoEBlock"), args=_args())
        assert out["state"]["integrations"]["huggingface"]["model"]["config"]["content"]["moe_impl"] == "SonicGMMMoeBlock"
        # back to ggemm: an unknown target impl defaults to DeepseekGMMMoeBlock
        back = map_sonic_to_ggemm(out, args=_args())
        assert back["state"]["integrations"]["huggingface"]["model"]["config"]["content"]["moe_impl"] == "DeepseekGMMMoeBlock"

    def test_gigafsdp_shards_are_rejected(self):
        from mappers import map_ggemm_to_sonic
        sd = _make_checkpoint(with_optimizer=False)
        sd["state"]["model"] = OrderedDict([
            ("model.meta", {"fsdp_group_size": 2}),
            ("model._module.model.layers.1.block_sparse_moe.flatten", torch.randn(100)),
        ])
        with pytest.raises(ValueError, match="map_gigafsdp_to_fsdp"):
            map_ggemm_to_sonic(sd, args=_args())

    def test_lora_base_layer_weights_are_converted(self):
        from mappers import map_ggemm_to_sonic, _convert_w1_ggemm_to_sonic
        sd = _make_checkpoint(with_optimizer=False)
        base_key = "model.layers.1.block_sparse_moe.experts.base_layer.weight1"
        w = torch.randn(H, 2 * I * E)
        sd["state"]["model"][base_key] = w.clone()
        out = map_ggemm_to_sonic(sd, args=_args())
        assert torch.equal(out["state"]["model"][base_key], _convert_w1_ggemm_to_sonic(w, E, H, I))


class TestSafetensorMoeConversion:
    def test_end_to_end_directory_conversion(self, temp_dir):
        from safetensors.torch import save_file, load_file
        from mappers import map_safetensor_ggemm_to_sonic, _convert_w1_ggemm_to_sonic, _convert_w2_ggemm_to_sonic

        src = temp_dir / "ggemm"
        dst = temp_dir / "sonic"
        (src / "rank00").mkdir(parents=True)
        torch.manual_seed(3)
        w1, w2 = torch.randn(H, 2 * I * E), torch.randn(I * E, H)
        other = torch.randn(H, 2 * I)
        save_file({W1_KEY: w1, SHARED_KEY: other}, str(src / "rank00" / "model-00001.safetensors"))
        save_file({W2_KEY: w2}, str(src / "rank00" / "model-00002.safetensors"))
        config = {"model_type": "giga_mix", "hidden_size": H, "num_routed_experts": E,
                  "intermediate_size": I, "moe_impl": "DeepseekGMMMoeBlock"}
        (src / "config.json").write_text(json.dumps(config))
        torch.save({"state": {"integrations": {"huggingface": {"model": {"config": {"content": dict(config)}}}}}},
                   src / "composer_state.pt")
        (src / "tokenizer.json").write_text("{}")

        map_safetensor_ggemm_to_sonic(str(src), args=_args(output_checkpoint_path=str(dst)))

        t1 = load_file(str(dst / "rank00" / "model-00001.safetensors"))
        t2 = load_file(str(dst / "rank00" / "model-00002.safetensors"))
        assert torch.equal(t1[W1_KEY], _convert_w1_ggemm_to_sonic(w1, E, H, I))
        assert torch.equal(t1[SHARED_KEY], other)
        assert torch.equal(t2[W2_KEY], _convert_w2_ggemm_to_sonic(w2, E, H, I))
        assert (dst / "tokenizer.json").exists()
        assert json.loads((dst / "config.json").read_text())["moe_impl"] == "SonicGMMMoeBlock"
        composer = torch.load(dst / "composer_state.pt", weights_only=False)
        assert composer["state"]["integrations"]["huggingface"]["model"]["config"]["content"]["moe_impl"] == "SonicGMMMoeBlock"

    def test_round_trip_through_safetensors(self, temp_dir):
        from safetensors.torch import save_file, load_file
        from mappers import map_safetensor_ggemm_to_sonic, map_safetensor_sonic_to_ggemm

        src, mid, dst = temp_dir / "a", temp_dir / "b", temp_dir / "c"
        src.mkdir()
        w1, w2 = torch.randn(H, 2 * I * E), torch.randn(I * E, H)
        save_file({W1_KEY: w1, W2_KEY: w2}, str(src / "model.safetensors"))
        (src / "config.json").write_text(json.dumps(
            {"hidden_size": H, "intermediate_size": I, "moe_impl": "DeepseekGMMMoeBlock"}))
        map_safetensor_ggemm_to_sonic(str(src), args=_args(output_checkpoint_path=str(mid)))
        map_safetensor_sonic_to_ggemm(str(mid), args=_args(output_checkpoint_path=str(dst)))
        t = load_file(str(dst / "model.safetensors"))
        assert torch.equal(t[W1_KEY], w1) and torch.equal(t[W2_KEY], w2)
        assert json.loads((dst / "config.json").read_text())["moe_impl"] == "DeepseekGMMMoeBlock"


class TestNormalizeOptimizerStatesSkipsStep:
    """`map_gigafsdp_to_fsdp` with skip_optimizer=False crashed on the 0-dim Adam `step`."""

    def test_step_scalar_is_left_alone(self):
        from mappers import _normalize_single_shard_moe_expert_optimizer_states
        w1_3d = torch.randn(E, 2 * I, H)  # new-layout moment -> normalized to 2D
        w2_3d = torch.randn(E, H, I)
        opt_state = {
            W1_KEY: {"step": torch.tensor(5.0), "exp_avg": w1_3d.clone(), "exp_avg_sq": w1_3d.clone()},
            W2_KEY: {"step": torch.tensor(5.0), "exp_avg": w2_3d.clone(), "exp_avg_sq": w2_3d.clone()},
        }
        cfg = {"hidden_size": H, "num_routed_experts": E, "use_new_expert_weight_layout": True}
        _normalize_single_shard_moe_expert_optimizer_states(opt_state, cfg)
        assert opt_state[W1_KEY]["step"] == 5.0 and opt_state[W1_KEY]["step"].ndim == 0
        assert opt_state[W1_KEY]["exp_avg"].shape == (H, 2 * I * E)
        assert opt_state[W2_KEY]["exp_avg_sq"].shape == (I * E, H)


class TestGgemmTo3d:
    """2D grouped-GEMM -> 3D (the layout SonicGMMMoeBlock uses by default): same math, flags rewritten."""

    def test_monolith_forward_math_and_config(self):
        from convertation.mappers import map_ggemm_to_ggemm3d
        sd = _make_checkpoint()
        w1, w2 = sd["state"]["model"][W1_KEY].clone(), sd["state"]["model"][W2_KEY].clone()
        x = torch.randn(3, H)
        out = map_ggemm_to_ggemm3d(sd, args=_args(skip_optimizer=False))
        m = out["state"]["model"]
        assert m[W1_KEY].shape == (E, 2 * I, H) and m[W2_KEY].shape == (E, H, I)
        from giga_fsdp.moe_expert_layout import convert_expert_weight1, convert_expert_weight2
        assert torch.equal(m[W1_KEY], convert_expert_weight1(w1, "ggemm", "ggemm3d", hidden_size=H, intermediate_size=I))
        assert torch.equal(m[W2_KEY], convert_expert_weight2(w2, "ggemm", "ggemm3d", hidden_size=H, intermediate_size=I))
        # weight2 in 3D is memory (E, H, I) == the sonic weight2, weight1 keeps [gate; up] chunks
        assert torch.equal(m[W2_KEY].reshape(I * E, H), convert_expert_weight2(w2, "ggemm", "sonic", hidden_size=H, intermediate_size=I))
        opt = out["state"]["optimizers"]["DecoupledAdamW"]["state"][W1_KEY]
        assert opt["exp_avg"].shape == (E, 2 * I, H) and torch.equal(opt["exp_avg"], 2 * m[W1_KEY])
        content = out["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
        assert content["moe_impl"] == "DeepseekGMMMoeBlock" and content["use_new_expert_weight_layout"] is True
        assert "use_native_sonic_layout" not in content
        with pytest.raises(ValueError, match="already in the ggemm3d layout"):
            map_ggemm_to_ggemm3d(out, args=_args())

    def test_sharded_updates_meta_shapes(self):
        from convertation.mappers import _convert_gigafsdp_shards_expert_kernel
        shards, full, meta = _make_gigafsdp_shards()
        _convert_gigafsdp_shards_expert_kernel(shards, "ggemm_to_ggemm3d", _args(skip_optimizer=False))
        shapes = shards[0]["state"]["model"]["model.meta"]["main_parameter_orig_shapes"][1]
        assert shapes[0] == [E, 2 * I, H] and shapes[1] == [E, H, I]
        content = shards[0]["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
        assert content["use_new_expert_weight_layout"] is True and content["moe_impl"] == "DeepseekGMMMoeBlock"
        # loads straight into a default-layout SonicGMMMoeBlock: same family, nothing to convert
        from giga_fsdp.moe_expert_layout import config_expert_family, plan_expert_kernel_conversion
        assert config_expert_family(content) == "ggemm"
        assert plan_expert_kernel_conversion(content["moe_impl"], "SonicGMMMoeBlock", ckpt_use_new_expert_weight_layout=True,
                                             model_use_new_expert_weight_layout=True) is None

    def test_ggemm_to_sonic_marks_native_layout(self):
        from convertation.mappers import map_ggemm_to_sonic, map_sonic_to_ggemm
        out = map_ggemm_to_sonic(_make_checkpoint(new_layout=True), args=_args())
        content = out["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
        assert content["moe_impl"] == "SonicGMMMoeBlock" and content["use_native_sonic_layout"] is True
        assert content["use_new_expert_weight_layout"] is False
        back = map_sonic_to_ggemm(out, args=_args(use_new_expert_weight_layout=True))
        content = back["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
        assert content["moe_impl"] == "DeepseekGMMMoeBlock" and "use_native_sonic_layout" not in content


def _make_gigafsdp_shards(n_ranks=4, moe_impl="DeepseekGMMMoeBlock", with_optimizer=True, with_ema=True, muon=False):
    """Synthetic gigafsdp shard set: one dense layer + one MoE layer, flat per-rank shards."""
    torch.manual_seed(5)
    layers = {
        "_module.model.layers.0.self_attn.flatten": (["model.layers.0.self_attn.q_proj.weight"], [[H, H]]),
        "_module.model.layers.1.block_sparse_moe.flatten": (
            ["model.layers.1.block_sparse_moe.experts.weight1", "model.layers.1.block_sparse_moe.experts.weight2",
             "model.layers.1.block_sparse_moe.gate.weight"],
            [[H, 2 * I * E], [I * E, H], [E, H]]),
    }
    meta = {"main_shards_fqns": [], "main_shards_numels": [], "main_parameter_orig_shapes": [],
            "main_parameter_shard_bounaries": [], "param_name_to_layer_name": {},
            "optimizer_state_idx_to_layer_name": {}, "fsdp_group_size": n_ranks}
    full = {}
    for idx, (layer, (fqns, shapes)) in enumerate(layers.items()):
        numels = [int(torch.Size(s).numel()) for s in shapes]
        meta["main_shards_fqns"].append(fqns)
        meta["main_shards_numels"].append(numels)
        meta["main_parameter_orig_shapes"].append([list(s) for s in shapes])
        total = sum(numels)
        pad = (-total) % n_ranks
        meta["main_parameter_shard_bounaries"].append((total + pad) // n_ranks)
        for f in fqns:
            meta["param_name_to_layer_name"][f] = layer
        meta["optimizer_state_idx_to_layer_name"][idx] = layer
        full[layer] = torch.cat([torch.randn(n) for n in numels] + [torch.zeros(pad)])
    content = {"model_type": "giga_mix", "hidden_size": H, "num_routed_experts": E, "intermediate_size": I,
               "moe_impl": moe_impl}
    shards = []
    for r in range(n_ranks):
        model = OrderedDict([("model.meta", meta)])
        opt_state = {}
        for idx, (layer, flat) in enumerate(full.items()):
            part = torch.chunk(flat, n_ranks)[r].clone()
            model[f"model.{layer}"] = part
            if with_ema:
                model[f"model.{layer}_ema"] = part * 0.5
            opt_state[idx] = {"step": torch.tensor(3.0), "exp_avg": part * 2, "exp_avg_sq": part * part}
            if muon:
                opt_state[idx]["muon_ea"] = part * 3
                opt_state[idx]["muon_eas"] = torch.arange(float(2 * E * H)) if "moe" in layer else torch.zeros(0)
        sd = {"state": {"model": model,
                        "integrations": {"huggingface": {"model": {"config": {"content": dict(content)}}}},
                        "metadata": {"hashing_method": "crc32", "parameter_hashes": {}, "optimizers_hashes": {}}}}
        if with_optimizer:
            name = "Muon" if muon else "DecoupledAdamW"
            sd["state"]["optimizers"] = {name: {"state": opt_state, "param_groups": [{"params": list(opt_state)}]}}
            if muon:
                sd["state"]["optimizers"][name]["muon_meta"] = {
                    "params_fqns": [list(f) for f, _ in layers.values()],
                    "params_shapes": [[tuple(x) for x in shp] for _, shp in layers.values()]}
        shards.append(sd)
    return shards, full, meta


def _unshard(shards, key):
    return torch.cat([sd["state"]["model"][key] for sd in shards])


class TestGigafsdpShardedMappers:
    def test_expert_layer_permuted_in_shards_with_ema_and_adam(self):
        from mappers import _convert_gigafsdp_shards_expert_kernel, _convert_w1_ggemm_to_sonic, _convert_w2_ggemm_to_sonic
        shards, full, meta = _make_gigafsdp_shards()
        moe = "_module.model.layers.1.block_sparse_moe.flatten"
        n1, n2 = H * 2 * I * E, I * E * H
        orig = full[moe].clone()
        exp = orig.clone()
        exp[:n1] = _convert_w1_ggemm_to_sonic(orig[:n1].view(H, 2 * I * E), E, H, I).flatten()
        exp[n1:n1 + n2] = _convert_w2_ggemm_to_sonic(orig[n1:n1 + n2].view(I * E, H), E, H, I).flatten()

        _convert_gigafsdp_shards_expert_kernel(shards, "ggemm_to_sonic", _args(skip_optimizer=False))

        assert torch.equal(_unshard(shards, f"model.{moe}"), exp)
        assert torch.equal(_unshard(shards, f"model.{moe}_ema"), exp * 0.5)
        assert not torch.equal(exp, orig)
        dense = "_module.model.layers.0.self_attn.flatten"
        assert torch.equal(_unshard(shards, f"model.{dense}"), full[dense])
        st = [sd["state"]["optimizers"]["DecoupledAdamW"]["state"] for sd in shards]
        assert torch.equal(torch.cat([s[1]["exp_avg"] for s in st]), exp * 2)
        assert torch.equal(torch.cat([s[1]["exp_avg_sq"] for s in st]), exp * exp)
        assert torch.equal(torch.cat([s[0]["exp_avg"] for s in st]), full[dense] * 2)
        assert all(s[1]["step"] == 3.0 for s in st)
        for sd in shards:
            content = sd["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
            assert content["moe_impl"] == "SonicGMMMoeBlock"
            assert set(sd["state"]["metadata"]["parameter_hashes"]) >= {f"model.{moe}", f"model.{dense}"}
        # shard sizes untouched
        assert all(sd["state"]["model"][f"model.{moe}"].numel() == meta["main_parameter_shard_bounaries"][1] for sd in shards)

    def test_round_trip_and_skip_optimizer(self):
        from mappers import _convert_gigafsdp_shards_expert_kernel
        shards, full, _ = _make_gigafsdp_shards()
        _convert_gigafsdp_shards_expert_kernel(shards, "ggemm_to_sonic", _args(skip_optimizer=False))
        _convert_gigafsdp_shards_expert_kernel(shards, "sonic_to_ggemm", _args(skip_optimizer=False))
        for layer, flat in full.items():
            assert torch.equal(_unshard(shards, f"model.{layer}"), flat)
            assert torch.equal(torch.cat([sd["state"]["optimizers"]["DecoupledAdamW"]["state"][1 if "moe" in layer else 0]["exp_avg"] for sd in shards]),
                               flat * 2)
        shards, _, _ = _make_gigafsdp_shards()
        _convert_gigafsdp_shards_expert_kernel(shards, "ggemm_to_sonic", _args(skip_optimizer=True))
        assert all("optimizers" not in sd["state"] for sd in shards)

    def test_3d_layout_source_updates_meta_shapes(self):
        from mappers import _convert_gigafsdp_shards_expert_kernel
        from giga_fsdp.moe_expert_layout import convert_expert_weight1, convert_expert_weight2
        shards, full, meta = _make_gigafsdp_shards(with_optimizer=False, with_ema=False)
        moe = "_module.model.layers.1.block_sparse_moe.flatten"
        n1, n2 = H * 2 * I * E, I * E * H
        # rewrite the MoE layer into the 3D layout (same flat numel)
        flat = full[moe].clone()
        w1 = convert_expert_weight1(flat[:n1].view(H, 2 * I * E), "ggemm", "ggemm3d", hidden_size=H, intermediate_size=I)
        w2 = convert_expert_weight2(flat[n1:n1 + n2].view(I * E, H), "ggemm", "ggemm3d", hidden_size=H, intermediate_size=I)
        flat3d = torch.cat([w1.flatten(), w2.flatten(), flat[n1 + n2:]])
        for r, sd in enumerate(shards):
            sd["state"]["model"][f"model.{moe}"] = torch.chunk(flat3d, len(shards))[r].clone()
            sd["state"]["integrations"]["huggingface"]["model"]["config"]["content"]["use_new_expert_weight_layout"] = True
        meta["main_parameter_orig_shapes"][1][:2] = [[E, 2 * I, H], [E, H, I]]

        _convert_gigafsdp_shards_expert_kernel(shards, "ggemm_to_sonic", _args())
        exp = full[moe].clone()
        exp[:n1] = convert_expert_weight1(full[moe][:n1].view(H, 2 * I * E), "ggemm", "sonic", hidden_size=H, intermediate_size=I).flatten()
        exp[n1:n1 + n2] = convert_expert_weight2(full[moe][n1:n1 + n2].view(I * E, H), "ggemm", "sonic", hidden_size=H, intermediate_size=I).flatten()
        assert torch.equal(_unshard(shards, f"model.{moe}"), exp)
        for sd in shards:
            m = sd["state"]["model"]["model.meta"]
            assert m["main_parameter_orig_shapes"][1][:2] == [[H, 2 * I * E], [I * E, H]]
            content = sd["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
            assert content["use_new_expert_weight_layout"] is False and content["moe_impl"] == "SonicGMMMoeBlock"

    def test_directory_mapper_writes_rank_dirs(self, temp_dir):
        import dill
        from mappers import map_gigafsdp_ggemm_to_sonic
        shards, full, _ = _make_gigafsdp_shards(n_ranks=2)
        src = temp_dir / "ckpt"
        for ep in range(2):
            d = src / f"ep0-ba1-tp_rank0-ep_rank{ep}"
            d.mkdir(parents=True)
            for r, sd in enumerate(shards):  # with EP the shard files carry the global fsdp rank
                torch.save(sd, d / f"__{2 * r + ep}_0.distcp", pickle_module=dill)
        (src / "artifacts" / "tokenizer").mkdir(parents=True)
        (src / "artifacts" / "tokenizer" / "tokenizer.json").write_text("{}")
        dst = temp_dir / "out"
        map_gigafsdp_ggemm_to_sonic(str(src), args=_args(skip_optimizer=False, output_checkpoint_path=str(dst)))
        for ep in range(2):
            files = sorted((dst / f"ep0-ba1-tp_rank0-ep_rank{ep}").glob("*.distcp"))
            assert [f.name for f in files] == [f"__{ep}_0.distcp", f"__{2 + ep}_0.distcp"]
            out = [torch.load(f, weights_only=False, pickle_module=dill) for f in files]
            assert out[0]["state"]["integrations"]["huggingface"]["model"]["config"]["content"]["moe_impl"] == "SonicGMMMoeBlock"
            assert "optimizers" in out[0]["state"]
            moe = "model._module.model.layers.1.block_sparse_moe.flatten"
            assert not torch.equal(_unshard(out, moe), full["_module.model.layers.1.block_sparse_moe.flatten"])
        assert (dst / "artifacts" / "tokenizer" / "tokenizer.json").exists()


class TestNewLayoutTarget:
    def test_sonic_to_ggemm_can_write_3d_layout(self):
        from mappers import map_ggemm_to_sonic, map_sonic_to_ggemm
        from giga_fsdp.moe_expert_layout import convert_expert_weight1, convert_expert_weight2
        sd2d = _make_checkpoint()
        w1, w2 = sd2d["state"]["model"][W1_KEY].clone(), sd2d["state"]["model"][W2_KEY].clone()
        out = map_sonic_to_ggemm(map_ggemm_to_sonic(sd2d, args=_args()),
                                 args=_args(use_new_expert_weight_layout=True))
        model = out["state"]["model"]
        assert torch.equal(model[W1_KEY], convert_expert_weight1(w1, "ggemm", "ggemm3d", hidden_size=H, intermediate_size=I))
        assert torch.equal(model[W2_KEY], convert_expert_weight2(w2, "ggemm", "ggemm3d", hidden_size=H, intermediate_size=I))
        assert torch.equal(out["state"]["optimizers"]["DecoupledAdamW"]["state"][W1_KEY]["exp_avg"], model[W1_KEY] * 2)
        content = out["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
        assert content["use_new_expert_weight_layout"] is True and content["moe_impl"] == "DeepseekGMMMoeBlock"

    def test_sharded_sonic_to_3d_updates_meta(self):
        from mappers import _convert_gigafsdp_shards_expert_kernel
        shards, full, meta = _make_gigafsdp_shards(with_optimizer=False, with_ema=False)
        _convert_gigafsdp_shards_expert_kernel(shards, "ggemm_to_sonic", _args())
        _convert_gigafsdp_shards_expert_kernel(shards, "sonic_to_ggemm", _args(use_new_expert_weight_layout=True))
        m = shards[0]["state"]["model"]["model.meta"]
        assert m["main_parameter_orig_shapes"][1][:2] == [[E, 2 * I, H], [E, H, I]]
        content = shards[0]["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
        assert content["use_new_expert_weight_layout"] is True
        # back to 2D reproduces the original flat layer
        _convert_gigafsdp_shards_expert_kernel(shards, "ggemm_to_sonic", _args())
        _convert_gigafsdp_shards_expert_kernel(shards, "sonic_to_ggemm", _args())
        moe = "_module.model.layers.1.block_sparse_moe.flatten"
        assert torch.equal(_unshard(shards, f"model.{moe}"), full[moe])


class TestMuonShards:
    def test_muon_momentum_follows_weights_normuon_kept_meta_updated(self):
        from convertation.mappers import _convert_gigafsdp_shards_expert_kernel
        from giga_fsdp.moe_expert_layout import convert_expert_weight1
        shards, full, meta = _make_gigafsdp_shards(muon=True)
        for sd in shards:
            opt = sd["state"]["optimizers"]["Muon"]
            chunks = []
            for fqns, shapes in zip(meta["main_shards_fqns"], meta["main_parameter_orig_shapes"]):
                chunks.append([{
                    "fqn": name, "shape": shape, "kind": "muon",
                    "decomposition": ([0, [[H, 2 * I]] * E] if name.endswith("experts.weight1") else
                                      [0, [[I, H]] * E] if name.endswith("experts.weight2") else None),
                } for name, shape in zip(fqns, shapes)])
            opt["muon_meta"]["manifest"] = {
                "version": 1, "settings": {"use_normuon": True, "normuon_row_only": False}, "groups": [chunks],
            }
        layer = "_module.model.layers.1.block_sparse_moe.flatten"
        before = _unshard(shards, "model." + layer).clone()
        eas_before = torch.cat([sd["state"]["optimizers"]["Muon"]["state"][1]["muon_eas"] for sd in shards]).clone()
        _convert_gigafsdp_shards_expert_kernel(shards, "ggemm_to_ggemm3d", _args(skip_optimizer=False))
        after = _unshard(shards, "model." + layer)
        ea = torch.cat([sd["state"]["optimizers"]["Muon"]["state"][1]["muon_ea"] for sd in shards])
        n1 = H * 2 * I * E
        assert torch.equal(ea[:n1], 3 * after[:n1])  # momentum permuted exactly like weight1
        assert torch.equal(after[:n1].view(E, 2 * I, H), convert_expert_weight1(before[:n1].view(H, 2 * I * E), "ggemm", "ggemm3d", hidden_size=H, intermediate_size=I))
        assert torch.equal(torch.cat([sd["state"]["optimizers"]["Muon"]["state"][1]["muon_eas"] for sd in shards]), eas_before)
        mm = shards[0]["state"]["optimizers"]["Muon"]["muon_meta"]
        assert tuple(mm["params_shapes"][1][0]) == (E, 2 * I, H) and tuple(mm["params_shapes"][1][1]) == (E, H, I)
        assert tuple(mm["params_shapes"][0][0]) == (H, H)


    def test_legacy_muon_checkpoint_requires_dropping_optimizer(self):
        from convertation.mappers import _convert_gigafsdp_shards_expert_kernel
        shards, _, _ = _make_gigafsdp_shards(muon=True)
        with pytest.raises(ValueError, match="Legacy Muon checkpoint"):
            _convert_gigafsdp_shards_expert_kernel(shards, "ggemm_to_ggemm3d", _args())
        _convert_gigafsdp_shards_expert_kernel(shards, "ggemm_to_ggemm3d", _args(skip_optimizer=True))
        assert all("optimizers" not in sd["state"] for sd in shards)
