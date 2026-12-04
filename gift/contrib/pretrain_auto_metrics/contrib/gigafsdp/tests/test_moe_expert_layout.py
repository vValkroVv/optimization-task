"""CPU tests for the MoE expert kernel layout conversion (ggemm <-> sonic):
core permutations, Adam-moment conversion, monolith loader hook, safetensors
``get_slice`` hook and the composer load-time guard.  No GPU required.
"""
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from giga_fsdp.moe_expert_layout import (
    GGEMM, GGEMM3D, SONIC, EXPERT_WEIGHT_LAYOUTS, LAYOUT_KEY,
    AmbiguousExpertLayoutError,
    convert_expert_weight1, convert_expert_weight2,
    convert_expert_optimizer_states, convert_monolith_state_for_expert_kernel,
    config_expert_weight_layout, expert_kernel_family, expert_weight_index,
    plan_expert_kernel_conversion, moe_impl_from_hf_config_content,
    resolve_expert_weight_layout,
)

E, H, I, N = 4, 16, 6, 5
W1_KEY = "model.layers.1.block_sparse_moe.experts.weight1"
W2_KEY = "model.layers.1.block_sparse_moe.experts.weight2"
KW = dict(hidden_size=H, intermediate_size=I)


def _ggemm_forward(w1, w2, x, h, e):
    fc1 = x @ w1.view(E, H, 2 * I)[e]
    gate, up = torch.chunk(fc1, 2, dim=-1)
    return gate, up, h @ w2.view(E, I, H)[e]


def _ggemm3d_forward(w1, w2, x, h, e):
    """GroupedLlamaMLP with use_new_expert_weight_layout (gmm trans_b=True)."""
    fc1 = x @ w1[e].T
    gate, up = torch.chunk(fc1, 2, dim=-1)
    return gate, up, h @ w2[e].T


def _sonic_forward(w1, w2, x, h, e):
    """Kernel contract: w1 (2I, H, E) interleaved rows, w2 (H, I, E)."""
    w1s = w1.view(E, 2 * I, H).permute(1, 2, 0)
    w2s = w2.view(E, H, I).permute(1, 2, 0)
    fc1 = x @ w1s[:, :, e].T
    return fc1[:, 0::2], fc1[:, 1::2], h @ w2s[:, :, e].T


FORWARDS = {GGEMM: _ggemm_forward, GGEMM3D: _ggemm3d_forward, SONIC: _sonic_forward}


@pytest.fixture
def weights():
    torch.manual_seed(0)
    return (torch.randn(H, 2 * I * E, dtype=torch.float64),
            torch.randn(I * E, H, dtype=torch.float64),
            torch.randn(N, H, dtype=torch.float64),
            torch.randn(N, I, dtype=torch.float64))


class TestCorePermutations:
    @pytest.mark.parametrize("src", EXPERT_WEIGHT_LAYOUTS)
    @pytest.mark.parametrize("dst", EXPERT_WEIGHT_LAYOUTS)
    def test_forward_math_is_preserved(self, weights, src, dst):
        w1g, w2g, x, h = weights
        a1 = convert_expert_weight1(w1g, GGEMM, src, **KW)
        a2 = convert_expert_weight2(w2g, GGEMM, src, **KW)
        b1 = convert_expert_weight1(a1, src, dst, **KW)
        b2 = convert_expert_weight2(a2, src, dst, **KW)
        for e in range(E):
            for p, q in zip(FORWARDS[src](a1, a2, x, h, e), FORWARDS[dst](b1, b2, x, h, e)):
                assert torch.equal(p, q)
        # exact inverse
        assert torch.equal(convert_expert_weight1(b1, dst, src, **KW), a1)
        assert torch.equal(convert_expert_weight2(b2, dst, src, **KW), a2)

    def test_shapes(self, weights):
        w1g, w2g, _, _ = weights
        assert convert_expert_weight1(w1g, GGEMM, SONIC, **KW).shape == (H, 2 * I * E)
        assert convert_expert_weight2(w2g, GGEMM, SONIC, **KW).shape == (I * E, H)
        assert convert_expert_weight1(w1g, GGEMM, GGEMM3D, **KW).shape == (E, 2 * I, H)
        assert convert_expert_weight2(w2g, GGEMM, GGEMM3D, **KW).shape == (E, H, I)
        assert convert_expert_weight1(w1g, GGEMM, SONIC, **KW).is_contiguous()

    def test_3d_layout_matches_get_slice_transpose(self, weights):
        # utils_checkpoint.get_slice: old->new is reshape(E, H, 2I).mT / reshape(E, I, H).mT
        w1g, w2g, _, _ = weights
        assert torch.equal(convert_expert_weight1(w1g, GGEMM, GGEMM3D, **KW), w1g.reshape(E, H, 2 * I).mT.contiguous())
        assert torch.equal(convert_expert_weight2(w2g, GGEMM, GGEMM3D, **KW), w2g.reshape(E, I, H).mT.contiguous())

    def test_same_layout_is_identity(self, weights):
        w1g, _, _, _ = weights
        assert convert_expert_weight1(w1g, GGEMM, GGEMM, **KW) is w1g

    def test_bad_dims_raise(self, weights):
        w1g, _, _, _ = weights
        with pytest.raises(ValueError):
            convert_expert_weight1(w1g, GGEMM, SONIC, hidden_size=H, intermediate_size=I + 1)
        with pytest.raises(ValueError):
            convert_expert_weight1(w1g, "foo", SONIC, **KW)


class TestKernelFamilyAndFqns:
    def test_family(self):
        assert expert_kernel_family("DeepseekGMMMoeBlock") == GGEMM
        assert expert_kernel_family("ScMoEBlock") == GGEMM
        assert expert_kernel_family("SonicGMMMoeBlock", use_native_sonic_layout=True) == SONIC
        assert expert_kernel_family(None) is None

    def test_plan(self):
        native = dict(model_use_native_sonic_layout=True)
        assert plan_expert_kernel_conversion("DeepseekGMMMoeBlock", "SonicGMMMoeBlock", **native) == (GGEMM, SONIC)
        assert plan_expert_kernel_conversion("SonicGMMMoeBlock", "ScMoEBlock",
                                             ckpt_use_native_sonic_layout=True) == (SONIC, GGEMM)
        assert plan_expert_kernel_conversion("SonicGMMMoeBlock", "DeepseekGMMMoeBlock",
                                             ckpt_use_native_sonic_layout=True,
                                             model_use_new_expert_weight_layout=True) == (SONIC, GGEMM3D)
        assert plan_expert_kernel_conversion("DeepseekGMMMoeBlock", "ScMoEBlock") is None
        assert plan_expert_kernel_conversion(None, "SonicGMMMoeBlock", **native) is None

    def test_fqn_predicates(self):
        assert expert_weight_index("model.layers.1.block_sparse_moe.experts.weight1") == 1
        assert expert_weight_index("model.layers.1.block_sparse_moe.experts.weight2_ema") == 2
        assert expert_weight_index("model.layers.1.block_sparse_moe.experts.base_layer.weight1") == 1
        assert expert_weight_index("model.layers.1.block_sparse_moe.shared_experts.weight1") is None
        assert expert_weight_index("model.layers.1.block_sparse_moe.experts.lora_A.weight") is None
        assert expert_weight_index("weight1") is None

    def test_nested_configs(self):
        assert moe_impl_from_hf_config_content({"moe_impl": "SonicGMMMoeBlock"}) == "SonicGMMMoeBlock"
        assert moe_impl_from_hf_config_content(
            {"model_type": "gigaomni", "language_model": {"moe_impl": "ScMoEBlock"}}) == "ScMoEBlock"
        assert moe_impl_from_hf_config_content(
            {"model_type": "giga_tts", "llm_config": {"config": {"moe_impl": "DeepseekGMMMoeBlock"}}}) == "DeepseekGMMMoeBlock"
        assert moe_impl_from_hf_config_content({"hidden_size": 8}) is None
        assert moe_impl_from_hf_config_content(None) is None


def _monolith(moe_impl="DeepseekGMMMoeBlock"):
    torch.manual_seed(1)
    w1, w2 = torch.randn(H, 2 * I * E), torch.randn(I * E, H)
    model = OrderedDict([("model.embed.weight", torch.randn(3, H)), (W1_KEY, w1), (W2_KEY, w2),
                         (W1_KEY + "_ema", w1 * 0.5)])
    opt = {"DecoupledAdamW": {"state": {
        k: {"step": torch.tensor(3.0), "exp_avg": v * 2, "exp_avg_sq": v * v}
        for k, v in model.items() if not k.endswith("_ema")},
        "param_groups": [{"params": [k for k in model if not k.endswith("_ema")]}]}}
    content = {"model_type": "giga_mix", "hidden_size": H, "num_routed_experts": E, "intermediate_size": I, "moe_impl": moe_impl}
    mono_sd = {"state": {"integrations": {"huggingface": {"model": {"config": {"content": content}}}}}}
    return mono_sd, model, opt


class TestOptimizerAndMonolith:
    def test_adam_moments_follow_weights(self):
        _, model, opt = _monolith()
        orig = {k: v.clone() for k, v in model.items()}
        wk, ok = convert_monolith_state_for_expert_kernel(model, opt, GGEMM, SONIC, **KW)
        assert sorted(wk) == sorted([W1_KEY, W2_KEY, W1_KEY + "_ema"])
        assert len(ok) == 4
        st = opt["DecoupledAdamW"]["state"]
        for k in (W1_KEY, W2_KEY):
            assert torch.equal(st[k]["exp_avg"], model[k] * 2)
            assert torch.equal(st[k]["exp_avg_sq"], model[k] * model[k])
            assert st[k]["step"] == 3.0
        assert torch.equal(model[W1_KEY + "_ema"], model[W1_KEY] * 0.5)
        assert torch.equal(st["model.embed.weight"]["exp_avg"], orig["model.embed.weight"] * 2)

    def test_flattened_moment_uses_param_shape(self):
        _, model, _ = _monolith()
        opt = {"o": {"state": {W1_KEY: {"exp_avg": model[W1_KEY].flatten().clone()}}}}
        convert_expert_optimizer_states(opt, GGEMM, SONIC, model_state=model, **KW)
        assert torch.equal(opt["o"]["state"][W1_KEY]["exp_avg"],
                           convert_expert_weight1(model[W1_KEY], GGEMM, SONIC, **KW).flatten())

    def test_non_adam_and_sharded_states_are_rejected(self):
        _, model, _ = _monolith()
        with pytest.raises(NotImplementedError, match="Adam"):
            convert_expert_optimizer_states(
                {"muon": {"state": {W1_KEY: {"momentum_buffer": model[W1_KEY].clone()}}}}, GGEMM, SONIC, **KW)
        with pytest.raises(ValueError, match="monolith"):
            convert_expert_optimizer_states(
                {"o": {"state": {0: {"exp_avg": torch.randn(10)}}}}, GGEMM, SONIC, **KW)

    def test_shard_checkpoint_hook_converts_and_rewrites_moe_impl(self):
        from giga_fsdp.utils import convert_monolith_expert_kernel_if_needed
        mono_sd, model, opt = _monolith("DeepseekGMMMoeBlock")
        w1 = model[W1_KEY].clone()
        plan = convert_monolith_expert_kernel_if_needed(
            mono_sd, model, opt,
            model_config={"moe_impl": "SonicGMMMoeBlock", "use_native_sonic_layout": True})
        assert plan == (GGEMM, SONIC)
        assert torch.equal(model[W1_KEY], convert_expert_weight1(w1, GGEMM, SONIC, **KW))
        assert torch.equal(opt["DecoupledAdamW"]["state"][W1_KEY]["exp_avg"], model[W1_KEY] * 2)
        content = mono_sd["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
        assert content["moe_impl"] == "SonicGMMMoeBlock"
        assert content[LAYOUT_KEY] == SONIC  # the converted checkpoint says what it now holds

    def test_shard_checkpoint_hook_noop_for_same_family_or_unknown(self):
        from giga_fsdp.utils import convert_monolith_expert_kernel_if_needed
        mono_sd, model, opt = _monolith("DeepseekGMMMoeBlock")
        w1 = model[W1_KEY].clone()
        assert convert_monolith_expert_kernel_if_needed(mono_sd, model, opt, model_config={"moe_impl": "ScMoEBlock"}) is None
        assert convert_monolith_expert_kernel_if_needed(mono_sd, model, opt, model_config={}) is None
        assert convert_monolith_expert_kernel_if_needed(mono_sd, model, None, model_config=SimpleNamespace()) is None
        assert torch.equal(model[W1_KEY], w1)

    def test_shard_checkpoint_hook_requires_dims(self):
        from giga_fsdp.utils import convert_monolith_expert_kernel_if_needed
        mono_sd, model, opt = _monolith("DeepseekGMMMoeBlock")
        del mono_sd["state"]["integrations"]["huggingface"]["model"]["config"]["content"]["intermediate_size"]
        with pytest.raises(ValueError, match="intermediate_size"):
            convert_monolith_expert_kernel_if_needed(
                mono_sd, model, opt,
                model_config={"moe_impl": "SonicGMMMoeBlock", "use_native_sonic_layout": True})


class _StubSafeMonoSD:
    def __init__(self, content):
        self._content = content

    def load_mono_sd_meta(self):
        return {"state": {"integrations": {"huggingface": {"model": {"config": {"content": dict(self._content)}}}}}}


class TestGetSliceConversion:
    """Safetensors -> gigafsdp shard path: per-EP-rank block is permuted."""

    @pytest.mark.parametrize("ep_size", [1, 2])
    def test_legacy_2d_checkpoint_to_3d_model(self, weights, ep_size):
        from giga_fsdp.utils_checkpoint import get_slice
        w1, w2, _, _ = weights
        stub = _StubSafeMonoSD({"num_routed_experts": E, "hidden_size": H, "intermediate_size": I})
        local_experts = E // ep_size
        for rank in range(ep_size):
            common = dict(ep_rank=rank, ep_size=ep_size, tp_rank=None, tp_size=None,
                          parallel_type=None, safe_mono_sd=stub, use_new_expert_weight_layout=True)
            expected1 = w1.reshape(E, H, 2 * I)[rank * local_experts:(rank + 1) * local_experts].mT.contiguous()
            expected2 = w2.reshape(E, I, H)[rank * local_experts:(rank + 1) * local_experts].mT.contiguous()
            assert torch.equal(get_slice(w1, W1_KEY, **common), expected1.flatten())
            assert torch.equal(get_slice(w2, W2_KEY, **common), expected2.flatten())
            with pytest.raises(ValueError, match="2-D safetensors conversion plan"):
                get_slice(w1, W1_KEY, **common, expert_kernel_convert=(GGEMM, GGEMM3D))

    @pytest.mark.parametrize(
        "ckpt_impl,ckpt_new,ckpt_native,model_impl,model_new,model_native,expected_plan,expected_layout",
        [
            ("DeepseekGMMMoeBlock", False, False, "DeepseekGMMMoeBlock", True, False, None, GGEMM3D),
            ("DeepseekGMMMoeBlock", True, False, "DeepseekGMMMoeBlock", False, False, None, GGEMM),
            ("SonicGMMMoeBlock", False, True, "DeepseekGMMMoeBlock", True, False, (SONIC, GGEMM), GGEMM3D),
            ("DeepseekGMMMoeBlock", True, False, "SonicGMMMoeBlock", False, True, (GGEMM, SONIC), SONIC),
            ("SonicGMMMoeBlock", True, False, "SonicGMMMoeBlock", True, False, None, GGEMM3D),
            ("DeepseekGMMMoeBlock", True, False, "SonicGMMMoeBlock", True, False, None, GGEMM3D),
        ],
    )
    def test_safetensors_plan_uses_2d_storage_layout(
        self, monkeypatch, ckpt_impl, ckpt_new, ckpt_native,
        model_impl, model_new, model_native, expected_plan, expected_layout,
    ):
        import giga_fsdp.utils_checkpoint as checkpoint

        content = {"moe_impl": ckpt_impl, "use_new_expert_weight_layout": ckpt_new,
                   "use_native_sonic_layout": ckpt_native}
        stub = _StubSafeMonoSD(content)
        captured = {}
        monkeypatch.setattr(checkpoint, "SafeMonoSD", lambda **kwargs: stub)

        def capture_shard(*args, **kwargs):
            captured.update(kwargs)
            return OrderedDict()

        monkeypatch.setattr(checkpoint, "make_local_flat_gigafsdp_sd", capture_shard)
        result = checkpoint.shard_checkpoint_experimental(
            checkpoint_path="/unused", meta_infos={}, model_name="unused",
            local_gigafsdp_model_state_dict={}, load_strict=True,
            model_config={"moe_impl": model_impl, "use_new_expert_weight_layout": model_new,
                          "use_native_sonic_layout": model_native},
        )
        assert captured["expert_kernel_convert"] == expected_plan
        assert captured["use_new_expert_weight_layout"] is model_new
        updated = result["state"]["integrations"]["huggingface"]["model"]["config"]["content"]
        assert updated[LAYOUT_KEY] == expected_layout
        assert updated["moe_impl"] == model_impl
        assert updated["use_new_expert_weight_layout"] is model_new
        assert updated["use_native_sonic_layout"] is model_native

    @pytest.mark.parametrize("ep_size", [1, 2])
    @pytest.mark.parametrize("new_layout", [False, True])
    def test_weight1_and_weight2_blocks(self, weights, ep_size, new_layout):
        from giga_fsdp.utils_checkpoint import get_slice
        w1g, w2g, _, _ = weights
        # the checkpoint on disk is sonic, the model is ggemm (optionally 3D)
        w1s = convert_expert_weight1(w1g, GGEMM, SONIC, **KW)
        w2s = convert_expert_weight2(w2g, GGEMM, SONIC, **KW)
        stub = _StubSafeMonoSD({"num_routed_experts": E, "hidden_size": H, "intermediate_size": I})
        e_loc = E // ep_size
        for r in range(ep_size):
            common = dict(ep_rank=r if ep_size > 1 else None, ep_size=ep_size if ep_size > 1 else None,
                          tp_rank=None, tp_size=None, parallel_type=None, safe_mono_sd=stub,
                          use_new_expert_weight_layout=new_layout, expert_kernel_convert=(SONIC, GGEMM))
            got1 = get_slice(w1s, W1_KEY, **common)
            got2 = get_slice(w2s, W2_KEY, **common)
            # expected: ggemm 2D local block, optionally transposed to the 3D layout
            exp1 = w1g.reshape(E, H, 2 * I)[r * e_loc:(r + 1) * e_loc].reshape(H, -1)
            exp2 = w2g.reshape(E, I, H)[r * e_loc:(r + 1) * e_loc].reshape(-1, H)
            dst = GGEMM3D if new_layout else GGEMM
            exp1 = convert_expert_weight1(exp1, GGEMM, dst, hidden_size=H, intermediate_size=I).flatten()
            exp2 = convert_expert_weight2(exp2, GGEMM, dst, hidden_size=H, intermediate_size=I).flatten()
            assert torch.equal(got1, exp1)
            assert torch.equal(got2, exp2)

    def test_ggemm_to_sonic_direction(self, weights):
        from giga_fsdp.utils_checkpoint import get_slice
        w1g, w2g, _, _ = weights
        stub = _StubSafeMonoSD({"num_routed_experts": E, "hidden_size": H, "intermediate_size": I})
        common = dict(ep_rank=None, ep_size=None, tp_rank=None, tp_size=None, parallel_type=None,
                      safe_mono_sd=stub, use_new_expert_weight_layout=False, expert_kernel_convert=(GGEMM, SONIC))
        assert torch.equal(get_slice(w1g, W1_KEY, **common), convert_expert_weight1(w1g, GGEMM, SONIC, **KW).flatten())
        assert torch.equal(get_slice(w2g, W2_KEY, **common), convert_expert_weight2(w2g, GGEMM, SONIC, **KW).flatten())

    def test_no_plan_keeps_old_behaviour(self, weights):
        from giga_fsdp.utils_checkpoint import get_slice
        w1g, w2g, _, _ = weights
        stub = _StubSafeMonoSD({"num_routed_experts": E, "hidden_size": H, "intermediate_size": I})
        common = dict(ep_rank=1, ep_size=2, tp_rank=None, tp_size=None, parallel_type=None,
                      safe_mono_sd=stub, use_new_expert_weight_layout=False)
        assert torch.equal(get_slice(w1g, W1_KEY, **common), w1g.reshape(E, H, 2 * I)[2:].flatten())
        assert torch.equal(get_slice(w2g, W2_KEY, **common), w2g.reshape(E, I, H)[2:].flatten())


class TestComposerLoadGuard:
    def _state(self, moe_impl, gigafsdp=True, **layout):
        config = SimpleNamespace(moe_impl=moe_impl, **layout)
        return SimpleNamespace(gigafsdp_enabled=gigafsdp, model=SimpleNamespace(config=config))

    @staticmethod
    def _sd(moe_impl, **layout):
        content = {"moe_impl": moe_impl, **layout} if moe_impl else {}
        return {"state": {"integrations": {"huggingface": {"model": {"config": {"content": content}}}}}}

    def test_mismatch_raises_match_passes(self):
        checkpoint = pytest.importorskip("composer.utils.checkpoint")
        check = checkpoint._check_moe_expert_kernel_matches
        native = dict(use_native_sonic_layout=True)
        with pytest.raises(RuntimeError, match="moe_impl=DeepseekGMMMoeBlock"):
            check(self._state("SonicGMMMoeBlock", **native), self._sd("DeepseekGMMMoeBlock"))
        check(self._state("SonicGMMMoeBlock", **native), self._sd("SonicGMMMoeBlock", **native))
        check(self._state("SonicGMMMoeBlock", use_new_expert_weight_layout=True),
              self._sd("SonicGMMMoeBlock", use_new_expert_weight_layout=True))
        check(self._state("SonicGMMMoeBlock", use_new_expert_weight_layout=True),
              self._sd("DeepseekGMMMoeBlock", use_new_expert_weight_layout=True))
        with pytest.raises(RuntimeError, match="ggemm layout"):
            check(self._state("SonicGMMMoeBlock", use_new_expert_weight_layout=True),
                  self._sd("DeepseekGMMMoeBlock", use_new_expert_weight_layout=False))
        check(self._state("ScMoEBlock"), self._sd("DeepseekGMMMoeBlock"))
        check(self._state("SonicGMMMoeBlock", **native), self._sd(None))  # legacy ckpt without moe_impl
        check(self._state("SonicGMMMoeBlock", **native, gigafsdp=False), self._sd("DeepseekGMMMoeBlock"))

    def test_an_unreadable_layout_is_refused_by_the_guard_itself(self):
        checkpoint = pytest.importorskip("composer.utils.checkpoint")
        with pytest.raises(RuntimeError, match="Cannot tell which MoE expert layout"):
            checkpoint._check_moe_expert_kernel_matches(
                self._state("SonicGMMMoeBlock", use_new_expert_weight_layout=True),
                self._sd("SonicGMMMoeBlock"))


class TestNativeSonicLayoutFlag:
    def test_family_and_plan_follow_the_flags(self):
        from giga_fsdp.moe_expert_layout import config_expert_family
        # default sonic = 3D grouped-GEMM layout; the kernel's own layout only with use_native_sonic_layout
        assert expert_kernel_family("SonicGMMMoeBlock", use_new_expert_weight_layout=True) == GGEMM
        assert expert_kernel_family("SonicGMMMoeBlock", use_native_sonic_layout=True) == SONIC
        assert config_expert_family({"moe_impl": "SonicGMMMoeBlock", "use_new_expert_weight_layout": True}) == GGEMM
        assert config_expert_family({"moe_impl": "SonicGMMMoeBlock"}, assume_legacy_sonic_2d=True) == SONIC
        # 2D ggemm checkpoint -> 3D model (default sonic or fp8): permuted online like a kernel change
        assert plan_expert_kernel_conversion("DeepseekGMMMoeBlock", "SonicGMMMoeBlock",
                                             model_use_new_expert_weight_layout=True) == (GGEMM, GGEMM3D)
        assert plan_expert_kernel_conversion("DeepseekGMMMoeBlock", "DeepseekGMMMoeBlock",
                                             ckpt_use_new_expert_weight_layout=True) == (GGEMM3D, GGEMM)
        # 3D ggemm checkpoint -> default sonic model: nothing to convert
        assert plan_expert_kernel_conversion("DeepseekGMMMoeBlock", "SonicGMMMoeBlock",
                                             ckpt_use_new_expert_weight_layout=True,
                                             model_use_new_expert_weight_layout=True) is None
        # native sonic checkpoint -> default sonic model: permute into the 3D ggemm layout
        assert plan_expert_kernel_conversion("SonicGMMMoeBlock", "SonicGMMMoeBlock",
                                             ckpt_use_native_sonic_layout=True,
                                             model_use_new_expert_weight_layout=True) == (SONIC, GGEMM3D)
        # default sonic checkpoint -> native sonic model
        assert plan_expert_kernel_conversion("SonicGMMMoeBlock", "SonicGMMMoeBlock",
                                             ckpt_use_new_expert_weight_layout=True,
                                             model_use_native_sonic_layout=True) == (GGEMM3D, SONIC)

    def test_guard_accepts_matching_family(self):
        checkpoint = pytest.importorskip("composer.utils.checkpoint")
        state = SimpleNamespace(gigafsdp_enabled=True, model=SimpleNamespace(
            config=SimpleNamespace(moe_impl="SonicGMMMoeBlock", use_native_sonic_layout=False, use_new_expert_weight_layout=True)))
        sd = {"state": {"integrations": {"huggingface": {"model": {"config": {"content": {
            "moe_impl": "DeepseekGMMMoeBlock", "use_new_expert_weight_layout": True}}}}}}}
        checkpoint._check_moe_expert_kernel_matches(state, sd)
        sd["state"]["integrations"]["huggingface"]["model"]["config"]["content"] = {
            "moe_impl": "SonicGMMMoeBlock", "use_native_sonic_layout": True}
        with pytest.raises(RuntimeError):
            checkpoint._check_moe_expert_kernel_matches(state, sd)
        # 2D grouped-GEMM shards into a 3D model (default sonic or fp8): same family, other layout -> refused
        sd["state"]["integrations"]["huggingface"]["model"]["config"]["content"] = {"moe_impl": "DeepseekGMMMoeBlock"}
        with pytest.raises(RuntimeError, match="map_gigafsdp_ggemm_to_ggemm3d"):
            checkpoint._check_moe_expert_kernel_matches(state, sd)


class TestMuonOptimizerState:
    def test_momentum_permutes_like_the_weight_and_normuon_buffer_is_kept(self):
        from giga_fsdp.moe_expert_layout import convert_expert_optimizer_param_state, convert_expert_weight1
        H, I, E = 16, 8, 4
        torch.manual_seed(0)
        w = torch.randn(H, 2 * I * E)
        state = {"step": torch.tensor(3.0), "exp_avg": w * 2, "muon_ea": w * 3, "muon_eas": torch.randn(E * H)}
        eas = state["muon_eas"].clone()
        done = convert_expert_optimizer_param_state(state, "x.experts.weight1", 1, "ggemm", "ggemm3d", hidden_size=H, intermediate_size=I)
        assert sorted(done) == ["exp_avg", "muon_ea"]
        ref = convert_expert_weight1(w, "ggemm", "ggemm3d", hidden_size=H, intermediate_size=I)
        assert torch.equal(state["muon_ea"], 3 * ref) and torch.equal(state["exp_avg"], 2 * ref)
        assert torch.equal(state["muon_eas"], eas) and state["step"] == 3.0
        with pytest.raises(NotImplementedError):
            convert_expert_optimizer_param_state({"foo": w.clone()}, "x.experts.weight1", 1, "ggemm", "ggemm3d", hidden_size=H, intermediate_size=I)



class TestLayoutResolution:
    """The whole (moe_impl x flags x declaration) matrix, in one place.

    ggemm 2D and sonic 2D have identical shapes, so nothing downstream can catch a wrong answer
    here: every case is either decided by the config or refused.
    """

    DECIDED = [
        # (moe_impl, use_new, use_native, declared) -> layout
        ("DeepseekGMMMoeBlock", False, False, None, GGEMM),
        ("DeepseekGMMMoeBlock", True, False, None, GGEMM3D),
        ("ScMoEBlock", False, False, None, GGEMM),
        ("SonicGMMMoeBlock", True, False, None, GGEMM3D),
        ("SonicGMMMoeBlock", False, True, None, SONIC),
        # a declaration outranks the flags: this is the normalized monolith that used to be
        # re-permuted into nonsense
        ("SonicGMMMoeBlock", False, False, GGEMM, GGEMM),
        ("SonicGMMMoeBlock", False, False, SONIC, SONIC),
        ("DeepseekGMMMoeBlock", False, False, GGEMM3D, GGEMM3D),
    ]

    @pytest.mark.parametrize("moe_impl,use_new,use_native,declared,expected", DECIDED)
    def test_decided_cases(self, moe_impl, use_new, use_native, declared, expected):
        assert resolve_expert_weight_layout(
            moe_impl, use_new_expert_weight_layout=use_new, use_native_sonic_layout=use_native,
            declared_layout=declared) == expected
        content = {"moe_impl": moe_impl, "use_new_expert_weight_layout": use_new,
                   "use_native_sonic_layout": use_native}
        if declared is not None:
            content[LAYOUT_KEY] = declared
        assert config_expert_weight_layout(content) == expected

    def test_sonic_without_any_marker_is_refused(self):
        with pytest.raises(AmbiguousExpertLayoutError, match=LAYOUT_KEY):
            resolve_expert_weight_layout("SonicGMMMoeBlock")
        with pytest.raises(AmbiguousExpertLayoutError):
            config_expert_weight_layout({"moe_impl": "SonicGMMMoeBlock"})
        # only an explicit vouch brings the retired 2D sonic inference back
        assert resolve_expert_weight_layout("SonicGMMMoeBlock", assume_legacy_sonic_2d=True) == SONIC

    def test_no_moe_impl_means_no_answer(self):
        assert resolve_expert_weight_layout(None) is None
        assert config_expert_weight_layout({"hidden_size": H}) is None
        assert config_expert_weight_layout(None) is None

    def test_nested_configs_are_read_too(self):
        assert config_expert_weight_layout(
            {"model_type": "gigaomni",
             "language_model": {"moe_impl": "SonicGMMMoeBlock", LAYOUT_KEY: GGEMM}}) == GGEMM

    def test_contradictions_are_rejected(self):
        with pytest.raises(ValueError, match="not a SonicMoE block"):
            resolve_expert_weight_layout("DeepseekGMMMoeBlock", use_native_sonic_layout=True)
        with pytest.raises(ValueError, match="unknown expert weight layout"):
            resolve_expert_weight_layout("DeepseekGMMMoeBlock", declared_layout="ggemm2d")

    def test_every_layout_name_is_resolvable(self):
        for layout in EXPERT_WEIGHT_LAYOUTS:
            assert resolve_expert_weight_layout("DeepseekGMMMoeBlock", declared_layout=layout) == layout
