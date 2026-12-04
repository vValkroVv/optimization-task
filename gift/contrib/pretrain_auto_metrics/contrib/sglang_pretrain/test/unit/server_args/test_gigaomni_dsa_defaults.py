"""Gigachat35 DSA/GDN serving defaults must survive multimodal wrapping."""

import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import default_cuda_graph_config
from sglang.srt.server_args import ServerArgs

pytestmark = pytest.mark.unit


def _make_args(wrapper="GigaOmniForCausalLM", *, hybrid=True, **config_overrides):
    fields = dict(
        architectures=["Gigachat35ForCausalLM"],
        index_topk=2048,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
    )
    if not hybrid:
        fields["layer_types"] = ["full_attention"] * 4
    fields.update(config_overrides)
    text_config = PretrainedConfig(**fields)
    if wrapper == "GigaOmniForCausalLM":
        hf_config = PretrainedConfig(
            architectures=[wrapper], language_model=fields.copy()
        )
    elif wrapper == "GigaVisionForCausalLM":
        hf_config = PretrainedConfig(architectures=[wrapper])
        hf_config.llm_config = SimpleNamespace(config=text_config)
    else:
        hf_config = text_config

    args = ServerArgs(model_path="dummy")
    args.cuda_graph_config = default_cuda_graph_config()
    args._quantization_explicitly_unset = False
    args.get_model_config = lambda: SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=text_config,
        attention_arch=AttentionArch.MLA,
    )
    return args


@pytest.fixture(autouse=True)
def _mock_cuda(monkeypatch):
    # Other unit tests replace the sglang namespace packages during collection.
    # Patch the loaded module directly instead of traversing parent attributes.
    server_args_module = sys.modules[ServerArgs.__module__]
    # Exercise model adjustment and cache validation without initializing CUDA.
    for name, value in {
        "is_cuda": True,
        "is_hip": False,
        "is_npu": False,
        "is_xpu": False,
        "is_sm100_supported": False,
        "is_sm90_supported": False,
    }.items():
        monkeypatch.setattr(server_args_module, name, lambda v=value: v)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    with envs.SGLANG_DSA_FORCE_MLA.override(
        False
    ), envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.override(2048):
        yield


@pytest.mark.parametrize(
    "wrapper",
    ["GigaOmniForCausalLM", "GigaVisionForCausalLM", None],
)
def test_gigachat35_dsa_defaults_follow_language_model(wrapper):
    args = _make_args(wrapper)

    args._handle_model_specific_adjustments()

    assert envs.SGLANG_DSA_FORCE_MLA.get() is True
    assert args.attention_backend == "dsa"
    assert args.page_size == 64
    assert args.mamba_radix_cache_strategy == "extra_buffer"
    assert args.uses_mamba_radix_cache is True


@pytest.mark.parametrize("strategy", ["extra_buffer", "extra_buffer_lazy"])
def test_explicit_supported_cache_strategy_is_preserved(strategy):
    args = _make_args()
    args.mamba_radix_cache_strategy = strategy

    args._handle_model_specific_adjustments()

    assert args.mamba_radix_cache_strategy == strategy
    assert args.uses_mamba_radix_cache is True


def test_explicit_no_buffer_is_rejected_for_hybrid_dsa():
    args = _make_args()
    args.mamba_radix_cache_strategy = "no_buffer"

    with pytest.raises(
        ValueError, match="requires --mamba-radix-cache-strategy extra_buffer"
    ):
        args._handle_model_specific_adjustments()


def test_disabled_radix_cache_skips_extra_buffer_requirement():
    args = _make_args()
    args.disable_radix_cache = True
    args.mamba_radix_cache_strategy = "no_buffer"

    args._handle_model_specific_adjustments()

    assert envs.SGLANG_DSA_FORCE_MLA.get() is True
    assert args.mamba_radix_cache_strategy == "no_buffer"
    assert args.uses_mamba_radix_cache is False


def test_non_hybrid_gigachat35_dsa_only_forces_mla():
    args = _make_args(hybrid=False)

    args._handle_model_specific_adjustments()

    assert envs.SGLANG_DSA_FORCE_MLA.get() is True
    assert args.mamba_radix_cache_strategy == "auto"
    assert args.uses_mamba_radix_cache is False


def test_other_dsa_language_model_does_not_get_gigachat35_defaults():
    args = _make_args(hybrid=False, architectures=["DeepseekV3ForCausalLM"])

    args._handle_model_specific_adjustments()

    assert args.attention_backend == "dsa"
    assert envs.SGLANG_DSA_FORCE_MLA.get() is False
    assert args.mamba_radix_cache_strategy == "auto"
    assert args.uses_mamba_radix_cache is False


def test_dense_dsa_layers_still_require_extra_buffer_for_gdn():
    args = _make_args(dense_attention_layers=[3])

    args._handle_model_specific_adjustments()

    assert envs.SGLANG_DSA_FORCE_MLA.get() is False
    assert args.attention_backend is None
    assert args.page_size == 64
    assert args.mamba_radix_cache_strategy == "extra_buffer"
    assert args.uses_mamba_radix_cache is True


def test_non_dsa_language_model_does_not_force_mla_or_extra_buffer():
    args = _make_args(hybrid=False, index_topk=None)

    args._handle_model_specific_adjustments()

    assert envs.SGLANG_DSA_FORCE_MLA.get() is False
    assert args.mamba_radix_cache_strategy == "auto"
    assert args.uses_mamba_radix_cache is False
