"""Constructor-only Muon coverage for components outside registered model trees."""

from typing import NoReturn

import pytest
import torch
from torch import nn
from torch.distributed import ProcessGroup


def build_component_cases(monkeypatch: pytest.MonkeyPatch) -> dict[str, nn.Module]:
    """Construct actual CPU/meta components; optional accelerator calls are forbidden."""
    from tests.unit_tests.config_helpers import load_model_spec
    from torchtitan.components.lora import _get_lora_cls
    from torchtitan.components.quantization.utils import apply_float8
    from torchtitan.config import FP8Config
    from torchtitan.models.common.attention.linear.const import GatedNormActivation
    from torchtitan.models.common.attention.linear.kda import KimiDeltaAttention
    from torchtitan.models.common.attention.softmax.kernels import (
        ScaledDotProductAttention,
        VarlenAttention,
    )
    from torchtitan.models.common.attention.softmax.kernels.flash_base import (
        FlashAttention,
        FlashVarlenAttention,
        _FlashAttentionBase,
    )
    from torchtitan.models.common.attention.softmax.kernels.flash_fa2 import (
        FlashAttention2,
        FlashVarlenAttention2,
    )
    from torchtitan.models.common.attention.softmax.kernels.flash_fa3 import (
        FlashAttention3,
        FlashVarlenAttention3,
    )
    from torchtitan.models.common.attention.softmax.kernels.flash_fa4 import (
        FlashAttention4,
        FlashVarlenAttention4,
    )
    from torchtitan.models.common.attention.softmax.sharding import MLALatentCP
    from torchtitan.models.common.nn_modules import (
        GELU,
        Conv1d,
        Conv2d,
        Identity,
        Linear,
        SiLU,
    )
    from torchtitan.models.common.norms import GroupNorm, LayerNorm
    from torchtitan.models.common.norms.fused_gated_rmsnorm import FusedRMSNormGated
    from torchtitan.models.common.norms.gated_norm import GatedRMSNorm
    from torchtitan.models.common.residual_scale import ResidualScale
    from torchtitan.models.flux.model.autoencoder import AutoEncoder
    from torchtitan.models.flux.model.hf_embedder import FluxEmbedder
    from torchtitan.ops.float8.cuda_gemm import FP8Linear
    from torchtitan.protocols.blocks import Block
    from torchtitan.protocols.model import BaseModel
    from torchtitan.protocols.module import Module, ModuleDict, ModuleList, Sequential
    from torchtitan.tools import utils

    def forbidden_kernel(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("Coverage fixtures must never execute accelerator kernels")

    monkeypatch.setattr(
        _FlashAttentionBase,
        "_load_flash_fn",
        classmethod(lambda cls: forbidden_kernel),
    )
    monkeypatch.setattr(utils, "has_cuda_capability", lambda *args, **kwargs: False)
    # Exercise the real freezing constructor without downloading an HF model.
    from transformers import CLIPTextModel

    monkeypatch.setattr(
        CLIPTextModel, "from_pretrained", lambda *args, **kwargs: torch.nn.Linear(4, 4)
    )
    with torch.device("meta"):
        # Parent roles/splits must override the quantized adapter's default rule.
        quantized_gift = load_model_spec(
            "gift_moe/gift_4/debugmodel.yaml",
            {"config": {"mtp": {"layers": [{"block": "mtp"}]}}},
        ).model
        apply_float8(
            quantized_gift,
            FP8Config(
                dense_include_linear_layers=r".*\.(w1|w2|w3|wo|gate_proj|o_proj|qkv_proj|z_proj)$",
                dense_use_shared_quantizer=True,
                dense_fused_swiglu_quant=False,
            ),
            tensor_parallel_degree=1,
        )
        cases = {
            "quantized_gift": quantized_gift.build(),
            "kda": KimiDeltaAttention.Config(
                param_init={},
                dim=8,
                num_k_heads=2,
                num_v_heads=2,
                head_k_dim=4,
                head_v_dim=4,
                conv_size=3,
                o_norm=FusedRMSNormGated.Config(
                    activation=GatedNormActivation.SIGMOID, param_init={}
                ),
            ).build(),
            "residual_scale": ResidualScale.Config(
                warmup_steps=10, start_value=0.0
            ).build(),
            "module": Module(),
            "sequential_container": Sequential(),
            "fp8_linear": FP8Linear.Config(in_features=4, out_features=8).build(),
            "frozen_text_encoder": FluxEmbedder.Config(version="clip").build(),
            "base_model": BaseModel(),
            "block": Block(),
            "module_list": ModuleList([Identity.Config().build()]),
            "module_dict": ModuleDict({"activation": SiLU.Config().build()}),
            "gelu": GELU.Config().build(),
            "identity": Identity.Config().build(),
            "silu": SiLU.Config().build(),
            "conv1d": Conv1d.Config(
                in_channels=4, out_channels=8, kernel_size=3, padding=0, groups=1
            ).build(),
            "conv2d": Conv2d.Config(
                in_channels=4, out_channels=8, kernel_size=3
            ).build(),
            "group_norm": GroupNorm.Config(num_groups=2, num_channels=8).build(),
            "layer_norm": LayerNorm.Config(normalized_shape=8).build(),
            "gated_rms_norm": GatedRMSNorm.Config(
                normalized_shape=8, gate_rank=2
            ).build(),
            "flux_autoencoder": AutoEncoder.Config(
                resolution=32, ch=32, ch_mult=(1, 2), num_res_blocks=1, z_channels=4
            ).build(),
            "sdpa": ScaledDotProductAttention.Config().build(),
            "varlen": VarlenAttention.Config().build(),
            "mla_latent_cp": MLALatentCP(ProcessGroup(0, 1)),
        }
        # The factory creates Config dynamically for each supported parent.
        for parent in (Linear, FP8Linear):
            config_cls = vars(_get_lora_cls(parent))["Config"]
            cases[f"lora_{parent.__name__}"] = config_cls(
                in_features=4, out_features=8, rank=2, alpha=2
            ).build()
        for kernel in (
            FlashAttention,
            FlashVarlenAttention,
            FlashAttention2,
            FlashVarlenAttention2,
            FlashAttention3,
            FlashVarlenAttention3,
            FlashAttention4,
            FlashVarlenAttention4,
        ):
            cases[kernel.__name__] = kernel.Config().build()
    return cases
