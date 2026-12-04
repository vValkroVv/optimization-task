import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize("layout", ["ggemm", "ggemm3d"])
def test_monolithic_export_through_top_level_loader(monkeypatch, tmp_path, layout):
    import mapper_deepseek_moe_to_hf as exporter
    import mappers

    cfg = dict(
        architectures=["GigaMixForCausalLM"], intermediate_size=3,
        dense_intermediate_size=8, num_routed_experts=2, router_aux_loss_coef=0.0,
        attention_type="LlamaLatentAttention", num_krope_heads=1, aux_loss_free=True,
        q_lora_rank=0, scoring_func="sigmoid", moe_router_group_topk=None,
        moe_router_num_groups=None, moe_router_routed_scaling_factor=1.0,
        expert_weight_layout=layout,
    )
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.q_proj = torch.nn.Linear(4, 4, bias=False)
    model.model.layers = torch.nn.ModuleList([layer])
    model.config = SimpleNamespace(**cfg)
    save = Mock(side_effect=lambda path, **kwargs: (Path(path) / "config.json").write_text("{}"))
    model.save_pretrained = save
    tokenizer = Mock()

    monkeypatch.setattr(exporter.AutoConfig, "from_pretrained", lambda *args, **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(exporter.AutoModelForCausalLM, "from_config", lambda *args, **kwargs: model)
    monkeypatch.setattr(exporter.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(exporter, "vendor_deepseek_runtime_code", Mock())

    weight = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    checkpoint = {"state": {
        "integrations": {"huggingface": {"model": {"config": {"content": cfg}}}},
        "model": {"model.model.layers.0.self_attn._attn.q_proj.weight": weight},
    }}
    args = SimpleNamespace(output_checkpoint_path=str(tmp_path / "hf"),
                           torch_dtype="bfloat16", tokenizer_path="unused-local-tokenizer")
    original_dtype = torch.get_default_dtype()
    try:
        mappers.convert_deepseek_to_hf(checkpoint, args)
    finally:
        torch.set_default_dtype(original_dtype)

    torch.testing.assert_close(model.model.layers[0].self_attn.q_proj.weight, weight.bfloat16(), rtol=0, atol=0)
    save.assert_called_once_with(str(tmp_path / "hf"), safe_serialization=False)
    tokenizer.save_pretrained.assert_called_once_with(str(tmp_path / "hf"))
    config = json.loads((tmp_path / "hf/config_vanilla.json").read_text())
    assert config["architectures"] == ["DeepseekForCausalLM"]
