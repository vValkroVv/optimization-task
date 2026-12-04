import ast
import importlib
from pathlib import Path

import pytest


MODULE_NAME = "models.gigachat3_5.modeling_gigachat3_5"


def _config(rope_scaling):
    from models.gigachat3_5.configuration_gigachat3_5 import Gigachat35Config

    return Gigachat35Config(
        hidden_size=8,
        intermediate_size=16,
        moe_intermediate_size=4,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=None,
        kv_lora_rank=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=2,
        norm_type="LlamaRMSNorm",
        rope_scaling=rope_scaling,
    )


@pytest.mark.parametrize("rope_scaling", (None, {"rope_type": "default"}))
def test_attention_does_not_require_inactive_rope_factor(rope_scaling):
    module = importlib.import_module(MODULE_NAME)

    attention = module.Gigachat35Attention(_config(rope_scaling), layer_idx=0)

    assert attention.scaling == attention.qk_head_dim ** (-0.5)


def test_yarn_mscale_preserves_previous_attention_scaling():
    module = importlib.import_module(MODULE_NAME)
    rope_scaling = {
        "rope_type": "yarn",
        "factor": 4.0,
        "mscale_all_dim": 1.0,
    }

    attention = module.Gigachat35Attention(_config(rope_scaling), layer_idx=0)
    mscale = module.yarn_get_mscale(
        rope_scaling["factor"], rope_scaling["mscale_all_dim"]
    )

    assert attention.scaling == attention.qk_head_dim ** (-0.5) * mscale * mscale


def test_active_mscale_still_requires_factor():
    module = importlib.import_module(MODULE_NAME)

    with pytest.raises(KeyError, match="factor"):
        module.Gigachat35Attention(
            _config({"rope_type": "yarn", "mscale_all_dim": 1.0}),
            layer_idx=0,
        )


@pytest.mark.parametrize(
    "filename", ("modeling_gigachat3_5.py", "modular_gigachat3_5.py")
)
def test_factor_lookup_is_structurally_guarded_in_both_sources(filename):
    module = importlib.import_module(MODULE_NAME)
    source_path = Path(module.__file__).with_name(filename)
    tree = ast.parse(source_path.read_text())

    factor_lookups = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "scaling_factor"
            for target in node.targets
        )
        and isinstance(node.value, ast.Subscript)
        and isinstance(node.value.slice, ast.Constant)
        and node.value.slice.value == "factor"
        and "rope_scaling" in ast.unparse(node.value.value)
    ]
    guarded_lookups = {
        id(child)
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and "mscale_all_dim" in ast.unparse(node.test)
        for statement in node.body
        for child in ast.walk(statement)
        if isinstance(child, ast.Assign)
    }

    assert len(factor_lookups) == 1
    assert id(factor_lookups[0]) in guarded_lookups
