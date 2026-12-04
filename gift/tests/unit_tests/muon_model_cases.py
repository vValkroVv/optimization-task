"""YAML model presets for constructor-only strict Muon coverage."""

MODEL_CASES = [
    ("llama3", "llama3/debugmodel.yaml", {}),
    ("llama3", "llama3/debugmodel_fused_qkv.yaml", {}),
    ("llama4", "llama4/debugmodel.yaml", {}),
    ("qwen3", "qwen3/debugmodel.yaml", {}),
    ("qwen3", "qwen3/debugmodel_fused_qkv.yaml", {}),
    ("qwen3", "qwen3/debugmodel_moe.yaml", {}),
    ("deepseek_v3", "deepseek_v3/debugmodel.yaml", {}),
    ("gpt_oss", "gpt_oss/debugmodel.yaml", {}),
    ("qwen3_vl", "qwen3_vl/debugmodel.yaml", {}),
    ("qwen3_vl", "qwen3_vl/debugmodel_moe.yaml", {}),
    (
        "gift_moe",
        "gift_moe/debugmodel.yaml",
        {"config": {"mtp": {"layers": [{"block": "mla_moe", "repeat": 2}]}}},
    ),
    (
        "gift_moe",
        "gift_moe/gift_3_5/debugmodel.yaml",
        {"config": {"mtp": {"layers": [{"block": "mtp", "repeat": 2}]}}},
    ),
    (
        "gift_moe",
        "gift_moe/gift_4/debugmodel.yaml",
        {"config": {"mtp": {"layers": [{"block": "mtp", "repeat": 2}]}}},
    ),
    ("flux", "flux/debug.yaml", {}),
]
