"""Build SFT test configurations through the public YAML/schema path."""

from torchtitan.config.build import build_trainer_config
from torchtitan.config.cli import load_document


def _load_experiment(name, overrides=None):
    document, _ = load_document(f"configs/experiments/{name}.yaml", overrides)
    return build_trainer_config(document)


def gift_3_5_debugmodel_sft():
    return _load_experiment("gift_3_5_debug_sft")


def gift_3_5_debugmodel_sft_packed(*, num_mtp=0):
    overrides = None
    if num_mtp:
        overrides = [
            ("model.config.mtp.layers", f"[{{block: mtp, repeat: {num_mtp}}}]"),
            ("loss.type", "mtp"),
            ("loss.loss_weights", str([0.3] * num_mtp)),
        ]
    return _load_experiment("gift_3_5_debug_sft_packed", overrides)


def gift_3_5_debugmodel():
    return _load_experiment("gift_3_5_debug")
