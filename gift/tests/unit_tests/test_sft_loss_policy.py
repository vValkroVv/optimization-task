"""SFT has one row objective; removed policy sections fail at YAML decode."""

import pytest

from tests.unit_tests.config_helpers import EXPERIMENT_ROOT
from torchtitan.config import load_document
from torchtitan.config.build import build_trainer_config
from torchtitan.config.errors import ConfigSchemaError


@pytest.mark.parametrize("value", [{}, {"recipe": "llmf"}, {"ce": "eligible_tokens"}])
def test_removed_sft_loss_section_is_rejected(value):
    document, _ = load_document(str(EXPERIMENT_ROOT / "gift_3_5_debug_sft.yaml"))
    document.data["sft_loss"] = value
    with pytest.raises(ConfigSchemaError, match="sft_loss.*unknown top-level section"):
        build_trainer_config(document, with_model_spec=False)


def test_sft_config_does_not_serialize_removed_policy():
    document, _ = load_document(str(EXPERIMENT_ROOT / "gift_3_5_debug_sft.yaml"))
    config = build_trainer_config(document, with_model_spec=False)
    assert "sft_loss" not in config.to_dict()
