"""Removed correction controls and compatibility aliases are rejected."""

import pytest

from torchtitan.config.decode import decode
from torchtitan.config.errors import ConfigSchemaError
from torchtitan.config.schema.models.common.attention.softmax.mla import MLAConfig
from torchtitan.config.schema.models.common.decoder_blocks.decoder import DecoderConfig
from torchtitan.config.schema.models.common.embeddings.token_embeddings import (
    EmbeddingConfig,
)
from torchtitan.config.schema.models.common.moe.experts.gmm import GroupedExpertsConfig
from torchtitan.config.schema.models.common.moe.moe import MoEConfig
from torchtitan.config.schema.models.common.regularization import HiddenZLoss


REMOVED_FIELDS = [
    (HiddenZLoss, "bug_fix_padding"),
    (HiddenZLoss, "mask_padding"),
    (EmbeddingConfig, "bug_fix_eos_padding"),
    (DecoderConfig, "final_hidden_z_loss_mask_padding"),
    (MoEConfig, "router_use_data_token_mask"),
    (MLAConfig, "bug_fix_q_latent_hidden_z_padding"),
    (MLAConfig, "bug_fix_kv_latent_hidden_z_padding"),
    (MLAConfig, "q_latent_hidden_z_loss_mask_padding"),
    (MLAConfig, "kv_latent_hidden_z_loss_mask_padding"),
    (GroupedExpertsConfig, "bug_fix_w1_hidden_z_padding"),
    (GroupedExpertsConfig, "bug_fix_w3_hidden_z_padding"),
    (GroupedExpertsConfig, "w1_hidden_z_loss_mask_padding"),
    (GroupedExpertsConfig, "w3_hidden_z_loss_mask_padding"),
]


@pytest.mark.parametrize("owner,field", REMOVED_FIELDS)
@pytest.mark.parametrize("value", [False, True])
def test_removed_keys_are_rejected_by_decode(owner, field, value):
    with pytest.raises(ConfigSchemaError, match=rf"{field}.*unknown key"):
        decode(owner, {field: value}, path="config")


@pytest.mark.parametrize("owner,field", REMOVED_FIELDS)
def test_removed_keys_are_rejected_by_constructor(owner, field):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        owner(**{field: True})
