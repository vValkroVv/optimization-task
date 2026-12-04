"""Streaming SFT padding flags and native padding indices are validated early."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit_tests.config_helpers import load_experiment_config
from torchtitan.config import run_pre_submit
from torchtitan.config.errors import ConfigFieldError
from torchtitan.config.schema.components.lora import FrozenConfig
from torchtitan.config.schema.components.validate import ValidatorConfig
from torchtitan.config.schema.datasets.streaming.text.dataloader import (
    StreamingTextDataLoaderConfig,
)
from torchtitan.config.schema.models.common.cross_section import (
    sft_embedding_padding_matches_model,
)
from torchtitan.config.schema.models.common.embeddings.token_embeddings import (
    EmbeddingConfig,
)
from torchtitan.config.validation import ValidationContext, validate_config_tree
from torchtitan.models.common.embeddings.token_embeddings import Embedding


EXPERIMENT = (
    Path(__file__).resolve().parents[2] / "configs/experiments/llama3_debug.yaml"
)
PADDING_PATH = "model.config.tok_embeddings.padding_idx"


def _model(*, zero_padded_inputs=False):
    return SimpleNamespace(
        tok_embeddings=Embedding.Config(
            num_embeddings=8,
            embedding_dim=4,
            zero_padded_inputs=zero_padded_inputs,
        )
    )


def _validator(*, enable=False, sft_mode=False):
    return ValidatorConfig(
        enable=enable,
        dataloader=StreamingTextDataLoaderConfig(sft_mode=sft_mode),
    )


def test_streaming_sft_training_requires_the_token_embedding_flag():
    model = _model()
    dataloader = StreamingTextDataLoaderConfig(sft_mode=True)

    issues = sft_embedding_padding_matches_model(model, dataloader, _validator())

    assert len(issues) == 1
    assert issues[0].path == "model.tok_embeddings.zero_padded_inputs"


def test_only_an_enabled_streaming_sft_validator_requires_the_flag():
    model = _model()
    train_loader = StreamingTextDataLoaderConfig(sft_mode=False)

    assert not sft_embedding_padding_matches_model(
        model, train_loader, _validator(enable=False, sft_mode=True)
    )
    issues = sft_embedding_padding_matches_model(
        model, train_loader, _validator(enable=True, sft_mode=True)
    )
    assert len(issues) == 1
    assert issues[0].path == "model.tok_embeddings.zero_padded_inputs"


def test_true_flag_on_frozen_token_embeddings_satisfies_sft_without_checking_vision():
    model = _model(zero_padded_inputs=True)
    model.tok_embeddings = FrozenConfig(inner=model.tok_embeddings)
    model.vision_encoder = SimpleNamespace(
        patch_embed=Embedding.Config(num_embeddings=8, embedding_dim=4)
    )

    issues = sft_embedding_padding_matches_model(
        model,
        StreamingTextDataLoaderConfig(sft_mode=True),
        _validator(),
    )

    assert issues == []


def test_decoder_prepare_config_rejects_programmatic_sft_flag_mutation():
    trainer_config = load_experiment_config("gift_3_5_debug_sft.yaml")
    model_config = trainer_config.model_spec.model
    assert model_config.tok_embeddings.zero_padded_inputs is True
    model_config.tok_embeddings.zero_padded_inputs = False

    with pytest.raises(ValueError, match="zero_padded_inputs"):
        model_config.owner().prepare_config(model_config, config=trainer_config)


@pytest.mark.parametrize("padding_idx", ["16", "-17"])
def test_padding_range_rejected_before_submission(padding_idx):
    result = run_pre_submit(
        str(EXPERIMENT),
        [("model.config.vocab_size", "16"), (PADDING_PATH, padding_idx)],
    )

    assert not result.ok
    assert any(issue.path == PADDING_PATH for issue in result.report.errors)


@pytest.mark.parametrize("padding_idx", ["null", "0", "15", "-1", "-16"])
def test_valid_padding_boundaries_pass_submission(padding_idx):
    result = run_pre_submit(
        str(EXPERIMENT),
        [("model.config.vocab_size", "16"), (PADDING_PATH, padding_idx)],
    )

    assert result.ok, result.report.issues


@pytest.mark.parametrize("padding_idx", [8, -9])
def test_padding_range_checked_when_owner_completes_dimensions(padding_idx):
    partial = EmbeddingConfig(padding_idx=padding_idx)

    with pytest.raises(ConfigFieldError, match="outside the valid range") as error:
        partial._copy(num_embeddings=8, embedding_dim=4)

    assert error.value.field == "padding_idx"


@pytest.mark.parametrize("padding_idx", [8, -9])
@pytest.mark.parametrize("stage", ["pre_submit", "in_container"])
def test_typed_validation_rechecks_mutated_padding_index(padding_idx, stage):
    config = EmbeddingConfig(num_embeddings=8, embedding_dim=4)
    config.padding_idx = padding_idx

    report = validate_config_tree(
        config, ValidationContext(stage=stage), path="model.tok_embeddings"
    )

    assert not report.ok
    assert [issue.path for issue in report.errors] == [
        "model.tok_embeddings.padding_idx"
    ]
