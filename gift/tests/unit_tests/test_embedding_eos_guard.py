"""Tokenizer EOS must not be frozen as a native padding row."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.unit_tests.config_golden import resolve
from tests.unit_tests.config_helpers import load_model_spec
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.config.schema.components.lora import FrozenConfig
from torchtitan.config.schema.components.optimizer import OptimizersContainerConfig
from torchtitan.models.common.embeddings.token_embeddings import (
    bind_embedding_eos_id,
    uses_physical_embedding_padding,
)


@pytest.fixture(scope="module")
def tokenizer():
    return HuggingFaceTokenizer(
        tokenizer_path=str(Path(__file__).parents[1] / "assets" / "tokenizer")
    )


def _construct_until_model_build(monkeypatch, tokenizer, padding_idx):
    trainer_module = import_module("torchtitan.trainer")
    spec = load_model_spec("llama3/debugmodel.yaml")
    spec.model.tok_embeddings.padding_idx = padding_idx
    model_build = Mock(side_effect=RuntimeError("model build reached"))
    monkeypatch.setattr(type(spec.model), "build", model_build)
    monkeypatch.setattr(
        type(spec.model), "owner", lambda self: SimpleNamespace(prepare_config=Mock())
    )
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(trainer_module.utils, "device_type", "cpu")
    monkeypatch.setattr(
        trainer_module.utils,
        "device_module",
        SimpleNamespace(set_device=Mock()),
    )
    monkeypatch.setattr(trainer_module, "build_sharding_backend", Mock())
    monkeypatch.setattr(trainer_module.dist_utils, "set_determinism", Mock())
    monkeypatch.setattr(trainer_module.utils, "GarbageCollection", Mock())
    monkeypatch.setattr(
        trainer_module.Trainer,
        "init_distributed",
        lambda self: SimpleNamespace(dp_enabled=False),
    )
    tokenizer_build = Mock(return_value=tokenizer)
    config = SimpleNamespace(
        parallelism=SimpleNamespace(validate_supported_topology=Mock()),
        validate_parallelism=Mock(),
        model_spec=spec,
        optimizer=OptimizersContainerConfig(),
        training=SimpleNamespace(
            enable_cpu_offload=False, gc_freq=100, gc_debug=False, dtype="float32"
        ),
        debug=SimpleNamespace(),
        fp8=SimpleNamespace(sparse_use_grouped_gemm=False),
        tokenizer=SimpleNamespace(build=tokenizer_build),
        hf_assets_path="unused-local-assets",
        maybe_log=Mock(),
    )
    return trainer_module.Trainer, config, model_build, tokenizer_build


@pytest.mark.parametrize("negative", [False, True])
def test_trainer_rejects_native_padding_idx_that_aliases_eos(
    monkeypatch, tokenizer, recwarn, negative
):
    vocab_size = load_model_spec(
        "llama3/debugmodel.yaml"
    ).model.tok_embeddings.num_embeddings
    padding_idx = tokenizer.eos_id - vocab_size if negative else tokenizer.eos_id
    trainer, config, model_build, tokenizer_build = _construct_until_model_build(
        monkeypatch, tokenizer, padding_idx
    )

    with pytest.raises(
        ValueError, match="padding_idx=None and zero_padded_inputs=True"
    ):
        trainer(config)

    embedding_config = config.model_spec.model.tok_embeddings
    assert not recwarn
    assert embedding_config.padding_idx == padding_idx
    assert embedding_config._tokenizer_eos_id is None
    assert embedding_config.zero_padded_inputs is False
    assert not uses_physical_embedding_padding(embedding_config)
    model_build.assert_not_called()
    tokenizer_build.assert_called_once_with(tokenizer_path="unused-local-assets")


@pytest.mark.parametrize("use_default_padding", [True, False])
def test_trainer_binds_eos_without_changing_distinct_padding(
    monkeypatch, tokenizer, recwarn, use_default_padding
):
    padding_idx = None
    if not use_default_padding:
        padding_idx = 0 if tokenizer.eos_id != 0 else 1
    trainer, config, model_build, tokenizer_build = _construct_until_model_build(
        monkeypatch, tokenizer, padding_idx
    )

    with pytest.raises(RuntimeError, match="model build reached"):
        trainer(config)

    embedding_config = config.model_spec.model.tok_embeddings
    assert not recwarn
    assert embedding_config._tokenizer_eos_id == tokenizer.eos_id
    assert not uses_physical_embedding_padding(embedding_config)
    model_build.assert_called_once_with()
    tokenizer_build.assert_called_once_with(tokenizer_path="unused-local-assets")


def test_paired_llmf_37b_config_uses_explicit_physical_padding():
    # Resolve only the configuration tree. This does not construct the 37B model.
    resolved = resolve("experiments/gift_37b_crop_sft.yaml")
    model_config = resolved["materialized_model"]
    assert model_config.tok_embeddings.padding_idx is None
    assert model_config.tok_embeddings.zero_padded_inputs is True

    bind_embedding_eos_id(model_config, eos_id=2)

    assert model_config.tok_embeddings.padding_idx is None
    assert uses_physical_embedding_padding(model_config.tok_embeddings)


def test_paired_llmf_37b_embedding_keeps_legacy_padding_when_shrunk():
    # Keep the paired production config while shrinking only the embedding table.
    resolved = resolve("experiments/gift_37b_crop_sft.yaml")
    model_config = resolved["materialized_model"]
    embedding_config = model_config.tok_embeddings._copy(
        num_embeddings=8, embedding_dim=4
    )
    bind_embedding_eos_id(embedding_config, eos_id=2)

    torch.manual_seed(107)
    embedding = embedding_config.build()
    embedding.init_states()
    assert embedding.padding_idx is None

    torch.manual_seed(107)
    reference = torch.nn.Embedding(8, 4)
    with torch.no_grad():
        torch.nn.init.normal_(reference.weight, std=0.006)

    torch.testing.assert_close(embedding.weight, reference.weight, rtol=0, atol=0)
    tokens = torch.tensor([2, 1])
    torch.testing.assert_close(embedding(tokens), reference(tokens), rtol=0, atol=0)
    embedding(tokens).sum().backward()
    reference(tokens).sum().backward()
    torch.testing.assert_close(
        embedding.weight.grad, reference.weight.grad, rtol=0, atol=0
    )
    assert torch.count_nonzero(embedding.weight.grad[2]) > 0


def test_eos_binding_traverses_frozen_embedding_config(tokenizer):
    model_config = load_model_spec("llama3/debugmodel.yaml").model
    embedding_config = model_config.tok_embeddings
    embedding_config.padding_idx = None
    embedding_config.zero_padded_inputs = True
    frozen_embedding = FrozenConfig(inner=embedding_config)
    model_config.tok_embeddings = frozen_embedding

    bind_embedding_eos_id(model_config, tokenizer.eos_id)

    assert frozen_embedding.inner._tokenizer_eos_id == tokenizer.eos_id
    assert uses_physical_embedding_padding(frozen_embedding.inner)
    assert frozen_embedding._copy().inner._tokenizer_eos_id == tokenizer.eos_id
