"""Packed SFT producer and model-config contracts."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from torchtitan.config.build import prepare_document
from torchtitan.config.cli import load_document
from torchtitan.config import ParallelismConfig, TrainingConfig
from torchtitan.config.schema.components.loss import ChunkedCELossConfig
from torchtitan.config.schema.components.validate import ValidatorConfig
from torchtitan.config.schema.datasets.streaming.text.dataloader import (
    StreamingTextDataLoaderConfig,
)
from torchtitan.config.schema.models.common.attention.const import (
    AttentionMaskKind,
    MaskType,
)
from torchtitan.config.schema.trainer import TrainerConfig


def _preset(*, packed=False):
    suffix = "_packed" if packed else ""
    document, _ = load_document(f"configs/experiments/gift_3_5_debug_sft{suffix}.yaml")
    return prepare_document(document)


def _config(
    model,
    *,
    train_packed=False,
    validator_enable=False,
    validator_packed=False,
):
    config = TrainerConfig(
        loss=ChunkedCELossConfig(),
        dataloader=StreamingTextDataLoaderConfig(
            sft_mode=True, packed_sft=train_packed
        ),
        validator=ValidatorConfig(
            enable=validator_enable,
            dataloader=StreamingTextDataLoaderConfig(
                sft_mode=True, packed_sft=validator_packed
            ),
        ),
    )
    issues = config.validate_model(model)
    if issues:
        raise ValueError("; ".join(issue.message for issue in issues))
    return config


def test_packed_sft_requires_sft_mode():
    with pytest.raises(ValueError, match="packed_sft requires sft_mode=True"):
        StreamingTextDataLoaderConfig(packed_sft=True)


def test_trainer_accepts_varlen_packed_training_and_validation_producers():
    model = _preset(packed=True).model_config
    _config(model, train_packed=True)
    _config(model, validator_enable=True, validator_packed=True)


@pytest.mark.parametrize(
    "train_packed,validator_enable,validator_packed",
    [(True, False, False), (False, True, True)],
)
def test_trainer_rejects_packed_producer_with_causal_sft_model(
    train_packed, validator_enable, validator_packed
):
    model = _preset().model_config
    with pytest.raises(ValueError, match="VARLEN.*BLOCK_CAUSAL"):
        _config(
            model,
            train_packed=train_packed,
            validator_enable=validator_enable,
            validator_packed=validator_packed,
        )


def test_disabled_validation_packed_producer_does_not_gate_model():
    _config(
        _preset().model_config,
        validator_enable=False,
        validator_packed=True,
    )


def test_packed_preset_selects_varlen_block_causal_attention():
    ordinary = _preset()
    packed = _preset(packed=True)
    assert not ordinary.trainer_config.dataloader.packed_sft
    assert ordinary.model_config.attention.attention_mask_kind != (
        AttentionMaskKind.VARLEN
    )
    assert packed.trainer_config.dataloader.packed_sft
    assert packed.model_config.attention.attention_mask_kind == (
        AttentionMaskKind.VARLEN
    )
    assert packed.model_config.attention.mask_type == MaskType.BLOCK_CAUSAL


def test_packed_loader_requires_and_passes_tokenizer_boundary_ids(monkeypatch):
    pytest.importorskip("streaming")
    import torchtitan.datasets.streaming.text.dataloader as dataloader_module
    from torchtitan.datasets.streaming.text.dataloader import StreamingTextDataLoader
    from torchtitan.distributed.data_world import DataWorld

    config = StreamingTextDataLoaderConfig(sft_mode=True, packed_sft=True)
    with pytest.raises(ValueError, match="tokenizer.eos_id and tokenizer.bos_id"):
        config.build(
            data_world=DataWorld(rank=0, world_size=1),
            tokenizer=object(),
            seq_len=8,
            local_batch_size=1,
        )

    monkeypatch.setattr(dataloader_module, "build_streams", lambda _: [])
    monkeypatch.setattr(dataloader_module, "StreamingTextDataset", lambda **_: object())
    monkeypatch.setattr(
        dataloader_module, "use_streaming_data_world", lambda _: nullcontext()
    )

    def capture_collator(loader, **kwargs):
        loader.collator = kwargs["collate_fn"]
        loader._loader = SimpleNamespace()

    monkeypatch.setattr(
        StreamingTextDataLoader, "_init_streaming_loader", capture_collator
    )
    loader = config.build(
        data_world=DataWorld(rank=0, world_size=1),
        tokenizer=SimpleNamespace(eos_id=2, bos_id=1),
        seq_len=8,
        local_batch_size=1,
    )
    assert loader.collator.packed_sft
    assert (loader.collator.eos_token_id, loader.collator.bos_token_id) == (2, 1)


def test_schema_accepts_fixed_full_batch_sft_pipeline():
    TrainerConfig(
        loss=ChunkedCELossConfig(),
        training=TrainingConfig(seq_len=128),
        dataloader=StreamingTextDataLoaderConfig(
            sft_mode=True,
            padding_multiple=128,
            drop_last=True,
        ),
        parallelism=ParallelismConfig(pipeline_parallel_degree=2),
    )


@pytest.mark.parametrize("axis", ["tensor", "context"])
def test_schema_rejects_unsupported_sft_parallel_axes(axis):
    with pytest.raises(ValueError, match=f"{axis}_parallel_degree"):
        TrainerConfig(
            loss=ChunkedCELossConfig(),
            dataloader=StreamingTextDataLoaderConfig(sft_mode=True),
            parallelism=ParallelismConfig(**{f"{axis}_parallel_degree": 2}),
        )
