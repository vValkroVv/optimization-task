"""Actual HF producers preserve physical EOS validity through model preparation."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset

from tests.unit_tests.config_helpers import load_model_spec
from tests.unit_tests.sft_validation_helpers import _validator
from tests.unit_tests.test_embedding_physical_integration import EOS, _decoder
from torchtitan.components.batch import prepare_decoder_batch
from torchtitan.config import ParallelismConfig
from torchtitan.datasets.hf.configs import DatasetConfig
from torchtitan.datasets.hf.text_datasets import (
    DATASETS,
    ChatDataset,
    HuggingFaceTextDataLoader,
)
from torchtitan.datasets.hf.multimodal.mm_collator import MultiModalCollator
from torchtitan.datasets.hf.multimodal.mm_datasets import MM_DATASETS, MMDataLoader
from torchtitan.models.common.embeddings.token_embeddings import bind_embedding_eos_id


@pytest.fixture(autouse=True)
def _cpu_validator_device(monkeypatch):
    from torchtitan.components import validate

    monkeypatch.setattr(validate.utils, "device_type", "cpu")


class _Tokenizer:
    eos_id = EOS
    pad_id = EOS
    image_id = 14
    video_id = 15
    TOKEN_FIELDS = ("image", "video")

    def encode(self, text, **kwargs):
        # Raw token windows include EOS in physical prompt positions.
        return [1, EOS, 3, 4, EOS]

    def apply_chat_template(self, messages, *, add_generation_prompt=False):
        return "prompt" if add_generation_prompt else "complete"


class _ChatTokenizer(_Tokenizer):
    def encode(self, text, **kwargs):
        return [1, EOS, 3] if text == "prompt" else [1, EOS, 3, 4, EOS]


def _prepare(data, labels, model):
    return prepare_decoder_batch(
        data,
        labels,
        [model],
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=ParallelismConfig(),
        needs_hidden_z_weights=False,
        needs_final_hidden_z_weights=False,
    )


def _run_and_validate(data, labels, model):
    inputs, targets, extra_inputs, extra_kwargs = _prepare(data, labels, model)
    captured = []
    hook = model.layers["0"].register_forward_pre_hook(
        lambda _, args: captured.append(args[0])
    )
    output = model(inputs, **extra_inputs, **extra_kwargs)
    assert torch.isfinite(output).all()
    output.square().sum().backward()
    assert model.tok_embeddings.weight.grad[EOS].count_nonzero() > 0
    hook.remove()
    physical_mask = data.get("token_mask")
    if physical_mask is not None:
        assert captured[0][~physical_mask].count_nonzero() == 0
    validator = _validator([(data, labels)], sft_mode=False)
    validator.validate([model], 1)
    validator.metrics_processor.log_validation.assert_called_once()
    return captured[0]


def test_actual_hf_text_loader_to_decoder_and_validator(monkeypatch):
    monkeypatch.setitem(
        DATASETS,
        "physical_test",
        DatasetConfig(
            path="in-memory",
            loader=lambda _: Dataset.from_dict({"text": ["one", "two"]}),
            sample_processor=lambda row: row["text"],
        ),
    )
    loader = HuggingFaceTextDataLoader(
        HuggingFaceTextDataLoader.Config(dataset="physical_test", infinite=False),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=_Tokenizer(),
        seq_len=4,
        local_batch_size=1,
    )
    data, labels = next(iter(loader))
    assert data.get("token_mask") is None
    assert data["input"][0, 1] == EOS
    _run_and_validate(data, labels, _decoder())


def _chat_dataset(rows=3, *, seq_len=6):
    return ChatDataset(
        Dataset.from_dict({"row": list(range(rows))}),
        tokenizer=_ChatTokenizer(),
        sample_processor=lambda _: [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ],
        seq_len=seq_len,
    )


def test_chat_physical_mask_survives_pending_example_resume_and_legacy_state():
    dataset = _chat_dataset()
    iterator = iter(dataset)
    data, labels = next(iterator)
    assert data["token_mask"].tolist() == [True] * 4 + [False] * 2
    assert data["input"][1] == EOS and labels[1] == -100
    assert data["input"][-1] == EOS
    state = deepcopy(dataset.state_dict())
    assert state["pending_input_ids"]
    assert not any("mask" in key for key in state)
    resumed = _chat_dataset()
    resumed.load_state_dict(state)
    expected = list(iterator)
    actual = list(resumed)
    assert len(expected) == len(actual) == 2
    for (left, ll), (right, rl) in zip(expected, actual, strict=True):
        for key in left:
            torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
        torch.testing.assert_close(ll, rl, rtol=0, atol=0)
    batched = {key: value[None] for key, value in data.items()}
    _run_and_validate(batched, labels[None], _decoder())
    # An exactly full packed buffer has no padding, independent of prompt labels.
    full, _ = next(iter(_chat_dataset(rows=2, seq_len=8)))
    assert full["token_mask"].all()


def _mm_sample(sample, **kwargs):
    tokens = torch.tensor(sample["tokens"])
    return {
        "input_ids": tokens,
        "labels": torch.tensor([-100, -100] + sample["tokens"][2:]),
        "positions": torch.arange(tokens.numel()),
    }


def test_actual_hf_multimodal_loader_to_qwen_and_validator(monkeypatch):
    monkeypatch.setitem(
        MM_DATASETS,
        "physical_test",
        DatasetConfig(
            path="in-memory",
            loader=lambda _: Dataset.from_dict({"tokens": [[1, EOS, 3, EOS]]}),
            sample_processor=_mm_sample,
        ),
    )
    loader = MMDataLoader(
        MMDataLoader.Config(
            dataset="physical_test",
            infinite=False,
            max_images_per_batch=4,
            patch_size=2,
            temporal_patch_size=1,
            spatial_merge_size=1,
            min_pixels=4,
            max_pixels=4,
            image_mean=(0.0, 0.0, 0.0),
            image_std=(1.0, 1.0, 1.0),
        ),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=_Tokenizer(),
        seq_len=8,
        local_batch_size=2,
    )
    data, labels = next(iter(loader))
    assert data["token_mask"].tolist() == [[True] * 4 + [False] * 4, [False] * 8]
    assert data["input"][0, 1] == EOS and labels[0, 0] == -100
    config = load_model_spec(
        "qwen3_vl/debugmodel.yaml", {"config": {"vocab_size": 16}}
    ).model
    config.tok_embeddings.padding_idx = None
    config.tok_embeddings.zero_padded_inputs = True
    bind_embedding_eos_id(config, EOS)
    model = config.build()
    model.init_states()
    _run_and_validate(data, labels, model)


@pytest.mark.parametrize("source_length", [5, 6, 8])
def test_multimodal_full_inputs_omit_physical_mask_but_preserve_supervision(
    source_length,
):
    collator = MultiModalCollator(
        batch_size=1,
        seq_len=5,
        max_images_per_batch=8,
        patch_size=2,
        temporal_patch_size=1,
        spatial_merge_size=1,
        tokenizer=_Tokenizer(),
    )
    tokens = torch.arange(source_length)
    tokens[2] = EOS
    source_labels = tokens.clone()
    source_labels[:2] = -100
    data, labels = collator(
        [
            {
                "input_ids": tokens,
                "labels": source_labels,
                "positions": torch.arange(source_length),
            }
        ]
    )
    assert data["token_mask"] is None
    torch.testing.assert_close(data["input"], tokens[None, :5])
    torch.testing.assert_close(
        data["token_labels_mask"], torch.tensor([[False, False, True, True, True]])
    )
    torch.testing.assert_close(data["pre_shift_target_counts"], torch.tensor([3]))
    expected_labels = torch.tensor(
        [[-100, EOS, 3, 4, -100 if source_length == 5 else 5]]
    )
    torch.testing.assert_close(labels, expected_labels)


def test_multimodal_original_lengths_cover_images_videos_truncation_and_dummy_rows():
    collator = MultiModalCollator(
        batch_size=3,
        seq_len=5,
        max_images_per_batch=8,
        patch_size=2,
        temporal_patch_size=1,
        spatial_merge_size=1,
        tokenizer=_Tokenizer(),
    )
    samples = [
        {
            "input_ids": torch.tensor([EOS, 14, EOS]),
            "labels": torch.full((3,), -100),
            "positions": torch.arange(3),
            "pixel_values": [torch.ones(1, 2, 2, 3)],
        },
        {
            "input_ids": torch.tensor([EOS, 15, 15, 3, EOS, 4, 5]),
            "labels": torch.full((7,), -100),
            "positions": torch.arange(7),
            "pixel_values_videos": [torch.ones(2, 2, 2, 3)],
        },
    ]
    data, _ = collator(samples)
    assert data["token_mask"].tolist() == [
        [True, True, True, False, False],
        [True] * 5,
        [False] * 5,
    ]
    assert data["pixel_values"].shape[0] == 1
    assert data["pixel_values_videos"].shape[0] == 1
    assert data["grid_thw"].tolist() == [[1, 1, 1]]
    assert data["grid_thw_videos"].tolist() == [[2, 1, 1]]
    collator.max_images_per_batch = 1
    filtered, _ = collator(deepcopy(samples))
    assert filtered["token_mask"].tolist() == [
        [True, True, True, False, False],
        [False] * 5,
        [False] * 5,
    ]
    assert filtered["pixel_values_videos"] is None
