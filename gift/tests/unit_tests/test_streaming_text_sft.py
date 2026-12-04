"""Contracts for unpacked text SFT: source masks, dynamic padding and resume."""

from typing import Any

import pytest
import torch

pytest.importorskip("streaming")

import numpy as np
from streaming.base import MDSWriter, Stream

from tests.unit_tests.streaming_helpers import StubTokenizer
from torchtitan.datasets.streaming.text import collators
from torchtitan.config.schema.datasets.streaming.text.configs import (
    StreamingTextDatasetConfig,
    TextStreamConfig,
)
from torchtitan.datasets.streaming.text.dataloader import StreamingTextDataLoader
from torchtitan.datasets.streaming.text.datasets import StreamingTextDataset
from torchtitan.distributed.data_world import DataWorld


def _collator(**kwargs: Any) -> Any:
    return collators.TextSFTCollator(**kwargs)


def _sample(tokens: Any, labels: Any) -> Any:
    return {"tokens": torch.tensor(tokens), "labels": torch.tensor(labels)}


def _write_mds(path: Any, rows: Any, *, dtype: Any = np.int64, code: Any = 2) -> None:
    with MDSWriter(
        out=str(path), columns={"tokens": "bytes", "labels": "bytes", "dtype": "int8"}
    ) as writer:
        for tokens, labels in rows:
            writer.write(
                {
                    "tokens": np.asarray(tokens, dtype=dtype).tobytes(),
                    "labels": np.asarray(labels, dtype=dtype).tobytes(),
                    "dtype": code,
                }
            )


def _loader(path: Any, *, tokenizer: Any = None, **kwargs: Any) -> Any:
    config = StreamingTextDataLoader.Config(
        dataset=StreamingTextDatasetConfig(
            streams=[TextStreamConfig(local=str(path))],
            num_canonical_nodes=1,
            shuffle=False,
        ),
        sft_mode=True,
        num_workers=0,
        drop_last=True,
        infinite=False,
        **kwargs,
    )
    return config.build(
        data_world=DataWorld(rank=0, world_size=1),
        tokenizer=StubTokenizer() if tokenizer is None else tokenizer,
        seq_len=8,
        local_batch_size=2,
    )


def test_dynamic_right_padding_preserves_shifted_source_supervision() -> None:
    inputs, labels = _collator(seq_len=12, pad_token_id=77, padding_multiple=4)(
        [
            _sample([10, 11, 12, 13, 14], [-100, -100, 12, 13, 14]),
            _sample([21, 22], [21, -100]),
        ]
    )
    assert inputs["input"].tolist() == [
        [10, 11, 12, 13, 14, 77, 77, 77],
        [21, 22, 77, 77, 77, 77, 77, 77],
    ]
    assert labels.tolist() == [
        [-100, 12, 13, 14, -100, -100, -100, -100],
        [-100] * 8,
    ]
    assert inputs["pre_shift_target_counts"].tolist() == [3, 1]
    assert inputs["token_mask"].tolist() == [
        [True] * 5 + [False] * 3,
        [True] * 2 + [False] * 6,
    ]
    assert inputs["positions"].tolist() == [list(range(8)), list(range(8))]
    assert inputs["input"].dtype == labels.dtype == torch.int64
    assert inputs["positions"].dtype == torch.int32


def test_default_padding_and_truncation_preserve_aligned_masks() -> None:
    inputs, labels = _collator(seq_len=4)(
        [
            _sample([10, 11, 12, 13, 14], [-100, 11, -100, 13, 14]),
            _sample([20, 21], [-100, 21]),
        ]
    )
    assert inputs["input"].tolist() == [[10, 11, 12, 13], [20, 21, 0, 0]]
    assert labels.tolist() == [[11, -100, 13, -100], [21, -100, -100, -100]]


@pytest.mark.parametrize(
    "sample",
    [
        _sample([1, 2], [-100, -100]),
        _sample([1, 2, 3], [-100, -100, 3]),
    ],
)
def test_all_ignored_after_truncation_is_rejected(sample: Any) -> None:
    with pytest.raises(ValueError):
        _collator(seq_len=2)([sample])


def test_original_mismatched_lengths_are_rejected_before_truncation() -> None:
    with pytest.raises(ValueError):
        _collator(seq_len=2)([_sample([1, 2, 3], [1, 2, 3, 4])])


@pytest.mark.parametrize("dtype,code", [(np.int64, 2), (np.int32, 3)])
def test_real_mds_decodes_signed_labels_and_truncates(
    tmp_path: Any, dtype: Any, code: Any
) -> None:
    _write_mds(
        tmp_path, [([10, 11, 12, 13], [-100, -100, 12, 13])], dtype=dtype, code=code
    )
    dataset = StreamingTextDataset(
        streams=[Stream(local=str(tmp_path))], seq_len=3, sft_mode=True
    )
    sample = dataset[0]
    assert sample["tokens"].tolist() == [10, 11, 12]
    assert sample["labels"].tolist() == [-100, -100, 12]


def _batch_values(batch: Any) -> Any:
    inputs, labels = batch
    return {key: value.tolist() for key, value in inputs.items()}, labels.tolist()


def test_real_mds_loader_full_batches_variable_width_and_checkpoint_resume(
    tmp_path: Any,
) -> None:
    rows = [
        ([10, 11, 12], [-100, 11, 12]),
        ([20, 21], [20, -100]),
        ([30, 31, 32, 33, 34], [-100, 31, 32, 33, 34]),
        ([40], [40]),
        ([50, 51], [-100, 51]),
        ([60, 61], [-100, 61]),
        ([70, 71], [-100, 71]),
    ]
    _write_mds(tmp_path, rows)
    loader = _loader(tmp_path, padding_multiple=2, pad_token_id=77)
    iterator = iter(loader)
    first_inputs, first_labels = next(iterator)
    assert first_inputs["input"].tolist() == [[10, 11, 12, 77], [20, 21, 77, 77]]
    assert first_labels.tolist() == [[11, 12, -100, -100], [-100] * 4]
    state = loader.state_dict()
    remaining = [_batch_values(batch) for batch in iterator]
    resumed = _loader(tmp_path, padding_multiple=2, pad_token_id=77)
    resumed.load_state_dict(state)
    assert [_batch_values(batch) for batch in resumed] == remaining
    assert [len(labels) for _, labels in remaining] == [2, 2]
    assert [len(labels[0]) for _, labels in remaining] == [6, 2]
    assert remaining[1][0]["input"] == [[50, 51], [60, 61]]
    assert remaining[1][1] == [[51, -100], [61, -100]]


@pytest.mark.parametrize("rates", [{"vanilla_fim": 0.1}, {"syntax_aware_fim": 0.1}])
def test_sft_rejects_enabled_fim(tmp_path: Any, rates: Any) -> None:
    _write_mds(tmp_path, [([1, 2], [-100, 2])])
    with pytest.raises(ValueError, match="FIM|fim"):
        config = StreamingTextDataLoader.Config(
            sft_mode=True,
            dataset=StreamingTextDatasetConfig(
                streams=[TextStreamConfig(local=str(tmp_path))], fim_rates=rates
            ),
        )
        config.build(
            data_world=DataWorld(rank=0, world_size=1),
            tokenizer=StubTokenizer(),
            seq_len=8,
            local_batch_size=1,
        )


def test_sft_dataset_rejects_token_transforms(tmp_path: Any) -> None:
    from tests.unit_tests.test_streaming_text_dataset import RecordingTransform

    _write_mds(tmp_path, [([1, 2], [-100, 2])])
    with pytest.raises(ValueError, match="transform|SFT|sft"):
        StreamingTextDataset(
            streams=[Stream(local=str(tmp_path))],
            seq_len=2,
            sft_mode=True,
            transforms=[RecordingTransform()],
        )
