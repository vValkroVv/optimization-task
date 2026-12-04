"""Native SFT cursors preserve row order across worker and epoch boundaries."""

import itertools

import numpy as np
import pytest
import torch
from streaming.base import MDSWriter

from tests.unit_tests.streaming_helpers import (
    install_single_process_shm_gather,
    StubTokenizer,
)
from torchtitan.config.schema.datasets.streaming.text.configs import (
    StreamingTextDatasetConfig,
    TextStreamConfig,
)
from torchtitan.datasets.streaming.text.dataloader import StreamingTextDataLoader
from torchtitan.distributed.data_world import DataWorld


def _build_loader(path, workers, sft_mode, persistent_workers=False):
    return StreamingTextDataLoader.Config(
        dataset=StreamingTextDatasetConfig(
            streams=[TextStreamConfig(local=str(path))],
            num_canonical_nodes=1,
            shuffle=True,
            shuffle_seed=29,
        ),
        sft_mode=sft_mode,
        infinite=True,
        num_workers=workers,
        persistent_workers=persistent_workers,
    ).build(
        data_world=DataWorld(rank=0, world_size=1),
        tokenizer=StubTokenizer(),
        seq_len=4,
        local_batch_size=2,
    )


@pytest.mark.parametrize("workers,persistent", [(0, False), (2, False), (2, True)])
@pytest.mark.parametrize("save_batches", [1, 4, 5])
def test_sft_rows_survive_mid_epoch_and_boundary_resume(
    tmp_path, monkeypatch, workers, persistent, save_batches
):
    install_single_process_shm_gather(monkeypatch)
    with MDSWriter(
        out=str(tmp_path),
        columns={"tokens": "bytes", "labels": "bytes", "dtype": "int8"},
    ) as writer:
        for index in range(8):
            row = np.array(
                [10 + index, 20 + index, 30 + index, 40 + index], dtype=np.int32
            )
            writer.write({"tokens": row.tobytes(), "labels": row.tobytes(), "dtype": 3})

    incoming = torch.get_rng_state()
    try:
        loader = _build_loader(tmp_path, workers, True, persistent)
        iterator = iter(loader)
        for _ in range(save_batches):
            next(iterator)
        state = loader.state_dict()
        expected = [
            (inputs["input"].clone(), labels.clone())
            for inputs, labels in itertools.islice(iterator, 3)
        ]
        resumed = _build_loader(tmp_path, workers, True, persistent)
        resumed.load_state_dict(state)
        actual = list(itertools.islice(iter(resumed), 3))
        assert len(actual) == len(expected) == 3
        for (inputs, labels), (expected_inputs, expected_labels) in zip(
            actual, expected, strict=True
        ):
            torch.testing.assert_close(inputs["input"], expected_inputs, rtol=0, atol=0)
            torch.testing.assert_close(labels, expected_labels, rtol=0, atol=0)
        # A reused loader may already have advanced its shared epoch counter.
        iterator.close()
        loader.load_state_dict(state)
        replayed = list(itertools.islice(iter(loader), 3))
        assert len(replayed) == len(expected) == 3
        for (inputs, labels), (expected_inputs, expected_labels) in zip(
            replayed, expected, strict=True
        ):
            torch.testing.assert_close(inputs["input"], expected_inputs, rtol=0, atol=0)
            torch.testing.assert_close(labels, expected_labels, rtol=0, atol=0)
    finally:
        torch.set_rng_state(incoming)


def test_pretraining_iterator_keeps_inherited_rng_behavior(tmp_path, monkeypatch):
    install_single_process_shm_gather(monkeypatch)
    with MDSWriter(
        out=str(tmp_path), columns={"tokens": "bytes", "dtype": "int8"}
    ) as writer:
        writer.write(
            {"tokens": np.array([10, 11, 12, 13], dtype=np.int32).tobytes(), "dtype": 3}
        )
        writer.write(
            {"tokens": np.array([20, 21, 22, 23], dtype=np.int32).tobytes(), "dtype": 3}
        )
    incoming = torch.get_rng_state()
    try:
        loader = _build_loader(tmp_path, 0, False)
        next(iter(loader))
        assert not torch.equal(torch.get_rng_state(), incoming)
    finally:
        torch.set_rng_state(incoming)
