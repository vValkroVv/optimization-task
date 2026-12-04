"""Sequence warmup preserves shifted SFT targets and document boundaries."""

from types import SimpleNamespace

import pytest
import torch

from torchtitan.callbacks.builtin.seq_length_warmup import SeqLengthWarmup
from torchtitan.datasets.streaming.text.collators import (
    TextPretrainCollator,
    TextSFTCollator,
)


def test_sft_warmup_keeps_target_for_removed_next_input_and_reports_counts() -> None:
    """The callback keeps aligned labels and recounts the retained raw prefix."""
    samples = [
        {"tokens": torch.arange(6), "labels": torch.tensor([1, -100, 2, 3, -100, 4])},
        {"tokens": torch.arange(6), "labels": torch.tensor([1, -100, -100, 2, 3, 4])},
    ]
    inputs, labels = TextSFTCollator(seq_len=6)(samples)
    original_inputs = {name: value.clone() for name, value in inputs.items()}
    original_labels = labels.clone()
    metrics = []
    state = SimpleNamespace(
        input_dict=inputs,
        labels=labels,
        step=0,
        trainer=SimpleNamespace(
            config=SimpleNamespace(training=SimpleNamespace(seq_len=6)),
            parallel_dims=SimpleNamespace(seq_len_divisor=1),
        ),
        record_all=metrics.append,
    )

    warmup = SeqLengthWarmup(
        SeqLengthWarmup.Config(min_seq_len=3, warmup_steps=1, emit_metrics=True)
    )
    warmup.after_dataloader(state)

    assert state.input_dict is not inputs
    assert state.labels is not labels
    torch.testing.assert_close(
        state.labels,
        torch.tensor([[-100, 2, 3], [-100, -100, 2]]),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        state.input_dict["pre_shift_target_counts"], torch.tensor([2, 1])
    )
    torch.testing.assert_close(state.input_dict["input"], torch.arange(3).repeat(2, 1))
    torch.testing.assert_close(
        state.input_dict["positions"], torch.arange(3, dtype=torch.int32).repeat(2, 1)
    )
    assert state.input_dict["token_mask"].tolist() == [[True] * 3, [True] * 3]
    for name, value in original_inputs.items():
        torch.testing.assert_close(inputs[name], value, rtol=0, atol=0)
    torch.testing.assert_close(labels, original_labels, rtol=0, atol=0)

    warmup.batch_end(state)
    assert metrics == [
        {
            "seq_length_warmup/curr_seq_len": 3,
            "seq_length_warmup/seq_len_ratio": 0.5,
            "seq_length_warmup/valid_tokens_before": 6,
            "seq_length_warmup/valid_tokens_after": 3,
            "seq_length_warmup/valid_token_ratio_after": 0.5,
        }
    ]


def test_sft_warmup_masks_cutoff_target_across_packed_document_seam() -> None:
    """A removed next input at a packed seam cannot supervise the final logit."""
    samples = [
        {
            "tokens": torch.tensor([1, 5, 2, 1, 6]),
            "labels": torch.tensor([-100, -100, -100, 1, 6]),
        }
    ]
    inputs, labels = TextSFTCollator(
        seq_len=5, packed_sft=True, eos_token_id=2, bos_token_id=1
    )(samples)
    original_labels = labels.clone()
    warmup = SeqLengthWarmup(SeqLengthWarmup.Config(min_seq_len=3))

    shortened, aligned = warmup.truncate(3, inputs, labels)

    assert aligned.tolist() == [[-100, -100, -100]]
    assert shortened["pre_shift_target_counts"].tolist() == [0]
    assert shortened["positions"].tolist() == [[0, 1, 2]]
    torch.testing.assert_close(labels, original_labels, rtol=0, atol=0)


@pytest.mark.parametrize("length", [1, 2, 3, 4])
def test_pretrain_warmup_preserves_raw_prefix_counts(length: int) -> None:
    rows = [
        torch.tensor(row) for row in ([7, 99, 8, 9, 10], [99, 7, 8, 9], [8, 9, 10, 11])
    ]
    inputs, labels = TextPretrainCollator(seq_len=4, eos_token_id=99)(
        [{"tokens": row} for row in rows]
    )
    shortened, aligned = SeqLengthWarmup(
        SeqLengthWarmup.Config(min_seq_len=1)
    ).truncate(length, inputs, labels)
    expected_valid_labels = {
        1: [1, 0, 1],
        2: [1, 2, 2],
        3: [3, 3, 3],
        4: [3, 3, 3],
    }
    assert shortened["pre_shift_target_counts"].tolist() == [length] * len(rows)
    assert (aligned != -100).sum(-1).tolist() == expected_valid_labels[length]
