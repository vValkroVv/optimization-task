"""CE scalar and element-gradient oracles, including pre-forward execution scaling."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.utils import make_loss_metadata
from torchtitan.components.batch import (
    input_horizon_mask,
    prepare_decoder_batch,
    shift_mtp_labels,
    split_pipeline_batch,
)
from torchtitan.components.loss import ChunkedCELoss, CrossEntropyLoss, MTPLoss
from torchtitan.config import ParallelismConfig
from torchtitan.datasets.streaming.text.collators import TextSFTCollator
from torchtitan.models.common.attention import AttentionMaskKind, MaskType


def fixture():
    torch.manual_seed(905)
    hidden = torch.randn(3, 7, 4)
    weight = torch.randn(6, 4) / 3
    labels = torch.tensor(
        [
            [1, 2, -100, 3, -100, -100, -100],
            [-100, 1, 2, -100, -100, -100, -100],
            [-100] * 7,
        ]
    )
    physical = torch.tensor(
        [[1] * 5 + [0] * 2, [1] * 7, [1] * 3 + [0] * 4], dtype=torch.bool
    )
    positions = torch.tensor(
        [[0, 1, 2, 0, 1, 0, 1], [0, 1, 2, 3, 0, 1, 2], [0, 1, 2, 0, 1, 2, 3]]
    )
    return hidden, weight, labels, physical, positions, torch.tensor([4, 3, 1])


def oracle(logits, labels, physical, positions, raw, mode, eps):
    losses = F.cross_entropy(
        logits.float().flatten(0, 1), labels.flatten(), reduction="none"
    ).view_as(labels)
    losses = losses + eps * logits.float().logsumexp(-1).square() * (labels != -100)
    return (losses.sum(-1) / raw.clamp_min(1)).mean()


def _prepare_metadata(data, labels, *, num_mtp_heads=0):
    decoder = SimpleNamespace(
        training=True,
        _num_mtp_heads=num_mtp_heads,
        _needs_token_labels_mask=True,
        _needs_mtp_horizons=True,
        attention_config=SimpleNamespace(
            mask_type=MaskType.BLOCK_CAUSAL,
            attention_mask_kind=AttentionMaskKind.VARLEN,
        ),
    )
    _, _, _, kwargs = prepare_decoder_batch(
        data,
        labels,
        [decoder],
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=ParallelismConfig(),
        needs_hidden_z_weights=False,
        needs_final_hidden_z_weights=False,
        sft_mode=True,
    )
    return kwargs["batch_metadata"]


@pytest.mark.parametrize("mode", ["reference_rows"])
@pytest.mark.parametrize("chunks", [0, 1, 2, 3])
@pytest.mark.parametrize("execution_scale", [1.0, 0.37])
def test_ce_scalar_and_element_gradients(mode, chunks, execution_scale, compiled=False):
    hidden, weight, labels, physical, positions, raw = fixture()
    expected_hidden = hidden.clone().requires_grad_()
    expected_weight = weight.clone().requires_grad_()
    expected = oracle(
        F.linear(expected_hidden, expected_weight),
        labels,
        physical,
        positions,
        raw,
        mode,
        0.03,
    )
    expected = expected * execution_scale
    expected.backward()
    actual_hidden = hidden.clone().requires_grad_()
    head = torch.nn.Linear(4, 6, bias=False)
    head.weight.data.copy_(weight)
    from torchtitan.config import CompileConfig

    compile_config = (
        CompileConfig(enable=True, components=["loss"], backend="aot_eager")
        if compiled
        else None
    )
    loss = (
        ChunkedCELoss.Config(num_chunks=chunks, z_loss_eps=0.03).build(
            compile_config=compile_config
        )
        if chunks
        else CrossEntropyLoss.Config(z_loss_eps=0.03).build(
            compile_config=compile_config
        )
    )
    if chunks:
        loss.set_lm_head(head)
    loss.execution_scale = execution_scale
    values = []
    for part in [slice(None)]:
        metadata = make_loss_metadata(labels[part], counts=raw[part])
        features = actual_hidden[part]
        value = loss(
            features if chunks else head(features),
            labels[part],
            batch_metadata=metadata,
        )
        value.backward()
        values.append(value.detach())
    torch.testing.assert_close(torch.stack(values).sum(), expected.detach())
    torch.testing.assert_close(actual_hidden.grad, expected_hidden.grad)
    torch.testing.assert_close(head.weight.grad, expected_weight.grad)


@pytest.mark.parametrize("mode", ["reference_rows"])
@pytest.mark.parametrize("chunks", [1, 3])
def test_mtp_head_denominators_and_gradients(mode, chunks):
    hidden, weight, labels, physical, positions, raw = fixture()
    stacked = torch.stack((hidden, hidden * 1.7, hidden * 0.4)).requires_grad_()
    reference = stacked.detach().clone().requires_grad_()
    expected_weight = weight.clone().requires_grad_()
    targets = [labels] + [shift_mtp_labels(labels, k, positions) for k in (1, 2)]
    expected = sum(
        scale
        * oracle(
            F.linear(reference[k], expected_weight),
            target,
            physical,
            positions,
            raw if k == 0 else (target != -100).sum(-1),
            mode,
            0.02,
        )
        for k, (scale, target) in enumerate(zip([1.0, 0.3, 0.7], targets))
    )
    expected.backward()
    head = torch.nn.Linear(4, 6, bias=False)
    head.weight.data.copy_(weight)
    loss = MTPLoss.Config(
        num_chunks=chunks, z_loss_eps=0.02, loss_weights=[0.3, 0.7]
    ).build()
    loss.set_lm_head(head)
    metadata = _prepare_metadata(
        {
            "input": torch.ones_like(labels),
            "positions": positions,
            "token_mask": physical,
            "token_labels_mask": physical,
            "pre_shift_target_counts": raw,
        },
        labels,
        num_mtp_heads=2,
    )
    value = loss(
        stacked,
        labels,
        batch_metadata=metadata,
    )
    value.backward()
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(stacked.grad, reference.grad)
    torch.testing.assert_close(head.weight.grad, expected_weight.grad)


def test_stored_padding_preserves_width_labels_and_real_eos():
    sample = {
        "tokens": torch.tensor([1, 7, 2, 2, 2, 2]),
        "labels": torch.tensor([-100, 7, 2, -100, -100, -100]),
        "seq_length": 3,
    }
    legacy, legacy_labels = TextSFTCollator(seq_len=8, pad_token_id=2)([sample])
    corrected, labels = TextSFTCollator(seq_len=8, pad_token_id=2)([sample])
    assert corrected["input"].shape == (1, 6)
    assert corrected["token_mask"].tolist() == [[True, True, True, False, False, False]]
    torch.testing.assert_close(legacy["token_mask"], corrected["token_mask"])
    assert corrected["input"][0, 2] == 2
    torch.testing.assert_close(labels, legacy_labels)
    torch.testing.assert_close(
        corrected["pre_shift_target_counts"], legacy["pre_shift_target_counts"]
    )


@pytest.mark.parametrize("length", [-1, 7, True, 3.0, torch.tensor(3.0)])
def test_stored_length_validation(length):
    sample = {
        "tokens": torch.tensor([1, 2, 2, 2, 2, 2]),
        "labels": torch.tensor([-100, 2, -100, -100, -100, -100]),
        "seq_length": length,
    }
    for _ in range(1):
        with pytest.raises(ValueError, match="seq_length"):
            TextSFTCollator(seq_len=8)([sample])


def test_missing_length_and_supervised_tail_rejected():
    sample = {
        "tokens": torch.tensor([1, 2, 3, 4]),
        "labels": torch.tensor([-100, 2, 3, 4]),
    }
    collator = TextSFTCollator(seq_len=8)
    data, labels = collator([sample])
    assert data["token_mask"].all()
    torch.testing.assert_close(labels, torch.tensor([[2, 3, 4, -100]]))
    with pytest.raises(ValueError, match="supervised labels"):
        collator([{**sample, "seq_length": 2}])


def test_horizon_is_distinct_from_ce_and_physical_mask():
    physical = torch.tensor([[1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    positions = torch.tensor([[0, 1, 2, 0, 1, 0]])
    assert input_horizon_mask(physical, positions, 1, token_mask=physical).tolist() == [
        [True, True, False, True, False, False]
    ]
    assert input_horizon_mask(physical, positions, 2, token_mask=physical).tolist() == [
        [True, False, False, False, False, False]
    ]
    assert physical.tolist() == [[True, True, True, True, True, False]]


@pytest.mark.parametrize("mode", ["reference_rows"])
@pytest.mark.parametrize("chunks", [0, 3])
def test_compiled_ce_policy_scalar_and_element_gradients(mode, chunks):
    test_ce_scalar_and_element_gradients(
        mode, chunks, execution_scale=0.37, compiled=True
    )


def test_trainer_supplies_execution_scale_before_forward():
    from torchtitan.callbacks.base import Event
    from tests.unit_tests.test_trainer_sample_loss import _trainer

    trainer = _trainer(CrossEntropyLoss.Config())
    trainer._batch_pad_token_id = 0
    trainer.callbacks.handler = SimpleNamespace(
        callbacks=[], schedule={Event.batch_prepared: ()}
    )
    model = trainer.model_parts[0]
    model._num_mtp_heads = 0
    model._needs_token_labels_mask = True
    model.attention_config = SimpleNamespace(
        mask_type=MaskType.CAUSAL, attention_mask_kind=AttentionMaskKind.NONE
    )
    state = trainer.aux_loss._states[0]
    seen = []
    model.register_forward_pre_hook(
        lambda *_: seen.append(
            (state.execution_scale.clone(), trainer.loss_fn.execution_scale)
        )
    )
    trainer.forward_backward_step(
        input_dict={
            "input": torch.tensor([[1, 2, 3, 4]]),
            "token_mask": torch.ones(1, 4, dtype=torch.bool),
            "token_labels_mask": torch.tensor([[False, True, True, False]]),
            "pre_shift_target_counts": torch.tensor([2], dtype=torch.int64),
        },
        labels=torch.tensor([[2, 3, -100, -100]]),
    )
    ((aux_scale, loss_scale),) = seen
    torch.testing.assert_close(aux_scale, torch.tensor(0.5))
    assert loss_scale == 0.5


def test_split_metadata_keeps_local_row_counts_int64():
    _, _, labels, physical, positions, raw = fixture()
    inputs = {
        "input": torch.ones_like(labels),
        "positions": positions,
        "token_mask": physical,
        "token_labels_mask": torch.tensor(
            [
                [True, True, True, True, False, False, False],
                [False, True, True, False, True, False, False],
                [True, False, False, False, False, False, False],
            ]
        ),
        "pre_shift_target_counts": raw,
    }
    for row, (data, target) in enumerate(
        split_pipeline_batch(inputs, labels, batch_size=3, num_microbatches=3)
    ):
        metadata = _prepare_metadata(data, target)
        torch.testing.assert_close(data["pre_shift_target_counts"], raw[row : row + 1])
        torch.testing.assert_close(
            metadata.ce_weights, (target != -100).float() / raw[row]
        )
        torch.testing.assert_close(metadata.token_mask, data["token_mask"])
