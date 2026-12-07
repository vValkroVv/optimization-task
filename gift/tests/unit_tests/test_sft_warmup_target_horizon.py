"""Warmup retains known targets while counts track retained source positions."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.callbacks.builtin.seq_length_warmup import SeqLengthWarmup
from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.batch import prepare_decoder_batch
from torchtitan.components.loss import CrossEntropyLoss, MTPLoss, IGNORE_INDEX
from torchtitan.config import ParallelismConfig
from torchtitan.datasets.streaming.text.collators import TextSFTCollator
from torchtitan.models.common.attention import AttentionMaskKind, MaskType
from torchtitan.models.common.decoder_blocks import Decoder
from torchtitan.models.common.decoder_blocks.mtp import MTP
from torchtitan.models.common.final_hidden_z_loss import capture_final_hidden_z_loss
from torchtitan.models.common.moe import (
    GroupedExperts,
    MoE,
    TokenChoiceTopKRouter,
)
from torchtitan.models.common.nn_modules import Linear
from torchtitan.models.common.regularization import declare_aux_loss


class _MetadataDecoder(Decoder):
    """Small decoder shell for the production batch-preparation function."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.attention_config = SimpleNamespace(
            mask_type=MaskType.BLOCK_CAUSAL,
            attention_mask_kind=AttentionMaskKind.VARLEN,
        )
        self._num_mtp_heads = 2
        self._needs_token_labels_mask = True
        self._needs_mtp_horizons = True


def _prepare_sft(
    samples: list[dict[str, torch.Tensor]], *, crop: int, packed: bool = False
):
    inputs, labels = TextSFTCollator(
        seq_len=max(sample["tokens"].numel() for sample in samples),
        packed_sft=packed,
        eos_token_id=2 if packed else None,
        bos_token_id=1 if packed else None,
    )(samples)
    inputs, labels = SeqLengthWarmup(SeqLengthWarmup.Config(min_seq_len=crop)).truncate(
        crop, inputs, labels
    )
    _, prepared_labels, _, kwargs = prepare_decoder_batch(
        inputs,
        labels,
        [_MetadataDecoder()],
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=ParallelismConfig(),
        needs_hidden_z_weights=False,
        needs_final_hidden_z_weights=True,
        sft_mode=True,
    )
    return inputs, labels, prepared_labels, kwargs["batch_metadata"]


@pytest.mark.parametrize(
    "first_source_ignored, expected_raw, expected_token_labels_mask",
    [
        (False, 3, [[True, True, True]]),
        (True, 2, [[False, True, True]]),
    ],
)
def test_warmup_mtp_targets_counts_and_vocabulary_z_gradients(
    first_source_ignored, expected_raw, expected_token_labels_mask
):
    labels = torch.tensor([1, 2, 3, 4, 5])
    if first_source_ignored:
        labels[0] = IGNORE_INDEX
    inputs, aligned, targets, metadata = _prepare_sft(
        [{"tokens": torch.arange(5), "labels": labels}], crop=3
    )

    assert aligned.tolist() == [[2, 3, 4]]
    assert inputs["pre_shift_target_counts"].dtype == torch.int64
    assert inputs["pre_shift_target_counts"].tolist() == [expected_raw]
    torch.testing.assert_close(
        metadata.ce_weights, torch.full((1, 3), 1 / expected_raw)
    )
    assert metadata.token_labels_mask.tolist() == expected_token_labels_mask
    assert metadata.mtp_heads[0].input_horizon_mask.tolist() == [[True, True, False]]
    assert metadata.mtp_heads[1].input_horizon_mask.tolist() == [[True, False, False]]

    expected_targets = [
        torch.tensor([[2, 3, 4]]),
        torch.tensor([[3, 4, IGNORE_INDEX]]),
        torch.tensor([[4, IGNORE_INDEX, IGNORE_INDEX]]),
    ]
    torch.testing.assert_close(targets, expected_targets[0], rtol=0, atol=0)

    torch.manual_seed(61)
    hidden = torch.randn(3, 1, 3, 4, requires_grad=True)
    reference_hidden = hidden.detach().clone().requires_grad_()
    head = nn.Linear(4, 6, bias=False)
    reference_weight = head.weight.detach().clone().requires_grad_()
    loss = MTPLoss.Config(
        num_chunks=2, z_loss_eps=0.03, loss_weights=[0.2, 0.3]
    ).build()
    loss.set_lm_head(head)
    actual = loss(hidden, targets, batch_metadata=metadata)
    actual.backward()

    expected = torch.zeros(())
    for index, (weight, target, count) in enumerate(
        zip(
            (1.0, 0.2, 0.3),
            expected_targets,
            (expected_raw, 2, 1),
            strict=True,
        )
    ):
        logits = F.linear(reference_hidden[index], reference_weight).float()
        ce = F.cross_entropy(
            logits.flatten(0, 1),
            target.flatten(),
            reduction="none",
            ignore_index=IGNORE_INDEX,
        ).view_as(target)
        z = logits.logsumexp(-1).square().masked_fill(target == IGNORE_INDEX, 0)
        expected = (
            expected
            + weight
            * ((ce + 0.03 * z).sum(-1) / torch.tensor([count]).clamp_min(1)).sum()
        )
    expected.backward()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(
        head.weight.grad, reference_weight.grad, rtol=1e-5, atol=1e-7
    )


@pytest.mark.parametrize("first_source_ignored, expected_raw", [(False, 2), (True, 1)])
def test_repeated_warmup_crop_recounts_retained_source_supervision(
    first_source_ignored, expected_raw
):
    source_labels = torch.tensor([1, 2, 3, 4, 5])
    if first_source_ignored:
        source_labels[0] = IGNORE_INDEX
    inputs, labels = TextSFTCollator(seq_len=5)(
        [{"tokens": torch.arange(5), "labels": source_labels}]
    )
    warmup = SeqLengthWarmup(SeqLengthWarmup.Config(min_seq_len=3))
    inputs, labels = warmup.truncate(3, inputs, labels)
    inputs, labels = warmup.truncate(2, inputs, labels)
    _, _, _, kwargs = prepare_decoder_batch(
        inputs,
        labels,
        [_MetadataDecoder()],
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=ParallelismConfig(),
        needs_hidden_z_weights=False,
        needs_final_hidden_z_weights=False,
        sft_mode=True,
    )

    assert labels.tolist() == [[2, 3]]
    assert inputs["pre_shift_target_counts"].tolist() == [expected_raw]
    assert kwargs["batch_metadata"].token_labels_mask.tolist() == [
        [not first_source_ignored, True]
    ]
    targets = kwargs["batch_metadata"].mtp_loss.targets
    assert targets[..., 1].tolist() == [[3, IGNORE_INDEX]]
    assert targets[..., 2].tolist() == [[IGNORE_INDEX, IGNORE_INDEX]]


def test_crop_one_keeps_known_main_target_with_zero_raw_count_and_empty_heads():
    source_labels = torch.tensor([IGNORE_INDEX, 1, IGNORE_INDEX, IGNORE_INDEX])
    inputs, labels, targets, metadata = _prepare_sft(
        [{"tokens": torch.arange(4), "labels": source_labels}], crop=1
    )

    assert labels.tolist() == [[1]]
    assert targets.tolist() == [[1]]
    assert inputs["pre_shift_target_counts"].tolist() == [0]
    assert metadata.token_labels_mask.tolist() == [[False]]
    for head in metadata.mtp_heads:
        assert head.input_horizon_mask.tolist() == [[False]]
    assert metadata.mtp_loss.targets.tolist() == [[[1, IGNORE_INDEX, IGNORE_INDEX]]]


def test_physical_padding_stays_out_of_mtp_input_horizons():
    sample = {
        "tokens": torch.arange(5),
        "labels": torch.tensor(
            [IGNORE_INDEX, 1, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]
        ),
        "seq_length": 2,
    }
    inputs, labels, targets, metadata = _prepare_sft([sample], crop=3)

    assert inputs["token_mask"].tolist() == [[True, True, False]]
    assert labels.tolist() == [[1, IGNORE_INDEX, IGNORE_INDEX]]
    assert targets.tolist() == labels.tolist()
    assert metadata.mtp_heads[0].input_horizon_mask.tolist() == [[True, False, False]]
    assert metadata.mtp_heads[1].input_horizon_mask.tolist() == [[False, False, False]]


def test_packed_seam_isolated_but_known_tail_inside_document_is_kept():
    sample = {
        "tokens": torch.tensor([1, 5, 2, 1, 6, 7, 8]),
        "labels": torch.tensor([IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 1, 6, 7, 8]),
    }
    inputs, _, targets, metadata = _prepare_sft([sample], crop=6, packed=True)
    expected_head1 = torch.tensor(
        [[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 7, 8, IGNORE_INDEX]]
    )
    expected_head2 = torch.tensor(
        [[IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 8, IGNORE_INDEX, IGNORE_INDEX]]
    )

    assert inputs["pre_shift_target_counts"].tolist() == [3]
    assert inputs["positions"].tolist() == [[0, 1, 2, 0, 1, 2]]
    torch.testing.assert_close(targets, torch.tensor([[-100, -100, -100, 6, 7, 8]]))
    torch.testing.assert_close(metadata.mtp_loss.targets[..., 1], expected_head1)
    torch.testing.assert_close(metadata.mtp_loss.targets[..., 2], expected_head2)
    assert metadata.mtp_heads[0].input_horizon_mask.tolist() == [
        [True, True, False, True, True, False]
    ]
    assert metadata.mtp_heads[1].input_horizon_mask.tolist() == [
        [True, False, False, True, False, False]
    ]


class _CaptureMTPEmbedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_embedding = None

    def forward(
        self,
        prev_hidden,
        token_emb,
        rope_cache,
        attention_masks=None,
        *,
        batch_metadata,
    ):
        self.token_embedding = token_emb
        return prev_hidden


def test_mtp_shifted_embeddings_remain_zeroed_at_document_seams():
    sample = {
        "tokens": torch.tensor([1, 5, 2, 1, 6, 7, 8]),
        "labels": torch.tensor([IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 1, 6, 7, 8]),
    }
    _, _, _, metadata = _prepare_sft([sample], crop=6, packed=True)
    first, second = _CaptureMTPEmbedding(), _CaptureMTPEmbedding()
    mtp = MTP.__new__(MTP)
    nn.Module.__init__(mtp)
    mtp.layers = nn.ModuleDict({"0": first, "1": second})
    embeddings = torch.arange(12, dtype=torch.float32).reshape(1, 6, 2)

    mtp(
        torch.zeros_like(embeddings),
        embeddings,
        None,
        batch_metadata=metadata,
    )

    torch.testing.assert_close(
        first.token_embedding,
        torch.tensor(
            [[[2, 3], [4, 5], [0, 0], [8, 9], [10, 11], [0, 0]]],
            dtype=embeddings.dtype,
        ),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        second.token_embedding,
        torch.tensor(
            [[[4, 5], [0, 0], [0, 0], [10, 11], [0, 0], [0, 0]]],
            dtype=embeddings.dtype,
        ),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "first_source_ignored, expected_population", [(False, [3, 2, 1]), (True, [2, 1, 0])]
)
def test_moe_router_consumes_warmup_supervision_and_head_input_horizons(
    first_source_ignored, expected_population
):
    source_labels = torch.tensor([1, 2, 3, 4, 5])
    if first_source_ignored:
        source_labels[0] = IGNORE_INDEX
    _, _, _, metadata = _prepare_sft(
        [{"tokens": torch.arange(5), "labels": source_labels}], crop=3
    )
    moe = MoE.Config(
        experts=GroupedExperts.Config(dim=32, hidden_dim=32, num_experts=4),
        router=TokenChoiceTopKRouter.Config(
            gate=Linear.Config(in_features=32, out_features=4), top_k=2
        ),
        router_balance_without_prefix=True,
        load_balance_coeff=0.0,
    ).build()

    for batch_metadata, population in zip(
        (metadata, *metadata.mtp_heads), expected_population, strict=True
    ):
        moe.tokens_per_expert_E.zero_()
        output = moe(torch.randn(1, 3, 32), batch_metadata=batch_metadata)
        assert output.shape == (1, 3, 32)
        assert moe.tokens_per_expert_E.sum().item() == population * moe.router.top_k


@pytest.mark.parametrize("first_source_ignored, expected_raw", [(False, 3), (True, 2)])
def test_final_hidden_capture_and_vocab_z_use_warmup_raw_count(
    first_source_ignored, expected_raw
):
    source_labels = torch.tensor([1, 2, 3, 4, 5])
    if first_source_ignored:
        source_labels[0] = IGNORE_INDEX
    _, _, labels, metadata = _prepare_sft(
        [{"tokens": torch.arange(5), "labels": source_labels}], crop=3
    )
    torch.manual_seed(73)
    logits = torch.randn(1, 3, 6, requires_grad=True)
    reference_logits = logits.detach().clone().requires_grad_()
    hidden = torch.randn(1, 3, 4, requires_grad=True)
    reference_hidden = hidden.detach().clone().requires_grad_()
    final_norm = nn.Identity()
    declare_aux_loss(final_norm, "final_hidden_z_loss")
    loss = CrossEntropyLoss.Config(z_loss_eps=0.03).build()
    tracker = AuxLossTracker(
        [final_norm],
        parallel_dims=SimpleNamespace(pp_enabled=False),
        device=torch.device("cpu"),
        loss_fn=loss,
    )
    tracker.begin_step()
    capture_final_hidden_z_loss(final_norm, hidden, metadata, coef=0.02)
    actual = loss(logits, labels, batch_metadata=metadata)
    actual.backward()

    per_token = F.cross_entropy(
        reference_logits.float().flatten(0, 1),
        labels.flatten(),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).view_as(labels)
    vocab_z = (
        reference_logits.float()
        .logsumexp(-1)
        .square()
        .masked_fill(labels == IGNORE_INDEX, 0)
    )
    raw_counts = torch.tensor([expected_raw])
    expected_ce = ((per_token + 0.03 * vocab_z).sum(-1) / raw_counts).sum()
    hidden_z = 0.02 * reference_hidden.float().abs().logsumexp(-1).square()
    expected_hidden = (hidden_z * metadata.token_mask).sum(-1).div(raw_counts).sum()
    expected = expected_ce + expected_hidden
    expected.backward()

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(logits.grad, reference_logits.grad, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(tracker._states[0].totals[0], expected_hidden.detach())
    assert final_norm.final_hidden_z_loss_value is None
