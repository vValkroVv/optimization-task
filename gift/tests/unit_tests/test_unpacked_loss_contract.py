"""Text losses preserve row normalization and gradients without document packing."""

import pytest
import torch
import torch.nn.functional as F

from torchtitan.components.batch import shift_mtp_labels
from torchtitan.components.loss import CrossEntropyLoss, ChunkedCELoss, MTPLoss
from torchtitan.models.common.aux_loss_math import final_hidden_z_loss, router_z_loss
from torchtitan.models.common.regularization import (
    AddAuxiliaryLoss,
    aux_loss_args,
    declare_aux_loss,
    hidden_z_loss,
    wire_aux_loss,
)
from tests.utils import make_loss_metadata


@pytest.mark.parametrize("kind", ["chunked", "mtp"])
@pytest.mark.parametrize("mode", ["train", "frozen_decoder", "frozen_head"])
def test_row_metadata_survives_microbatching_and_preserves_gradients(kind, mode):
    torch.manual_seed(92)
    heads = 3 if kind == "mtp" else 1
    hidden = torch.randn(heads, 3, 7, 8, requires_grad=mode != "frozen_decoder")
    reference = hidden.detach().clone().requires_grad_(hidden.requires_grad)
    head = torch.nn.Linear(8, 13, bias=False)
    head.requires_grad_(mode != "frozen_head")
    reference_weight = (
        head.weight.detach().clone().requires_grad_(head.weight.requires_grad)
    )
    labels = torch.randint(13, (3, 7))
    labels[:, -1] = -100
    labels[0, :3] = -100
    labels[1, 4:] = -100
    labels[2] = -100
    counts = (labels != -100).sum(-1) + 1
    weights = [1.0, 0.2, 0.3] if kind == "mtp" else [1.0]
    config = {
        "ce": CrossEntropyLoss.Config(z_loss_eps=0.01),
        "chunked": ChunkedCELoss.Config(num_chunks=3, z_loss_eps=0.01),
        "mtp": MTPLoss.Config(num_chunks=3, z_loss_eps=0.01, loss_weights=[0.2, 0.3]),
    }[kind]
    loss = config.build()
    if kind != "ce":
        loss.set_lm_head(head)
    # Prepare each slice with the original counts and plain aligned labels.
    actual = hidden.new_zeros(())
    loss.execution_scale = 1 / 6
    for rows in (slice(0, 1), slice(1, 2), slice(2, 3)):
        pred = hidden[:, rows] if kind == "mtp" else hidden[0, rows]
        if kind == "ce":
            pred = head(pred)
        actual = actual + loss(
            pred,
            labels[rows],
            batch_metadata=make_loss_metadata(
                labels[rows],
                counts=counts[rows],
                mtp_targets=tuple(
                    shift_mtp_labels(labels[rows], index) for index in range(1, heads)
                ),
            ),
        )
    actual.backward()

    expected = reference.new_zeros(())
    for index, weight in enumerate(weights):
        shifted = torch.full_like(labels, -100)
        if index:
            shifted[:, :-index] = labels[:, index:]
        else:
            shifted.copy_(labels)
        logits = F.linear(reference[index], reference_weight)
        ce = F.cross_entropy(logits.flatten(0, 1), shifted.flatten(), reduction="none")
        z = logits.logsumexp(-1).square().masked_fill(shifted == -100, 0)
        divisor = counts if index == 0 else (shifted != -100).sum(-1)
        expected = (
            expected
            + weight
            * ((ce.view_as(shifted) + 0.01 * z).sum(-1) / divisor.clamp_min(1)).sum()
            / 6
        )
    expected.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(hidden.grad, reference.grad)
    torch.testing.assert_close(head.weight.grad, reference_weight.grad)
    saved_grad = None if head.weight.grad is None else head.weight.grad.clone()
    loss.execution_scale = 1 / 2
    with torch.no_grad():
        pred = hidden if kind == "mtp" else hidden[0]
        if kind == "ce":
            pred = head(pred)
        evaluated = loss(
            pred,
            labels,
            batch_metadata=make_loss_metadata(
                labels,
                counts=counts,
                mtp_targets=tuple(
                    shift_mtp_labels(labels, index) for index in range(1, heads)
                ),
            ),
        )
    torch.testing.assert_close(evaluated, expected)
    assert not evaluated.requires_grad
    torch.testing.assert_close(head.weight.grad, saved_grad)
    if head.weight.requires_grad:
        initial = head.weight.detach().clone()
        torch.optim.SGD(head.parameters(), lr=0.1).step()
        torch.testing.assert_close(head.weight, initial - 0.1 * reference_weight.grad)


def test_mtp_acceptance_ignores_prompt_and_missing_future_targets():
    loss = MTPLoss.Config(loss_weights=[0.2, 0.3]).build()
    labels = torch.tensor([[-100, 2, 3, 4, -100], [5, 6, -100, -100, -100]])
    predictions = [
        torch.tensor([[1, 2, 3, 4, 0], [5, 6, 0, 0, 0]]),
        torch.tensor([[2, 3, 4, 0, 0], [6, 0, 0, 0, 0]]),
        torch.tensor([[3, 4, 0, 0, 0], [0, 0, 0, 0, 0]]),
    ]
    counters = loss._acceptance_counters(
        predictions,
        prepared_labels=[labels, *(shift_mtp_labels(labels, h) for h in (1, 2))],
    )
    for key in ("per_head_correct_gt", "per_head_correct_base", "per_head_valid"):
        torch.testing.assert_close(counters[key], torch.tensor([4, 2]))


@pytest.mark.parametrize("kind", ["router_z_loss", "hidden_z_loss"])
def test_auxiliary_execution_scale_applies_once_to_full_gradient(kind):
    torch.manual_seed(92)
    module = torch.nn.Identity()
    declare_aux_loss(module, kind)
    state = wire_aux_loss(module, device=torch.device("cpu"))
    # Two accumulation steps and four DP ranks; the penalty is already a local mean.
    state.execution_scale.fill_(1 / 8)
    value = torch.randn(2, 5, 7, requires_grad=True)
    reference = value.detach().clone().requires_grad_()
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
    penalty = (
        router_z_loss(value, coef=0.01, token_mask=mask)
        if kind == "router_z_loss"
        else hidden_z_loss(
            value,
            coef=0.01,
            token_mask=torch.ones(value.shape[:2], dtype=torch.bool),
        )
    )
    output = AddAuxiliaryLoss.apply(value, penalty, *aux_loss_args(module, kind))
    torch.testing.assert_close(output, value, rtol=0, atol=0)
    output.sum().backward()
    if kind == "router_z_loss":
        expected_penalty = (
            (reference.logsumexp(-1).square() * mask).sum(-1) / mask.sum(-1)
        ).mean() * 0.01
    else:
        expected_penalty = reference.abs().logsumexp(-1).square().mean() * 0.01
    (reference.sum() + expected_penalty / 8).backward()
    torch.testing.assert_close(value.grad, reference.grad)
    torch.testing.assert_close(state.totals[0], expected_penalty.detach() / 8)


def test_final_hidden_keeps_unmasked_positions_and_zero_count_behavior():
    torch.manual_seed(92)
    value = torch.randn(2, 5, 7, requires_grad=True)
    reference = value.detach().clone().requires_grad_()
    physical = torch.ones(value.shape[:2], dtype=torch.bool)
    actual = (
        final_hidden_z_loss(value, torch.tensor([3, 0]), coef=0.02, token_mask=physical)
        / 8
    )
    actual.backward()
    per_token = 0.02 * reference.abs().logsumexp(-1).square()
    expected = (per_token[0].sum() / 3 + per_token[1].sum()) / 16
    expected.backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(value.grad, reference.grad, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    "head, expected",
    [(1, [2, 3, 4, 5, -100]), (2, [3, 4, 5, -100, -100])],
)
def test_mtp_keeps_known_tail_when_input_horizon_exists(head, expected):
    labels = torch.tensor([[1, 2, 3, 4, 5]])
    assert shift_mtp_labels(labels, head).tolist() == [expected]


def test_mtp_target_horizon_stays_in_document_and_handles_empty_heads():
    labels = torch.tensor([[1, 2, 3, 4, 5]])
    positions = torch.tensor([[0, 1, 2, 0, 1]])

    assert shift_mtp_labels(labels, 1, positions).tolist() == [[2, -100, -100, 5, -100]]
    assert shift_mtp_labels(labels, 2, positions).tolist() == [
        [-100, -100, -100, -100, -100]
    ]
    for head in (5, 6):
        shifted = shift_mtp_labels(labels, head, positions)
        assert shifted.shape == labels.shape
        assert shifted.tolist() == [[-100] * labels.shape[1]]


def test_mtp_acceptance_counts_known_tail_targets():
    loss = MTPLoss.Config(loss_weights=[0.2, 0.3]).build()
    labels = torch.tensor([[1, 2, 3]])
    predictions = [
        torch.tensor([[1, 2, 3]]),
        torch.tensor([[2, 3, 0]]),
        torch.tensor([[3, 0, 0]]),
    ]

    counters = loss._acceptance_counters(
        predictions,
        prepared_labels=[labels, *(shift_mtp_labels(labels, h) for h in (1, 2))],
    )

    torch.testing.assert_close(counters["per_head_valid"], torch.tensor([2, 1]))
    torch.testing.assert_close(counters["per_head_correct_gt"], torch.tensor([2, 1]))
    torch.testing.assert_close(counters["per_head_correct_base"], torch.tensor([2, 1]))
