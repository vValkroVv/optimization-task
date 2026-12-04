"""Optimizer-window router objectives and independent population controls."""

from types import SimpleNamespace

import pytest
import torch

from tests.unit_tests.test_sft_moe_input_mask import _moe

from torchtitan.models.common.moe.const import ScoreFunc
from torchtitan.models.common.aux_loss_math import (
    router_z_loss,
    sequence_aux_loss,
)
from torchtitan.protocols.batch import BatchMetadata


def _oracle(scores, mask, *, reduction, coef=0.17):
    probabilities = scores / (scores.sum(-1, keepdim=True) + 1e-20)
    assignments = torch.nn.functional.one_hot(scores.argmax(-1), scores.shape[-1])
    selected = mask.sum(1)
    counts = (assignments * mask.unsqueeze(-1)).sum(1).float()
    sums = (probabilities * mask.unsqueeze(-1)).sum(1)
    rows = (
        coef
        * scores.shape[-1]
        * (counts * sums).sum(-1)
        / selected.clamp_min(1).square()
    )
    return (
        rows.mean()
        if reduction == "rows"
        else (rows * selected).sum() / selected.sum().clamp_min(1)
    )


@pytest.mark.parametrize("reduction", ["rows"])
def test_sequence_objectives_match_independent_scalar_and_gradient_oracles(reduction):
    torch.manual_seed(713)
    scores = torch.rand(4, 5, 3, requires_grad=True)
    mask = torch.tensor(
        [[1, 0, 0, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]],
        dtype=torch.bool,
    )
    actual = sequence_aux_loss(
        scores,
        top_k=1,
        score_func=ScoreFunc.SIGMOID,
        coef=0.17,
        token_mask=mask,
    )
    expected = _oracle(scores, mask, reduction=reduction)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, scores, retain_graph=True)[0],
        torch.autograd.grad(expected, scores)[0],
    )


@pytest.mark.parametrize("reduction", ["rows"])
def test_window_sequence_objectives_are_invariant_to_unequal_microbatch_regrouping(
    reduction,
):
    torch.manual_seed(713)
    initial = torch.rand(4, 5, 3)
    mask = torch.tensor(
        [[1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 0, 0]],
        dtype=torch.bool,
    )
    values, gradients = [], []
    for groups in (([0, 1], [2, 3]), ([0, 2], [1, 3]), ([0], [1, 2, 3])):
        scores = initial.clone().requires_grad_()
        value = sum(
            sequence_aux_loss(
                scores[rows],
                top_k=1,
                score_func=ScoreFunc.SIGMOID,
                coef=0.17,
                token_mask=mask[rows],
            )
            * (len(rows) / 4)
            for rows in groups
        )
        value.backward()
        values.append(value.detach())
        gradients.append(scores.grad)
    expected = _oracle(initial, mask, reduction=reduction)
    for value in values:
        torch.testing.assert_close(value, expected)
    for gradient in gradients[1:]:
        torch.testing.assert_close(gradient, gradients[0])


def test_router_token_objective_uses_global_selected_count():
    logits = (
        torch.arange(30, dtype=torch.float32).reshape(2, 5, 3).div(10).requires_grad_()
    )
    mask = torch.tensor([[1, 0, 0, 0, 0], [1, 1, 1, 0, 0]], dtype=torch.bool)
    actual = sum(
        router_z_loss(
            logits[rows],
            coef=0.07,
            token_mask=mask[rows],
        )
        * 0.5
        for rows in ([0], [1])
    )
    expected = (
        (0.07 * logits.logsumexp(-1).square() * mask).sum(-1).div(mask.sum(-1)).mean()
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits, retain_graph=True)[0],
        torch.autograd.grad(expected, logits)[0],
    )


@pytest.mark.parametrize("reduction", ["rows"])
def test_empty_router_populations_are_finite_zero_with_zero_gradient(reduction):
    scores = torch.rand(2, 5, 3, requires_grad=True)
    mask = torch.zeros(2, 5, dtype=torch.bool)
    selected = mask.sum(dtype=torch.int64)
    loss = sequence_aux_loss(
        scores,
        top_k=1,
        score_func=ScoreFunc.SIGMOID,
        coef=0.17,
        token_mask=mask,
    )
    loss += router_z_loss(
        scores,
        coef=0.07,
        token_mask=mask,
    )
    loss.backward()
    assert loss == 0
    assert scores.grad.count_nonzero() == 0
    assert selected.dtype == torch.int64


def _metadata(ids, physical, prefix, horizon, global_count):
    data = BatchMetadata(
        token_mask=physical,
        token_labels_mask=prefix,
    )._asdict()
    data["input_horizon_mask"] = horizon
    return SimpleNamespace(**data)


@pytest.mark.parametrize("physical", [True])
@pytest.mark.parametrize("horizon_enabled", [True])
def test_real_moe_shares_balance_horizon_and_prefix_across_losses_and_counts(
    physical, horizon_enabled
):
    model = _moe()
    model.router_balance_without_prefix = True
    model.router_z_loss_coef = 0.07
    model.router_aux_loss_coef = 0.17
    ids = torch.tensor([[0, 1, 2, 0, 0]])
    valid = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool)
    prefix = torch.tensor([[0, 1, 1, 1, 1]], dtype=torch.bool)
    horizon = torch.tensor([[1, 1, 0, 0, 0]], dtype=torch.bool)
    selected = (valid if physical else ids != 2) & prefix
    if horizon_enabled:
        selected &= horizon
    hidden = torch.tensor(
        [[[0.9, 0.1], [0.2, 0.8], [0.9, 0.1], [0.2, 0.8], [0.2, 0.8]]],
        requires_grad=True,
    )
    model(
        hidden, batch_metadata=_metadata(None, valid, prefix, horizon, selected.sum())
    ).sum().backward()
    reference = hidden.detach().clone().requires_grad_()
    scores = reference.sigmoid()
    expected = _oracle(scores, selected, reduction="rows") + router_z_loss(
        reference, coef=0.07, token_mask=selected
    )
    expected.backward()
    torch.testing.assert_close(hidden.grad, reference.grad)
    assignments = torch.nn.functional.one_hot(hidden.argmax(-1), 2)
    torch.testing.assert_close(
        model.tokens_per_expert_E,
        (assignments * selected.unsqueeze(-1)).sum((0, 1)).float(),
    )
    assert model.experts.counts.sum() == valid.sum()
    from unittest.mock import Mock
    from torchtitan.models.common.moe.load_balance import (
        register_moe_load_balancing_hook,
    )

    expected_counts = model.tokens_per_expert_E.clone()
    update = model.load_balance_coeff * torch.sign(
        expected_counts.mean() - expected_counts
    )
    update -= update.mean()
    optimizer = SimpleNamespace(register_step_pre_hook=Mock())
    dimensions = SimpleNamespace(full_dtensor=False, get_optional_mesh=lambda _: None)
    register_moe_load_balancing_hook(optimizer, [model], dimensions)
    optimizer.register_step_pre_hook.call_args.args[0]()
    torch.testing.assert_close(model.expert_bias_E, update)
    assert model.tokens_per_expert_E.count_nonzero() == 0


def test_real_moe_requires_prefix_metadata_without_input_ids():
    model = _moe()
    model.router_balance_without_prefix = True
    with pytest.raises(ValueError, match="BatchMetadata.token_labels_mask"):
        model(
            torch.ones(1, 3, 2),
            batch_metadata=BatchMetadata(
                token_mask=torch.ones(1, 3, dtype=torch.bool),
            ),
        )
