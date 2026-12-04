"""Reference row-wise router objectives retain sample weighting across batches.

CPU oracles cover scalars and elementwise gradients; they do not establish
NCCL/FSDP2 or native expert-kernel behavior.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.models.common.moe import GroupedExperts, MoE, TokenChoiceTopKRouter
from torchtitan.models.common.moe.const import ScoreFunc
from torchtitan.models.common.aux_loss_math import router_z_loss, sequence_aux_loss
from torchtitan.models.common.nn_modules import Linear
from torchtitan.protocols.batch import BatchMetadata
from torchtitan.models.common.regularization import (
    AddAuxiliaryLoss,
    aux_loss_args,
    declare_aux_loss,
)

_COEF = 0.037
_K = 2
_DIMS = SimpleNamespace(pp_enabled=False, dp_cp_enabled=False, cp_enabled=False)


def _batch():
    generator = torch.Generator().manual_seed(2718)
    scores = torch.rand(8, 6, 4, generator=generator) + 0.1
    lengths = torch.tensor([6, 2, 4, 0, 5, 1, 3, 6])
    physical = torch.arange(6)[None, :] < lengths[:, None]
    labels = torch.full((8, 6), -100, dtype=torch.int64)
    for row, count in enumerate([3, 0, 1, 0, 0, 1, 2, 4]):
        labels[row, :count] = torch.arange(count) % 5
    return scores, physical, labels


def _oracle(scores, physical, score_func):
    """Independent fp32 row scalars and analytic gradients of router scores."""
    batch, _, experts = scores.shape
    values = []
    gradients = torch.zeros_like(scores, dtype=torch.float32)
    for row in range(batch):
        indices = physical[row].nonzero().flatten().tolist()
        if not indices:
            values.append(torch.tensor(0.0))
            continue
        selected = scores[row, indices].detach().float()
        # Explicit expert counts from unbiased scores; no shared scatter/reduce.
        counts = [0] * experts
        for token in selected:
            for expert in token.argsort(descending=True)[:_K].tolist():
                counts[expert] += 1
        frequency = torch.tensor(counts, dtype=torch.float32) * (
            experts / (len(indices) * _K)
        )
        if score_func == ScoreFunc.SIGMOID:
            denominator = selected.sum(-1, keepdim=True) + 1e-20
            probability = selected / denominator
            gradient = (
                frequency - (probability * frequency).sum(-1, keepdim=True)
            ) / denominator
        else:
            probability = selected
            gradient = frequency.expand_as(selected)
        values.append(
            _COEF
            * sum((token * frequency).sum() for token in probability)
            / len(indices)
        )
        gradients[row, indices] = gradient * (_COEF / len(indices) / batch)
    return torch.stack(values).mean(), gradients


def _z_oracle(logits, mask, coef=0.019):
    value = logits.new_zeros((), dtype=torch.float32)
    gradient = torch.zeros_like(logits, dtype=torch.float32)
    for row in range(len(logits)):
        selected = mask[row].nonzero().flatten()
        if not len(selected):
            continue
        values = logits[row, selected].detach().float()
        logsumexp = values.logsumexp(-1)
        value += coef * logsumexp.square().mean() / len(logits)
        gradient[row, selected] = (
            2
            * coef
            * logsumexp[:, None]
            * values.softmax(-1)
            / len(selected)
            / len(logits)
        )
    return value, gradient


@pytest.mark.parametrize("score_func", [ScoreFunc.SIGMOID, ScoreFunc.SOFTMAX])
@pytest.mark.parametrize("group_size", [1, 2, 4, 8])
def test_row_objectives_and_elementwise_gradients_survive_accumulation(
    score_func, group_size
):
    values, mask, _ = _batch()
    scores = values.clone().requires_grad_()
    logits = values.clone().requires_grad_()
    expected_aux, aux_gradient = _oracle(scores, mask, score_func)
    expected_z, z_gradient = _z_oracle(logits, mask)
    module = nn.Identity()
    declare_aux_loss(module, "router_aux_loss", "router_z_loss")
    tracker = AuxLossTracker([module], parallel_dims=_DIMS, device=torch.device("cpu"))
    tracker.begin_step()
    for start in range(0, len(scores), group_size):
        rows = slice(start, start + group_size)
        tracker.set_execution_scale(group_size / len(scores))
        aux = sequence_aux_loss(
            scores[rows],
            top_k=_K,
            score_func=score_func,
            coef=_COEF,
            token_mask=mask[rows],
        )
        z = router_z_loss(logits[rows], coef=0.019, token_mask=mask[rows])
        out = scores[rows] * 0
        out = AddAuxiliaryLoss.apply(
            out, aux, *aux_loss_args(module, "router_aux_loss")
        )
        out = AddAuxiliaryLoss.apply(out, z, *aux_loss_args(module, "router_z_loss"))
        out.sum().backward()
    state = tracker._states[0]
    totals = dict(zip(state.names, state.totals))
    torch.testing.assert_close(totals["router_aux_loss/<root>"], expected_aux)
    torch.testing.assert_close(totals["router_z_loss/<root>"], expected_z)
    torch.testing.assert_close(scores.grad, aux_gradient, rtol=3e-5, atol=1e-8)
    torch.testing.assert_close(logits.grad, z_gradient, rtol=3e-5, atol=1e-8)
    assert scores.grad[1].abs().sum() > 0  # CE-empty rows still route real tokens.
    assert scores.grad[~mask].count_nonzero() == 0
    assert logits.grad[~mask].count_nonzero() == 0


def test_unequal_rows_keep_reference_router_z_mean():
    values, mask, _ = _batch()
    expected, _ = _z_oracle(values, mask)
    actual = router_z_loss(values, coef=0.019, token_mask=mask)
    torch.testing.assert_close(actual, expected)
    global_physical = 0.019 * values[mask].logsumexp(-1).square().mean()
    assert not torch.isclose(actual, global_physical, rtol=1e-4, atol=1e-8)


def test_tracker_wires_execution_scale_and_resets_totals():
    module = nn.Identity()
    declare_aux_loss(module, "router_aux_loss", "router_z_loss", "hidden_z_loss")
    tracker = AuxLossTracker(
        [module],
        parallel_dims=_DIMS,
        device=torch.device("cpu"),
    )
    tracker.set_execution_scale(0.125)
    state = tracker._states[0]
    for kind in ("router_aux_loss", "router_z_loss", "hidden_z_loss"):
        scale, _ = aux_loss_args(module, kind)
        assert scale is state.execution_scale
        torch.testing.assert_close(scale, torch.tensor(0.125))
    state.totals.fill_(9)
    tracker.begin_step()
    assert state.totals.count_nonzero() == 0


class _IdentityExperts(torch.nn.Module):
    """Isolate real MoE routing/attachment without requiring GPU grouped GEMM."""

    def forward(self, value, *args):
        return value

    def sync_combine(self):
        pass


def _moe(score_func, *, balance_without_prefix=False):
    result = MoE.Config(
        experts=GroupedExperts.Config(dim=4, hidden_dim=8, num_experts=4),
        router=TokenChoiceTopKRouter.Config(
            gate=Linear.Config(in_features=4, out_features=4, bias=False),
            top_k=_K,
            score_func=score_func,
        ),
        router_aux_loss_coef=_COEF,
        router_z_loss_coef=0.019,
        router_balance_without_prefix=balance_without_prefix,
    ).build()
    result.experts = _IdentityExperts()
    with torch.no_grad():
        result.router.gate.weight.copy_(
            torch.tensor(
                [
                    [0.1, -0.3, 0.6, 0.8],
                    [0.9, 0.2, -0.1, 0.3],
                    [-0.7, 0.4, 0.5, -0.2],
                    [0.2, 0.6, -0.4, -0.5],
                ]
            )
        )
        # A nontrivial dispatch bias must not change the sequence oracle's top-k.
        result.expert_bias_E.copy_(torch.tensor([3.0, -2.0, 1.0, -1.0]))
    return result


@pytest.mark.parametrize("score_func", [ScoreFunc.SIGMOID, ScoreFunc.SOFTMAX])
@pytest.mark.parametrize("prefix", [False, True])
def test_real_moe_uses_one_physical_prefix_population_for_all_consumers(
    score_func, prefix
):
    values, physical, labels = _batch()
    model = _moe(score_func, balance_without_prefix=prefix)
    model.train()
    source_supervision = labels.ne(-100)
    metadata = BatchMetadata(
        token_mask=physical,
        token_labels_mask=source_supervision if prefix else None,
        pre_shift_target_counts=source_supervision.sum(dim=1),
    )
    tracker = AuxLossTracker([model], parallel_dims=_DIMS, device=torch.device("cpu"))
    tracker.set_execution_scale(1.0)
    records = []
    hook = model.router.register_forward_hook(
        lambda _, args, output: records.append(output)
    )
    inputs = values.clone().requires_grad_()
    try:
        (model(inputs, batch_metadata=metadata) * 0).sum().backward()
    finally:
        hook.remove()
    _, topk_ids, scores, logits = records[0]
    common_mask = physical.clone()
    if prefix:
        common_mask &= source_supervision
    expected_aux, _ = _oracle(scores, common_mask, score_func)
    expected_z, _ = _z_oracle(logits, common_mask)
    state = tracker._states[0]
    totals = dict(zip(state.names, state.totals))
    torch.testing.assert_close(totals["router_aux_loss/<root>"], expected_aux)
    torch.testing.assert_close(totals["router_z_loss/<root>"], expected_z)
    expected_counts = topk_ids[common_mask].flatten().bincount(minlength=4)
    torch.testing.assert_close(
        model.tokens_per_expert_E, expected_counts, check_dtype=False
    )

    # The actual router gradients must match the independent elementwise
    # derivatives of the same common population used by all three consumers.
    _, expected_aux_gradient = _oracle(scores, common_mask, score_func)
    _, expected_z_gradient = _z_oracle(logits, common_mask)
    reference_model = _moe(score_func, balance_without_prefix=prefix)
    reference_input = values.clone().requires_grad_()
    _, reference_ids, reference_scores, reference_logits = reference_model.router(
        reference_input, reference_model.expert_bias_E
    )
    torch.autograd.backward(
        (reference_scores, reference_logits),
        (expected_aux_gradient, expected_z_gradient),
    )
    torch.testing.assert_close(topk_ids, reference_ids, rtol=0, atol=0)
    torch.testing.assert_close(inputs.grad, reference_input.grad, rtol=3e-5, atol=1e-8)
    torch.testing.assert_close(
        model.router.gate.weight.grad,
        reference_model.router.gate.weight.grad,
        rtol=3e-5,
        atol=1e-8,
    )
    assert torch.isfinite(inputs.grad).all()
