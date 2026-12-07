"""Execution averaging reaches internal head backward, splices and final graph."""

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.loss import ChunkedCELoss
from torchtitan.config.schema.models.common.regularization import HiddenZLoss
from torchtitan.models.common.final_hidden_z_loss import (
    attach_final_hidden_z_loss,
    capture_final_hidden_z_loss,
)
from torchtitan.models.common.regularization import attach_hidden_z_loss
from tests.utils import make_hidden_z_metadata, make_loss_metadata


class _Dims:
    pp_enabled = False
    dp_cp_enabled = False


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Linear(3, 3, bias=False)
        self.norm = nn.Identity()
        self.head = nn.Linear(3, 7, bias=False)
        attach_hidden_z_loss(HiddenZLoss(coef=0.03, on="input"), self.head)
        attach_final_hidden_z_loss(self.norm, coef=0.02, use_forward_hook=False)

    def forward(self, x, *, batch_metadata):
        hidden = (
            checkpoint(self.decoder, x, use_reentrant=False)
            if self.use_ac
            else self.decoder(x)
        ).tanh()
        capture_final_hidden_z_loss(self.norm, hidden, batch_metadata, coef=0.02)
        return self.norm(hidden)


def _penalty(h, mask, counts, coef):
    clean = h.masked_fill(~mask.unsqueeze(-1), 0).float()
    values = coef * clean.abs().logsumexp(-1).square()
    return (values.masked_fill(~mask, 0).sum(-1) / counts.clamp_min(1)).mean()


@pytest.mark.parametrize("num_chunks", [1, 2, 7])
@pytest.mark.parametrize("use_ac", [False, True])
def test_execution_scale_precedes_every_backward(num_chunks, use_ac):
    torch.manual_seed(192)
    model = _Model()
    model.use_ac = use_ac
    reference = copy.deepcopy(model)
    loss = ChunkedCELoss.Config(num_chunks=num_chunks).build()
    loss.set_lm_head(model.head)
    tracker = AuxLossTracker(
        [model], parallel_dims=_Dims(), device=torch.device("cpu"), loss_fn=loss
    )
    tracker.begin_step()
    # Four DP owners, two accumulation calls, two schedule cuts.
    scale = 1 / 16
    tracker.set_execution_scale(scale)
    expected_ce = torch.zeros(())
    expected_hidden = torch.zeros(())
    expected_final = torch.zeros(())
    actual_total = torch.zeros(())
    for _ in range(2):
        x = torch.randn(2, 5, 3, requires_grad=True)
        ref_x = x.detach().clone().requires_grad_()
        labels = torch.tensor([[1, -100, 2, -100, 3], [-100] * 5])
        physical = torch.tensor([[True, True, True, False, True], [False] * 5])
        raw_counts = torch.tensor([4, 0])
        metadata = make_hidden_z_metadata(physical, raw_counts=raw_counts)._replace(
            ce_weights=make_loss_metadata(labels, counts=raw_counts).ce_weights
        )
        hidden = model(x, batch_metadata=metadata)
        actual = loss(hidden, labels, batch_metadata=metadata)
        actual.backward()
        actual_total += actual.detach()
        # The reference head has no forward call, so inherited hooks cannot inject twice.
        ref_hidden = reference.decoder(ref_x).tanh()
        logits = F.linear(ref_hidden, reference.head.weight)
        tokens = F.cross_entropy(
            logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="none"
        ).view_as(labels)
        ce = (tokens.sum(-1) / raw_counts.clamp_min(1)).mean() * scale
        hidden_penalty = _penalty(ref_hidden, physical, physical.sum(-1), 0.03) * scale
        final_penalty = _penalty(ref_hidden, physical, raw_counts, 0.02) * scale
        (ce + hidden_penalty + final_penalty).backward()
        torch.testing.assert_close(x.grad, ref_x.grad)
        expected_ce += ce.detach()
        expected_hidden += hidden_penalty.detach()
        expected_final += final_penalty.detach()
        assert model.norm.final_hidden_z_loss_value is None
    torch.testing.assert_close(actual_total, expected_ce + expected_final)
    for parameter, ref_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, ref_parameter.grad)
    metrics = tracker.metrics()
    torch.testing.assert_close(
        torch.tensor(metrics["aux/hidden_z_loss"]), expected_hidden
    )
    torch.testing.assert_close(
        torch.tensor(metrics["aux/final_hidden_z_loss"]), expected_final
    )
    torch.testing.assert_close(
        torch.tensor(metrics["loss/train/loss_ce"]), expected_ce + expected_final
    )
