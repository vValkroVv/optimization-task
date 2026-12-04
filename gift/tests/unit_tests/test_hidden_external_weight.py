"""Hidden penalties depend on the external step weight, not GBS in model metadata."""

import pytest
import torch
from torch import nn
from torchtitan.config.schema.models.common.regularization import HiddenZLoss
from torchtitan.models.common.regularization import (
    attach_hidden_z_loss,
    bind_hidden_token_mask,
    wire_aux_loss,
)
from torchtitan.protocols.batch import BatchMetadata


class _Owner(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(1, 1, bias=False)
        self.projection.weight.data.fill_(1.0)
        attach_hidden_z_loss(HiddenZLoss(coef=0.125, on="output"), self.projection)
        bind_hidden_token_mask(self)

    def forward(self, x, *, token_mask, batch_metadata=None):
        return self.projection(x)


@pytest.mark.parametrize("execution_scale", [0.125, 0.25])
def test_hidden_model_uses_only_external_step_weight(execution_scale):
    model = _Owner()
    state = wire_aux_loss(model, device=torch.device("cpu"))
    state.execution_scale.fill_(execution_scale)
    mask = torch.tensor([[True, False], [True, True]])
    x = torch.tensor([[[1.0], [9.0]], [[2.0], [3.0]]], requires_grad=True)
    ref = x.detach().clone().requires_grad_()
    weight = model.projection.weight.detach().clone().requires_grad_()
    metadata = BatchMetadata(token_mask=mask)
    actual = model(x, token_mask=mask, batch_metadata=metadata)
    actual.sum().backward()
    ref_output = torch.nn.functional.linear(ref, weight)
    penalty = (
        0.125 * (ref_output[0, 0, 0].square() + ref_output[1, :, 0].square().mean()) / 2
    )
    expected = ref_output.sum() + penalty * execution_scale
    expected.backward()
    torch.testing.assert_close(x.grad, ref.grad, rtol=0, atol=0)
    torch.testing.assert_close(
        model.projection.weight.grad, weight.grad, rtol=0, atol=0
    )
    torch.testing.assert_close(
        state.totals.sum(), penalty.detach() * execution_scale, rtol=0, atol=0
    )
