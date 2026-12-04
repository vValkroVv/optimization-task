"""Auxiliary kind wiring and outer weights preserve objective gradients."""

import pytest
import torch
from torch import nn

from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.config.schema.models.common.regularization import HiddenZLoss
from torchtitan.distributed import ParallelDims
from torchtitan.models.common.final_hidden_z_loss import (
    attach_final_hidden_z_loss,
    capture_final_hidden_z_loss,
)
from torchtitan.models.common.moe.experts.gmm import GroupedExperts
from torchtitan.models.common.regularization import (
    AddAuxiliaryLoss,
    attach_hidden_z_loss,
    aux_loss_args,
    bind_hidden_token_mask,
    declare_aux_loss,
    hidden_z_loss,
    record_aux_loss,
    wire_aux_loss,
)
from torchtitan.protocols.batch import BatchMetadata


@pytest.mark.parametrize(
    "kind,buffer_name,weight",
    [
        ("router_aux_loss", "execution_scale", 0.25),
        ("router_z_loss", "execution_scale", 0.25),
        ("hidden_z_loss", "execution_scale", 0.25),
        ("hidden_z_loss.q_latent", "execution_scale", 0.25),
        ("hidden_z_loss.kv_latent", "execution_scale", 0.25),
        ("hidden_z_loss.w1", "execution_scale", 0.25),
        ("hidden_z_loss.w3", "execution_scale", 0.25),
        ("final_hidden_z_loss", "execution_scale", 0.25),
    ],
)
def test_wiring_shares_live_norm_buffers_and_metric_views(kind, buffer_name, weight):
    module = nn.Identity()
    declare_aux_loss(module, kind)
    state = wire_aux_loss(module, device=torch.device("cpu"))
    scale, total = aux_loss_args(module, kind)
    assert scale is getattr(state, buffer_name)
    assert total is not None

    state.execution_scale.fill_(0.25)
    torch.testing.assert_close(scale, torch.tensor(weight))
    record_aux_loss(total, torch.tensor(3.0))
    torch.testing.assert_close(state.totals, torch.tensor([3.0]))
    state.reset()
    torch.testing.assert_close(total, torch.tensor(0.0))


@pytest.mark.parametrize(
    "kind,coef",
    [
        ("hidden_z_loss", 0.03),
        ("hidden_z_loss.q_latent", 0.05),
        ("hidden_z_loss.kv_latent", 0.07),
    ],
)
@pytest.mark.parametrize("global_rows", [4, 8, 16])
def test_hidden_splices_apply_the_external_row_weight_once(kind, coef, global_rows):
    module = nn.Identity()
    declare_aux_loss(module, kind)
    state = wire_aux_loss(module, device=torch.device("cpu"))
    state.execution_scale.fill_(2 / global_rows)
    mask = torch.tensor([[True, False, False], [True, True, True]])
    values = torch.tensor(
        [[[1.0], [2.0], [3.0]], [[2.0], [3.0], [4.0]]], requires_grad=True
    )
    reference = values.detach().clone().requires_grad_()
    penalty = hidden_z_loss(
        values,
        coef=coef,
        token_mask=mask,
        row_token_counts=getattr(module, "_hidden_chunk_row_counts", None),
    )
    output = AddAuxiliaryLoss.apply(values, penalty, *aux_loss_args(module, kind))
    output.sum().backward()

    # One feature makes LSE(abs(h))**2 exactly h**2. Full row counts are 1 and 3.
    expected_penalty = (
        coef
        * (reference[0, 0, 0].square() + reference[1, :, 0].square().sum() / 3)
        / global_rows
    )
    (reference.sum() + expected_penalty).backward()
    torch.testing.assert_close(output, values)
    torch.testing.assert_close(values.grad, reference.grad)
    torch.testing.assert_close(state.totals.sum(), expected_penalty.detach())


@pytest.mark.parametrize("metadata_mode", ["local", "global"])
@pytest.mark.parametrize("on", ["input", "output"])
def test_real_hidden_hook_keeps_input_and_parameter_gradients(metadata_mode, on):
    class Owner(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(2, 2, bias=False)
            attach_hidden_z_loss(HiddenZLoss(coef=0.03, on=on), self.projection)
            bind_hidden_token_mask(self)

        def forward(self, values, *, batch_metadata):
            return self.projection(values)

    model = Owner()
    with torch.no_grad():
        model.projection.weight.copy_(torch.tensor([[1.0, 2.0], [-1.0, 1.0]]))
    reference = nn.Linear(2, 2, bias=False)
    reference.load_state_dict(model.projection.state_dict())
    state = wire_aux_loss(model, device=torch.device("cpu"))
    state.execution_scale.fill_(0.25)
    mask = torch.tensor([[True, False, False], [True, True, True]])
    metadata = BatchMetadata(
        token_mask=mask,
    )
    values = (
        torch.arange(12, dtype=torch.float32).reshape(2, 3, 2).div(7).requires_grad_()
    )
    expected_values = values.detach().clone().requires_grad_()
    output = model(values, batch_metadata=metadata)
    output.sum().backward()

    expected_output = reference(expected_values)
    source = expected_values if on == "input" else expected_output
    per_token = 0.03 * source.float().abs().logsumexp(-1).square()
    expected_penalty = (per_token[0, 0] + per_token[1].sum() / 3) / 8
    (expected_output.sum() + expected_penalty).backward()
    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(values.grad, expected_values.grad)
    torch.testing.assert_close(model.projection.weight.grad, reference.weight.grad)
    torch.testing.assert_close(state.totals.sum(), expected_penalty.detach())


@pytest.mark.parametrize("projection", ["w1", "w3"])
@pytest.mark.parametrize("outer_weight", [0.125, 0.25, 0.5])
def test_expert_projection_retains_its_invocation_weight(projection, outer_weight):
    experts = GroupedExperts.Config(
        dim=1,
        hidden_dim=1,
        num_experts=2,
        w1_hidden_z_loss_coef=0.03 if projection == "w1" else 0.0,
        w3_hidden_z_loss_coef=0.03 if projection == "w3" else 0.0,
    ).build()
    state = wire_aux_loss(experts, device=torch.device("cpu"))
    state.execution_scale.fill_(outer_weight)
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)
    reference = values.detach().clone().requires_grad_()
    output = experts._apply_hidden_z_loss(
        values,
        num_tokens_per_expert=torch.tensor([1, 1]),
        num_tokens_per_expert_padded=torch.tensor([2, 1]),
    )
    output.sum().backward()

    column = 0 if projection == "w1" else 1
    expected_penalty = (
        0.03
        * (reference[0, column].square() + reference[2, column].square())
        / 2
        * outer_weight
    )
    (reference.sum() + expected_penalty).backward()
    torch.testing.assert_close(output, values)
    torch.testing.assert_close(values.grad, reference.grad)
    torch.testing.assert_close(state.totals.sum(), expected_penalty.detach())


def test_final_hidden_consumer_applies_execution_weight_once():
    module = nn.Identity()
    attach_final_hidden_z_loss(module, coef=0.03, use_forward_hook=False)
    loss_fn = CrossEntropyLoss.Config().build()
    tracker = AuxLossTracker(
        [module],
        parallel_dims=ParallelDims(
            dp_replicate=1, dp_shard=1, cp=1, tp=1, pp=1, ep=1, world_size=1
        ),
        device=torch.device("cpu"),
        loss_fn=loss_fn,
    )
    state = tracker._states[0]
    state.execution_scale.fill_(0.25)
    values = torch.tensor(
        [[[1.0], [2.0], [3.0]], [[2.0], [3.0], [4.0]]], requires_grad=True
    )
    reference = values.detach().clone().requires_grad_()
    metadata = BatchMetadata(
        token_mask=torch.tensor([[True, False, False], [True, True, True]]),
        pre_shift_target_counts=torch.tensor([1, 2]),
    )
    capture_final_hidden_z_loss(module, values, metadata, coef=0.03)
    penalty = tracker._consume_final_hidden_z_loss()
    penalty.backward()

    # Final-hidden uses raw supervision counts 1 and 2, not physical counts 1 and 3.
    expected_penalty = (
        0.03 * (reference[0, 0, 0].square() + reference[1, :, 0].square().sum() / 2) / 8
    )
    expected_penalty.backward()
    torch.testing.assert_close(penalty, expected_penalty)
    torch.testing.assert_close(values.grad, reference.grad)
    torch.testing.assert_close(state.totals.sum(), expected_penalty.detach())
    assert module.final_hidden_z_loss_value is None
    with pytest.raises(RuntimeError, match="already consumed"):
        tracker._consume_final_hidden_z_loss()
