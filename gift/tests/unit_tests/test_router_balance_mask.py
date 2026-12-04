"""Router prefix selection must cover aux/bias even when router-z is disabled."""

from types import SimpleNamespace

import torch

from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.protocols.batch import BatchMetadata
from tests.unit_tests.test_sft_moe_input_mask import _moe


def test_prefix_mask_applies_with_zero_router_z_loss():
    moe = _moe()
    moe.router_balance_without_prefix = True
    AuxLossTracker(
        [moe],
        parallel_dims=SimpleNamespace(pp_enabled=False),
        device=torch.device("cpu"),
    )
    prefix = torch.tensor([[False, False, True]])
    physical = torch.ones(1, 3, dtype=torch.bool)
    hidden = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]], requires_grad=True)
    moe(
        hidden,
        batch_metadata=BatchMetadata(token_mask=physical, token_labels_mask=prefix),
    )
    assert moe.tokens_per_expert_E.tolist() == [0, 1]
    moe.tokens_per_expert_E.zero_()
    moe(
        hidden,
        batch_metadata=BatchMetadata(token_mask=physical, token_labels_mask=prefix),
    ).sum().backward()
    assert moe.experts.counts.tolist() == [2, 1]
    assert moe.tokens_per_expert_E.tolist() == [0, 1]
    assert hidden.grad[0, :2].count_nonzero() == 0
    assert hidden.grad[0, 2].count_nonzero() > 0


def test_router_z_keeps_real_eos_in_physical_mode():
    for use_physical in (True,):
        model = _moe()
        model.router_aux_loss_coef = 0.0
        model.router_z_loss_coef = 0.02
        model.router_balance_without_prefix = True
        physical = torch.tensor([[True, True, True, False]])
        prefix = torch.tensor([[False, False, True, False]])
        hidden = torch.tensor(
            [[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1000.0, 0.0]]], requires_grad=True
        )
        model(
            hidden,
            batch_metadata=BatchMetadata(token_mask=physical, token_labels_mask=prefix),
        ).sum().backward()
        reference = hidden.detach().clone().requires_grad_()
        expected = (
            0.02 * reference[:, 2].logsumexp(-1).square().mean()
            if use_physical
            else reference.sum() * 0
        )
        expected.backward()
        torch.testing.assert_close(hidden.grad, reference.grad)
        assert model.tokens_per_expert_E.tolist() == (
            [0, 1] if use_physical else [0, 0]
        )
        assert model.experts.counts.tolist() == [2, 1]
