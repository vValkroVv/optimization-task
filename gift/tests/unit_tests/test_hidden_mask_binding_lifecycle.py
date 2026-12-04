"""Optional inherited hook masks borrow only the current invocation's metadata."""

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from torchtitan.config.schema.models.common.regularization import HiddenZLoss
from torchtitan.models.common.regularization import (
    attach_hidden_z_loss,
    bind_hidden_token_mask,
    hidden_token_mask,
)
from torchtitan.protocols.batch import BatchMetadata


class _Owner(nn.Module):
    def __init__(self, *, own=False):
        super().__init__()
        self.consumer = nn.Identity()
        self.seen = []
        self.fail = False
        self.own = own
        # Direct inherited-helper coverage; configured padding fixes are deferred.
        spec = HiddenZLoss(coef=0.01)
        if not own:
            attach_hidden_z_loss(spec, self.consumer)
        bind_hidden_token_mask(self, own_spec=spec if own else None)
        if own:
            attach_hidden_z_loss(spec, self)

    def forward(self, x, *, batch_metadata):
        consumer = self if self.own else self.consumer
        self.seen.append(hidden_token_mask(consumer))
        if self.fail:
            raise RuntimeError("injected failure")
        return self.consumer(x.sin())


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("use_ac", [False, True])
def test_metadata_mask_borrowing_restores_exact_binding(own, use_ac):
    model = _Owner(own=own)
    consumer = model if own else model.consumer
    saved = torch.zeros(1, 3, dtype=torch.bool)
    consumer._hidden_token_mask = saved
    mask = torch.tensor([[True, False, True]])
    metadata = BatchMetadata(token_mask=mask)
    x = torch.randn(1, 3, 4, requires_grad=True)
    if use_ac:
        output = checkpoint(model, x, batch_metadata=metadata, use_reentrant=False)
    else:
        output = model(x, batch_metadata=metadata)
    assert consumer._hidden_token_mask is saved
    output.sum().backward()
    assert consumer._hidden_token_mask is saved
    assert all(value is mask for value in model.seen)
    assert model._hidden_mask_binding_stack == []
    model.fail = True
    with pytest.raises(RuntimeError, match="injected failure"):
        model(x, batch_metadata=metadata)
    assert consumer._hidden_token_mask is saved
    assert model._hidden_mask_binding_stack == []


@pytest.mark.parametrize("call_style", ["positional", "mixed", "keyword"])
def test_binding_resolves_reordered_named_arguments_independently(call_style):
    class Owner(nn.Module):
        def __init__(self):
            super().__init__()
            self.consumer = nn.Identity()
            self.seen = []
            attach_hidden_z_loss(HiddenZLoss(coef=0.01), self.consumer)
            bind_hidden_token_mask(self)

        def forward(self, x, marker, *, batch_metadata):
            self.seen.append(hidden_token_mask(self.consumer))
            return self.consumer(x)

    owner = Owner()
    x = torch.ones(1, 3, 2)
    metadata_mask = torch.tensor([[True, False, True]])
    metadata = BatchMetadata(token_mask=metadata_mask)
    marker = object()
    previous_mask = torch.zeros_like(metadata_mask)
    owner.consumer._hidden_token_mask = previous_mask

    if call_style == "positional":
        owner(x, marker, batch_metadata=metadata)
    elif call_style == "mixed":
        owner(x, marker=marker, batch_metadata=metadata)
    else:
        owner(x=x, marker=marker, batch_metadata=metadata)

    assert len(owner.seen) == 1
    assert owner.seen[0] is metadata_mask
    assert owner.consumer._hidden_token_mask is previous_mask
    assert owner._hidden_mask_binding_stack == []


def test_nested_mask_borrow_restores_the_outer_invocation():
    class Owner(nn.Module):
        def __init__(self):
            super().__init__()
            self.consumer = nn.Identity()
            self.seen = []
            attach_hidden_z_loss(HiddenZLoss(coef=0.01), self.consumer)
            bind_hidden_token_mask(self)

        def forward(self, x, *, batch_metadata, nested_mask=None):
            self.seen.append(hidden_token_mask(self.consumer))
            if nested_mask is not None:
                self(x, batch_metadata=BatchMetadata(token_mask=nested_mask))
                self.seen.append(hidden_token_mask(self.consumer))
            return self.consumer(x)

    owner = Owner()
    x = torch.ones(1, 3, 2)
    outer_mask = torch.tensor([[True, False, True]])
    inner_mask = torch.tensor([[False, True, False]])
    previous_mask = torch.zeros_like(outer_mask)
    owner.consumer._hidden_token_mask = previous_mask

    owner(
        x, batch_metadata=BatchMetadata(token_mask=outer_mask), nested_mask=inner_mask
    )

    assert owner.seen[0] is outer_mask
    assert owner.seen[1] is inner_mask
    assert owner.seen[2] is outer_mask
    assert owner.consumer._hidden_token_mask is previous_mask
    assert owner._hidden_mask_binding_stack == []


def test_validation_restores_normalized_projection_scale_and_hidden_binding():
    from types import SimpleNamespace
    from torchtitan.components.aux_loss import AuxLossTracker
    from torchtitan.components.loss import CrossEntropyLoss
    from torchtitan.components.sft_state import preserve_sft_validation_state
    from torchtitan.models.common.regularization import declare_aux_loss

    model = nn.Linear(2, 2)
    declare_aux_loss(model, "hidden_z_loss.w1")
    tracker = AuxLossTracker(
        [model],
        parallel_dims=SimpleNamespace(pp_enabled=False),
        device=torch.device("cpu"),
    )
    scale = model.aux_loss_scale_hidden_z_loss_w1
    binding = torch.tensor([[True]])
    model._hidden_token_mask = binding
    loss = CrossEntropyLoss.Config().build()
    with preserve_sft_validation_state([model], loss, aux_loss=tracker):
        model.aux_loss_scale_hidden_z_loss_w1 = torch.zeros(())
        model._hidden_token_mask = ~binding
    assert model.aux_loss_scale_hidden_z_loss_w1 is scale
    assert model._hidden_token_mask is binding


@pytest.mark.parametrize("own", [False, True])
def test_nested_bind_failure_preserves_outer_context(own):
    class NestedOwner(_Owner):
        def forward(self, value, *, batch_metadata, nested=False):
            if not nested:
                with pytest.raises(AttributeError, match="token_mask"):
                    self(value, batch_metadata=object(), nested=True)
                consumer = self if self.own else self.consumer
                assert hidden_token_mask(consumer) is batch_metadata.token_mask
            return super().forward(value, batch_metadata=batch_metadata)

    model = NestedOwner(own=own)
    mask = torch.tensor([[True, False, True]])
    values = torch.randn(1, 3, 4, requires_grad=True)
    model(values, batch_metadata=BatchMetadata(token_mask=mask)).sum().backward()
    consumer = model if own else model.consumer
    assert consumer._hidden_token_mask is None
    assert model._hidden_mask_binding_stack == []


def test_optional_final_hook_borrows_raw_counts_and_restores_nested_failure():
    from torchtitan.models.common.final_hidden_z_loss import attach_final_hidden_z_loss

    class Owner(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.Identity()
            attach_final_hidden_z_loss(self.norm, coef=0.02)
            bind_hidden_token_mask(self)

        def forward(self, x, *, batch_metadata, nested=None, fail=False):
            if nested is not None:
                with pytest.raises(RuntimeError, match="nested failure"):
                    self(x, batch_metadata=nested, fail=True)
                assert (
                    self.norm.pre_shift_target_counts
                    is batch_metadata.pre_shift_target_counts
                )
                assert self.norm._hidden_token_mask is batch_metadata.token_mask
            if fail:
                raise RuntimeError("nested failure")
            return self.norm(x)

    owner = Owner()
    saved_counts = torch.tensor([7])
    saved_mask = torch.zeros(1, 3, dtype=torch.bool)
    owner.norm.pre_shift_target_counts = saved_counts
    owner.norm._hidden_token_mask = saved_mask
    x = torch.tensor([[[1.0], [2.0], [3.0]]])
    outer = BatchMetadata(
        token_mask=torch.tensor([[True, False, True]]),
        pre_shift_target_counts=torch.tensor([2]),
    )
    inner = BatchMetadata(
        token_mask=~outer.token_mask, pre_shift_target_counts=torch.tensor([1])
    )
    owner(x, batch_metadata=outer, nested=inner)
    torch.testing.assert_close(owner.norm.final_hidden_z_loss_value, torch.tensor(0.1))
    assert owner.norm.pre_shift_target_counts is saved_counts
    assert owner.norm._hidden_token_mask is saved_mask
    assert owner._hidden_mask_binding_stack == []
