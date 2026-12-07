"""Hidden-z hooks borrow metadata for one forward and checkpoint replay."""

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from tests.utils import make_hidden_z_metadata
from torchtitan.config.schema.models.common.regularization import HiddenZLoss
from torchtitan.models.common.final_hidden_z_loss import attach_final_hidden_z_loss
from torchtitan.models.common.regularization import (
    attach_hidden_z_loss,
    resolve_hidden_batch_metadata,
)
from torchtitan.protocols.batch import (
    BatchMetadata,
    batch_metadata_scope,
    current_batch_metadata,
)


class _Owner(nn.Module):
    def __init__(self, *, own=False):
        super().__init__()
        self.consumer = nn.Identity()
        self.seen = []
        attach_hidden_z_loss(HiddenZLoss(coef=0.01), self if own else self.consumer)

    def forward(self, x, *, batch_metadata, nested=None, fail=False):
        with batch_metadata_scope(batch_metadata):
            self.seen.append(current_batch_metadata())
            if nested is not None:
                self(x, batch_metadata=nested)
                self.seen.append(current_batch_metadata())
            if fail:
                raise RuntimeError("injected failure")
            return self.consumer(x.sin())


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("use_ac", [False, True])
def test_metadata_mask_borrowing_restores_exact_scope(own, use_ac):
    model = _Owner(own=own)
    saved = BatchMetadata()
    metadata = make_hidden_z_metadata(torch.tensor([[True, False, True]]))
    x = torch.randn(1, 3, 4, requires_grad=True)
    with batch_metadata_scope(saved):
        if use_ac:
            output = checkpoint(model, x, batch_metadata=metadata, use_reentrant=False)
        else:
            output = model(x, batch_metadata=metadata)
        assert current_batch_metadata() is saved
        output.sum().backward()
        assert current_batch_metadata() is saved
        assert model.seen and all(value is metadata for value in model.seen)
        with pytest.raises(RuntimeError, match="injected failure"):
            model(x, batch_metadata=metadata, fail=True)
        assert current_batch_metadata() is saved
    assert current_batch_metadata() is None


@pytest.mark.parametrize("call_style", ["positional", "mixed", "keyword"])
def test_explicit_metadata_takes_precedence_for_named_arguments(call_style):
    class Owner(nn.Module):
        def forward(self, x, marker, *, batch_metadata):
            return x

    owner = Owner()
    seen = []

    def record_metadata(value, *, metadata, spec):
        seen.append(metadata)
        return value.new_zeros(())

    owner._compute_hidden_z_loss = record_metadata
    attach_hidden_z_loss(HiddenZLoss(coef=0.01), owner)
    x = torch.ones(1, 3, 2)
    metadata = make_hidden_z_metadata(torch.tensor([[True, False, True]]))
    marker = object()

    with batch_metadata_scope(BatchMetadata()):
        if call_style == "positional":
            owner(x, marker, batch_metadata=metadata)
        elif call_style == "mixed":
            owner(x, marker=marker, batch_metadata=metadata)
        else:
            owner(x=x, marker=marker, batch_metadata=metadata)

    assert len(seen) == 1
    assert seen[0] is metadata


def test_nested_metadata_scope_restores_the_outer_invocation():
    owner = _Owner()
    x = torch.ones(1, 3, 2)
    outer = make_hidden_z_metadata(torch.tensor([[True, False, True]]))
    inner = make_hidden_z_metadata(~outer.token_mask)

    owner(x, batch_metadata=outer, nested=inner)

    assert all(
        actual is expected
        for actual, expected in zip(owner.seen, (outer, inner, outer), strict=True)
    )
    assert current_batch_metadata() is None


def test_validation_restores_normalized_projection_scale_and_final_penalty():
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
    penalty = torch.tensor(1.0)
    model.final_hidden_z_loss_value = penalty
    loss = CrossEntropyLoss.Config().build()
    with preserve_sft_validation_state([model], loss, aux_loss=tracker):
        model.aux_loss_scale_hidden_z_loss_w1 = torch.zeros(())
        model.final_hidden_z_loss_value = torch.zeros(())
    assert model.aux_loss_scale_hidden_z_loss_w1 is scale
    assert model.final_hidden_z_loss_value is penalty


@pytest.mark.parametrize("own", [False, True])
def test_nested_forward_failure_preserves_outer_context(own):
    model = _Owner(own=own)
    inner = make_hidden_z_metadata(torch.tensor([[True, False, True]]))
    outer = make_hidden_z_metadata(~inner.token_mask)
    x = torch.randn(1, 3, 4, requires_grad=True)
    with batch_metadata_scope(outer):
        with pytest.raises(RuntimeError, match="injected failure"):
            model(x, batch_metadata=inner, fail=True)
        assert resolve_hidden_batch_metadata() is outer
        model(x, batch_metadata=outer).sum().backward()
        assert resolve_hidden_batch_metadata() is outer
    assert current_batch_metadata() is None


def test_final_hook_uses_prepared_weights_after_nested_failure():
    norm = nn.Identity()
    attach_final_hidden_z_loss(norm, coef=0.02)
    x = torch.tensor([[[1.0], [2.0], [3.0]]])
    outer = make_hidden_z_metadata(
        torch.tensor([[True, False, True]]), raw_counts=torch.tensor([2])
    )
    inner = make_hidden_z_metadata(~outer.token_mask, raw_counts=torch.tensor([1]))
    with batch_metadata_scope(outer):
        with pytest.raises(RuntimeError, match="nested failure"):
            with batch_metadata_scope(inner):
                raise RuntimeError("nested failure")
        norm(x)
        assert current_batch_metadata() is outer
    torch.testing.assert_close(norm.final_hidden_z_loss_value, torch.tensor(0.1))
    assert current_batch_metadata() is None
