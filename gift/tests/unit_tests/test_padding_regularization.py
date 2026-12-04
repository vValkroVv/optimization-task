"""Physical padding masks preserve row objectives and invalid-lane gradients."""

from dataclasses import dataclass

import pytest
import torch

from torchtitan.config.schema.models.common.moe.experts.gmm import GroupedExpertsConfig
from torchtitan.config.schema.models.common.regularization import (
    HiddenZLoss,
    set_hidden_z_loss,
)
from torchtitan.models.common.final_hidden_z_loss import final_hidden_z_loss
from torchtitan.models.common.regularization import attach_hidden_z_loss, hidden_z_loss

from tests.utils import make_batch_metadata
from torchtitan.protocols.batch import BatchMetadata


def _helper_masked_spec(coef, *, on="output"):
    """Enable inherited helper coverage without selecting a config policy."""
    spec = HiddenZLoss(coef=coef, on=on)
    return spec


def _row_penalty(hidden, mask, coef=0.02):
    penalty = coef * hidden.float().abs().logsumexp(-1).square()
    while penalty.ndim > mask.ndim:
        penalty = penalty.mean(-1)
    return ((penalty * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()


def _inputs():
    hidden = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3) / 7 - 1
    # Position zero represents prompt; the last valid position may be EOS.
    mask = torch.tensor(
        [[True, True, True, False, False], [True, True, False, False, False]]
    )
    return hidden, mask


def test_projection_patterns_preserve_coefficients_with_masks_disabled():
    @dataclass
    class Model:
        experts: GroupedExpertsConfig

    config = Model(GroupedExpertsConfig(dim=8, hidden_dim=4, num_experts=2))
    set_hidden_z_loss(
        config,
        {"experts.w1": HiddenZLoss(coef=0.02), "experts.w3": 0.03},
    )
    assert config.experts.w1_hidden_z_loss_coef == 0.02
    assert config.experts.w3_hidden_z_loss_coef == 0.03


@pytest.mark.parametrize("kind", ["hidden", "final"])
def test_masked_hidden_penalty_matches_selected_rows_and_full_gradient(kind):
    hidden, mask = _inputs()
    actual_input = hidden.clone().requires_grad_()
    reference_input = hidden.clone().requires_grad_()
    coef = 0.02
    # Counts deliberately differ from physical lengths, as in SFT.
    counts = torch.tensor([1, 2])
    if kind == "hidden":
        actual = hidden_z_loss(actual_input, coef=coef, token_mask=mask)
        penalty = coef * reference_input.abs().logsumexp(-1).square()
        expected = ((penalty * mask).sum(-1) / mask.sum(-1)).mean()
    else:
        actual = final_hidden_z_loss(actual_input, counts, coef=coef, token_mask=mask)
        expected = (
            sum(
                coef
                * reference_input[b, mask[b]].abs().logsumexp(-1).square().sum()
                / counts[b]
                for b in range(2)
            )
            / 2
        )
    actual.backward()
    expected.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_input.grad, reference_input.grad)
    assert actual_input.grad[~mask].count_nonzero() == 0
    assert actual_input.grad[0, 0].count_nonzero() > 0
    assert actual_input.grad[0, 2].count_nonzero() > 0


@pytest.mark.parametrize("kind", ["hidden", "final"])
def test_empty_physical_mask_has_finite_zero_penalty_and_gradient(kind):
    hidden, mask = _inputs()
    hidden.requires_grad_()
    mask.zero_()
    result = (
        hidden_z_loss(hidden, coef=0.02, token_mask=mask)
        if kind == "hidden"
        else final_hidden_z_loss(hidden, torch.zeros(2), coef=0.02, token_mask=mask)
    )
    result.backward()
    assert result.item() == 0.0
    assert torch.isfinite(hidden.grad).all()
    assert hidden.grad.count_nonzero() == 0


@pytest.mark.parametrize("on", ["input", "output"])
def test_hook_masks_are_rebound_for_each_forward_and_checkpoint(on):
    from torch.utils.checkpoint import checkpoint
    from torchtitan.models.common.nn_modules import Linear
    from torchtitan.models.common.regularization import bind_hidden_token_mask

    class Owner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = Linear.Config(
                in_features=3,
                out_features=3,
                bias=False,
                param_init={},
            ).build()
            with torch.no_grad():
                self.linear.weight.copy_(torch.eye(3))
            attach_hidden_z_loss(_helper_masked_spec(0.02, on=on), self.linear)
            bind_hidden_token_mask(self)

        def forward(self, x, *, batch_metadata):
            return self.linear(x)

    owner = Owner()
    hidden, physical = _inputs()
    inputs = [hidden.clone().requires_grad_(), (hidden + 0.1).clone().requires_grad_()]
    masks = [physical, ~physical]
    outputs = [
        checkpoint(
            owner, x, batch_metadata=BatchMetadata(token_mask=mask), use_reentrant=False
        )
        for x, mask in zip(inputs, masks)
    ]
    sum(output.sum() for output in outputs).backward()
    for x, mask in zip(inputs, masks):
        oracle = x.detach().clone().requires_grad_()
        expected = oracle.sum() + _row_penalty(oracle, mask)
        expected.backward()
        torch.testing.assert_close(x.grad, oracle.grad)
    owner.eval()
    evaluated = hidden.clone().requires_grad_()
    owner(evaluated, batch_metadata=make_batch_metadata(evaluated)).sum().backward()
    torch.testing.assert_close(evaluated.grad, torch.ones_like(hidden))
    owner.train()
    trained = hidden.clone().requires_grad_()
    owner(trained, batch_metadata=BatchMetadata(token_mask=physical)).sum().backward()
    assert trained.grad[physical].gt(1).any()


@pytest.mark.parametrize("on", ["input", "output"])
def test_named_hook_context_prefers_metadata_mask(on):
    from torchtitan.models.common.regularization import bind_hidden_token_mask
    from torchtitan.protocols.batch import BatchMetadata

    class Owner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 3, bias=False)
            with torch.no_grad():
                self.linear.weight.copy_(torch.eye(3))
            attach_hidden_z_loss(_helper_masked_spec(0.02, on=on), self.linear)
            bind_hidden_token_mask(self)

        def forward(self, value, *, batch_metadata):
            return self.linear(value)

    model = Owner()
    hidden, physical = _inputs()
    metadata = BatchMetadata(token_mask=physical)
    actual = hidden.clone().requires_grad_()
    model(
        actual,
        batch_metadata=metadata,
    ).sum().backward()
    reference = hidden.clone().requires_grad_()
    (reference.sum() + _row_penalty(reference, physical)).backward()
    torch.testing.assert_close(actual.grad, reference.grad)
    assert model.linear._hidden_token_mask is None


def test_unmasked_reductions_keep_exact_reference_operations():
    hidden, _ = _inputs()
    counts = torch.tensor([1, 2])
    per_token = 0.02 * torch.logsumexp(hidden.float().abs(), -1).square()
    physical = torch.ones(hidden.shape[:2], dtype=torch.bool)
    torch.testing.assert_close(
        hidden_z_loss(hidden, coef=0.02, token_mask=physical), per_token.mean()
    )
    assert torch.equal(
        final_hidden_z_loss(hidden, counts, coef=0.02, token_mask=physical),
        (per_token.sum(-1) / counts).mean(),
    )


@pytest.mark.parametrize("kind", ["hidden", "final"])
def test_invalid_capacity_rows_cannot_poison_masked_regularizer(kind):
    hidden, mask = _inputs()
    hidden[~mask] = float("nan")
    hidden.requires_grad_()
    result = (
        hidden_z_loss(hidden, coef=0.02, token_mask=mask)
        if kind == "hidden"
        else final_hidden_z_loss(
            hidden, torch.tensor([1, 2]), coef=0.02, token_mask=mask
        )
    )
    result.backward()
    assert torch.isfinite(result)
    assert torch.isfinite(hidden.grad).all()
    assert hidden.grad[~mask].count_nonzero() == 0


def test_owner_mask_policy_is_known_before_config_attaches_its_hook():
    from torchtitan.models.common.regularization import (
        attach_hidden_z_loss,
        bind_hidden_token_mask,
    )

    spec = _helper_masked_spec(0.02, on="input")

    class Owner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            bind_hidden_token_mask(self, own_spec=spec)

        def forward(self, x, *, batch_metadata):
            return x * 2

    owner = Owner()
    attach_hidden_z_loss(spec, owner)
    hidden, mask = _inputs()
    hidden.requires_grad_()
    owner(hidden, batch_metadata=BatchMetadata(token_mask=mask)).sum().backward()
    reference = hidden.detach().clone().requires_grad_()
    (2 * reference.sum() + _row_penalty(reference, mask)).backward()
    torch.testing.assert_close(hidden.grad, reference.grad)


def test_copied_pipeline_owner_binds_only_its_retained_modules():
    from copy import deepcopy
    from torchtitan.models.common.nn_modules import Linear
    from torchtitan.models.common.regularization import bind_hidden_token_mask

    class Owner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleDict(
                {
                    str(i): Linear.Config(
                        in_features=3,
                        out_features=3,
                        bias=False,
                        param_init={},
                    ).build()
                    for i in range(2)
                }
            )
            for layer in self.layers.values():
                with torch.no_grad():
                    layer.weight.copy_(torch.eye(3))
                attach_hidden_z_loss(_helper_masked_spec(0.02), layer)
            bind_hidden_token_mask(self)

        def forward(self, x, *, batch_metadata):
            for layer in self.layers.values():
                x = layer(x)
            return x

    original = Owner()
    stage = deepcopy(original)
    del stage.layers["0"]
    hidden, mask = _inputs()
    hidden.requires_grad_()
    stage(hidden, batch_metadata=BatchMetadata(token_mask=mask)).sum().backward()
    reference = hidden.detach().clone().requires_grad_()
    (reference.sum() + _row_penalty(reference, mask)).backward()
    torch.testing.assert_close(hidden.grad, reference.grad)
    assert original.layers["1"]._hidden_token_mask is None


def test_final_unmasked_policy_preserves_a_masked_generic_norm_hook():
    from torchtitan.models.common.regularization import (
        attach_hidden_z_loss,
        bind_hidden_token_mask,
    )
    from torchtitan.models.common.final_hidden_z_loss import attach_final_hidden_z_loss

    class Owner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.Identity()
            attach_hidden_z_loss(_helper_masked_spec(0.02), self.norm)
            attach_final_hidden_z_loss(self.norm, coef=0.03)
            self.norm.pre_shift_target_counts = torch.tensor([1, 2])
            bind_hidden_token_mask(self)

        def forward(self, x, *, batch_metadata):
            return self.norm(x)

    owner = Owner()
    hidden, mask = _inputs()
    hidden.requires_grad_()
    output = owner(
        hidden,
        batch_metadata=BatchMetadata(
            token_mask=mask, pre_shift_target_counts=owner.norm.pre_shift_target_counts
        ),
    )
    (output.sum() + owner.norm.final_hidden_z_loss_value).backward()
    reference = hidden.detach().clone().requires_grad_()
    unmasked = (
        (0.03 * reference.abs().logsumexp(-1).square() * mask).sum(-1)
        / torch.tensor([1, 2])
    ).mean()
    expected = reference.sum() + _row_penalty(reference, mask) + unmasked
    expected.backward()
    torch.testing.assert_close(hidden.grad, reference.grad)


@pytest.mark.parametrize("shape", [(2, 3, 4, 5), (2, 2, 2, 3)])
def test_qk_norm_mask_tracks_batch_and_sequence_axes(shape):
    from torchtitan.models.common.norms import RMSNorm

    batch, length, heads, dim = shape
    norm = RMSNorm.Config(
        normalized_shape=dim,
    ).build()
    attach_hidden_z_loss(_helper_masked_spec(0.02), norm)
    reference = RMSNorm.Config(normalized_shape=dim).build()
    with torch.no_grad():
        norm.weight.fill_(1)
        reference.weight.copy_(norm.weight)
    physical = torch.zeros(batch, length, dtype=torch.bool)
    physical[0, 0] = True
    norm._hidden_token_mask = physical
    values = torch.arange(batch * length * heads * dim).reshape(shape).float() / 10 + 1
    inputs = values.clone().requires_grad_()
    expected_inputs = values.clone().requires_grad_()
    output = norm(inputs)
    expected_output = reference(expected_inputs)
    expected = expected_output.sum() + _row_penalty(expected_output, physical)
    output.sum().backward()
    expected.backward()
    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(inputs.grad, expected_inputs.grad)
    torch.testing.assert_close(norm.weight.grad, reference.weight.grad)


@pytest.mark.parametrize("consumer", ["decoder", "mtp"])
def test_mtp_output_mask_keeps_its_leading_head_axis(consumer):
    import copy
    from tests.unit_tests.test_mtp import _make_tiny_decoder
    from torchtitan.models.common.regularization import (
        attach_hidden_z_loss,
        bind_hidden_token_mask,
    )

    torch.manual_seed(188)
    model = _make_tiny_decoder(1, n_layers=1)
    reference = copy.deepcopy(model)
    spec = _helper_masked_spec(0.02)
    attach_hidden_z_loss(spec, model if consumer == "decoder" else model.mtp)
    bind_hidden_token_mask(model, own_spec=spec if consumer == "decoder" else None)
    tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
    physical = torch.tensor([[True, False, True], [False, True, False]])
    output = model(
        tokens,
        batch_metadata=BatchMetadata(token_mask=physical),
    )
    expected_output = reference(
        tokens,
        batch_metadata=BatchMetadata(token_mask=physical),
    )
    penalty_source = expected_output if consumer == "decoder" else expected_output[1:]
    penalty = _row_penalty(penalty_source.permute(1, 2, 0, 3), physical)
    output.sum().backward()
    (expected_output.sum() + penalty).backward()
    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(
        model.tok_embeddings.weight.grad, reference.tok_embeddings.weight.grad
    )


def test_experts_accept_routing_counts_without_source_mask(monkeypatch):
    from torchtitan.models.common.moe.experts.gmm import GroupedExperts

    experts = GroupedExperts.Config(
        dim=8,
        hidden_dim=8,
        num_experts=4,
        w1_hidden_z_loss_coef=0.02,
    ).build()
    # The public dispatch boundary relies on final routing IDs and counts.
    # CUDA GEMMs are not involved.
    monkeypatch.setattr(
        experts, "_experts_forward", lambda value, counts, **kwargs: value
    )
    values = torch.randn(1, 2, 8)
    scores = torch.ones(1, 2, 1)
    ids = torch.tensor([[[0], [1]]])
    counts = torch.tensor([1, 1, 0, 0])
    torch.testing.assert_close(experts(values, scores, ids, counts), values)
    experts.eval()
    torch.testing.assert_close(experts(values, scores, ids, counts), values)
    experts.train()
    torch.testing.assert_close(experts(values, scores, ids, counts), values)
