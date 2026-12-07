"""Explicit embedding masks compose with stacked-output hidden penalties."""

from copy import deepcopy

import pytest
import torch

from tests.unit_tests.test_embedding_physical_integration import _decoder, _inputs
from tests.utils import make_batch_metadata, make_hidden_z_metadata
from torchtitan.config.schema.models.common.regularization import HiddenZLoss
from torchtitan.models.common.aux_loss_math import logsumexp_square
from torchtitan.models.common.regularization import attach_hidden_z_loss


@pytest.mark.parametrize("consumer", ["decoder", "mtp"])
def test_explicit_embedding_mask_and_stacked_hidden_penalty(consumer):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(391)
        model = _decoder(mtp=2)
    reference = deepcopy(model)
    assert model._requires_embedding_token_mask
    owner = model if consumer == "decoder" else model.mtp
    spec = HiddenZLoss(coef=0.02)
    attach_hidden_z_loss(spec, owner)

    captured = []
    handle = reference.mtp.register_forward_hook(
        lambda module, args, output: captured.append(output)
    )
    tokens, physical = _inputs()
    metadata = make_batch_metadata(tokens)._replace(
        token_mask=physical,
        hidden_z_weights=make_hidden_z_metadata(physical).hidden_z_weights,
    )
    metadata = metadata._replace(mtp_heads=(metadata,) * 2)
    actual = model(
        tokens,
        batch_metadata=metadata,
    )
    expected = reference(
        tokens,
        batch_metadata=metadata,
    )
    handle.remove()
    source = expected if consumer == "decoder" else captured[0]
    # Match the FP32 LSE primitive so this check isolates mask/head composition.
    # Its independent numerical oracle is covered in test_aux_loss_math.py.
    per_token = spec.coef * logsumexp_square(source.permute(1, 2, 0, 3).float().abs())
    per_token = per_token.mean(-1)
    penalty = ((per_token * physical).sum(-1) / physical.sum(-1).clamp_min(1)).mean()
    actual.sum().backward()
    (expected.sum() + penalty).backward()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for (name, parameter), (reference_name, expected_parameter) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == reference_name
        assert (parameter.grad is None) == (expected_parameter.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(
                parameter.grad, expected_parameter.grad, rtol=1e-5, atol=1e-7
            )
