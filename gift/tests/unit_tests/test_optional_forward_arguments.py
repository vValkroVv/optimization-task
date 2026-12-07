"""Optional masks in required batch metadata preserve pretraining behavior."""

import copy
import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tests.unit_tests.test_mtp import _make_tiny_decoder
from torchtitan.components.batch import shift_mtp_labels
from torchtitan.config import ActivationCheckpointConfig, CompileConfig
from torchtitan.distributed.activation_checkpoint import apply_ac
from torchtitan.distributed.compile import apply_compile
from torchtitan.models.common.decoder_blocks.transformer_block import (
    ResidualTransformerBlock,
)
from torchtitan.models.common.moe import GroupedExperts, MoE, TokenChoiceTopKRouter
from torchtitan.models.common.moe.const import ScoreFunc
from torchtitan.models.common.nn_modules import Linear

from tests.utils import make_batch_metadata
from torchtitan.protocols.batch import BatchMetadata
from tests.utils import make_loss_metadata


def _parameter_gradients(module: nn.Module):
    return [
        (name, None if parameter.grad is None else parameter.grad.detach().clone())
        for name, parameter in module.named_parameters()
    ]


def _assert_gradients_equal(actual, expected) -> None:
    assert len(actual) == len(expected)
    for (actual_name, actual_grad), (expected_name, expected_grad) in zip(
        actual, expected, strict=True
    ):
        assert actual_name == expected_name
        if actual_grad is None or expected_grad is None:
            assert actual_grad is expected_grad is None
        else:
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def _run_decoder(model, tokens, labels, *, pass_none):
    model.zero_grad(set_to_none=True)
    metadata = make_batch_metadata(
        tokens, num_mtp_heads=model._num_mtp_heads if model.training else 0
    )
    if pass_none:
        metadata = metadata._replace(
            token_mask=None,
            token_labels_mask=None,
            mtp_heads=tuple(
                head._replace(token_mask=None, token_labels_mask=None)
                for head in metadata.mtp_heads
            ),
        )
    prediction = model(tokens, batch_metadata=metadata)

    if model.training:
        from torchtitan.components.loss import MTPLoss

        loss_fn = MTPLoss.Config(num_chunks=2, loss_weights=[0.2, 0.7]).build()
        loss_fn.set_lm_head(model.lm_head)
        loss = loss_fn(
            prediction,
            labels,
            batch_metadata=make_loss_metadata(
                labels,
                mtp_targets=(shift_mtp_labels(labels, 1), shift_mtp_labels(labels, 2)),
            ),
        )
    else:
        loss = F.cross_entropy(
            prediction.flatten(0, 1), labels.flatten(), ignore_index=-100
        )
    loss.backward()
    return prediction.detach(), loss.detach(), _parameter_gradients(model)


@pytest.mark.parametrize("training", [False, True])
def test_built_dense_decoder_and_mtp_match_none_and_all_real_masks(training):
    torch.manual_seed(420)
    reference = _make_tiny_decoder(2, n_layers=1)
    candidate = copy.deepcopy(reference)
    reference.train(training)
    candidate.train(training)

    generator = torch.Generator().manual_seed(421)
    tokens = torch.randint(0, 16, (2, 8), generator=generator)
    labels = torch.randint(0, 16, (2, 8), generator=generator)
    labels[:, -1] = -100

    observed: dict[str, list[dict[str, object]]] = {}
    watched = {"decoder_block": candidate.layers["0"]}
    if training:
        watched.update(
            {
                "mtp": candidate.mtp,
                "mtp_block": candidate.mtp.layers["0"],
                "mtp_transformer_block": candidate.mtp.layers["0"].block,
            }
        )
    handles = []
    for name, module in watched.items():
        observed[name] = []
        handles.append(
            module.register_forward_pre_hook(
                lambda _module, _args, kwargs, *, name=name: observed[name].append(
                    dict(kwargs)
                ),
                with_kwargs=True,
            )
        )
    try:
        expected = _run_decoder(reference, tokens, labels, pass_none=False)
        actual = _run_decoder(candidate, tokens, labels, pass_none=True)
    finally:
        for handle in handles:
            handle.remove()

    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    _assert_gradients_equal(actual[2], expected[2])
    for name, calls in observed.items():
        assert len(calls) == 1
        if name == "mtp":
            assert calls[0].pop("mtp_batch") is None
        assert set(calls[0]) == {"batch_metadata"}
        assert calls[0]["batch_metadata"].token_mask is None
        assert calls[0]["batch_metadata"].token_labels_mask is None


class _IdentityExperts(nn.Module):
    def forward(self, values, *_args, **_kwargs):
        return values

    def sync_combine(self):
        pass


class _ZeroAttention(nn.Module):
    def forward(self, values, *_args, **_kwargs):
        return torch.zeros_like(values)


def _moe_block() -> ResidualTransformerBlock:
    moe = MoE.Config(
        experts=GroupedExperts.Config(dim=4, hidden_dim=8, num_experts=4),
        router=TokenChoiceTopKRouter.Config(
            gate=Linear.Config(in_features=4, out_features=4, bias=False),
            top_k=2,
            score_func=ScoreFunc.SOFTMAX,
        ),
        router_aux_loss_coef=0.0,
        router_z_loss_coef=0.0,
    ).build()
    moe.experts = _IdentityExperts()

    # Exercise the production residual-block forward with identity plumbing so
    # this contract test reaches the real MoE without a GPU expert kernel.
    block = object.__new__(ResidualTransformerBlock)
    nn.Module.__init__(block)
    block.attention = _ZeroAttention()
    block.attention_norm = nn.Identity()
    block.ffn_norm = nn.Identity()
    block.post_attn_norm = None
    block.post_ffn_norm = None
    block.attn_residual_scale = None
    block.ffn_residual_scale = None
    block.moe_enabled = True
    block.moe = moe
    block.feed_forward = None
    block.eval()
    return block


def test_moe_block_preserves_explicit_metadata_and_gradients():
    torch.manual_seed(422)
    reference = _moe_block()
    candidate = copy.deepcopy(reference)
    values = torch.randn(2, 5, 4)
    token_mask = torch.tensor(
        [[True, True, True, False, False], [True, True, False, False, False]]
    )
    observed = []
    hook = candidate.moe.register_forward_pre_hook(
        lambda _module, _args, kwargs: observed.append(dict(kwargs)),
        with_kwargs=True,
    )
    try:
        reference_input = values.clone().requires_grad_()
        expected_output = reference(
            reference_input,
            torch.empty(0),
            batch_metadata=BatchMetadata(token_mask=token_mask),
        )
        expected_loss = expected_output.square().sum()
        expected_loss.backward()

        candidate_input = values.clone().requires_grad_()
        actual_output = candidate(
            candidate_input,
            torch.empty(0),
            batch_metadata=BatchMetadata(token_mask=token_mask),
        )
        actual_loss = actual_output.square().sum()
        actual_loss.backward()
    finally:
        hook.remove()

    assert len(observed) == 1
    assert observed[0]["batch_metadata"].token_mask is token_mask
    torch.testing.assert_close(actual_output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(
        candidate_input.grad, reference_input.grad, rtol=0, atol=0
    )
    _assert_gradients_equal(
        _parameter_gradients(candidate), _parameter_gradients(reference)
    )


@pytest.mark.skipif(
    os.environ.get("RUN_ARGS_LOSS_CUDA") != "1",
    reason="set RUN_ARGS_LOSS_CUDA=1 to run the focused native CUDA wrapper check",
)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_inductor_full_ac_mtp_none_mask_parity():
    """Opt-in native CUDA check for compiled full-AC Decoder/MTP calls."""
    from torchtitan.components.loss import MTPLoss

    device = torch.device("cuda")
    torch.manual_seed(423)
    model = _make_tiny_decoder(2, n_layers=1).to(device)
    model.init_states(buffer_device=device)
    model.train()
    apply_ac(
        model,
        ActivationCheckpointConfig(mode="full"),
        model_compile_enabled=True,
    )
    apply_compile(model, CompileConfig(backend="inductor"))

    generator = torch.Generator(device=device).manual_seed(424)
    tokens = torch.randint(0, 16, (2, 8), generator=generator, device=device)
    labels = torch.randint(0, 16, (2, 8), generator=generator, device=device)
    labels[:, -1] = -100
    results = []
    for pass_none in (False, True):
        model.zero_grad(set_to_none=True)
        metadata = make_batch_metadata(
            tokens, num_mtp_heads=model._num_mtp_heads if model.training else 0
        )
        if pass_none:
            metadata = metadata._replace(
                token_mask=None,
                token_labels_mask=None,
                mtp_heads=tuple(
                    head._replace(token_mask=None, token_labels_mask=None)
                    for head in metadata.mtp_heads
                ),
            )
        prediction = model(tokens, batch_metadata=metadata)
        prediction.retain_grad()
        loss_fn = MTPLoss.Config(num_chunks=2, loss_weights=[0.2, 0.7]).build()
        loss_fn.set_lm_head(model.lm_head)
        loss = loss_fn(
            prediction,
            labels,
            batch_metadata=make_loss_metadata(
                labels,
                mtp_targets=(shift_mtp_labels(labels, 1), shift_mtp_labels(labels, 2)),
            ),
        )
        loss.backward()
        results.append(
            (
                prediction.detach().clone(),
                loss.detach().clone(),
                prediction.grad.detach().clone(),
                _parameter_gradients(model),
            )
        )

    torch.testing.assert_close(results[1][0], results[0][0], rtol=0, atol=0)
    torch.testing.assert_close(results[1][1], results[0][1], rtol=0, atol=0)
    torch.testing.assert_close(results[1][2], results[0][2], rtol=0, atol=0)
    _assert_gradients_equal(results[1][3], results[0][3])
