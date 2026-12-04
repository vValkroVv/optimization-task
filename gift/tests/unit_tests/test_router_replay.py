"""Replay selects experts while retaining native gate gradients and recompute."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from tests.unit_tests.sft_config_helpers import _load_experiment
from torchtitan.config import ActivationCheckpointConfig
from torchtitan.distributed.activation_checkpoint import _apply_full_ac
from torchtitan.models.common.decoder_blocks import ResidualTransformerBlock
from torchtitan.models.gpt_oss.model import GptOssTransformerBlock
from torchtitan.models.llama4.model import Llama4TransformerBlock
from torchtitan.protocols.batch import BatchMetadata
from torchtitan.models.common.moe.router import TokenChoiceTopKRouter
from torchtitan.models.common.nn_modules import Linear


def make_router():
    return TokenChoiceTopKRouter.Config(
        gate=Linear.Config(in_features=4, out_features=6, bias=False),
        top_k=2,
        route_norm=True,
        route_scale=2.0,
    ).build()


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_replay_uses_fresh_weights_and_gradients(recompute, dtype):
    torch.manual_seed(7)
    router = make_router()
    x = torch.randn(1, 3, 4, requires_grad=True)
    ids = torch.tensor([[[4, 1], [0, 5], [-1, -1]]], dtype=dtype)
    native_ids = router(x)[1]
    expected_ids = ids.to(torch.int64).clone()
    expected_ids[:, -1] = native_ids[:, -1]

    def forward(x):
        return router(x, expert_indices=ids)[:2]

    actual, selected = (
        checkpoint(forward, x, use_reentrant=False) if recompute else forward(x)
    )
    torch.testing.assert_close(selected, expected_ids)
    scores = router(x)[2]
    expected = scores.gather(-1, expected_ids)
    expected = expected / (expected.sum(-1, keepdim=True) + 1e-20) * 2.0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    factors = torch.tensor([1.0, 3.0])
    params = (x, router.gate.weight)
    gradients = torch.autograd.grad((actual * factors).sum(), params, retain_graph=True)
    references = torch.autograd.grad((expected * factors).sum(), params)
    for actual_grad, reference in zip(gradients, references):
        torch.testing.assert_close(actual_grad, reference)
        assert actual_grad.abs().sum() > 0


def test_replay_rejects_bad_shape_and_dtype():
    router = make_router()
    x = torch.randn(1, 3, 4)
    with pytest.raises(ValueError, match="shape"):
        router(x, expert_indices=torch.zeros(1, 3, 1, dtype=torch.int64))
    for dtype in (torch.float32, torch.bool):
        with pytest.raises(ValueError, match="int32 or int64"):
            router(x, expert_indices=torch.zeros(1, 3, 2, dtype=dtype))


def _decoder(*, mtp=False):
    overrides = [
        ("model.config.layers", "[{block: mla_dense}, {block: mla_moe}]"),
        ("model.config.blocks.mla_dense.attention.inner_attention.type", "sdpa"),
        ("model.config.blocks.mla_moe.attention.inner_attention.type", "sdpa"),
    ]
    if not mtp:
        overrides += [
            ("model.config.mtp", "null"),
            ("loss", "!replace {type: cross_entropy}"),
        ]
    model = _load_experiment("gift_moe_debug", overrides).model_spec.model.build()
    model.init_states(buffer_device=torch.device("cpu"))
    return model


@pytest.mark.parametrize("compiled", [False, True])
def test_decoder_replay_matches_direct_router_replay(compiled):
    torch.manual_seed(45)
    reference = _decoder()
    model = deepcopy(reference)
    tokens = torch.tensor([[1, 2, 3, 4]])
    ids = torch.tensor(
        [[[5, 2, 0], [-1, -1, -1], [0, 4, 1], [3, 2, 5]]], dtype=torch.int32
    )
    metadata = BatchMetadata()
    router = reference.layers["1"].moe.router

    # Inject the same IDs directly at the reference router, bypassing the decoder API.
    def inject_ids(module, args, kwargs):
        return args, {**kwargs, "expert_indices": ids}

    with router.register_forward_pre_hook(inject_ids, with_kwargs=True):
        expected = reference(tokens, batch_metadata=metadata)
    block = _apply_full_ac(model.layers["1"], ActivationCheckpointConfig(mode="full"))
    model.layers["1"] = torch.compile(block, backend="inductor") if compiled else block
    actual = model(tokens, batch_metadata=metadata, routed_experts={"1": ids})
    torch.testing.assert_close(actual, expected)
    expected.square().mean().backward()
    actual.square().mean().backward()
    assert router.gate.weight.grad.abs().sum() > 0
    for param, ref_param in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(param.grad, ref_param.grad)


def test_decoder_rejects_invalid_replay_layers_and_mtp():
    tokens = torch.tensor([[1, 2]])
    metadata = BatchMetadata()
    ids = torch.zeros(1, 2, 3, dtype=torch.int64)
    model = _decoder()
    for layer, message in [("2", "unknown decoder layers"), ("0", "dense layer")]:
        with pytest.raises(ValueError, match=message):
            model(tokens, batch_metadata=metadata, routed_experts={layer: ids})
    model = _decoder(mtp=True)
    for replay in [{}, {"1": ids}]:
        with pytest.raises(ValueError, match="MTP"):
            model(tokens, batch_metadata=metadata, routed_experts=replay)


@pytest.mark.parametrize("block_type", [Llama4TransformerBlock, GptOssTransformerBlock])
def test_model_specific_blocks_forward_replay(block_type):
    block = block_type.__new__(block_type)
    torch.nn.Module.__init__(block)
    block.use_rope = False
    block.use_sliding_attention = False
    mask = torch.ones(1, 1, dtype=torch.bool)
    ids = torch.tensor([[[0, 1]]])
    hidden = torch.zeros(1, 1, 2)
    metadata = BatchMetadata()
    with patch.object(ResidualTransformerBlock, "forward", autospec=True) as base:
        block(
            hidden,
            None,
            {"nope": mask, "basic_mask": mask},
            batch_metadata=metadata,
            expert_indices=ids,
        )
        base.assert_called_once_with(
            block, hidden, None, mask, batch_metadata=metadata, expert_indices=ids
        )
