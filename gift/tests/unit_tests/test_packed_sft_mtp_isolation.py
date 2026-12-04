"""Packed SFT producer-to-native-hybrid isolation and MTP target regression.

Set SFT004_NATIVE_CUDA=1 to require the native CUDA gate. CPU tests exercise
real grouped experts and local dispatch, but do not substitute attention kernels.
"""

import importlib
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from torchtitan.components.batch import prepare_decoder_batch
from torchtitan.components.loss import IGNORE_INDEX, MTPLoss
from torchtitan.config import ParallelismConfig
from torchtitan.datasets.streaming.text.collators import TextSFTCollator
from torchtitan.models.common.attention import (
    AttentionMaskKind,
    GatedDeltaNet,
    MaskType,
    MLA,
)
from torchtitan.models.common.decoder_blocks import Decoder
from torchtitan.models.common.moe import (
    GroupedExperts,
    LocalTokenDispatcher,
    MoE,
    TokenChoiceTopKRouter,
)
from torchtitan.models.common.nn_modules import Linear
from torchtitan.protocols.batch import BatchMetadata
from tests.unit_tests.sft_config_helpers import gift_3_5_debugmodel_sft_packed
from tests.utils import make_loss_metadata


_BOS, _EOS = 1, 2


class _BatchMetadataDecoder(Decoder):
    """Small decoder shell for exercising real batch preparation only."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.attention_config = SimpleNamespace(
            mask_type=MaskType.BLOCK_CAUSAL,
            attention_mask_kind=AttentionMaskKind.VARLEN,
        )
        self._num_mtp_heads = 2


def _samples():
    # Singleton prefix, two-token dialogue, then two longer dialogues. EOS at
    # index 5 ends an interior turn and must not sever the following answer.
    rows = [
        [
            _EOS,
            _BOS,
            _EOS,
            _BOS,
            10,
            _EOS,
            11,
            12,
            13,
            14,
            _EOS,
            _BOS,
            20,
            21,
            22,
            23,
            24,
            _EOS,
        ],
        [_EOS, _BOS, _EOS, _BOS, 30, _EOS, 31, 32, _EOS],
    ]
    samples = []
    for row in rows:
        labels = torch.tensor(row)
        labels[4:6] = IGNORE_INDEX
        samples.append({"tokens": torch.tensor(row), "labels": labels})
    return samples


def _batch(samples=None):
    return TextSFTCollator(
        seq_len=128,
        padding_multiple=128,
        pad_token_id=0,
        packed_sft=True,
        eos_token_id=_EOS,
        bos_token_id=_BOS,
    )(_samples() if samples is None else samples)


def _expected_targets(samples, head, shape):
    expected = torch.full(shape, IGNORE_INDEX, dtype=torch.long)
    for row, sample in enumerate(samples):
        tokens, labels = sample["tokens"], sample["labels"]
        document = 0
        documents = []
        for column, token in enumerate(tokens.tolist()):
            if column and token == _BOS and tokens[column - 1] == _EOS:
                document += 1
            documents.append(document)
        for column in range(len(tokens) - head - 1):
            target = column + head + 1
            if documents[column] == documents[target]:
                expected[row, column] = labels[target]
    return expected


def test_packed_sft_produces_positions_and_complete_target_horizons():
    samples = _samples()
    before = [{name: value.clone() for name, value in s.items()} for s in samples]
    inputs, labels = _batch(samples)
    assert inputs["input"].shape == labels.shape == (2, 128)
    assert inputs["token_mask"].sum(1).tolist() == [18, 9]
    assert inputs["positions"][0, :18].tolist() == [
        0,
        0,
        1,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
    ]
    assert inputs["pre_shift_target_counts"].tolist() == [16, 7]
    raw_shifted = torch.full_like(labels, IGNORE_INDEX)
    for row, sample in enumerate(samples):
        raw_shifted[row, : sample["labels"].numel() - 1] = sample["labels"][1:]
    # The collator excludes BOS targets while preserving the raw row counts.
    raw_shifted.masked_fill_(raw_shifted == _BOS, IGNORE_INDEX)
    torch.testing.assert_close(labels, raw_shifted, rtol=0, atol=0)
    # Callbacks consume the raw aligned labels. The decoder preparation owns
    # loss-only seam masking after those callbacks have recovered raw counts.
    model = _BatchMetadataDecoder()
    _, targets, _, kwargs = prepare_decoder_batch(
        inputs,
        labels,
        [model],
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=ParallelismConfig(),
        device=torch.device("cpu"),
        sft_mode=True,
    )
    torch.testing.assert_close(
        kwargs["batch_metadata"].positions, inputs["positions"], rtol=0, atol=0
    )
    torch.testing.assert_close(labels, raw_shifted, rtol=0, atol=0)
    for head in range(3):
        actual = (
            targets
            if head == 0
            else MTPLoss._shift_labels(
                targets, head, kwargs["batch_metadata"].positions
            )
        )
        torch.testing.assert_close(
            actual,
            _expected_targets(samples, head, labels.shape),
            rtol=0,
            atol=0,
        )
    for sample, original in zip(samples, before):
        for name in sample:
            torch.testing.assert_close(sample[name], original[name], rtol=0, atol=0)


@pytest.fixture
def native_device():
    if os.environ.get("SFT004_NATIVE_CUDA") != "1":
        pytest.skip("set SFT004_NATIVE_CUDA=1 to require native packed-SFT acceptance")
    assert torch.cuda.is_available(), "native packed-SFT acceptance requires CUDA"
    source = Path(__file__).resolve().parents[2] / "contrib/flash-linear-attention"
    for name in ("fla.ops.common.fused_conv_qkv", "fla.ops.gated_delta_rule"):
        module = importlib.import_module(name)
        assert Path(module.__file__).resolve().is_relative_to(source), module.__file__
    return torch.device("cuda")


def _hybrid_config():
    config = gift_3_5_debugmodel_sft_packed(num_mtp=2).model_spec.model
    # Keep native GDN, MLA, local dispatch and grouped experts. The selected-CE
    # causality test excludes the deliberately batch-coupled auxiliary objective.
    moe = deepcopy(next(layer.moe for layer in config.layers if layer.moe))
    moe.router_aux_loss_coef = moe.router_z_loss_coef = 0.0
    gdn = next(
        layer
        for layer in config.layers
        if isinstance(layer.attention, GatedDeltaNet.Config)
    )
    mla = next(
        layer for layer in config.layers if isinstance(layer.attention, MLA.Config)
    )
    config.layers = [deepcopy(gdn), deepcopy(mla)]
    for layer in config.layers:
        layer.feed_forward, layer.moe = None, deepcopy(moe)
    return config


def test_native_packed_sft_main_and_two_mtp_heads(native_device):
    """Use real collator positions, Decoder metadata, native GDN/MLA and loss."""
    torch.manual_seed(1004)
    model = _hybrid_config().build().to(native_device)
    model.init_states(buffer_device=native_device)
    model.train()
    model._skip_lm_head = True
    routed = [module for module in model.modules() if isinstance(module, MoE)]
    assert routed and all(
        isinstance(module.experts, GroupedExperts) for module in routed
    )
    assert all(
        isinstance(module.experts.token_dispatcher, LocalTokenDispatcher)
        for module in routed
    )
    inputs, labels = _batch()
    inputs = {name: tensor.to(native_device) for name, tensor in inputs.items()}
    labels = labels.to(native_device)
    dims = SimpleNamespace(cp_enabled=False)
    tokens, targets, _, kwargs = prepare_decoder_batch(
        inputs,
        labels,
        [model],
        parallel_dims=dims,
        parallelism=ParallelismConfig(),
        device=native_device,
        sft_mode=True,
    )
    torch.testing.assert_close(
        kwargs["batch_metadata"].positions, inputs["positions"], rtol=0, atol=0
    )

    def forward(value):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(value, **kwargs)

    with torch.no_grad():
        reference = forward(tokens)
        assert reference.shape[:3] == (3, 2, 128)
        changed = tokens.clone()
        changed[0, [4, 6, 7, 8, 9]] += 50
        other_document = forward(changed)
        torch.testing.assert_close(
            other_document[:, 0, 11:18], reference[:, 0, 11:18], rtol=0, atol=0
        )
        torch.testing.assert_close(
            other_document[:, 1], reference[:, 1], rtol=0, atol=0
        )

        # Keep producer-owned document metadata while changing all embeddings
        # in the following dialogue, including its BOS. Even ineligible seam
        # outputs must not import another dialogue's teacher-forced embeddings.
        changed = tokens.clone()
        changed[0, 11:18] += 50
        following_document = forward(changed)
        torch.testing.assert_close(
            following_document[:, 0, :11], reference[:, 0, :11], rtol=0, atol=0
        )

        changed = tokens.clone()
        changed[~inputs["token_mask"]] = 70
        padded = forward(changed)
        for row, length in enumerate((18, 9)):
            torch.testing.assert_close(
                padded[:, row, :length], reference[:, row, :length], rtol=0, atol=0
            )

        changed = tokens.clone()
        changed[0, 8] += 50
        future = forward(changed)
        for head in range(3):
            torch.testing.assert_close(
                future[head, 0, 3 : 8 - head],
                reference[head, 0, 3 : 8 - head],
                rtol=0,
                atol=0,
            )
        # MTP may see exactly its own teacher-forced future inputs.
        assert not torch.equal(future[1, 0, 7], reference[1, 0, 7])
        assert not torch.equal(future[2, 0, 6], reference[2, 0, 6])

        changed = tokens.clone()
        changed[0, 4] += 50  # Masked prompt before the interior turn EOS.
        prompt = forward(changed)
        for head in range(3):
            assert not torch.equal(prompt[head, 0, 6], reference[head, 0, 6])

    loss_fn = MTPLoss.Config(num_chunks=3, loss_weights=[0.3, 0.2]).build()
    loss_fn.set_lm_head(model.lm_head)
    hidden = forward(tokens)
    packed_targets = loss_fn.pack_targets(
        targets,
        kwargs["batch_metadata"].positions,
        pre_shift_target_counts=inputs["pre_shift_target_counts"],
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = loss_fn(
            hidden,
            packed_targets,
            batch_metadata=make_loss_metadata(packed_targets),
            document_aware_loss=True,
        )
    assert torch.isfinite(loss)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected_loss = torch.zeros((), device=native_device)
        for head, weight in enumerate((1.0, 0.3, 0.2)):
            expected_targets = _expected_targets(_samples(), head, labels.shape).to(
                native_device
            )
            logits = model.lm_head(hidden[head].detach()).float()
            per_token = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1),
                expected_targets.flatten(),
                ignore_index=IGNORE_INDEX,
                reduction="none",
            ).reshape_as(labels)
            counts = (
                inputs["pre_shift_target_counts"]
                if head == 0
                else (expected_targets != IGNORE_INDEX).sum(1)
            )
            expected_loss += weight * (per_token.sum(1) / counts.clamp_min(1)).sum() / 2
    torch.testing.assert_close(loss.detach(), expected_loss, rtol=1e-5, atol=1e-5)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    for head in model.mtp.layers.values():
        assert head.input_proj.weight.grad.abs().sum() > 0

    # Inspect gradients of each physical input embedding rather than only
    # shared embedding-weight gradients, which pool repeated token identities.
    embeddings = []
    handle = model.tok_embeddings.register_forward_hook(
        lambda module, args, output: embeddings.append(output)
    )
    try:
        hidden = forward(tokens)
        original_embeddings = embeddings[-1]
        changed = tokens.clone()
        changed[0, 11:18] += 50
        perturbed = forward(changed)
        changed_embeddings = embeddings[-1]
        for head in range(3):
            for column in (5, 6, 9 - head):
                target = _expected_targets(_samples(), head, labels.shape)[0, column]
                assert target != IGNORE_INDEX
                gradients = []
                for output, embedded in (
                    (hidden, original_embeddings),
                    (perturbed, changed_embeddings),
                ):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        selected = torch.nn.functional.cross_entropy(
                            model.lm_head(output[head, 0, column]).float().unsqueeze(0),
                            target.to(native_device).reshape(1),
                        )
                    gradient = torch.autograd.grad(
                        selected, embedded, retain_graph=True
                    )[0]
                    allowed = torch.zeros_like(tokens, dtype=torch.bool)
                    allowed[0, 3 : column + head + 1] = True
                    assert torch.count_nonzero(gradient[~allowed]) == 0
                    assert gradient[0, column + head].abs().sum() > 0
                    gradients.append(gradient)
                torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
    finally:
        handle.remove()


def _cpu_moe(*, auxiliary=False):
    # Align dimensions for the actual CPU bf16 grouped-mm implementation.
    model = MoE.Config(
        experts=GroupedExperts.Config(dim=32, hidden_dim=32, num_experts=4),
        router=TokenChoiceTopKRouter.Config(
            gate=Linear.Config(in_features=32, out_features=4),
            top_k=2,
        ),
        load_balance_coeff=1e-3,
        router_aux_loss_coef=0.17 if auxiliary else 0.0,
        router_z_loss_coef=0.07 if auxiliary else 0.0,
    ).build()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.15)
        model.expert_bias_E.copy_(torch.tensor([0.1, -0.2, 0.3, -0.1]))
    assert isinstance(model.experts.token_dispatcher, LocalTokenDispatcher)
    return model


def _moe_metadata(inputs):
    return BatchMetadata(
        token_mask=inputs["token_mask"],
        positions=inputs["positions"],
    )


def test_actual_cpu_moe_dispatch_preserves_selected_ce_input_isolation():
    """No attention surrogate: test real router/dispatch/grouped-expert locality."""
    torch.manual_seed(1057)
    model = _cpu_moe()
    inputs, _ = _batch()
    metadata = _moe_metadata(inputs)
    embedded = torch.randn(2, 128, 32, requires_grad=True)
    changed = embedded.detach().clone()
    changed[0, 11:18].add_(3.0)
    changed.requires_grad_()
    before_bias = model.expert_bias_E.clone()
    reference = model(embedded, batch_metadata=metadata)
    perturbed = model(changed, batch_metadata=metadata)
    torch.testing.assert_close(reference[0, :11], perturbed[0, :11], rtol=0, atol=0)
    torch.testing.assert_close(reference[1], perturbed[1], rtol=0, atol=0)
    weight = torch.randn(7, 32)
    gradients = []
    for output, value in ((reference, embedded), (perturbed, changed)):
        selected = torch.nn.functional.cross_entropy(
            torch.nn.functional.linear(output[0, 6].float(), weight).unsqueeze(0),
            torch.tensor([3]),
        )
        gradients.append(torch.autograd.grad(selected, value)[0])
    allowed = torch.zeros_like(inputs["input"], dtype=torch.bool)
    allowed[0, 6] = True
    assert gradients[0][0, 6].abs().sum() > 0
    assert torch.count_nonzero(gradients[0][~allowed]) == 0
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
    torch.testing.assert_close(model.expert_bias_E, before_bias, rtol=0, atol=0)
    assert model.tokens_per_expert_E.sum() == 2 * inputs["token_mask"].sum() * 2


def test_actual_cpu_moe_auxiliary_gradients_match_literal_population_objective():
    """Auxiliary balancing intentionally couples documents in one storage row."""
    torch.manual_seed(1058)
    model = _cpu_moe(auxiliary=True)
    reference = deepcopy(model)
    reference.router_aux_loss_coef = reference.router_z_loss_coef = 0.0
    inputs, _ = _batch()
    metadata = _moe_metadata(inputs)
    value = torch.randn(2, 128, 32, requires_grad=True)
    wanted_value = value.detach().clone().requires_grad_()
    actual = model(value, batch_metadata=metadata)
    wanted = reference(wanted_value, batch_metadata=metadata)
    torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    _, _, scores, logits = reference.router(wanted_value, reference.expert_bias_E)
    mask = inputs["input"].ne(0).float()
    counts = mask.sum(1).clamp_min(1)
    probabilities = scores / scores.sum(-1, keepdim=True)
    selected_ids = scores.topk(2, dim=-1).indices
    selected_counts = torch.nn.functional.one_hot(selected_ids, 4).float()
    frequencies = (
        (selected_counts * mask[..., None, None]).sum((1, 2))
        * 4
        / (counts[:, None] * 2)
    )
    mean_probabilities = (probabilities * mask[..., None]).sum(1) / counts[:, None]
    literal_aux = 0.17 * (frequencies * mean_probabilities).sum(-1).mean()
    literal_z = (
        0.07 * ((logits.float().logsumexp(-1).square() * mask).sum(1) / counts).mean()
    )
    # The forward value excludes grad-only auxiliary splices by contract.
    weight = torch.randn(7, 32)

    def selected_ce(output):
        return torch.nn.functional.cross_entropy(
            torch.nn.functional.linear(output[0, 6].float(), weight).unsqueeze(0),
            torch.tensor([3]),
        )

    selected_ce(actual).backward()
    (selected_ce(wanted) + literal_aux + literal_z).backward()
    torch.testing.assert_close(value.grad, wanted_value.grad, rtol=1e-5, atol=1e-6)
    for (name, parameter), (wanted_name, wanted_parameter) in zip(
        model.named_parameters(), reference.named_parameters()
    ):
        assert name == wanted_name and parameter.grad is not None
        torch.testing.assert_close(
            parameter.grad, wanted_parameter.grad, rtol=1e-5, atol=1e-6
        )
    assert value.grad[0, 11:18].abs().sum() > 0
