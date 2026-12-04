"""Batch context preserves original-row objectives and explicit input populations."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from torchtitan.callbacks.builtin.seq_length_warmup import SeqLengthWarmup
from torchtitan.components.batch import prepare_decoder_batch, split_pipeline_batch
from torchtitan.components.loss import ChunkedCELoss, CrossEntropyLoss, MTPLoss
from torchtitan.config import ParallelismConfig
from torchtitan.datasets.streaming.text.collators import (
    TextPretrainCollator,
    TextSFTCollator,
)
from torchtitan.models.common.attention import AttentionMaskKind, MaskType
from torchtitan.models.common.decoder_blocks import Decoder
from tests.utils import make_loss_metadata


def test_dense_mtp_preparation_does_not_build_unused_masks_or_target_counts(
    monkeypatch,
):
    from tests.unit_tests.test_mtp import _make_tiny_decoder
    from torchtitan.components import batch

    def unexpected(*args, **kwargs):
        raise AssertionError("Dense MTP needs no derived metadata tensors")

    monkeypatch.setattr(batch, "input_horizon_mask", unexpected)
    monkeypatch.setattr(MTPLoss, "_shift_labels", unexpected)
    model = _make_tiny_decoder(2)
    labels = torch.arange(8).repeat(2, 1)
    raw = torch.full((2,), 8, dtype=torch.int64)
    metadata = batch.prepare_batch_metadata(
        {"pre_shift_target_counts": raw},
        labels,
        [model],
        positions=None,
        token_mask=None,
    )
    assert len(metadata.mtp_heads) == 2
    for child in metadata.mtp_heads:
        assert child.input_horizon_mask is None
        assert child.pre_shift_target_counts is raw


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("sequence", [0, 3, 8])
def test_incremental_input_horizons_match_independent_heads(masked, sequence):
    from torchtitan.components.batch import input_horizon_mask

    reference = torch.empty(2, sequence, dtype=torch.int64)
    positions = (torch.arange(sequence) % 4).repeat(2, 1)
    mask = torch.arange(sequence).repeat(2, 1) % 3 != 0 if masked else None
    previous = None
    for head in range(1, 6):
        expected = input_horizon_mask(reference, positions, head, token_mask=mask)
        actual = input_horizon_mask(
            reference, positions, head, token_mask=mask, previous_horizon=previous
        )
        torch.testing.assert_close(actual, expected)
        previous = actual


def _model(*, training=True, packed=True, heads=2):
    # The real shared preparation dispatches on Decoder; its expensive attention
    # modules are irrelevant to the input-population boundary exercised here.
    model = Decoder.__new__(Decoder)
    torch.nn.Module.__init__(model)
    model.attention_config = SimpleNamespace(
        mask_type=MaskType.BLOCK_CAUSAL if packed else MaskType.CAUSAL,
        attention_mask_kind=AttentionMaskKind.VARLEN,
    )
    model._num_mtp_heads = heads
    model.train(training)
    return model


def _samples():
    return [
        {
            "tokens": torch.tensor([1, 5, 2, 1, 6, 7, 2]),
            "labels": torch.tensor([1, -100, 2, 1, -100, 7, 2]),
        },
        {"tokens": torch.tensor([1, 8, 2]), "labels": torch.tensor([1, -100, -100])},
        {
            "tokens": torch.tensor([1, 9, 10, 2]),
            "labels": torch.tensor([-100, 9, 10, 2]),
        },
    ]


def _collate(samples=None):
    return TextSFTCollator(
        seq_len=8, padding_multiple=8, packed_sft=True, eos_token_id=2, bos_token_id=1
    )(_samples() if samples is None else samples)


def _prepare(inputs, labels, *, training=True, packed=True, heads=2):
    return prepare_decoder_batch(
        inputs,
        labels,
        [_model(training=training, packed=packed, heads=heads)],
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=ParallelismConfig(),
        device=torch.device("cpu"),
        sft_mode=True,
    )


def _targets(samples, head, shape):
    """Independent source-index oracle; documents end only at EOS/BOS seams."""
    expected = torch.full(shape, -100, dtype=torch.int64)
    for row, sample in enumerate(samples):
        tokens, labels = sample["tokens"], sample["labels"]
        documents, document = [], 0
        for col in range(len(tokens)):
            if col and tokens[col - 1] == 2 and tokens[col] == 1:
                document += 1
            documents.append(document)
        for col in range(len(tokens) - head - 1):
            target = col + head + 1
            if documents[col] == documents[target] and labels[target] != 1:
                expected[row, col] = labels[target]
    return expected


@pytest.mark.parametrize("training", [False, True])
def test_producer_to_shared_preparation_preserves_raw_and_physical_populations(
    training,
):
    inputs, labels = _collate()
    before = {name: value.clone() for name, value in inputs.items()}
    original_labels = labels.clone()
    tokens, targets, extra, kwargs = _prepare(inputs, labels, training=training)
    metadata = kwargs["batch_metadata"]
    assert tokens is inputs["input"]
    assert targets.ndim == 2
    assert not extra
    assert metadata.token_labels_mask is inputs["token_labels_mask"]
    assert metadata.token_mask is inputs.get("token_mask")
    assert metadata.pre_shift_target_counts.tolist() == [5, 1, 3]
    torch.testing.assert_close(
        targets, _targets(_samples(), 0, labels.shape), rtol=0, atol=0
    )
    for row, sample in enumerate(_samples()):
        expected = torch.zeros(8, dtype=torch.bool)
        expected[: len(sample["labels"])] = sample["labels"] != -100
        torch.testing.assert_close(
            metadata.token_labels_mask[row], expected, rtol=0, atol=0
        )
    assert metadata.token_mask[0, 1] and not metadata.token_labels_mask[0, 1]
    assert metadata.token_mask[1].sum() == 3 and targets[1].eq(-100).all()
    assert len(metadata.mtp_heads) == (2 if training else 0)
    for child in metadata.mtp_heads:
        assert child.pre_shift_target_counts is metadata.pre_shift_target_counts
    torch.testing.assert_close(labels, original_labels, rtol=0, atol=0)
    for name in inputs:
        torch.testing.assert_close(inputs[name], before[name], rtol=0, atol=0)


def _row_loss(logits, labels, counts):
    ce = F.cross_entropy(
        logits.float().flatten(0, 1),
        labels.flatten(),
        ignore_index=-100,
        reduction="none",
    ).view_as(labels)
    z = logits.float().logsumexp(-1).square().masked_fill(labels == -100, 0)
    return ((ce + 0.031 * z).sum(-1) / counts.clamp_min(1)).sum() / labels.shape[0]


@pytest.mark.parametrize("kind", ["ce", "chunked", "mtp"])
@pytest.mark.parametrize("training", [False, True])
def test_plain_targets_metadata_matches_legacy_and_independent_loss_gradients(
    kind, training
):
    inputs, labels = _collate()
    _, targets, _, kwargs = _prepare(inputs, labels, training=training)
    metadata = kwargs["batch_metadata"]
    heads = 3 if kind == "mtp" and training else 1
    generator = torch.Generator().manual_seed(481)
    initial = torch.randn((heads, 3, 8, 4), generator=generator)
    weight = torch.randn((11, 4), generator=generator)
    results = []
    for legacy in [False, True]:
        hidden = initial.clone().requires_grad_()
        head = torch.nn.Linear(4, 11, bias=False)
        with torch.no_grad():
            head.weight.copy_(weight)
        config = {
            "ce": CrossEntropyLoss.Config(z_loss_eps=0.031),
            "chunked": ChunkedCELoss.Config(num_chunks=3, z_loss_eps=0.031),
            "mtp": MTPLoss.Config(
                num_chunks=3, z_loss_eps=0.031, loss_weights=[0.2, 0.7]
            ),
        }[kind]
        loss = config.build()
        if kind != "ce":
            loss.set_lm_head(head)
        pred = hidden if heads > 1 else hidden[0]
        if kind == "ce":
            pred = head(pred)
        selected = (
            loss.pack_targets(
                targets,
                metadata.positions,
                pre_shift_target_counts=metadata.pre_shift_target_counts,
            )
            if legacy
            else targets
        )
        value = loss(
            pred,
            selected,
            batch_metadata=metadata if kind == "mtp" or not legacy else None,
            **({"document_aware_loss": True} if kind == "mtp" else {}),
        )
        value.backward()
        results.append((value.detach(), hidden.grad, head.weight.grad))
    # Identical arithmetic and order must retain every bit through this refactor.
    for actual, legacy in zip(results[0], results[1], strict=True):
        torch.testing.assert_close(actual, legacy, rtol=0, atol=0)
    ref_hidden = initial.clone().requires_grad_()
    ref_weight = weight.clone().requires_grad_()
    expected = _row_loss(
        F.linear(ref_hidden[0], ref_weight), targets, metadata.pre_shift_target_counts
    )
    for head, coefficient in enumerate([0.2, 0.7][: heads - 1], 1):
        shifted = _targets(_samples(), head, targets.shape)
        expected = expected + coefficient * _row_loss(
            F.linear(ref_hidden[head], ref_weight), shifted, (shifted != -100).sum(-1)
        )
    expected.backward()
    for actual, oracle in zip(
        results[0], (expected, ref_hidden.grad, ref_weight.grad), strict=True
    ):
        torch.testing.assert_close(actual, oracle, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("training", [False, True])
def test_callback_truncation_finalizes_new_counts_and_mtp_targets(training):
    samples = _samples()
    inputs, labels = _collate(samples)
    warmup = SeqLengthWarmup(SeqLengthWarmup.Config(min_seq_len=4))
    truncated, labels = warmup.truncate(4, inputs, labels)
    _, targets, _, kwargs = _prepare(truncated, labels, training=training)
    metadata = kwargs["batch_metadata"]
    shortened = [
        {name: value[:4] for name, value in sample.items()} for sample in samples
    ]
    assert metadata.pre_shift_target_counts.tolist() == [3, 1, 3]
    torch.testing.assert_close(
        targets, _targets(shortened, 0, labels.shape), rtol=0, atol=0
    )
    for child in metadata.mtp_heads:
        assert child.pre_shift_target_counts is metadata.pre_shift_target_counts


def test_raw_rows_split_before_metadata_and_nondivisible_split_fails():
    inputs, labels = _collate(_samples()[:2])
    pieces = split_pipeline_batch(inputs, labels, batch_size=2, num_microbatches=2)
    contexts = []
    for index, (data, target) in enumerate(pieces):
        _, prepared, _, kwargs = _prepare(data, target)
        context = kwargs["batch_metadata"]
        contexts.append(context)
        assert context.token_mask.shape == (1, 8)
        assert context.token_mask is data["token_mask"]
        assert context.token_labels_mask is data["token_labels_mask"]
        assert context.pre_shift_target_counts.tolist() == [[5], [1]][index]
        torch.testing.assert_close(
            prepared, _targets(_samples()[:2], 0, labels.shape)[index : index + 1]
        )
    assert contexts[0] is not contexts[1]
    with pytest.raises(ValueError, match="divisible"):
        split_pipeline_batch(inputs, labels, batch_size=2, num_microbatches=3)


def test_pretrain_labels_positions_and_full_row_counts_are_preserved():
    inputs, labels = TextPretrainCollator(seq_len=8, eos_token_id=2)(
        [
            {"tokens": torch.tensor([1, 4, 2, 1, 8, 7, 6, 5])},
            {"tokens": torch.tensor([1, 9, 8, 7, 6, 5, 4, 3])},
        ]
    )
    _, targets, _, kwargs = prepare_decoder_batch(
        inputs,
        labels,
        [_model(packed=False, heads=0)],
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=ParallelismConfig(),
        device=torch.device("cpu"),
        sft_mode=False,
    )
    metadata = kwargs["batch_metadata"]
    assert metadata.token_mask is inputs.get("token_mask")
    assert metadata.token_labels_mask is inputs.get("token_mask")
    torch.testing.assert_close(targets, labels, rtol=0, atol=0)
    assert inputs["pre_shift_target_counts"].tolist() == [8, 8]
    torch.testing.assert_close(
        metadata.positions, torch.arange(8, dtype=torch.int32).repeat(2, 1)
    )


def test_packed_pretrain_mtp_keeps_legacy_loss_and_elementwise_gradients():
    inputs, labels = TextPretrainCollator(seq_len=8, eos_token_id=2)(
        [{"tokens": torch.tensor([1, 4, 2, 1, 5, 6, 2, 1])}]
    )
    _, targets, _, kwargs = prepare_decoder_batch(
        inputs,
        labels,
        [_model(packed=True, heads=2)],
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=ParallelismConfig(),
        device=torch.device("cpu"),
        sft_mode=False,
    )
    context = kwargs["batch_metadata"]
    torch.testing.assert_close(context.positions, inputs["positions"], rtol=0, atol=0)
    torch.manual_seed(77)
    values = torch.randn(3, 1, 8, 4)
    weight = torch.randn(11, 4)
    outputs = []
    for explicit in [False, True]:
        hidden = values.clone().requires_grad_()
        head = torch.nn.Linear(4, 11, bias=False)
        with torch.no_grad():
            head.weight.copy_(weight)
        loss = MTPLoss.Config(num_chunks=2, loss_weights=[0.2, 0.7]).build()
        loss.set_lm_head(head)
        selected = (
            targets
            if explicit
            else loss.pack_targets(
                targets, pre_shift_target_counts=inputs["pre_shift_target_counts"]
            )
        )
        value = loss(
            hidden,
            selected,
            batch_metadata=context,
        )
        value.backward()
        outputs.append((value.detach(), hidden.grad, head.weight.grad))
    for actual, legacy in zip(outputs[1], outputs[0], strict=True):
        torch.testing.assert_close(actual, legacy, rtol=0, atol=0)


def _assert_built_decoder_metadata(training, checkpointed, *, compiled=False):
    from copy import deepcopy

    from tests.unit_tests.sft_config_helpers import _load_experiment
    from torchtitan.models.common.final_hidden_z_loss import attach_final_hidden_z_loss

    config = _load_experiment(
        "llama3_debug",
        [
            ("model.config.dim", "16"),
            ("model.config.vocab_size", "32"),
            ("model.config.rope.dim", "8"),
            ("model.config.rope.max_seq_len", "8"),
            ("model.config.layers", "[{block: dense, repeat: 1}]"),
            ("model.config.blocks.dense.attention.n_heads", "2"),
            ("model.config.blocks.dense.attention.inner_attention.type", "sdpa"),
            ("model.config.blocks.dense.feed_forward.multiple_of", "8"),
            ("model.config.mtp.layers", "[{block: dense, repeat: 2}]"),
            ("model.config.hidden_z_loss_eps", "0.027"),
            ("loss.type", "mtp"),
            ("loss.loss_weights", "[0.2, 0.7]"),
        ],
    )
    torch.manual_seed(328)
    model = config.model_spec.model.build()
    model.init_states(buffer_device=torch.device("cpu"))
    model._skip_lm_head = True
    model.train(training)
    reference = deepcopy(model)
    observed = []
    if checkpointed:
        from torchtitan.config import ActivationCheckpointConfig
        from torchtitan.distributed.activation_checkpoint import apply_ac

        if not compiled:
            model.layers["0"].register_forward_pre_hook(
                lambda _, args, kwargs: observed.append(kwargs["batch_metadata"]),
                with_kwargs=True,
            )
        apply_ac(model, ActivationCheckpointConfig(mode="full"))
    if compiled:
        model.compile(backend="aot_eager", fullgraph=True)
    # Recreate the inherited norm-pre-hook route as an exact compatibility
    # reference. The candidate must use context even if a stale attr exists.
    attach_final_hidden_z_loss(reference.norm, coef=0.027)
    inputs, labels = _collate()
    tokens, targets, _, kwargs = prepare_decoder_batch(
        inputs,
        labels,
        [model],
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=ParallelismConfig(),
        device=torch.device("cpu"),
        sft_mode=True,
    )
    context = kwargs["batch_metadata"]
    model.norm.pre_shift_target_counts = torch.full((3,), 91, dtype=torch.int64)
    reference.norm.pre_shift_target_counts = context.pre_shift_target_counts
    from torchtitan.config import CompileConfig

    candidate_loss = MTPLoss.Config(num_chunks=3, loss_weights=[0.2, 0.7]).build(
        compile_config=CompileConfig(
            enable=True, components=["loss"], backend="aot_eager"
        )
        if compiled
        else None
    )
    candidate_loss.set_lm_head(model.lm_head)
    candidate_loss.bind_final_hidden_z_loss(
        lambda: model.norm.final_hidden_z_loss_value / 3
    )
    reference_loss = MTPLoss.Config(num_chunks=3, loss_weights=[0.2, 0.7]).build()
    reference_loss.set_lm_head(reference.lm_head)
    reference_loss.bind_final_hidden_z_loss(
        lambda: reference.norm.final_hidden_z_loss_value / 3
    )
    actual_hidden = model(tokens, **kwargs)
    expected_hidden = reference(tokens, **kwargs)
    torch.testing.assert_close(actual_hidden, expected_hidden, rtol=0, atol=0)
    actual = candidate_loss(
        actual_hidden,
        targets,
        batch_metadata=context,
        document_aware_loss=True,
    )
    expected = reference_loss(
        expected_hidden,
        reference_loss.pack_targets(
            targets,
            context.positions,
            pre_shift_target_counts=context.pre_shift_target_counts,
        ),
        batch_metadata=make_loss_metadata(
            reference_loss.pack_targets(
                targets,
                context.positions,
                pre_shift_target_counts=context.pre_shift_target_counts,
            )
        ),
        document_aware_loss=True,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.backward()
    expected.backward()
    for (name, parameter), (other_name, other) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name.replace("_checkpoint_wrapped_module.", "") == other_name
        if parameter.grad is None or other.grad is None:
            assert parameter.grad is other.grad is None
        else:
            torch.testing.assert_close(parameter.grad, other.grad, rtol=0, atol=0)
    assert model.norm.pre_shift_target_counts.tolist() == [91, 91, 91]
    if checkpointed and not compiled:
        assert len(observed) >= (2 if training else 1)
        assert all(item is context for item in observed)


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_built_decoder_mtp_and_final_hidden_penalty_use_explicit_context(
    training, checkpointed
):
    _assert_built_decoder_metadata(training, checkpointed)


def test_compiled_decoder_mtp_and_checkpointed_loss_metadata_parity():
    """One bounded graph-capture case; use a runtime with native Triton imports."""
    _assert_built_decoder_metadata(training=True, checkpointed=True, compiled=True)


@pytest.mark.parametrize("prefix", [False, True])
def test_sft_moe_explicit_reference_population_matches_direct_call(prefix):
    from copy import deepcopy

    from tests.unit_tests.test_sft_auxiliary_objective import _moe, _DIMS
    from torchtitan.components.aux_loss import AuxLossTracker
    from torchtitan.models.common.moe.const import ScoreFunc

    inputs, labels = _collate()
    context = _prepare(inputs, labels)[3]["batch_metadata"]
    model = _moe(ScoreFunc.SIGMOID)
    model.router_balance_without_prefix = prefix
    if not prefix:
        context = context._replace(token_labels_mask=None)
    reference = deepcopy(model)
    reference.router_balance_without_prefix = prefix
    expected_mask = context.token_mask.clone()
    if prefix:
        expected_mask = expected_mask & context.token_labels_mask
    reference.router_z_loss_mask = expected_mask
    model.router_z_loss_mask = ~expected_mask
    trackers = [
        AuxLossTracker([module], parallel_dims=_DIMS, device=torch.device("cpu"))
        for module in (model, reference)
    ]
    generator = torch.Generator().manual_seed(723)
    hidden = torch.randn(3, 8, 4, generator=generator).requires_grad_()
    expected_hidden = hidden.detach().clone().requires_grad_()
    for tracker in trackers:
        tracker.set_execution_scale(1.0)
    actual = model(hidden, batch_metadata=context)
    # SFT aux, router-z and bias counts share the physical/prefix population.
    # Keep physical dispatch unchanged and spell out the statistical population.
    expected = reference(
        expected_hidden,
        batch_metadata=context._replace(
            token_labels_mask=expected_mask, input_horizon_mask=None
        ),
    )
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(hidden.grad, expected_hidden.grad, rtol=0, atol=0)
    torch.testing.assert_close(
        model.router.gate.weight.grad, reference.router.gate.weight.grad, rtol=0, atol=0
    )
    torch.testing.assert_close(
        trackers[0]._states[0].totals, trackers[1]._states[0].totals, rtol=0, atol=0
    )
    torch.testing.assert_close(model.router_z_loss_mask, ~expected_mask, rtol=0, atol=0)
