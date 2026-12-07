"""SFT router losses and counters share the physical-token population."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.models.common.moe.const import ScoreFunc
from torchtitan.models.common.moe.load_balance import register_moe_load_balancing_hook
from torchtitan.protocols.batch import BatchMetadata
from tests.unit_tests.test_sft_auxiliary_objective import (
    _COEF,
    _DIMS,
    _IdentityExperts,
    _moe,
)


def _masks():
    # ID 2 is both EOS and router padding. ID 0 also appears as a valid token
    # and in physical padding. Validity follows positions, not token identity.
    input_tokens = torch.tensor([[0, 4, 2, 0, 2], [9, 2, 0, 2, 0], [2, 2, 2, 2, 2]])
    token_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, True, False, False],
            [False, False, False, False, False],
        ],
    )
    prefix_mask = torch.tensor(
        [
            [True, False, True, True, False],
            [False, True, True, False, True],
            [True, True, True, True, True],
        ],
    )
    return input_tokens, token_mask, prefix_mask & token_mask


def _context(input_tokens, token_mask, prefix_mask):
    return BatchMetadata(
        token_mask=token_mask,
        token_labels_mask=prefix_mask,
    )


def _reference_aux(scores, mask, *, coef, top_k, score_func):
    scores = scores.float()
    if score_func == ScoreFunc.SIGMOID:
        probabilities = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
    else:
        probabilities = scores

    num_experts = scores.shape[-1]
    per_row = []
    for row in range(scores.shape[0]):
        selected = mask[row].nonzero().flatten()
        if selected.numel() == 0:
            per_row.append(scores.new_zeros(()))
            continue
        indices = scores[row, selected].topk(top_k, dim=-1).indices
        counts = torch.bincount(indices.flatten(), minlength=num_experts).float()
        frequency = counts * num_experts / (selected.numel() * top_k)
        mean_probability = probabilities[row, selected].mean(dim=0)
        per_row.append(coef * (frequency * mean_probability).sum())
    return torch.stack(per_row).mean()


def _reference_router_z(logits, mask, *, coef):
    per_token = coef * torch.logsumexp(logits.float(), dim=-1).square()
    row_means = []
    for row in range(logits.shape[0]):
        selected = mask[row].to(per_token.dtype)
        row_means.append(
            (per_token[row] * selected).sum() / selected.sum().clamp_min(1)
        )
    return torch.stack(row_means).mean()


def _assignment_counts(ids, mask, *, num_experts):
    return torch.bincount(ids[mask].flatten(), minlength=num_experts).float()


def _assert_forward_matches_reference(
    model,
    *,
    token_mask,
    metadata,
    reference_aux_mask,
    reference_z_mask,
    activation,
    update_centered_bias=False,
):
    model.train()
    if activation == "counter_only":
        model.router_aux_loss_coef = 0.0
        model.router_z_loss_coef = 0.0
    elif activation == "aux_only":
        model.router_aux_loss_coef = _COEF
        model.router_z_loss_coef = 0.0
    else:
        model.router_aux_loss_coef = _COEF
        model.router_z_loss_coef = 0.019

    # The explicit metadata is batch-local and must not replace the legacy
    # direct-call fallback stored on the module.
    saved_mask = torch.ones_like(token_mask)
    model.router_z_loss_mask = saved_mask
    reference = deepcopy(model)
    reference.router_aux_loss_coef = 0.0
    reference.router_z_loss_coef = 0.0
    reference.router_balance_without_prefix = False

    generator = torch.Generator().manual_seed(811)
    initial = torch.randn(
        (*token_mask.shape, model.router.gate.weight.shape[1]), generator=generator
    )
    hidden = initial.clone().requires_grad_()
    reference_hidden = initial.clone().requires_grad_()

    tracker = AuxLossTracker([model], parallel_dims=_DIMS, device=torch.device("cpu"))
    tracker.set_execution_scale(1.0)

    actual_records = []
    expected_records = []
    actual_hook = model.router.register_forward_hook(
        lambda _, __, output: actual_records.append(output)
    )
    expected_hook = reference.router.register_forward_hook(
        lambda _, __, output: expected_records.append(output)
    )
    try:
        actual = model(hidden, batch_metadata=metadata)
        expected_output = reference(
            reference_hidden, batch_metadata=BatchMetadata(token_mask=token_mask)
        )
    finally:
        actual_hook.remove()
        expected_hook.remove()

    (_, actual_ids, _, _) = actual_records[0]
    (_, expected_ids, expected_scores, expected_logits) = expected_records[0]
    torch.testing.assert_close(actual, expected_output, rtol=0, atol=0)

    expected_aux = _reference_aux(
        expected_scores,
        reference_aux_mask,
        coef=_COEF,
        top_k=model.router.top_k,
        score_func=model.router.score_func,
    )
    expected_z = _reference_router_z(expected_logits, reference_z_mask, coef=0.019)
    objective = expected_output.sum()
    if activation in ("both", "aux_only"):
        objective = objective + expected_aux
    if activation == "both":
        objective = objective + expected_z
    actual.sum().backward()
    objective.backward()

    totals = dict(zip(tracker._states[0].names, tracker._states[0].totals, strict=True))
    expected_totals = {
        "router_aux_loss/<root>": (
            expected_aux.detach() if activation in ("both", "aux_only") else 0.0
        ),
        "router_z_loss/<root>": expected_z.detach() if activation == "both" else 0.0,
    }
    for name, expected_value in expected_totals.items():
        torch.testing.assert_close(
            totals[name], torch.as_tensor(expected_value), rtol=3e-5, atol=2e-7
        )

    expected_counts = _assignment_counts(
        expected_ids, reference_aux_mask, num_experts=model.router.num_experts
    )
    torch.testing.assert_close(model.tokens_per_expert_E, expected_counts)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=3e-5, atol=2e-7)
    torch.testing.assert_close(
        model.router.gate.weight.grad,
        reference.router.gate.weight.grad,
        rtol=3e-5,
        atol=2e-7,
    )
    torch.testing.assert_close(actual_ids, expected_ids, rtol=0, atol=0)
    assert model.router_z_loss_mask is saved_mask

    if update_centered_bias:
        before = model.expert_bias_E.clone()
        coefficient = model.load_balance_coeff
        delta = coefficient * torch.sign(
            model.tokens_per_expert_E.mean() - model.tokens_per_expert_E
        )
        delta -= delta.mean()
        assert delta.abs().sum() > 0
        optimizer = Mock()
        parallel_dims = SimpleNamespace(
            full_dtensor=False, get_optional_mesh=lambda _: None
        )
        register_moe_load_balancing_hook(optimizer, [model], parallel_dims)
        optimizer.register_step_pre_hook.call_args.args[0]()
        torch.testing.assert_close(model.expert_bias_E, before + delta)
        torch.testing.assert_close(delta.sum(), torch.zeros(()), rtol=0, atol=1e-8)
        assert model.tokens_per_expert_E.count_nonzero() == 0


@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("activation", ["both", "aux_only", "counter_only"])
def test_sft_moe_uses_one_reference_mask_for_losses_and_counters(prefix, activation):
    input_tokens, token_mask, prefix_mask = _masks()
    metadata = _context(input_tokens, token_mask, prefix_mask if prefix else None)
    reference_mask = token_mask.clone()
    if prefix:
        reference_mask = reference_mask & prefix_mask
    assert not torch.equal(reference_mask, input_tokens != 2)
    assert reference_mask[0, 0]  # A real ID-zero token remains selected.
    assert reference_mask[0, 2]  # Real EOS remains valid even when EOS aliases PAD.
    assert not reference_mask[0, 3]  # Physical padding never contributes.
    assert not reference_mask[2].any()  # An empty physical row contributes zero.

    model = _moe(ScoreFunc.SIGMOID)
    model.router_balance_without_prefix = prefix
    _assert_forward_matches_reference(
        model,
        token_mask=token_mask,
        metadata=metadata,
        reference_aux_mask=reference_mask,
        reference_z_mask=reference_mask,
        activation=activation,
        update_centered_bias=activation == "counter_only" and not prefix,
    )


@pytest.mark.parametrize("prefix", [False, True])
def test_pretraining_metadata_shares_physical_prefix_population_for_all_consumers(
    prefix,
):
    input_tokens, token_mask, prefix_mask = _masks()
    metadata = _context(input_tokens, token_mask, prefix_mask if prefix else None)
    router_mask = token_mask.clone()
    if prefix:
        router_mask = router_mask & prefix_mask

    model = _moe(ScoreFunc.SIGMOID)
    model.router_balance_without_prefix = prefix
    _assert_forward_matches_reference(
        model,
        token_mask=token_mask,
        metadata=metadata,
        reference_aux_mask=router_mask,
        reference_z_mask=router_mask,
        activation="both",
    )


def test_moe_requires_requested_prefix_metadata():
    _, token_mask, _ = _masks()
    model = _moe(ScoreFunc.SIGMOID)
    model.router_aux_loss_coef = 0.0
    model.router_z_loss_coef = 0.0
    model.router_balance_without_prefix = False
    model.train()
    hidden = torch.zeros((*token_mask.shape, 4))
    model.router_balance_without_prefix = True
    with pytest.raises(
        ValueError,
        match="Router prefix masking requires BatchMetadata.token_labels_mask",
    ):
        model(
            hidden,
            batch_metadata=BatchMetadata(token_mask=token_mask),
        )


def test_decoder_prepares_prefix_and_runs_aux_only_moe_with_router_z_disabled():
    with torch.random.fork_rng(devices=[]):
        _exercise_decoder_aux_only_moe()


def _exercise_decoder_aux_only_moe():
    from tests.unit_tests.sft_config_helpers import _load_experiment
    from torchtitan.components.batch import prepare_decoder_batch

    config = _load_experiment(
        "qwen3_moe_debug",
        [
            ("model.config.dim", "8"),
            ("model.config.vocab_size", "32"),
            ("model.config.rope.dim", "4"),
            ("model.config.rope.max_seq_len", "8"),
            ("model.config.blocks.moe.attention.n_heads", "2"),
            ("model.config.blocks.moe.attention.n_kv_heads", "2"),
            ("model.config.blocks.moe.attention.head_dim", "4"),
            ("model.config.blocks.moe.moe.experts.hidden_dim", "16"),
            ("model.config.blocks.moe.moe.experts.num_experts", "4"),
            ("model.config.blocks.moe.moe.router.top_k", "2"),
            ("model.config.blocks.moe.moe.router_aux_loss_coef", str(_COEF)),
            ("model.config.blocks.moe.moe.router_z_loss_coef", "0"),
            ("model.config.blocks.moe.moe.router_balance_without_prefix", "true"),
            ("model.config.layers", "[{block: moe, repeat: 1}]"),
            ("training.local_batch_size", "3"),
            ("training.seq_len", "8"),
        ],
    )
    model = config.model_spec.model.build()
    model.init_states(buffer_device=torch.device("cpu"))
    model.train()
    assert model._needs_token_labels_mask
    moe = model.layers["0"].moe
    assert moe.router_aux_loss_coef > 0.0
    assert moe.router_z_loss_coef == 0.0
    # Identity experts keep this test on the actual MoE forward without
    # invoking a grouped-GEMM kernel.
    moe.experts = _IdentityExperts()

    from torchtitan.config import ParallelismConfig
    from torchtitan.datasets.streaming.text.collators import TextSFTCollator

    inputs, labels = TextSFTCollator(
        seq_len=8,
        padding_multiple=8,
        packed_sft=True,
        eos_token_id=2,
        bos_token_id=1,
    )(
        [
            {
                "tokens": torch.tensor([1, 4, 2, 1, 5]),
                "labels": torch.tensor([1, -100, 2, 1, 5]),
            },
            {"tokens": torch.tensor([1, 8, 2]), "labels": torch.tensor([1, 8, 2])},
            {
                "tokens": torch.tensor([1, 9, 2, 1]),
                "labels": torch.tensor([1, -100, 2, 1]),
            },
        ]
    )
    _, _, _, kwargs = prepare_decoder_batch(
        inputs,
        labels,
        [model],
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=ParallelismConfig(),
        needs_hidden_z_weights=False,
        needs_final_hidden_z_weights=False,
        sft_mode=True,
    )
    metadata = kwargs["batch_metadata"]
    assert metadata.token_labels_mask is not None

    # Run the actual MoE consumer using the generated decoder metadata.
    reference_mask = metadata.token_mask.clone()
    reference_mask = reference_mask & metadata.token_labels_mask
    moe.router_balance_without_prefix = True
    _assert_forward_matches_reference(
        moe,
        token_mask=metadata.token_mask,
        metadata=metadata,
        reference_aux_mask=reference_mask,
        reference_z_mask=reference_mask,
        activation="aux_only",
    )
