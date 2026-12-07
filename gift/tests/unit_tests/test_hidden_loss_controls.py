"""Microbatch-normalized hidden objectives and independent padding controls (CPU)."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from tests.utils import make_hidden_z_metadata, make_loss_metadata
from torchtitan.config.schema.models.common.regularization import HiddenZLoss
from torchtitan.distributed import aux_loss as distributed_aux_loss
from torchtitan.models.common.aux_loss_math import final_hidden_z_loss
from torchtitan.models.common.regularization import (
    attach_hidden_z_loss,
    hidden_loss_chunk,
    hidden_z_loss,
    wire_aux_loss,
)
from torchtitan.protocols.batch import batch_metadata_scope, current_batch_metadata


def _population():
    values = torch.arange(4 * 5 * 3).reshape(4, 5, 3).float() / 13 - 1
    mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, False, False, False, False],
            [False, False, False, False, False],
            [True, True, False, False, False],
        ]
    )
    return values, mask


def _oracle(
    hidden, mask, reduction, global_rows, global_tokens, coef=0.03, abs_zero_grad=0
):
    clean = torch.where(mask.unsqueeze(-1), hidden, 0)
    clean = clean.float()
    magnitude = torch.where(clean < 0, -clean, clean) if abs_zero_grad else clean.abs()
    penalty = coef * magnitude.logsumexp(-1).square()
    selected = torch.where(mask, penalty, 0)
    if reduction == "physical_tokens":
        return selected.sum() / global_tokens.clamp_min(1)
    return (selected.sum(-1) / mask.sum(-1).clamp_min(1)).sum() / global_rows


@pytest.mark.parametrize("reduction", ["physical_rows"])
@pytest.mark.parametrize("splits", [(4,), (1, 3), (2, 1, 1)])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("abs_zero_grad", [0, 1])
def test_window_objectives_preserve_scalars_and_every_gradient_under_regrouping(
    reduction, splits, empty, abs_zero_grad
):
    values, mask = _population()
    values[0, 0, 0] = 0
    if empty:
        mask.zero_()
    # Invalid lanes may contain uninitialized nonfinite values.
    values[~mask] = float("nan")
    actual_input = values.clone().requires_grad_()
    expected_input = values.clone().requires_grad_()
    rows, tokens = torch.tensor(4), mask.sum(dtype=torch.int64)
    actual = sum(
        (
            hidden_z_loss(
                part,
                coef=0.03,
                abs_zero_grad=abs_zero_grad,
                token_mask=selected,
            )
            * (part.shape[0] / rows)
        )
        for part, selected in zip(actual_input.split(splits), mask.split(splits))
    )
    expected = _oracle(
        expected_input, mask, reduction, rows, tokens, abs_zero_grad=abs_zero_grad
    )
    actual.backward()
    expected.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    assert actual_input.grad[~mask].count_nonzero() == 0


@pytest.mark.parametrize("reduction", ["legacy"])
def test_final_hidden_modes_keep_raw_count_correction_separate(reduction):
    values, mask = _population()
    actual_input = values.clone().requires_grad_()
    expected_input = values.clone().requires_grad_()
    counts = torch.tensor([1, 3, 0, 4])
    actual = final_hidden_z_loss(
        actual_input,
        counts,
        coef=0.03,
        token_mask=mask,
    )
    if reduction == "legacy":
        penalty = 0.03 * expected_input.abs().logsumexp(-1).square()
        expected = ((penalty * mask).sum(-1) / counts.clamp_min(1)).sum() / 4
    else:
        expected = _oracle(expected_input, mask, reduction, torch.tensor(4), mask.sum())
    actual.backward()
    expected.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_input.grad, expected_input.grad)


@pytest.mark.parametrize("on", ["input", "output"])
@pytest.mark.parametrize("abs_zero_grad", [0, 1])
def test_canonical_padding_hook_uses_rows_once_with_checkpoint_and_restores_context(
    on, abs_zero_grad
):
    class Owner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 3, bias=False)
            with torch.no_grad():
                self.linear.weight.copy_(torch.eye(3))
            attach_hidden_z_loss(
                HiddenZLoss(coef=0.03, on=on, abs_zero_grad=abs_zero_grad),
                self.linear,
            )

        def forward(self, value, *, batch_metadata):
            with batch_metadata_scope(batch_metadata):
                return self.linear(value)

    model = Owner()
    tracker = wire_aux_loss(model, device=torch.device("cpu"))

    values, mask = _population()
    values[0, 0, 0] = 0
    actual = values.clone().requires_grad_()
    for part, selection in zip(actual.split((1, 3)), mask.split((1, 3))):
        tracker.execution_scale.fill_(part.shape[0] / values.shape[0])
        metadata = make_hidden_z_metadata(selection)
        checkpoint(
            model, part, batch_metadata=metadata, use_reentrant=False
        ).sum().backward()
    expected = values.clone().requires_grad_()
    (
        expected.sum()
        + _oracle(
            expected,
            mask,
            "physical_rows",
            torch.tensor(4),
            mask.sum(),
            abs_zero_grad=abs_zero_grad,
        )
    ).backward()
    torch.testing.assert_close(actual.grad, expected.grad)
    assert current_batch_metadata() is None
    torch.testing.assert_close(
        tracker.totals.sum(),
        _oracle(
            values,
            mask,
            "physical_rows",
            torch.tensor(4),
            mask.sum(),
            abs_zero_grad=abs_zero_grad,
        ),
    )


@pytest.mark.parametrize("masked,chunk_fix", [(True, True)])
@pytest.mark.parametrize("on", ["input", "output"])
@pytest.mark.parametrize("chunks", [1, 2, 3])
@pytest.mark.parametrize("abs_zero_grad", [0, 1])
def test_actual_head_hook_chunk_context_matches_full_invocation(
    masked, on, chunks, chunk_fix, abs_zero_grad
):
    torch.manual_seed(819)
    model = torch.nn.Linear(3, 7, bias=False)
    with torch.no_grad():
        model.weight[0].zero_()
    reference = copy.deepcopy(model)
    attach_hidden_z_loss(
        HiddenZLoss(coef=0.03, on=on, abs_zero_grad=abs_zero_grad),
        model,
    )
    values, mask = _population()
    values[0, 0, 0] = 0
    metadata = make_hidden_z_metadata(mask)
    actual_input = values.clone().requires_grad_()
    outputs = []
    start = 0
    for part in torch.chunk(actual_input, chunks, dim=1):
        end = start + part.shape[1]
        with hidden_loss_chunk(
            token_start=start,
            token_end=end,
            weights=metadata.hidden_z_weights.intermediate,
            token_mask=metadata.token_mask,
        ):
            output = model(part)
            output.sum().backward()
            outputs.append(output.detach())
        start = end
    expected_input = values.clone().requires_grad_()
    expected_output = reference(expected_input)
    source = expected_input if on == "input" else expected_output
    source = source.float()
    magnitude = (
        torch.where(source < 0, -source, source) if abs_zero_grad else source.abs()
    )
    expected_penalty = (
        _oracle(
            source,
            mask,
            "physical_rows",
            torch.tensor(4),
            mask.sum(),
            abs_zero_grad=abs_zero_grad,
        )
        if masked
        else 0.03 * magnitude.logsumexp(-1).square().mean()
    )
    (expected_output.sum() + expected_penalty).backward()
    torch.testing.assert_close(torch.cat(outputs, dim=1), expected_output.detach())
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    torch.testing.assert_close(model.weight.grad, reference.weight.grad)


def test_chunk_context_restores_exact_state_on_exception():
    mask = torch.tensor([[True, True, False]])
    metadata = make_hidden_z_metadata(mask)
    weights = metadata.hidden_z_weights.intermediate
    with batch_metadata_scope(metadata):
        with pytest.raises(RuntimeError, match="consumer failed"):
            with hidden_loss_chunk(
                token_start=1, token_end=3, weights=weights, token_mask=mask
            ):
                chunk = current_batch_metadata()
                torch.testing.assert_close(chunk.token_mask, mask[:, 1:])
                torch.testing.assert_close(
                    chunk.hidden_z_weights.intermediate, weights[:, 1:]
                )
                raise RuntimeError("consumer failed")
        assert current_batch_metadata() is metadata
    assert current_batch_metadata() is None


def test_expert_halves_use_group_prefixes_and_microbatch_sample_weight():
    from torchtitan.models.common.moe.experts.gmm import GroupedExperts

    experts = GroupedExperts.Config(
        dim=3,
        hidden_dim=4,
        num_experts=3,
        w1_hidden_z_loss_coef=0.02,
        w3_hidden_z_loss_coef=0.03,
    ).build()
    state = wire_aux_loss(experts, device=torch.device("cpu"))
    state.execution_scale.fill_(0.25)
    values = torch.arange(5 * 8).reshape(5, 8).float() / 17
    mask = torch.tensor([True, False, True, False, True])
    actual = values.clone().requires_grad_()
    expected = values.clone().requires_grad_()
    result = experts._apply_hidden_z_loss(
        actual,
        num_tokens_per_expert=torch.tensor([1, 1, 1]),
        num_tokens_per_expert_padded=torch.tensor([2, 2, 1]),
    )
    result.sum().backward()
    losses = []
    for half, coef in zip(expected.chunk(2, -1), (0.02, 0.03)):
        penalty = coef * half.float().abs().logsumexp(-1).square()
        losses.append(penalty[mask].sum() / mask.sum() * 0.25)
    (expected.sum() + sum(losses)).backward()
    torch.testing.assert_close(result, values)
    torch.testing.assert_close(actual.grad, expected.grad)
    torch.testing.assert_close(state.totals.sum(), sum(losses).detach())


def test_expert_microbatch_count_uses_real_routes_once_for_both_halves(monkeypatch):
    from torchtitan.models.common.moe.experts.gmm import GroupedExperts

    experts = GroupedExperts.Config(
        dim=3,
        hidden_dim=4,
        num_experts=2,
        w1_hidden_z_loss_coef=0.02,
        w3_hidden_z_loss_coef=0.03,
    ).build()
    state = wire_aux_loss(experts, device=torch.device("cpu"))
    state.execution_scale.fill_(0.25)
    calls = []

    process_group = object()
    mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: process_group)
    dims = SimpleNamespace(cp_enabled=False, tp=2, get_optional_mesh=lambda _: mesh)

    def all_reduce(value, op, group):
        calls.append((value.clone(), op, group))
        return value * 2

    monkeypatch.setattr(distributed_aux_loss.funcol, "all_reduce", all_reduce)
    distributed_aux_loss.apply_expert_hidden_z_parallelism(experts, parallel_dims=dims)
    projected = None
    routed_counts = []

    def experts_forward(value, num_tokens_per_expert_E):
        nonlocal projected
        routed_counts.append(num_tokens_per_expert_E.clone())
        projected = (
            torch.arange(value.shape[0] * 8, dtype=torch.float32)
            .view(value.shape[0], 8)
            .div(17)
            .requires_grad_()
        )
        spliced = experts._apply_hidden_z_loss(
            projected,
            num_tokens_per_expert=num_tokens_per_expert_E,
        )
        return value + spliced.sum() * 0

    monkeypatch.setattr(experts, "_experts_forward", experts_forward)
    values = torch.randn(1, 3, 3)
    ids = torch.tensor([[[0, 1], [1, 0], [0, 1]]])
    scores = torch.ones(1, 3, 2)
    physical = torch.tensor([[True, False, True]])
    ids = ids.masked_fill(~physical[..., None], -1)
    scores = scores.masked_fill(~physical[..., None], 0)
    experts(
        values, scores, ids, torch.tensor([2, 2]), token_mask=physical
    ).sum().backward()
    assert len(calls) == 1
    count, op, group = calls[0]
    assert count.dtype == torch.int64 and count.item() == 4
    assert op == "sum"
    assert group is process_group
    assert routed_counts[0].dtype == torch.int64
    assert routed_counts[0].sum().item() == 4
    assert projected is not None
    expected = []
    for half, coef in zip(projected.chunk(2, -1), (0.02, 0.03)):
        per_row = coef * half.float().abs().logsumexp(-1).square()
        expected.append(per_row.sum() / 8 * 0.25)
    torch.testing.assert_close(state.totals.sum(), sum(expected))


def test_expert_microbatch_objective_uses_each_current_assignment_count_and_gradient():
    from torchtitan.models.common.moe.experts.gmm import GroupedExperts

    experts = GroupedExperts.Config(
        dim=1,
        hidden_dim=1,
        num_experts=1,
        w1_hidden_z_loss_coef=1.0,
    ).build()
    state = wire_aux_loss(experts, device=torch.device("cpu"))
    state.execution_scale.fill_(0.5)
    microbatches = [
        (torch.tensor([[2.0**0.5, 0.0]], requires_grad=True), torch.tensor([True])),
        (
            torch.tensor([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0]], requires_grad=True),
            torch.tensor([True, True, True]),
        ),
    ]
    actual = []
    for values, mask in microbatches:
        actual.append(
            experts._apply_hidden_z_loss(
                values,
                num_tokens_per_expert=mask.sum().reshape(1),
                num_tokens_per_expert_padded=torch.tensor([values.shape[0]]),
            )
        )
    sum(value.sum() for value in actual).backward()

    expected_values = [
        values.detach().clone().requires_grad_() for values, _ in microbatches
    ]
    expected_losses = []
    window_penalties = []
    for values, (_, mask) in zip(expected_values, microbatches):
        penalty = values[:, 0].square()
        expected_losses.append((penalty[mask].sum() / mask.sum()) * 0.5)
        window_penalties.extend(penalty[mask].unbind())
    (sum(value.sum() for value in expected_values) + sum(expected_losses)).backward()
    expected_total = torch.tensor(3.0)
    torch.testing.assert_close(state.totals.sum(), expected_total)
    assert not torch.isclose(state.totals.sum(), torch.stack(window_penalties).mean())
    for (values, _), expected in zip(microbatches, expected_values):
        torch.testing.assert_close(values.grad, expected.grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compiled", [False, True])
def test_expert_current_count_keeps_dtype_compilation_checkpoint_and_values(
    dtype, compiled
):
    from torchtitan.models.common.moe.experts.gmm import GroupedExperts

    experts = GroupedExperts.Config(
        dim=4,
        hidden_dim=4,
        num_experts=2,
        w1_hidden_z_loss_coef=0.02,
        w3_hidden_z_loss_coef=0.03,
    ).build()
    state = wire_aux_loss(experts, device=torch.device("cpu"))
    state.execution_scale.fill_(0.25)
    mask = torch.tensor([True, False, True, True])
    initial = torch.arange(32, dtype=torch.float32).reshape(4, 8).div(17).to(dtype)
    values = initial.clone().requires_grad_()
    counts = torch.tensor([1, 2])
    padded_counts = torch.tensor([2, 2])

    def apply(hidden):
        return experts._apply_hidden_z_loss(
            hidden,
            num_tokens_per_expert=counts,
            num_tokens_per_expert_padded=padded_counts,
        )

    function = (
        torch.compile(apply, backend="aot_eager", fullgraph=True) if compiled else apply
    )
    device_type = torch.utils.checkpoint.DefaultDeviceType.get_device_type()
    torch.utils.checkpoint.DefaultDeviceType.set_device_type("cpu")
    try:
        output = checkpoint(function, values, use_reentrant=False)
        torch.testing.assert_close(output, initial, rtol=0, atol=0)
        output.sum().backward()
    finally:
        torch.utils.checkpoint.DefaultDeviceType.set_device_type(device_type)

    expected_input = initial.clone().requires_grad_()
    expected_losses = []
    for half, coef in zip(expected_input.chunk(2, -1), (0.02, 0.03)):
        penalty = coef * half.float().abs().logsumexp(-1).square()
        expected_losses.append(penalty[mask].sum() / mask.sum() * 0.25)
    (expected_input.sum() + sum(expected_losses)).backward()
    torch.testing.assert_close(values.grad, expected_input.grad, rtol=0.02, atol=0.002)
    torch.testing.assert_close(state.totals.sum(), sum(expected_losses).detach())


def test_inactive_expert_corrections_do_not_reduce_assignment_counts(monkeypatch):
    from torchtitan.models.common.moe.experts.gmm import GroupedExperts

    def unexpected_reduce(*_args, **_kwargs):
        raise AssertionError("inactive correction entered an EP collective")

    monkeypatch.setattr(distributed_aux_loss.funcol, "all_reduce", unexpected_reduce)
    dims = SimpleNamespace(cp_enabled=False, tp=1, get_optional_mesh=unexpected_reduce)
    inactive_mask = GroupedExperts.Config(
        dim=1,
        hidden_dim=1,
        num_experts=1,
        w1_hidden_z_loss_coef=0.0,
    ).build()
    distributed_aux_loss.apply_expert_hidden_z_parallelism(
        inactive_mask, parallel_dims=dims
    )
    counts = torch.tensor([2])
    result = inactive_mask._apply_hidden_z_loss(
        torch.ones(2, 2), num_tokens_per_expert=counts
    )
    torch.testing.assert_close(result, torch.ones(2, 2))

    zero_coefficient = GroupedExperts.Config(
        dim=1,
        hidden_dim=1,
        num_experts=1,
    ).build()
    distributed_aux_loss.apply_expert_hidden_z_parallelism(
        zero_coefficient, parallel_dims=dims
    )
    result = zero_coefficient._apply_hidden_z_loss(
        torch.ones(2, 2), num_tokens_per_expert=counts
    )
    torch.testing.assert_close(result, torch.ones(2, 2))


def _distributed_expert_count_worker(rank, rendezvous):
    from datetime import timedelta
    from importlib import import_module

    from torch.distributed.device_mesh import init_device_mesh

    from torchtitan.models.common.moe.experts.gmm import GroupedExperts

    import_module("tests.unit_tests.conftest")

    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=45),
    )
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("replica", "ep"))
        ep_mesh = mesh["ep"]
        experts = GroupedExperts.Config(
            dim=1,
            hidden_dim=1,
            num_experts=1,
            w1_hidden_z_loss_coef=1.0,
        ).build()
        dims = SimpleNamespace(
            cp_enabled=False, tp=1, get_optional_mesh=lambda _: ep_mesh
        )
        distributed_aux_loss.apply_expert_hidden_z_parallelism(
            experts, parallel_dims=dims
        )
        state = wire_aux_loss(experts, device=torch.device("cpu"))
        state.execution_scale.fill_(0.25)
        if rank == 0:
            values = torch.tensor([[2.0**0.5, 0.0]], requires_grad=True)
            mask = torch.tensor([True])
        elif rank == 1:
            values = torch.tensor(
                [[2.0, 0.0], [2.0, 0.0], [2.0, 0.0]], requires_grad=True
            )
            mask = torch.tensor([True, True, True])
        elif rank == 2:
            values = torch.empty((0, 2), requires_grad=True)
            mask = torch.empty((0,), dtype=torch.bool)
        else:
            values = torch.tensor([[1.0, 0.0], [1.0, 0.0]], requires_grad=True)
            mask = torch.tensor([True, True])
        output = experts._apply_hidden_z_loss(
            values,
            num_tokens_per_expert=mask.sum().reshape(1),
            num_tokens_per_expert_padded=torch.tensor([values.shape[0]]),
        )
        output.sum().backward()

        group_valid_count = torch.tensor(4 if rank < 2 else 2, dtype=torch.int64)
        local_numerator = values.detach()[mask, 0].square().sum()
        expected = local_numerator * 2 / group_valid_count * 0.25
        torch.testing.assert_close(state.totals.sum(), expected)
        assert state.totals.dtype == torch.float32

        state.reset()
        empty_values = torch.ones_like(values, requires_grad=True)
        experts._apply_hidden_z_loss(
            empty_values,
            num_tokens_per_expert=torch.zeros(1, dtype=torch.int64),
            num_tokens_per_expert_padded=torch.tensor([values.shape[0]]),
        ).sum().backward()
        torch.testing.assert_close(state.totals, torch.zeros_like(state.totals))
    finally:
        torch.distributed.destroy_process_group()


def test_two_ep_groups_reduce_current_invocation_counts_independently(tmp_path):
    torch.multiprocessing.spawn(
        _distributed_expert_count_worker,
        args=(f"file://{tmp_path / 'expert-counts'}",),
        nprocs=4,
        join=True,
    )


@pytest.mark.parametrize(
    "q_mask,kv_mask,reduction",
    [
        (True, True, "legacy"),
    ],
)
@pytest.mark.parametrize("abs_zero_grad", [0, 1])
def test_mla_canonical_controls_mask_independent_latents(
    q_mask, kv_mask, reduction, abs_zero_grad
):
    from tests.unit_tests.test_z_loss import _block_config, _QK_ROPE, _SEQ_LEN
    from torchtitan.models.common.embeddings.rope import ComplexRoPE

    torch.manual_seed(389)
    config = _block_config(0, q_lora_rank=8).attention
    config.q_latent_hidden_z_loss_coef = 0.02
    config.kv_latent_hidden_z_loss_coef = 0.03
    config.use_mla_scaling_factor = True
    config.q_latent_hidden_z_loss_abs_zero_grad = abs_zero_grad
    config.kv_latent_hidden_z_loss_abs_zero_grad = abs_zero_grad
    actual_model = config.build()
    with torch.no_grad():
        actual_model.q_norm.weight[0] = 0
        actual_model.kv_norm.weight[0] = 0
    config.q_latent_hidden_z_loss_coef = config.kv_latent_hidden_z_loss_coef = 0
    reference_model = config.build()
    reference_model.load_state_dict(actual_model.state_dict())
    state = wire_aux_loss(actual_model, device=torch.device("cpu"))
    state.execution_scale.fill_(0.5)  # Two local rows out of four global rows.
    physical = torch.tensor(
        [
            [True, True, False, False, False, False, False, False],
            [True, False, False, False, False, False, False, False],
        ]
    )
    captured = {}
    reference_model.q_norm.register_forward_hook(
        lambda mod, args, output: captured.update(q=reference_model.alpha_q * output)
    )
    reference_model.kv_norm.register_forward_hook(
        lambda mod, args, output: captured.update(kv=reference_model.alpha_kv * output)
    )
    rope = ComplexRoPE.Config(dim=_QK_ROPE, max_seq_len=_SEQ_LEN).build().cache
    values = torch.randn(2, _SEQ_LEN, 64)
    actual_input = values.clone().requires_grad_()
    expected_input = values.clone().requires_grad_()
    with batch_metadata_scope(make_hidden_z_metadata(physical)):
        actual = actual_model(actual_input, rope, None)
    expected = reference_model(expected_input, rope, None)
    losses = []
    for name, coef, selected in (("q", 0.02, q_mask), ("kv", 0.03, kv_mask)):
        latent = captured[name]
        if selected or reduction != "legacy":
            losses.append(
                _oracle(
                    latent,
                    physical,
                    "physical_rows" if reduction == "legacy" else reduction,
                    torch.tensor(4),
                    physical.sum(),
                    coef,
                    abs_zero_grad=abs_zero_grad,
                )
            )
        else:
            latent = latent.float()
            magnitude = (
                torch.where(latent < 0, -latent, latent)
                if abs_zero_grad
                else latent.abs()
            )
            losses.append(coef * magnitude.logsumexp(-1).square().mean() * 0.25)
    actual.sum().backward()
    (expected.sum() + sum(losses)).backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    for name, value in actual_model.named_parameters():
        torch.testing.assert_close(
            value.grad, dict(reference_model.named_parameters())[name].grad
        )
    assert actual_model.kv_norm.weight.grad is not None
    assert actual_model.kv_norm.weight.grad.count_nonzero() > 0


@pytest.mark.parametrize("selection", ["canonical_padding"])
@pytest.mark.parametrize("on", ["input", "output"])
@pytest.mark.parametrize("chunks", [1, 2, 3])
def test_chunked_loss_padding_objective_uses_full_rows_without_chunk_fix(
    on, chunks, selection
):
    from torchtitan.components.loss import ChunkedCELoss
    import torch.nn.functional as F

    torch.manual_seed(822)
    head = torch.nn.Linear(3, 7, bias=False)
    reference = copy.deepcopy(head)
    attach_hidden_z_loss(
        HiddenZLoss(coef=0.03, on=on),
        head,
    )
    tracker = wire_aux_loss(head, device=torch.device("cpu"))
    tracker.execution_scale.fill_(1.0)  # Four local rows out of four global rows.
    values, mask = _population()
    labels = torch.where(mask, torch.ones_like(mask, dtype=torch.long), -100)
    metadata = make_loss_metadata(labels)._replace(
        token_mask=mask,
        hidden_z_weights=make_hidden_z_metadata(mask).hidden_z_weights,
    )
    actual_input = values.clone().requires_grad_()
    loss = ChunkedCELoss.Config(num_chunks=chunks).build()
    loss.set_lm_head(head)
    actual = loss(
        actual_input,
        labels,
        batch_metadata=metadata,
    )
    actual.backward()
    expected_input = values.clone().requires_grad_()
    expected_output = reference(expected_input)
    tokens = F.cross_entropy(
        expected_output.flatten(0, 1), labels.flatten(), reduction="none"
    ).view_as(labels)
    expected_ce = (tokens.sum(-1) / mask.sum(-1).clamp_min(1)).sum() / 4
    source = expected_input if on == "input" else expected_output
    expected_penalty = _oracle(
        source, mask, "physical_rows", torch.tensor(4), mask.sum()
    )
    expected = expected_ce + expected_penalty
    expected.backward()
    torch.testing.assert_close(
        actual.detach() + tracker.totals.sum(), expected.detach()
    )
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    torch.testing.assert_close(head.weight.grad, reference.weight.grad)
