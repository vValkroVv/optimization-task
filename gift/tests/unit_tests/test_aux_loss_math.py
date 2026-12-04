"""Stateless auxiliary objectives: formulas, physical masks and gradients."""

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

from torchtitan.config.schema.models.common.moe.const import ScoreFunc
from torchtitan.models.common import aux_loss_math as losses


DTYPES = [torch.float32, torch.bfloat16, torch.float16]


@torch.library.custom_op("gift_aux_loss_math_test::routed_rows", mutates_args=())
def _routed_rows(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return values[valid].clone()


@_routed_rows.register_fake
def _routed_rows_fake(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    rows = torch.library.get_ctx().new_dynamic_size()
    return values.new_empty((rows, values.shape[1]))


def _routed_expert_loss(
    values: torch.Tensor, valid: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    projected = _routed_rows(values, valid) + bias[None, :]
    first, second = projected.chunk(2, dim=-1)
    valid_rows = torch.ones_like(first[:, 0], dtype=torch.bool)
    assignment_count = valid.sum(dtype=torch.int64)
    return losses.expert_hidden_z_loss(
        first, 0.03, token_mask=valid_rows, assignment_count=assignment_count
    ) + losses.expert_hidden_z_loss(
        second, 0.03, token_mask=valid_rows, assignment_count=assignment_count
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_unmasked_hidden_loss_compiles_with_empty_sequences(device, dynamic):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch._dynamo.reset()
    compiled = torch.compile(
        losses.hidden_z_loss,
        backend="inductor" if device == "cuda" else "aot_eager",
        fullgraph=True,
        dynamic=dynamic,
    )
    for length in (5, 0, 9):
        values = torch.randn(2, length, 7, device=device, requires_grad=True)
        reference = values.detach().clone().requires_grad_()
        expected = losses.hidden_z_loss(reference, coef=0.03)
        actual = compiled(values, coef=0.03)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(values.grad, reference.grad)
    torch._dynamo.reset()


def assert_value_and_grad(actual_fn, reference_fn, data):
    actual_input = data.detach().requires_grad_()
    reference_input = data.detach().clone().requires_grad_()
    actual, expected = actual_fn(actual_input), reference_fn(reference_input)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    actual_grad = torch.autograd.grad(actual.sum(), actual_input)[0]
    expected_grad = torch.autograd.grad(expected.sum(), reference_input)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_vocabulary_preserves_per_token_output_and_label_mask(dtype):
    data = torch.tensor([[[1.0, 2.0, -1.0], [3.0, -2.0, 0.0]]], dtype=dtype)
    labels = torch.tensor([[2, -100]])
    assert_value_and_grad(
        lambda x: losses.vocabulary_z_loss_per_token(x, labels, ignore_index=-100),
        lambda x: x.float().logsumexp(-1).square().masked_fill(labels == -100, 0),
        data,
    )
    assert (
        losses.vocabulary_z_loss_per_token(data, labels, ignore_index=-100).dtype
        == torch.float32
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("zero_grad", [0, 1])
def test_hidden_exact_zero_subgradient(dtype, zero_grad):
    x = torch.zeros(2, 4, dtype=dtype, requires_grad=True)
    value = losses.hidden_z_loss_per_token(x, coef=0.2, abs_zero_grad=zero_grad)
    expected = torch.full((2,), 0.2 * torch.log(torch.tensor(4.0)).square())
    torch.testing.assert_close(value, expected)
    grad = torch.autograd.grad(value.sum(), x)[0]
    expected_grad = torch.full_like(
        x, 0.2 * 2 * torch.log(torch.tensor(4.0)) / 4 * zero_grad
    )
    torch.testing.assert_close(grad, expected_grad)
    assert value.dtype == torch.float32


@pytest.mark.parametrize("zero_grad", [0, 1])
def test_hidden_fp64_underflow_preserves_cast_before_subgradient(zero_grad):
    values = torch.tensor([[-1e-50, 1e-50, 0.0, 2.0]], dtype=torch.float64)

    def reference(x):
        x = x.float()
        magnitude = torch.where(x < 0, -x, x) if zero_grad else x.abs()
        return 0.03 * magnitude.logsumexp(-1).square()

    assert_value_and_grad(
        lambda x: losses.hidden_z_loss_per_token(x, coef=0.03, abs_zero_grad=zero_grad),
        reference,
        values,
    )


def test_hidden_fp16_large_coefficient_keeps_zero_subgradient_finite():
    values = torch.zeros(2, 4, dtype=torch.float16, requires_grad=True)

    penalty = losses.hidden_z_loss_per_token(values, coef=1e6)
    gradient = torch.autograd.grad(penalty.sum(), values)[0]

    assert torch.isfinite(penalty).all()
    assert torch.equal(gradient, torch.zeros_like(values))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("leading_heads", [False, True])
def test_hidden_physical_rows_and_extra_axes(dtype, leading_heads):
    torch.manual_seed(5)
    data = torch.randn(2, 3, 2, 10, dtype=dtype)[..., ::2]
    mask = torch.tensor([[True, False, True], [False, False, False]])
    if leading_heads:
        data = data.permute(2, 0, 1, 3)
    counts = torch.tensor([5, 0])

    def reference(x):
        x = x.permute(1, 2, 0, 3) if leading_heads else x
        valid = x[0, [0, 2]].float()
        # Each physical token averages its two attention/MTP heads. Complete
        # row counts and optimizer-window samples are independent denominators.
        return 0.03 * valid.abs().logsumexp(-1).square().sum() / (5 * 2 * 7)

    assert_value_and_grad(
        lambda x: (
            losses.hidden_z_loss(
                x,
                coef=0.03,
                token_mask=mask,
                num_leading_axes=int(leading_heads),
                row_token_counts=counts,
            )
            * (x.shape[int(leading_heads)] / torch.tensor(7))
        ),
        reference,
        data,
    )


def test_stacked_head_hidden_loss_aot_matches_eager_and_baseline():
    torch.manual_seed(84)
    data = torch.randn(3, 2, 4, 7)
    mask = torch.tensor([[False, False, False, False], [True, False, True, False]])

    def actual(x):
        return losses.hidden_z_loss(x, coef=0.03, token_mask=mask, num_leading_axes=1)

    def baseline(x):
        aligned = mask.unsqueeze(0).expand(x.shape[:-1])
        selected_hidden = torch.where(aligned.unsqueeze(-1), x, 0)
        per_token = (
            0.03 * torch.logsumexp(selected_hidden.float().abs(), dim=-1).square()
        )
        selected = torch.where(aligned, per_token, 0)
        counts = aligned.sum(dim=(0, 2), dtype=torch.int64)
        return (selected.sum(dim=(0, 2)) / counts.clamp_min(1)).sum() / x.shape[1]

    eager_input = data.clone().requires_grad_()
    aot_input = data.clone().requires_grad_()
    baseline_input = data.clone().requires_grad_()
    eager = actual(eager_input)
    aot = torch.compile(actual, backend="aot_eager", fullgraph=True)(aot_input)
    expected = baseline(baseline_input)
    eager.backward()
    aot.backward()
    expected.backward()

    assert torch.equal(eager, expected)
    assert torch.equal(aot, expected)
    torch.testing.assert_close(
        eager_input.grad, baseline_input.grad, rtol=1e-6, atol=1e-7
    )
    torch.testing.assert_close(
        aot_input.grad, baseline_input.grad, rtol=1e-6, atol=1e-7
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_final_hidden_uses_raw_target_counts(dtype):
    data = torch.tensor(
        [[[1.0, -2.0], [3.0, 1.0]], [[0.0, 2.0], [-1.0, 3.0]]], dtype=dtype
    )
    mask = torch.tensor([[True, False], [True, True]])

    def reference(x):
        per_token = 0.03 * x.float().abs().logsumexp(-1).square()
        return (per_token[0, 0] / 5 + per_token[1].sum() / 3) / 2

    assert_value_and_grad(
        lambda x: losses.final_hidden_z_loss(
            x,
            torch.tensor([5, 3]),
            coef=0.03,
            token_mask=mask,
        ),
        reference,
        data,
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_router_mask_weights_storage_rows_equally(dtype):
    data = torch.tensor(
        [[[1.0, -2.0], [3.0, 1.0]], [[0.0, 2.0], [-1.0, 3.0]]], dtype=dtype
    )
    mask = torch.tensor([[True, False], [True, True]])
    assert_value_and_grad(
        lambda x: losses.router_z_loss(x, coef=0.03, token_mask=mask),
        lambda x: (
            0.03
            * (
                x[0, 0].float().logsumexp(-1).square()
                + x[1].float().logsumexp(-1).square().mean()
            )
            / 2
        ),
        data,
    )


@pytest.mark.parametrize("score_func", [ScoreFunc.SIGMOID, ScoreFunc.SOFTMAX])
@pytest.mark.parametrize("top_k", [1, 2])
def test_sequence_expert_frequency_and_score_probability(score_func, top_k):
    data = torch.tensor(
        [
            [[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.5, 0.1, 0.4]],
            [[0.1, 0.2, 0.7], [0.3, 0.6, 0.1], [0.8, 0.1, 0.1]],
        ]
    )
    mask = torch.tensor([[True, True, False], [False, False, False]])

    def reference(x):
        valid = x[0, :2].float()
        probabilities = (
            valid / valid.sum(-1, keepdim=True)
            if score_func == ScoreFunc.SIGMOID
            else valid
        )
        ids = valid.topk(top_k, dim=-1).indices
        counts = torch.stack([(ids == expert).sum() for expert in range(3)])
        frequency = counts * (3 / (2 * top_k))
        return 0.03 * (frequency * probabilities.mean(0)).sum() / 2

    assert_value_and_grad(
        lambda x: losses.sequence_aux_loss(
            x, top_k=top_k, score_func=score_func, coef=0.03, token_mask=mask
        ),
        reference,
        data,
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows", [0, 1, 5])
def test_expert_routed_rows_mask_invalid_nan_and_assignment_count(dtype, rows):
    torch.manual_seed(6)
    data = torch.randn(rows, 10, dtype=dtype)[:, ::2]
    valid = torch.arange(rows) % 2 == 0
    data[~valid] = float("nan")

    def reference(x):
        # The custom backward deliberately preserves native logsumexp rounding.
        return 0.03 * x[valid].float().abs().logsumexp(-1).square().sum() / 9

    assert_value_and_grad(
        lambda x: losses.expert_hidden_z_loss(
            x, 0.03, token_mask=valid, assignment_count=torch.tensor(9)
        ),
        reference,
        data,
    )


@pytest.mark.parametrize(
    "objective", [losses.hidden_z_loss, losses.final_hidden_z_loss]
)
def test_unmasked_objective_matches_all_real_mask(objective):
    values = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 7
    mask = torch.ones(2, 3, dtype=torch.bool)
    args = (torch.tensor([4, 2]),) if objective is losses.final_hidden_z_loss else ()
    assert_value_and_grad(
        lambda x: objective(x, *args, coef=0.03),
        lambda x: objective(x, *args, coef=0.03, token_mask=mask),
        values,
    )


@pytest.mark.parametrize("row_lengths", [(3, 1), (3, 0), (0, 0)])
def test_stacked_hidden_z_loss_matches_independent_fp64_reference(row_lengths):
    values = torch.sin(
        torch.arange(2 * 2 * 4 * 64, dtype=torch.float32).reshape(2, 2, 4, 64) * 0.17
    ).requires_grad_()
    reference = values.detach().double().requires_grad_()
    mask = torch.arange(4).unsqueeze(0) < torch.tensor(row_lengths).unsqueeze(1)
    actual = losses.hidden_z_loss(
        values, coef=0.02, token_mask=mask, num_leading_axes=1
    )
    # Select physical tokens directly and average heads/tokens within each row.
    expected = sum(
        (0.02 * reference[:, row, mask[row]].abs().logsumexp(-1).square()).mean()
        if length
        else reference[:, row].sum() * 0
        for row, length in enumerate(row_lengths)
    ) / len(row_lengths)
    actual_grad = torch.autograd.grad(actual, values)[0]
    expected_grad = torch.autograd.grad(expected, reference)[0]
    torch.testing.assert_close(actual, expected.float(), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(actual_grad, expected_grad.float(), rtol=1e-6, atol=1e-9)


def test_shared_lse_square_is_stable_for_finite_and_infinite_rows():
    values = torch.tensor(
        [[1.0, 2.0, -1.0], [float("inf"), 0.0, -float("inf")], [-float("inf")] * 3]
    )
    result = losses.logsumexp_square(values)
    expected = torch.logsumexp(values[:1], dim=-1).square()
    torch.testing.assert_close(result[:1], expected)
    assert torch.isinf(result[1:]).all()


def test_shared_lse_square_aot_eager_handles_dynamic_empty_rows():
    compiled = torch.compile(
        losses.logsumexp_square,
        backend="aot_eager",
        dynamic=True,
        fullgraph=True,
    )
    for rows in (0, 1, 5, 0):
        values = torch.arange(rows * 4, dtype=torch.float32).reshape(rows, 4)
        values = (values / 7).requires_grad_()
        reference = values.detach().clone().requires_grad_()
        actual = compiled(values)
        expected = torch.logsumexp(reference, dim=-1).square()
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual.sum(), values)[0]
        expected_grad = torch.autograd.grad(expected.sum(), reference)[0]
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-6, atol=1e-7)


def test_expert_hidden_helper_compiles_with_unbacked_dynamic_rows():
    counter = CompileCounterWithBackend("aot_eager")
    torch._dynamo.reset()
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
        compiled = torch.compile(_routed_expert_loss, backend=counter, fullgraph=True)
        for rows in (0, 1, 2, 0, 2, 1):
            valid = torch.arange(4) < rows
            source = torch.arange(4 * 16, dtype=torch.float32).reshape(4, 16)
            values = torch.sin(source * 0.017)
            values[~valid] = float("nan")
            bias_values = torch.linspace(-0.4, 0.5, 16)
            actual_bias = bias_values.clone().requires_grad_()
            expected_bias = bias_values.clone().requires_grad_()

            actual = compiled(values, valid, actual_bias)
            expected = _routed_expert_loss(values, valid, expected_bias)
            actual_grad = torch.autograd.grad(actual, actual_bias)[0]
            expected_grad = torch.autograd.grad(expected, expected_bias)[0]

            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-6, atol=1e-7)
            if rows > 1:
                first, _ = (_routed_rows(values, valid) + bias_values).chunk(2, -1)
                assert not first.is_contiguous()
                assert first.stride() == (16, 1)

    assert counter.frame_count == 1


def test_expert_hidden_helper_matches_large_finite_fp64_reference():
    values64 = torch.tensor(
        [
            [1000.0, -999.5, 999.0, -998.5, 998.0, -997.5, 997.0, -996.5],
            [-1200.0, 1199.0, -1198.0, 1197.0, -1196.0, 1195.0, -1194.0, 1193.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    values32 = values64.detach().float().requires_grad_()
    valid = torch.ones(2, dtype=torch.bool)
    actual = losses.expert_hidden_z_loss(
        values32,
        0.03,
        token_mask=valid,
        assignment_count=torch.tensor(1, dtype=torch.int64),
    )
    expected = 0.03 * values64.abs().logsumexp(-1).square().sum()
    actual.backward()
    expected.backward()

    torch.testing.assert_close(actual, expected.float(), rtol=1e-6, atol=0.01)
    torch.testing.assert_close(
        values32.grad, values64.grad.float(), rtol=1e-6, atol=4e-6
    )


def test_router_z_loss_none_mask_includes_every_position():
    values = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 7
    mask = torch.ones(2, 3, dtype=torch.bool)
    assert_value_and_grad(
        lambda x: losses.router_z_loss(x, coef=0.03),
        lambda x: losses.router_z_loss(x, coef=0.03, token_mask=mask),
        values,
    )


def test_router_z_loss_sanitizes_masked_nan_and_inf_logits():
    values = torch.tensor(
        [[[1.0, -2.0], [float("nan"), float("inf")], [float("inf"), -float("inf")]]],
        requires_grad=True,
    )
    mask = torch.tensor([[True, False, False]])
    actual = losses.router_z_loss(values, coef=0.03, token_mask=mask)
    actual.backward()

    expected_input = torch.tensor([[1.0, -2.0]], requires_grad=True)
    expected = 0.03 * torch.logsumexp(expected_input, -1).square().mean()
    expected.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(values.grad[0, 0], expected_input.grad[0])
    assert torch.isfinite(actual)
    assert torch.equal(values.grad[0, 1:], torch.zeros_like(values.grad[0, 1:]))


def test_vocabulary_ignored_nonfinite_logits_have_zero_gradients():
    values = torch.tensor(
        [[[1.0, 2.0], [float("nan"), float("inf")]]], requires_grad=True
    )
    labels = torch.tensor([[3, -100]])
    penalty = losses.vocabulary_z_loss_per_token(values, labels, ignore_index=-100)
    penalty.sum().backward()

    assert torch.isfinite(penalty).all()
    assert penalty[0, 1] == 0
    assert torch.equal(values.grad[0, 1], torch.zeros_like(values.grad[0, 1]))


def test_mask_alignment_follows_physical_axes():
    mask = torch.tensor([[True, False], [False, True]])
    values = torch.arange(12.0).reshape(2, 2, 3).requires_grad_()
    aligned = losses.align_token_mask(values, mask)
    assert aligned.shape == values.shape
    assert torch.equal(aligned, mask[..., None].expand_as(values))
