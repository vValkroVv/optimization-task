"""SFT MAIN uses raw row counts; future heads retain aligned row counts."""

import pytest
import torch
import torch.nn.functional as F

from torchtitan.components.loss import ChunkedCELoss, CrossEntropyLoss, MTPLoss
from torchtitan.config import CompileConfig
from tests.utils import make_loss_metadata


def _fixture():
    torch.manual_seed(71)
    labels = torch.tensor([[1, 2, -100, 3, 4], [-100] * 5, [2, -100, -100, -100, -100]])
    return torch.randn(3, 5, 7), labels, torch.nn.Linear(7, 9, bias=False)


def _oracle(logits, labels, *, counts=None, num_samples=3, z_loss_eps=0.0):
    token_losses = F.cross_entropy(
        logits.float().flatten(0, 1),
        labels.flatten(),
        ignore_index=-100,
        reduction="none",
    ).view_as(labels)
    row_counts = (labels != -100).sum(-1) if counts is None else counts
    z = logits.float().logsumexp(-1).square().masked_fill(labels == -100, 0)
    loss = ((token_losses + z_loss_eps * z).sum(-1) / row_counts.clamp_min(1)).sum()
    return loss if num_samples is None else loss / num_samples


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("planes", [1, 2, 3])
@pytest.mark.parametrize("z_loss_eps", [0.0, 0.03])
def test_main_scalar_and_elementwise_gradients(chunked, planes, z_loss_eps):
    hidden, labels, head = _fixture()
    hidden.requires_grad_()
    ref_hidden = hidden.detach().clone().requires_grad_()
    ref_weight = head.weight.detach().clone().requires_grad_()
    config = (
        ChunkedCELoss.Config(num_chunks=3, z_loss_eps=z_loss_eps)
        if chunked
        else CrossEntropyLoss.Config(z_loss_eps=z_loss_eps)
    )
    loss = config.build()
    if chunked:
        loss.set_lm_head(head)
    # Causal alignment can remove the sole target in a raw row.
    raw_counts = torch.tensor([5, 1, 2]) if planes != 1 else None
    targets = (
        labels
        if planes == 1
        else loss.pack_targets(
            labels,
            torch.arange(5).expand_as(labels) if planes == 3 else None,
            pre_shift_target_counts=raw_counts,
        )
    )
    actual = loss(
        hidden if chunked else head(hidden),
        targets,
        # Token accounting must not alter the row objective.
        batch_metadata=make_loss_metadata(targets),
    )
    actual.backward()
    expected = _oracle(
        F.linear(ref_hidden, ref_weight),
        labels,
        counts=raw_counts,
        z_loss_eps=z_loss_eps,
    )
    expected.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(head.weight.grad, ref_weight.grad, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_accumulation_matches_full_window_and_empty_window_keeps_optimizer(
    chunked, empty
):
    hidden, labels, head = _fixture()
    if empty:
        labels.fill_(-100)
    counts = torch.tensor([5, 1, 2])
    expected_hidden = hidden.clone().requires_grad_()
    expected_weight = head.weight.detach().clone().requires_grad_()
    expected = _oracle(
        F.linear(expected_hidden, expected_weight), labels, counts=counts
    )
    expected.backward()
    loss = (
        ChunkedCELoss.Config(num_chunks=3) if chunked else CrossEntropyLoss.Config()
    ).build()
    if chunked:
        loss.set_lm_head(head)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01)
    targets = loss.pack_targets(labels, pre_shift_target_counts=counts)
    total = torch.zeros(())
    loss.execution_scale = 1 / 3
    for row in [slice(1, 2), slice(0, 1), slice(2, 3)]:
        features = hidden[row].clone().requires_grad_()
        value = loss(
            features if chunked else head(features),
            targets[row],
            batch_metadata=make_loss_metadata(targets[row]),
        )
        value.backward()
        total += value.detach()
        torch.testing.assert_close(
            features.grad, expected_hidden.grad[row], atol=1e-7, rtol=1e-5
        )
    torch.testing.assert_close(total, expected)
    torch.testing.assert_close(
        head.weight.grad, expected_weight.grad, atol=1e-7, rtol=1e-5
    )
    optimizer.step()
    assert optimizer.state[head.weight]["step"] == 1
    assert torch.isfinite(head.weight).all()
    if empty:
        assert total == 0
        assert torch.count_nonzero(head.weight.grad) == 0


@pytest.mark.parametrize("z_loss_eps", [0.0, 0.03])
@pytest.mark.parametrize("num_chunks", [1, 3, 8])
def test_mtp_heads_keep_raw_main_and_shifted_future_denominators(
    z_loss_eps, num_chunks
):
    hidden, labels, head = _fixture()
    hidden = torch.stack([hidden, hidden * 0.7, hidden * 1.2]).requires_grad_()
    ref_hidden = hidden.detach().clone().requires_grad_()
    ref_weight = head.weight.detach().clone().requires_grad_()
    loss = MTPLoss.Config(
        num_chunks=num_chunks, loss_weights=[0.2, 0.7], z_loss_eps=z_loss_eps
    ).build()
    loss.set_lm_head(head)
    counts = torch.tensor([5, 1, 2])
    positions = torch.tensor([[0, 1, 2, 0, 1], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4]])
    targets = loss.pack_targets(labels, positions, pre_shift_target_counts=counts)
    actual = loss(
        hidden,
        targets,
        batch_metadata=make_loss_metadata(targets),
        document_aware_loss=True,
    )
    actual.backward()
    expected = _oracle(
        F.linear(ref_hidden[0], ref_weight),
        labels,
        counts=counts,
        z_loss_eps=z_loss_eps,
    )
    for index, weight in enumerate([0.2, 0.7], 1):
        shifted = torch.full_like(labels, -100)
        # Independent indexing also checks the document-boundary mask.
        for row in range(labels.shape[0]):
            for col in range(labels.shape[1] - index):
                target = col + index
                if positions[row, target] != positions[row, col] + index:
                    continue
                if (
                    target + 1 < labels.shape[1]
                    and positions[row, target + 1] != positions[row, col] + index + 1
                ):
                    continue
                shifted[row, col] = labels[row, target]
        expected = expected + weight * _oracle(
            F.linear(ref_hidden[index], ref_weight), shifted, z_loss_eps=z_loss_eps
        )
    expected.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(head.weight.grad, ref_weight.grad, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("z_loss_eps", [0.0, 0.03])
def test_compiled_row_loss_matches_eager_scalar_and_gradients(chunked, z_loss_eps):
    hidden, labels, initial_head = _fixture()
    results = []
    for compiled in [False, True]:
        features = hidden.clone().requires_grad_()
        head = torch.nn.Linear(7, 9, bias=False)
        head.load_state_dict(initial_head.state_dict())
        config = (
            ChunkedCELoss.Config(num_chunks=3, z_loss_eps=z_loss_eps)
            if chunked
            else CrossEntropyLoss.Config(z_loss_eps=z_loss_eps)
        )
        loss = config.build(
            compile_config=CompileConfig(
                enable=True, components=["loss"], backend="aot_eager"
            )
            if compiled
            else None
        )
        if chunked:
            loss.set_lm_head(head)
        targets = loss.pack_targets(
            labels, pre_shift_target_counts=torch.tensor([5, 1, 2])
        )
        value = loss(
            features if chunked else head(features),
            targets,
            batch_metadata=make_loss_metadata(targets),
        )
        value.backward()
        results.append((value.detach(), features.grad, head.weight.grad))
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("chunked", [False, True])
def test_components_keep_output_and_trunk_regularizers(chunked):
    hidden, labels, head = _fixture()
    loss = (
        ChunkedCELoss.Config(num_chunks=3, z_loss_eps=0.2)
        if chunked
        else CrossEntropyLoss.Config(z_loss_eps=0.2)
    ).build()
    loss.bind_final_hidden_z_loss(lambda: torch.tensor(0.7))
    if chunked:
        loss.set_lm_head(head)
    for selected in (labels, labels[:1]):
        loss.reset_components()
        features = hidden[: len(selected)]
        with torch.no_grad():
            actual = loss(
                features if chunked else head(features),
                selected,
                batch_metadata=make_loss_metadata(selected),
            )
            expected = (
                _oracle(
                    head(features), selected, num_samples=len(selected), z_loss_eps=0.2
                )
                + 0.7
            )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(loss.components()["loss_ce"], expected)


@pytest.mark.parametrize("count_value", [16_777_217, 2_147_483_777])
@pytest.mark.parametrize("chunked", [False, True])
def test_large_int64_raw_counts_follow_reference_row_arithmetic(count_value, chunked):
    hidden, labels, head = _fixture()
    hidden.requires_grad_()
    ref_hidden = hidden.detach().clone().requires_grad_()
    ref_weight = head.weight.detach().clone().requires_grad_()
    counts = torch.tensor([count_value, 1, count_value + 1], dtype=torch.int64)
    loss = (
        ChunkedCELoss.Config(num_chunks=3) if chunked else CrossEntropyLoss.Config()
    ).build()
    if chunked:
        loss.set_lm_head(head)
    actual = loss(
        hidden if chunked else head(hidden),
        loss.pack_targets(labels, pre_shift_target_counts=counts),
        batch_metadata=make_loss_metadata(
            loss.pack_targets(labels, pre_shift_target_counts=counts)
        ),
    )
    expected = _oracle(F.linear(ref_hidden, ref_weight), labels, counts=counts)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad, rtol=1e-5, atol=1e-15)
    torch.testing.assert_close(head.weight.grad, ref_weight.grad, rtol=1e-5, atol=1e-15)


@pytest.mark.parametrize("kind", ["ce", "chunked", "mtp"])
def test_output_z_loss_and_gradient_delta_preserves_prior_formula(kind):
    hidden, labels, initial_head = _fixture()
    counts = torch.tensor([5, 1, 2])
    if kind == "mtp":
        hidden = torch.stack([hidden, hidden * 0.7, hidden * 1.2])
    outcomes = []
    for coefficient in (0.0, 0.03):
        features = hidden.clone().requires_grad_()
        head = torch.nn.Linear(7, 9, bias=False)
        head.load_state_dict(initial_head.state_dict())
        configs = {
            "ce": CrossEntropyLoss.Config(z_loss_eps=coefficient),
            "chunked": ChunkedCELoss.Config(num_chunks=3, z_loss_eps=coefficient),
            "mtp": MTPLoss.Config(
                num_chunks=3, loss_weights=[0.2, 0.7], z_loss_eps=coefficient
            ),
        }
        loss = configs[kind].build()
        if kind != "ce":
            loss.set_lm_head(head)
        targets = loss.pack_targets(labels, pre_shift_target_counts=counts)
        value = loss(
            head(features) if kind == "ce" else features,
            targets,
            batch_metadata=make_loss_metadata(targets),
        )
        value.backward()
        outcomes.append((value.detach(), features.grad, head.weight.grad))
    reference_hidden = hidden.clone().requires_grad_()
    reference_weight = initial_head.weight.detach().clone().requires_grad_()
    heads = reference_hidden if kind == "mtp" else reference_hidden.unsqueeze(0)
    penalty = torch.zeros(())
    for index, weight in enumerate([1.0, 0.2, 0.7][: len(heads)]):
        targets = labels.clone()
        if index:
            targets = torch.full_like(labels, -100)
            for row in range(labels.shape[0]):
                for column in range(labels.shape[1] - index):
                    targets[row, column] = labels[row, column + index]
        # The previous token-policy branch used this separate row-based z term.
        denominator = counts if index == 0 else (targets != -100).sum(-1)
        logits = F.linear(heads[index], reference_weight).float()
        z = logits.logsumexp(-1).square().masked_fill(targets == -100, 0)
        penalty = (
            penalty + 0.03 * weight * (z.sum(-1) / denominator.clamp_min(1)).sum() / 3
        )
    penalty.backward()
    for actual, expected in zip(
        (enabled - disabled for enabled, disabled in zip(outcomes[1], outcomes[0])),
        (penalty.detach(), reference_hidden.grad, reference_weight.grad),
    ):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-7)
