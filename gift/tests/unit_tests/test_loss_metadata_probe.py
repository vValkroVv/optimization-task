"""Pipeline metadata inference preserves head gradients and subsequent training."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn

from torchtitan.components.batch import shift_mtp_labels
from torchtitan.components.loss import ChunkedCELoss, CrossEntropyLoss, MTPLoss
from torchtitan.distributed.pipeline_parallel import MetadataSilentStage
from tests.utils import make_loss_metadata


@pytest.fixture
def single_rank_group(tmp_path: Path):
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_mtp_backward_shape_probe_receives_shape_only_metadata(
    monkeypatch, single_rank_group
):
    _, loss, hidden, targets, _ = _case("mtp", "cpu", torch.float32)
    seen = []
    original_call = MTPLoss.__call__

    def record_probe(self, *args, batch_metadata, **kwargs):
        seen.append(batch_metadata)
        return original_call(self, *args, batch_metadata=batch_metadata, **kwargs)

    monkeypatch.setattr(MTPLoss, "__call__", record_probe)
    stage = MetadataSilentStage(nn.Identity(), 0, 1, torch.device("cpu"))
    stage._forward_metadata_inference((hidden,), has_backward=True)
    loss_kwargs = {}
    stage._backward_metadata_inference(
        loss_fn=loss, target=targets, loss_kwargs=loss_kwargs
    )
    (probe,) = seen
    assert probe.token_mask is None
    torch.testing.assert_close(
        probe.ce_weights, torch.ones_like(targets, dtype=torch.float32)
    )
    assert probe.mtp_loss.targets.shape == (*targets.shape, 3)
    torch.testing.assert_close(
        probe.mtp_loss.ce_weights,
        torch.ones_like(probe.mtp_loss.targets, dtype=torch.float32),
    )
    assert "batch_metadata" not in loss_kwargs


def _case(kind: str, device: str, dtype: torch.dtype):
    torch.manual_seed(42)
    head = nn.Linear(5, 7, bias=False, device=device, dtype=dtype)
    config = {
        "ce": CrossEntropyLoss.Config(z_loss_eps=0.01),
        "chunked": ChunkedCELoss.Config(num_chunks=2, z_loss_eps=0.01),
        "mtp": MTPLoss.Config(num_chunks=2, loss_weights=[0.25, 0.75], z_loss_eps=0.01),
    }[kind]
    loss = config.build()
    if kind != "ce":
        loss.set_lm_head(head)
    labels = torch.tensor([[1, 2, 3, -100], [-100, 2, -100, -100]], device=device)
    future_targets = (
        (shift_mtp_labels(labels, 1), shift_mtp_labels(labels, 2))
        if kind == "mtp"
        else ()
    )
    metadata = make_loss_metadata(
        labels, counts=torch.tensor([4, 2], device=device), mtp_targets=future_targets
    )
    shape = (3, 2, 4, 5) if kind == "mtp" else (2, 4, 5)
    hidden = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    return head, loss, hidden, labels, metadata


def _call(kind, head, loss, hidden, targets, metadata):
    pred = head(hidden) if kind == "ce" else hidden
    return loss(pred, targets, batch_metadata=metadata)


@pytest.mark.parametrize("kind", ["chunked", "mtp"])
@pytest.mark.parametrize("existing_grad", [False, True])
@pytest.mark.parametrize(
    "device,dtype",
    [("cpu", torch.float32)],
)
def test_real_metadata_probe_preserves_training(
    kind, existing_grad, device, dtype, single_rank_group
):
    """Real PyTorch inference leaves both empty and accumulated head grads intact."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for this precision case")
    head, loss, hidden, targets, loss_metadata = _case(kind, device, dtype)
    reference_head = deepcopy(head)
    reference_loss = deepcopy(loss)
    if kind != "ce":
        reference_loss.set_lm_head(reference_head)
    if existing_grad:
        head.weight.grad = torch.randn_like(head.weight)
        reference_head.weight.grad = head.weight.grad.clone()
    before = None if head.weight.grad is None else head.weight.grad.clone()
    stage = MetadataSilentStage(
        head if kind == "ce" else nn.Identity(), 0, 1, torch.device(device)
    )
    stage._forward_metadata_inference((hidden,), has_backward=True)
    metadata = stage._backward_metadata_inference(
        loss_fn=loss, target=targets, loss_kwargs={}
    )
    assert metadata.backward_metas[0].shape == hidden.shape
    if before is None:
        assert head.weight.grad is None
    else:
        torch.testing.assert_close(head.weight.grad, before, rtol=0, atol=0)

    # Both a view and a copy are ordinary training targets after the probe.
    for target in (targets[:], targets.clone()):
        actual_hidden = hidden.detach().clone().requires_grad_()
        expected_hidden = hidden.detach().clone().requires_grad_()
        actual = _call(kind, head, loss, actual_hidden, target, loss_metadata)
        expected = _call(
            kind, reference_head, reference_loss, expected_hidden, target, loss_metadata
        )
        actual.backward()
        expected.backward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            actual_hidden.grad, expected_hidden.grad, rtol=0, atol=0
        )
        torch.testing.assert_close(
            head.weight.grad, reference_head.weight.grad, rtol=0, atol=0
        )
        assert torch.isfinite(head.weight.grad).all()
        assert torch.count_nonzero(head.weight.grad) > 0
        loss.keep_microbatches([actual])
        for name, value in reference_loss.components().items():
            torch.testing.assert_close(loss.components()[name], value, rtol=0, atol=0)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    reference_optimizer = torch.optim.SGD(reference_head.parameters(), lr=0.1)
    optimizer.step()
    reference_optimizer.step()
    torch.testing.assert_close(head.weight, reference_head.weight, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["chunked", "mtp"])
def test_nested_probe_exception_restores_training(kind):
    """An inner exception preserves the outer probe, then normal gradients resume."""
    head, loss, hidden, targets, loss_metadata = _case(kind, "cpu", torch.float32)
    reference_head = deepcopy(head)
    reference_loss = deepcopy(loss)
    reference_loss.set_lm_head(reference_head)
    reference_hidden = hidden.detach().clone().requires_grad_()
    with loss.metadata_probe():
        with pytest.raises(ValueError, match="inference failed"):
            with loss.metadata_probe():
                _call(kind, head, loss, hidden, targets, loss_metadata).backward()
                assert head.weight.grad is None
                raise ValueError("inference failed")
        probe_hidden = hidden.detach().clone().requires_grad_()
        _call(kind, head, loss, probe_hidden, targets, loss_metadata).backward()
        assert probe_hidden.grad is not None
        assert head.weight.grad is None
    with pytest.raises(ValueError, match="outer failed"):
        with loss.metadata_probe():
            raise ValueError("outer failed")
    actual_hidden = hidden.detach().clone().requires_grad_()
    actual = _call(kind, head, loss, actual_hidden, targets, loss_metadata)
    expected = _call(
        kind, reference_head, reference_loss, reference_hidden, targets, loss_metadata
    )
    actual.backward()
    expected.backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        actual_hidden.grad, reference_hidden.grad, rtol=0, atol=0
    )
    torch.testing.assert_close(
        head.weight.grad, reference_head.weight.grad, rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "device,dtype",
    [("cpu", torch.float32)],
)
def test_metadata_probe_excludes_mtp_acceptance(device, dtype, single_rank_group):
    """Only real microbatches contribute to subscribed acceptance metrics."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for this precision case")
    head = nn.Linear(1, 3, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[0.0], [1.0], [-1.0]], device=device))
    loss = MTPLoss.Config(num_chunks=2, loss_weights=[1.0]).build()
    loss.set_lm_head(head)
    sink = []
    loss.acceptance_sinks.append(sink)
    hidden = torch.ones(2, 1, 5, 1, device=device, dtype=dtype, requires_grad=True)
    labels = torch.tensor([[1, 1, 1, 1, -100]], device=device)
    metadata = make_loss_metadata(
        labels,
        counts=torch.tensor([5], device=device),
        mtp_targets=(shift_mtp_labels(labels, 1),),
    )
    stage = MetadataSilentStage(nn.Identity(), 0, 1, torch.device(device))
    stage._forward_metadata_inference((hidden,), has_backward=True)
    stage._backward_metadata_inference(loss_fn=loss, target=labels)
    assert not sink

    outputs = []
    for sign in (1, -1):
        value = (sign * hidden).detach().requires_grad_()
        output = loss(
            value,
            labels,
            batch_metadata=metadata,
        )
        output.backward()
        outputs.append(output)
    loss.keep_microbatches(outputs)

    assert len(sink) == 2
    correct = sum(item["per_head_correct_gt"] for item in sink)
    valid = sum(item["per_head_valid"] for item in sink)
    torch.testing.assert_close(correct / valid, torch.tensor([0.5], device=device))
