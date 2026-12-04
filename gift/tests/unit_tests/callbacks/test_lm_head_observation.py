"""Exercise the monitor handoff through real module hooks and autograd on CPU."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.unit_tests.callbacks.trainer_stub import make_trainer, snapshot
from torchtitan.callbacks.metrics.reducers import ParallelReducer
from torchtitan.callbacks.metrics.stats import apply_stat_op
from torchtitan.callbacks.sources.modelling_source import ModellingSource, _HEAD_STATS
from torchtitan.callbacks.sources.trainer_source import TrainerSource
from torchtitan.components import loss as loss_module
from torchtitan.components.loss import IGNORE_INDEX, MTPLoss
from torchtitan.config.schema.callbacks.metrics.sample import AxisSpec
from torchtitan.models.common.embeddings.token_debeddings import Unembedding
from torchtitan.models.common.regularization import (
    HiddenZLoss,
    apply_softcap,
    attach_hidden_z_loss,
)
from torchtitan.protocols.batch import BatchMetadata


def _reference_stats(tensor):
    axes = AxisSpec(names=("batch", "sequence", "hidden"))
    values = []
    for _, plan in _HEAD_STATS:
        value = tensor.detach()
        for step in plan:
            value = apply_stat_op(value, axes, step)
        values.append(value.float())
    return torch.stack(values)


def _simulate_cuda_ce(logits, labels, scales, cap, main_rows, *, softcap_lut):
    del softcap_lut
    raw = logits.detach().clone().requires_grad_()
    public = apply_softcap(raw, cap)
    token_losses = loss_module._cross_entropy_per_token(public.float(), labels)
    grad_raw, grad_public = torch.autograd.grad(
        (token_losses * scales[:, None]).sum(), (raw, public)
    )
    ids = public.detach().topk(20, dim=-1).indices[:main_rows] if main_rows else None
    logits.copy_(grad_raw)
    return (
        token_losses.detach(),
        ids,
        _reference_stats(public),
        _reference_stats(grad_public),
    )


def _run(
    cap,
    enabled,
    *,
    external_pre_hook=False,
    weight_hook=False,
    hidden_z_loss=False,
    monitoring=True,
):
    head = Unembedding.Config(in_features=4, out_features=32, logit_softcap=cap).build()
    head.to(torch.bfloat16)
    with torch.no_grad():
        head.weight.copy_(torch.arange(128).reshape(32, 4) / 32 - 2)
    if hidden_z_loss:
        attach_hidden_z_loss(HiddenZLoss(coef=0.1, on="input"), head)
    model = nn.ModuleDict({"lm_head": head})
    loss = MTPLoss(
        MTPLoss.Config(loss_weights=[0.3], num_chunks=2, use_cuda_ce=enabled)
    )
    loss.set_lm_head(head)
    labels = torch.tensor([[2, 20, IGNORE_INDEX, 30, 3], [3, 5, 6, 9, IGNORE_INDEX]])
    valid = labels.ne(IGNORE_INDEX)
    batch = BatchMetadata(
        token_labels_mask=valid, pre_shift_target_counts=valid.sum(-1)
    )
    dims = SimpleNamespace(
        pp=1, cp=1, tp=1, pp_enabled=False, get_optional_mesh=lambda _: None
    )
    trainer = make_trainer(model_parts=[model], parallel_dims=dims, loss_fn=loss)
    state = snapshot(trainer, labels=labels)
    sources = (
        TrainerSource(TrainerSource.Config(topk_accuracy=[1, 5, 20])),
        ModellingSource(
            ModellingSource.Config(
                capture_inputs=True,
                capture_forward=True,
                capture_grad_inputs=True,
                capture_backward=True,
                include_patterns=["^lm_head$"],
            )
        ),
    )
    for source in sources if monitoring else ():
        source.reducer = ParallelReducer(parallel_dims=dims)
        source.fit_start(state)
        source.active = True
        source.batch_start(state)

    saved_logits = []
    if external_pre_hook:

        def install_output_hook(module, args):
            pre_handle.remove()

            def keep_output(_module, _args, output):
                saved_logits.append(output.detach())
                forward_handle.remove()

            forward_handle = module.register_forward_hook(keep_output)

        pre_handle = head.register_forward_pre_hook(install_output_hook)
    if weight_hook:

        def install_from_backward(grad):
            parameter_handle.remove()
            head.register_forward_hook(
                lambda module, args, output: saved_logits.append(output.detach())
            )

        parameter_handle = head.weight.register_hook(install_from_backward)

    rng = torch.Generator().manual_seed(7)
    hidden = torch.randn(
        (2, 2, 5, 4), dtype=torch.bfloat16, generator=rng
    ).requires_grad_()
    value = loss(hidden, labels, batch_metadata=batch)
    value.backward()
    if not monitoring:
        return value, hidden.grad, head.weight.grad
    accuracy, modelling = sources
    captured_rows = [chunk.shape[0] for chunk in accuracy._topk_chunks]
    accuracy.after_forward(state)
    modelling.batch_end(state)
    records = {
        record.name: (record.value, record.pending_stages)
        for record in modelling.drain()
    }
    for source in sources:
        source.close()
    return (
        value,
        hidden.grad,
        head.weight.grad,
        accuracy._counts,
        records,
        saved_logits,
        captured_rows,
    )


def _emulate_cuda_device(monkeypatch):
    # Exercise the actual loss entry point without substituting module calls,
    # hooks, storage or autograd. The fake kernel really mutates the logits.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(loss_module, "cuda_ce_stats_supported", lambda *args: True)
    monkeypatch.setattr(loss_module, "cuda_ce_supported", lambda *args: True)
    monkeypatch.setattr(loss_module, "prepare_cuda_ce", lambda: None)
    monkeypatch.setattr(loss_module, "prepare_cuda_ce_topk_lut", lambda *args: None)
    from torchtitan.ops import cuda_ce

    monkeypatch.setattr(cuda_ce, "bf16_modelling_stats_supported", lambda tensor: True)
    monkeypatch.setattr(cuda_ce, "bf16_modelling_stats", _reference_stats)


@pytest.mark.parametrize(
    "cap,route",
    [
        (0.0, "observe"),
        (30.0, "observe"),
        (30.0, "decline"),
        (0.0, "external"),
        (0.0, "weight_hook"),
        (0.0, "hidden_z"),
        (30.0, "hidden_z"),
    ],
)
def test_head_observation_matches_the_public_hooks(monkeypatch, cap, route):
    kwargs = dict(
        external_pre_hook=route == "external",
        weight_hook=route == "weight_hook",
        hidden_z_loss=route == "hidden_z",
    )
    reference = _run(cap, False, **kwargs)
    _emulate_cuda_device(monkeypatch)
    observed = []

    def fake(*args, **kwargs):
        observed.append(args[4])
        return None if route == "decline" else _simulate_cuda_ce(*args, **kwargs)

    monkeypatch.setattr(loss_module, "cuda_ce_with_stats", fake)
    result = _run(cap, True, **kwargs)
    native_hooks = (
        route in ("external", "weight_hook") or route == "hidden_z" and cap > 0.0
    )
    assert observed == ([] if native_hooks else [2, 2])
    assert result[-1] == ([4, 4] if native_hooks else [2, 2])
    for actual, expected in zip(result[:4], reference[:4]):
        torch.testing.assert_close(actual, expected)
    assert result[4].keys() == reference[4].keys()
    assert len(result[4]) == 12
    for name in result[4]:
        actual, pending = result[4][name]
        expected, expected_pending = reference[4][name]
        torch.testing.assert_close(actual, expected)
        assert pending == expected_pending
    if route in ("external", "weight_hook"):
        assert len(result[5]) == len(reference[5]) == 1
        torch.testing.assert_close(result[5][0], reference[5][0])


def test_unobserved_cuda_ce_keeps_the_stock_input_hidden_penalty(monkeypatch):
    reference = _run(0.0, False, hidden_z_loss=True, monitoring=False)
    without_hidden_z = _run(0.0, False, monitoring=False)
    assert not torch.equal(reference[1], without_hidden_z[1])
    _emulate_cuda_device(monkeypatch)
    consumed = []

    def fake(logits, labels, scales, cap):
        consumed.append(cap)
        losses, _, _, _ = _simulate_cuda_ce(
            logits, labels, scales, cap, 0, softcap_lut=None
        )
        return losses

    monkeypatch.setattr(loss_module, "cuda_ce", fake)
    result = _run(0.0, True, hidden_z_loss=True, monitoring=False)
    assert consumed == [0.0, 0.0]
    for actual, expected in zip(result, reference):
        torch.testing.assert_close(actual, expected)
