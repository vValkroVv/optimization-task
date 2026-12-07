from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.unit_tests.callbacks.trainer_stub import make_trainer, snapshot
from torchtitan.callbacks.base import PreparedTokens
from torchtitan.callbacks.sources.trainer_source import TrainerSource
from torchtitan.components._lm_head_observation import select_head_observation
from torchtitan.components.loss import IGNORE_INDEX, MTPLoss
from torchtitan.distributed.pipeline_parallel import metadata_probe


def _setup(*, pattern="lm_head$", pp=1, cp=1, tp=1, labels=None):
    config = TrainerSource.Config(topk_accuracy=[1, 2], logits_module_pattern=pattern)
    model = nn.ModuleDict({"lm_head": nn.Identity(), "other_head": nn.Identity()})
    loss = MTPLoss(MTPLoss.Config(loss_weights=[0.1], use_cuda_ce=True))
    loss.set_lm_head(model["lm_head"])
    dims = SimpleNamespace(
        pp=pp, cp=cp, tp=tp, pp_enabled=pp > 1, get_optional_mesh=lambda _: None
    )
    trainer = make_trainer(loss_fn=loss, parallel_dims=dims, model_parts=[model])
    return (
        TrainerSource(config),
        model,
        snapshot(
            trainer,
            prepared_tokens=() if labels is None else (PreparedTokens(labels, None),),
        ),
    )


@pytest.mark.parametrize("pp", [1, 2])
def test_managed_accuracy_capture_preserves_native_hook_order_and_counts(pp):
    labels = torch.tensor([[2, IGNORE_INDEX, 0]])
    source, model, state = _setup(labels=labels, pp=pp)
    head = model["lm_head"]
    calls = []

    def before(module, inputs, output):
        calls.append(("before", len(source._topk_chunks)))
        return output.flip(-1)

    def after(module, inputs, output):
        calls.append(("after", len(source._topk_chunks)))

    logits = (
        torch.tensor(
            [
                [[9.0, 0.0, 1.0], [1.0, 0.0, 2.0], [8.0, 2.0, 3.0]],
                [[0.0, 9.0, 1.0], [1.0, 0.0, 2.0], [0.0, 8.0, 3.0]],
            ]
        )
        .unsqueeze(0)
        .transpose(1, 2)
    )  # [B, S, H, V]
    with ExitStack() as stack:
        stack.enter_context(head.register_forward_hook(before))
        stack.callback(source.close)
        source.fit_start(state)
        stack.enter_context(head.register_forward_hook(after))

        source.batch_start(state)
        head(logits)
        assert calls == [("before", 0), ("after", 0)]

        source.active = True
        source.batch_start(state)
        source.validation_start(state)
        head(logits)
        assert not source._topk_chunks
        source.validation_end(state)
        with metadata_probe(model):
            head(logits)
        assert not source._topk_chunks

        calls.clear()
        source.batch_prepared(state)
        for chunk in (logits[:, :1], logits[:, 1:]):
            head(chunk)
        assert calls == [("before", 0), ("after", 1), ("before", 1), ("after", 2)]
        source.after_forward(state)
        torch.testing.assert_close(source._counts, torch.tensor([1, 2, 2]))

        source.active = False
        source.batch_start(state)
        head(logits)
        assert not source._topk_chunks

        source.fit_start(state)
        source.active = True
        calls.clear()
        head(logits)
        assert calls == [("before", 0), ("after", 0)]
        assert len(source._topk_chunks) == 1
    assert not head._forward_hooks


@pytest.mark.parametrize("active", [False, True])
def test_vocab_parallel_selection_keeps_native_accuracy_hook(active):
    source, model, state = _setup(tp=2)
    head = model["lm_head"]
    try:
        source.fit_start(state)
        source.active = active
        compatible, observation = select_head_observation(
            head, native_topk=True, allow_modelling=False
        )
        assert compatible and observation is not None
        assert observation.native_topk is active
        assert not observation.active
        logits = torch.tensor([[[[1.0, 3.0, 2.0], [3.0, 1.0, 2.0]]]])
        with observation:
            head(logits)
        assert len(source._topk_chunks) == int(active)
        if active:
            torch.testing.assert_close(source._topk_chunks[0], torch.tensor([[[1, 2]]]))
    finally:
        source.close()


@pytest.mark.parametrize(
    "options",
    [
        {"pattern": "^other_head$"},
        {"pattern": "head$"},
        {"pp": 2},
        {"cp": 2},
        {"tp": 2},
    ],
)
def test_native_accuracy_keeps_configured_module_and_parallel_support(options):
    source, model, state = _setup(**options)
    try:
        source.fit_start(state)
        source.active = True
        source.batch_start(state)
        scores = torch.tensor([[[1.0, 2.0, 0.0]]])
        for head in model.values():
            head(scores)
        assert len(source._topk_chunks) == (
            2 if options.get("pattern") == "head$" else 1
        )
        for chunk in source._topk_chunks:
            torch.testing.assert_close(chunk, torch.tensor([[[1, 0]]]))
    finally:
        source.close()
    assert all(not head._forward_hooks for head in model.values())
