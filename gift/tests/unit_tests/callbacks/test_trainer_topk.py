from types import SimpleNamespace

import pytest
import torch
from torch import nn

from torchtitan.callbacks.base import Event, MutableState, ObserverState
from torchtitan.callbacks.sources.trainer_source import HeadTopKHook, TrainerSource
from torchtitan.components.loss import IGNORE_INDEX, MTPLoss
from torchtitan.distributed.pipeline_parallel import metadata_probe


def _setup(*, pattern="lm_head$", use_cuda_ce=True, pp=1, cp=1, tp=1):
    source = TrainerSource(
        TrainerSource.Config(topk_accuracy=[1, 2], logits_module_pattern=pattern)
    )
    model = nn.ModuleDict({"lm_head": nn.Identity(), "other_head": nn.Identity()})
    loss = MTPLoss(MTPLoss.Config(loss_weights=[0.1], use_cuda_ce=use_cuda_ce))
    loss.set_lm_head(model["lm_head"])
    trainer = SimpleNamespace(
        loss_fn=loss,
        step=9,
        model_parts=[model],
        parallel_dims=SimpleNamespace(
            pp=pp, cp=cp, tp=tp, pp_enabled=pp > 1, get_optional_mesh=lambda _: None
        ),
        device=torch.device("cpu"),
        config=None,
        checkpointer=SimpleNamespace(last_saved_path=None),
        ntokens_seen=0,
        gradient_accumulation_steps=1,
        optimizers=SimpleNamespace(optimizers=()),
        metrics_processor=SimpleNamespace(log_extra_metrics=lambda *_: None),
    )
    return source, model, trainer


def _state(trainer, event, **fields):
    return ObserverState.from_mutable(
        MutableState(trainer=trainer, event=event, **fields)
    )


def test_managed_accuracy_capture_preserves_native_hook_order_and_counts():
    source, model, trainer = _setup()
    head = model["lm_head"]
    calls = []

    def before(module, inputs, output):
        calls.append(("before", len(source._topk_chunks)))
        return output.flip(-1)

    def after(module, inputs, output):
        calls.append(("after", len(source._topk_chunks)))

    before_handle = head.register_forward_hook(before)
    after_handle = None
    labels = torch.tensor([[2, IGNORE_INDEX, 0]])
    packed_labels = torch.stack((labels, torch.arange(3)[None, :]), dim=1)
    logits = torch.tensor(
        [
            [[9.0, 0.0, 1.0], [1.0, 0.0, 2.0], [8.0, 2.0, 3.0]],
            [[0.0, 9.0, 1.0], [1.0, 0.0, 2.0], [0.0, 8.0, 3.0]],
        ]
    )
    try:
        source.fit_start(_state(trainer, Event.fit_start))
        capture = next(
            hook for hook in head._forward_hooks.values() if type(hook) is HeadTopKHook
        )
        assert capture.k == 2
        after_handle = head.register_forward_hook(after)
        assert tuple(head._forward_hooks.values()) == (before, capture, after)

        source.batch_start(_state(trainer, Event.batch_start))
        head(logits)
        assert not capture.should_capture()
        assert calls == [("before", 0), ("after", 0)]

        trainer.step = 10
        source.active = True
        source.batch_start(_state(trainer, Event.batch_start))
        assert capture.should_capture()
        source.validation_start(_state(trainer, Event.validation_start))
        head(logits)
        assert not capture.should_capture()
        assert not source._topk_chunks
        source.validation_end(_state(trainer, Event.validation_end))
        assert capture.should_capture()
        with metadata_probe(model):
            head(logits)
        assert not source._topk_chunks

        calls.clear()
        for chunk in (logits[:, :1], logits[:, 1:]):
            head(chunk)
        assert calls == [("before", 0), ("after", 1), ("before", 1), ("after", 2)]
        state = _state(trainer, Event.after_forward, labels=packed_labels)
        source.after_forward(state)
        expected = torch.tensor([1.0, 2.0, 2.0])
        torch.testing.assert_close(source._counts, expected)

        # Exercise the loss-to-monitor handoff with compact main-head IDs.
        # Simulate the per-call suppression scope on CPU.
        for chunk in (logits[:, :1], logits[:, 1:]):
            with capture.defer():
                output = head(chunk)
            capture.emit(output[:1].topk(capture.k, dim=-1).indices)
        assert len(source._topk_chunks) == 2
        source.after_forward(state)
        torch.testing.assert_close(source._counts, 2 * expected)

        trainer.step = 11
        source.active = False
        source.batch_start(_state(trainer, Event.batch_start))
        assert not capture.should_capture()
        head(logits)
        assert not source._topk_chunks

        source.fit_start(_state(trainer, Event.fit_start))
        replacement = next(
            hook for hook in head._forward_hooks.values() if type(hook) is HeadTopKHook
        )
        assert replacement is not capture
        assert tuple(head._forward_hooks.values()) == (before, after, replacement)
    finally:
        source.close()
        before_handle.remove()
        if after_handle is not None:
            after_handle.remove()
    assert not head._forward_hooks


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
def test_non_head_or_sharded_patterns_keep_native_accuracy(options):
    source, model, trainer = _setup(**options)
    try:
        source.fit_start(_state(trainer, Event.fit_start))
        source.active = True
        source.batch_start(_state(trainer, Event.batch_start))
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
