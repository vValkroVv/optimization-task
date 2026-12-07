"""GraphTrainer honors disabled compilation before entering tracing machinery."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.utils import make_loss_metadata
from torchtitan.config import load_raw_document
from torchtitan.config.build import prepare_document
from torchtitan.config.schema.experiments.graph_trainer.trainer import (
    GraphTrainerConfig,
)
from torchtitan.experiments.graph_trainer import trainer as graph_module
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
from torchtitan.trainer import Trainer


def _config():
    raw = load_raw_document("configs/experiments/graph_llama3_debug.yaml")
    config = prepare_document(raw).trainer_config
    assert isinstance(config, GraphTrainerConfig)
    return config


@pytest.mark.parametrize("mode", ["jit", "aot_fx_trace"])
def test_disabled_compilation_uses_base_forward_backward(monkeypatch, mode):
    config = _config()
    config.compile.enable = False
    config.compile.mode = mode
    config.compile.precompile_artifact_dir = "unused-artifact"
    trainer = GraphTrainer.__new__(GraphTrainer)
    trainer.config = config
    expected = torch.tensor(3.0)
    eager = Mock(return_value=expected)
    trace = Mock(side_effect=AssertionError("disabled compilation entered AOT"))
    monkeypatch.setattr(Trainer, "forward_backward_step", eager)
    monkeypatch.setattr(trainer, "_make_fx_forward_backward_step", trace)
    arguments = dict(
        input_dict={"tokens": torch.ones(2, dtype=torch.long)},
        labels=torch.zeros(2, dtype=torch.long),
    )
    assert trainer.forward_backward_step(**arguments) is expected
    eager.assert_called_once_with(**arguments)
    trace.assert_not_called()


def test_enabled_jit_still_uses_base_forward_backward(monkeypatch):
    config = _config()
    config.compile.enable = True
    config.compile.mode = "jit"
    trainer = GraphTrainer.__new__(GraphTrainer)
    trainer.config = config
    eager = Mock(return_value=torch.tensor(2.0))
    monkeypatch.setattr(Trainer, "forward_backward_step", eager)
    trainer.forward_backward_step(input_dict={}, labels=torch.tensor(0))
    eager.assert_called_once()


def test_enabled_aot_keeps_traced_dispatch(monkeypatch):
    config = _config()
    config.compile.enable = True
    trainer = GraphTrainer.__new__(GraphTrainer)
    trainer.config = config
    model = torch.nn.Linear(2, 2)
    trainer.model_parts = [model]
    labels = torch.tensor(0)
    processed = (torch.ones(2), labels, {}, {})
    trainer.post_dataloading_process = Mock(return_value=processed)
    trainer._emit_batch_prepared = Mock()
    trace = Mock(return_value=torch.tensor(4.0))
    trainer._make_fx_forward_backward_step = trace
    assert trainer.forward_backward_step(input_dict={}, labels=labels).item() == 4.0
    trainer._emit_batch_prepared.assert_called_once_with((processed,))
    trace.assert_called_once()
    assert trace.call_args.args[0] is model


@pytest.mark.parametrize("enabled", [False, True])
def test_pipeline_restriction_applies_only_to_enabled_aot(monkeypatch, enabled):
    config = _config()
    config.compile.enable = enabled
    config.profiler.trace_post_processor = lambda value: value

    def initialize_base(self, received):
        self.config = received
        self.parallel_dims = SimpleNamespace(pp_enabled=True)

    monkeypatch.setattr(Trainer, "__init__", initialize_base)
    monkeypatch.setattr(graph_module, "POST_INIT_HOOKS", {})
    expectation = (
        pytest.raises(ValueError, match="does not support Pipeline")
        if enabled
        else nullcontext()
    )
    with expectation:
        GraphTrainer(config)


def test_aot_trace_replay_preserves_language_loss_and_gradients():
    from torchtitan.components.loss import CrossEntropyLoss
    from torchtitan.experiments.graph_trainer.make_fx_tracer import (
        minimal_fx_tracer,
        run_traced,
    )

    torch.manual_seed(42)

    class Linear(torch.nn.Linear):
        def forward(self, inputs, *, batch_metadata=None):
            return super().forward(inputs)

    model = Linear(3, 5)
    loss_fn = CrossEntropyLoss.Config().build()
    inputs = torch.randn(2, 4, 3)
    labels = torch.tensor([[1, 2, -100, 3], [4, -100, -100, 0]])
    metadata = make_loss_metadata(labels)
    expected_loss = loss_fn(model(inputs), labels, batch_metadata=metadata)
    expected_grads = torch.autograd.grad(expected_loss, tuple(model.parameters()))
    step = graph_module.make_fwd_bwd_step(model, loss_fn)
    traced = minimal_fx_tracer(step, module=model)(
        inputs, labels, {}, {"batch_metadata": metadata}
    )
    outputs = run_traced(traced, module=model)(
        inputs, labels, {}, {"batch_metadata": metadata}
    )
    torch.testing.assert_close(outputs[0], expected_loss, rtol=0, atol=0)
    for actual, expected in zip(outputs[1:], expected_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
