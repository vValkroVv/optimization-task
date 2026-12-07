"""Native CPU SFT schedule plumbing and exception-safe target lifetime."""

from copy import deepcopy
import random
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.pipelining import ScheduleGPipe

from tests.unit_tests.sft_validation_helpers import _validator
from types import SimpleNamespace
from torchtitan.models.common.attention import AttentionMaskKind, MaskType
from torchtitan.components.batch import (
    prepare_decoder_batch,
    prepare_pipeline_inputs,
    split_pipeline_batch,
)
from torchtitan.components.loss import ChunkedCELoss, CrossEntropyLoss, MTPLoss
from torchtitan.config.schema.datasets.streaming.text.dataloader import (
    StreamingTextDataLoaderConfig,
)
from torchtitan.distributed.pipeline_parallel import (
    MetadataSilentStage,
    _schedule_with_batch_metadata,
)


class _TokenModel(torch.nn.Module):
    def __init__(self, kind="ce"):
        super().__init__()
        self.kind = kind
        self.embedding = torch.nn.Embedding(8, 5)
        self.lm_head = torch.nn.Linear(5, 5, bias=False)
        self.future = torch.nn.Linear(5, 5, bias=False) if kind == "mtp" else None
        self._num_mtp_heads = int(self.future is not None)
        self._needs_token_labels_mask = False
        self._needs_mtp_horizons = False
        self.attention_config = SimpleNamespace(
            mask_type=MaskType.CAUSAL, attention_mask_kind=AttentionMaskKind.NONE
        )

    def forward(self, tokens, **kwargs):
        hidden = self.embedding(tokens)
        if self.kind == "ce":
            return self.lm_head(hidden)
        if self.future is not None and self.training:
            return torch.stack([hidden, self.future(hidden)])
        return hidden


def _row_loss(model, tokens, labels, counts):
    hidden = model.embedding(tokens)
    heads = [hidden]
    if model.future is not None and model.training:
        heads.append(model.future(hidden))
    total = torch.tensor(0.0)
    for index, head in enumerate(heads):
        targets = labels
        row_counts = counts
        if index:
            targets = torch.cat(
                [labels[:, 1:], torch.full_like(labels[:, :1], -100)], dim=1
            )
            targets[:, -(index + 1) :] = -100
            row_counts = (targets != -100).sum(-1)
        logits = model.lm_head(head).float()
        ce = F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), reduction="none"
        ).view_as(targets)
        z = logits.logsumexp(-1).square().masked_fill(targets == -100, 0)
        total = (
            total
            + (0.25 if index else 1.0)
            * ((ce + 0.2 * z).sum(-1) / row_counts.clamp_min(1)).sum()
        )
    return total


@pytest.mark.parametrize("kind", ["ce", "chunked", "mtp"])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_native_sft_train_eval_train_matches_reference_after_optimizer(
    tmp_path, empty, fail, kind
):
    """One native CPU stage tests scheduling, not multi-rank PP transport."""
    dist.init_process_group(
        "gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'rdzv'}"
    )
    try:
        torch.manual_seed(91)
        model = _TokenModel(kind)
        reference = deepcopy(model)
        tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
        labels = torch.tensor([[1, 2, -100], [-100, -100, -100]])
        if empty:
            labels.fill_(-100)
        counts = torch.tensor([3, 0])
        input_dict = {
            "input": tokens,
            "pre_shift_target_counts": counts,
            "token_mask": torch.ones_like(tokens, dtype=torch.bool),
            "token_labels_mask": torch.tensor(
                [[True, True, True], [False, False, False]]
            ),
        }
        loss = {
            "ce": CrossEntropyLoss.Config(z_loss_eps=0.2),
            "chunked": ChunkedCELoss.Config(num_chunks=2, z_loss_eps=0.2),
            "mtp": MTPLoss.Config(num_chunks=2, z_loss_eps=0.2, loss_weights=[0.25]),
        }[kind].build()
        if kind != "ce":
            loss.set_lm_head(model.lm_head)
        stage = MetadataSilentStage(model, 0, 1, torch.device("cpu"))
        schedule = _schedule_with_batch_metadata(ScheduleGPipe, loss)(
            stage, n_microbatches=2, loss_fn=loss, scale_grads=False
        )
        validator = _validator([(input_dict, labels)])
        validator.parallel_dims.pp_enabled = True
        validator.loss_fn = validator._builtin_loss = loss
        validator.seq_len, validator.local_batch_size = 3, 2
        validator.pp_schedule = schedule
        validator.pp_has_first_stage = validator.pp_has_last_stage = True
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.5)
        reference_optimizer = torch.optim.SGD(
            reference.parameters(), lr=0.1, momentum=0.5
        )
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            reference_optimizer.zero_grad(set_to_none=True)
            loss.reset_components()
            loss.execution_scale = 1 / schedule._n_microbatches
            batches = split_pipeline_batch(
                input_dict,
                labels,
                batch_size=validator.local_batch_size,
                num_microbatches=schedule._n_microbatches,
            )
            prepared = [
                prepare_decoder_batch(
                    data,
                    target,
                    [model],
                    parallel_dims=validator.parallel_dims,
                    parallelism=validator.parallelism,
                    needs_hidden_z_weights=False,
                    needs_final_hidden_z_weights=False,
                    sft_mode=True,
                )
                for data, target in batches
            ]
            arg_mbs, kwarg_mbs = prepare_pipeline_inputs(prepared, has_first_stage=True)
            losses = []
            schedule.step(
                arg_mbs=arg_mbs,
                kwarg_mbs=kwarg_mbs,
                target_mbs=[target for _, target, _, _ in prepared],
                losses=losses,
                loss_kwargs={},
                return_outputs=False,
            )
            expected = _row_loss(reference, tokens, labels, counts) / 2
            expected.backward()
            torch.testing.assert_close(torch.stack(losses).sum(), expected)
            for actual, wanted in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(actual.grad, wanted.grad)
            optimizer.step()
            reference_optimizer.step()
            for actual, wanted in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(actual, wanted)
            if step:
                break
            before_parameters = [p.detach().clone() for p in model.parameters()]
            before_optimizer = deepcopy(optimizer.state_dict())
            rng = torch.get_rng_state()
            original_hook = schedule._compute_loss
            calls = loss._calls
            if fail:

                def raising(*args, **kwargs):
                    original_hook(*args, **kwargs)
                    raise RuntimeError("evaluation failed")

                schedule._compute_loss = raising
            try:
                with patch("torchtitan.components.validate.utils.device_type", "cpu"):
                    if fail:
                        with pytest.raises(RuntimeError, match="evaluation failed"):
                            validator.validate([model], 7)
                    else:
                        validator.validate([model], 7)
                        actual = (
                            validator.metrics_processor.log_validation.call_args.kwargs[
                                "loss"
                            ]
                        )
                        reference.eval()
                        torch.testing.assert_close(
                            torch.tensor(actual),
                            _row_loss(reference, tokens, labels, counts) / 2,
                        )
                        reference.train()
            finally:
                schedule._compute_loss = original_hook
            assert not loss._in_metadata_probe
            assert loss._calls is calls
            assert model.training
            torch.testing.assert_close(torch.get_rng_state(), rng)
            for actual, wanted in zip(model.parameters(), before_parameters):
                torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
            assert (
                optimizer.state_dict()["param_groups"]
                == before_optimizer["param_groups"]
            )
            for key, state in optimizer.state_dict()["state"].items():
                for name, value in state.items():
                    torch.testing.assert_close(
                        value, before_optimizer["state"][key][name], rtol=0, atol=0
                    )
    finally:
        dist.destroy_process_group()


def _training_boundary():
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    from torchtitan.trainer import Trainer

    trainer = Trainer.__new__(Trainer)
    trainer.loss_fn = CrossEntropyLoss.Config().build()
    trainer._emit_batch_prepared = Mock()
    trainer.model_parts = [torch.nn.Identity()]
    trainer.parallel_dims = SimpleNamespace(
        pp_enabled=True, dp_enabled=False, cp_enabled=False
    )
    trainer.config = SimpleNamespace(
        dataloader=StreamingTextDataLoaderConfig(sft_mode=True),
        training=SimpleNamespace(local_batch_size=2, seq_len=3),
    )
    trainer.aux_loss = SimpleNamespace(
        set_execution_scale=Mock(),
        keep_microbatches=Mock(),
    )
    trainer.gradient_accumulation_steps = 2
    trainer.pp_has_first_stage = trainer.pp_has_last_stage = True
    trainer.train_context = nullcontext
    trainer.device = torch.device("cpu")
    trainer.pp_schedule = SimpleNamespace(
        step=Mock(side_effect=RuntimeError("step failed")), _n_microbatches=2
    )
    from torchtitan.protocols.batch import BatchMetadata

    trainer.post_dataloading_process = lambda inputs, labels: (
        inputs.get("input"),
        labels,
        {},
        {"batch_metadata": BatchMetadata(token_mask=inputs["token_mask"])},
    )
    return trainer


def test_train_schedule_failure_disarms_target_storage_and_uses_execution_scale():
    trainer = _training_boundary()
    labels = torch.tensor([[1, -100, -100], [2, 3, 4]])
    with pytest.raises(RuntimeError, match="step failed"):
        trainer.forward_backward_step(
            input_dict={
                "input": torch.ones_like(labels),
                "token_mask": torch.ones_like(labels, dtype=torch.bool),
                "token_labels_mask": torch.tensor(
                    [[True, True, False], [True, True, True]]
                ),
            },
            labels=labels,
        )
    call = trainer.pp_schedule.step.call_args.kwargs
    assert not call.get("loss_kwargs")
    trainer.aux_loss.set_execution_scale.assert_called_once_with(0.25)
    assert call["return_outputs"] is False


@pytest.mark.parametrize("shape", [(2, 2), (1, 3)])
@pytest.mark.parametrize("boundary", ["training", "validation"])
def test_actual_pipeline_boundary_rejects_callback_width_or_partial_batch(
    tmp_path, request, shape, boundary
):
    if boundary == "validation":
        dist.init_process_group(
            "gloo",
            rank=0,
            world_size=1,
            init_method=f"file://{tmp_path / 'rdzv'}",
        )
        request.addfinalizer(dist.destroy_process_group)

    labels = torch.ones(shape, dtype=torch.int64)
    if boundary == "training":
        owner = _training_boundary()

        def invoke():
            return owner.forward_backward_step(
                input_dict={
                    "input": labels.clone(),
                    "token_mask": torch.ones_like(labels, dtype=torch.bool),
                    "token_labels_mask": torch.ones_like(labels, dtype=torch.bool),
                },
                labels=labels,
            )
    else:
        from types import SimpleNamespace
        from unittest.mock import Mock

        owner = _validator(
            [
                (
                    {
                        "input": labels.clone(),
                        "token_mask": torch.ones_like(labels, dtype=torch.bool),
                        "token_labels_mask": torch.ones_like(labels, dtype=torch.bool),
                    },
                    labels,
                )
            ]
        )
        owner.parallel_dims.pp_enabled = True
        owner.loss_fn = owner._builtin_loss = CrossEntropyLoss.Config().build()
        owner.seq_len, owner.local_batch_size = 3, 2
        owner.pp_schedule = SimpleNamespace(eval=Mock())

        def invoke():
            return owner.validate([_TokenModel()], 7)

    with patch("torchtitan.components.validate.utils.device_type", "cpu"):
        with pytest.raises(
            ValueError, match=f"SFT pipeline {boundary} requires fixed full batch shape"
        ):
            invoke()
    schedule_call = (
        owner.pp_schedule.step if boundary == "training" else owner.pp_schedule.eval
    )
    schedule_call.assert_not_called()


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("lazy_tracker", [False, True])
def test_actual_validator_restores_nondefault_auxiliary_bindings(fail, lazy_tracker):
    """Exercise borrowing through Validator, including lazy auxiliary rewiring."""
    from torchtitan.components.aux_loss import AuxLossTracker
    from torchtitan.distributed import ParallelDims
    from torchtitan.models.common.regularization import declare_aux_loss

    device = torch.device("cpu")
    incoming_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        model = _TokenModel("chunked")
        model.embedding.eval()
        declare_aux_loss(
            model,
            "final_hidden_z_loss",
            "hidden_z_loss",
            "router_z_loss",
            "router_aux_loss",
        )
        labels = torch.tensor([[1, 2, -100], [3, -100, -100]])
        tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
        counts = torch.tensor([3, 2])
        validator = _validator(
            [
                (
                    {
                        "input": tokens,
                        "pre_shift_target_counts": counts,
                        "token_mask": torch.ones_like(tokens, dtype=torch.bool),
                        "token_labels_mask": torch.tensor(
                            [[True, True, True], [True, True, False]]
                        ),
                    },
                    labels,
                )
            ]
        )
        loss = ChunkedCELoss.Config(num_chunks=2).build()
        loss.set_lm_head(model.lm_head)
        validator.loss_fn = validator._builtin_loss = loss
        dims = ParallelDims(
            dp_replicate=1, dp_shard=1, cp=1, tp=1, pp=1, ep=1, world_size=1
        )
        validator.parallel_dims = dims
        tracker = AuxLossTracker(
            [model], parallel_dims=dims, device=device, loss_fn=loss
        )
        state = tracker._states[0]
        state_tensors = [
            state.execution_scale,
            state.execution_scale,
            state.totals,
        ]
        for index, value in enumerate(state_tensors):
            value.fill_(index + 0.37)
        saved_tensors = [value.clone() for value in state_tensors]
        pending = torch.tensor(0.75, requires_grad=True)
        model.final_hidden_z_loss_value = pending
        provider = loss._final_hidden_z_loss_provider
        totals = model.aux_loss_totals
        bindings = {
            name: value
            for name, value in vars(model).items()
            if name.startswith("aux_loss_scale")
        }
        total_bindings = totals.copy()
        validator.aux_loss = None if lazy_tracker else tracker
        original_forward = model.forward

        def validating_forward(value, **kwargs):
            random.random()
            np.random.rand()
            torch.rand(7)
            output = original_forward(value, **kwargs)
            model.final_hidden_z_loss_value = output.float().square().mean()
            if fail:
                raise RuntimeError("stateful validation failed")
            return output

        flags = [module.training for module in model.modules()]
        calls, outputs, committed = (
            loss._calls,
            loss._call_outputs,
            loss._committed_calls,
        )
        with patch.object(model, "forward", side_effect=validating_forward):
            with patch("torchtitan.components.validate.utils.device_type", "cpu"):
                if fail:
                    with pytest.raises(
                        RuntimeError, match="stateful validation failed"
                    ):
                        validator.validate([model], 7)
                else:
                    validator.validate([model], 7)
        assert validator.aux_loss is (None if lazy_tracker else tracker)
        assert [module.training for module in model.modules()] == flags
        assert model.final_hidden_z_loss_value is pending
        assert loss._final_hidden_z_loss_provider is provider
        assert loss.lm_head is model.lm_head
        assert loss._calls is calls and loss._call_outputs is outputs
        assert loss._committed_calls == committed
        assert model.aux_loss_totals is totals
        assert totals.keys() == total_bindings.keys()
        for name, value in total_bindings.items():
            assert totals[name] is value
        for name, value in bindings.items():
            assert getattr(model, name) is value
        for value, saved in zip(state_tensors, saved_tensors):
            torch.testing.assert_close(value, saved, rtol=0, atol=0)
    finally:
        random.setstate(incoming_rng[0])
        np.random.set_state(incoming_rng[1])
        torch.set_rng_state(incoming_rng[2])


@pytest.mark.parametrize(
    "first_stage,last_stage",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_train_metadata_pipeline_uses_shared_input_assembly(
    monkeypatch, first_stage, last_stage
):
    from tests.unit_tests.test_sft_final_window_counts import _batch, _trainer
    from torchtitan.components.batch import prepare_pipeline_inputs
    import torchtitan.trainer as trainer_module

    trainer = _trainer(pipeline=True)
    data, labels = _batch("seam")
    data = {
        name: value.repeat(4, *([1] * (value.ndim - 1))) for name, value in data.items()
    }
    labels = labels.repeat(4, 1)
    trainer.pp_has_first_stage = first_stage
    trainer.pp_has_last_stage = last_stage
    trainer.aux_loss.keep_microbatches = lambda losses: None
    schedule_call = {}

    def schedule_step(**kwargs):
        schedule_call.update(kwargs)
        if last_stage:
            kwargs["losses"].extend(torch.zeros(()) for _ in kwargs["target_mbs"])

    trainer.pp_schedule.step = schedule_step
    helper_calls = []

    def record_helper(prepared, *, has_first_stage):
        result = prepare_pipeline_inputs(prepared, has_first_stage=has_first_stage)
        helper_calls.append((prepared, result, has_first_stage))
        return result

    monkeypatch.setattr(trainer_module, "prepare_pipeline_inputs", record_helper)
    trainer.forward_backward_step(
        input_dict=data,
        labels=labels,
    )

    assert len(helper_calls) == 1
    prepared, (arg_mbs, kwarg_mbs), used_first_stage = helper_calls[0]
    assert used_first_stage is first_stage
    assert schedule_call["arg_mbs"] is arg_mbs
    assert schedule_call["kwarg_mbs"] is kwarg_mbs
    assert len(arg_mbs) == len(kwarg_mbs) == len(prepared) == 2
    for index, item in enumerate(prepared):
        if first_stage:
            assert len(arg_mbs[index]) == 1
            assert arg_mbs[index][0] is item[0]
            assert kwarg_mbs[index] is not item[2]
        else:
            assert arg_mbs[index] == ()
            assert kwarg_mbs[index] is item[3]
        assert kwarg_mbs[index]["batch_metadata"] is item[3]["batch_metadata"]
    if last_stage:
        assert len(schedule_call["target_mbs"]) == len(prepared)
        assert all(
            actual is item[1]
            for actual, item in zip(schedule_call["target_mbs"], prepared, strict=True)
        )
    else:
        assert schedule_call["target_mbs"] is None
        assert schedule_call["losses"] is None


@pytest.mark.parametrize(
    "first_stage,last_stage",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_validator_metadata_pipeline_uses_shared_input_assembly(
    monkeypatch, first_stage, last_stage
):
    from types import SimpleNamespace

    from tests.unit_tests.test_sft_final_window_counts import _batch, _trainer
    from tests.unit_tests.sft_validation_helpers import _validator
    from torchtitan.components.batch import prepare_pipeline_inputs
    import torchtitan.components.validate as validate_module

    trainer = _trainer(pipeline=True)
    data, labels = _batch("seam")
    data = {
        name: value.repeat(4, *([1] * (value.ndim - 1))) for name, value in data.items()
    }
    labels = labels.repeat(4, 1)
    validator = _validator([(data, labels)])
    validator.parallel_dims.pp_enabled = True
    validator.seq_len, validator.local_batch_size = 4, 4
    validator.pp_has_first_stage = first_stage
    validator.pp_has_last_stage = last_stage
    schedule_call = {}

    def schedule_eval(**kwargs):
        schedule_call.update(kwargs)
        if last_stage:
            kwargs["losses"].extend(torch.zeros(()) for _ in kwargs["target_mbs"])

    validator.pp_schedule = SimpleNamespace(_n_microbatches=2, eval=schedule_eval)
    helper_calls = []

    def record_helper(prepared, *, has_first_stage):
        result = prepare_pipeline_inputs(prepared, has_first_stage=has_first_stage)
        helper_calls.append((prepared, result, has_first_stage))
        return result

    monkeypatch.setattr(validate_module, "prepare_pipeline_inputs", record_helper)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    with patch("torchtitan.components.validate.utils.device_type", "cpu"):
        validator.validate([trainer.model_parts[0]], 7)

    assert len(helper_calls) == 1
    prepared, (arg_mbs, kwarg_mbs), used_first_stage = helper_calls[0]
    assert used_first_stage is first_stage
    assert schedule_call["arg_mbs"] is arg_mbs
    assert schedule_call["kwarg_mbs"] is kwarg_mbs
    assert len(arg_mbs) == len(kwarg_mbs) == len(prepared) == 2
    for index, item in enumerate(prepared):
        if first_stage:
            assert len(arg_mbs[index]) == 1
            assert arg_mbs[index][0] is item[0]
            assert kwarg_mbs[index] is not item[2]
        else:
            assert arg_mbs[index] == ()
            assert kwarg_mbs[index] is item[3]
        assert kwarg_mbs[index]["batch_metadata"] is item[3]["batch_metadata"]
    if last_stage:
        assert len(schedule_call["target_mbs"]) == len(prepared)
        assert all(
            actual is item[1]
            for actual, item in zip(schedule_call["target_mbs"], prepared, strict=True)
        )
    else:
        assert schedule_call["target_mbs"] is None
        assert schedule_call["losses"] is None
