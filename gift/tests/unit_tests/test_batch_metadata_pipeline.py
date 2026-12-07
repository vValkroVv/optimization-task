"""Native schedules keep explicit context with its original-row microbatch."""

from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.pipelining import ScheduleGPipe, ScheduleInterleaved1F1B

from tests.unit_tests.test_batch_metadata import (
    _collate,
    _prepare,
    _samples,
    _targets,
)
from tests.unit_tests.batch_metadata_pipeline_worker import run as _spawn_rank
from torchtitan.components.batch import split_pipeline_batch
from torchtitan.components.loss import ChunkedCELoss, CrossEntropyLoss, MTPLoss
from torchtitan.distributed.pipeline_parallel import (
    MetadataSilentStage,
    _schedule_with_batch_metadata,
)
from torchtitan.protocols.batch import BatchMetadata


class _Recorder(CrossEntropyLoss):
    def __init__(self):
        super().__init__(CrossEntropyLoss.Config())
        self.contexts = []

    def __call__(self, pred, labels, *args, batch_metadata=None, **kwargs):
        self.contexts.append(batch_metadata)
        return super().__call__(
            pred, labels, *args, batch_metadata=batch_metadata, **kwargs
        )


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_native_loss_bookkeeping_uses_executing_microbatch_index(order):
    targets = [torch.arange(8).unsqueeze(0), torch.arange(1, 9).unsqueeze(0)]
    contexts = [
        BatchMetadata(ce_weights=torch.full_like(target, 1 / 8, dtype=torch.float32))
        for target in targets
    ]
    loss = _Recorder()
    schedule_type = _schedule_with_batch_metadata(ScheduleInterleaved1F1B, loss)
    schedule = schedule_type.__new__(schedule_type)
    schedule._model_kwargs_for_loss = [
        {"batch_metadata": metadata, "attention_masks": None} for metadata in contexts
    ]
    schedule._loss_kwarg_mbs = None
    schedule._n_microbatches = 2
    schedule._internal_losses = []
    schedule._loss_fn = loss
    for mb_index in order:
        schedule._maybe_compute_loss(
            SimpleNamespace(is_last=True),
            torch.randn(1, 8, 11, requires_grad=True),
            targets,
            mb_index,
            {},
        )
    assert all(actual is contexts[index] for actual, index in zip(loss.contexts, order))


@pytest.mark.parametrize("method", ["step", "eval"])
def test_schedule_exception_releases_context_without_touching_loss_owner(method):
    class FailingSchedule:
        def step(self, *args, kwarg_mbs=None, **kwargs):
            assert self._model_kwargs_for_loss is kwarg_mbs
            raise RuntimeError("schedule failed")

        eval = step

    loss = _Recorder()
    schedule = _schedule_with_batch_metadata(FailingSchedule, loss)()
    context = BatchMetadata()
    with pytest.raises(RuntimeError, match="schedule failed"):
        getattr(schedule, method)(kwarg_mbs=[{"batch_metadata": context}])
    assert schedule._model_kwargs_for_loss is None
    assert not hasattr(loss, "batch_metadata")


class _TokenStage(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(11, 4)
        self.lm_head = torch.nn.Linear(4, 11, bias=False)
        self.contexts = []

    def forward(self, tokens, *, batch_metadata, attention_masks, mtp_batch=None):
        self.contexts.append(batch_metadata)
        return self.embedding(tokens)


@pytest.mark.parametrize("exception", [False, True])
def test_real_native_schedule_probe_train_eval_train_context_lifetime(
    tmp_path, exception
):
    torch.manual_seed(614)
    dist.init_process_group(
        "gloo",
        rank=0,
        world_size=1,
        init_method=f"file://{tmp_path / 'rdzv'}",
        timeout=timedelta(seconds=30),
    )
    try:
        inputs, labels = _collate(_samples()[:2])
        pieces = [
            _prepare(data, target)
            for data, target in split_pipeline_batch(
                inputs, labels, batch_size=2, num_microbatches=2
            )
        ]
        model = _TokenStage()
        reference = deepcopy(model)
        loss = ChunkedCELoss.Config(num_chunks=2, z_loss_eps=0.031).build()
        loss.set_lm_head(model.lm_head)
        reference_loss = deepcopy(loss)
        reference_loss.set_lm_head(reference.lm_head)
        schedule_type = _schedule_with_batch_metadata(ScheduleGPipe, loss)
        stage = MetadataSilentStage(model, 0, 1, torch.device("cpu"))
        schedule = schedule_type(
            stage, n_microbatches=2, loss_fn=loss, scale_grads=False
        )
        kwargs = dict(
            arg_mbs=[(item[0],) for item in pieces],
            kwarg_mbs=[item[3] for item in pieces],
            target_mbs=[item[1] for item in pieces],
            return_outputs=False,
            loss_kwargs={},
        )
        for iteration in range(2):
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            values = []
            schedule.step(**kwargs, losses=values)
            expected = sum(
                reference_loss(
                    reference(item[0], **item[3]),
                    item[1],
                    batch_metadata=item[3]["batch_metadata"],
                )
                for item in pieces
            )
            expected.backward()
            torch.testing.assert_close(sum(values), expected, rtol=0, atol=0)
            for actual, wanted in zip(
                model.parameters(), reference.parameters(), strict=True
            ):
                torch.testing.assert_close(actual.grad, wanted.grad, rtol=0, atol=0)
            assert schedule._model_kwargs_for_loss is None
            if iteration:
                break
            before = [parameter.grad.clone() for parameter in model.parameters()]
            original = schedule._compute_loss

            def fail_after_loss(*args, **call_kwargs):
                original(*args, **call_kwargs)
                raise RuntimeError("evaluation failed")

            if exception:
                schedule._compute_loss = fail_after_loss
            eval_kwargs = {
                name: value
                for name, value in kwargs.items()
                if name not in ("return_outputs", "loss_kwargs")
            }
            try:
                with torch.no_grad():
                    if exception:
                        with pytest.raises(RuntimeError, match="evaluation failed"):
                            schedule.eval(**eval_kwargs, losses=[])
                    else:
                        schedule.eval(**eval_kwargs, losses=[])
            finally:
                schedule._compute_loss = original
            assert schedule._model_kwargs_for_loss is None
            assert not loss._in_metadata_probe
            for parameter, gradient in zip(model.parameters(), before, strict=True):
                torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)
        actual = [context for context in model.contexts if context is not None]
        assert actual
        for context in actual:
            assert any(context is item[3]["batch_metadata"] for item in pieces)
    finally:
        dist.destroy_process_group()


class _LastStage(torch.nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.projection = torch.nn.Linear(4, 4)
        self.head = torch.nn.Linear(4, 11, bias=False)

    def forward(self, hidden, **kwargs):
        hidden = self.projection(hidden).tanh()
        if self.kind == "mtp" and self.training:
            return torch.stack([hidden, hidden * 0.7, hidden * 1.2])
        return self.head(hidden) if self.kind == "ce" else hidden


def _two_stage_metadata(rank, rendezvous, kind, cp_degree):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2 * cp_degree,
        init_method=f"file://{rendezvous}",
        timeout=timedelta(seconds=45),
    )
    try:
        mesh = init_device_mesh("cpu", (2, cp_degree), mesh_dim_names=("pp", "cp"))
        pp_rank = mesh["pp"].get_local_rank()
        cp_mesh = mesh["cp"] if cp_degree > 1 else None

        def sum_cp(tensor):
            if cp_mesh is not None:
                tensor = tensor.detach().clone()
                dist.all_reduce(tensor, group=cp_mesh.get_group())
            return tensor

        torch.manual_seed(912)
        first, last = _TokenStage(), _LastStage(kind)
        # The unused first-stage LM head must not enter gradient comparisons.
        first.lm_head = None
        reference_first, reference_last = deepcopy(first), deepcopy(last)
        inputs, labels = _collate(_samples()[:2])
        pieces = [
            _prepare(data, target, heads=2 if kind == "mtp" else 0, cp_mesh=cp_mesh)
            for data, target in split_pipeline_batch(
                inputs, labels, batch_size=2, num_microbatches=2
            )
        ]
        module = first if pp_rank == 0 else last
        reference = reference_first if pp_rank == 0 else reference_last
        loss = {
            "ce": CrossEntropyLoss.Config(z_loss_eps=0.031),
            "chunked": ChunkedCELoss.Config(num_chunks=2, z_loss_eps=0.031),
            "mtp": MTPLoss.Config(
                num_chunks=2, z_loss_eps=0.031, loss_weights=[0.2, 0.7]
            ),
        }[kind].build()
        if kind != "ce" and pp_rank == 1:
            loss.set_lm_head(last.head)
        loss.execution_scale = 0.5
        stage = MetadataSilentStage(
            module, pp_rank, 2, torch.device("cpu"), group=mesh["pp"].get_group()
        )
        schedule = _schedule_with_batch_metadata(ScheduleGPipe, loss)(
            stage, n_microbatches=2, loss_fn=loss, scale_grads=False
        )
        call_kwargs = dict(
            arg_mbs=[(item[0],) if pp_rank == 0 else () for item in pieces],
            kwarg_mbs=[item[3] for item in pieces],
            target_mbs=[item[1] for item in pieces] if pp_rank == 1 else None,
        )

        def oracle(training):
            expected = torch.tensor(0.0)
            all_targets = [
                _targets(_samples()[:2], head, labels.shape)
                for head in range(3 if kind == "mtp" and training else 1)
            ]
            for row, tokens in enumerate(inputs["input"].split(1)):
                hidden = reference_last.projection(
                    reference_first.embedding(tokens)
                ).tanh()
                for head_index, scale in enumerate([1.0, 0.7, 1.2][: len(all_targets)]):
                    targets = all_targets[head_index][row : row + 1]
                    logits = reference_last.head(hidden * scale)
                    ce = torch.nn.functional.cross_entropy(
                        logits.flatten(0, 1),
                        targets.flatten(),
                        ignore_index=-100,
                        reduction="none",
                    ).view_as(targets)
                    z = logits.logsumexp(-1).square().masked_fill(targets == -100, 0)
                    counts = (
                        (targets != -100).sum(-1)
                        if head_index
                        else inputs["pre_shift_target_counts"][row : row + 1]
                    )
                    expected += (
                        [1.0, 0.2, 0.7][head_index]
                        * ((ce + 0.031 * z).sum(-1) / counts.clamp_min(1)).sum()
                        / 2
                    )
            return expected

        for iteration in range(2):
            module.zero_grad(set_to_none=True)
            reference_first.zero_grad(set_to_none=True)
            reference_last.zero_grad(set_to_none=True)
            values = [] if pp_rank == 1 else None
            schedule.step(
                **call_kwargs,
                losses=values,
                loss_kwargs={},
                return_outputs=False,
            )
            expected = oracle(training=True)
            expected.backward()
            for (name, actual), (reference_name, wanted) in zip(
                module.named_parameters(), reference.named_parameters(), strict=True
            ):
                assert name == reference_name
                assert actual.grad is not None and wanted.grad is not None, name
                torch.testing.assert_close(
                    sum_cp(actual.grad), wanted.grad, rtol=2e-6, atol=2e-7
                )
            if pp_rank == 1:
                assert len(values) == 2
                torch.testing.assert_close(
                    sum_cp(sum(values)), expected, rtol=2e-6, atol=2e-7
                )
            assert schedule._model_kwargs_for_loss is None
            if not iteration:
                gradients = [
                    parameter.grad.clone() for parameter in module.parameters()
                ]
                module.eval()
                loss.execution_scale = 1.0
                eval_values = [] if pp_rank == 1 else None
                with torch.no_grad():
                    schedule.eval(**call_kwargs, losses=eval_values)
                    expected_eval = oracle(training=False)
                if pp_rank == 1:
                    torch.testing.assert_close(
                        sum_cp(sum(eval_values)) / 2,
                        expected_eval,
                        rtol=2e-6,
                        atol=2e-7,
                    )
                module.train()
                loss.execution_scale = 0.5
                for parameter, gradient in zip(
                    module.parameters(), gradients, strict=True
                ):
                    torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)
                assert schedule._model_kwargs_for_loss is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("kind", ["ce", "chunked", "mtp"])
@pytest.mark.parametrize("cp_degree", [1, 2], ids=["cp1", "cp2"])
def test_two_native_cpu_gloo_stages_use_distinct_row_metadata(
    tmp_path, kind, cp_degree
):
    """Two PP stages preserve each microbatch's row weights across CP ranks."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        mp.start_processes(
            _spawn_rank,
            args=(str(tmp_path / "rdzv"), kind, cp_degree),
            nprocs=2 * cp_degree,
            join=True,
            start_method="spawn",
        )
    finally:
        torch.set_num_threads(threads)
