"""Native two-rank per-microbatch auxiliary backward on CPU."""

import importlib
import importlib.util
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.pipelining import ScheduleGPipe

# Spawned workers need the same optional-dependency setup as pytest. The
# experts below use CPU operations; no Triton kernel or compiler is exercised.
if importlib.util.find_spec("triton") is None:
    importlib.import_module("tests.unit_tests.conftest")

from tests.unit_tests.test_sft_moe_input_mask import _moe
from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.batch import split_pipeline_batch
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.distributed.pipeline_context import is_pipeline_metadata_inference
from torchtitan.distributed.pipeline_parallel import (
    MetadataSilentStage,
    _schedule_with_batch_metadata,
)

from torchtitan.protocols.batch import BatchMetadata


class _RouterStage(torch.nn.Module):
    def __init__(self, index):
        super().__init__()
        self.projection = torch.nn.Linear(2, 2, bias=False)
        self.moe = _moe()
        self.moe.router_aux_loss_coef = 0.17 + index * 0.06
        self.head = torch.nn.Linear(2, 3, bias=False) if index else None
        with torch.no_grad():
            self.projection.weight.copy_(
                torch.tensor([[1.0, 0.2], [0.1, 0.8]])
                if index == 0
                else torch.tensor([[0.3, 0.9], [1.1, -0.2]])
            )
        self.swiglu_clip_counts = torch.tensor([7 + index, 11 + index])
        self.probes = 0
        self.real_forwards = 0

    def forward(self, inputs, *, batch_metadata):
        if is_pipeline_metadata_inference():
            self.probes += 1
        else:
            self.real_forwards += 1
            self.swiglu_clip_counts.add_(1)
        hidden = self.projection(inputs).tanh()
        # _moe keeps the production router, population and auxiliary splice;
        # its expert double returns zero so the residual remains transparent.
        hidden = hidden + self.moe(hidden, batch_metadata=batch_metadata)
        return hidden if self.head is None else self.head(hidden)


def _prepare(data, labels):
    return (
        data["input"],
        labels,
        {},
        {
            "batch_metadata": BatchMetadata(
                token_mask=data["token_mask"],
                pre_shift_target_counts=(labels != -100).sum(-1),
            )
        },
    )


def _window_oracle(first, last, data, labels):
    hidden = first.projection(data["input"]).tanh()
    last_hidden = last.projection(hidden).tanh()
    auxiliary = []
    for module, values in ((first.moe, hidden), (last.moe, last_hidden)):
        scores = F.linear(values, module.router.gate.weight).sigmoid()
        mask = data["token_mask"]
        assignments = F.one_hot(scores.argmax(-1), 2) * mask.unsqueeze(-1)
        probabilities = scores / scores.sum(-1, keepdim=True)
        probabilities = probabilities * mask.unsqueeze(-1)
        row_counts = mask.sum(dim=1).clamp_min(1)
        per_row = (
            module.router_aux_loss_coef
            * 2
            * (assignments.sum(dim=1) * probabilities.sum(dim=1)).sum(dim=-1)
            / row_counts.square()
        )
        auxiliary.append(per_row.mean())

    ce = F.cross_entropy(
        last.head(last_hidden).flatten(0, 1),
        labels.flatten(),
        ignore_index=-100,
        reduction="none",
    ).view_as(labels)
    main = (ce.sum(-1) / (labels != -100).sum(-1)).mean()
    return main, auxiliary


def _run_rank(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=f"file://{rendezvous}",
        timeout=timedelta(seconds=45),
    )
    try:
        torch.manual_seed(1041)
        first, last = _RouterStage(0), _RouterStage(1)
        reference_first, reference_last = deepcopy(first), deepcopy(last)
        model = first if rank == 0 else last
        reference = reference_first if rank == 0 else reference_last
        ids = torch.tensor([[1, 2, 0, 0], [1, 1, 2, 0], [1, 2, 2, 0], [1, 1, 1, 2]])
        data = {
            "input": torch.tensor(
                [
                    [[0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.1, 0.9]],
                    [[0.2, 0.8], [0.3, 0.7], [0.7, 0.3], [0.8, 0.2]],
                    [[0.7, 0.3], [0.6, 0.4], [0.5, 0.5], [0.4, 0.6]],
                    [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.9, 0.1]],
                ]
            ),
            "ids": ids,
            "token_mask": ids != 0,
        }
        labels = torch.tensor(
            [[0, 1, -100, -100], [2, 0, 1, -100], [1, -100, -100, -100], [0, 2, 1, 2]]
        )
        batches = [
            (
                {key: value[start : start + 2] for key, value in data.items()},
                labels[start : start + 2],
            )
            for start in (0, 2)
        ]
        dims = SimpleNamespace(
            pp_enabled=True,
            cp_enabled=False,
            dp_enabled=False,
            dp_cp_enabled=False,
            ep_enabled=False,
            get_optional_mesh=lambda name: (
                SimpleNamespace(get_group=lambda: dist.group.WORLD)
                if name == "pp"
                else None
            ),
        )
        loss = CrossEntropyLoss.Config().build()
        stage = MetadataSilentStage(model, rank, 2, torch.device("cpu"))
        schedule = _schedule_with_batch_metadata(ScheduleGPipe, loss)(
            stage,
            n_microbatches=2,
            loss_fn=loss,
            scale_grads=False,
        )
        tracker = AuxLossTracker(
            [model],
            parallel_dims=dims,
            device=torch.device("cpu"),
            loss_fn=loss,
        )
        expected_main, expected_aux = _window_oracle(
            reference_first, reference_last, data, labels
        )
        (expected_main + sum(expected_aux)).backward()
        tracker.begin_step()
        rng = torch.get_rng_state().clone()
        clips = model.swiglu_clip_counts.clone()
        main_losses = []
        for inputs, targets in batches:
            tracker.set_execution_scale(0.25)
            pieces = [
                _prepare(*piece)
                for piece in split_pipeline_batch(
                    inputs, targets, batch_size=2, num_microbatches=2
                )
            ]
            values = [] if rank == 1 else None
            schedule.step(
                arg_mbs=[(item[0],) if rank == 0 else () for item in pieces],
                kwarg_mbs=[item[3] for item in pieces],
                target_mbs=[item[1] for item in pieces] if rank == 1 else None,
                losses=values,
                return_outputs=False,
                loss_kwargs={},
            )
            if values is not None:
                tracker.keep_microbatches(values)
                main_losses.extend(values)
            assert schedule._loss_fn is loss
            assert schedule._loss_kwarg_mbs is None

        assert model.real_forwards == 4
        assert model.probes > 0
        assert loss._in_metadata_probe is False
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        torch.testing.assert_close(model.swiglu_clip_counts, clips + 4)
        torch.testing.assert_close(
            tracker._states[0].totals.sum(),
            expected_aux[rank],
            rtol=2e-6,
            atol=2e-7,
        )
        for (name, actual), (wanted_name, wanted) in zip(
            model.named_parameters(), reference.named_parameters(), strict=True
        ):
            assert name == wanted_name
            assert actual.grad is not None and wanted.grad is not None, name
            torch.testing.assert_close(actual.grad, wanted.grad, rtol=2e-6, atol=2e-7)
        if rank == 1:
            torch.testing.assert_close(
                sum(main_losses), expected_main, rtol=2e-6, atol=2e-7
            )
        assert model.training and not loss._in_metadata_probe
    finally:
        dist.destroy_process_group()


def test_two_rank_pipeline_microbatch_auxiliary_matches_independent_oracle(tmp_path):
    mp.start_processes(
        _run_rank,
        args=(str(tmp_path / "rdzv"),),
        nprocs=2,
        join=True,
        start_method="spawn",
    )
