"""Interleaved PP train/eval/train numerics and metadata-scope safety."""

from collections.abc import Iterator

from typing import Any, cast

import os
import traceback
from copy import deepcopy
from datetime import timedelta
from functools import wraps

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.pipelining import ScheduleInterleaved1F1B

from torchtitan.components.loss import (
    ChunkedCELoss,
    CrossEntropyLoss,
    IGNORE_INDEX,
    MTPLoss,
)
from torchtitan.distributed.pipeline_parallel import MetadataSilentStage
from tests.utils import build_mtp_loss_with_target_metadata


class _OutputStage(torch.nn.Module):
    """A learned trunk and shared projection with optional future-token heads."""

    def __init__(self, kind: Any) -> None:
        super().__init__()
        self.kind = kind
        self.trunk = torch.nn.Linear(5, 5, bias=False)
        self.future = torch.nn.ModuleList(
            [torch.nn.Linear(5, 5, bias=False) for _ in range(2)]
            if kind == "mtp"
            else []
        )
        self.lm_head = torch.nn.Linear(5, 7, bias=False)

    def forward(self, hidden: Any) -> Any:
        hidden = self.trunk(hidden)
        if self.kind == "ordinary":
            return self.lm_head(hidden)
        if self.kind == "mtp":
            return torch.stack([hidden, *(head(hidden) for head in self.future)])
        return hidden


def _gradient_snapshot(module: Any) -> Any:
    return {
        name: None
        if param.grad is None
        else cast(torch.Tensor, param.grad).detach().clone()
        for name, param in module.named_parameters()
    }


def _assert_gradients_unchanged(module: Any, before: Any) -> None:
    for name, param in module.named_parameters():
        if before[name] is None:
            assert param.grad is None, name
        else:
            assert param.grad is not None, name
            assert param.grad is not None
            torch.testing.assert_close(param.grad, before[name], rtol=0, atol=0)


class _CheckedMetadataStage(MetadataSilentStage):
    """Metadata inference must preserve every parameter's existing gradient."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.probe_count = 0

    def _backward_metadata_inference(self, *args: Any, **kwargs: Any) -> Any:
        before = _gradient_snapshot(self.submod)
        try:
            result = super()._backward_metadata_inference(*args, **kwargs)
        except Exception:
            # A peer can still be waiting in metadata P2P when this rank fails.
            # Print the cause before NCCL timeout obscures pytest's final report.
            traceback.print_exc()
            raise
        _assert_gradients_unchanged(self.submod, before)
        self.probe_count += 1
        return result


def _dense_terms(modules: Any, inputs: Any, labels: Any, positions: Any) -> Any:
    """Independent dense aligned-CE/MTP oracle from raw labels and positions."""
    hidden = inputs
    for module in modules[:-1]:
        hidden = module(hidden)
    last = modules[-1]
    output = last(hidden)
    heads = output if last.kind == "mtp" else output.unsqueeze(0)
    coefficients = (1.0, 0.25, 0.75) if last.kind == "mtp" else (1.0,)
    terms = []
    for index, coefficient in enumerate(coefficients):
        targets = labels.clone()
        if index:
            targets = labels.roll(-index, dims=1).clone()
            targets[:, -index:] = IGNORE_INDEX
            same_document = positions.roll(-index, dims=1) == positions + index
            targets.masked_fill_(~same_document, IGNORE_INDEX)
        logits = heads[index]
        if last.kind != "ordinary":
            logits = F.linear(logits, last.lm_head.weight)
        token_losses = F.cross_entropy(
            logits.float().flatten(0, 1),
            targets.flatten(),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        ).view_as(labels)
        counts = (targets != IGNORE_INDEX).sum(-1).clamp_min(1)
        terms.append(coefficient * (token_losses.sum(-1) / counts).sum())
    return terms


def _loss(kind: Any) -> Any:
    config = {
        "ordinary": CrossEntropyLoss.Config(),
        "chunked": ChunkedCELoss.Config(num_chunks=2),
        "mtp": MTPLoss.Config(num_chunks=2, loss_weights=[0.25, 0.75]),
    }[kind]
    return (
        build_mtp_loss_with_target_metadata(config) if kind == "mtp" else config.build()
    )


def _report_distributed_failure(test: Any) -> Any:
    """Print the first cause before a waiting peer can hit the NCCL watchdog."""

    @wraps(test)
    def run(*args: Any, **kwargs: Any) -> Any:
        try:
            return test(*args, **kwargs)
        except Exception:
            print(f"Rank {os.environ.get('RANK')}: {test.__name__} failed", flush=True)
            traceback.print_exc()
            raise

    return run


@pytest.fixture(scope="session")
def distributed_cuda() -> Iterator[Any]:
    assert int(os.environ["WORLD_SIZE"]) == 2
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        yield rank, device
    finally:
        if owns_group:
            dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or "RANK" not in os.environ,
    reason="requires torchrun with two CUDA ranks",
)
@pytest.mark.parametrize("kind", ["chunked", "mtp"])
@_report_distributed_failure
def test_interleaved_train_validation_train_matches_dense(
    kind: Any, distributed_cuda: Any
) -> None:
    """Four stages/PP2: three SGD steps and actual schedule.eval between them."""
    rank, device = distributed_cuda
    mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("pp",))
    torch.manual_seed(72)
    all_modules = [
        *(torch.nn.Linear(5, 5, bias=False) for _ in range(3)),
        _OutputStage(kind),
    ]
    reference = deepcopy(all_modules)
    local_indices = (rank, rank + 2)
    modules = [all_modules[index].to(device) for index in local_indices]
    stages = [
        _CheckedMetadataStage(module, index, 4, device, group=mesh.get_group())
        for index, module in zip(local_indices, modules)
    ]
    loss = _loss(kind)
    if kind != "ordinary":
        loss.set_lm_head(all_modules[-1].lm_head)
    schedule = ScheduleInterleaved1F1B(
        list(stages), n_microbatches=4, loss_fn=loss, scale_grads=False
    )
    optimizer = torch.optim.SGD(
        [param for module in modules for param in module.parameters()], lr=0.1
    )
    reference_optimizer = torch.optim.SGD(
        [param for module in reference for param in module.parameters()], lr=0.1
    )
    labels = torch.tensor(
        [
            [1, 2, 3, 4, IGNORE_INDEX, IGNORE_INDEX],
            [2, IGNORE_INDEX, 1, 3, 2, IGNORE_INDEX],
            [IGNORE_INDEX] * 6,
            [3, 1, 2, IGNORE_INDEX, 4, IGNORE_INDEX],
        ]
    )
    positions = torch.arange(6).expand_as(labels)
    generator = torch.Generator().manual_seed(91)

    for step in range(3):
        loss.execution_scale = 1 / schedule._n_microbatches
        inputs = torch.randn(4, 6, 5, generator=generator)
        targets = loss.pack_targets(
            labels.to(device),
            pre_shift_target_counts=(labels != IGNORE_INDEX).sum(-1).to(device),
        )
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        loss.reset_components()
        losses: list[torch.Tensor] = []
        acceptance = []
        if kind == "mtp":
            loss.acceptance_sinks.append(acceptance)
        kwargs: dict[str, Any] = {
            "target": targets if rank == 1 else None,
            "losses": losses if rank == 1 else None,
            "loss_kwargs": {},
            "return_outputs": False,
        }
        if rank == 0:
            schedule.step(inputs.to(device), **kwargs)
        else:
            schedule.step(**kwargs)

        if kind == "mtp":
            assert len(acceptance) == (4 if rank == 1 else 0)
            loss.acceptance_sinks.remove(acceptance)

        terms = _dense_terms(reference, inputs, labels, positions)
        expected = sum(terms) / 4
        expected.backward()
        if rank == 1:
            assert len(losses) == 4
            loss.keep_microbatches(losses)
            torch.testing.assert_close(
                cast(torch.Tensor, sum(losses)).detach().cpu(),
                expected.detach(),
                rtol=2e-5,
                atol=2e-6,
            )
            torch.testing.assert_close(
                loss.components()["loss_ce"].cpu(),
                terms[0].detach() / 4,
                rtol=2e-5,
                atol=2e-6,
            )
            assert all(torch.isfinite(value) for value in loss.components().values())
        for index, module in zip(local_indices, modules):
            for (name, actual), (ref_name, ref) in zip(
                module.named_parameters(), reference[index].named_parameters()
            ):
                assert name == ref_name
                assert actual.grad is not None, name
                assert ref.grad is not None, ref_name
                assert actual.grad is not None
                assert ref.grad is not None
                torch.testing.assert_close(
                    actual.grad.cpu(), ref.grad, rtol=2e-5, atol=2e-6
                )
        optimizer.step()
        reference_optimizer.step()
        for index, module in zip(local_indices, modules):
            for actual, ref in zip(module.parameters(), reference[index].parameters()):
                torch.testing.assert_close(actual.cpu(), ref, rtol=2e-5, atol=2e-6)
        assert all(stage.probe_count == step + 1 for stage in stages)
        if step == 2:
            break

        # Validator.validate() uses model.eval() and torch.no_grad(), then restores
        # model.train(). Use the same schedule, so its real mode-switch path runs.
        for module in modules:
            module.eval()
        loss.execution_scale = 1.0
        eval_inputs = torch.randn(4, 6, 5, generator=generator)
        eval_losses: list[torch.Tensor] = []
        eval_kwargs: dict[str, Any] = {
            "target": targets if rank == 1 else None,
            "losses": eval_losses if rank == 1 else None,
            "return_outputs": False,
        }
        with torch.no_grad():
            if rank == 0:
                cast(Any, schedule).eval(eval_inputs.to(device), **eval_kwargs)
            else:
                cast(Any, schedule).eval(**eval_kwargs)
            if rank == 1:
                eval_expected = sum(
                    _dense_terms(reference, eval_inputs, labels, positions)
                )
                assert len(eval_losses) == 4
                torch.testing.assert_close(
                    cast(torch.Tensor, sum(eval_losses)).cpu(),
                    eval_expected,
                    rtol=2e-5,
                    atol=2e-6,
                )
        for module in modules:
            module.train()
        assert all(stage.probe_count == step + 1 for stage in stages)

    dist.barrier()
