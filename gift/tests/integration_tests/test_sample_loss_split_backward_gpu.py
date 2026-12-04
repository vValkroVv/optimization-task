"""Shared output FSDP groups under production split input/weight schedules."""

from collections.abc import Iterator

from typing import Any, cast

import os
import functools
import traceback
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor

from torchtitan.components.loss import (
    ChunkedCELoss,
    CrossEntropyLoss,
    IGNORE_INDEX,
)
from torchtitan.config import ActivationCheckpointConfig, ParallelismConfig
from torchtitan.distributed.activation_checkpoint import _apply_full_ac
from torchtitan.distributed.pipeline_parallel import (
    MetadataSilentStage,
    _build_pipeline_schedule,
    _get_pp_rank_to_stage_indices_mapping,
)


class _DecoderPart(torch.nn.Module):
    """Checkpointable decoder block with deferred projection on final stage."""

    def __init__(self, last: Any = False, project: Any = False) -> None:
        super().__init__()
        self.project = project
        self.block = torch.nn.Sequential(
            torch.nn.Linear(5, 5, bias=False), torch.nn.Tanh()
        )
        self.norm = torch.nn.LayerNorm(5) if last else None
        self.lm_head = torch.nn.Linear(5, 7, bias=False) if last else None

    def forward(self, inputs: Any) -> Any:
        hidden = self.block(inputs)
        if self.norm is not None:
            hidden = self.norm(hidden)
            if self.project:
                assert self.lm_head is not None
                hidden = self.lm_head(hidden)
        return hidden


@pytest.fixture(scope="session")
def split_cuda() -> Iterator[Any]:
    assert int(os.environ["WORLD_SIZE"]) == 2
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    mesh = init_device_mesh("cuda", (2, 1), mesh_dim_names=("pp", "dp"))
    try:
        yield dist.get_rank(), device, mesh
    finally:
        if owns_group:
            dist.destroy_process_group()


def _dense_oracle(
    parts: Any, inputs: Any, labels: Any, dtype: Any, num_chunks: Any
) -> Any:
    """Independent CE with FP32 masters and matched BF16 chunk rounding."""
    hidden = inputs
    for part in parts:
        hidden = torch.tanh(F.linear(hidden, part.block[0].weight.to(dtype)))
        if part.norm is not None:
            hidden = F.layer_norm(
                hidden,
                (5,),
                part.norm.weight.to(dtype),
                part.norm.bias.to(dtype),
                part.norm.eps,
            )
    total = hidden.new_zeros((), dtype=torch.float32)
    counts = labels.ne(IGNORE_INDEX).sum(-1).clamp_min(1)
    chunks = []
    for activation, target in zip(
        hidden.chunk(num_chunks, dim=1), labels.chunk(num_chunks, dim=1)
    ):
        logits = F.linear(activation.contiguous(), parts[-1].lm_head.weight.to(dtype))
        terms = F.cross_entropy(
            logits.float().flatten(0, 1),
            target.flatten(),
            ignore_index=IGNORE_INDEX,
            reduction="none",
        ).view_as(target)
        term = (terms.sum(-1) / counts).sum() / 8
        chunks.append(term)
        total = total + term
    return total, chunks


def _local(value: Any) -> Any:
    return value.to_local() if isinstance(value, DTensor) else value


def _report_failure(function: Any) -> Any:
    @functools.wraps(function)
    def call(*args: Any, **kwargs: Any) -> Any:
        try:
            return function(*args, **kwargs)
        except Exception:
            traceback.print_exc()
            raise

    return call


@pytest.mark.skipif(
    not torch.cuda.is_available() or "RANK" not in os.environ,
    reason="requires torchrun with two CUDA ranks",
)
@_report_failure
def test_shared_output_split_backward_matches_dense_sgd(
    split_cuda: Any,
) -> None:
    schedule_name, dtype, kind = "ZBVZeroBubble", torch.float32, "chunked"
    rank, device, mesh = split_cuda
    torch.manual_seed(318)
    parts = [
        _DecoderPart(last=index == 3, project=kind == "ordinary") for index in range(4)
    ]
    reference = [deepcopy(part).to(device) for part in parts]
    indices = _get_pp_rank_to_stage_indices_mapping(rank, 2, schedule_name, 4)
    stages = []
    policy = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32)
    for index in indices:
        part = parts[index].to(device)
        part.block = cast(
            torch.nn.Sequential,
            _apply_full_ac(part.block, ActivationCheckpointConfig(mode="full")),
        )
        fully_shard(
            part.block,
            mesh=mesh["dp"],
            mp_policy=cast(Any, policy),
            reshard_after_forward=False,
        )
        if index == 3:
            assert part.norm is not None and part.lm_head is not None
            fully_shard(
                [part.norm, part.lm_head],
                mesh=mesh["dp"],
                mp_policy=cast(Any, policy),
                reshard_after_forward=False,
            )
        fully_shard(
            part,
            mesh=mesh["dp"],
            mp_policy=cast(Any, policy),
            reshard_after_forward=False,
        )
        stages.append(
            MetadataSilentStage(part, index, 4, device, group=mesh["pp"].get_group())
        )
    num_chunks = 2 if kind == "chunked" else 1
    loss_fn = (
        ChunkedCELoss.Config(num_chunks=2)
        if kind == "chunked"
        else CrossEntropyLoss.Config()
    ).build()
    if 3 in indices:
        if kind == "chunked":
            loss_fn.set_lm_head(parts[3].lm_head)
    csv = (
        str(Path(__file__).parents[1] / "assets" / "custom_schedule.csv")
        if schedule_name == "PipelineScheduleMulti"
        else None
    )
    schedule = _build_pipeline_schedule(
        parallelism=ParallelismConfig(
            pipeline_parallel_degree=2,
            pipeline_parallel_schedule=schedule_name,
            pipeline_parallel_schedule_csv=csv,
            pipeline_parallel_microbatch_size=1,
        ),
        local_batch_size=8,
        stages=list(stages),
        loss_fn=loss_fn,
    )
    loss_fn.execution_scale = 1 / schedule._n_microbatches
    inputs = torch.randn(8, 4, 5, generator=torch.Generator().manual_seed(751)).to(
        device, dtype=dtype
    )
    labels = torch.tensor(
        [
            [1, 2, 3, -100],
            [2, 1, -100, -100],
            [-100] * 4,
            [3, -100, 1, -100],
            [1, 3, 2, 4],
            [2, 4, -100, 1],
            [4, 2, 1, -100],
            [3, -100, -100, -100],
        ],
        device=device,
    )
    optimizer = torch.optim.SGD(
        [parameter for index in indices for parameter in parts[index].parameters()],
        lr=0.1,
    )
    ref_optimizer = torch.optim.SGD(
        [parameter for part in reference for parameter in part.parameters()], lr=0.1
    )
    optimizer.zero_grad(set_to_none=True)
    ref_optimizer.zero_grad(set_to_none=True)
    targets = loss_fn.pack_targets(
        labels, pre_shift_target_counts=labels.ne(IGNORE_INDEX).sum(-1)
    )
    losses: list[torch.Tensor] = []
    kwargs: dict[str, Any] = {
        "target": targets,
        "losses": losses,
        "loss_kwargs": {},
        "return_outputs": False,
    }
    if 0 in indices:
        schedule.step(inputs, **kwargs)
    else:
        schedule.step(**kwargs)
    expected_loss = torch.zeros((), device=device)
    for mb in range(8):
        term, _ = _dense_oracle(
            reference, inputs[mb : mb + 1], labels[mb : mb + 1], dtype, num_chunks
        )
        term.backward()
        expected_loss += term.detach()
    tolerance = {"rtol": 2e-5, "atol": 2e-6}
    if 3 in indices:
        assert len(losses) == 8
        torch.testing.assert_close(
            cast(torch.Tensor, sum(losses)).detach(),
            expected_loss,
            **cast(dict[str, Any], tolerance),
        )
    for index in indices:
        expected = dict(reference[index].named_parameters())
        for name, actual in parts[index].named_parameters():
            wanted = expected[name.replace("_checkpoint_wrapped_module.", "")]
            assert actual.grad is not None, f"missing stage {index} gradient: {name}"
            assert wanted.grad is not None
            assert actual.grad is not None
            assert wanted.grad is not None
            torch.testing.assert_close(
                _local(actual.grad).float(),
                wanted.grad.float(),
                **cast(dict[str, Any], tolerance),
                msg=lambda message: f"rank={rank} stage={index} parameter={name}: {message}",
            )
    optimizer.step()
    ref_optimizer.step()
    for index in indices:
        expected = dict(reference[index].named_parameters())
        for name, actual in parts[index].named_parameters():
            torch.testing.assert_close(
                _local(actual).float(),
                expected[name.replace("_checkpoint_wrapped_module.", "")],
                **cast(dict[str, Any], tolerance),
                msg=lambda message: f"rank={rank} stage={index} parameter={name} update: {message}",
            )
    dist.barrier()
