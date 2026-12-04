"""Logical gradient populations through the real observer/source path."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import torch
from torch import nn
from torch.distributed.tensor import Placement

from torchtitan.callbacks.base import Event, ObserverState
from torchtitan.callbacks.metrics.reducers import ParallelReducer
from torchtitan.callbacks.sources.optimizer_source import OptimizerSource
from torchtitan.distributed.parallel_dims import ParallelDims
from torchtitan.models.common.moe import GroupedExperts


def _observe(
    parts: Sequence[torch.nn.Module],
    *,
    per_expert: bool = False,
    reducer: ParallelReducer | None = None,
) -> dict[str, torch.Tensor]:
    state = ObserverState(
        event=Event.before_optimizer_step,
        step=10,
        model_parts=tuple(parts),
        parallel_dims=None,
        device=torch.device("cpu"),
        config=None,
    )
    source = OptimizerSource(
        OptimizerSource.Config(
            gradients=True,
            parameters=False,
            optimizer_states=False,
            per_expert_metrics=per_expert,
        )
    )
    source.reducer = reducer or ParallelReducer(
        cast(ParallelDims, SimpleNamespace(pp_enabled=False))
    )
    source.active = True
    source.fit_start(state)
    source.batch_start(state)
    source.before_optimizer_step(state)
    records = [r for r in source.drain() if r.name.startswith("l2_norm/grad/")]
    assert len({r.name for r in records}) == len(records)
    return {
        r.name.removeprefix("l2_norm/grad/"): cast(torch.Tensor, r.value)
        for r in records
    }


def test_expert_norms_partition_banks_without_duplicate_coordinates() -> None:
    model = GroupedExperts.Config(dim=2, hidden_dim=3, num_experts=2).build()
    for param in model.parameters():
        param.grad = (torch.arange(param.numel()).reshape(param.shape).float() - 3) / 8
    banks = _observe([model])
    experts = _observe([model], per_expert=True)
    expected = {}
    for expert in range(2):
        expected[f"w1_EFD__expert_idx_{expert}"] = model.w13_E2FD.grad[expert, 0]
        expected[f"w3_EFD__expert_idx_{expert}"] = model.w13_E2FD.grad[expert, 1]
        expected[f"w2_EDF__expert_idx_{expert}"] = model.w2_EDF.grad[expert]
    assert experts.keys() == expected.keys()
    for name, grad in expected.items():
        torch.testing.assert_close(
            experts[name].double(),
            torch.linalg.vector_norm(grad.double()),
            rtol=1e-6,
            atol=1e-7,
        )
    reference = torch.linalg.vector_norm(
        torch.cat([p.grad.flatten().double() for p in model.parameters()])
    )
    for population in (banks, experts):
        actual = (
            torch.stack([v.double().square() for v in population.values()]).sum().sqrt()
        )
        torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-7)
    # The clipping reference sees the same physical banks exactly once.
    clipped = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
    torch.testing.assert_close(clipped.double(), reference, rtol=1e-6, atol=1e-7)


def test_shared_parameters_across_parts_are_observed_once() -> None:
    first, second = nn.Module(), nn.Module()
    first.shared = nn.Parameter(torch.zeros(2))
    first.shared.grad = torch.tensor([3.0, 4.0])
    first.alias = first.shared
    second.shared = first.shared
    first.absent = nn.Parameter(torch.zeros(3))
    first.frozen = nn.Parameter(torch.zeros(1), requires_grad=False)
    observed = _observe([first, second])
    assert observed.keys() == {"shared"}
    torch.testing.assert_close(observed["shared"], torch.tensor(5.0))


def _distributed_known_norms(rank: int, store: str) -> None:
    from datetime import timedelta

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor
    from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

    from torchtitan.distributed.backends.gfsdp2 import GFSDPShardStats
    from torchtitan.distributed.gfsdp._tensor import RaggedShard, RaggedShardDTensor

    dist.init_process_group(
        "gloo",
        init_method=store,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=90),
    )
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("replica", "fsdp"))
        reducer = ParallelReducer(
            cast(
                ParallelDims,
                SimpleNamespace(
                    pp_enabled=False,
                    get_optional_mesh=lambda axis: mesh[axis]
                    if axis in (mesh.mesh_dim_names or ())
                    else None,
                ),
            ),
            GFSDPShardStats(),
        )
        coordinate = mesh.get_coordinate()
        assert coordinate is not None
        shard_rank = coordinate[1]
        # Identical full-tensor reference: no rank count or training-batch factors.
        cases = [
            torch.tensor([3.0, 4.0]),
            torch.tensor([3.0, 0.0, 4.0]),
            torch.tensor([5.0]),
            torch.tensor([3e-30, 4e-30]),
            torch.tensor([3e20, 4e20]),
        ]
        for full in cases:
            expected = torch.linalg.vector_norm(full.double())
            values: list[torch.Tensor] = [
                distribute_tensor(full, mesh, [Replicate(), Shard(0)]),
                distribute_tensor(full, mesh, [Replicate(), Replicate()]),
            ]
            # Deliberately uneven and empty owned flat ranges; padding is absent
            # from the RaggedShard local tensor and cannot enter the sum.
            for sizes in ((full.numel() - 1, 1), (0, full.numel())):
                offset = sum(sizes[:shard_rank])
                spec = DTensorSpec(
                    mesh,
                    (
                        Replicate(),
                        cast(Placement, RaggedShard(sizes[shard_rank], offset, sizes)),
                    ),
                    TensorMeta(full.shape, full.stride(), full.dtype),
                )
                values.append(
                    RaggedShardDTensor(
                        full[offset : offset + sizes[shard_rank]].clone(),
                        spec,
                        requires_grad=False,
                    )
                )
            for value in values:
                model = nn.Module()
                model.weight = nn.Parameter(value)
                model.weight.grad = value.clone()
                actual = _observe([model], reducer=reducer)["weight"]
                # FP64 accumulation is retained; public scalar storage is FP32.
                torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=0)
    finally:
        dist.destroy_process_group()


def test_logical_norms_reduce_unique_shards_ignore_replicas_and_empty_ranges(
    tmp_path: Path,
) -> None:
    import torch.multiprocessing as mp

    mp.spawn(_distributed_known_norms, args=(f"file://{tmp_path / 'store'}",), nprocs=4)
