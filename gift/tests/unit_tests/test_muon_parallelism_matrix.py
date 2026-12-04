"""The parallelism cross product, not the axes one at a time.

Phases 2, 3 and 4 each tested their own axis: FSDP alone, EP alone, TP alone. Every
one passed, and none of them says anything about what happens when a rank holds a
matrix that is replicated over one mesh dim, sharded over a second, and sharded on a
different tensor dim by a third -- which is the only configuration a real run is in.

World 8, laid out the way torchtitan lays it out: a dense mesh over
``dp_replicate x dp_shard x tp`` and a sparse mesh over ``efsdp x ep``, both covering
the same eight ranks in different shapes.

Pipeline stages use a stage-wide process group for multi-mesh routing.
Direct construction without that group must reject an unsupported mesh union.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from multiprocessing.queues import Queue
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Placement

from tests.unit_tests.muon_distributed_test_utils import (
    file_rendezvous,
    init_process_group,
    spawn_with_timeout,
)

WORLD = 8
STEPS = 2


def _init(rank: int, world: int, rendezvous: str) -> None:
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
    init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)


def _full_matrix_worker(rank: int, world: int, rendezvous: str, queue: Queue) -> None:
    """Dense (replicate x shard x tp) and sparse (efsdp x ep) meshes at once."""
    try:
        _init(rank, world, rendezvous)
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Replicate, Shard, distribute_tensor

        from torchtitan.components.muon import Muon, MuonSelection
        from torchtitan.components.muon.items import HeadSplitSpec

        dense = init_device_mesh(
            "cpu", (2, 2, 2), mesh_dim_names=("dp_replicate", "dp_shard", "tp")
        )
        sparse = init_device_mesh("cpu", (4, 2), mesh_dim_names=("efsdp", "ep"))

        # (shape, mesh, placements). Every pattern torchtitan produces, together.
        spec: dict[str, tuple[tuple[int, ...], DeviceMesh, list[Placement]]] = {
            # column-wise attention projection, head-split, replicated over dp_replicate
            "attention.wq.weight": (
                (16, 8),
                dense,
                [Replicate(), Shard(0), Shard(0)],
            ),
            # row-wise: TP shards the *other* tensor dim, so the local piece is a block
            "attention.wo.weight": (
                (16, 8),
                dense,
                [Replicate(), Shard(0), Shard(1)],
            ),
            # uneven on both axes
            "feed_forward.w1.weight": (
                (14, 10),
                dense,
                [Replicate(), Shard(0), Shard(1)],
            ),
            # replicated over TP as well: three ranks report the same region
            "feed_forward.w2.weight": (
                (12, 6),
                dense,
                [Replicate(), Shard(0), Replicate()],
            ),
            # experts, on the sparse mesh: EP splits the expert dim, efsdp splits inside
            "moe.experts.w1": (
                (8, 6, 10),
                sparse,
                [Shard(0), Shard(0)],
            ),
            "moe.experts.w2": (
                (8, 6, 10),
                sparse,
                [Shard(1), Shard(0)],
            ),
            # router gate, fully replicated on the sparse mesh
            "moe.router.gate.weight": (
                (8, 6),
                sparse,
                [Replicate(), Replicate()],
            ),
        }

        torch.manual_seed(0)
        weights = {n: torch.randn(*s) for n, (s, _, _) in spec.items()}
        grads = [
            {n: torch.randn(*s) for n, (s, _, _) in spec.items()} for _ in range(STEPS)
        ]

        def build(route: bool) -> tuple[list[torch.nn.Parameter], list[str], Muon]:
            params, fqns = [], []
            for name, (_, mesh, pl) in spec.items():
                params.append(
                    torch.nn.Parameter(
                        distribute_tensor(weights[name].clone(), mesh, pl)
                    )
                )
                fqns.append(name)
            opt = Muon(
                params,
                fqns=fqns,
                selection=MuonSelection(
                    head_split_specs={"wq": HeadSplitSpec(4, dim=0)},
                    head_split_grouping="adjacent",
                ),
                lr=1e-2,
                weight_decay=0.1,
                use_normuon=True,
                route=route,
            )
            for group in opt.param_groups:
                group.setdefault("initial_lr", group["lr"])
            return params, fqns, opt

        ref_params, names, ref_opt = build(route=False)
        rt_params, _, rt_opt = build(route=True)

        for step in range(STEPS):
            for params in (ref_params, rt_params):
                for p, name in zip(params, names):
                    _, mesh, pl = spec[name]
                    p.grad = distribute_tensor(grads[step][name].clone(), mesh, pl)
            ref_opt.step()
            rt_opt.step()

        payload = {
            "routing_active": rt_opt.routing_active,
            "routing_world": rt_opt._routing_world,
            "diffs": {
                name: float(
                    (
                        cast(DTensor, a.detach()).full_tensor()
                        - cast(DTensor, b.detach()).full_tensor()
                    )
                    .abs()
                    .max()
                )
                for name, a, b in zip(names, ref_params, rt_params)
            },
        }
        if rank == 0:
            queue.put(payload)
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"rank {rank}: {traceback.format_exc()}"})
        raise


def _pp_worker(
    rank: int,
    world: int,
    rendezvous: str,
    with_second_mesh: bool,
    prepare_group: bool,
    queue: Queue,
) -> None:
    """Two pipeline stages of four ranks, each with its own optimizer.

    The stage meshes are *slices of one global mesh*, not meshes built per stage.
    Building them per stage is what a first attempt at this test did, and it hung:
    ``DeviceMesh`` construction creates process groups collectively over the default
    group, so stage 0 constructing a mesh over [0,1,2,3] while stage 1 constructs one
    over [4,5,6,7] deadlocks before any Muon code runs. Slicing a mesh every rank
    builds identically is how torchtitan does it and the only thing that works.
    """
    try:
        _init(rank, world, rendezvous)
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        from torchtitan.components.muon import Muon, MuonSelection

        dense = init_device_mesh(
            "cpu", (2, 2, 2), mesh_dim_names=("pp", "dp_shard", "tp")
        )
        stage_mesh = dense["dp_shard", "tp"]
        routing_group = stage_mesh._flatten().get_group() if prepare_group else None
        stage = rank // 4

        torch.manual_seed(100 + stage)
        specs: list[tuple[str, tuple[int, ...], DeviceMesh, list[Placement]]] = [
            ("attention.wq.weight", (16, 8), stage_mesh, [Shard(0), Shard(0)])
        ]
        if with_second_mesh:
            sparse = init_device_mesh(
                "cpu", (2, 2, 2), mesh_dim_names=("pp2", "efsdp", "ep")
            )
            specs.append(
                (
                    "moe.experts.w1",
                    (8, 6, 10),
                    sparse["efsdp", "ep"],
                    [Shard(0), Shard(0)],
                )
            )

        weights = [torch.randn(*shape) for _, shape, _, _ in specs]
        grads = [torch.randn(*shape) for _, shape, _, _ in specs]

        def build(route: bool) -> tuple[list[torch.nn.Parameter], list[str], Muon]:
            params, fqns = [], []
            for (name, _, m, pl), w in zip(specs, weights):
                params.append(torch.nn.Parameter(distribute_tensor(w.clone(), m, pl)))
                fqns.append(name)
            opt = Muon(
                params,
                fqns=fqns,
                selection=MuonSelection(),
                lr=1e-2,
                weight_decay=0.1,
                route=route,
                routing_group=routing_group,
            )
            for group in opt.param_groups:
                group.setdefault("initial_lr", group["lr"])
            return params, fqns, opt

        ref_params, names, ref_opt = build(route=False)
        rt_params, _, rt_opt = build(route=True)
        for params in (ref_params, rt_params):
            for p, g in zip(params, grads):
                p.grad = distribute_tensor(
                    g.clone(),
                    cast(DTensor, p).device_mesh,
                    list(cast(DTensor, p).placements),
                )
        if with_second_mesh and not prepare_group:
            with pytest.raises(NotImplementedError, match="pipeline parallelism"):
                ref_opt.step()
        else:
            ref_opt.step()

        raised = None
        try:
            rt_opt.step()
        except NotImplementedError as exc:
            raised = str(exc)

        payload = {
            "stage": stage,
            "error": None,
            "raised": raised,
            "routing_active": None if raised else rt_opt.routing_active,
            "routing_world": None if raised else rt_opt._routing_world,
            "diffs": None
            if raised
            else {
                name: float(
                    (
                        cast(DTensor, a.detach()).full_tensor()
                        - cast(DTensor, b.detach()).full_tensor()
                    )
                    .abs()
                    .max()
                )
                for name, a, b in zip(names, ref_params, rt_params)
            },
        }
        if rank == 0:
            queue.put(payload)
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"rank {rank}: {traceback.format_exc()}"})
        raise


def _spawn(worker: Callable[..., None], *args: object) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(worker, args=(WORLD, rendezvous, *args, queue), nprocs=WORLD)
    result = queue.get(timeout=180)
    if result.get("error"):
        pytest.fail(result["error"])
    return result


def test_all_parallelisms_together_match_the_reference() -> None:
    """FSDP + HSDP replication + TP (both dims) + EP + head split + NorMuon, at once."""
    result = _spawn(_full_matrix_worker)
    assert result["routing_active"]
    assert result["routing_world"] == WORLD, (
        "the routing group must span both meshes, not just one"
    )
    for name, diff in result["diffs"].items():
        assert diff == 0.0, f"{name}: routed and reference differ by {diff:g}"


@pytest.mark.parametrize("with_second_mesh", [False, True])
def test_pipeline_stage_routes_within_its_stage(with_second_mesh: bool) -> None:
    """Each stage's optimizer routes over its own four ranks and nobody else's.

    The mesh already owns a process group covering exactly the stage, so no
    ``new_group`` is needed and there is nothing for the other stage to collide with.
    """
    result = _spawn(_pp_worker, with_second_mesh, with_second_mesh)
    assert result["raised"] is None, result["raised"]
    assert result["routing_active"]
    assert result["routing_world"] == 4, (
        f"stage routed over {result['routing_world']} ranks, expected its own 4"
    )
    for name, diff in result["diffs"].items():
        assert diff == 0.0, f"{name}: routed and reference differ by {diff:g}"


def test_pipeline_stage_with_two_meshes_refuses_rather_than_hanging() -> None:
    """Direct construction must reject a mesh union without a prepared stage group.

    The union of a stage's two meshes is four of eight ranks. Spanning it needs
    ``dist.new_group``, which is collective over the *default* group: stage 0 would
    call it with [0,1,2,3] while stage 1 called it with [4,5,6,7], and both would wait
    forever. The parallelism builder normally supplies this group before stepping.
    """
    result = _spawn(_pp_worker, True, False)
    assert result["raised"] is not None, (
        "PP across two meshes was accepted; it can only deadlock at scale"
    )
    assert "pipeline parallelism" in result["raised"]
