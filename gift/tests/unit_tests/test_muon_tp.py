"""Routed updates under tensor parallelism.

TP composes with FSDP on the *same* tensor dim for column-wise projections, producing
placements like ``[Shard(0) fsdp, Shard(0) tp]``, and on a different dim for row-wise
ones (``[Shard(0) fsdp, Shard(1) tp]``, whose local piece is a 2-D block rather than a
row range). The design doc anticipated this needing new index arithmetic and
``_StridedShard`` decoding.

It does not. Geometry is *reported* rather than re-derived -- each rank asks torch for
its own slab and the slabs are exchanged at init -- so whatever placement torch supports
is already described correctly, and the routing tables are unchanged. These tests exist
to hold that property, because it is exactly the kind of thing a torch upgrade could
break silently.

A parameter replicated over the TP axis also lands here: several ranks then report the
same region, which is the replication path (one canonical source forward, fan-out on the
reverse) that phase 3 added for expert parallelism.
"""

from __future__ import annotations

import os
from multiprocessing.queues import Queue
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DTensor, Placement

from tests.unit_tests.muon_distributed_test_utils import (
    file_rendezvous,
    init_process_group,
    spawn_with_timeout,
)

# One parameter per TP placement pattern that torchtitan actually produces
# (models/common/decoder_blocks/sharding.py:63-88), plus an uneven case.
TP_SHAPES = {
    "attention.wq.weight": (16, 8),  # colwise: Shard(0) fsdp + Shard(0) tp
    "attention.wo.weight": (16, 8),  # rowwise: Shard(0) fsdp + Shard(1) tp
    "feed_forward.w1.weight": (14, 10),  # uneven on both axes
    "feed_forward.w2.weight": (12, 6),  # replicated over tp
}
# None means Replicate on the TP axis.
TP_SHARD_DIM = {
    "attention.wq.weight": 0,
    "attention.wo.weight": 1,
    "feed_forward.w1.weight": 1,
    "feed_forward.w2.weight": None,
}
STEPS = 3


def _tp_worker(
    rank: int, world: int, rendezvous: str, head_split: bool, queue: Queue
) -> None:
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
        init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)

        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Replicate, Shard, distribute_tensor

        from torchtitan.components.muon import Muon, MuonSelection
        from torchtitan.components.muon.items import HeadSplitSpec

        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("fsdp", "tp"))

        def placements(name: str) -> list[Placement]:
            dim = TP_SHARD_DIM[name]
            return [Shard(0), Replicate() if dim is None else Shard(dim)]

        torch.manual_seed(0)
        weights = {n: torch.randn(*s) for n, s in TP_SHAPES.items()}
        grads = {
            step: {n: torch.randn(*s) for n, s in TP_SHAPES.items()}
            for step in range(STEPS)
        }

        def build(route: bool) -> tuple[list[torch.nn.Parameter], list[str], Muon]:
            params, fqns = [], []
            for name, w in weights.items():
                params.append(
                    torch.nn.Parameter(
                        distribute_tensor(w.clone(), mesh, placements(name))
                    )
                )
                fqns.append(name)
            selection = MuonSelection(
                head_split_specs={"wq": HeadSplitSpec(4, dim=0)} if head_split else {},
                head_split_grouping="adjacent" if head_split else None,
            )
            opt = Muon(
                params,
                fqns=fqns,
                selection=selection,
                lr=1e-2,
                weight_decay=0.1,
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
                    p.grad = distribute_tensor(
                        grads[step][name].clone(), mesh, placements(name)
                    )
            ref_opt.step()
            rt_opt.step()

        queue_payload = {
            "routing_active": rt_opt.routing_active,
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
            queue.put(queue_payload)
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"rank {rank}: {traceback.format_exc()}"})
        raise


def _run_tp(head_split: bool) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(
            _tp_worker, args=(4, rendezvous, head_split, queue), nprocs=4
        )
    result = queue.get(timeout=60)
    if "error" in result:
        pytest.fail(result["error"])
    return result


@pytest.mark.parametrize("head_split", [False, True])
def test_tensor_parallel_routed_matches_reference(head_split: bool) -> None:
    result = _run_tp(head_split)
    assert result["routing_active"]
    for name, diff in result["diffs"].items():
        assert diff == 0.0, f"{name}: routed and reference differ by {diff:g}"


def _geometry_worker(rank: int, world: int, rendezvous: str, queue: Queue) -> None:
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
        init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)

        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Replicate, Shard, distribute_tensor

        from torchtitan.components.muon.routing import (
            RankSlab,
            duplicate_slab_groups,
            slabs_cover_exactly,
        )
        from torchtitan.components.muon.sharding import local_slab

        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("fsdp", "tp"))
        cases: dict[str, tuple[tuple[int, int], list[Placement]]] = {
            "colwise": ((16, 8), [Shard(0), Shard(0)]),
            "rowwise": ((16, 8), [Shard(0), Shard(1)]),
            "tp_replicated": ((16, 8), [Shard(0), Replicate()]),
            "uneven": ((14, 10), [Shard(0), Shard(1)]),
        }
        out = {}
        for label, (shape, pl) in cases.items():
            full = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(
                *shape
            )
            d = distribute_tensor(full, mesh, pl)
            mine = local_slab(d, rank)
            buf: list[RankSlab | None] = [None] * world
            dist.all_gather_object(buf, mine)
            slabs = []
            for peer, slab in enumerate(buf):
                assert slab is not None, f"rank {peer} did not supply slab metadata"
                slabs.append(
                    RankSlab(rank=peer, offsets=slab.offsets, extents=slab.extents)
                )
            lo, ex = mine.offsets, mine.extents
            expected = full[lo[0] : lo[0] + ex[0], lo[1] : lo[1] + ex[1]]
            out[label] = {
                "tiles": slabs_cover_exactly(slabs, shape),
                "local_matches": torch.equal(cast(DTensor, d).to_local(), expected),
                "n_duplicate_groups": len(duplicate_slab_groups(slabs)),
            }
        if rank == 0:
            queue.put(out)
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"rank {rank}: {traceback.format_exc()}"})
        raise


def test_reported_geometry_describes_tp_placements() -> None:
    """The property phase 4 rests on, asserted directly.

    For every TP placement pattern: the slabs each rank reports tile the parameter
    exactly, and the region a rank reports is genuinely the data it holds. If a torch
    upgrade changed how a composed placement is laid out, this fails here rather than
    as a corrupted matrix inside the routed step.
    """
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(_geometry_worker, args=(4, rendezvous, queue), nprocs=4)
    result = queue.get(timeout=60)
    if "error" in result:
        pytest.fail(result["error"])

    for label, r in result.items():
        assert r["tiles"], f"{label}: reported slabs do not tile the parameter"
        assert r["local_matches"], f"{label}: reported region is not the local data"

    # Replicating over TP means two ranks hold the same rows; that must be seen as
    # replication, not as an overlap bug.
    assert result["tp_replicated"]["n_duplicate_groups"] == 2
    assert result["colwise"]["n_duplicate_groups"] == 0
    assert result["rowwise"]["n_duplicate_groups"] == 0
