"""Routed/reference parity: the routed path must equal the reference path exactly.

Muon has two implementations of the same mathematics:

- the **reference path**, where every rank materializes each matrix with
  ``full_tensor()`` and orthogonalizes it redundantly. Placement-agnostic and
  ``O(world)`` wasteful, so it is not for production -- but it is obviously correct.
- the **routed path**, the matrix-resident all-to-all: each matrix is assigned one
  resident rank, momentum shards are routed there, Newton-Schulz runs once, and the
  update is routed back. Per-rank Newton-Schulz drops to ~1/world.

The routed path is a large amount of index arithmetic whose failure mode is a silently
corrupted matrix, so the gate is exact equality, not a tolerance. Both paths call the
identical batched ``orthogonalize``, which is what makes exactness achievable.

Runs on gloo over CPU processes, so it needs no GPU.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DTensor

from tests.unit_tests.muon_distributed_test_utils import (
    file_rendezvous,
    init_process_group,
    spawn_with_timeout,
)

# Uneven row counts on purpose: 30 and 26 rows over 4 ranks do not divide, so FSDP2
# pads the physical buffer while the logical extent is short. Routing the padding
# would corrupt the assembled matrix, and nothing else in the suite catches it.
SHAPES = {
    "moe.experts.w13_E2FD": (5, 2, 8, 6),
    "attention.wq.weight": (32, 16),
    "attention.wo.weight": (16, 32),
    "feed_forward.w1.weight": (24, 40),
    "feed_forward.w2.weight": (30, 12),
    "feed_forward.w3.weight": (26, 20),
}
STEPS = 3


def _worker(
    rank: int,
    world: int,
    rendezvous: str,
    use_normuon: bool,
    head_split: bool,
    queue: Queue,
) -> None:
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
        init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)

        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        from torchtitan.components.muon import Muon, MuonSelection
        from torchtitan.components.muon.items import HeadSplitSpec

        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
        torch.manual_seed(0)
        weights = {n: torch.randn(*s) for n, s in SHAPES.items()}
        grads = {
            step: {n: torch.randn(*s) for n, s in SHAPES.items()}
            for step in range(STEPS)
        }

        def build(route: bool) -> tuple[list[torch.nn.Parameter], list[str], Muon]:
            params, fqns = [], []
            for name, w in weights.items():
                p = torch.nn.Parameter(distribute_tensor(w.clone(), mesh, [Shard(0)]))
                params.append(p)
                fqns.append(name)
            selection = MuonSelection(
                head_split_specs=(
                    {"wq": HeadSplitSpec(4, dim=0), "wo": HeadSplitSpec(4, dim=1)}
                    if head_split
                    else {}
                ),
                head_split_grouping="adjacent" if head_split else None,
            )
            opt = Muon(
                params,
                fqns=fqns,
                selection=selection,
                lr=1e-2,
                weight_decay=0.1,
                use_normuon=use_normuon,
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
                        grads[step][name].clone(), mesh, [Shard(0)]
                    )
            ref_opt.step()
            rt_opt.step()

        result = {
            "routing_active": rt_opt.routing_active,
            "reference_routing": ref_opt.routing_active,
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
            queue.put(result)
        # Barrier before teardown: without it a rank that finishes early can destroy
        # its process group while another is still inside a collective, which gloo
        # reports as a bare SIGABRT with no Python traceback.
        dist.barrier()
        dist.destroy_process_group()
    except Exception:  # surface the rank-local failure instead of a bare SIGABRT
        import traceback

        queue.put({"error": f"rank {rank}: {traceback.format_exc()}"})
        raise


def _run(
    world: int, use_normuon: bool = False, head_split: bool = False
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(
            _worker,
            args=(world, rendezvous, use_normuon, head_split, queue),
            nprocs=world,
        )
    result = queue.get(timeout=60)
    if "error" in result:
        pytest.fail(result["error"])
    return result


@pytest.mark.parametrize(
    "world,use_normuon,head_split",
    [
        (2, False, False),
        (4, False, False),
        (4, True, False),
        (4, False, True),
        (4, True, True),
    ],
)
def test_routed_matches_reference(
    world: int, use_normuon: bool, head_split: bool
) -> None:
    result = _run(world, use_normuon, head_split)
    assert result["routing_active"], "routed optimizer fell back to the reference path"
    assert not result["reference_routing"], "reference optimizer routed unexpectedly"
    for name, diff in result["diffs"].items():
        assert diff == 0.0, f"{name}: routed and reference differ by {diff:g}"


def test_single_rank_does_not_route(tmp_path: Path) -> None:
    # With world=1 there is nothing to route; paying for a schedule and an all-to-all
    # would be pure overhead, and the local path is already exact.
    result = _run(1)
    assert not result["routing_active"]
    assert all(d == 0.0 for d in result["diffs"].values())


# --------------------------------------------------------------------------- #
# Expert parallelism: dense and expert parameters on DIFFERENT meshes
# --------------------------------------------------------------------------- #
# Dense weights live on the dense mesh (sharded over dp_shard x cp x tp); routed
# experts live on the sparse mesh (EP shards the expert dim, efsdp shards inside an
# expert). The two meshes cover the same physical ranks in a different shape, so
# routing has to span their union. torchtitan also picks the efsdp placement
# conditionally -- Shard(1) when efsdp*ep exceeds the expert count, else Shard(0)
# (fsdp.py:318-322) -- so both geometries are exercised.
EXPERT_SHAPE = (4, 10, 6)  # (num_experts, d_in, d_out)
DENSE_EP_SHAPES = {"attention.wq.weight": (16, 8), "feed_forward.w1.weight": (12, 10)}


def _ep_worker(
    rank: int, world: int, rendezvous: str, efsdp_dim: int, queue: Queue
) -> None:
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
        init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)

        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        from torchtitan.components.muon import Muon, MuonSelection

        dense_mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
        sparse_mesh = init_device_mesh(
            "cpu", (world // 2, 2), mesh_dim_names=("efsdp", "ep")
        )

        torch.manual_seed(0)
        dense_w = {n: torch.randn(*s) for n, s in DENSE_EP_SHAPES.items()}
        expert_w = torch.randn(*EXPERT_SHAPE)
        dense_g = {
            step: {n: torch.randn(*s) for n, s in DENSE_EP_SHAPES.items()}
            for step in range(STEPS)
        }
        expert_g = {step: torch.randn(*EXPERT_SHAPE) for step in range(STEPS)}

        def build(route: bool) -> tuple[list[torch.nn.Parameter], list[str], Muon]:
            params, fqns = [], []
            for name, w in dense_w.items():
                params.append(
                    torch.nn.Parameter(
                        distribute_tensor(w.clone(), dense_mesh, [Shard(0)])
                    )
                )
                fqns.append(name)
            # EP always shards the expert dim; efsdp shards inside the expert.
            params.append(
                torch.nn.Parameter(
                    distribute_tensor(
                        expert_w.clone(), sparse_mesh, [Shard(efsdp_dim), Shard(0)]
                    )
                )
            )
            fqns.append("moe.experts.w1_EFD")
            opt = Muon(
                params,
                fqns=fqns,
                selection=MuonSelection(),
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
                    if name.startswith("moe."):
                        p.grad = distribute_tensor(
                            expert_g[step].clone(),
                            sparse_mesh,
                            [Shard(efsdp_dim), Shard(0)],
                        )
                    else:
                        p.grad = distribute_tensor(
                            dense_g[step][name].clone(), dense_mesh, [Shard(0)]
                        )
            ref_opt.step()
            rt_opt.step()

        result = {
            "routing_active": rt_opt.routing_active,
            "n_expert_items": sum(
                1 for it in rt_opt._items_by_param.get(len(names) - 1, [])
            ),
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
            queue.put(result)
        # Barrier before teardown: without it a rank that finishes early can destroy
        # its process group while another is still inside a collective, which gloo
        # reports as a bare SIGABRT with no Python traceback.
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"rank {rank}: {traceback.format_exc()}"})
        raise


@pytest.mark.parametrize(
    "efsdp_dim",
    [
        1,  # Shard(1): efsdp splits inside each expert
        0,  # Shard(0): efsdp splits the expert dim further (strided)
    ],
)
def test_expert_parallel_routed_matches_reference(efsdp_dim: int) -> None:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(_ep_worker, args=(4, rendezvous, efsdp_dim, queue), nprocs=4)
    result = queue.get(timeout=60)
    if "error" in result:
        pytest.fail(result["error"])
    assert result["routing_active"]
    assert result["n_expert_items"] == EXPERT_SHAPE[0], "one item per expert"
    for name, diff in result["diffs"].items():
        assert diff == 0.0, f"{name}: routed and reference differ by {diff:g}"


# --------------------------------------------------------------------------- #
# Checkpoint round trip under routing
# --------------------------------------------------------------------------- #
def _ckpt_worker(
    rank: int, world: int, rendezvous: str, use_normuon: bool, queue: Queue
) -> None:
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
        init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)

        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        from torchtitan.components.muon import Muon, MuonSelection

        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
        torch.manual_seed(0)
        weights = {n: torch.randn(*s) for n, s in SHAPES.items()}
        grads = {
            step: {n: torch.randn(*s) for n, s in SHAPES.items()} for step in range(6)
        }

        def build() -> tuple[list[torch.nn.Parameter], list[str], Muon]:
            params, fqns = [], []
            for name, w in weights.items():
                params.append(
                    torch.nn.Parameter(distribute_tensor(w.clone(), mesh, [Shard(0)]))
                )
                fqns.append(name)
            opt = Muon(
                params,
                fqns=fqns,
                selection=MuonSelection(),
                lr=1e-2,
                weight_decay=0.1,
                use_normuon=use_normuon,
                route=True,
            )
            for group in opt.param_groups:
                group.setdefault("initial_lr", group["lr"])
            return params, fqns, opt

        def do_steps(
            params: Sequence[torch.Tensor],
            names: list[str],
            opt: Muon,
            steps: Sequence[int],
        ) -> None:
            for step in steps:
                for p, name in zip(params, names):
                    p.grad = distribute_tensor(
                        grads[step][name].clone(), mesh, [Shard(0)]
                    )
                opt.step()

        # Uninterrupted reference run.
        cont_params, names, cont_opt = build()
        do_steps(cont_params, names, cont_opt, range(6))

        # Interrupted run: 3 steps, checkpoint, rebuild, load, 3 more steps.
        a_params, _, a_opt = build()
        do_steps(a_params, names, a_opt, range(3))
        saved_opt = a_opt.state_dict()
        saved_weights = [
            cast(DTensor, p.detach()).full_tensor().clone() for p in a_params
        ]

        b_params, _, b_opt = build()
        for p, w in zip(b_params, saved_weights):
            p.data.copy_(distribute_tensor(w, mesh, [Shard(0)]))
        b_opt.load_state_dict(saved_opt)
        do_steps(b_params, names, b_opt, range(3, 6))

        result = {
            "state_types_ok": all(
                isinstance(v, (torch.Tensor, int, float))
                for st in b_opt.state.values()
                for v in st.values()
            ),
            "diffs": {
                name: float(
                    (
                        cast(DTensor, a.detach()).full_tensor()
                        - cast(DTensor, b.detach()).full_tensor()
                    )
                    .abs()
                    .max()
                )
                for name, a, b in zip(names, cont_params, b_params)
            },
        }
        if rank == 0:
            queue.put(result)
        # Barrier before teardown: without it a rank that finishes early can destroy
        # its process group while another is still inside a collective, which gloo
        # reports as a bare SIGABRT with no Python traceback.
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"rank {rank}: {traceback.format_exc()}"})
        raise


@pytest.mark.parametrize("use_normuon", [False, True])
def test_checkpoint_resume_is_continuous(use_normuon: bool) -> None:
    """Save at step 3, reload, continue: the weights must match an uninterrupted run.

    With NorMuon this is the interesting case, because the live second moments are
    resident-owned and only reach the checkpoint through the shadow sync. If the sync
    were missing, a resume would silently restart those EMAs from zero and this test
    would drift rather than fail loudly.
    """
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(
            _ckpt_worker, args=(4, rendezvous, use_normuon, queue), nprocs=4
        )
    result = queue.get(timeout=60)
    if "error" in result:
        pytest.fail(result["error"])
    assert result["state_types_ok"], "optimizer state holds a non-checkpointable type"
    for name, diff in result["diffs"].items():
        assert diff == 0.0, f"{name}: resume diverged from continuous run by {diff:g}"
