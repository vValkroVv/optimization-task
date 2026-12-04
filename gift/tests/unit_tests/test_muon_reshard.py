"""Checkpoint reshard: save on W ranks, load on W'.

Every other checkpoint test in this suite saves and loads at the same world size,
which is the one case where nothing has to move. Resharding is different in kind:
it changes which rank is resident for which matrix, and Muon's NorMuon second moments
are *resident-owned* live buffers that only reach the checkpoint through a shadow
sync. If that sync or its invalidation were wrong, a reshard would restart those EMAs
from zero -- silently, and only on the run that resumed at a different scale, which is
precisely the run nobody gets to repeat.

The oracle here is the state itself rather than a continued run's weights. Comparing
weights across world sizes would fold in a second question (whether Newton-Schulz
batches identically when residency regroups the items), and a test that can fail for
two reasons localizes neither.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Sequence
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from tests.unit_tests.muon_distributed_test_utils import (
    file_rendezvous,
    init_process_group,
    spawn_with_timeout,
)
from torchtitan.components.muon import Muon

SHAPES = {
    "attention.wq.weight": (16, 8),
    "attention.wo.weight": (12, 12),
    "feed_forward.w1.weight": (10, 14),
    "norm.weight": (16,),  # AdamW path: its state must reshard too
}
STEPS = 3


def _build(
    mesh: DeviceMesh, use_normuon: bool
) -> tuple[torch.nn.Module, Muon, list[str]]:
    """A real Module, because get_optimizer_state_dict maps state through model FQNs."""
    from torch.distributed.tensor import Shard, distribute_tensor

    from torchtitan.components.muon import Muon, MuonSelection

    torch.manual_seed(0)
    model = torch.nn.Module()
    for name, shape in SHAPES.items():
        full = torch.randn(*shape)
        param = torch.nn.Parameter(distribute_tensor(full, mesh, [Shard(0)]))
        model.register_parameter(name.replace(".", "_"), param)

    fqns = list(SHAPES)
    opt = Muon(
        list(model.parameters()),
        fqns=fqns,
        selection=MuonSelection(),
        lr=1e-2,
        weight_decay=0.1,
        use_normuon=use_normuon,
        route=True,
    )
    for group in opt.param_groups:
        group.setdefault("initial_lr", group["lr"])
    return model, opt, fqns


def _grads(step: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(1000 + step)
    return {name: torch.randn(*shape) for name, shape in SHAPES.items()}


def _do_steps(
    model: torch.nn.Module, opt: Muon, mesh: DeviceMesh, steps: Sequence[int]
) -> None:
    from torch.distributed.tensor import Shard, distribute_tensor

    for step in steps:
        g = _grads(step)
        for param, name in zip(model.parameters(), SHAPES):
            param.grad = distribute_tensor(g[name].clone(), mesh, [Shard(0)])
        opt.step()


def _state_digest(model: torch.nn.Module, opt: Muon) -> dict[str, Any]:
    """Every state tensor as a full (unsharded) tensor, keyed by FQN and slot.

    ``full_tensor`` is world-independent by construction, so two runs at different
    world sizes produce directly comparable dictionaries.
    """
    out = {}
    for name, param in zip(SHAPES, model.parameters()):
        for key, value in opt.state[param].items():
            if isinstance(value, torch.Tensor):
                value = (
                    cast(DTensor, value).full_tensor()
                    if hasattr(value, "full_tensor")
                    else value
                )
                out[f"{name}.{key}"] = value.detach().clone()
            else:
                out[f"{name}.{key}"] = value
    return out


def _save_worker(
    rank: int, world: int, rendezvous: str, path: str, use_normuon: bool, queue: Queue
) -> None:
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
        init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import (
            get_model_state_dict,
            get_optimizer_state_dict,
        )
        from torch.distributed.device_mesh import init_device_mesh

        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
        model, opt, _ = _build(mesh, use_normuon)
        _do_steps(model, opt, mesh, range(STEPS))

        # Order matters, and it caught a mistake in this test: the live NorMuon EMAs
        # are resident-owned, and `normuon_v` on the optimizer stays zero until
        # `state_dict()` folds them into the shadow. Reading the state before that
        # point does not read what gets checkpointed.
        state = {
            "model": get_model_state_dict(model),
            "optim": get_optimizer_state_dict(model, opt),
        }
        digest = _state_digest(model, opt)
        dcp.save(state, checkpoint_id=path)
        if rank == 0:
            # Tensors go through a file, not the queue: multiprocessing shares tensor
            # storage by file descriptor, and the sharer dies with the child.
            torch.save(digest, os.path.join(path, "..", "digest_save.pt"))
            queue.put({"routing_active": opt.routing_active})
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"save rank {rank}/{world}: {traceback.format_exc()}"})
        raise


def _load_worker(
    rank: int, world: int, rendezvous: str, path: str, use_normuon: bool, queue: Queue
) -> None:
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
        init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import (
            get_model_state_dict,
            get_optimizer_state_dict,
            set_model_state_dict,
            set_optimizer_state_dict,
        )
        from torch.distributed.device_mesh import init_device_mesh

        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
        model, opt, _ = _build(mesh, use_normuon)

        # Mirror the container's native DCP load sequence for a bare optimizer.
        opt.initialize_checkpoint_state()
        sd: dict[str, Any] = {
            "model": get_model_state_dict(model),
            "optim": get_optimizer_state_dict(model, opt),
        }
        dcp.load(sd, checkpoint_id=path)
        set_model_state_dict(model, sd["model"])
        set_optimizer_state_dict(model, opt, optim_state_dict=sd["optim"])

        digest = _state_digest(model, opt)

        # A step after the reshard has to rebuild routing for the new world size and
        # run without complaint; a stale schedule would show up right here.
        _do_steps(model, opt, mesh, [STEPS])
        after = {
            name: cast(DTensor, p.detach()).full_tensor().clone()
            for name, p in zip(SHAPES, model.parameters())
        }
        if rank == 0:
            torch.save(digest, os.path.join(path, "..", "digest_load.pt"))
            queue.put(
                {
                    "routing_active": opt.routing_active,
                    "finite": all(
                        torch.isfinite(v).all().item() for v in after.values()
                    ),
                }
            )
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"load rank {rank}/{world}: {traceback.format_exc()}"})
        raise


def _spawn(
    worker: Callable[..., None], world: int, path: str, use_normuon: bool
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(
            worker,
            args=(world, rendezvous, path, use_normuon, queue),
            nprocs=world,
        )
    result = queue.get(timeout=120)
    if "error" in result:
        pytest.fail(result["error"])
    return result


@pytest.mark.parametrize("load_world", [2, 8])
@pytest.mark.parametrize("use_normuon", [False, True])
def test_state_survives_a_reshard(load_world: int, use_normuon: bool) -> None:
    """Save on 4 ranks, load on 2 (fewer) and 8 (more); the state must be identical.

    Loading on *more* ranks than were saved is the case that catches a slab or shadow
    assumption keyed to the saving world: some ranks then own a shard of a matrix no
    single rank held before.
    """
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "ckpt")
        os.makedirs(path)
        saved = _spawn(_save_worker, 4, path, use_normuon)
        loaded = _spawn(_load_worker, load_world, path, use_normuon)
        saved["digest"] = torch.load(
            os.path.join(root, "digest_save.pt"), weights_only=False
        )
        loaded["digest"] = torch.load(
            os.path.join(root, "digest_load.pt"), weights_only=False
        )

    assert saved["routing_active"] and loaded["routing_active"]
    assert loaded["finite"], "a step after the reshard produced non-finite weights"

    assert set(saved["digest"]) == set(loaded["digest"]), (
        "the reshard changed which state slots exist"
    )
    for key, before in saved["digest"].items():
        after = loaded["digest"][key]
        if isinstance(before, torch.Tensor):
            assert before.shape == after.shape, (
                f"{key}: {before.shape} -> {after.shape}"
            )
            diff = float((before - after).abs().max())
            assert diff == 0.0, f"{key}: reshard changed the state by {diff:g}"
        else:
            assert before == after, f"{key}: {before!r} -> {after!r}"


def test_normuon_moments_are_nonzero_before_the_comparison(tmp_path: Path) -> None:
    """Guard against the reshard test passing because both sides are zero.

    If the shadow sync were removed, the saved NorMuon buffers would be zeros and a
    resume would produce zeros too -- equal, and equally wrong.
    """
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "ckpt")
        os.makedirs(path)
        saved = _spawn(_save_worker, 4, path, True)
        saved["digest"] = torch.load(
            os.path.join(root, "digest_save.pt"), weights_only=False
        )
    moments = [
        v
        for k, v in saved["digest"].items()
        if k.endswith(".normuon_v") and isinstance(v, torch.Tensor)
    ]
    assert moments, "no NorMuon state was checkpointed at all"
    assert any(float(v.abs().max()) > 0 for v in moments), (
        "every checkpointed NorMuon second moment is zero"
    )
