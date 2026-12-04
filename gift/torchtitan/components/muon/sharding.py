"""Reported geometry for the Muon routing path.

The routing tables need to know, for every rank, which region of each parameter that
rank holds. Rather than re-deriving it from placements -- which would mean
reimplementing DTensor's split convention, FSDP2's padding, and ``_StridedShard``
decoding, three places where a subtly wrong formula corrupts a matrix silently -- each
rank asks torch for *its own* slab and the slabs are exchanged once at init.

The exchange batches parameter slabs in each routing group at startup. In return, the
geometry is correct by construction for any placement torch supports, and a disagreement
shows up as a failed tiling check rather than as wrong numbers ten steps later.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from torchtitan.components.muon.routing import (
    duplicate_slab_groups,
    RankSlab,
    slabs_cover_exactly,
)
from torchtitan.tools.logging import logger
from torchtitan.components.muon.storage import is_ragged

__all__ = ["local_slab", "gather_slabs", "gather_param_slabs", "routing_group_of"]


def local_slab(param: torch.Tensor, rank: int) -> RankSlab:
    """This rank's logical region of ``param``.

    For a plain tensor the slab is the whole thing. For a DTensor the *logical* local
    shape is used, not the physical one: FSDP2 pads the physical buffer, and routing
    padding would corrupt the assembled matrix.
    """
    if is_ragged(param):
        from torchtitan.distributed.gfsdp._tensor import (
            get_ragged_shard_placement,
            validate_ragged_spec,
        )
        from torch.distributed.tensor import Replicate, Shard
        from torchtitan.distributed.gfsdp import RaggedShard

        companions = [
            p for p in param._spec.placements if not isinstance(p, RaggedShard)
        ]
        if (
            any(type(p) not in (Replicate, Shard) for p in companions)
            or sum(type(p) is Shard for p in companions) > 1
        ):
            raise ValueError(
                "Muon ragged geometry requires replicated axes and at most one ordinary TP/EP shard"
            )
        _, shape, offsets = validate_ragged_spec(
            param._spec, local_numel=param._local_tensor.numel()
        )
        placement = get_ragged_shard_placement(param._spec)
        return RankSlab(
            rank,
            tuple(offsets),
            tuple(shape),
            (placement.global_offset, placement.global_offset + placement.local_numel),
        )
    if not isinstance(param, DTensor):
        return RankSlab(
            rank=rank, offsets=(0,) * param.ndim, extents=tuple(param.shape)
        )

    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    local_shape, global_offset = compute_local_shape_and_global_offset(
        param.shape, param.device_mesh, param.placements
    )
    return RankSlab(rank=rank, offsets=tuple(global_offset), extents=tuple(local_shape))


def gather_slabs(
    param: torch.Tensor,
    group: dist.ProcessGroup | None,
    world: int,
    rank: int,
) -> list[RankSlab]:
    """Every rank's slab of ``param``, gathered and validated.

    Raises if unique reported slabs do not tile the parameter exactly. Identical
    replica slabs are accepted: routing chooses one forward source and returns
    updates to every replica.
    """
    return gather_param_slabs([param], group, world, rank)[0]


def gather_param_slabs(
    params: Sequence[torch.Tensor],
    group: dist.ProcessGroup | None,
    world: int,
    rank: int,
) -> list[list[RankSlab]]:
    """Exchange bounded batches in parameter order, reporting local errors to all ranks."""
    result: list[list[RankSlab]] = []
    batch_size = 256
    for start in range(0, len(params), batch_size):
        batch = params[start : start + batch_size]
        mine: list[RankSlab] | str
        try:
            mine = [local_slab(param, rank) for param in batch]
        except Exception as exc:
            # A local metadata error must still participate in the same collective.
            mine = f"Muon slab geometry failed on rank {rank}: {exc}"
        gathered: list[list[RankSlab] | str | None]
        if group is None or world == 1:
            gathered = [mine]
        else:
            gathered = [None] * world
            dist.all_gather_object(gathered, mine, group=group)
        rank_slabs = []
        for report in gathered:
            if isinstance(report, str):
                raise RuntimeError(report)
            if report is None or len(report) != len(batch):
                raise RuntimeError("Muon slab batch length differs across ranks")
            rank_slabs.append(report)
        if len(rank_slabs) != world:
            raise RuntimeError(
                f"expected geometry from {world} ranks, got {len(rank_slabs)}"
            )
        for param, slabs in zip(batch, zip(*rank_slabs, strict=True), strict=True):
            _validate_slabs(param, slabs)
            result.append(list(slabs))
    return result


def _validate_slabs(param: torch.Tensor, gathered: Sequence[RankSlab]) -> None:
    if not slabs_cover_exactly(gathered, tuple(param.shape)):
        raise RuntimeError(
            f"reported shards of a parameter with shape {tuple(param.shape)} do not "
            f"tile it exactly (gap, overlap, or padding reported as logical extent). "
            f"Slabs: {[(s.rank, s.offsets, s.extents) for s in gathered]}"
        )

    # Replication inside the routing group is allowed: the wave tables take each
    # region from one canonical source in the forward direction and return the update
    # to every replica in the reverse. Logged once because it costs reverse bandwidth.
    duplicates = duplicate_slab_groups(gathered)
    if duplicates:
        logger.debug(
            "[Muon] parameter of shape %s is replicated across rank groups %s inside "
            "the routing group; the reverse all-to-all fans the update out to each.",
            tuple(param.shape),
            duplicates,
        )


def _mesh_global_ranks(mesh: DeviceMesh) -> list[int]:
    """Global ranks covered by a mesh, in ascending order."""
    return sorted(int(r) for r in mesh.mesh.flatten().tolist())


def routing_group_of(
    params: Sequence[torch.Tensor],
    *,
    group: dist.ProcessGroup | None = None,
) -> tuple[dist.ProcessGroup | None, int, int, list[int]]:
    """``(group, world, rank, global_ranks)`` for the union of the parameters' meshes.

    Under expert parallelism dense and expert parameters live on *different* meshes --
    the dense mesh over ``dp_shard x cp x tp`` and the sparse mesh over ``efsdp x ep`` --
    which cover the same physical ranks in a different shape. Routing needs one process
    group spanning all of them.

    ``dist.new_group`` is collective over the default group and every rank must reach it
    with identical arguments. That holds when the union is the whole world, and it fails
    when it is not: under pipeline parallelism each stage builds its own optimizer over
    its own rank set, so different ranks would call ``new_group`` with different lists
    and hang. So the union-is-everyone case reuses ``WORLD`` (no new group at all, and
    nothing to leak), the single-mesh case reuses that mesh's group, and anything else
    reuses an existing 1D covering mesh group for a pipeline stage. Flattening a
    different multi-dimensional mesh can create groups, so a stage union without
    a 1D covering mesh still raises rather than risking mismatched collectives.
    """
    # Parameter order is shared across ranks; retaining it also makes the choice
    # deterministic when several meshes cover the same pipeline stage.
    meshes = list(
        dict.fromkeys(
            p.device_mesh if isinstance(p, DTensor) else p._spec.mesh
            for p in params
            if isinstance(p, DTensor) or is_ragged(p)
        )
    )
    union = {rank for mesh in meshes for rank in _mesh_global_ranks(mesh)}
    if group is not None:
        global_ranks = dist.get_process_group_ranks(group)
        if global_ranks != sorted(set(global_ranks)):
            raise ValueError("Muon routing group ranks must be unique and ascending")
        if not union.issubset(global_ranks):
            raise ValueError("Muon routing group does not cover all parameter meshes")
        my_global = dist.get_rank()
        if my_global not in global_ranks:
            raise ValueError("Current rank is outside the Muon routing group")
        return group, len(global_ranks), global_ranks.index(my_global), global_ranks
    if not meshes:
        return None, 1, 0, []

    global_ranks = sorted(union)

    if len(global_ranks) <= 1:
        return None, 1, 0, global_ranks

    if len(meshes) == 1:
        mesh = next(iter(meshes))
        group = mesh.get_group() if mesh.ndim == 1 else mesh._flatten().get_group()
    elif global_ranks == list(range(dist.get_world_size())):
        # Every rank participates and agrees on the membership, so the default group is
        # already the right one. This is the EP case at tp=1.
        group = dist.group.WORLD
    else:
        covering_mesh = next(
            (
                mesh
                for mesh in meshes
                if mesh.ndim == 1 and _mesh_global_ranks(mesh) == global_ranks
            ),
            None,
        )
        if covering_mesh is not None:
            group = covering_mesh.get_group()
        else:
            raise NotImplementedError(
                f"Muon routing needs one process group spanning {len(global_ranks)} ranks "
                f"across {len(meshes)} device meshes, but that set is not the whole world "
                f"({dist.get_world_size()} ranks). Building it with dist.new_group would be "
                "collective over the default group, and under pipeline parallelism "
                "different stages would call it with different rank lists and deadlock. "
                "No existing 1D parameter mesh covers that union; this mesh "
                "combination is unsupported."
            )

    my_global = dist.get_rank()
    if my_global not in global_ranks:
        raise RuntimeError(
            f"rank {my_global} is building a Muon routing schedule for parameters it "
            f"holds no part of (group ranks {global_ranks}). This would call collectives "
            "on a group this rank is not a member of."
        )

    # All-to-all splits are indexed by position in this list, so the group's own rank
    # order must match it. A mesh whose flattened order is not ascending would otherwise
    # produce silently transposed all-to-alls.
    assert group is not None
    actual = dist.get_process_group_ranks(group)
    if actual != global_ranks:
        raise RuntimeError(
            f"Muon routing group rank order {actual} does not match the expected "
            f"ascending order {global_ranks}; all-to-all splits would be transposed."
        )
    return group, len(global_ranks), global_ranks.index(my_global), global_ranks
