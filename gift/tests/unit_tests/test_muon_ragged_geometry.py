"""Flat ownership decomposition independent of distributed execution."""

from __future__ import annotations

from itertools import product
from math import prod
from unittest.mock import MagicMock

import pytest
from torch.distributed import ProcessGroup

from torchtitan.components.muon.sharding import RankSlab
from torchtitan.components.muon.storage import interval_rectangles


@pytest.mark.parametrize("shape", [(7,), (4, 5), (2, 3, 4), (2, 2, 2, 3), ()])
def test_every_flat_interval_is_exact(shape: tuple[int, ...]) -> None:
    strides = [prod(shape[dim + 1 :]) for dim in range(len(shape))]
    for start in range(prod(shape) + 1):
        for stop in range(start, prod(shape) + 1):
            actual = []
            for rectangle in interval_rectangles(shape, start, stop):
                for coordinate in product(*(range(lo, hi) for lo, hi in rectangle)):
                    actual.append(
                        sum(c * stride for c, stride in zip(coordinate, strides))
                    )
            assert sorted(actual) == list(range(start, stop))


def test_large_aligned_interval_is_one_rectangle() -> None:
    assert list(interval_rectangles((1000000, 4096), 4096, 999999 * 4096)) == [
        ((1, 999999), (0, 4096))
    ]


@pytest.mark.parametrize(
    "shape,start,stop", [((2, 3), -1, 2), ((2, 3), 2, 7), ((2, 3), 4, 2)]
)
def test_invalid_interval_rejected(
    shape: tuple[int, int], start: int, stop: int
) -> None:
    with pytest.raises(ValueError):
        list(interval_rectangles(shape, start, stop))


def test_column_partition_partial_rows_assemble_and_scatter() -> None:
    import torch

    from torchtitan.components.muon.items import ItemSpec
    from torchtitan.components.muon.routing import (
        RankSlab,
        local_source_descriptor,
        pieces_for_item,
        slabs_cover_exactly,
    )

    full = torch.arange(24).reshape(4, 6)
    item = ItemSpec("weight", 0, (slice(0, 4), slice(0, 6)), (4, 6), item_id=0)
    slabs = []
    buffers = {}
    rank = 0
    for column in (0, 3):
        partition = full[:, column : column + 3].contiguous().flatten()
        for start, stop in ((0, 2), (2, 7), (7, 12)):
            slabs.append(RankSlab(rank, (0, column), (4, 3), (start, stop)))
            buffers[rank] = partition[start:stop].clone()
            rank += 1
    assert slabs_cover_exactly(slabs, full.shape)
    assembled = torch.empty_like(full)
    for piece in pieces_for_item(item, slabs):
        offset, shape, strides = local_source_descriptor(item, piece, slabs[piece.src])
        source = buffers[piece.src].as_strided(shape, strides, offset)
        assembled[tuple(slice(lo, hi) for lo, hi in piece.ranges)].copy_(source)
    assert torch.equal(assembled, full)
    update = full + 100
    for piece in pieces_for_item(item, slabs):
        offset, shape, strides = local_source_descriptor(item, piece, slabs[piece.src])
        target = buffers[piece.src].as_strided(shape, strides, offset)
        target.copy_(update[tuple(slice(lo, hi) for lo, hi in piece.ranges)])
    for slab in slabs:
        assert slab.flat_interval is not None
        start, stop = slab.flat_interval
        column = slab.offsets[1]
        assert torch.equal(
            buffers[slab.rank],
            update[:, column : column + 3].contiguous().flatten()[start:stop],
        )


def test_joint_sources_keep_physical_flat_offsets() -> None:
    from torchtitan.components.muon.items import ItemSpec, LogicalSource
    from torchtitan.components.muon.routing import (
        RankSlab,
        local_source_descriptor,
        pieces_for_item,
    )

    sources = (
        LogicalSource(0, (slice(0, 2), slice(0, 3)), ((0, 2), (0, 3))),
        LogicalSource(1, (slice(0, 2), slice(0, 3)), ((2, 4), (0, 3))),
    )
    item = ItemSpec("joint", 0, (), (4, 3), item_id=0, sources=sources)
    slabs = {idx: [RankSlab(0, (0, 0), (2, 3), (1, 5))] for idx in (0, 1)}
    pieces = pieces_for_item(item, slabs)
    assert sum(piece.numel for piece in pieces) == 8
    for piece in pieces:
        assert piece.source_param_idx is not None
        slab = slabs[piece.source_param_idx][0]
        offset, shape, strides = local_source_descriptor(item, piece, slab)
        assert 0 <= offset < 4
        assert strides == (3, 1)
        assert prod(shape) == piece.numel


def test_identical_ragged_replicas_have_one_forward_source_per_element() -> None:
    from torchtitan.components.muon.items import ItemSpec
    from torchtitan.components.muon.routing import (
        RankSlab,
        _canonical_sources,
        duplicate_slab_groups,
        pieces_for_item,
        slabs_cover_exactly,
    )

    slabs = [
        RankSlab(0, (0, 0), (3, 4), (0, 5)),
        RankSlab(1, (0, 0), (3, 4), (5, 12)),
        RankSlab(2, (0, 0), (3, 4), (0, 5)),
        RankSlab(3, (0, 0), (3, 4), (5, 12)),
    ]
    assert slabs_cover_exactly(slabs, (3, 4))
    item = ItemSpec("weight", 0, (slice(0, 3), slice(0, 4)), (3, 4), item_id=0)
    canonical = _canonical_sources(pieces_for_item(item, slabs), resident=3)
    coordinates = [
        coordinate
        for piece in canonical
        for coordinate in product(*(range(lo, hi) for lo, hi in piece.ranges))
    ]
    assert len(coordinates) == len(set(coordinates)) == 12
    assert 1 not in {piece.src for piece in canonical}
    assert duplicate_slab_groups(slabs)


def test_unequal_live_replica_boundaries_rejected_after_metadata_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    import torchtitan.components.muon.sharding as sharding
    from torchtitan.components.muon.routing import RankSlab, slabs_cover_exactly

    slabs = [
        RankSlab(0, (0, 0), (3, 4), (0, 5)),
        RankSlab(1, (0, 0), (3, 4), (5, 12)),
        RankSlab(2, (0, 0), (3, 4), (0, 7)),
        RankSlab(3, (0, 0), (3, 4), (7, 12)),
    ]
    assert not slabs_cover_exactly(slabs, (3, 4))
    monkeypatch.setattr(sharding, "local_slab", lambda param, rank: slabs[rank])
    gathers = []

    def gather(
        buffer: list[list[RankSlab] | str],
        mine: list[RankSlab],
        *,
        group: torch.distributed.ProcessGroup | None,
    ) -> None:
        gathers.append(mine[0].rank)
        buffer[:] = [[slab] for slab in slabs]

    monkeypatch.setattr(sharding.dist, "all_gather_object", gather)
    for rank in range(4):
        with pytest.raises(RuntimeError, match="do not tile it exactly"):
            sharding.gather_slabs(
                torch.empty(3, 4), MagicMock(spec=ProcessGroup), 4, rank
            )
    assert gathers == [0, 1, 2, 3]


def test_slab_exchange_batches_and_keeps_parameter_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from torchtitan.components.muon import sharding
    from torchtitan.components.muon.routing import RankSlab

    sizes = []

    def gather(
        buffer: list[list[RankSlab] | str],
        mine: list[RankSlab],
        *,
        group: torch.distributed.ProcessGroup | None,
    ) -> None:
        sizes.append(len(mine))
        buffer[:] = [mine, [RankSlab(1, slab.offsets, slab.extents) for slab in mine]]

    monkeypatch.setattr(sharding.dist, "all_gather_object", gather)
    params = [torch.empty(size) for size in range(1, 260)]
    owners = sharding.gather_param_slabs(params, MagicMock(spec=ProcessGroup), 2, 0)
    assert sizes == [256, 3]
    for param, slabs in zip(params, owners, strict=True):
        assert [(slab.rank, slab.extents) for slab in slabs] == [
            (0, param.shape),
            (1, param.shape),
        ]


@pytest.mark.parametrize("failed_rank", [0, 1])
def test_local_geometry_error_is_exchanged_before_raising(
    monkeypatch: pytest.MonkeyPatch, failed_rank: int
) -> None:
    import torch

    from torchtitan.components.muon import sharding

    group = MagicMock(spec=ProcessGroup)

    def slab(param: torch.Tensor, rank: int) -> sharding.RankSlab:
        if rank == failed_rank:
            raise ValueError("bad interval")
        return sharding.RankSlab(rank, (0,), (2,))

    def exchange(
        buffer: list[list[RankSlab] | str | None],
        mine: list[RankSlab] | str,
        *,
        group: torch.distributed.ProcessGroup | None,
    ) -> None:
        buffer[:] = [mine, mine]
        if failed_rank == 1:
            buffer[1] = "Muon slab geometry failed on rank 1: bad interval"
        else:
            assert isinstance(mine, str)

    monkeypatch.setattr(sharding, "local_slab", slab)
    monkeypatch.setattr(sharding.dist, "all_gather_object", exchange)
    with pytest.raises(RuntimeError, match=f"rank {failed_rank}: bad interval"):
        sharding.gather_param_slabs([torch.empty(2)], group, 2, 0)


def test_plain_partial_overlap_still_rejected() -> None:
    from torchtitan.components.muon.routing import RankSlab, slabs_cover_exactly

    assert not slabs_cover_exactly(
        [RankSlab(0, (0, 0), (3, 3)), RankSlab(1, (2, 0), (2, 3))], (4, 3)
    )


def test_plain_canonical_path_uses_exact_region_deduplication() -> None:
    import torchtitan.components.muon.routing as routing

    pieces = [
        routing.Piece(0, 0, ((0, 2), (0, 3))),
        routing.Piece(0, 1, ((0, 2), (0, 3))),
    ]
    assert not hasattr(routing, "_split_bounds")
    assert routing._canonical_sources(pieces, resident=1) == [pieces[1]]


@pytest.mark.parametrize(
    "ranks,current,error", [([2, 1], 1, "ascending"), ([1, 2], 0, "outside")]
)
def test_explicit_group_validation(
    monkeypatch: pytest.MonkeyPatch, ranks: list[int], current: int, error: str
) -> None:
    import torchtitan.components.muon.sharding as sharding

    monkeypatch.setattr(sharding.dist, "get_process_group_ranks", lambda group: ranks)
    monkeypatch.setattr(sharding.dist, "get_rank", lambda: current)
    with pytest.raises(ValueError, match=error):
        sharding.routing_group_of([], group=MagicMock(spec=ProcessGroup))


def test_explicit_group_accepts_plain_stage_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    import torchtitan.components.muon.sharding as sharding

    group = MagicMock(spec=ProcessGroup)
    monkeypatch.setattr(sharding.dist, "get_process_group_ranks", lambda group: [2, 3])
    monkeypatch.setattr(sharding.dist, "get_rank", lambda: 3)
    assert sharding.routing_group_of([torch.zeros(2, 3)], group=group) == (
        group,
        2,
        1,
        [2, 3],
    )
