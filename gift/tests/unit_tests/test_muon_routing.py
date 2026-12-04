"""CPU tests for the Muon all-to-all routing tables.

The routing layer is where a wrong index produces a silently corrupted matrix rather
than an error, so every index computation is torch-free integer arithmetic and is
tested here without a GPU or a process group. The properties that matter:

- pieces of an item exactly tile that item (no gap, no overlap, nothing lost),
- the send buffer of rank A and the recv buffer of rank B agree byte for byte,
- the reverse direction reuses the same layout with the splits swapped,
- reported geometry that does not tile the parameter is rejected loudly.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from torchtitan.components.muon.items import ItemSpec
from torchtitan.components.muon.routing import (
    RankSlab,
    WaveTable,
    build_wave_tables,
    duplicate_slab_groups,
    local_source_ranges,
    pieces_for_item,
    slabs_cover_exactly,
)
from torchtitan.components.muon.schedule import (
    ScheduledItem,
    assign_residents,
    assign_waves,
    build_scheduled_items,
)


def _row_sharded(global_shape: tuple[int, ...], world: int) -> list[RankSlab]:
    """FSDP-style even row sharding: Shard(0) over `world` ranks."""
    rows = global_shape[0]
    per = rows // world
    assert rows % world == 0, "helper assumes an even split"
    return [
        RankSlab(
            rank=r,
            offsets=(r * per,) + (0,) * (len(global_shape) - 1),
            extents=(per,) + tuple(global_shape[1:]),
        )
        for r in range(world)
    ]


def _uneven_row_sharded(global_shape: tuple[int, ...], world: int) -> list[RankSlab]:
    """Uneven split: the tail rank gets less. This is the FSDP2 padding case, where
    the physical buffer is padded but the logical extent is short."""
    rows = global_shape[0]
    per = -(-rows // world)  # ceil
    slabs = []
    for r in range(world):
        lo = min(r * per, rows)
        hi = min(lo + per, rows)
        slabs.append(
            RankSlab(
                rank=r,
                offsets=(lo,) + (0,) * (len(global_shape) - 1),
                extents=(hi - lo,) + tuple(global_shape[1:]),
            )
        )
    return slabs


def _item(
    item_id: int,
    param_idx: int,
    slices: tuple[slice, ...],
    block_shape: tuple[int, int],
) -> ItemSpec:
    return ItemSpec(
        fqn=f"p{param_idx}",
        param_idx=param_idx,
        slices=slices,
        block_shape=block_shape,
        item_id=item_id,
    )


def _whole(item_id: int, param_idx: int, shape: tuple[int, int]) -> ItemSpec:
    return _item(item_id, param_idx, (slice(0, shape[0]), slice(0, shape[1])), shape)


class TestSlabValidation:
    def test_even_sharding_tiles_exactly(self) -> None:
        assert slabs_cover_exactly(_row_sharded((64, 32), 4), (64, 32))

    def test_uneven_sharding_tiles_exactly(self) -> None:
        # 70 rows over 4 ranks: 18/18/18/16. The last rank's buffer is padded to 18
        # physically, but its logical extent is 16 and only that may be routed.
        slabs = _uneven_row_sharded((70, 32), 4)
        assert [s.extents[0] for s in slabs] == [18, 18, 18, 16]
        assert slabs_cover_exactly(slabs, (70, 32))

    def test_gap_is_rejected(self) -> None:
        slabs = _row_sharded((64, 32), 4)
        shrunk = slabs[:-1] + [
            RankSlab(rank=3, offsets=(48, 0), extents=(8, 32))  # 8 rows missing
        ]
        assert not slabs_cover_exactly(shrunk, (64, 32))

    def test_overlap_is_rejected(self) -> None:
        # Two ranks claiming the same rows: total numel can still look right, so the
        # pairwise overlap check is what catches it.
        slabs = [
            RankSlab(rank=0, offsets=(0, 0), extents=(32, 32)),
            RankSlab(rank=1, offsets=(0, 0), extents=(32, 32)),
        ]
        assert not slabs_cover_exactly(slabs, (64, 32))

    def test_padding_counted_as_logical_is_rejected(self) -> None:
        # If a rank reported its padded extent instead of its logical one, the tiling
        # over-covers. This is the FSDP2 padding bug, caught at init.
        slabs = _uneven_row_sharded((70, 32), 4)
        bad = slabs[:-1] + [RankSlab(rank=3, offsets=(54, 0), extents=(18, 32))]
        assert not slabs_cover_exactly(bad, (70, 32))

    @pytest.mark.parametrize("column,valid", [(2, True), (1, False)])
    def test_multidimensional_tiling_checks_nonadjacent_slabs(
        self, column: int, valid: bool
    ) -> None:
        slabs = [
            RankSlab(rank=0, offsets=(2, column), extents=(2, 2)),
            RankSlab(rank=1, offsets=(0, 2), extents=(2, 2)),
            RankSlab(rank=2, offsets=(0, 0), extents=(4, 2)),
        ]
        assert slabs_cover_exactly(slabs, (4, 4)) == valid


class TestPieces:
    def test_pieces_tile_the_item(self) -> None:
        slabs = _row_sharded((64, 32), 4)
        item = _whole(0, 0, (64, 32))
        pieces = pieces_for_item(item, slabs)
        assert len(pieces) == 4
        assert sum(p.numel for p in pieces) == 64 * 32
        rows = sorted(p.ranges[0] for p in pieces)
        assert rows == [(0, 16), (16, 32), (32, 48), (48, 64)]

    def test_item_smaller_than_a_slab_has_one_piece(self) -> None:
        # A head block that lives entirely inside one rank's shard needs no assembly.
        slabs = _row_sharded((64, 32), 4)
        item = _item(0, 0, (slice(0, 8), slice(0, 32)), (8, 32))
        pieces = pieces_for_item(item, slabs)
        assert len(pieces) == 1
        assert pieces[0].src == 0
        assert pieces[0].ranges == ((0, 8), (0, 32))

    def test_item_straddling_two_slabs_splits(self) -> None:
        slabs = _row_sharded((64, 32), 4)
        item = _item(0, 0, (slice(12, 20), slice(0, 32)), (8, 32))
        pieces = pieces_for_item(item, slabs)
        assert [(p.src, p.ranges[0]) for p in pieces] == [(0, (0, 4)), (1, (4, 8))]
        assert sum(p.numel for p in pieces) == 8 * 32

    def test_column_split_item_spans_every_row_slab(self) -> None:
        # wo-style column blocks cut the other axis, so under row sharding every rank
        # holds a slice of every column block.
        slabs = _row_sharded((64, 32), 4)
        item = _item(0, 0, (slice(0, 64), slice(8, 16)), (64, 8))
        pieces = pieces_for_item(item, slabs)
        assert len(pieces) == 4
        assert all(p.ranges[1] == (0, 8) for p in pieces)
        assert sum(p.numel for p in pieces) == 64 * 8

    def test_expert_item_selects_one_expert(self) -> None:
        slabs = [RankSlab(rank=0, offsets=(0, 0, 0), extents=(4, 8, 16))]
        item = ItemSpec(
            fqn="e",
            param_idx=0,
            slices=(slice(2, 3), slice(0, 8), slice(0, 16)),
            block_shape=(8, 16),
            item_id=0,
        )
        pieces = pieces_for_item(item, slabs)
        assert len(pieces) == 1
        assert pieces[0].numel == 8 * 16

    def test_empty_slab_contributes_nothing(self) -> None:
        slabs = [
            RankSlab(rank=0, offsets=(0, 0), extents=(64, 32)),
            RankSlab(rank=1, offsets=(64, 0), extents=(0, 32)),
        ]
        assert len(pieces_for_item(_whole(0, 0, (64, 32)), slabs)) == 1

    def test_uneven_tail_piece_excludes_padding(self) -> None:
        slabs = _uneven_row_sharded((70, 32), 4)
        pieces = pieces_for_item(_whole(0, 0, (70, 32)), slabs)
        assert sum(p.numel for p in pieces) == 70 * 32
        assert pieces[-1].ranges[0] == (54, 70)


class TestLocalSourceRanges:
    def test_translates_into_the_owner_buffer(self) -> None:
        slabs = _row_sharded((64, 32), 4)
        item = _item(0, 0, (slice(12, 20), slice(0, 32)), (8, 32))
        pieces = pieces_for_item(item, slabs)
        # Rank 1 owns rows 16..32 globally; the piece is item rows 4..8 == global
        # rows 16..20 == local rows 0..4.
        p1 = next(p for p in pieces if p.src == 1)
        assert local_source_ranges(item, p1, slabs[1]) == ((0, 4), (0, 32))
        # Rank 0 owns rows 0..16; item rows 0..4 == global 12..16 == local 12..16.
        p0 = next(p for p in pieces if p.src == 0)
        assert local_source_ranges(item, p0, slabs[0]) == ((12, 16), (0, 32))


class TestWaveTables:
    @staticmethod
    def _setup(
        world: int = 4,
        global_shape: tuple[int, ...] = (64, 32),
        n_items: int = 8,
        num_waves: int = 2,
    ) -> tuple[
        list[ScheduledItem], dict[int, Sequence[RankSlab]], dict[int, list[WaveTable]]
    ]:
        rows = global_shape[0] // n_items
        items = [
            _item(
                i,
                0,
                (slice(i * rows, (i + 1) * rows), slice(0, global_shape[1])),
                (rows, global_shape[1]),
            )
            for i in range(n_items)
        ]
        scheduled = build_scheduled_items(items)
        assign_residents(scheduled, world=world)
        assign_waves(scheduled, num_waves=num_waves)
        slabs: dict[int, Sequence[RankSlab]] = {0: _row_sharded(global_shape, world)}
        tables = {
            r: build_wave_tables(scheduled, slabs, world, r, num_waves)
            for r in range(world)
        }
        return scheduled, slabs, tables

    def test_forward_splits_are_transposes(self) -> None:
        # Rank A's send to B must equal B's recv from A, or all_to_all_single
        # deadlocks or silently misaligns.
        _, _, tables = self._setup()
        world = 4
        for wave in range(2):
            for a in range(world):
                for b in range(world):
                    assert (
                        tables[a][wave].fwd_send_splits[b]
                        == tables[b][wave].fwd_recv_splits[a]
                    )

    def test_self_pieces_bypass_all_collective_buffers(self) -> None:
        _, _, tables = self._setup()
        for rank, waves in tables.items():
            for table in waves:
                assert table.fwd_send_splits[rank] == table.fwd_recv_splits[rank] == 0
                assert table.rev_send_splits[rank] == table.rev_recv_splits[rank] == 0
                assert all(
                    piece.src == rank
                    for pieces in table.local_forward.values()
                    for piece in pieces
                )
                entries = [
                    entry for pieces in table.local_reverse.values() for entry in pieces
                ]
                off = 0
                for piece, buf_off in entries:
                    assert piece.src == rank and buf_off == off
                    off += piece.numel
                assert off == table.local_reverse_total

    def test_reverse_splits_are_transposes(self) -> None:
        _, _, tables = self._setup()
        world = 4
        for wave in range(2):
            for a in range(world):
                for b in range(world):
                    assert (
                        tables[a][wave].rev_send_splits[b]
                        == tables[b][wave].rev_recv_splits[a]
                    )

    def test_every_byte_of_every_item_is_routed_exactly_once(self) -> None:
        scheduled, slabs, tables = self._setup()
        for sched in scheduled:
            item = sched.spec
            wave = sched.wave
            got = sum(
                piece.numel
                for (piece, _) in tables[sched.resident][wave].assembly.get(
                    item.item_id, []
                )
            )
            got += sum(
                piece.numel
                for piece in tables[sched.resident][wave].local_forward.get(
                    item.item_id, []
                )
            )
            assert got == item.numel, (
                f"item {item.item_id} assembled {got}/{item.numel}"
            )

    def test_assembly_pieces_tile_each_resident_item(self) -> None:
        scheduled, _, tables = self._setup()
        for sched in scheduled:
            entries = tables[sched.resident][sched.wave].assembly.get(
                sched.spec.item_id, []
            )
            local = tables[sched.resident][sched.wave].local_forward.get(
                sched.spec.item_id, []
            )
            rows = sorted(
                [p.ranges[0] for p, _ in entries] + [p.ranges[0] for p in local]
            )
            for (_, prev_hi), (next_lo, _) in zip(rows, rows[1:]):
                assert prev_hi == next_lo, "gap or overlap in assembly"

    def test_buffer_offsets_are_contiguous_and_sized(self) -> None:
        _, _, tables = self._setup()
        for rank_tables in tables.values():
            for t in rank_tables:
                off = 0
                for piece, buf_off in t.fwd_send_copies:
                    assert buf_off == off
                    off += piece.numel
                assert off == t.fwd_send_total
                off = 0
                for piece, buf_off in t.rev_recv_copies:
                    assert buf_off == off
                    off += piece.numel
                assert off == t.rev_recv_total

    def test_send_and_recv_orderings_match(self) -> None:
        # The sender lays pieces out destination-major; the receiver reads them
        # source-major. Within a (src, dst) pair the two sequences must describe the
        # same bytes in the same order, or the all-to-all silently transposes data.
        # Compared by value, and sliced by the split boundaries so those are checked
        # too -- the sender's table records no destination, only the splits.
        _, _, tables = self._setup()
        world = 4
        for wave in range(2):
            for src in range(world):
                t_src = tables[src][wave]
                bounds, off = [], 0
                for n in t_src.fwd_send_splits:
                    bounds.append((off, off + n))
                    off += n
                for dst in range(world):
                    lo, hi = bounds[dst]
                    sent = [
                        (p.item_id, p.ranges)
                        for p, buf_off in t_src.fwd_send_copies
                        if lo <= buf_off < hi
                    ]
                    received = [
                        (p.item_id, p.ranges)
                        for _, entries in sorted(tables[dst][wave].assembly.items())
                        for p, _ in entries
                        if p.src == src
                    ]
                    assert sent == received, f"src={src} dst={dst} wave={wave}"

    def test_without_replication_the_directions_are_transposes(self) -> None:
        # With nothing replicated, the reverse is exactly the forward reversed: same
        # bytes, opposite direction. Replication is what breaks the symmetry.
        _, _, tables = self._setup()
        for rank_tables in tables.values():
            for t in rank_tables:
                assert t.fwd_send_total == t.rev_recv_total
                assert t.fwd_recv_total == t.rev_send_total

    def test_total_sent_equals_total_received_across_ranks(self) -> None:
        _, _, tables = self._setup()
        for wave in range(2):
            sent = sum(tables[r][wave].fwd_send_total for r in range(4))
            received = sum(tables[r][wave].fwd_recv_total for r in range(4))
            assert sent == received
            rsent = sum(tables[r][wave].rev_send_total for r in range(4))
            rrecv = sum(tables[r][wave].rev_recv_total for r in range(4))
            assert rsent == rrecv

    def test_each_rank_sends_its_whole_shard_once_per_step(self) -> None:
        # Across all waves a rank must ship exactly its own slab: nothing dropped,
        # nothing sent twice.
        _, slabs, tables = self._setup()
        for r in range(4):
            total = sum(
                t.fwd_send_total
                + sum(p.numel for pieces in t.local_forward.values() for p in pieces)
                for t in tables[r]
            )
            slab = slabs[0][r]
            assert total == slab.extents[0] * slab.extents[1]

    def test_uneven_shards_still_route_every_byte(self) -> None:
        rows, cols, world = 70, 32, 4
        items = [_whole(0, 0, (rows, cols))]
        scheduled = build_scheduled_items(items)
        assign_residents(scheduled, world=world)
        assign_waves(scheduled, num_waves=1)
        slabs: dict[int, Sequence[RankSlab]] = {
            0: _uneven_row_sharded((rows, cols), world)
        }
        tables = {
            r: build_wave_tables(scheduled, slabs, world, r, 1) for r in range(world)
        }
        resident = scheduled[0].resident
        assembled = sum(p.numel for p, _ in tables[resident][0].assembly[0])
        assembled += sum(p.numel for p in tables[resident][0].local_forward.get(0, []))
        assert assembled == rows * cols


class TestReplicationGuard:
    def test_identical_slabs_are_detected(self) -> None:
        # Two ranks holding the same region means replication inside the routing
        # group. Forward would double-count and reverse would update one copy.
        slabs = [
            RankSlab(rank=0, offsets=(0, 0), extents=(32, 32)),
            RankSlab(rank=1, offsets=(32, 0), extents=(32, 32)),
            RankSlab(rank=2, offsets=(0, 0), extents=(32, 32)),
        ]
        assert duplicate_slab_groups(slabs) == [[0, 2]]

    def test_distinct_slabs_are_clean(self) -> None:
        assert duplicate_slab_groups(_row_sharded((64, 32), 4)) == []


class TestScheduleIntegration:
    def test_residents_are_within_the_routing_group(self) -> None:
        scheduled, _, _ = TestWaveTables._setup(world=4)
        assert all(0 <= s.resident < 4 for s in scheduled)

    def test_every_item_appears_in_exactly_one_wave_table(self) -> None:
        scheduled, _, tables = TestWaveTables._setup()
        seen = [
            item.item_id
            for rank_tables in tables.values()
            for t in rank_tables
            for item in t.my_items
        ]
        assert sorted(seen) == sorted(s.spec.item_id for s in scheduled)

    def test_scheduled_item_wraps_spec_cleanly(self) -> None:
        s = ScheduledItem(spec=_whole(0, 0, (8, 8)))
        assert s.resident == -1 and s.wave == -1


class TestReplicatedRouting:
    """Replication inside the routing group: one canonical source, all replicas updated.

    This is HSDP (two shard groups holding the same data) and, under expert
    parallelism, weights whose mesh replicates over an axis the routing group spans.
    Getting it wrong is silent: double-counting in the forward direction, or replicas
    drifting apart because only one of them received the update.
    """

    @staticmethod
    def _replicated_slabs(
        global_shape: tuple[int, ...], shard_world: int, replicas: int
    ) -> list[RankSlab]:
        """`shard_world` distinct regions, each held by `replicas` ranks."""
        rows = global_shape[0]
        per = rows // shard_world
        slabs = []
        rank = 0
        for rep in range(replicas):
            for i in range(shard_world):
                slabs.append(
                    RankSlab(
                        rank=rank, offsets=(i * per, 0), extents=(per, global_shape[1])
                    )
                )
                rank += 1
        return slabs

    def _setup(
        self, shard_world: int = 2, replicas: int = 2, shape: tuple[int, int] = (32, 16)
    ) -> tuple[int, list[RankSlab], list[ScheduledItem], dict[int, list[WaveTable]]]:
        world = shard_world * replicas
        slabs = self._replicated_slabs(shape, shard_world, replicas)
        items = [_whole(0, 0, shape)]
        scheduled = build_scheduled_items(items)
        assign_residents(scheduled, world=world)
        assign_waves(scheduled, num_waves=1)
        tables = {
            r: build_wave_tables(scheduled, {0: slabs}, world, r, 1)
            for r in range(world)
        }
        return world, slabs, scheduled, tables

    def test_replication_is_detected(self) -> None:
        _, slabs, _, _ = self._setup()
        assert duplicate_slab_groups(slabs) == [[0, 2], [1, 3]]

    @pytest.mark.parametrize("resident", [0, 1, 2, 3])
    def test_resident_replica_preferred_even_when_not_lowest_rank(
        self, resident: int
    ) -> None:
        slabs = self._replicated_slabs((32, 16), 2, 2)
        scheduled = [
            ScheduledItem(spec=_whole(0, 0, (32, 16)), resident=resident, wave=0)
        ]
        tables = [
            build_wave_tables(scheduled, {0: slabs}, 4, rank, 1)[0] for rank in range(4)
        ]
        local = tables[resident].local_forward[0]
        assert len(local) == 1 and local[0].src == resident
        network = [
            piece
            for entries in tables[resident].assembly.values()
            for piece, _ in entries
        ]
        assert len(network) == 1 and network[0].src == 1 - resident % 2
        assert local[0].numel + network[0].numel == 32 * 16
        for rank, table in enumerate(tables):
            assert table.rev_recv_total + table.local_reverse_total == 16 * 16
            for peer in range(4):
                assert table.fwd_send_splits[peer] == tables[peer].fwd_recv_splits[rank]
                assert table.rev_send_splits[peer] == tables[peer].rev_recv_splits[rank]

    def test_fully_replicated_forward_never_uses_network(self) -> None:
        shape = (8, 4)
        slabs = [
            RankSlab(rank=rank, offsets=(0, 0), extents=shape) for rank in range(3)
        ]
        scheduled = [ScheduledItem(spec=_whole(0, 0, shape), resident=2, wave=0)]
        tables = [
            build_wave_tables(scheduled, {0: slabs}, 3, rank, 1)[0] for rank in range(3)
        ]
        assert all(
            table.fwd_send_total == table.fwd_recv_total == 0 for table in tables
        )
        assert tables[2].local_forward[0][0].src == 2
        assert tables[2].local_reverse_total == 32
        assert tables[0].rev_recv_total == tables[1].rev_recv_total == 32
        assert all(not table.forward_communication for table in tables)
        assert all(table.reverse_communication for table in tables)

    def test_idle_rank_participates_when_other_ranks_exchange(self) -> None:
        slabs = [
            RankSlab(rank=0, offsets=(0, 0), extents=(4, 4)),
            RankSlab(rank=1, offsets=(4, 0), extents=(4, 4)),
            RankSlab(rank=2, offsets=(8, 0), extents=(0, 4)),
        ]
        scheduled = [ScheduledItem(spec=_whole(0, 0, (8, 4)), resident=0, wave=0)]
        tables = [
            build_wave_tables(scheduled, {0: slabs}, 3, rank, 1)[0] for rank in range(3)
        ]
        idle = tables[2]
        assert idle.fwd_send_total == idle.fwd_recv_total == 0
        assert idle.rev_send_total == idle.rev_recv_total == 0
        assert all(
            table.forward_communication and table.reverse_communication
            for table in tables
        )

    def test_every_phase_skipped_when_residents_own_all_pieces(self) -> None:
        slabs = _row_sharded((8, 4), 2)
        items = [
            _item(rank, 0, (slice(4 * rank, 4 * rank + 4), slice(0, 4)), (4, 4))
            for rank in range(2)
        ]
        scheduled = [
            ScheduledItem(spec=item, resident=rank, wave=0)
            for rank, item in enumerate(items)
        ]
        tables = [
            build_wave_tables(scheduled, {0: slabs}, 2, rank, 1)[0] for rank in range(2)
        ]
        for table in tables:
            assert not table.forward_communication and not table.reverse_communication
            assert table.fwd_send_total == table.fwd_recv_total == 0
            assert table.rev_send_total == table.rev_recv_total == 0
            assert table.local_reverse_total == 16

    def test_slabs_still_tile_when_replicated(self) -> None:
        # Tiling is a property of the DISTINCT regions; replicas are not overlaps.
        _, slabs, _, _ = self._setup()
        assert slabs_cover_exactly(slabs, (32, 16))

    def test_forward_takes_each_region_exactly_once(self) -> None:
        # The resident must assemble the matrix once, not once per replica.
        world, _, scheduled, tables = self._setup()
        resident = scheduled[0].resident
        assembled = sum(p.numel for p, _ in tables[resident][0].assembly.get(0, []))
        assembled += sum(p.numel for p in tables[resident][0].local_forward.get(0, []))
        assert assembled == 32 * 16

    def test_only_canonical_sources_send_forward(self) -> None:
        # The resident's replica is local; other regions use the lowest rank.
        world, _, scheduled, tables = self._setup()
        resident = scheduled[0].resident
        senders = [r for r in range(world) if tables[r][0].fwd_send_total > 0]
        assert senders == [1 - resident % 2]
        local = tables[resident][0].local_forward[0]
        assert len(local) == 1 and local[0].src == resident

    def test_reverse_reaches_every_replica(self) -> None:
        # Every rank holding a region must receive its update, or the copies diverge.
        world, slabs, _, tables = self._setup()
        for r in range(world):
            got = tables[r][0].rev_recv_total + tables[r][0].local_reverse_total
            expected = slabs[r].extents[0] * slabs[r].extents[1]
            assert got == expected, f"rank {r} received {got}, owns {expected}"

    def test_reverse_ships_more_than_forward_under_replication(self) -> None:
        # The asymmetry is the point: forward is momentum/world, reverse fans out.
        world, _, scheduled, tables = self._setup()
        resident = scheduled[0].resident
        t = tables[resident][0]
        local = t.local_reverse_total
        assert t.rev_send_total + local == 2 * (t.fwd_recv_total + local)

    def test_reverse_splits_are_transposes_under_replication(self) -> None:
        world, _, _, tables = self._setup()
        for a in range(world):
            for b in range(world):
                assert (
                    tables[a][0].rev_send_splits[b] == tables[b][0].rev_recv_splits[a]
                )
