"""All-to-all routing tables for the matrix-resident Muon scheme.

This module is **torch-free on purpose**. Every index computation the routing path
depends on lives here as integer arithmetic over plain tuples, so it is unit-testable
without a GPU, without a process group, and without torch at all. The tensor packing
and the collective itself live in ``muon.py``; if a number is wrong, it is wrong here,
where a CPU test can catch it.

The geometry it consumes is **reported, not re-derived**. Each rank asks torch for its
own local slab of a parameter (offset + extent in logical coordinates) and those slabs
are exchanged once at init. That sidesteps having to reimplement DTensor's split
convention, FSDP2's padding, and ``_StridedShard`` decoding -- three places where a
subtly wrong formula produces a silently corrupted matrix rather than an error.

Shape of one wave, per rank:

  send buffer   pieces I own, ordered by destination rank, then canonically
  ->  all_to_all_single(send_splits, recv_splits)
  recv buffer   pieces of the matrices I am resident for, ordered by source rank
  ->  assemble each item, one batched Newton-Schulz per shape group, scale
  ->  all_to_all_single with the splits swapped, recv buffer becomes the send buffer
  back buffer   update pieces for the slabs I own, same layout as the send buffer
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections.abc import Mapping, Sequence

from torchtitan.components.muon.items import ItemSpec
from torchtitan.components.muon.schedule import ScheduledItem

__all__ = [
    "RankSlab",
    "pieces_for_item",
    "local_source_ranges",
    "Piece",
    "WaveTable",
    "build_wave_tables",
    "slabs_cover_exactly",
    "duplicate_slab_groups",
]


@dataclass(frozen=True)
class RankSlab:
    """One rank's local region of one parameter, in the parameter's logical coordinates.

    ``offsets`` and ``extents`` are per logical dim. ``extents`` is the *unpadded*
    logical extent: FSDP2 pads the physical local buffer, and padding must never be
    routed, so anything beyond ``extents`` is excluded by construction.
    """

    rank: int
    offsets: tuple[int, ...]
    extents: tuple[int, ...]
    # Ragged storage is a flat interval within this rectangular TP/EP partition.
    flat_interval: tuple[int, int] | None = None

    def rectangles(self) -> list[RankSlab]:
        """Logical rectangles owned by this rank, with no per-element expansion."""
        if self.flat_interval is None:
            return [self]
        from torchtitan.components.muon.storage import interval_rectangles

        return [
            RankSlab(
                self.rank,
                tuple(offset + lo for offset, (lo, _) in zip(self.offsets, bounds)),
                tuple(hi - lo for lo, hi in bounds),
            )
            for bounds in interval_rectangles(self.extents, *self.flat_interval)
        ]

    @property
    def is_empty(self) -> bool:
        return any(e <= 0 for e in self.extents) or (
            self.flat_interval is not None
            and self.flat_interval[0] == self.flat_interval[1]
        )

    def bounds(self, dim: int) -> tuple[int, int]:
        return self.offsets[dim], self.offsets[dim] + self.extents[dim]


@dataclass(frozen=True)
class LocalPieceView:
    """Address of an ownership piece, relative to a live local tensor."""

    param_idx: int
    ranges: tuple[tuple[int, int], ...]
    slices: tuple[slice, ...]
    flat: tuple[int, tuple[int, ...], tuple[int, ...]] | None


@dataclass(frozen=True)
class Piece:
    """The part of one item that lives on one rank.

    ``ranges`` are half-open ``(lo, hi)`` per dim in **item-local** coordinates -- that
    is, relative to the item's own block, not to the parameter. The resident assembles
    a block by writing each piece at its ``ranges``; the owner extracts it by adding
    the item's parameter-space origin and subtracting its slab offset.
    """

    item_id: int
    src: int
    ranges: tuple[tuple[int, int], ...]
    # Joint sources address physical parameter storage separately from the matrix.
    source_param_idx: int | None = None
    source_ranges: tuple[tuple[int, int], ...] = ()
    local: LocalPieceView | None = field(default=None, compare=False, repr=False)

    def bind_local_view(self, item: ItemSpec, slab: RankSlab) -> Piece:
        ranges = local_source_ranges(item, self, slab)
        param_idx = (
            item.param_idx if self.source_param_idx is None else self.source_param_idx
        )
        flat = (
            _flat_descriptor(ranges, slab) if slab.flat_interval is not None else None
        )
        slices = tuple(slice(lo, hi) for lo, hi in ranges) if flat is None else ()
        return replace(self, local=LocalPieceView(param_idx, ranges, slices, flat))

    @property
    def numel(self) -> int:
        n = 1
        for lo, hi in self.ranges:
            n *= hi - lo
        return n


@dataclass
class WaveTable:
    """One rank's view of one wave's forward and reverse all-to-all.

    The two directions are described separately rather than as "the same table with the
    splits swapped", because they are only symmetric when nothing is replicated. When a
    parameter is replicated across ranks inside the routing group -- HSDP, or expert
    weights whose mesh replicates over an axis the routing group spans -- the forward
    direction must take each region from exactly ONE canonical source (or the resident
    would assemble the same bytes twice), while the reverse must deliver the update to
    EVERY replica (or the copies silently diverge). With no replication the two
    directions are exact transposes and this degenerates to the symmetric case.

    Canonical order is ``(resident, item_id, src)`` on both sides, so each rank derives
    a view that agrees with every other rank's without negotiation.
    """

    wave: int
    # forward: owners -> residents
    fwd_send_splits: list[int] = field(default_factory=list)
    fwd_send_copies: list[tuple[Piece, int]] = field(default_factory=list)
    fwd_recv_splits: list[int] = field(default_factory=list)
    # item_id -> [(piece, offset in the forward recv buffer)] for items resident here
    assembly: dict[int, list[tuple[Piece, int]]] = field(default_factory=dict)
    # reverse: residents -> every owner, replicas included
    rev_send_splits: list[int] = field(default_factory=list)
    # item_id -> [(piece, offset in the reverse send buffer)] for items resident here
    rev_send_layout: dict[int, list[tuple[Piece, int]]] = field(default_factory=dict)
    rev_recv_splits: list[int] = field(default_factory=list)
    rev_recv_copies: list[tuple[Piece, int]] = field(default_factory=list)
    my_items: list[ItemSpec] = field(default_factory=list)
    # Resident-owned pieces bypass the network and read combined momentum directly.
    local_forward: dict[int, list[Piece]] = field(default_factory=dict)
    # Resident-owned updates use a separate local buffer, with contiguous offsets.
    local_reverse: dict[int, list[tuple[Piece, int]]] = field(default_factory=dict)
    forward_communication: bool = True
    reverse_communication: bool = True

    @property
    def fwd_send_total(self) -> int:
        return sum(self.fwd_send_splits)

    @property
    def fwd_recv_total(self) -> int:
        return sum(self.fwd_recv_splits)

    @property
    def rev_send_total(self) -> int:
        return sum(self.rev_send_splits)

    @property
    def rev_recv_total(self) -> int:
        return sum(self.rev_recv_splits)

    @property
    def local_reverse_total(self) -> int:
        return sum(
            piece.numel
            for entries in self.local_reverse.values()
            for piece, _ in entries
        )


def _intersect(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int] | None:
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return (lo, hi) if lo < hi else None


def _item_bounds(item: ItemSpec) -> tuple[tuple[int, int], ...]:
    """The item's extent in parameter coordinates, per dim."""
    return tuple((s.start, s.stop) for s in item.slices)


def pieces_for_item(
    item: ItemSpec,
    slabs: Sequence[RankSlab] | Mapping[int, Sequence[RankSlab]],
) -> list[Piece]:
    """Split one item across the ranks that hold parts of it.

    Returned in canonical order (by source rank). A rank whose slab does not overlap
    the item contributes nothing.
    """
    pieces: list[Piece] = []
    if item.sources:
        if not isinstance(slabs, Mapping):
            raise ValueError("Joint items require slabs indexed by source parameter")
        for source in item.sources:
            if source.param_idx not in slabs:
                raise ValueError(f"Missing slabs for joint source {source.param_idx}")
            bounds = tuple((s.start, s.stop) for s in source.slices)
            for slab in sorted(
                [
                    region
                    for owner in slabs[source.param_idx]
                    for region in owner.rectangles()
                ],
                key=lambda s: s.rank,
            ):
                if len(slab.offsets) != len(bounds) or len(slab.extents) != len(bounds):
                    raise ValueError("Joint source and rank slab tensor ranks differ")
                if slab.is_empty:
                    continue
                overlaps = tuple(
                    _intersect(bound, slab.bounds(dim))
                    for dim, bound in enumerate(bounds)
                )
                if any(overlap is None for overlap in overlaps):
                    continue
                source_ranges = tuple(
                    overlap for overlap in overlaps if overlap is not None
                )
                matrix_ranges = tuple(
                    (
                        overlap[0] - bounds[-2 + dim][0] + destination[0],
                        overlap[1] - bounds[-2 + dim][0] + destination[0],
                    )
                    for dim, (overlap, destination) in enumerate(
                        zip(source_ranges[-2:], source.matrix_ranges)
                    )
                )
                pieces.append(
                    Piece(
                        item_id=item.item_id,
                        src=slab.rank,
                        ranges=matrix_ranges,
                        source_param_idx=source.param_idx,
                        source_ranges=source_ranges,
                    )
                )
        return sorted(pieces, key=lambda piece: piece.src)
    if isinstance(slabs, Mapping):
        slabs = slabs[item.param_idx]
    bounds = _item_bounds(item)
    for slab in sorted(
        [region for owner in slabs for region in owner.rectangles()],
        key=lambda s: s.rank,
    ):
        if slab.is_empty:
            continue
        ranges: list[tuple[int, int]] = []
        for dim, (lo, hi) in enumerate(bounds):
            overlap = _intersect((lo, hi), slab.bounds(dim))
            if overlap is None:
                break
            # Item-local coordinates: subtract the item's origin on this dim.
            ranges.append((overlap[0] - lo, overlap[1] - lo))
        else:
            pieces.append(
                Piece(
                    item_id=item.item_id,
                    src=slab.rank,
                    ranges=tuple(ranges),
                )
            )
    return pieces


def slabs_cover_exactly(slabs: Sequence[RankSlab], global_shape: Sequence[int]) -> bool:
    """True if the slabs tile the logical tensor exactly: no gap, no overlap.

    This is the self-check on reported geometry. Each rank reports its own slab, so a
    disagreement about the split convention, about padding, or about strided sharding
    shows up here as a failed tiling rather than as a corrupted matrix ten steps later.
    """
    slabs = _ownership_regions(slabs)
    if any(
        len(slab.offsets) != len(global_shape)
        or len(slab.extents) != len(global_shape)
        or any(
            o < 0 or e < 0 or o + e > size
            for o, e, size in zip(slab.offsets, slab.extents, global_shape)
        )
        for slab in slabs
    ):
        return False
    total = 1
    for d in global_shape:
        total *= d
    # Deduplicate first: replication means several ranks legitimately report the same
    # region, and the question is whether the DISTINCT regions tile the parameter.
    distinct: dict[tuple, RankSlab] = {}
    for slab in slabs:
        if not slab.is_empty:
            distinct.setdefault((slab.offsets, slab.extents), slab)
    covered = sum(_slab_numel(s) for s in distinct.values())
    if covered != total:
        return False
    # Sorted row starts let us stop once every remaining slab begins past this one.
    real = sorted(distinct.values(), key=lambda slab: slab.offsets)
    for i in range(len(real) - 1):
        a = real[i]
        row_end = a.offsets[0] + a.extents[0]
        for j in range(i + 1, len(real)):
            b = real[j]
            if b.offsets[0] >= row_end:
                break
            if all(
                _intersect(a.bounds(d), b.bounds(d)) is not None
                for d in range(1, len(global_shape))
            ):
                return False
    return True


def _slab_numel(slab: RankSlab) -> int:
    n = 1
    for e in slab.extents:
        n *= e
    return n


def duplicate_slab_groups(slabs: Sequence[RankSlab]) -> list[list[int]]:
    """Ranks holding byte-identical regions, grouped.

    Within one routing group this means replication: forward routing chooses one
    canonical source per region, and reverse routing updates every replica.
    """
    by_region: dict[tuple, list[int]] = {}
    for slab in _ownership_regions(slabs):
        if slab.is_empty:
            continue
        by_region.setdefault((slab.offsets, slab.extents), []).append(slab.rank)
    return [sorted(v) for v in by_region.values() if len(v) > 1]


def _ownership_regions(slabs: Sequence[RankSlab]) -> list[RankSlab]:
    """Decompose flat intervals; live replicas must report identical regions."""
    return [region for slab in slabs for region in slab.rectangles()]


def build_wave_tables(
    scheduled: Sequence[ScheduledItem],
    slabs_by_param: Mapping[int, Sequence[RankSlab]],
    world: int,
    my_rank: int,
    num_waves: int,
) -> list[WaveTable]:
    """Per-wave send/recv tables for ``my_rank``.

    Every rank runs this on identical inputs and derives its own view; the canonical
    ordering is what makes the two views agree without any negotiation.
    """
    tables: list[WaveTable] = []
    waves = sorted({s.wave for s in scheduled}) if scheduled else []
    for wave in waves:
        tables.append(_build_one_wave(scheduled, slabs_by_param, world, my_rank, wave))
    # Waves with no items on any rank still need a placeholder so wave indices line up.
    return tables[:num_waves] if num_waves else tables


def _canonical_sources(pieces: Sequence[Piece], *, resident: int) -> list[Piece]:
    """One piece per region: prefer the resident, otherwise the lowest rank.

    Under replication several ranks report the same region. Exactly one of them may
    feed the forward direction, or the resident would assemble those bytes twice.
    """
    best: dict[tuple, Piece] = {}
    for piece in pieces:
        key = piece.ranges
        if key not in best or (piece.src != resident, piece.src) < (
            best[key].src != resident,
            best[key].src,
        ):
            best[key] = piece
    return sorted(best.values(), key=lambda p: p.src)


def _build_one_wave(
    scheduled: Sequence[ScheduledItem],
    slabs_by_param: Mapping[int, Sequence[RankSlab]],
    world: int,
    my_rank: int,
    wave: int,
) -> WaveTable:
    wave_items = sorted(
        (s for s in scheduled if s.wave == wave),
        key=lambda s: (s.resident, s.spec.item_id),
    )

    # Forward: (owner, resident) -> canonical pieces.
    # Reverse: (resident, owner) -> every piece, so replicas all get the update.
    fwd: dict[tuple[int, int], list[Piece]] = {}
    rev: dict[tuple[int, int], list[Piece]] = {}
    local_slabs = {
        idx: slab
        for idx, owners in slabs_by_param.items()
        for slab in owners
        if slab.rank == my_rank
    }
    for sched in wave_items:
        item = sched.spec
        pieces = pieces_for_item(item, slabs_by_param)
        for i, piece in enumerate(pieces):
            if piece.src == my_rank:
                idx = (
                    item.param_idx
                    if piece.source_param_idx is None
                    else piece.source_param_idx
                )
                pieces[i] = piece.bind_local_view(item, local_slabs[idx])
        for piece in _canonical_sources(pieces, resident=sched.resident):
            fwd.setdefault((piece.src, sched.resident), []).append(piece)
        for piece in pieces:
            rev.setdefault((sched.resident, piece.src), []).append(piece)

    table = WaveTable(wave=wave)
    table.forward_communication = any(
        src != dst and pieces for (src, dst), pieces in fwd.items()
    )
    table.reverse_communication = any(
        src != dst and pieces for (src, dst), pieces in rev.items()
    )
    table.fwd_send_splits = [0] * world
    table.fwd_recv_splits = [0] * world
    table.rev_send_splits = [0] * world
    table.rev_recv_splits = [0] * world
    table.my_items = [s.spec for s in wave_items if s.resident == my_rank]
    for piece in fwd.get((my_rank, my_rank), []):
        table.local_forward.setdefault(piece.item_id, []).append(piece)
    local_off = 0
    for piece in rev.get((my_rank, my_rank), []):
        table.local_reverse.setdefault(piece.item_id, []).append((piece, local_off))
        local_off += piece.numel

    # Forward send: destination-major, canonical order within each pair.
    off = 0
    for dst in range(world):
        if dst == my_rank:
            continue
        for piece in fwd.get((my_rank, dst), []):
            table.fwd_send_copies.append((piece, off))
            off += piece.numel
            table.fwd_send_splits[dst] += piece.numel

    # Forward recv: source-major. Same sequence per (src, dst) pair as the sender laid
    # out, which is what makes the two views agree.
    off = 0
    for src in range(world):
        if src == my_rank:
            continue
        for piece in fwd.get((src, my_rank), []):
            table.assembly.setdefault(piece.item_id, []).append((piece, off))
            off += piece.numel
            table.fwd_recv_splits[src] += piece.numel

    # Reverse send (as resident): destination-major over the owners, replicas included.
    off = 0
    for dst in range(world):
        if dst == my_rank:
            continue
        for piece in rev.get((my_rank, dst), []):
            table.rev_send_layout.setdefault(piece.item_id, []).append((piece, off))
            off += piece.numel
            table.rev_send_splits[dst] += piece.numel

    # Reverse recv: source-major over the residents; these land on my own slabs.
    off = 0
    for src in range(world):
        if src == my_rank:
            continue
        for piece in rev.get((src, my_rank), []):
            table.rev_recv_copies.append((piece, off))
            off += piece.numel
            table.rev_recv_splits[src] += piece.numel

    return table


def local_source_ranges(
    item: ItemSpec, piece: Piece, slab: RankSlab
) -> tuple[tuple[int, int], ...]:
    """Where ``piece`` lives inside the owner's local buffer.

    Item-local -> parameter-space (add the item's origin) -> slab-local (subtract the
    slab's offset). Kept here rather than in the optimizer so it is covered by the same
    CPU tests as the rest of the index math.
    """
    if piece.source_param_idx is not None:
        if len(piece.source_ranges) != len(slab.offsets):
            raise ValueError("Joint source and local slab tensor ranks differ")
        return tuple(
            (lo - offset, hi - offset)
            for (lo, hi), offset in zip(piece.source_ranges, slab.offsets)
        )
    bounds = _item_bounds(item)
    out: list[tuple[int, int]] = []
    for dim, (lo, hi) in enumerate(piece.ranges):
        origin = bounds[dim][0]
        out.append((origin + lo - slab.offsets[dim], origin + hi - slab.offsets[dim]))
    return tuple(out)


def local_source_descriptor(
    item: ItemSpec, piece: Piece, slab: RankSlab
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Flat storage offset, shape and strides for a rectangular ownership piece.

    Ragged offsets are measured within the fixed partition. The returned descriptor
    can be used with ``as_strided`` on local flat storage for both packing and scatter.
    """
    return _flat_descriptor(local_source_ranges(item, piece, slab), slab)


def _flat_descriptor(
    ranges: tuple[tuple[int, int], ...], slab: RankSlab
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    strides = []
    stride = 1
    for extent in reversed(slab.extents):
        strides.append(stride)
        stride *= extent
    strides.reverse()
    offset = sum(lo * stride for (lo, _), stride in zip(ranges, strides))
    shape = tuple(hi - lo for lo, hi in ranges)
    if slab.flat_interval is not None:
        start, stop = slab.flat_interval
        last = offset + sum((size - 1) * stride for size, stride in zip(shape, strides))
        if offset < start or last >= stop:
            raise ValueError("Ownership piece lies outside local ragged storage")
        offset -= start
    return offset, shape, tuple(strides)
