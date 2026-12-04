"""Resident assignment and wave partitioning for the matrix-resident Muon scheme.

``assign_residents`` and ``assign_waves`` adapt the llm-foundry algorithms
(``composer/optim/muon_schedule.py``): pure integer Python, no torch, every ordering an
explicit sort. Every rank runs them on identical metadata, so the result is identical
everywhere -- ``schedule_fingerprint`` lets callers assert that cheaply rather than
trust it.

What is *not* ported is ``build_wave_table``: it derives source ranks from
``flat_start // shard_numel`` against uniform flat shard boundaries, which is the
GigaFSDP super-tensor layout baked into the table builder. torchtitan derives the same
information from DTensor placements instead (design doc section 2), and uses owner locality to break equal-compute-load ties.

The scheduling state (``resident``, ``wave``) is kept in a mutable ``ScheduledItem``
wrapper rather than on ``ItemSpec``, which stays frozen and purely descriptive.
"""

from __future__ import annotations

import hashlib
import heapq
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from torchtitan.components.muon.items import ItemSpec

if TYPE_CHECKING:
    from torchtitan.components.muon.routing import RankSlab

__all__ = [
    "ScheduledItem",
    "assign_residents",
    "assign_waves",
    "schedule_fingerprint",
    "build_scheduled_items",
]


@dataclass
class ScheduledItem:
    """An item plus where and when it is orthogonalized."""

    spec: ItemSpec
    resident: int = -1
    wave: int = -1

    @property
    def cost(self) -> int:
        """Newton-Schulz cost, what resident assignment balances."""
        return self.spec.cost

    @property
    def bytes(self) -> int:
        """Wire size, what wave partitioning balances (fp32 on the wire)."""
        return self.spec.numel * 4


def build_scheduled_items(specs: Sequence[ItemSpec]) -> list[ScheduledItem]:
    """Wrap specs in schedule order. Sorted by item_id so every rank agrees."""
    return [ScheduledItem(spec=s) for s in sorted(specs, key=lambda s: s.item_id)]


def assign_residents(
    items: list["ScheduledItem"],
    world: int,
    refine_below: int = 4000,
    *,
    slabs_by_param: Mapping[int, Sequence[RankSlab]] | None = None,
) -> None:
    """Heap-LPT by NS cost over all hybrid ranks; for small item counts a
    best-improvement local search (single moves + pairwise swaps out of the
    hottest bin) polishes the tail. Equal-load ranks prefer fewer remote elements
    when ownership geometry is supplied, then rank order. Strict compute-load
    improvements still take precedence during refinement.
    """
    if type(world) is not int or world < 1:
        raise ValueError("Muon resident assignment requires a positive world size")
    order = sorted(range(len(items)), key=lambda i: (-items[i].cost, i))
    heap: list[tuple[int, int]] = [(0, b) for b in range(world)]
    heapq.heapify(heap)
    for i in order:
        load, b = heapq.heappop(heap)
        if slabs_by_param is not None and heap and heap[0][0] == load:
            # Import here because routing itself imports ScheduledItem.
            from torchtitan.components.muon.routing import pieces_for_item

            tied = [(load, b)]
            while heap and heap[0][0] == load:
                tied.append(heapq.heappop(heap))
            item = items[i].spec
            pieces = pieces_for_item(
                item,
                slabs_by_param if item.sources else slabs_by_param[item.param_idx],
            )

            # Each locally owned region saves its size on both forward and return.
            local_elements: dict[int, int] = {}
            for piece in pieces:
                local_elements[piece.src] = (
                    local_elements.get(piece.src, 0) + piece.numel
                )
            b = min(
                (rank for _, rank in tied),
                key=lambda rank: (-local_elements.get(rank, 0), rank),
            )
            for entry in tied:
                if entry[1] != b:
                    heapq.heappush(heap, entry)
        items[i].resident = b
        heapq.heappush(heap, (load + items[i].cost, b))

    if len(items) > refine_below or world <= 1:
        return
    loads = [0] * world
    for it in items:
        loads[it.resident] += it.cost
    for _ in range(50):
        hot = max(range(world), key=lambda b: loads[b])
        cur = loads[hot]
        best: tuple[int, str, int, int] | None = None
        hot_items = [i for i, it in enumerate(items) if it.resident == hot]
        others = sorted(range(world), key=lambda b: loads[b])
        for i in hot_items:
            ci = items[i].cost
            for b in others:
                if b == hot:
                    continue
                span = max(loads[b] + ci, cur - ci)
                if span < cur and (best is None or span < best[0]):
                    best = (span, "move", i, b)
        for i in hot_items:
            ci = items[i].cost
            for j, jt in enumerate(items):
                if jt.resident == hot:
                    continue
                d = ci - jt.cost
                if d <= 0:
                    continue
                span = max(cur - d, loads[jt.resident] + d)
                if span < cur and (best is None or span < best[0]):
                    best = (span, "swap", i, j)
        if best is None:
            break
        _, kind, i, j = best
        if kind == "move":
            loads[items[i].resident] -= items[i].cost
            items[i].resident = j
            loads[j] += items[i].cost
        else:
            bi, bj = items[i].resident, items[j].resident
            loads[bi] += items[j].cost - items[i].cost
            loads[bj] += items[i].cost - items[j].cost
            items[i].resident, items[j].resident = bj, bi


def assign_waves(items: list["ScheduledItem"], num_waves: int) -> int:
    """Byte-balanced waves, iterating items by cost desc so the dominant
    matrices land in wave 0. Returns the effective wave count."""
    if not items:
        return 0
    num_waves = max(1, min(num_waves, len(items)))
    quota = sum(it.bytes for it in items) / num_waves
    loads = [0] * num_waves
    for i in sorted(range(len(items)), key=lambda index: (-items[index].cost, index)):
        it = items[i]
        w = next((w for w in range(num_waves) if loads[w] < quota), num_waves - 1)
        it.wave = w
        loads[w] += it.bytes
    return num_waves


def schedule_fingerprint(
    items: Sequence[ScheduledItem],
    group_ranks: Sequence[int] = (),
    context: Sequence[tuple[str, object]] = (),
) -> str:
    """Stable digest of the full schedule and the configuration around it.

    The schedule is a pure function of metadata that must be identical on every rank; a
    mismatch means the item lowering diverged, which would corrupt the all-to-all
    silently. Broadcasting this digest turns that into a loud init failure.

    ``context`` carries whatever else must agree but does not shape the tables --
    dtypes and, importantly, the per-group hyperparameters. A parameter-group pattern
    that matched differently on different ranks would give one rank a different
    learning rate, and nothing else in the system would notice: the collectives would
    still line up, the tests would still pass, and the model would train slightly wrong
    forever. Upstream torchtitan's DistMuon puts its group signature in the same digest
    (``dist_muon.py:465``) for the same reason.
    """
    h = hashlib.sha256()
    # Membership is part of the schedule: two ranks that agreed on the item list but
    # disagreed on the routing group would build incompatible tables. llm-foundry
    # hashed PG membership for the same reason.
    h.update(f"G{list(group_ranks)};".encode())
    for key, value in context:
        h.update(f"C{key}={value!r};".encode())
    for it in items:
        s = it.spec
        h.update(
            f"{s.item_id}:{s.param_idx}:{s.fqn}:{s.expert_idx}:"
            f"{s.block_shape}:{s.slices}:{s.sources}:{it.resident}:{it.wave};".encode()
        )
    return h.hexdigest()
