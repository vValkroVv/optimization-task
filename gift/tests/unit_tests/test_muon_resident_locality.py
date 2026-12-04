"""Deterministic resident locality without communication or CUDA."""

from __future__ import annotations

from dataclasses import replace

from torchtitan.components.muon.items import ItemSpec, LogicalSource
from torchtitan.components.muon.routing import RankSlab
from torchtitan.components.muon.schedule import (
    assign_residents,
    build_scheduled_items,
    schedule_fingerprint,
)


def items(count: int = 2) -> list[ItemSpec]:
    return [
        ItemSpec(f"p{i}", i, (slice(0, 4), slice(0, 4)), (4, 4), item_id=i)
        for i in range(count)
    ]


def test_equal_load_prefers_owner_without_changing_load_balance() -> None:
    scheduled = build_scheduled_items(items())
    slabs = {
        0: [RankSlab(1, (0, 0), (4, 4))],
        1: [RankSlab(0, (0, 0), (4, 4))],
    }
    assign_residents(scheduled, 2, slabs_by_param=slabs)
    assert [item.resident for item in scheduled] == [1, 0]


def test_locality_does_not_override_compute_balance() -> None:
    scheduled = build_scheduled_items(items())
    slabs = {i: [RankSlab(1, (0, 0), (4, 4))] for i in range(2)}
    assign_residents(scheduled, 2, slabs_by_param=slabs)
    assert [item.resident for item in scheduled] == [1, 0]


def test_no_geometry_preserves_rank_order() -> None:
    scheduled = build_scheduled_items(items())
    assign_residents(scheduled, 2)
    assert [item.resident for item in scheduled] == [0, 1]


def test_partial_ownership_prefers_larger_local_region() -> None:
    scheduled = build_scheduled_items(items(1))
    slabs = {0: [RankSlab(0, (0, 0), (1, 4)), RankSlab(1, (1, 0), (3, 4))]}
    assign_residents(scheduled, 2, slabs_by_param=slabs)
    assert scheduled[0].resident == 1


def test_replicas_keep_deterministic_tie_break() -> None:
    scheduled = build_scheduled_items(items(1))
    slabs = {0: [RankSlab(1, (0, 0), (4, 4)), RankSlab(0, (0, 0), (4, 4))]}
    assign_residents(scheduled, 2, slabs_by_param=slabs)
    assert scheduled[0].resident == 0


def test_joint_sources_use_all_source_owners() -> None:
    source = items(1)[0]
    joint = replace(
        source,
        sources=(
            LogicalSource(0, (slice(0, 1), slice(0, 4)), ((0, 1), (0, 4))),
            LogicalSource(1, (slice(0, 3), slice(0, 4)), ((1, 4), (0, 4))),
        ),
    )
    scheduled = build_scheduled_items([joint])
    slabs = {
        0: [RankSlab(0, (0, 0), (1, 4))],
        1: [RankSlab(1, (0, 0), (3, 4))],
    }
    assign_residents(scheduled, 2, slabs_by_param=slabs)
    assert scheduled[0].resident == 1


def test_fingerprint_includes_joint_source_mapping() -> None:
    original = items(1)[0]
    left = replace(
        original, sources=(LogicalSource(0, original.slices, ((0, 4), (0, 4))),)
    )
    right = replace(left, sources=(replace(left.sources[0], param_idx=1),))
    assert schedule_fingerprint(build_scheduled_items([left])) != schedule_fingerprint(
        build_scheduled_items([right])
    )
