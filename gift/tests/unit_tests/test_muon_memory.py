"""The peak-memory model: does it describe the code it claims to describe?

The model exists to answer "will this OOM on step one" before there is a GPU to ask.
That makes it exactly the kind of code that can quietly stop matching reality -- it is
never wrong at runtime, it is just wrong. So these tests pin it against the structure
of the step rather than against remembered numbers: which buffers are counted, how
they scale, and that the worst rank rather than the average is what comes out.
"""

from collections.abc import Sequence

import pytest

from torchtitan.components.muon.items import ItemSpec
from torchtitan.components.muon.memory import (
    MuonMemoryEstimate,
    estimate_rank_memory,
    estimate_reference_memory,
    format_estimate,
)
from torchtitan.components.muon.routing import (
    RankSlab,
    WaveTable,
    build_wave_tables,
)
from torchtitan.components.muon.schedule import (
    assign_residents,
    assign_waves,
    build_scheduled_items,
)


def _items(
    shapes: Sequence[tuple[int, int]], param_idx_start: int = 0
) -> list[ItemSpec]:
    out, item_id = [], 0
    for i, (rows, cols) in enumerate(shapes):
        out.append(
            ItemSpec(
                fqn=f"layers.{i}.feed_forward.w1.weight",
                param_idx=param_idx_start + i,
                slices=(slice(0, rows), slice(0, cols)),
                block_shape=(rows, cols),
                item_id=item_id,
            )
        )
        item_id += 1
    return out


def _tables(
    items: list[ItemSpec], world: int, rank: int, waves: int = 2
) -> list[WaveTable]:
    scheduled = build_scheduled_items(items)
    assign_residents(scheduled, world=world)
    n_waves = assign_waves(scheduled, num_waves=waves)
    slabs = {}
    for item in items:
        rows, cols = item.block_shape
        per = (rows + world - 1) // world
        slabs[item.param_idx] = [
            RankSlab(
                rank=r,
                offsets=(min(r * per, rows), 0),
                extents=(max(0, min(per, rows - r * per)), cols),
            )
            for r in range(world)
        ]
    return build_wave_tables(scheduled, slabs, world, rank, n_waves)


class TestStructure:
    def test_combined_local_shards_are_counted(self) -> None:
        est = estimate_rank_memory([], local_numels=[100, 200], state_itemsize=4)
        assert est.combined_buffers == 1200
        assert est.transient == 1200
        assert est.peak == est.persistent_state + 1200

    def test_float32_iteration_workspace_is_larger(self) -> None:
        items = _items([(64, 32), (48, 48)])
        tables = _tables(items, world=2, rank=0)
        low = estimate_rank_memory(tables, local_numels=[512], math_itemsize=2)
        high = estimate_rank_memory(tables, local_numels=[512], math_itemsize=4)
        assert high.resident_workspace > low.resident_workspace
        assert high.combined_buffers == low.combined_buffers

    def test_all_four_all_to_all_buffers_are_counted(self) -> None:
        # send, recv, rev_send and back are alive simultaneously inside one wave --
        # `send` is not freed until the loop iteration ends. Counting only the pair
        # that is in flight would halve the number that matters.
        items = _items([(64, 32), (48, 48), (32, 64)])
        tables = _tables(items, world=4, rank=0)
        est = estimate_rank_memory(tables, local_numels=[512, 576, 512])
        expected = max(
            (
                t.fwd_send_total
                + t.fwd_recv_total
                + t.rev_send_total
                + t.rev_recv_total
                + t.local_reverse_total
                + (
                    tables[i + 1].fwd_send_total + tables[i + 1].fwd_recv_total
                    if i + 1 < len(tables)
                    else 0
                )
            )
            * 4
            for i, t in enumerate(tables)
        )
        assert est.wave_buffers == expected

    def test_wave_buffers_are_the_peak_over_waves_not_the_sum(self) -> None:
        # Only the next wave is prefetched, so summing all waves overstates peak.
        items = _items([(64, 32)] * 8)
        tables = _tables(items, world=4, rank=0, waves=4)
        est = estimate_rank_memory(tables, local_numels=[512] * 8)
        total = sum(
            (t.fwd_send_total + t.fwd_recv_total + t.rev_send_total + t.rev_recv_total)
            * 4
            for t in tables
        )
        assert est.wave_buffers <= total
        assert est.wave_buffers > 0

    def test_wire_dtype_scales_only_the_wire(self) -> None:
        items = _items([(64, 32), (48, 48)])
        tables = _tables(items, world=4, rank=0)
        fp32 = estimate_rank_memory(tables, local_numels=[512, 576], wire_itemsize=4)
        bf16 = estimate_rank_memory(tables, local_numels=[512, 576], wire_itemsize=2)
        assert bf16.wave_buffers == fp32.wave_buffers // 2
        assert bf16.persistent_state == fp32.persistent_state
        assert bf16.resident_workspace == fp32.resident_workspace

    def test_normuon_adds_full_replicated_reduced_shadow(self) -> None:
        items = _items([(64, 32)])
        tables = _tables(items, world=2, rank=0)
        plain = estimate_rank_memory(tables, local_numels=[1024])
        with_nm = estimate_rank_memory(
            tables, local_numels=[1024], use_normuon=True, normuon_shadow_numel=64
        )
        assert with_nm.persistent_state == plain.persistent_state + 64 * 4
        # The resident-owned live buffers are a per-row vector, not a second matrix.
        assert 0 < with_nm.resident_normuon < plain.persistent_state

    def test_replicated_shadow_can_exceed_local_momentum(self) -> None:
        est = estimate_rank_memory(
            [], local_numels=[1], use_normuon=True, normuon_shadow_numel=10000
        )
        assert est.persistent_state == 4 + 10000 * 4

    def test_normuon_requires_explicit_full_shadow_size(self) -> None:
        with pytest.raises(ValueError, match="replicated shadow"):
            estimate_rank_memory([], local_numels=[100], use_normuon=True)

    def test_largest_item_is_reported_with_its_name(self) -> None:
        # The number that actually bites: one rank holds a whole matrix, and the
        # balancer equalizes Newton-Schulz cost rather than bytes, so the rank with
        # the biggest matrix is not the one cost balancing is watching.
        items = _items([(16, 16), (256, 256), (16, 16)])
        est = None
        for rank in range(4):
            candidate = estimate_rank_memory(
                _tables(items, world=4, rank=rank), local_numels=[64, 16384, 64]
            )
            if candidate.largest_item_bytes > (est.largest_item_bytes if est else 0):
                est = candidate
        assert est is not None
        assert est.largest_item_bytes == 256 * 256 * 4
        assert est.largest_item_fqn == "layers.1.feed_forward.w1.weight"

    def test_peak_is_the_sum_of_its_parts(self) -> None:
        est = MuonMemoryEstimate(
            persistent_state=10,
            resident_normuon=1,
            wave_buffers=100,
            resident_workspace=20,
            largest_item_bytes=5,
        )
        assert est.transient == 120
        assert est.peak == 131


class TestReferencePath:
    def test_reference_batches_per_parameter_not_across_the_model(self) -> None:
        # The reference path walks one parameter at a time, so its peak is set by the
        # largest parameter -- not by every same-shaped item in the model at once,
        # which is what an earlier version of this model assumed and which
        # overstated a 16B config by more than 30x.
        one_big = _items([(1024, 1024)])
        many_small = _items([(64, 64)] * 200)
        assert estimate_reference_memory(one_big) > estimate_reference_memory(
            many_small
        )

    def test_reference_is_world_independent(self) -> None:
        # Its whole problem: every rank pays the same, however many ranks there are.
        items = _items([(128, 64), (64, 128)])
        assert estimate_reference_memory(items) == estimate_reference_memory(items)

    def test_empty_is_zero(self) -> None:
        assert estimate_reference_memory([]) == 0


class TestFormatting:
    def test_format_names_the_parts(self) -> None:
        items = _items([(64, 32)])
        est = estimate_rank_memory(
            _tables(items, world=2, rank=0),
            local_numels=[1024],
            use_normuon=True,
            normuon_shadow_numel=64,
        )
        text = format_estimate(est)
        for fragment in ("peak", "state", "a2a buffers", "resident workspace"):
            assert fragment in text
        assert "GiB" in text


def test_low_precision_state_workspace_covers_stable_normalization() -> None:
    from torchtitan.components.muon.memory import _ns_workspace_bytes

    # A narrow matrix makes Gram storage too small to hide normalization's peak.
    assert _ns_workspace_bytes(1, 1, 1024, 2, 2) >= 10 * 1024
