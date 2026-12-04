"""CPU unit tests for Muon's item lowering and schedule.

These cover the layer that replaces llm-foundry's flat super-tensor metadata: what a
parameter decomposes into, and how those items are balanced across residents. Both are
pure functions of names, shapes and integers, so they need neither torch nor a
distributed environment.
"""

from collections.abc import Sequence
from typing import Any

import pytest

from torchtitan.components.muon.items import (
    NS_ITERS,
    HeadSplitSpec,
    ItemSpec,
    MuonSelection,
    derive_head_split_specs,
    lower_param,
    ns_cost,
)
from torchtitan.components.muon.schedule import (
    ScheduledItem,
    assign_residents,
    assign_waves,
    build_scheduled_items,
    schedule_fingerprint,
)


def _sel(**kwargs: Any) -> MuonSelection:
    return MuonSelection(**kwargs)


def _mla_specs(
    n_heads: int = 8, qk_nope: int = 128, v_dim: int = 128, **kwargs: Any
) -> dict[str, HeadSplitSpec]:
    return derive_head_split_specs(
        n_heads=n_heads, qk_nope_head_dim=qk_nope, v_head_dim=v_dim, **kwargs
    )


class TestSelection:
    @pytest.mark.parametrize(
        "fqn,shape",
        [
            ("layers.0.attention_norm.weight", (512,)),
            ("layers.0.attention.wq.bias", (512,)),
            ("tok_embeddings.weight", (1000, 512)),
            ("output.weight", (1000, 512)),
            ("layers.0.moe.router.gate.weight", (8, 512)),
        ],
    )
    def test_adamw_params_produce_no_items(
        self, fqn: str, shape: tuple[int, ...]
    ) -> None:
        assert lower_param(fqn, shape, 0, _sel()) == []

    def test_non_matrix_goes_to_adamw(self) -> None:
        # Newton-Schulz is only defined for matrices; a 1-D or 4-D tensor has no
        # business on the Muon path even if its name matches nothing.
        assert lower_param("layers.0.thing.weight", (7,), 0, _sel()) == []
        assert lower_param("layers.0.thing.weight", (2, 3, 4, 5), 0, _sel()) == []

    def test_plain_matrix_is_one_whole_item(self) -> None:
        items = lower_param("layers.0.feed_forward.w1.weight", (2048, 512), 0, _sel())
        assert len(items) == 1
        assert items[0].block_shape == (2048, 512)
        assert items[0].expert_idx is None


class TestExpertStacks:
    def test_expert_stack_yields_one_item_per_expert(self) -> None:
        items = lower_param("layers.0.moe.experts.w1_EFD", (16, 1024, 512), 0, _sel())
        assert len(items) == 16
        assert {it.block_shape for it in items} == {(1024, 512)}
        assert [it.expert_idx for it in items] == list(range(16))

    def test_expert_slices_select_one_expert_each(self) -> None:
        items = lower_param("layers.0.moe.experts.w2_EDF", (4, 8, 16), 0, _sel())
        assert items[2].slices == (slice(2, 3), slice(0, 8), slice(0, 16))

    def test_unrecognized_3d_is_adamw(self) -> None:
        # 3-D without an expert-marking name is not something Muon knows how to cut.
        assert lower_param("layers.0.weird.weight", (4, 8, 16), 0, _sel()) == []


class TestHeadSplit:
    def test_disabled_by_default(self) -> None:
        sel = _sel(head_split_specs=_mla_specs())
        # head_split_grouping is None, so specs are inert.
        items = lower_param("layers.0.attention.wq.weight", (1024, 512), 0, sel)
        assert len(items) == 1

    def test_row_split_partitions_rows(self) -> None:
        sel = _sel(
            head_split_specs=_mla_specs(n_heads=8), head_split_grouping="adjacent"
        )
        items = lower_param("layers.0.attention.wq.weight", (1024, 512), 0, sel)
        assert len(items) == 8
        assert all(it.block_shape == (128, 512) for it in items)
        assert items[0].slices == (slice(0, 128), slice(0, 512))
        assert items[7].slices == (slice(896, 1024), slice(0, 512))

    def test_column_split_partitions_columns(self) -> None:
        sel = _sel(
            head_split_specs=_mla_specs(n_heads=8), head_split_grouping="adjacent"
        )
        items = lower_param("layers.0.attention.wo.weight", (512, 1024), 0, sel)
        assert len(items) == 8
        assert all(it.block_shape == (512, 128) for it in items)
        assert items[1].slices == (slice(0, 512), slice(128, 256))

    def test_grouping_merges_adjacent_heads(self) -> None:
        sel = _sel(
            head_split_specs=_mla_specs(n_heads=8),
            head_split_grouping="adjacent",
            head_split_group_size=2,
        )
        items = lower_param("layers.0.attention.wq.weight", (1024, 512), 0, sel)
        assert len(items) == 4
        assert all(it.block_shape == (256, 512) for it in items)

    def test_blocks_tile_the_axis_exactly(self) -> None:
        sel = _sel(
            head_split_specs=_mla_specs(n_heads=8), head_split_grouping="adjacent"
        )
        items = lower_param("layers.0.attention.wq.weight", (1024, 512), 0, sel)
        covered = sorted((it.slices[0].start, it.slices[0].stop) for it in items)
        assert covered[0][0] == 0
        assert covered[-1][1] == 1024
        for (_, prev_stop), (next_start, _) in zip(covered, covered[1:]):
            assert prev_stop == next_start

    def test_indivisible_head_count_is_an_error(self) -> None:
        sel = _sel(
            head_split_specs=_mla_specs(n_heads=7), head_split_grouping="adjacent"
        )
        with pytest.raises(ValueError, match="not divisible"):
            lower_param("layers.0.attention.wq.weight", (1024, 512), 0, sel)

    def test_single_block_falls_back_to_whole_matrix(self) -> None:
        sel = _sel(
            head_split_specs={"wq": HeadSplitSpec(1)}, head_split_grouping="adjacent"
        )
        items = lower_param("layers.0.attention.wq.weight", (1024, 512), 0, sel)
        assert len(items) == 1
        assert items[0].block_shape == (1024, 512)

    def test_unimplemented_groupings_are_rejected(self) -> None:
        for grouping in ("interval", "random"):
            with pytest.raises(NotImplementedError):
                _sel(head_split_grouping=grouping)


class TestMLA:
    """MLA's latent down-projections have no head structure and must not be cut."""

    @pytest.mark.parametrize("leaf", ["wq_a", "wkv_a"])
    def test_latent_down_projections_are_never_split(self, leaf: str) -> None:
        # Regression guard: "wq" is a substring of "wq_a", so a substring-matching
        # rule would hand wq_a the wq spec and cut a matrix with no head structure.
        sel = _sel(head_split_specs=_mla_specs(), head_split_grouping="adjacent")
        items = lower_param(f"layers.0.attention.{leaf}.weight", (512, 2048), 0, sel)
        assert len(items) == 1
        assert items[0].block_shape == (512, 2048)

    def test_wq_b_is_head_split(self) -> None:
        sel = _sel(
            head_split_specs=_mla_specs(n_heads=8), head_split_grouping="adjacent"
        )
        items = lower_param("layers.0.attention.wq_b.weight", (1024, 512), 0, sel)
        assert len(items) == 8

    def test_wkv_b_splits_k_from_v(self) -> None:
        # Each head contributes a nope-K block and a V block, never one fused block:
        # in llm-foundry these were separate parameters (uk_proj / uv_proj) and were
        # therefore never coupled through a single polar factor.
        sel = _sel(
            head_split_specs=_mla_specs(n_heads=4, qk_nope=128, v_dim=64),
            head_split_grouping="adjacent",
        )
        rows = 4 * (128 + 64)
        items = lower_param("layers.0.attention.wkv_b.weight", (rows, 512), 0, sel)
        assert len(items) == 8
        shapes = [it.block_shape for it in items]
        assert shapes == [(128, 512), (64, 512)] * 4
        # K of head 1 starts right after V of head 0.
        assert items[2].slices[0] == slice(192, 320)

    def test_wkv_b_fusion_can_be_disabled(self) -> None:
        sel = _sel(
            head_split_specs=_mla_specs(
                n_heads=4, qk_nope=128, v_dim=64, split_kv_up_projection=False
            ),
            head_split_grouping="adjacent",
        )
        rows = 4 * (128 + 64)
        items = lower_param("layers.0.attention.wkv_b.weight", (rows, 512), 0, sel)
        assert len(items) == 4
        assert all(it.block_shape == (192, 512) for it in items)

    def test_grouping_with_kv_subsplit_is_rejected(self) -> None:
        # K0 V0 K1 V1 ... means grouped K blocks are not contiguous, so a slice-based
        # item cannot express them.
        sel = _sel(
            head_split_specs=_mla_specs(n_heads=4, qk_nope=128, v_dim=64),
            head_split_grouping="adjacent",
            head_split_group_size=2,
        )
        with pytest.raises(NotImplementedError, match="not contiguous"):
            lower_param("layers.0.attention.wkv_b.weight", (768, 512), 0, sel)

    def test_output_projection_is_ablatable(self) -> None:
        specs = _mla_specs(include_output_projection=False)
        assert "wo" not in specs
        assert "wq" in specs


class TestSpecDerivation:
    def test_gqa_uses_kv_head_count(self) -> None:
        specs = derive_head_split_specs(n_heads=32, n_kv_heads=8)
        assert specs["wq"].num_blocks == 32
        assert specs["wk"].num_blocks == 8
        assert specs["wv"].num_blocks == 8

    def test_output_projection_splits_on_columns(self) -> None:
        specs = derive_head_split_specs(n_heads=8)
        assert specs["wo"].dim == 1

    def test_fused_qkv_is_not_auto_derived(self) -> None:
        # FusedQKVLinear interleaves per KV group as [q..., k, v], so a uniform
        # per-head split is only well defined for some head configurations. It must be
        # configured explicitly rather than guessed.
        assert "wqkv" not in derive_head_split_specs(n_heads=8)

    def test_wkv_b_absent_without_mla_dims(self) -> None:
        assert "wkv_b" not in derive_head_split_specs(n_heads=8)


class TestCostModel:
    """``NS_ITERS * s^2 * (2l + s)``: two ``s^2 l`` matmuls and one ``s^3`` per step.

    Only ratios matter -- this balances resident assignment, nothing else -- but the
    ``s^3`` term is exactly what sets the ratio between a square matrix and a tall one,
    so it is not a constant factor that can be dropped.
    """

    def test_cost_is_symmetric_in_transpose(self) -> None:
        assert ns_cost(128, 512) == ns_cost(512, 128)

    def test_counts_both_matmul_families(self) -> None:
        # A square matrix does three s^3 matmuls per step, not one. The earlier
        # s^2*l model called it one and so understated every square projection by 3x
        # against the tall blocks it competes with for a resident slot.
        n = 512
        assert ns_cost(n, n) == 3 * ns_cost(n, n) // 3
        assert ns_cost(n, n) == NS_ITERS * n * n * (2 * n + n)
        # A very tall matrix is dominated by the s^2*l pair, so the s^3 term fades.
        tall = ns_cost(16, 65536)
        assert tall == pytest.approx(NS_ITERS * 16 * 16 * 2 * 65536, rel=1e-3)

    def test_head_split_reduces_cost_on_a_square_matrix(self) -> None:
        # Splitting rows into k blocks drops the short side, and the cost is quadratic
        # in it -- a large part of why head split is cheap as well as better
        # conditioned.
        k = 64
        whole = ns_cost(8192, 8192)
        split = k * ns_cost(8192 // k, 8192)
        assert split < whole
        # s goes 8192 -> 128 and l stays 8192, so per block s^2*(2l+s) falls by
        # 64^2 * (3*8192) / (2*8192 + 128); k blocks recover a factor k.
        expected = k * (NS_ITERS * 128 * 128 * (2 * 8192 + 128))
        assert split == expected

    def test_reduction_saturates_when_rows_are_already_the_short_side(self) -> None:
        # Once m/k drops below n, further splitting stops shrinking the short side as
        # fast, so it buys less than k.
        whole = ns_cost(1024, 512)
        split = 8 * ns_cost(128, 512)
        assert split < whole
        assert split * 8 > whole, "splitting should not look 8x cheaper than it is"


class TestSchedule:
    @staticmethod
    def _items(shapes: Sequence[tuple[int, int]]) -> list[ScheduledItem]:
        specs = [
            ItemSpec(
                fqn=f"p{i}",
                param_idx=i,
                slices=(slice(0, s[0]), slice(0, s[1])),
                block_shape=s,
                item_id=i,
            )
            for i, s in enumerate(shapes)
        ]
        return build_scheduled_items(specs)

    def test_residents_are_assigned_in_range(self) -> None:
        items = self._items([(128, 512)] * 20)
        assign_residents(items, world=4)
        assert all(0 <= it.resident < 4 for it in items)

    def test_equal_items_balance_exactly(self) -> None:
        items = self._items([(128, 512)] * 16)
        assign_residents(items, world=4)
        counts = [sum(it.resident == r for it in items) for r in range(4)]
        assert counts == [4, 4, 4, 4]

    def test_heavy_items_are_spread(self) -> None:
        # One dominant matrix plus many small ones: the big one must not share a bin
        # with a pile of small ones while another bin sits empty.
        items = self._items([(2048, 2048)] * 4 + [(64, 64)] * 8)
        assign_residents(items, world=4)
        heavy = [it.resident for it in items if it.spec.block_shape == (2048, 2048)]
        assert sorted(heavy) == [0, 1, 2, 3]

    def test_assignment_is_deterministic(self) -> None:
        shapes = [(128, 512), (2048, 2048), (64, 64), (512, 512)] * 5
        a, b = self._items(shapes), self._items(shapes)
        assign_residents(a, world=8)
        assign_residents(b, world=8)
        assert [it.resident for it in a] == [it.resident for it in b]

    def test_waves_cover_every_item(self) -> None:
        items = self._items([(128, 512)] * 20)
        n = assign_waves(items, num_waves=4)
        assert n == 4
        assert all(0 <= it.wave < n for it in items)
        assert {it.wave for it in items} == set(range(4))

    def test_costliest_item_lands_in_wave_zero(self) -> None:
        # Wave 0's orthogonalization is what later waves' communication overlaps, so
        # the dominant matrix has to start first.
        items = self._items([(64, 64)] * 10 + [(2048, 2048)])
        assign_waves(items, num_waves=4)
        biggest = next(it for it in items if it.spec.block_shape == (2048, 2048))
        assert biggest.wave == 0

    def test_wave_count_clamps_to_item_count(self) -> None:
        items = self._items([(64, 64)] * 2)
        assert assign_waves(items, num_waves=8) == 2

    def test_fingerprint_detects_divergence(self) -> None:
        a = self._items([(128, 512)] * 4)
        b = self._items([(128, 512)] * 4)
        assign_residents(a, world=2)
        assign_residents(b, world=2)
        assert schedule_fingerprint(a) == schedule_fingerprint(b)
        b[0].resident = (b[0].resident + 1) % 2
        assert schedule_fingerprint(a) != schedule_fingerprint(b)

    def test_fingerprint_detects_different_lowering(self) -> None:
        # Two ranks that lowered the same parameter differently would build
        # incompatible tables; the digest has to catch that at init.
        a = self._items([(128, 512), (128, 512)])
        b = self._items([(128, 512), (256, 512)])
        assert schedule_fingerprint(a) != schedule_fingerprint(b)


class TestScheduledItem:
    def test_bytes_tracks_wire_size(self) -> None:
        it = ScheduledItem(
            spec=ItemSpec(
                fqn="p",
                param_idx=0,
                slices=(slice(0, 4), slice(0, 8)),
                block_shape=(4, 8),
            )
        )
        assert it.bytes == 4 * 8 * 4


class TestAdamWExclusions:
    """Parameters that must never reach the Muon path on this repo's models."""

    @pytest.mark.parametrize(
        "fqn,shape",
        [
            # 2-D Linear weight on the delta rule's stability knob. Fixed-RMS Muon
            # kicks here can walk beta to the boundary, where the recurrent state
            # grows exponentially in sequence length within a single forward. The
            # shape rule alone does not exclude it.
            ("layers.0.attention.ba_proj.weight", (128, 2048)),
            ("layers.0.attention.A_log", (16,)),
        ],
    )
    def test_linear_attention_gating_stays_on_adamw(
        self, fqn: str, shape: tuple[int, ...]
    ) -> None:
        assert lower_param(fqn, shape, 0, _sel()) == []
