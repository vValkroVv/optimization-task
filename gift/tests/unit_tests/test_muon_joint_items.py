"""Logical joint item coordinates preserve matrix and source storage geometry."""

from typing import cast

import pytest

from torchtitan.components.muon.joint import (
    JointMatrix,
    JointPiece,
    lower_joint_matrices,
)


def test_interleaved_mla_projects_to_two_whole_logical_matrices() -> None:
    matrices = tuple(
        JointMatrix(
            name,
            tuple(
                JointPiece(
                    0,
                    (slice(head * 5 + offset, head * 5 + offset + width), slice(None)),
                )
                for head in range(3)
            ),
        )
        for name, offset, width in (("key", 0, 2), ("value", 2, 3))
    )
    items = lower_joint_matrices(matrices, [(15, 4)], ["packed"], item_id_start=7)
    assert [item.item_id for item in items] == [7, 8]
    assert [item.block_shape for item in items] == [(6, 4), (9, 4)]
    assert [item.fqn for item in items] == ["key", "value"]
    assert all(item.param_idx == 0 and item.slices == () for item in items)
    for item, offset, width in zip(items, (0, 2), (2, 3)):
        assert len(item.sources) == 3
        for head, source in enumerate(item.sources):
            assert source.param_idx == 0
            assert source.slices == (
                slice(head * 5 + offset, head * 5 + offset + width),
                slice(0, 4),
            )
            assert source.matrix_ranges == ((head * width, (head + 1) * width), (0, 4))


def test_column_concatenation_preserves_distinct_parameter_sources() -> None:
    item = lower_joint_matrices(
        [JointMatrix("joined", (JointPiece(1), JointPiece(0)), dim=1)],
        [(3, 2), (3, 4)],
        ["right", "left"],
    )[0]
    assert item.param_idx == 1
    assert item.block_shape == (3, 6)
    assert [source.param_idx for source in item.sources] == [1, 0]
    assert [source.matrix_ranges for source in item.sources] == [
        ((0, 3), (0, 4)),
        ((0, 3), (4, 6)),
    ]


def test_singleton_expert_sources_keep_all_parameter_axes() -> None:
    item = lower_joint_matrices(
        [JointMatrix("joined", (JointPiece(0), JointPiece(1)))],
        [(1, 1, 3, 4), (1, 2, 4)],
        ["left", "right"],
    )[0]
    assert item.block_shape == (5, 4)
    assert item.sources[0].slices == (
        slice(0, 1),
        slice(0, 1),
        slice(0, 3),
        slice(0, 4),
    )
    assert item.sources[1].matrix_ranges == ((3, 5), (0, 4))


@pytest.mark.parametrize("start", [-1, True, 2.5])
def test_joint_item_ids_reject_invalid_offsets(start: float | int) -> None:
    with pytest.raises(ValueError, match="nonnegative integer"):
        lower_joint_matrices([], [], [], item_id_start=cast(int, start))


def test_joint_lowering_checks_partition_before_publishing_items() -> None:
    with pytest.raises(ValueError, match="cover"):
        lower_joint_matrices(
            [JointMatrix("partial", (JointPiece(0, (slice(0, 1), slice(None))),))],
            [(3, 4)],
            ["projection"],
        )


def test_joint_routing_intersects_each_parameter_with_its_own_layout() -> None:
    from torchtitan.components.muon.routing import (
        RankSlab,
        local_source_ranges,
        pieces_for_item,
    )

    item = lower_joint_matrices(
        [JointMatrix("joined", (JointPiece(0), JointPiece(1)))],
        [(2, 4), (3, 4)],
        ["left", "right"],
    )[0]
    # The first source is split by columns, the second by rows.
    slabs = {
        0: [RankSlab(rank, (0, rank * 2), (2, 2)) for rank in range(2)],
        1: [RankSlab(0, (0, 0), (1, 4)), RankSlab(1, (1, 0), (2, 4))],
    }
    pieces = pieces_for_item(item, slabs)
    assert sum(piece.numel for piece in pieces) == item.numel
    expected = {
        (0, 0): (((0, 2), (0, 2)), ((0, 2), (0, 2))),
        (1, 0): (((0, 2), (2, 4)), ((0, 2), (0, 2))),
        (0, 1): (((2, 3), (0, 4)), ((0, 1), (0, 4))),
        (1, 1): (((3, 5), (0, 4)), ((0, 2), (0, 4))),
    }
    covered: set[tuple[int, int]] = set()
    for piece in pieces:
        assert piece.source_param_idx is not None
        slab = slabs[piece.source_param_idx][piece.src]
        assert (piece.ranges, local_source_ranges(item, piece, slab)) == expected[
            piece.src, piece.source_param_idx
        ]
        (row_lo, row_hi), (col_lo, col_hi) = piece.ranges
        cells = {
            (row, col) for row in range(row_lo, row_hi) for col in range(col_lo, col_hi)
        }
        assert not covered.intersection(cells)
        covered.update(cells)
    assert len(covered) == item.numel


def test_joint_routing_replication_delivers_every_source_and_skips_self_collectives() -> (
    None
):
    from torchtitan.components.muon.routing import RankSlab, build_wave_tables
    from torchtitan.components.muon.schedule import ScheduledItem

    item = lower_joint_matrices(
        [JointMatrix("joined", (JointPiece(0), JointPiece(1)))],
        [(2, 4), (3, 4)],
        ["left", "right"],
    )[0]
    slabs = {
        idx: [RankSlab(rank, (0, 0), shape) for rank in range(2)]
        for idx, shape in enumerate([(2, 4), (3, 4)])
    }
    tables = [
        build_wave_tables([ScheduledItem(item, resident=1, wave=0)], slabs, 2, rank, 1)[
            0
        ]
        for rank in range(2)
    ]
    resident = tables[1]
    assert sum(resident.fwd_recv_splits) == 0
    assert {
        piece.source_param_idx for piece in resident.local_forward[item.item_id]
    } == {0, 1}
    assert resident.local_reverse_total == item.numel
    assert tables[0].rev_recv_total == item.numel
    assert resident.rev_send_splits == [item.numel, 0]


def test_joint_routing_singleton_axes_remain_in_source_coordinates() -> None:
    from torchtitan.components.muon.routing import (
        RankSlab,
        local_source_ranges,
        pieces_for_item,
    )

    item = lower_joint_matrices(
        [JointMatrix("expert", (JointPiece(0),))], [(1, 3, 4)], ["expert_weight"]
    )[0]
    slab = RankSlab(0, (0, 0, 2), (1, 3, 2))
    piece = pieces_for_item(item, {0: [slab]})[0]
    assert piece.ranges == ((0, 3), (2, 4))
    assert local_source_ranges(item, piece, slab) == ((0, 1), (0, 3), (0, 2))
