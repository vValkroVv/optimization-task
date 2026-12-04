"""Ownership coverage, wire order and exact arithmetic for shardwise apply."""

from __future__ import annotations

from typing import cast
from unittest.mock import MagicMock, patch

import pytest
import torch

from torchtitan.components.muon.muon import Muon
from torchtitan.components.muon.routing import LocalPieceView, Piece, WaveTable
from torchtitan.components.muon.shard_updates import ShardUpdatePlan


def piece(idx: int, start: int, stop: int, *, flat: bool = False) -> Piece:
    ranges = ((start, stop),)
    descriptor = LocalPieceView(
        idx,
        ranges,
        (slice(start, stop),),
        (start, (stop - start,), (1,)) if flat else None,
    )
    return Piece(idx, 0, ranges, local=descriptor)


@pytest.mark.parametrize("flat", [False, True])
def test_plan_handles_remote_and_local_runs_and_storage_offsets(flat: bool) -> None:
    params = {0: torch.empty(12)[3:9], 1: torch.empty(4)}
    first = WaveTable(0, rev_recv_copies=[(piece(0, 2, 5, flat=flat), 3)])
    second = WaveTable(
        1,
        rev_recv_copies=[(piece(0, 5, 6, flat=flat), 1)],
        local_reverse={0: [(piece(0, 0, 2, flat=flat), 0)], 1: [(piece(1, 0, 4), 2)]},
    )
    plan = ShardUpdatePlan.build([first, second], params)
    assert plan.eligible == {0}
    buffers = {0: torch.full((6,), -1.0)}
    for batch, data in zip(
        plan.batches, [[0, 0, 0, 2, 3, 4], [], [0, 5], [0, 1, 8, 8, 8, 8]], strict=True
    ):
        batch.unpack(torch.tensor(data, dtype=torch.bfloat16), buffers)
        if batch is plan.batches[0]:
            assert buffers[0].tolist() == [-1, -1, 2, 3, 4, -1]
    assert buffers[0].tolist() == list(range(6))
    assert [b.ready for b in plan.batches] == [[], [], [], [0]]
    assert plan.batches[-1].separate == second.local_reverse[1]


@pytest.mark.parametrize("spans", [[(0, 3), (2, 5)], [(0, 2), (4, 6)], [(0, 6)]])
def test_holes_overlaps_padding_and_single_pieces_stay_separate(
    spans: list[tuple[int, int]],
) -> None:
    entries = [(piece(0, a, b), 0) for a, b in spans]
    plan = ShardUpdatePlan.build(
        [WaveTable(0, rev_recv_copies=entries)], {0: torch.empty(6)}
    )
    assert not plan.eligible
    assert plan.batches[0].separate == entries


def test_strided_target_stays_separate_and_large_offsets_are_exact() -> None:
    pairs = [(piece(0, 0, 3), 0), (piece(0, 3, 6), 3)]
    plan = ShardUpdatePlan.build(
        [WaveTable(0, rev_recv_copies=pairs)], {0: torch.empty(12)[::2]}
    )
    assert plan.batches[0].separate == pairs
    end = 2**31 + 19
    table = WaveTable(
        0, rev_recv_copies=[(piece(0, 2**31, end), 2**31), (piece(0, 0, 2**31), 0)]
    )
    plan = ShardUpdatePlan.build([table], {0: torch.empty(end, device="meta")})
    assert plan.eligible == {0}
    assert plan.batches[0].copies[0][1:] == (2**31, 2**31)


def test_mismatched_wire_and_local_extents_fail_during_planning() -> None:
    descriptor = piece(0, 0, 1).local
    malformed = Piece(0, 0, ((0, 2),), local=descriptor)
    table = WaveTable(0, rev_recv_copies=[(malformed, 0), (piece(0, 2, 4), 2)])
    with pytest.raises(
        AssertionError, match="routing piece and local view differ in size"
    ):
        ShardUpdatePlan.build([table], {0: torch.empty(4)})


def test_fast_path_rechecks_live_storage() -> None:
    plan = ShardUpdatePlan([], {0, 1})
    storage = torch.zeros(12)
    params = {0: storage[:6], 1: storage[6:]}
    combined = {i: p.clone() for i, p in params.items()}
    hypers = {i: dict(lr=0.25, weight_decay=0.0, cautious=False) for i in params}

    def scratch() -> dict[int, torch.Tensor]:
        return plan.scratch_views(params, combined, hypers, torch.bfloat16)

    assert scratch()[0].data_ptr() == combined[0].data_ptr()
    params[1] = storage[::2]
    assert not scratch()
    params[1] = torch.zeros(12)[::2]
    assert scratch().keys() == {0}
    params[1] = storage[6:]
    hypers[0]["cautious"] = True
    assert scratch().keys() == {1}


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
@pytest.mark.parametrize("mode", ["plain", "metrics", "diagnostics", "cautious"])
def test_step_uses_live_groups_and_counts_bad_updates_once(
    device: str | torch.device, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = [torch.arange(1, 7, device=device, dtype=torch.float32) for _ in range(2)]
    pieces = [
        [(piece(0, 3, 6), 0), (piece(1, 0, 3), 3)],
        [(piece(0, 0, 3), 0), (piece(1, 3, 6), 3)],
    ]
    tables = [
        WaveTable(
            i,
            local_reverse={0: entries},
            forward_communication=False,
            reverse_communication=False,
        )
        for i, entries in enumerate(pieces)
    ]
    source = torch.tensor(
        [[1, 2, float("nan"), 4, 5, 6], [-1, float("inf"), 3, -4, -5, -6]],
        dtype=torch.bfloat16,
        device=device,
    )

    def run(batched: bool) -> tuple[list[torch.Tensor], list[int], list[int]]:
        views = {i: p.clone() for i, p in enumerate(params)}
        # The real optimizer owns tripwire counters, per-group math and diagnostic recording.
        opt = Muon([p.reshape(2, 3) for p in views.values()], fqns=["a", "b"])
        opt.wire_dtype = source.dtype
        opt._local_views = views
        opt._wave_tables = tables
        opt._shard_updates = ShardUpdatePlan.build(tables, views) if batched else None
        monkeypatch.setattr(
            opt,
            "_ortho_resident",
            lambda table, recv, rev_send: cast(
                torch.Tensor, opt._local_update_buffer
            ).copy_(source[table.wave]),
        )
        opt._hypers_by_param = {
            i: dict(lr=0.25, weight_decay=0.0, cautious=mode == "cautious")
            for i in views
        }
        opt._diag = {} if mode == "diagnostics" else None
        if mode == "metrics":
            opt._update_metrics["unused"] = MagicMock()
        with patch.object(opt, "_apply_update", wraps=opt._apply_update) as observe:
            for step in range(3):
                opt._hypers_by_param[0].update(
                    lr=step * 0.125, weight_decay=step * 0.01
                )
                opt._hypers_by_param[1].update(lr=step * 0.25, weight_decay=step * 0.02)
                opt._muon_step_routed(
                    {i: torch.empty_like(p) for i, p in views.items()}
                )
            sizes = [call.args[0].numel() for call in observe.call_args_list]
        assert opt._nonfinite_events is not None
        return list(views.values()), opt._nonfinite_events.tolist(), sizes

    expected, events, original_sizes = run(False)
    actual, actual_events, sizes = run(True)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    assert actual_events == events == [6, 0]
    assert original_sizes == [3] * 12
    assert sizes == ([6] * 6 if mode == "plain" else original_sizes)
