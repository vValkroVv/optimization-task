"""Assemble returned routing pieces that tile a complete local parameter shard."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import torch

from torchtitan.components.muon.routing import LocalPieceView, Piece, WaveTable


def piece_view(local: torch.Tensor, descriptor: LocalPieceView) -> torch.Tensor:
    if descriptor.flat is None:
        return local[descriptor.slices]
    offset, shape, strides = descriptor.flat
    return local.as_strided(shape, strides, local.storage_offset() + offset)


class _Fragment(NamedTuple):
    phase: int
    piece: Piece
    src: int
    dst: int


@dataclass
class ShardUpdateBatch:
    # (piece, wire offset, flat offset in the local shard).
    copies: list[tuple[Piece, int, int]] = field(default_factory=list)
    ready: list[int] = field(default_factory=list)
    separate: list[tuple[Piece, int]] = field(default_factory=list)

    def unpack(
        self,
        wire: torch.Tensor,
        buffers: dict[int, torch.Tensor],
    ) -> list[tuple[Piece, int]]:
        targets, updates = [], []
        separate = self.separate.copy()
        for piece, src, dst in self.copies:
            assert piece.local is not None
            buf = buffers.get(piece.local.param_idx)
            if buf is None:
                separate.append((piece, src))
            else:
                targets.append(buf.narrow(0, dst, piece.numel))
                updates.append(wire.narrow(0, src, piece.numel))
        if targets:
            torch._foreach_copy_(targets, updates)
        return separate


@dataclass
class ShardUpdatePlan:
    batches: list[ShardUpdateBatch]
    eligible: set[int]

    @classmethod
    def build(
        cls, tables: Sequence[WaveTable], local_params: dict[int, torch.Tensor]
    ) -> "ShardUpdatePlan":
        phases = [
            entries
            for table in tables
            for entries in (
                table.rev_recv_copies,
                [entry for pieces in table.local_reverse.values() for entry in pieces],
            )
        ]
        batches = [ShardUpdateBatch() for _ in phases]
        regions: dict[int, list[_Fragment]] = defaultdict(list)
        for phase, entries in enumerate(phases):
            for piece, src in entries:
                assert piece.local is not None
                idx = piece.local.param_idx
                param = local_params[idx]
                view = piece_view(param, piece.local)
                assert view.numel() == piece.numel, (
                    "routing piece and local view differ in size"
                )
                dst = int(view.storage_offset()) - int(param.storage_offset())
                if not param.is_contiguous() or not view.is_contiguous():
                    dst = -1
                regions[idx].append(_Fragment(phase, piece, src, dst))

        eligible = set()
        for idx, pieces in regions.items():
            # Equal total lengths alone would allow a hole paired with an overlap.
            cursor = 0
            for fragment in sorted(pieces, key=lambda entry: entry.dst):
                if fragment.dst != cursor:
                    break
                cursor += fragment.piece.numel
            else:
                if len(pieces) > 1 and cursor == local_params[idx].numel():
                    for phase, piece, src, dst in pieces:
                        batches[phase].copies.append((piece, src, dst))
                    batches[pieces[-1].phase].ready.append(idx)
                    eligible.add(idx)
                    continue
            for phase, piece, src, _ in pieces:
                batches[phase].separate.append((piece, src))
        return cls(batches, eligible)

    def scratch_views(
        self,
        params: dict[int, torch.Tensor],
        combined: dict[int, torch.Tensor],
        hypers: dict[int, dict],
        wire_dtype: torch.dtype,
    ) -> dict[int, torch.Tensor]:
        if not self.eligible or wire_dtype not in (torch.bfloat16, torch.float32):
            return {}
        # Delayed writes must preserve the legacy order for aliased parameters.
        spans = []
        for p in params.values():
            if p.numel():
                start = p.data_ptr()
                extent = p.numel()
                if not p.is_contiguous():
                    extent = 1 + sum(
                        (n - 1) * stride for n, stride in zip(p.shape, p.stride())
                    )
                spans.append((start, start + extent * p.element_size()))
        spans.sort()
        if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
            return {}
        # Each returned interval has already had its only forward read. Its
        # private Nesterov scratch can now hold the update at the same offset.
        limit = torch.finfo(torch.float32).max
        return {
            idx: combined[idx].view(-1)
            for idx in self.eligible
            if type(params[idx]) in (torch.Tensor, torch.nn.Parameter)
            and params[idx].dtype == torch.float32
            and params[idx].is_contiguous()
            and not params[idx].is_neg()
            and combined[idx].is_contiguous()
            and combined[idx].dtype in (wire_dtype, torch.float32)
            and not hypers[idx]["cautious"]
            and abs(hypers[idx]["lr"]) <= limit
            and abs(1 - hypers[idx]["weight_decay"]) <= limit
        }
