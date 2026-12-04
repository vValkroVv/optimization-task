"""Main's fused expert storage must preserve separate gate/up Muon semantics."""

from typing import Any

import pytest
import torch

from torchtitan.components.muon import Muon, MuonSelection
from torchtitan.components.muon.items import lower_param

FQN = "layers.0.moe.experts.w13_E2FD"


def test_fused_expert_blocks_cover_storage_once() -> None:
    shape = (3, 2, 5, 7)
    items = lower_param(FQN, shape, 0, MuonSelection())
    covered = torch.zeros(shape, dtype=torch.int32)
    assert len(items) == 6
    for item in items:
        assert item.block_shape == (5, 7)
        covered[item.slices] += 1
    assert torch.all(covered == 1)
    assert MuonSelection().is_adamw("unrelated.weight", shape)
    assert MuonSelection().is_adamw(FQN, (3, 3, 5, 7))
    assert MuonSelection(adamw_patterns=("w13",)).is_adamw(FQN, shape)


@pytest.mark.parametrize("use_normuon", [False, True])
def test_fused_expert_updates_match_separate_gate_and_up(use_normuon: bool) -> None:
    torch.manual_seed(29)
    fused = torch.nn.Parameter(torch.randn(3, 2, 5, 7))
    separate = [torch.nn.Parameter(fused.detach()[:, i].clone()) for i in range(2)]
    kwargs: dict[str, Any] = dict(
        lr=0.01, weight_decay=0.1, use_normuon=use_normuon, ortho_dtype=torch.float32
    )
    opt = Muon([fused], fqns=[FQN], **kwargs)
    ref = Muon(separate, fqns=["moe.experts.w1_EFD", "moe.experts.w3_EFD"], **kwargs)
    for optimizer in (opt, ref):
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
    assert opt._is_muon == [True]
    for _ in range(3):
        grad = torch.randn_like(fused)
        fused.grad = grad
        for i, param in enumerate(separate):
            param.grad = grad[:, i].clone()
        opt.step()
        ref.step()
        torch.testing.assert_close(
            fused, torch.stack(tuple(separate), dim=1), rtol=0, atol=0
        )
    assert torch.count_nonzero(opt.state[fused]["momentum"]) > 0


@pytest.mark.parametrize("axis", range(4))
def test_fused_expert_routing_reassembles_each_matrix(axis: int) -> None:
    from torchtitan.components.muon.routing import (
        RankSlab,
        local_source_ranges,
        pieces_for_item,
    )

    shape = (3, 2, 5, 7)
    weight = torch.arange(3 * 2 * 5 * 7).reshape(shape)
    split = (shape[axis] + 1) // 2
    slabs = []
    local_weights = []
    for rank, (start, stop) in enumerate(((0, split), (split, shape[axis]))):
        offsets = [0] * 4
        offsets[axis] = start
        extents = list(shape)
        extents[axis] = stop - start
        slabs.append(RankSlab(rank, tuple(offsets), tuple(extents)))
        region = [slice(None)] * 4
        region[axis] = slice(start, stop)
        local_weights.append(weight[tuple(region)].clone())
    for item in lower_param(FQN, shape, 0, MuonSelection()):
        assembled = torch.empty(1, 1, 5, 7, dtype=weight.dtype)
        counts = torch.zeros_like(assembled)
        for piece in pieces_for_item(item, slabs):
            src = tuple(
                slice(lo, hi)
                for lo, hi in local_source_ranges(item, piece, slabs[piece.src])
            )
            dst = tuple(slice(lo, hi) for lo, hi in piece.ranges)
            assembled[dst] = local_weights[piece.src][src]
            counts[dst] += 1
        assert torch.all(counts == 1)
        torch.testing.assert_close(assembled, weight[item.slices], rtol=0, atol=0)
