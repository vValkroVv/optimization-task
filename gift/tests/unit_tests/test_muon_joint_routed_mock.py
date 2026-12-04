"""Simulate collective byte movement while executing real resident joint updates."""

import copy
import math
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, NoReturn
from unittest.mock import MagicMock

import pytest
import torch

from torchtitan.components.muon.joint import JointMatrix, JointPiece
from torchtitan.components.muon.muon import Muon
from torchtitan.components.muon.routing import RankSlab, build_wave_tables
from torchtitan.components.muon.schedule import (
    assign_residents,
    assign_waves,
    build_scheduled_items,
)


def _optimizer(weight: torch.nn.Parameter, use_normuon: bool) -> Muon:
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
    optimizer = Muon(
        [weight],
        fqns=["packed"],
        joint_specs=matrices,
        route=False,
        use_normuon=use_normuon,
        ortho_dtype=torch.float32,
        renorm_update_rms=True,
        renorm_max_scale=2.0,
        num_iters=8,
    )
    torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    optimizer._ensure_state(weight, 0)
    return optimizer


def _configure_virtual_rank(optimizer: Muon, rank: int, world: int) -> tuple[int, int]:
    rows = optimizer._param_of_index[0].shape[0]
    per_rank = math.ceil(rows / world)
    slabs = [
        RankSlab(
            owner,
            (min(owner * per_rank, rows), 0),
            (max(0, min(per_rank, rows - owner * per_rank)), 4),
        )
        for owner in range(world)
    ]
    optimizer._routing_rank = rank
    optimizer._routing_world = world
    optimizer._routing_group = MagicMock(spec=torch.distributed.ProcessGroup)
    optimizer._routing_ready = True
    optimizer._scheduled_params = {0}
    optimizer._slabs = {0: slabs}
    scheduled = build_scheduled_items(optimizer._routed_items)
    assign_residents(scheduled, world=world)
    waves = assign_waves(scheduled, num_waves=1)
    optimizer._wave_tables = build_wave_tables(
        scheduled, {0: slabs}, world, rank, waves
    )
    slab = slabs[rank]
    start, end = slab.bounds(0)
    optimizer._local_views = {0: optimizer._param_of_index[0].detach()[start:end]}
    group = optimizer.param_groups[0]
    optimizer._hypers_by_param = {
        0: dict(
            lr=group["lr"],
            weight_decay=group["lr"] * group["weight_decay"],
            cautious=False,
            beta2=group["betas"][1],
        )
    }
    return start, end


def _exchange(
    send_buffers: Sequence[torch.Tensor],
    send_splits: Sequence[Sequence[int]],
    recv_splits: Sequence[Sequence[int]],
) -> list[torch.Tensor]:
    """Copy each sender's destination-major region into source-major receivers."""
    result = [torch.empty(sum(splits)) for splits in recv_splits]
    world = len(result)
    for source in range(world):
        for destination in range(world):
            length = send_splits[source][destination]
            assert length == recv_splits[destination][source]
            send_offset = sum(send_splits[source][:destination])
            recv_offset = sum(recv_splits[destination][:source])
            result[destination][recv_offset : recv_offset + length].copy_(
                send_buffers[source][send_offset : send_offset + length]
            )
    return result


def _routed_step(
    optimizers: Sequence[Muon],
    gradient: torch.Tensor,
    ranges: Sequence[tuple[int, int]],
) -> None:
    tables = [optimizer._wave_tables[0] for optimizer in optimizers]
    forward = []
    for optimizer, table, (start, end) in zip(optimizers, tables, ranges):
        parameter = optimizer._param_of_index[0]
        state = optimizer.state[parameter]
        momentum = state["momentum"][start:end]
        beta = optimizer.param_groups[0]["muon_momentum"]
        grad = gradient[start:end].clone()
        momentum.mul_(beta).add_(grad, alpha=1 - beta)
        combined = grad.mul_(1 - beta).add_(momentum, alpha=beta)
        optimizer._routing_combined = {0: combined}
        send = torch.empty(table.fwd_send_total)
        for piece, offset in table.fwd_send_copies:
            send[offset : offset + piece.numel].copy_(
                optimizer._piece_view({0: combined}, piece).reshape(-1)
            )
        forward.append(send)
    receives = _exchange(
        forward,
        [table.fwd_send_splits for table in tables],
        [table.fwd_recv_splits for table in tables],
    )
    reverse = []
    for optimizer, table, received in zip(optimizers, tables, receives):
        send = torch.empty(table.rev_send_total)
        optimizer._local_update_buffer = torch.empty(table.local_reverse_total)
        optimizer._ortho_resident(table, received, send)
        reverse.append(send)
    returned = _exchange(
        reverse,
        [table.rev_send_splits for table in tables],
        [table.rev_recv_splits for table in tables],
    )
    for optimizer, table, back in zip(optimizers, tables, returned):
        optimizer._apply_routed_wave(table, back)
        local_copies = [
            entry for entries in table.local_reverse.values() for entry in entries
        ]
        assert optimizer._local_update_buffer is not None
        optimizer._apply_routed_wave(
            table, optimizer._local_update_buffer, copies=local_copies
        )
        del optimizer._routing_combined


def _checkpoint_payloads(
    optimizers: Sequence[Muon], monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    from torchtitan.components.muon import muon as module

    shadows = {}
    for optimizer in optimizers:
        for item_id, live in optimizer._resident_normuon.items():
            matrix_index = optimizer._joint_item_index[item_id]
            shadows[matrix_index] = live.clone()
    payloads = []
    for optimizer in optimizers:
        shadow_by_pointer = {
            optimizer._joint_normuon_shadow(item).data_ptr(): shadows[
                optimizer._joint_item_index[item.item_id]
            ]
            for item in optimizer._routed_items
        }

        def reduce_shadow(tensor: torch.Tensor, **kwargs: object) -> None:
            tensor.copy_(shadow_by_pointer[tensor.data_ptr()])

        monkeypatch.setattr(module.dist, "all_reduce", reduce_shadow)
        payloads.append(copy.deepcopy(optimizer.state_dict()))
    return payloads


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("use_normuon", [False, True])
def test_routed_joint_updates_and_resume_match_reference(
    world: int, use_normuon: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = torch.Generator().manual_seed(947)
    initial = torch.randn(15, 4, generator=generator)
    reference_weight = torch.nn.Parameter(initial.clone())
    reference = _optimizer(reference_weight, use_normuon)
    optimizers = [
        _optimizer(torch.nn.Parameter(initial.clone()), use_normuon)
        for _ in range(world)
    ]
    ranges = [
        _configure_virtual_rank(optimizer, rank, world)
        for rank, optimizer in enumerate(optimizers)
    ]
    for step in range(4):
        gradient = torch.randn(initial.shape, generator=generator)
        reference_weight.grad = gradient.clone()
        reference.step()
        _routed_step(optimizers, gradient, ranges)
        actual = torch.cat([optimizer._local_views[0] for optimizer in optimizers])
        torch.testing.assert_close(actual, reference_weight, rtol=0, atol=0)
        if step == 1:
            payloads = (
                _checkpoint_payloads(optimizers, monkeypatch)
                if use_normuon
                else [copy.deepcopy(optimizer.state_dict()) for optimizer in optimizers]
            )
            resumed = []
            for rank, (optimizer, payload) in enumerate(zip(optimizers, payloads)):
                restored = _optimizer(
                    torch.nn.Parameter(optimizer._param_of_index[0].detach().clone()),
                    use_normuon,
                )
                restored.load_state_dict(payload)
                _configure_virtual_rank(restored, rank, world)
                resumed.append(restored)
            optimizers = resumed


def test_recheckpoint_before_first_resumed_update_preserves_joint_variance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.muon import muon as module

    weight = torch.nn.Parameter(
        torch.arange(60, dtype=torch.float32).reshape(15, 4) / 20
    )
    original = _optimizer(weight, True)
    weight.grad = torch.ones_like(weight)
    original.step()
    payload = copy.deepcopy(original.state_dict())
    restored = _optimizer(torch.nn.Parameter(weight.detach().clone()), True)
    restored.load_state_dict(payload)
    # Emulate retained routing tables after checkpoint state materialization.
    # A single virtual resident owns every block, so reduction is the identity.
    _configure_virtual_rank(restored, 0, 1)
    monkeypatch.setattr(module.dist, "all_reduce", lambda *args, **kwargs: None)
    assert not restored._resident_normuon
    recheckpointed = restored.state_dict()
    for name, value in payload["state"][0].items():
        if name.startswith("joint_normuon_"):
            assert torch.count_nonzero(value)
            torch.testing.assert_close(
                recheckpointed["state"][0][name], value, rtol=0, atol=0
            )


def test_resident_joint_shadow_initialization_does_not_broadcast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.muon import muon as module

    weight = torch.nn.Parameter(torch.ones(15, 4))
    optimizer = _optimizer(weight, True)
    device_mesh = SimpleNamespace(ndim=2)
    monkeypatch.setattr(weight, "device_mesh", device_mesh, raising=False)
    monkeypatch.setattr(module, "_is_dtensor", lambda value: value is weight)
    calls = []

    def from_local(
        local: torch.Tensor,
        mesh: SimpleNamespace,
        placements: Sequence[object],
        *,
        run_check: bool,
    ) -> torch.Tensor:
        calls.append((mesh, placements, run_check))
        assert mesh is device_mesh
        assert len(placements) == 2
        assert all(isinstance(placement, module.Replicate) for placement in placements)
        assert run_check is False
        assert local.dtype == optimizer.state_dtype
        assert not torch.count_nonzero(local)
        return local

    def forbidden_collective(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail("Resident-only shadow creation must not invoke a collective")

    monkeypatch.setattr(module.DTensor, "from_local", from_local)
    monkeypatch.setattr(module, "distribute_tensor", forbidden_collective)
    # Recreate the checkpoint state after switching the parameter to the test mesh.
    del optimizer.state[weight]
    optimizer._ensure_state(weight, 0)
    item = optimizer._routed_items[0]
    shadow = optimizer._joint_normuon_shadow(item)
    assert shadow.shape == optimizer._normuon_shape(item.block_shape)
    assert optimizer._joint_normuon_shadow(item) is shadow
    assert len(calls) == len(optimizer.selection.joint_items)
