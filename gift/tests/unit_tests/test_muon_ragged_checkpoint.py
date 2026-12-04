"""Ragged optimizer checkpoint leaves and precision, without process groups."""

from __future__ import annotations

from typing import cast
from unittest.mock import MagicMock

import pytest
import torch
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor.placement_types import Placement

from torchtitan.components.muon import muon as runtime
from torchtitan.components.muon.muon import Muon
from torchtitan.components.muon.storage import local_buffer
from torchtitan.distributed.gfsdp import RaggedShard, RaggedShardDTensor
from torchtitan.distributed.gfsdp._dcp import GFSDPOptimizerCheckpointState


def ragged(
    local: torch.Tensor,
    mesh: MagicMock,
    *,
    start: int = 0,
    counts: tuple[int, ...] | None = None,
    shape: tuple[int, ...] | None = None,
) -> RaggedShardDTensor:
    counts = counts or (local.numel(),)
    shape = shape or (sum(counts),)
    mesh.ndim = 1
    mesh.mesh = torch.arange(len(counts))
    mesh.size.return_value = len(counts)
    prefix = 0
    for index, count in enumerate(counts):
        if prefix == start and count == local.numel():
            mesh.get_coordinate.return_value = [index]
            break
        prefix += count
    else:
        raise ValueError("Test shard must match the configured mesh partition")
    spec = DTensorSpec(
        mesh,
        cast(tuple[Placement, ...], (RaggedShard(local.numel(), start, counts),)),
        TensorMeta(
            torch.Size(shape), torch.empty(shape, device="meta").stride(), local.dtype
        ),
    )
    return RaggedShardDTensor.__new__(
        RaggedShardDTensor, local, spec, requires_grad=local.requires_grad
    )


@pytest.mark.parametrize("start,size", [(0, 4), (4, 8), (4, 0)])
def test_ragged_adam_checkpoint_preserves_fp32_and_continuation(
    monkeypatch: pytest.MonkeyPatch, start: int, size: int
) -> None:
    mesh = MagicMock()
    counts = (start, size, 12 - start - size)
    param = ragged(
        torch.ones(size, dtype=torch.bfloat16, requires_grad=True),
        mesh,
        start=start,
        counts=counts,
    )
    optimizer = Muon([param], fqns=["bias"], route=False)
    monkeypatch.setattr(optimizer, "_check_distributed_module_plan", lambda: False)
    for _ in range(2):
        param.grad = ragged(
            torch.ones(size, dtype=torch.bfloat16), mesh, start=start, counts=counts
        )
        optimizer.step()
    saved = optimizer.state_dict()
    target = ragged(
        local_buffer(param).clone().requires_grad_(), mesh, start=start, counts=counts
    )
    resumed = Muon([target], fqns=["bias"], route=False)
    monkeypatch.setattr(resumed, "_check_distributed_module_plan", lambda: False)
    resumed.load_state_dict(saved)
    for key in ("exp_avg", "exp_avg_sq"):
        state = resumed.state[target][key]
        assert isinstance(state, RaggedShardDTensor)
        assert state.dtype == torch.float32
        assert state.placements == target.placements
    param.grad = ragged(
        torch.full((size,), 2.0, dtype=torch.bfloat16), mesh, start=start, counts=counts
    )
    target.grad = ragged(
        local_buffer(param.grad).clone(), mesh, start=start, counts=counts
    )
    optimizer.step()
    resumed.step()
    torch.testing.assert_close(
        local_buffer(param), local_buffer(target), rtol=0, atol=0
    )
    for key in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(
            local_buffer(optimizer.state[param][key]),
            local_buffer(resumed.state[target][key]),
            rtol=0,
            atol=0,
        )


def test_gfsdp_adapter_wraps_parameter_state_and_passes_reduced_shadow() -> None:
    mesh = MagicMock()
    moment = ragged(
        torch.arange(5, dtype=torch.float32), mesh, start=2, counts=(2, 5, 5)
    )
    variance = torch.arange(4, dtype=torch.float32)
    optimizer = MagicMock()
    optimizer.state_dict.return_value = {
        "state.weight.momentum": moment,
        "state.weight.normuon_v": variance,
        "state.weight.step": 7,
    }
    adapter = GFSDPOptimizerCheckpointState(optimizer)
    saved = adapter.state_dict()
    flat = saved["state.weight.momentum"]
    assert flat.shape == (12,)
    assert flat._local_tensor.data_ptr() == local_buffer(moment).data_ptr()
    assert flat._chunk.offsets == (2,)
    assert flat._chunk.sizes == (5,)
    assert saved["state.weight.normuon_v"] is variance
    # DCP fills the backing slice before restoring the original ragged wrapper.
    flat._local_tensor.fill_(42)
    adapter.load_state_dict(saved)
    restored = optimizer.load_state_dict.call_args.args[0]
    assert restored["state.weight.momentum"] is moment
    assert restored["state.weight.normuon_v"] is variance
    assert torch.equal(local_buffer(moment), torch.full((5,), 42.0))


def test_ragged_momentum_and_reduced_shadow_reload_seed_new_resident(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Distribution is mocked; the reduced shadow remains ordinary tensor storage.
    monkeypatch.setattr(
        runtime.DTensor, "from_local", lambda value, *args, **kwargs: value
    )
    mesh = MagicMock()
    param = ragged(
        torch.ones(5, dtype=torch.bfloat16, requires_grad=True),
        mesh,
        start=2,
        counts=(2, 5, 5),
        shape=(3, 4),
    )
    optimizer = Muon([param], fqns=["weight"], use_normuon=True, route=False)
    state = optimizer._ensure_state(param, 0)
    local_buffer(state["momentum"]).copy_(torch.linspace(0.1, 0.5, 5))
    state["normuon_v"].copy_(torch.arange(4).float() + 0.125)
    saved = optimizer.state_dict()
    resumed = Muon([param], fqns=["weight"], use_normuon=True, route=False)
    resumed._resident_normuon[0] = torch.full((1, 4), -1.0)
    resumed.load_state_dict(saved)
    assert resumed._resident_normuon == {}
    moment = resumed.state[param]["momentum"]
    assert isinstance(moment, RaggedShardDTensor)
    assert moment.dtype == torch.float32
    assert moment.placements == param.placements
    torch.testing.assert_close(
        local_buffer(moment), torch.linspace(0.1, 0.5, 5), rtol=0, atol=0
    )
    item = resumed._items_by_param[0][0]
    resident = resumed._resident_normuon_buf(item, torch.device("cpu"))
    torch.testing.assert_close(
        resident, (torch.arange(4).float() + 0.125).reshape(1, 4), rtol=0, atol=0
    )
    assert resident.data_ptr() != resumed.state[param]["normuon_v"].data_ptr()


def test_flat_checkpoint_ranges_allow_changed_ragged_partition() -> None:
    # Mock the DCP read: copy only intersections of old chunks into new targets.
    mesh = MagicMock()
    source_counts = (2, 5, 5)
    target_counts = (4, 0, 8)
    old = []
    for start, count in ((0, 2), (2, 5), (7, 5)):
        optimizer = MagicMock()
        optimizer.state_dict.return_value = {
            "state.weight.momentum": ragged(
                torch.arange(start, start + count).float(),
                mesh,
                start=start,
                counts=source_counts,
            )
        }
        old.append(
            GFSDPOptimizerCheckpointState(optimizer).state_dict()[
                "state.weight.momentum"
            ]
        )
    for start, count in ((0, 4), (4, 0), (4, 8)):
        target = ragged(
            torch.full((count,), -1.0), mesh, start=start, counts=target_counts
        )
        optimizer = MagicMock()
        optimizer.state_dict.return_value = {"state.weight.momentum": target}
        adapter = GFSDPOptimizerCheckpointState(optimizer)
        saved = adapter.state_dict()
        flat = saved["state.weight.momentum"]
        for source in old:
            source_start = int(source._chunk.offsets[0])
            lo = max(start, source_start)
            hi = min(start + count, source_start + source._local_tensor.numel())
            if lo < hi:
                flat._local_tensor[lo - start : hi - start].copy_(
                    source._local_tensor[lo - source_start : hi - source_start]
                )
        adapter.load_state_dict(saved)
        restored = optimizer.load_state_dict.call_args.args[0]["state.weight.momentum"]
        assert restored.placements == target.placements
        torch.testing.assert_close(
            local_buffer(restored),
            torch.arange(start, start + count).float(),
            rtol=0,
            atol=0,
        )


def test_container_flattener_exposes_ragged_states_for_backend_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.optimizer import OptimizersContainer

    mesh = MagicMock()
    model = torch.nn.Module()
    param = torch.nn.Parameter(ragged(torch.ones(5), mesh, start=2, counts=(2, 5, 5)))
    model.register_parameter("bias", param)
    optimizer = Muon([param], fqns=["bias"], route=False)
    optimizer._ensure_state(param, 0)
    container = MagicMock()
    container.model_parts = [model]
    container.optimizers = [optimizer]
    flattened = OptimizersContainer.state_dict(container)
    assert isinstance(flattened["state.bias.exp_avg"], RaggedShardDTensor)
    assert isinstance(flattened["state.bias.exp_avg_sq"], RaggedShardDTensor)
    assert flattened["state.bias.exp_avg"].dtype == torch.float32
