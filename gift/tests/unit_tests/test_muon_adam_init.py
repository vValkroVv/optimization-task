"""Adam warm starts retain groups and use a distinct checkpoint load target."""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn, cast
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
)

from torchtitan.components.muon.container import MuonOptimizersContainer
from torchtitan.components.muon.muon import Muon


def test_adam_owned_parameter_continues_exactly_after_import() -> None:
    parameter = nn.Parameter(torch.ones(3))
    source = torch.optim.AdamW([parameter], lr=0.01, betas=(0.9, 0.95))
    for _ in range(3):
        parameter.grad = torch.full_like(parameter, 0.25)
        source.step()
    imported_parameter = nn.Parameter(parameter.detach().clone())
    target = Muon(
        [imported_parameter],
        fqns=["bias"],
        lr=0.003,
        weight_decay=0.07,
        betas=(0.9, 0.95),
        route=False,
    )
    target.load_adam_state_dict(source.state_dict(), source_fqns=["bias"])
    source.param_groups[0].update(lr=0.003, weight_decay=0.07)
    for _ in range(3):
        parameter.grad = torch.full_like(parameter, 0.75)
        imported_parameter.grad = parameter.grad.clone()
        source.step()
        target.step()
        torch.testing.assert_close(imported_parameter, parameter, rtol=1e-6, atol=1e-7)
    assert target.state[imported_parameter]["step"] == 6


def test_manifest_read_error_joins_coordinated_adam_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = MuonOptimizersContainer(
        MuonOptimizersContainer.Config(init_from_adam=True),
        model_parts=[nn.Linear(2, 1)],
    )
    agreements = []
    optimizer = container.optimizers[0]
    assert isinstance(optimizer, Muon)
    original = optimizer._agree_adam_import

    def record(error: str | None) -> None:
        agreements.append(error)
        original(error)

    def missing_manifest() -> NoReturn:
        raise OSError("unreachable shard store")

    monkeypatch.setattr(optimizer, "_agree_adam_import", record)
    view = container.checkpoint_load_state(read_metadata=missing_manifest)
    assert not view.state_dict()
    with pytest.raises(
        ValueError, match="Cannot read Adam source metadata.*unreachable shard store"
    ):
        view.load_state_dict({})
    assert len(agreements) == 1
    assert not optimizer.state


def test_load_only_view_imports_flattened_adam_and_preserves_target_groups() -> None:
    model = nn.Linear(4, 3)
    source = torch.optim.AdamW(model.parameters(), lr=0.02, betas=(0.9, 0.95))
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    source.step()
    flattened = cast(
        dict[str, Any],
        get_optimizer_state_dict(
            model, source, options=StateDictOptions(flatten_optimizer_state_dict=True)
        ),
    )
    target_model = deepcopy(model)
    container = MuonOptimizersContainer(
        MuonOptimizersContainer.Config(init_from_adam=True, beta1=0.9, beta2=0.95),
        model_parts=[target_model],
    )
    optimizer = container.optimizers[0]
    assert isinstance(optimizer, Muon)
    groups = [
        {key: value for key, value in group.items() if key != "params"}
        for group in optimizer.param_groups
    ]
    with pytest.raises(ValueError, match="before saving"):
        container.state_dict()
    with pytest.raises(ValueError, match="before Muon.step"):
        container.step()
    view = container.checkpoint_load_state()
    assert view is not container
    requested = view.state_dict()
    assert "state.weight.exp_avg" in requested
    assert "state.weight.exp_avg_sq" not in requested
    assert "state.bias.exp_avg_sq" in requested
    view.load_state_dict({key: flattened[key] for key in requested})
    assert container.checkpoint_load_state() is container
    assert [
        {key: value for key, value in group.items() if key != "params"}
        for group in optimizer.param_groups
    ] == groups
    assert optimizer.state[target_model.weight]["step"] == 0
    assert optimizer.state[target_model.bias]["step"] == 1
    assert "state.weight.momentum" in container.state_dict()


@pytest.mark.parametrize("import_position", [False, True])
def test_checkpoint_backend_wraps_load_target_only_on_load(
    monkeypatch: pytest.MonkeyPatch, import_position: bool
) -> None:
    from torchtitan.components.checkpoint import (
        LR_SCHEDULER,
        OPTIMIZER,
        CheckpointManager,
    )
    from torchtitan.components.optimizer import OptimizersContainer

    optimizer = cast(OptimizersContainer, object.__new__(OptimizersContainer))
    load_target = MagicMock()
    if import_position:
        load_target.restore_scheduler_position_only = True
    scheduler = MagicMock()

    def checkpoint_load_state(
        *, read_metadata: Callable[[], object], state_key: str
    ) -> MagicMock:
        assert state_key == OPTIMIZER
        assert callable(read_metadata)
        return load_target

    monkeypatch.setattr(optimizer, "checkpoint_load_state", checkpoint_load_state)
    wrapped = SimpleNamespace()
    seen: list[object] = []

    def wrap_optimizer_state(state: MagicMock) -> SimpleNamespace:
        seen.append(state)
        return wrapped

    manager = cast(CheckpointManager, object.__new__(CheckpointManager))
    monkeypatch.setattr(
        manager,
        "states",
        {OPTIMIZER: optimizer, LR_SCHEDULER: scheduler},
        raising=False,
    )
    adapter = SimpleNamespace(
        wrap_optimizer_state=wrap_optimizer_state,
        load=lambda states, **kwargs: seen.append(
            (states[OPTIMIZER], states[LR_SCHEDULER])
        ),
    )
    monkeypatch.setattr(manager, "pg", None, raising=False)
    monkeypatch.setattr(
        manager,
        "checkpoint_adapter",
        adapter,
        raising=False,
    )
    states = manager._flattened_model_states_sd(for_load=True)
    manager.dcp_load(states, "unused", False, False, is_model_part_of_load=False)
    scheduler_target = (
        scheduler.position_only_load_state.return_value
        if import_position
        else scheduler
    )
    assert seen == [load_target, (wrapped, scheduler_target)]
    assert states[LR_SCHEDULER] is scheduler
    assert manager._flattened_model_states_sd()[OPTIMIZER] is wrapped
    assert seen[-1] is optimizer


def test_later_pipeline_chunk_failure_precedes_all_state_allocations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = nn.ModuleDict({"first": nn.Linear(4, 3), "second": nn.Linear(4, 3)})
    source = torch.optim.AdamW(model.parameters(), betas=(0.9, 0.95))
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    source.step()
    flattened = cast(
        dict[str, Any],
        get_optimizer_state_dict(
            model, source, options=StateDictOptions(flatten_optimizer_state_dict=True)
        ),
    )
    parts: list[nn.Module] = [
        nn.ModuleDict({name: deepcopy(model[name])}) for name in ("first", "second")
    ]
    target = MuonOptimizersContainer(
        MuonOptimizersContainer.Config(
            init_from_adam=True, beta1=0.9, beta2=0.95, use_normuon=True
        ),
        model_parts=parts,
    )
    before = [
        parameter.detach().clone() for part in parts for parameter in part.parameters()
    ]
    second_moment = flattened["state.second.bias.exp_avg_sq"]
    assert isinstance(second_moment, torch.Tensor)
    flattened["state.second.bias.exp_avg_sq"] = torch.full_like(second_moment, -1)
    for optimizer in target.optimizers:
        monkeypatch.setattr(
            optimizer,
            "_new_state",
            lambda *args, **kwargs: pytest.fail(
                "State allocated before all chunks validated"
            ),
        )
    with pytest.raises(ValueError, match="second.bias.*nonnegative"):
        target.load_adam_state_dict(flattened)
    assert all(not optimizer.state for optimizer in target.optimizers)
    assert target._adam_import_pending
    for parameter, expected in zip(
        (parameter for part in parts for parameter in part.parameters()), before
    ):
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["validation", "allocation"])
def test_remote_adam_import_failure_is_coordinated_before_commit(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    parameter = nn.Parameter(torch.ones(2, 3))
    source = torch.optim.AdamW([parameter], betas=(0.9, 0.95))
    parameter.grad = torch.ones_like(parameter)
    source.step()
    target = Muon([parameter], fqns=["weight"], use_normuon=True, route=False)
    monkeypatch.setattr(
        target, "_routing_group_for", lambda params: ("stage", 2, 0, [0, 1])
    )
    exchanges = []

    def agree(outputs: list[str | None], value: str | None, **kwargs: object) -> None:
        assert kwargs == {"group": "stage"}
        exchanges.append(value)
        outputs[:] = [
            None,
            "remote invalid history"
            if failure == "validation" or len(exchanges) == 2
            else None,
        ]

    monkeypatch.setattr(torch.distributed, "all_gather_object", agree)
    if failure == "validation":
        monkeypatch.setattr(
            target,
            "_new_state",
            lambda *args, **kwargs: pytest.fail("Allocation preceded source agreement"),
        )
    with pytest.raises(ValueError, match="remote invalid history"):
        target.load_adam_state_dict(source.state_dict(), source_fqns=["weight"])
    assert len(exchanges) == (1 if failure == "validation" else 2)
    assert not target.state


def test_direct_adam_import_clones_source_buffers() -> None:
    parameter = nn.Parameter(torch.ones(2, 3))
    source = torch.optim.AdamW([parameter], betas=(0.9, 0.95))
    parameter.grad = torch.ones_like(parameter)
    source.step()
    target = Muon([parameter], fqns=["weight"], route=False)
    target.load_adam_state_dict(source.state_dict(), source_fqns=["weight"])
    expected = source.state[parameter]["exp_avg"].clone()
    source.state[parameter]["exp_avg"].zero_()
    torch.testing.assert_close(
        target.state[parameter]["momentum"], expected, rtol=0, atol=0
    )


def test_duplicate_raw_source_ids_cannot_seed_distinct_named_parameters() -> None:
    parameters = [nn.Parameter(torch.ones(2, 3)), nn.Parameter(torch.ones(2, 3))]
    target = Muon(parameters, fqns=["left", "right"], route=False)
    payload = {
        "param_groups": [{"params": [0, 0], "betas": (0.9, 0.95)}],
        "state": {
            0: {"step": 1, "exp_avg": torch.ones(2, 3), "exp_avg_sq": torch.ones(2, 3)}
        },
    }
    with pytest.raises(ValueError, match="identifiers must be distinct"):
        target.load_adam_state_dict(payload, source_fqns=["left", "right"])
    assert not target.state


def test_native_allocation_error_does_not_start_another_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parameter = nn.Parameter(torch.ones(2, 3))
    source = torch.optim.AdamW([parameter], betas=(0.9, 0.95))
    parameter.grad = torch.ones_like(parameter)
    source.step()
    target = Muon([parameter], fqns=["weight"], route=False)
    agreements = []
    monkeypatch.setattr(
        target, "_agree_adam_import", lambda error: agreements.append(error)
    )

    def fail_allocation(*args: object, **kwargs: object) -> NoReturn:
        raise RuntimeError("native allocation failed")

    monkeypatch.setattr(target, "_stage_adam_state", fail_allocation)
    with pytest.raises(RuntimeError, match="native allocation failed"):
        target.load_adam_state_dict(source.state_dict(), source_fqns=["weight"])
    assert agreements == [None]
    assert not target.state


@pytest.mark.parametrize("source_dtype", [torch.float16, torch.float32])
def test_gfsdp_adapter_populates_load_only_adam_momentum_without_second_moment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source_dtype: torch.dtype,
) -> None:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.metadata import MetadataIndex

    from tests.unit_tests.test_muon_ragged_checkpoint import ragged
    from torchtitan.components.muon.storage import local_buffer
    from torchtitan.distributed.gfsdp._dcp import GFSDPOptimizerCheckpointState

    mesh = MagicMock()
    mesh.size.return_value = 3
    model = nn.Linear(4, 3, bias=False)
    model.weight = nn.Parameter(
        ragged(
            torch.ones(5, dtype=torch.bfloat16),
            mesh,
            start=2,
            counts=(2, 5, 5),
            shape=(3, 4),
        )
    )
    container = MuonOptimizersContainer(
        MuonOptimizersContainer.Config(init_from_adam=True), model_parts=[model]
    )
    optimizer = container.optimizers[0]
    assert isinstance(optimizer, Muon)
    monkeypatch.setattr(
        optimizer, "_routing_group_for", lambda params: (None, 1, 0, [0])
    )
    dcp.save(
        {"optimizer": {"state.weight.exp_avg": torch.ones(12, dtype=source_dtype)}},
        checkpoint_id=tmp_path,
    )
    reader = dcp.FileSystemReader(tmp_path)
    adapter = GFSDPOptimizerCheckpointState(
        container.checkpoint_load_state(read_metadata=reader.read_metadata)
    )
    load_target = adapter.state_dict()
    assert "state.weight.exp_avg_sq" not in load_target
    leaf = load_target["state.weight.exp_avg"]
    chunks = leaf.__create_chunk_list__()
    assert (
        len(chunks) == 1
        and tuple(chunks[0].offsets) == (2,)
        and tuple(chunks[0].sizes) == (5,)
    )
    local = leaf.__get_tensor_shard__(MetadataIndex("state.weight.exp_avg"))
    assert local.dtype == source_dtype
    history = torch.arange(5, dtype=torch.float32) + 0.5
    local.copy_(history)
    load_target["state.weight.step"] = torch.tensor(4.0)
    adapter.load_state_dict(load_target)
    momentum = optimizer.state[model.weight]["momentum"]
    torch.testing.assert_close(local_buffer(momentum), history, rtol=0, atol=0)
    assert (local_buffer(momentum).data_ptr() == local.data_ptr()) == (
        source_dtype == torch.float32
    )
    assert momentum.dtype == torch.float32 and model.weight.dtype == torch.bfloat16
    assert optimizer.state[model.weight]["step"] == 0
    assert container.checkpoint_load_state() is container
    assert "state.weight.momentum" in container.state_dict()


@pytest.mark.parametrize("target_lr", [0.02, 0.003])
@pytest.mark.parametrize("extra_group", [False, True])
def test_dcp_adam_import_restores_schedule_position_with_target_groups(
    tmp_path: Path, target_lr: float, extra_group: bool
) -> None:
    import torch.distributed.checkpoint as dcp

    from torchtitan.components.lr_scheduler import LRSchedulersContainer
    from torchtitan.components.optimizer import OptimizersContainer, ParamGroupConfig

    model = nn.Linear(4, 3)
    source: OptimizersContainer[torch.optim.AdamW] = OptimizersContainer(
        OptimizersContainer.Config(
            lr=0.02, beta1=0.9, beta2=0.95, implementation="for-loop"
        ),
        model_parts=[model],
    )
    schedule = LRSchedulersContainer.Config(warmup_steps=10)
    source_schedule = schedule.build(optimizers=source, training_steps=100)
    for _ in range(3):
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        source.step()
        source_schedule.step()
    dcp.save(
        {"optimizer": source, "scheduler": source_schedule}, checkpoint_id=tmp_path
    )
    target = MuonOptimizersContainer(
        MuonOptimizersContainer.Config(
            init_from_adam=True,
            lr=target_lr,
            beta1=0.9,
            beta2=0.95,
            param_groups=[ParamGroupConfig(pattern=r"^bias$", lr_multiplier=2.0)]
            if extra_group
            else [],
        ),
        model_parts=[deepcopy(model)],
    )
    target_schedule = schedule.build(optimizers=target, training_steps=100)
    bases = list(target_schedule.schedulers[0].base_lrs)
    dcp.load(
        {
            "optimizer": target.checkpoint_load_state(),
            "scheduler": target_schedule.position_only_load_state(),
        },
        checkpoint_id=tmp_path,
    )
    assert target_schedule.schedulers[0].last_epoch == 3
    assert target_schedule.schedulers[0].base_lrs == bases
    assert [
        group["lr"] for group in target.optimizers[0].param_groups
    ] == pytest.approx([base * 0.4 for base in bases])
    target_schedule.step()
    assert [
        group["lr"] for group in target.optimizers[0].param_groups
    ] == pytest.approx([base * 0.5 for base in bases])
