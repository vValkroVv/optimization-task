"""On-disk Adam import and subsequent Muon resume preserve target groups and progress."""

import copy
import tempfile
from pathlib import Path
from typing import NoReturn

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.muon.container import MuonOptimizersContainer
from torchtitan.components.optimizer import OptimizersContainer, ParamGroupConfig
from torchtitan.distributed.backends.fsdp2 import FSDP2Backend
from torchtitan.models.common.attention.softmax.mla import MLA
from torchtitan.models.common.embeddings.token_debeddings import Unembedding


def test_disk_adam_warm_start_then_muon_resume_keeps_exact_progress() -> None:
    torch.manual_seed(726)
    original_model = nn.Sequential(nn.Linear(5, 4), nn.LayerNorm(4), nn.Linear(4, 3))
    source: OptimizersContainer[torch.optim.AdamW] = OptimizersContainer(
        OptimizersContainer.Config(
            implementation="for-loop", lr=0.02, beta1=0.9, beta2=0.95
        ),
        model_parts=[original_model],
    )
    source_scheduler = LRSchedulersContainer(source, lambda step: 1 / (step + 1))
    for step in range(3):
        for p in original_model.parameters():
            p.grad = torch.randn_like(p)
        source.step()
        source_scheduler.step()
    model = copy.deepcopy(original_model)
    config = MuonOptimizersContainer.Config(
        implementation="for-loop",
        init_from_adam=True,
        lr=0.005,
        ortho_dtype="float32",
        use_normuon=True,
        param_groups=[ParamGroupConfig(pattern="bias$", lr_multiplier=0.5)],
    )
    target = MuonOptimizersContainer(config, model_parts=[model])
    scheduler = LRSchedulersContainer(target, lambda step: 1 / (step + 1))
    with tempfile.TemporaryDirectory(prefix="muon-dcp-") as path:
        dcp.save({"optim": source, "sched": source_scheduler}, checkpoint_id=path)
        dcp.load(
            {
                "optim": target.checkpoint_load_state(),
                "sched": scheduler.position_only_load_state(),
            },
            checkpoint_id=path,
        )
    for group, expected_lr in zip(
        target.optimizers[0].param_groups, [0.005 / 4, 0.0025 / 4]
    ):
        assert group["lr"] == expected_lr
    for step in range(2):
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        target.step()
        scheduler.step()
    restored_model = copy.deepcopy(model)
    resumed_config = copy.deepcopy(config)
    resumed_config.init_from_adam = False
    resumed = MuonOptimizersContainer(resumed_config, model_parts=[restored_model])
    resumed_scheduler = LRSchedulersContainer(resumed, lambda step: 1 / (step + 1))
    with tempfile.TemporaryDirectory(prefix="muon-dcp-") as path:
        dcp.save({"optim": target, "sched": scheduler}, checkpoint_id=path)
        dcp.load({"optim": resumed, "sched": resumed_scheduler}, checkpoint_id=path)
    for step in range(4):
        for p, q in zip(model.parameters(), restored_model.parameters()):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        target.step()
        resumed.step()
        scheduler.step()
        resumed_scheduler.step()
        for p, q in zip(model.parameters(), restored_model.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        assert [g["lr"] for g in target.optimizers[0].param_groups] == [
            g["lr"] for g in resumed.optimizers[0].param_groups
        ]


def test_manager_reuses_scheduler_for_adam_import_and_strict_native_resume(
    tmp_path: Path,
) -> None:
    model = nn.Linear(4, 3)
    adam = _adam_with_history(model)

    def schedule(step: int) -> float:
        return 1 / (step + 1)

    adam_scheduler = LRSchedulersContainer(adam, schedule)
    adam.step()
    adam_scheduler.step()
    adam_path = tmp_path / "adam"
    dcp.save(
        {"optimizer": adam, "lr_scheduler": adam_scheduler}, checkpoint_id=adam_path
    )

    config = MuonOptimizersContainer.Config(
        init_from_adam=True,
        implementation="for-loop",
        lr=0.02,
        param_groups=[ParamGroupConfig(pattern="bias$", lr_multiplier=0.5)],
    )
    target = MuonOptimizersContainer(config, model_parts=[model])
    scheduler = LRSchedulersContainer(target, schedule)
    manager = CheckpointManager(
        CheckpointManager.Config(enable=True, load_only=True),
        base_folder=str(tmp_path),
        dataloader=None,
        model_parts=[model],
        optimizers=target,
        lr_schedulers=scheduler,
        sharding_backend=FSDP2Backend(),
        sd_adapter=None,
        states={},
    )
    states = {"lr_scheduler": scheduler, "optimizer": target}

    # With the optimizer excluded this is a native scheduler load, even while
    # the target optimizer is waiting for an Adam import.
    with pytest.raises(ValueError, match="parameter groups"):
        manager.dcp_load(
            {"lr_scheduler": scheduler}, str(adam_path), False, False, False
        )
    manager.dcp_load(states, str(adam_path), False, False, False)
    assert scheduler.state_dict()["base_lrs"] == [0.02, 0.01]
    assert scheduler.state_dict()["_last_lr"] == [0.01, 0.005]

    native_config = copy.deepcopy(config)
    native_config.init_from_adam = False
    native_config.lr = 0.06
    native = MuonOptimizersContainer(native_config, model_parts=[copy.deepcopy(model)])
    native_scheduler = LRSchedulersContainer(native, schedule)
    native_path = tmp_path / "native"
    dcp.save(
        {"optimizer": native, "lr_scheduler": native_scheduler},
        checkpoint_id=native_path,
    )
    broken_path = tmp_path / "mismatched"
    dcp.save(
        {"optimizer": native, "lr_scheduler": adam_scheduler}, checkpoint_id=broken_path
    )
    with pytest.raises(ValueError, match="parameter groups"):
        manager.dcp_load(states, str(broken_path), False, False, False)
    manager.dcp_load(states, str(native_path), False, False, False)
    assert scheduler.state_dict() == native_scheduler.state_dict()
    assert [group["lr"] for group in target.optimizers[0].param_groups] == [0.06, 0.03]
    target.step()
    scheduler.step()
    assert [group["lr"] for group in target.optimizers[0].param_groups] == [0.03, 0.015]


def test_native_checkpoint_zero_epsilon_preserves_scheduler_and_history(
    tmp_path: Path,
) -> None:
    config = MuonOptimizersContainer.Config(
        implementation="for-loop", eps=0.0, ortho_dtype="float32"
    )
    model = nn.Linear(3, 2)
    opt = MuonOptimizersContainer(config, model_parts=[model])
    scheduler = LRSchedulersContainer(opt, lambda step: min(step, 1))
    before = copy.deepcopy(model)
    state = opt.state_dict()
    assert state["state.bias.step"] == 0
    assert state["state.weight.step"] == 0
    for param in model.parameters():
        assert param.grad is None
        param.grad = torch.ones_like(param)
    assert opt.optimizers[0].param_groups[0]["lr"] == 0
    opt.step()
    scheduler.step()
    for param, original in zip(model.parameters(), before.parameters()):
        torch.testing.assert_close(param, original, atol=0, rtol=0)
    assert opt.state_dict()["state.bias.step"] == 1
    assert opt.state_dict()["state.bias.exp_avg"].count_nonzero() == model.bias.numel()
    dcp.save({"optim": opt, "scheduler": scheduler}, checkpoint_id=tmp_path)

    restored_model = copy.deepcopy(model)
    restored = MuonOptimizersContainer(config, model_parts=[restored_model])
    restored_scheduler = LRSchedulersContainer(restored, lambda step: min(step, 1))
    dcp.load(
        {"optim": restored, "scheduler": restored_scheduler}, checkpoint_id=tmp_path
    )
    for param in restored_model.parameters():
        assert param.grad is None
        param.grad = torch.ones_like(param)
    opt.step()
    restored.step()
    for param, restored_param in zip(model.parameters(), restored_model.parameters()):
        torch.testing.assert_close(param, restored_param, atol=0, rtol=0)
    assert restored.state_dict()["state.bias.step"] == 2


def _adam_with_history(model: torch.nn.Module) -> OptimizersContainer:
    adam: OptimizersContainer[torch.optim.AdamW] = OptimizersContainer(
        OptimizersContainer.Config(implementation="for-loop"), model_parts=[model]
    )
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    adam.step()
    return adam


def _embedding_and_head(
    *, head_first: bool = False, tied: bool = True
) -> nn.ModuleDict:
    layers = [
        ("tok_embeddings", nn.Embedding(8, 4)),
        ("lm_head", Unembedding.Config(in_features=4, out_features=8).build()),
    ]
    model = nn.ModuleDict(dict(reversed(layers) if head_first else layers))
    if tied:
        model["tok_embeddings"].weight = model["lm_head"].weight
    return model


@pytest.mark.parametrize("with_manifest", [False, True])
@pytest.mark.parametrize(
    ("source_dtype", "variance"),
    [
        (torch.float16, 1e-4),
        (torch.float16, 0.0),
        (torch.float32, 0.0),
        (torch.float64, 1e-80),
        (torch.float64, 1e80),
    ],
)
def test_disk_import_preserves_source_precision_until_validation(
    tmp_path: Path, with_manifest: bool, source_dtype: torch.dtype, variance: float
) -> None:
    model = nn.Linear(2, 1)
    history = _adam_with_history(model).state_dict()
    history["state.bias.exp_avg"] = torch.tensor([0.01], dtype=source_dtype)
    history["state.bias.exp_avg_sq"] = torch.tensor([variance], dtype=source_dtype)
    dcp.save({"optimizer": history}, checkpoint_id=tmp_path)
    target = MuonOptimizersContainer(
        MuonOptimizersContainer.Config(init_from_adam=True, implementation="for-loop"),
        model_parts=[model],
    )
    reader = dcp.FileSystemReader(tmp_path)
    view = target.checkpoint_load_state(
        read_metadata=reader.read_metadata if with_manifest else None
    )
    assert view.state_dict()["state.bias.exp_avg_sq"].dtype == (
        source_dtype if with_manifest else torch.float64
    )
    error = None
    if variance == 0 and (source_dtype == torch.float16 or not with_manifest):
        error = "variance is zero"
    elif variance == 1e-80:
        error = "underflows"
    elif variance == 1e80:
        error = "overflows"
    if error:
        with pytest.raises(ValueError, match=error):
            dcp.load({"optimizer": view}, storage_reader=reader)
        assert not target.optimizers[0].state
    else:
        dcp.load({"optimizer": view}, storage_reader=reader)
        actual = target.optimizers[0].state[model.bias]
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                actual[key], history[f"state.bias.{key}"].float(), atol=0, rtol=0
            )


@pytest.mark.parametrize("source_dtype", [torch.int32, torch.complex64])
def test_manifest_rejects_nonfloating_adam_moments(
    tmp_path: Path, source_dtype: torch.dtype
) -> None:
    model = nn.Linear(2, 1)
    history = _adam_with_history(model).state_dict()
    history["state.weight.exp_avg"] = history["state.weight.exp_avg"].to(source_dtype)
    dcp.save({"optimizer": history}, checkpoint_id=tmp_path)
    target = MuonOptimizersContainer(
        MuonOptimizersContainer.Config(init_from_adam=True, implementation="for-loop"),
        model_parts=[model],
    )
    reader = dcp.FileSystemReader(tmp_path)
    view = target.checkpoint_load_state(read_metadata=reader.read_metadata)
    with pytest.raises(
        ValueError, match="weight: source exp_avg must be a floating tensor"
    ):
        dcp.load({"optimizer": view}, storage_reader=reader)
    assert not target.optimizers[0].state


def test_manager_rejects_underflowed_half_precision_adam_checkpoint(
    tmp_path: Path,
) -> None:
    source_model = nn.Linear(2, 1).half()
    adam: OptimizersContainer[torch.optim.AdamW] = OptimizersContainer(
        OptimizersContainer.Config(implementation="for-loop", eps=0.1),
        model_parts=[source_model],
    )
    for param in source_model.parameters():
        param.grad = torch.full_like(param, 1e-4)
    adam.step()
    assert adam.state_dict()["state.bias.exp_avg"].item() != 0
    assert adam.state_dict()["state.bias.exp_avg_sq"].item() == 0
    dcp.save({"optimizer": adam}, checkpoint_id=tmp_path)
    model = nn.Linear(2, 1)
    target = MuonOptimizersContainer(
        MuonOptimizersContainer.Config(init_from_adam=True, implementation="for-loop"),
        model_parts=[model],
    )
    manager = CheckpointManager(
        CheckpointManager.Config(enable=True, load_only=True),
        base_folder=str(tmp_path),
        dataloader=None,
        model_parts=[model],
        optimizers=target,
        lr_schedulers=LRSchedulersContainer(target, lambda step: 1.0),
        sharding_backend=FSDP2Backend(),
        sd_adapter=None,
        states={},
    )
    with pytest.raises(ValueError, match="FP16 Adam variance is zero"):
        manager.dcp_load({"optimizer": target}, str(tmp_path), False, False, False)
    assert not target.optimizers[0].state


@pytest.mark.parametrize("reorder", [False, True])
def test_disk_adam_import_uses_registered_name_of_tied_weights(
    tmp_path: Path, reorder: bool
) -> None:
    model = _embedding_and_head()
    if reorder:
        model = model.half()
    adam = _adam_with_history(model)
    dcp.save({"optim": adam}, checkpoint_id=tmp_path)
    target_model = _embedding_and_head(head_first=reorder)
    target = MuonOptimizersContainer(
        MuonOptimizersContainer.Config(init_from_adam=True, implementation="for-loop"),
        model_parts=[target_model],
    )

    reader = dcp.FileSystemReader(tmp_path)
    with pytest.raises(ValueError, match="read_metadata=reader.read_metadata"):
        dcp.load({"optim": target.checkpoint_load_state()}, storage_reader=reader)
    wrong_key = target.checkpoint_load_state(read_metadata=reader.read_metadata)
    with pytest.raises(ValueError, match="state_key='optimizer'"):
        dcp.load({"optim": wrong_key}, storage_reader=reader)
    assert not target.optimizers[0].state
    view = target.checkpoint_load_state(
        read_metadata=reader.read_metadata, state_key="optim"
    )
    dcp.load({"optim": view}, storage_reader=reader)

    expected = adam.optimizers[0].state[model["tok_embeddings"].weight]
    actual = target.optimizers[0].state[target_model["tok_embeddings"].weight]
    assert actual["step"] == expected["step"].item()
    for field in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(
            actual[field], expected[field].float(), rtol=0, atol=0
        )


@pytest.mark.parametrize("source_tied", [True, False])
def test_manager_resolves_tied_adam_fields_from_source_manifest(
    tmp_path: Path, source_tied: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_model = _embedding_and_head(head_first=True, tied=source_tied)
    adam = _adam_with_history(source_model)
    checkpoint = tmp_path / "adam"
    dcp.save({"optimizer": adam}, checkpoint_id=checkpoint)
    model = _embedding_and_head()
    target = MuonOptimizersContainer(
        MuonOptimizersContainer.Config(init_from_adam=True, implementation="for-loop"),
        model_parts=[model],
    )
    manager = CheckpointManager(
        CheckpointManager.Config(
            enable=True,
            load_only=True,
            initial_load_path=str(checkpoint),
            initial_load_model_only=False,
            exclude_from_loading=["model", "dataloader", "lr_scheduler"],
        ),
        base_folder=str(tmp_path),
        dataloader=None,
        model_parts=[model],
        optimizers=target,
        lr_schedulers=LRSchedulersContainer(target, lambda step: 1.0),
        sharding_backend=FSDP2Backend(),
        sd_adapter=None,
        states={},
    )
    if source_tied:
        assert manager.load()
        expected = adam.optimizers[0].state[source_model["lm_head"].weight]
        actual = target.optimizers[0].state[model["lm_head"].weight]
        for field in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(actual[field], expected[field], rtol=0, atol=0)
    else:

        def reject_moment_allocation(param: torch.Tensor) -> NoReturn:
            pytest.fail("An ambiguous source does not need parameter-sized buffers")

        monkeypatch.setattr(
            target.optimizers[0], "_zeros_like_param", reject_moment_allocation
        )
        with pytest.raises(
            ValueError, match="Expected one Adam history for tied aliases"
        ):
            manager.load()
        assert not target.optimizers[0].state


@pytest.mark.parametrize("step_other_parameters", [False, True])
def test_disk_warm_start_resumes_before_first_joint_gradient(
    tmp_path: Path, step_other_parameters: bool
) -> None:
    model = MLA.Config(
        dim=8,
        n_heads=4,
        q_lora_rank=0,
        kv_lora_rank=8,
        qk_nope_head_dim=3,
        qk_rope_head_dim=2,
        v_head_dim=2,
    ).build()
    adam = _adam_with_history(model)
    config = MuonOptimizersContainer.Config(
        init_from_adam=True,
        use_normuon=True,
        implementation="for-loop",
        ortho_dtype="float32",
    )
    model = copy.deepcopy(model)
    target = MuonOptimizersContainer(config, model_parts=[model])
    target.load_adam_state_dict(adam.state_dict())
    if step_other_parameters:
        for param in model.parameters():
            if param is not model.wkv_b.weight:
                param.grad = torch.ones_like(param)
        target.step()
    dcp.save({"optim": target}, checkpoint_id=tmp_path)

    restored_model = copy.deepcopy(model)
    config = copy.copy(config)
    config.init_from_adam = False
    restored = MuonOptimizersContainer(config, model_parts=[restored_model])
    dcp.load({"optim": restored}, checkpoint_id=tmp_path)
    for param, restored_param in zip(model.parameters(), restored_model.parameters()):
        param.grad = torch.ones_like(param)
        restored_param.grad = param.grad.clone()
    target.step()
    restored.step()
    for param, restored_param in zip(model.parameters(), restored_model.parameters()):
        torch.testing.assert_close(param, restored_param, rtol=0, atol=0)
