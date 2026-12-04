"""Exercise a full SFT checkpoint across a 1 -> 2 -> 1 CPU/Gloo resize."""

from datetime import timedelta
from pathlib import Path
from itertools import islice

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from torchtitan.components.checkpoint import CheckpointManager, TRAIN_STATE
from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.optimizer import OptimizersContainer
from torchtitan.distributed.backends.fsdp2 import FSDP2Backend
from torchtitan.trainer import Trainer
from tests.unit_tests.test_sft_logical_batch import _write_rows
from tests.unit_tests.test_sft_resize_streaming_gloo import _loader


_INITIAL_WEIGHT = torch.tensor(
    [[0.2, -0.3], [0.7, 0.1], [-0.4, 0.8], [0.5, -0.6]], dtype=torch.float32
)
_GRADIENTS = (
    torch.tensor([[0.1, -0.4], [0.3, 0.2], [-0.5, 0.7], [0.6, -0.2]]),
    torch.tensor([[-0.3, 0.5], [0.8, -0.1], [0.2, -0.6], [-0.4, 0.9]]),
)


class _ShardedWeight(nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(weight)


def _optimizer_config() -> OptimizersContainer.Config:
    return OptimizersContainer.Config(
        name="AdamW",
        lr=0.03,
        beta1=0.8,
        beta2=0.9,
        eps=1e-8,
        weight_decay=0.02,
        implementation="for-loop",
    )


def _make_optimizer(model: nn.Module) -> OptimizersContainer:
    return OptimizersContainer(_optimizer_config(), model_parts=[model])


def _make_scheduler(optimizers: OptimizersContainer) -> LRSchedulersContainer:
    return LRSchedulersContainer(optimizers, lambda step: 1.0 - step / 10.0)


def _full_tensor(value: torch.Tensor) -> torch.Tensor:
    if isinstance(value, DTensor):
        value = value.detach().full_tensor()
    return value.detach().cpu().clone()


def _optimizer_snapshot(optimizers: OptimizersContainer) -> dict[str, torch.Tensor]:
    return {
        key: _full_tensor(value)
        for key, value in optimizers.state_dict().items()
        if isinstance(value, torch.Tensor)
    }


def _reference_snapshots() -> dict[int, dict[str, object]]:
    """Use the same production containers on an unsharded CPU reference."""
    model = _ShardedWeight(_INITIAL_WEIGHT.clone())
    optimizers = _make_optimizer(model)
    scheduler = _make_scheduler(optimizers)
    snapshots: dict[int, dict[str, object]] = {}

    for step, gradient in enumerate(_GRADIENTS, start=1):
        model.weight.grad = gradient.clone()
        optimizers.step()
        optimizers.zero_grad()
        scheduler.step()
        assert scheduler.schedulers[0].optimizer.param_groups[0]["lr"] > 0
        assert not torch.equal(model.weight.detach(), _INITIAL_WEIGHT)
        snapshots[step] = {
            "weight": _full_tensor(model.weight),
            "optimizer": _optimizer_snapshot(optimizers),
            "last_epoch": scheduler.schedulers[0].last_epoch,
            "lr": scheduler.schedulers[0].optimizer.param_groups[0]["lr"],
        }

    return snapshots


def _assert_snapshot(
    model: _ShardedWeight,
    optimizers: OptimizersContainer,
    scheduler: LRSchedulersContainer,
    expected: dict[str, object],
    *,
    exact: bool = True,
) -> None:
    # Checkpoint transport is exact; a newly sharded optimizer update may round differently.
    rtol, atol = (0, 0) if exact else (1e-6, 1e-8)
    torch.testing.assert_close(
        _full_tensor(model.weight), expected["weight"], rtol=rtol, atol=atol
    )

    actual_optimizer = _optimizer_snapshot(optimizers)
    expected_optimizer = expected["optimizer"]
    assert actual_optimizer.keys() == expected_optimizer.keys()
    assert {key.rsplit(".", 1)[-1] for key in actual_optimizer} >= {
        "exp_avg",
        "exp_avg_sq",
        "step",
    }
    for key, expected_value in expected_optimizer.items():
        torch.testing.assert_close(
            actual_optimizer[key], expected_value, rtol=rtol, atol=atol
        )

    actual_scheduler = scheduler.schedulers[0]
    assert actual_scheduler.last_epoch == expected["last_epoch"]
    assert actual_scheduler.optimizer.param_groups[0]["lr"] == pytest.approx(
        expected["lr"]
    )


def _make_checkpoint_manager(
    root: Path,
    model: _ShardedWeight,
    optimizers: OptimizersContainer,
    scheduler: LRSchedulersContainer,
    trainer: Trainer,
    dataloader,
) -> CheckpointManager:
    config = CheckpointManager.Config(
        enable=True,
        folder="",
        interval=1,
        keep_latest_k=0,
        async_mode="disabled",
        initial_load_model_only=False,
        last_save_model_only=False,
        exclude_from_loading=[],
    )
    return CheckpointManager(
        config,
        dataloader=dataloader,
        model_parts=[model],
        sharding_backend=FSDP2Backend(),
        optimizers=optimizers,
        lr_schedulers=scheduler,
        states={TRAIN_STATE: trainer},
        sd_adapter=None,
        base_folder=str(root),
    )


def _run_resize_phase(
    rank: int,
    root: str,
    world_size: int,
    phase: str,
    reference: dict[int, dict[str, object]],
) -> None:
    root_path = Path(root)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root_path / f'rendezvous-{phase}'}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=90),
    )
    manager = None
    try:
        torch.set_num_threads(1)
        mesh = DeviceMesh("cpu", torch.arange(world_size), mesh_dim_names=("dp_shard",))
        weight = distribute_tensor(_INITIAL_WEIGHT.clone(), mesh, [Shard(0)])
        model = _ShardedWeight(weight)
        optimizers = _make_optimizer(model)
        scheduler = _make_scheduler(optimizers)
        trainer = Trainer.__new__(Trainer)
        trainer.step = 0
        trainer.ntokens_seen = torch.tensor(0, dtype=torch.int64)
        logical, microbatch = (4, 2) if world_size == 2 else (6, 1)
        dataloader = _loader(
            root_path / "mds",
            rank,
            world_size,
            f"full_checkpoint_{root_path.name}_{phase}",
            logical=logical,
            microbatch=microbatch,
        )
        manager = _make_checkpoint_manager(
            root_path,
            model,
            optimizers,
            scheduler,
            trainer,
            dataloader,
        )

        if phase == "save-one":
            iterator = iter(dataloader)
            consumed = list(islice(iterator, logical // microbatch))
            assert sum(len(labels) for _, labels in consumed) == logical
            model.weight.grad = distribute_tensor(
                _GRADIENTS[0].clone(), mesh, [Shard(0)]
            )
            optimizers.step()
            optimizers.zero_grad()
            scheduler.step()
            trainer.step = 1
            trainer.ntokens_seen.fill_(11)
            assert dataloader.state_dict()["dp_rank_0"]["sample_in_epoch"] == 6
            _assert_snapshot(model, optimizers, scheduler, reference[1])
            manager.save(curr_step=1, last_step=True)
            return

        if phase == "load-two-save-two":
            assert manager.load(step=1)

            _assert_snapshot(model, optimizers, scheduler, reference[1])
            assert trainer.step == 1
            assert trainer.ntokens_seen.item() == 11
            assert dataloader.state_dict()["dp_rank_0"]["sample_in_epoch"] == 6
            iterator = iter(dataloader)
            consumed = list(islice(iterator, logical // microbatch))
            assert sum(len(labels) for _, labels in consumed) == logical

            model.weight.grad = distribute_tensor(
                _GRADIENTS[1].clone(), mesh, [Shard(0)]
            )
            optimizers.step()
            optimizers.zero_grad()
            scheduler.step()
            trainer.step = 2
            trainer.ntokens_seen.fill_(23)
            assert dataloader.state_dict()["dp_rank_0"]["sample_in_epoch"] == 14
            _assert_snapshot(model, optimizers, scheduler, reference[2], exact=False)
            saved_snapshot = {
                "weight": _full_tensor(model.weight),
                "optimizer": _optimizer_snapshot(optimizers),
                "last_epoch": scheduler.schedulers[0].last_epoch,
                "lr": scheduler.schedulers[0].optimizer.param_groups[0]["lr"],
            }
            if rank == 0:
                torch.save(saved_snapshot, root_path / "saved-step-two.pt")
            manager.save(curr_step=2, last_step=True)
            return

        if phase == "load-one":
            assert manager.load(step=2)
            _assert_snapshot(
                model,
                optimizers,
                scheduler,
                torch.load(root_path / "saved-step-two.pt", weights_only=False),
            )
            assert trainer.step == 2
            assert trainer.ntokens_seen.item() == 23
            assert dataloader.state_dict()["dp_rank_0"]["sample_in_epoch"] == 14
            remaining = [
                row
                for inputs, _ in dataloader
                for row in inputs["input"][:, 0].tolist()
            ]
            assert len(remaining) == 24
            return

        raise AssertionError(f"unknown resize phase {phase!r}")
    finally:
        if manager is not None:
            manager.close()
        dist.destroy_process_group()


def test_full_training_checkpoint_resizes_one_to_two_and_back(tmp_path: Path) -> None:
    """Synthetic gradients verify DCP transport and AdamW updates after resizing."""
    _write_rows(tmp_path / "mds", 38)
    reference = _reference_snapshots()
    for phase, world_size in (
        ("save-one", 1),
        ("load-two-save-two", 2),
        ("load-one", 1),
    ):
        mp.start_processes(
            _run_resize_phase,
            args=(str(tmp_path), world_size, phase, reference),
            nprocs=world_size,
            join=True,
            start_method="fork",
        )


def _forward_step(model, optimizers, scheduler, batch):
    input_dict, labels = batch
    inputs = input_dict["input"][:, :2].float() / 10
    targets = labels[:, :2].float() / 10
    before = model.weight.detach().clone()
    assert scheduler.schedulers[0].optimizer.param_groups[0]["lr"] > 0
    loss = (model(inputs) - targets).square().mean()
    loss.backward()
    gradient = model.weight.grad.detach().clone()
    optimizers.step()
    optimizers.zero_grad()
    scheduler.step()
    assert not torch.equal(model.weight.detach(), before)
    return loss.detach(), gradient


def _run_forward_resume(rank, root, resume):
    """Separate processes exercise actual forward/backward before and after DCP."""
    root = Path(root)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / f'forward-{resume}'}",
        rank=rank,
        world_size=1,
        timeout=timedelta(seconds=45),
    )
    manager = None
    try:
        torch.set_num_threads(1)
        model = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0.2, -0.3], [0.7, 0.1]]))
        optimizers = _make_optimizer(model)
        scheduler = _make_scheduler(optimizers)
        trainer = Trainer.__new__(Trainer)
        trainer.step = 0
        trainer.ntokens_seen = torch.tensor(0, dtype=torch.int64)
        dataloader = _loader(
            root / "forward-mds",
            rank,
            1,
            f"forward_resume_{root.name}_{resume}",
            logical=2,
            microbatch=2,
        )
        manager = _make_checkpoint_manager(
            root, model, optimizers, scheduler, trainer, dataloader
        )
        if resume:
            assert manager.load(step=1)
            assert trainer.step == 1
            assert trainer.ntokens_seen.item() == 8
            expected = torch.load(root / "forward-reference.pt", weights_only=False)
            assert dataloader.state_dict()["dp_rank_0"]["sample_in_epoch"] == 2
            batch = next(iter(dataloader))
            assert batch[0]["input"].tolist() == expected["inputs"]
            assert batch[1].tolist() == expected["labels"]
            loss, gradient = _forward_step(model, optimizers, scheduler, batch)
            assert dataloader.state_dict()["dp_rank_0"]["sample_in_epoch"] == 4
            torch.testing.assert_close(loss, expected["loss"], rtol=0, atol=0)
            torch.testing.assert_close(gradient, expected["gradient"], rtol=0, atol=0)
            _assert_snapshot(model, optimizers, scheduler, expected)
            adam_steps = [
                value.item()
                for key, value in _optimizer_snapshot(optimizers).items()
                if key.endswith(".step")
            ]
            assert adam_steps and all(value == 2 for value in adam_steps)
        else:
            iterator = iter(dataloader)
            _forward_step(model, optimizers, scheduler, next(iterator))
            trainer.step = 1
            trainer.ntokens_seen.fill_(8)
            manager.save(curr_step=1, last_step=True)
            batch = next(iterator)
            loss, gradient = _forward_step(model, optimizers, scheduler, batch)
            torch.save(
                {
                    "weight": _full_tensor(model.weight),
                    "optimizer": _optimizer_snapshot(optimizers),
                    "last_epoch": scheduler.schedulers[0].last_epoch,
                    "lr": scheduler.schedulers[0].optimizer.param_groups[0]["lr"],
                    "loss": loss,
                    "gradient": gradient,
                    "inputs": batch[0]["input"].tolist(),
                    "labels": batch[1].tolist(),
                },
                root / "forward-reference.pt",
            )
    finally:
        if manager is not None:
            manager.close()
        dist.destroy_process_group()


def test_native_checkpoint_fresh_process_forward_backward_continuation(tmp_path):
    _write_rows(tmp_path / "forward-mds", 6)
    for resume in (False, True):
        mp.start_processes(
            _run_forward_resume,
            args=(str(tmp_path), resume),
            nprocs=1,
            join=True,
            start_method="fork",
        )
