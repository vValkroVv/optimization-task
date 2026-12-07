from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.distributed.checkpoint as dcp

import torchtitan.trainer as trainer_module
from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.loss import ChunkedCELoss, MSELoss
from torchtitan.callbacks.base import Event, MutableState
from torchtitan.config.schema.datasets.streaming.text.dataloader import (
    StreamingTextDataLoaderConfig,
)
from torchtitan.trainer import Trainer


def _build_trainer(trainer_type: Any = Trainer, *, sft_mode: bool = False) -> Any:
    value = cast(Any, trainer_type.__new__(trainer_type))
    value.device = torch.device("cpu")
    value.step = 1
    value.ntokens_seen = torch.zeros((), dtype=torch.int64)
    value.gradient_accumulation_steps = 1
    value.model_parts = [torch.nn.Identity()]
    value._batch_pad_token_id = None
    value.optimizers = SimpleNamespace(
        zero_grad=lambda: None,
        step=lambda: None,
    )
    scheduler = SimpleNamespace(get_last_lr=lambda: [1.0])
    value.lr_schedulers = SimpleNamespace(
        schedulers=[scheduler],
        step=lambda: None,
    )
    value.checkpointer = SimpleNamespace(maybe_wait_for_staging=lambda: None)
    value.metrics_processor = SimpleNamespace(
        should_log=lambda step: False,
        ntokens_since_last_log=0,
        data_loading_times=[],
    )
    value.callbacks = SimpleNamespace(
        emit=lambda event, trainer, **fields: MutableState(trainer=trainer, **fields),
        handler=SimpleNamespace(callbacks=[], schedule={Event.batch_prepared: ()}),
    )
    value.loss_fn = MSELoss.Config().build()
    value.parallel_dims = SimpleNamespace(
        dp_enabled=True,
        dp_cp_enabled=True,
        dp_replicate=2,
        dp_shard=4,
        cp=1,
        ep_enabled=False,
        pp_enabled=False,
        get_mesh=lambda name: name,
        get_optional_mesh=lambda name: None,
    )
    value.aux_loss = AuxLossTracker(
        value.model_parts, parallel_dims=value.parallel_dims, device=value.device
    )
    value.config = SimpleNamespace(
        dataloader=StreamingTextDataLoaderConfig(sft_mode=sft_mode),
        training=SimpleNamespace(max_norm=1.0, seq_len=10),
        parallelism=SimpleNamespace(fsdp_backend="fsdp2"),
    )
    return value


def test_train_step_stores_global_token_count(monkeypatch: Any) -> None:
    trainer = _build_trainer()
    seen = {}
    callback_calls = []

    def forward_backward_step(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return torch.tensor(0.0)

    emit = trainer.callbacks.emit

    def record_callback(event: Any, owner: Any, **fields: Any) -> Any:
        callback_calls.append((event, fields))
        return emit(event, owner, **fields)

    def reduce(value: Any, group: Any) -> None:
        assert group == "batch"
        torch.testing.assert_close(value, torch.tensor(3))
        value.fill_(37)

    trainer.forward_backward_step = forward_backward_step
    trainer.callbacks.emit = record_callback
    trainer.parallel_dims.get_mesh = lambda name: type(
        "Mesh", (), {"get_group": lambda self: "batch", "size": lambda self: 2}
    )()
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    monkeypatch.setattr(
        trainer_module.dist_utils,
        "clip_grad_norm_",
        lambda *args, **kwargs: torch.tensor(0.0),
    )
    labels = torch.tensor([[1, 2, -100, 3]])
    data_iterator = iter(
        [
            (
                {
                    "input": torch.ones_like(labels),
                    "token_mask": torch.tensor([[True, True, False, True]]),
                },
                labels,
            )
        ]
    )
    trainer.train_step(data_iterator)
    assert "global_valid_tokens" not in seen
    assert trainer.ntokens_seen.item() == 37
    from torchtitan.callbacks import Event

    forward_counts = [
        fields["global_valid_tokens"]
        for event, fields in callback_calls
        if event == Event.after_forward
    ]
    assert [count.item() for count in forward_counts] == [37]


def test_flux_train_step_stores_global_token_count(monkeypatch: Any) -> None:
    from torchtitan.models.flux.trainer import FluxTrainer

    trainer = _build_trainer(FluxTrainer)
    trainer.forward_backward_step = lambda **kwargs: torch.tensor(0.0)

    def reduce(value: Any, mesh: Any) -> Any:
        assert value.item() == 20
        assert mesh == "batch"
        return 200

    monkeypatch.setattr(trainer_module.dist_utils, "dist_sum", reduce)
    monkeypatch.setattr(
        trainer_module.dist_utils,
        "clip_grad_norm_",
        lambda *args, **kwargs: torch.tensor(0.0),
    )
    labels = torch.zeros((2, 1))
    data_iterator: Any = iter([({}, labels)])
    trainer.train_step(data_iterator)
    assert trainer.ntokens_seen.item() == 200


def test_checkpoint_token_count_is_topology_independent(tmp_path: Any) -> None:
    source = _build_trainer()
    source.step = 9
    source.ntokens_seen.fill_(12345)
    assert source.state_dict() == {"step": 9, "ntokens_seen": 12345}
    source_path = tmp_path / "checkpoint"
    dcp.save({"train_state": source}, checkpoint_id=source_path)

    target = _build_trainer()
    target.parallel_dims = SimpleNamespace(
        dp_replicate=3,
        dp_shard=8,
        cp=2,
    )
    dcp.load({"train_state": target}, checkpoint_id=source_path)
    assert target.step == 9
    assert target.ntokens_seen.item() == 12345


def test_chunked_loss_accumulation_boundary_resets_each_optimizer_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = _build_trainer()
    trainer.gradient_accumulation_steps = 3
    trainer.loss_fn = ChunkedCELoss(ChunkedCELoss.Config())
    observed: list[bool] = []

    def forward_backward_step(**kwargs: Any) -> torch.Tensor:
        observed.append(trainer.loss_fn.is_last_accumulation_step)
        return torch.tensor(0.0)

    trainer.forward_backward_step = forward_backward_step
    trainer.parallel_dims.get_mesh = lambda name: SimpleNamespace(
        get_group=lambda: "batch", size=lambda: 1
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda value, group: None)
    monkeypatch.setattr(
        trainer_module.dist_utils,
        "clip_grad_norm_",
        lambda *args, **kwargs: torch.tensor(0.0),
    )
    labels = torch.tensor([[1]])
    for _ in range(2):
        trainer.train_step(
            iter(
                [
                    (
                        {
                            "input": labels,
                            "token_mask": torch.ones_like(labels, dtype=torch.bool),
                        },
                        labels,
                    )
                ]
                * 3
            )
        )
    assert observed == [False, False, True, False, False, True]
