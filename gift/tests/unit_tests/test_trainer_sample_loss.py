"""Stored SFT rows through real Trainer accumulation, SGD and pooled validation.

Only device/logging/checkpoint services use CPU fixtures. Expected values come
from dense CE and literal labels, independently of the loss target helpers.
"""

from typing import Any, cast

from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

import torchtitan.trainer as trainer_module
from torchtitan.components.loss import ChunkedCELoss, CrossEntropyLoss, MTPLoss
from torchtitan.components.validate import Validator
from torchtitan.config import ParallelismConfig
from torchtitan.models.common.attention import AttentionMaskKind, MaskType

IGNORE = -100
ALIGNED = torch.tensor([[2, IGNORE, 3, IGNORE], [IGNORE] * 4])


class _CPUModel(torch.nn.Module):
    """Small dense model with a strict metadata-free forward signature."""

    def __init__(self, mtp=False):
        super().__init__()
        self.mtp = mtp
        self._num_mtp_heads = int(mtp)
        self._needs_token_labels_mask = True
        self._needs_mtp_horizons = False
        self.attention_config = SimpleNamespace(
            mask_type=MaskType.CAUSAL, attention_mask_kind=AttentionMaskKind.NONE
        )
        self.embedding = torch.nn.Embedding(8, 3)
        self.future = torch.nn.Linear(3, 3, bias=False) if mtp else None
        self.lm_head = torch.nn.Linear(3, 7, bias=False)
        self._skip_lm_head = False
        with torch.no_grad():
            self.embedding.weight.copy_(torch.arange(24).reshape(8, 3) / 20)
            self.lm_head.weight.copy_(torch.arange(21).reshape(7, 3) / 17)
            if self.future is not None:
                self.future.weight.copy_(torch.arange(9).reshape(3, 3) / 13)

    def forward(self, inputs, *, positions=None, token_mask=None, batch_metadata=None):
        hidden = self.embedding(inputs)
        if self.mtp and self.training:
            hidden = torch.stack([hidden, self.future(hidden)])
        return hidden if self._skip_lm_head else self.lm_head(hidden)


def _parallel_dims():
    return SimpleNamespace(
        dp_enabled=False,
        dp_cp_enabled=False,
        cp_enabled=False,
        pp_enabled=False,
        tp_enabled=False,
        ep_enabled=False,
        get_optional_mesh=lambda name: None,
    )


def _trainer(loss_config):
    # Reuse the ordinary Trainer fixture's no-op logging/checkpoint services.
    # Forward, backward, loss bookkeeping, clipping, SGD and callbacks stay real.
    from tests.unit_tests.test_trainer_token_count import _build_trainer
    from torchtitan.components.aux_loss import AuxLossTracker

    trainer = _build_trainer(sft_mode=True)
    model = _CPUModel(mtp=isinstance(loss_config, MTPLoss.Config))
    model._skip_lm_head = isinstance(loss_config, ChunkedCELoss.Config)
    trainer.model_parts = [model]
    trainer.parallel_dims = _parallel_dims()
    trainer.loss_fn = loss_config.build()
    if model._skip_lm_head:
        trainer.loss_fn.set_lm_head(model.lm_head)
    trainer.aux_loss = AuxLossTracker(
        [model],
        parallel_dims=trainer.parallel_dims,
        device=trainer.device,
        loss_fn=trainer.loss_fn,
    )
    trainer.config.parallelism = ParallelismConfig(full_dtensor=False)
    trainer.config.training.max_norm = float("inf")
    trainer.gradient_accumulation_steps = 2
    trainer.train_context = nullcontext
    trainer.optimizers = torch.optim.SGD(model.parameters(), lr=0.05)
    return trainer


def _validator(loss_fn: Any, batches: Any, *, dims: Any = None) -> Any:
    metrics = SimpleNamespace(log_validation=Mock())
    config = Validator.Config(enable=True, steps=len(batches))
    validator = config.build(
        parallelism=ParallelismConfig(),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        parallel_dims=dims or _parallel_dims(),
        loss_fn=loss_fn,
        validation_context=nullcontext,
        metrics_processor=metrics,
        seq_len=4,
        local_batch_size=2,
    )
    validator._validation_dataloader = deepcopy(batches)
    return validator, metrics


def _row_numerator(
    model: Any, inputs: Any, aligned: Any, pre_shift_target_counts: Any = None
) -> Any:
    """Sum independent per-original-row means, including zero-target rows."""
    logits = model.lm_head(model.embedding(inputs))
    token_ce = F.cross_entropy(
        logits.flatten(0, 1),
        aligned.flatten(),
        ignore_index=IGNORE,
        reduction="none",
    ).reshape_as(aligned)
    valid_counts = (
        (aligned != IGNORE).sum(-1)
        if pre_shift_target_counts is None
        else pre_shift_target_counts
    )
    return (token_ce.sum(-1) / valid_counts.clamp_min(1)).sum()


@pytest.mark.parametrize("kind", ["chunked", "mtp"])
def test_real_mds_trainer_accumulation_and_pooled_validation(
    tmp_path: Any, kind: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real stored SFT rows exercise producer -> dense loss -> SGD -> eval."""
    from tests.unit_tests.test_streaming_text_sft import _loader, _write_mds

    rows = [
        ([1, 2, 3, 4], [1, 2, IGNORE, 3]),
        ([4, 3], [4, IGNORE]),
        ([2, 3, 4], [IGNORE, 3, 4]),
        ([5, 6], [IGNORE, 6]),
    ]
    _write_mds(tmp_path, rows)
    batches = list(_loader(tmp_path, padding_multiple=2))
    assert [len(labels) for _, labels in batches] == [2, 2]
    literal_aligned = [
        ALIGNED,
        torch.tensor([[3, 4, IGNORE, IGNORE], [6, IGNORE, IGNORE, IGNORE]]),
    ]
    config = {
        "ce": CrossEntropyLoss.Config(),
        "chunked": ChunkedCELoss.Config(num_chunks=2),
        "mtp": MTPLoss.Config(num_chunks=2, loss_weights=[0.25]),
    }[kind]
    trainer = _trainer(config)
    monkeypatch.setattr(trainer_module.utils, "device_type", "cpu")
    reference = deepcopy(trainer.model_parts[0])
    values = []
    for (inputs, labels), aligned in zip(batches, literal_aligned):
        main = _row_numerator(
            reference, inputs["input"], aligned, inputs["pre_shift_target_counts"]
        )
        if kind == "mtp":
            hidden = reference.future(reference.embedding(inputs["input"]))
            future_labels = torch.cat(
                [aligned[:, 1:], torch.full_like(aligned[:, :1], IGNORE)], dim=1
            )
            logits = reference.lm_head(hidden)
            ce = F.cross_entropy(
                logits.flatten(0, 1),
                future_labels.flatten(),
                ignore_index=IGNORE,
                reduction="none",
            ).reshape_as(future_labels)
            future = (ce.sum(-1) / (future_labels != IGNORE).sum(-1).clamp_min(1)).sum()
            main = main + 0.25 * future
        values.append(main / (len(labels) * 2))
    cast(torch.Tensor, sum(values)).backward()
    torch.optim.SGD(reference.parameters(), lr=0.05).step()
    trainer.train_step(iter(deepcopy(batches)))
    for actual, wanted in zip(
        trainer.model_parts[0].parameters(), reference.parameters()
    ):
        torch.testing.assert_close(actual, wanted)
        assert actual.grad is not None
        assert wanted.grad is not None
        torch.testing.assert_close(actual.grad, wanted.grad)
    reference.eval()
    pooled = (
        sum(
            _row_numerator(
                reference, inputs["input"], aligned, inputs["pre_shift_target_counts"]
            )
            for (inputs, _), aligned in zip(batches, literal_aligned)
        )
        / 4
    )
    validator, metrics = _validator(
        trainer.loss_fn, list(_loader(tmp_path, padding_multiple=2))
    )
    validator.validate(trainer.model_parts, step=10)
    torch.testing.assert_close(
        torch.tensor(metrics.log_validation.call_args.kwargs["loss"]), pooled
    )
