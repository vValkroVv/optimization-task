"""Validation aggregation contract for original-sample-averaged LM loss."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

from torchtitan.components.loss import (
    ChunkedCELoss,
    CrossEntropyLoss,
    IGNORE_INDEX,
    MTPLoss,
)
from torchtitan.components.validate import Validator
from torchtitan.config.schema.datasets.streaming.text.dataloader import (
    StreamingTextDataLoaderConfig,
)


def _reference_head(hidden, labels, weight):
    logits = torch.nn.functional.linear(hidden, weight)
    return sum(
        torch.nn.functional.cross_entropy(
            logits[row], labels[row], reduction="sum", ignore_index=-100
        )
        / labels[row].ne(-100).sum().clamp_min(1)
        for row in range(len(labels))
    )


class _HiddenModel(nn.Module):
    """A strict forward signature exposes leaked producer-only metadata."""

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(4, 7, bias=False)
        self.seen_token_masks: list[torch.Tensor] = []

    def forward(
        self,
        inputs: Any,
        *,
        positions: Any = None,
        token_mask: Any = None,
        batch_metadata: Any = None,
    ) -> Any:
        if batch_metadata is not None:
            token_mask = batch_metadata.token_mask
        assert token_mask is not None
        self.seen_token_masks.append(token_mask.clone())
        return (
            torch.stack([inputs, inputs * 0.7, inputs * 1.2])
            if getattr(self, "num_heads", 1) == 3
            else inputs
        )


@pytest.mark.parametrize("input_validity", [False, True])
@pytest.mark.parametrize("tail_rows", [1, 2])
@pytest.mark.parametrize("num_heads", [1, 3])
def test_sample_validation_pools_numerators_over_all_original_rows(
    input_validity: Any,
    tail_rows: int,
    num_heads: int,
) -> None:
    """Full batches with empty aligned rows use pooled original B."""
    dp_enabled = False
    torch.manual_seed(641)
    model = _HiddenModel()
    model.num_heads = num_heads
    loss = (
        ChunkedCELoss.Config(num_chunks=2)
        if num_heads == 1
        else MTPLoss.Config(num_chunks=2, loss_weights=[0.2, 0.3])
    ).build()
    loss.set_lm_head(model.head)
    first_hidden = torch.randn(2, 4, 4)
    second_hidden = torch.randn(tail_rows, 4, 4)
    first_labels = torch.tensor([[IGNORE_INDEX] * 4, [IGNORE_INDEX] * 4])
    second_labels = torch.tensor(
        [
            [IGNORE_INDEX, 2, 3, IGNORE_INDEX],
            [4, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
        ]
    )
    second_labels = second_labels[:tail_rows]
    validator = cast(Any, Validator.__new__(Validator))
    validator.aux_loss = None
    validator.config = SimpleNamespace(steps=2)
    validator.parallel_dims = SimpleNamespace(
        cp_enabled=False,
        pp_enabled=False,
        dp_enabled=dp_enabled,
        dp_cp_enabled=dp_enabled,
        get_mesh=lambda name: type("Mesh", (), {"get_group": lambda self: "batch"})(),
        get_optional_mesh=lambda name: name,
    )
    validator.parallelism = SimpleNamespace(full_dtensor=False)
    validator.loss_fn = loss
    validator._sample_loss = isinstance(validator.loss_fn, CrossEntropyLoss)
    validator._builtin_loss = loss
    validator.dl_config = StreamingTextDataLoaderConfig(sft_mode=True)
    validator._validation_dataloader = [
        ({"input": first_hidden}, first_labels),
        ({"input": second_hidden}, second_labels),
    ]
    for inputs, labels in validator._validation_dataloader:
        inputs["pre_shift_target_counts"] = (labels != IGNORE_INDEX).sum(dim=-1)
        inputs["token_labels_mask"] = labels != IGNORE_INDEX
        inputs["token_mask"] = labels != IGNORE_INDEX
    if input_validity:
        for inputs, labels in validator._validation_dataloader:
            inputs["token_mask"] = torch.ones_like(labels, dtype=torch.bool)
    validator.validation_context = nullcontext
    log_validation = Mock()
    validator.metrics_processor = SimpleNamespace(log_validation=log_validation)

    expected = torch.zeros(())
    for head, weight in enumerate([1.0] if num_heads == 1 else [1.0, 0.2, 0.3]):
        factor = [1.0, 0.7, 1.2][head]
        for hidden, targets in [
            (first_hidden, first_labels),
            (second_hidden, second_labels),
        ]:
            shifted = targets if head == 0 else MTPLoss._shift_labels(targets, head)
            expected += weight * _reference_head(
                hidden * factor, shifted, model.head.weight
            )
    expected /= 2 + tail_rows

    with patch("torchtitan.components.validate.utils.device_type", "cpu"):
        validator.validate([model], step=8)
    reported = log_validation.call_args.kwargs
    torch.testing.assert_close(
        torch.tensor(reported["loss"]), expected, rtol=1e-5, atol=1e-6
    )
    assert reported["step"] == 8
    assert len(model.seen_token_masks) == 2
    expected_masks = (
        [
            torch.ones_like(labels, dtype=torch.bool)
            for labels in (first_labels, second_labels)
        ]
        if input_validity
        else [first_labels != IGNORE_INDEX, second_labels != IGNORE_INDEX]
    )
    for actual, expected_mask in zip(model.seen_token_masks, expected_masks):
        torch.testing.assert_close(actual, expected_mask)
    assert model.head.weight.grad is None
