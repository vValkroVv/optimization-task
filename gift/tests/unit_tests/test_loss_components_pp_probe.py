# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The pipeline's shape probe is not a microbatch, wherever it lands.

On its first ``schedule.step`` the last stage runs the loss once more to learn
the gradient shapes (``stage.py::_backward_metadata_inference``), and that
value never enters the schedule's ``losses``. WHERE it runs among the real
microbatches is a torch implementation detail — currently after the first
forward, which is exactly where trimming by count kept the probe and dropped a
real microbatch (NaN loss_ce on step 1 under PP with EMA, measured). The loss
therefore stamps every call with the identity of the tensor it returned, and
``keep_microbatches`` keeps the calls whose stamp is in ``losses``.
"""

from typing import Any

import pytest
import torch

from tests.utils import make_loss_metadata
from torchtitan.components.loss import CrossEntropyLoss


def _loss() -> CrossEntropyLoss:
    loss_fn = CrossEntropyLoss(CrossEntropyLoss.Config())
    loss_fn.reset_components()
    return loss_fn


def _batch(vocab: int = 8, tokens: int = 4) -> Any:
    torch.manual_seed(0)
    labels = torch.randint(0, vocab, (1, tokens))
    return torch.randn(1, tokens, vocab), labels, make_loss_metadata(labels)


def _reference(n: int) -> torch.Tensor:
    loss_fn = _loss()
    pred, labels, metadata = _batch()
    for _ in range(n):
        loss_fn(pred, labels, batch_metadata=metadata)
    return loss_fn.components()[loss_fn.component_name]


@pytest.mark.parametrize("probe_position", [0, 1, 4, 8])
def test_the_probe_is_dropped_wherever_it_lands(probe_position: Any) -> None:
    loss_fn = _loss()
    pred, labels, metadata = _batch()
    nan_pred = torch.full_like(pred, float("nan"))

    losses: list[torch.Tensor] = []
    for index in range(9):
        if index == probe_position:
            loss_fn(
                nan_pred, labels, batch_metadata=metadata
            )  # the probe; never enters ``losses``
        else:
            losses.append(loss_fn(pred, labels, batch_metadata=metadata))
    loss_fn.keep_microbatches(losses)

    recorded = loss_fn.components()[loss_fn.component_name]
    assert torch.isfinite(recorded).all()
    assert torch.equal(recorded, _reference(8))


def test_each_call_is_its_own_slot_even_without_begin_call() -> None:
    # ChunkedCELoss (and this CE via BaseLoss) close a slot on return; a loss
    # that never opens one explicitly must still not fold two microbatches
    # into one dict, or the probe could never be taken back out.
    loss_fn = _loss()
    pred, labels, metadata = _batch()
    loss_fn(pred, labels, batch_metadata=metadata)
    loss_fn(pred, labels, batch_metadata=metadata)
    assert len(loss_fn._calls) == 2


def test_gradient_accumulation_keeps_earlier_microbatches() -> None:
    # The trainer prunes once per schedule.step; calls accepted by a previous
    # prune sit behind the watermark and must survive the next one.
    loss_fn = _loss()
    pred, labels, metadata = _batch()

    first = [loss_fn(pred, labels, batch_metadata=metadata) for _ in range(2)]
    loss_fn(
        nan_pred := torch.full_like(pred, float("nan")), labels, batch_metadata=metadata
    )  # probe
    loss_fn.keep_microbatches(first)
    second = [loss_fn(pred, labels, batch_metadata=metadata) for _ in range(2)]
    loss_fn.keep_microbatches(second)

    recorded = loss_fn.components()[loss_fn.component_name]
    assert torch.isfinite(recorded).all()
    assert torch.equal(recorded, _reference(4))
    del nan_pred


def test_out_of_sync_bookkeeping_fails_loudly() -> None:
    loss_fn = _loss()
    pred, labels, metadata = _batch()
    loss_fn(pred, labels, batch_metadata=metadata)
    stranger = torch.tensor(1.0)
    with pytest.raises(RuntimeError, match="out of sync"):
        loss_fn.keep_microbatches([stranger])
