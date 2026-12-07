# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy

import torch
from torch import nn

from tests.utils import make_loss_metadata
from torchtitan.components.loss import ChunkedCELoss


class _ObservedChunkedCELoss(ChunkedCELoss):
    def __init__(self):
        super().__init__(self.Config(num_chunks=3))
        self.decoder_gradients = []

    def _finish(self, hidden_states, accumulated_grad, total_loss):
        self.decoder_gradients.append(accumulated_grad.detach().clone())
        return super()._finish(hidden_states, accumulated_grad, total_loss)


def test_bf16_compute_keeps_fp32_decoder_buffer_and_bf16_leaf_gradients():
    torch.manual_seed(73)
    head = nn.Linear(5, 11, bias=False, dtype=torch.bfloat16)
    reference_head = copy.deepcopy(head)
    loss_fn = _ObservedChunkedCELoss()
    loss_fn.set_lm_head(head)
    hidden = torch.randn(2, 7, 5, dtype=torch.bfloat16, requires_grad=True)
    expected_hidden_gradient = torch.zeros_like(hidden)

    loss_fn.execution_scale = 0.5
    # Two microbatches deposit into the same BF16 leaves. The oracle uses only
    # native CE/autograd and concatenation, independently of GradAccumulator.
    for _ in range(2):
        labels = torch.randint(11, (2, 7))
        labels[0, 1:3] = -100
        labels[1, -1] = -100
        counts = (labels != -100).sum(-1)
        chunk_gradients = []
        expected_loss = torch.zeros(())
        for features, targets in zip(hidden.detach().chunk(3, 1), labels.chunk(3, 1)):
            features = features.contiguous().requires_grad_()
            logits = reference_head(features).float()
            token_losses = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), targets.flatten(), reduction="none"
            ).view_as(targets)
            row_weights = (counts * hidden.shape[0]).float().reciprocal()
            objective = (token_losses * row_weights[:, None]).sum() * 0.5
            objective.backward()
            chunk_gradients.append(features.grad.detach().float())
            expected_loss += objective.detach()
        expected_decoder_gradient = torch.cat(chunk_gradients, dim=1)
        expected_hidden_gradient.add_(expected_decoder_gradient.to(torch.bfloat16))

        actual_loss = loss_fn(
            hidden,
            labels,
            batch_metadata=make_loss_metadata(labels, counts=counts),
        )
        # This is the real tensor passed to the decoder bridge, before autograd
        # converts it back to the BF16 input/parameter gradient dtype.
        torch.testing.assert_close(
            loss_fn.decoder_gradients[-1], expected_decoder_gradient, rtol=0, atol=0
        )
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
        actual_loss.backward()
        torch.testing.assert_close(
            hidden.grad, expected_hidden_gradient, rtol=0, atol=0
        )
        torch.testing.assert_close(
            head.weight.grad, reference_head.weight.grad, rtol=0, atol=0
        )
        assert hidden.grad.dtype == torch.bfloat16
        assert head.weight.grad.dtype == torch.bfloat16
