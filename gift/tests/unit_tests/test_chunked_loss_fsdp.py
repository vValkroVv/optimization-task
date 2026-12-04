# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Shared-head loss gradients with HSDP and tied weights."""

from typing import Any, cast

import copy
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.loss import ChunkedCELoss, cross_entropy_loss, MTPLoss
from tests.utils import make_loss_metadata


class _TiedHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.head = nn.Linear(8, 16, bias=False)
        self.head.weight = self.embedding.weight

    def forward(self, tokens: Any) -> Any:
        hidden = self.embedding(tokens)
        return torch.stack([hidden, 0.7 * hidden])


class TestChunkedLossFSDP(DTensorTestBase):
    world_size = 4

    def _run_head(self, *, weights: Any = (0.3,)) -> Any:
        torch.manual_seed(42)
        head: Any = nn.Linear(8, 16, bias=False).to(self.device_type)
        reference: Any = copy.deepcopy(head)
        mesh = init_device_mesh(
            self.device_type,
            (2, 2),
            mesh_dim_names=("dp_replicate", "dp_shard"),
        )
        fully_shard(head, mesh=mesh)
        head.set_gradient_divide_factor(1.0)
        head.set_force_sum_reduction_for_comms(True)
        # MTPLoss rejects empty loss_weights: zero MTP heads is plain chunked CE.
        criterion = (
            MTPLoss(MTPLoss.Config(num_chunks=2, loss_weights=list(weights)))
            if weights
            else ChunkedCELoss(ChunkedCELoss.Config(num_chunks=2))
        )
        criterion.set_lm_head(head)
        generator = torch.Generator().manual_seed(71)
        inputs = [
            torch.randn(len(weights) + 1, 2, 4, 8, generator=generator)
            for _ in range(2)
        ]
        labels = torch.randint(16, (2, 4), generator=generator)
        # Match the reference's row sum when testing the SUM reduction policy.
        criterion.execution_scale = labels.shape[0]
        expected_inputs = []
        for value in inputs:
            # detach: on CPU ``.to`` is a no-op and ``requires_grad_`` would
            # mutate the shared input, breaking the no-grad eval pass below
            value = value.to(self.device_type).detach().requires_grad_(True)
            objective = cross_entropy_loss(
                reference(value[0]),
                labels.to(self.device_type),
                (labels != -100).sum(dim=-1).to(self.device_type),
            )
            for k, weight in enumerate(weights, 1):
                shifted = MTPLoss._shift_labels(labels, k).to(self.device_type)
                objective = objective + weight * cross_entropy_loss(
                    reference(value[k]), shifted, (shifted != -100).sum(dim=-1)
                )
            objective.backward()
            expected_inputs.append(value.grad)
        peers = 4
        expected_weight = reference.weight.grad * peers
        observed = []
        with (
            patch.object(
                dist, "reduce_scatter_single", wraps=dist.reduce_scatter_single
            ) as rs,
            patch.object(dist, "all_reduce", wraps=dist.all_reduce) as ar,
        ):
            for index, value in enumerate(inputs):
                value = value.to(self.device_type)
                target = labels.to(self.device_type)
                value = value.detach().requires_grad_(True)
                result = criterion(
                    value if weights else value[0],
                    criterion.pack_targets(
                        target, pre_shift_target_counts=(target != -100).sum(-1)
                    ),
                    sync_all_reduce=index == 1,
                    batch_metadata=make_loss_metadata(
                        criterion.pack_targets(
                            target, pre_shift_target_counts=(target != -100).sum(-1)
                        )
                    ),
                )
                result.backward()
                observed.append(value.grad)
            rs_count, ar_count = rs.call_count, ar.call_count
        # Direct calls never reach the trainer/REDUCE_GRAD finalization that
        # waits on the async reduces; mirror it before reading grads.
        head.set_is_last_backward(True)
        cast(Any, fully_shard).state(head)._root_post_backward_final_callback()
        torch.testing.assert_close(
            head.weight.grad.full_tensor(), expected_weight, rtol=1e-5, atol=1e-5
        )
        for actual, expected in zip(observed, expected_inputs):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        self.assertEqual(rs_count, 2)
        self.assertEqual(ar_count, 1)
        state = cast(Any, fully_shard).state(head)
        for group in state._fsdp_param_groups:
            self.assertIsNone(group._partial_reduce_output)
            for parameter in group.fsdp_params:
                self.assertIsNone(parameter.unsharded_accumulated_grad)
        # Evaluation must leave gradients and synchronization ready for training.
        sharded_weight = head.weight
        saved_grad = sharded_weight.grad.clone()
        with torch.no_grad():
            hidden = inputs[0][0].to(self.device_type)
            target = labels.to(self.device_type)
            result = criterion(
                hidden,
                criterion.pack_targets(
                    target, pre_shift_target_counts=(target != -100).sum(-1)
                ),
                batch_metadata=make_loss_metadata(
                    criterion.pack_targets(
                        target, pre_shift_target_counts=(target != -100).sum(-1)
                    )
                ),
            )
        self.assertFalse(result.requires_grad)
        torch.testing.assert_close(sharded_weight.grad, saved_grad, rtol=0, atol=0)
        for group in state._fsdp_param_groups:
            self.assertTrue(group.reduce_grads)
            self.assertTrue(group.all_reduce_grads)

    @with_comms
    def test_hsdp_main_and_mtp(self) -> None:
        self._run_head()

    @with_comms
    def test_hsdp_zero_mtp(self) -> None:
        self._run_head(weights=())

    @with_comms
    def test_hsdp_zero_weight_last_mtp(self) -> None:
        self._run_head(weights=(0.3, 0.0))

    @with_comms
    def test_tied_embedding_head_keeps_per_prediction_sync(self) -> None:
        torch.manual_seed(42)
        model: Any = _TiedHead().to(self.device_type)
        reference: Any = copy.deepcopy(model)
        mesh = init_device_mesh(
            self.device_type, (2, 2), mesh_dim_names=("replicate", "shard")
        )
        fully_shard([model.embedding, model.head], mesh=mesh)
        fully_shard(model, mesh=mesh)
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.set_gradient_divide_factor(1.0)
                module.set_force_sum_reduction_for_comms(True)
        criterion = MTPLoss(MTPLoss.Config(num_chunks=2, loss_weights=[0.3]))
        criterion.set_lm_head(model.head)
        generator = torch.Generator().manual_seed(17)
        tokens = torch.randint(16, (2, 4), generator=generator).to(self.device_type)
        labels = torch.randint(16, (2, 4), generator=generator).to(self.device_type)
        criterion.execution_scale = labels.shape[0]
        ref_hidden = reference(tokens)
        shifted = MTPLoss._shift_labels(labels, 1)
        expected = cross_entropy_loss(
            reference.head(ref_hidden[0]), labels, (labels != -100).sum(dim=-1)
        ) + 0.3 * cross_entropy_loss(
            reference.head(ref_hidden[1]), shifted, (shifted != -100).sum(dim=-1)
        )
        expected.backward()
        result = criterion(
            model(tokens),
            criterion.pack_targets(
                labels, pre_shift_target_counts=(labels != -100).sum(-1)
            ),
            sync_all_reduce=False,
            batch_metadata=make_loss_metadata(
                criterion.pack_targets(
                    labels, pre_shift_target_counts=(labels != -100).sum(-1)
                )
            ),
        )
        result.backward()
        torch.testing.assert_close(
            model.head.weight.grad.full_tensor(),
            reference.head.weight.grad * 4,
            rtol=1e-5,
            atol=1e-5,
        )
        state = cast(Any, fully_shard).state(model.head)
        for group in state._fsdp_param_groups:
            self.assertIsNone(group._partial_reduce_output)
