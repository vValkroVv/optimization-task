# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.debug import CommDebugMode

from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config.schema.experiments.rl.actors.trainer import PolicyTrainerConfig
from torchtitan.config.schema.experiments.rl.grpo import GRPOLossConfig
from torchtitan.experiments.rl import scoring
from torchtitan.experiments.rl.observability import metrics as m
from torchtitan.experiments.rl.observability.metrics.actor import (
    aggregate_forward_backward_metrics,
    sum_response_entropy,
)
from torchtitan.experiments.rl.types import TrainingBatch


def _native_logprobs(logits, labels):
    return -F.cross_entropy(
        logits.float().flatten(0, 1),
        labels.flatten(),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).view_as(labels)


def _entropy_reference(logits):
    probabilities = logits.double().softmax(dim=-1)
    return -torch.special.xlogy(probabilities, probabilities).sum(dim=-1).float()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fallback_entropy_and_native_gradient(dtype, monkeypatch):
    generator = torch.Generator().manual_seed(17)
    logits = torch.randn(4, 2, 7, generator=generator, dtype=dtype).transpose(0, 1)
    logits[0, 0] = 2**20
    logits[0, 1, 2:] = -torch.inf
    logits.requires_grad_()
    labels = torch.tensor([[2, IGNORE_INDEX, 3, 5], [0, 3, 4, IGNORE_INDEX]])
    # Force multiple fallback chunks on this small, non-contiguous batch.
    monkeypatch.setattr(scoring, "_ENTROPY_CHUNK_ELEMENTS", 14)

    baseline = _native_logprobs(logits, labels)
    default_scores, default_entropy = scoring.compute_token_scores(logits, labels)
    scores, entropy = scoring.compute_token_scores(logits, labels, compute_entropy=True)
    assert default_entropy is None
    assert entropy.dtype == torch.float32 and not entropy.requires_grad
    torch.testing.assert_close(default_scores, baseline, atol=0, rtol=0)
    torch.testing.assert_close(scores, baseline, atol=0, rtol=0)
    torch.testing.assert_close(entropy, _entropy_reference(logits.detach()))
    assert entropy[0, 1] > 0

    cotangent = torch.randn(labels.shape, generator=generator)
    gradient = torch.autograd.grad(scores, logits, cotangent)[0]
    reference = torch.autograd.grad(baseline, logits, cotangent)[0]
    torch.testing.assert_close(gradient, reference, rtol=0, atol=0)
    assert torch.count_nonzero(gradient[labels == IGNORE_INDEX]) == 0


def test_training_score_route_is_independent_of_entropy(monkeypatch):
    calls = []

    def selected(logits, labels, *, compute_entropy):
        calls.append((compute_entropy, logits.requires_grad))
        return torch.zeros_like(labels, dtype=torch.float32), _entropy_reference(
            logits.detach()
        )

    monkeypatch.setattr(scoring, "cuda_selected_logprobs_supported", lambda *_: True)
    monkeypatch.setattr(scoring, "cuda_selected_logprobs", selected)
    logits = torch.tensor([[[1.0, 0.5, 0.0], [0.0, 3.0, 0.2]]], requires_grad=True)
    labels = torch.tensor([[1, 0]])
    native_scores = _native_logprobs(logits, labels)
    default_scores, _ = scoring.compute_token_scores(logits, labels)
    torch.testing.assert_close(default_scores, native_scores, atol=0, rtol=0)
    assert calls == []

    monkeypatch.setattr(scoring, "is_in_batch_invariant_mode", lambda: False)
    scores, entropy = scoring.compute_token_scores(logits, labels, compute_entropy=True)
    torch.testing.assert_close(scores, native_scores, atol=0, rtol=0)
    torch.testing.assert_close(entropy, _entropy_reference(logits.detach()))
    assert calls == [(True, False)]

    monkeypatch.setattr(scoring, "is_in_batch_invariant_mode", lambda: True)
    invariant_scores, entropy = scoring.compute_token_scores(
        logits, labels, compute_entropy=True, fp32_head=True
    )
    torch.testing.assert_close(invariant_scores, native_scores, atol=0, rtol=0)
    torch.testing.assert_close(entropy, _entropy_reference(logits.detach()))
    assert calls == [(True, False), (True, False)]

    monkeypatch.setattr(scoring, "is_in_batch_invariant_mode", lambda: False)
    scoring.compute_token_scores(logits, labels, fp32_head=True)
    scoring.compute_token_scores(logits, labels, compute_entropy=True, fp32_head=True)
    assert calls == [(True, False), (True, False), (False, True), (True, True)]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires SM90 or newer",
)
@pytest.mark.parametrize("fp32_head", [False, True])
def test_cuda_entropy_toggle_preserves_policy_scores_and_gradients(
    fp32_head, monkeypatch
):
    calls = []
    selected_logprobs = scoring.cuda_selected_logprobs

    def selected(logits, labels, *, compute_entropy):
        calls.append((compute_entropy, logits.requires_grad))
        return selected_logprobs(logits, labels, compute_entropy=compute_entropy)

    monkeypatch.setattr(scoring, "is_in_batch_invariant_mode", lambda: False)
    monkeypatch.setattr(scoring, "cuda_selected_logprobs", selected)
    generator = torch.Generator(device="cuda").manual_seed(74)
    dtype = torch.float32 if fp32_head else torch.bfloat16
    logits = torch.randn(
        2, 4, 1027, device="cuda", dtype=dtype, generator=generator, requires_grad=True
    )
    labels = torch.tensor(
        [[37, 14, IGNORE_INDEX, 1026], [0, IGNORE_INDEX, 11, 89]], device="cuda"
    )
    cotangent = torch.randn(labels.shape, generator=generator, device="cuda")
    scores, entropy = scoring.compute_token_scores(
        logits, labels, compute_entropy=True, fp32_head=fp32_head
    )
    scores_without_entropy, no_entropy = scoring.compute_token_scores(
        logits, labels, fp32_head=fp32_head
    )
    assert entropy is not None and not entropy.requires_grad
    assert no_entropy is None
    expected_calls = [(True, True), (False, True)] if fp32_head else [(True, False)]
    assert calls == expected_calls
    assert torch.equal(
        scores.view(torch.int32), scores_without_entropy.view(torch.int32)
    )

    grad = torch.autograd.grad(scores, logits, cotangent)[0]
    grad_without_entropy = torch.autograd.grad(
        scores_without_entropy, logits, cotangent
    )[0]
    bits = torch.int32 if fp32_head else torch.int16
    assert torch.equal(grad.view(bits), grad_without_entropy.view(bits))


def test_response_entropy_counts_tokens_across_microbatches():
    response_mask = torch.tensor([[False, True, False]])
    partial_entropy = sum_response_entropy(
        torch.tensor([[torch.nan, 2.0, 100.0]]), response_mask
    )
    empty_entropy = sum_response_entropy(
        torch.full((1, 3), torch.nan), torch.zeros_like(response_mask)
    )
    assert empty_entropy.item() == 0.0
    # The second value is the sum of three response tokens in a rank-reduced
    # microbatch. The overall denominator includes all four response tokens.
    metrics = aggregate_forward_backward_metrics(
        [
            {"actor/entropy": partial_entropy.item(), "loss/mean": 0.25},
            {"actor/entropy": 9.0, "loss/mean": 0.5},
            {"actor/entropy": empty_entropy.item()},
        ],
        num_global_valid_tokens=4,
    )
    outputs = m.MetricsProcessor._aggregate_metrics(
        [m.Metric(name, m.NoReduce(value)) for name, value in metrics.items()]
    )
    assert outputs == {"actor/entropy": 2.75, "loss/mean": 0.75}
    assert aggregate_forward_backward_metrics(
        [{"actor/entropy": 0.0}], num_global_valid_tokens=0
    ) == {"actor/entropy": 0.0}
    assert aggregate_forward_backward_metrics(
        [{"loss/mean": 0.0}], num_global_valid_tokens=0
    ) == {"loss/mean": 0.0}
    assert PolicyTrainerConfig(loss=GRPOLossConfig()).compute_entropy is False


def _check_dtensor_scores(rank, init_method):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=init_method)
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("tp",))
        generator = torch.Generator().manual_seed(72)
        reference = torch.randn(2, 4, 6, generator=generator, requires_grad=True)
        labels = torch.randint(0, 6, reference.shape[:-1], generator=generator)
        expected_logprobs = _native_logprobs(reference, labels)
        expected_entropy = _entropy_reference(reference.detach())
        expected_logprobs.sum().backward()

        for placement in [Replicate(), Shard(2), Shard(1)]:
            local = reference.detach()
            local_grad = reference.grad
            local_labels = labels
            local_logprobs = expected_logprobs
            local_entropy = expected_entropy
            if isinstance(placement, Shard):
                local = local.chunk(2, dim=placement.dim)[rank]
                local_grad = local_grad.chunk(2, dim=placement.dim)[rank]
                if placement.dim == 1:
                    local_labels = labels.chunk(2, dim=1)[rank]
                    local_logprobs = expected_logprobs.chunk(2, dim=1)[rank]
                    local_entropy = expected_entropy.chunk(2, dim=1)[rank]
            local = local.contiguous().requires_grad_()
            distributed = DTensor.from_local(local, mesh, (placement,))
            with CommDebugMode() as comm:
                scores, entropy = scoring.compute_token_scores(
                    distributed, local_labels, compute_entropy=True
                )
                scores.sum().backward()
            torch.testing.assert_close(scores, local_logprobs)
            torch.testing.assert_close(entropy, local_entropy)
            torch.testing.assert_close(local.grad, local_grad)
            if placement != Shard(2):
                assert comm.get_total_counts() == 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_dtensor_scores_use_complete_vocabulary_and_correct_local_gradient(tmp_path):
    mp.spawn(
        _check_dtensor_scores,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=2,
    )


@pytest.mark.parametrize("fp32_head", [False, True])
def test_policy_trainer_endpoint_with_real_grpo_loss(fp32_head, monkeypatch):
    pytest.importorskip("monarch.actor")
    pytest.importorskip("torchstore")
    pytest.importorskip("vllm")
    from torchtitan.experiments.rl.actors import trainer as actor

    class TokenTable(torch.nn.Embedding):
        config = SimpleNamespace()
        calls = 0

        def forward(self, token_ids, **kwargs):
            self.calls += 1
            return super().forward(token_ids)

    score_routes = []

    def record_score_route(logits, labels, **kwargs):
        score_routes.append(kwargs["fp32_head"])
        return scoring.compute_token_scores(logits, labels, **kwargs)

    monkeypatch.setattr(actor, "compute_token_scores", record_score_route)
    trainer = actor.PolicyTrainer.__new__(actor.PolicyTrainer)
    trainer.config = PolicyTrainerConfig(loss=GRPOLossConfig(), compute_entropy=True)
    trainer.device = torch.device("cpu")
    trainer.dp_rank = trainer.policy_version = 0
    trainer.parallel_dims = SimpleNamespace(get_optional_mesh=lambda _: None)
    trainer.loss_fn = trainer.config.loss.build()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(72)
        model = TokenTable(6, 6)
    model.lm_head = SimpleNamespace(output_in_fp32=fp32_head)
    trainer.model_parts = [model]
    trainer.optimizers = torch.optim.SGD(model.parameters(), lr=0.1)
    ids = torch.tensor([[0, 1, 2, 3]])
    mask = torch.tensor([[False, True, True, False]])
    token_mask = torch.tensor([[True, True, True, False]])
    labels = torch.tensor([[1, 2, 3, IGNORE_INDEX]])
    logits = model.weight.detach()[ids]
    batch = TrainingBatch(
        token_ids=ids,
        labels=labels,
        positions=torch.tensor([[0, 1, 2, 0]]),
        token_mask=token_mask,
        token_labels_mask=mask,
        generator_logprobs=_native_logprobs(logits, labels),
        loss_mask=mask,
        advantages=mask.float(),
    )
    # Monarch's endpoint descriptor stores the implementation. Call it locally
    # to exercise the actor's real scoring, loss and reduction without a mesh.
    run = actor.PolicyTrainer.forward_backward._method
    outputs = asyncio.run(run(trainer, [batch], num_global_valid_tokens=2))
    assert outputs["actor/entropy"] == pytest.approx(
        _entropy_reference(logits)[mask].sum().item()
    )
    assert outputs["loss/mean"] == pytest.approx(-1.0)
    assert model.calls == 1
    enabled_grad = model.weight.grad.clone()

    trainer.config.compute_entropy = False
    outputs = asyncio.run(run(trainer, [batch], num_global_valid_tokens=2))
    assert "actor/entropy" not in outputs
    assert model.calls == 2
    assert score_routes == [fp32_head, fp32_head]
    torch.testing.assert_close(model.weight.grad, enabled_grad, atol=0, rtol=0)
