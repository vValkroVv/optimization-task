"""Two-rank FSDP2 aligned CE/MTP mean-of-means backward and SGD oracle."""

from collections.abc import Iterator

from typing import cast

from typing import Any

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import DTensor

from torchtitan.components.loss import (
    ChunkedCELoss,
    CrossEntropyLoss,
    IGNORE_INDEX,
    MTPLoss,
)
from torchtitan.distributed.fsdp import disable_fsdp_gradient_division
from torchtitan.distributed.gfsdp._tensor import RaggedShardDTensor
from torchtitan.distributed.gfsdp.fully_shard import fully_shard as g_fully_shard
from tests.utils import make_loss_metadata


def _aligned_reference(
    hidden: Any,
    labels: Any,
    weight: Any,
    weights: Any,
    pre_shift_target_counts: Any = None,
) -> Any:
    """Dense aligned oracle: actual per-head valid counts and original rows."""
    total = hidden.new_zeros(())
    for index, coefficient in enumerate([1.0, *weights]):
        shifted = labels.clone()
        if index:
            shifted = labels.roll(-index, dims=1).clone()
            shifted[:, -index:] = IGNORE_INDEX
        denominators = (
            pre_shift_target_counts
            if index == 0 and pre_shift_target_counts is not None
            else (shifted != IGNORE_INDEX).sum(-1)
        )
        logits = F.linear(hidden[index], weight)
        ce = F.cross_entropy(
            logits.float().flatten(0, 1),
            shifted.flatten(),
            reduction="none",
            ignore_index=IGNORE_INDEX,
        ).view_as(labels)
        total = total + coefficient * (ce.sum(-1) / denominators.clamp_min(1)).sum()
    return total


@pytest.fixture(scope="session")
def distributed_cuda() -> Iterator[Any]:
    """Keep one NCCL process group for all parametrized cases in this process."""
    assert int(os.environ["WORLD_SIZE"]) == 2
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        yield rank, device
    finally:
        if owns_group:
            dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or "RANK" not in os.environ,
    reason="Run with torchrun on two CUDA ranks",
)
@pytest.mark.parametrize("frozen_decoder", [False, True])
@pytest.mark.parametrize("backend", ["fsdp2", "gfsdp"])
def test_fsdp2_aligned_sample_loss_matches_dense_global_step(
    frozen_decoder: bool, backend: str, distributed_cuda: Any
) -> None:
    """Different local B and accumulation B, including an empty shifted row."""
    defer_sync, kind = False, "chunked"
    rank, device = distributed_cuda
    mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("dp_shard",))
    generator = torch.Generator(device="cpu").manual_seed(2046)
    full_hidden = torch.randn(3, 6, 6, 5, generator=generator)
    labels = torch.tensor(
        [
            [0, 1, 2, 3, IGNORE_INDEX, IGNORE_INDEX],
            [1, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
            [2, IGNORE_INDEX, 1, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
            [1, 2, 3, 4, IGNORE_INDEX, IGNORE_INDEX],
            [IGNORE_INDEX] * 6,
            [4, IGNORE_INDEX, 2, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
        ]
    )
    pre_shift_target_counts = (labels != IGNORE_INDEX).sum(-1)
    labels = labels.roll(-1, dims=-1).clone()
    labels[..., -1] = IGNORE_INDEX
    weights = [0.25, 0.75] if kind == "mtp" else []
    initial_weight = torch.randn(7, 5, generator=generator) * 0.2
    head = nn.Linear(5, 7, bias=False, device=device)
    with torch.no_grad():
        head.weight.copy_(initial_weight.to(device))
    shard = fully_shard if backend == "fsdp2" else g_fully_shard
    shard(head, mesh=mesh)
    disable_fsdp_gradient_division(head)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    optimizer.zero_grad(set_to_none=True)
    config = {
        "ordinary": CrossEntropyLoss.Config(),
        "chunked": ChunkedCELoss.Config(num_chunks=3),
        "mtp": MTPLoss.Config(num_chunks=3, loss_weights=[0.25, 0.75]),
    }[kind]
    loss_fn = config.build()
    loss_fn.execution_scale = 1 / (2 * 2)
    if kind != "ordinary":
        loss_fn.set_lm_head(head)
    all_microbatches = (
        (slice(0, 2), slice(2, 3)),
        (slice(3, 4), slice(4, 6)),
    )
    microbatches = all_microbatches[rank]
    local_loss = torch.zeros((), device=device)
    cast(Any, head).set_reshard_after_forward(False)
    hidden_grads = []
    for index, rows in enumerate(microbatches):
        sync = not defer_sync or index == len(microbatches) - 1
        cast(Any, head).set_requires_gradient_sync(sync)
        cast(Any, head).set_reshard_after_backward(sync)
        state = cast(Any, head)._get_fsdp_state()
        state._lazy_init()
        groups = getattr(state, "_fsdp_param_groups", None)
        if groups is None:
            groups = [state._fsdp_param_group]
        hidden = (
            full_hidden[:, rows].to(device).detach().requires_grad_(not frozen_decoder)
        )
        aligned = labels[rows].to(device)
        targets = loss_fn.pack_targets(
            aligned, pre_shift_target_counts=pre_shift_target_counts[rows].to(device)
        )
        pred = hidden if kind == "mtp" else hidden[0]
        if kind == "ordinary":
            pred = head(pred)
        out = loss_fn(
            pred,
            targets,
            **(
                {"batch_metadata": make_loss_metadata(targets)} if kind == "mtp" else {}
            ),
        )
        local_loss += out.detach()
        out.backward()
        if frozen_decoder:
            assert hidden.grad is None
        else:
            assert hidden.grad is not None
            hidden_grads.append(hidden.grad.detach().cpu())
    global_loss = local_loss.clone()
    dist.all_reduce(global_loss)
    assert head.weight.grad is not None
    assert isinstance(head.weight.grad, (DTensor, RaggedShardDTensor))
    assert head.weight.grad is not None
    full_grad = cast(DTensor, head.weight.grad).full_tensor().cpu()
    optimizer.step()
    full_updated_weight = cast(DTensor, head.weight).full_tensor().detach().cpu()

    oracle_weight = initial_weight.clone().requires_grad_()
    oracle_hidden = full_hidden.clone().requires_grad_()
    oracle_loss = sum(
        _aligned_reference(
            oracle_hidden[:, rows],
            labels[rows],
            oracle_weight,
            weights,
            pre_shift_target_counts[rows],
        )
        / (labels[rows].shape[0] * 2 * 2)
        for rank_batches in all_microbatches
        for rows in rank_batches
    )
    oracle_loss.backward()
    torch.testing.assert_close(
        global_loss.cpu(), oracle_loss.detach(), rtol=2e-5, atol=2e-6
    )
    assert oracle_weight.grad is not None
    torch.testing.assert_close(full_grad, oracle_weight.grad, rtol=2e-5, atol=2e-6)
    for actual, rows in zip(hidden_grads, microbatches, strict=not frozen_decoder):
        assert oracle_hidden.grad is not None
        torch.testing.assert_close(
            actual, oracle_hidden.grad[:, rows], rtol=2e-5, atol=2e-6
        )
    assert oracle_weight.grad is not None
    torch.testing.assert_close(
        full_updated_weight,
        initial_weight - 0.1 * oracle_weight.grad,
        rtol=2e-5,
        atol=2e-6,
    )


class _SharedDecoder(nn.Module):
    """Shared output unit, with optional embedding/head parameter identity."""

    def __init__(self, tied: Any) -> None:
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.block = nn.Linear(8, 8)
        self.norm = nn.LayerNorm(8)
        self.head = nn.Linear(8, 16, bias=False)
        if tied:
            self.head.weight = self.embedding.weight

    def forward(self, tokens: Any, mtp: Any) -> Any:
        hidden = self.norm(torch.tanh(self.block(self.embedding(tokens))))
        return (
            torch.stack((hidden, hidden * 0.7 + 0.1, hidden * 1.3 - 0.1))
            if mtp
            else hidden
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or "RANK" not in os.environ,
    reason="Run with torchrun on two CUDA ranks",
)
@pytest.mark.parametrize("backend", ["fsdp2", "gfsdp"])
def test_shared_hsdp_output_aligned_loss_deferred_sync_and_sgd(
    backend: str, distributed_cuda: Any
) -> None:
    """Real replica SUM, shared norm/head and tied embedding under accumulation."""
    from copy import deepcopy

    mtp, tied = True, True
    rank, device = distributed_cuda
    # Two data owners exercise the HSDP replica all-reduce with one shard each.
    mesh = init_device_mesh("cuda", (2, 1), mesh_dim_names=("dp_replicate", "dp_shard"))
    torch.manual_seed(2005)
    model = _SharedDecoder(tied)
    oracle = deepcopy(model)
    model.to(device)
    shard = fully_shard if backend == "fsdp2" else g_fully_shard
    shared = (
        [model.embedding, model.norm, model.head] if tied else [model.norm, model.head]
    )
    shard(shared, mesh=mesh, reshard_after_forward=False)
    shard(model.block, mesh=mesh, reshard_after_forward=True)
    if not tied:
        shard(model.embedding, mesh=mesh, reshard_after_forward=True)
    shard(model, mesh=mesh, reshard_after_forward=False)
    if backend == "gfsdp":
        cast(Any, model).set_allow_no_grad_reduce(True)
    disable_fsdp_gradient_division(model)
    generator = torch.Generator().manual_seed(1231)
    inputs = torch.randint(0, 16, (2, 2, 2, 7), generator=generator)
    labels = torch.randint(0, 16, (2, 2, 2, 7), generator=generator)
    labels[0, :, 1, 1:] = IGNORE_INDEX
    labels[:, :, :, 5:] = IGNORE_INDEX
    labels[1, :, 0, ::2] = IGNORE_INDEX
    pre_shift_target_counts = (labels != IGNORE_INDEX).sum(-1)
    labels = labels.roll(-1, dims=-1).clone()
    labels[..., -1] = IGNORE_INDEX
    weights = [0.25, 0.75] if mtp else []
    config = (
        MTPLoss.Config(num_chunks=3, loss_weights=weights)
        if mtp
        else ChunkedCELoss.Config(num_chunks=3)
    )
    loss_fn = config.build()
    loss_fn.execution_scale = 1 / (2 * 2)
    loss_fn.set_lm_head(model.head)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for micro in range(2):
        sync = micro == 1
        for module in model.modules():
            if isinstance(module, FSDPModule):
                cast(Any, module).set_requires_gradient_sync(sync, recurse=False)
                if backend == "fsdp2":
                    cast(Any, module).set_reshard_after_backward(sync, recurse=False)
        hidden = model(inputs[rank, micro].to(device), mtp)
        state = cast(Any, model.head)._get_fsdp_state()
        groups = getattr(state, "_fsdp_param_groups", None)
        if groups is None:
            groups = [state._fsdp_param_group]
        assert len(groups[0].modules) >= 2
        packed_targets = loss_fn.pack_targets(
            labels[rank, micro].to(device),
            pre_shift_target_counts=pre_shift_target_counts[rank, micro].to(device),
        )
        result = loss_fn(
            hidden,
            packed_targets,
            **({"batch_metadata": make_loss_metadata(packed_targets)} if mtp else {}),
        )
        result.backward()
        total += result.detach()
    dist.all_reduce(total)
    oracle_loss = torch.zeros(())
    for other in range(2):
        for micro in range(2):
            hidden = oracle(inputs[other, micro], mtp)
            if not mtp:
                hidden = hidden.unsqueeze(0)
            oracle_loss = (
                oracle_loss
                + _aligned_reference(
                    hidden,
                    labels[other, micro],
                    oracle.head.weight,
                    weights,
                    pre_shift_target_counts[other, micro],
                )
                / 8
            )
    oracle_loss.backward()
    torch.testing.assert_close(total.cpu(), oracle_loss.detach(), rtol=3e-5, atol=3e-6)
    reference_parameters = dict(oracle.named_parameters())
    for name, actual in model.named_parameters():
        assert actual.grad is not None
        assert reference_parameters[name].grad is not None
        torch.testing.assert_close(
            cast(DTensor, actual.grad).full_tensor().cpu(),
            reference_parameters[name].grad,
            rtol=3e-5,
            atol=3e-6,
        )
    optimizer.step()
    for name, actual in model.named_parameters():
        expected = reference_parameters[name]
        assert expected.grad is not None
        torch.testing.assert_close(
            cast(DTensor, actual).full_tensor().detach().cpu(),
            expected.detach() - 0.01 * expected.grad,
            rtol=3e-5,
            atol=3e-6,
        )
    dist.barrier()
