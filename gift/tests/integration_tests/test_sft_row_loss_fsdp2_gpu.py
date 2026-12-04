"""SFT row MAIN through FSDP2 SUM, shared heads and AdamW accumulation.

Run under torchrun with two or four CUDA ranks. This small fp32 oracle verifies
loss and optimizer normalization; production BF16/selective-AC Trainer checks
remain a separate integration gate.
"""

from collections.abc import Iterator
from copy import deepcopy
from datetime import timedelta
import os
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import DTensor

from tests.integration_tests.test_sample_loss_fsdp2_gpu import _SharedDecoder
from torchtitan.components.loss import ChunkedCELoss, CrossEntropyLoss, IGNORE_INDEX
from torchtitan.distributed.fsdp import disable_fsdp_gradient_division


@pytest.fixture(scope="module")
def row_main_cuda() -> Iterator[tuple[int, int, torch.device]]:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size in (2, 4), "Use two or four ranks for this focused oracle"
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    try:
        yield rank, world_size, device
    finally:
        dist.destroy_process_group()
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32


def _full_cpu(value: torch.Tensor) -> torch.Tensor:
    if isinstance(value, DTensor):
        value = value.full_tensor()
    return value.detach().cpu()


def _policy_flags(groups: list[Any]) -> list[tuple[Any, ...]]:
    return [
        (
            group.reduce_grads,
            getattr(group, "all_reduce_grads", None),
            group.reshard_after_backward,
            group.post_forward_mesh_info,
        )
        for group in groups
    ]


def _fixture(world_size: int, empty_window: bool) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(41015)
    inputs = torch.randint(0, 16, (world_size, 2, 2, 7), generator=generator)
    labels = torch.randint(0, 16, inputs.shape, generator=generator)
    for rank in range(world_size):
        for micro in range(2):
            for row in range(2):
                count = 1 + (rank + micro * 3 + row * 2) % 6
                labels[rank, micro, row, count:] = IGNORE_INDEX
    labels[-1].fill_(IGNORE_INDEX)
    if empty_window:
        labels.fill_(IGNORE_INDEX)
    return inputs, labels


@pytest.mark.skipif(
    not torch.cuda.is_available() or "RANK" not in os.environ,
    reason="Run with torchrun on two or four CUDA ranks",
)
@pytest.mark.parametrize("kind", ["ordinary", "chunked"])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("empty_window", [False, True])
def test_sft_row_main_fsdp2_sum_shared_head_and_adamw(
    kind: str,
    tied: bool,
    empty_window: bool,
    row_main_cuda: tuple[int, int, torch.device],
) -> None:
    rank, world_size, device = row_main_cuda
    mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp_shard",))
    torch.manual_seed(2005)
    model = _SharedDecoder(tied).to(device)
    reference = deepcopy(model)
    shared = (
        [model.embedding, model.norm, model.head] if tied else [model.norm, model.head]
    )
    fully_shard(shared, mesh=mesh, reshard_after_forward=False)
    fully_shard(model.block, mesh=mesh, reshard_after_forward=True)
    if not tied:
        fully_shard(model.embedding, mesh=mesh, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, reshard_after_forward=False)
    disable_fsdp_gradient_division(model)
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_force_sum_reduction_for_comms(True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.005, betas=(0.9, 0.95), weight_decay=0.01
    )
    oracle_optimizer = torch.optim.AdamW(
        reference.parameters(), lr=0.005, betas=(0.9, 0.95), weight_decay=0.01
    )
    config = (
        ChunkedCELoss.Config(num_chunks=3)
        if kind == "chunked"
        else CrossEntropyLoss.Config()
    )
    loss_fn = config.build()
    loss_fn.execution_scale = 1 / (world_size * 2)
    if kind == "chunked":
        loss_fn.set_lm_head(model.head)
    inputs, labels = _fixture(world_size, empty_window)
    global_tokens = (labels[rank] != IGNORE_INDEX).sum(dtype=torch.int64).to(device)
    dist.all_reduce(global_tokens, op=dist.ReduceOp.SUM)
    assert global_tokens.cpu() == (labels != IGNORE_INDEX).sum()
    assert (labels[-1] != IGNORE_INDEX).sum() == 0
    total = torch.zeros((), device=device)
    for micro in range(2):
        sync = micro == 1
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.set_requires_gradient_sync(sync, recurse=False)
                module.set_reshard_after_backward(sync, recurse=False)
        hidden = model(inputs[rank, micro].to(device), False)
        local_labels = labels[rank, micro].to(device)
        # Raw supervision precedes causal alignment and remains the row divisor.
        targets = loss_fn.pack_targets(
            local_labels,
            torch.arange(7, device=device).expand_as(local_labels),
            pre_shift_target_counts=(local_labels != IGNORE_INDEX).sum(-1) + 1,
        )
        prediction = model.head(hidden) if kind == "ordinary" else hidden
        state = model.head._get_fsdp_state()
        groups = getattr(state, "_fsdp_param_groups", None)
        if groups is None:
            groups = [state._fsdp_param_group]
        assert len(groups[0].modules) >= 2
        flags = _policy_flags(groups)
        loss = loss_fn(
            prediction,
            targets,
        )
        # Shared plain-FSDP heads retain the canonical reduction policy for
        # decoder backward; chunked loss restores the other borrowed settings.
        expected_flags = (
            [
                (True, True if all_reduce is not None else None, backward, forward)
                for _, all_reduce, backward, forward in flags
            ]
            if kind == "chunked"
            else flags
        )
        assert _policy_flags(groups) == expected_flags
        loss.backward()
        total += loss.detach()
    dist.all_reduce(total, op=dist.ReduceOp.SUM)

    num_samples = world_size * 2 * 2
    oracle_loss = torch.zeros((), device=device)
    for owner in range(world_size):
        for micro in range(2):
            hidden = reference(inputs[owner, micro].to(device), False)
            logits = reference.head(hidden)
            row_sums = (
                F.cross_entropy(
                    logits.float().flatten(0, 1),
                    labels[owner, micro].to(device).flatten(),
                    reduction="none",
                    ignore_index=IGNORE_INDEX,
                )
                .view_as(labels[owner, micro])
                .sum(-1)
            )
            raw_counts = ((labels[owner, micro] != IGNORE_INDEX).sum(-1) + 1).to(device)
            oracle_loss = oracle_loss + (row_sums / raw_counts).sum() / num_samples
    oracle_loss.backward()
    torch.testing.assert_close(total, oracle_loss.detach(), rtol=3e-5, atol=3e-6)
    if empty_window:
        assert total == 0
    reference_parameters = dict(reference.named_parameters())
    for name, actual in model.named_parameters():
        expected = reference_parameters[name]
        assert actual.grad is not None and expected.grad is not None, name
        torch.testing.assert_close(
            _full_cpu(actual.grad),
            expected.grad.cpu(),
            rtol=4e-5,
            atol=3e-6,
            msg=lambda message: f"{name}: {message}",
        )
    optimizer.step()
    oracle_optimizer.step()
    for name, actual in model.named_parameters():
        expected = reference_parameters[name]
        torch.testing.assert_close(
            _full_cpu(actual),
            expected.detach().cpu(),
            rtol=4e-5,
            atol=3e-6,
            msg=lambda message: f"updated {name}: {message}",
        )
        actual_state: dict[str, Any] = optimizer.state[actual]
        expected_state = oracle_optimizer.state[expected]
        for key in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                _full_cpu(actual_state[key]),
                expected_state[key].cpu(),
                rtol=5e-5,
                atol=3e-7,
                msg=lambda message: f"AdamW {name}/{key}: {message}",
            )
    if tied:
        assert model.head.weight is model.embedding.weight
    dist.barrier()
