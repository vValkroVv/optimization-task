"""NCCL regressions for CUDA CE with native FSDP2 and interleaved GFSDP2."""

import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard import _fsdp_param_group as native_param_group
from torch.distributed.tensor import DTensor, Shard

from torchtitan.components import loss as loss_module
from torchtitan.components.loss import ChunkedCELoss, IGNORE_INDEX
from torchtitan.config import ParallelismConfig
from torchtitan.distributed.fsdp import (
    disable_fsdp_gradient_division,
    get_fsdp_param_groups,
)
from torchtitan.distributed.gfsdp import _param_group as gfsdp_param_group
from torchtitan.distributed.gfsdp._api import MixedPrecisionPolicy as GFSDPPrecision
from torchtitan.distributed.gfsdp._direct_head_dw_writer import HeadDwWriter
from torchtitan.distributed.gfsdp._tensor import RaggedShardDTensor
from torchtitan.distributed.gfsdp.fully_shard import fully_shard as g_fully_shard
from torchtitan.distributed.pipeline_parallel import (
    MetadataSilentStage,
    _build_pipeline_schedule,
    _get_pp_rank_to_stage_indices_mapping,
)
from torchtitan.models.common.embeddings.token_debeddings import Unembedding
from torchtitan.models.common.regularization import apply_softcap


_WIDTH = 64
_VOCAB = 64
_NUM_CHUNKS = 2
_LR = 0.1


@pytest.fixture(scope="session")
def nccl_cuda() -> Iterator[tuple[torch.device, int]]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size not in (2, 4) or not torch.cuda.is_available():
        pytest.skip("Run with torchrun on two or four CUDA ranks")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        supported = torch.tensor(
            int(torch.cuda.get_device_capability(device)[0] >= 9), device=device
        )
        dist.all_reduce(supported, op=dist.ReduceOp.MIN)
        if not supported.item():
            pytest.skip("CUDA CE requires SM90 or newer on every rank")
        yield device, world_size
    finally:
        if owns_group:
            dist.destroy_process_group()


def _head(vocab: int, cap: float) -> Unembedding:
    return Unembedding.Config(
        in_features=_WIDTH, out_features=vocab, logit_softcap=cap
    ).build()


def _local_shard(param: torch.Tensor) -> torch.Tensor:
    if isinstance(param, DTensor):
        assert param.placements == (Shard(0),)
        return param.detach().to_local(grad_placements=(Shard(0),))
    assert isinstance(param, RaggedShardDTensor)
    with torch.no_grad():
        return param.detach().to_local()


class _NativeDecoder(nn.Module):
    def __init__(self, *, tied: bool, vocab: int, cap: float) -> None:
        super().__init__()
        self.head = _head(vocab, cap)
        self.embedding = nn.Embedding(vocab, _WIDTH) if tied else None
        if self.embedding is not None:
            self.head.weight = self.embedding.weight
            with torch.no_grad():
                self.head.weight.mul_(0.125)

    def forward(self, inputs: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        return inputs if self.embedding is None else inputs + self.embedding(tokens)


@contextmanager
def _record_native_head_reduce(monkeypatch: pytest.MonkeyPatch):
    """Observe the actual pack and collective only within a head backward."""
    packed_sizes: list[int] = []
    reused_inputs: list[bool] = []
    grad_ptr: int | None = None
    foreach_reduce = native_param_group.foreach_reduce
    chunk_cat = torch._chunk_cat
    reduce_scatter_single = dist.reduce_scatter_single

    def record_reduce(params, grads, *args, **kwargs):
        nonlocal grad_ptr
        assert len(params) == len(grads) == 1
        assert grads[0].dtype == torch.float32
        grad_ptr = grads[0].data_ptr()
        try:
            return foreach_reduce(params, grads, *args, **kwargs)
        finally:
            grad_ptr = None

    def record_pack(tensors, dim, num_chunks, *, out):
        if grad_ptr is not None:
            packed_sizes.append(out.numel())
        return chunk_cat(tensors, dim, num_chunks, out=out)

    def record_scatter(output, input, *args, **kwargs):
        if grad_ptr is not None:
            reused_inputs.append(input.data_ptr() == grad_ptr)
        return reduce_scatter_single(output, input, *args, **kwargs)

    with monkeypatch.context() as observe:
        observe.setattr(native_param_group, "foreach_reduce", record_reduce)
        observe.setattr(torch, "_chunk_cat", record_pack)
        observe.setattr(dist, "reduce_scatter_single", record_scatter)
        yield packed_sizes, reused_inputs


@pytest.mark.parametrize(
    ("tied", "cap", "vocab"),
    [
        pytest.param(False, 0.0, _VOCAB, id="separate"),
        pytest.param(True, 30.0, _VOCAB, id="tied-softcap"),
        pytest.param(False, 30.0, _VOCAB + 1, id="padded-shard"),
    ],
)
def test_native_fsdp2_cuda_ce_and_reduce_scatter_input(
    nccl_cuda: tuple[torch.device, int],
    monkeypatch: pytest.MonkeyPatch,
    tied: bool,
    cap: float,
    vocab: int,
) -> None:
    device, world_size = nccl_cuda
    mesh = init_device_mesh("cuda", (world_size // 2, 2), mesh_dim_names=("pair", "dp"))
    dp_mesh = mesh["dp"]
    dp_rank = dp_mesh.get_local_rank()
    generator = torch.Generator().manual_seed(751 + dp_rank)
    inputs = torch.randn(2, 2, 8, _WIDTH, generator=generator).to(
        device, torch.bfloat16
    )
    tokens = torch.randint(vocab, (2, 2, 8), generator=generator, device="cpu").to(
        device
    )
    labels = torch.randint(vocab, (2, 2, 8), generator=generator, device="cpu").to(
        device
    )
    labels[..., -2:] = IGNORE_INDEX
    labels[1, 0, ::2] = IGNORE_INDEX
    policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32
    )
    results = []

    for use_cuda_ce in (False, True):
        torch.manual_seed(318)
        model = _NativeDecoder(tied=tied, vocab=vocab, cap=cap).to(device)
        if model.embedding is None:
            fully_shard(model.head, mesh=dp_mesh, mp_policy=policy)
        else:
            fully_shard(
                [model.embedding, model.head],
                mesh=dp_mesh,
                mp_policy=policy,
                reshard_after_forward=False,
            )
        fully_shard(model, mesh=dp_mesh, mp_policy=policy)
        disable_fsdp_gradient_division(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=_LR)
        (parameter,) = model.parameters()
        assert parameter is model.head.weight
        initial_shard = _local_shard(parameter).clone()
        loss_fn = ChunkedCELoss.Config(
            num_chunks=_NUM_CHUNKS, use_cuda_ce=use_cuda_ce
        ).build()
        loss_fn.execution_scale = 1 / (len(inputs) * dp_mesh.size())
        loss_fn.set_lm_head(model.head)
        losses = []
        hidden_grads = []
        for mb_inputs, mb_tokens, mb_labels in zip(inputs, tokens, labels, strict=True):
            hidden = model(mb_inputs.clone().requires_grad_(), mb_tokens)
            hidden.retain_grad()
            with _record_native_head_reduce(monkeypatch) as (packs, reused):
                value = loss_fn(hidden, mb_labels)
            value.backward()
            losses.append(value.detach())
            assert hidden.grad is not None
            hidden_grads.append(hidden.grad)
            exact = vocab % dp_mesh.size() == 0
            assert reused == [use_cuda_ce and exact]
            packed_size = (vocab + vocab % dp_mesh.size()) * _WIDTH
            assert packs == ([] if use_cuda_ce and exact else [packed_size])
        assert loss_fn._cuda_ce_logged is use_cuda_ce
        assert model.head.weight is parameter
        if model.embedding is not None:
            assert model.embedding.weight is parameter
        assert parameter.grad is not None and parameter.grad.dtype == torch.float32
        head_grad = _local_shard(parameter.grad).clone()
        optimizer.step()
        update = _local_shard(parameter) - initial_shard
        torch.testing.assert_close(update, -_LR * head_grad, rtol=2e-5, atol=2e-8)
        results.append(
            (
                torch.stack(losses),
                torch.stack(hidden_grads),
                head_grad,
                update,
            )
        )

    torch.testing.assert_close(results[1][0], results[0][0], rtol=2e-5, atol=2e-6)
    for actual, expected in zip(results[1][1:], results[0][1:], strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-5)
    if tied:
        # Separate dense leaves let us verify that the same sharded parameter
        # received both the lookup and projection contributions.
        torch.manual_seed(318)
        weight = _NativeDecoder(tied=True, vocab=vocab, cap=cap).head.weight.to(device)
        project = weight.detach().requires_grad_()
        lookup = weight.detach().clone().requires_grad_()
        for mb_inputs, mb_tokens, mb_labels in zip(inputs, tokens, labels, strict=True):
            hidden = mb_inputs + F.embedding(mb_tokens, lookup.to(torch.bfloat16))
            counts = mb_labels.ne(IGNORE_INDEX).sum(-1).clamp_min(1)
            mb_loss = hidden.new_zeros((), dtype=torch.float32)
            for h, y in zip(
                hidden.chunk(_NUM_CHUNKS, 1),
                mb_labels.chunk(_NUM_CHUNKS, 1),
                strict=True,
            ):
                logits = apply_softcap(
                    F.linear(h.contiguous(), project.to(torch.bfloat16)), cap
                )
                terms = F.cross_entropy(
                    logits.float().flatten(0, 1),
                    y.flatten(),
                    reduction="none",
                    ignore_index=IGNORE_INDEX,
                ).view_as(y)
                mb_loss = mb_loss + (terms.sum(-1) / counts).sum()
            (mb_loss * (loss_fn.execution_scale / len(mb_labels))).backward()
        assert project.grad is not None and lookup.grad is not None
        assert project.grad.count_nonzero() and lookup.grad.count_nonzero()
        total_grad = project.grad + lookup.grad
        dist.all_reduce(total_grad, group=dp_mesh.get_group())
        torch.testing.assert_close(
            results[1][2],
            total_grad.chunk(dp_mesh.size())[dp_rank],
            rtol=2e-2,
            atol=2e-5,
        )


class _PipelinePart(nn.Module):
    def __init__(self, *, last: bool) -> None:
        super().__init__()
        self.block = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.head = _head(_VOCAB, cap=30.0) if last else None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.block(inputs).tanh()


class _ObservedStage(MetadataSilentStage):
    reducing_gradients = False

    def perform_reduce_grad(self, grad_scale_factor: int) -> None:
        self.reducing_gradients = True
        try:
            super().perform_reduce_grad(grad_scale_factor)
        finally:
            self.reducing_gradients = False


def _run_gfsdp_pipeline(
    mesh: DeviceMesh,
    device: torch.device,
    *,
    use_cuda_ce: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]]:
    schedule_name = "Interleaved1F1B"
    num_microbatches = 4
    indices = _get_pp_rank_to_stage_indices_mapping(
        mesh["pp"].get_local_rank(), 2, schedule_name, 4
    )
    torch.manual_seed(472)
    parts = [_PipelinePart(last=index == 3) for index in range(4)]
    policy = GFSDPPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    shard_options = dict(mesh=mesh["dp"], mp_policy=policy, reshard_after_forward=False)
    stages = []
    for index in indices:
        part = parts[index].to(device)
        g_fully_shard(part.block, **shard_options)
        if part.head is not None:
            g_fully_shard(part.head, **shard_options)
        root = g_fully_shard(part, **shard_options)
        root.set_allow_no_grad_reduce(True)
        disable_fsdp_gradient_division(root)
        stages.append(
            _ObservedStage(part, index, 4, device, group=mesh["pp"].get_group())
        )
    parameters = [p for index in indices for p in parts[index].parameters()]
    optimizer = torch.optim.SGD(parameters, lr=_LR)
    loss_fn = ChunkedCELoss.Config(
        num_chunks=_NUM_CHUNKS, use_cuda_ce=use_cuda_ce
    ).build()
    loss_fn.execution_scale = 1 / (num_microbatches * mesh["dp"].size())
    loss_stage = next((stage for stage in stages if stage.is_last), None)
    head = parts[-1].head if loss_stage is not None else None
    head_param = None
    if head is not None:
        loss_fn.set_lm_head(head)
        (head_group,) = get_fsdp_param_groups(head, initialize=False)
        (head_param,) = head_group.fsdp_params
    schedule = _build_pipeline_schedule(
        parallelism=ParallelismConfig(
            pipeline_parallel_degree=2,
            pipeline_parallel_schedule=schedule_name,
            pipeline_parallel_microbatch_size=1,
            fsdp_backend="gfsdp2",
        ),
        local_batch_size=num_microbatches,
        stages=stages,
        loss_fn=loss_fn,
    )
    write = HeadDwWriter.write
    reduce_scatter = gfsdp_param_group.reduce_scatter
    cuda_ce = loss_module.cuda_ce
    writes: list[tuple[bool, int]] = []
    reductions: list[tuple[bool, int, int]] = []
    ce_caps: list[float] = []

    def record_write(self, grad, hidden, slot, add, plan):
        writes.append((add, slot.data_ptr()))
        return write(self, grad, hidden, slot, add, plan)

    def record_reduce(params, used, sharded, full, *args, **kwargs):
        if loss_stage is not None and params[0] is head_param:
            assert len(used) == 1 and used[0] is head_param
            reductions.append(
                (loss_stage.reducing_gradients, len(writes), full.data_ptr())
            )
        return reduce_scatter(params, used, sharded, full, *args, **kwargs)

    def record_ce(logits, labels, scales, cap):
        ce_caps.append(cap)
        return cuda_ce(logits, labels, scales, cap)

    results = []
    generator = torch.Generator().manual_seed(1800 + mesh["dp"].get_local_rank())
    with monkeypatch.context() as observe:
        observe.setattr(HeadDwWriter, "write", record_write)
        observe.setattr(gfsdp_param_group, "reduce_scatter", record_reduce)
        observe.setattr(loss_module, "cuda_ce", record_ce)
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            weights_before = [_local_shard(p).clone() for p in parameters]
            inputs = torch.randn(num_microbatches, 16, _WIDTH, generator=generator).to(
                device, torch.bfloat16
            )
            labels = torch.randint(
                _VOCAB, (num_microbatches, 16), generator=generator
            ).to(device)
            labels[0, ::2] = IGNORE_INDEX
            labels[1, -3:] = IGNORE_INDEX
            losses: list[torch.Tensor] = []
            writes.clear()
            reductions.clear()
            ce_caps.clear()
            # An arbitrary pre-hook disqualifies direct writes but leaves
            # the schedule responsible for the ordinary pending gradient.
            fallback = step == 2 and head is not None
            with (
                head.register_forward_pre_hook(lambda module, args: None)
                if fallback
                else nullcontext()
            ):
                args = (inputs,) if 0 in indices else ()
                schedule.step(*args, target=labels, losses=losses, return_outputs=False)
            grads = []
            for parameter in parameters:
                assert (
                    parameter.grad is not None and parameter.grad.dtype == torch.float32
                )
                grads.append(_local_shard(parameter.grad).clone())
            optimizer.step()
            updates = [
                _local_shard(p) - old
                for p, old in zip(parameters, weights_before, strict=True)
            ]
            results.append(([loss.detach() for loss in losses], grads, updates))
            if head is not None:
                assert len(losses) == num_microbatches
                num_writes = num_microbatches * _NUM_CHUNKS
                if use_cuda_ce and not fallback:
                    assert ce_caps == [30.0] * num_writes
                    assert [add for add, _ in writes] == [False] + [True] * (
                        num_writes - 1
                    )
                    assert len({slot for _, slot in writes}) == 1
                    assert reductions == [(True, num_writes, writes[0][1])]
                else:
                    assert writes == ce_caps == []
                    if use_cuda_ce:
                        assert len(reductions) == 1 and reductions[0][:2] == (True, 0)
    return results


def test_gfsdp2_interleaved_head_accumulates_until_reduce_grad(
    nccl_cuda: tuple[torch.device, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    device, world_size = nccl_cuda
    if world_size != 4:
        pytest.skip("PP2/DP2 requires four CUDA ranks")
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("pp", "dp"))
    reference = _run_gfsdp_pipeline(
        mesh, device, use_cuda_ce=False, monkeypatch=monkeypatch
    )
    candidate = _run_gfsdp_pipeline(
        mesh, device, use_cuda_ce=True, monkeypatch=monkeypatch
    )
    # Native GEMMs round each chunk dW to BF16 before FP32 accumulation.
    # Allow absolute rounding error when chunks cancel and relative error
    # when their contributions add. The SGD delta scales that error by the LR.
    for actual_step, expected_step in zip(candidate, reference, strict=True):
        actual_losses, actual_grads, actual_updates = actual_step
        expected_losses, expected_grads, expected_updates = expected_step
        torch.testing.assert_close(actual_losses, expected_losses, rtol=1e-3, atol=1e-5)
        torch.testing.assert_close(actual_grads, expected_grads, rtol=2e-2, atol=2e-4)
        torch.testing.assert_close(
            actual_updates, expected_updates, rtol=2e-2, atol=2e-5
        )
