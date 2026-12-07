"""NCCL regressions for CUDA CE with native FSDP2 and interleaved GFSDP2."""

import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard import _fsdp_param_group as native_param_group
from torch.distributed.pipelining import schedules as pp_schedules
from torch.distributed.tensor import DTensor, Shard

from tests.utils import make_loss_metadata
from torchtitan.components.batch import shift_mtp_labels
from torchtitan.components import loss as loss_module
from torchtitan.components.loss import ChunkedCELoss, IGNORE_INDEX, MTPLoss
from torchtitan.config import ParallelismConfig
from torchtitan.distributed.fsdp import (
    disable_fsdp_gradient_division,
    get_fsdp_param_groups,
)
from torchtitan.distributed.gfsdp import _param_group as gfsdp_param_group
from torchtitan.distributed.gfsdp._api import MixedPrecisionPolicy as GFSDPPrecision
from torchtitan.distributed.gfsdp._direct_head_dw_writer import HeadDwWriter
from torchtitan.distributed.gfsdp._param import GFSDPParam
from torchtitan.distributed.gfsdp._tensor import RaggedShardDTensor
from torchtitan.distributed.gfsdp.fully_shard import fully_shard as g_fully_shard
from torchtitan.distributed.pipeline_parallel import (
    MetadataSilentStage,
    _build_pipeline_schedule,
    _get_pp_rank_to_stage_indices_mapping,
)
from torchtitan.models.common.embeddings.token_debeddings import Unembedding
from torchtitan.models.common.regularization import apply_softcap
from torchtitan.protocols.batch import BatchMetadata


_WIDTH = 64
_VOCAB = 64
_NUM_CHUNKS = 2
_LR = 0.1
_MTP_WEIGHTS = (0.25, 0.125, 0.0, 0.5, 0.25, 0.125, 0.125, 0.375, 0.25, 0.5)
_MTP_SEQ_LEN = 24


def _loss(
    loss_weights: tuple[float, ...],
    *,
    use_cuda_ce: bool,
    cuda_ce_direct_dw: bool = True,
) -> ChunkedCELoss:
    if loss_weights:
        return MTPLoss.Config(
            num_chunks=_NUM_CHUNKS,
            use_cuda_ce=use_cuda_ce,
            cuda_ce_direct_dw=cuda_ce_direct_dw,
            loss_weights=list(loss_weights),
        ).build()
    return ChunkedCELoss.Config(
        num_chunks=_NUM_CHUNKS,
        use_cuda_ce=use_cuda_ce,
        cuda_ce_direct_dw=cuda_ce_direct_dw,
    ).build()


def _batch_metadata(
    labels: torch.Tensor, depth: int, *, document_aware: bool = False
) -> BatchMetadata:
    positions = None
    if document_aware:
        positions = torch.arange(labels.shape[1], device=labels.device)
        positions = positions.remainder(labels.shape[1] - 7).expand_as(labels)
    return make_loss_metadata(
        labels,
        counts=labels.ne(IGNORE_INDEX).sum(-1) + 1,
        mtp_targets=tuple(
            shift_mtp_labels(labels, h, positions) for h in range(1, depth + 1)
        ),
    )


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
    ("tied", "cap", "vocab", "loss_weights"),
    [
        pytest.param(False, 0.0, _VOCAB, (), id="separate-mtp0"),
        pytest.param(False, 0.0, _VOCAB, _MTP_WEIGHTS, id="separate-mtp10"),
        pytest.param(True, 30.0, _VOCAB, _MTP_WEIGHTS, id="tied-softcap-mtp10"),
        pytest.param(False, 30.0, _VOCAB + 1, _MTP_WEIGHTS, id="padded-shard-mtp10"),
    ],
)
def test_native_fsdp2_cuda_ce_and_reduce_scatter_input(
    nccl_cuda: tuple[torch.device, int],
    monkeypatch: pytest.MonkeyPatch,
    tied: bool,
    cap: float,
    vocab: int,
    loss_weights: tuple[float, ...],
) -> None:
    device, world_size = nccl_cuda
    mesh = init_device_mesh("cuda", (world_size // 2, 2), mesh_dim_names=("pair", "dp"))
    dp_mesh = mesh["dp"]
    dp_rank = dp_mesh.get_local_rank()
    generator = torch.Generator().manual_seed(751 + dp_rank)
    seq_len = _MTP_SEQ_LEN if loss_weights else 8
    num_heads = 1 + len(loss_weights)
    inputs = torch.randn(2, num_heads, 2, seq_len, _WIDTH, generator=generator).to(
        device, torch.bfloat16
    )
    if not loss_weights:
        inputs = inputs.squeeze(1)
    tokens = torch.randint(vocab, (2, 2, seq_len), generator=generator).to(device)
    labels = torch.randint(vocab, (2, 2, seq_len), generator=generator).to(device)
    labels[..., -2:] = IGNORE_INDEX
    labels[1, 0, ::2] = IGNORE_INDEX
    metadata = [_batch_metadata(y, len(loss_weights)) for y in labels]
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
        loss_fn = _loss(loss_weights, use_cuda_ce=use_cuda_ce, cuda_ce_direct_dw=False)
        loss_fn.execution_scale = 1 / (len(inputs) * dp_mesh.size())
        loss_fn.set_lm_head(model.head)
        losses = []
        hidden_grads = []
        for mb_inputs, mb_tokens, mb_labels, mb_metadata in zip(
            inputs, tokens, labels, metadata, strict=True
        ):
            hidden = model(mb_inputs.clone().requires_grad_(), mb_tokens)
            hidden.retain_grad()
            with _record_native_head_reduce(monkeypatch) as (packs, reused):
                value = loss_fn(hidden, mb_labels, batch_metadata=mb_metadata)
            value.backward()
            losses.append(value.detach())
            assert hidden.grad is not None
            if loss_weights:
                assert not hidden.grad[1 + loss_weights.index(0.0)].count_nonzero()
                assert hidden.grad[-1].count_nonzero()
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
        weights = torch.tensor([1.0, *loss_weights], device=device)
        for mb_inputs, mb_tokens, mb_labels, mb_metadata in zip(
            inputs, tokens, labels, metadata, strict=True
        ):
            assert mb_metadata is not None
            hidden = mb_inputs + F.embedding(mb_tokens, lookup.to(torch.bfloat16))
            targets = torch.stack(
                [mb_labels]
                + [
                    F.pad(mb_labels[:, depth:], (0, depth), value=IGNORE_INDEX)
                    for depth in range(1, num_heads)
                ]
            )
            counts = targets.ne(IGNORE_INDEX).sum(-1).clamp_min(1)
            counts[0] = mb_labels.ne(IGNORE_INDEX).sum(-1) + 1
            mb_losses = hidden.new_zeros((num_heads,), dtype=torch.float32)
            for h, y in zip(
                hidden.chunk(_NUM_CHUNKS, dim=2),
                targets.chunk(_NUM_CHUNKS, dim=2),
                strict=True,
            ):
                logits = apply_softcap(
                    F.linear(h.flatten(0, 1).contiguous(), project.to(torch.bfloat16)),
                    cap,
                )
                terms = F.cross_entropy(
                    logits.float().flatten(0, 1),
                    y.flatten(),
                    reduction="none",
                    ignore_index=IGNORE_INDEX,
                ).view_as(y)
                mb_losses = mb_losses + (terms.sum(-1) / counts).sum(-1)
            weighted_losses = (
                mb_losses * weights * (loss_fn.execution_scale / len(mb_labels))
            )
            (last_head_dw,) = torch.autograd.grad(
                weighted_losses[-1], project, retain_graph=True
            )
            assert last_head_dw.count_nonzero()
            weighted_losses.sum().backward()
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

    def forward(
        self, inputs: torch.Tensor, batch_metadata: BatchMetadata | None = None
    ) -> torch.Tensor:
        hidden = inputs + self.block(inputs).tanh()
        if self.head is not None and hidden.ndim == 4:
            return hidden.movedim(2, 0).contiguous()
        return hidden


class _ObservedStage(MetadataSilentStage):
    reducing_gradients = False
    hidden_grads: dict[int, torch.Tensor]

    def forward_one_chunk(
        self, fwd_chunk_id, args, kwargs=None, save_forward_output=True
    ):
        hidden = super().forward_one_chunk(
            fwd_chunk_id, args, kwargs, save_forward_output=save_forward_output
        )
        if self.is_last:

            def record_hidden_grad(grad: torch.Tensor) -> None:
                self.hidden_grads[fwd_chunk_id] = grad.detach()

            hidden.register_hook(record_hidden_grad)
        return hidden

    def perform_reduce_grad(self, grad_scale_factor: int) -> None:
        self.reducing_gradients = True
        try:
            super().perform_reduce_grad(grad_scale_factor)
        finally:
            self.reducing_gradients = False


@dataclass
class _PipelineStepResult:
    losses: list[torch.Tensor]
    hidden_grads: list[torch.Tensor]
    grads: list[torch.Tensor]
    updates: list[torch.Tensor]
    communication: list[tuple]


def _run_gfsdp_pipeline(
    mesh: DeviceMesh,
    device: torch.device,
    *,
    use_cuda_ce: bool,
    loss_weights: tuple[float, ...],
    monkeypatch: pytest.MonkeyPatch,
    cuda_ce_direct_dw: bool = True,
    fallback_weights: list[torch.Tensor] | None = None,
) -> tuple[list[_PipelineStepResult], list[torch.Tensor]]:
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
    param_owners = {}
    for index in indices:
        part = parts[index].to(device)
        g_fully_shard(part.block, **shard_options)
        if part.head is not None:
            g_fully_shard(part.head, **shard_options)
        root = g_fully_shard(part, **shard_options)
        root.set_allow_no_grad_reduce(True)
        disable_fsdp_gradient_division(root)
        stage = _ObservedStage(part, index, 4, device, group=mesh["pp"].get_group())
        stages.append(stage)
        for name, module in part.named_children():
            (group,) = get_fsdp_param_groups(module, initialize=False)
            (param,) = group.fsdp_params
            param_owners[param] = stage, name
    parameters = [p for index in indices for p in parts[index].parameters()]
    optimizer = torch.optim.SGD(parameters, lr=_LR)
    loss_fn = _loss(
        loss_weights, use_cuda_ce=use_cuda_ce, cuda_ce_direct_dw=cuda_ce_direct_dw
    )
    loss_fn.execution_scale = 1 / (num_microbatches * mesh["dp"].size())
    loss_stage = next((stage for stage in stages if stage.is_last), None)
    if loss_stage is not None:
        loss_stage.hidden_grads = {}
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
    get_unsharded_grad_data = GFSDPParam.unsharded_grad_data.fget
    assert get_unsharded_grad_data is not None
    all_gather = gfsdp_param_group.all_gather
    reduce_scatter = gfsdp_param_group.reduce_scatter
    batch_p2p = pp_schedules._batch_p2p
    compute_loss = schedule._maybe_compute_loss
    cuda_ce = loss_module.cuda_ce
    writes: list[tuple[bool, int]] = []
    native_grad_dtypes: list[torch.dtype] = []
    reductions: list[tuple[int, int]] = []
    ce_caps: list[float] = []
    communication: list[tuple] = []
    loss_microbatch: int | None = None

    def record_loss(stage, output, target_mbs, mb_index, loss_kwargs=None):
        nonlocal loss_microbatch
        loss_microbatch = mb_index if stage.is_last else None
        try:
            return compute_loss(stage, output, target_mbs, mb_index, loss_kwargs)
        finally:
            loss_microbatch = None

    def record_write(self, grad, hidden, slot, add, plan):
        writes.append((add, slot.data_ptr()))
        return write(self, grad, hidden, slot, add, plan)

    def record_native_grad(param):
        grad = get_unsharded_grad_data(param)
        if param is head_param:
            native_grad_dtypes.append(grad.dtype)
        return grad

    def record_collective(kind, params, group, input_tensor, output_tensor):
        stage, name = param_owners[params[0]]
        communication.append(
            (
                kind,
                stage.stage_index,
                name,
                stage.reducing_gradients,
                loss_microbatch,
                group.group_name,
                (input_tensor.shape, input_tensor.dtype),
                (output_tensor.shape, output_tensor.dtype),
            )
        )

    def record_gather(
        param_group, params, sharded, local, full, group, *args, **kwargs
    ):
        record_collective("all_gather", params, group, local, full)
        return all_gather(
            param_group, params, sharded, local, full, group, *args, **kwargs
        )

    def record_reduce(params, used, sharded, full, group, *args, **kwargs):
        record_collective("reduce_scatter", params, group, full, sharded)
        if params[0] is head_param:
            assert used == [head_param]
            reductions.append((len(writes), full.data_ptr()))
        return reduce_scatter(params, used, sharded, full, group, *args, **kwargs)

    def record_p2p(ops, desc=None):
        if ops:
            communication.append(
                (
                    "p2p",
                    tuple(
                        (
                            op.op.__name__,
                            op.group.group_name,
                            op.peer,
                            op.tag,
                            op.tensor.shape,
                            op.tensor.dtype,
                        )
                        for op in ops
                    ),
                )
            )
        return batch_p2p(ops, desc)

    def record_ce(logits, labels, scales, cap):
        ce_caps.append(cap)
        return cuda_ce(logits, labels, scales, cap)

    results = []
    generator = torch.Generator().manual_seed(1800 + mesh["dp"].get_local_rank())
    with monkeypatch.context() as observe:
        observe.setattr(HeadDwWriter, "write", record_write)
        observe.setattr(GFSDPParam, "unsharded_grad_data", property(record_native_grad))
        observe.setattr(gfsdp_param_group, "all_gather", record_gather)
        observe.setattr(gfsdp_param_group, "reduce_scatter", record_reduce)
        observe.setattr(pp_schedules, "_batch_p2p", record_p2p)
        observe.setattr(schedule, "_maybe_compute_loss", record_loss)
        observe.setattr(loss_module, "cuda_ce", record_ce)
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            if step == 2 and fallback_weights is not None:
                # The two optimized SGD steps can drift at BF16 rounding boundaries.
                # Match the fallback inputs while keeping the same gradient buffers.
                with torch.no_grad():
                    for param, weight in zip(parameters, fallback_weights, strict=True):
                        _local_shard(param).copy_(weight)
            weights_before = [_local_shard(p).clone() for p in parameters]
            seq_len = _MTP_SEQ_LEN if loss_weights else 16
            input_shape = (num_microbatches, seq_len)
            if loss_weights:
                input_shape += (1 + len(loss_weights),)
            inputs = torch.randn(*input_shape, _WIDTH, generator=generator).to(
                device, torch.bfloat16
            )
            labels = torch.randint(
                _VOCAB, (num_microbatches, seq_len), generator=generator
            ).to(device)
            labels[0, ::2] = IGNORE_INDEX
            labels[1, -3:] = IGNORE_INDEX
            losses: list[torch.Tensor] = []
            writes.clear()
            native_grad_dtypes.clear()
            reductions.clear()
            ce_caps.clear()
            communication.clear()
            # A pre-hook exercises the ordinary head path on a warmed schedule.
            fallback = step == 2 and head is not None
            with (
                head.register_forward_pre_hook(lambda module, args: None)
                if fallback
                else nullcontext()
            ):
                targets = list(labels.split(1))
                schedule.step(
                    arg_mbs=[(x,) if 0 in indices else () for x in inputs.split(1)],
                    kwarg_mbs=[
                        {
                            "batch_metadata": _batch_metadata(
                                y, len(loss_weights), document_aware=True
                            )
                        }
                        for y in targets
                    ],
                    target_mbs=targets if loss_stage is not None else None,
                    losses=losses,
                    return_outputs=False,
                )
            hidden_grads = []
            if loss_stage is not None:
                hidden_grads = [
                    loss_stage.hidden_grads.pop(mb) for mb in range(num_microbatches)
                ]
                if loss_weights:
                    for grad in hidden_grads:
                        assert not grad[1 + loss_weights.index(0.0)].count_nonzero()
                        assert grad[-1].count_nonzero()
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
            results.append(
                _PipelineStepResult(
                    [loss.detach() for loss in losses],
                    hidden_grads,
                    grads,
                    updates,
                    communication.copy(),
                )
            )
            assert any(call[0] == "all_gather" for call in communication)
            assert any(call[0] == "p2p" for call in communication)
            if head is not None:
                assert len(losses) == num_microbatches
                assert reductions
                num_chunks = num_microbatches * _NUM_CHUNKS
                consumed_ce = use_cuda_ce and not fallback
                assert ce_caps == ([30.0] * num_chunks if consumed_ce else [])
                if consumed_ce and cuda_ce_direct_dw:
                    assert not native_grad_dtypes
                    # Each reduce-scatter consumes the current accumulation segment.
                    start = 0
                    for end, slot in reductions:
                        assert writes[start:end] == [(False, slot)] + [(True, slot)] * (
                            end - start - 1
                        )
                        start = end
                    assert start == len(writes) == num_chunks
                else:
                    assert not writes
                    assert native_grad_dtypes == [torch.bfloat16] * num_chunks
    return results, weights_before


@pytest.mark.parametrize(
    "loss_weights",
    [pytest.param((), id="mtp0"), pytest.param(_MTP_WEIGHTS, id="mtp10")],
)
def test_gfsdp2_interleaved_head_accumulates_until_reduce_grad(
    nccl_cuda: tuple[torch.device, int],
    monkeypatch: pytest.MonkeyPatch,
    loss_weights: tuple[float, ...],
) -> None:
    device, world_size = nccl_cuda
    if world_size != 4:
        pytest.skip("PP2/DP2 requires four CUDA ranks")
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("pp", "dp"))
    reference, reference_fallback_weights = _run_gfsdp_pipeline(
        mesh,
        device,
        use_cuda_ce=False,
        loss_weights=loss_weights,
        monkeypatch=monkeypatch,
    )
    # Native GEMMs round each chunk dW to BF16 before FP32 accumulation.
    # Allow absolute rounding error when chunks cancel and relative error
    # when their contributions add. The SGD delta scales that error by the LR.
    for cuda_ce_direct_dw in (True, False):
        candidate, _ = _run_gfsdp_pipeline(
            mesh,
            device,
            use_cuda_ce=True,
            cuda_ce_direct_dw=cuda_ce_direct_dw,
            loss_weights=loss_weights,
            monkeypatch=monkeypatch,
            fallback_weights=reference_fallback_weights if loss_weights else None,
        )
        for step, (actual, expected) in enumerate(
            zip(candidate, reference, strict=True)
        ):
            assert actual.communication == expected.communication, (
                f"GFSDP2 communication with {cuda_ce_direct_dw=} "
                f"on rank {dist.get_rank()}, step {step + 1}"
            )
            torch.testing.assert_close(
                actual.losses, expected.losses, rtol=1e-3, atol=1e-5
            )
            torch.testing.assert_close(
                actual.hidden_grads, expected.hidden_grads, rtol=2e-2, atol=2e-5
            )
            torch.testing.assert_close(
                actual.grads, expected.grads, rtol=2e-2, atol=2e-4
            )
            torch.testing.assert_close(
                actual.updates, expected.updates, rtol=2e-2, atol=2e-5
            )


def test_packed_cp_mtp_weights_across_row_and_rank_boundaries(nccl_cuda):
    from types import SimpleNamespace

    from torchtitan.components.batch import prepare_decoder_batch
    from torchtitan.config import CPConfig
    from torchtitan.models.common.attention import AttentionMaskKind, MaskType

    device, world = nccl_cuda
    cp = init_device_mesh("cuda", (world // 2, 2), mesh_dim_names=("pair", "cp"))["cp"]
    rows, seq, heads, vocab = 3, 11, 3, 67
    generator = torch.Generator().manual_seed(151)
    activations = torch.randn(heads, rows, seq, _WIDTH, generator=generator).to(
        device, torch.bfloat16
    )
    labels = torch.randint(vocab, (rows, seq), generator=generator).to(device)
    valid = torch.arange(seq)[None, :] < torch.tensor([11, 9, 7])[:, None]
    labels.masked_fill_(~valid.to(device), IGNORE_INDEX)
    labels[:, 1:3] = IGNORE_INDEX
    positions = torch.arange(seq).remainder(6).repeat(rows, 1)
    inputs = {
        "input": torch.ones_like(labels),
        "positions": positions,
        "token_mask": valid,
        "token_labels_mask": labels.ne(IGNORE_INDEX),
        "pre_shift_target_counts": labels.ne(IGNORE_INDEX).sum(-1) + 1,
    }
    model = SimpleNamespace(
        training=True,
        _num_mtp_heads=2,
        _needs_token_labels_mask=True,
        _needs_mtp_horizons=True,
        _requires_embedding_token_mask=False,
        attention_config=SimpleNamespace(
            mask_type=MaskType.BLOCK_CAUSAL,
            attention_mask_kind=AttentionMaskKind.VARLEN,
        ),
    )
    weight = (
        torch.randn(vocab, _WIDTH, generator=generator).to(device, torch.bfloat16)
        * 0.125
    )

    def run(sharded, optimized):
        setting = CPConfig(
            degree=2 if sharded else 1, attention_mode="a2a", load_balancer=None
        )
        dims = SimpleNamespace(
            cp_enabled=sharded, cp=setting.degree, get_mesh=lambda _: cp
        )
        _, targets, _, kwargs = prepare_decoder_batch(
            inputs,
            labels,
            [model],
            parallel_dims=dims,
            parallelism=ParallelismConfig(context_parallel=setting),
            needs_hidden_z_weights=False,
            needs_final_hidden_z_weights=False,
            sft_mode=True,
            pad_token_id=0,
        )
        metadata = kwargs["batch_metadata"]
        hidden = activations
        if sharded:
            shard = metadata.sequence_shard
            flat = F.pad(activations.flatten(1, 2), (0, 0, 0, 1))
            hidden = flat[:, shard.offset : shard.offset + shard.length].unsqueeze(1)
        hidden = hidden.detach().requires_grad_()
        head = _head(vocab, 30.0).to(device, torch.bfloat16)
        with torch.no_grad():
            head.weight.copy_(weight)
        criterion = MTPLoss.Config(
            use_cuda_ce=optimized, num_chunks=3, loss_weights=[0.35, 0.12]
        ).build()
        criterion.set_lm_head(head)
        loss = criterion(hidden, targets, batch_metadata=metadata)
        loss.backward()
        assert criterion._cuda_ce_logged is optimized
        return loss.detach(), hidden.grad, head.weight.grad.float()

    full_loss, full_hidden, full_weight = run(False, False)
    native = run(True, False)
    optimized = run(True, True)
    for actual, expected in zip(optimized, native, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-4)
    loss, hidden, grad_weight = optimized
    dist.all_reduce(loss, group=cp.get_group())
    dist.all_reduce(grad_weight, group=cp.get_group())
    wanted = F.pad(full_hidden.flatten(1, 2), (0, 0, 0, 1)).chunk(2, dim=1)[
        cp.get_local_rank()
    ]
    torch.testing.assert_close(hidden.squeeze(1), wanted, rtol=2e-2, atol=2e-4)
    torch.testing.assert_close(loss, full_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(grad_weight, full_weight, rtol=2e-2, atol=2e-3)
