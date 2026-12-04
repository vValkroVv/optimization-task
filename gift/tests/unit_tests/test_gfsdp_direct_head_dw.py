"""Exercise the direct dW handoff through GFSDP's normal post-backward hook."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn.modules import module as module_hooks

from torchtitan.distributed._lm_head_hooks import (
    head_exposes_logits,
    head_has_non_native_forward_pre_hooks,
)
from torchtitan.distributed.gfsdp import _param_group
from torchtitan.distributed.gfsdp.fully_shard import GFSDPModule
from torchtitan.distributed.gfsdp._common import TrainingState
from torchtitan.distributed.gfsdp._direct_head_dw import (
    DirectHeadDw,
    has_native_head_forward,
    select_direct_head_dw,
)
from torchtitan.distributed.gfsdp._direct_head_dw_writer import HeadDwWriter
from torchtitan.distributed.gfsdp._state import GFSDPState
from torchtitan.models.common.embeddings.token_debeddings import Unembedding
from torchtitan.models.common.regularization import apply_softcap
from torchtitan.protocols.sharding import ShardingConfig


class _Stream:
    def __init__(self):
        self.waited = []
        self.events = []

    def wait_event(self, event):
        self.waited.append(event)

    def wait_stream(self, stream):
        self.waited.append(stream)

    def record_event(self):
        event = object()
        self.events.append(event)
        return event


class _Writer:
    def __init__(self, stream):
        self.stream = stream
        self.writes = []

    def write(self, grad, hidden, slot, add, plan):
        self.writes.append((grad.shape[0], add))
        value = grad.float().T @ hidden.float()
        if add:
            slot.add_(value)
        else:
            slot.copy_(value)


def _lease_fixture():
    stream = _Stream()
    writer = _Writer(stream)
    reduction_input = torch.full((8,), torch.nan)
    slot = reduction_input[:6].view(3, 2)
    persistent_grad = torch.full_like(slot, 3.0)
    param = SimpleNamespace(
        unsharded_param=SimpleNamespace(grad=None),
        unsharded_accumulated_grad=None,
        sharded_param=SimpleNamespace(grad=persistent_grad),
        sharded_param_grad=persistent_grad,
        _unsharded_accumulated_grad=slot,
    )
    context = SimpleNamespace(owner=None, release_event=object(), yccl_handles={})
    resharded = []
    group = SimpleNamespace(
        _direct_head_dw=None,
        _post_reduce_event=None,
        _training_state=TrainingState.IDLE,
        device_handle=SimpleNamespace(current_stream=lambda: stream),
        grad_buffer_ctx=context,
        fsdp_params=[param],
        _all_gather_dtype_to_fsdp_params={None: [param]},
        _reduce_scatter_input={None: reduction_input},
        _padded_sharded_param_grad={None: persistent_grad},
        _reduce_scatter_process_group=object(),
        _all_reduce_process_group=None,
        comm_ctx=SimpleNamespace(reduce_scatter_stream=_Stream()),
        orig_dtype=torch.float32,
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        device=torch.device("cpu"),
        gradient_divide_factor=1.0,
        force_sum_reduction_for_comms=False,
        mp_policy=SimpleNamespace(bit32_acc_for_bit16_reduce_scatter=False),
        _with_fqn=lambda name: name,
        reshard=lambda: resharded.append(True),
    )
    return group, param, context, slot, reduction_input, writer, resharded


def test_direct_writes_handoff_and_reuse_the_native_slot(monkeypatch):
    group, param, context, slot, reduction_input, writer, resharded = _lease_fixture()
    initial_release = context.release_event
    reduced = []

    def reduce_scatter(params, used, sharded, full, *args):
        assert params == used == [param]
        assert full is reduction_input
        assert torch.equal(full[6:], torch.zeros(2))
        reduced.append(slot.clone())
        sharded.add_(slot)
        return object()

    monkeypatch.setattr(_param_group, "reduce_scatter", reduce_scatter)
    expected = torch.full_like(slot, 3.0)
    for scale in (1, 5):
        chunks = [
            torch.full((1, rows, 2), scale, dtype=torch.bfloat16) for rows in (3, 1)
        ]
        grads = [
            torch.full((3, 3), 2, dtype=torch.bfloat16),
            torch.ones(1, 3, dtype=torch.bfloat16),
        ]
        lease = DirectHeadDw(
            group, param, context, slot, reduction_input, writer, [None, None], chunks
        )
        with lease:
            for i, (hidden, grad) in enumerate(zip(chunks, grads, strict=True)):
                group._training_state = TrainingState.PRE_BACKWARD
                group.reduce_grads = group.reshard_after_backward = i == 1
                lease.write(grad, hidden.flatten(0, 1))
                _param_group.GFSDPParamGroup.post_backward(group)
                if i == 0:
                    assert context.owner is group
                    assert param.unsharded_accumulated_grad is None
                    assert len(reduced) == (0 if scale == 1 else 1)
        expected.add_(7 * scale)
        torch.testing.assert_close(param.sharded_param.grad, expected)
        assert context.owner is None
        assert context.release_event is group._post_reduce_event
        assert group._direct_head_dw is None
    assert writer.writes == [(3, False), (1, True)] * 2
    assert writer.stream.waited[0] is initial_release
    assert len(writer.stream.waited) == 2
    assert len(resharded) == 2


def test_direct_lease_fences_a_failed_native_reduction(monkeypatch):
    group, param, context, slot, reduction_input, writer, _ = _lease_fixture()
    chunk = torch.ones((1, 1, 2), dtype=torch.bfloat16)
    grad = torch.ones((1, 3), dtype=torch.bfloat16)
    lease = DirectHeadDw(
        group, param, context, slot, reduction_input, writer, [None], [chunk]
    )

    def fail(*args):
        raise RuntimeError("reduction failed")

    monkeypatch.setattr(_param_group, "reduce_scatter", fail)
    with pytest.raises(RuntimeError, match="reduction failed"), lease:
        group._training_state = TrainingState.PRE_BACKWARD
        group.reduce_grads = group.reshard_after_backward = True
        lease.write(grad, chunk.flatten(0, 1))
        _param_group.GFSDPParamGroup.post_backward(group)
    reduction_stream = group.comm_ctx.reduce_scatter_stream
    assert reduction_stream.waited == [writer.stream]
    assert context.release_event is reduction_stream.events[-1]
    assert context.owner is None
    assert group._direct_head_dw is None
    assert param.unsharded_accumulated_grad is None


def test_plain_unembedding_projects_raw_logits_through_module_call():
    head = Unembedding(
        Unembedding.Config(in_features=2, out_features=3, bias=False, logit_softcap=1.0)
    )
    with torch.no_grad():
        head.weight.fill_(2.0)
    inputs_seen = []
    head.register_forward_pre_hook(lambda module, args: inputs_seen.append(args[0]))
    inputs = torch.ones((1, 1, 2), requires_grad=True)
    raw = head(inputs, raw_logits=True)
    torch.testing.assert_close(raw, torch.full((1, 1, 3), 4.0))
    torch.testing.assert_close(head(inputs), apply_softcap(raw, 1.0))
    assert inputs_seen == [inputs, inputs]
    assert select_direct_head_dw(head, [inputs]) is None


def test_direct_projection_rejects_replacing_pre_hooks():
    head = Unembedding(Unembedding.Config(in_features=2, out_features=3))
    state = GFSDPState()

    class ShardedHead(GFSDPModule, Unembedding):
        def _get_fsdp_state(self):
            return state

    head.__class__ = ShardedHead
    head.register_forward_pre_hook(state._pre_forward, with_kwargs=True)
    head.register_forward_hook(state._post_forward)
    assert not head_exposes_logits(head, allow_output_cast=True)
    assert not head_has_non_native_forward_pre_hooks(head)

    def replace_input(module, args):
        return (args[0].clone(),)

    with head.register_forward_pre_hook(replace_input):
        assert head_has_non_native_forward_pre_hooks(head)
    with module_hooks.register_module_forward_pre_hook(replace_input):
        assert head_has_non_native_forward_pre_hooks(head)
    assert not head_has_non_native_forward_pre_hooks(head)


def test_direct_projection_accepts_only_the_native_local_forward_wrapper():
    head = Unembedding(Unembedding.Config(in_features=2, out_features=3, bias=False))
    assert has_native_head_forward(head, Unembedding)
    head._sharding_config = ShardingConfig(state_shardings={"weight": {}})
    dims = SimpleNamespace(
        full_dtensor=False,
        tp_enabled=False,
        cp_enabled=False,
        pp_enabled=False,
        resolve_mesh=lambda axes: None,
    )
    head.parallelize(dims)
    assert has_native_head_forward(head, Unembedding)
    dims.tp_enabled = True
    assert not has_native_head_forward(head, Unembedding)
    dims.tp_enabled = False
    wrapped = head.forward
    head.forward = lambda *args, **kwargs: wrapped(*args, **kwargs)
    assert not has_native_head_forward(head, Unembedding)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="requires CUDA BF16 cuBLASLt",
)
def test_cublas_lt_writes_fp32_with_distinct_beta_and_tail_plans():
    stream = torch.cuda.current_stream()
    device = stream.device
    generator = torch.Generator(device=device).manual_seed(401)
    vocab, width = 96, 64
    chunks = [
        torch.randn(
            (1, rows, width), device=device, dtype=torch.bfloat16, generator=generator
        )
        for rows in (256, 256, 128)
    ]
    slot = torch.full((vocab, width), torch.nan, device=device, dtype=torch.float32)
    writer = HeadDwWriter(stream)
    plans = writer.prepare(chunks, slot)
    assert plans is not None and all(plan is not None for plan in plans)
    assert len({id(plan) for plan in plans}) == 3
    assert all(
        cached is original
        for cached, original in zip(writer.prepare(chunks, slot), plans, strict=True)
    )

    expected = torch.zeros_like(slot, dtype=torch.float64)
    for i, (chunk, plan) in enumerate(zip(chunks, plans, strict=True)):
        hidden = chunk.flatten(0, 1)
        grad = torch.randn(
            (hidden.size(0), vocab),
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        writer.write(grad, hidden, slot, i > 0, plan)
        expected.add_(grad.double().T @ hidden.double())
        torch.testing.assert_close(slot, expected.float(), rtol=1e-4, atol=1e-5)
