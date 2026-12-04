"""Deferred COW must read restored state, including the last local GDN layer."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.managers.cache_controller import LayerDoneCounter
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode

pytestmark = pytest.mark.unit


def _case(device="cpu", counter=None):
    pool = MambaPool.__new__(MambaPool)
    pool.mamba_cache = SimpleNamespace(
        conv=[torch.zeros(2, 4, 8, dtype=torch.bfloat16, device=device)],
        temporal=torch.zeros(2, 4, 16, device=device),
    )
    backend = SimpleNamespace(
        is_draft_worker=False,
        req_to_token_pool=SimpleNamespace(
            mamba_pool=pool,
            layer_transfer_counter=counter,
            mamba_map={13: 1, 10: 0},
            start_layer=10,
        ),
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        mamba_clear_indices=None,
        mamba_cow_src_indices=torch.tensor([1], device=device),
        mamba_cow_dst_indices=torch.tensor([2], device=device),
    )
    return backend, batch, [*pool.mamba_cache.conv, pool.mamba_cache.temporal]


def _run(backend, batch):
    MambaAttnBackendBase._execute_deferred_mamba_cow_and_clear(backend, batch)


@pytest.mark.parametrize("checkpoint_pool", [False, True])
def test_restore_precedes_copy(checkpoint_pool):
    counter = SimpleNamespace(wait_until=Mock())
    backend, batch, buffers = _case(counter=counter)

    def restore(layer):
        assert layer == 3  # Global GDN layer 13 minus this PP stage's start 10.
        for buffer in buffers:
            buffer[:, 1].fill_(7)

    counter.wait_until.side_effect = restore
    if checkpoint_pool:
        backend.req_to_token_pool.mamba_ckpt_pool = SimpleNamespace(
            load_to_active=lambda pool, src, dst: pool.copy_from(src, dst)
        )
    _run(backend, batch)
    for buffer in buffers:
        assert torch.all(buffer[:, 2] == 7)
    counter.wait_until.assert_called_once_with(3)
    assert batch.mamba_cow_src_indices is None
    assert batch.mamba_cow_dst_indices is None


@pytest.mark.parametrize("hicache", [False, True])
def test_resident_copy_without_active_restore(hicache):
    counter = LayerDoneCounter.__new__(LayerDoneCounter) if hicache else None
    if counter is not None:
        counter.consumer_index = -1
        counter.events = []  # An inactive consumer must not access any event.
    backend, batch, buffers = _case(counter=counter)
    for buffer in buffers:
        buffer[:, 1].fill_(9)
    _run(backend, batch)
    assert all(torch.all(buffer[:, 2] == 9) for buffer in buffers)


@pytest.mark.parametrize("indices", [None, torch.empty(0, dtype=torch.int64)])
def test_clear_without_copy_does_not_wait(indices):
    counter = SimpleNamespace(wait_until=Mock())
    backend, batch, buffers = _case(counter=counter)
    for buffer in buffers:
        buffer[:, 2].fill_(9)
    batch.mamba_cow_src_indices = indices
    batch.mamba_clear_indices = torch.tensor([2])
    _run(backend, batch)
    counter.wait_until.assert_not_called()
    assert all(torch.count_nonzero(buffer[:, 2]) == 0 for buffer in buffers)


@pytest.mark.parametrize(
    "mode,draft",
    [
        (ForwardMode.DECODE, False),
        (ForwardMode.IDLE, False),
        (ForwardMode.TARGET_VERIFY, False),
        (ForwardMode.DRAFT_EXTEND_V2, False),
        (ForwardMode.EXTEND, True),
    ],
)
def test_non_prefill_paths_do_not_wait_or_copy(mode, draft):
    counter = SimpleNamespace(wait_until=Mock())
    backend, batch, buffers = _case(counter=counter)
    batch.forward_mode, backend.is_draft_worker = mode, draft
    _run(backend, batch)
    counter.wait_until.assert_not_called()
    assert batch.mamba_cow_src_indices is not None
    assert all(torch.count_nonzero(buffer) == 0 for buffer in buffers)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_delayed_host_restore_copies_both_gdn_layers():
    counter = LayerDoneCounter(6)  # GDN at local layers 0, 3; trailing MLA at 4, 5.
    consumer = counter.update_producer()
    counter.set_consumer(consumer)
    backend, batch, buffers = _case("cuda", counter)
    expected = [
        torch.full((2, buffer.shape[-1]), 7 + i, dtype=buffer.dtype, pin_memory=True)
        for i, buffer in enumerate(buffers)
    ]
    backend.req_to_token_pool.mamba_pool.copy_from(
        batch.mamba_cow_src_indices, batch.mamba_cow_dst_indices
    )  # Warm up the indexing kernels before opening the race window.
    torch.cuda.synchronize()
    load = torch.cuda.Stream()
    load.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(load):
        for local_layer in range(4):
            if local_layer == 3:
                torch.cuda._sleep(100_000_000)
            if local_layer in (0, 3):
                state_layer = 0 if local_layer == 0 else 1
                for buffer, value in zip(buffers, expected):
                    buffer[state_layer, 1].copy_(value[state_layer], non_blocking=True)
            counter.events[consumer].complete(local_layer)
    _run(backend, batch)
    torch.cuda.synchronize()
    for buffer, value in zip(buffers, expected):
        assert torch.equal(buffer[:, 2].cpu(), value)
