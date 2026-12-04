"""Exercise the native FSDP2 pack operation on CPU with a recorded transport."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from torch.distributed.fsdp._fully_shard._fsdp_collectives import (  # noqa: E402
    DefaultReduceScatter,
    foreach_reduce_scatter_copy_in,
)

from torchtitan.distributed import _fsdp2_head_reduce as head_reduce  # noqa: E402


def test_native_pack_reuses_the_fp32_input_during_backward(monkeypatch):
    gradient = torch.arange(24, dtype=torch.float32).view(6, 4)
    shard_numel = gradient.numel() // 2
    native = DefaultReduceScatter()
    allocate = native.allocate
    allocations = []
    transports = []

    def record_allocate(size, *, dtype, device):
        allocations.append(tuple(size))
        return allocate(size, dtype=dtype, device=device)

    def record_transport(self, *, output_tensor, input_tensor, group, op, async_op):
        transports.append(input_tensor)

    def unexpected_pack(*args, **kwargs):
        pytest.fail("The native pack kernel ran despite borrowing its input")

    monkeypatch.setattr(native, "allocate", record_allocate)
    monkeypatch.setattr(DefaultReduceScatter, "__call__", record_transport)
    monkeypatch.setattr(torch, "_chunk_cat", unexpected_pack)
    reuse = head_reduce._ReuseHeadReduceScatter(native, gradient, 2)

    def reduce_head(_):
        input_tensor = reuse.allocate(
            (gradient.numel(),), dtype=gradient.dtype, device=gradient.device
        )
        foreach_reduce_scatter_copy_in([gradient], input_tensor, 2)
        output_tensor = reuse.allocate(
            (shard_numel,), dtype=gradient.dtype, device=gradient.device
        )
        reuse(output_tensor, input_tensor, None, torch.distributed.ReduceOp.SUM)

    leaf = torch.ones(2, requires_grad=True)
    leaf.register_post_accumulate_grad_hook(reduce_head)
    with reuse:
        leaf.sum().backward()

    assert allocations == [(shard_numel,)]
    assert len(transports) == 1
    assert transports[0].data_ptr() == gradient.data_ptr()
    torch.testing.assert_close(transports[0], gradient.view(-1))


def test_uneven_layout_uses_the_native_allocator_and_pack():
    gradient = torch.arange(20, dtype=torch.float32).view(5, 4)
    reuse = head_reduce._ReuseHeadReduceScatter(DefaultReduceScatter(), gradient, 2)
    with reuse:
        input_tensor = reuse.allocate(
            (24,), dtype=gradient.dtype, device=gradient.device
        )
        foreach_reduce_scatter_copy_in([gradient], input_tensor, 2)

    assert input_tensor.data_ptr() != gradient.data_ptr()
    expected = torch.cat((gradient.view(-1), torch.zeros(4)))
    torch.testing.assert_close(input_tensor, expected, rtol=0, atol=0)


def test_pack_mismatch_restores_the_original_communicator(monkeypatch):
    gradient = torch.arange(24, dtype=torch.float32).view(6, 4)
    native = DefaultReduceScatter()
    reuse = head_reduce._ReuseHeadReduceScatter(native, gradient, 2)
    head = SimpleNamespace(comm=native)
    head.set_custom_reduce_scatter = lambda comm: setattr(head, "comm", comm)
    monkeypatch.setattr(head_reduce, "_select_head_input", lambda *_: reuse)

    with pytest.raises(RuntimeError, match="Unexpected FSDP2 pack"):
        with head_reduce.reuse_head_reduce_scatter_input(head, ()):
            assert head.comm is reuse
            input_tensor = head.comm.allocate(
                (gradient.numel(),), dtype=gradient.dtype, device=gradient.device
            )
            foreach_reduce_scatter_copy_in([gradient + 1], input_tensor, 2)

    assert head.comm is native
    torch.testing.assert_close(
        gradient, torch.arange(24, dtype=torch.float32).view(6, 4)
    )
