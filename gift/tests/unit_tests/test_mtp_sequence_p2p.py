from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from torchtitan.distributed.mtp_sequence import prepare_sequence_lookahead
from torchtitan.distributed.mtp_sequence_p2p import (
    _P2PExchange,
    finish_sequence_p2p,
    start_sequence_p2p,
)
from torchtitan.protocols.mtp import MTPBatch, MTPP2PTransfer


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch_indices", [(0,), (0, 1)])
def test_p2p_disjoint_gradient_prefixes_skip_fp32(monkeypatch, dtype, batch_indices):
    grad_base = torch.full((2, 3, 1), 256, dtype=dtype)
    transfers = tuple(
        MTPP2PTransfer(peer=0, mtp_offset=0, batch_index=row, num_tokens=row + 1)
        for row in batch_indices
    )
    lookahead = MTPBatch(
        positions=torch.empty((2, 5), dtype=torch.int64),
        non_mtp_seq_length=3,
        p2p_sends=transfers,
        p2p_receives=(),
    )
    exchange = _P2PExchange(
        grad_base, SimpleNamespace(get_group=lambda: None), lookahead
    )
    expected = grad_base.clone()
    for transfer in transfers:
        exchange.backward_receives.append(
            grad_base.new_full((transfer.num_tokens, 1), 2)
        )
        expected[transfer.batch_index, : transfer.num_tokens] = 258

    def unexpected_promotion(_tensor):
        pytest.fail("Disjoint prefixes should accumulate in the original dtype")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "float", unexpected_promotion)
        result = exchange.wait_backward(grad_base, grad_base)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        grad_base, torch.full_like(grad_base, 256), rtol=0, atol=0
    )


def _check_multishard_lookahead(rank, rendezvous):
    from torchtitan.callbacks.metrics.reducers import ParallelReducer
    from torchtitan.callbacks.sources.modelling_source import mtp_embedding_input_grad

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=3,
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh("cpu", (3,), mesh_dim_names=("cp",))
        positions = torch.arange(3).unsqueeze(0)
        lookahead = prepare_sequence_lookahead(
            None,
            positions,
            cp_mesh=mesh,
            num_tokens=2,
            mode="p2p",
            document_offsets=(0, 3),
        )
        embeddings = torch.full(
            (1, 1, 1), rank + 1, dtype=torch.bfloat16, requires_grad=True
        )
        base, pending = start_sequence_p2p(embeddings, lookahead, cp_mesh=mesh)
        hidden, tail = finish_sequence_p2p(base, pending)
        torch.testing.assert_close(hidden, embeddings, rtol=0, atol=0)
        expected_tail = ((2, 3), (3, 0), (0, 0))[rank]
        torch.testing.assert_close(
            tail, embeddings.new_tensor(expected_tail).view(1, 2, 1), rtol=0, atol=0
        )

        # Rank 2 owns the token used by both earlier shards. Its local gradient
        # of 256 must pick up both contributions before it is rounded to BF16.
        local_grad = torch.full_like(hidden, 256)
        tail_grad = torch.ones_like(tail)
        torch.autograd.backward((hidden, tail), (local_grad, tail_grad))
        torch.testing.assert_close(
            embeddings.grad, torch.full_like(embeddings, 256 + rank), rtol=0, atol=0
        )
        reducer = ParallelReducer(SimpleNamespace(get_mesh=lambda _axis: mesh))
        captured_grad = mtp_embedding_input_grad(local_grad, tail_grad, reducer)
        torch.testing.assert_close(captured_grad, embeddings.grad, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_p2p_lookahead_across_two_shards_rounds_gradients_once(tmp_path):
    mp.spawn(
        _check_multishard_lookahead,
        args=(str(tmp_path / "rendezvous"),),
        nprocs=3,
        join=True,
    )
