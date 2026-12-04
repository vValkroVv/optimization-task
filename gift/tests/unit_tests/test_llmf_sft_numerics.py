import torch

from torchtitan.models.common.embeddings.token_embeddings import (
    Embedding,
    bind_embedding_eos_id,
)
from torchtitan.config.schema.protocols.module import Normal


def test_embedding_padding_row_stays_zero_after_optimizer_step():
    config = Embedding.Config(
        num_embeddings=16,
        embedding_dim=8,
        padding_idx=2,
        param_init={"weight": Normal(std=0.006)},
    )
    bind_embedding_eos_id(config, eos_id=1)
    embedding = config.build()
    embedding.init_states()
    assert torch.count_nonzero(embedding.weight[2]) == 0
    optimizer = torch.optim.AdamW(embedding.parameters(), lr=0.01)
    embedding(torch.tensor([1, 2, 2, 3])).square().sum().backward()
    assert torch.count_nonzero(embedding.weight.grad[2]) == 0
    assert torch.count_nonzero(embedding.weight.grad[1]) > 0
    optimizer.step()
    assert torch.count_nonzero(embedding.weight[2]) == 0


def _padding_ragged_rank(rank, store_path):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torchtitan.config.schema.protocols.module import Ones
    from tests.unit_tests.test_renorm_router_weights import _ragged_param

    dist.init_process_group(
        "gloo", init_method=f"file://{store_path}", rank=rank, world_size=4
    )
    try:
        mesh = init_device_mesh("cpu", (4,))
        config = Embedding.Config(
            num_embeddings=5,
            embedding_dim=12,
            padding_idx=2,
            param_init={"weight": Ones()},
        )
        bind_embedding_eos_id(config, eos_id=1)
        embedding = config.build()
        # Row 2 crosses the boundary between two flattened GFSDP shards.
        embedding.weight = torch.nn.Parameter(
            _ragged_param(torch.empty(5, 12), mesh, 0)
        )
        with torch.no_grad():
            embedding.init_states()
            actual = embedding.weight.full_tensor()
        expected = torch.ones(5, 12)
        expected[2].zero_()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_padding_init_across_ragged_shard_boundary(tmp_path):
    torch.multiprocessing.spawn(
        _padding_ragged_rank,
        args=(str(tmp_path / "store"),),
        nprocs=4,
        join=True,
    )
