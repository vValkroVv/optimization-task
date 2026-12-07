"""BatchMetadata and optional kwargs cross generic DTensor boundaries."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from torchtitan.config.schema.protocols.sharding import Replicate
from torchtitan.protocols.batch import BatchMetadata, HiddenZWeights, SequenceShard
from torchtitan.protocols.module import Module
from torchtitan.protocols.sharding import LocalMapConfig, ShardingConfig


@pytest.fixture
def dims(tmp_path):
    dist.init_process_group(
        "gloo",
        rank=0,
        world_size=1,
        init_method=f"file://{tmp_path / 'rdzv'}",
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("tp",))
        yield SimpleNamespace(
            full_dtensor=False,
            resolve_shared_mesh=lambda _: mesh,
        )
    finally:
        dist.destroy_process_group()


class _MetadataConsumer(Module):
    def forward(self, x_BLD, batch_metadata):
        return x_BLD


def test_metadata_sharding_preserves_row_context_and_places_masks(dims):
    module = _MetadataConsumer()
    placement = {"tp": Replicate()}
    module._sharding_config = ShardingConfig(
        in_src_shardings={"x_BLD": placement, "batch_metadata": placement},
        in_dst_shardings={"x_BLD": placement, "batch_metadata": placement},
    )
    module._validate_input_sharding_keys()
    mask = torch.tensor([[True, True, False]])
    weights = torch.tensor([[0.5, 0.5, 0.0]])
    shard = SequenceShard(offset=3, length=3, valid_length=2)
    metadata = BatchMetadata(
        token_mask=mask,
        token_labels_mask=mask,
        ce_weights=weights,
        hidden_z_weights=HiddenZWeights(intermediate=weights, final=weights),
        sequence_shape=(2, 3),
        sequence_shard=shard,
    )
    args, kwargs = module._redistribute_inputs(
        dims,
        (torch.ones(1, 3, 2),),
        {"batch_metadata": metadata},
    )
    context = kwargs["batch_metadata"]
    assert isinstance(args[0], DTensor)
    assert isinstance(context, BatchMetadata)
    for name in (
        "token_mask",
        "token_labels_mask",
        "ce_weights",
    ):
        assert isinstance(getattr(context, name), DTensor)
        torch.testing.assert_close(
            getattr(context, name).to_local(), getattr(metadata, name)
        )
    for weight in context.hidden_z_weights:
        assert isinstance(weight, DTensor)
        torch.testing.assert_close(weight.to_local(), weights)
    assert context.sequence_shape == (2, 3)
    assert context.sequence_shard == shard
    selected = context.token_mask
    actual = (args[0].sum(-1) * selected).to_local()
    torch.testing.assert_close(actual, torch.tensor([[2.0, 2.0, 0.0]]))
    assert metadata.token_mask is mask


class _ExpertConsumer(Module):
    def forward(self, x, token_mask=None):
        assert not isinstance(x, DTensor)
        assert token_mask is None or not isinstance(token_mask, DTensor)
        return x if token_mask is None else x * token_mask.unsqueeze(-1)


@pytest.mark.parametrize("masked", [False, True])
def test_local_map_applies_optional_defaults_and_keyword_tensor_placements(
    dims, masked
):
    module = _ExpertConsumer()
    placement = {"tp": Replicate()}
    module._sharding_config = ShardingConfig(
        in_src_shardings={"x": placement, "token_mask": placement},
        in_dst_shardings={"x": placement, "token_mask": placement},
        out_src_shardings=placement,
        local_map=LocalMapConfig(in_grad_placements=(placement, placement)),
    )
    module._validate_input_sharding_keys()
    mask = torch.tensor([[True, False, True]])
    args, kwargs = module._redistribute_inputs(
        dims,
        (torch.ones(1, 3, 2),),
        {"token_mask": mask} if masked else {},
    )
    wrapped = module._maybe_wrap_with_local_map(module.forward, dims)
    result = wrapped(*args, **kwargs)
    expected = torch.ones(1, 3, 2)
    if masked:
        expected = expected * mask.unsqueeze(-1)
    assert isinstance(result, DTensor)
    torch.testing.assert_close(result.to_local(), expected)
