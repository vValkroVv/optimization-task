"""Numerical CP2 parity for packed softmax attention and its gradients."""

from copy import deepcopy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.nn.functional import scaled_dot_product_attention

from tests.unit_tests.test_mla_attention import _make_mla_config, _rope_cache
from torchtitan.config import CPConfig
from torchtitan.distributed.context_parallel import apply_cp_to_forward
from torchtitan.models.common.attention import GQAttention, MaskType, VarlenAttention
from torchtitan.models.common.attention.varlen_meta import (
    create_varlen_metadata_for_document,
)


def _cpu_varlen(q, k, v, *, attention_masks, scale=None, enable_gqa=False, **kwargs):
    sequence = torch.arange(q.shape[1])
    document = torch.bucketize(sequence, attention_masks.cu_seq_q[1:], right=True)
    causal = (document[:, None] == document) & (sequence[:, None] >= sequence)
    output = scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )
    return output.transpose(1, 2)


def _check_attention(rank, rendezvous, attention_kind, mode):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=f"file://{rendezvous}",
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(42)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("cp",))
        kernel = VarlenAttention.Config()
        if attention_kind == "gqa":
            config = GQAttention.Config(
                dim=64,
                n_heads=4,
                n_kv_heads=2,
                head_dim=16,
                use_rope=False,
                inner_attention=kernel,
                mask_type=MaskType.BLOCK_CAUSAL,
            )
        else:
            config = _make_mla_config(
                q_lora_rank=0, inner_attention=kernel, mask_type=MaskType.BLOCK_CAUSAL
            )
        attention = config.build()
        attention.inner_attention.forward = _cpu_varlen
        reference = deepcopy(attention)
        apply_cp_to_forward(
            attention, mesh, config=CPConfig(degree=2, attention_mode=mode)
        )

        # A document spans both ranks, and the second document starts on rank 1.
        positions = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2]], dtype=torch.int32)
        masks = create_varlen_metadata_for_document(positions)
        rope = _rope_cache()
        values = torch.randn(1, 8, 64, requires_grad=True)
        local = slice(rank * 4, (rank + 1) * 4)
        shard = values.detach()[:, local].contiguous().requires_grad_()

        expected = reference(values, rope, masks, positions=positions)
        actual = attention(shard, rope, masks, positions=positions[:, local])
        torch.testing.assert_close(actual, expected[:, local], rtol=2e-5, atol=1e-6)

        coefficients = torch.randn_like(expected)
        expected.backward(coefficients)
        actual.backward(coefficients[:, local])
        torch.testing.assert_close(
            shard.grad, values.grad[:, local], rtol=2e-5, atol=1e-6
        )
        for param, wanted in zip(
            attention.parameters(), reference.parameters(), strict=True
        ):
            dist.all_reduce(param.grad)
            torch.testing.assert_close(param.grad, wanted.grad, rtol=2e-5, atol=1e-6)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize(
    ("attention_kind", "mode"), [("gqa", "a2a"), ("mla", "a2a"), ("mla", "a2a_ag")]
)
def test_packed_softmax_matches_unsharded_forward_and_backward(
    tmp_path, attention_kind, mode
):
    mp.spawn(
        _check_attention,
        args=(str(tmp_path / "rendezvous"), attention_kind, mode),
        nprocs=2,
        join=True,
    )
