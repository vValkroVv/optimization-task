from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils._python_dispatch import TorchDispatchMode

from torchtitan.models.common.attention.softmax.sharding import (
    apply_mla_latent_cp,
    MLALatentCP,
)
from torchtitan.ops.float8.cuda_gemm import FP8Gemm, FP8Linear
from torchtitan.ops.float8.fp8_tensor import Float8BlockwiseQTensor


_CONTRIBUTIONS = (256, 1, 1, 0)


def test_mla_fp8_projection_slice_keeps_quantized_input_metadata(monkeypatch):
    module = torch.nn.Module()
    module.n_heads = 2
    module.forward_latents = lambda *args, **kwargs: None
    module.wkv_b = FP8Linear(FP8Linear.Config(in_features=128, out_features=4))
    weight = module.wkv_b.weight
    module.wkv_b.set_is_recompute_state(True)
    mesh = SimpleNamespace(
        ndim=1,
        mesh_dim_names=("cp",),
        size=lambda: 2,
        get_local_rank=lambda: 1,
        get_group=lambda: None,
    )
    x = Float8BlockwiseQTensor(
        torch.empty(128, 128, dtype=torch.float8_e4m3fn),
        torch.ones(128, 1),
        torch.bfloat16,
        scale_block_first=False,
    )
    x.orig_shape = (3, 128)
    gemm = Mock(side_effect=lambda inp, local_weight, *args: local_weight.sum())
    monkeypatch.setattr(FP8Gemm, "apply", gemm)

    apply_mla_latent_cp(module, cp_mesh=mesh)
    module.wkv_b(x).backward()

    gemm.assert_called_once()
    args = gemm.call_args.args
    assert args[0] is x
    assert args[2:] == (torch.bfloat16, True, (3, 128), None, True, True)
    assert module.wkv_b.weight is weight
    assert list(module.state_dict()) == ["wkv_b.weight"]
    expected_grad = torch.zeros_like(weight)
    expected_grad[2:] = 1
    torch.testing.assert_close(weight.grad, expected_grad, rtol=0, atol=0)


class _RecordCollectiveDtypes(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.dtypes = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (
            torch.ops._c10d_functional.all_gather_into_tensor_coalesced.default,
            torch.ops._c10d_functional.reduce_scatter_tensor_coalesced.default,
        ):
            self.dtypes[func] = tuple(tensor.dtype for tensor in args[0])
        return func(*args, **(kwargs or {}))


def _check_latent_gradients(rank, rendezvous, backend):
    num_ranks = len(_CONTRIBUTIONS)
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        torch.set_num_threads(1)
        device = torch.device("cpu")
    dist.init_process_group(
        backend,
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=num_ranks,
        timeout=timedelta(seconds=60),
    )
    try:
        latent = torch.zeros(
            1, 1, 4, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        rope_key = torch.zeros(
            1, 1, 2, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        gather = MLALatentCP(dist.group.WORLD)
        # Each destination sees a different ordering of the same four inputs.
        grad = latent.new_tensor(_CONTRIBUTIONS).roll(rank).view(1, num_ranks, 1)
        with _RecordCollectiveDtypes() as trace:
            gathered_latent, gathered_key = gather(latent, rope_key)
            torch.autograd.backward(
                (gathered_latent, gathered_key),
                (grad.expand_as(gathered_latent), grad.expand_as(gathered_key)),
            )

        assert gathered_latent.dtype == gathered_key.dtype == torch.bfloat16
        assert trace.dtypes == {
            torch.ops._c10d_functional.all_gather_into_tensor_coalesced.default: (
                torch.bfloat16,
                torch.bfloat16,
            ),
            torch.ops._c10d_functional.reduce_scatter_tensor_coalesced.default: (
                torch.float32,
                torch.float32,
            ),
        }
        for tensor in (latent, rope_key):
            torch.testing.assert_close(
                tensor.grad, torch.full_like(tensor, 258), rtol=0, atol=0
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["gloo", "nccl"])
def test_mla_latent_cp_reduces_bf16_gradients_in_fp32(tmp_path, backend):
    if backend == "gloo" and not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    if backend == "nccl" and (
        not dist.is_nccl_available() or torch.cuda.device_count() < len(_CONTRIBUTIONS)
    ):
        pytest.skip("NCCL CP4 requires four CUDA devices")
    mp.spawn(
        _check_latent_gradients,
        args=(str(tmp_path / "rendezvous"), backend),
        nprocs=len(_CONTRIBUTIONS),
        join=True,
    )
