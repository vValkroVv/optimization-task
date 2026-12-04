"""Low-precision parameters must not overflow before learning-rate scaling."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Shard, distribute_tensor

from tests.unit_tests.muon_distributed_test_utils import (
    file_rendezvous,
    init_process_group,
    spawn_with_timeout,
)
from torchtitan.components.muon.muon import Muon


@pytest.mark.parametrize(
    ("dtype", "magnitude"),
    [
        (torch.float16, 1e-6),
        (torch.float16, 0.0),
        (torch.bfloat16, 1e-30),
        (torch.float32, 1e-40),
        (torch.float32, 1e30),
    ],
)
def test_router_projection_preserves_direction_and_zero(
    dtype: torch.dtype, magnitude: float
) -> None:
    direction = torch.tensor([[1, -1], [-1, 1], [1, -1], [-1, 1]])
    gate = nn.Parameter((direction * magnitude).to(dtype))
    gate.grad = torch.zeros_like(gate)
    optimizer = Muon(
        [gate],
        fqns=["moe.router.gate.weight"],
        lr=0.01,
        weight_decay=0,
        router_weight_norm_scale=1.0,
    )
    optimizer.step()
    expected = (direction.double() * (0.5**0.5)).to(dtype)
    torch.testing.assert_close(gate, expected if magnitude else torch.zeros_like(gate))


@pytest.mark.parametrize("enable_after_construction", [False, True])
def test_projection_rejects_unsupported_router_storage_before_update(
    enable_after_construction: bool,
) -> None:
    gate = nn.Parameter(torch.full((4, 4), 1e200, dtype=torch.float64))
    gate.grad = torch.ones_like(gate)
    fqns = ["moe.router.gate.weight"]
    if enable_after_construction:
        optimizer = Muon([gate], fqns=fqns)
        optimizer.router_weight_norm_scale = 1.0
        with pytest.raises(ValueError, match="router norm projection requires float16"):
            optimizer.step()
        assert not optimizer.state
    else:
        with pytest.raises(ValueError, match="router norm projection requires float16"):
            Muon([gate], fqns=fqns, router_weight_norm_scale=1.0)
    assert torch.equal(gate, torch.full_like(gate, 1e200))


def test_unrepresentable_router_projection_trips_without_corrupting_weights() -> None:
    gate = nn.Parameter(torch.ones(4, 2, dtype=torch.float16))
    gate.grad = torch.zeros_like(gate)
    optimizer = Muon(
        [gate],
        fqns=["moe.router.gate.weight"],
        lr=0.01,
        weight_decay=0,
        router_weight_norm_scale=1e6,
    )
    with pytest.raises(RuntimeError, match="moe.router.gate.weight"):
        optimizer.step()
    assert torch.equal(gate, torch.ones_like(gate))


@pytest.mark.parametrize("num_cols", [1, 4])
def test_fp16_normuon_state_preserves_zero_rows_and_updates_active_rows(
    num_cols: int,
) -> None:
    gradient = torch.diag(torch.tensor([1.0, 1.0, 1.0, 0.0]))[:, :num_cols]

    def step(state_dtype: torch.dtype) -> torch.Tensor:
        weight = nn.Parameter(torch.ones_like(gradient))
        weight.grad = gradient.clone()
        optimizer = Muon(
            [weight],
            fqns=["projection.weight"],
            use_normuon=True,
            state_dtype=state_dtype,
            ortho_dtype=torch.float32,
            betas=(0.9, 0.0),
            lr=0.1,
            weight_decay=0,
        )
        optimizer.step()
        return weight.detach()

    actual = step(torch.float16)
    assert torch.all(actual[gradient == 0] == 1)
    assert torch.all(actual[gradient != 0] < 1)
    torch.testing.assert_close(actual, step(torch.float32), rtol=1e-4, atol=0)


def test_fp16_muon_retains_fp32_adam_moments_for_small_sparse_gradients() -> None:
    weights = [nn.Parameter(torch.ones(4)) for _ in range(2)]
    optimizers = [
        Muon([weight], fqns=["bias"], state_dtype=dtype, lr=0.01, weight_decay=0)
        for weight, dtype in zip(weights, (torch.float16, torch.float32))
    ]
    for scale in (1e-4, -2e-4, 3e-4):
        for weight, optimizer in zip(weights, optimizers):
            weight.grad = torch.tensor([scale, 0.0, -scale, 0.0])
            optimizer.step()
        torch.testing.assert_close(weights[0], weights[1], atol=0, rtol=0)
        assert weights[0][1::2].tolist() == [1.0, 1.0]
        moments = optimizers[0].state[weights[0]]
        for key in ("exp_avg", "exp_avg_sq"):
            assert moments[key].dtype == torch.float32
            torch.testing.assert_close(
                moments[key], optimizers[1].state[weights[1]][key], atol=0, rtol=0
            )
        assert torch.all(moments["exp_avg_sq"][::2] > 0)


def _load_bias_history(
    optimizer: Muon, moments: dict[str, torch.Tensor], *, native: bool
) -> None:
    optimizer.initialize_checkpoint_state()
    if native:
        payload = optimizer.state_dict()
        payload["state"][0] = {**payload["state"][0], "step": 3, **moments}
        optimizer.load_state_dict(payload)
    else:
        optimizer.load_adam_state_dict(
            {
                "state": {0: {"step": 3, **moments}},
                "param_groups": [
                    {"params": [0], "betas": optimizer.param_groups[0]["betas"]}
                ],
            },
            source_fqns=["bias"],
        )


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("source_dtype", [torch.float16, torch.float32])
def test_half_muon_loads_adam_moments_at_full_precision(
    native: bool, source_dtype: torch.dtype
) -> None:
    weight = nn.Parameter(torch.ones(2, dtype=torch.float16))
    optimizer = Muon([weight], fqns=["bias"], state_dtype=torch.float16)
    original = {
        "exp_avg": torch.tensor([0.01, -0.01], dtype=source_dtype),
        "exp_avg_sq": torch.tensor(
            [1e-4, 2e-4] if source_dtype == torch.float16 else [1e-9, 2e-9],
            dtype=source_dtype,
        ),
    }
    _load_bias_history(optimizer, original, native=native)
    for key, value in original.items():
        torch.testing.assert_close(
            optimizer.state[weight][key], value.float(), atol=0, rtol=0
        )
    optimizer.check_resume_compatibility()


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("beta2", [0.0, 0.95])
def test_legacy_zero_variance_requires_a_zero_mean_or_zero_beta2(
    native: bool, beta2: float
) -> None:
    weight = nn.Parameter(torch.ones(1))
    optimizer = Muon(
        [weight], fqns=["bias"], state_dtype=torch.float16, betas=(0.9, beta2)
    )
    moments = {
        "exp_avg": torch.tensor([1e-5]).half(),
        "exp_avg_sq": torch.zeros(1).half(),
    }
    if beta2:
        with pytest.raises(ValueError, match="FP16 Adam variance is zero"):
            _load_bias_history(optimizer, moments, native=native)
        assert optimizer.state[weight]["step"] == 0
    else:
        _load_bias_history(optimizer, moments, native=native)
        assert optimizer.state[weight]["step"] == 3


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize(
    ("field", "invalid"),
    [("exp_avg", float("inf")), ("exp_avg_sq", float("nan")), ("exp_avg_sq", -1.0)],
)
def test_invalid_legacy_fp16_moments_fail_before_replacing_state(
    native: bool, field: str, invalid: float
) -> None:
    weight = nn.Parameter(torch.ones(1))
    optimizer = Muon([weight], fqns=["bias"], state_dtype=torch.float16)
    moments = {
        key: torch.ones(1, dtype=torch.float16) for key in ("exp_avg", "exp_avg_sq")
    }
    moments[field].fill_(invalid)
    with pytest.raises(ValueError, match="finite"):
        _load_bias_history(optimizer, moments, native=native)
    assert optimizer.state[weight]["step"] == 0


def test_native_legacy_validation_preserves_pytorch_group_size_error() -> None:
    weight = nn.Parameter(torch.ones(1))
    optimizer = Muon([weight], fqns=["bias"], state_dtype=torch.float16)
    optimizer.initialize_checkpoint_state()
    payload = optimizer.state_dict()
    payload["param_groups"][0]["params"].append(1)
    payload["state"][1] = {
        "exp_avg": torch.ones(1, dtype=torch.float16),
        "exp_avg_sq": torch.zeros(1, dtype=torch.float16),
    }
    with pytest.raises(ValueError, match="doesn't match the size"):
        optimizer.load_state_dict(payload)
    assert optimizer.state[weight]["step"] == 0


def _native_checkpoint_agreement_worker(rank: int, rendezvous: str) -> None:
    init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=3)
    try:
        # Ranks 0 and 1 hold shards of a pipeline stage. Rank 2 loads a
        # separate local optimizer without entering their checkpoint collective.
        mesh = DeviceMesh("cpu", [0, 1])
        if rank == 2:
            param = nn.Parameter(torch.ones(4))
            opt = Muon([param], fqns=["bias"])
            opt.load_state_dict(opt.state_dict())
        else:
            param = nn.Parameter(distribute_tensor(torch.ones(4), mesh, [Shard(0)]))
            opt = Muon([param], fqns=["bias"], state_dtype=torch.float16)
            opt.initialize_checkpoint_state()
            prior_state, prior_groups = opt.state, opt.param_groups
            for failure in ("fp32 peer", "empty peer", "group size", "user pre-hook"):
                payload = opt.state_dict()
                dtype = torch.float16 if rank == 0 else torch.float32
                fields = {
                    **payload["state"][0],
                    "step": 3,
                    "exp_avg": torch.ones_like(param, dtype=dtype),
                    "exp_avg_sq": torch.ones_like(param, dtype=dtype),
                }
                payload["state"] = {0: fields}
                payload["param_groups"][0]["lr"] = 0.3
                expected = "FP16 Adam variance is zero"
                hook = None
                if failure == "group size":
                    expected = "doesn't match the size"
                    if rank == 0:
                        payload["param_groups"][0]["params"].append(1)
                elif failure == "user pre-hook":
                    expected = "invalid custom metadata"
                    if rank == 0:

                        def reject(
                            optimizer: torch.optim.Optimizer, state: dict[str, Any]
                        ) -> None:
                            raise ValueError(expected)

                        hook = opt.register_load_state_dict_pre_hook(reject)
                elif rank == 0:
                    fields["exp_avg_sq"].to_local().zero_()
                elif failure == "empty peer":
                    payload["state"] = {}
                try:
                    with pytest.raises(ValueError, match=expected):
                        opt.load_state_dict(payload)
                finally:
                    if hook is not None:
                        hook.remove()
                assert opt.state is prior_state and opt.param_groups is prior_groups
                assert opt.state[param]["step"] == 0
                assert opt.param_groups[0]["lr"] != 0.3
            opt.load_state_dict(payload)
            assert opt.state[param]["step"] == 3
            assert opt.param_groups[0]["lr"] == 0.3
            for key in ("exp_avg", "exp_avg_sq"):
                value = opt.state[param][key].to_local()
                torch.testing.assert_close(value, torch.ones(2, dtype=torch.float32))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_native_load_rejects_invalid_shard_across_its_stage_before_commit_and_retries() -> (
    None
):
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(
            _native_checkpoint_agreement_worker, args=(rendezvous,), nprocs=3
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("cautious", [False, True])
def test_large_adam_direction_is_scaled_before_parameter_cast(
    dtype: torch.dtype, cautious: bool
) -> None:
    parameter = nn.Parameter(torch.zeros(2, dtype=dtype))
    optimizer = Muon(
        [parameter],
        fqns=["bias"],
        lr=1e-6,
        weight_decay=0.1,
        betas=(0.9, 0.0),
        eps=1e-8,
        route=False,
        cautious_weight_decay=cautious,
    )
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    parameter.grad = torch.zeros_like(parameter)
    before = parameter.detach().clone()
    moment = optimizer.state[parameter]["exp_avg"] * 0.9
    direction = moment / 1e-8
    expected = before.float()
    decay = 1e-6 * 0.1 * expected
    if cautious:
        decay = torch.where(expected * direction >= 0, decay, torch.zeros_like(decay))
        expected = (expected - decay) - direction * (1e-6 / (1 - 0.9**2))
    else:
        expected = (expected - decay).to(dtype).float()
        expected = expected.add(direction, alpha=-(1e-6 / (1 - 0.9**2)))
    expected = expected.to(dtype)
    assert torch.isfinite(expected).all()
    optimizer.step()
    assert torch.isfinite(parameter).all()
    torch.testing.assert_close(parameter, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_cautious_update_rounds_once_for_contiguous_and_strided_weights(
    device: str | torch.device,
) -> None:
    from torchtitan.components.muon.kernels import cautious_parameter_update

    contiguous = torch.ones(2, 2, dtype=torch.bfloat16, device=device)
    packed = torch.ones(2, 4, dtype=torch.bfloat16, device=device)
    direction = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], device=device)
    for param in (contiguous, packed[:, ::2]):
        cautious_parameter_update(
            param, direction, step_size=0.0012, weight_decay=0.0012
        )
    # Each individual subtraction rounds away; together they move one BF16 ULP.
    expected = torch.tensor([[0.99609375, 1.0], [1.0, 0.99609375]], device=device)
    assert torch.equal(contiguous.float(), expected)
    assert torch.equal(packed[:, ::2], contiguous)
    assert torch.all(packed[:, 1::2] == 1)


def test_cautious_update_preserves_double_precision() -> None:
    from torchtitan.components.muon.kernels import cautious_parameter_update

    param = torch.tensor([1.0 + 2**-40], dtype=torch.float64)
    cautious_parameter_update(param, torch.ones_like(param), 2**-42, 2**-42)
    assert param.item() == 1.0 + 2**-41
