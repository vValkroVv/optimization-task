# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GPU collective and numerical gates for module-owned Muon plans."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor

from tests.unit_tests.muon_distributed_test_utils import (
    file_rendezvous,
    init_process_group,
    spawn_with_timeout,
)
from torchtitan.components.muon import Muon
from torchtitan.components.muon.contract import OptimPlan
from torchtitan.protocols.optim import (
    IOptimSpecProvider,
    MatrixPieceSpec,
    MatrixSpec,
    MatrixSplitOptions,
    MatrixSplitSpec,
    ModuleOptimSpec,
    OptimParamSpec,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "darwin"
    or not dist.is_nccl_available()
    or torch.cuda.device_count() < 2,
    reason="requires two CUDA GPUs and NCCL",
)


class DistributedDeclaredModel(nn.Module, IOptimSpecProvider):
    def __init__(self, *, joint: bool, num_blocks: int = 2) -> None:
        super().__init__()
        self.first = nn.Parameter(torch.randn(16, 8, device="cuda"))
        self.second = nn.Parameter(torch.randn(16, 8, device="cuda"))
        self.joint = joint
        self.num_blocks = num_blocks

    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        policies = tuple(
            OptimParamSpec(
                name,
                "muon",
                None if self.joint else MatrixSplitSpec(num_blocks=self.num_blocks),
            )
            for name in ("first", "second")
        )
        matrices = (
            (
                MatrixSpec(
                    "assembled", (MatrixPieceSpec("first"), MatrixPieceSpec("second"))
                ),
            )
            if self.joint
            else ()
        )
        return ModuleOptimSpec(policies=policies, matrices=matrices)


def _check_shard_apply(
    params: Sequence[torch.Tensor], actual: Muon, optimizer: Callable[..., Muon]
) -> None:
    from torchtitan.components.muon.shard_updates import ShardUpdatePlan

    def train(
        parameters: Sequence[torch.Tensor],
        opt: Muon,
        x: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        opt.zero_grad()
        up, down = (cast(DTensor, p).full_tensor() for p in parameters)
        loss = ((x @ up.T).tanh() @ down - target).square().mean()
        loss.backward()
        norms = torch.stack(
            [cast(DTensor, p.grad).full_tensor().norm() for p in parameters]
        )
        opt.step()
        return loss.detach(), norms

    reference = [nn.Parameter(p.detach().clone()) for p in params]
    legacy = optimizer(reference, route=True)
    for step in range(6):
        x, target = (torch.randn(32, 8, device="cuda") for _ in range(2))
        if step == 3:
            saved = actual.state_dict()
            actual = optimizer(params, route=True)
            actual.load_state_dict(saved)

        with patch.object(ShardUpdatePlan, "scratch_views", return_value={}):
            expected = train(reference, legacy, x, target)
        with patch.object(
            actual, "_apply_shard_batch", wraps=actual._apply_shard_batch
        ) as apply:
            observed = train(params, actual, x, target)
        assert actual._shard_updates is not None
        assert apply.called and actual._shard_updates.eligible
        for a, b in zip(observed, expected, strict=True):
            assert torch.equal(a, b)
        for p, q in zip(params, reference, strict=True):
            assert torch.equal(cast(DTensor, p).to_local(), cast(DTensor, q).to_local())
            assert torch.equal(
                actual.state[p]["momentum"].to_local(),
                legacy.state[q]["momentum"].to_local(),
            )


def _worker(
    rank: int, world: int, rendezvous: str, case: str, use_normuon: bool
) -> None:
    torch.cuda.set_device(rank)
    init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=90),
    )
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        from torchtitan.components.muon.contract import collect_optim_plan
        from torchtitan.components.muon.muon import Muon

        mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("dp_shard",))
        torch.manual_seed(42)
        joint = case not in ("independent", "shard_apply")
        model = DistributedDeclaredModel(
            joint=joint, num_blocks=4 if case == "shard_apply" else 2
        )
        weights = [param.detach().clone() for param in model.parameters()]
        placements = [[Shard(0)], [Shard(1)] if joint else [Shard(0)]]
        for name, weight, placement in zip(("first", "second"), weights, placements):
            setattr(
                model, name, nn.Parameter(distribute_tensor(weight, mesh, placement))
            )
        plan = collect_optim_plan(model, options=MatrixSplitOptions())
        names = [name for name, _ in model.named_parameters()]
        signature = plan.signature + (
            "different" if case == "plan_mismatch" and rank else ""
        )

        def optimizer(
            params: Sequence[torch.Tensor],
            *,
            route: bool,
            selection: OptimPlan = plan,
            signature: str = signature,
        ) -> Muon:
            opt = Muon(
                params,
                fqns=names,
                selection=selection,
                joint_specs=plan.resolve_joints(names),
                plan_signature=signature,
                route=route,
                lr=1e-2,
                weight_decay=0,
                use_normuon=use_normuon,
                ortho_dtype=torch.float32,
                wire_dtype=torch.bfloat16 if case == "shard_apply" else None,
            )
            torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
            return opt

        actual_params = list(model.parameters())
        actual = optimizer(actual_params, route=True)
        if case == "shard_apply":
            torch.use_deterministic_algorithms(True)
            _check_shard_apply(actual_params, actual, optimizer)
            return
        if case == "independent":
            expected_params = [
                nn.Parameter(distribute_tensor(weight.clone(), mesh, placement))
                for weight, placement in zip(weights, placements)
            ]
            expected = optimizer(expected_params, route=False)
        elif case == "joint":
            expected_params = [nn.Parameter(torch.cat(weights, dim=0))]
            expected = Muon(
                expected_params,
                fqns=["matrix"],
                route=False,
                lr=1e-2,
                weight_decay=0,
                use_normuon=use_normuon,
                ortho_dtype=torch.float32,
            )
            torch.optim.lr_scheduler.LambdaLR(expected, lambda step: 1.0)

        for _ in range(3):
            grads = [torch.randn_like(weight) for weight in weights]
            for param, gradient, placement in zip(actual_params, grads, placements):
                param.grad = distribute_tensor(gradient, mesh, placement)
            if case == "gradient_mismatch":
                if rank == 1:
                    actual_params[0].grad = None
                with pytest.raises(ValueError, match="gradient presence differs"):
                    actual.step()
                assert not actual.state
                break
            if case == "plan_mismatch":
                with pytest.raises(ValueError, match="differ across ranks"):
                    actual.step()
                assert not actual.state
                break
            before = [
                cast(DTensor, param.detach()).full_tensor().clone()
                for param in actual_params
            ]
            actual.step()
            if case == "independent":
                for param, gradient, placement in zip(
                    expected_params, grads, placements
                ):
                    param.grad = distribute_tensor(gradient.clone(), mesh, placement)
                expected.step()
                for actual_param, expected_param, previous in zip(
                    actual_params, expected_params, before
                ):
                    actual_full = cast(DTensor, actual_param).full_tensor()
                    expected_full = cast(DTensor, expected_param).full_tensor()
                    # GPU batch-size-dependent GEMM selection can change last bits.
                    relative_update_error = torch.linalg.vector_norm(
                        actual_full - expected_full
                    ) / torch.linalg.vector_norm(expected_full - previous).clamp_min(
                        1e-12
                    )
                    assert relative_update_error.item() <= 1e-4
                assert actual.routing_active
            else:
                expected_params[0].grad = torch.cat(grads, dim=0)
                expected.step()
                torch.testing.assert_close(
                    torch.cat(
                        [cast(DTensor, param).full_tensor() for param in actual_params],
                        dim=0,
                    ),
                    expected_params[0],
                    rtol=0,
                    atol=0,
                )
                assert actual.routing_active
                assert len(actual._routed_items) == 1
                assert {
                    source.param_idx for source in actual._routed_items[0].sources
                } == {0, 1}
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "case", ["independent", "joint", "plan_mismatch", "gradient_mismatch"]
)
@pytest.mark.parametrize("use_normuon", [False, True])
def test_module_plan_distributed(
    case: str, use_normuon: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    timeout = 180
    if case == "independent":
        # The FP32 oracle compares different GEMM batch sizes at 1e-4. TF32
        # input rounding in Newton–Schulz can exceed this before routed apply.
        monkeypatch.setenv("TRITON_F32_DEFAULT", "ieee")
        timeout = 420  # Cold compilation of the IEEE Triton autotune candidates.
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(
            _worker, args=(2, rendezvous, case, use_normuon), nprocs=2, timeout=timeout
        )


def test_routed_shard_apply_preserves_training_and_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(
            _worker, args=(2, rendezvous, "shard_apply", False), nprocs=2
        )
