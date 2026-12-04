"""Actual Muon updates observed through ObserverState and the metric reducers."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
import torch
from torch import nn
from torch.distributed.tensor import Placement

from tests.unit_tests.callbacks.sim_world import SimLayout, SimParallelDims
from torchtitan.callbacks.base import Event, ObserverState
from torchtitan.callbacks.metrics.reducers import ParallelReducer
from torchtitan.callbacks.sources.optimizer_source import OptimizerSource
from torchtitan.components.muon.contract import OptimPlan
from torchtitan.components.muon.muon import Muon
from torchtitan.config.schema.callbacks.sources.optimizer_source import (
    OptimizerSourceConfig,
)
from torchtitan.distributed.parallel_dims import ParallelDims
from torchtitan.protocols.optim import MatrixSplitOptions, OptimParamSpec


class Parameters(nn.Module):
    def __init__(self, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.arange(12, dtype=dtype).reshape(3, 4) / 20 + 0.2
        )
        self.bias = nn.Parameter(torch.tensor([0.2, -0.3, 0.4], dtype=dtype))


def observer(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    source_type: type[OptimizerSource] = OptimizerSource,
    per_expert: bool = False,
) -> tuple[OptimizerSource, ObserverState]:
    dims = SimParallelDims(SimLayout(), rank=lambda: 0)
    state = ObserverState(
        event=Event.before_optimizer_step,
        step=1,
        model_parts=(model,),
        parallel_dims=dims,
        device=torch.device("cpu"),
        config=None,
        _optimizers=(optimizer,),
    )
    source = source_type(OptimizerSourceConfig(per_expert_metrics=per_expert))
    source.reducer = ParallelReducer(cast(ParallelDims, dims))
    source.active = True
    source.fit_start(state)
    source.batch_start(state)
    return source, state


def muon(
    model: torch.nn.Module,
    *,
    selection: OptimPlan | None = None,
    router_weight_norm_scale: float | None = None,
    use_normuon: bool = False,
) -> Muon:
    return Muon(
        list(model.parameters()),
        fqns=[name for name, _ in model.named_parameters()],
        route=False,
        lr=0.02,
        weight_decay=0.15,
        betas=(0.8, 0.9),
        eps=1e-8,
        ortho_dtype=torch.float16,
        diag_first_n=0,
        diag_log_every=0,
        selection=selection,
        router_weight_norm_scale=router_weight_norm_scale,
        use_normuon=use_normuon,
    )


def one_update(
    source: OptimizerSource,
    state: ObserverState,
    optimizer: torch.optim.Optimizer,
    *,
    step: int = 1,
    lr_after: float | None = None,
) -> tuple[dict[str, torch.Tensor | int | float], dict[str, torch.Tensor]]:
    state = replace(state, step=step)
    source.batch_start(state)
    source.before_optimizer_step(state)
    before = {
        name: param.detach().clone()
        for name, param in state.model_parts[0].named_parameters()
    }
    optimizer.step()
    if lr_after is not None:
        for group in optimizer.param_groups:
            group["lr"] = lr_after
    source.after_optimizer_step(replace(state, event=Event.after_optimizer_step))
    records = source.drain()
    assert all(record.step == step for record in records)
    values = {record.name: record.value for record in records}
    return values, before


def test_muon_source_after_step_accepts_fallback() -> None:
    model = Parameters()
    optimizer = muon(model)
    source, state = observer(model, optimizer)
    for param in model.parameters():
        param.grad = torch.full_like(param, 0.3)
    values, before = one_update(source, state, optimizer)
    for name, param in model.named_parameters():
        expected = (param.detach().double() - before[name].double()).norm()
        torch.testing.assert_close(
            cast(torch.Tensor, values[f"l2_norm/delta/{name}"]).squeeze(),
            expected,
            check_dtype=False,
        )
    assert "l2_norm/momentum/weight" in values
    assert "l2_norm/moment/bias" in values
    assert "l2_norm/moment_sq_bc/bias" in values


def test_adamw_source_control_is_preserved() -> None:
    model = Parameters()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.15)
    source, state = observer(model, optimizer)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    values, before = one_update(source, state, optimizer)
    for name, param in model.named_parameters():
        torch.testing.assert_close(
            values[f"l2_norm/update/{name}"],
            (param.detach() - before[name]).double().norm().float(),
            rtol=2e-5,
            atol=1e-7,
        )


@pytest.mark.parametrize("restore", [False, True])
def test_group_lr_decay_and_history(restore: bool) -> None:
    model = Parameters()
    names = [name for name, _ in model.named_parameters()]
    params = list(model.parameters())
    plan = OptimPlan(
        {
            name: OptimParamSpec(name, "muon" if index == 0 else "adam")
            for index, name in enumerate(names)
        },
        MatrixSplitOptions(),
        (),
        {name: name for name in names},
        {name: tuple(param.shape) for name, param in model.named_parameters()},
    )
    optimizer = Muon(
        [{"params": [params[0]], "lr": 0.02}, {"params": [params[1]], "lr": 0.04}],
        fqns=names,
        selection=plan,
        route=False,
        lr=0.02,
        weight_decay=0.15,
        betas=(0.8, 0.9),
        eps=1e-8,
        ortho_dtype=torch.float16,
        diag_first_n=0,
    )
    for param in params:
        param.grad = torch.full_like(param, 0.3)
    optimizer.step()
    if restore:
        saved = copy.deepcopy(optimizer.state_dict())
        optimizer.load_state_dict(saved)
    source, state = observer(model, optimizer)
    for scale in (0.0, 0.5, 1.0):
        for group, initial in zip(optimizer.param_groups, (0.02, 0.04)):
            group["lr"] = initial * scale
        values, before = one_update(source, state, optimizer, step=50)
        for name, param, initial in zip(names, params, (0.02, 0.04)):
            torch.testing.assert_close(
                cast(torch.Tensor, values[f"l2_norm/delta/{name}"]).squeeze(),
                (param.detach().double() - before[name].double()).norm(),
                check_dtype=False,
            )
            assert float(values[f"optimizer/lr_used/{name}"]) == pytest.approx(
                initial * scale
            )
            assert float(values[f"optimizer/completed_update/{name}"]) == 50
            assert float(values[f"optimizer/decay_factor/{name}"]) == pytest.approx(
                0.15 * initial * scale
            )
            torch.testing.assert_close(
                values[f"l2_norm/lr_scaled_direction/{name}"],
                values[f"l2_norm/direction/{name}"] * initial * scale,
            )


def test_missing_gradient_does_not_report_old_update() -> None:
    model = Parameters()
    optimizer = muon(model)
    source, state = observer(model, optimizer)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    one_update(source, state, optimizer)
    model.bias.grad = None
    values, before = one_update(source, state, optimizer, step=2)
    assert float(values["optimizer/update_available/bias"]) == 0
    assert "l2_norm/delta/bias" not in values
    assert "l2_norm/direction/bias" not in values
    torch.testing.assert_close(model.bias, before["bias"], rtol=0, atol=0)
    model.bias.grad = torch.ones_like(model.bias)
    values, _ = one_update(source, state, optimizer, step=3)
    assert float(values["optimizer/completed_update/bias"]) == 3
    assert float(values["optimizer/parameter_step/bias"]) == 2


def test_uninitialized_missing_gradients_have_no_update_metrics() -> None:
    model = Parameters()
    optimizer = muon(model)
    source, state = observer(model, optimizer)
    values, _ = one_update(source, state, optimizer)
    assert not optimizer.state
    for name, _ in model.named_parameters():
        assert float(values[f"optimizer/update_available/{name}"]) == 0
        assert f"l2_norm/delta/{name}" not in values


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_actual_delta_includes_storage_rounding_and_router_projection(
    dtype: torch.dtype,
) -> None:
    model = Parameters(dtype)
    names = [name for name, _ in model.named_parameters()]
    plan = OptimPlan(
        {
            "weight": OptimParamSpec("weight", "adam", router=True),
            "bias": OptimParamSpec("bias", "adam"),
        },
        MatrixSplitOptions(),
        (),
        {name: name for name in names},
        {name: tuple(param.shape) for name, param in model.named_parameters()},
    )
    optimizer = muon(model, selection=plan, router_weight_norm_scale=0.4)
    source, state = observer(model, optimizer)
    for param in model.parameters():
        param.grad = torch.full_like(param, 0.3)
    values, before = one_update(source, state, optimizer)
    for name, param in model.named_parameters():
        torch.testing.assert_close(
            cast(torch.Tensor, values[f"l2_norm/delta/{name}"]).squeeze(),
            (param.detach().double() - before[name].double()).norm(),
            check_dtype=False,
        )
    assert not torch.allclose(
        cast(torch.Tensor, values["l2_norm/delta/weight"]),
        cast(torch.Tensor, values["l2_norm/lr_scaled_direction/weight"]),
    )


def test_monitoring_preserves_updates_and_logs_completed_ticks(tmp_path: Path) -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from torch.utils.tensorboard import SummaryWriter

    model = Parameters()
    control = copy.deepcopy(model)
    optimizer, control_optimizer = muon(model), muon(control)
    source, state = observer(model, optimizer)
    writer = SummaryWriter(str(tmp_path))
    for step in range(1, 21):
        for candidate in (model, control):
            for param in candidate.parameters():
                param.grad = torch.zeros_like(param)
            # Two microbatches accumulate before the preclip observation.
            for scale in (0.2, 0.4):
                for param in candidate.parameters():
                    assert param.grad is not None
                    param.grad.add_(torch.full_like(param, scale * step))
        state = replace(state, step=step)
        source.active = step % 10 == 0
        source.batch_start(state)
        source.before_optimizer_step(state)
        before = {
            name: param.detach().clone() for name, param in model.named_parameters()
        }
        assert model.weight.grad is not None
        preclip = model.weight.grad.double().norm()
        for candidate in (model, control):
            torch.nn.utils.clip_grad_norm_(candidate.parameters(), 0.5)
        used_lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        control_optimizer.step()
        for opt in (optimizer, control_optimizer):
            opt.param_groups[0]["lr"] *= 0.95
        source.after_optimizer_step(state)
        for record in source.drain():
            writer.add_scalar(record.name, record.value, record.step)
        if source.active:
            metrics = optimizer.parameter_metrics(model.weight)
            torch.testing.assert_close(
                cast(torch.Tensor, metrics["delta_norm"]).squeeze(),
                (model.weight.detach().double() - before["weight"].double()).norm(),
            )
            assert metrics["lr_used"] == used_lr
            assert preclip > model.weight.grad.double().norm()
        for param, ref in zip(model.parameters(), control.parameters()):
            torch.testing.assert_close(param, ref, rtol=0, atol=0)
            torch.testing.assert_close(param.grad, ref.grad, rtol=0, atol=0)
            for key, value in optimizer.state[param].items():
                expected = control_optimizer.state[ref][key]
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(value, expected, rtol=0, atol=0)
                else:
                    assert value == expected
    writer.close()
    events = EventAccumulator(str(tmp_path)).Reload()
    for tag in (
        "l2_norm/delta/weight",
        "optimizer/lr_used/bias",
        "l2_norm/grad_preclip/weight",
    ):
        assert [event.step for event in events.Scalars(tag)] == [10, 20]
    for event in events.Scalars("optimizer/completed_update/weight"):
        assert event.value == event.step
    for old, explicit in zip(
        events.Scalars("l2_norm/grad/weight"),
        events.Scalars("l2_norm/grad_preclip/weight"),
    ):
        assert old.value == explicit.value


def test_zero_ratio_denominators_are_unavailable() -> None:
    model = Parameters()
    for param in model.parameters():
        param.detach().zero_()
        param.grad = torch.zeros_like(param)
    optimizer = muon(model)
    source, state = observer(model, optimizer)
    values, _ = one_update(source, state, optimizer)
    assert torch.isnan(
        cast(torch.Tensor, values["optimizer/delta_grad_ratio_postclip/bias"])
    ).all()
    assert torch.isnan(
        cast(torch.Tensor, values["optimizer/delta_weight_ratio_poststep/bias"])
    ).all()
    assert float(values["optimizer/delta_grad_ratio_postclip_available/bias"]) == 0
    assert float(values["optimizer/delta_weight_ratio_poststep_available/bias"]) == 0


def test_fp64_observation_buffers_do_not_alias_parameters() -> None:
    model, control = nn.Module(), nn.Module()
    model.bias = nn.Parameter(torch.tensor([0.2, -0.3], dtype=torch.float64))
    control.bias = nn.Parameter(model.bias.detach().clone())
    optimizers = [
        Muon(
            [candidate.get_parameter("bias")],
            fqns=["bias"],
            route=False,
            lr=0.02,
            weight_decay=0.15,
            diag_first_n=0,
        )
        for candidate in (model, control)
    ]
    source, state = observer(model, optimizers[0])
    for candidate in (model, control):
        candidate.bias.grad = torch.tensor([0.4, -0.5], dtype=torch.float64)
    one_update(source, state, optimizers[0])
    optimizers[1].step()
    torch.testing.assert_close(model.bias, control.bias, rtol=0, atol=0)


def _expert_update_check(
    model: torch.nn.Module,
    *,
    route: bool,
    reducer: ParallelReducer | None = None,
) -> None:
    from torchtitan.components.muon.contract import collect_optim_plan

    names = [name for name, _ in model.named_parameters()]
    optimizer = Muon(
        list(model.parameters()),
        fqns=names,
        selection=collect_optim_plan(model, options=MatrixSplitOptions()),
        route=route,
        lr=0.02,
        weight_decay=0.15,
        ortho_dtype=torch.float16,
        diag_first_n=0,
    )
    source, state = observer(model, optimizer, per_expert=True)
    if reducer is not None:
        source.reducer = reducer
    for param in model.parameters():
        param.grad = param.detach().clone() * 0.3 + 0.01
    values, before = one_update(source, state, optimizer)
    for name, param in model.named_parameters():
        delta = param.detach() - before[name]
        if hasattr(delta, "full_tensor"):
            delta = delta.full_tensor()
        # Asking for the whole tensor after the per-expert read must reuse
        # the reduced statistics, including for ragged and replicated shards.
        whole = state.optimizer_metrics(param, num_segments=1)
        torch.testing.assert_close(whole["delta_norm"].squeeze(), delta.double().norm())
        if name == "w13_E2FD":
            expected = {
                f"{projection}_EFD__expert_idx_{expert}": delta[expert, group]
                .double()
                .norm()
                for expert in range(delta.shape[0])
                for group, projection in enumerate(("w1", "w3"))
            }
        else:
            expected = {
                f"w2_EDF__expert_idx_{expert}": delta[expert].double().norm()
                for expert in range(delta.shape[0])
            }
        for logical, norm in expected.items():
            torch.testing.assert_close(
                cast(torch.Tensor, values[f"l2_norm/delta/{logical}"]).double(),
                norm,
                rtol=1e-6,
                atol=1e-8,
            )


@pytest.mark.parametrize("route", [False, True])
def test_expert_direction_and_delta_use_the_same_logical_identity(route: bool) -> None:
    from torchtitan.models.common.moe import GroupedExperts

    torch.manual_seed(42)
    model = GroupedExperts.Config(dim=2, hidden_dim=3, num_experts=2).build()
    _expert_update_check(model, route=route)


def test_strided_packed_expert_updates_use_logical_axes() -> None:
    from torchtitan.models.common.moe import GroupedExperts

    torch.manual_seed(42)
    model = GroupedExperts.Config(dim=4, hidden_dim=3, num_experts=2).build()
    # E is innermost in storage, but grouped GEMM still sees [E, 2*F, D].
    model.w13_E2FD = nn.Parameter(torch.randn(2, 3, 4, 2).permute(3, 0, 1, 2))
    torch.nn.init.normal_(model.w2_EDF)
    assert model._local_expert_weights()[0].shape == (2, 6, 4)
    _expert_update_check(model, route=False)


def test_compressed_normuon_state_keeps_its_own_layout() -> None:
    from torchtitan.components.muon.contract import collect_optim_plan
    from torchtitan.models.common.moe import GroupedExperts

    model = GroupedExperts.Config(dim=2, hidden_dim=3, num_experts=2).build()
    optimizer = muon(
        model,
        selection=collect_optim_plan(model, options=MatrixSplitOptions()),
        use_normuon=True,
    )
    source, state = observer(model, optimizer, per_expert=True)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    values, _ = one_update(source, state, optimizer)
    assert any("normuon_v" in name for name in values)
    assert not any("normuon_v" in name and "__expert_idx_" in name for name in values)


def _gloo_update_metrics(rank: int, store: str) -> None:
    from datetime import timedelta
    from types import SimpleNamespace

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor
    from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

    from torchtitan.distributed.backends.gfsdp2 import GFSDPShardStats
    from torchtitan.distributed.gfsdp import RaggedShard, RaggedShardDTensor
    from torchtitan.models.common.moe import GroupedExperts

    dist.init_process_group(
        "gloo",
        init_method=store,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=90),
    )
    try:
        for topology in ("replica", "ep"):
            mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("fsdp", topology))
            for kind in ("dtensor", "ragged", "empty_ragged"):
                torch.manual_seed(42)
                model = GroupedExperts.Config(
                    dim=2, hidden_dim=3, num_experts=2
                ).build()
                for name, param in list(model.named_parameters()):
                    full = (
                        torch.arange(param.numel(), dtype=torch.float32).reshape(
                            param.shape
                        )
                        / 10
                        + 0.1
                    )
                    value: torch.Tensor
                    if kind == "dtensor":
                        placements = (
                            [Shard(0), Replicate()]
                            if topology == "replica"
                            else [Replicate(), Shard(0)]
                        )
                        value = distribute_tensor(full, mesh, placements)
                    else:
                        coordinate = mesh.get_coordinate()
                        assert coordinate is not None
                        shard_rank, other_rank = coordinate
                        partition = (
                            full
                            if topology == "replica"
                            else full[other_rank : other_rank + 1]
                        )
                        count = partition.numel()
                        sizes = (
                            (0, count)
                            if kind == "empty_ragged"
                            else (count // 2 + 1, count - count // 2 - 1)
                        )
                        offset = sum(sizes[:shard_rank])
                        ragged_placements = (
                            RaggedShard(sizes[shard_rank], offset, sizes),
                            Replicate() if topology == "replica" else Shard(0),
                        )
                        spec = DTensorSpec(
                            mesh,
                            cast(tuple[Placement, ...], ragged_placements),
                            TensorMeta(full.shape, full.stride(), full.dtype),
                        )
                        value = RaggedShardDTensor(
                            partition.flatten()[
                                offset : offset + sizes[shard_rank]
                            ].clone(),
                            spec,
                            requires_grad=False,
                        )
                    setattr(model, name, nn.Parameter(value))
                dims = SimpleNamespace(
                    pp_enabled=False,
                    get_optional_mesh=lambda axis: mesh[axis]
                    if axis in (mesh.mesh_dim_names or ())
                    else None,
                )
                _expert_update_check(
                    model,
                    route=True,
                    reducer=ParallelReducer(
                        cast(ParallelDims, dims), GFSDPShardStats()
                    ),
                )
    finally:
        dist.destroy_process_group()


def test_gloo_update_metrics_preserve_shards_replicas_ep_and_empty_ragged(
    tmp_path: Path,
) -> None:
    import torch.multiprocessing as mp

    mp.spawn(_gloo_update_metrics, args=(f"file://{tmp_path / 'store'}",), nprocs=4)


@pytest.mark.parametrize("expert_source_first", [False, True])
def test_overlapping_monitors_aggregate_all_gpt_oss_expert_params(
    expert_source_first: bool,
) -> None:
    from torchtitan.components.muon.container import MuonOptimizersContainer
    from torchtitan.config.schema.models.gpt_oss.moe import GptOssGroupedExpertsConfig

    experts = GptOssGroupedExpertsConfig(dim=8, hidden_dim=6, num_experts=2).build()
    optimizer = MuonOptimizersContainer(
        MuonOptimizersContainer.Config(), model_parts=[experts]
    ).optimizers[0]
    whole, state = observer(experts, optimizer)
    per_expert = OptimizerSource(OptimizerSourceConfig(per_expert_metrics=True))
    per_expert.reducer = whole.reducer
    per_expert.active = True
    per_expert.fit_start(state)
    per_expert.batch_start(state)
    for param in experts.parameters():
        torch.nn.init.constant_(param, 1)
        param.grad = torch.ones_like(param)
        # Distinct rows verify both the values and their expert labels.
        param.grad[0].zero_()
    before = {name: p.detach().clone() for name, p in experts.named_parameters()}
    sources = (per_expert, whole) if expert_source_first else (whole, per_expert)
    for source in sources:
        source.before_optimizer_step(state)
    optimizer.step()
    for source in sources:
        source.after_optimizer_step(state)

    whole_values = {r.name: r.value for r in whole.drain()}
    expert_values = {r.name: r.value for r in per_expert.drain()}
    for name, p in experts.named_parameters():
        delta = p.detach().double() - before[name].double()
        torch.testing.assert_close(
            cast(torch.Tensor, whole_values[f"l2_norm/delta/{name}"]).squeeze(),
            delta.norm(),
            check_dtype=False,
        )
        for index, row in enumerate(delta):
            key = f"l2_norm/delta/{name}__expert_idx_{index}"
            torch.testing.assert_close(
                expert_values[key], row.norm(), check_dtype=False
            )


def test_invalid_monitor_segments_fail_before_optimizer_step() -> None:
    model = Parameters()
    optimizer = muon(model)
    with pytest.raises(ValueError, match="leading dimensions"):
        optimizer.request_metrics({model.weight: 5}, step=1)
    assert not optimizer.state
