"""Compare published training metrics for the same batch at CP=1 and CP=2."""

import warnings
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import yaml
from torch import nn
from torch.distributed.fsdp import fully_shard

from tests.unit_tests.test_trainer_token_count import _build_trainer
from torchtitan.callbacks.base import Event
from torchtitan.callbacks.builtin.monitoring import MonitoringCallback
from torchtitan.callbacks.manager import CallbackManager
from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.loss import CrossEntropyLoss, IGNORE_INDEX
from torchtitan.config import CPConfig, ParallelismConfig
from torchtitan.config.decode import decode
from torchtitan.config.moe import TokenDropConfig
from torchtitan.distributed import ParallelDims
from torchtitan.distributed.backends.fsdp2 import FSDP2Backend
from torchtitan.models.common.attention import AttentionMaskKind, MaskType
from torchtitan.models.common.moe import (
    GroupedExperts,
    LocalTokenDispatcher,
    MoE,
    TokenChoiceTopKRouter,
)
from torchtitan.models.common.moe.experts.swiglu import fused_swiglu
from torchtitan.models.common.moe.load_balance import register_moe_load_balancing_hook
from torchtitan.models.common.nn_modules import Linear
from torchtitan.protocols.batch import SequenceShard


_NUM_EXPERTS = 3
_DISPATCHER = "moe/token_dispatcher/moe/"
_BALANCING = "moe/expert_balancing/moe/"
_PRESET = (
    Path(__file__).resolve().parents[3] / "configs/presets/callbacks/monitored.yaml"
)

pytestmark = pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")


@dataclass(slots=True)
class _Step:
    loss: torch.Tensor
    grads: dict[str, torch.Tensor]
    updates: dict[str, torch.Tensor]
    expert_bias_delta: torch.Tensor
    metrics: dict[str, float]
    layouts: list[tuple[torch.Tensor, torch.Tensor, SequenceShard | None]]
    routes: list[torch.Tensor]


class _TokenModel(nn.Module):
    """Keep the computation token-local while exercising real routing and dispatch."""

    _num_mtp_heads = 0
    _needs_token_labels_mask = True
    attention_config = SimpleNamespace(
        mask_type=MaskType.CAUSAL, attention_mask_kind=AttentionMaskKind.NONE
    )

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.proj = nn.Linear(8, 8)
        self.moe = MoE.Config(
            experts=GroupedExperts.Config(
                dim=8,
                hidden_dim=12,
                num_experts=_NUM_EXPERTS,
                swiglu_limit=0.25,
                token_dispatcher=LocalTokenDispatcher.Config(
                    token_drop=TokenDropConfig(
                        strategy="fixed_capacity", expert_capacity_tokens=64
                    )
                ),
            ),
            router=TokenChoiceTopKRouter.Config(
                gate=Linear.Config(in_features=8, out_features=_NUM_EXPERTS),
                top_k=2,
            ),
            load_balance_coeff=0.01,
            router_aux_loss_coef=0.0,
            router_z_loss_coef=0.0,
        ).build()
        self.head = nn.Linear(8, 16)
        self.layouts = []
        with torch.no_grad():
            for param in self.moe.parameters():
                param.uniform_(-0.4, 0.4)
            self.moe.expert_bias_E.copy_(torch.tensor([0.03, -0.02, -0.01]))

    def forward(self, tokens, *, batch_metadata, attention_masks=None):
        self.layouts.append(
            (tokens.clone(), batch_metadata.token_mask, batch_metadata.sequence_shard)
        )
        value = self.proj(self.embed(tokens))
        value = value + self.moe(value, batch_metadata=batch_metadata)
        return self.head(value).clone()


def _expert_compute(self, inputs, counts):
    """CPU fp32 reference for the grouped GEMMs, preserving the real SwiGLU."""
    w13, w2 = self._local_expert_weights()
    chunks = inputs.split(counts.tolist())
    hidden = torch.cat(
        [F.linear(chunk, weight) for chunk, weight in zip(chunks, w13, strict=True)]
    )
    clips = self._clip_counts()
    hidden = fused_swiglu(hidden, swiglu_limit=self.swiglu_limit, clip_counts=clips)
    if clips is not None:
        clips[2].add_(hidden.numel())
    return torch.cat(
        [
            F.linear(chunk, weight)
            for chunk, weight in zip(hidden.split(counts.tolist()), w2, strict=True)
        ]
    )


def _batches():
    # Distinct populations and widths make a mean of rank or capture means wrong.
    for index, (width, lengths) in enumerate(((5, (4,)), (7, (6,)), (4, (3, 1)))):
        positions = torch.arange(width).unsqueeze(0)
        physical = positions < torch.tensor(lengths).unsqueeze(1)
        rows = torch.arange(len(lengths)).unsqueeze(1)
        tokens = (positions + 3 * index + 2 * rows + 1).masked_fill(~physical, 0)
        supervised = physical & (positions % 3 != 0)
        labels = (tokens + 3).masked_fill(~supervised, IGNORE_INDEX)
        yield (
            {
                "input": tokens,
                "token_mask": physical,
                "token_labels_mask": supervised,
                "pre_shift_target_counts": supervised.sum(-1),
            },
            labels,
        )


def _monitoring_config():
    raw = yaml.safe_load(_PRESET.read_text())["callbacks"]["monitoring"]
    sources = raw["sources"]
    raw["sources"] = {
        key: sources[key] for key in ("modelling", "optimizer", "dispatcher")
    }
    raw["log_interval"] = 1
    sources["modelling"]["capture_swiglu_clips"] = True
    for name, pipeline in (
        ("p99", [{"op": "quantile", "q": 0.99}]),
        # Cross-entropy logit gradients sum to zero. Their signed Gini divides
        # by the rounding error, which depends on the GEMM batch shape.
        ("abs_gini", [{"op": "abs"}, {"op": "gini"}]),
        ("min_median_ratio", [{"op": "min_median_ratio"}]),
    ):
        sources["modelling"]["metrics"].append(
            {
                "name": name,
                "pipeline": pipeline,
                "reduce": {"group": "loss", "op": "mean"},
            }
        )
    return decode(MonitoringCallback.Config, raw)


def _run_step(dims, *, monitoring) -> _Step:
    torch.manual_seed(42)
    model = _TokenModel()
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    routes = []
    model.moe.router.register_forward_hook(
        lambda _module, _args, outputs: routes.append(outputs[1].detach().clone())
    )
    if dims.cp_enabled:
        fully_shard(model, mesh=dims.get_mesh("fsdp"))
        model.set_gradient_divide_factor(1.0)
        model.set_force_sum_reduction_for_comms(True)

    trainer = _build_trainer(sft_mode=True)
    trainer.parallel_dims = dims
    trainer.model_parts = [model]
    batches = list(_batches())
    trainer.gradient_accumulation_steps = len(batches)
    trainer._batch_pad_token_id = 0
    trainer.train_context = nullcontext
    trainer.config.training.max_norm = float("inf")
    trainer.config.parallelism = ParallelismConfig(
        full_dtensor=False,
        context_parallel=CPConfig(degree=dims.cp),
    )
    trainer.loss_fn = CrossEntropyLoss.Config().build()
    trainer.aux_loss = AuxLossTracker(
        [model], parallel_dims=dims, device=trainer.device, loss_fn=trainer.loss_fn
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05, eps=1e-4)
    register_moe_load_balancing_hook(optimizer, [model], dims)
    bias_before = model.moe.expert_bias_E.clone()
    trainer.optimizers = SimpleNamespace(
        optimizers=(optimizer,), zero_grad=optimizer.zero_grad, step=optimizer.step
    )
    trainer.checkpointer.last_saved_path = None
    published = {}
    trainer.metrics_processor.log_extra_metrics = (
        lambda _step, metrics: published.update(metrics)
    )
    trainer.callbacks = CallbackManager(
        {
            "telemetry": MonitoringCallback.Config(sources={}),
            "activations": _monitoring_config(),
        }
        if monitoring
        else {},
        model_parts=[model],
        sharding_backend=FSDP2Backend(),
    )

    def full(tensor):
        tensor = tensor.detach()
        return tensor.full_tensor() if dims.cp_enabled else tensor.clone()

    try:
        trainer.callbacks.emit(Event.fit_start, trainer)
        # A full backward hook fires from grad_outputs when inputs are token IDs.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Full backward hook is firing")
            trainer.train_step(iter(batches))
        loss = trainer.loss_fn.components()["loss_ce"]
        if dims.cp_enabled:
            loss = loss.clone()
            dist.all_reduce(loss, group=dims.get_mesh("cp").get_group())
        grads = {name: full(p.grad) for name, p in model.named_parameters()}
        updates = {
            name: full(p) - initial[name] for name, p in model.named_parameters()
        }
        assert any(torch.count_nonzero(update) for update in updates.values())
        expert_bias_delta = model.moe.expert_bias_E - bias_before
        assert torch.count_nonzero(expert_bias_delta)
        return _Step(
            loss, grads, updates, expert_bias_delta, published, model.layouts, routes
        )
    finally:
        trainer.callbacks.close()


def _local_dispatch_metrics(metrics, reference_routes, layouts, rank):
    counts = torch.zeros(_NUM_EXPERTS, dtype=torch.int64)
    for (data, _), routes, (tokens, mask, shard) in zip(
        _batches(), reference_routes, layouts, strict=True
    ):
        width = data["input"].numel()
        padding = width % 2
        indices = torch.arange(width + padding).chunk(2)[rank]
        assert shard.valid_length == indices.numel() - padding * rank
        expected_tokens = F.pad(data["input"].reshape(1, -1), (0, padding))[:, indices]
        expected_mask = F.pad(data["token_mask"].reshape(1, -1), (0, padding))[
            :, indices
        ]
        torch.testing.assert_close(tokens, expected_tokens)
        torch.testing.assert_close(mask, expected_mask)
        assert 2 * mask.sum() != data["token_mask"].sum()
        positions = indices[expected_mask.flatten()]
        counts += (
            routes.flatten(0, 1)[positions].flatten().bincount(minlength=_NUM_EXPERTS)
        )

    # At EP=1 both dispatcher vectors describe this rank's own dispatch.
    adjusted = dict(metrics)
    for vector in ("local_tokens_per_expert", "global_tokens_per_local_expert"):
        for stat in ("sum", "mean", "max", "min"):
            key = f"{_DISPATCHER}{vector}/{stat}"
            assert key in metrics
            adjusted[key] = getattr(counts.double(), stat)().item()
    return adjusted


def _assert_metrics_close(actual, expected):
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(
            actual[name],
            expected[name],
            rtol=3e-5,
            atol=2e-6,
            equal_nan=True,
            msg=lambda detail: f"{name}: {detail}",
        )


def _worker(rank, rendezvous, check_updates):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        cp = ParallelDims(
            dp_replicate=1, dp_shard=1, cp=2, tp=1, pp=1, ep=1, world_size=2
        )
        with patch("torchtitan.distributed.parallel_dims.device_type", "cpu"):
            cp.build_mesh()
        single = SimpleNamespace(
            cp=1,
            cp_enabled=False,
            dp_enabled=False,
            pp_enabled=False,
            ep_enabled=False,
            tp_enabled=False,
            dp_cp_enabled=False,
            full_dtensor=False,
            get_optional_mesh=lambda _axis: None,
        )
        with patch.object(GroupedExperts, "_experts_forward", _expert_compute):
            baseline = _run_step(single, monitoring=True)
            sharded = _run_step(cp, monitoring=True)
            if check_updates:
                for dims, monitored in ((single, baseline), (cp, sharded)):
                    unmonitored = _run_step(dims, monitoring=False)
                    assert not unmonitored.metrics
                    torch.testing.assert_close(
                        monitored.loss, unmonitored.loss, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        monitored.expert_bias_delta,
                        unmonitored.expert_bias_delta,
                        rtol=0,
                        atol=0,
                    )
                    # Full backward hooks may reorder FP32 gradient additions
                    # where the router and the experts share an input.
                    torch.testing.assert_close(
                        monitored.grads, unmonitored.grads, rtol=2e-6, atol=1e-8
                    )
                    torch.testing.assert_close(
                        monitored.updates, unmonitored.updates, rtol=2e-6, atol=1e-8
                    )
            else:
                expected = baseline.metrics
                assert f"{_BALANCING}scores_per_expert/max" in expected
                assert expected[f"{_DISPATCHER}routed_tokens"] == 28
                assert expected[f"{_DISPATCHER}token_drop/requested_assignments"] == 28
                assert "activations_kurtosis/proj_output.0" in expected
                assert "activations_gradients_l2norm/proj_grad_input.0" in expected
                for name in ("p99", "abs_gini", "min_median_ratio"):
                    assert f"activations_{name}/proj_output.0" in expected
                    assert f"activations_gradients_{name}/proj_grad_input.0" in expected
                assert "l2_norm/grad/proj.weight" in expected
                assert expected["swiglu_clip/moe.experts/w1_count"] > 0
                _assert_metrics_close(
                    sharded.metrics,
                    _local_dispatch_metrics(
                        expected, baseline.routes, sharded.layouts, rank
                    ),
                )
                torch.testing.assert_close(
                    sharded.loss, baseline.loss, rtol=3e-5, atol=2e-6
                )
                torch.testing.assert_close(
                    sharded.expert_bias_delta,
                    baseline.expert_bias_delta,
                    rtol=0,
                    atol=0,
                )
    finally:
        dist.destroy_process_group()


def test_published_monitoring_matches_cp1(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "c10d"), False), nprocs=2)


def test_monitoring_preserves_training_step(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / "c10d"), True), nprocs=2)
