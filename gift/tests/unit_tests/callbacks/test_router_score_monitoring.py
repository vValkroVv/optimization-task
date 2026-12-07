import math
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from torchtitan.callbacks.base import ObserverState
from torchtitan.callbacks.metrics.reducers import (
    ParallelReducer,
    finalize_pending_reductions,
)
from torchtitan.callbacks.metrics.stats import apply_post_stats
from torchtitan.callbacks.sources.modelling_source import (
    ModellingSource,
    MoECaptureConfig,
    RouterOutput,
)
from torchtitan.callbacks.sources.moe_units import MoEMonitorUnit
from torchtitan.config.schema.callbacks.metrics.sample import (
    MetricConfig,
    MetricStepConfig,
    ReduceStageConfig,
    StatOpConfig,
)
from torchtitan.distributed import ParallelDims


def _pooled_stat(name):
    return MetricConfig(
        name=name,
        steps=[
            MetricStepConfig(
                kind="reduce", reduce=ReduceStageConfig(group="loss", op="mean")
            ),
            MetricStepConfig(kind="stat", stat=StatOpConfig(op=name)),
        ],
    )


def _check_router_scores(rank, rendezvous, cp_degree):
    world_size = 2 * cp_degree
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=f"file://{rendezvous}",
        timeout=timedelta(seconds=30),
    )
    try:
        dims = ParallelDims(
            dp_replicate=2,
            dp_shard=1,
            cp=cp_degree,
            tp=1,
            pp=1,
            ep=1,
            world_size=world_size,
        )
        dims.build_mesh()
        dp_rank = dims.get_mesh("batch").get_local_rank()
        cp_mesh = dims.get_optional_mesh("cp")
        cp_rank = cp_mesh.get_local_rank() if cp_mesh is not None else 0
        reducer = ParallelReducer(dims)
        source = ModellingSource(
            ModellingSource.Config(
                capture_forward=False,
                moe=MoECaptureConfig(
                    namespace="router",
                    token_metrics=[_pooled_stat("sum")],
                    score_metrics=[_pooled_stat("max"), _pooled_stat("min")],
                    per_expert_tokens=True,
                ),
            )
        )
        module = nn.Module()
        bias = torch.tensor([0.125, -0.125])
        module.register_buffer("expert_bias_E", bias)
        unit = MoEMonitorUnit(
            name="layer", module=module, router=nn.Identity(), experts=nn.Identity()
        )
        source._units = [unit]
        source.reducer = reducer
        source.active = True
        state = ObserverState(
            event=None,
            step=1,
            model_parts=(module,),
            parallel_dims=dims,
            device=torch.device("cpu"),
            config=None,
        )

        # All microbatches have four slots. DP 0 routes one token to expert 0
        # and three to expert 1. DP 1 routes all three valid tokens to expert 0.
        local_width = 4 // cp_degree
        positions = torch.arange(cp_rank * local_width, (cp_rank + 1) * local_width)
        microbatches = ((1, 0), (3, 1)) if dp_rank == 0 else ((2, 0), (1, 0))
        for num_valid, expert in microbatches:
            mask = (positions < num_valid).unsqueeze(0)
            scores = torch.zeros(1, local_width, 2)
            scores[..., expert] = 1.0
            scores.masked_fill_(~mask.unsqueeze(-1), 99.0)
            ids = torch.full((1, local_width, 1), expert).masked_fill(
                ~mask.unsqueeze(-1), 8
            )
            source._accumulate_router(
                unit, 2, RouterOutput(scores[..., :1], ids, scores, scores), mask
            )

        source.batch_end(state)
        records = apply_post_stats(finalize_pending_reductions(source.drain(), reducer))
        values = {record.name: record.value for record in records}
        fraction = torch.tensor([4.0, 3.0]) / 7
        expected_scores = fraction + bias
        expected = {
            "scores_per_expert/max": expected_scores.max(),
            "scores_per_expert/min": expected_scores.min(),
            "tokens_per_expert/sum": torch.tensor(3.5),
            "tokens_per_expert/expert_0": fraction[0],
            "tokens_per_expert/expert_1": fraction[1],
            "tokens_out_of_range": torch.tensor(0.0),
            "load_balance": 2 * (fraction * expected_scores).sum(),
            "h_utilization_norm": -(expected_scores * expected_scores.log()).sum()
            / math.log(2),
        }
        for name, value in expected.items():
            torch.testing.assert_close(values[f"router/layer/{name}"], value)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("cp_degree", [1, 2], ids=["cp1", "cp2"])
def test_router_scores_weight_valid_tokens_across_microbatches_and_dp(
    tmp_path, cp_degree
):
    mp.spawn(
        _check_router_scores,
        args=(str(tmp_path / "rendezvous"), cp_degree),
        nprocs=2 * cp_degree,
        join=True,
    )
