"""Dispatcher monitoring and live auxiliary metrics (CPU)."""

from types import SimpleNamespace

import torch

from tests.unit_tests.test_sft_moe_input_mask import _moe
from tests.unit_tests.callbacks.trainer_stub import snapshot
from torchtitan.callbacks.metrics.reducers import ParallelReducer
from torchtitan.callbacks.sources.dispatcher_source import (
    DispatcherSource,
    MaxVioConfig,
)
from torchtitan.components.aux_loss import AuxLossTracker

from torchtitan.protocols.moe_monitoring import DispatchObservation
from torchtitan.protocols.batch import BatchMetadata


class _ObservedRouter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.moe = _moe()
        self.forward_calls = 0

    def forward(self, inputs, *, batch_metadata):
        self.forward_calls += 1
        return self.moe(inputs, batch_metadata=batch_metadata)


def _trainer(model):
    dims = SimpleNamespace(
        pp_enabled=False,
        cp_enabled=False,
        dp_enabled=False,
        dp_cp_enabled=False,
        ep_enabled=False,
    )
    tracker = AuxLossTracker([model], parallel_dims=dims, device=torch.device("cpu"))
    return SimpleNamespace(model_parts=[model], aux_loss=tracker, parallel_dims=dims)


def test_dispatcher_source_counts_all_six_training_forwards():
    model = _ObservedRouter()
    delegate = model.moe.experts

    class _MonitorSlot:
        dispatch_monitor = None

    class _ObservedExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.token_dispatcher = _MonitorSlot()

        def forward(self, inputs, scores, ids, counts):
            ids_TK = ids.reshape(-1, ids.shape[-1])
            histogram = torch.bincount(ids_TK.reshape(-1), minlength=counts.numel()).to(
                torch.int64
            )
            monitor = self.token_dispatcher.dispatch_monitor
            if monitor is not None:
                monitor(
                    DispatchObservation(
                        local_tokens_per_expert=histogram,
                        global_tokens_per_local_expert=histogram,
                        routed_input=inputs.reshape(-1, inputs.shape[-1]),
                        topk_expert_ids_TK=ids_TK,
                        requested_topk_scores=torch.ones_like(
                            ids_TK, dtype=torch.float32
                        ),
                        capacity_keep_mask=torch.ones_like(ids_TK, dtype=torch.bool),
                    )
                )
            return delegate(inputs, scores, ids, counts)

        def sync_combine(self):
            delegate.sync_combine()

    model.moe.experts = _ObservedExperts()
    trainer = _trainer(model)
    dims = trainer.parallel_dims
    dims.get_optional_mesh = lambda _name: None
    source = DispatcherSource(
        DispatcherSource.Config(
            max_vio=[
                MaxVioConfig(name="batch_avg", window="global", level="batch"),
                MaxVioConfig(name="batch_no_pad_avg", window="no_pad", level="batch"),
                MaxVioConfig(
                    name="batch_no_pad_no_prefix_avg",
                    window="no_pad_no_prefix",
                    level="batch",
                ),
                MaxVioConfig(
                    name="microbatch_avg", window="global", level="microbatch"
                ),
                MaxVioConfig(
                    name="microbatch_no_pad_avg", window="no_pad", level="microbatch"
                ),
                MaxVioConfig(
                    name="microbatch_no_pad_no_prefix_avg",
                    window="no_pad_no_prefix",
                    level="microbatch",
                ),
            ]
        )
    )
    source.reducer = ParallelReducer(parallel_dims=dims)
    source.fit_start(
        snapshot(
            SimpleNamespace(
                step=0,
                model_parts=[model],
                parallel_dims=dims,
                gradient_accumulation_steps=6,
                device=torch.device("cpu"),
            )
        )
    )
    state = snapshot(SimpleNamespace(step=1, parallel_dims=dims))
    source.active = True
    source.batch_start(state)
    batches = [
        (
            torch.full((1, 4, 2), float(index)),
            torch.tensor([[1, 3, 4, 2]]),
            torch.ones(1, 4, dtype=torch.bool),
        )
        for index in range(6)
    ]
    try:
        for inputs, ids, mask in batches:
            metadata = BatchMetadata(token_mask=mask)
            model(inputs, batch_metadata=metadata).sum().backward()

        source.after_optimizer_step(state)
        accum = source._accum["moe"]
        assert model.forward_calls == 6
        assert int(accum.cursor) == 6
        assert set(accum.sums) == {"global", "no_pad", "no_pad_no_prefix"}
        assert all(int(hist.sum()) == 24 for hist in accum.sums.values())
        assert set(accum.rows) == {"global", "no_pad", "no_pad_no_prefix"}
        for rows in accum.rows.values():
            assert rows.shape == (6, 2)
            assert torch.equal(rows.sum(-1), torch.full((6,), 4, dtype=torch.int64))
        assert int(accum.local.sum()) == 24
        assert int(accum.sums["global"].sum()) == 24
        torch.testing.assert_close(
            accum.drop,
            torch.tensor([24, 24, 24, 0, 24, 0], dtype=torch.float64),
        )
    finally:
        source.close()
