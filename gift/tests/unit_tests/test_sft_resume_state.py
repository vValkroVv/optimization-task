"""Exception-safe SFT validation preserves borrowed training state."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.loss import ChunkedCELoss, CrossEntropyLoss
from torchtitan.components.sft_state import preserve_sft_validation_state
from torchtitan.distributed import ParallelDims
from torchtitan.models.common import Linear
from torchtitan.models.common.moe import GroupedExperts, MoE, TokenChoiceTopKRouter
from torchtitan.models.common.regularization import declare_aux_loss


@pytest.fixture(autouse=True)
def preserve_test_rng():
    with torch.random.fork_rng(devices=[]):
        yield


def _dims(world=1):
    return ParallelDims(
        dp_replicate=1, dp_shard=world, cp=1, tp=1, pp=1, ep=1, world_size=world
    )


@pytest.mark.parametrize("fails", [False, True])
def test_validation_restores_nonzero_counters_flags_and_loss_objects(fails):
    moe = MoE(
        MoE.Config(
            experts=GroupedExperts.Config(dim=4, hidden_dim=8, num_experts=2),
            router=TokenChoiceTopKRouter.Config(
                gate=Linear.Config(in_features=4, out_features=2)
            ),
        )
    )
    model = nn.Sequential(moe, nn.Identity())
    model.train()
    moe.router.eval()
    moe.tokens_per_expert_E.copy_(torch.tensor([17.0, 23.0]))
    counter = moe.tokens_per_expert_E
    flags = [module.training for module in model.modules()]
    tracker = AuxLossTracker([model], parallel_dims=_dims(), device=torch.device("cpu"))
    aux = tracker._states[0]
    aux.totals.fill_(2.5)
    execution_scale = aux.execution_scale
    execution_scale.fill_(0.73)
    mask = torch.tensor([[True, False]])
    group = object()
    moe.router_z_loss_mask = mask
    moe.router_z_loss_group = group
    loss = CrossEntropyLoss(CrossEntropyLoss.Config())
    loss.execution_scale = 0.375
    output = loss(
        torch.tensor([[[1.0, 2.0]]]),
        torch.tensor([[1]]),
    )
    calls, outputs, committed = loss._calls, loss._call_outputs, loss._committed_calls
    with (
        pytest.raises(RuntimeError, match="validation failure")
        if fails
        else nullcontext()
    ):
        with preserve_sft_validation_state([model], loss, aux_loss=tracker):
            model.eval()
            loss.execution_scale = 7.0
            counter.add_(100)
            execution_scale.zero_()
            aux.execution_scale.zero_()
            moe.aux_loss_scale_router_z_loss = torch.tensor(9.0)
            moe.router_z_loss_mask = None
            moe.router_z_loss_group = None
            loss(
                torch.tensor([[[3.0, 2.0]]]),
                torch.tensor([[0]]),
            )
            if fails:
                raise RuntimeError("validation failure")
    assert moe.tokens_per_expert_E is counter
    torch.testing.assert_close(counter, torch.tensor([17.0, 23.0]), rtol=0, atol=0)
    assert [module.training for module in model.modules()] == flags
    assert loss.execution_scale == 0.375
    assert loss._calls is calls and loss._call_outputs is outputs
    assert loss._committed_calls == committed and outputs[0]() is output
    assert moe.aux_loss_scale_router_z_loss is execution_scale
    torch.testing.assert_close(execution_scale, torch.tensor(0.73), rtol=0, atol=0)
    assert moe.router_z_loss_mask is mask and moe.router_z_loss_group is group
    torch.testing.assert_close(aux.execution_scale, torch.tensor(0.73), rtol=0, atol=0)
    torch.testing.assert_close(
        aux.totals, torch.full_like(aux.totals, 2.5), rtol=0, atol=0
    )


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("lazy_tracker", [False, True])
def test_validation_restores_aux_wiring_trunk_and_loss_bindings(fails, lazy_tracker):
    model = nn.Sequential(nn.Linear(2, 2), nn.Identity())
    trunk = model[1]
    declare_aux_loss(trunk, "final_hidden_z_loss", "hidden_z_loss", "router_z_loss")
    loss = ChunkedCELoss(ChunkedCELoss.Config(num_chunks=1))
    loss.set_lm_head(model[0])
    tracker = AuxLossTracker(
        [model], parallel_dims=_dims(), device=torch.device("cpu"), loss_fn=loss
    )
    state = tracker._states[0]
    scales = [
        state.execution_scale,
        state.totals,
    ]
    for index, tensor in enumerate(scales):
        tensor.fill_(index + 0.25)
    expected_values = [tensor.clone() for tensor in scales]
    totals = trunk.aux_loss_totals
    total_bindings = totals.copy()
    scale_bindings = {
        name: value
        for name, value in vars(trunk).items()
        if name.startswith("aux_loss_scale")
    }
    tracker.set_target_counts(torch.tensor([2, 3]))
    counts = trunk.pre_shift_target_counts
    pending = torch.tensor(0.75, requires_grad=True)
    trunk.final_hidden_z_loss_value = pending
    provider = loss._final_hidden_z_loss_provider
    loss._in_metadata_probe = True
    validator = SimpleNamespace(
        aux_loss=None if lazy_tracker else tracker, _builtin_loss=loss
    )
    with (
        pytest.raises(RuntimeError, match="validation failure")
        if fails
        else nullcontext()
    ):
        with preserve_sft_validation_state(
            [model], loss, aux_loss=tracker, validator=validator
        ):
            assert loss._in_metadata_probe
            tracker.begin_step()
            tracker.set_execution_scale(1.0)
            for tensor in scales:
                tensor.add_(11)
            validator.aux_loss = AuxLossTracker(
                [model], parallel_dims=_dims(), device=torch.device("cpu"), loss_fn=loss
            )
            validator.aux_loss.set_target_counts(torch.tensor([9]))
            trunk.final_hidden_z_loss_value = None
            trunk.router_z_loss_mask = torch.ones(1, dtype=torch.bool)
            loss.set_lm_head(nn.Identity())
            loss._in_metadata_probe = False
            if fails:
                raise RuntimeError("validation failure")
    assert validator.aux_loss is (None if lazy_tracker else tracker)
    assert (
        trunk.pre_shift_target_counts is counts
        and trunk.final_hidden_z_loss_value is pending
    )
    assert not hasattr(trunk, "router_z_loss_mask")
    assert trunk.aux_loss_totals is totals
    assert totals.keys() == total_bindings.keys()
    for name, value in total_bindings.items():
        assert totals[name] is value
    for name, value in scale_bindings.items():
        assert getattr(trunk, name) is value
    for value, expected in zip(scales, expected_values):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    assert loss._final_hidden_z_loss_provider is provider
    assert loss.lm_head is model[0]
    assert loss._in_metadata_probe
