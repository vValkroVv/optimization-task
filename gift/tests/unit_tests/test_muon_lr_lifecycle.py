"""Muon against the repo's real LR scheduler, over the steps where lr is degenerate.

Standard decoupled weight decay follows the current learning rate. These tests cover
two early lifecycle cases:

* the zero-lr materializing step DCP runs before any scheduler exists, and
* the first real training step, if warmup started the learning rate at zero.

The second turns out not to exist in this repo, which is worth pinning down rather
than assuming either way: ``linear_warmup_stable_decay`` computes its factor as
``(current_step + 1) / warmup_steps``, so the first training step runs at
``base_lr / warmup_steps`` -- small, never zero. Muon therefore never has to tell a
warmup step apart from DCP's materializing step, because only the latter has lr 0.

The optimizer also works before a scheduler exists, and preserves scheduler metadata
through checkpoint round trips.
"""

from typing import Any

import pytest
import torch
import torch.nn as nn

from torchtitan.components.lr_scheduler import LRSchedulersContainer
from torchtitan.components.muon import Muon, MuonOptimizersContainer, MuonSelection


class _TinyModel(nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.attention = nn.Module()
        self.attention.wq = nn.Linear(dim, dim, bias=False)
        self.attention.wo = nn.Linear(dim, dim, bias=False)
        self.attention_norm = nn.LayerNorm(dim)


def _container(**config_kwargs: Any) -> tuple[_TinyModel, MuonOptimizersContainer]:
    model = _TinyModel()
    container = MuonOptimizersContainer(
        MuonOptimizersContainer.Config(lr=1e-2, weight_decay=0.1, **config_kwargs),
        model_parts=[model],
    )
    return model, container


def _sched(
    container: MuonOptimizersContainer, warmup_steps: int = 4, total_steps: int = 20
) -> LRSchedulersContainer:
    return LRSchedulersContainer.Config(
        warmup_steps=warmup_steps, total_steps=total_steps
    ).build(optimizers=container, training_steps=total_steps)


def _set_grads(model: torch.nn.Module, scale: float = 1.0) -> None:
    torch.manual_seed(0)
    for p in model.parameters():
        p.grad = torch.randn_like(p) * scale


class TestWarmupFromZero:
    def test_initial_lr_is_the_base_lr_not_the_warmup_lr(self) -> None:
        _, container = _container()
        _sched(container)
        for opt in container.optimizers:
            for group in opt.param_groups:
                assert group["initial_lr"] == pytest.approx(1e-2)

    def test_warmup_does_not_start_at_zero(self) -> None:
        # The premise worth checking rather than assuming: this scheduler's first
        # factor is 1/warmup_steps, not 0. So no real training step ever collides
        # with the "lr == 0 means DCP is materializing state" reading.
        model, container = _container()
        _sched(container, warmup_steps=4)
        lr = container.optimizers[0].param_groups[0]["lr"]
        assert lr == pytest.approx(1e-2 / 4)
        assert lr > 0.0

        before = [p.detach().clone() for p in model.parameters()]
        _set_grads(model)
        container.step()
        assert any(
            not torch.equal(p.detach(), b) for p, b in zip(model.parameters(), before)
        ), "the first warmup step did nothing"

    def test_lr_climbs_across_warmup(self) -> None:
        model, container = _container()
        sched = _sched(container, warmup_steps=4)
        seen = []
        for _ in range(5):
            seen.append(container.optimizers[0].param_groups[0]["lr"])
            _set_grads(model)
            container.step()
            sched.step()
        assert seen == sorted(seen), seen
        assert seen[-1] == pytest.approx(1e-2)

    def test_weight_decay_scales_with_the_warmup_ramp(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Standard AdamW decay is lr * weight_decay, so it follows the warmup ramp.
        model, container = _container()
        sched = _sched(container, warmup_steps=4)
        opt = container.optimizers[0]

        seen = []
        real = Muon._apply_update

        def spy(
            self: Muon,
            param: torch.Tensor,
            update: torch.Tensor,
            *,
            lr: float,
            weight_decay: float,
            cautious: bool,
        ) -> None:
            # `lr` here is not group["lr"] -- the AdamW branch passes a
            # bias-corrected step size -- so the decay is checked against the group.
            seen.append(weight_decay)
            return real(
                self,
                param,
                update,
                lr=lr,
                weight_decay=weight_decay,
                cautious=cautious,
            )

        monkeypatch.setattr(Muon, "_apply_update", spy)
        for _ in range(3):
            group_lr = opt.param_groups[0]["lr"]
            seen.clear()
            _set_grads(model)
            container.step()
            expected = 0.1 * group_lr
            assert seen, "no parameter was updated"
            for wd in seen:
                assert wd == pytest.approx(expected, rel=1e-6), (
                    f"decay {wd} at lr {group_lr} should be {expected}"
                )
            sched.step()

    def test_decay_without_scheduler_matches_adamw(self) -> None:
        # Standard decoupled decay depends on current lr, requiring no scheduler.
        p = nn.Parameter(torch.randn(8, 8))
        before = p.detach().clone()
        p.grad = torch.zeros_like(p)
        opt = Muon(
            [p], fqns=["attention.wq.weight"], selection=MuonSelection(), lr=1e-2
        )
        assert "initial_lr" not in opt.param_groups[0]
        opt.step()
        torch.testing.assert_close(p, before * (1 - 1e-2 * 0.1))

    def test_missing_initial_lr_at_zero_lr_is_allowed(self) -> None:
        # This is DCP's materializing step, which runs before any scheduler exists.
        p = nn.Parameter(torch.randn(8, 8))
        p.grad = torch.zeros(8, 8)
        opt = Muon([p], fqns=["attention.wq.weight"], selection=MuonSelection(), lr=0.0)
        before = p.detach().clone()
        opt.step()
        assert torch.equal(p.detach(), before)
        assert opt.state[p], "the materializing step did not create optimizer state"


class TestSchedulerResume:
    def test_initial_lr_survives_a_scheduler_round_trip(self) -> None:
        # Scheduler base learning rates must survive resume even though standard
        # AdamW decay uses the current LR and needs no initial_lr itself.
        model, container = _container()
        sched = _sched(container)
        for _ in range(3):
            _set_grads(model)
            container.step()
            sched.step()
        state = sched.state_dict()

        _, container2 = _container()
        sched2 = _sched(container2)
        sched2.load_state_dict(state)
        for opt in container2.optimizers:
            for group in opt.param_groups:
                assert group["initial_lr"] == pytest.approx(1e-2)
        # base_lrs, which is where initial_lr comes from, is part of the scheduler
        # state and must survive the round trip intact.
        assert state["base_lrs"] == [pytest.approx(1e-2)]


@pytest.mark.parametrize("adam_fallback", [False, True])
def test_zero_gradient_decay_matches_torch_adamw_during_lr_changes(
    adam_fallback: bool,
) -> None:
    from torchtitan.components.muon.contract import collect_optim_plan
    from torchtitan.protocols.optim import (
        DeclarativeOptimSpec,
        MatrixSplitOptions,
        OptimParamSpec,
    )

    class Weight(nn.Module, DeclarativeOptimSpec):
        optim_policies = (
            OptimParamSpec("weight", "adam" if adam_fallback else "muon"),
        )

        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([[1.0, -2.0], [3.0, -4.0]]))

    model = Weight()
    parameter = model.weight
    reference = nn.Parameter(parameter.detach().clone())
    plan = collect_optim_plan(model, options=MatrixSplitOptions())
    actual = Muon(
        [parameter],
        fqns=["weight"],
        selection=plan,
        lr=8e-4,
        weight_decay=0.1,
        route=False,
    )
    adam = torch.optim.AdamW([reference], lr=8e-4, weight_decay=0.1)
    for lr in [0.0, 2e-4, 4e-4, 8e-4]:
        actual.param_groups[0]["lr"] = adam.param_groups[0]["lr"] = lr
        parameter.grad = torch.zeros_like(parameter)
        reference.grad = torch.zeros_like(reference)
        actual.step()
        adam.step()
        torch.testing.assert_close(parameter, reference, rtol=0, atol=0)
