"""Router-norm projection, wire dtype, diagnostics, and rejected configs.

These are the parity features from llm-foundry plus the two performance knobs. They are
tested on a single process where possible; the wire dtype only means anything under
routing, so that one spawns gloo ranks.
"""

import logging
import math
import os
from collections.abc import Mapping
from multiprocessing.queues import Queue
from typing import Any, Literal, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.unit_tests.muon_distributed_test_utils import (
    file_rendezvous,
    init_process_group,
    spawn_with_timeout,
)
from torchtitan.components.muon import Muon, MuonSelection


def _build(
    fqns_shapes: Mapping[str, tuple[int, ...]], **kwargs: Any
) -> tuple[list[torch.nn.Parameter], list[str], Muon]:
    torch.manual_seed(0)
    params, fqns = [], []
    for fqn, shape in fqns_shapes.items():
        p = torch.nn.Parameter(torch.randn(*shape))
        p.grad = torch.randn(*shape)
        params.append(p)
        fqns.append(fqn)
    opt = Muon(params, fqns=fqns, selection=MuonSelection(), lr=1e-2, **kwargs)
    for group in opt.param_groups:
        group.setdefault("initial_lr", group["lr"])
    return params, fqns, opt


class TestRouterNormProjection:
    SHAPES = {
        "moe.router.gate.weight": (8, 32),  # 8 experts
        "feed_forward.w1.weight": (16, 32),
    }

    def test_router_norm_is_pinned(self) -> None:
        params, fqns, opt = _build(self.SHAPES, router_weight_norm_scale=1.0)
        opt.step()
        gate = params[fqns.index("moe.router.gate.weight")]
        # Units of sqrt(num_experts): 1.0 is the row-normalized init norm.
        assert float(torch.linalg.vector_norm(gate.detach())) == pytest.approx(
            math.sqrt(8), rel=1e-5
        )

    def test_scale_is_in_units_of_sqrt_num_experts(self) -> None:
        params, fqns, opt = _build(self.SHAPES, router_weight_norm_scale=2.0)
        opt.step()
        gate = params[fqns.index("moe.router.gate.weight")]
        assert float(torch.linalg.vector_norm(gate.detach())) == pytest.approx(
            2.0 * math.sqrt(8), rel=1e-5
        )

    def test_projection_holds_across_steps(self) -> None:
        params, fqns, opt = _build(self.SHAPES, router_weight_norm_scale=1.0)
        gate = params[fqns.index("moe.router.gate.weight")]
        for _ in range(3):
            for p in params:
                p.grad = torch.randn_like(p)
            opt.step()
            assert float(torch.linalg.vector_norm(gate.detach())) == pytest.approx(
                math.sqrt(8), rel=1e-5
            )

    def test_non_router_params_are_untouched(self) -> None:
        params, fqns, opt = _build(self.SHAPES, router_weight_norm_scale=1.0)
        w1 = params[fqns.index("feed_forward.w1.weight")]
        before = float(torch.linalg.vector_norm(w1.detach()))
        opt.step()
        assert float(torch.linalg.vector_norm(w1.detach())) != pytest.approx(
            before, rel=1e-9
        )

    def test_off_by_default(self) -> None:
        params, fqns, opt = _build(self.SHAPES)
        gate = params[fqns.index("moe.router.gate.weight")]
        opt.step()
        assert float(torch.linalg.vector_norm(gate.detach())) != pytest.approx(
            math.sqrt(8), rel=1e-3
        )

    def test_negative_scale_rejected(self) -> None:
        with pytest.raises(ValueError, match="router_weight_norm_scale"):
            _build(self.SHAPES, router_weight_norm_scale=-1.0)


class TestDiagnostics:
    SHAPES = {"attention.wq.weight": (16, 16), "attention_norm.weight": (16,)}

    def test_diagnostics_emit_expected_fields(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        params, _, opt = _build(self.SHAPES, diag_log_every=1)
        with caplog.at_level(logging.INFO):
            opt.step()
        lines = [r.message for r in caplog.records if "Muon diag" in r.message]
        assert lines, "no diagnostic lines emitted"
        assert any("update_rms=" in line for line in lines)
        assert any("ortho_ratio=" in line for line in lines)

    def test_ortho_ratio_is_near_one_for_full_rank_momentum(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(16, 16))
        p.grad = torch.randn(16, 16)
        opt = Muon(
            [p],
            fqns=["attention.wq.weight"],
            selection=MuonSelection(),
            lr=1e-2,
            diag_log_every=1,
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        with caplog.at_level(logging.INFO):
            opt.step()
        line = next(r.message for r in caplog.records if "ortho_ratio=" in r.message)
        ratio = float(line.split("ortho_ratio=")[1].split()[0])
        assert 0.5 < ratio <= 1.2, ratio

    def test_off_by_default(self, caplog: pytest.LogCaptureFixture) -> None:
        params, _, opt = _build(self.SHAPES)
        with caplog.at_level(logging.INFO):
            opt.step()
        assert not [r for r in caplog.records if "Muon diag" in r.message]

    def test_log_budget_is_respected(self, caplog: pytest.LogCaptureFixture) -> None:
        params, _, opt = _build(self.SHAPES, diag_log_every=1, diag_max_logs=2)
        with caplog.at_level(logging.INFO):
            for _ in range(5):
                for p in params:
                    p.grad = torch.randn_like(p)
                opt.step()
        steps = {
            r.message.split("step=")[1].split("]")[0]
            for r in caplog.records
            if "Muon diag" in r.message
        }
        assert len(steps) == 2, steps

    def test_nonfinite_grads_are_repaired_before_the_ema(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A non-finite gradient is replaced with the first moment *before* the EMA
        # ingests it, so momentum stays finite. Input repairs still emit a warning;
        # the update tripwire covers failures after orthogonalization separately.
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(8, 8))
        p.grad = torch.full((8, 8), float("nan"))
        opt = Muon(
            [p],
            fqns=["attention.wq.weight"],
            selection=MuonSelection(),
            lr=1e-2,
            diag_log_every=1,
            nonfinite_input_policy="repair",
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        with caplog.at_level(logging.INFO):
            opt.step()
        assert torch.isfinite(p.detach()).all(), "a NaN reached the weights"
        assert torch.isfinite(opt.state[p]["momentum"]).all(), "NaN entered the EMA"
        assert any("nonfinite gradient entries" in r.message for r in caplog.records)

    @staticmethod
    def _blow_up(
        monkeypatch: pytest.MonkeyPatch, **kwargs: Any
    ) -> tuple[torch.nn.Parameter, Muon]:
        """A Muon whose orthogonalization returns inf, ready to step."""
        import torchtitan.components.muon.muon as muon_mod

        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(8, 8))
        p.grad = torch.randn(8, 8)
        opt = Muon(
            [p],
            fqns=["attention.wq.weight"],
            selection=MuonSelection(),
            lr=1e-2,
            **kwargs,
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        monkeypatch.setattr(
            muon_mod, "orthogonalize", lambda G, **kw: torch.full_like(G, float("inf"))
        )
        return p, opt

    def test_nonfinite_update_is_zeroed_and_reported(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The always-on tripwire: if orthogonalization ever produced a non-finite
        # update, it must be zeroed before it reaches the weights and counted so the
        # next flush says so. Without the counter a survived blow-up leaves no trace.
        p, opt = self._blow_up(monkeypatch, diag_log_every=1, nonfinite_policy="zero")
        before = p.detach().clone()
        with caplog.at_level(logging.INFO):
            opt.step()

        assert torch.isfinite(p.detach()).all(), (
            "a non-finite update reached the weights"
        )
        assert any("non-finite" in r.message for r in caplog.records)
        # The FQN, not just a count: "something blew up" is not actionable.
        assert any("attention.wq.weight" in r.message for r in caplog.records)
        # Weight decay still applied, so the weights moved, but only by decay.
        assert not torch.equal(p.detach(), before)

    def test_nonfinite_update_raises_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The point of the change: zeroing keeps the weights clean but lets a run
        # train on through a numerical failure, and with diagnostics off by default
        # nothing ever read the counter. On a run that cannot be repeated, the
        # expensive outcome is silence.
        p, opt = self._blow_up(monkeypatch)
        assert opt.nonfinite_policy == "raise"
        with pytest.raises(RuntimeError, match=r"non-finite.*attention\.wq\.weight"):
            opt.step()
        # Even while raising, the tripwire must not let inf reach the weights.
        assert torch.isfinite(p.detach()).all()

    def test_nonfinite_policy_warn_logs_and_continues(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        p, opt = self._blow_up(monkeypatch, nonfinite_policy="warn")
        with caplog.at_level(logging.WARNING):
            opt.step()
            opt.step()
        assert torch.isfinite(p.detach()).all()
        assert sum("non-finite" in r.message for r in caplog.records) == 2

    def test_nonfinite_check_can_be_deferred_to_the_flush(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # nonfinite_check_every=0 trades immediacy for one fewer host sync per step;
        # the flush must then still catch it rather than dropping it.
        p, opt = self._blow_up(monkeypatch, nonfinite_check_every=0, diag_log_every=3)
        opt.step()  # step 1: not checked, not flushed
        opt.step()  # step 2: same
        with pytest.raises(RuntimeError, match="step 3"):
            opt.step()  # step 3: flush sweeps up all three steps' counts

    def test_adam_only_stage_checks_updates_on_flush(self) -> None:
        bias = torch.nn.Parameter(torch.ones(4))
        bias.grad = torch.zeros_like(bias)
        optimizer = Muon(
            [bias],
            fqns=["bias"],
            eps=0,
            nonfinite_check_every=0,
            diag_log_every=2,
        )
        optimizer.step()
        with pytest.raises(RuntimeError, match=r"step 2: 8 non-finite.*bias"):
            optimizer.step()

    def test_nonfinite_policy_is_validated(self) -> None:
        p = torch.nn.Parameter(torch.randn(4, 4))
        with pytest.raises(ValueError, match="nonfinite_policy"):
            Muon([p], fqns=["attention.wq.weight"], nonfinite_policy="explode")
        with pytest.raises(ValueError, match="nonfinite_check_every"):
            Muon([p], fqns=["attention.wq.weight"], nonfinite_check_every=-1)

    def test_tripwire_names_adamw_parameters_too(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A non-finite AdamW update is just as fatal, and the AdamW path shares
        # _apply_update, so the row index has to cover every FQN, not just Muon's.
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(8))
        p.grad = torch.full((8,), float("inf"))
        opt = Muon([p], fqns=["norm.weight"], selection=MuonSelection(), lr=1e-2)
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        # Inputs are repaired before the EMAs. Inject an invalid computed update
        # at the apply boundary so this checks the output tripwire specifically.
        original_apply = opt._apply_update

        def nonfinite_apply(
            param: torch.Tensor, update: torch.Tensor, **kwargs: Any
        ) -> None:
            update.fill_(float("nan"))
            return original_apply(param, update, **kwargs)

        monkeypatch.setattr(opt, "_apply_update", nonfinite_apply)
        p.grad = torch.randn(8)
        with pytest.raises(RuntimeError, match=r"norm\.weight"):
            opt.step()


class TestRejectedConfigurations:
    def test_step_refuses_to_be_compiled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The routed step issues collectives whose shapes come from a runtime schedule.
        params, _, opt = _build({"attention.wq.weight": (8, 8)})
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        with pytest.raises(RuntimeError, match="compile.components"):
            opt.step()

    def test_bad_wire_dtype_rejected(self) -> None:
        from torchtitan.components.muon import MuonOptimizersContainer

        with pytest.raises(ValueError, match="wire_dtype"):
            MuonOptimizersContainer.Config(
                wire_dtype=cast(Literal["float32", "bfloat16"], "float16")
            )


# --------------------------------------------------------------------------- #
# wire dtype (only meaningful under routing)
# --------------------------------------------------------------------------- #
WIRE_SHAPES = {"attention.wq.weight": (16, 8), "feed_forward.w1.weight": (12, 10)}


def _wire_worker(rank: int, world: int, rendezvous: str, queue: Queue) -> None:
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
        init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Shard, distribute_tensor

        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
        torch.manual_seed(0)
        weights = {n: torch.randn(*s) for n, s in WIRE_SHAPES.items()}
        grads = {n: torch.randn(*s) for n, s in WIRE_SHAPES.items()}

        def build(wire_dtype: torch.dtype) -> tuple[list[DTensor], Muon]:
            params: list[DTensor] = []
            fqns = []
            for n, w in weights.items():
                p = torch.nn.Parameter(distribute_tensor(w.clone(), mesh, [Shard(0)]))
                p.grad = distribute_tensor(grads[n].clone(), mesh, [Shard(0)])
                assert isinstance(p, DTensor)
                params.append(p)
                fqns.append(n)
            opt = Muon(
                params,
                fqns=fqns,
                selection=MuonSelection(),
                lr=1e-2,
                route=True,
                wire_dtype=wire_dtype,
            )
            for g in opt.param_groups:
                g.setdefault("initial_lr", g["lr"])
            return params, opt

        fp32_p, fp32_o = build(torch.float32)
        bf16_p, bf16_o = build(torch.bfloat16)
        fp32_o.step()
        bf16_o.step()

        result = {
            "routing_active": bf16_o.routing_active,
            "rel": [
                float(
                    (a.full_tensor().detach() - b.full_tensor().detach()).abs().max()
                    / a.full_tensor().detach().abs().max()
                )
                for a, b in zip(fp32_p, bf16_p)
            ],
        }
        if rank == 0:
            queue.put(result)
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"rank {rank}: {traceback.format_exc()}"})
        raise


def test_bf16_wire_dtype_is_close_but_not_identical() -> None:
    """bf16 on the wire halves the dominant traffic at a small numerical cost.

    Deliberately *not* asserted bitwise: this is a numerics change, which is exactly
    why it is off by default and why the routed-vs-reference gate assumes fp32.
    """
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(_wire_worker, args=(4, rendezvous, queue), nprocs=4)
    result = queue.get(timeout=60)
    if "error" in result:
        pytest.fail(result["error"])
    assert result["routing_active"]
    for rel in result["rel"]:
        assert rel < 1e-2, f"bf16 wire drifted too far: {rel:g}"
        assert rel > 0.0, "bf16 wire was bit-identical to fp32; the cast was skipped"


class TestCautiousWeightDecay:
    """Decay applies only where the parameter and its update agree in sign."""

    def _stepped(self, cautious: bool) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(8, 8))
        p.grad = torch.randn(8, 8)
        opt = Muon(
            [p],
            fqns=["attention.wq.weight"],
            selection=MuonSelection(),
            lr=1e-2,
            weight_decay=0.5,
            cautious_weight_decay=cautious,
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        before = p.detach().clone()
        opt.step()
        return before, p.detach().clone()

    def test_cautious_and_plain_decay_differ(self) -> None:
        _, plain = self._stepped(cautious=False)
        _, caut = self._stepped(cautious=True)
        assert not torch.allclose(plain, caut), "cautious decay had no effect"

    def test_cautious_shrinks_less_than_plain(self) -> None:
        # Plain decay shrinks every entry; cautious skips the entries where decay would
        # oppose the update, so the result cannot be uniformly smaller.
        before, plain = self._stepped(cautious=False)
        _, caut = self._stepped(cautious=True)
        assert float(caut.norm()) > float(plain.norm())

    def test_result_is_finite(self) -> None:
        _, caut = self._stepped(cautious=True)
        assert torch.isfinite(caut).all()
