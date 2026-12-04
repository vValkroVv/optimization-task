"""Regressions for bugs found by review, each of which shipped because nothing tested it.

Every test here corresponds to a specific defect that the existing suite could not have
caught. Two of them are worth calling out because they defeated the project's main
safety net:

- the per-group hyperparameter collapse was invisible to the routed-vs-reference bitwise
  gate, because *both* paths read the same wrong dict;
- the diagnostics reduction deadlocked only after the log budget ran out, so a short run
  looked fine.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from multiprocessing.queues import Queue
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DTensor

from tests.unit_tests.muon_distributed_test_utils import (
    file_rendezvous,
    init_process_group,
    spawn_with_timeout,
)
from torchtitan.components.muon import Muon, MuonSelection
from torchtitan.components.muon.items import HeadSplitSpec
from torchtitan.components.muon.routing import WaveTable


def _plain(shape: tuple[int, ...], seed: int = 0) -> torch.nn.Parameter:
    torch.manual_seed(seed)
    p = torch.nn.Parameter(torch.randn(*shape))
    p.grad = torch.randn(*shape)
    return p


class TestPerGroupHyperparameters:
    """Each param group's lr and weight decay must reach its own parameters.

    A single shared hyperparameter dict stepped every Muon parameter with the last
    group's values. `ParamGroupConfig` makes this reachable straight from YAML, and the
    bitwise routed-vs-reference gate cannot see it: both paths read the same dict.
    """

    def _two_groups(
        self, lr_a: float, lr_b: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(0)
        a = torch.nn.Parameter(torch.randn(8, 8))
        b = torch.nn.Parameter(torch.randn(8, 8))
        grad = torch.randn(8, 8)
        a.grad, b.grad = grad.clone(), grad.clone()
        opt = Muon(
            [
                {"params": [a], "lr": lr_a},
                {"params": [b], "lr": lr_b},
            ],
            fqns=["layer.a.weight", "layer.b.weight"],
            selection=MuonSelection(),
            lr=lr_a,
            weight_decay=0.0,
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        before_a, before_b = a.detach().clone(), b.detach().clone()
        opt.step()
        return (a.detach() - before_a), (b.detach() - before_b)

    def test_learning_rate_is_per_group(self) -> None:
        # Identical gradients and shapes, so the update magnitudes should differ by
        # exactly the lr ratio.
        da, db = self._two_groups(1e-2, 1e-4)
        ratio = float(da.abs().max() / db.abs().max())
        assert ratio == pytest.approx(100.0, rel=1e-3), (
            f"group lr ratio should be 100, got {ratio:.3g}"
        )

    def test_weight_decay_is_per_group(self) -> None:
        torch.manual_seed(0)
        a = torch.nn.Parameter(torch.ones(8, 8))
        b = torch.nn.Parameter(torch.ones(8, 8))
        a.grad = torch.zeros(8, 8)
        b.grad = torch.zeros(8, 8)
        opt = Muon(
            [
                {"params": [a], "weight_decay": 0.5},
                {"params": [b], "weight_decay": 0.0},
            ],
            fqns=["layer.a.weight", "layer.b.weight"],
            selection=MuonSelection(),
            lr=1e-2,
            weight_decay=0.5,
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        opt.step()
        assert float(a.detach().mean()) == pytest.approx(0.995, rel=1e-6)
        assert float(b.detach().mean()) == pytest.approx(1.0, rel=1e-6)


def _gradnone_worker(
    rank: int, world: int, rendezvous: str, when: str, queue: Queue
) -> None:
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
        init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
        torch.manual_seed(0)
        shape = (16, 8)
        params, fqns = [], []
        for i in range(2):
            params.append(
                torch.nn.Parameter(
                    distribute_tensor(torch.randn(*shape), mesh, [Shard(0)])
                )
            )
            fqns.append(f"layer.{i}.weight")
        opt = Muon(params, fqns=fqns, selection=MuonSelection(), lr=1e-2, route=True)
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])

        def set_grads(skip: int | None = None) -> None:
            for i, p in enumerate(params):
                p.grad = (
                    None
                    if i == skip
                    else distribute_tensor(torch.randn(*shape), mesh, [Shard(0)])
                )

        outcome = {"raised": False, "message": ""}
        try:
            if when == "first":
                set_grads(skip=1)
                opt.step()
            else:
                set_grads()
                opt.step()
                set_grads(skip=1)
                opt.step()
        except RuntimeError as exc:
            outcome = {"raised": True, "message": str(exc)}

        if rank == 0:
            queue.put(outcome)
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"rank {rank}: {traceback.format_exc()}"})
        raise


@pytest.mark.parametrize("when", ["first", "later"])
def test_grad_none_under_routing_is_loud(when: str) -> None:
    """A Muon parameter without a gradient must fail loudly under routing.

    Muon's routed step is collective and its tables are built once, so a parameter
    cannot be present on one step and absent on another. Previously: missing on the
    first step meant permanent silent exclusion (updates *and* weight decay dropped for
    the whole run); missing later raised a bare KeyError deep in the pack loop.

    Only meaningful with routing live -- on the reference path a missing gradient just
    skips that parameter for that step, which is ordinary optimizer behaviour.
    """
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(
            _gradnone_worker, args=(2, rendezvous, when, queue), nprocs=2
        )
    result = queue.get(timeout=60)
    if "error" in result:
        pytest.fail(result["error"])
    assert result["raised"], f"grad=None on the {when} step was accepted silently"
    assert "layer.1.weight" in result["message"], result["message"]
    expected = "first step" if when == "first" else "this step"
    assert expected in result["message"], result["message"]


class TestDiagnosticsCorrectness:
    """The reported numbers, and the budget that used to desynchronize ranks."""

    def test_ortho_ratio_is_not_divided_by_item_count(self) -> None:
        # A head-split matrix has one item per head. Averaging the ratios locally and
        # then dividing by the summed count reported ratio/n_items -- 0.125 for an
        # 8-way split of a well-conditioned matrix whose true ratio is ~1.
        p = _plain((64, 32))
        opt = Muon(
            [p],
            fqns=["attention.wq.weight"],
            selection=MuonSelection(
                head_split_specs={"wq": HeadSplitSpec(8, dim=0)},
                head_split_grouping="adjacent",
            ),
            lr=1e-2,
            weight_decay=0.0,
            diag_log_every=1,
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        import logging as _logging

        records: list[_logging.LogRecord] = []

        class Capture(_logging.Handler):
            def emit(self, record: _logging.LogRecord) -> None:
                records.append(record)

        handler = Capture()
        logger = _logging.getLogger()
        logger.addHandler(handler)
        old_level = logger.level
        logger.setLevel(_logging.INFO)
        try:
            opt.step()
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old_level)

        line = next(r.getMessage() for r in records if "ortho_ratio=" in r.getMessage())
        ratio = float(line.split("ortho_ratio=")[1].split()[0])
        assert ratio == pytest.approx(1.0, abs=0.15), line

    def test_update_rms_matches_the_muon_scale(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Muon folds 0.2*sqrt(long side), so a well-conditioned matrix updates with
        # RMS == lr*0.2. This also pins down that `count` is not double-counted.
        p = _plain((32, 32))
        opt = Muon(
            [p],
            fqns=["attention.wq.weight"],
            selection=MuonSelection(),
            lr=1e-2,
            weight_decay=0.0,
            diag_log_every=1,
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        with caplog.at_level(logging.INFO):
            opt.step()
        line = next(r.message for r in caplog.records if "update_rms=" in r.message)
        rms = float(line.split("update_rms=")[1].split()[0])
        assert rms == pytest.approx(2e-3, rel=0.25), line

    def test_log_budget_advances_on_every_rank(self) -> None:
        # The budget counter used to be incremented only by the logging rank, so
        # non-logging ranks kept entering the reduction after rank 0 had stopped.
        p = _plain((8, 8))
        opt = Muon(
            [p],
            fqns=["attention.wq.weight"],
            selection=MuonSelection(),
            lr=1e-2,
            diag_log_every=1,
            diag_max_logs=2,
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        for _ in range(4):
            p.grad = torch.randn_like(p)
            opt.step()
        assert opt._diag_logs_done == 2


def _diag_worker(rank: int, world: int, rendezvous: str, queue: Queue) -> None:
    """Diagnostics under routing: the reduction must be rank-symmetric."""
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
        init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
        torch.manual_seed(0)
        # A parameter with fewer rows than ranks leaves some ranks holding nothing,
        # which is what made the per-rank key sets diverge.
        shapes = {"attention.wq.weight": (2, 8), "feed_forward.w1.weight": (16, 8)}
        params, fqns = [], []
        for name, shape in shapes.items():
            p = torch.nn.Parameter(
                distribute_tensor(torch.randn(*shape), mesh, [Shard(0)])
            )
            params.append(p)
            fqns.append(name)
        opt = Muon(
            params,
            fqns=fqns,
            selection=MuonSelection(),
            lr=1e-2,
            route=True,
            diag_log_every=1,
            diag_max_logs=2,
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])

        # More steps than the log budget: the run must not stall once it is spent.
        for _ in range(5):
            for p, name in zip(params, fqns):
                p.grad = distribute_tensor(torch.randn(*shapes[name]), mesh, [Shard(0)])
            opt.step()

        if rank == 0:
            queue.put({"ok": True, "logs_done": opt._diag_logs_done})
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"rank {rank}: {traceback.format_exc()}"})
        raise


def test_diagnostics_do_not_deadlock_under_routing() -> None:
    """Runs past the log budget on 4 ranks; a desynchronized reduction hangs here.

    Covers both original divergences: the budget counter advancing only on the logging
    rank, and per-rank key sets differing because a rank can be resident for an item of
    a parameter it holds no slab of.
    """
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(_diag_worker, args=(4, rendezvous, queue), nprocs=4)
    result = queue.get(timeout=60)
    if "error" in result:
        pytest.fail(result["error"])
    assert result["ok"]
    assert result["logs_done"] == 2


def _resume_worker(rank: int, world: int, rendezvous: str, queue: Queue) -> None:
    """Resume through the sequence torch's DCP path actually uses."""
    try:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
        init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
        torch.manual_seed(0)
        shape = (16, 8)
        w0 = torch.randn(*shape)
        grads = [torch.randn(*shape) for _ in range(6)]

        def build() -> tuple[torch.nn.Parameter, Muon]:
            p = torch.nn.Parameter(distribute_tensor(w0.clone(), mesh, [Shard(0)]))
            opt = Muon(
                [p],
                fqns=["attention.wq.weight"],
                selection=MuonSelection(),
                lr=1e-2,
                weight_decay=0.1,
                use_normuon=True,
                route=True,
            )
            for group in opt.param_groups:
                group.setdefault("initial_lr", group["lr"])
            return p, opt

        def run(p: torch.Tensor, opt: Muon, steps: Sequence[int]) -> None:
            for i in steps:
                p.grad = distribute_tensor(grads[i].clone(), mesh, [Shard(0)])
                opt.step()

        cont_p, cont_opt = build()
        run(cont_p, cont_opt, range(6))

        a_p, a_opt = build()
        run(a_p, a_opt, range(3))
        saved = a_opt.state_dict()
        saved_w = cast(DTensor, a_p.detach()).full_tensor().clone()

        b_p, b_opt = build()
        b_p.data.copy_(distribute_tensor(saved_w, mesh, [Shard(0)]))
        # This is the part the old test skipped: torch's set_optimizer_state_dict runs
        # a zero-grad step to materialize state BEFORE loading. It seeds the live
        # NorMuon EMAs, which the load must then invalidate.
        for group in b_opt.param_groups:
            group["lr"] = 0.0
        b_p.grad = distribute_tensor(torch.zeros(*shape), mesh, [Shard(0)])
        b_opt.step()
        for group in b_opt.param_groups:
            group["lr"] = 1e-2
        b_opt.load_state_dict(saved)
        b_p.data.copy_(distribute_tensor(saved_w, mesh, [Shard(0)]))
        run(b_p, b_opt, range(3, 6))

        diff = float(
            (
                cast(DTensor, cont_p.detach()).full_tensor()
                - cast(DTensor, b_p.detach()).full_tensor()
            )
            .abs()
            .max()
        )
        if rank == 0:
            queue.put({"diff": diff})
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"rank {rank}: {traceback.format_exc()}"})
        raise


def test_normuon_resume_through_the_dcp_sequence() -> None:
    """NorMuon must survive the dummy-step-then-load order DCP actually uses.

    The existing resume test loads into a never-stepped optimizer, which lets the live
    second moments be lazily seeded from the loaded shadow. Production does the
    opposite: `_init_optim_state` runs a zero-grad step first, seeding those EMAs from
    an empty shadow, and without invalidation the loaded values never reach them.
    """
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(_resume_worker, args=(4, rendezvous, queue), nprocs=4)
    result = queue.get(timeout=60)
    if "error" in result:
        pytest.fail(result["error"])
    assert result["diff"] == 0.0, (
        f"resume diverged from the continuous run by {result['diff']:g}"
    )


# The first two matrices make one joint matrix of 28 x 8. The third matrix is an
# independent Muon matrix.
JOINT_SHAPES = {
    "attention.wq.weight": (16, 8),
    "attention.wk.weight": (12, 8),
    "feed_forward.w1.weight": (16, 12),
}


def _joint_resume_worker(rank: int, world: int, rendezvous: str, queue: Queue) -> None:
    """Compare a run without a stop and a run with a DCP load after three steps."""
    try:
        os.environ.update(
            RANK=str(rank),
            WORLD_SIZE=str(world),
        )
        init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_optimizer_state_dict,
            set_optimizer_state_dict,
        )
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        from torchtitan.components.muon.joint import JointMatrix, JointPiece

        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
        torch.manual_seed(0)
        weights = {name: torch.randn(*shape) for name, shape in JOINT_SHAPES.items()}
        grads = [
            {name: torch.randn(*shape) for name, shape in JOINT_SHAPES.items()}
            for _ in range(6)
        ]
        options = StateDictOptions(flatten_optimizer_state_dict=True)

        def build() -> tuple[torch.nn.Module, Muon]:
            # A real Module, because the DCP functions find the state by model FQN.
            model = torch.nn.Module()
            for name, weight in weights.items():
                param = torch.nn.Parameter(
                    distribute_tensor(weight.clone(), mesh, [Shard(0)])
                )
                model.register_parameter(name.replace(".", "_"), param)
            opt = Muon(
                list(model.parameters()),
                fqns=list(JOINT_SHAPES),
                selection=MuonSelection(),
                joint_specs=(JointMatrix("joined", (JointPiece(0), JointPiece(1))),),
                lr=1e-2,
                weight_decay=0.1,
                use_normuon=True,
                route=True,
            )
            for group in opt.param_groups:
                group.setdefault("initial_lr", group["lr"])
            return model, opt

        def run(model: torch.nn.Module, opt: Muon, steps: Sequence[int]) -> None:
            for step in steps:
                for param, name in zip(model.parameters(), JOINT_SHAPES):
                    param.grad = distribute_tensor(
                        grads[step][name].clone(), mesh, [Shard(0)]
                    )
                opt.step()

        cont_model, cont_opt = build()
        run(cont_model, cont_opt, range(6))

        a_model, a_opt = build()
        run(a_model, a_opt, range(3))
        saved = get_optimizer_state_dict(a_model, a_opt, options=options)
        saved_weights = [
            cast(DTensor, p.detach()).full_tensor().clone()
            for p in a_model.parameters()
        ]

        b_model, b_opt = build()
        for param, weight in zip(b_model.parameters(), saved_weights):
            param.data.copy_(distribute_tensor(weight, mesh, [Shard(0)]))
        set_optimizer_state_dict(b_model, b_opt, saved, options=options)
        # The first source of the joint matrix holds its shadow.
        shadows = [None] * world
        dist.all_gather_object(
            shadows, "joint_normuon_0" in b_opt.state[b_opt._param_of_index[0]]
        )
        run(b_model, b_opt, range(3, 6))

        result = {
            "routing_active": b_opt.routing_active,
            "shadows": shadows,
            "diffs": {
                name: float(
                    (
                        cast(DTensor, a.detach()).full_tensor()
                        - cast(DTensor, b.detach()).full_tensor()
                    )
                    .abs()
                    .max()
                )
                for name, a, b in zip(
                    JOINT_SHAPES, cont_model.parameters(), b_model.parameters()
                )
            },
        }
        if rank == 0:
            queue.put(result)
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        import traceback

        queue.put({"error": f"rank {rank}: {traceback.format_exc()}"})
        raise


def test_joint_normuon_resume_through_the_dcp_state_dict_functions() -> None:
    """A load through the DCP state-dict functions keeps the joint NorMuon state.

    ``set_optimizer_state_dict`` first does a step with zero gradients and lr=0,
    and then loads only the state keys that the state has after that step. Thus
    each rank must make the joint NorMuon shadow in its first step, also a rank that
    is not the resident of the joint matrix. If a rank has no shadow, the next step
    gives the error "checkpoint state layout changed" on all ranks. The optimizers
    use the torch kernels (the preset), and three of the four ranks are not the
    resident of the joint matrix.
    """
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with file_rendezvous() as rendezvous:
        spawn_with_timeout(_joint_resume_worker, args=(4, rendezvous, queue), nprocs=4)
    result = queue.get(timeout=60)
    if "error" in result:
        pytest.fail(result["error"])
    assert result["routing_active"]
    assert all(result["shadows"]), f"joint NorMuon shadow by rank: {result['shadows']}"
    for name, diff in result["diffs"].items():
        assert diff == 0.0, f"{name}: the load changes the run by {diff:g}"


class TestRouterProjectionDuringInit:
    """A zero-lr materializing step must not touch restored weights.

    A projection ignores lr, so the guard has to be explicit: `_init_optim_state` runs
    `step()` with lr forced to 0 and would otherwise rescale the router gate it had
    just loaded.
    """

    def test_projection_is_skipped_at_zero_lr(self) -> None:
        torch.manual_seed(0)
        gate = torch.nn.Parameter(torch.randn(8, 32) * 3.0)
        gate.grad = torch.zeros(8, 32)
        opt = Muon(
            [gate],
            fqns=["moe.router.gate.weight"],
            selection=MuonSelection(),
            lr=0.0,
            weight_decay=0.1,
            router_weight_norm_scale=1.0,
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", 0.0)
        before = gate.detach().clone()
        opt.step()
        assert torch.equal(gate.detach(), before), (
            "a zero-lr step mutated the weights it was only meant to materialize"
        )

    def test_projection_still_applies_at_nonzero_lr(self) -> None:
        import math as _math

        torch.manual_seed(0)
        gate = torch.nn.Parameter(torch.randn(8, 32) * 3.0)
        gate.grad = torch.randn(8, 32)
        opt = Muon(
            [gate],
            fqns=["moe.router.gate.weight"],
            selection=MuonSelection(),
            lr=1e-2,
            router_weight_norm_scale=1.0,
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", 1e-2)
        opt.step()
        assert float(torch.linalg.vector_norm(gate.detach())) == pytest.approx(
            _math.sqrt(8), rel=1e-5
        )


def test_local_shape_change_after_the_schedule_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reshaped local shard must not be routed against stale tables.

    The wave tables encode every rank's extent. If a parameter's local storage is
    later reshaped -- a mid-run reshard, a ``.data`` swap, an FSDP2 remake -- the
    all-to-all still moves the right *number* of bytes, into the wrong places, and
    nothing about that is visible in the output. Upstream torchtitan's DistMuon
    guards the same class of failure with a per-step storage signature; this is the
    cheap local half of it, no collective involved.
    """
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(8, 8))
    p.grad = torch.randn(8, 8)
    opt = Muon([p], fqns=["attention.wq.weight"], selection=MuonSelection(), lr=1e-2)
    for group in opt.param_groups:
        group.setdefault("initial_lr", group["lr"])
    opt.step()

    # Not sharded, so routing never activated and there is nothing to invalidate.
    assert not opt.routing_active
    # Simulate the post-init state the guard is written against.
    from torchtitan.components.muon import muon as runtime

    # Record a schedule for a different local shape of the same global tensor.
    with monkeypatch.context() as schedule:
        schedule.setattr(runtime, "_to_local", lambda t: t.view(4, 16))
        opt._expected_geometry = {0: opt._routing_geometry(p, 0)}
    opt._scheduled_params = {0}
    opt._routing_ready = True
    opt._wave_tables = [WaveTable(0)]  # makes routing_active true
    with pytest.raises(RuntimeError, match="changed routing geometry"):
        opt.step()


class TestFingerprintCoversConfiguration:
    """A learning rate that differs across ranks must not be silent.

    The fingerprint used to cover item metadata and group membership only. That
    catches divergent *lowering*, which corrupts the all-to-all loudly -- but not
    divergent *hyperparameters*, which corrupt nothing structural. A param-group
    pattern matching differently on two ranks would give them different learning
    rates; every collective would still line up, every parity test would still pass,
    and the model would train slightly wrong for the entire run.
    """

    @staticmethod
    def _opt(**kwargs: Any) -> Muon:
        p = torch.nn.Parameter(torch.randn(8, 8))
        p.grad = torch.randn(8, 8)
        opt = Muon(
            [p], fqns=["attention.wq.weight"], selection=MuonSelection(), **kwargs
        )
        for group in opt.param_groups:
            group.setdefault("initial_lr", group["lr"])
        return opt

    def test_learning_rate_is_in_the_fingerprint(self) -> None:
        a = self._opt(lr=1e-2)._config_fingerprint_context()
        b = self._opt(lr=2e-2)._config_fingerprint_context()
        assert a != b
        assert ("g0.lr", 1e-2) in a

    def test_weight_decay_and_betas_are_in_the_fingerprint(self) -> None:
        base = self._opt(lr=1e-2, weight_decay=0.1, betas=(0.9, 0.95))
        other = self._opt(lr=1e-2, weight_decay=0.2, betas=(0.9, 0.95))
        different_betas = self._opt(lr=1e-2, weight_decay=0.1, betas=(0.8, 0.95))
        ctx = base._config_fingerprint_context()
        assert ctx != other._config_fingerprint_context()
        assert ctx != different_betas._config_fingerprint_context()

    def test_dtypes_and_feature_flags_are_in_the_fingerprint(self) -> None:
        base = self._opt(lr=1e-2)._config_fingerprint_context()
        for kwargs in (
            {"wire_dtype": torch.bfloat16},
            {"ortho_dtype": torch.float32},
            {"use_normuon": True},
            {"renorm_update_rms": True},
            {"router_weight_norm_scale": 1.0},
            {"num_waves": 8},
        ):
            assert self._opt(lr=1e-2, **kwargs)._config_fingerprint_context() != base, (
                f"{kwargs} does not change the fingerprint"
            )

    def test_context_changes_the_digest(self) -> None:
        from torchtitan.components.muon.items import ItemSpec
        from torchtitan.components.muon.schedule import (
            build_scheduled_items,
            schedule_fingerprint,
        )

        items = build_scheduled_items(
            [
                ItemSpec(
                    fqn="a",
                    param_idx=0,
                    slices=(slice(0, 8), slice(0, 8)),
                    block_shape=(8, 8),
                    item_id=0,
                )
            ]
        )
        plain = schedule_fingerprint(items, [0, 1])
        with_ctx = schedule_fingerprint(items, [0, 1], [("lr", 1e-2)])
        other_ctx = schedule_fingerprint(items, [0, 1], [("lr", 2e-2)])
        assert plain != with_ctx != other_ctx
        assert with_ctx != other_ctx
