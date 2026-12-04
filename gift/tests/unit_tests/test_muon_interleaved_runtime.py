"""Interleaved MLA storage must behave like independent K/V parameters."""

import copy
from collections.abc import Sequence
from typing import Any, NoReturn

import pytest
import torch

from torchtitan.components.muon.joint import JointMatrix, JointPiece
from torchtitan.components.muon.muon import Muon


def _make_optimizer(parameters: Sequence[torch.nn.Parameter], **kwargs: Any) -> Muon:
    optimizer = Muon(
        parameters,
        fqns=[f"projection_{idx}" for idx in range(len(parameters))],
        route=False,
        ortho_dtype=torch.float32,
        **kwargs,
    )
    torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    return optimizer


@pytest.mark.parametrize("num_iters", [5, 8])
@pytest.mark.parametrize("use_normuon", [False, True])
@pytest.mark.parametrize("repair", [False, True])
def test_interleaved_kv_matches_separate_parameters(
    num_iters: int, use_normuon: bool, repair: bool
) -> None:
    generator = torch.Generator().manual_seed(71)
    packed = torch.nn.Parameter(torch.randn(10, 4, generator=generator))
    key_rows = torch.tensor([0, 1, 5, 6])
    value_rows = torch.tensor([2, 3, 4, 7, 8, 9])
    key = torch.nn.Parameter(packed.detach()[key_rows].clone())
    value = torch.nn.Parameter(packed.detach()[value_rows].clone())
    matrices = tuple(
        JointMatrix(
            name,
            tuple(
                JointPiece(
                    0,
                    (slice(head * 5 + offset, head * 5 + offset + width), slice(None)),
                )
                for head in range(2)
            ),
        )
        for name, offset, width in (("key", 0, 2), ("value", 2, 3))
    )
    options = dict(
        num_iters=num_iters,
        use_normuon=use_normuon,
        renorm_update_rms=True,
        renorm_max_scale=2.0,
        weight_decay=0.13,
        nonfinite_input_policy="repair" if repair else "inherit",
    )
    actual = _make_optimizer([packed], joint_specs=matrices, **options)
    reference = _make_optimizer([key, value], **options)
    for step in range(4):
        gradient = torch.randn(packed.shape, generator=generator)
        if repair and step == 2:
            gradient[0, 0] = float("inf")
            gradient[7, 2] = float("nan")
            actual.state[packed]["momentum"][1, 1] = float("nan")
            reference.state[key]["momentum"][1, 1] = float("nan")
        packed.grad = gradient.clone()
        key.grad = gradient[key_rows].clone()
        value.grad = gradient[value_rows].clone()
        actual.step()
        reference.step()
        torch.testing.assert_close(packed[key_rows], key, rtol=0, atol=0)
        torch.testing.assert_close(packed[value_rows], value, rtol=0, atol=0)
        torch.testing.assert_close(
            actual.state[packed]["momentum"][key_rows],
            reference.state[key]["momentum"],
            rtol=0,
            atol=0,
        )


def test_remote_nonfinite_input_fails_before_any_optimizer_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.muon import muon as module

    parameter = torch.nn.Parameter(torch.ones(2, 3))
    optimizer = _make_optimizer([parameter], nonfinite_input_policy="error")
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    before_parameter = parameter.detach().clone()
    before_state = copy.deepcopy(optimizer.state[parameter])
    group = object()
    monkeypatch.setattr(optimizer, "_collective_group", lambda: group)

    def remote_bad_gradient(counts: torch.Tensor, *, group: object) -> None:
        counts[1].add_(1)

    monkeypatch.setattr(module.dist, "all_reduce", remote_bad_gradient)
    with pytest.raises(FloatingPointError, match="gradient=1"):
        optimizer.step()
    torch.testing.assert_close(parameter, before_parameter, rtol=0, atol=0)
    for name, value in before_state.items():
        torch.testing.assert_close(
            optimizer.state[parameter][name], value, rtol=0, atol=0
        )


def _mock_routing_collectives(monkeypatch: pytest.MonkeyPatch, optimizer: Muon) -> None:
    from torchtitan.components.muon import muon as module
    from torchtitan.components.muon.routing import RankSlab

    group = object()
    monkeypatch.setattr(
        module, "routing_group_of", lambda params: (group, 2, 0, [0, 1])
    )
    monkeypatch.setattr(
        module,
        "gather_param_slabs",
        lambda params, *args: [
            [
                RankSlab(rank=rank, offsets=(rank * 2, 0), extents=(2, 3))
                for rank in range(2)
            ]
            for _ in params
        ],
    )
    monkeypatch.setattr(module.dist, "get_global_rank", lambda group, rank: rank)
    monkeypatch.setattr(module.dist, "broadcast_object_list", lambda *args, **kw: None)
    monkeypatch.setattr(module.dist, "all_reduce", lambda *args, **kw: None)
    monkeypatch.setattr(
        module.dist,
        "all_gather",
        lambda output, value, **kw: [entry.copy_(value) for entry in output],
    )
    monkeypatch.setattr(
        module.dist,
        "all_gather_object",
        lambda output, value, **kw: output.__setitem__(slice(None), [value, value]),
    )
    monkeypatch.setattr(optimizer, "_log_memory_estimate", lambda *args: None)


def test_first_routed_step_accepts_mixed_joint_and_independent_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packed = torch.nn.Parameter(torch.ones(4, 3))
    independent = torch.nn.Parameter(torch.ones(4, 3))
    optimizer = _make_optimizer(
        [packed, independent],
        joint_specs=(JointMatrix("joint", (JointPiece(0),)),),
    )
    optimizer.route = True
    _mock_routing_collectives(monkeypatch, optimizer)
    batches = []
    monkeypatch.setattr(
        optimizer, "_muon_step_routed", lambda batch: batches.append(batch)
    )
    packed.grad = torch.ones_like(packed)
    independent.grad = torch.ones_like(independent)
    optimizer.step()
    assert optimizer._routing_ready
    assert optimizer._scheduled_params == {0, 1}
    assert len(batches) == 1 and set(batches[0]) == {0, 1}
    assert any(item.sources for item in optimizer._routed_items)


def test_failed_routing_initialization_is_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parameters = [torch.nn.Parameter(torch.ones(4, 3)) for _ in range(2)]
    optimizer = _make_optimizer(parameters)
    optimizer.route = True
    _mock_routing_collectives(monkeypatch, optimizer)
    with pytest.raises(RuntimeError, match="no gradient on the first step"):
        optimizer._init_routing([(0, parameters[0])])
    assert not optimizer._routing_ready
    optimizer._init_routing(list(enumerate(parameters)))
    assert optimizer._routing_ready
    assert optimizer._scheduled_params == {0, 1}


def test_raw_optimizer_missing_remote_gradient_rejected_before_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchtitan.components.muon import muon as module

    parameters = [torch.nn.Parameter(torch.ones(4, 3)) for _ in range(2)]
    optimizer = _make_optimizer(parameters)
    assert optimizer._plan_signature.startswith("module-plan-v2:")
    optimizer.route = True
    _mock_routing_collectives(monkeypatch, optimizer)
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    exchanges = []

    def exchange(output: list[Any], value: Any, *, group: object) -> None:
        exchanges.append(value)
        output[:] = [value, value]

    def compact_exchange(
        output: list[torch.Tensor], value: torch.Tensor, *, group: object
    ) -> None:
        exchanges.append(value)
        for entry in output:
            entry.copy_(value)
        output[1][1:3] = torch.tensor(optimizer._preflight_digest((True, False)))

    monkeypatch.setattr(module.dist, "all_gather_object", exchange)
    monkeypatch.setattr(module.dist, "all_gather", compact_exchange)

    def unexpected_routing(*args: object) -> NoReturn:
        pytest.fail("Routing collectives must not start after failed preflight")

    monkeypatch.setattr(module, "gather_param_slabs", unexpected_routing)
    with pytest.raises(ValueError, match="gradient presence differs"):
        optimizer.step()
    assert len(exchanges) == 2
    assert not optimizer.state
    assert not optimizer._routing_ready
    for parameter in parameters:
        torch.testing.assert_close(
            parameter, torch.ones_like(parameter), rtol=0, atol=0
        )
