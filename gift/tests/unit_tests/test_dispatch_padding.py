"""Physical padding must not compete for finite per-source expert capacity."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from tests.unit_tests.test_sft_moe_input_mask import _moe
from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.config.moe import TokenDropConfig
from torchtitan.datasets.streaming.text.collators import TextSFTCollator
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.common.moe.dispatch import (
    AllToAllTokenDispatcher,
    BaseEPTokenDispatcher,
    DeepEPTokenDispatcher,
    HybridEPTokenDispatcher,
    dispatcher_for,
    LocalTokenDispatcher,
)
from torchtitan.models.common.moe.dispatch.capacity import local_capacity_keep_mask
from torchtitan.protocols.batch import BatchMetadata


def _policy(*, branchless=False, group=False, strategy="fixed_capacity"):
    return TokenDropConfig(
        strategy=strategy,
        expert_capacity_tokens=1 if strategy == "fixed_capacity" else None,
        expert_capacity_factor=1.0 if strategy != "fixed_capacity" else None,
        branchless_capacity_drop=branchless,
        drop_by_group_capacity=group,
    )


def _dispatcher(*, enabled=True, policy=None):
    dispatcher = LocalTokenDispatcher.Config(token_drop=policy).build()
    return dispatcher


@pytest.mark.parametrize("branchless", [False, True])
@pytest.mark.parametrize(
    "strategy", ["fixed_capacity", "capacity_factor", "peak_capacity_factor"]
)
def test_pad_high_score_cannot_displace_real_routes(branchless, strategy):
    scores = torch.tensor([[0.2], [0.1], [0.9], [0.8]])
    ids = torch.tensor([[0], [1], [0], [1]])
    mask = torch.tensor([True, True, False, False])
    policy = _policy(branchless=branchless, strategy=strategy)
    keep = local_capacity_keep_mask(
        scores, ids, num_experts=2, policy=policy, token_mask=mask, max_num_tokens=4
    )
    assert keep.tolist() == [[True], [True], [False], [False]]
    if strategy == "fixed_capacity":
        legacy = local_capacity_keep_mask(scores, ids, num_experts=2, policy=policy)
        assert legacy.tolist() == [[False], [False], [True], [True]]


@pytest.mark.parametrize("branchless", [False, True])
@pytest.mark.parametrize("strategy", ["capacity_factor", "peak_capacity_factor"])
def test_capacity_formula_keeps_original_dense_token_count(branchless, strategy):
    # Dense T=6 gives quota 3; compacting to the three valid tokens gives only 1.
    scores = torch.tensor([[0.3], [0.2], [0.1], [0.9], [0.8], [0.7]])
    ids = torch.zeros(6, 1, dtype=torch.long)
    keep = local_capacity_keep_mask(
        scores,
        ids,
        num_experts=2,
        policy=_policy(branchless=branchless, strategy=strategy),
        token_mask=torch.tensor([True, True, True, False, False, False]),
        max_num_tokens=6,
    )
    assert keep.flatten().tolist() == [True, True, True, False, False, False]


@pytest.mark.parametrize("branchless", [False, True])
@pytest.mark.parametrize("peer_overload", [False, True])
def test_group_gate_reduces_only_eligible_counts(
    monkeypatch, branchless, peer_overload
):
    scores = torch.tensor([[0.3], [0.2], [0.9], [0.8], [0.7]])
    ids = torch.zeros(5, 1, dtype=torch.long)
    mask = torch.tensor([True, True, False, False, False])
    collective = Mock(
        side_effect=lambda counts, *args: (
            torch.tensor([5, 0, 0, 0]) if peer_overload else counts
        )
    )
    monkeypatch.setattr(
        "torchtitan.models.common.moe.dispatch.capacity.funcol.all_reduce", collective
    )
    policy = TokenDropConfig(
        strategy="fixed_capacity",
        expert_capacity_tokens=2,
        branchless_capacity_drop=branchless,
        drop_by_group_capacity=True,
    )
    keep = local_capacity_keep_mask(
        scores,
        ids,
        num_experts=4,
        policy=policy,
        ep_group=SimpleNamespace(size=lambda: 2),
        token_mask=mask,
    )
    assert collective.call_args.args[0].tolist() == [2, 0, 0, 0]
    assert keep.flatten().tolist() == [True, not peer_overload, False, False, False]


@pytest.mark.parametrize("branchless", [False, True])
@pytest.mark.parametrize("num_tokens", [0, 4])
@pytest.mark.parametrize("group", [False, True])
def test_empty_and_all_pad_still_enter_group_collective(
    monkeypatch, branchless, num_tokens, group
):
    collective = Mock(side_effect=lambda counts, *args: counts)
    monkeypatch.setattr(
        "torchtitan.models.common.moe.dispatch.capacity.funcol.all_reduce", collective
    )
    keep = local_capacity_keep_mask(
        torch.ones(num_tokens, 1),
        torch.zeros(num_tokens, 1, dtype=torch.long),
        num_experts=2,
        policy=_policy(branchless=branchless, group=group),
        token_mask=torch.zeros(num_tokens, dtype=torch.bool),
        ep_group=SimpleNamespace(size=lambda: 2),
    )
    assert keep.shape == (num_tokens, 1)
    assert not keep.any()
    assert collective.call_count == int(group)
    if group:
        assert collective.call_args.args[0].tolist() == [0, 0]


@pytest.mark.parametrize(
    "bad_mask", [torch.ones(4), torch.ones(4, 1, dtype=torch.bool)]
)
def test_capacity_rejects_invalid_physical_mask(bad_mask):
    with pytest.raises(ValueError, match="boolean \\[tokens\\]"):
        local_capacity_keep_mask(
            torch.ones(4, 1),
            torch.zeros(4, 1, dtype=torch.long),
            num_experts=2,
            policy=_policy(),
            token_mask=bad_mask,
        )


def test_missing_mask_means_all_real_for_capacity_selection():
    scores = torch.tensor([[0.2], [0.9]])
    ids = torch.zeros(2, 1, dtype=torch.long)
    dispatcher = _dispatcher(policy=_policy())
    actual = dispatcher._drop_routes(scores, ids, num_experts=2)
    expected = dispatcher._drop_routes(
        scores, ids, num_experts=2, capacity_mask=torch.ones(2, dtype=torch.bool)
    )
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference)
    unbounded = _dispatcher()
    assert not unbounded.needs_capacity_mask
    unchanged = unbounded._drop_routes(scores, ids, num_experts=2)
    assert unchanged[0] is scores and unchanged[1] is ids and unchanged[2] is None


@pytest.mark.parametrize("branchless", [False, True])
def test_invalid_pad_scores_are_zeroed_before_native_dispatch(branchless):
    dispatcher = _dispatcher(policy=_policy(branchless=branchless))
    scores, ids, keep = dispatcher._drop_routes(
        torch.tensor([[0.2], [float("nan")]]),
        torch.zeros(2, 1, dtype=torch.long),
        num_experts=2,
        capacity_mask=torch.tensor([True, False]),
    )
    assert scores.tolist() == [[pytest.approx(0.2)], [0.0]]
    assert ids.tolist() == [[0], [-1]]
    assert keep.tolist() == [[True], [False]]


@pytest.mark.parametrize("score_before_experts", [False, True])
@pytest.mark.parametrize("branchless", [False, True])
@pytest.mark.parametrize("recompute", [False, True])
def test_local_dispatch_combine_and_gradients_preserve_source_positions(
    score_before_experts, branchless, recompute
):
    dispatcher = _dispatcher(policy=_policy(branchless=branchless))
    x = torch.tensor([[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]], requires_grad=True)
    scores = torch.tensor([[0.4, 0.3], [0.2, 0.5], [0.9, 0.8]], requires_grad=True)
    ids = torch.tensor([[0, 1], [0, 1], [0, 1]])
    mask = torch.tensor([True, True, False])

    def forward(x, scores):
        routed, counts, metadata = dispatcher.dispatch(
            x,
            scores,
            ids,
            torch.tensor([3, 3]),
            score_before_experts=score_before_experts,
            capacity_mask_T=mask,
        )
        assert counts.tolist() == [1, 1]
        assert metadata.token_indices_experts_sorted_N.tolist() == [0, 1]
        return dispatcher.combine(routed.square(), metadata, x)

    actual = (
        checkpoint(forward, x, scores, use_reentrant=False)
        if recompute
        else forward(x, scores)
    )
    reference_x = x.detach().clone().requires_grad_()
    reference_scores = scores.detach().clone().requires_grad_()
    keep = torch.tensor([[True, False], [False, True], [False, False]])
    lanes = reference_x[:, None, :].expand(-1, 2, -1)
    if score_before_experts:
        expected = (
            (lanes * reference_scores[..., None]).square() * keep[..., None]
        ).sum(1)
    else:
        expected = (lanes.square() * reference_scores[..., None] * keep[..., None]).sum(
            1
        )
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(scores.grad, reference_scores.grad)
    assert scores.grad[2].count_nonzero() == 0


@pytest.mark.parametrize("num_tokens", [0, 3])
def test_local_empty_and_all_pad_combine_returns_original_dense_shape(num_tokens):
    dispatcher = _dispatcher(policy=_policy())
    x = torch.ones(num_tokens, 2)
    routed, counts, metadata = dispatcher.dispatch(
        x,
        torch.ones(num_tokens, 1),
        torch.zeros(num_tokens, 1, dtype=torch.long),
        torch.tensor([num_tokens, 0]),
        score_before_experts=False,
        capacity_mask_T=torch.zeros(num_tokens, dtype=torch.bool),
    )
    assert routed.shape == (0, 2)
    assert counts.tolist() == [0, 0]
    out = dispatcher.combine(routed, metadata, x)
    assert out.shape == x.shape
    assert not out.any()


def test_backend_replacement_preserves_capacity_control():
    local = _dispatcher(policy=_policy())
    ep_mesh = SimpleNamespace(size=lambda: 2)
    distributed = dispatcher_for(local, ep_mesh=ep_mesh)
    assert isinstance(distributed, AllToAllTokenDispatcher)
    assert distributed.needs_capacity_mask
    restored = dispatcher_for(distributed, ep_mesh=None)
    assert isinstance(restored, LocalTokenDispatcher)
    assert restored.needs_capacity_mask


@pytest.mark.parametrize("restrict_statistics", [False, True])
def test_real_moe_forwards_prompt_and_eos_validity_without_penalty_metadata(
    monkeypatch, restrict_statistics
):
    # EOS/PAD ID=0: both the prompt 0 and genuine final EOS remain physical.
    batch = TextSFTCollator(seq_len=4, pad_token_id=0, padding_multiple=4)(
        [{"tokens": torch.tensor([0, 1, 0]), "labels": torch.tensor([-100, 1, 0])}]
    )
    inputs, _ = batch
    assert inputs["token_mask"].tolist() == [[True, True, True, False]]
    model = _moe()
    model.router_aux_loss_coef = 0.0
    model.load_balance_coeff = 0.0
    model.experts = GroupedExperts.Config(
        dim=2,
        hidden_dim=4,
        num_experts=2,
        token_dispatcher=LocalTokenDispatcher.Config(
            token_drop=TokenDropConfig(
                strategy="fixed_capacity",
                expert_capacity_tokens=3,
            )
        ),
    ).build()
    monkeypatch.setattr(
        model.experts, "_experts_forward", lambda x, counts, **kwargs: x
    )
    dispatch = Mock(wraps=model.experts.token_dispatcher.dispatch)
    monkeypatch.setattr(model.experts.token_dispatcher, "dispatch", dispatch)
    assert not model.experts.needs_token_mask
    hidden = torch.tensor([[[0.1, -1.0], [0.2, -1.0], [0.3, -1.0], [3.0, -1.0]]])
    metadata = BatchMetadata(
        token_mask=inputs["token_mask"],
        token_labels_mask=inputs["token_labels_mask"],
    )
    if restrict_statistics:
        model.router_balance_without_prefix = True
        metadata = metadata._replace(
            token_labels_mask=torch.zeros_like(inputs["token_mask"]),
            input_horizon_mask=torch.zeros_like(inputs["token_mask"]),
        )
    actual = model(hidden, batch_metadata=metadata)
    assert (actual[0, :3].abs().sum(-1) > 0).all()
    assert actual[0, 3].count_nonzero() == 0
    torch.testing.assert_close(
        dispatch.call_args.kwargs["capacity_mask_T"], inputs["token_mask"].reshape(-1)
    )
    model.router_balance_without_prefix = False
    unmasked = model(hidden, batch_metadata=BatchMetadata())
    all_real = model(
        hidden,
        batch_metadata=BatchMetadata(
            token_mask=torch.ones(hidden.shape[:2], dtype=torch.bool)
        ),
    )
    torch.testing.assert_close(unmasked, all_real)


@pytest.mark.parametrize("enabled,finite", [(True, True), (True, False)])
def test_dispatch_only_control_requires_producer_mask(enabled, finite):
    from torchtitan.config.schema.datasets.streaming.text.dataloader import (
        StreamingTextDataLoaderConfig,
    )
    from torchtitan.trainer import Trainer

    model = torch.nn.Module()
    model.experts = GroupedExperts.Config(
        dim=2,
        hidden_dim=4,
        num_experts=2,
        token_dispatcher=LocalTokenDispatcher.Config(
            token_drop=_policy() if finite else None
        ),
    ).build()
    tracker = AuxLossTracker(
        [model],
        parallel_dims=SimpleNamespace(pp_enabled=False),
        device=torch.device("cpu"),
    )
    if enabled and finite:
        trainer = Trainer.__new__(Trainer)
        trainer.config = SimpleNamespace(
            dataloader=StreamingTextDataLoaderConfig(sft_mode=True)
        )
        trainer.aux_loss = tracker
        trainer.loss_fn = Mock()
        with pytest.raises(ValueError, match="producer physical token_mask"):
            trainer.forward_backward_step(
                input_dict={"input": torch.tensor([[0, 1, 0]])},
                labels=torch.tensor([[-100, 1, 0]]),
            )

        from tests.unit_tests.test_trainer_token_count import _build_trainer

        trainer = _build_trainer(sft_mode=True)
        trainer.aux_loss = tracker
        trainer.loss_fn = Mock(wraps=CrossEntropyLoss.Config().build())
        with pytest.raises(ValueError, match="producer physical token_mask"):
            trainer.train_step(
                iter(
                    [
                        (
                            {"input": torch.tensor([[0, 1, 0]])},
                            torch.tensor([[-100, 1, 0]]),
                        )
                    ]
                )
            )


@pytest.mark.parametrize("backend", [DeepEPTokenDispatcher, HybridEPTokenDispatcher])
def test_native_backend_adapter_filters_before_native_call_without_mask_transport(
    backend,
):
    # Exercise the real adapter; this stub does not validate native kernels.
    dispatcher = object.__new__(backend)
    config = backend.Config(
        token_drop=TokenDropConfig(strategy="fixed_capacity", expert_capacity_tokens=2)
    )
    BaseEPTokenDispatcher.__init__(dispatcher, config)
    dispatcher.ep_mesh = SimpleNamespace(
        get_group=lambda: SimpleNamespace(size=lambda: 2)
    )
    dispatcher._capacity_config = config
    dispatcher.non_blocking_capacity_factor = None
    dispatcher.pad_multiple = None
    dispatcher._dispatch_tokens = Mock(
        return_value=(
            torch.ones(1, 2),
            torch.tensor([1]),
            SimpleNamespace(),
        )
    )
    dispatcher.dispatch(
        torch.ones(3, 2),
        torch.tensor([[0.2], [0.1], [0.9]]),
        torch.zeros(3, 1, dtype=torch.long),
        torch.tensor([3, 0]),
        score_before_experts=False,
        capacity_mask_T=torch.tensor([True, True, False]),
    )
    # Fixed group quota 2 gives one route per source at EP2.
    native = dispatcher._dispatch_tokens.call_args
    assert native.args[0].shape == (3, 2)
    assert native.args[1].tolist() == [[0], [-1], [-1]]
    torch.testing.assert_close(native.args[2], torch.tensor([[0.2], [0.0], [0.0]]))
    assert "token_mask" not in native.kwargs


@pytest.mark.parametrize("branchless", [False, True])
def test_compiled_capacity_selection_uses_physical_validity(branchless):
    policy = _policy(branchless=branchless)

    def select(scores, ids, mask):
        return local_capacity_keep_mask(
            scores, ids, num_experts=2, policy=policy, token_mask=mask
        )

    compiled = torch.compile(select, backend="eager", fullgraph=True)
    scores = torch.tensor([[0.2], [0.9]])
    ids = torch.zeros(2, 1, dtype=torch.long)
    keep = compiled(scores, ids, torch.tensor([True, False]))
    assert keep.tolist() == [[True], [False]]
