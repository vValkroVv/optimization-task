"""Native metadata distinguishes real expert assignments from backend padding."""

import torch


def test_hybrid_blocking_dispatch_accepts_two_local_experts():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from torchtitan.config.schema.models.common.moe.dispatch.hybridep import (
        HybridEPTokenDispatcherConfig,
    )
    from torchtitan.models.common.moe.dispatch.base import BaseEPTokenDispatcher
    from torchtitan.models.common.moe.dispatch.hybridep import HybridEPTokenDispatcher

    dispatcher = object.__new__(HybridEPTokenDispatcher)
    config = HybridEPTokenDispatcherConfig()
    BaseEPTokenDispatcher.__init__(dispatcher, config)
    dispatcher.ep_mesh = SimpleNamespace(
        get_group=lambda: SimpleNamespace(size=lambda: 2)
    )
    dispatcher._capacity_config = config
    dispatcher.non_blocking_capacity_factor = config.non_blocking_capacity_factor
    dispatcher.pad_multiple = config.pad_multiple
    routed = torch.zeros(1, 512)
    real_counts = torch.tensor([1, 0])
    state = SimpleNamespace()
    # Exercise the adapter without loading native GPU kernels.
    dispatcher._dispatch_tokens = Mock(return_value=(routed, real_counts, state))

    output, counts, metadata = dispatcher.dispatch(
        torch.zeros(2, 512),
        torch.ones(2, 1),
        torch.tensor([[0], [2]]),
        torch.tensor([1, 0, 1, 0]),
        score_before_experts=False,
    )

    assert output is routed
    assert counts is real_counts
    assert metadata.state is state
    native = dispatcher._dispatch_tokens.call_args
    assert native.args[3] == 2
    assert native.kwargs["non_blocking_expert_capacity_factor"] is None
