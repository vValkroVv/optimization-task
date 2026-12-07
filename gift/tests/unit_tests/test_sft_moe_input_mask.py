"""Input validity is independent of shifted language supervision."""

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import torch
import torch.nn.functional as F

from torchtitan.protocols.batch import BatchMetadata
from torchtitan.datasets.streaming.text.collators import (
    TextSFTCollator,
)
from torchtitan.models.common.decoder_blocks.mtp import MTP
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.moe.const import ScoreFunc
from torchtitan.models.common.moe.load_balance import register_moe_load_balancing_hook
from torchtitan.models.common.moe.router import TokenChoiceTopKRouter
from torchtitan.models.common.nn_modules import Linear
from torchtitan.models.common.regularization import wire_aux_loss


def _sft_batch() -> Any:
    return TextSFTCollator(seq_len=8, pad_token_id=0, padding_multiple=8)(
        [
            {
                "tokens": torch.tensor([0, 1, 2, 3, 4, 5, 6]),
                "labels": torch.tensor([-100, -100, -100, -100, -100, 5, 6]),
            }
        ]
    )


class _CaptureExperts(torch.nn.Module):
    """Capture production dispatch arguments; exclude expert-kernel execution."""

    def forward(self, x: Any, weights: Any, ids: Any, counts: Any) -> Any:
        self.ids = ids.detach().clone()
        self.counts = counts.detach().clone()
        return x * 0

    def sync_combine(self) -> None:
        pass


def _moe() -> Any:
    router = TokenChoiceTopKRouter.Config(
        gate=Linear.Config(in_features=2, out_features=2, param_init={}),
        top_k=1,
        score_func=ScoreFunc.SIGMOID,
    )
    model = MoE(
        cast(
            Any,
            SimpleNamespace(
                experts=SimpleNamespace(num_experts=2, build=_CaptureExperts),
                router=router,
                shared_experts=None,
                router_aux_loss_coef=1e-4,
                router_z_loss_coef=0.0,
                router_balance_without_prefix=False,
                load_balance_coeff=0.001,
                load_balance_strategy="baseline",
            ),
        )
    )
    with torch.no_grad():
        model.router.gate.weight.copy_(torch.eye(2))
    return model


def test_real_moe_counts_bias_and_aux_gradients_include_prompt() -> None:
    inputs, labels = _sft_batch()
    prepared = inputs
    model = _moe()
    wire_aux_loss(model, device=torch.device("cpu"))
    routes = torch.tensor([[0, 0, 0, 0, 1, 1, 0, 0]])
    hidden = F.one_hot(routes, 2).float().requires_grad_()
    model(
        hidden, batch_metadata=BatchMetadata(token_mask=prepared["token_mask"])
    ).sum().backward()
    assert model.experts.counts.tolist() == [5, 2]
    assert model.tokens_per_expert_E.tolist() == [5, 2]
    assert hidden.grad is not None
    assert hidden.grad[0, 0].count_nonzero() > 0
    assert hidden.grad is not None
    assert hidden.grad[0, 7].count_nonzero() == 0
    optimizer = cast(Any, SimpleNamespace(register_step_pre_hook=Mock()))
    dims = cast(
        Any, SimpleNamespace(full_dtensor=False, get_optional_mesh=lambda _: None)
    )
    register_moe_load_balancing_hook(optimizer, [model], dims)
    optimizer.register_step_pre_hook.call_args.args[0]()
    torch.testing.assert_close(model.expert_bias_E, torch.tensor([-0.001, 0.001]))
    assert model.tokens_per_expert_E.tolist() == [0, 0]


def test_real_moe_counts_all_routes_when_optional_mask_is_absent() -> None:
    model = _moe()
    wire_aux_loss(model, device=torch.device("cpu"))
    routes = torch.tensor([[0, 0, 0, 0, 1, 1, 0, 0]])
    hidden = F.one_hot(routes, 2).float()

    model(hidden, batch_metadata=BatchMetadata())

    assert model.experts.counts.tolist() == [6, 2]
    assert model.tokens_per_expert_E.tolist() == [6, 2]


class _MTPHead(torch.nn.Module):
    """Exercise MTP's forwarding contract with a real MoE at the block boundary."""

    def __init__(self) -> None:
        super().__init__()
        self.moe = _moe()

    def forward(
        self,
        hidden: Any,
        embeddings: Any,
        rope: Any,
        attention: Any,
        *,
        batch_metadata: Any,
    ) -> Any:
        return self.moe(hidden, batch_metadata=batch_metadata)


def test_mtp_forwards_input_validity_instead_of_head_supervision() -> None:
    inputs, labels = _sft_batch()
    head = _MTPHead()
    model = MTP(
        cast(
            Any,
            SimpleNamespace(
                placed_layers=lambda: [SimpleNamespace(build=lambda: head)]
            ),
        )
    )
    hidden = F.one_hot(torch.tensor([[0, 0, 0, 0, 1, 1, 0, 0]]), 2).float()
    metadata = BatchMetadata(token_mask=inputs["token_mask"])
    model(
        hidden,
        hidden,
        torch.empty(0),
        batch_metadata=metadata._replace(mtp_heads=(metadata,)),
    )
    assert head.moe.tokens_per_expert_E.tolist() == [5, 2]
