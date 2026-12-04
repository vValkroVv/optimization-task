from typing import Any
import pytest
import torch
from typing import Never
from torchtitan.components.loss import CrossEntropyLoss, IGNORE_INDEX
from torchtitan.models.common.final_hidden_z_loss import (
    attach_final_hidden_z_loss,
    capture_final_hidden_z_loss,
)
from tests.utils import make_loss_metadata


@pytest.mark.parametrize("mask_padding,include_mask", [(True, True), (True, False)])
def test_validator_pools_final_hidden_penalty_with_raw_counts(
    mask_padding, include_mask
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock, patch
    from tests.unit_tests.test_validate_sample_loss import _HiddenModel
    from torchtitan.components.loss import ChunkedCELoss
    from torchtitan.components.validate import Validator
    from torchtitan.config.schema.datasets.streaming.text.dataloader import (
        StreamingTextDataLoaderConfig,
    )

    class Model(_HiddenModel):
        def __init__(self) -> None:
            super().__init__()
            self.norm = torch.nn.Identity()
            from torchtitan.models.common.regularization import (
                attach_hidden_z_loss,
                bind_hidden_token_mask,
            )
            from torchtitan.config.schema.models.common.regularization import (
                HiddenZLoss,
            )

            # Exercise inherited helpers without selecting a deferred training mode.
            spec = HiddenZLoss(coef=0.7)
            attach_hidden_z_loss(spec, self.norm)
            attach_final_hidden_z_loss(self.norm, coef=0.02, use_forward_hook=False)
            bind_hidden_token_mask(self)
            self.norm.final_hidden_z_loss_value = None

        def forward(self, inputs: Any, *, batch_metadata: Any) -> Any:
            super().forward(
                inputs,
                positions=batch_metadata.positions,
                token_mask=batch_metadata.token_mask,
            )
            capture_final_hidden_z_loss(self.norm, inputs, batch_metadata, coef=0.02)
            return self.norm(inputs)

    torch.manual_seed(738)
    model = Model()
    loss = ChunkedCELoss.Config(num_chunks=2).build()
    loss.set_lm_head(model.head)
    batches = []
    expected = torch.tensor(0.0)
    for counts in (torch.tensor([2, 4]), torch.tensor([1])):
        h = torch.randn(len(counts), 4, 4)
        labels = torch.tensor([[1, 2, -100, -100], [3, -100, -100, -100]])
        physical = torch.tensor(
            [[True, True, False, False], [True, False, True, False]]
        )
        labels = labels[: len(counts)]
        physical = physical[: len(counts)]
        payload = {
            "input": h,
            "pre_shift_target_counts": counts,
            "token_labels_mask": torch.tensor(
                [[True, True, False, False], [True, False, True, False]]
            )[: len(counts)],
        }
        if include_mask:
            payload["token_mask"] = physical
        batches.append((payload, labels))
        logits = model.head(h)
        ce = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), labels.flatten(), reduction="none", ignore_index=-100
        ).view_as(labels)
        expected += (ce.sum(-1) / counts).sum().detach()
        per_token = 0.02 * h.abs().logsumexp(-1).square()
        if mask_padding:
            per_token = per_token * physical
        expected += (per_token.sum(-1) / counts).sum()

    validator: Any = Validator.__new__(Validator)
    validator.aux_loss = None
    validator.config = SimpleNamespace(steps=2)
    validator.parallel_dims = SimpleNamespace(
        cp_enabled=False, pp_enabled=False, dp_enabled=False, dp_cp_enabled=False
    )
    validator.parallelism = SimpleNamespace(full_dtensor=False)
    validator.loss_fn = loss
    validator.dl_config = StreamingTextDataLoaderConfig(sft_mode=True)
    validator._sample_loss = True
    validator._builtin_loss = loss
    validator._validation_dataloader = batches
    validator.validation_context = nullcontext
    log = Mock()
    validator.metrics_processor = SimpleNamespace(log_validation=log)
    with patch("torchtitan.components.validate.utils.device_type", "cpu"):
        if mask_padding and not include_mask:
            with pytest.raises(ValueError, match="physical token_mask"):
                validator.validate([model], step=8)
            return
        validator.validate([model], step=8)
    torch.testing.assert_close(
        torch.tensor(log.call_args.kwargs["loss"]), expected / 3, rtol=1e-6, atol=1e-7
    )
    assert model.head.weight.grad is None
    assert model.norm.final_hidden_z_loss_value is None


@pytest.mark.parametrize("mtp_weights", [None, [0.2, 0.4]])
@pytest.mark.parametrize("training", [False, True])
def test_final_hidden_penalty_is_added_once_to_main_scalar_and_gradient(
    mtp_weights: Any, training: Any
) -> None:
    from torchtitan.components.loss import ChunkedCELoss, MTPLoss

    torch.manual_seed(29)
    heads = 1 if mtp_weights is None else len(mtp_weights) + 1
    hidden_shape = (2, 4, 3) if heads == 1 else (heads, 2, 4, 3)
    hidden = torch.randn(hidden_shape, requires_grad=training)
    head = torch.nn.Linear(3, 7, bias=False)
    head.requires_grad_(training)
    reference_hidden = hidden.detach().clone().requires_grad_(training)
    reference_head = torch.nn.Linear(3, 7, bias=False)
    reference_head.load_state_dict(head.state_dict())
    reference_head.requires_grad_(training)
    labels = torch.tensor([[1, 2, -100, -100], [3, 4, 5, -100]])
    penalty_source = hidden if heads == 1 else hidden[0]
    penalty = (
        0.03 * torch.logsumexp(penalty_source.float().abs(), -1).square().sum() / 2
    )
    loss = (
        ChunkedCELoss(ChunkedCELoss.Config(num_chunks=3))
        if mtp_weights is None
        else MTPLoss(MTPLoss.Config(num_chunks=3, loss_weights=mtp_weights))
    )
    loss.lm_head = head
    calls = []

    def provider() -> Any:
        calls.append(True)
        return penalty

    loss.bind_final_hidden_z_loss(provider)
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        packed_targets = loss.pack_targets(
            labels, pre_shift_target_counts=(labels != IGNORE_INDEX).sum(-1)
        )
        actual = loss(
            hidden,
            packed_targets,
            batch_metadata=make_loss_metadata(packed_targets),
        )
        main_reference = reference_hidden if heads == 1 else reference_hidden[0]
        expected_penalty = (
            0.03 * torch.logsumexp(main_reference.float().abs(), -1).square().sum() / 2
        )
        expected_ce = 0
        main_ce = None
        for index, weight in enumerate(
            [1.0] + ([] if mtp_weights is None else mtp_weights)
        ):
            targets = labels if index == 0 else MTPLoss._shift_labels(labels, index)
            logits = reference_head(
                reference_hidden if heads == 1 else reference_hidden[index]
            )
            counts = (targets != IGNORE_INDEX).sum(-1)
            ce = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1),
                targets.flatten(),
                reduction="none",
                ignore_index=IGNORE_INDEX,
            ).view_as(targets)
            ce = (ce.sum(-1) / counts.clamp_min(1)).sum() / 2
            expected_ce = expected_ce + weight * ce
            if index == 0:
                main_ce = ce
        expected = expected_ce + expected_penalty
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(
        loss.components()["loss_ce"],
        main_ce + expected_penalty,
        atol=2e-6,
        rtol=1e-6,
    )
    if training:
        actual.backward()
        expected.backward()
        assert hidden.grad is not None
        assert reference_hidden.grad is not None
        torch.testing.assert_close(
            hidden.grad, reference_hidden.grad, atol=2e-6, rtol=1e-6
        )
        assert head.weight.grad is not None
        assert reference_head.weight.grad is not None
        torch.testing.assert_close(
            head.weight.grad, reference_head.weight.grad, atol=2e-6, rtol=1e-6
        )


def test_final_hidden_penalty_provider_is_skipped_for_shape_probe() -> None:
    labels = torch.tensor([[1, 2, 3]])
    logits = torch.randn(1, 3, 5, requires_grad=True)
    loss = CrossEntropyLoss(CrossEntropyLoss.Config())

    def provider() -> Never:
        raise AssertionError("metadata probes must not consume model penalties")

    loss.bind_final_hidden_z_loss(provider)
    with loss.metadata_probe():
        result = loss(logits, labels, batch_metadata=make_loss_metadata(labels))
    assert torch.isfinite(result)
