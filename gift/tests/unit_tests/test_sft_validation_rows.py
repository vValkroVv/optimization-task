"""SFT evaluation pools complete row losses over all original rows."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from tests.unit_tests.sft_validation_helpers import _Model, _validator
from torchtitan.components.loss import CrossEntropyLoss


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("z_loss_coeff", [0.0, 0.2])
def test_sft_validation_pools_rows_across_unequal_batches(empty, z_loss_coeff):
    generator = torch.Generator().manual_seed(91)
    logits = [
        torch.randn(2, 3, 5, generator=generator),
        torch.randn(1, 3, 5, generator=generator),
    ]
    labels = [
        torch.tensor([[1, -100, -100], [-100, -100, -100]]),
        torch.tensor([[2, 3, 4]]),
    ]
    if empty:
        labels = [torch.full_like(value, -100) for value in labels]
    # Raw stored MAIN counts can exceed the surviving shifted targets.
    counts = [torch.tensor([2, 0]), torch.tensor([4])]
    batches = [
        (
            {
                "input": pred,
                "pre_shift_target_counts": count,
                "token_mask": torch.ones_like(lab, dtype=torch.bool),
                "token_labels_mask": lab.ne(-100),
            },
            lab,
        )
        for pred, lab, count in zip(logits, labels, counts)
    ]
    validator = _validator(batches)
    validator.loss_fn = validator._builtin_loss = CrossEntropyLoss.Config(
        z_loss_eps=z_loss_coeff
    ).build()
    with patch("torchtitan.components.validate.utils.device_type", "cpu"):
        validator.validate([_Model()], 7)
    expected = torch.tensor(0.0)
    for pred, lab, count in zip(logits, labels, counts):
        ce = F.cross_entropy(
            pred.flatten(0, 1), lab.flatten(), reduction="none"
        ).view_as(lab)
        z = pred.float().logsumexp(-1).square().masked_fill(lab == -100, 0)
        expected += ((ce + z_loss_coeff * z).sum(-1) / count.clamp_min(1)).sum()
    expected /= 3
    actual = validator.metrics_processor.log_validation.call_args.kwargs["loss"]
    torch.testing.assert_close(torch.tensor(actual), expected)


def test_validation_restores_training_state_on_failure():
    validator = _validator(
        [
            (
                {
                    "input": torch.zeros(1, 3, 5),
                    "token_mask": torch.ones(1, 3, dtype=torch.bool),
                    "token_labels_mask": torch.ones(1, 3, dtype=torch.bool),
                    "pre_shift_target_counts": torch.tensor([3], dtype=torch.int64),
                },
                torch.zeros(1, 3, dtype=torch.int64),
            )
        ]
    )
    validator.loss_fn = validator._builtin_loss = CrossEntropyLoss.Config().build()
    model = _Model()
    calls = validator.loss_fn._calls
    rng = torch.get_rng_state()
    with patch.object(model, "forward", side_effect=RuntimeError("validation failure")):
        with patch("torchtitan.components.validate.utils.device_type", "cpu"):
            with pytest.raises(RuntimeError, match="validation failure"):
                validator.validate([model], 7)
    assert validator.loss_fn._calls is calls
    assert model.training
    torch.testing.assert_close(torch.get_rng_state(), rng)
