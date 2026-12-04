"""Z-loss on final hidden states before the final norm."""

import torch
from torch import nn

from torchtitan.models.common.aux_loss_math import final_hidden_z_loss
from torchtitan.models.common.regularization import (
    declare_aux_loss,
    hidden_token_mask,
)
from torchtitan.protocols.batch import BatchMetadata


def attach_final_hidden_z_loss(
    module: nn.Module,
    *,
    coef: float,
    use_forward_hook: bool = True,
) -> torch.utils.hooks.RemovableHandle | None:
    """Regularize hidden states before the model's final norm."""
    if coef == 0:
        return None
    declare_aux_loss(module, "final_hidden_z_loss")
    if not use_forward_hook:
        return None

    def hook(mod, args):
        capture_final_hidden_z_loss(
            mod,
            args[0],
            None,
            coef=coef,
        )
        return args

    return module.register_forward_pre_hook(hook)


def capture_final_hidden_z_loss(
    module: nn.Module,
    hidden: torch.Tensor,
    batch_metadata: BatchMetadata | None,
    *,
    coef: float,
) -> None:
    """Capture the deferred penalty without binding batch tensors to the norm."""
    counts = (
        batch_metadata.pre_shift_target_counts
        if batch_metadata is not None
        else getattr(module, "pre_shift_target_counts", None)
    )
    token_mask = (
        batch_metadata.token_mask
        if batch_metadata is not None
        else hidden_token_mask(module)
    )
    if counts is None:
        raise ValueError("Final hidden z-loss requires raw pre-shift target counts")
    if counts.shape != hidden.shape[:1]:
        raise ValueError("Final hidden z-loss requires one raw count per input row")
    module.final_hidden_z_loss_value = final_hidden_z_loss(
        hidden,
        counts,
        coef=coef,
        token_mask=token_mask,
    )
