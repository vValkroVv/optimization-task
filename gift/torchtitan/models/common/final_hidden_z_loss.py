"""Z-loss on final hidden states before the final norm."""

import torch
from torch import nn

from torchtitan.models.common.aux_loss_math import hidden_z_loss
from torchtitan.models.common.regularization import (
    declare_aux_loss,
    resolve_hidden_batch_metadata,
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
    metadata = resolve_hidden_batch_metadata(batch_metadata)
    weights = metadata.hidden_z_weights.final
    if weights is None:
        raise ValueError("Final hidden z-loss requires weights prepared with the batch")
    module.final_hidden_z_loss_value = hidden_z_loss(
        hidden,
        coef=coef,
        token_mask=metadata.token_mask,
        weights=weights,
    )
