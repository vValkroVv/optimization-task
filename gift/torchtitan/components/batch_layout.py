"""Flatten token rows for CP while retaining their original sample identities.

Shared VARLEN CP preparation uses this layout after global document boundaries
are built. Losses and regularizers retain their original-row normalization.
"""

import torch
import torch.nn.functional as F


def flatten_token_rows(
    tensor: torch.Tensor,
    *,
    padding: int = 0,
    padding_value: int | float | bool | None = None,
) -> torch.Tensor:
    """Apply row-major flattening and sequence padding to [B,S,...] tensors."""
    if tensor.ndim < 2 or type(padding) is not int or padding < 0:
        raise ValueError("Token layout requires [B,S,...] and nonnegative flat padding")
    tensor = tensor.flatten(0, 1).unsqueeze(0)
    if padding:
        if padding_value is None:
            raise ValueError("Token padding requires an explicit padding value")
        tensor = F.pad(
            tensor,
            (0, 0) * (tensor.ndim - 2) + (0, padding),
            value=padding_value,
        )
    return tensor


def flatten_cp_batch(
    tensors: dict[str, torch.Tensor | None],
    *,
    sequence_shape: tuple[int, int],
    device: torch.device,
    padding: int,
    padding_values: dict[str, int | float | bool | None],
) -> dict[str, torch.Tensor | None]:
    """Lay out aligned [B,S,...] fields as [1,B*S+padding,...] in row order.

    With padding, each present tensor needs a fill value. Optional fields stay
    None, and aliases share the result when they use the same padding.
    """
    if len(sequence_shape) != 2 or min(sequence_shape) < 1:
        raise ValueError(
            f"Expected nonempty sequence shape [B,S], got {sequence_shape}"
        )
    result = tensors.copy()
    laid_out: dict[tuple[int, int | float | bool | None], torch.Tensor] = {}
    for name, value in tensors.items():
        if value is None:
            continue
        if value.shape[:2] != sequence_shape:
            raise ValueError(
                f"CP field {name!r} has shape {tuple(value.shape)}, "
                f"expected leading dimensions {tuple(sequence_shape)}"
            )
        if value.device != device:
            raise ValueError(
                f"CP field {name!r} is on {value.device}, expected {device}"
            )
        padding_value = padding_values.get(name) if padding else None
        if padding and padding_value is None:
            raise ValueError(f"CP field {name!r} requires a padding value")
        key = (id(value), padding_value)
        if key not in laid_out:
            laid_out[key] = flatten_token_rows(
                value, padding=padding, padding_value=padding_value
            )
        result[name] = laid_out[key]
    return result
