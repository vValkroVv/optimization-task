"""One local embedding lookup for MTP windows with replicated weights."""

from functools import wraps

import torch.nn.functional as F

from torchtitan.protocols.cp_layout import CPModuleLayout


def apply_embedding_window(embedding) -> None:
    """Install a local-window lookup inside the module's FSDP forward hooks.

    Ordinary calls retain their configured forward. Window calls embed real
    local IDs once and pad missing future tokens with zero vectors. Hidden-z
    regularizes only the reference window; future tokens belong to other ranks.
    """
    if getattr(embedding, "_embedding_window_enabled", False):
        return
    original_forward = embedding.forward

    @wraps(original_forward)
    def forward(input, *, reference=None, output_length=None):
        if reference is None:
            return original_forward(input)
        return _embed_window(
            input,
            embedding.weight,
            output_length=output_length,
            padding_idx=embedding.padding_idx,
        )

    embedding.forward = forward
    embedding.hidden_z_loss_output_slice = _hidden_z_loss_output_slice
    embedding._embedding_window_enabled = True
    embedding._cp_activation_layout = CPModuleLayout(window_reference_kwarg="reference")


def _hidden_z_loss_output_slice(output, kwargs):
    reference = kwargs.get("reference")
    if reference is None:
        return output
    return output[:, : reference.shape[1]]


def _embed_window(ids, weight, *, output_length, padding_idx=None):
    if ids.ndim != 2:
        raise ValueError("Local embedding IDs must have shape [B, S].")
    if output_length is None or not 0 < ids.shape[1] <= output_length:
        raise ValueError("Embedding IDs must fit the requested output length.")
    length = ids.shape[1]
    if length == output_length:
        return F.embedding(ids, weight, padding_idx=padding_idx)
    padded_ids = F.pad(ids, (0, output_length - length))
    result = F.embedding(padded_ids, weight, padding_idx=padding_idx)
    result[:, length:].zero_()
    return result
