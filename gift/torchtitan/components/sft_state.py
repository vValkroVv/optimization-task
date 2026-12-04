"""Borrow the training state touched by SFT validation."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.loss import BaseLoss
from torchtitan.models.common.moe import MoE


@contextmanager
def preserve_sft_validation_state(
    model_parts: list[nn.Module],
    loss_fn: BaseLoss,
    *,
    aux_loss: AuxLossTracker | None = None,
    validator: Any = None,
) -> Iterator[None]:
    """Restore scratch accounting and exact bindings even after failure.

    Parameters, optimizer state and gradients are not copied. The caller keeps
    validation under its usual no-grad context and handles any EMA swap.
    """
    modules = list(dict.fromkeys(m for p in model_parts for m in p.modules()))
    training = [(module, module.training) for module in modules]
    missing = object()
    bindings: list[tuple[Any, str, Any]] = []
    tensors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    totals_dicts: list[tuple[dict, dict]] = []

    def save_tensor(value: Any) -> None:
        if isinstance(value, torch.Tensor) and id(value) not in tensors:
            tensors[id(value)] = (value, value.detach().clone())

    trackers = [aux_loss, getattr(validator, "aux_loss", None)]
    for tracker in trackers:
        if tracker is None:
            continue
        for state in tracker._states:
            for name in ("execution_scale", "totals"):
                save_tensor(getattr(state, name))

    for module in modules:
        if isinstance(module, MoE):
            save_tensor(module.tokens_per_expert_E)
        save_tensor(getattr(module, "swiglu_clip_counts", None))
        kinds = getattr(module, "_aux_loss_kinds", ())
        names = [
            "pre_shift_target_counts",
            "final_hidden_z_loss_value",
            "router_z_loss_mask",
            "router_z_loss_group",
            "_hidden_token_mask",
        ]
        if kinds:
            names += ["aux_loss_totals"]
            names += [f"aux_loss_scale_{kind.replace('.', '_')}" for kind in kinds]
        for name in names:
            value = getattr(module, name, missing)
            bindings.append((module, name, value))
            if name.startswith("aux_loss_scale"):
                save_tensor(value)
        totals = getattr(module, "aux_loss_totals", None)
        if totals is not None:
            # wire_aux_loss mutates this dictionary in place during lazy setup.
            totals_dicts.append((totals, totals.copy()))
            for value in totals.values():
                save_tensor(value)

    losses = [loss_fn]
    validation_loss = getattr(validator, "_builtin_loss", None)
    if validation_loss is not None and validation_loss is not loss_fn:
        losses.append(validation_loss)
    for loss in losses:
        for name in (
            "execution_scale",
            "_calls",
            "_call_outputs",
            "_committed_calls",
            "_final_hidden_z_loss_provider",
            "_in_metadata_probe",
            "lm_head",
        ):
            bindings.append((loss, name, getattr(loss, name, missing)))
    if validator is not None:
        bindings.append(
            (validator, "aux_loss", getattr(validator, "aux_loss", missing))
        )

    try:
        # Fresh containers keep the borrowed loss-accounting lists intact.
        for loss in losses:
            loss.reset_components()
        yield
    finally:
        with torch.no_grad():
            for value, saved in tensors.values():
                value.copy_(saved)
        for totals, saved in totals_dicts:
            totals.clear()
            totals.update(saved)
        for owner, name, value in bindings:
            if value is missing:
                if hasattr(owner, name):
                    delattr(owner, name)
            else:
                setattr(owner, name, value)
        for module, flag in training:
            module.training = flag
