"""Model-agnostic training regularizers and magnitude control.

The grad-only auxiliary-loss splice (:class:`AddAuxiliaryLoss`), the hidden
z-loss on activation magnitudes, and tanh soft-capping of logits.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.config.schema.models.common.regularization import (
    HiddenZLoss,
    set_hidden_z_loss,
)

from torchtitan.models.common.aux_loss_math import hidden_z_loss
from torchtitan.protocols.batch import (
    BatchMetadata,
    HiddenZWeights,
    batch_metadata_scope as hidden_z_loss_sequence,
    current_batch_metadata,
)

__all__ = [
    "AddAuxiliaryLoss",
    "HiddenZLoss",
    "attach_hidden_z_loss",
    "set_hidden_z_loss",
    "apply_softcap",
    "AuxLossState",
    "declare_aux_loss",
    "get_hidden_z_weight_requirements",
    "needs_cp_full_token_mask",
    "wire_aux_loss",
]

_KINDS_ATTR = "_aux_loss_kinds"
_SCALE_ATTR = "aux_loss_scale"
_TOTALS_ATTR = "aux_loss_totals"


@dataclass
class AuxLossState:
    """Splice weight and per-name totals for one model part.

    ``totals`` is one flat vector each splice views into, so a reset is one
    kernel and a reduce is one collective.
    """

    names: list[str]
    totals: torch.Tensor
    execution_scale: torch.Tensor

    def reset(self) -> None:
        self.totals.zero_()


def declare_aux_loss(module: nn.Module, *kinds: str) -> None:
    """Register ``module`` as splicing aux/z terms of these ``kinds``."""
    kept = getattr(module, _KINDS_ATTR, ())
    setattr(module, _KINDS_ATTR, kept + tuple(k for k in kinds if k not in kept))
    if not hasattr(module, _TOTALS_ATTR):
        setattr(module, _TOTALS_ATTR, {})


def get_hidden_z_weight_requirements(
    model_parts: list[nn.Module],
) -> tuple[bool, bool]:
    """Resolve intermediate/final weight consumers once after runtime setup."""
    loss_kinds = {
        kind
        for part in model_parts
        for module in part.modules()
        for kind in getattr(module, _KINDS_ATTR, ())
    }
    return (
        any(
            kind.startswith("hidden_z_loss")
            and kind not in ("hidden_z_loss.w1", "hidden_z_loss.w3")
            for kind in loss_kinds
        ),
        "final_hidden_z_loss" in loss_kinds,
    )


def needs_cp_full_token_mask(model_parts: list[nn.Module]) -> bool:
    """Resolve the installed projections' mask requirement once after setup."""
    return any(
        getattr(module, "_needs_cp_full_token_mask", False)
        for part in model_parts
        for module in part.modules()
    )


def wire_aux_loss(
    model: nn.Module,
    *,
    device: torch.device,
    pp_group: dist.ProcessGroup | None = None,
) -> AuxLossState:
    """Point every declared splice in ``model`` at a shared scale and its total.

    Unwired, splices weigh 1.0 and record nothing, so a model used outside the
    trainer is unaffected. ``pp_group`` unions the names across stages once, so
    the per-step reduce lines up -- a rank owns only its own stage's modules.
    """
    execution_scale = torch.ones((), device=device)
    owned: dict[str, tuple[nn.Module, str]] = {}
    for fqn, module in model.named_modules():
        for kind in getattr(module, _KINDS_ATTR, ()):
            base, dot, suffix = kind.partition(".")
            owned[f"{base}/{fqn or '<root>'}{dot}{suffix}"] = (module, kind)

    names = set(owned)
    if pp_group is not None:
        per_stage: list = [None] * dist.get_world_size(pp_group)
        dist.all_gather_object(per_stage, sorted(names), group=pp_group)
        names = set().union(*per_stage)

    # Sorted: the reduce is positional, so every rank must order names alike.
    ordered = sorted(names)
    totals = torch.zeros(len(ordered), device=device)
    for index, name in enumerate(ordered):
        if name in owned:
            module, kind = owned[name]
            getattr(module, _TOTALS_ATTR)[kind] = totals[index]  # a view
            setattr(module, f"{_SCALE_ATTR}_{kind.replace('.', '_')}", execution_scale)
    return AuxLossState(
        names=ordered,
        totals=totals,
        execution_scale=execution_scale,
    )


def aux_loss_args(
    module: nn.Module, kind: str
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """``(scale, total)`` for one splice, or ``(None, None)`` when unwired."""
    scale = getattr(module, f"{_SCALE_ATTR}_{kind.replace('.', '_')}", None)
    if scale is None:
        return None, None
    return scale, getattr(module, _TOTALS_ATTR)[kind]


# Opaque: dynamo rejects side effects escaping an autograd.Function. Mutating:
# a result-free op declaring none is dead code, and inductor drops it.
@torch.library.custom_op("torchtitan::record_aux_loss", mutates_args={"total"})
def record_aux_loss(total: torch.Tensor, value: torch.Tensor) -> None:
    total.add_(value)


@record_aux_loss.register_fake
def _(total: torch.Tensor, value: torch.Tensor) -> None:
    return None


def requires_physical_token_mask(
    module: nn.Module, *, include_capacity: bool = True, include_embeddings: bool = True
) -> bool:
    """Whether this invocation has an active consumer of physical validity."""
    return bool(
        (
            include_embeddings
            and getattr(module, "_requires_embedding_token_mask", False)
        )
        or "final_hidden_z_loss" in getattr(module, _KINDS_ATTR, ())
        or (
            module.training
            and any(
                kind.startswith("hidden_z_loss")
                for kind in getattr(module, _KINDS_ATTR, ())
            )
        )
        or getattr(module, "needs_token_mask", False)
        or (include_capacity and getattr(module, "needs_capacity_mask", False))
        or hasattr(module, "router_balance_without_prefix")
    )


# While True, the splices record nothing. Pipeline metadata inference runs a
# real forward+backward with inputs materialized as ``torch.empty``; the aux
# values computed off that garbage are noise (NaN in the step-1 totals was
# the tell) and must not enter the step's accounting. Toggled only by
# ``suppress_aux_recording``; read eagerly in the splice backward, so it must
# not be flipped around a torch.compile'd region.
_SUPPRESS_RECORDING = False


@contextmanager
def suppress_aux_recording():
    """No splice records while active: for the pipeline metadata probe."""
    global _SUPPRESS_RECORDING
    previous = _SUPPRESS_RECORDING
    _SUPPRESS_RECORDING = True
    try:
        yield
    finally:
        _SUPPRESS_RECORDING = previous


class AddAuxiliaryLoss(torch.autograd.Function):
    """Route an auxiliary scalar into the backward graph without changing the forward value.

    ``forward`` returns ``x`` unchanged; ``backward`` sends a gradient of ones to ``loss``.
    The net effect on gradients is identical to ``total = main_loss + loss``, but the
    reported ``main_loss`` scalar stays clean (the aux is grad-only).
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        loss: torch.Tensor,
        scale: torch.Tensor | None = None,
        total: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert loss.numel() == 1
        ctx.save_for_backward(loss)
        # On ctx: both are mutated in place, which trips the version counter that
        # save_for_backward keeps.
        ctx.scale, ctx.total = scale, total
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (loss,) = ctx.saved_tensors
        scale, total = ctx.scale, ctx.total
        # The executor supplies DP, accumulation and schedule averaging once.
        # grad_output cannot scale an independently injected auxiliary gradient.
        weight = (
            torch.ones_like(loss) if scale is None else torch.ones_like(loss) * scale
        )
        if total is not None and not _SUPPRESS_RECORDING:
            # Here, not in forward: backward runs once per microbatch, forward
            # twice under AC. Weighted, so the sum is the term's real pull.
            value = loss.detach() * weight
            record_aux_loss(total, value.to(total.dtype))
        grad_loss = weight if ctx.needs_input_grad[1] else None
        return grad_output, grad_loss, None, None


def _hidden_z_loss_for_activation(
    module: nn.Module,
    value: torch.Tensor,
    metadata: BatchMetadata,
    spec: HiddenZLoss,
    *,
    num_leading_axes: int = 0,
) -> torch.Tensor:
    compute = getattr(module, "_compute_hidden_z_loss", None)
    if compute is not None:
        return compute(value, metadata=metadata, spec=spec)
    return hidden_z_loss(
        value,
        coef=spec.coef,
        token_mask=metadata.token_mask,
        num_leading_axes=num_leading_axes,
        abs_zero_grad=spec.abs_zero_grad,
        weights=metadata.hidden_z_weights.intermediate,
    )


def attach_hidden_z_loss(
    spec: HiddenZLoss, module: nn.Module
) -> torch.utils.hooks.RemovableHandle | None:
    """Register the hook that splices ``spec``'s z-loss into ``module``'s graph.

    The splice only rewrites the autograd graph. Masked hooks receive their
    physical validity from explicit forward metadata or the enclosing decoder/block
    scope, which also runs during activation checkpoint recomputation.
    """
    if spec.coef == 0.0:
        return None
    declare_aux_loss(module, "hidden_z_loss")

    if spec.on == "output":

        def _hook(mod, _args, kwargs, output):
            if not mod.training:
                return output
            output_slice = getattr(mod, "hidden_z_loss_output_slice", None)
            loss_output = (
                output if output_slice is None else output_slice(output, kwargs)
            )
            metadata = resolve_hidden_batch_metadata(kwargs.get("batch_metadata"))
            loss = _hidden_z_loss_for_activation(
                mod,
                loss_output,
                metadata,
                spec,
                num_leading_axes=getattr(
                    mod, "_hidden_z_loss_output_num_leading_axes", 0
                ),
            )
            return AddAuxiliaryLoss.apply(
                output,
                loss,
                *aux_loss_args(mod, "hidden_z_loss"),
            )

        return module.register_forward_hook(_hook, with_kwargs=True)

    def _pre_hook(mod, args, kwargs):
        if not mod.training:
            return args, kwargs
        x = args[0]
        metadata = resolve_hidden_batch_metadata(kwargs.get("batch_metadata"))
        loss = _hidden_z_loss_for_activation(mod, x, metadata, spec)
        spliced = AddAuxiliaryLoss.apply(
            x,
            loss,
            *aux_loss_args(mod, "hidden_z_loss"),
        )
        return (spliced,) + args[1:], kwargs

    # The cap-zero LM-head CE path can reuse logits with this input-only hook.
    # Compare the live callable by identity, independent of its handle lifetime.
    module._hidden_z_loss_input_hook = _pre_hook
    return module.register_forward_pre_hook(_pre_hook, with_kwargs=True)


def apply_softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    """Bound values to ``[-cap, cap]`` via ``cap * tanh(x / cap)``.

    Computed in float32 then cast back: ``tanh`` of a large low-precision
    quotient loses resolution near saturation. ``cap == 0.0`` disables the cap
    (exact identity, no dtype round-trip).
    """
    if cap == 0.0:
        return x
    return (cap * torch.tanh(x.float() / cap)).to(x.dtype)


def resolve_hidden_batch_metadata(
    metadata: BatchMetadata | None = None,
) -> BatchMetadata:
    """Prefer explicit forward metadata; nested hooks borrow the current scope."""
    if metadata is None:
        metadata = current_batch_metadata()
    return metadata if metadata is not None else BatchMetadata()


@contextmanager
def hidden_loss_chunk(
    *,
    token_start: int,
    token_end: int,
    weights: torch.Tensor | None,
    token_mask: torch.Tensor | None = None,
):
    """Scope prepared chunk weights; None leaves the caller's scope unchanged."""
    if weights is None:
        yield
        return
    chunk = BatchMetadata(
        token_mask=token_mask[:, token_start:token_end]
        if token_mask is not None
        else None,
        hidden_z_weights=HiddenZWeights(intermediate=weights[:, token_start:token_end]),
    )
    with hidden_z_loss_sequence(chunk):
        yield
