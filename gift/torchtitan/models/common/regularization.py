"""Model-agnostic training regularizers and magnitude control.

The grad-only auxiliary-loss splice (:class:`AddAuxiliaryLoss`), the hidden
z-loss on activation magnitudes, and tanh soft-capping of logits.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn

from torchtitan.config.schema.models.common.regularization import (
    HiddenZLoss,
    set_hidden_z_loss,
)

from torchtitan.models.common.aux_loss_math import hidden_z_loss

__all__ = [
    "AddAuxiliaryLoss",
    "HiddenZLoss",
    "attach_hidden_z_loss",
    "set_hidden_z_loss",
    "apply_softcap",
    "AuxLossState",
    "declare_aux_loss",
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
        module._hidden_token_mask = None
        module._hidden_chunk_row_counts = None
        cast(Any, module).pre_shift_target_counts = None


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


def requires_complete_hidden_row_counts(module: nn.Module) -> bool:
    """Generic hidden penalties need full-row physical counts under CP."""
    return module.training and any(
        kind.startswith("hidden_z_loss")
        and kind not in ("hidden_z_loss.w1", "hidden_z_loss.w3")
        for kind in getattr(module, _KINDS_ATTR, ())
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


def attach_hidden_z_loss(
    spec: HiddenZLoss, module: nn.Module
) -> torch.utils.hooks.RemovableHandle | None:
    """Register the hook that splices ``spec``'s z-loss into ``module``'s graph.

    The splice only rewrites the autograd graph. Masked hooks receive their
    physical validity at the actual decoder/block forward boundary, which
    also runs during activation checkpoint recomputation.
    """
    if spec.coef == 0.0:
        return None
    coef = spec.coef
    declare_aux_loss(module, "hidden_z_loss")

    if spec.on == "output":

        def _hook(mod, _args, output):
            if not mod.training:
                return output
            loss = hidden_z_loss(
                output,
                coef=coef,
                token_mask=hidden_token_mask(mod),
                num_leading_axes=getattr(
                    mod, "_hidden_z_loss_output_num_leading_axes", 0
                ),
                abs_zero_grad=spec.abs_zero_grad,
                row_token_counts=getattr(mod, "_hidden_chunk_row_counts", None),
            )
            return AddAuxiliaryLoss.apply(
                output,
                loss,
                *aux_loss_args(mod, "hidden_z_loss"),
            )

        handle = module.register_forward_hook(_hook)
        cleanup = getattr(module, "_hidden_mask_cleanup", None)
        if cleanup is not None:
            # Config attaches this output hook after the owner's constructor.
            # Release borrowed masks after every consumer, including this hook.
            module._hidden_mask_cleanup_handle.remove()
            module._hidden_mask_cleanup_handle = module.register_forward_hook(
                cleanup, always_call=True
            )
        return handle

    def _pre_hook(mod, args):
        if not mod.training:
            return args
        x = args[0]
        loss = hidden_z_loss(
            x,
            coef=coef,
            abs_zero_grad=spec.abs_zero_grad,
            token_mask=hidden_token_mask(mod),
            row_token_counts=getattr(mod, "_hidden_chunk_row_counts", None),
        )
        spliced = AddAuxiliaryLoss.apply(
            x,
            loss,
            *aux_loss_args(mod, "hidden_z_loss"),
        )
        return (spliced,) + args[1:]

    # The cap-zero LM-head CE path can reuse logits with this input-only hook.
    # Compare the live callable by identity, independent of its handle lifetime.
    module._hidden_z_loss_input_hook = _pre_hook
    return module.register_forward_pre_hook(_pre_hook)


def apply_softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    """Bound values to ``[-cap, cap]`` via ``cap * tanh(x / cap)``.

    Computed in float32 then cast back: ``tanh`` of a large low-precision
    quotient loses resolution near saturation. ``cap == 0.0`` disables the cap
    (exact identity, no dtype round-trip).
    """
    if cap == 0.0:
        return x
    return (cap * torch.tanh(x.float() / cap)).to(x.dtype)


def hidden_token_mask(module: nn.Module) -> torch.Tensor | None:
    """Bound physical validity; None means every input position is real."""
    return getattr(module, "_hidden_token_mask", None)


def bind_hidden_token_mask(
    owner: nn.Module, *, own_spec: HiddenZLoss | None = None
) -> None:
    """Rebind hook context inside the owner, including checkpoint recomputation.

    Keep names rather than module references: pipeline construction can copy
    the owner and prune layers. Each hook binds only that invocation's modules.
    Training and validation owners pass required keyword ``batch_metadata``.
    """
    consumer_paths = [
        name
        for name, child in owner.named_modules()
        if name
        and (
            any(
                (
                    kind.startswith("hidden_z_loss")
                    and kind not in ("hidden_z_loss.w1", "hidden_z_loss.w3")
                )
                or kind == "final_hidden_z_loss"
                for kind in getattr(child, _KINDS_ATTR, ())
            )
        )
    ]
    if (own_spec is not None and own_spec.coef != 0.0) or any(
        (
            kind.startswith("hidden_z_loss")
            and kind not in ("hidden_z_loss.w1", "hidden_z_loss.w3")
        )
        or kind == "final_hidden_z_loss"
        for kind in getattr(owner, _KINDS_ATTR, ())
    ):
        consumer_paths.insert(0, "")
        # The owner's config attaches its own hidden hook after construction.
        if not hasattr(owner, "_hidden_token_mask"):
            owner._hidden_token_mask = None
            owner._hidden_chunk_row_counts = None
    if not consumer_paths:
        return

    owner._hidden_mask_binding_stack = []

    def bind(module, args, kwargs):
        borrowed = []
        # A failed nested bind must release its own frame, not the outer one.
        module._hidden_mask_binding_stack.append(borrowed)
        metadata = kwargs["batch_metadata"]
        mask = metadata.token_mask
        for path in consumer_paths:
            try:
                child = module.get_submodule(path)
            except AttributeError:
                # A copied pipeline stage may have pruned this consumer.
                continue
            borrowed.append(
                (
                    child,
                    child._hidden_token_mask,
                    getattr(child, "pre_shift_target_counts", None),
                )
            )
            child._hidden_token_mask = mask
            if (
                "final_hidden_z_loss" in getattr(child, _KINDS_ATTR, ())
                and metadata.pre_shift_target_counts is not None
            ):
                child.pre_shift_target_counts = metadata.pre_shift_target_counts

    def release(module, args, output):
        stack = module._hidden_mask_binding_stack
        if not stack:
            return
        for child, mask, counts in reversed(stack.pop()):
            child._hidden_token_mask = mask
            if "final_hidden_z_loss" in getattr(child, _KINDS_ATTR, ()):
                child.pre_shift_target_counts = counts

    owner.register_forward_pre_hook(bind, with_kwargs=True, prepend=True)
    owner._hidden_mask_cleanup = release
    owner._hidden_mask_cleanup_handle = owner.register_forward_hook(
        release, always_call=True
    )


@contextmanager
def hidden_loss_chunk(
    module: nn.Module,
    *,
    token_start: int,
    token_end: int,
    batch_metadata=None,
    row_token_counts: torch.Tensor | None = None,
):
    """Borrow an LM-head chunk's mask and its full-invocation populations.

    The enclosing loss computes full-row counts once. This context also covers
    each chunk's internal backward, and restores exact incoming state on error.
    """
    active = "hidden_z_loss" in getattr(module, _KINDS_ATTR, ())
    if not active:
        yield
        return
    full_mask = getattr(batch_metadata, "token_mask", None)
    if full_mask is not None and row_token_counts is None:
        raise ValueError("Chunked hidden loss requires full row_token_counts")
    saved = (
        module._hidden_token_mask,
        module._hidden_chunk_row_counts,
    )
    try:
        if batch_metadata is not None:
            module._hidden_token_mask = (
                full_mask[:, token_start:token_end] if full_mask is not None else None
            )
        module._hidden_chunk_row_counts = row_token_counts
        yield
    finally:
        (
            module._hidden_token_mask,
            module._hidden_chunk_row_counts,
        ) = saved
