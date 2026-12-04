"""Inspect the live module hooks that affect chunked LM-head optimization."""

from collections.abc import Callable
from types import MethodType
from typing import TYPE_CHECKING

import torch
from torch.distributed.fsdp import FSDPModule
from torch.nn.modules import module as module_hooks

if TYPE_CHECKING:
    from .gfsdp._state import GFSDPState


def _same_hook(hook: Callable, expected: Callable | None) -> bool:
    # Singleton sharding states register bound methods. Grouped states
    # register closures, which are deliberately treated as external hooks.
    return hook is expected or (
        isinstance(hook, MethodType)
        and isinstance(expected, MethodType)
        and hook.__self__ is expected.__self__
        and hook.__func__ is expected.__func__
    )


def _has_other_output_hooks(
    head: torch.nn.Module,
    native_forward: Callable | None,
    forward_observers: tuple[Callable, ...],
    backward_observer: Callable | None,
) -> bool:
    return bool(
        head._backward_pre_hooks
        or module_hooks._global_forward_hooks
        or module_hooks._global_backward_pre_hooks
        or module_hooks._global_backward_hooks
        or head._backward_hooks
        and (
            len(head._backward_hooks) != 1
            or not head._is_full_backward_hook
            or not _same_hook(
                next(iter(head._backward_hooks.values())), backward_observer
            )
        )
        or native_forward is not None
        and forward_observers
        and not _same_hook(next(iter(head._forward_hooks.values())), native_forward)
        or any(
            not _same_hook(hook, native_forward)
            and not any(hook is observer for observer in forward_observers)
            for hook in head._forward_hooks.values()
        )
    )


def head_exposes_logits(
    head: torch.nn.Module,
    *,
    forward_observers: tuple[Callable, ...] = (),
    backward_observer: Callable | None = None,
) -> bool:
    """Whether output hooks or the FSDP output cast rule out in-place CUDA CE."""
    native_forward = None
    if isinstance(head, FSDPModule):
        state = head._get_fsdp_state()
        if state._mp_policy.output_dtype not in (None, torch.bfloat16):
            return True
        native_forward = state._post_forward
    return _has_other_output_hooks(
        head, native_forward, forward_observers, backward_observer
    )


def _has_other_input_hooks(
    head: torch.nn.Module,
    native_forward_pre: Callable | None,
    hidden_z_loss_input: Callable | None = None,
) -> bool:
    if module_hooks._global_forward_pre_hooks:
        return True
    native_seen = False
    for hook in head._forward_pre_hooks.values():
        if hook is hidden_z_loss_input:
            continue
        if native_seen or not _same_hook(hook, native_forward_pre):
            return True
        native_seen = True
    return False


def head_has_non_native_forward_pre_hooks(
    head: torch.nn.Module, *, allow_hidden_z_loss_input: bool
) -> bool:
    """A pre-hook can change the projection or observe its storage via another hook."""
    native_forward_pre = (
        head._get_fsdp_state()._pre_forward if isinstance(head, FSDPModule) else None
    )
    hidden_z_loss_input = (
        getattr(head, "_hidden_z_loss_input_hook", None)
        if allow_hidden_z_loss_input
        else None
    )
    return _has_other_input_hooks(head, native_forward_pre, hidden_z_loss_input)


def has_only_native_gfsdp_hooks(
    head: torch.nn.Module,
    state: "GFSDPState",
    *,
    forward_observers: tuple[Callable, ...] = (),
    backward_observer: Callable | None = None,
) -> bool:
    """Require both native hooks and allow explicitly recognized observers."""
    return (
        len(head._forward_pre_hooks) == 1
        and not _has_other_input_hooks(head, state._pre_forward)
        and sum(
            _same_hook(hook, state._post_forward)
            for hook in head._forward_hooks.values()
        )
        == 1
        and not _has_other_output_hooks(
            head, state._post_forward, forward_observers, backward_observer
        )
    )
