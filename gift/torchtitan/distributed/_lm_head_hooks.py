"""Recognize the hooks compatible with chunked LM-head optimization."""

from collections.abc import Callable
from types import MethodType
from typing import TypeAlias

import torch
from torch.distributed.fsdp import FSDPModule
from torch.nn.modules import module as module_hooks

HeadHooks: TypeAlias = tuple[tuple[Callable, ...], tuple[Callable, ...]]


def same_module_hook(hook: Callable, expected: Callable) -> bool:
    # Singleton sharding states register bound methods. Grouped states
    # register closures, which are treated as external hooks.
    return hook is expected or (
        isinstance(hook, MethodType)
        and isinstance(expected, MethodType)
        and hook.__self__ is expected.__self__
        and hook.__func__ is expected.__func__
    )


def head_output_hooks(
    head: torch.nn.Module, *, allow_output_cast: bool = False
) -> HeadHooks | None:
    if (
        head._backward_pre_hooks
        or (head._backward_hooks and not head._is_full_backward_hook)
        or module_hooks._global_forward_hooks
        or module_hooks._global_backward_pre_hooks
        or module_hooks._global_backward_hooks
    ):
        return None
    hooks = tuple(head._forward_hooks.values())
    if isinstance(head, FSDPModule):
        state = head._get_fsdp_state()
        if (
            not hooks
            or not same_module_hook(hooks[0], state._post_forward)
            or not allow_output_cast
            and state._mp_policy.output_dtype not in (None, torch.bfloat16)
        ):
            return None
        hooks = hooks[1:]
    return hooks, tuple(head._backward_hooks.values())


def head_exposes_logits(
    head: torch.nn.Module,
    observed: HeadHooks = ((), ()),
    *,
    allow_output_cast: bool = False,
) -> bool:
    """Whether native or unrecognized hooks need the public projection."""
    hooks = head_output_hooks(head, allow_output_cast=allow_output_cast)
    return hooks is None or any(
        len(actual) != len(expected)
        or any(
            not same_module_hook(hook, allowed)
            for hook, allowed in zip(actual, expected)
        )
        for actual, expected in zip(hooks, observed, strict=True)
    )


def head_has_non_native_forward_pre_hooks(
    head: torch.nn.Module, *, allow_hidden_z_loss_input: bool = False
) -> bool:
    if module_hooks._global_forward_pre_hooks:
        return True
    hooks = tuple(head._forward_pre_hooks.values())
    if allow_hidden_z_loss_input:
        hidden_z_loss = getattr(head, "_hidden_z_loss_input_hook", None)
        hooks = tuple(hook for hook in hooks if hook is not hidden_z_loss)
    if not isinstance(head, FSDPModule):
        return bool(hooks)
    return len(hooks) != 1 or not same_module_hook(
        hooks[0], head._get_fsdp_state()._pre_forward
    )
