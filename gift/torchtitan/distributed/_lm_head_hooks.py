"""Recognize the hooks compatible with chunked LM-head optimization."""

from collections.abc import Callable
from types import MethodType
from typing import TypeAlias

import torch
from torch.distributed.fsdp import FSDPModule
from torch.nn.modules import module as module_hooks

HeadHooks: TypeAlias = tuple[tuple[Callable, ...], tuple[Callable, ...]]


def same_module_hook(hook: Callable, expected: Callable) -> bool:
    return hook is expected or (
        isinstance(hook, MethodType)
        and isinstance(expected, MethodType)
        and hook.__self__ is expected.__self__
        and hook.__func__ is expected.__func__
    )


def bind_fsdp2_head_hooks(head: FSDPModule) -> None:
    state = head._get_fsdp_state()
    if state._modules == (head,):
        return
    # Native FSDP2 registers one closure per module for each direction. The
    # enclosing handle identifies the group, not a hook on this module.
    handles = getattr(state._pre_forward_hook_handle, "handles", ())
    registrations = []
    for hooks in (head._forward_pre_hooks, head._forward_hooks):
        owned = [
            (handle.id, hooks[handle.id])
            for handle in handles
            if handle.hooks_dict_ref() is hooks and handle.id in hooks
        ]
        if len(owned) != 1:
            head._fsdp2_group_forward_hooks = None
            return
        registrations.append(owned[0])
    head._fsdp2_group_forward_hooks = tuple(registrations)


def _is_sharding_hook(head: FSDPModule, hook: Callable, *, pre: bool) -> bool:
    state = head._get_fsdp_state()
    if state._modules == (head,):
        return same_module_hook(
            hook, state._pre_forward if pre else state._post_forward
        )
    registrations = getattr(head, "_fsdp2_group_forward_hooks", None)
    if registrations is None:
        return False
    key, registered = registrations[0 if pre else 1]
    hooks = head._forward_pre_hooks if pre else head._forward_hooks
    return hook is registered and hooks.get(key) is registered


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
            or not _is_sharding_hook(head, hooks[0], pre=False)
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
    return len(hooks) != 1 or not _is_sharding_hook(head, hooks[0], pre=True)


def head_can_defer_softcap(head: torch.nn.Module, device: torch.device) -> bool:
    """Check whether an FSDP cast changes the precision of a BF16 head's softcap."""
    if not isinstance(head, FSDPModule):
        return True
    policy = head._get_fsdp_state()._mp_policy
    if policy.output_dtype != torch.bfloat16:
        return True

    # Native softcap sees the projection before the BF16 output cast. Autocast
    # controls linear's precision except for FP64 inputs, which it leaves alone.
    input_dtype = policy.param_dtype if policy.cast_forward_inputs else None
    if input_dtype != torch.float64 and torch.is_autocast_enabled(device.type):
        return torch.get_autocast_dtype(device.type) == torch.bfloat16
    return input_dtype in (None, torch.bfloat16)
