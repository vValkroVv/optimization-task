"""Hand stock LM-head metrics from chunked CUDA CE to their producers."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from torchtitan.distributed._lm_head_hooks import (
    HeadHooks,
    head_output_hooks,
    same_module_hook,
)
from torchtitan.ops.cuda_ce import cuda_ce, cuda_ce_observed

if TYPE_CHECKING:
    from torchtitan.callbacks.sources.modelling_source import HeadModellingHook
    from torchtitan.callbacks.sources.trainer_source import HeadTopKHook


class HeadObservation:
    """One loss call's stock observers and device-local observation cache."""

    def __init__(
        self,
        head: torch.nn.Module,
        hooks: HeadHooks,
        topk: "HeadTopKHook | None",
        modelling: "HeadModellingHook | None",
        *,
        native_topk: bool = False,
    ) -> None:
        self.head = head
        self.hooks = hooks
        topk_active = topk is not None and topk.should_capture()
        self.native_topk = native_topk and topk_active
        self.topk = topk if topk_active and not native_topk else None
        self.modelling = modelling
        self.k = self.topk.k if self.topk is not None else 0
        self.output_stats = modelling is not None and modelling.output_stats
        self.grad_stats = modelling is not None and modelling.grad_stats
        self.softcap_cache: dict[tuple[float, torch.device], torch.Tensor] = {}

    @property
    def active(self) -> bool:
        return self.topk is not None or self.modelling is not None

    # Resolve bound methods without storing a reference cycle on the observer.
    @property
    def project(self) -> Callable[..., torch.Tensor]:
        return self.head if self.modelling is None else self._project

    @property
    def consume(
        self,
    ) -> Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor | None
    ]:
        if self.k or self.output_stats or self.grad_stats:
            return self._consume
        return cuda_ce

    def __enter__(self) -> None:
        for hook in (self.topk, self.modelling):
            if hook is not None:
                hook.deferred = True

    def __exit__(self, *exc) -> None:
        for hook in (self.topk, self.modelling):
            if hook is not None:
                hook.deferred = False
        if self.modelling is not None:
            self.modelling.projection = None
            self.modelling.grad_output = None
        self.softcap_cache.clear()

    def _project(self, hidden: torch.Tensor, **kwargs) -> torch.Tensor:
        logits = self.head(hidden, **kwargs)
        if self.modelling is not None:
            raw = self.modelling.projection
            self.modelling.projection = None
            # The stock full-backward hook wraps the projection in a protected
            # view. Drop that view before CE overwrites the original tensor.
            if (
                raw is not None
                and logits._base is raw
                and logits.shape == raw.shape
                and logits.stride() == raw.stride()
                and logits.storage_offset() == raw.storage_offset()
            ):
                return raw
        return logits

    def _consume(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        scales: torch.Tensor,
        cap: float,
    ) -> torch.Tensor | None:
        result = cuda_ce_observed(
            logits,
            labels,
            scales,
            cap,
            topk=self.k,
            stats=self.output_stats,
            grad_stats=self.grad_stats,
            raw_stats=self.output_stats or self.grad_stats,
            softcap_cache=self.softcap_cache,
        )
        if result is None:
            return None
        losses, ids, output, grad_output = result
        for hook in self.hooks[0]:
            if self.modelling is not None and hook is self.modelling:
                self.modelling.emit(logits, output, grad_output)
            elif self.topk is not None and hook is self.topk:
                assert ids is not None
                self.topk.emit(ids)
        return losses

    def capture_reference(self, logits: torch.Tensor) -> None:
        for hook in self.hooks[0]:
            if self.modelling is not None and hook is self.modelling:
                self.modelling.capture_output(self.head, logits)
            elif self.topk is not None and hook is self.topk:
                self.topk.capture_output(logits)


def select_head_observation(
    head: torch.nn.Module, *, allow_modelling: bool, native_topk: bool = False
) -> tuple[bool, HeadObservation | None]:
    """Return CE hook compatibility and any stock observers to hand off."""
    hooks = head_output_hooks(head)
    if hooks is None:
        return False, None
    forward, backward = hooks
    if not forward:
        return not backward, None
    if head._compiled_call_impl is not None or torch.compiler.is_compiling():
        return False, None

    from torchtitan.callbacks.sources.modelling_source import HeadModellingHook
    from torchtitan.callbacks.sources.trainer_source import HeadTopKHook

    topk = modelling = None
    for hook in forward:
        if type(hook) is HeadTopKHook and topk is None and not hook.deferred:
            topk = hook
        elif (
            type(hook) is HeadModellingHook
            and modelling is None
            and allow_modelling
            and hook.should_capture()
        ):
            modelling = hook
        else:
            return False, None
    if backward and (
        modelling is None
        or len(backward) != 1
        or not same_module_hook(backward[0], modelling.backward)
    ):
        return False, None
    return True, HeadObservation(head, hooks, topk, modelling, native_topk=native_topk)
