"""Hand stock LM-head metrics from chunked CUDA CE to their producers."""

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
        main_rows: int,
    ) -> None:
        self.head = head
        self.hooks = hooks
        self.topk = topk if topk is not None and topk.should_capture() else None
        self.modelling = modelling
        self.k = self.topk.k if self.topk is not None else 0
        self.stats = modelling is not None and modelling.output_stats
        self.main_rows = main_rows
        self.project = head if modelling is None else self._project
        self.consume = self._consume if self.k or self.stats else cuda_ce
        self.softcap_cache: dict[tuple[float, torch.device], torch.Tensor] = {}

    @property
    def active(self) -> bool:
        return self.topk is not None or self.modelling is not None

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
            main_rows=self.main_rows if self.k else 0,
            topk=self.k,
            stats=self.stats,
            softcap_cache=self.softcap_cache,
        )
        if result is None:
            return None
        losses, ids, output, grad_output = result
        if self.stats:
            assert self.modelling is not None
            self.modelling.emit(logits, output, grad_output)
        if self.topk is not None:
            assert ids is not None
            self.topk.emit(ids)
        return losses

    def capture_reference(self, logits: torch.Tensor) -> None:
        if self.modelling is not None:
            self.modelling.capture_output(logits)
        if self.topk is not None:
            self.topk.capture_output(logits, self.main_rows)


def select_head_observation(
    head: torch.nn.Module, main_rows: int, *, allow_modelling: bool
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
    return True, HeadObservation(head, hooks, topk, modelling, main_rows)
