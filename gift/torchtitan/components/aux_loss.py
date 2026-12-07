"""Per-step lifecycle of every term the step's loss decomposes into."""

from typing import Any, cast

import torch
import torch.distributed._functional_collectives as funcol
import torch.distributed.distributed_c10d as c10d
from torch import nn

from torchtitan.distributed import ParallelDims
from torchtitan.models.common.regularization import (
    aux_loss_args,
    get_hidden_z_weight_requirements,
    needs_cp_full_token_mask,
    record_aux_loss,
    wire_aux_loss,
)

__all__ = ["AuxLossTracker"]


class AuxLossTracker:
    """Reset, scale and report every term the step's loss decomposes into.

    Two producers, one owner: model-side aux/z terms and the loss object's
    components (CE and optional MTP terms). Local invocation objectives share
    the executor's averaging weight; loss components arrive already scaled.
    Both open, reduce and get named in one place.

    """

    def __init__(
        self,
        model_parts: list[nn.Module],
        *,
        parallel_dims: ParallelDims,
        device: torch.device,
        loss_fn: Any = None,
    ) -> None:
        self._final_hidden_modules = [
            m
            for part in model_parts
            for m in part.modules()
            if "final_hidden_z_loss" in getattr(m, "_aux_loss_kinds", ())
        ]
        (
            self.needs_hidden_z_weights,
            self.needs_final_hidden_z_weights,
        ) = get_hidden_z_weight_requirements(model_parts)
        self.needs_cp_full_token_mask = needs_cp_full_token_mask(model_parts)
        self._parallel_dims = parallel_dims
        self._loss_fn = loss_fn
        # Declared, not discovered: see BaseLoss.declared_components.
        self._loss_names: tuple[str, ...] = (
            tuple(loss_fn.declared_components()) if loss_fn is not None else ()
        )
        pp_mesh = (
            parallel_dims.get_optional_mesh("pp") if parallel_dims.pp_enabled else None
        )
        self._states = [
            wire_aux_loss(
                part,
                device=device,
                pp_group=None if pp_mesh is None else pp_mesh.get_group(),
            )
            for part in model_parts
        ]
        if self._final_hidden_modules:
            if loss_fn is None:
                raise ValueError(
                    "Final hidden z-loss requires a built-in language loss."
                )
            loss_fn.bind_final_hidden_z_loss(self._consume_final_hidden_z_loss)

    def _consume_final_hidden_z_loss(self) -> torch.Tensor:
        """Consume the final hidden-state penalty exactly once."""
        penalties: list[torch.Tensor] = []
        for module in self._final_hidden_modules:
            value = getattr(module, "final_hidden_z_loss_value", None)
            if value is None:
                raise RuntimeError("Final hidden penalty was already consumed.")
            if not isinstance(value, torch.Tensor):
                raise TypeError("Final hidden penalty must be a tensor.")
            scale, total = aux_loss_args(module, "final_hidden_z_loss")
            if scale is None:
                raise RuntimeError("Final hidden loss scale is not wired.")
            penalty = value * scale
            penalties.append(penalty)
            recorded = penalty.detach()
            record_aux_loss(total, recorded.to(total.dtype))
            module.final_hidden_z_loss_value = None
        return cast(torch.Tensor, sum(penalties))

    def begin_step(self) -> None:
        """Open a step: zero the splices and the loss's own decomposition.

        One "start of step" for every term of the loss, which is the point of
        this object owning both: the totals carry between logs otherwise, and
        the trainer used to reset the two halves in two places.
        """
        for state in self._states:
            state.reset()
        if self._loss_fn is not None:
            self._loss_fn.reset_components()

    def keep_microbatches(self, losses: list[torch.Tensor]) -> None:
        """Drop the loss calls that were not microbatches of this step.

        On its first ``schedule.step`` the pipeline runs the loss once more on
        the last stage to learn the gradient shapes; that call never enters the
        schedule's ``losses``, and where it lands among the real microbatches
        is a torch implementation detail — so the calls are matched against
        ``losses`` themselves, not counted.
        """
        if self._loss_fn is not None:
            self._loss_fn.keep_microbatches(losses)

    def set_execution_scale(self, scale: float) -> None:
        """Set the executor's averaging weight before forward or internal backward."""
        for state in self._states:
            state.execution_scale.fill_(scale)
        if self._loss_fn is not None:
            self._loss_fn.execution_scale = scale

    def _loss_metrics(self) -> dict[str, float]:
        """Reduce the loss components together over the loss mesh.

        Only the final pipeline stage produces these components. Read the
        reduced vector once instead of synchronizing the host per component.
        """
        if self._loss_fn is None:
            return {}
        produced = self._loss_fn.components()
        names = [name for name in self._loss_names if produced.get(name) is not None]
        if not names:
            return {}
        mesh = (
            self._parallel_dims.get_optional_mesh("loss")
            if self._parallel_dims.dp_cp_enabled
            else None
        )
        if mesh is None:
            return {f"loss/train/{name}": float(produced[name]) for name in names}

        local_values = []
        for name in names:
            value = produced[name].detach()
            local_values.append(value.reshape(()))
        values = funcol.all_reduce(
            torch.stack(local_values), reduceOp=c10d.ReduceOp.SUM.name, group=mesh
        )
        return {
            f"loss/train/{name}": value for name, value in zip(names, values.tolist())
        }

    def metrics(self) -> dict[str, float]:
        """Reduce every term of the step's loss and name it.

        Both halves of the decomposition leave through here: model-side
        totals (``aux/*``) and the loss object's already normalized components
        (``loss/train/*``). The final hidden penalty contributes to the main scalar
        and is also reported among the model-side totals.

        Deliberately published through the trainer's ``metrics_processor``,
        not the callback emitter: these are core telemetry of the loss, they
        exist with callbacks disabled (the emitter then does not run at all),
        and they live on the trainer's ``log_freq`` cadence, not on the
        emitter's every-step one.
        """
        parallel_dims = self._parallel_dims
        reported: dict[str, float] = {}
        for state in self._states:
            if not state.names:
                continue
            # Reduce data ranks, then gather names across pipeline stages.
            # Each name is non-zero only on its owning stage.
            groups = (
                [parallel_dims.get_optional_mesh("loss")]
                if parallel_dims.dp_cp_enabled
                else []
            )
            if parallel_dims.pp_enabled:
                groups.append(parallel_dims.get_optional_mesh("pp"))
            values = state.totals
            for group in filter(None, groups):
                values = funcol.all_reduce(
                    values, reduceOp=c10d.ReduceOp.SUM.name, group=group
                )
            for name, value in zip(state.names, values.tolist()):
                reported[f"aux/{name}"] = value
                # Per-layer says where a term grows; the `kind` total, summed from
                # the reduced numbers, is what compares against the loss.
                key = f"aux/{name.split('/', 1)[0]}"
                reported[key] = reported.get(key, 0.0) + value
        return reported | self._loss_metrics()
