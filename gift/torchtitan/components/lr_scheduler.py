# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from collections.abc import Callable, Iterator
from typing import Any, TypeAlias

from torch.distributed.checkpoint.stateful import Stateful
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from torchtitan.config.schema.components.lr_scheduler import LRSchedulersContainerConfig
from torchtitan.components.optimizer import OptimizersContainer
from torchtitan.config import Configurable

__all__ = [
    "LRSchedulersContainer",
]


class LRSchedulersContainer(Stateful, Configurable):
    """Container for multiple learning rate schedulers.

    This class is used to wrap multiple LRSchedulers into a single object that can be
    used to reduce the complexity of the training loop. This mimics the behavior of
    ``torch.optim.lr_scheduler.LRScheduler``. The design concept is the same as
    ``OptimizersContainer``. This class currently only supports ``LambdaLR``.

    **Note**
    Users who want to customize the lr_scheduler behavior can inherit from this class and
    extend the functionality as needed. The following methods must follow the same
    signature as ``torch.optim.lr_scheduler.LRScheduler`` class: ``step()``, ``state_dict()``,
    ``load_state_dict()``.

    **Limitations**
    This class assumes all the lr schedulers are the same. There is no easy way to support
    resharding for multiple different LRSchedulers because LRScheduler.state_dict() is not
    resharding friendly. Therefore, the limitation is used to allow TorchTitan to support
    lr scheduler resharding.

    Args:
        optimizers (OptimizersContainer): The corresponding optimizers for the lr_schedulers.
    """

    Config: TypeAlias = LRSchedulersContainerConfig

    schedulers: list[LRScheduler]

    def __init__(self, optimizers: OptimizersContainer, lr_lambda: Callable) -> None:
        assert len(optimizers) > 0, (
            "Must have at least one optimizer to create LRScheduler"
        )

        self.schedulers = [LambdaLR(optimizer, lr_lambda) for optimizer in optimizers]

    def __iter__(self) -> Iterator[LRScheduler]:
        return iter(self.schedulers)

    def __len__(self) -> int:
        return len(self.schedulers)

    def step(self) -> None:
        for scheduler in self.schedulers:
            scheduler.step()

    def state_dict(self) -> dict[str, Any]:
        # While there may be multiple schedulers, we only save the first one because
        # the state_dict is the same for all. See the limitations section in the
        # docstring.
        return self.schedulers[0].state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for scheduler in self.schedulers:
            num_groups = len(scheduler.optimizer.param_groups)
            for key in ("base_lrs", "_last_lr", "lr_lambdas"):
                if key in state_dict and (
                    not isinstance(state_dict[key], (list, tuple))
                    or len(state_dict[key]) != num_groups
                ):
                    raise ValueError(
                        f"scheduler {key} does not match the target optimizer's "
                        f"{num_groups} parameter groups; resume requires a "
                        "compatible group layout"
                    )
        for scheduler in self.schedulers:
            scheduler.load_state_dict(copy.deepcopy(state_dict))

    def position_only_load_state(self) -> Stateful:
        """Load schedule progress for an optimizer import with new LR groups."""
        return _SchedulerPositionState(self)


class _SchedulerPositionState:
    def __init__(self, container: LRSchedulersContainer) -> None:
        self.container = container

    def state_dict(self) -> dict[str, Any]:
        state = self.container.state_dict()
        return {key: state[key] for key in ("last_epoch", "_step_count")}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        last_epoch = state_dict["last_epoch"]
        step_count = state_dict["_step_count"]
        for scheduler in self.container:
            assert isinstance(scheduler, LambdaLR)
            scheduler.last_epoch = last_epoch
            scheduler._step_count = step_count
            lrs = [
                base * fn(scheduler.last_epoch)
                for base, fn in zip(scheduler.base_lrs, scheduler.lr_lambdas)
            ]
            for group, lr in zip(scheduler.optimizer.param_groups, lrs):
                group["lr"] = lr
            scheduler._last_lr = lrs
