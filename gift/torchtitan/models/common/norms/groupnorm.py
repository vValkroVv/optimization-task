from typing import TypeAlias

import torch.nn as nn

from torchtitan.config.schema.models.common.norms.groupnorm import GroupNormConfig
from torchtitan.protocols.module import Module
from torchtitan.protocols.optim import (
    IOptimSpecProvider,
    MatrixSplitOptions,
    ModuleOptimSpec,
    OptimParamSpec,
)

__all__ = ["GroupNorm"]


class GroupNorm(nn.GroupNorm, Module, IOptimSpecProvider):
    """Configurable nn.GroupNorm."""

    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        return ModuleOptimSpec(
            policies=tuple(
                OptimParamSpec(name, "adam")
                for name, _ in self.named_parameters(recurse=False)
            ),
            generic=True,
        )

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = GroupNormConfig

    def __init__(self, config: Config):
        super().__init__(
            config.num_groups,
            config.num_channels,
            eps=config.eps,
        )
