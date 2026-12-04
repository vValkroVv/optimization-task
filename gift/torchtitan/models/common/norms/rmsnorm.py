from typing import TypeAlias

import torch.nn as nn

from torchtitan.config.schema.models.common.norms.rmsnorm import RMSNormConfig
from torchtitan.protocols.module import Module
from torchtitan.protocols.optim import (
    IOptimSpecProvider,
    MatrixSplitOptions,
    ModuleOptimSpec,
    OptimParamSpec,
)

__all__ = ["RMSNorm"]


class RMSNorm(nn.RMSNorm, Module, IOptimSpecProvider):
    """Configurable nn.RMSNorm."""

    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        return ModuleOptimSpec(
            policies=tuple(
                OptimParamSpec(name, "adam")
                for name, _ in self.named_parameters(recurse=False)
            ),
            generic=True,
        )

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = RMSNormConfig

    def __init__(self, config: Config):
        assert config.normalized_shape is not None, "partial RMSNorm.Config"
        super().__init__(
            config.normalized_shape,
            eps=config.eps,
            elementwise_affine=config.elementwise_affine,
        )
