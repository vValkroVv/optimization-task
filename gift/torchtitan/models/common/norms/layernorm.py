from typing import TypeAlias

import torch.nn as nn

from torchtitan.config.schema.models.common.norms.layernorm import LayerNormConfig
from torchtitan.protocols.module import Module
from torchtitan.protocols.optim import (
    IOptimSpecProvider,
    MatrixSplitOptions,
    ModuleOptimSpec,
    OptimParamSpec,
)

__all__ = ["LayerNorm"]


class LayerNorm(nn.LayerNorm, Module, IOptimSpecProvider):
    """Configurable nn.LayerNorm."""

    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        return ModuleOptimSpec(
            policies=tuple(
                OptimParamSpec(name, "adam")
                for name, _ in self.named_parameters(recurse=False)
            ),
            generic=True,
        )

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = LayerNormConfig

    def __init__(self, config: Config):
        assert config.normalized_shape is not None, "partial LayerNorm.Config"
        super().__init__(
            config.normalized_shape,
            eps=config.eps,
            elementwise_affine=config.elementwise_affine,
        )
