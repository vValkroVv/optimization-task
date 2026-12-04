from typing import TypeAlias

import torch
import torch.nn as nn

from torchtitan.config.configurable import Configurable
from torchtitan.config.schema.models.common.embeddings.token_embeddings import (
    EmbeddingConfig,
)
from torchtitan.config.schema.protocols.module import iter_module_configs
from torchtitan.protocols.module import Module
from torchtitan.protocols.optim import (
    DeclarativeOptimSpec,
    OptimParamSpec,
)

__all__ = [
    "Embedding",
    "bind_embedding_eos_id",
    "uses_physical_embedding_padding",
    "mask_embedding_output",
]


def bind_embedding_eos_id(
    model_config: Configurable.Config, eos_id: int | None
) -> None:
    """Bind tokenizer EOS for guarding native padding-row aliases."""
    if eos_id is not None and type(eos_id) is not int:
        raise ValueError("tokenizer EOS ID must be an integer or None")

    embedding_configs = []
    if isinstance(model_config, EmbeddingConfig):
        embedding_configs.append(model_config)
    for _, config in iter_module_configs(model_config):
        if isinstance(config, EmbeddingConfig):
            embedding_configs.append(config)

    for config in embedding_configs:
        padding_idx = config.normalized_padding_idx()
        if eos_id is not None:
            _reject_eos_padding_alias(config, padding_idx, eos_id)

    for config in embedding_configs:
        config._tokenizer_eos_id = eos_id


def _reject_eos_padding_alias(
    config: EmbeddingConfig, padding_idx: int | None, eos_id: int
) -> None:
    if padding_idx == eos_id:
        raise ValueError(
            "Embedding.padding_idx aliases the tokenizer EOS ID; set "
            "padding_idx=None and zero_padded_inputs=True"
        )


def uses_physical_embedding_padding(config: EmbeddingConfig) -> bool:
    """Whether input embeddings are zeroed at physical padding positions."""
    if type(config.zero_padded_inputs) is not bool:
        raise ValueError("Embedding.zero_padded_inputs must be a bool")
    return config.zero_padded_inputs


def mask_embedding_output(
    hidden: torch.Tensor,
    token_mask: torch.Tensor | None,
    *,
    required: bool,
) -> torch.Tensor:
    """Zero physical PAD positions after embedding lookup, preserving real EOS."""
    if not required or token_mask is None:
        return hidden
    if not isinstance(hidden, torch.Tensor) or not isinstance(token_mask, torch.Tensor):
        raise ValueError("Physical embedding padding requires tensor inputs")
    if token_mask.dtype != torch.bool:
        raise ValueError("Physical embedding token_mask must have boolean dtype")
    if token_mask.device != hidden.device:
        raise ValueError(
            "Physical embedding token_mask and output must be on the same device: "
            f"got {token_mask.device} and {hidden.device}"
        )
    if hidden.ndim < 2:
        raise ValueError(
            "Physical embedding output must include token and feature axes"
        )
    expected_shape = tuple(hidden.shape[:-1])
    if tuple(token_mask.shape) != expected_shape:
        raise ValueError(
            "Physical embedding token_mask shape must match the expected global "
            "token axes: "
            f"expected {expected_shape}, got {tuple(token_mask.shape)}"
        )
    return hidden.masked_fill(~token_mask.unsqueeze(-1), 0)


class Embedding(nn.Embedding, Module, DeclarativeOptimSpec):
    """Configurable nn.Embedding (token -> hidden state lookup table)."""

    optim_policies = (OptimParamSpec("weight", "adam"),)

    optim_generic = True

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = EmbeddingConfig

    def __init__(self, config: Config):
        num_embeddings, embedding_dim = config.require_dimensions()
        padding_idx = config.normalized_padding_idx()
        uses_physical_embedding_padding(config)
        if config._tokenizer_eos_id is not None:
            _reject_eos_padding_alias(config, padding_idx, config._tokenizer_eos_id)
        super().__init__(num_embeddings, embedding_dim, padding_idx=config.padding_idx)

    def _init_self_parameters(self) -> None:
        super()._init_self_parameters()
        if self.padding_idx is None:
            return
        from torchtitan.distributed.gfsdp._tensor import (
            RaggedShardDTensor,
            _ragged_flat_start,
        )

        if isinstance(self.weight, RaggedShardDTensor):
            local = self.weight.to_local().reshape(-1)
            start = self.padding_idx * self.embedding_dim - _ragged_flat_start(
                self.weight
            )
            lo, hi = max(start, 0), min(start + self.embedding_dim, local.numel())
            if lo < hi:
                with torch.no_grad():
                    local[lo:hi].zero_()
        else:
            self._fill_padding_idx_with_zero()
