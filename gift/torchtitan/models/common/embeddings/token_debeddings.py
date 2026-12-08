"""Token de-embedding (the LM head / output projection): final hidden
``(B, L, D)`` -> vocab logits ``(B, L, vocab_size)``.

A :class:`...nn_modules.Linear` with optional tanh soft-capping of the logits.
"""

from typing import TYPE_CHECKING, TypeAlias

import torch

from torchtitan.config.schema.models.common.embeddings.token_debeddings import (
    UnembeddingConfig,
)
from torchtitan.models.common.nn_modules import Linear
from torchtitan.models.common.regularization import apply_softcap
from torchtitan.protocols.optim import (
    MatrixSplitOptions,
    ModuleOptimSpec,
    OptimParamSpec,
)

if TYPE_CHECKING:
    from torchtitan.distributed.gfsdp._direct_head_dw import DirectHeadDw

__all__ = ["Unembedding"]


class Unembedding(Linear):
    """Output projection from hidden dim to vocab logits.

    ``logit_softcap > 0`` bounds the logits to ``[-cap, cap]`` via
    ``cap * tanh(logits / cap)``, keeping late-training logit growth from
    saturating the softmax. Capping here rather than in ``Decoder.forward`` is
    deliberate: ``ChunkedCELoss`` applies this module itself, per sequence chunk,
    so the cap has to travel with the module to reach the training path.
    """

    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        return ModuleOptimSpec(
            policies=tuple(
                OptimParamSpec(name, "adam")
                for name, _ in self.named_parameters(recurse=False)
            ),
            generic=True,
        )

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = UnembeddingConfig

    def __init__(self, config: Config):
        if config.logit_softcap < 0.0:
            raise ValueError(f"logit_softcap must be >= 0, got {config.logit_softcap}.")
        super().__init__(config)
        self.logit_softcap = config.logit_softcap
        self.output_in_fp32 = config.output_in_fp32

    # The argument must stay named ``input``: the lm_head ShardingConfig keys its
    # in_src / in_dst placements on that name (decoder_blocks/sharding.py).
    def forward(
        self,
        input: torch.Tensor,
        *,
        raw_logits: bool = False,
        direct_head_dw: "DirectHeadDw | None" = None,
    ) -> torch.Tensor:
        if self.output_in_fp32:
            if direct_head_dw is not None:
                raise ValueError("Direct LM-head dW requires output_in_fp32=False")
            with torch.autocast(device_type=input.device.type, enabled=False):
                logits = torch.nn.functional.linear(
                    input.float(),
                    self.weight.float(),
                    self.bias.float() if self.bias is not None else None,
                )
        else:
            logits = super().forward(input, direct_head_dw=direct_head_dw)
        return logits if raw_logits else apply_softcap(logits, self.logit_softcap)
