from typing import ClassVar

from torchtitan.config.configurable import config, Configurable


@config(family="loss")
class BaseLossConfig(Configurable.Config):
    pass


@config(type="cross_entropy")
class CrossEntropyLossConfig(BaseLossConfig):
    _owner_spec: ClassVar[str] = "torchtitan.components.loss:CrossEntropyLoss"

    z_loss_eps: float = 0.0
    """Coefficient for squared log-normalizer of vocabulary logits."""


@config(type="mse")
class MSELossConfig(BaseLossConfig):
    _owner_spec: ClassVar[str] = "torchtitan.components.loss:MSELoss"


@config(type="chunked_cross_entropy")
class ChunkedCELossConfig(CrossEntropyLossConfig):
    _owner_spec: ClassVar[str] = "torchtitan.components.loss:ChunkedCELoss"

    num_chunks: int = 8
    """Number of chunks to split the sequence into."""

    use_cuda_ce: bool = False
    """Use in-place CUDA CE and the eligible LM-head gradient optimizations.

    The fused CE uses the prepared per-token weights and the configured head weights.
    Incompatible loss modes use the reference CE.
    """

    cuda_ce_direct_dw: bool = True
    """Allow direct weight-gradient writes for eligible GFSDP LM heads.

    With CUDA CE enabled, set this to false to use native GFSDP weight backward
    while retaining the CUDA CE path. This flag has no effect with CE disabled.
    """

    def __post_init__(self) -> None:
        if self.num_chunks < 1:
            raise ValueError("ChunkedCELoss.num_chunks must be positive")


@config(type="mtp")
class MTPLossConfig(ChunkedCELossConfig):
    _owner_spec: ClassVar[str] = "torchtitan.components.loss:MTPLoss"

    # One weight per MTP head; ``len`` must equal the number of MTP heads
    # the model produces.
    loss_weights: list[float]

    def __post_init__(self):
        ChunkedCELossConfig.__post_init__(self)
        if not self.loss_weights:
            raise ValueError(
                "loss_weights is empty; use ChunkedCELoss without MTP heads"
            )
