from dataclasses import field
from typing import ClassVar

from torchtitan.config.configurable import config
from torchtitan.config.schema.components.dataloader import DEFAULT_PAD_TOKEN_ID
from torchtitan.config.schema.datasets.streaming.core.dataloader import (
    BaseStreamingDataLoaderConfig,
)
from torchtitan.config.schema.datasets.streaming.text.configs import (
    StreamingTextDatasetConfig,
)
from torchtitan.config.schema.datasets.streaming.text.transforms import (
    DEFAULT_FIM_RATES,
)


def _stream_fim_rates(
    config: StreamingTextDatasetConfig,
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Resolve fim rates per stream, indexed like ``config.streams``."""
    global_rates = config.fim_rates or DEFAULT_FIM_RATES
    stream_rates = [
        stream_config.fim_rates or global_rates for stream_config in config.streams
    ]
    if not config.enable_syntax_aware_fim:
        global_rates = {**global_rates, "syntax_aware_fim": 0.0}
        stream_rates = [{**rates, "syntax_aware_fim": 0.0} for rates in stream_rates]
    return stream_rates, global_rates


def _has_enabled_fim(
    stream_rates: list[dict[str, float]],
    default_rates: dict[str, float],
) -> bool:
    return sum(default_rates.values()) > 0 or any(
        sum(rates.values()) > 0 for rates in stream_rates
    )


@config(type="streaming_text")
class StreamingTextDataLoaderConfig(BaseStreamingDataLoaderConfig):
    _owner_spec: ClassVar[str] = (
        "torchtitan.datasets.streaming.text.dataloader:StreamingTextDataLoader"
    )

    dataset: StreamingTextDatasetConfig = field(  # pyrefly: ignore [bad-override]
        default_factory=StreamingTextDatasetConfig
    )
    token_field: str = "tokens"
    labels_field: str = "labels"
    sft_mode: bool = False
    packed_sft: bool = False
    """Reset positions at adjacent EOS/BOS document seams in stored-label SFT."""
    pad_token_id: int = DEFAULT_PAD_TOKEN_ID
    padding_multiple: int = 1
    logical_batch_size: int | None = None
    """Collate and drop tails at this per-rank width, then emit microbatches."""
    transforms_epoch: int | None = None
    """Fixed epoch for sample transforms; None follows the streaming epoch."""

    def __post_init__(self):
        if self.logical_batch_size is not None and (
            type(self.logical_batch_size) is not int or self.logical_batch_size <= 0
        ):
            raise ValueError("logical_batch_size must be a positive integer")
        if self.logical_batch_size is not None and not self.sft_mode:
            raise ValueError("logical_batch_size requires sft_mode=True")
        if self.padding_multiple <= 0:
            raise ValueError("padding_multiple must be positive")
        if type(self.pad_token_id) is not int or self.pad_token_id < 0:
            raise ValueError("pad_token_id must be a non-negative integer")
        if self.packed_sft and not self.sft_mode:
            raise ValueError("packed_sft requires sft_mode=True")
        if self.sft_mode and not self.drop_last:
            raise ValueError("streaming SFT requires drop_last=True (full row batches)")
        if self.sft_mode:
            configured_rates = [
                self.dataset.fim_rates,
                *[stream.fim_rates for stream in self.dataset.streams],
            ]
            if self.dataset.enable_syntax_aware_fim or any(
                value > 0
                for rates in configured_rates
                if rates
                for value in rates.values()
            ):
                raise ValueError("FIM is not supported in SFT mode")

    def _validate_extra_for_validation_loop(self) -> None:
        if self.sft_mode:
            return
        stream_rates, default_rates = _stream_fim_rates(self.dataset)
        if _has_enabled_fim(stream_rates, default_rates) and (
            self.transforms_epoch is None
        ):
            raise ValueError(
                "streaming validation dataloader with FIM enabled must pin "
                "transforms_epoch (e.g. 0), otherwise FIM cuts change on "
                "every pass"
            )


def validate_sft_pipeline_producer(
    producer: StreamingTextDataLoaderConfig, *, seq_len: int, role: str
) -> None:
    """Native pipeline stages retain their initial batch/context receive shapes."""
    if producer.padding_multiple != seq_len or not producer.drop_last:
        raise ValueError(
            f"SFT pipeline {role} requires padding_multiple == training.seq_len "
            "with drop_last=True (fixed width, full batches)"
        )
