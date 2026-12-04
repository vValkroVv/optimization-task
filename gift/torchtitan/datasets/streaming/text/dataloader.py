import os
import uuid
from collections.abc import Iterator
from dataclasses import replace
from typing import Any, TypeAlias

import torch

from torchtitan.config.schema.datasets.streaming.text.dataloader import (
    _has_enabled_fim,
    _stream_fim_rates,
    StreamingTextDataLoaderConfig,
)
from torchtitan.distributed.data_world import (
    DataWorld,
    get_dataloader_shared_memory_namespace,
)
from torchtitan.datasets.streaming.core.dataloader import (
    BaseStreamingDataLoader,
    use_streaming_data_world,
)
from torchtitan.datasets.streaming.core.streams import build_streams
from torchtitan.datasets.streaming.text.collators import (
    TextPretrainCollator,
    TextSFTCollator,
)
from torchtitan.datasets.streaming.text.datasets import StreamingTextDataset
from torchtitan.datasets.streaming.text.transforms import (
    FIMTransform,
)


class StreamingTextDataLoader(BaseStreamingDataLoader):
    """Titan dataloader for already-tokenized streaming text MDS data"""

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = StreamingTextDataLoaderConfig

    def __init__(
        self,
        config: Config,
        *,
        data_world: DataWorld,
        tokenizer: Any,
        seq_len: int,
        local_batch_size: int,
        snapshot_every_n_steps: int | None = None,
    ) -> None:
        if config.sft_mode and not config.drop_last:
            raise ValueError("streaming SFT requires drop_last=True (full row batches)")
        if local_batch_size <= 0:
            raise ValueError("local_batch_size must be positive")
        loader_batch_size = config.logical_batch_size or local_batch_size
        if loader_batch_size % local_batch_size:
            raise ValueError("logical_batch_size must be divisible by local_batch_size")
        self._microbatch_size = local_batch_size
        self._logical_batch_size = config.logical_batch_size
        if config.sft_mode:
            eos_token_id = bos_token_id = None
            if config.packed_sft:
                eos_token_id = getattr(tokenizer, "eos_id", None)
                bos_token_id = getattr(tokenizer, "bos_id", None)
                if eos_token_id is None or bos_token_id is None:
                    raise ValueError(
                        "packed_sft requires tokenizer.eos_id and tokenizer.bos_id"
                    )
            collate_fn = TextSFTCollator(
                seq_len=seq_len,
                pad_token_id=config.pad_token_id,
                padding_multiple=config.padding_multiple,
                packed_sft=config.packed_sft,
                eos_token_id=eos_token_id,
                bos_token_id=bos_token_id,
            )
        else:
            if getattr(tokenizer, "eos_id", None) is None:
                raise ValueError(
                    "StreamingTextDataLoader requires tokenizer.eos_id to separate packed documents"
                )
            collate_fn = TextPretrainCollator(
                seq_len=seq_len, eos_token_id=tokenizer.eos_id
            )

        dataset_config = config.dataset
        stream_rates, default_fim_rates = _stream_fim_rates(dataset_config)
        transforms = []
        if not config.sft_mode and _has_enabled_fim(stream_rates, default_fim_rates):
            transforms.append(
                FIMTransform(
                    tokenizer=tokenizer,
                    max_seq_len=seq_len,
                    seed=dataset_config.shuffle_seed,
                    stream_fim_rates=stream_rates,
                    default_fim_rates=default_fim_rates,
                )
            )

        streams = build_streams(dataset_config.streams)
        if data_world.shared_memory_namespace is None:
            if data_world.local_world_size > 1:
                master_addr = os.environ.get("MASTER_ADDR", "standalone")
                master_port = os.environ.get("MASTER_PORT", "0")
                shared_memory_namespace = (
                    f"torchtitan_streaming_text_{master_addr}:{master_port}"
                )
            else:
                shared_memory_namespace = get_dataloader_shared_memory_namespace(
                    "streaming_text",
                    f"{os.environ.get('RANK', '0')}_loader_{uuid.uuid4().hex[:8]}",
                )
            data_world = replace(
                data_world, shared_memory_namespace=shared_memory_namespace
            )
        with use_streaming_data_world(data_world):
            dataset = StreamingTextDataset(
                streams=streams,
                seq_len=seq_len,
                token_field=config.token_field,
                labels_field=config.labels_field,
                sft_mode=config.sft_mode,
                transforms=transforms,
                transforms_epoch=config.transforms_epoch,
                epoch_size=dataset_config.epoch_size,
                predownload=dataset_config.predownload,
                cache_limit=dataset_config.cache_limit,
                partition_algo=dataset_config.partition_algo,
                num_canonical_nodes=dataset_config.num_canonical_nodes,
                ncn_multiplier=dataset_config.ncn_multiplier,
                batch_size=loader_batch_size,
                replication=(
                    data_world.replication if data_world.replication > 1 else None
                ),
                shuffle=dataset_config.shuffle,
                shuffle_algo=dataset_config.shuffle_algo,
                shuffle_seed=dataset_config.shuffle_seed,
                shuffle_block_size=dataset_config.shuffle_block_size,
                sampling_method=dataset_config.sampling_method,
                batching_method=dataset_config.batching_method,
                legacy=dataset_config.legacy,
            )

        self._init_streaming_loader(
            dataset=dataset,
            data_world=data_world,
            batch_size=loader_batch_size,
            collate_fn=collate_fn,
            drop_last=config.drop_last,
            num_workers=config.num_workers,
            persistent_workers=config.persistent_workers,
            pin_memory=config.pin_memory,
            prefetch_factor=config.prefetch_factor,
            infinite=config.infinite,
        )

    def __iter__(self) -> Iterator[tuple[dict[str, torch.Tensor], torch.Tensor]]:
        for inputs, labels in super().__iter__():
            if self._logical_batch_size is None:
                yield inputs, labels
                continue
            for start in range(0, len(labels), self._microbatch_size):
                rows = slice(start, start + self._microbatch_size)
                yield {key: value[rows] for key, value in inputs.items()}, labels[rows]

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if "logical_batch" in state_dict:
            raise ValueError(
                "Partial logical-batch checkpoints are unsupported; resume with the "
                "original code or use a native-format checkpoint."
            )
        streaming_state = state_dict.get("dp_rank_0", {})
        if "data_geometry" in state_dict or (
            isinstance(streaming_state, dict) and "sft_resume" in streaming_state
        ):
            raise ValueError(
                "Legacy Streaming SFT resume checkpoints are unsupported; "
                "use a native-format checkpoint."
            )
        super().load_state_dict(state_dict)
