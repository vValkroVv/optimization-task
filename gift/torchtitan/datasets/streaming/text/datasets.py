from typing import Any

import numpy as np
from streaming.base import StreamingDataset

from torchtitan.datasets.streaming.core.mds_decode import decode_tokenized_mds_sample
from torchtitan.datasets.streaming.text.collators import validate_stored_length


class StreamingTextDataset(StreamingDataset):
    """Streaming dataset for already-tokenized text MDS samples"""

    def __init__(
        self,
        *,
        seq_len: int,
        token_field: str = "tokens",
        labels_field: str = "labels",
        sft_mode: bool = False,
        transforms: list[Any] | None = None,
        transforms_epoch: int | None = None,
        **streaming_dataset_kwargs: Any,
    ) -> None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        if transforms_epoch is not None and transforms_epoch < 0:
            raise ValueError(
                f"transforms_epoch must be non-negative, got {transforms_epoch}"
            )

        # Token-only transforms would invalidate stored supervision coordinates.
        if sft_mode and transforms:
            raise ValueError("SFT does not support token transforms")
        super().__init__(**streaming_dataset_kwargs)
        self.seq_len = seq_len
        self.token_field = token_field
        self.labels_field = labels_field
        self.sft_mode = sft_mode
        self.transforms = list(transforms or [])
        self.transforms_epoch = transforms_epoch

    def load_state_dict(self, obj):
        super().load_state_dict(obj)
        if self.sft_mode:
            # A persistent worker may have prefetched a later epoch. Reset its
            # epoch to the loaded cursor before the next native iteration.
            self.next_epoch = obj["epoch"]

    def _stream_id(self, sample_idx: int) -> int:
        """Index of the configured stream the sample belongs to"""
        shard_id, _ = self.spanner[sample_idx]
        return int(self.stream_per_shard[shard_id])

    def __getitem__(
        self,
        at: int | list[int] | np.ndarray | slice,
    ) -> Any:
        if not isinstance(at, (int, np.integer)):
            return super().__getitem__(at)

        sample_idx = int(at)
        sample = super().__getitem__(sample_idx)
        if self.sft_mode:
            tokens = decode_tokenized_mds_sample(
                sample,
                field=self.token_field,
                max_length=None if "seq_length" in sample else self.seq_len,
            )
            labels = decode_tokenized_mds_sample(
                sample,
                field=self.labels_field,
                max_length=None if "seq_length" in sample else self.seq_len,
            )
            # Compare source byte lengths: both fields use the same dtype.
            if len(sample[self.token_field]) != len(sample[self.labels_field]):
                raise ValueError("SFT tokens and labels must have the same length")
            length = validate_stored_length(sample, tokens.numel())
            result = {"tokens": tokens, "labels": labels}
            if length is not None:
                result["seq_length"] = length
            return result
        tokens = decode_tokenized_mds_sample(
            sample,
            field=self.token_field,
            max_length=self.seq_len,
        )

        if self.transforms:
            if self.transforms_epoch is not None:
                epoch = self.transforms_epoch
            else:
                # the epoch being consumed is next_epoch - 1 (bumped at iteration start)
                epoch = max(int(self.next_epoch) - 1, 0)
            stream_id = self._stream_id(sample_idx)
            for transform in self.transforms:
                tokens = transform(
                    tokens, stream_id=stream_id, idx=sample_idx, epoch=epoch
                )

        return {"tokens": tokens[: self.seq_len]}
