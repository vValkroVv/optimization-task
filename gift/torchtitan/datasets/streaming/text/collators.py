import operator

import torch

from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config.schema.components.dataloader import DEFAULT_PAD_TOKEN_ID


def validate_stored_length(sample: dict, width: int) -> int | None:
    """Validate serialized extent without changing its token coordinates."""
    if "seq_length" not in sample:
        return None
    value = sample["seq_length"]
    if isinstance(value, (bool, torch.Tensor)) and (
        isinstance(value, bool)
        or value.ndim != 0
        or value.dtype == torch.bool
        or value.is_floating_point()
    ):
        raise ValueError("seq_length must be an integer scalar")
    try:
        length = operator.index(value)
    except TypeError as error:
        raise ValueError("seq_length must be an integer scalar") from error
    if not 0 <= length <= width:
        raise ValueError("seq_length must be between zero and stored token width")
    return length


class TextPretrainCollator:
    """Truncate/pad token rows and build next-token labels with physical validity.

    Args:
        seq_len: Fixed input width.
        eos_token_id: EOS ID used for position resets.

    Output:
        ``(inputs, labels)`` with token shape ``[B, seq_len]``. Inputs contain
        ``input``, ``positions`` (reset after EOS), and
        ``pre_shift_target_counts`` (``[B]``). ``token_mask`` is emitted only
        when the batch contains padding; otherwise every input position is real.
        Samples contain real tokens after dataset transforms. Physical lengths
        come from row length. Labels are shifted left; padding and the last column
        are ignored.
    """

    def __init__(self, *, seq_len: int, eos_token_id: int) -> None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        if eos_token_id is None or eos_token_id < 0:
            raise ValueError(
                f"eos_token_id must be a non-negative int, got {eos_token_id}"
            )
        self.seq_len = seq_len
        self.eos_token_id = eos_token_id

    def __call__(
        self,
        samples: list[dict[str, torch.Tensor]],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        if not samples:
            raise ValueError("TextPretrainCollator received no samples")

        rows = []
        real_lens = []
        for sample_idx, sample in enumerate(samples):
            if "tokens" not in sample:
                raise ValueError(f"Sample {sample_idx} is missing 'tokens'")
            tokens = sample["tokens"]
            if not isinstance(tokens, torch.Tensor):
                raise ValueError(
                    f"Sample {sample_idx} tokens must be a torch.Tensor, "
                    f"got {type(tokens).__name__}"
                )
            if tokens.ndim != 1:
                raise ValueError(
                    f"Sample {sample_idx} tokens must be 1D, got shape {tuple(tokens.shape)}"
                )
            row = tokens[: self.seq_len].to(dtype=torch.long)
            real_len = row.numel()
            if real_len < self.seq_len:
                row = torch.cat(
                    [row, row.new_full((self.seq_len - real_len,), self.eos_token_id)]
                )
            rows.append(row)
            real_lens.append(real_len)

        input_ids = torch.stack(rows, dim=0)
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        labels[:, :-1] = input_ids[:, 1:]
        # mask padded labels by real length, not by token value
        for row_idx, real_len in enumerate(real_lens):
            if real_len < self.seq_len:
                labels[row_idx, max(real_len - 1, 0) :] = IGNORE_INDEX

        # calculations for mask_type == 'block_causal' support
        col = torch.arange(self.seq_len, dtype=torch.int32).expand_as(input_ids)
        doc_start = torch.zeros_like(input_ids, dtype=torch.bool)
        doc_start[:, 0] = True
        doc_start[:, 1:] = input_ids[:, :-1] == self.eos_token_id
        last_start = torch.cummax(
            torch.where(doc_start, col, torch.zeros_like(col)), dim=1
        ).values
        positions = (col - last_start).contiguous()

        inputs = {
            "input": input_ids,
            "positions": positions,
            "pre_shift_target_counts": torch.tensor(real_lens, dtype=torch.int64),
        }
        if any(length < self.seq_len for length in real_lens):
            inputs["token_mask"] = col < inputs["pre_shift_target_counts"].to(
                dtype=col.dtype
            ).unsqueeze(1)
        return inputs, labels


class TextSFTCollator:
    """Pad tokens and shift stored labels, preserving dataset prompt masks.

    Args:
        seq_len: Truncation limit, divisible by ``padding_multiple``.
        pad_token_id: Padding ID.
        padding_multiple: Round batch width up to this multiple.
        packed_sft: Reset positions at EOS/BOS boundaries and padding start.
        eos_token_id: EOS ID; required for packing.
        bos_token_id: BOS ID to exclude from targets; required for packing.

    Output:
        ``(inputs, labels)`` with token shape ``[B, padded_width]``. Inputs:
        ``input``, ``positions``, ``pre_shift_target_counts`` (``[B]``), and
        two unshifted bool masks:
        - ``token_mask``: excludes padding; includes prompts and BOS.
        - ``token_labels_mask``: source labels != ``IGNORE_INDEX``; excludes
          masked prompts/padding and retains originally supervised BOS.
        Counts equal ``token_labels_mask.sum(-1)``. Padding is determined by
        ``seq_length`` (if present) and row length. Labels are shifted left;
        padding, the last column and known BOS targets are ``IGNORE_INDEX``.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
        padding_multiple: int = 1,
        packed_sft: bool = False,
        eos_token_id: int | None = None,
        bos_token_id: int | None = None,
    ) -> None:
        if seq_len <= 0 or padding_multiple <= 0 or seq_len % padding_multiple:
            raise ValueError(
                "seq_len must be positive and divisible by padding_multiple"
            )
        if pad_token_id < 0:
            raise ValueError("pad_token_id must be non-negative")
        if packed_sft and (eos_token_id is None or bos_token_id is None):
            raise ValueError("packed_sft requires tokenizer eos_id and bos_id")
        if packed_sft and (eos_token_id < 0 or bos_token_id < 0):
            raise ValueError("packed_sft EOS and BOS token IDs must be non-negative")
        self.seq_len = seq_len
        self.pad_token_id = pad_token_id
        self.padding_multiple = padding_multiple
        self.packed_sft = packed_sft
        self.eos_token_id = eos_token_id
        self.bos_token_id = bos_token_id

    def __call__(
        self,
        samples: list[dict[str, torch.Tensor]],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        if not samples:
            raise ValueError("TextSFTCollator received no samples")
        tokens, source_labels, physical_lengths = [], [], []
        for sample in samples:
            row, labels = sample["tokens"], sample["labels"]
            if row.ndim != 1 or labels.ndim != 1 or row.shape != labels.shape:
                raise ValueError("SFT tokens and labels must be matching 1D tensors")
            stored_length = validate_stored_length(sample, row.numel())
            if (
                stored_length is not None
                and (labels[stored_length:] != IGNORE_INDEX).any()
            ):
                raise ValueError("seq_length tail contains supervised labels")
            row, labels = row[: self.seq_len].long(), labels[: self.seq_len].long()
            physical_lengths.append(
                min(stored_length, row.numel())
                if stored_length is not None
                else row.numel()
            )
            if not (labels != IGNORE_INDEX).any():
                raise ValueError("SFT sample has no supervised labels after truncation")
            tokens.append(row)
            source_labels.append(labels)
        longest = max(row.numel() for row in tokens)
        length = (
            (longest + self.padding_multiple - 1) // self.padding_multiple
        ) * self.padding_multiple
        input_ids = torch.full(
            (len(tokens), length), self.pad_token_id, dtype=torch.long
        )
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        token_labels_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for index, (row, targets) in enumerate(zip(tokens, source_labels)):
            input_ids[index, : row.numel()] = row
            token_mask[index, : physical_lengths[index]] = True
            labels[index, : max(targets.numel() - 1, 0)] = targets[1:]
            token_labels_mask[index, : targets.numel()] = targets != IGNORE_INDEX
        if self.bos_token_id is not None:
            labels.masked_fill_(labels == self.bos_token_id, IGNORE_INDEX)
        col = torch.arange(length, dtype=torch.int32).expand_as(input_ids)
        if self.packed_sft:
            seams = (
                token_mask[:, :-1]
                & token_mask[:, 1:]
                & (input_ids[:, :-1] == self.eos_token_id)
                & (input_ids[:, 1:] == self.bos_token_id)
            )
            doc_start = torch.zeros_like(input_ids, dtype=torch.bool)
            doc_start[:, 0] = True
            # A single position reset marks each document start and the first
            # batch-added padding token, keeping MTP shifts out of padding.
            padding_start = token_mask[:, :-1] & ~token_mask[:, 1:]
            doc_start[:, 1:] = seams | padding_start
            last_start = torch.cummax(
                torch.where(doc_start, col, torch.zeros_like(col)), dim=1
            ).values
            positions = (col - last_start).contiguous()
        else:
            positions = col.clone()
        inputs = {
            "input": input_ids,
            "positions": positions,
            "token_mask": token_mask,
            "token_labels_mask": token_labels_mask,
            "pre_shift_target_counts": token_labels_mask.sum(dim=-1, dtype=torch.int64),
        }
        return inputs, labels
