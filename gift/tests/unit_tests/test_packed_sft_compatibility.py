"""Targeted compatibility regressions for packed SFT preparation and MTP."""

from types import SimpleNamespace

import torch
import torch.nn as nn

from torchtitan.callbacks.builtin.seq_length_warmup import SeqLengthWarmup
from torchtitan.components.batch import prepare_decoder_batch
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config import ParallelismConfig
from torchtitan.datasets.streaming.text.collators import TextSFTCollator
from torchtitan.models.common.decoder_blocks import Decoder, MTP
from torchtitan.models.common.attention import AttentionMaskKind, MaskType


class _CaptureHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = []

    def forward(self, prev_hidden, token_emb, *args, **kwargs):
        self.embeddings.append(token_emb)
        return prev_hidden


def _capture_mtp():
    mtp = MTP.__new__(MTP)
    nn.Module.__init__(mtp)
    head = _CaptureHead()
    mtp.layers = nn.ModuleDict({"0": head})
    return mtp, head


def _decoder_batch_context():
    return {
        "parallel_dims": SimpleNamespace(cp_enabled=False),
        "parallelism": ParallelismConfig(),
        "needs_hidden_z_weights": False,
        "needs_final_hidden_z_weights": False,
        "sft_mode": True,
    }


def test_warmup_crop_preserves_raw_seam_count_and_collator_main_mask():
    eos_id, bos_id = 2, 1
    input_dict, labels = TextSFTCollator(
        seq_len=8,
        padding_multiple=8,
        packed_sft=True,
        eos_token_id=eos_id,
        bos_token_id=bos_id,
    )(
        [
            {
                "tokens": torch.tensor(
                    [10, eos_id, bos_id, 11, eos_id, bos_id, 12, eos_id]
                ),
                "labels": torch.tensor(
                    [10, eos_id, bos_id, 11, eos_id, bos_id, 12, eos_id]
                ),
            }
        ]
    )

    # The producer masks known BOS targets while retaining their raw supervision.
    assert labels[0, 1].item() == IGNORE_INDEX
    assert labels[0, 4].item() == IGNORE_INDEX
    assert input_dict["token_labels_mask"].all()
    torch.testing.assert_close(input_dict["pre_shift_target_counts"], torch.tensor([8]))

    # Four source positions remain; the known next EOS target is still eligible.
    input_dict, labels = SeqLengthWarmup(
        SeqLengthWarmup.Config(min_seq_len=4)
    ).truncate(4, input_dict, labels)
    torch.testing.assert_close(input_dict["pre_shift_target_counts"], torch.tensor([4]))
    assert input_dict["pre_shift_target_counts"].dtype == torch.int64
    assert labels[0, 1].item() == IGNORE_INDEX

    class _BlockCausalDecoder(Decoder):
        def __init__(self):
            nn.Module.__init__(self)
            self._num_mtp_heads = 0
            self._needs_token_labels_mask = True
            self.attention_config = SimpleNamespace(
                mask_type=MaskType.BLOCK_CAUSAL,
                attention_mask_kind=AttentionMaskKind.VARLEN,
            )

    _, prepared_labels, _, extra_kwargs = prepare_decoder_batch(
        input_dict,
        labels,
        [_BlockCausalDecoder()],
        **_decoder_batch_context(),
    )
    torch.testing.assert_close(
        prepared_labels,
        torch.tensor([[eos_id, IGNORE_INDEX, 11, eos_id]]),
    )
    # Preparation keeps the callback-adjusted source count and producer MAIN mask.
    torch.testing.assert_close(input_dict["pre_shift_target_counts"], torch.tensor([4]))
    torch.testing.assert_close(
        extra_kwargs["batch_metadata"].positions,
        torch.tensor([[0, 1, 0, 1]], dtype=torch.int32),
    )


def test_physical_token_mask_keeps_prompt_embeddings_visible_to_mtp():
    tokens = torch.tensor([[3, 4, 5, 6, 7]])
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 5, 6, 7]])
    positions = torch.arange(tokens.shape[1], dtype=torch.int32).unsqueeze(0)
    inputs, _, _, model_kwargs = prepare_decoder_batch(
        {
            "input": tokens,
            "positions": positions,
            "token_mask": torch.ones_like(tokens, dtype=torch.bool),
            "token_labels_mask": torch.tensor([[False, False, True, True, True]]),
            "pre_shift_target_counts": torch.tensor([3], dtype=torch.int64),
        },
        labels,
        [
            SimpleNamespace(
                training=True,
                _num_mtp_heads=1,
                _needs_token_labels_mask=True,
                _needs_mtp_horizons=True,
                attention_config=SimpleNamespace(
                    mask_type=MaskType.CAUSAL,
                    attention_mask_kind=AttentionMaskKind.NONE,
                ),
            )
        ],
        **_decoder_batch_context(),
    )
    assert inputs is tokens
    metadata = model_kwargs["batch_metadata"]
    torch.testing.assert_close(
        metadata.token_mask,
        torch.ones_like(tokens, dtype=torch.bool),
    )
    torch.testing.assert_close(metadata.positions, positions)

    mtp, head = _capture_mtp()
    input_embeds = torch.arange(10, dtype=torch.float32).reshape(1, 5, 2)
    mtp(
        torch.zeros_like(input_embeds),
        input_embeds,
        rope_cache=None,
        batch_metadata=metadata,
    )
    torch.testing.assert_close(
        head.embeddings[0],
        torch.tensor([[[2, 3], [4, 5], [6, 7], [8, 9], [0, 0]]], dtype=torch.float32),
    )
