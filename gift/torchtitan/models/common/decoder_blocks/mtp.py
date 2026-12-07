"""Multi-Token Prediction (MTP) heads.

Embeddings and the output head are shared with the main model, so each head
owns only its two input norms, a ``2*dim -> dim`` projection, a configurable
:class:`ResidualTransformerBlock`, and a final norm. Heads return hidden
states (not logits); the shared ``lm_head`` is applied per head in ``MTPLoss``.
"""

import torch
from torchtitan.protocols.batch import BatchMetadata
from torchtitan.models.common.regularization import hidden_z_loss_sequence
from torchtitan.protocols.mtp import MTPBatch

from typing import TypeAlias

from torchtitan.config.schema.models.common.decoder_blocks.mtp import (
    MTPBlockConfig,
    MTPConfig,
)
from torchtitan.distributed.mtp_sequence import shift_sequence
from torchtitan.models.common.attention import AttentionMasksType
from torchtitan.protocols.blocks import Block
from torchtitan.protocols.module import Module, ModuleDict

__all__ = ["MTPBlock", "MTP"]


class MTPBlock(Block):
    """One sequential multi-token-prediction head.

    ``forward`` consumes the previous head's hidden state and the (shifted)
    input-token embedding, both ``[B, S, dim]``, and returns the normalized
    hidden state ``[B, S, dim]`` for the shared output head.
    """

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = MTPBlockConfig

    def __init__(self, config: Config):
        if (
            config.token_norm is None
            or config.hidden_norm is None
            or config.input_proj is None
            or config.final_norm is None
        ):
            raise ValueError("MTPBlock needs completed norms and input projection")
        super().__init__()
        self.token_norm = config.token_norm.build()
        self.hidden_norm = config.hidden_norm.build()
        self.input_proj = config.input_proj.build()
        self.block = config.block.build()
        self.final_norm = config.final_norm.build()

    def forward(
        self,
        prev_hidden: torch.Tensor,
        token_emb: torch.Tensor,
        rope_cache: torch.Tensor,
        attention_masks: AttentionMasksType | None = None,
        *,
        batch_metadata: BatchMetadata,
    ) -> torch.Tensor:
        # Concat order [hidden, embedding]; the state-dict adapter
        # assumes this column layout for ``input_proj``.
        with hidden_z_loss_sequence(batch_metadata):
            proj_in = torch.cat(
                [self.hidden_norm(prev_hidden), self.token_norm(token_emb)], dim=-1
            )
            h = self.input_proj(proj_in)
            h = self.block(
                h,
                rope_cache,
                attention_masks,
                batch_metadata=batch_metadata,
            )
            return self.final_norm(h)


class MTP(Module):
    """Container of ``D`` sequential :class:`MTPBlock` heads.

    ``forward`` takes the main trunk hidden state (taken *before* the main
    final norm) and the shared input-token embeddings, and returns stacked
    hidden states ``[D, B, S, dim]`` (one per head). Head ``k``, counting from one,
    consumes the embedding at ``t+k`` and predicts token ``t+k+1``. Hidden states
    chain from the trunk or the previous head at ``t``. Each head shifts its
    embeddings left once, or selects a slice from the extended lookahead window.
    """

    @staticmethod
    def slice_inputs(
        input_embeds: torch.Tensor,
        mtp_offset: int,
        batch: MTPBatch,
        *,
        lookahead_tail: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select the masked head window from dense embeddings or a separate CP tail."""
        length = batch.non_mtp_seq_length
        current = batch.positions[:, :length]
        future = batch.positions[:, mtp_offset : mtp_offset + length]
        same_document = (current >= 0) & (future == current + mtp_offset)
        if lookahead_tail is not None:
            # A horizon can start in the received tail when a CP shard is short.
            tail_start = max(0, mtp_offset - length)
            window = torch.cat(
                (
                    input_embeds[:, mtp_offset:],
                    lookahead_tail[:, tail_start:mtp_offset],
                ),
                dim=1,
            )
            return window.masked_fill_(~same_document.unsqueeze(-1), 0)
        return input_embeds[:, mtp_offset : mtp_offset + length].masked_fill(
            ~same_document.unsqueeze(-1), 0
        )

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = MTPConfig

    _hidden_z_loss_output_num_leading_axes = 1

    def __init__(self, config: Config):
        super().__init__()
        self.layers = ModuleDict()
        for i, module_config in enumerate(config.placed_layers()):
            self.layers[str(i)] = module_config.build()

    def forward(
        self,
        trunk_hidden: torch.Tensor,
        input_embeds: torch.Tensor,
        rope_cache: torch.Tensor,
        attention_masks: AttentionMasksType | None = None,
        lookahead_tail: torch.Tensor | None = None,
        *,
        batch_metadata: BatchMetadata,
        mtp_batch: MTPBatch | None = None,
    ) -> torch.Tensor:
        with hidden_z_loss_sequence(batch_metadata):
            positions = batch_metadata.positions
            outputs = []
            prev_hidden = trunk_hidden
            emb = input_embeds
            if len(batch_metadata.mtp_heads) != len(self.layers):
                raise ValueError(
                    "BatchMetadata MTP head count does not match model heads"
                )
            for mtp_offset, module in enumerate(self.layers.values(), start=1):
                head_metadata = batch_metadata.mtp_heads[mtp_offset - 1]
                if mtp_batch is None:
                    emb = shift_sequence(emb, 1, positions=positions)
                else:
                    emb = self.slice_inputs(
                        input_embeds,
                        mtp_offset,
                        mtp_batch,
                        lookahead_tail=lookahead_tail,
                    )
                with hidden_z_loss_sequence(head_metadata):
                    prev_hidden = module(
                        prev_hidden,
                        emb,
                        rope_cache,
                        attention_masks,
                        batch_metadata=head_metadata,
                    )
                outputs.append(prev_hidden)
            if len(outputs) == 1:
                return outputs[0].unsqueeze(0)
            return torch.stack(outputs, dim=0)
