# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import TypeAlias, cast

import torch

from torchtitan.protocols.batch import BatchMetadata
from torchtitan.models.common.regularization import hidden_z_loss_sequence
import torch.nn as nn
from torch.distributed.tensor import DTensor

from torchtitan.config.schema.models.common.attention.softmax.gqa import (
    GQAttentionConfig,
)
from torchtitan.config.schema.models.qwen3_vl.model import (
    Qwen3VLModelConfig,
)
from torchtitan.config.schema.protocols.model import BaseModelConfig
from torchtitan.models.common.attention import AttentionMasksType
from torchtitan.models.common.decoder_blocks.decoder import Decoder
from torchtitan.models.common.embeddings.rope import _maybe_check_max_pos
from torchtitan.models.common.embeddings.token_embeddings import mask_embedding_output
from torchtitan.models.qwen3.model import Qwen3Model
from torchtitan.protocols.model import ModelRuntimeConfig


class Qwen3VLModel(Qwen3Model):
    """Qwen3-VL: A Vision-Language Model based on Qwen3.

    Combines the Qwen3 language model with a Vision Transformer encoder
    for multimodal understanding of images and videos.

    Key features:
    - DeepStack: Vision embeddings from intermediate ViT layers are added to
      early LLM hidden states for better multimodal understanding
    - MRoPE: Multi-dimensional RoPE with interleaved temporal/height/width
      position encoding for vision tokens

    Forward pass flow::

        forward(tokens, pixel_values, grid_thw, ...)
          │
          ├─ _prepare_multimodal_embeds
          │    ├─ tok_embeddings(tokens)              → text embeddings
          │    ├─ _get_vision_embeds(pixel_values)     → padded vision embeddings + deepstack features
          │    │    └─ vision_encoder(pixel_values)     → per-layer features, merge patches
          │    ├─ _compute_vision_positions             → locate vision regions in text sequence
          │    └─ _scatter_vision_embeds                → copy vision into text at placeholder positions
          │
          ├─ _compute_mrope_freqs                      → build 3D position IDs, interleave into freqs_cis
          │
          └─ transformer layers
               └─ for each layer:
                    ├─ layer(hidden_states, freqs_cis, masks, positions)
                    └─ _deepstack_process: add intermediate ViT features at vision positions (early layers only)
    """

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = Qwen3VLModelConfig

    def __init__(self, config: Config):
        super().__init__(config)
        config = cast(Qwen3VLModelConfig, self.config)
        assert config.vision_encoder is not None

        self.vision_encoder = config.vision_encoder.build()

        self.mrope_section = config.mrope_section
        self.spatial_merge_size = config.vision_encoder.spatial_merge_size

        # Number of early LLM layers that receive DeepStack visual features
        self.num_deepstack_layers = len(config.vision_encoder.deepstack_visual_indices)

    def named_segments(self):
        """Forward order: text is embedded, then the vision tower, then the decoder.

        Registration order puts the tower last (``super().__init__`` builds the
        decoder first), and is corrected here rather than by moving the assignment,
        since registration order also fixes ``model.parameters()`` order.

        Only the tower's place is decided here; it reports its own order.
        """
        from torchtitan.protocols.blocks import walk_segments

        segments = list(walk_segments(self))
        embed = [s for s in segments if s.fqn == "tok_embeddings"]
        vision = [s for s in segments if s.fqn.startswith("vision_encoder.")]
        moved = {s.fqn for s in embed} | {s.fqn for s in vision}
        return iter(embed + vision + [s for s in segments if s.fqn not in moved])

    def _compute_mrope_freqs(
        self,
        tokens: torch.Tensor,
        *,
        grid_thw: torch.Tensor | None,
        grid_thw_videos: torch.Tensor | None,
        special_tokens: dict[str, int],
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build 3D position IDs and compute interleaved MRoPE cos/sin frequencies.

        Constructs (temporal, height, width) position IDs for each token, then
        looks up cos/sin from the 1D RoPE table and overwrites H/W-assigned dims
        with their own position lookups.

        Args:
            tokens: (batch, seq_len) token IDs
            grid_thw: (num_images, 3) grid dimensions for images
            grid_thw_videos: (num_videos, 3) grid dimensions for videos
            special_tokens: Special token definitions
            positions: (batch, seq_len) per-token position IDs for packed
                sequences. When provided, document boundaries are detected
                where positions reset (positions[t] < positions[t-1]), and
                pos_id_offset resets to 0 at each boundary

        Returns:
            (batch, seq_len, 1, head_dim * 2) pre-computed MRoPE cos/sin
        """
        # --- Build 3D position IDs ---

        # Expand each video [T, H, W] into T rows of [1, H, W] so that
        # each frame is treated like an image in the MRoPE code below
        # Temporal position comes from frame ordering in the sequence
        if grid_thw_videos is not None:
            grid_thw_videos = torch.repeat_interleave(
                grid_thw_videos, grid_thw_videos[:, 0], dim=0
            )
            grid_thw_videos[:, 0] = 1

        spatial_merge_size = self.spatial_merge_size
        image_token_id = special_tokens["image_id"]
        video_token_id = special_tokens["video_id"]

        batch_size, seq_len = tokens.shape
        position_ids = torch.zeros(
            3,
            batch_size,
            seq_len,
            dtype=tokens.dtype,
            device=tokens.device,
        )

        # Precompute document boundaries and vision token positions across batch
        if positions is not None:
            resets = positions[:, 1:] < positions[:, :-1]  # (batch, seq_len-1)
        # Find the first token of each consecutive vision region (image or video)
        # E.g. for [text, img, img, img, text, vid, vid] → positions [1, 5]
        vision_mask = (tokens == image_token_id) | (tokens == video_token_id)
        prev_vision = torch.cat(
            [torch.zeros_like(vision_mask[:, :1]), vision_mask[:, :-1]], dim=1
        )
        batch_vision_starts = vision_mask & ~prev_vision  # (batch, seq_len)
        # Cache vision grid indices by shape to avoid redundant construction
        grid_cache: dict[tuple[int, int, int], torch.Tensor] = {}

        image_index, video_index = 0, 0
        # Build MRoPE 3D position IDs per sample
        # With sample packing, each sample may contain multiple documents
        for sample_i in range(batch_size):
            llm_pos_ids_list: list[torch.Tensor] = []

            if positions is not None:
                # Detect document boundaries within one packed sample
                # pyrefly: ignore [unbound-name]
                reset_indices = torch.where(resets[sample_i])[0] + 1
                doc_starts = [0] + reset_indices.tolist()
                doc_ranges = [
                    (
                        doc_starts[d],
                        doc_starts[d + 1] if d + 1 < len(doc_starts) else seq_len,
                    )
                    for d in range(len(doc_starts))
                ]
            else:
                doc_ranges = [(0, seq_len)]

            sample_tokens = tokens[sample_i]
            sample_vision_starts = torch.where(batch_vision_starts[sample_i])[
                0
            ].tolist()
            vision_start_index = 0

            for doc_start, doc_end in doc_ranges:
                doc_pos_ids_list: list[torch.Tensor] = []

                # Advance pointer to collect vision region starts in this document
                doc_vision_starts: list[int] = []
                while (
                    vision_start_index < len(sample_vision_starts)
                    and sample_vision_starts[vision_start_index] < doc_end
                ):
                    doc_vision_starts.append(sample_vision_starts[vision_start_index])
                    vision_start_index += 1

                # Process [text tokens][vision tokens] pairs within this document
                pair_cursor = doc_start
                for vision_start in doc_vision_starts:
                    if sample_tokens[vision_start] == image_token_id:
                        # pyrefly: ignore [unsupported-operation]
                        t, h, w = grid_thw[image_index]
                        image_index += 1
                    else:
                        # pyrefly: ignore [unsupported-operation]
                        t, h, w = grid_thw_videos[video_index]
                        video_index += 1

                    llm_grid_t, llm_grid_h, llm_grid_w = (
                        t.item(),
                        h.item() // spatial_merge_size,
                        w.item() // spatial_merge_size,
                    )
                    text_len = vision_start - pair_cursor

                    # pos_id_offset may differ from pair_cursor due to compact
                    # spatial position IDs for vision regions
                    pos_id_offset = (
                        doc_pos_ids_list[-1].max() + 1
                        if len(doc_pos_ids_list) > 0
                        else 0
                    )
                    # [text tokens] — sequential positions, identical on all 3 axes
                    doc_pos_ids_list.append(
                        torch.arange(text_len).view(1, -1).expand(3, -1) + pos_id_offset
                    )
                    # [vision tokens] — 3D grid positions (T, H, W)
                    grid_key = (llm_grid_t, llm_grid_h, llm_grid_w)
                    if grid_key not in grid_cache:
                        t_index = (
                            torch.arange(llm_grid_t)
                            .view(-1, 1)
                            .expand(-1, llm_grid_h * llm_grid_w)
                            .flatten()
                        )
                        h_index = (
                            torch.arange(llm_grid_h)
                            .view(1, -1, 1)
                            .expand(llm_grid_t, -1, llm_grid_w)
                            .flatten()
                        )
                        w_index = (
                            torch.arange(llm_grid_w)
                            .view(1, 1, -1)
                            .expand(llm_grid_t, llm_grid_h, -1)
                            .flatten()
                        )
                        grid_cache[grid_key] = torch.stack([t_index, h_index, w_index])
                    doc_pos_ids_list.append(
                        grid_cache[grid_key] + text_len + pos_id_offset
                    )
                    pair_cursor = vision_start + llm_grid_t * llm_grid_h * llm_grid_w

                # Trailing [text tokens] after the last [text tokens][vision tokens] pair
                if pair_cursor < doc_end:
                    pos_id_offset = (
                        doc_pos_ids_list[-1].max() + 1
                        if len(doc_pos_ids_list) > 0
                        else 0
                    )
                    text_len = doc_end - pair_cursor
                    doc_pos_ids_list.append(
                        torch.arange(text_len).view(1, -1).expand(3, -1) + pos_id_offset
                    )

                llm_pos_ids_list.extend(doc_pos_ids_list)

            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            position_ids[:, sample_i, :] = llm_positions.to(position_ids.device)

        # --- Compute interleaved MRoPE cos/sin from position IDs ---

        freqs_cis = self.freqs_cis
        if isinstance(freqs_cis, DTensor):
            freqs_cis = freqs_cis.to_local()
        _maybe_check_max_pos(position_ids, max_valid_pos=freqs_cis.shape[0] - 1)
        head_dim = freqs_cis.shape[-1] // 2
        cos_cache = freqs_cis[:, :head_dim]
        sin_cache = freqs_cis[:, head_dim:]

        # Initialize with temporal positions, then overwrite H/W slices
        t_pos = position_ids[0].long()
        mrope_cos = cos_cache[t_pos]
        mrope_sin = sin_cache[t_pos]

        # Overwrite H and W slices with their own position lookups
        # Both halves of head_dim must be updated (head_dim = cat([freqs, freqs]))
        half = head_dim // 2
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = self.mrope_section[dim] * 3
            low = torch.arange(offset, length, 3, device=freqs_cis.device)
            col_indices = torch.cat([low, low + half])
            dim_pos = position_ids[dim].long()  # (batch, seq_len)
            mrope_cos[..., col_indices] = cos_cache[:, col_indices][dim_pos]
            mrope_sin[..., col_indices] = sin_cache[:, col_indices][dim_pos]

        return torch.cat([mrope_cos, mrope_sin], dim=-1).unsqueeze(2)

    def _compute_vision_positions(
        self,
        tokens: torch.Tensor,
        num_tokens_per_item: torch.Tensor,
        vision_token_id: int,
    ) -> list[tuple[int, int, int, int]]:
        """Compute (item_idx, sample_idx, vision_start, n_tokens) for each vision item.

        Finds where each contiguous run of vision placeholder tokens starts
        in the text sequence.

        Args:
            tokens: Token IDs (batch, seq_len)
            num_tokens_per_item: (num_items,) actual tokens per vision item
            vision_token_id: Placeholder token ID

        Returns:
            List of (item_idx, sample_idx, vision_start, n_tokens) tuples
        """
        vision_mask = tokens == vision_token_id
        flat_mask = vision_mask.view(-1)
        prev_mask = torch.cat(
            [torch.zeros(1, dtype=torch.bool, device=flat_mask.device), flat_mask[:-1]]
        )
        region_starts = torch.where(flat_mask & ~prev_mask)[0]
        seq_len = tokens.shape[1]

        positions = []
        for i in range(num_tokens_per_item.shape[0]):
            start = int(region_starts[i].item())
            n_tokens = int(num_tokens_per_item[i].item())
            positions.append((i, start // seq_len, start % seq_len, n_tokens))
        return positions

    def _get_vision_embeds(
        self,
        pixel_values: torch.Tensor,
        *,
        grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """Run vision encoder and return padded embeddings with token counts.

        Works for both images and videos — the ViT processes them identically.

        Args:
            pixel_values: Padded patches (num_items, max_num_patch, patch_dim)
            grid_thw: Grid dimensions (num_items, 3) for [t, h, w]

        Returns:
            merged_embeds: (num_items, max_tokens, dim) padded vision embeddings
            deepstack_features: List of (num_items, max_tokens, dim) per layer
            num_tokens_per_item: (num_items,) actual token count per item
        """
        merged_embeds, deepstack_features = self.vision_encoder(
            pixel_values, grid_thw=grid_thw
        )

        merge_unit = self.vision_encoder.spatial_merge_unit
        num_tokens_per_item = grid_thw.prod(-1) // merge_unit

        return merged_embeds, deepstack_features, num_tokens_per_item

    def _scatter_vision_embeds(
        self,
        inputs_embeds: torch.Tensor,
        *,
        merged_embeds: torch.Tensor,
        vision_positions: list[tuple[int, int, int, int]],
    ) -> torch.Tensor:
        """Scatter vision embeddings into text embeddings at placeholder positions.

        Copies directly from the padded vision encoder output into the text
        sequence.

        Args:
            inputs_embeds: Text embeddings (batch, seq_len, dim)
            merged_embeds: Padded vision embeddings (num_items, max_tokens, dim)
            vision_positions: List of (item_idx, sample_idx, vision_start, n_tokens)

        Returns:
            Updated embeddings
        """
        for item_idx, sample_idx, vision_start, n_tokens in vision_positions:
            inputs_embeds[sample_idx, vision_start : vision_start + n_tokens, :] = (
                merged_embeds[item_idx, :n_tokens, :]
            )
        return inputs_embeds

    def _deepstack_process(
        self,
        hidden_states: torch.Tensor,
        *,
        vision_positions: list[tuple[int, int, int, int]],
        deepstack_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Add vision embeddings to hidden states at vision token positions.

        Args:
            hidden_states: LLM hidden states (batch, seq_len, dim)
            vision_positions: List of (item_idx, sample_idx, vision_start, n_tokens)
            deepstack_embeds: Padded vision embeddings (num_items, max_tokens, dim)

        Returns:
            Updated hidden states
        """
        for item_idx, sample_idx, vision_start, n_tokens in vision_positions:
            hidden_states[sample_idx, vision_start : vision_start + n_tokens, :] += (
                deepstack_embeds[item_idx, :n_tokens, :]
            )
        return hidden_states

    def _prepare_multimodal_embeds(
        self,
        tokens: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None,
        pixel_values_videos: torch.Tensor | None,
        grid_thw: torch.Tensor | None,
        grid_thw_videos: torch.Tensor | None,
        special_tokens: dict[str, int],
        token_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        list[tuple[int, int, int, int]],
        list[tuple[int, int, int, int]],
        list[torch.Tensor] | None,
        list[torch.Tensor] | None,
    ]:
        """Embed tokens, run vision encoder, scatter vision into text, prepare DeepStack.

        Args:
            tokens: Input token IDs (batch_size, seq_len)
            pixel_values: Image patches or None
            pixel_values_videos: Video patches or None
            grid_thw: Grid dimensions for images or None
            grid_thw_videos: Grid dimensions for videos or None
            special_tokens: Special token definitions

        Returns:
            inputs_embeds: (batch, seq_len, dim) with vision tokens scattered in
            image_positions: List of (item_idx, sample_idx, vision_start, n_tokens)
            video_positions: List of (item_idx, sample_idx, vision_start, n_tokens)
            deepstack_image_features: List of (num_items, max_tokens, dim) or None
            deepstack_video_features: List of (num_items, max_tokens, dim) or None
        """
        image_token_id = special_tokens["image_id"]
        video_token_id = special_tokens["video_id"]

        inputs_embeds = (
            self.tok_embeddings(tokens) if self.tok_embeddings is not None else tokens
        )

        # Process image inputs
        image_positions: list[tuple[int, int, int, int]] = []
        deepstack_image_features = None
        if pixel_values is not None and grid_thw is not None:
            merged_embeds, deepstack_features, num_tokens = self._get_vision_embeds(
                pixel_values, grid_thw=grid_thw
            )
            image_positions = self._compute_vision_positions(
                tokens, num_tokens, image_token_id
            )
            if image_positions:
                inputs_embeds = self._scatter_vision_embeds(
                    inputs_embeds,
                    merged_embeds=merged_embeds,
                    vision_positions=image_positions,
                )
                deepstack_image_features = deepstack_features

        # Process video inputs
        video_positions: list[tuple[int, int, int, int]] = []
        deepstack_video_features = None
        if pixel_values_videos is not None and grid_thw_videos is not None:
            merged_embeds, deepstack_features, num_tokens = self._get_vision_embeds(
                pixel_values_videos, grid_thw=grid_thw_videos
            )
            video_positions = self._compute_vision_positions(
                tokens, num_tokens, video_token_id
            )
            if video_positions:
                inputs_embeds = self._scatter_vision_embeds(
                    inputs_embeds,
                    merged_embeds=merged_embeds,
                    vision_positions=video_positions,
                )
                deepstack_video_features = deepstack_features

        if self.tok_embeddings is not None:
            inputs_embeds = mask_embedding_output(
                inputs_embeds,
                token_mask,
                required=self._requires_embedding_token_mask,
            )

        return (
            inputs_embeds,
            image_positions,
            video_positions,
            deepstack_image_features,
            deepstack_video_features,
        )

    def forward(  # pyrefly: ignore [bad-override]
        self,
        tokens: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
        grid_thw_videos: torch.Tensor | None = None,
        attention_masks: AttentionMasksType | None = None,
        batch_metadata: BatchMetadata,
        special_tokens: dict[str, int],
    ):
        """Forward pass of Qwen3-VL.

        Args:
            tokens: Input token IDs (batch_size, seq_len)
            pixel_values: Flattened image patches (num_images, max_num_patches, patch_dim)
            pixel_values_videos: Flattened video patches (num_videos, max_num_patches, patch_dim)
            grid_thw: Grid dimensions for images (num_images, 3)
            grid_thw_videos: Grid dimensions for videos (num_videos, 3)
            attention_masks: Attention masks for block_causal / flex attention
            batch_metadata: Packed positions and physical input validity. Vision
                layers do not take it because they have no text padding.
            special_tokens: Special token definitions

        Returns:
            Output logits (batch_size, seq_len, vocab_size)
        """
        with hidden_z_loss_sequence(batch_metadata):
            positions = batch_metadata.positions
            token_mask = batch_metadata.token_mask
            (
                inputs_embeds,
                image_positions,
                video_positions,
                deepstack_image_features,
                deepstack_video_features,
            ) = self._prepare_multimodal_embeds(
                tokens,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                grid_thw=grid_thw,
                grid_thw_videos=grid_thw_videos,
                special_tokens=special_tokens,
                token_mask=token_mask,
            )

            # Compute MRoPE freqs when vision inputs are present
            if grid_thw is not None or grid_thw_videos is not None:
                # Per-position freqs_cis with 3D (T, H, W) positions baked in
                freqs_cis = self._compute_mrope_freqs(
                    tokens,
                    grid_thw=grid_thw,
                    grid_thw_videos=grid_thw_videos,
                    special_tokens=special_tokens,
                    positions=positions,
                )
            else:
                # Standard freqs_cis indexed by positions in each layer
                freqs_cis = self.freqs_cis

            # Apply transformer layers with DeepStack
            hidden_states = inputs_embeds
            for layer_idx, layer in self.layers.items():
                hidden_states = layer(
                    hidden_states,
                    freqs_cis,
                    attention_masks,
                    batch_metadata=batch_metadata,
                )

                # Apply DeepStack: add visual features to early layer hidden states
                layer_idx_int = int(layer_idx)
                if layer_idx_int < self.num_deepstack_layers:
                    if (
                        deepstack_image_features is not None
                        and image_positions
                        and layer_idx_int < len(deepstack_image_features)
                    ):
                        hidden_states = self._deepstack_process(
                            hidden_states,
                            vision_positions=image_positions,
                            deepstack_embeds=deepstack_image_features[layer_idx_int],
                        )
                    if (
                        deepstack_video_features is not None
                        and video_positions
                        and layer_idx_int < len(deepstack_video_features)
                    ):
                        hidden_states = self._deepstack_process(
                            hidden_states,
                            vision_positions=video_positions,
                            deepstack_embeds=deepstack_video_features[layer_idx_int],
                        )

            hidden_states = self._apply_final_norm(hidden_states, batch_metadata)
            if self._skip_lm_head:
                return hidden_states
            output = (
                self.lm_head(hidden_states)
                if self.lm_head is not None
                else hidden_states
            )
            return output

    @classmethod
    def prepare_config(
        cls,
        model_config: BaseModelConfig,
        *,
        config: ModelRuntimeConfig,
        **kwargs,
    ) -> None:
        model_config = cast(Qwen3VLModelConfig, model_config)
        Decoder.prepare_config(model_config, config=config, **kwargs)
        parallelism = config.parallelism
        from torchtitan.models.qwen3_vl.sharding import set_qwen3_vl_sharding_config

        set_qwen3_vl_sharding_config(
            model_config,
            loss_parallel=not parallelism.disable_loss_parallel,
            enable_ep=parallelism.expert_parallel_degree > 1,
        )

    @classmethod
    def get_nparams_and_flops(
        cls, model_config: BaseModelConfig, model: "nn.Module", seq_len: int
    ) -> tuple[int, int]:
        model_config = cast(Qwen3VLModelConfig, model_config)
        from torchtitan.models.utils import get_blockwise_nparams_and_flops

        attention = model_config.placed_layers()[0].attention
        assert isinstance(attention, GQAttentionConfig)
        assert attention.head_dim is not None
        return get_blockwise_nparams_and_flops(model_config, model, seq_len)
