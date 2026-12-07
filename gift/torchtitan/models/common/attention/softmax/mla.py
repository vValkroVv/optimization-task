"""Multi-head Latent Attention (MLA).

DeepSeek-V3 style low-rank Q/KV compression with a decoupled RoPE head. Shared by
``deepseek_v3`` and ``gift_moe``.
"""

import math
from typing import TypeAlias

import torch

from torchtitan.config.schema.models.common.attention.softmax.mla import MLAConfig
from torchtitan.models.common.attention.const import AttentionMasksType
from torchtitan.models.common.attention.softmax.gqa import SoftmaxAttention
from torchtitan.models.common.embeddings.rope import (
    apply_rotary_emb_complex,
)
from torchtitan.models.common.regularization import (
    AddAuxiliaryLoss,
    aux_loss_args,
    declare_aux_loss,
    hidden_z_loss,
    resolve_hidden_batch_metadata,
)
from torchtitan.protocols.optim import (
    IOptimSpecProvider,
    MatrixPieceSpec,
    MatrixSpec,
    MatrixSplitOptions,
    MatrixSplitSpec,
    ModuleOptimSpec,
    OptimParamSpec,
)
from torchtitan.tools.logging import logger

__all__ = ["MLA"]


class MLA(SoftmaxAttention, IOptimSpecProvider):
    """MLA module. The inner softmax kernel (SDPA/Flex/Varlen) is pluggable via
    ``inner_attention``."""

    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        split_heads = options.head_split_grouping is not None
        q_name = "wq" if self.q_lora_rank == 0 else "wq_b"
        kv_split = None
        matrices: tuple[MatrixSpec, ...] = ()
        if split_heads:
            sub_splits = (
                (self.qk_nope_head_dim, self.v_head_dim)
                if options.split_kv_up_projection
                else ()
            )
            if sub_splits and options.head_split_group_size != 1:
                raise ValueError(
                    "MLA K/V head splitting requires head_split_group_size=1"
                )
            kv_split = MatrixSplitSpec(
                self.n_heads,
                sub_splits=sub_splits,
                group_size=options.head_split_group_size,
            )
        elif options.split_kv_up_projection:
            # Storage interleaves K/V per head. Assemble independent whole K and
            # V matrices, matching separate up-projections without changing weights.
            head_width = self.qk_nope_head_dim + self.v_head_dim
            matrices = tuple(
                MatrixSpec(
                    name,
                    tuple(
                        MatrixPieceSpec(
                            "wkv_b.weight",
                            (
                                slice(
                                    head * head_width + offset,
                                    head * head_width + offset + width,
                                ),
                                slice(None),
                            ),
                        )
                        for head in range(self.n_heads)
                    ),
                )
                for name, offset, width in (
                    ("kv_up_k", 0, self.qk_nope_head_dim),
                    ("kv_up_v", self.qk_nope_head_dim, self.v_head_dim),
                )
            )
        return ModuleOptimSpec(
            policies=(
                OptimParamSpec(
                    f"{q_name}.weight",
                    "muon",
                    (
                        MatrixSplitSpec(
                            self.n_heads, group_size=options.head_split_group_size
                        )
                        if split_heads
                        else None
                    ),
                ),
                OptimParamSpec("wkv_b.weight", "muon", kv_split),
                OptimParamSpec(
                    "wo.weight",
                    "muon",
                    (
                        MatrixSplitSpec(
                            self.n_heads,
                            dim=1,
                            group_size=options.head_split_group_size,
                        )
                        if split_heads and options.head_split_output_projection
                        else None
                    ),
                ),
            ),
            matrices=matrices,
        )

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = MLAConfig

    def __init__(self, config: Config):
        super().__init__()
        self.dim = config.dim
        self.n_heads = config.n_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self._mla_q_latent_z_loss_coef = config.q_latent_hidden_z_loss_coef
        self._mla_kv_latent_z_loss_coef = config.kv_latent_hidden_z_loss_coef
        self._mla_q_latent_abs_zero_grad = config.q_latent_hidden_z_loss_abs_zero_grad
        self._mla_kv_latent_abs_zero_grad = config.kv_latent_hidden_z_loss_abs_zero_grad
        if self.q_lora_rank == 0 and self._mla_q_latent_z_loss_coef != 0.0:
            logger.warning(
                "MLA q_latent_hidden_z_loss_coef is ignored when q_lora_rank=0: "
                "full-rank Q has no latent."
            )
            self._mla_q_latent_z_loss_coef = 0.0
        if self._mla_q_latent_z_loss_coef != 0.0:
            declare_aux_loss(self, "hidden_z_loss.q_latent")
        if self._mla_kv_latent_z_loss_coef != 0.0:
            declare_aux_loss(self, "hidden_z_loss.kv_latent")

        # Which path is populated is checked in Config.__post_init__.
        if self.q_lora_rank == 0:
            assert config.wq is not None
            self.wq = config.wq.build()
        else:
            assert config.wq_a is not None and config.wq_b is not None
            assert config.q_norm is not None
            self.wq_a = config.wq_a.build()
            self.q_norm = config.q_norm.build()
            self.wq_b = config.wq_b.build()

        # TODO(fegin): revisit
        # https://github.com/pytorch/torchtitan/pull/2785#discussion_r3034078575
        wkv_a, wkv_b, wo, kv_norm = config._projections()
        self.wkv_a = wkv_a.build()
        self.kv_norm = kv_norm.build()
        self.wkv_b = wkv_b.build()
        self.wo = wo.build()
        # Optional sigmoid output gate (gate_proj: dim -> n_heads*v_head_dim)
        self.gate = config.gate.build() if config.gate is not None else None

        # Latent up-projection scaling. q_hidden_dim is dim on the full-rank Q
        # path, so alpha_q == 1 there and only the q_lora_rank > 0 path is scaled.
        self.alpha_q = 1.0
        self.alpha_kv = 1.0
        if config.use_mla_scaling_factor:
            assert config.dim is not None, "partial MLA.Config"
            q_hidden_dim = config.dim if self.q_lora_rank == 0 else self.q_lora_rank
            self.alpha_q = math.sqrt(config.dim / q_hidden_dim)
            self.alpha_kv = math.sqrt(config.dim / self.kv_lora_rank)

        self.softmax_scale = self.qk_head_dim**-0.5

        # Into softmax_scale, not the cache: only part of the head is rotated but
        # the compensation must reach the whole logit. Squared: q and k both.
        if config.yarn_factor is not None:
            mscale = 0.1 * config.mscale * math.log(config.yarn_factor) + 1.0
            self.softmax_scale = self.softmax_scale * mscale * mscale

        self.inner_attention = config.inner_attention.build()

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_masks: AttentionMasksType | None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.size()
        metadata = resolve_hidden_batch_metadata()

        # Query projection
        if self.q_lora_rank == 0:
            q = self.alpha_q * self.wq(x)
        else:
            q_latent = self.wq_a(x)
            q_latent = self.alpha_q * self.q_norm(q_latent)
            if self.training and self._mla_q_latent_z_loss_coef != 0.0:
                q_latent = AddAuxiliaryLoss.apply(
                    q_latent,
                    hidden_z_loss(
                        q_latent,
                        coef=self._mla_q_latent_z_loss_coef,
                        abs_zero_grad=self._mla_q_latent_abs_zero_grad,
                        token_mask=metadata.token_mask,
                        weights=metadata.hidden_z_weights.intermediate,
                    ),
                    *aux_loss_args(self, "hidden_z_loss.q_latent"),
                )
            q = self.wq_b(q_latent)
        q = q.view(bsz, seqlen, -1, self.qk_head_dim)
        q_nope, q_pe = torch.split(
            q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        (q_pe,) = apply_rotary_emb_complex(
            q_pe, freqs_cis=freqs_cis, positions=positions
        )
        q = torch.cat([q_nope, q_pe], dim=-1)

        # Key-value projection
        kv = self.wkv_a(x)
        kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)

        (k_pe,) = apply_rotary_emb_complex(
            k_pe.unsqueeze(2), freqs_cis=freqs_cis, positions=positions
        )

        kv = self.alpha_kv * self.kv_norm(kv)
        if self.training and self._mla_kv_latent_z_loss_coef != 0.0:
            kv = AddAuxiliaryLoss.apply(
                kv,
                hidden_z_loss(
                    kv,
                    coef=self._mla_kv_latent_z_loss_coef,
                    abs_zero_grad=self._mla_kv_latent_abs_zero_grad,
                    token_mask=metadata.token_mask,
                    weights=metadata.hidden_z_weights.intermediate,
                ),
                *aux_loss_args(self, "hidden_z_loss.kv_latent"),
            )
        output = self.forward_latents(q, kv, k_pe, attention_masks=attention_masks)
        if self.gate is not None:
            output = self.gate(x, output)
        return self.wo(output)

    def forward_latents(
        self,
        q: torch.Tensor,
        kv_latent: torch.Tensor,
        k_pe: torch.Tensor,
        *,
        attention_masks: AttentionMasksType | None,
    ) -> torch.Tensor:
        """Attend from local rotated queries and normalized KV latents."""
        bsz, seqlen = q.shape[:2]
        kv = self.wkv_b(kv_latent)
        kv = kv.view(*kv.shape[:2], -1, self.qk_nope_head_dim + self.v_head_dim)
        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k = torch.cat(
            [k_nope, k_pe.expand(*k_nope.shape[:-1], self.qk_rope_head_dim)], dim=-1
        )

        output = self.inner_attention(
            q, k, v, attention_masks=attention_masks, scale=self.softmax_scale
        ).contiguous()
        return output.view(bsz, seqlen, -1)
