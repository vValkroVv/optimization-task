"""Grouped-matmul (gmm) experts.

The default routed-expert implementation: all local experts are stored as a
single stacked weight and evaluated with ``torch._grouped_mm`` over the
per-expert token offsets produced by the token dispatcher.
"""

from typing import TYPE_CHECKING, TypeAlias

import torch
import torch.distributed._functional_collectives as funcol
from torch import nn
from torch.distributed.tensor import DTensor

from torchtitan.config.schema.models.common.moe.experts.gmm import GroupedExpertsConfig
from torchtitan.models.common.moe.dispatch import dispatcher_for

from torchtitan.models.common.aux_loss_math import expert_hidden_z_loss
from torchtitan.models.common.regularization import (
    AddAuxiliaryLoss,
    declare_aux_loss,
    aux_loss_args,
)
from torchtitan.protocols.module import Module
from torchtitan.protocols.optim import (
    DeclarativeOptimSpec,
    MatrixSplitSpec,
    OptimParamSpec,
)

from .swiglu import fused_swiglu

if TYPE_CHECKING:
    from torchtitan.distributed.deepep.fp8_state import FP8DispatchState

__all__ = ["GroupedExperts"]


_HIDDEN_Z_LOSS_KINDS = ("hidden_z_loss.w1", "hidden_z_loss.w3")


class GroupedExperts(Module, DeclarativeOptimSpec):
    optim_policies = (
        OptimParamSpec("w13_E2FD", "muon", MatrixSplitSpec(1, batch_ndim=2)),
        OptimParamSpec("w2_EDF", "muon", MatrixSplitSpec(1, batch_ndim=1)),
    )

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = GroupedExpertsConfig

    def __init__(self, config: Config):
        super().__init__()
        # These flags are assigned after schema construction by FP8 selection
        # and restored after __post_init__ by _copy/build. Check at the owning
        # runtime boundary before allocating parameters or importing kernels.
        if config.use_float8_grouped_gemm:
            from torchtitan.config.schema.models.common.moe.dispatch.deepep import (
                DeepEPTokenDispatcherConfig,
            )
            from torchtitan.config.schema.models.common.moe.dispatch.hybridep import (
                HybridEPTokenDispatcherConfig,
            )

            if not isinstance(
                config.token_dispatcher,
                (DeepEPTokenDispatcherConfig, HybridEPTokenDispatcherConfig),
            ):
                raise ValueError(
                    "use_float8_grouped_gemm requires a DeepEP or HybridEP "
                    f"dispatcher, got {type(config.token_dispatcher).__name__}."
                )
            if config.score_before_experts:
                raise ValueError(
                    "use_float8_grouped_gemm requires score_before_experts=False: "
                    "the fp8 experts apply the routing probs between their two "
                    "grouped GEMMs, not before dispatch."
                )
        self.num_experts = config.num_experts
        self._use_float8_grouped_gemm = config.use_float8_grouped_gemm
        assert config.dim is not None, "partial GroupedExperts.Config"
        self._sparse_fused_swiglu_quant = config.sparse_fused_swiglu_quant
        self.swiglu_limit = config.swiglu_limit
        self.swiglu_clip_counts: torch.Tensor | None = None
        # (gate, up): the order fused_swiglu chunks the w13 output in.
        self._hidden_z_loss_coefs = (
            config.w1_hidden_z_loss_coef,
            config.w3_hidden_z_loss_coef,
        )
        self._tp_degree = 1
        for kind, coef in zip(_HIDDEN_Z_LOSS_KINDS, self._hidden_z_loss_coefs):
            if coef != 0.0:
                declare_aux_loss(self, kind)
        if any(self._hidden_z_loss_coefs):
            if config.use_float8_grouped_gemm and config.sparse_fused_swiglu_quant:
                raise ValueError(
                    "GroupedExperts w1/w3 hidden z-loss needs the bf16 SwiGLU on "
                    "the fp8 path: the fused SwiGLU+quant backward hands w13 an fp8 "
                    "gradient the z-loss gradient cannot be added to. Set "
                    "fp8.sparse_fused_swiglu_quant=False."
                )
        self.w13_E2FD = nn.Parameter(
            torch.empty(config.num_experts, 2, config.hidden_dim, config.dim)
        )
        if config.use_float8_grouped_gemm:
            from torchtitan.ops.float8 import quantize_expert_weights  # noqa: F401
            from torchtitan.ops.float8.grouped_gemm import GroupedGemmFp8Wrapper

            self.handle1 = GroupedGemmFp8Wrapper(num_sms=config.deep_gemm_num_sms)
            self.handle2 = GroupedGemmFp8Wrapper(num_sms=config.deep_gemm_num_sms)
        self.w2_EDF = nn.Parameter(
            torch.empty(config.num_experts, config.dim, config.hidden_dim)
        )
        assert config.token_dispatcher is not None  # resolved in __post_init__
        self.score_before_experts = config.score_before_experts
        self.token_dispatcher = config.token_dispatcher.build()

    def _self_grouped_param_axes(self):
        """Expert weights carry the expert count as their dim-0 group axis."""
        return ((w, self.num_experts) for w in (self.w13_E2FD, self.w2_EDF))

    def _self_named_weight_slices(self) -> dict[str, list[tuple[str, tuple]]]:
        """Which half of dim 1 of ``w13_E2FD`` is w1 and which is w3."""
        if getattr(self, "w13_E2FD", None) is None:
            return {}
        return {
            "w13_E2FD": [
                ("w1_EFD", (slice(None), slice(0, 1))),
                ("w3_EFD", (slice(None), slice(1, 2))),
            ]
        }

    def _local_expert_weights(self) -> list[torch.Tensor]:
        """Local ``(E, 2F, D)`` w13 view and ``(E, D, F)`` w2 for the grouped GEMMs."""
        w13_E2FD, w2_EDF = (
            w.to_local() if isinstance(w, DTensor) else w
            for w in (self.w13_E2FD, self.w2_EDF)
        )
        num_experts, _, hidden_dim, dim = w13_E2FD.shape
        return [w13_E2FD.view(num_experts, 2 * hidden_dim, dim), w2_EDF]

    def _quantize_local_expert_weights(self) -> list[torch.Tensor]:
        """The fused local expert weights as fp8, one edge each."""
        from torchtitan.ops.float8.quantize_expert_weights import (
            quantize_expert_weight,
        )

        return [quantize_expert_weight(w) for w in self._local_expert_weights()]

    def _clip_counts(self) -> torch.Tensor | None:
        """Where the SwiGLU adds its clamp counts; None when nothing is clamped."""
        return self.swiglu_clip_counts if self.swiglu_limit > 0.0 else None

    @property
    def needs_token_mask(self) -> bool:
        return self.training and any(self._hidden_z_loss_coefs)

    @property
    def needs_capacity_mask(self) -> bool:
        return self.token_dispatcher.needs_capacity_mask

    def _apply_hidden_z_loss(
        self,
        h_R2F: torch.Tensor,
        *,
        num_tokens_per_expert: torch.Tensor,
        num_tokens_per_expert_padded: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the w1/w3 hidden z-loss to the fused w13 output (value unchanged).

        Compute each penalty on its half (gate first), then splice both into
        the original fused tensor without copying its activations.
        ``num_tokens_per_expert`` counts real rows per local expert; FP8 also
        supplies ``num_tokens_per_expert_padded`` including alignment padding.
        BF16 real rows form one prefix before any buffer slack.
        """
        if not self.training or not any(self._hidden_z_loss_coefs):
            return h_R2F
        assignment_count = num_tokens_per_expert.sum(dtype=torch.int64)
        rows = torch.arange(h_R2F.shape[0], device=h_R2F.device, dtype=torch.int64)
        if num_tokens_per_expert_padded is None:
            token_mask = rows < assignment_count
        else:
            group_ends = num_tokens_per_expert_padded.cumsum(0, dtype=torch.int64)
            real_ends = (
                group_ends - num_tokens_per_expert_padded + num_tokens_per_expert
            )
            experts = torch.searchsorted(group_ends, rows, right=True).clamp_max(
                real_ends.numel() - 1
            )
            token_mask = rows < real_ends[experts]
        ownership_factor = 1.0
        ep_mesh = getattr(self.token_dispatcher, "ep_mesh", None)
        if ep_mesh is not None:
            ep_degree = ep_mesh.size()
            ownership_factor = ep_degree / self._tp_degree
            if ep_degree > 1:
                assignment_count = funcol.all_reduce(
                    assignment_count, "sum", ep_mesh.get_group()
                )
        output = h_R2F
        for kind, coef, half in zip(
            _HIDDEN_Z_LOSS_KINDS,
            self._hidden_z_loss_coefs,
            h_R2F.chunk(2, dim=-1),
        ):
            if coef != 0.0:
                loss = (
                    expert_hidden_z_loss(
                        half,
                        coef=coef,
                        token_mask=token_mask,
                        assignment_count=assignment_count,
                    )
                    * ownership_factor
                )
                output = AddAuxiliaryLoss.apply(
                    output, loss, *aux_loss_args(self, kind)
                )
        return output

    def _experts_forward(
        self,
        x_RD: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
    ) -> torch.Tensor:
        """Raw expert computation without dispatch/combine.

        Shape suffixes here describe logical grouped-mm inputs, not physical
        sharding. Under EP, E may be a local shard of experts; under TP,
        expert weights shard hidden dimensions instead; under SP, R may be a
        local token shard. Keep logical capital suffixes here to avoid encoding
        a specific parallel layout in these local tensor names.

        ``num_tokens_per_expert_E`` counts retained assignments per expert;
        BF16 expert groups have no alignment padding.
        """
        w13_E2FD, w2_EDF = self._local_expert_weights()
        offsets_E = torch.cumsum(num_tokens_per_expert_E, dim=0, dtype=torch.int32)
        h_R2F = torch._grouped_mm(
            x_RD.bfloat16(),
            w13_E2FD.bfloat16().transpose(-2, -1),
            offs=offsets_E,
        )
        h_R2F = self._apply_hidden_z_loss(
            h_R2F,
            num_tokens_per_expert=num_tokens_per_expert_E,
        )
        clip_counts = self._clip_counts()
        h_RF = fused_swiglu(
            h_R2F, swiglu_limit=self.swiglu_limit, clip_counts=clip_counts
        )
        if clip_counts is not None:
            clip_counts[2].add_(
                num_tokens_per_expert_E.sum(dtype=torch.int64) * h_RF.shape[-1]
            )
        return torch._grouped_mm(
            h_RF, w2_EDF.bfloat16().transpose(-2, -1), offs=offsets_E
        ).type_as(x_RD)

    def _fp8_experts_forward(
        self,
        x_RD: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
        fp8_state: "FP8DispatchState",
    ) -> torch.Tensor:
        """Blockwise fp8 expert compute over 128-padded token groups.

        ``num_tokens_per_expert_E`` is the unpadded per-expert count; only the
        hidden z-loss reads it, to tell routed rows from padding.
        """
        from torchtitan.ops.float8.triton_kernels.fused_swiglu_quantization import (
            fused_swiglu_quantized_fn,
        )
        from torchtitan.ops.float8.triton_kernels.utils import build_m_indices

        fp8_weights = fp8_state.fp8_expert_weights
        if fp8_weights is None:
            # The backend had nothing to overlap the quantization with.
            fp8_weights = self._quantize_local_expert_weights()
        w13_E2FD, w2_EDF = fp8_weights
        # ``x_RD`` is whatever the dispatcher returned: the payload, or the edge
        # carrying its gradient. See the gradient-edge note in hybridep.py.
        use_edges = fp8_state.uses_gradient_edges
        if use_edges:
            # It is the edge carrying the gradient; the payload is off the graph.
            payload = fp8_state.padded_tokens
            assert payload is not None, (
                "a backend declaring gradient edges must put the payload in "
                "padded_tokens: the experts have nothing else to compute on"
            )
        else:
            # It is the payload, and therefore its own edge -- the first GEMM
            # needs no separate one.
            payload = x_RD
        sizes = fp8_state.padded_group_sizes_list
        m_indices_R = build_m_indices(
            fp8_state.padded_group_sizes_t, num_rows=payload.shape[0]
        )

        # fused_swiglu_quant=False return BF16 grads, so we don't need to return edge
        fused_swiglu_quant = self._sparse_fused_swiglu_quant
        fc1_output, fc1_edge = self.handle1.group_gemm(
            tensor_groups=payload,
            weights=w13_E2FD,
            grad_edge=x_RD if use_edges else None,
            tensor_groups_sizes=sizes,
            tensor_groups_sizes_cpu=fp8_state.padded_group_sizes_cpu,
            tensor_groups_sizes_padded=fp8_state.padded_group_sizes_t,
            m_indices=m_indices_R,
            fp8_grad_output=use_edges and fused_swiglu_quant,
        )
        clip_counts = self._clip_counts()
        if fused_swiglu_quant:
            intermediate_edge, intermediate = fused_swiglu_quantized_fn(
                fc1_edge,
                fc1_output,
                fp8_state.permuted_probs,
                swiglu_limit=self.swiglu_limit,
                clip_counts=clip_counts,
            )
        else:
            fc1_output = self._apply_hidden_z_loss(
                fc1_output,
                num_tokens_per_expert=num_tokens_per_expert_E,
                num_tokens_per_expert_padded=fp8_state.padded_group_sizes_t,
            )
            intermediate = fused_swiglu(
                fc1_output,
                fp8_state.permuted_probs.reshape(-1, 1),
                swiglu_limit=self.swiglu_limit,
                clip_counts=clip_counts,
            )
            intermediate_edge = None
        if clip_counts is not None:
            # The kernels scan the 128-padded rows; count the routed ones.
            half_width = fc1_output.shape[-1] // 2
            clip_counts[2].add_(
                num_tokens_per_expert_E.sum(dtype=torch.int64) * half_width
            )
        routed_output_RD, output_edge = self.handle2.group_gemm(
            tensor_groups=intermediate,
            weights=w2_EDF,
            grad_edge=intermediate_edge,
            tensor_groups_sizes=sizes,
            tensor_groups_sizes_cpu=fp8_state.padded_group_sizes_cpu,
            tensor_groups_sizes_padded=fp8_state.padded_group_sizes_t,
            m_indices=m_indices_R,
            fp8_grad_output=use_edges,
        )
        if use_edges:
            fp8_state.output_fp8_edge = output_edge
        return routed_output_RD

    def forward(
        self,
        x_BLD: torch.Tensor,
        topk_scores_BLK: torch.Tensor,
        topk_expert_ids_BLK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatch tokens to experts, compute, combine, and scatter_add.

        Returns ``(B, L_local, D)``: the caller declares it sequence-sharded.

        When parallelized, ``local_map`` (from ``sharding_config``) handles
        DTensor→local conversion on entry and local→DTensor(Partial) wrapping
        on exit. The forward body operates on plain local tensors.
        """
        B, L, D = x_BLD.shape
        K = topk_scores_BLK.size(-1)
        T = B * L
        x_TD = x_BLD.view(T, D)
        topk_scores_TK = topk_scores_BLK.view(T, K)
        topk_expert_ids_TK = topk_expert_ids_BLK.view(T, K)
        dispatch_kwargs: dict[str, object] = {}
        if self._use_float8_grouped_gemm:
            # fp8 dispatch is not configured separately: the padded expert-major
            # fp8 layout exists for these grouped GEMMs, so the two are one
            # choice, made here.
            dispatch_kwargs["use_fp8_dispatch"] = True
            dispatch_kwargs["expert_weights"] = self._local_expert_weights()
        if self.needs_capacity_mask and token_mask is not None:
            dispatch_kwargs["capacity_mask_T"] = token_mask.reshape(-1)
        dispatch_result = self.token_dispatcher.dispatch(
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            num_local_tokens_per_expert_E,
            score_before_experts=self.score_before_experts,
            **dispatch_kwargs,
        )
        (
            routed_input_RD,
            num_global_tokens_per_local_expert_e,
            metadata,
        ) = dispatch_result
        if self._use_float8_grouped_gemm:
            fp8_state = metadata.state.fp8
            if fp8_state is None:
                raise ValueError(
                    "fp8 grouped experts require FP8 dispatch state; the "
                    f"{type(self.token_dispatcher).__name__} did not produce one."
                )
            routed_output_RD = self._fp8_experts_forward(
                routed_input_RD,
                num_global_tokens_per_local_expert_e,
                fp8_state,
            )
        else:
            routed_output_RD = self._experts_forward(
                routed_input_RD,
                num_global_tokens_per_local_expert_e,
            )
        out_TD = self.token_dispatcher.combine(routed_output_RD, metadata, x_TD)
        # Reshaped here, under local_map: the flat (T, D) view is row-major over
        # (b, l_local) and is not a contiguous slice of the global sequence, so
        # it must never surface as a DTensor.
        return out_TD.view(B, -1, D)

    def sync_combine(self) -> None:
        """Wait for an asynchronous combine, so the caller can overlap work with it."""
        self.token_dispatcher.sync_combine()

    def parallelize(self, parallel_dims) -> None:
        """Parallelize expert weights, then settle the dispatcher's EP mesh."""
        self._tp_degree = parallel_dims.tp
        super().parallelize(parallel_dims)
        w13 = self.w13_E2FD
        if (
            any(self._hidden_z_loss_coefs)
            and isinstance(w13, DTensor)
            and any(p.is_shard(2) for p in w13.placements)
        ):
            # The logsumexp runs over the local hidden shard only.
            raise ValueError(
                "GroupedExperts w1/w3 hidden z-loss does not support experts "
                f"sharded on the hidden dim (w13_E2FD placements {w13.placements}); "
                "use expert parallelism instead of TP for the routed experts."
            )
        # TODO(@pianpwk): with spmd_types and set_current_mesh a backend could
        # read the mesh itself instead of being handed it.
        self.token_dispatcher = dispatcher_for(
            self.token_dispatcher, ep_mesh=parallel_dims.get_optional_mesh("ep")
        )
