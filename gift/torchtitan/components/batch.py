# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any

import torch
import torch.nn as nn

from torchtitan.config import ParallelismConfig
from torchtitan.protocols.batch import BatchMetadata
from torchtitan.distributed import ParallelDims
from torchtitan.distributed.context_parallel import prepare_context_parallel_input
from torchtitan.models.common.attention import AttentionMaskKind, MaskType
from torchtitan.models.common.decoder_blocks import Decoder
from torchtitan.models.common.regularization import (
    requires_complete_hidden_row_counts,
)


def get_token_mask(
    input_dict: dict[str, torch.Tensor], *, labels: torch.Tensor, sft_mode: bool = False
) -> torch.Tensor | None:
    """Read physical validity; unpadded pretraining can omit the mask."""
    token_mask = input_dict.get("token_mask")
    if token_mask is None:
        if sft_mode:
            raise ValueError("SFT batches require producer physical token_mask")
        return None
    if (
        not isinstance(token_mask, torch.Tensor)
        or token_mask.dtype != torch.bool
        or token_mask.shape != labels.shape
    ):
        raise ValueError(
            "token_mask must be a bool tensor with the same shape as labels"
        )
    return token_mask


def get_token_labels_mask(
    input_dict: dict[str, torch.Tensor], *, labels: torch.Tensor, sft_mode: bool
) -> torch.Tensor | None:
    """Use producer supervision when present; plain pretraining reuses validity."""
    token_labels_mask = input_dict.get("token_labels_mask")
    if token_labels_mask is None:
        if sft_mode:
            raise ValueError("SFT batches require producer token_labels_mask")
        return get_token_mask(input_dict, labels=labels)
    if (
        not isinstance(token_labels_mask, torch.Tensor)
        or token_labels_mask.dtype != torch.bool
        or token_labels_mask.shape != labels.shape
    ):
        raise ValueError("token_labels_mask must be bool with shape [B, S]")
    return token_labels_mask


def prepare_decoder_batch(
    input_dict: dict[str, torch.Tensor],
    labels: torch.Tensor,
    model_parts: list[nn.Module],
    *,
    parallel_dims: ParallelDims,
    parallelism: ParallelismConfig,
    device: torch.device,
    sft_mode: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
    """Prepare shared model inputs, labels and supported decoder arguments.

    Loss targets stay with the loss owner and are packed by the final consumer
    after context-parallel sharding.
    """
    if sft_mode and parallel_dims.cp_enabled:
        raise ValueError("SFT batches require context_parallel_degree=1")
    token_mask = get_token_mask(input_dict, labels=labels, sft_mode=sft_mode)
    inputs = input_dict.get("input")
    extra_inputs = {
        k: v
        for k, v in input_dict.items()
        if k
        not in (
            "input",
            "token_mask",
            "token_labels_mask",
            "pre_shift_target_counts",
        )
    }
    extra_kwargs: dict[str, Any] = {}

    positions = extra_inputs.pop("positions", None)
    model = model_parts[0]
    if isinstance(model, Decoder):
        attn_config = model.attention_config

        if attn_config.mask_type == MaskType.BLOCK_CAUSAL:
            assert positions is not None, (
                "block_causal mask requires per-document positions from the dataloader"
            )
        else:
            positions = torch.arange(
                labels.shape[1], dtype=torch.int32, device=labels.device
            ).repeat(labels.shape[0], 1)

        if attn_config.attention_mask_kind == AttentionMaskKind.BLOCK_MASK:
            extra_kwargs["attention_masks"] = model.get_attention_masks(
                positions=positions,
            )

    extra_kwargs["batch_metadata"] = prepare_batch_metadata(
        input_dict,
        labels,
        model_parts,
        positions=positions,
        token_mask=token_mask,
        sft_mode=sft_mode,
    )

    if parallel_dims.cp_enabled:
        if token_mask is not None and any(
            requires_complete_hidden_row_counts(module)
            for part in model_parts
            for module in part.modules()
        ):
            num_physical = token_mask.sum(dtype=torch.int64).item()
            if 0 < num_physical < token_mask.numel():
                raise ValueError(
                    "Context-parallel hidden z-loss requires complete row counts "
                    "for nonuniform physical token masks"
                )
        inputs, labels, extra_kwargs = prepare_context_parallel_input(
            inputs,
            labels,
            extra_kwargs,
            parallel_dims.get_mesh("cp"),
            device,
            parallelism.context_parallel_load_balancer,
        )

    return inputs, labels, extra_inputs, extra_kwargs


def prepare_pipeline_inputs(
    prepared: list[
        tuple[
            torch.Tensor | None,
            torch.Tensor,
            dict[str, torch.Tensor],
            dict[str, Any],
        ]
    ],
    *,
    has_first_stage: bool,
) -> tuple[list[tuple[torch.Tensor, ...]], list[dict[str, Any]]]:
    """Assemble model arguments for a metadata pipeline schedule."""
    arg_mbs: list[tuple[torch.Tensor, ...]] = []
    kwarg_mbs: list[dict[str, Any]] = []
    for inputs, _, extra_inputs, extra_kwargs in prepared:
        if has_first_stage:
            assert inputs is not None, "first PP stage must receive input"
            arg_mbs.append((inputs,))
            kwarg_mbs.append({**extra_inputs, **extra_kwargs})
        else:
            arg_mbs.append(())
            kwarg_mbs.append(extra_kwargs)
    return arg_mbs, kwarg_mbs


def prepare_batch_metadata(
    input_dict: dict[str, torch.Tensor],
    labels: torch.Tensor,
    model_parts: list[nn.Module],
    *,
    positions: torch.Tensor | None,
    token_mask: torch.Tensor | None,
    sft_mode: bool = False,
) -> BatchMetadata:
    """Finalize one original-row microbatch after callbacks."""
    if sft_mode and token_mask is None:
        raise ValueError("SFT batches require producer physical token_mask")
    raw_counts = input_dict["pre_shift_target_counts"]
    if raw_counts.shape != (labels.shape[0],) or raw_counts.dtype != torch.int64:
        raise ValueError("pre_shift_target_counts must be int64 with shape [B]")
    token_labels_mask: torch.Tensor | None = get_token_labels_mask(
        input_dict, labels=labels, sft_mode=sft_mode
    )
    model = model_parts[0]
    if not getattr(model, "_needs_token_labels_mask", True):
        token_labels_mask = None
    num_heads = (
        getattr(model, "_num_loss_heads", getattr(model, "_num_mtp_heads", 0) + 1) - 1
        if model.training
        else 0
    )
    horizon_positions = input_dict.get("positions", positions)

    def build_metadata(
        horizon: torch.Tensor | None, *, mtp_heads: tuple[BatchMetadata, ...] = ()
    ) -> BatchMetadata:
        return BatchMetadata(
            mtp_heads=mtp_heads,
            positions=positions,
            token_mask=token_mask,
            token_labels_mask=token_labels_mask,
            pre_shift_target_counts=raw_counts,
            input_horizon_mask=horizon,
        )

    mtp_heads = []
    previous_horizon = None
    for head in range(1, num_heads + 1):
        horizon = None
        if getattr(model, "_needs_mtp_horizons", True):
            horizon = input_horizon_mask(
                labels,
                horizon_positions,
                head,
                token_mask=token_mask,
                previous_horizon=previous_horizon,
            )
            previous_horizon = horizon
        mtp_heads.append(build_metadata(horizon))
    return build_metadata(token_mask, mtp_heads=tuple(mtp_heads))


def input_horizon_mask(
    reference: torch.Tensor,
    positions: torch.Tensor | None,
    head: int,
    *,
    token_mask: torch.Tensor | None,
    previous_horizon: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select complete input horizons; reference supplies token shape and device."""
    if previous_horizon is not None:
        result = previous_horizon.clone()
        # Earlier heads already checked the shorter horizons; only extend by one.
        offsets = (head,)
    else:
        if token_mask is None:
            result = torch.ones_like(reference, dtype=torch.bool)
        else:
            result = token_mask.clone()
        offsets = range(1, head + 1)
    for offset in offsets:
        future = torch.zeros_like(result)
        if offset < result.shape[1]:
            future[:, :-offset] = True if token_mask is None else token_mask[:, offset:]
            if positions is not None:
                future[:, :-offset] &= (
                    positions[:, offset:] == positions[:, :-offset] + offset
                )
        result &= future
    return result


def split_pipeline_batch(
    input_dict: dict[str, torch.Tensor],
    labels: torch.Tensor,
    *,
    batch_size: int,
    num_microbatches: int,
) -> list[tuple[dict[str, torch.Tensor], torch.Tensor]]:
    """Split original sample rows before constructing per-microbatch context."""
    from torch.distributed.pipelining.microbatch import split_args_kwargs_into_chunks

    if labels.shape[0] != batch_size:
        raise ValueError(
            f"Pipeline batch requires {batch_size} rows, got {labels.shape[0]}"
        )
    if num_microbatches < 1 or batch_size % num_microbatches:
        raise ValueError(
            "The sample count must be divisible by the pipeline microbatch count"
        )
    args, kwargs = split_args_kwargs_into_chunks(
        (labels,), input_dict, num_microbatches
    )
    return [(data, target) for (target,), data in zip(args, kwargs, strict=True)]
