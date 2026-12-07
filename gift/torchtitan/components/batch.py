# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, cast

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh

from torchtitan.components.batch_layout import (
    flatten_token_rows,
    flatten_cp_batch,
)
from torchtitan.config import CPConfig, ParallelismConfig
from torchtitan.distributed import ParallelDims
from torchtitan.distributed.context_parallel import shard_cp_batch
from torchtitan.models.common.attention import (
    AttentionMaskKind,
    MaskType,
    VarlenMetadata,
    create_varlen_metadata_for_document,
)
from torchtitan.models.common.decoder_blocks import Decoder
from torchtitan.protocols.batch import (
    BatchMetadata,
    HiddenZWeights,
    MTPLossInputs,
    SequenceShard,
)
from torchtitan.protocols.mtp import MTPBatch


def prepare_decoder_batch(
    input_dict: dict[str, torch.Tensor],
    labels: torch.Tensor,
    model_parts: list[nn.Module],
    *,
    parallel_dims: ParallelDims,
    parallelism: ParallelismConfig,
    needs_hidden_z_weights: bool,
    needs_final_hidden_z_weights: bool,
    needs_cp_full_token_mask: bool = False,
    needs_activation_token_masks: bool = False,
    sft_mode: bool = False,
    pad_token_id: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor, dict[str, torch.Tensor], dict[str, Any]]:
    """Prepare a Decoder batch, flattening and sharding token rows whenever CP is on.

    The selected model part must implement the Decoder interface.
    Attention metadata is built before forward; batch metadata is constructed
    once after all tensor transformations. Producer positions and physical masks
    stay in input_dict on CPU until their device fields are prepared.
    CP input padding uses the dataloader's validated pad_token_id.
    """
    from torchtitan.components.loss import IGNORE_INDEX

    model = cast(Decoder, model_parts[0])
    num_mtp_heads = model._num_mtp_heads if model.training else 0
    if parallel_dims.cp_enabled and (labels.ndim != 2 or min(labels.shape) < 1):
        raise ValueError("CP requires nonempty labels [B,S] after callbacks")
    padding = -labels.numel() % parallel_dims.cp if parallel_dims.cp_enabled else 0

    batch_size, seq_len = labels.shape
    positions = input_dict.get("positions")
    token_mask = get_token_mask(input_dict, labels=labels, sft_mode=sft_mode)
    if token_mask is None and padding:
        # MTP lookahead consumes the original mask on CPU.
        mask_device = (
            "cpu" if num_mtp_heads or needs_activation_token_masks else labels.device
        )
        token_mask = torch.ones_like(labels, dtype=torch.bool, device=mask_device)
    extra_inputs = {
        key: value
        for key, value in input_dict.items()
        if key
        not in (
            "input",
            "positions",
            "token_mask",
            "token_labels_mask",
            "pre_shift_target_counts",
        )
    }
    if model.attention_config.mask_type == MaskType.BLOCK_CAUSAL:
        if positions is None:
            raise ValueError(
                "block_causal requires per-document positions from the dataloader"
            )
    else:
        positions = torch.arange(seq_len, dtype=torch.int32).repeat(batch_size, 1)

    tensors = _prepare_token_tensors(
        input_dict,
        labels,
        model,
        num_mtp_heads=num_mtp_heads,
        positions=positions,
        token_mask=token_mask,
        needs_hidden_z_weights=needs_hidden_z_weights,
        needs_final_hidden_z_weights=needs_final_hidden_z_weights,
        sft_mode=sft_mode,
    )
    attention_masks = None
    mtp_batch = None
    sequence_shard = None
    cp_full_token_mask = None
    if parallel_dims.cp_enabled:
        if extra_inputs:
            raise ValueError(
                "CP flatten does not support auxiliary model input tensors yet"
            )
        if (mask := tensors["token_mask"]) is not None and (
            needs_activation_token_masks
            or (
                needs_cp_full_token_mask
                and tensors["hidden_z_weights.intermediate"] is not None
            )
        ):
            cp_full_token_mask = flatten_token_rows(
                mask, padding=padding, padding_value=False
            )
        tensors, attention_masks, mtp_batch, sequence_shard = prepare_cp_batch(
            tensors,
            sequence_shape=(batch_size, seq_len),
            device=labels.device,
            positions=positions,
            token_mask=token_mask,
            cp_mesh=parallel_dims.get_mesh("cp"),
            config=parallelism.context_parallel,
            padding=padding,
            padding_values={
                "inputs": pad_token_id,
                "positions": 0,
                "token_mask": False,
                "token_labels_mask": False,
                "ce_weights": 0.0,
                "loss_targets": IGNORE_INDEX,
                "mtp_horizons": False,
                "hidden_z_weights.intermediate": 0.0,
                "hidden_z_weights.final": 0.0,
            },
            num_mtp_heads=num_mtp_heads,
            mtp_input_key="inputs",
        )
    elif model.attention_config.attention_mask_kind == AttentionMaskKind.VARLEN:
        attention_masks = create_varlen_metadata_for_document(
            positions, device=labels.device
        )
    elif model.attention_config.attention_mask_kind == AttentionMaskKind.BLOCK_MASK:
        attention_masks = model.get_attention_masks(tensors["positions"])

    extra_kwargs: dict[str, Any] = {
        "batch_metadata": _build_batch_metadata(
            tensors,
            num_mtp_heads=num_mtp_heads,
            sequence_shape=(batch_size, seq_len),
            sequence_shard=sequence_shard,
            cp_full_token_mask=cp_full_token_mask,
            original_token_mask=token_mask if needs_activation_token_masks else None,
        )
    }
    if attention_masks is not None:
        extra_kwargs["attention_masks"] = attention_masks
    if mtp_batch is not None:
        extra_kwargs["mtp_batch"] = mtp_batch
    loss_targets = cast(torch.Tensor, tensors["loss_targets"])
    main_labels = loss_targets[..., 0] if num_mtp_heads else loss_targets
    return tensors["inputs"], main_labels, extra_inputs, extra_kwargs


def _build_batch_metadata(
    tensors: dict[str, torch.Tensor | None],
    *,
    num_mtp_heads: int,
    sequence_shape: tuple[int, int],
    sequence_shard: SequenceShard | None = None,
    cp_full_token_mask: torch.Tensor | None = None,
    original_token_mask: torch.Tensor | None = None,
) -> BatchMetadata:
    """Assemble MAIN/MTP contexts once the token tensors have their final layout."""
    num_valid_tokens = None
    token_count_mask = None
    if original_token_mask is not None:
        count_mask = original_token_mask.cpu()
        if cp_full_token_mask is not None:
            local_mask = tensors["token_mask"]
            assert local_mask is not None
            count_mask = flatten_token_rows(
                count_mask,
                padding=cp_full_token_mask.numel() - count_mask.numel(),
                padding_value=False,
            ).reshape(-1, local_mask.size(1))
        valid = int(count_mask.sum(dtype=torch.int64).item())
        if valid != count_mask.numel():
            num_valid_tokens = valid
            token_count_mask = count_mask

    ce_weights = cast(torch.Tensor, tensors["ce_weights"])
    targets = cast(torch.Tensor, tensors["loss_targets"])
    horizons = tensors["mtp_horizons"]
    hidden_weights = HiddenZWeights(
        intermediate=tensors["hidden_z_weights.intermediate"],
        final=tensors["hidden_z_weights.final"],
    )

    def build_context(
        horizon: torch.Tensor | None,
        *,
        ce_weights: torch.Tensor | None = None,
        mtp_heads: tuple[BatchMetadata, ...] = (),
        mtp_loss: MTPLossInputs | None = None,
    ) -> BatchMetadata:
        return BatchMetadata(
            mtp_heads=mtp_heads,
            mtp_loss=mtp_loss,
            positions=tensors["positions"],
            token_mask=tensors["token_mask"],
            token_labels_mask=tensors["token_labels_mask"],
            ce_weights=ce_weights,
            hidden_z_weights=hidden_weights,
            input_horizon_mask=horizon,
            sequence_shape=sequence_shape,
            sequence_shard=sequence_shard,
            cp_full_token_mask=cp_full_token_mask,
            num_valid_tokens=num_valid_tokens,
            token_count_mask=token_count_mask,
        )

    heads = tuple(
        build_context(horizons[..., head] if horizons is not None else None)
        for head in range(num_mtp_heads)
    )
    return build_context(
        tensors["token_mask"],
        ce_weights=ce_weights[..., 0],
        mtp_heads=heads,
        mtp_loss=MTPLossInputs(targets=targets, ce_weights=ce_weights)
        if num_mtp_heads
        else None,
    )


def _prepare_token_tensors(
    input_dict: dict[str, torch.Tensor],
    labels: torch.Tensor,
    model: Decoder,
    *,
    num_mtp_heads: int,
    positions: torch.Tensor | None,
    token_mask: torch.Tensor | None,
    needs_hidden_z_weights: bool,
    needs_final_hidden_z_weights: bool,
    sft_mode: bool = False,
) -> dict[str, torch.Tensor | None]:
    """Prepare token tensors on complete rows before layout and CP sharding."""
    from torchtitan.components.loss import IGNORE_INDEX

    if sft_mode and token_mask is None:
        raise ValueError("SFT batches require producer physical token_mask")
    raw_counts = input_dict["pre_shift_target_counts"]
    if raw_counts.shape != (labels.shape[0],) or raw_counts.dtype != torch.int64:
        raise ValueError("pre_shift_target_counts must be int64 with shape [B]")
    raw_counts = raw_counts.to(labels.device)
    token_labels_mask: torch.Tensor | None = get_token_labels_mask(
        input_dict, labels=labels, sft_mode=sft_mode
    )
    if not model._needs_token_labels_mask:
        token_labels_mask = None
    # Shared CPU fields must retain a single device copy.
    device_tensors: dict[int, torch.Tensor] = {}

    def to_device(tensor: torch.Tensor | None) -> torch.Tensor | None:
        if tensor is None:
            return None
        key = id(tensor)
        if key not in device_tensors:
            device_tensors[key] = tensor.to(labels.device)
        return device_tensors[key]

    positions = to_device(positions)
    token_mask = to_device(token_mask)
    token_labels_mask = to_device(token_labels_mask)

    needs_intermediate_weights = model.training and needs_hidden_z_weights
    intermediate_weights = final_weights = None
    if needs_intermediate_weights or needs_final_hidden_z_weights:
        physical = (
            token_mask
            if token_mask is not None
            else torch.ones_like(labels, dtype=torch.bool)
        )
        if needs_intermediate_weights:
            num_physical_tokens_per_row = physical.sum(dim=-1, dtype=torch.int64)
            intermediate_weights = row_loss_weights(
                physical, num_physical_tokens_per_row
            )
        if needs_final_hidden_z_weights:
            final_weights = row_loss_weights(physical, raw_counts)

    horizons = []
    targets = [labels]
    ce_weights = [row_loss_weights(labels != IGNORE_INDEX, raw_counts)]
    previous_horizon = None
    for head in range(1, num_mtp_heads + 1):
        if model._needs_mtp_horizons:
            horizon = input_horizon_mask(
                labels,
                positions,
                head,
                token_mask=token_mask,
                previous_horizon=previous_horizon,
            )
            previous_horizon = horizon
            horizons.append(horizon)
        head_targets = shift_mtp_labels(labels, head, positions if sft_mode else None)
        eligible = head_targets != IGNORE_INDEX
        targets.append(head_targets)
        ce_weights.append(
            row_loss_weights(eligible, eligible.sum(dim=-1, dtype=torch.int64))
        )
    # Keep B,S first through layout, CP sharding and the chunked loss.
    return {
        "inputs": input_dict.get("input"),
        "positions": positions,
        "token_mask": token_mask,
        "token_labels_mask": token_labels_mask,
        "ce_weights": torch.stack(ce_weights, dim=-1)
        if num_mtp_heads
        else ce_weights[0].unsqueeze(-1),
        "loss_targets": torch.stack(targets, dim=-1) if num_mtp_heads else labels,
        "mtp_horizons": torch.stack(horizons, dim=-1) if horizons else None,
        "hidden_z_weights.intermediate": intermediate_weights,
        "hidden_z_weights.final": final_weights,
    }


def prepare_cp_batch(
    tensors: dict[str, torch.Tensor | None],
    *,
    sequence_shape: tuple[int, int],
    device: torch.device,
    positions: torch.Tensor,
    cp_mesh: DeviceMesh,
    config: CPConfig,
    padding: int,
    padding_values: dict[str, int | float | bool | None],
    num_mtp_heads: int = 0,
    mtp_input_key: str | None = None,
    token_mask: torch.Tensor | None = None,
) -> tuple[
    dict[str, torch.Tensor | None],
    VarlenMetadata,
    MTPBatch | None,
    SequenceShard | None,
]:
    """Prepare VARLEN metadata, optional MTP lookahead and local CP token fields.

    positions and token_mask describe the original rows and may stay on CPU.
    mtp_input_key identifies the field containing IDs for lookahead on stages
    that own input tokens. The returned fields keep the caller's names.
    """
    if positions.shape != sequence_shape:
        raise ValueError(f"CP positions must have shape {tuple(sequence_shape)}")
    tensors = flatten_cp_batch(
        tensors,
        sequence_shape=sequence_shape,
        device=device,
        padding=padding,
        padding_values=padding_values,
    )
    positions = positions.cpu()
    attention_masks = create_varlen_metadata_for_document(
        positions, padding=padding, device=device
    )
    mtp_batch = None
    if num_mtp_heads:
        from torchtitan.distributed.mtp_sequence import prepare_sequence_lookahead

        if token_mask is None and padding:
            token_mask = torch.ones_like(positions, dtype=torch.bool)
        if token_mask is not None:
            if token_mask.shape != sequence_shape:
                raise ValueError(
                    f"MTP token_mask must have shape {tuple(sequence_shape)}"
                )
            token_mask = flatten_token_rows(
                token_mask.cpu(), padding=padding, padding_value=False
            )
        mtp_batch = prepare_sequence_lookahead(
            tensors[mtp_input_key] if mtp_input_key is not None else None,
            flatten_token_rows(positions, padding=padding, padding_value=0),
            cp_mesh=cp_mesh,
            num_tokens=num_mtp_heads,
            mode=config.mtp_mode,
            token_mask=token_mask,
            document_offsets=tuple(attention_masks.cu_seq_q_cpu.tolist()),
            device=device,
        )
    tensors, _ = shard_cp_batch(
        tensors,
        attention_masks,
        cp_mesh,
        load_balancer_type=config.load_balancer,
    )

    sequence_shard = None
    if config.load_balancer is None:
        num_tokens = sequence_shape[0] * sequence_shape[1]
        length = (num_tokens + padding) // cp_mesh.size()
        offset = cp_mesh.get_local_rank() * length
        sequence_shard = SequenceShard(
            offset=offset,
            length=length,
            valid_length=min(length, max(num_tokens - offset, 0)),
        )
    return tensors, attention_masks, mtp_batch, sequence_shard


def row_loss_weights(mask: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Prepare per-token weights for a full-row denominator and equal row mean."""
    denominator = counts.clamp_min(1) * max(mask.shape[0], 1)
    return mask.float() / denominator.unsqueeze(-1)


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


def shift_mtp_labels(
    labels: torch.Tensor,
    k: int,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shift targets while keeping the available input horizon in-document."""
    from torchtitan.components.loss import IGNORE_INDEX

    if k < 0:
        raise ValueError(f"MTP target offset must be non-negative, got {k}")
    sequence_length = labels.shape[1]
    shifted = torch.full_like(labels, IGNORE_INDEX)
    if k >= sequence_length:
        return shifted

    shifted_width = sequence_length - k
    shifted[:, :shifted_width] = labels[:, k:]
    if positions is not None:
        same_input_document = positions[:, k:] == positions[:, :shifted_width] + k
        shifted[:, :shifted_width] = shifted[:, :shifted_width].masked_fill(
            ~same_input_document, IGNORE_INDEX
        )

        # The shifted label may have a target input at t + k + 1. Check its
        # document only while that input exists; the final known label can
        # remain eligible after warmup removes its input token.
        target_input_width = max(sequence_length - k - 1, 0)
        if target_input_width:
            same_target_document = (
                positions[:, k + 1 :] == positions[:, :target_input_width] + k + 1
            )
            shifted[:, :target_input_width] = shifted[
                :, :target_input_width
            ].masked_fill(~same_target_document, IGNORE_INDEX)
    return shifted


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
        prefix = result[:, :-offset]
        if token_mask is not None:
            prefix.logical_and_(token_mask[:, offset:])
        if positions is not None:
            prefix.logical_and_(
                positions[:, offset:] == positions[:, :-offset] + offset
            )
        result[:, -offset:] = False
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
