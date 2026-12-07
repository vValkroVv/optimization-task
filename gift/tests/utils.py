# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import json

import torch
from torch.distributed.tensor import DTensor

from torchtitan.protocols.batch import BatchMetadata, HiddenZWeights, MTPLossInputs


def _hash_model_impl(
    model: torch.nn.Module,
    algo: str,
    per_tensor: bool,
    include_weights: bool,
    include_gradients: bool,
) -> str:
    """Internal implementation for hashing model parameters, buffers, and/or gradients."""

    # Only compute hash on rank 0 in distributed settings.
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return ""

    h = hashlib.new(algo)
    hashes: dict[str, str] = {}

    def hash_named_tensor(name: str, obj) -> None:
        if isinstance(obj, torch.Tensor):
            if isinstance(obj, DTensor):
                t = obj.to_local().cpu().contiguous()
            else:
                t = obj.cpu().contiguous()

            # NOTE: data.numpy().tobytes() is the fastest way to convert a
            # tensor to a bytestream. See benchmark results at
            # https://github.com/pytorch/pytorch/issues/108565#issuecomment-3067330004
            raw_bytes = t.numpy().tobytes()
            if per_tensor:
                tensor_hash = hashlib.new(algo)
                tensor_hash.update(raw_bytes)
                hashes[name] = tensor_hash.hexdigest()
            else:
                h.update(name.encode("utf-8"))
                h.update(raw_bytes)

    with torch.no_grad():
        for name, param in model.named_parameters():
            if include_weights:
                hash_named_tensor(name, param)
            if include_gradients and param.grad is not None:
                hash_named_tensor(f"{name}.grad", param.grad)
        if include_weights:
            for name, buffer in model.named_buffers():
                hash_named_tensor(name, buffer)

    if per_tensor:
        return json.dumps(hashes, sort_keys=True)
    return h.hexdigest()


def hash_model(
    model: torch.nn.Module,
    algo: str = "sha256",
    per_tensor: bool = False,
) -> str:
    """Computes a hash of model parameters and buffers.

    Useful for verifying deterministic training by comparing model states
    across runs. Handles DTensor by calling to_local() before hashing.
    For distributed training, only rank 0 performs the hashing.

    Args:
        model: The model to hash.
        algo: The hash algorithm to use (default: "sha256").
        per_tensor: If True, returns a JSON-encoded dictionary mapping each tensor
            name to its hex hash. If False, returns a single hash of all tensors.

    Returns:
        A hex string hash, or a JSON-encoded per-tensor hash dictionary.
        Empty string for non-rank0 processes in distributed settings.
    """
    return _hash_model_impl(
        model,
        algo=algo,
        per_tensor=per_tensor,
        include_weights=True,
        include_gradients=False,
    )


def hash_gradient(
    model: torch.nn.Module,
    algo: str = "sha256",
    per_tensor: bool = False,
) -> str:
    """Computes a hash of model parameter gradients.

    Useful for verifying deterministic training by comparing gradient states
    across runs. Handles DTensor by calling to_local() before hashing.
    For distributed training, only rank 0 performs the hashing.
    Parameters without gradients are skipped.

    Args:
        model: The model to hash gradients for.
        algo: The hash algorithm to use (default: "sha256").
        per_tensor: If True, returns a JSON-encoded dictionary mapping each gradient
            name to its hex hash. If False, returns a single hash of all gradients.

    Returns:
        A hex string hash, or a JSON-encoded per-tensor hash dictionary.
        Empty string for non-rank0 processes in distributed settings.
    """
    return _hash_model_impl(
        model,
        algo=algo,
        per_tensor=per_tensor,
        include_weights=False,
        include_gradients=True,
    )


def make_batch_metadata(
    tokens: torch.Tensor,
    *,
    positions: torch.Tensor | None = None,
    num_mtp_heads: int = 0,
) -> BatchMetadata:
    """Build required context for direct callers whose inputs have no padding."""
    batch_size, seq_len = tokens.shape[:2]
    physical = torch.ones((batch_size, seq_len), dtype=torch.bool, device=tokens.device)
    if positions is None:
        positions = torch.arange(
            seq_len, dtype=torch.int32, device=tokens.device
        ).expand(batch_size, -1)
    metadata = BatchMetadata(
        positions=positions,
        token_mask=physical,
        token_labels_mask=physical,
        sequence_shape=(batch_size, seq_len),
    )
    return metadata._replace(mtp_heads=(metadata,) * num_mtp_heads)


def make_hidden_z_metadata(
    token_mask: torch.Tensor, *, raw_counts: torch.Tensor | None = None
) -> BatchMetadata:
    """Prepare physical-row and optional final-hidden weights for hook fixtures."""
    from torchtitan.components.batch import row_loss_weights

    return BatchMetadata(
        token_mask=token_mask,
        hidden_z_weights=HiddenZWeights(
            intermediate=row_loss_weights(token_mask, token_mask.sum(dim=-1)),
            final=row_loss_weights(token_mask, raw_counts)
            if raw_counts is not None
            else None,
        ),
    )


def make_loss_metadata(
    targets: torch.Tensor,
    *,
    counts: torch.Tensor | None = None,
    mtp_targets: tuple[torch.Tensor, ...] = (),
) -> BatchMetadata:
    """Prepare CE weights for direct loss fixtures that bypass the decoder."""
    from torchtitan.components.batch import row_loss_weights
    from torchtitan.components.loss import IGNORE_INDEX

    eligible = targets != IGNORE_INDEX
    weights = row_loss_weights(
        eligible, eligible.sum(dim=-1) if counts is None else counts
    )
    if not mtp_targets:
        return BatchMetadata(ce_weights=weights)
    head_weights = [weights]
    for head_targets in mtp_targets:
        eligible = head_targets != IGNORE_INDEX
        head_weights.append(row_loss_weights(eligible, eligible.sum(dim=-1)))
    return BatchMetadata(
        ce_weights=weights,
        mtp_loss=MTPLossInputs(
            targets=torch.stack((targets, *mtp_targets), dim=-1),
            ce_weights=torch.stack(head_weights, dim=-1),
        ),
    )


def build_mtp_loss_with_target_metadata(config):
    """Bind per-microbatch context in standalone native PP loss fixtures."""
    from torchtitan.components.batch import shift_mtp_labels
    from torchtitan.components.loss import MTPLoss

    class TargetMetadataMTPLoss(MTPLoss):
        def __call__(self, pred, targets, *args, **kwargs):
            if "batch_metadata" not in kwargs:
                kwargs["batch_metadata"] = make_loss_metadata(
                    targets,
                    mtp_targets=tuple(
                        shift_mtp_labels(targets, head)
                        for head in range(1, len(self.loss_weights) + 1)
                    ),
                )
            return super().__call__(pred, targets, *args, **kwargs)

    return TargetMetadataMTPLoss(config)
