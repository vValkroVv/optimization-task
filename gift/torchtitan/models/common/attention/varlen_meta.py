"""Family-agnostic variable-length (varlen) attention core.

Varlen packs several documents into one sequence and resets attention at document
boundaries. What every attention family shares is not the kernel but the *contract*
— the :class:`VarlenMetadata` ``cu_seqlens`` descriptor and the packing helpers
below; each family supplies its own kernel that consumes it.
"""

from dataclasses import dataclass

import torch
from torch.distributed.tensor import DTensor

__all__ = [
    "VarlenMetadata",
    "create_varlen_metadata_for_document",
    "create_varlen_metadata_from_cu_seqlens",
    "flatten_varlen_batch",
    "pack_varlen_qkv",
    "unflatten_varlen_batch",
    "unpack_varlen_out",
]


def flatten_varlen_batch(x: torch.Tensor) -> torch.Tensor:
    """Collapse the batch into a single packed sequence: ``[B, S, …] -> [1, B*S, …]``.

    ``fla``'s ``cu_seqlens`` kernels require batch size 1 (one flat token stream).
    Dense document-packing (no padding) makes this a free reshape; the row-major
    flatten matches the ``offset = b*seq_len`` convention in
    :func:`create_varlen_metadata_for_document`, so tokens align with ``cu_seq_q``.
    """
    return x.reshape(1, x.shape[0] * x.shape[1], *x.shape[2:])


def unflatten_varlen_batch(
    x: torch.Tensor, batch_size: int, seq_len: int
) -> torch.Tensor:
    """Inverse of :func:`flatten_varlen_batch`: ``[1, B*S, …] -> [B, S, …]``."""
    return x.reshape(batch_size, seq_len, *x.shape[2:])


@dataclass(frozen=True, slots=True)
class VarlenMetadata:
    """Cumulative sequence positions (``cu_seqlens``) for queries and keys/values,
    plus the per-side maxima.

    Keep this container opaque to FSDP/DDP argument transfer so CPU offsets
    stay on the host rather than following the kernel tensors onto the GPU.
    """

    cu_seq_q: torch.Tensor
    cu_seq_k: torch.Tensor
    max_q: int
    max_k: int
    # Host query offsets used by recurrent kernels and MTP lookahead.
    cu_seq_q_cpu: torch.Tensor | None = None


def pack_varlen_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flatten the batch and sequence axes for varlen kernels.

    Converts each of ``q`` / ``k`` / ``v`` from the padded
    ``(bs, seq, heads, dim)`` layout to the flat ``(bs * seq, heads, dim)``
    layout that varlen kernels index with ``cu_seqlens``. The head count may
    differ between q and k/v (GQA); only the trailing ``dim`` is assumed shared.
    """

    def _pack(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0] * x.shape[1], -1, x.shape[-1])

    return _pack(q), _pack(k), _pack(v)


def unpack_varlen_out(out: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
    """Inverse of :func:`pack_varlen_qkv` for the attention output.

    Reshapes ``(bs * seq, heads, dim)`` back to ``(bs, seq, heads, dim)``.
    """
    return out.view(batch_size, seq_len, -1, out.shape[-1])


def create_varlen_metadata_for_document(
    positions: torch.Tensor,
    *,
    padding: int = 0,
    device: torch.device | None = None,
) -> VarlenMetadata:
    """Creates cumulative sequence length indices needed for variable length attention.

    Document boundaries are detected where ``positions`` resets to 0 (same
    convention as :func:`get_document_mask_mod`).

    Args:
        positions: Per-token position tensor with shape ``[b, s]``. Positions
            reset to 0 at each document start, including the start of every row.
            A DTensor is read as its local shard.
        padding: Added alignment slots extending the final sequence.
        device: Target for kernel offsets; host offsets are always retained.

    Returns:
        VarlenMetadata containing cumulative sequence length indices for q, k, and
        max_seq_len. The index tensors are plain tensors, as the kernels expect.
    """
    if isinstance(positions, DTensor):
        positions = positions.to_local()
    num_tokens = positions.numel()
    if num_tokens + padding > torch.iinfo(torch.int32).max:
        raise ValueError(
            "VARLEN offsets exceed the attention kernel's int32 token limit"
        )
    target_device = device or positions.device
    positions = positions.cpu()
    if bool((positions[:, 0] != 0).any()):
        raise ValueError("Each VARLEN row must start at document position zero")
    doc_starts = (positions.reshape(-1) == 0).nonzero(as_tuple=True)[0]
    packed_cu_seqlens = torch.cat(
        [doc_starts, doc_starts.new_tensor([num_tokens + padding])]
    )
    return create_varlen_metadata_from_cu_seqlens(
        packed_cu_seqlens,
        device=target_device,
    )


def create_varlen_metadata_from_cu_seqlens(
    cu_seqlens: torch.Tensor,
    *,
    device: torch.device | None = None,
) -> VarlenMetadata:
    """Build kernel and host descriptors from prepared cumulative offsets.

    Args:
        cu_seqlens: Complete one-dimensional integer offsets. The caller checks
            the kernel's int32 token limit before construction.
        device: Kernel device; defaults to the offsets' device.
    """
    query_offsets_cpu = cu_seqlens.cpu()
    lengths = torch.diff(query_offsets_cpu)
    max_seqlen = int(lengths.max()) if lengths.numel() else 0
    target_device = device or cu_seqlens.device
    query_offsets = cu_seqlens.to(device=target_device, dtype=torch.int32).contiguous()
    key_offsets = query_offsets.clone()
    # Packed document counts vary even at a fixed token length. Annotate
    # every descriptor before AC/compile sees its first batch.
    for descriptor in (query_offsets, key_offsets, query_offsets_cpu):
        torch._dynamo.mark_dynamic(descriptor, 0)
    return VarlenMetadata(
        cu_seq_q=query_offsets,
        # Dynamo cannot trace FA3 autograd with aliased Q/K metadata inputs.
        cu_seq_k=key_offsets,
        max_q=max_seqlen,
        max_k=max_seqlen,
        cu_seq_q_cpu=query_offsets_cpu,
    )
