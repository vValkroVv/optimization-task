"""Fused Triton kernels for Muon's Newton-Schulz iteration.

Ported from llm-foundry (``composer/functional/triton_kernels.py``).

The two hot ops in the NS body are the gram ``A = X @ X^T`` and the polynomial
``B = b*A + c*A@A``. Fusing each into one kernel with fp32 accumulation avoids
materializing intermediates and keeps every fp16 store in range.

Triton is optional: when it is unavailable (or the tensors are on CPU) the public
entry points fall back to plain torch. The fallbacks exist so the optimizer is
unit-testable on CPU, not for performance.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any, cast

import torch

_REQUIRED_TRITON_ATTRS = ("jit", "autotune", "cdiv", "Config")
_FP32_MAX = torch.finfo(torch.float32).max

# Triton decorators and language symbols are a dynamically interpreted JIT DSL;
# operand type comments keep runtime specialization limited to tl.constexpr.
triton: Any = None
tl: Any = None
try:
    import triton as _triton
    import triton.language as _tl

    triton = cast(Any, _triton)
    tl = cast(Any, _tl)
    HAS_TRITON = all(hasattr(triton, a) for a in _REQUIRED_TRITON_ATTRS) and hasattr(
        tl, "constexpr"
    )
except ImportError:
    HAS_TRITON = False

if not HAS_TRITON:

    class _TritonShim:
        """Stand-in so the ``@triton.jit`` decorators below still import.

        The decorated kernels become inert; every public entry point routes to its
        torch fallback because ``_use_triton`` is gated on ``HAS_TRITON``.
        """

        @staticmethod
        def jit(fn: Callable | None = None, **kwargs: object) -> Callable:
            return fn if fn is not None else (lambda f: f)

    class _LanguageShim:
        """``tl.constexpr`` is evaluated at def time by the kernel signatures."""

        constexpr = int

        def __getattr__(self, name: str) -> None:
            return None

    triton = cast(Any, _TritonShim())
    tl = cast(Any, _LanguageShim())


@triton.jit
def _cautious_parameter_update_kernel(
    param_ptr,  # type: tl.tensor
    update_ptr,  # type: tl.tensor
    numel,  # type: tl.tensor
    step_size,  # type: tl.tensor
    weight_decay,  # type: tl.tensor
    BLOCK_SIZE: tl.constexpr,
) -> None:
    """Apply a supplied update with cautious weight decay without a mask tensor."""
    offsets = tl.program_id(axis=0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel

    param = tl.load(param_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    update = tl.load(update_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    cautious_decay = tl.where(param * update >= 0.0, weight_decay * param, 0.0)
    param = param - cautious_decay - step_size * update
    tl.store(param_ptr + offsets, param, mask=mask)


def _cautious_parameter_update_triton(
    param: torch.Tensor,
    update: torch.Tensor,
    step_size: float,
    weight_decay: float,
) -> None:
    """Apply an in-place update with allocation-free cautious weight decay."""
    if not (param.is_cuda and update.is_cuda):
        raise RuntimeError("Cautious weight decay requires CUDA tensors.")
    if not (param.is_contiguous() and update.is_contiguous()):
        raise RuntimeError("Cautious weight decay requires contiguous tensors.")
    if param.numel() != update.numel():
        raise ValueError(
            "Parameter and update tensors must have the same number of elements."
        )
    if param.numel() == 0:
        return

    block_size = 256
    grid = (triton.cdiv(param.numel(), block_size),)
    _cautious_parameter_update_kernel[grid](
        param,
        update,
        param.numel(),
        step_size,
        weight_decay,
        BLOCK_SIZE=block_size,
        enable_fp_fusion=False,
    )


@triton.jit
def _finite_inputs_kernel(
    grad_ptr,  # type: tl.tensor
    moment_ptr,  # type: tl.tensor
    out_ptr,  # type: tl.tensor
    counts_ptr,  # type: tl.tensor
    numel,  # type: tl.tensor
    BLOCK_SIZE: tl.constexpr,
    SUBSTITUTE_MOMENTUM: tl.constexpr,
) -> None:
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    mask = offsets < numel
    moment = tl.load(moment_ptr + offsets, mask, 0)
    grad = tl.load(grad_ptr + offsets, mask, 0)
    moment_bad = (tl.abs(moment) == float("inf")) | (moment != moment)
    grad_bad = (tl.abs(grad) == float("inf")) | (grad != grad)
    moment = tl.where(moment_bad, 0.0, moment)
    tl.store(moment_ptr + offsets, moment, mask)
    replacement = moment if SUBSTITUTE_MOMENTUM else 0.0
    tl.store(out_ptr + offsets, tl.where(grad_bad, replacement, grad), mask)
    moment_count = tl.sum((moment_bad & mask).to(tl.int64), 0)
    grad_count = tl.sum((grad_bad & mask).to(tl.int64), 0)
    tl.atomic_add(counts_ptr, moment_count, mask=moment_count != 0)
    tl.atomic_add(counts_ptr + 1, grad_count, mask=grad_count != 0)


@triton.jit
def _repair_state_kernel(
    value_ptr,  # type: tl.tensor
    counts_ptr,  # type: tl.tensor
    numel,  # type: tl.tensor
    BLOCK_SIZE: tl.constexpr,
) -> None:
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    mask = offsets < numel
    value = tl.load(value_ptr + offsets, mask, 0)
    bad = (tl.abs(value) == float("inf")) | (value != value)
    tl.store(value_ptr + offsets, tl.where(bad, 0.0, value), mask)
    count = tl.sum((bad & mask).to(tl.int64), 0)
    tl.atomic_add(counts_ptr, count, mask=count != 0)


def repair_state_(value: torch.Tensor, counts: torch.Tensor) -> None:
    """Zero nonfinite state in place, counting repairs without CUDA masks."""
    if _use_triton(value, counts) and value.is_contiguous():
        if value.numel():
            _repair_state_kernel[(triton.cdiv(value.numel(), 256),)](
                value, counts, value.numel(), BLOCK_SIZE=256
            )
        return
    bad = ~torch.isfinite(value)
    counts[0].add_(bad.sum())
    value.masked_fill_(bad, 0.0)


def finite_gradient(
    grad: torch.Tensor,
    moment: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    *,
    substitute_momentum: bool = True,
) -> torch.Tensor:
    """Repair state and replace bad gradients, preserving every finite element."""
    if _use_triton(grad, moment, out, counts) and all(
        t.is_contiguous() for t in (grad, moment, out)
    ):
        if grad.numel():
            _finite_inputs_kernel[(triton.cdiv(grad.numel(), 256),)](
                grad,
                moment,
                out,
                counts,
                grad.numel(),
                BLOCK_SIZE=256,
                SUBSTITUTE_MOMENTUM=substitute_momentum,
            )
        return out
    repair_state_(moment, counts)
    finite = torch.isfinite(grad)
    counts[1].add_((~finite).sum())
    out.copy_(grad)
    if substitute_momentum:
        torch.where(finite, out, moment, out=out)
    else:
        out.masked_fill_(~finite, 0.0)
    return out


@triton.jit
def _apply_finite_update_kernel(
    param_ptr,  # type: tl.tensor
    update_ptr,  # type: tl.tensor
    counts_ptr,  # type: tl.tensor
    row,  # type: tl.tensor
    numel,  # type: tl.tensor
    alpha,  # type: tl.tensor
    decay,  # type: tl.tensor
    HAS_DECAY: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    update = tl.load(update_ptr + offsets, mask, other=0).to(tl.float32)
    bad = (tl.abs(update) == float("inf")) | (update != update)
    count = tl.sum(bad.to(tl.int64), 0)
    tl.atomic_add(counts_ptr + row, count, mask=count != 0)
    update = tl.where(bad, 0.0, update)
    param = tl.load(param_ptr + offsets, mask, other=0)
    if HAS_DECAY:
        param *= decay
    tl.store(param_ptr + offsets, tl.fma(update, alpha, param), mask)


def try_apply_finite_update_(
    param: torch.Tensor,
    update: torch.Tensor,
    counts: torch.Tensor,
    row: int,
    *,
    lr: float,
    weight_decay: float,
) -> bool:
    """Apply a disjoint update buffer, counting nonfinite elements before writing."""
    if not (
        type(param) is torch.Tensor
        and type(update) is torch.Tensor
        and _use_triton(param, update, counts)
        and param.device == update.device == counts.device
        and param.dtype == torch.float32
        and update.dtype in (torch.bfloat16, torch.float32)
        and counts.dtype == torch.int64
        and counts.ndim == 1
        and counts.is_contiguous()
        and 0 <= row < counts.numel()
        and param.shape == update.shape
        and param.is_contiguous()
        and update.is_contiguous()
        and not param.is_neg()
        and not update.is_neg()
        and abs(lr) <= _FP32_MAX
        and abs(1 - weight_decay) <= _FP32_MAX
    ):
        return False
    if param.numel():
        grid = (triton.cdiv(param.numel(), 1024),)
        _apply_finite_update_kernel[grid](
            param,
            update,
            counts,
            row,
            param.numel(),
            -lr,
            1 - weight_decay,
            HAS_DECAY=weight_decay != 0,
            BLOCK_SIZE=1024,
        )
    # Triton writes through the data pointer. Saved autograd views still need to
    # observe the optimizer mutation, as they do for Tensor.add_().
    torch.autograd.graph.increment_version(param)
    return True


@triton.jit
def _count_bad_block(
    value,  # type: tl.tensor
) -> tl.tensor:
    if value.dtype == tl.bfloat16:
        value = value.to(tl.float32)
    return tl.sum(((tl.abs(value) == float("inf")) | (value != value)).to(tl.int64), 0)


@triton.jit
def _count_nonfinite_kernel(
    value_ptr,  # type: tl.tensor
    counts_ptr,  # type: tl.tensor
    numel,  # type: tl.tensor
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    COLUMN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    remaining = offsets
    storage = tl.full((BLOCK_SIZE,), 0, tl.int64)
    for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
        storage += (remaining % SHAPE[dim]) * STRIDES[dim]
        remaining //= SHAPE[dim]
    mask = offsets < numel
    value = tl.load(value_ptr + storage, mask, 0)
    bad_count = _count_bad_block(value)
    tl.atomic_add(counts_ptr + COLUMN, bad_count, mask=bad_count != 0)


@triton.jit
def _count_nonfinite_batch_kernel(
    values,  # type: tl.tensor
    sizes,  # type: tl.tensor
    counts_ptr,  # type: tl.tensor
    COLUMN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    # Each program scans one block in one tensor. Partition a single grid so
    # small parameters do not pay for the largest tensor in their batch.
    block = tl.program_id(0).to(tl.int64)
    for i in tl.static_range(len(values)):
        numel = tl.cast(sizes[i], tl.int64)
        blocks = tl.cdiv(numel, BLOCK_SIZE)
        if (block >= 0) & (block < blocks):
            offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            value = tl.load(values[i] + offsets, offsets < numel, other=0)
            count = _count_bad_block(value)
            tl.atomic_add(counts_ptr + COLUMN, count, mask=count != 0)
        block -= blocks


def count_nonfinite_batch_(
    values: list[torch.Tensor], counts: torch.Tensor, column: int
) -> None:
    """Accumulate exact counts without copying or modifying optimizer inputs."""
    if counts.dtype != torch.int64:
        raise ValueError("Muon nonfinite counts require an int64 buffer")
    batches: dict[torch.dtype, list[torch.Tensor]] = {}
    for value in values:
        if value.numel() and value.is_contiguous() and _use_triton(value, counts):
            batches.setdefault(value.dtype, []).append(value)
        else:
            count_nonfinite_(value, counts, column)

    # Bound the number of pointer arguments and statically unrolled branches.
    for tensors in batches.values():
        for start in range(0, len(tensors), 16):
            batch = tuple(tensors[start : start + 16])
            sizes = tuple(t.numel() for t in batch)
            grid = (sum(triton.cdiv(n, 1024) for n in sizes),)
            _count_nonfinite_batch_kernel[grid](
                batch, sizes, counts, COLUMN=column, BLOCK_SIZE=1024
            )


def count_nonfinite_(value: torch.Tensor, counts: torch.Tensor, column: int) -> None:
    """Count bad elements read-only, without CUDA masks or contiguous copies."""
    if value.numel() == 0:
        return
    if _use_triton(value, counts):
        _count_nonfinite_kernel[(triton.cdiv(value.numel(), 256),)](
            value,
            counts,
            value.numel(),
            SHAPE=tuple(value.shape),
            STRIDES=tuple(value.stride()),
            COLUMN=column,
            BLOCK_SIZE=256,
        )
        return
    counts[column].add_((~torch.isfinite(value)).sum())


def _get_autotune_configs() -> list[triton.Config]:
    return [
        triton.Config(
            {
                "BLOCK_SIZE_M": bm,
                "BLOCK_SIZE_N": bn,
                "BLOCK_SIZE_K": bk,
                "GROUP_SIZE_M": 8,
                "LOWER_UPPER": 1,
            },
            num_stages=stages,
            num_warps=warps,
        )
        for bm in [64, 128]
        for bn in [64, 128]
        for bk in [64, 128]
        for stages, warps in [(2, 4), (3, 4), (3, 8)]
        if bm // bn <= 2 and bn // bm <= 2
    ]


@cache
def _autotuned(
    kernel: triton.runtime.JITFunction, *shape_keys: str
) -> triton.runtime.Autotuner:
    # Constructing a Triton autotuner can initialize its GPU driver. Only CUDA
    # launch paths call this factory, and each kernel retains its tuning cache.
    return triton.autotune(
        configs=_get_autotune_configs(),
        key=[*shape_keys, "a_stride_r", "a_stride_c", "c_stride_r", "c_stride_c"],
    )(kernel)


@triton.jit
def _pid_to_block(
    pid,  # type: tl.tensor
    M,  # type: tl.tensor
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor]:
    # Split output matrix into blocks of size (BLOCK_SIZE_M, BLOCK_SIZE_N)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(M, BLOCK_SIZE_N)

    # Map PID to a single matrix in batch
    batch_idx = pid // (num_pid_m * num_pid_n)
    pid = pid % (num_pid_m * num_pid_n)

    # Map PID to 2D grid of blocks
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE_M)

    m_idx = pid_m * BLOCK_SIZE_M
    n_idx = pid_n * BLOCK_SIZE_N
    return batch_idx, m_idx, n_idx


@triton.jit
def gram_matrix_kernel(
    A_ptr,  # type: tl.tensor
    C_ptr,  # type: tl.tensor
    M,  # type: tl.tensor
    K,  # type: tl.tensor
    a_stride_b,  # type: tl.tensor
    a_stride_r,  # type: tl.tensor
    a_stride_c,  # type: tl.tensor
    c_stride_b,  # type: tl.tensor
    c_stride_r,  # type: tl.tensor
    c_stride_c,  # type: tl.tensor
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    LOWER_UPPER: tl.constexpr,
) -> None:
    M = tl.cast(M, tl.int64)
    K = tl.cast(K, tl.int64)
    pid = tl.program_id(axis=0).to(tl.int64)
    batch_idx, m_idx, n_idx = _pid_to_block(
        pid, M, BLOCK_SIZE_M, BLOCK_SIZE_N, GROUP_SIZE_M
    )

    # Skip blocks that don't need to be computed
    skip_block_below_diag = (LOWER_UPPER == 0) and (n_idx + BLOCK_SIZE_N <= m_idx)
    skip_block_above_diag = (LOWER_UPPER != 0) and (m_idx + BLOCK_SIZE_M <= n_idx)
    if skip_block_below_diag or skip_block_above_diag:
        return

    # Index into one matrix of batch
    A_ptr += batch_idx * a_stride_b
    C_ptr += batch_idx * c_stride_b

    # Create pointer arrays for A and A.T
    offs_m = (m_idx + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_n = (n_idx + tl.arange(0, BLOCK_SIZE_N)) % M
    offs_k = tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
    a_ptrs = A_ptr + (offs_m[:, None] * a_stride_r + offs_k[None, :] * a_stride_c)
    at_ptrs = A_ptr + (offs_k[:, None] * a_stride_c + offs_n[None, :] * a_stride_r)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # Accumulate over blocks of K
    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0.0)
        at = tl.load(at_ptrs, mask=offs_k[:, None] < K - k * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, at, accumulator)
        a_ptrs += BLOCK_SIZE_K * tl.cast(a_stride_c, tl.int64)
        at_ptrs += BLOCK_SIZE_K * tl.cast(a_stride_c, tl.int64)

    out_dtype = C_ptr.dtype.element_ty
    output = accumulator.to(out_dtype)

    # Store block of C
    offs_cm = m_idx + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = n_idx + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + (offs_cm[:, None] * c_stride_r + offs_cn[None, :] * c_stride_c)
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
    tl.store(c_ptrs, output, mask=c_mask)

    # Store block of C mirrored across the diagonal
    c_ptrs_t = C_ptr + (offs_cn[:, None] * c_stride_r + offs_cm[None, :] * c_stride_c)
    c_mask_t = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
    tl.store(c_ptrs_t, output.T, mask=c_mask_t)


def _gram_matrix_triton(A: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """
    Launch Triton kernel to compute C = A @ A.T
    """
    assert A.ndim == 2 or A.ndim == 3
    M, K = A.shape[-2:]
    assert out.size(-2) == M, "Output matrix has incorrect shape"
    assert out.size(-1) == M, "Output matrix has incorrect shape"

    batch_size = A.size(0) if A.ndim == 3 else 1
    input_batch_stride = A.stride(0) if A.ndim == 3 else 0
    output_batch_stride = out.stride(0) if out.ndim == 3 else 0

    def grid(meta: dict[str, int]) -> tuple[int]:
        return (
            batch_size
            * triton.cdiv(M, meta["BLOCK_SIZE_M"])
            * triton.cdiv(M, meta["BLOCK_SIZE_N"]),
        )

    _autotuned(gram_matrix_kernel, "M", "K")[grid](
        A_ptr=A,
        C_ptr=out,
        M=M,
        K=K,
        a_stride_b=input_batch_stride,
        a_stride_r=A.stride(-2),
        a_stride_c=A.stride(-1),
        c_stride_b=output_batch_stride,
        c_stride_r=out.stride(-2),
        c_stride_c=out.stride(-1),
    )
    return out


@triton.jit
def matrix_polynomial_kernel(
    A_ptr,  # type: tl.tensor
    C_ptr,  # type: tl.tensor
    M,  # type: tl.tensor
    a_stride_b,  # type: tl.tensor
    a_stride_r,  # type: tl.tensor
    a_stride_c,  # type: tl.tensor
    c_stride_b,  # type: tl.tensor
    c_stride_r,  # type: tl.tensor
    c_stride_c,  # type: tl.tensor
    alpha,  # type: tl.tensor
    beta,  # type: tl.tensor
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    LOWER_UPPER: tl.constexpr,
) -> None:
    # This is mostly duplicated from gram_matrix_kernel, but also loads and adds a block of A
    # Performance is slightly slower than gram_matrix_kernel, so we use two separate kernels
    M = tl.cast(M, tl.int64)
    pid = tl.program_id(axis=0).to(tl.int64)
    batch_idx, m_idx, n_idx = _pid_to_block(
        pid, M, BLOCK_SIZE_M, BLOCK_SIZE_N, GROUP_SIZE_M
    )

    # Skip blocks that don't need to be computed
    skip_block_below_diag = (LOWER_UPPER == 0) and (n_idx + BLOCK_SIZE_N <= m_idx)
    skip_block_above_diag = (LOWER_UPPER != 0) and (m_idx + BLOCK_SIZE_M <= n_idx)
    if skip_block_below_diag or skip_block_above_diag:
        return

    # Index into one matrix of batch
    A_ptr += batch_idx * a_stride_b
    C_ptr += batch_idx * c_stride_b

    # Create pointer arrays for A and A.T
    offs_m = (m_idx + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_n = (n_idx + tl.arange(0, BLOCK_SIZE_N)) % M
    offs_k = tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
    a_ptrs = A_ptr + (offs_m[:, None] * a_stride_r + offs_k[None, :] * a_stride_c)
    at_ptrs = A_ptr + (offs_k[:, None] * a_stride_c + offs_n[None, :] * a_stride_r)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # Accumulate over blocks of K
    for k in tl.range(0, tl.cdiv(M, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < M - k * BLOCK_SIZE_K, other=0.0)
        at = tl.load(at_ptrs, mask=offs_k[:, None] < M - k * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, at, accumulator)
        a_ptrs += BLOCK_SIZE_K * tl.cast(a_stride_c, tl.int64)
        at_ptrs += BLOCK_SIZE_K * tl.cast(a_stride_c, tl.int64)

    # Load block of A to add (corresponds to the current block of C)
    offs_am = m_idx + tl.arange(0, BLOCK_SIZE_M)
    offs_an = n_idx + tl.arange(0, BLOCK_SIZE_N)
    a_add_ptrs = A_ptr + (offs_am[:, None] * a_stride_r + offs_an[None, :] * a_stride_c)
    a_add_mask = (offs_am[:, None] < M) & (offs_an[None, :] < M)
    a_add = tl.load(a_add_ptrs, mask=a_add_mask, other=0.0).to(tl.float32)

    # Apply alpha and beta
    accumulator *= alpha
    accumulator += a_add * beta

    out_dtype = C_ptr.dtype.element_ty
    output = accumulator.to(out_dtype)

    # Store block of C
    offs_cm = m_idx + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = n_idx + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + (offs_cm[:, None] * c_stride_r + offs_cn[None, :] * c_stride_c)
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < M)
    tl.store(c_ptrs, output, mask=c_mask)

    # Store block of C mirrored across the diagonal
    c_ptrs_t = C_ptr + (offs_cn[:, None] * c_stride_r + offs_cm[None, :] * c_stride_c)
    c_mask_t = (offs_cn[:, None] < M) & (offs_cm[None, :] < M)
    tl.store(c_ptrs_t, output.T, mask=c_mask_t)


def _matrix_polynomial_triton(
    A: torch.Tensor, alpha: float, beta: float, out: torch.Tensor
) -> torch.Tensor:
    """
    Launch Triton kernel to compute C = alpha * A @ A.T + beta * A
    """
    assert A.ndim == 2 or A.ndim == 3
    M, K = A.shape[-2:]
    assert M == K, "Input matrix must be square"
    assert out.size(-2) == M
    assert out.size(-1) == M

    batch_size = A.size(0) if A.ndim == 3 else 1
    input_batch_stride = A.stride(0) if A.ndim == 3 else 0
    output_batch_stride = out.stride(0) if out.ndim == 3 else 0

    def grid(meta: dict[str, int]) -> tuple[int]:
        return (
            batch_size
            * triton.cdiv(M, meta["BLOCK_SIZE_M"])
            * triton.cdiv(M, meta["BLOCK_SIZE_N"]),
        )

    _autotuned(matrix_polynomial_kernel, "M")[grid](
        A_ptr=A,
        C_ptr=out,
        M=M,
        a_stride_b=input_batch_stride,
        a_stride_r=A.stride(-2),
        a_stride_c=A.stride(-1),
        c_stride_b=output_batch_stride,
        c_stride_r=out.stride(-2),
        c_stride_c=out.stride(-1),
        alpha=alpha,
        beta=beta,
    )
    return out


# --------------------------------------------------------------------------- #
# public entry points: Triton on CUDA, torch elsewhere
# --------------------------------------------------------------------------- #
def _use_triton(*tensors: torch.Tensor) -> bool:
    return HAS_TRITON and all(t.is_cuda for t in tensors)


def gram_matrix(A: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out = A @ A.T``, accumulating in fp32."""
    if _use_triton(A, out):
        return _gram_matrix_triton(A, out)
    out.copy_(torch.matmul(A.float(), A.float().transpose(-2, -1)).to(out.dtype))
    return out


def matrix_polynomial(
    A: torch.Tensor, alpha: float, beta: float, out: torch.Tensor
) -> torch.Tensor:
    """``out = alpha * A @ A + beta * A`` for square ``A``, accumulating in fp32."""
    if _use_triton(A, out):
        return _matrix_polynomial_triton(A, alpha, beta, out)
    Af = A.float()
    out.copy_((alpha * torch.matmul(Af, Af) + beta * Af).to(out.dtype))
    return out


# Preserve the existing Composer-derived names for low-level callers.
XXT = gram_matrix
ba_plus_cAA = matrix_polynomial  # noqa: N816 - Composer compatibility alias.


def cautious_parameter_update(
    param: torch.Tensor, update: torch.Tensor, step_size: float, weight_decay: float
) -> None:
    """In-place ``param -= step_size*update`` with sign-matched decay, no mask allocated.

    Decay applies only where ``param`` and the update agree in sign, so the decay never
    fights the update direction.
    """
    use_fp64 = torch.float64 in (param.dtype, update.dtype)
    if (
        not use_fp64
        and _use_triton(param, update)
        and param.is_contiguous()
        and update.is_contiguous()
    ):
        _cautious_parameter_update_triton(param, update, step_size, weight_decay)
        return
    # Match the CUDA path at each FP32 operation and round once to storage.
    math_dtype = torch.float64 if use_fp64 else torch.float32
    value = param.to(math_dtype)
    direction = update.to(math_dtype)
    decay = torch.where(value * direction >= 0, weight_decay * value, 0.0)
    param.copy_(value - decay - step_size * direction)
