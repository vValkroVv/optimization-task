"""Newton-Schulz orthogonalization for Muon.

Ported from llm-foundry (``composer/optim/muon.py``). Pure math: no distributed
coupling, no parameter bookkeeping. ``orthogonalize`` is batched over a leading
dimension so one call serves many same-shape matrices, which is what lets the
resident rank orthogonalize a whole shape-group at once.
"""

import contextlib
from collections.abc import Iterator

import torch

from torchtitan.components.muon.kernels import (
    gram_matrix,
    matrix_polynomial,
)

__all__ = [
    "orthogonalize",
    "fp32_matmul_accumulation",
    "SAFE_ORTHO_DTYPE",
    "ORTHO_NORM_DTYPE",
    "ORTHO_SAFETY_MARGIN",
    "stable_express_coeffs",
]


# Use bf16 for its exponent range, avoiding fp16 subnormal flushing on GPU.
# Normalize in fp32 before casting; matmuls also accumulate in fp32.
SAFE_ORTHO_DTYPE = torch.bfloat16
ORTHO_NORM_DTYPE = torch.float32
# Margin > 1 keeps the normalized sigma_max below the schedule's basin boundary
# (fp16-norm roundoff bound ~1.008; 1.0125 -> sigma_max ~0.995 < 1).
ORTHO_SAFETY_MARGIN = 1.0125

# fp16-tuned 5-step Newton-Schulz schedule (distinct coeffs per step, minimax-fit so
# F(sigma)->1 over [~0.004, 1]). Measured headroom = basin(1.14) - max_overshoot(1.04)
# = 0.10 (largest of the candidates) with near-perfect tail-lift (mean out ~1.0), so no
# under-step. Its earlier fp16 NaN was the cast-order bug above, not the coefficients.
stable_express_coeffs = [
    (3.7735, -8.3649, 4.7397),
    (4.1015, -10.5015, 6.8262),
    (3.4766, -8.7202, 5.8348),
    (2.7722, -7.0218, 5.7043),
    (3.2507, -6.2916, 5.2491),
]


def ns_coefficients(num_iters: int) -> tuple[tuple[float, float, float], ...]:
    """Five base iterations followed by optional polar-factor polishing."""
    if type(num_iters) is not int or not 5 <= num_iters <= 8:
        raise ValueError("num_iters must be an integer between 5 and 8 inclusive")
    return tuple(stable_express_coeffs) + ((1.875, -1.25, 0.375),) * (num_iters - 5)


@contextlib.contextmanager
def fp32_matmul_accumulation() -> Iterator[None]:
    """Keep cuBLAS accumulation in fp32 during the Newton-Schulz half-precision GEMMs."""
    # CUDA backend flags are process-wide; optimizer calls must run on one thread.
    backend = torch.backends.cuda.matmul
    with contextlib.ExitStack() as restore:
        for dtype in ("fp16", "bf16"):
            flag = f"allow_{dtype}_reduced_precision_reduction"
            if not getattr(backend, flag):
                continue
            # Newer PyTorch resets split-K to enabled on a boolean write.
            split_k = getattr(backend, f"{flag}_split_k", None)
            setattr(backend, flag, False if split_k is None else (False, split_k))
            restore.callback(
                setattr, backend, flag, True if split_k is None else (True, split_k)
            )
        if getattr(backend, "allow_fp16_accumulation", False):
            backend.allow_fp16_accumulation = False
            restore.callback(setattr, backend, "allow_fp16_accumulation", True)
        yield


def _orthogonalize(
    G: torch.Tensor,
    *,
    math_dtype: torch.dtype = SAFE_ORTHO_DTYPE,
    split_baddbmm: bool = False,
    stats: dict[str, torch.Tensor] | None = None,
    num_iters: int = 5,
) -> torch.Tensor:
    """Newton-Schulz orthogonalization with FP32 Frobenius norm reductions.

    Normalize before casting to ``math_dtype``. FP16 input uses FP32 broadcast
    arithmetic to keep its reciprocal representable; FP32/BF16 preserve their
    original multiplication dtype. A maximum-scaled fallback handles finite
    inputs whose sum of squares overflows FP32. The body runs in ``math_dtype``.

    If ``stats`` (a dict) is passed, it is filled with fp32 GPU scalars (no host sync
    here — the caller syncs when it logs): pre-norm ``g_amax``/``g_fro``, post-norm
    ``x0_amax``, ``peak_amax`` over all iterations, output ``o_amax``, and
    ``n_nonfinite`` in the output. This is the magnitude trace for post-mortems."""
    coefficients = ns_coefficients(num_iters)
    # fp32 Frobenius norm computed from G directly (a reduction — no full fp32 copy of
    # G is materialized). Transpose-invariant, so we take it before the transpose.
    norm = torch.linalg.vector_norm(
        G, dim=(-2, -1), keepdim=True, dtype=ORTHO_NORM_DTYPE
    )

    peak: torch.Tensor | None = None

    transposed = False
    if G.size(-2) > G.size(-1):
        G = G.mT
        transposed = True

    denominator = norm * ORTHO_SAFETY_MARGIN + 1e-7
    scale = 1.0 / denominator
    # FP16 cannot represent the reciprocal for zero/tiny inputs (nor the small
    # reciprocal of a large norm). Broadcast in FP32 before the body cast.
    if G.dtype != torch.float16:
        scale = scale.to(G.dtype)
    normalized = G * scale

    # A finite FP32/BF16 matrix can overflow the FP32 sum of squares. Rescaling
    # by its maximum keeps the fallback norm in range without an FP32 matrix
    # copy for BF16. Both branches stay on device; selecting per matrix also
    # preserves the original arithmetic exactly for ordinary FP32/BF16 inputs.
    # The fallback adds reductions/passes even when no matrix overflows.
    amax = G.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(torch.finfo(G.dtype).tiny)
    scaled = G / amax
    scaled_norm = torch.linalg.vector_norm(
        scaled, dim=(-2, -1), keepdim=True, dtype=ORTHO_NORM_DTYPE
    )
    fallback_scale = 1.0 / (scaled_norm * ORTHO_SAFETY_MARGIN + 1e-7 / amax.float())
    if G.dtype == torch.float16:
        # Preserve FP32 promotion of the fallback product, including for zero
        # inputs whose reciprocal is outside FP16's representable range.
        scaled = scaled.float()
    else:
        fallback_scale = fallback_scale.to(G.dtype)
    scaled.mul_(fallback_scale)
    # Reuse the two normalization buffers; neither is needed by the NS body.
    torch.where(torch.isfinite(denominator), normalized, scaled, out=normalized)
    del scaled
    X = normalized.to(math_dtype)
    del normalized

    if stats is not None:
        stats["g_amax"] = G.detach().abs().amax().float()
        stats["g_fro"] = norm.detach().flatten().max().float()
        stats["x0_amax"] = X.detach().abs().amax().float()
        peak = stats["x0_amax"]

    X = X.contiguous()
    A = torch.empty((*X.shape[:-1], X.size(-2)), device=X.device, dtype=X.dtype)
    B = torch.empty_like(A)
    C = torch.empty_like(X)

    if split_baddbmm:
        BX_matmul = torch.bmm if X.ndim > 2 else torch.mm
    else:
        aX_plus_BX = torch.baddbmm if X.ndim > 2 else torch.addmm

    for a, b, c in coefficients:
        gram_matrix(X, out=A)
        matrix_polynomial(A, alpha=c, beta=b, out=B)

        if split_baddbmm:
            BX_matmul(B, X, out=C)  # type: ignore
            C.add_(X, alpha=a)
        else:
            aX_plus_BX(X, B, X, beta=a, out=C)  # type: ignore

        X, C = C, X

        if stats is not None:
            assert peak is not None
            peak = torch.maximum(peak, X.detach().abs().amax().float())

    if transposed:
        X = X.mT

    if stats is not None:
        assert peak is not None
        stats["peak_amax"] = peak
        stats["o_amax"] = X.detach().abs().amax().float()
        stats["n_nonfinite"] = (~torch.isfinite(X.detach())).sum()

    return X


def orthogonalize(
    G: torch.Tensor,
    *,
    math_dtype: torch.dtype = SAFE_ORTHO_DTYPE,
    split_baddbmm: bool = False,
    stats: dict[str, torch.Tensor] | None = None,
    num_iters: int = 5,
) -> torch.Tensor:
    """Newton-Schulz orthogonalization with fp32 matmul accumulation pinned.

    See :func:`_orthogonalize` for the iteration itself and
    :func:`fp32_matmul_accumulation` for why the pin is not optional.
    """
    context = fp32_matmul_accumulation() if G.is_cuda else contextlib.nullcontext()
    with context:
        return _orthogonalize(
            G,
            math_dtype=math_dtype,
            split_baddbmm=split_baddbmm,
            stats=stats,
            num_iters=num_iters,
        )
