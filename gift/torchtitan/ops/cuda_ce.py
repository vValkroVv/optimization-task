"""CUDA cross-entropy that reuses a detached logits allocation for its VJP."""

from pathlib import Path
from threading import Lock

import torch
from torch.distributed.tensor import DTensor

_load_lock = Lock()
_loaded = False


def cuda_ce_supported(logits: torch.Tensor, labels: torch.Tensor) -> bool:
    """Check local device, dtype and layout without reading device values."""
    return (
        logits.is_cuda
        and not isinstance(logits, DTensor)
        and not isinstance(labels, DTensor)
        and logits.device == labels.device
        and logits.dtype == torch.bfloat16
        and labels.dtype == torch.int64
        and logits.ndim == 3
        and labels.shape == logits.shape[:2]
        and logits.shape[-1] > 0
        and labels.numel() <= 2**31 - 1
        and logits.is_contiguous()
        and labels.is_contiguous()
        and torch.cuda.get_device_capability(logits.device)[0] >= 9
    )


def _fake_cuda_ce(logits, labels, gradient_scales, cap):
    return logits.new_empty(labels.shape, dtype=torch.float32)


def prepare_cuda_ce() -> None:
    """Build and register the operation before borrowing head state."""
    global _loaded
    if _loaded:
        return
    with _load_lock:
        if _loaded:
            return
        from torch.utils.cpp_extension import load

        # SM90 provides thread-block clusters. PTX also supports forward JIT
        # compilation on newer architectures with the same cluster operations.
        load(
            name="torchtitan_cuda_ce",
            sources=[str(Path(__file__).with_name("_cuda_ce.cu"))],
            extra_cuda_cflags=[
                "-O3",
                "--fmad=false",
                "-gencode=arch=compute_90,code=sm_90",
                "-gencode=arch=compute_90,code=compute_90",
            ],
            is_python_module=False,
        )
        torch.library.register_fake("torchtitan::cuda_ce_consume", _fake_cuda_ce)
        _loaded = True


def cuda_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gradient_scales: torch.Tensor,
    cap: float,
) -> torch.Tensor:
    """Return FP32 per-token CE and replace detached logits with BF16 dLogits.

    Each `gradient_scales` element scales every token in its batch row. A
    positive `cap` applies softcap and its VJP with the BF16 cast at the CE
    boundary. The caller owns the logits allocation and its autograd use.
    """
    prepare_cuda_ce()
    return torch.ops.torchtitan.cuda_ce_consume(logits, labels, gradient_scales, cap)
