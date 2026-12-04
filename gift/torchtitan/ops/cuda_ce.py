"""CUDA cross-entropy that reuses a detached logits allocation for its VJP."""

from pathlib import Path
from threading import Lock

import torch
from torch.distributed.tensor import DTensor

_load_lock = Lock()
_loaded = False
_TOPK_TORCH_REVISION = "8b353065ce260336c5fdfa74d754e8bd9b91b062"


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


def _fake_cuda_ce_with_topk(
    logits, labels, gradient_scales, cap, main_rows, softcap_lut
):
    return (
        _fake_cuda_ce(logits, labels, gradient_scales, cap),
        logits.new_empty((main_rows, labels.shape[1], 20), dtype=torch.int64),
    )


def _fake_cuda_ce_with_stats(
    logits, labels, gradient_scales, cap, main_rows, softcap_lut
):
    losses, ids = _fake_cuda_ce_with_topk(
        logits, labels, gradient_scales, cap, main_rows, softcap_lut
    )
    return (
        losses,
        ids if main_rows else None,
        logits.new_empty((2, 13), dtype=torch.float32),
    )


def _fake_bf16_modelling_stats(tensor):
    return tensor.new_empty((13,), dtype=torch.float32)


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
        torch.library.register_fake(
            "torchtitan::cuda_ce_consume_with_topk", _fake_cuda_ce_with_topk
        )
        torch.library.register_fake(
            "torchtitan::cuda_ce_consume_with_stats", _fake_cuda_ce_with_stats
        )
        torch.library.register_fake(
            "torchtitan::bf16_modelling_stats", _fake_bf16_modelling_stats
        )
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


@torch.compiler.disable
def prepare_cuda_ce_topk_lut(cap: float, device: torch.device) -> torch.Tensor | None:
    """Build the eager BF16 map once for a monitored chunked loss invocation."""
    if (
        cap != 30.0
        or device.type != "cuda"
        or torch.version.git_version != _TOPK_TORCH_REVISION
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        return None

    from torchtitan.models.common.regularization import apply_softcap

    patterns = torch.arange(65536, device=device, dtype=torch.int32)
    logits = patterns.to(torch.int16).view(torch.bfloat16)
    return apply_softcap(logits, cap)


def cuda_ce_with_topk(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gradient_scales: torch.Tensor,
    cap: float,
    main_rows: int,
    k: int,
    *,
    softcap_lut: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Consume logits and return native-ordered top-20 for leading main rows.

    An unsupported configuration returns None with the logits still available
    for ordinary native capture.
    """
    # This vocabulary always uses the pinned ATen CUDA multi-block gather.
    # CUDA topk does not promise stable tie positions across PyTorch revisions.
    if (
        k != 20
        or cap not in (0.0, 30.0)
        or torch.version.git_version != _TOPK_TORCH_REVISION
        or not cuda_ce_supported(logits, labels)
        or not 0 < main_rows <= labels.shape[0]
        or labels.shape[1] == 0
        or logits.shape[2] != 128256
        or torch.cuda.get_device_capability(logits.device) != (9, 0)
    ):
        return None

    prepare_cuda_ce()
    if cap > 0 and softcap_lut is None:
        softcap_lut = prepare_cuda_ce_topk_lut(cap, logits.device)
    losses, ids = torch.ops.torchtitan.cuda_ce_consume_with_topk(
        logits, labels, gradient_scales, cap, main_rows, softcap_lut
    )
    return (losses, ids) if losses is not None else None


def cuda_ce_stats_supported(cap: float, device: torch.device, vocab: int) -> bool:
    """Check the device and public softcap contract of the monitored CE path."""
    return (
        cap in (0.0, 30.0)
        and vocab == 128256
        and device.type == "cuda"
        and torch.version.git_version == _TOPK_TORCH_REVISION
        and torch.cuda.get_device_capability(device) == (9, 0)
    )


def cuda_ce_with_stats(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gradient_scales: torch.Tensor,
    cap: float,
    main_rows: int = 0,
    *,
    softcap_lut: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor] | None:
    """Consume logits and report stats for public BF16 output and its gradient.

    The gradient observation is before the softcap VJP. Both observations
    include all folded rows. A positive main_rows also captures top-20 IDs.
    Return None without changing logits when the ordered kernel cannot run.
    """
    if (
        not cuda_ce_supported(logits, labels)
        or not cuda_ce_stats_supported(cap, logits.device, logits.shape[2])
        or not 0 <= main_rows <= labels.shape[0]
        or labels.numel() == 0
    ):
        return None

    prepare_cuda_ce()
    if cap > 0 and softcap_lut is None:
        softcap_lut = prepare_cuda_ce_topk_lut(cap, logits.device)
    losses, ids, values = torch.ops.torchtitan.cuda_ce_consume_with_stats(
        logits, labels, gradient_scales, cap, main_rows, softcap_lut
    )
    if losses is None:
        return None
    return losses, ids, values[0], values[1]


def bf16_modelling_stats_supported(tensor: torch.Tensor) -> bool:
    """Check the layout used by standalone input and grad-input observations."""
    return (
        not isinstance(tensor, DTensor)
        and tensor.is_cuda
        and tensor.dtype == torch.bfloat16
        and tensor.ndim > 0
        and tensor.numel() > 0
        and tensor.is_contiguous()
        and (
            tensor.numel() // tensor.shape[-1] * ((tensor.shape[-1] - 1) // 16384 + 1)
            <= 2**31 - 1
        )
        and torch.cuda.get_device_capability(tensor.device) == (9, 0)
    )


def bf16_modelling_stats(tensor: torch.Tensor) -> torch.Tensor:
    """Reduce a BF16 tensor to the 13 FP32 modelling scalars on its device.

    Order: min, max, abs_max, mean, abs_mean, RMS, mean row L2, std, kurtosis,
    zero_ratio, finite_ratio, actabs_gt_1000, actrel_gt_100.
    """
    prepare_cuda_ce()
    return torch.ops.torchtitan.bf16_modelling_stats(tensor.detach())
