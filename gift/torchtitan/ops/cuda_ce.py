"""CUDA cross-entropy that reuses a detached logits allocation for its VJP."""

from pathlib import Path
from threading import Lock

import torch
from torch.distributed import _functional_collectives as funcol
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

_load_lock = Lock()
_loaded = False
_TOPK_TORCH_REVISION = "8b353065ce260336c5fdfa74d754e8bd9b91b062"


def cuda_ce_supported(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gradient_scales: torch.Tensor | None = None,
) -> bool:
    """Check local device, dtype and layout without reading device values."""
    return (
        logits.is_cuda
        and not isinstance(logits, DTensor)
        and not isinstance(labels, DTensor)
        and logits.device == labels.device
        and logits.dtype == torch.bfloat16
        and labels.dtype == torch.int64
        and logits.ndim in (3, 4)
        and labels.shape == logits.shape[:-1]
        and logits.shape[-1] > 0
        and (logits.ndim == 3 or logits.shape[2] > 0)
        and labels.numel() <= 2**31 - 1
        and logits.is_contiguous()
        and labels.is_contiguous()
        and (
            gradient_scales is None
            or (
                not isinstance(gradient_scales, DTensor)
                and gradient_scales.device == logits.device
                and gradient_scales.dtype == torch.float32
                and (
                    gradient_scales.shape == labels.shape
                    or (labels.ndim == 2 and gradient_scales.shape == labels.shape[:1])
                )
                and gradient_scales.is_contiguous()
                and not gradient_scales.requires_grad
            )
        )
        and torch.cuda.get_device_capability(logits.device)[0] >= 9
    )


def _fake_cuda_ce(logits, labels, gradient_scales, cap):
    return logits.new_empty(labels.shape, dtype=torch.float32)


def _selected_logprobs_supported(logits, labels, logits_dims, logits_dtypes):
    return (
        logits.is_cuda
        and not isinstance(logits, DTensor)
        and not isinstance(labels, DTensor)
        and labels.device == logits.device
        and labels.dtype == torch.int64
        and logits.ndim in logits_dims
        and logits.dtype in logits_dtypes
        and labels.shape == logits.shape[:-1]
        and logits.shape[-1] > 0
        and (logits.ndim == 3 or logits.shape[2] > 0)
        and labels.numel() <= 2**31 - 1
        and logits.is_contiguous()
        and labels.is_contiguous()
        and torch.cuda.get_device_capability(logits.device)[0] >= 9
    )


def cuda_selected_logprobs_supported(
    logits: torch.Tensor, labels: torch.Tensor
) -> bool:
    """Check that local post-softcap logits can use CUDA selected logprobs."""
    return _selected_logprobs_supported(
        logits, labels, (3,), (torch.float32, torch.bfloat16)
    )


def cuda_ce_fp32_supported(
    logits: torch.Tensor, labels: torch.Tensor, gradient_scales: torch.Tensor
) -> bool:
    """Check CUDA FP32 CE metadata before borrowing a logits allocation."""
    return (
        _selected_logprobs_supported(logits, labels, (3, 4), (torch.float32,))
        and not isinstance(gradient_scales, DTensor)
        and gradient_scales.device == logits.device
        and gradient_scales.dtype == torch.float32
        and gradient_scales.shape == labels.shape
        and gradient_scales.is_contiguous()
        and not gradient_scales.requires_grad
    )


def _fake_selected_logprobs_forward(logits, labels, compute_entropy, save_stats):
    return (
        logits.new_empty(labels.shape, dtype=torch.float32),
        logits.new_empty(labels.shape, dtype=torch.float32)
        if compute_entropy
        else None,
        logits.new_empty((labels.numel(), 2), dtype=torch.float32)
        if save_stats
        else None,
    )


def _fake_selected_logprobs_backward(logits, labels, row_stats, grad_scores):
    return torch.empty_like(logits)


def _selected_logprobs_setup_context(ctx, inputs, output):
    logits, labels, _, _ = inputs
    scores, entropy, row_stats = output
    ctx.set_materialize_grads(False)
    nondifferentiable = [scores if row_stats is None else row_stats]
    if entropy is not None:
        nondifferentiable.append(entropy)
    ctx.mark_non_differentiable(*nondifferentiable)
    if row_stats is not None:
        ctx.save_for_backward(logits, labels, row_stats)


def _selected_logprobs_backward(ctx, grad_scores, _grad_entropy, _grad_row_stats):
    if grad_scores is None:
        return None, None, None, None
    logits, labels, row_stats = ctx.saved_tensors
    grad_logits = torch.ops.torchtitan.cuda_selected_logprobs_backward(
        logits, labels, row_stats, grad_scores.contiguous()
    )
    return grad_logits, None, None, None


def _fake_cuda_ce_fp32(logits, labels, gradient_scales):
    return logits.new_empty(labels.shape, dtype=torch.float32)


def _fake_cuda_ce_observed(
    logits,
    labels,
    gradient_scales,
    cap,
    main_rows,
    output_stats,
    grad_stats,
    softcap_lut,
    raw_stats=False,
):
    num_directions = int(output_stats) + int(grad_stats)
    return (
        _fake_cuda_ce(logits, labels, gradient_scales, cap),
        logits.new_empty((main_rows, labels.shape[1], 20), dtype=torch.int64)
        if main_rows
        else None,
        logits.new_empty(
            (num_directions, 13), dtype=torch.float64 if raw_stats else torch.float32
        )
        if num_directions
        else None,
    )


def _fake_bf16_modelling_stats(tensor, raw_stats=False):
    return tensor.new_empty((13,), dtype=torch.float64 if raw_stats else torch.float32)


def _fake_cuda_ce_tp_payload(logits, *args, **kwargs):
    return logits.new_empty((logits.shape[0] * logits.shape[1], 1), dtype=torch.float32)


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
            "torchtitan::cuda_ce_consume_observed", _fake_cuda_ce_observed
        )
        torch.library.register_fake(
            "torchtitan::cuda_ce_tp_row_stat", _fake_cuda_ce_tp_payload
        )
        torch.library.register_fake(
            "torchtitan::cuda_ce_tp_consume", _fake_cuda_ce_tp_payload
        )
        torch.library.register_fake(
            "torchtitan::bf16_modelling_stats", _fake_bf16_modelling_stats
        )
        torch.library.register_fake(
            "torchtitan::cuda_selected_logprobs_forward",
            _fake_selected_logprobs_forward,
        )
        torch.library.register_fake(
            "torchtitan::cuda_selected_logprobs_backward",
            _fake_selected_logprobs_backward,
        )
        torch.library.register_autograd(
            "torchtitan::cuda_selected_logprobs_forward",
            _selected_logprobs_backward,
            setup_context=_selected_logprobs_setup_context,
        )
        torch.library.register_fake(
            "torchtitan::cuda_ce_consume_fp32", _fake_cuda_ce_fp32
        )
        _loaded = True


def cuda_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gradient_scales: torch.Tensor,
    cap: float,
) -> torch.Tensor:
    """Return FP32 per-token CE and replace detached logits with BF16 dLogits.

    Layouts are [B, S, V] and [B, S, H, V]. The labels and FP32 scales
    match the leading dimensions. Legacy [B] scales broadcast over S
    for [B, S, V] logits. A positive cap applies softcap and its VJP
    with the BF16 cast at the CE boundary. The caller owns the allocation
    and its autograd use.
    """
    prepare_cuda_ce()
    return torch.ops.torchtitan.cuda_ce_consume(logits, labels, gradient_scales, cap)


def cuda_selected_logprobs(
    logits: torch.Tensor, labels: torch.Tensor, *, compute_entropy: bool = False
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Score selected labels from local FP32 or BF16 post-softcap logits.

    Both outputs are FP32. An ignored label produces zero logprob. Its gradient
    follows native cross-entropy, including NaNs when softmax is undefined.
    Entropy is detached and describes the entire vocabulary distribution,
    including at positions whose labels are ignored.
    """
    prepare_cuda_ce()
    scores, entropy, _row_stats = torch.ops.torchtitan.cuda_selected_logprobs_forward(
        logits,
        labels,
        compute_entropy,
        torch.is_grad_enabled() and logits.requires_grad,
    )
    return scores, entropy


def cuda_ce_fp32(
    logits: torch.Tensor, labels: torch.Tensor, gradient_scales: torch.Tensor
) -> torch.Tensor:
    """Compute FP32 token CE and overwrite detached logits with scaled dLogits.

    The input is the published FP32 logits, including any caller-applied
    softcap. Scales match the labels for both [B, S, V] and [B, S, H, V].
    """
    prepare_cuda_ce()
    return torch.ops.torchtitan.cuda_ce_consume_fp32(logits, labels, gradient_scales)


def _reduce_tp_rows(
    payload: torch.Tensor, op: str, group: tuple[DeviceMesh, int]
) -> torch.Tensor:
    reduced = funcol.all_reduce(payload, reduceOp=op, group=group)
    # Eager collectives wait on the current CUDA stream before a kernel reads
    # their result. Under tracing, the functional API already inserts the wait.
    if isinstance(reduced, funcol.AsyncCollectiveTensor):
        return reduced.wait()
    return reduced


def cuda_ce_tp(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gradient_scales: torch.Tensor,
    cap: float,
    *,
    vocab_start: int,
    global_vocab: int,
    group: tuple[DeviceMesh, int],
) -> torch.Tensor:
    """Consume detached local BF16 logits and return replicated FP32 losses.

    The labels and scales are replicated over the vocabulary-sharding mesh axis.
    The input allocation holds local BF16 dLogits on return. Each head issues
    MAX, sumexp SUM and target-loss SUM in DTensor loss-parallel order, with
    one FP32 value per token per collective.
    """
    prepare_cuda_ce()
    ops = torch.ops.torchtitan
    if logits.ndim == 4 and logits.shape[2] == 0:
        raise ValueError("TP CUDA CE expects at least one head")
    head_count = logits.shape[2] if logits.ndim == 4 else 1
    head_losses = []
    for head in range(head_count):
        maxima = ops.cuda_ce_tp_row_stat(logits, None, cap, head)
        if logits.numel() > 0:
            maxima = _reduce_tp_rows(maxima, "MAX", group)
        sumexp = ops.cuda_ce_tp_row_stat(logits, maxima, cap, head)
        sumexp = _reduce_tp_rows(sumexp, "SUM", group)
        partial_loss = ops.cuda_ce_tp_consume(
            logits,
            labels,
            gradient_scales,
            maxima,
            sumexp,
            cap,
            vocab_start,
            global_vocab,
            head,
        )
        head_losses.append(
            _reduce_tp_rows(partial_loss, "SUM", group).view(labels.shape[:2])
        )
    return head_losses[0] if logits.ndim == 3 else torch.stack(head_losses, dim=-1)


def _stats_grid_fits(tensor: torch.Tensor) -> bool:
    width = tensor.shape[-1]
    return tensor.numel() // width * ((width - 1) // 16384 + 1) <= 2**31 - 1


@torch.compiler.disable
def cuda_ce_observed(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gradient_scales: torch.Tensor,
    cap: float,
    *,
    main_rows: int | None = None,
    topk: int = 0,
    stats: bool = False,
    grad_stats: bool | None = None,
    softcap_cache: dict[tuple[float, torch.device], torch.Tensor] | None = None,
    raw_stats: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]
    | None
):
    """Consume detached logits and return loss, ordered IDs and public BF16 statistics.

    `stats` requests output statistics, and `grad_stats` requests the BF16
    gradient statistics before the softcap VJP. Omit `grad_stats` to use
    `stats` for both. Statistics include all rows and heads. IDs select head
    zero for leading batch rows, or all batch rows when `main_rows` is omitted.
    The caller may reuse the eager softcap table among chunks of one loss call
    on one stream. See `bf16_modelling_stats` for the raw statistics layout.
    Return None without changing logits when the input layout is unsupported.
    """
    if grad_stats is None:
        grad_stats = stats
    capture_stats = stats or grad_stats
    if (
        not cuda_ce_supported(logits, labels, gradient_scales)
        or labels.numel() == 0
        or (capture_stats and not _stats_grid_fits(logits))
    ):
        return None
    if main_rows is None:
        main_rows = labels.shape[0]
    if not 0 <= main_rows <= labels.shape[0] or not 0 <= topk <= logits.shape[-1]:
        raise ValueError("Invalid main row count or top-k for CUDA CE observation")

    from torchtitan.models.common.regularization import apply_softcap

    # Only this combination uses the pinned ATen multi-block gather and its
    # width-20 sorting network. The stock fallback preserves the full geometry.
    capture_ids = topk > 0 and main_rows > 0
    fused_topk = (
        capture_ids
        and topk == 20
        and cap in (0.0, 30.0)
        and logits.shape[-1] == 128256
        and labels.numel() <= (2**31 - 1) // 8
        and logits.data_ptr() % 16 == 0
        and torch.version.git_version == _TOPK_TORCH_REVISION
        and torch.cuda.get_device_capability(logits.device) == (9, 0)
    )
    lut = None
    if cap > 0 and (stats or fused_topk):
        key = cap, logits.device
        lut = softcap_cache.get(key) if softcap_cache is not None else None
        if lut is None:
            patterns = torch.arange(65536, device=logits.device, dtype=torch.int32)
            lut = apply_softcap(patterns.to(torch.int16).view(torch.bfloat16), cap)
            if softcap_cache is not None:
                softcap_cache[key] = lut

    prepare_cuda_ce()
    observe = torch.ops.torchtitan.cuda_ce_consume_observed
    losses = ids = values = None
    if fused_topk:
        losses, ids, values = observe(
            logits,
            labels,
            gradient_scales,
            cap,
            main_rows,
            stats,
            grad_stats,
            lut,
            raw_stats,
        )
    if losses is None:
        if capture_ids:
            main_logits = logits.select(-2, 0) if logits.ndim == 4 else logits
            scores = apply_softcap(main_logits, cap)
            ids = scores.topk(topk, dim=-1).indices[:main_rows]
            del scores
        if capture_stats:
            losses, _, values = observe(
                logits,
                labels,
                gradient_scales,
                cap,
                0,
                stats,
                grad_stats,
                lut,
                raw_stats,
            )
        else:
            losses = torch.ops.torchtitan.cuda_ce_consume(
                logits, labels, gradient_scales, cap
            )

    return (
        losses,
        ids,
        values[0] if stats else None,
        values[int(stats)] if grad_stats else None,
    )


def bf16_modelling_stats_supported(tensor: torch.Tensor) -> bool:
    """Check the layout used by standalone input and grad-input observations."""
    return (
        not isinstance(tensor, DTensor)
        and tensor.is_cuda
        and tensor.dtype == torch.bfloat16
        and tensor.ndim > 0
        and tensor.numel() > 0
        and tensor.is_contiguous()
        and _stats_grid_fits(tensor)
        and torch.cuda.get_device_capability(tensor.device) == (9, 0)
    )


def bf16_modelling_stats(
    tensor: torch.Tensor, *, raw_stats: bool = False
) -> torch.Tensor:
    """Reduce a BF16 tensor to 13 modelling scalars on its device.

    Order: min, max, abs_max, mean, abs_mean, RMS, mean row L2, std, kurtosis,
    zero_ratio, finite_ratio, actabs_gt_1000, actrel_gt_100.

    With `raw_stats`, return FP64 and replace the mean, abs_mean, mean row L2
    and four ratio slots with their unnormalized sums or hit counts. The
    caller can pool them over chunks with the corresponding denominators.
    """
    prepare_cuda_ce()
    return torch.ops.torchtitan.bf16_modelling_stats(tensor.detach(), raw_stats)
