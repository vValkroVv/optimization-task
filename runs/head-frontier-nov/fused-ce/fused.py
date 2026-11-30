"""Launchers for centered CE that replaces each input logit with its BF16 gradient."""

import ctypes
import math
import os
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def fused_cluster(logits, target, loss, scales,
                  ROWS_PER_HEAD: tl.constexpr, VOCAB: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    row_base = row.to(tl.int64) * VOCAB
    col = tl.arange(0, BLOCK)
    label = tl.load(target + row)
    if label == -100:
        tl.store(loss + row, 0.0)
        tl.store(logits + row_base + col, 0.0, col < VOCAB)
    else:
        tl.device_assert((label >= 0) & (label < VOCAB), "CE label outside vocabulary")
        values = tl.load(logits + row_base + col, col < VOCAB, other=float("-inf")).to(tl.float32)
        maximum = tl.max(values, 0)
        centered = values - maximum
        log_denominator = tl.log(tl.sum(tl.exp(centered), 0))
        chosen = tl.sum(tl.where(col == label, centered, 0.0), 0)
        tl.store(loss + row, -(chosen - log_denominator))
        scale = tl.load(scales + (row >= ROWS_PER_HEAD))
        grad = (tl.exp(centered - log_denominator) - (col == label).to(tl.float32)) * scale
        tl.store(logits + row_base + col, grad, col < VOCAB)


class Launcher:
    def __init__(self, name, *, cap=0.0):
        self.cap = ctypes.c_float(cap).value
        if not math.isfinite(self.cap) or cap < 0 or (cap > 0 and self.cap == 0):
            raise ValueError("cap must be zero or a finite positive FP32 value")
        if self.cap and name != "cuda-13":
            raise ValueError("Softcap is supported by cuda-13")
        self.name = name
        self.calls = 0
        if name.startswith("cuda-"):
            binary = os.environ.get("FUSED_CE_BINARY", "centered.so")
            lib = ctypes.CDLL(str(Path(__file__).with_name(binary)))
            pointer = ctypes.c_void_p
            tensor_args = [pointer, pointer, pointer, pointer, ctypes.c_int]
            if self.cap:
                fun = lib.centered_ce_launch_softcap_v1
                fun.argtypes = [*tensor_args, ctypes.c_int, pointer, ctypes.c_float]
            else:
                fun = lib.centered_ce_launch
                fun.argtypes = [*tensor_args, pointer, ctypes.c_int]
            fun.restype = ctypes.c_int
            self.fun = fun

    def __call__(self, logits, target, losses, scales):
        rows, vocab = logits.shape
        if self.cap:
            heads = scales.numel()
            if not (
                rows > 0
                and vocab == 128256
                and scales.ndim == 1
                and heads > 0
                and rows % heads == 0
                and rows <= (2**31 - 1) // 8
                and target.shape == losses.shape == (rows,)
                and logits.dtype == torch.bfloat16
                and target.dtype == torch.int64
                and scales.dtype == losses.dtype == torch.float32
                and logits.is_cuda
                and all(
                    x.is_contiguous() and x.device == logits.device
                    for x in (logits, target, losses, scales)
                )
                and logits.data_ptr() % 16 == 0
            ):
                raise ValueError("Softcap requires aligned BF16 CUDA logits and matching targets, losses and scales")
            with torch.cuda.device(logits.device):
                status = self.fun(
                    logits.data_ptr(), target.data_ptr(), losses.data_ptr(), scales.data_ptr(),
                    rows, heads, torch.cuda.current_stream().cuda_stream, self.cap,
                )
            if status:
                raise RuntimeError(f"CUDA softcap CE launch failed with {status}")
            self.calls += 1
            return

        assert vocab == 128256 and rows % 2 == 0
        assert logits.dtype == torch.bfloat16 and target.dtype == torch.int64
        assert scales.dtype == losses.dtype == torch.float32 and scales.shape == (2,)
        assert all(x.is_contiguous() for x in (logits, target, losses, scales))
        if self.name.startswith("cuda-"):
            status = self.fun(
                logits.data_ptr(), target.data_ptr(), losses.data_ptr(), scales.data_ptr(),
                rows, torch.cuda.current_stream().cuda_stream, int(self.name.split("-")[1]),
            )
            if status:
                raise RuntimeError(f"CUDA kernel launch failed with {status}")
        else:
            _, ctas, warps = self.name.split("-")
            fused_cluster[(rows,)](
                logits, target, losses, scales, rows // 2, vocab, triton.next_power_of_2(vocab),
                num_ctas=int(ctas), num_warps=int(warps), enable_fp_fusion=False, debug=True,
            )
        self.calls += 1


def incoming_scales(global_valid_tokens, weights, reference):
    """Reproduce the raw-loss VJP of (loss / tokens) * weight."""
    scale = reference.new_tensor(weights, dtype=torch.float32)
    if global_valid_tokens is not None:
        scale = scale / global_valid_tokens
    return scale
