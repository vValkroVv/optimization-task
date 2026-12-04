"""Read-only input counting and allocation-free CUDA dispatch checks."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch

from torchtitan.components.muon import kernels


@pytest.mark.parametrize("layout", ["scalar", "empty", "strided", "expanded"])
def test_nonfinite_counter_preserves_storage_and_accumulates(layout: str) -> None:
    source = torch.tensor([float("nan"), 2.0, float("inf"), -3.0])
    value = {
        "scalar": source[0],
        "empty": source[:0],
        "strided": source[::2],
        "expanded": source[:1].expand(3),
    }[layout]
    before = source.clone()
    counts = torch.tensor([7, 11], dtype=torch.int64)
    kernels.count_nonfinite_(value, counts, 1)
    expected = {"scalar": 1, "empty": 0, "strided": 2, "expanded": 3}[layout]
    assert counts.tolist() == [7, 11 + expected]
    torch.testing.assert_close(source, before, equal_nan=True)


def test_cuda_dispatch_uses_original_strided_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = torch.ones(3, 7).T
    counts = torch.zeros(2, dtype=torch.int64)
    launch = MagicMock()
    monkeypatch.setattr(kernels, "_use_triton", lambda *args: True)
    monkeypatch.setattr(kernels, "_count_nonfinite_kernel", launch)
    kernels.count_nonfinite_(value, counts, 1)
    args, kwargs = launch.__getitem__.return_value.call_args
    assert args[0] is value and args[1] is counts
    assert kwargs["SHAPE"] == (7, 3)
    assert kwargs["STRIDES"] == (1, 7)
    assert kwargs["COLUMN"] == 1


def test_empty_tensor_does_not_launch_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    launch = MagicMock()
    monkeypatch.setattr(kernels, "_use_triton", lambda *args: True)
    monkeypatch.setattr(kernels, "_count_nonfinite_kernel", launch)
    kernels.count_nonfinite_(torch.empty(0, 4), torch.zeros(2, dtype=torch.int64), 0)
    launch.__getitem__.assert_not_called()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or not kernels.HAS_TRITON,
                reason="requires CUDA and Triton",
            ),
        ),
    ],
)
def test_batched_input_count_matches_strided_reference(
    device: str | torch.device,
) -> None:
    values = [
        torch.arange(size, device=device, dtype=torch.float32)
        for size in ([1, 1023, 1024, 1025] * 4 + [2049])
    ]
    for i, value in enumerate(values):
        value[-1] = float("nan") if i % 2 else -float("inf")
    values.extend(
        [
            values[1].to(torch.bfloat16),
            values[-1].to(torch.float16),
            values[3][::2],
            values[0].expand(7),
            values[0][:0],
            values[0].reshape(()),
            torch.zeros(1025, device=device),
        ]
    )
    before = [v.clone() for v in values]
    expected = sum(int((~v.isfinite()).sum()) for v in before)
    start = torch.iinfo(torch.int32).max
    counts = torch.tensor([start, 11], dtype=torch.long, device=device)
    for column in (1, 0):
        kernels.count_nonfinite_batch_(values, counts, column)
    assert counts.tolist() == [start + expected, 11 + expected]
    for value, original in zip(values, before):
        torch.testing.assert_close(value, original, rtol=0, atol=0, equal_nan=True)


def test_batch_rejects_narrow_counter() -> None:
    with pytest.raises(ValueError, match="int64"):
        kernels.count_nonfinite_batch_(
            [torch.ones(1)], torch.zeros(2, dtype=torch.int32), 0
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels.HAS_TRITON, reason="CUDA Triton"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("decay", [0.0, 0.00007])
def test_fused_update_preserves_bits_and_counts(
    dtype: torch.dtype, decay: float
) -> None:
    param = torch.linspace(-2.3, 1.7, 2051, device="cuda")
    update = torch.cos(param).to(dtype)
    update[::37] = float("inf")
    update[::71] = float("nan")
    expected = param.clone()
    if decay:
        expected.mul_(1 - decay)
    expected.add_(torch.nan_to_num(update, nan=0, posinf=0, neginf=0), alpha=-0.0007)
    initial = 2**31 - 1
    counts = torch.tensor([3, initial], device="cuda", dtype=torch.int64)
    version = param._version
    assert kernels.try_apply_finite_update_(
        param, update, counts, 1, lr=0.0007, weight_decay=decay
    )
    assert param._version > version
    assert torch.equal(param.view(torch.int32), expected.view(torch.int32))
    assert counts.tolist() == [3, initial + int((~update.isfinite()).sum())]
    before = param.clone()
    assert not kernels.try_apply_finite_update_(
        param[::2], update[::2], counts, 1, lr=1.0, weight_decay=decay
    )
    assert torch.equal(before, param)
    assert not kernels.try_apply_finite_update_(
        torch._neg_view(param), update, counts, 1, lr=1.0, weight_decay=decay
    )
    assert not kernels.try_apply_finite_update_(
        param, update, counts, 1, lr=1e39, weight_decay=decay
    )


def test_contiguous_scan_groups_launches_and_accounts_for_every_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launch = MagicMock()
    monkeypatch.setattr(kernels, "_use_triton", lambda *args: True)
    monkeypatch.setattr(kernels, "_count_nonfinite_batch_kernel", launch)
    monkeypatch.setattr(
        kernels.triton, "cdiv", lambda n, k: (n + k - 1) // k, raising=False
    )
    tensors = [torch.ones(1) for _ in range(16)] + [torch.ones(1025)]
    counts = torch.zeros(2, dtype=torch.int64)
    kernels.count_nonfinite_batch_(tensors, counts, 1)
    assert [call.args[0] for call in launch.__getitem__.call_args_list] == [(16,), (2,)]
    batches = [call.args[0] for call in launch.__getitem__.return_value.call_args_list]
    assert [id(t) for batch in batches for t in batch] == [id(t) for t in tensors]
