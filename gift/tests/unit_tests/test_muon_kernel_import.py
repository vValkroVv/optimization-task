"""Muon must support CPU tensors when a Triton installation has no GPU driver."""

import runpy
import sys
from unittest.mock import MagicMock

import pytest
import torch

from torchtitan.components.muon import kernels


def test_cpu_gram_matrix_with_driverless_triton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    triton = MagicMock()
    triton.jit.side_effect = lambda fn: fn
    triton.autotune.side_effect = RuntimeError("no active GPU driver")
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", triton.language)

    module = runpy.run_path(kernels.__file__)
    matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    result = module["gram_matrix"](matrix, torch.empty_like(matrix))
    torch.testing.assert_close(result, matrix @ matrix.T)
    triton.autotune.assert_not_called()
