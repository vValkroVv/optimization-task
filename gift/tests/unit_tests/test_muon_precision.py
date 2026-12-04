"""CPU orthogonalization regressions for supported low-precision body dtypes.

These bounds check CPU approximation drift against FP32. They do not establish
CUDA routed/reference tolerances or characterize GPU reduction order.
"""

from __future__ import annotations

import pytest
import torch

from torchtitan.components.muon.ortho import orthogonalize

SHAPES = [(16, 16), (64, 16), (16, 64)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize(
    "dtype,relative_bound", [(torch.float16, 0.003), (torch.bfloat16, 0.03)]
)
def test_cpu_low_precision_body_matches_fp32_reference(
    shape: tuple[int, ...], batch: int, dtype: torch.dtype, relative_bound: float
) -> None:
    generator = torch.Generator().manual_seed(37)
    gradient = torch.randn(batch, *shape, generator=generator)
    reference = orthogonalize(gradient, math_dtype=torch.float32)
    result = orthogonalize(gradient, math_dtype=dtype)
    assert result.dtype == dtype
    assert torch.isfinite(result).all()
    relative_error = (result.float() - reference).norm() / reference.norm()
    assert relative_error < relative_bound


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cpu_batching_matches_independent_matrix_updates(
    shape: tuple[int, ...], dtype: torch.dtype
) -> None:
    generator = torch.Generator().manual_seed(37)
    gradient = torch.randn(4, *shape, generator=generator)
    batched = orthogonalize(gradient, math_dtype=dtype)
    independent = torch.stack(
        [orthogonalize(matrix, math_dtype=dtype) for matrix in gradient]
    )
    torch.testing.assert_close(batched, independent, rtol=0, atol=0)


@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("math_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_zero_input_remains_finite_zero(
    input_dtype: torch.dtype, math_dtype: torch.dtype
) -> None:
    result = orthogonalize(
        torch.zeros(2, 4, 4, dtype=input_dtype), math_dtype=math_dtype
    )
    assert result.dtype == math_dtype
    assert torch.isfinite(result).all()
    assert torch.count_nonzero(result) == 0


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(4, 4), (4, 8), (8, 4)])
@pytest.mark.parametrize("magnitude", [1e20, 1e38])
def test_finite_overflowing_norm_preserves_scale_and_batch_independence(
    input_dtype: torch.dtype, shape: tuple[int, int], magnitude: float
) -> None:
    matrix = torch.eye(*shape, dtype=input_dtype)
    batch = torch.stack([matrix, matrix * magnitude, torch.zeros_like(matrix)])
    result = orthogonalize(batch, math_dtype=torch.float32)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result[1], result[0], rtol=1e-4, atol=1e-4)
    assert torch.count_nonzero(result[2]) == 0
    for index, single in enumerate(batch):
        # FP32 batched and single GEMMs can differ by a few ULPs.
        torch.testing.assert_close(
            result[index],
            orthogonalize(single, math_dtype=torch.float32),
            rtol=1e-6,
            atol=0,
        )


@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_tiny_low_precision_input_does_not_overflow_reciprocal(
    input_dtype: torch.dtype,
) -> None:
    matrix = torch.eye(4, dtype=input_dtype) * 1e-6
    result = orthogonalize(matrix, math_dtype=torch.float32)
    assert torch.isfinite(result).all()
    assert result.abs().max() > 0.1


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float32])
def test_ordinary_normalization_preserves_existing_bits(
    monkeypatch: pytest.MonkeyPatch, input_dtype: torch.dtype
) -> None:
    from torchtitan.components.muon import ortho

    matrix = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(37)).to(
        input_dtype
    )
    norm = torch.linalg.vector_norm(
        matrix, dim=(-2, -1), keepdim=True, dtype=torch.float32
    )
    expected = (
        matrix * (1.0 / (norm * ortho.ORTHO_SAFETY_MARGIN + 1e-7)).to(input_dtype)
    ).to(torch.bfloat16)
    captured: list[torch.Tensor] = []
    original = ortho.gram_matrix

    def capture(value: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
        if not captured:
            captured.append(value.clone())
        return original(value, out=out)

    monkeypatch.setattr(ortho, "gram_matrix", capture)
    orthogonalize(matrix)
    torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)


@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_normalization_selection_reuses_buffer_without_mutating_input(
    monkeypatch: pytest.MonkeyPatch, input_dtype: torch.dtype
) -> None:
    from torchtitan.components.muon import ortho

    matrix = torch.eye(4, dtype=input_dtype).expand(2, 4, 4).clone()
    matrix[1].zero_()
    before = matrix.clone()
    original_where = torch.where
    selections = []

    def reuse_selection(
        condition: torch.Tensor,
        normal: torch.Tensor,
        fallback: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # The fallback and normal matrices may coexist, but selection must not
        # allocate a third full input-precision normalization matrix.
        assert out is normal
        assert normal.data_ptr() != fallback.data_ptr()
        result = original_where(condition, normal, fallback, out=out)
        assert result.data_ptr() == normal.data_ptr()
        selections.append(result.shape)
        return result

    monkeypatch.setattr(ortho.torch, "where", reuse_selection)
    orthogonalize(matrix)
    assert selections == [matrix.shape]
    torch.testing.assert_close(matrix, before, rtol=0, atol=0)
