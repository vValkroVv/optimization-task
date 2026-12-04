"""Numerical tests for Muon's Newton-Schulz orthogonalization.

Numerical contract: ``orthogonalize`` approximates the orthogonal polar factor of its
input. For ``G = U S Vt`` the polar factor is ``U Vt`` -- the nearest orthogonal matrix
in Frobenius norm -- and Newton-Schulz drives the singular values toward 1 without ever
forming an SVD. These tests compare against an fp64 SVD reference.

The iteration is deliberately approximate: a tuned 5-step schedule that trades exactness
for speed, run in fp16. So the assertions are about *direction* and about the properties
Muon actually relies on (singular values near 1, transpose equivariance, scale
invariance), not about tight elementwise agreement.
"""

from __future__ import annotations

import math
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from torchtitan.components.muon.ortho import ORTHO_NORM_DTYPE, orthogonalize


def polar_factor(G: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal polar factor U @ Vt, in fp64."""
    U, _, Vh = torch.linalg.svd(G.to(torch.float64), full_matrices=False)
    return U @ Vh


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.to(torch.float64).flatten(), b.to(torch.float64).flatten()
    return float(a64 @ b64 / (a64.norm() * b64.norm()))


def singular_values(M: torch.Tensor) -> torch.Tensor:
    return torch.linalg.svdvals(M.to(torch.float64))


class TestAgreesWithPolarFactor:
    @pytest.mark.parametrize("shape", [(32, 32), (64, 32), (32, 64), (128, 16)])
    def test_direction_matches_svd(self, shape: tuple[int, int]) -> None:
        torch.manual_seed(0)
        G = torch.randn(*shape, dtype=torch.float32)
        ortho_out = orthogonalize(G.clone())
        assert cosine(ortho_out, polar_factor(G)) > 0.99, f"shape={shape}"

    def test_batched_matches_per_matrix(self) -> None:
        # The resident path orthogonalizes a whole shape group in one batched call;
        # that must mean the same thing as doing them one at a time.
        torch.manual_seed(0)
        G = torch.randn(5, 32, 48, dtype=torch.float32)
        batched = orthogonalize(G.clone())
        for i in range(5):
            single = orthogonalize(G[i].clone())
            assert cosine(batched[i], single) > 0.999

    def test_split_baddbmm_path_agrees(self) -> None:
        # split_baddbmm is a performance switch above 1024 on the long side; it must
        # not change the result.
        torch.manual_seed(0)
        G = torch.randn(3, 24, 40, dtype=torch.float32)
        a = orthogonalize(G.clone(), split_baddbmm=False)
        b = orthogonalize(G.clone(), split_baddbmm=True)
        assert cosine(a, b) > 0.999


class TestOrthogonality:
    def test_bulk_of_spectrum_is_driven_to_one(self) -> None:
        torch.manual_seed(0)
        G = torch.randn(64, 64, dtype=torch.float32)
        s = singular_values(orthogonalize(G.clone()))
        assert s.max() < 1.15, f"overshoot: {s.max()}"
        # The bulk lands tight around 1; the extreme tail is a separate matter, see
        # test_extreme_tail_is_not_fully_lifted.
        in_band = ((s > 0.85) & (s < 1.15)).double().mean()
        assert in_band > 0.95, f"only {float(in_band):.2%} of the spectrum in band"
        assert float(s.median()) == pytest.approx(1.0, abs=0.05)

    def test_extreme_tail_is_not_fully_lifted(self) -> None:
        # A square Gaussian's smallest singular value is near zero, so after
        # normalization it sits at the very bottom of the schedule's ~[0.004, 1]
        # design range. Five steps lift it several-fold but not to 1. This is the
        # documented behaviour, not a defect: it is what makes ortho_ratio < 1 for
        # noise-dominated momentum, which is precisely why renorm_update_rms defaults
        # to False -- renorm would inflate such a step back to full magnitude in a
        # meaningless direction.
        torch.manual_seed(0)
        G = torch.randn(64, 64, dtype=torch.float32)
        s_in = singular_values(G)
        s_out = singular_values(orthogonalize(G.clone()))
        lift = float(s_out.min()) / float(s_in.min() / s_in.max())
        assert lift > 2.0, f"tail barely moved (lift {lift:.1f}x)"
        assert float(s_out.min()) < 0.85, "tail unexpectedly fully lifted"

    def test_ill_conditioned_input_still_lifts(self) -> None:
        # A near-low-rank momentum is the hard case: the tail of the spectrum is what
        # the 5-step schedule is tuned to lift.
        torch.manual_seed(0)
        U, _, Vh = torch.linalg.svd(torch.randn(48, 48), full_matrices=False)
        s = torch.logspace(0, -2.0, 48)  # condition number 100
        G = (U * s) @ Vh
        out_s = singular_values(orthogonalize(G.to(torch.float32)))
        assert out_s.min() > 0.3, f"tail collapsed to {out_s.min()}"
        assert out_s.max() < 1.2

    def test_already_orthogonal_input_is_near_fixed(self) -> None:
        torch.manual_seed(0)
        Q, _ = torch.linalg.qr(torch.randn(32, 32))
        assert cosine(orthogonalize(Q.to(torch.float32)), Q) > 0.995


class TestInvariances:
    def test_scale_invariant(self) -> None:
        # The fp32 pre-normalization exists so magnitude cannot reach the fp16 body.
        # Orthogonalization is scale-free, so a 1e4 rescale must change nothing.
        torch.manual_seed(0)
        G = torch.randn(32, 48, dtype=torch.float32)
        assert cosine(orthogonalize(G.clone()), orthogonalize(G.clone() * 1e4)) > 0.999
        assert cosine(orthogonalize(G.clone()), orthogonalize(G.clone() * 1e-4)) > 0.999

    def test_transpose_equivariant(self) -> None:
        # orthogonalize transposes internally when rows > cols; the result must be the
        # transpose of the untransposed result.
        torch.manual_seed(0)
        G = torch.randn(48, 32, dtype=torch.float32)
        a = orthogonalize(G.clone())
        b = orthogonalize(G.T.clone().contiguous()).T
        assert cosine(a, b) > 0.999

    def test_large_magnitude_does_not_overflow_fp16(self) -> None:
        # Casting before normalizing was a real bug: any entry above 65504 became inf,
        # then the norm became inf, then everything became NaN.
        torch.manual_seed(0)
        G = torch.randn(32, 32, dtype=torch.float32) * 1e6
        ortho_out = orthogonalize(G)
        assert torch.isfinite(ortho_out).all()

    def test_tiny_magnitude_does_not_underflow(self) -> None:
        torch.manual_seed(0)
        G = torch.randn(32, 32, dtype=torch.float32) * 1e-6
        ortho_out = orthogonalize(G)
        assert torch.isfinite(ortho_out).all()
        assert ortho_out.abs().max() > 0.1, "output collapsed to zero"


class TestStats:
    def test_stats_are_populated_without_host_sync(self) -> None:
        torch.manual_seed(0)
        G = torch.randn(16, 24, dtype=torch.float32)
        stats: dict[str, torch.Tensor] = {}
        orthogonalize(G, stats=stats)
        for key in ("g_amax", "g_fro", "x0_amax", "peak_amax", "o_amax", "n_nonfinite"):
            assert key in stats, f"missing {key}"
            assert isinstance(stats[key], torch.Tensor)
        assert int(stats["n_nonfinite"]) == 0

    def test_norm_reduction_stays_fp32(self) -> None:
        assert ORTHO_NORM_DTYPE is torch.float32


class TestMuonScale:
    def test_update_rms_is_shape_independent(self) -> None:
        # Muon folds a 0.2*sqrt(long side) scale so the update RMS does not depend on
        # matrix shape. Check the property the scale is chosen to give.
        torch.manual_seed(0)
        for shape in [(32, 32), (32, 128), (128, 32)]:
            G = torch.randn(*shape, dtype=torch.float32)
            ortho_out = orthogonalize(G) * (0.2 * max(shape) ** 0.5)
            rms = ortho_out.float().square().mean().sqrt()
            # An exactly-orthogonal factor gives rms = 0.2*sqrt(max/min)/sqrt(max/min)
            # = 0.2 up to the NS approximation.
            assert 0.1 < float(rms) < 0.4, f"{shape}: rms={float(rms)}"

    def test_ortho_ratio_reports_conditioning(self) -> None:
        # ortho_ratio = ||O||_F / sqrt(min(m,n)) is ~1 for full-rank input and well
        # below 1 for noise-dominated input. Muon uses it to keep the step
        # signal-proportional when renorm is off.
        torch.manual_seed(0)
        full = torch.randn(32, 32, dtype=torch.float32)
        ratio_full = float(torch.linalg.vector_norm(orthogonalize(full))) / math.sqrt(
            32
        )
        rank1 = torch.outer(torch.randn(32), torch.randn(32)).to(torch.float32)
        ratio_low = float(torch.linalg.vector_norm(orthogonalize(rank1))) / math.sqrt(
            32
        )
        assert ratio_full > 0.9, ratio_full
        assert ratio_low < ratio_full, (ratio_low, ratio_full)


class TestFp32Accumulation:
    """The one GPU-only hazard in the iteration, guarded from CPU.

    ``gram_matrix`` and ``matrix_polynomial`` accumulate in fp32 by construction. The third GEMM of
    each step -- ``aX_plus_BX``, a raw ``baddbmm`` on fp16 operands -- does not, so on
    CUDA it inherits ``allow_fp16_reduced_precision_reduction``, which defaults to
    **True**: cuBLAS may then reduce split-k partials of an fp16 GEMM in fp16, over an
    inner dimension of thousands, inside an iteration built on every intermediate
    being O(1). Nothing on CPU can observe the numerics, but the *pin* is testable,
    and a pin that silently stopped being applied is exactly how this would regress.
    """

    @pytest.mark.parametrize("is_cuda", [False, True])
    def test_orthogonalize_pins_only_cuda_accumulation(
        self, monkeypatch: pytest.MonkeyPatch, is_cuda: bool
    ) -> None:
        from torchtitan.components.muon import ortho as ortho_mod

        backend = SimpleNamespace(
            allow_fp16_reduced_precision_reduction=True,
            allow_bf16_reduced_precision_reduction=True,
        )
        monkeypatch.setattr(torch.backends.cuda, "matmul", backend)
        seen = {}

        def spy(G: torch.Tensor, **kwargs: object) -> torch.Tensor:
            seen["fp16"] = backend.allow_fp16_reduced_precision_reduction
            seen["bf16"] = backend.allow_bf16_reduced_precision_reduction
            return torch.ones(8, 8)

        monkeypatch.setattr(ortho_mod, "_orthogonalize", spy)
        # Exercise CUDA dispatch with the older boolean-only backend API.
        ortho_mod.orthogonalize(cast(torch.Tensor, SimpleNamespace(is_cuda=is_cuda)))
        assert seen == {"fp16": not is_cuda, "bf16": not is_cuda}
        assert backend.allow_fp16_reduced_precision_reduction is True
        assert backend.allow_bf16_reduced_precision_reduction is True

    @pytest.mark.parametrize("fail", [False, True])
    def test_pin_preserves_both_split_k_settings(self, fail: bool) -> None:
        from torchtitan.components.muon.ortho import fp32_matmul_accumulation

        backend = torch.backends.cuda.matmul
        if not hasattr(backend, "allow_fp16_reduced_precision_reduction_split_k"):
            pytest.skip("PyTorch has boolean-only reduction flags")
        flags = {
            "allow_fp16_reduced_precision_reduction": (fail, fail),
            "allow_bf16_reduced_precision_reduction": (not fail, not fail),
        }
        with ExitStack() as restore:
            for flag, initial in flags.items():
                previous = (getattr(backend, flag), getattr(backend, f"{flag}_split_k"))
                restore.callback(setattr, backend, flag, previous)
                setattr(backend, flag, initial)
            with (
                pytest.raises(ValueError, match="test failure")
                if fail
                else nullcontext()
            ):
                with fp32_matmul_accumulation():
                    for flag, (_, split_k) in flags.items():
                        assert getattr(backend, flag) is False
                        assert getattr(backend, f"{flag}_split_k") is split_k
                    if fail:
                        raise ValueError("test failure")
            for flag, initial in flags.items():
                assert (
                    getattr(backend, flag),
                    getattr(backend, f"{flag}_split_k"),
                ) == initial

    def test_pin_disables_full_fp16_accumulation_when_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from torchtitan.components.muon.ortho import fp32_matmul_accumulation

        backend = SimpleNamespace(
            allow_fp16_reduced_precision_reduction=False,
            allow_bf16_reduced_precision_reduction=False,
            allow_fp16_accumulation=True,
        )
        monkeypatch.setattr(torch.backends.cuda, "matmul", backend)
        with fp32_matmul_accumulation():
            assert backend.allow_fp16_accumulation is False
        assert backend.allow_fp16_accumulation is True
