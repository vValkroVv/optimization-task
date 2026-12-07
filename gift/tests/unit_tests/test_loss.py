from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import patch


import torch


import torch.nn as nn
from torchtitan.components.loss import (
    ChunkedCELoss,
    cross_entropy_loss,
    GradAccumulator,
    IGNORE_INDEX,
    MSELoss,
    _ce_gradient_scales,
    _cross_entropy_per_token,
    unpack_language_targets,
)
from torchtitan.distributed._lm_head_hooks import head_exposes_logits
from torchtitan.distributed.gfsdp.fully_shard import GFSDPModule
from torchtitan.models.common import Linear, Unembedding
from torchtitan.models.common.regularization import apply_softcap


class TestLoss(unittest.TestCase):
    def test_mse_is_sum_and_callers_apply_element_normalization(self) -> None:
        predictions = torch.tensor(
            [[0.5, -1.0], [2.0, 0.25]], dtype=torch.float32, requires_grad=True
        )
        targets = torch.tensor([[1.0, 1.0], [1.5, -0.25]], dtype=torch.float32)
        loss_fn = MSELoss.Config().build()

        loss = loss_fn(predictions, targets)
        expected_sum = (predictions - targets).square().sum()
        torch.testing.assert_close(loss, expected_sum)
        (actual_grad,) = torch.autograd.grad(loss, predictions)
        expected_grad = 2 * (predictions.detach() - targets)
        torch.testing.assert_close(actual_grad, expected_grad)

        denominator = targets.numel()
        external_mean = loss_fn(predictions, targets) / denominator
        expected_mean = (predictions - targets).square().mean()
        torch.testing.assert_close(external_mean, expected_mean)
        (external_grad,) = torch.autograd.grad(external_mean, predictions)
        torch.testing.assert_close(external_grad, expected_grad / denominator)

        with self.assertRaises(TypeError):
            loss_fn(predictions, targets, global_valid_tokens=torch.tensor(denominator))

    def test_unpack_language_targets(self) -> None:
        labels = torch.arange(6).reshape(2, 3)
        aligned, positions, counts = unpack_language_targets(labels)
        self.assertIs(aligned, labels)
        self.assertIsNone(positions)
        self.assertIsNone(counts)

        count_plane = torch.tensor([2, 1]).view(2, 1).expand_as(labels)
        packed_two = torch.stack((labels, count_plane), dim=1)
        aligned, positions, counts = unpack_language_targets(packed_two)
        torch.testing.assert_close(aligned, labels)
        self.assertIsNone(positions)
        torch.testing.assert_close(counts, count_plane[:, 0])

        position_plane = torch.arange(6, 12).reshape_as(labels)
        packed_three = torch.stack((labels, count_plane, position_plane), dim=1)
        aligned, positions, counts = unpack_language_targets(packed_three)
        torch.testing.assert_close(aligned, labels)
        torch.testing.assert_close(positions, position_plane)
        torch.testing.assert_close(counts, count_plane[:, 0])

        for num_planes in (1, 4):
            with self.subTest(num_planes=num_planes):
                malformed = torch.zeros(2, num_planes, 3, dtype=torch.int64)
                with self.assertRaisesRegex(ValueError, "two or three dense planes"):
                    unpack_language_targets(malformed)

    def test_row_loss_ignores_masked_positions_and_scales_with_rows(self) -> None:
        torch.manual_seed(42)
        predictions = torch.randn(4, 8, 100, requires_grad=True)
        labels = torch.randint(0, 100, (4, 8))
        labels[0, 1:] = IGNORE_INDEX
        labels[1, 3:] = IGNORE_INDEX
        counts = (labels != IGNORE_INDEX).sum(-1)
        actual = cross_entropy_loss(predictions, labels, counts)
        expected = sum(
            torch.nn.functional.cross_entropy(
                predictions[row].float(),
                labels[row],
                reduction="sum",
                ignore_index=IGNORE_INDEX,
            )
            / counts[row]
            for row in range(4)
        )
        torch.testing.assert_close(actual, expected)
        actual.backward()
        assert predictions.grad is not None
        assert predictions.grad[0, 1:].count_nonzero() == 0
        doubled = cross_entropy_loss(
            predictions.detach().repeat(2, 1, 1), labels.repeat(2, 1), counts.repeat(2)
        )
        torch.testing.assert_close(doubled, actual * 2)

    def test_row_loss_accumulation_preserves_enclosing_sample_denominator(self) -> None:
        torch.manual_seed(123)
        predictions = torch.randn(3, 5, 100)
        labels = torch.randint(0, 100, (3, 5))
        labels[0, 1:] = IGNORE_INDEX
        labels[1, 3:] = IGNORE_INDEX
        counts = (labels != IGNORE_INDEX).sum(-1)
        whole = cross_entropy_loss(predictions, labels, counts) / 3
        accumulated = sum(
            cross_entropy_loss(predictions[rows], labels[rows], counts[rows]) / 3
            for rows in (slice(0, 2), slice(2, 3))
        )
        torch.testing.assert_close(accumulated, whole)


class TestGradAccumulator(unittest.TestCase):
    def test_accumulate_matches_cat(self) -> None:
        """Verify GradAccumulator produces the same result as torch.cat."""
        torch.manual_seed(42)
        B, L, D = 2, 8, 16
        num_chunks = 4
        reference = torch.randn(B, L, D)
        chunks = torch.chunk(reference, num_chunks, dim=1)

        acc = GradAccumulator(
            reference,
            num_chunks=num_chunks,
            seq_dim=1,
            dtype=reference.dtype,
        )
        for chunk in chunks:
            acc.add(chunk)

        result = acc.result()
        torch.testing.assert_close(result, reference)

    def test_accumulate_uneven_chunks_matches_cat(self) -> None:
        """Verify accumulation when the final chunk is shorter."""
        torch.manual_seed(42)

        reference = torch.randn(2, 10, 16)
        chunks = torch.chunk(reference, 4, dim=1)

        print("chunk sizes:", [chunk.shape[1] for chunk in chunks])

        acc = GradAccumulator(
            reference,
            num_chunks=4,
            seq_dim=1,
            dtype=reference.dtype,
        )
        for chunk in chunks:
            acc.add(chunk)

        torch.testing.assert_close(acc.result(), reference)

    def test_accumulate_with_dtype_conversion(self) -> None:
        """Verify fp32 accumulation from bf16 chunks."""
        torch.manual_seed(42)
        B, L, D = 2, 8, 16
        num_chunks = 4
        reference = torch.randn(B, L, D)
        bf16_chunks = [c.bfloat16() for c in torch.chunk(reference, num_chunks, dim=1)]

        acc = GradAccumulator(reference, num_chunks=num_chunks, dtype=torch.float32)
        for chunk in bf16_chunks:
            acc.add(chunk)

        result = acc.result()
        self.assertEqual(result.dtype, torch.float32)
        # Verify values match (allowing for bf16 precision loss)
        expected = torch.cat([c.float() for c in bf16_chunks], dim=1)
        torch.testing.assert_close(result, expected)

    def test_too_many_adds_raises(self) -> None:
        """Verify error when adding more chunks than expected."""
        acc = GradAccumulator(torch.randn(2, 8, 16), num_chunks=2, dtype=torch.float32)
        acc.add(torch.randn(2, 4, 16))
        acc.add(torch.randn(2, 4, 16))
        with self.assertRaises(ValueError):
            acc.add(torch.randn(2, 4, 16))


class _FakeDecoder(nn.Module):
    """Minimal Decoder-like model for testing ChunkedCELoss."""

    def __init__(self, dim: int, vocab_size: int):
        super().__init__()
        self.output = nn.Linear(dim, vocab_size, bias=False)
        # Make it look like a Decoder to ChunkedCELoss
        self.layers = nn.ModuleDict()
        self.tok_embeddings = None
        self.norm = None

    def forward(self, tokens: Any, skip_lm_head: Any = False) -> Any:
        if skip_lm_head:
            return tokens  # return hidden states directly
        return self.output(tokens)


class TestChunkedCELoss(unittest.TestCase):
    def test_consuming_ce_with_native_gfsdp_weight_backward(self) -> None:
        class State:
            _state_ctx = SimpleNamespace(is_last_backward=True)
            _auto_reshard_after_forward = False
            _fsdp_param_groups = ()
            _mp_policy = torch.distributed.fsdp.MixedPrecisionPolicy()

            def _lazy_init(self):
                pass

            def _pre_forward(self, module, args, kwargs):
                return args, kwargs

            def _post_forward(self, module, args, output):
                return output

        class ShardedHead(GFSDPModule, Unembedding):
            _gfsdp_orig_cls = Unembedding

            def _get_fsdp_state(self):
                return state

        state = State()
        head = Unembedding.Config(in_features=4, out_features=32).build()
        head.__class__ = ShardedHead
        state._modules = (head,)
        head.register_forward_pre_hook(state._pre_forward, with_kwargs=True)
        head.register_forward_hook(state._post_forward)
        head.to(dtype=torch.bfloat16)
        rng = torch.Generator().manual_seed(7)
        with torch.no_grad():
            head.weight.copy_(torch.randn(32, 4, generator=rng))
        hidden = torch.randn(1, 5, 4, dtype=torch.bfloat16, generator=rng)
        labels = torch.tensor([[2, 17, IGNORE_INDEX, 9, 21]])

        def consume(logits, targets, scales, cap):
            self.assertEqual(cap, 0.0)
            inputs = logits.clone().requires_grad_()
            token_losses = _cross_entropy_per_token(inputs.float(), targets)
            (grad,) = torch.autograd.grad(
                (token_losses * scales[:, None]).sum(), inputs
            )
            logits.copy_(grad)
            return token_losses.detach()

        def run(**options):
            loss = ChunkedCELoss.Config(num_chunks=2, **options).build()
            loss.set_lm_head(head)
            inputs = hidden.clone().requires_grad_()
            head.zero_grad(set_to_none=True)
            result = loss(inputs, labels)
            result.backward()
            return result, inputs.grad, head.weight.grad

        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda _: True)),
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            patch("torchtitan.components.loss.prepare_cuda_ce"),
            patch("torchtitan.components.loss.cuda_ce", side_effect=consume) as ce,
            patch(
                "torchtitan.distributed.gfsdp._direct_head_dw.select_direct_head_dw",
                return_value=None,
            ) as select_direct_dw,
        ):
            reference = run()
            ce.assert_not_called()
            select_direct_dw.assert_not_called()

            actual = run(use_cuda_ce=True, cuda_ce_direct_dw=False)
            self.assertEqual(ce.call_count, 2)
            select_direct_dw.assert_not_called()
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

            ce.reset_mock()
            run(use_cuda_ce=True)
            self.assertEqual(ce.call_count, 2)
            select_direct_dw.assert_called_once()

    def test_heads_with_output_hooks_keep_the_reference_projection(self) -> None:
        model, _ = self._make_model_and_loss()
        self.assertFalse(head_exposes_logits(model.output))
        with model.output.register_forward_hook(lambda *_: None):
            self.assertTrue(head_exposes_logits(model.output))
        with model.output.register_full_backward_hook(lambda *_: None):
            self.assertTrue(head_exposes_logits(model.output))
        self.assertFalse(head_exposes_logits(model.output))

    def test_cuda_ce_preserves_softcap_before_fsdp_output_cast(self) -> None:
        class CastingState:
            _state_ctx = SimpleNamespace(is_last_backward=True)
            _auto_reshard_after_forward = False
            _fsdp_param_groups = ()
            _is_root = None

            def _lazy_init(self):
                pass

            def _pre_forward(self, module, args, kwargs):
                if self._mp_policy.cast_forward_inputs and self._mp_policy.param_dtype:
                    args = tuple(arg.to(self._mp_policy.param_dtype) for arg in args)
                return args, kwargs

            def _post_forward(self, module, args, output):
                return output.bfloat16()

        class ShardedHead(GFSDPModule, Unembedding):
            _gfsdp_orig_cls = Unembedding

            def _get_fsdp_state(self):
                return state

        state = CastingState()
        head = Unembedding(
            Unembedding.Config(in_features=2, out_features=32, logit_softcap=3.0)
        )
        head.__class__ = ShardedHead
        state._modules = (head,)
        head.register_forward_pre_hook(state._pre_forward, with_kwargs=True)
        head.register_forward_hook(state._post_forward)
        with torch.no_grad():
            head.weight.copy_(
                torch.linspace(-8, 8, head.weight.numel()).view_as(head.weight)
            )
        hidden = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]], dtype=torch.bfloat16)
        labels = torch.tensor([[2, 20]])

        def run(use_cuda_ce: bool):
            loss = ChunkedCELoss(
                ChunkedCELoss.Config(num_chunks=1, use_cuda_ce=use_cuda_ce)
            )
            loss.set_lm_head(head)
            inputs = hidden.clone().requires_grad_()
            head.zero_grad(set_to_none=True)
            result = loss(inputs, labels)
            result.backward()
            return result, inputs.grad, head.weight.grad

        for use_autocast in (True, False):
            state._mp_policy = torch.distributed.fsdp.MixedPrecisionPolicy(
                param_dtype=None if use_autocast else torch.float16,
                output_dtype=torch.bfloat16,
            )
            head.to(dtype=torch.float32 if use_autocast else torch.float16)
            autocast = (
                torch.autocast("cpu", dtype=torch.float16)
                if use_autocast
                else nullcontext()
            )
            with self.subTest(use_autocast=use_autocast), autocast:
                self.assertFalse(
                    torch.equal(
                        head(hidden), apply_softcap(head(hidden, raw_logits=True), 3.0)
                    )
                )
                reference = run(False)
                with (
                    patch.object(
                        torch.Tensor, "is_cuda", property(lambda tensor: True)
                    ),
                    patch.object(
                        torch.cuda, "get_device_capability", return_value=(9, 0)
                    ),
                    patch(
                        "torchtitan.components.loss.prepare_cuda_ce",
                        side_effect=AssertionError(
                            "CUDA CE would cap after the FSDP cast"
                        ),
                    ),
                ):
                    actual = run(True)
                for got, want in zip(actual, reference, strict=True):
                    torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_cuda_ce_scales_use_mtp_weights_and_full_row_counts(self) -> None:
        weights = (0.3, 0.1, 0.9, 0.0, 0.5, 0.13, 0.26, 0.01, 0.77, 0.08)
        all_counts = torch.tensor(
            [25, 7, 11, 6, 8, 3, 8, 1, 4, 0, 3, 0, 2, 0, 2, 0, 1, 0, 1, 0, 0, 0]
        )
        scale = 0.137
        for num_mtp in range(len(weights) + 1):
            with self.subTest(num_mtp=num_mtp):
                mtp_weights = weights[:num_mtp]
                counts = all_counts[: 2 * (num_mtp + 1)]
                token_losses = torch.ones((counts.numel(), 3), requires_grad=True)
                row_losses = token_losses.sum(dim=-1) / counts.clamp_min(1)
                loss = sum(
                    (head_rows.sum() * scale) * weight
                    for head_rows, weight in zip(
                        row_losses.split(2), (1.0, *mtp_weights), strict=True
                    )
                )
                (expected,) = torch.autograd.grad(loss, token_losses)
                scales = _ce_gradient_scales(counts, scale, mtp_weights)
                torch.testing.assert_close(
                    scales[:, None].expand_as(expected), expected, atol=0, rtol=0
                )

    def test_opt_in_assembles_bfloat16_gradients_for_short_last_chunk(self) -> None:
        torch.manual_seed(42)
        model, baseline = self._make_model_and_loss(16, 32, 4)
        optimized = ChunkedCELoss(ChunkedCELoss.Config(num_chunks=4, use_cuda_ce=True))
        optimized.set_lm_head(model.output)
        hidden = torch.randn(2, 13, 16, dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(0, 32, (2, 13))
        counts = (labels != IGNORE_INDEX).sum(dim=-1)

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            expected_loss, expected_grad = baseline._chunked_loss_and_grad(
                hidden, labels, valid_target_counts=counts
            )
            actual_loss, actual_grad = optimized._chunked_loss_and_grad(
                hidden, labels, valid_target_counts=counts
            )

        torch.testing.assert_close(actual_loss, expected_loss, atol=0, rtol=0)
        assert actual_grad is not None and expected_grad is not None
        self.assertEqual(actual_grad.dtype, torch.bfloat16)
        torch.testing.assert_close(actual_grad.float(), expected_grad, atol=0, rtol=0)

    def _make_model_and_loss(
        self, dim: Any = 32, vocab_size: Any = 64, num_chunks: Any = 4
    ) -> Any:
        """Create a fake Decoder and ChunkedCELoss for testing."""
        model = _FakeDecoder(dim, vocab_size)
        chunked_loss = ChunkedCELoss(ChunkedCELoss.Config(num_chunks=num_chunks))
        # Bypass isinstance(model, Decoder) check for unit testing
        chunked_loss.lm_head = model.output
        return model, chunked_loss

    def test_missing_lm_head_fails_before_chunked_loss_side_effects(self) -> None:
        loss_fn = ChunkedCELoss(ChunkedCELoss.Config(num_chunks=2))
        hidden_states = torch.randn(2, 4, 8, requires_grad=True)
        labels = torch.randint(0, 16, (2, 4))

        with self.assertRaisesRegex(
            AssertionError, "Set lm_head before calling ChunkedCELoss"
        ):
            loss_fn(hidden_states, labels)

        self.assertEqual(loss_fn.components(), {})
        self.assertEqual(loss_fn._calls, [])
        self.assertIsNone(hidden_states.grad)

    def test_finish_requires_lm_head_before_gradient_backprop(self) -> None:
        loss_fn = ChunkedCELoss(ChunkedCELoss.Config(num_chunks=2))
        hidden_states = torch.randn(2, 4, 8, requires_grad=True)
        accumulated_grad = torch.randn_like(hidden_states)
        total_loss = torch.randn((), requires_grad=True)

        with self.assertRaisesRegex(
            AssertionError, "Set lm_head before calling ChunkedCELoss"
        ):
            loss_fn._finish(hidden_states, accumulated_grad, total_loss)

        self.assertIsNone(hidden_states.grad)
        self.assertIsNone(total_loss.grad)

    def test_bfloat16_hidden_gradient_is_assembled_in_float32(self) -> None:
        torch.manual_seed(42)
        batch, seq, dim, vocab_size, num_chunks = 2, 8, 16, 32, 4
        model, chunked_loss = self._make_model_and_loss(dim, vocab_size, num_chunks)
        hidden_states = torch.randn(batch, seq, dim).to(torch.bfloat16)
        hidden_states.requires_grad_()
        labels = torch.randint(0, vocab_size, (batch, seq))
        labels[0, 1] = IGNORE_INDEX
        counts = (labels != IGNORE_INDEX).sum(dim=-1)

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            _, accumulated_grad = chunked_loss._chunked_loss_and_grad(
                hidden_states,
                labels,
                valid_target_counts=counts,
            )

        assert accumulated_grad is not None
        expected_chunks = []
        for hidden_chunk, label_chunk in zip(
            torch.chunk(hidden_states.detach(), num_chunks, dim=1),
            torch.chunk(labels, num_chunks, dim=1),
        ):
            hidden_chunk = hidden_chunk.contiguous().requires_grad_()
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                logits = model.output(hidden_chunk)
                chunk_loss = (
                    cross_entropy_loss(logits, label_chunk.contiguous(), counts) / batch
                )
            (chunk_grad,) = torch.autograd.grad(chunk_loss, hidden_chunk)
            expected_chunks.append(chunk_grad)

        expected_grad = torch.cat(expected_chunks, dim=1).float()
        torch.testing.assert_close(
            accumulated_grad,
            expected_grad,
            atol=0,
            rtol=0,
            check_dtype=False,
        )
        self.assertEqual(accumulated_grad.dtype, torch.float32)

    def test_numerical_equivalence(self) -> None:
        """ChunkedCELoss must produce the same loss and gradients as the standard path."""
        torch.manual_seed(42)
        B, L, D, V = 2, 8, 32, 64
        num_chunks = 4

        model_std, _ = self._make_model_and_loss(D, V, num_chunks)
        model_chunked, chunked_loss = self._make_model_and_loss(D, V, num_chunks)

        # Share the same lm_head weights
        model_chunked.output.load_state_dict(model_std.output.state_dict())

        hidden_states = torch.randn(B, L, D, requires_grad=True)
        labels = torch.randint(0, V, (B, L))
        labels[0, 1] = IGNORE_INDEX
        labels[1, 3] = IGNORE_INDEX
        sample_counts = (labels != IGNORE_INDEX).sum(dim=-1)

        # Standard path: lm_head + ce_loss + backward
        hidden_std = hidden_states.detach().requires_grad_(True)
        logits_std = model_std.output(hidden_std)
        loss_std = cross_entropy_loss(logits_std, labels, sample_counts)
        scaled_loss_std = loss_std / B
        scaled_loss_std.backward()
        assert hidden_std.grad is not None
        grad_std = hidden_std.grad.clone()
        assert model_std.output.weight.grad is not None
        lm_head_grad_std = model_std.output.weight.grad.clone()

        # Chunked path
        hidden_chunked = hidden_states.detach().requires_grad_(True)

        loss_chunked = chunked_loss(
            hidden_chunked,
            chunked_loss.pack_targets(
                labels, pre_shift_target_counts=(labels != -100).sum(-1)
            ),
        )
        loss_chunked.backward()
        assert hidden_chunked.grad is not None
        grad_chunked = hidden_chunked.grad.clone()
        assert model_chunked.output.weight.grad is not None
        lm_head_grad_chunked = model_chunked.output.weight.grad.clone()

        # Verify loss values match
        torch.testing.assert_close(
            loss_chunked,
            scaled_loss_std,
            atol=1e-5,
            rtol=1e-5,
            msg="Chunked and standard loss values should match",
        )

        # Verify hidden state gradients match
        torch.testing.assert_close(
            grad_chunked.float(),
            grad_std.float(),
            atol=1e-5,
            rtol=1e-5,
            msg="Chunked and standard hidden state gradients should match",
        )

        # Verify lm_head weight gradients match
        torch.testing.assert_close(
            lm_head_grad_chunked.float(),
            lm_head_grad_std.float(),
            atol=1e-5,
            rtol=1e-5,
            msg="Chunked and standard lm_head gradients should match",
        )

    def test_different_chunk_counts(self) -> None:
        """Loss should be the same regardless of num_chunks."""
        torch.manual_seed(42)
        B, L, D, V = 2, 8, 32, 64
        labels = torch.randint(0, V, (B, L))
        hidden_states = torch.randn(B, L, D)

        losses: list[float] = []
        ref_state_dict = None
        for num_chunks in [1, 2, 4, 8]:
            model, chunked_loss = self._make_model_and_loss(D, V, num_chunks)
            # Use same lm_head weights
            if ref_state_dict is None:
                ref_state_dict = model.output.state_dict()
            else:
                model.output.load_state_dict(ref_state_dict)

            h = hidden_states.detach().requires_grad_(True)

            loss = chunked_loss(
                h,
                chunked_loss.pack_targets(
                    labels, pre_shift_target_counts=(labels != -100).sum(-1)
                ),
            )
            loss.backward()
            losses.append(loss.item())

        for i in range(1, len(losses)):
            self.assertAlmostEqual(
                losses[0],
                losses[i],
                places=5,
                msg=f"Loss with {2**i} chunks should match loss with 1 chunk",
            )


class TestChunkedCELossSoftcappedHead(unittest.TestCase):
    """ChunkedCELoss applies the lm_head itself, so a soft-capped head must take
    effect here — this is the only path models using ChunkedCELoss ever exercise.
    """

    _B, _L, _D, _V = 2, 8, 32, 64
    _CAP = 30.0

    def _run(self, head: nn.Module, hidden: torch.Tensor, labels: torch.Tensor) -> Any:
        loss_fn = ChunkedCELoss(ChunkedCELoss.Config(num_chunks=4))
        # Bypass the isinstance(model, Decoder) check for unit testing.
        loss_fn.lm_head = head
        h = hidden.detach().requires_grad_(True)
        return loss_fn(
            h,
            loss_fn.pack_targets(
                labels, pre_shift_target_counts=(labels != -100).sum(-1)
            ),
        )

    def _fixtures(self, logit_softcap: float) -> Any:
        torch.manual_seed(42)
        plain = Linear.Config(in_features=self._D, out_features=self._V).build()
        head = Unembedding.Config(
            in_features=self._D, out_features=self._V, logit_softcap=logit_softcap
        ).build()
        head.load_state_dict(plain.state_dict())
        # Scaled so the raw logits exceed the cap and it actually bites.
        hidden = torch.randn(self._B, self._L, self._D) * 40
        labels = torch.randint(0, self._V, (self._B, self._L))
        return plain, head, hidden, labels

    def test_uncapped_head_matches_plain_linear(self) -> None:
        """logit_softcap=0.0 leaves the chunked loss bit-for-bit unchanged."""
        plain, head, hidden, labels = self._fixtures(0.0)
        self.assertTrue(
            torch.equal(
                self._run(head, hidden, labels), self._run(plain, hidden, labels)
            )
        )

    def test_capped_head_matches_explicitly_capped_logits(self) -> None:
        """The cap reaches the chunked path, and matches capping the logits directly."""
        plain, head, hidden, labels = self._fixtures(self._CAP)

        logits = plain(hidden)
        capped = (self._CAP * torch.tanh(logits.float() / self._CAP)).to(logits.dtype)
        expected = (
            cross_entropy_loss(capped, labels, (labels != IGNORE_INDEX).sum(dim=-1))
            / labels.shape[0]
        )

        actual = self._run(head, hidden, labels)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        # Guard against a no-op: the cap must change the loss for these inputs.
        self.assertGreater(
            abs(actual.item() - self._run(plain, hidden, labels).item()), 1e-3
        )


if __name__ == "__main__":
    unittest.main()
