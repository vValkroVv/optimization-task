import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from torchtitan.models.common.regularization import apply_softcap
from torchtitan.ops.cuda_ce import (
    _TOPK_TORCH_REVISION,
    bf16_modelling_stats,
    cuda_ce,
    cuda_ce_observed,
    cuda_ce_supported,
    cuda_ce_tp,
)


def _native_ce_oracle(logits, labels, gradient_scales, cap):
    raw = logits.detach().clone().requires_grad_()
    public = apply_softcap(raw, cap)
    losses = F.cross_entropy(
        public.flatten(0, -2).float(),
        labels.flatten(),
        reduction="none",
        ignore_index=-100,
    ).view_as(labels)
    grad_outputs = (
        gradient_scales[:, None].expand_as(labels)
        if gradient_scales.ndim == 1
        else gradient_scales
    )
    if cap == 0.0:
        (raw_gradient,) = torch.autograd.grad(losses, raw, grad_outputs)
        public_gradient = raw_gradient
    else:
        raw_gradient, public_gradient = torch.autograd.grad(
            losses, (raw, public), grad_outputs
        )
    return (
        losses.detach(),
        raw_gradient.detach(),
        public_gradient.detach(),
        public.detach(),
    )


def _ignored_nonfinite_fixture(vocab, device):
    generator = torch.Generator(device=device).manual_seed(751)
    logits = torch.randn(
        (1, 5, vocab), dtype=torch.bfloat16, device=device, generator=generator
    )
    logits[0, 1, 300] = float("-inf")
    logits[0, 2, :] = float("-inf")
    logits[0, 3, 300] = float("inf")
    logits[0, 4, -1] = float("nan")
    labels = torch.tensor([[2, -100, -100, -100, -100]], device=device)
    scales = torch.tensor([0.11], device=device)
    return logits, labels, scales


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires CUDA thread-block clusters",
)
@pytest.mark.parametrize("vocab", [513, 128256])
@pytest.mark.parametrize("cap", [0.0, 30.0])
def test_cuda_ce_consumes_logits_with_per_row_scales(vocab, cap):
    generator = torch.Generator(device="cuda").manual_seed(77)
    logits = 3 * torch.randn(
        2, 7, vocab, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    labels = torch.randint(vocab, (2, 7), device="cuda", generator=generator)
    labels[:, -1] = -100
    scales = torch.tensor([0.11, 0.025], device="cuda")
    reference = logits.clone().requires_grad_()
    loss = F.cross_entropy(
        apply_softcap(reference, cap).flatten(0, 1).float(),
        labels.flatten(),
        reduction="none",
    ).view_as(labels)
    (expected_grad,) = torch.autograd.grad(
        loss, reference, scales[:, None].expand_as(labels)
    )

    assert cuda_ce_supported(logits, labels)
    original_version = logits._version
    actual_loss = cuda_ce(logits, labels, scales, cap)
    torch.testing.assert_close(actual_loss, loss, atol=2e-6, rtol=2e-6)
    delta = logits.float() - expected_grad.float()
    assert delta.norm() <= 1e-3 * expected_grad.float().norm()
    assert logits[:, -1].count_nonzero() == 0
    assert logits._version == original_version + 1


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires CUDA thread-block clusters",
)
@pytest.mark.parametrize("heads", [(), (3,)], ids=["main", "mtp"])
@pytest.mark.parametrize("vocab,cap", [(513, 0.0), (128256, 30.0)])
def test_cuda_ce_consumes_logits_with_per_token_scales(heads, vocab, cap):
    generator = torch.Generator(device="cuda").manual_seed(77)
    shape = (2, 7, *heads)
    logits = 3 * torch.randn(
        (*shape, vocab), dtype=torch.bfloat16, device="cuda", generator=generator
    )
    labels = torch.randint(vocab, shape, device="cuda", generator=generator)
    labels[0, -1] = -100
    scales = torch.rand(shape, device="cuda", generator=generator) / 17
    scales[1, 0] = 0.0
    loss, grad, _, _ = _native_ce_oracle(logits, labels, scales, cap)

    assert cuda_ce_supported(logits, labels, scales)
    pointer = logits.data_ptr()
    actual_loss = cuda_ce(logits, labels, scales, cap)
    assert logits.data_ptr() == pointer
    torch.testing.assert_close(actual_loss, loss, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(logits, grad, rtol=8e-3, atol=1e-7)
    assert logits[0, -1].count_nonzero() == 0
    assert logits[1, 0].count_nonzero() == 0


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires CUDA thread-block clusters",
)
@pytest.mark.parametrize("vocab", [513, 128256])
@pytest.mark.parametrize(
    "output_stats,grad_stats",
    [(True, False), (False, True), (True, None)],
    ids=["output", "gradient", "legacy-both"],
)
def test_cuda_ce_observed_stats_directions(
    monkeypatch, vocab, output_stats, grad_stats
):
    cap = 30.0
    generator = torch.Generator(device="cuda").manual_seed(7)
    raw = torch.randn(
        2, 7, vocab, dtype=torch.bfloat16, device="cuda", generator=generator
    )
    labels = torch.randint(vocab, (2, 7), device="cuda", generator=generator)
    labels[:, -1] = -100
    scales = torch.tensor([0.11, 0.025], device="cuda")
    public = apply_softcap(raw, cap).requires_grad_()
    native_loss = F.cross_entropy(
        public.flatten(0, 1).float(), labels.flatten(), reduction="none"
    ).view_as(labels)
    (native_grad,) = torch.autograd.grad(
        native_loss, public, scales[:, None].expand_as(labels)
    )
    plain_dlogits = raw.clone()
    plain_loss = cuda_ce(plain_dlogits, labels, scales, cap)
    native_observe = torch.ops.torchtitan.cuda_ce_consume_observed
    value_shapes = []
    native_ids = None

    def observe(*args):
        nonlocal native_ids
        losses, ids, values = native_observe(*args)
        if losses is not None:
            value_shapes.append(None if values is None else values.shape)
            native_ids = ids
        return losses, ids, values

    monkeypatch.setattr(torch.ops.torchtitan, "cuda_ce_consume_observed", observe)
    logits = raw.clone()
    cache = {}
    request = {} if grad_stats is None else {"grad_stats": grad_stats}
    result = cuda_ce_observed(
        logits,
        labels,
        scales,
        cap,
        main_rows=1,
        topk=20,
        stats=output_stats,
        softcap_cache=cache,
        **request,
    )
    assert result is not None
    losses, ids, output, grad_output = result
    expect_grad = output_stats if grad_stats is None else grad_stats
    assert value_shapes == [(int(output_stats) + int(expect_grad), 13)]
    assert (output is not None) == output_stats
    assert (grad_output is not None) == expect_grad
    if vocab == 513:
        assert bool(cache) == output_stats
    assert torch.equal(losses.view(torch.int32), plain_loss.view(torch.int32))
    assert torch.equal(logits.view(torch.int16), plain_dlogits.view(torch.int16))
    assert logits[:, -1].count_nonzero() == 0
    torch.testing.assert_close(ids, public.detach().topk(20, dim=-1).indices[:1])
    if (
        vocab == 128256
        and torch.version.git_version == _TOPK_TORCH_REVISION
        and torch.cuda.get_device_capability(logits.device) == (9, 0)
    ):
        assert native_ids is not None and ids is native_ids

    if grad_stats is not None:
        both = cuda_ce_observed(
            raw.clone(), labels, scales, cap, main_rows=1, topk=20, stats=True
        )
        assert both is not None
        for selected, reference in zip(result[2:], both[2:]):
            if selected is not None:
                torch.testing.assert_close(selected, reference)

    # Use the stock BF16 tensor reductions on all rows, including ignored ones.
    for stats, reference in ((output, public.detach()), (grad_output, native_grad)):
        if stats is not None:
            expected = torch.stack(
                (
                    reference.min(),
                    reference.max(),
                    reference.abs().max(),
                    reference.mean(),
                    reference.abs().mean(),
                )
            ).float()
            torch.testing.assert_close(stats[:5], expected, rtol=0.01, atol=1e-8)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires CUDA thread-block clusters",
)
@pytest.mark.parametrize(
    "vocab,cap",
    [(513, 0.0), (513, 30.0), (128256, 0.0), (128256, 30.0)],
    ids=["generic-no-cap", "generic-cap30", "ordered-no-cap", "ordered-cap30"],
)
@pytest.mark.parametrize("observed", [False, True], ids=["plain", "observed"])
def test_cuda_ce_ignored_nonfinite_matches_native_gradient(vocab, cap, observed):
    device = torch.device("cuda")
    raw, labels, scales = _ignored_nonfinite_fixture(vocab, device)
    reference_loss, reference_gradient, reference_public_gradient, _ = (
        _native_ce_oracle(raw, labels, scales, cap)
    )

    assert torch.isfinite(reference_loss).all()
    assert torch.isfinite(reference_public_gradient[0, 1]).all()
    if cap == 0.0:
        assert not torch.isfinite(reference_public_gradient[0, 2]).all()
        assert not torch.isfinite(reference_public_gradient[0, 3]).all()
        assert not torch.isfinite(reference_public_gradient[0, 4]).all()
    else:
        assert torch.isfinite(reference_public_gradient[0, 1:4]).all()
        assert not torch.isfinite(reference_public_gradient[0, 4]).all()

    logits = raw.clone()
    if observed:
        result = cuda_ce_observed(
            logits, labels, scales, cap, stats=False, grad_stats=True
        )
        assert result is not None
        actual_loss, _, _, grad_stats = result
        assert grad_stats is not None
        expected_finite_ratio = torch.isfinite(reference_public_gradient).float().mean()
        torch.testing.assert_close(
            grad_stats[10], expected_finite_ratio, rtol=0, atol=1e-7
        )
        assert torch.isnan(grad_stats[:3]).all()
    else:
        actual_loss = cuda_ce(logits, labels, scales, cap)

    torch.testing.assert_close(actual_loss, reference_loss, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(
        logits, reference_gradient, rtol=1e-3, atol=1e-5, equal_nan=True
    )
    assert torch.isfinite(logits[0, 0]).all()
    assert not torch.isfinite(logits[0, 4]).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires CUDA thread-block clusters",
)
def test_cuda_ce_ordered_observed_staged_scores_include_ignored_rows():
    vocab, cap = 128256, 30.0
    raw, labels, scales = _ignored_nonfinite_fixture(vocab, "cuda")
    reference_loss, reference_gradient, reference_public_gradient, reference_public = (
        _native_ce_oracle(raw, labels, scales, cap)
    )

    logits = raw.clone()
    result = cuda_ce_observed(
        logits,
        labels,
        scales,
        cap,
        stats=True,
        grad_stats=True,
    )
    assert result is not None
    actual_loss, ids, output_stats, grad_stats = result
    assert ids is None
    assert output_stats is not None and grad_stats is not None
    torch.testing.assert_close(actual_loss, reference_loss, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(
        logits, reference_gradient, rtol=1e-3, atol=1e-5, equal_nan=True
    )
    expected_output_finite_ratio = torch.isfinite(reference_public).float().mean()
    expected_gradient_finite_ratio = (
        torch.isfinite(reference_public_gradient).float().mean()
    )
    torch.testing.assert_close(
        output_stats[10], expected_output_finite_ratio, rtol=0, atol=1e-7
    )
    torch.testing.assert_close(
        grad_stats[10], expected_gradient_finite_ratio, rtol=0, atol=1e-7
    )
    assert torch.isnan(grad_stats[:3]).all()
    assert torch.isnan(output_stats[:3]).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires CUDA thread-block clusters",
)
@pytest.mark.parametrize("vocab,cap", [(513, 0.0), (128256, 30.0)])
def test_cuda_ce_observed_topk_uses_main_head_with_native_tie_order(
    monkeypatch, vocab, cap
):
    generator = torch.Generator(device="cuda").manual_seed(18)
    raw = torch.randint(0, 5, (2, 5, 3, vocab), device="cuda", generator=generator)
    raw = raw.to(torch.bfloat16)
    labels = torch.randint(vocab, raw.shape[:-1], device="cuda", generator=generator)
    labels[0, -1, 0] = -100
    scales = torch.rand(labels.shape, device="cuda", generator=generator) / 17
    expected_ids = apply_softcap(raw, cap).select(-2, 0).topk(20, dim=-1).indices
    plain_dlogits = raw.clone()
    plain_loss = cuda_ce(plain_dlogits, labels, scales, cap)
    native_observe = torch.ops.torchtitan.cuda_ce_consume_observed
    fused_ids = None

    def observe(*args):
        nonlocal fused_ids
        losses, fused_ids, stats = native_observe(*args)
        return losses, fused_ids, stats

    monkeypatch.setattr(torch.ops.torchtitan, "cuda_ce_consume_observed", observe)
    logits = raw.clone()
    result = cuda_ce_observed(logits, labels, scales, cap, topk=20)
    assert result is not None
    losses, ids, _, _ = result
    torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(losses, plain_loss, rtol=0, atol=0)
    torch.testing.assert_close(logits, plain_dlogits, rtol=0, atol=0)
    if (
        vocab == 128256
        and torch.version.git_version == _TOPK_TORCH_REVISION
        and torch.cuda.get_device_capability(logits.device) == (9, 0)
    ):
        assert ids is fused_ids


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="requires CUDA SM90 modelling statistics",
)
def test_cuda_ce_modelling_stats_exposes_wide_pooling_numerators():
    raw = torch.zeros((2, 6, 3, 7), device="cuda", dtype=torch.bfloat16)
    raw[0, 0, 0, :3] = torch.tensor([2048, -16, 3], device="cuda")
    raw[0, 1, 0, 0] = -4
    x = raw.double()
    expected = torch.stack(
        (
            x.sum(),
            x.abs().sum(),
            x.norm(dim=-1).sum(),
            (x == 0).sum(),
            x.isfinite().sum(),
            (x.abs() > 1000).sum(),
            (x.abs() > 100 * x.abs().mean()).sum(),
        )
    )
    slots = [3, 4, 6, 9, 10, 11, 12]
    standalone = bf16_modelling_stats(raw, raw_stats=True)
    torch.testing.assert_close(standalone[slots], expected)
    labels = torch.zeros(raw.shape[:-1], device="cuda", dtype=torch.long)
    scales = torch.full_like(labels, 0.2, dtype=torch.float32)
    dlogits = raw.clone()
    observed = cuda_ce_observed(
        dlogits, labels, scales, 0.0, stats=True, raw_stats=True
    )
    assert observed is not None
    _, _, output_stats, grad_stats = observed
    torch.testing.assert_close(output_stats, standalone)
    torch.testing.assert_close(
        grad_stats, bf16_modelling_stats(dlogits, raw_stats=True)
    )

    nonfinite = raw.new_tensor([[float("inf")]])
    assert bf16_modelling_stats(nonfinite, raw_stats=True)[7].isnan()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires CUDA thread-block clusters",
)
def test_chunked_cuda_ce_ignored_nonfinite_matches_head_gradients():
    from tests.utils import make_loss_metadata
    from torchtitan.components.loss import ChunkedCELoss
    from torchtitan.models.common.embeddings.token_debeddings import Unembedding

    device = torch.device("cuda")
    config = Unembedding.Config(in_features=4, out_features=513)
    reference_head = config.build().to(device=device, dtype=torch.bfloat16)
    optimized_head = config.build().to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        reference_head.weight.zero_()
        reference_head.weight[3, 0] = 3e38
        optimized_head.load_state_dict(reference_head.state_dict())

    hidden = torch.tensor(
        [[[0.0, 0.0, 0.0, 0.0]], [[2.0, 0.0, 0.0, 0.0]]],
        device=device,
        dtype=torch.bfloat16,
    )
    labels = torch.tensor([[2], [-100]], device=device)
    public = reference_head(hidden)
    assert torch.isfinite(reference_head.weight).all()
    assert torch.isinf(public[1, 0, 3])
    assert torch.isfinite(public[0]).all()

    reference_loss_fn = ChunkedCELoss.Config(num_chunks=1).build()
    optimized_loss_fn = ChunkedCELoss.Config(
        num_chunks=1, use_cuda_ce=True, cuda_ce_direct_dw=False
    ).build()
    reference_loss_fn.set_lm_head(reference_head)
    optimized_loss_fn.set_lm_head(optimized_head)

    reference_hidden = hidden.clone().requires_grad_()
    optimized_hidden = hidden.clone().requires_grad_()
    metadata = make_loss_metadata(labels)
    reference_loss = reference_loss_fn(
        reference_hidden, labels, batch_metadata=metadata
    )
    optimized_loss = optimized_loss_fn(
        optimized_hidden, labels, batch_metadata=metadata
    )
    assert optimized_loss_fn._cuda_ce_logged
    assert not optimized_loss_fn._cuda_ce_fallback_logged
    reference_loss.backward()
    optimized_loss.backward()

    torch.testing.assert_close(optimized_loss, reference_loss, rtol=2e-6, atol=2e-6)
    assert not torch.isfinite(reference_hidden.grad[1]).all()
    assert not torch.isfinite(reference_head.weight.grad).all()
    hidden_gradient_matches = torch.allclose(
        optimized_hidden.grad,
        reference_hidden.grad,
        rtol=1e-3,
        atol=1e-5,
        equal_nan=True,
    )
    weight_gradient_matches = torch.allclose(
        optimized_head.weight.grad,
        reference_head.weight.grad,
        rtol=1e-3,
        atol=1e-5,
        equal_nan=True,
    )
    assert hidden_gradient_matches and weight_gradient_matches, (
        f"dH matches={hidden_gradient_matches}, dW matches={weight_gradient_matches}"
    )
    assert not torch.isfinite(optimized_hidden.grad[1]).all()
    assert not torch.isfinite(optimized_head.weight.grad).all()


def _cuda_ce_tp_nonfinite_worker(rank, rendezvous):
    from unittest.mock import patch

    from torch.distributed.device_mesh import init_device_mesh

    from torchtitan.ops import cuda_ce as cuda_ce_ops

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("tp",))
        global_vocab = 515
        token_shape = (2, 3, 2)
        generator = torch.Generator().manual_seed(751)
        full_logits = torch.randn((*token_shape, global_vocab), generator=generator).to(
            device="cuda", dtype=torch.bfloat16
        )
        full_logits[1, 0, 0, -1] = float("nan")
        labels = torch.randint(global_vocab, token_shape, generator=generator).to(
            "cuda"
        )
        labels[1, 0, 0] = -100
        scales = torch.rand(token_shape, generator=generator).to("cuda") / 17

        local_width = (global_vocab + 1) // 2
        vocab_start = rank * local_width
        vocab_end = min(vocab_start + local_width, global_vocab)
        for cap in (0.0, 30.0):
            reference_loss, reference_gradient, _, _ = _native_ce_oracle(
                full_logits, labels, scales, cap
            )
            local_logits = full_logits[..., vocab_start:vocab_end].contiguous()
            with patch.object(
                cuda_ce_ops, "_reduce_tp_rows", wraps=cuda_ce_ops._reduce_tp_rows
            ) as reductions:
                actual_loss = cuda_ce_tp(
                    local_logits,
                    labels,
                    scales,
                    cap,
                    vocab_start=vocab_start,
                    global_vocab=global_vocab,
                    group=(mesh, 0),
                )
            assert [call.args[1] for call in reductions.call_args_list] == [
                "MAX",
                "SUM",
                "SUM",
                "MAX",
                "SUM",
                "SUM",
            ]
            assert all(
                call.args[0].shape == (6, 1) for call in reductions.call_args_list
            )

            torch.testing.assert_close(
                actual_loss, reference_loss, rtol=2e-6, atol=2e-6
            )
            torch.testing.assert_close(
                local_logits,
                reference_gradient[..., vocab_start:vocab_end],
                rtol=1e-3,
                atol=1e-5,
                equal_nan=True,
            )
            assert not torch.isfinite(local_logits[1, 0, 0]).all()
            assert torch.isfinite(local_logits[1, 0, 1]).all()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2
    or torch.cuda.get_device_capability(0)[0] < 9
    or torch.cuda.get_device_capability(1)[0] < 9,
    reason="requires two CUDA thread-block-cluster GPUs",
)
def test_cuda_ce_tp2_uneven_vocab_propagates_nonfinite_across_shards(tmp_path):
    torch.multiprocessing.spawn(
        _cuda_ce_tp_nonfinite_worker,
        args=(f"file://{tmp_path / 'tp-store'}",),
        nprocs=2,
        join=True,
    )
