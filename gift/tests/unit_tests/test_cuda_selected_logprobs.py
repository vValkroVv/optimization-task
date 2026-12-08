import pytest
import torch
import torch.nn.functional as F

from torchtitan.ops.cuda_ce import (
    cuda_ce_fp32,
    cuda_ce_fp32_supported,
    cuda_selected_logprobs,
    cuda_selected_logprobs_supported,
    prepare_cuda_ce,
)


requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="CUDA selected logprobs and consuming CE require SM90 or newer",
)


def test_cuda_scoring_supports_only_local_cuda_inputs():
    logits = torch.zeros(2, 3, 5)
    labels = torch.zeros(2, 3, dtype=torch.int64)
    scales = torch.ones_like(labels, dtype=torch.float32)
    assert not cuda_selected_logprobs_supported(logits, labels)
    assert not cuda_ce_fp32_supported(logits, labels, scales)


@requires_sm90
@pytest.mark.parametrize(
    ("dtype", "vocab"), [(torch.bfloat16, 1027), (torch.float32, 128257)]
)
def test_cuda_selected_logprobs_match_post_softcap_reference(dtype, vocab):
    generator = torch.Generator(device="cuda").manual_seed(19)
    raw = torch.randn(2, 3, vocab, device="cuda", generator=generator) * 15
    logits = (30 * (raw / 30).tanh()).to(dtype)
    logits[0, 0].zero_()
    logits[0, 1, ::3] = -torch.inf
    logits[1, 0].fill_(1000.0)
    logits[1, 0, -1] = 1008.0
    logits[1, 2] = torch.nan
    logits.requires_grad_()
    labels = torch.tensor([[vocab - 1, 1, -100], [vocab - 1, 17, -100]], device="cuda")
    upstream = (
        torch.tensor([[-0.8, 0.0, 1.2], [2.4, -0.5, 0.7]], device="cuda")
        .T.contiguous()
        .T
    )
    assert cuda_selected_logprobs_supported(logits, labels)

    scores, entropy = cuda_selected_logprobs(logits, labels, compute_entropy=True)
    assert entropy is not None
    assert scores.requires_grad and not entropy.requires_grad
    assert scores.dtype == entropy.dtype == torch.float32
    assert scores.shape == entropy.shape == labels.shape
    scores_with_entropy_off, no_entropy = cuda_selected_logprobs(logits, labels)
    assert no_entropy is None
    torch.testing.assert_close(scores, scores_with_entropy_off, rtol=0, atol=0)

    ref_logits = logits.detach().float().requires_grad_()
    ref_scores = -F.cross_entropy(
        ref_logits.flatten(0, 1), labels.flatten(), reduction="none"
    ).view_as(labels)
    ref_entropy = torch.special.entr(ref_logits.detach().softmax(dim=-1)).sum(dim=-1)
    (ref_grad,) = torch.autograd.grad(ref_scores, ref_logits, upstream)
    (actual_grad,) = torch.autograd.grad(scores, logits, upstream)
    torch.testing.assert_close(scores, ref_scores, rtol=3e-6, atol=3e-6)
    torch.testing.assert_close(
        entropy, ref_entropy, rtol=3e-6, atol=3e-6, equal_nan=True
    )
    torch.testing.assert_close(
        actual_grad,
        ref_grad.to(dtype),
        rtol=8e-3 if dtype == torch.bfloat16 else 1e-5,
        atol=1e-6,
        equal_nan=True,
    )


@requires_sm90
@pytest.mark.parametrize("compute_entropy", [False, True])
def test_cuda_selected_logprobs_ignored_nonfinite_matches_native(compute_entropy):
    logits = torch.tensor(
        [
            [
                [0.0, -torch.inf],
                [torch.nan, 0.0],
                [-torch.inf, -torch.inf],
                [0.0, torch.inf],
            ]
        ],
        device="cuda",
        requires_grad=True,
    )
    labels = torch.full((1, 4), -100, device="cuda")
    upstream = torch.tensor([[-2.0, 0.0, 1.0, -0.5]], device="cuda")
    ref_scores = -F.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), reduction="none"
    ).view_as(labels)
    (ref_grad,) = torch.autograd.grad(ref_scores, logits, upstream)
    scores, entropy = cuda_selected_logprobs(
        logits, labels, compute_entropy=compute_entropy
    )
    (grad,) = torch.autograd.grad(scores, logits, upstream)
    assert (entropy is not None) == compute_entropy
    torch.testing.assert_close(scores, ref_scores)
    torch.testing.assert_close(grad, ref_grad, equal_nan=True)


@requires_sm90
def test_cuda_selected_logprobs_compiled_autograd_and_empty_rows():
    prepare_cuda_ce()

    @torch.compile(backend="aot_eager", fullgraph=True)
    def score(logits, labels):
        return cuda_selected_logprobs(logits, labels, compute_entropy=True)

    logits = torch.randn((1, 3, 7), device="cuda", requires_grad=True)
    labels = torch.tensor([[0, -100, 4]], device="cuda")
    scores, entropy = score(logits, labels)
    ref_scores, ref_entropy = cuda_selected_logprobs(
        logits, labels, compute_entropy=True
    )
    assert entropy is not None and not entropy.requires_grad
    torch.testing.assert_close(scores, ref_scores)
    torch.testing.assert_close(entropy, ref_entropy)
    torch.testing.assert_close(
        torch.autograd.grad(scores.sum(), logits)[0],
        torch.autograd.grad(ref_scores.sum(), logits)[0],
    )

    empty_logits = logits[:, :0].detach().requires_grad_()
    empty_scores, empty_entropy = cuda_selected_logprobs(
        empty_logits, labels[:, :0], compute_entropy=True
    )
    assert empty_scores.shape == empty_entropy.shape == (1, 0)
    assert torch.autograd.grad(empty_scores.sum(), empty_logits)[0].shape == (1, 0, 7)


@requires_sm90
@pytest.mark.parametrize("token_shape", [(2, 3), (2, 3, 2)])
def test_cuda_ce_fp32_consumes_post_softcap_logits(token_shape):
    vocab = 521
    generator = torch.Generator(device="cuda").manual_seed(20)
    raw = torch.randn((*token_shape, vocab), device="cuda", generator=generator)
    scales = torch.linspace(-1, 2, raw.numel() // vocab, device="cuda").reshape(
        token_shape
    )
    labels = torch.randint(vocab, token_shape, device="cuda", generator=generator)
    labels.flatten()[1] = -100
    raw = (raw * 20).requires_grad_()
    ref_public = 30 * (raw / 30).tanh()
    ref_losses = F.cross_entropy(
        ref_public.view(-1, vocab), labels.flatten(), reduction="none"
    ).view_as(labels)
    (ref_grad,) = torch.autograd.grad((ref_losses * scales).sum(), raw)

    public = 30 * (raw / 30).tanh()
    storage = public.detach()
    assert cuda_ce_fp32_supported(public, labels, scales)
    assert not cuda_ce_fp32_supported(public, labels, scales.double())
    assert not cuda_ce_fp32_supported(
        public.transpose(0, 1), labels.transpose(0, 1), scales
    )
    initial_version = storage._version
    losses = cuda_ce_fp32(storage, labels, scales)
    assert storage._version == initial_version + 1
    (actual_grad,) = torch.autograd.grad(public, raw, storage)
    torch.testing.assert_close(losses, ref_losses, rtol=3e-6, atol=3e-6)
    torch.testing.assert_close(actual_grad, ref_grad, rtol=1e-5, atol=1e-6)


@requires_sm90
def test_cuda_ce_fp32_ignored_nonfinite_matches_native():
    logits = torch.tensor(
        [
            [
                [0.0, -torch.inf],
                [torch.nan, 0.0],
                [-torch.inf, -torch.inf],
                [0.0, torch.inf],
            ]
        ],
        device="cuda",
        requires_grad=True,
    )
    labels = torch.full((1, 4), -100, device="cuda")
    scales = torch.ones((1, 4), device="cuda")
    ref_scores = F.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), reduction="none"
    )
    (ref_grad,) = torch.autograd.grad(ref_scores.sum(), logits)
    storage = logits.detach().clone()
    torch.testing.assert_close(
        cuda_ce_fp32(storage, labels, scales), ref_scores.view_as(labels)
    )
    torch.testing.assert_close(storage, ref_grad, equal_nan=True)
