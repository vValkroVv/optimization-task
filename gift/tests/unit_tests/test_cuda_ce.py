import pytest
import torch
import torch.nn.functional as F

from torchtitan.models.common.regularization import apply_softcap
from torchtitan.ops.cuda_ce import cuda_ce, cuda_ce_supported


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
