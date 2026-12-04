import pytest
import torch
from torch.utils.checkpoint import checkpoint

from torchtitan.models.common.attention.softmax.kernels import FlashVarlenAttention3
from torchtitan.models.common.attention.varlen_meta import (
    create_varlen_metadata_for_document,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA3 requires CUDA")
def test_fa3_packed_softcap_compile_checkpoint():
    torch.manual_seed(42)
    positions = torch.arange(64, device="cuda").repeat(1, 2)
    metadata = create_varlen_metadata_for_document(positions)
    kernel = FlashVarlenAttention3.Config(softcap=2.0).build()
    values = [
        torch.randn(1, 128, 4, d, device="cuda", dtype=torch.bfloat16)
        for d in (192, 192, 128)
    ]
    grad = torch.randn_like(values[2])

    def forward(q, k, v):
        return kernel(q, k, v, attention_masks=metadata)

    def recompute(q, k, v):
        return checkpoint(forward, q, k, v, use_reentrant=False)

    def run(fn):
        inputs = [x.clone().requires_grad_() for x in values]
        output = fn(*inputs)
        grads = torch.autograd.grad(output, inputs, grad)
        return output, grads

    eager, eager_grads = run(forward)
    compiled, compiled_grads = run(torch.compile(recompute, fullgraph=True))
    torch.testing.assert_close(compiled, eager, atol=0.015, rtol=0.01)
    for actual, expected in zip(compiled_grads, eager_grads):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.02)

    changed = [x.clone() for x in values]
    for x in changed:
        x[:, :64].mul_(3)
    isolated = forward(*changed)
    torch.testing.assert_close(isolated[:, 64:], eager[:, 64:], atol=0, rtol=0)

    references = []
    for start in (0, 64):
        q, k, v = [x[:, start : start + 64].float().transpose(1, 2) for x in values]
        logits = q @ k.transpose(-2, -1) / 192**0.5
        logits = 2 * torch.tanh(logits / 2)
        causal = torch.ones(64, 64, device="cuda", dtype=torch.bool).tril()
        probabilities = logits.masked_fill(~causal, -torch.inf).softmax(-1)
        references.append((probabilities @ v).transpose(1, 2))
    torch.testing.assert_close(
        eager.float(), torch.cat(references, dim=1), atol=0.015, rtol=0.01
    )
