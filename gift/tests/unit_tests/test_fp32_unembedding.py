import pytest
import torch
import torch.nn.functional as F

from torchtitan.models.common.embeddings.token_debeddings import Unembedding


@pytest.mark.parametrize(
    "bias,cap,raw_logits",
    [(False, 0.0, False), (True, 30.0, False), (True, 30.0, True)],
)
def test_fp32_unembedding_forward_and_gradients(bias, cap, raw_logits):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        config = Unembedding.Config(
            in_features=8,
            out_features=16,
            bias=bias,
            logit_softcap=cap,
            output_in_fp32=True,
        )
        head = config.build().bfloat16()
        hidden = torch.randn(2, 6, 8, dtype=torch.bfloat16)
        hidden = hidden[:, ::2, :].requires_grad_()
        grad = torch.randn(2, 3, 16, dtype=torch.float32)

    operands = (hidden, *head.parameters())
    refs = tuple(t.detach().float().requires_grad_() for t in operands)
    expected = F.linear(*refs)
    if cap and not raw_logits:
        expected = cap * torch.tanh(expected / cap)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = head(hidden, raw_logits=raw_logits)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    actual_grads = torch.autograd.grad(actual, operands, grad)
    expected_grads = torch.autograd.grad(expected, refs, grad)
    for operand, actual_grad, expected_grad in zip(
        operands, actual_grads, expected_grads, strict=True
    ):
        torch.testing.assert_close(
            actual_grad, expected_grad.to(operand.dtype), rtol=0, atol=0
        )


def test_default_unembedding_uses_ambient_autocast():
    head = Unembedding.Config(in_features=2, out_features=3, bias=True).build()
    hidden = torch.ones(4, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = head(hidden)
        expected = F.linear(hidden, head.weight, head.bias)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
