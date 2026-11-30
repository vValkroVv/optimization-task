"""Compare the isolated cuda-13 CE with PyTorch autograd."""

import torch
from torch.nn.functional import cross_entropy

from fused import Launcher


VOCAB = 128256
IGNORE = -100
ROWS_PER_HEAD = 5


def inputs(heads, device):
    generator = torch.Generator(device=device).manual_seed(2048)
    logits = torch.randn(
        (heads * ROWS_PER_HEAD, VOCAB),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ).to(torch.bfloat16)
    # Probe both saturation signs and a nonzero gradient at the final column.
    logits[0::ROWS_PER_HEAD, -1] = 512.0
    logits[1::ROWS_PER_HEAD, -2] = 60.0
    logits[1::ROWS_PER_HEAD, -1] = 20.0
    logits[2::ROWS_PER_HEAD, -1] = -512.0
    # Padded entries would gain probability if softcap mapped them to -cap.
    logits[3::ROWS_PER_HEAD].fill_(-60.0)
    logits[3::ROWS_PER_HEAD, -1] = -40.0
    targets = torch.tensor(
        [0, VOCAB - 1, VOCAB - 1, VOCAB - 1, IGNORE] * heads,
        device=device,
        dtype=torch.int64,
    )
    scales = torch.tensor([0.7, 0.13, 1.3][:heads], device=device, dtype=torch.float32)
    return logits, targets, scales


def reference(logits, targets, scales, cap):
    raw_logits = logits.detach().requires_grad_()
    ce_logits = raw_logits
    if cap:
        ce_logits = (cap * torch.tanh(raw_logits.float() / cap)).to(raw_logits.dtype)
    losses = cross_entropy(
        ce_logits.float(), targets, ignore_index=IGNORE, reduction="none"
    )
    (grad,) = torch.autograd.grad(
        losses, raw_logits, grad_outputs=scales.repeat_interleave(ROWS_PER_HEAD)
    )
    return losses.detach(), grad


def check(cap, heads):
    logits, targets, scales = inputs(heads, "cuda")
    expected_losses, expected_grad = reference(logits, targets, scales, cap)
    working = logits.clone()
    losses = torch.full(
        targets.shape, torch.nan, device=logits.device, dtype=torch.float32
    )
    launch = Launcher("cuda-13", cap=cap) if cap else Launcher("cuda-13")
    launch(working, targets, losses, scales)

    assert torch.isfinite(losses).all()
    assert torch.isfinite(working).all()
    ignored = targets == IGNORE
    assert (losses[ignored] == 0).all()
    assert (working[ignored] == 0).all()
    if cap:
        assert (working[0::ROWS_PER_HEAD, -1] == 0).all()
        assert (working[2::ROWS_PER_HEAD, -1] == 0).all()

    torch.testing.assert_close(losses, expected_losses, rtol=1e-6, atol=5e-5)
    # PyTorch rounds the incoming softcap gradient to BF16 at the cast boundary.
    torch.testing.assert_close(
        working.float(), expected_grad.float(), rtol=0.015, atol=2e-8
    )
    loss_error = (losses - expected_losses).abs().max().item()
    grad_error = (working.float() - expected_grad.float()).abs().max().item()
    print(
        f"cuda-13 cap={cap:g} heads={heads} loss_max_abs={loss_error:.3g} "
        f"dz_max_abs={grad_error:.3g}",
        flush=True,
    )


if __name__ == "__main__":
    check(cap=30.0, heads=1)
    check(cap=30.0, heads=3)
    check(cap=0.0, heads=2)
