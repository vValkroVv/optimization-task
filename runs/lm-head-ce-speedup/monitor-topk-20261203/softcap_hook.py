"""Reproduce the observed raw_logits pre-hook contract on the target CUDA image."""
import json

import torch

from torchtitan.components import loss as loss_module
from torchtitan.models.common.embeddings.token_debeddings import Unembedding


def run(enabled, change_raw, protect=False):
    head = Unembedding.Config(in_features=2, out_features=2, logit_softcap=2.).build()
    head = head.to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        head.weight.copy_(torch.eye(2, device="cuda"))
    hidden = torch.tensor([[[4., 0.]]], device="cuda", dtype=torch.bfloat16, requires_grad=True)
    label = torch.tensor([[1]], device="cuda")
    loss_fn = loss_module.ChunkedCELoss(loss_module.ChunkedCELoss.Config(num_chunks=1, use_cuda_ce=enabled))
    loss_fn.set_lm_head(head)
    hook = None
    original = loss_module._head_exposes_logits

    def override_raw(module, args, kwargs):
        return args, {**kwargs, "raw_logits": False}

    if change_raw:
        hook = head.register_forward_pre_hook(override_raw, with_kwargs=True)
    try:
        if protect:
            # Model this single test's unknown pre-hook rejection. No library patch.
            loss_module._head_exposes_logits = lambda head: bool(head._forward_pre_hooks) or original(head)
        loss = loss_fn(hidden, label)
        loss.backward()
        return {
            "loss": float(loss.detach()),
            "dh": hidden.grad.tolist(),
            "dw": head.weight.grad.tolist(),
            "cuda_ce_active": loss_fn._cuda_ce_logged,
        }
    finally:
        if hook is not None:
            hook.remove()
        loss_module._head_exposes_logits = original


baseline = run(False, True)
normal = run(True, False)
incorrect = run(True, True)
protected = run(True, True, True)
result = {"baseline": baseline, "normal": normal, "bug": incorrect, "protected": protected}
print(json.dumps(result, indent=2))
assert protected == baseline, result
assert abs(normal["loss"] - baseline["loss"]) < 1e-5, result
assert abs(incorrect["loss"] - baseline["loss"]) > 0.1, result
