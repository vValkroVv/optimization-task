"""Verify claimed hook boundaries through actual loss calls on the H100 image."""

import argparse
import json

import torch

from torchtitan.components.loss import ChunkedCELoss
from torchtitan.models.common.embeddings.token_debeddings import Unembedding
from torchtitan.models.common.regularization import apply_softcap


def run(enabled, cap, observer):
    head = Unembedding.Config(in_features=2, out_features=2, logit_softcap=cap).build()
    head = head.to("cuda", torch.bfloat16)
    with torch.no_grad():
        head.weight.copy_(torch.eye(2, device="cuda"))
    hidden = torch.tensor([[[4., 0.], [3., 1.]]], device="cuda", dtype=torch.bfloat16, requires_grad=True)
    label = torch.tensor([[1, 0]], device="cuda")
    loss_fn = ChunkedCELoss(ChunkedCELoss.Config(num_chunks=2, use_cuda_ce=enabled))
    loss_fn.set_lm_head(head)
    events = []
    observed = []

    def changes_raw(module, args, kwargs):
        events.append("pre")
        return args, {**kwargs, "raw_logits": False}

    def saves_output(module, args, logits):
        events.append("output")
        observed.append(logits.detach())

    def sees_gradient(module, grad_input, grad_output):
        events.append("backward")
        observed.append(grad_output[0].detach())

    def installs_output(module, args):
        events.append("pre")
        if not module._forward_hooks:
            module.register_forward_hook(saves_output)

    if observer == "raw":
        head.register_forward_pre_hook(changes_raw, with_kwargs=True)
    elif observer == "output-backward":
        head.register_forward_hook(saves_output)
        head.register_full_backward_hook(sees_gradient)
    elif observer == "dynamic":
        head.register_forward_pre_hook(installs_output)

    value = loss_fn(hidden, label)
    value.backward()
    return {
        "loss": float(value.detach()), "dhidden": hidden.grad.tolist(), "dw": head.weight.grad.tolist(),
        "events": events, "observed": [tensor.tolist() for tensor in observed],
        "cuda_ce": loss_fn._cuda_ce_logged,
    }


def main(expect_old):
    results = {}
    for cap, observer in ((2., "raw"), (2., "output-backward"), (0., "dynamic"), (0., "none"), (2., "none")):
        baseline = run(False, cap, observer)
        candidate = run(True, cap, observer)
        results[f"{cap}:{observer}"] = {"reference": baseline, "candidate": candidate}
        if observer == "none":
            assert candidate["cuda_ce"]
            assert candidate["loss"] == baseline["loss"]
        elif expect_old and observer in ("raw", "dynamic"):
            assert candidate["cuda_ce"]
            assert (
                candidate["loss"] != baseline["loss"]
                or candidate["observed"] != baseline["observed"]
            )
        else:
            assert candidate == baseline, (cap, observer, baseline, candidate)
    values = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    compiled_softcap = torch.compile(apply_softcap, fullgraph=True)
    for cap in (2., 30.):
        ref = apply_softcap(values, cap)
        got = compiled_softcap(values, cap)
        finite = values.isfinite()
        mismatches = int(((ref.view(torch.int16) != got.view(torch.int16)) & finite).sum())
        results[f"{cap}:softcap"] = {"finite_values": int(finite.sum()), "bit_differences": mismatches}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-old", action="store_true")
    main(parser.parse_args().expect_old)
