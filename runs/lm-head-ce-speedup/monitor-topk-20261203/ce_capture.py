"""Bounded C8 ready-logits accuracy-capture probe for the CUDA CE comparison.

Place this file beside benchmark.py in runs/lm-head-ce-speedup and invoke it with
PYTHONPATH pointing at the integrated GIFT source. Run each arm in a fresh process.
"""

import argparse
import json
import os
from pathlib import Path

import torch

import benchmark as base


KS = (1, 5, 20)
ARMS = ("cuda-none", "compiled-native", "cuda-native", "cuda-main-native")


def top20(logits, main_only=False, batch=2):
    with torch.no_grad():
        return logits.detach()[:batch if main_only else None].topk(20, dim=-1).indices


def tied_row_check(cap, device):
    from torchtitan.models.common.regularization import apply_softcap

    raw = torch.arange(101.0, 77.0, -1.0, device=device).to(torch.bfloat16)
    raw = raw.view(1, 1, -1)
    observed = top20(apply_softcap(raw, cap))
    reference = apply_softcap(raw, cap).topk(20, dim=-1).indices
    raw_ids = top20(raw)
    post_values = apply_softcap(raw, cap)
    label = torch.zeros((1, 1), dtype=torch.long, device=device)
    return {
        "post_softcap_unique_values": int(torch.unique(post_values).numel()),
        "post_softcap_top20_ids": observed.flatten().tolist(),
        "raw_top20_ids": raw_ids.flatten().tolist(),
        "same_post_softcap_ids": bool(torch.equal(observed, reference)),
        "post_softcap_prefix_hits": prefix_hits(observed, label, 1),
        "raw_prefix_hits": prefix_hits(raw_ids, label, 1),
    }


def prefix_hits(indices, targets, batch):
    main_indices = indices[:batch]
    main_targets = targets[:batch]
    valid = main_targets != base.IGNORE
    matches = main_indices.eq(main_targets.unsqueeze(-1))
    return {
        str(k): int((matches[..., :k].any(dim=-1) & valid).sum())
        for k in KS
    }


def baseline_consumer(targets, weights, counts):
    from torchtitan.components.loss import _sum_row_normalized_losses

    ce = base.compiled_baseline_ce()
    batches = targets.size(0) // len(weights)
    target_heads = targets.chunk(len(weights))
    count_heads = counts.chunk(len(weights))

    def consume(logits, cap):
        values = logits if cap == 0 else base.compiled_softcap()(logits, cap)
        ids = top20(values)
        terms = [
            ce(head_logits, labels, row_counts)
            for head_logits, labels, row_counts in zip(
                values.chunk(len(weights)), target_heads, count_heads, strict=True
            )
        ]
        scale = 1.0 / batches
        weighted = (terms[0] * scale) + (terms[1] * scale) * weights[1]
        (gradient,) = torch.autograd.grad(weighted, logits)
        return torch.stack(terms).detach(), gradient.detach(), weighted.detach(), ids

    return consume


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--cap", type=float, choices=(0.0, 30.0), required=True)
    parser.add_argument("--part", choices=("first", "last"), default="first")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.samples < 1:
        parser.error("Warmup must be nonnegative and samples positive")
    args.model, args.batch, args.seq, args.chunks = "100b", 2, 4096, 8
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Ready-logits comparison runs on exactly one GPU")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (9, 0):
        parser.error("The comparison requires Hopper SM90")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._inductor.config.triton.cudagraphs = False
    if hasattr(torch._inductor.config.triton, "mix_order_reduction_non_strict_mode"):
        torch._inductor.config.triton.mix_order_reduction_non_strict_mode = True

    from torchtitan.models.common.regularization import apply_softcap
    from torchtitan.tools.utils import device_memory_usage

    logits, targets, weights, counts, fixture = base.ce_inputs(args, device)
    working = torch.empty_like(logits, requires_grad=True)
    cuda_consumer = base.ce_route("cuda", targets, weights, counts, args.cap)
    compiled_consumer = (
        baseline_consumer(targets, weights, counts)
        if args.arm == "compiled-native"
        else None
    )
    captured = []

    def restore():
        captured.clear()
        with torch.no_grad():
            working.copy_(logits)

    def call_with_observer():
        if compiled_consumer is not None:
            sums, gradient, weighted, ids = compiled_consumer(working, args.cap)
        else:
            ids = None
            if args.arm in ("cuda-native", "cuda-main-native"):
                with torch.no_grad():
                    observed = working.detach()
                    if args.arm == "cuda-main-native":
                        observed = observed[: args.batch]
                    if args.cap > 0:
                        observed = base.compiled_softcap()(observed, args.cap)
                    ids = top20(observed)
                    del observed
            sums, gradient, _, weighted = cuda_consumer(working)
        if ids is not None:
            captured.append(ids)
        return sums, gradient, weighted

    if args.arm == "cuda-none":
        def call():
            return cuda_consumer(working)
    else:
        call = call_with_observer

    samples = base.elapsed(
        call, device, device_memory_usage, args.warmup, args.samples,
        restore, base.noop,
    )
    restore()
    profile = base.profile_call(call, device, False)
    expected_cuda_calls = int(args.arm != "compiled-native")
    if profile["cuda_ce_calls"] != expected_cuda_calls:
        raise RuntimeError(f"Unexpected CUDA CE activation: {profile}")
    restore()
    if args.arm == "cuda-none":
        sums, gradient, _, weighted = call()
    else:
        sums, gradient, weighted = call()
    if args.arm != "compiled-native":
        gradient = gradient.clone()
    if not bool(torch.isfinite(gradient).all()) or not bool(torch.isfinite(sums).all()):
        raise RuntimeError("Nonfinite CE result")

    result = {
        "arm": args.arm,
        "cap": args.cap,
        "model": args.model,
        "batch": args.batch,
        "seq": args.seq,
        "chunks": args.chunks,
        "part": args.part,
        "shape": list(logits.shape),
        "samples": samples,
        "activation": profile,
        "fixture": fixture,
        "torch_version": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "benchmark_sha256": base.sha(Path(base.__file__)),
        "input_sha256_sample": base.sampled_digest(logits),
        "target_sha256_sample": base.sampled_digest(targets),
        "head_row_normalized_sums": sums.tolist(),
        "weighted_loss": float(weighted),
        "gradient_sha256_sample": base.sampled_digest(gradient),
        "tied_row": tied_row_check(args.cap, device),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if captured:
        ids = captured[-1]
        with torch.no_grad():
            reference = top20(apply_softcap(logits, args.cap))[: ids.size(0)]
        result["top20"] = {
            "shape": list(ids.shape),
            "indices_sha256_sample": base.sampled_digest(ids),
            "exact_index_differences": int((ids != reference).sum()),
            "prefix_hits": prefix_hits(ids, targets, args.batch),
            "reference_prefix_hits": prefix_hits(reference, targets, args.batch),
            "main_valid_targets": int(targets[:args.batch].ne(base.IGNORE).sum()),
        }
        torch.save(ids.cpu(), args.out / "top20-indices.pt")
    restore()
    reference_sums, reference_grad, _, reference_weighted = base.ce_route(
        "baseline", targets, weights, counts, args.cap
    )(working)
    result["ce_parity"] = {
        "loss": base.tensor_comparison(sums, reference_sums),
        "weighted_loss": base.tensor_comparison(weighted, reference_weighted),
        "dlogits": base.tensor_comparison(gradient, reference_grad),
    }
    result["ce_parity_pass"] = all(
        base.finite_within(metric, 5e-3 if key == "dlogits" else 1e-5)
        for key, metric in result["ce_parity"].items()
    )
    (args.out / "rank-0.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["ce_parity_pass"]:
        raise RuntimeError("CE parity exceeded the existing benchmark tolerance")
    if result.get("top20", {}).get("exact_index_differences"):
        raise RuntimeError("Top-20 IDs differ from the post-softcap BF16 reference")


if __name__ == "__main__":
    main()
