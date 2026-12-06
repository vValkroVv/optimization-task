"""Exercise the monitored CUDA CE candidate on the production H100 geometry."""

import argparse
import runpy
import statistics
from pathlib import Path

import torch


def softcap(logits, cap):
    return (cap * torch.tanh(logits.float() / cap)).to(logits.dtype)


def fixture(batch, tokens):
    torch.manual_seed(20261203)
    logits = torch.randn((2 * batch, tokens, 128256), device="cuda", dtype=torch.bfloat16)
    labels = torch.randint(logits.shape[-1], logits.shape[:2], device=logits.device)
    scales = torch.linspace(1., 0., 2 * batch, dtype=torch.float32, device=logits.device)
    row = logits[0]
    row[0].fill_(-1)
    row[0, 90043:90083] = torch.arange(80, 120, device=logits.device)
    row[1].fill_(-1)
    row[1, 4080:4096] = 4
    row[1, 16373:16404] = 4
    row[1, 128250:] = 5
    row[2].fill_(-0.0)
    row[2, 4095:4105] = 0.0
    row[3].fill_(-float("inf"))
    row[4].fill_(-2)
    row[4, 16382:16391] = float("nan")
    row[4, 90042] = float("inf")
    row[5].fill_(1)
    row[5, 8:12] = 2
    row[5, 16:23] = 3
    labels[0, :6] = torch.tensor([90050, 4083, 4097, 0, 16388, 16], device=logits.device)
    labels[1, 0] = -100
    labels[batch, 5] = -100
    return logits, labels, scales


def hits(ids, labels):
    matches = ids.eq(labels.unsqueeze(-1))
    return torch.stack(
        [(matches[..., :k].any(-1) & labels.ne(-100)).sum() for k in (1, 5, 20)]
    )


def check_lut(lut):
    numeric = torch.arange(0x007F, 0xFF81, dtype=torch.int32, device=lut.device)
    bits = numeric ^ torch.where(numeric >= 0x8000, 0x8000, 0xFFFF)
    capped_bits = lut[bits].view(torch.int16).to(torch.int32) & 0xFFFF
    capped_keys = capped_bits ^ torch.where(capped_bits >= 0x8000, 0xFFFF, 0x8000)
    assert ((capped_bits & 0x7FFF) <= 0x7F80).all().item()
    assert (capped_keys[1:] >= capped_keys[:-1]).all().item()
    all_bits = torch.arange(65536, dtype=torch.int32, device=lut.device)
    nan_inputs = (all_bits & 0x7FFF) > 0x7F80
    assert torch.isnan(lut[nan_inputs]).all().item()
    print("eager cap LUT preserves numeric radix order and all NaN keys")


def median_ready_logits(original, work, runs, samples):
    timings = {name: [] for name, _ in runs}
    for i in range(samples + 4):
        offset = i % len(runs)
        order = runs[offset:] + runs[:offset]
        for name, run in order:
            work.copy_(original)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            result = run(work)
            end.record()
            end.synchronize()
            if i >= 4:
                timings[name].append(begin.elapsed_time(end))
            del result
    return {name: statistics.median(values) for name, values in timings.items()}


def measure_total_gib(original, work, runs):
    from torchtitan.tools.utils import device_memory_usage

    totals = {}
    for name, run in runs:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        peaks = []
        for _ in range(3):
            work.copy_(original)
            torch.cuda.reset_peak_memory_stats()
            result = run(work)
            torch.cuda.synchronize()
            peaks.append(device_memory_usage(torch.cuda.memory_stats())[1])
            del result
        totals[name] = max(peaks)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--module", type=Path, required=True)
    args = parser.parse_args()
    ops = runpy.run_path(str(args.module))
    ops["prepare_cuda_ce"]()
    print(
        f"torch={torch.__version__} revision={torch.version.git_version} "
        f"device={torch.cuda.get_device_name()}"
    )
    original, labels, scales = fixture(args.batch, args.tokens)
    work = torch.empty_like(original)
    for cap in (0.0, 30.0):
        softcap_lut = ops["prepare_cuda_ce_topk_lut"](cap, original.device)
        if cap > 0:
            assert softcap_lut is not None
            check_lut(softcap_lut)
        else:
            assert softcap_lut is None
        reference_logits = original.clone()
        reference_loss = ops["cuda_ce"](reference_logits, labels, scales, cap)
        work.copy_(original)
        result = ops["cuda_ce_with_topk"](
            work, labels, scales, cap, args.batch, 20, softcap_lut=softcap_lut
        )
        assert result is not None, "optimized monitored route unavailable"
        loss, ids = result
        values = original if cap == 0 else softcap(original, cap)
        native_ids = values.topk(20, dim=-1).indices[:args.batch]
        torch.testing.assert_close(ids, native_ids, rtol=0, atol=0)
        scores = labels[:args.batch]
        torch.testing.assert_close(hits(ids, scores), hits(native_ids, scores))
        assert torch.equal(loss.view(torch.int32), reference_loss.view(torch.int32))
        assert torch.equal(work.view(torch.int16), reference_logits.view(torch.int16))
        print(f"cap={cap:g} exact IDs, metrics, losses, and BF16 gradients")
        del values, reference_logits
        if args.samples:
            def fused(logits):
                return ops["cuda_ce_with_topk"](
                    logits, labels, scales, cap, args.batch, 20, softcap_lut=softcap_lut
                )

            def separate(logits, score_transform=softcap):
                main = logits[:args.batch]
                values = main if cap == 0 else score_transform(main, cap)
                indices = values.topk(20, dim=-1).indices
                return ops["cuda_ce"](logits, labels, scales, cap), indices

            runs = [
                ("fused", fused),
                ("native_eager", separate),
                ("ce_only", lambda logits: ops["cuda_ce"](logits, labels, scales, cap)),
            ]
            if cap > 0:
                compiled_cap = torch.compile(softcap, fullgraph=True)
                runs.append(("native_compiled_perf_only", lambda logits: separate(logits, compiled_cap)))
            timings = median_ready_logits(original, work, runs, args.samples)
            print(f"cap={cap:g} ready logits milliseconds {timings}")
            print(f"cap={cap:g} ready logits total GiB {measure_total_gib(original, work, runs)}")


if __name__ == "__main__":
    main()
