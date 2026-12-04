"""Probe the observed CE against unobserved CUDA CE and the production metric pipelines."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import time
from types import SimpleNamespace

import torch

import benchmark as bench
from torchtitan.callbacks.metrics.reducers import ParallelReducer
from torchtitan.callbacks.metrics.stats import MetricPipeline
from torchtitan.callbacks.sources.modelling_source import (
    HeadModellingHook,
    ModellingSource,
)
from torchtitan.components.loss import MTPLoss, _ce_gradient_scales
from torchtitan.config import CompileConfig, load_document
from torchtitan.config.build import prepare_document
from torchtitan.config.schema.callbacks.metrics.sample import AxisSpec
from torchtitan.models.common.regularization import apply_softcap
from torchtitan.ops import cuda_ce as ops
from torchtitan.tools.utils import device_memory_usage


TASK = Path(__file__).resolve().parents[2]
METRICS = (
    "min",
    "max",
    "amax",
    "mean",
    "amean",
    "rms",
    "l2norm",
    "std",
    "kurtosis",
    "zero_ratio",
    "finite_ratio",
    "actabs_gt_1000",
    "actrel_gt_100",
)


def monitored_config():
    path = TASK / "gift/configs/experiments/gift_moe_debug_monitored.yaml"
    return prepare_document(load_document(str(path))[0]).trainer_config.callbacks[
        "monitoring"
    ]


def metric_reference(value):
    config = monitored_config().sources["modelling"]
    reducer = ParallelReducer(SimpleNamespace())
    axes = AxisSpec(names=tuple(config.axes))
    values = {
        spec.name: MetricPipeline(spec, reducer).compute_stats(value, axes)[0]
        for spec in config.metrics
    }
    assert set(values) == set(METRICS)
    return torch.stack([values[name] for name in METRICS])


def compare_stats(actual, expected):
    differences = {}
    for key, a, b in zip(METRICS, actual.cpu(), expected.cpu(), strict=True):
        if not torch.allclose(a, b, atol=0, rtol=0, equal_nan=True):
            differences[key] = [float(a), float(b)]
    return differences


def native_gradients(raw, target, counts, cap, loss):
    # Replay the stock output boundary so both CEs receive the same raw projection.
    class PublicOutput(torch.nn.Module):
        def forward(self, logits):
            return apply_softcap(logits, cap)

    captured = {}

    def capture(_fqn, tensors, *, role, kind):
        captured[role] = tensors[0].detach()

    source = ModellingSource(monitored_config().sources["modelling"])
    source.active = True
    source._capture = capture
    projection = PublicOutput()
    hook = HeadModellingHook(source, "lm_head", ())
    with projection.register_full_backward_hook(hook.backward):
        public = projection(raw.detach().requires_grad_())
        loss.reset_components()
        loss._chunk_loss(
            public, target, num_heads=2, valid_target_counts=counts
        ).backward()
    return public.detach(), captured["grad_output"], captured["grad_input"]


def gradient_difference(actual, native):
    assert (
        actual.shape == native.shape and actual.dtype == native.dtype == torch.bfloat16
    )
    counts = torch.zeros(3, dtype=torch.int64, device=actual.device)
    maximum = torch.zeros((), device=actual.device)
    for got, want in zip(
        actual.reshape(-1).split(1 << 20),
        native.reshape(-1).split(1 << 20),
        strict=True,
    ):
        delta = got.float() - want.float()
        counts += torch.stack(
            (
                (got.view(torch.int16) != want.view(torch.int16)).sum(),
                (delta > 0).sum(),
                (delta < 0).sum(),
            )
        )
        maximum = torch.maximum(maximum, delta.abs().max())
    unequal, positive, negative = counts.tolist()
    return dict(
        elements=actual.numel(),
        bit_mismatches=unequal,
        max_abs=maximum.item(),
        positive_cuda_minus_native=positive,
        negative_cuda_minus_native=negative,
    )


def gradient_stats(native, **variants):
    reference = metric_reference(native)
    return {
        "native": dict(zip(METRICS, reference.tolist(), strict=True)),
        "comparisons": {
            name: {
                "values": dict(zip(METRICS, actual.tolist(), strict=True)),
                "differences_vs_native": compare_stats(actual, reference),
            }
            for name, actual in variants.items()
        },
    }


def explain_gradients(args, device):
    args.chunks, args.part = 8, "last"
    args.batch, args.seq = bench.SHAPES[args.model][0], 4096
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._inductor.config.triton.cudagraphs = False
    if hasattr(torch._inductor.config.triton, "mix_order_reduction_non_strict_mode"):
        torch._inductor.config.triton.mix_order_reduction_non_strict_mode = True
    raw, target, weights, counts, fixture = bench.ce_inputs(args, device)
    payload = torch.load(
        fixture["fixture"], map_location="cpu", weights_only=True, mmap=True
    )
    weight = payload["ce"]["weight"].to(device=device, dtype=torch.bfloat16)
    loss = MTPLoss(
        MTPLoss.Config(
            num_chunks=args.chunks, loss_weights=list(weights[1:]), use_cuda_ce=True
        ),
        compile_config=CompileConfig(
            enable=True, components=["loss"], backend="inductor"
        ),
    )
    scales = loss._ce_gradient_scales(
        counts, loss.execution_scale / args.batch, weights[1]
    )
    evidence = {"fixture": fixture, "shape": list(raw.shape), "caps": {}}
    for cap in (0.0, 30.0):
        public, native_dy, native_dz = native_gradients(raw, target, counts, cap, loss)
        dz = raw.clone()
        observed = ops.cuda_ce_with_stats(dz, target, scales, cap, main_rows=args.batch)
        assert observed is not None, "observed CE route was unavailable"
        observed_loss, _, y_stats, dy_stats = observed
        plain_dz = raw.clone()
        plain_loss = ops.cuda_ce(plain_dz, target, scales, cap)
        assert torch.equal(dz.view(torch.int16), plain_dz.view(torch.int16))
        assert torch.equal(
            observed_loss.view(torch.int32), plain_loss.view(torch.int32)
        )
        del plain_dz
        dy, dy_scope = dz, "observed CUDA public BF16 dY"
        if cap:
            dy, dy_scope = public.clone(), "cap-zero CUDA CE on stock public Y (proxy)"
            ops.cuda_ce(dy, target, scales, 0.0)
        native_dh, cuda_dh = native_dz @ weight, dz @ weight
        evidence["caps"][f"{cap:g}"] = {
            "observed_vs_plain_cuda_loss_and_dz_bitwise": True,
            "public_dy_element_comparison_scope": dy_scope,
            "public_dy": gradient_difference(dy, native_dy),
            "projection_dz": gradient_difference(dz, native_dz),
            "dh_via_unsharded_fixture_projection": gradient_difference(
                cuda_dh, native_dh
            ),
            "public_y_stats": gradient_stats(public, emitted_cuda_ce=y_stats),
            "public_dy_stats": gradient_stats(
                native_dy,
                emitted_cuda_ce=dy_stats,
                cuda_stats_on_native_dy=ops.bf16_modelling_stats(native_dy),
                native_pipeline_on_compared_cuda_dy=metric_reference(dy),
                cuda_stats_on_compared_cuda_dy=ops.bf16_modelling_stats(dy),
            ),
            "dh_stats_via_unsharded_fixture_projection": gradient_stats(
                native_dh,
                cuda_stats_on_native_dh=ops.bf16_modelling_stats(native_dh),
                cuda_stats_on_cuda_dh=ops.bf16_modelling_stats(cuda_dh),
                native_pipeline_on_cuda_dh=metric_reference(cuda_dh),
            ),
        }
    return evidence


def directions(raw, target, scales, cap, main_rows):
    reference_gradient = raw.clone()
    reference_loss = ops.cuda_ce(reference_gradient, target, scales, cap)
    y = apply_softcap(raw, cap)
    dy = y.clone()
    ops.cuda_ce(dy, target, scales, 0.0)
    z = raw.clone()
    result = ops.cuda_ce_with_stats(z, target, scales, cap, main_rows=main_rows)
    assert result is not None, "observed CE route was unavailable"
    loss, ids, y_stats, dy_stats = result
    assert torch.equal(loss.view(torch.int32), reference_loss.view(torch.int32))
    assert torch.equal(z.view(torch.int16), reference_gradient.view(torch.int16))
    if main_rows:
        assert torch.equal(ids, y[:main_rows].topk(20, dim=-1).indices)
    else:
        assert ids is None
    return {
        "loss_and_dz_bitwise": True,
        "top20_bitwise": bool(main_rows),
        "y_differences": compare_stats(y_stats, metric_reference(y)),
        "dy_differences": compare_stats(dy_stats, metric_reference(dy)),
    }


def edge_cases(device):
    g = torch.Generator(device=device).manual_seed(9201)
    raw = torch.randn((4, 17, 128256), device=device, generator=g, dtype=torch.bfloat16)
    labels = torch.randint(raw.shape[-1], raw.shape[:2], device=device, generator=g)
    labels[::2, -3:] = -100
    scales = torch.tensor([1.0, 0.03, 0.0, 0.33], device=device)
    raw[0, :2].zero_()
    raw[2, 0, :5] = torch.tensor([1000.0, 1024.0, -2048.0, -0.0, 30.0], device=device)
    result = {}
    for cap, rows in ((0.0, 0), (0.0, 2), (30.0, 0), (30.0, 2)):
        result[f"cap{cap:g}_main{rows}"] = directions(raw, labels, scales, cap, rows)
    # NaN/Inf and ignored rows still belong to modelling's population.
    raw[0, -1, :3] = torch.tensor(
        [float("nan"), float("inf"), -float("inf")], device=device
    )
    result["nonfinite"] = directions(raw, labels, scales, 30.0, 2)
    for name, value in {
        "mixed": raw[:, :, :259].contiguous(),
        "zeros": torch.zeros_like(raw[:, :, :259]),
        "constant": torch.full_like(raw[:, :, :259], 3.0),
    }.items():
        result[name] = compare_stats(
            ops.bf16_modelling_stats(value), metric_reference(value)
        )
    return result


def compare_chunk(args, device):
    args.chunks, args.part = 8, "last"
    args.batch = 2 if args.model == "100b" else 3
    args.seq = 4096
    raw, target, weights, counts, fixture = bench.ce_inputs(args, device)
    scales = _ce_gradient_scales(counts, 1.0 / args.batch, weights[1])
    cap = 30.0
    check = directions(raw, target, scales, cap, args.batch)
    lut = ops.prepare_cuda_ce_topk_lut(cap, device)
    work = torch.empty_like(raw)

    def plain(x):
        return ops.cuda_ce(x, target, scales, cap)

    def observed(x):
        return ops.cuda_ce_with_stats(
            x, target, scales, cap, args.batch, softcap_lut=lut
        )

    arms = {"control_a": plain, "control_b": plain, "observed": observed}
    timings = {name: [] for name in arms}
    # Rotate execution order; input restoration and its synchronization are outside the timer.
    for i in range(4 + args.samples):
        order = list(arms)
        for name in order[i % len(order) :] + order[: i % len(order)]:
            work.copy_(raw)
            torch.cuda.synchronize()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start = time.perf_counter()
            begin.record()
            value = arms[name](work)
            end.record()
            end.synchronize()
            if i >= 4:
                timings[name].append(
                    [begin.elapsed_time(end), (time.perf_counter() - start) * 1000]
                )
            del value
    peaks = {}
    for name, call in arms.items():
        torch.cuda.empty_cache()
        work.copy_(raw)
        torch.cuda.reset_peak_memory_stats()
        value = call(work)
        torch.cuda.synchronize()
        peaks[name] = device_memory_usage(torch.cuda.memory_stats())[1]
        del value
    return {
        "fixture": fixture,
        "shape": list(raw.shape),
        "check": check,
        "samples_device_wall_ms": timings,
        "medians_device_ms": {
            name: median(t[0] for t in values) for name, values in timings.items()
        },
        "peak_gift_gib": peaks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--model", default="100b", choices=["100b", "700b"])
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument(
        "--explain-gradients",
        action="store_true",
        help="Compare one fixture chunk without timing",
    )
    args = parser.parse_args()
    if args.explain_gradients and not args.fixtures:
        parser.error("--explain-gradients requires --fixtures")
    device = torch.device("cuda", 0)
    data = {
        "head": subprocess.check_output(
            ["git", "-C", str(TASK), "rev-parse", "HEAD"], text=True
        ).strip(),
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "gpu": torch.cuda.get_device_name(device),
    }
    ops.prepare_cuda_ce()
    if args.explain_gradients:
        data["gradient_explanation"] = explain_gradients(args, device)
    elif args.fixtures:
        data["chunk"] = compare_chunk(args, device)
    else:
        data["edge_cases"] = edge_cases(device)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, default=str), flush=True)


if __name__ == "__main__":
    main()
