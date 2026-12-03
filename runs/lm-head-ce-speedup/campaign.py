"""Run counterbalanced CE and LM-head comparisons in fresh processes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ARMS = ("baseline", "cuda", "kindulov")
CASES = {
    "100b-c2": ("100b", 2, 4096, 2),
    "100b-c8": ("100b", 2, 4096, 8),
    "700b-c8": ("700b", 3, 4096, 8),
    "100b-tail": ("100b", 2, 4097, 4),
    "700b-tail": ("700b", 3, 4097, 16),
    "odd": ("odd", 2, 7, 1),
}
GPU_LAUNCH = (
    "-m",
    "torch.distributed.run",
    "--standalone",
    "--nnodes=1",
    "--nproc-per-node=8",
    "--max-restarts=0",
)


def schedule(args):
    groups = []
    for case in args.cases:
        model, batch, seq, chunks = CASES[case]
        for scope in args.scopes:
            if model == "odd" and scope == "head":
                continue
            parts = (
                ("first", "last")
                if scope == "ce" and case.endswith("-tail")
                else ("first",)
            )
            for part in parts:
                for cap in args.caps:
                    groups.append(
                        {
                            "scope": scope,
                            "case": case,
                            "model": model,
                            "batch": batch,
                            "seq": seq,
                            "chunks": chunks,
                            "part": part,
                            "cap": cap,
                        }
                    )
    entries = []
    for index, group in enumerate(groups):
        shift = index % len(args.arms)
        order = args.arms[shift:] + args.arms[:shift]
        for repeat in range(1, args.repeats + 1):
            order = order if repeat % 2 else tuple(reversed(order))
            for arm in order:
                entries.append(dict(group, repeat=repeat, arm=arm))
    return entries


def output_for(root, request):
    path = (
        root
        / request["scope"]
        / request["case"]
        / f"cap-{int(request['cap'])}"
        / request["part"]
        / f"repeat-{request['repeat']:02d}"
        / request["arm"]
    )
    return path


def command_for(args, request):
    command = [sys.executable, "-Bu"]
    if request["scope"] == "head":
        command.extend(GPU_LAUNCH)
    command.append(str(HERE / "benchmark.py"))
    for name in ("scope", "arm", "model", "batch", "seq", "chunks", "cap", "part"):
        command.extend((f"--{name}", str(request[name])))
    command.extend(
        (
            "--warmup",
            str(args.warmup),
            "--samples",
            str(args.samples),
            "--out",
            str(output_for(args.out, request)),
        )
    )
    if args.fixtures:
        command.extend(("--fixtures", str(args.fixtures)))
    if args.device_profile and request["repeat"] == 1:
        command.append("--device-profile")
    return command


def read_results(path, request):
    count = 8 if request["scope"] == "head" else 1
    results = [
        json.loads((path / f"rank-{rank}.json").read_text()) for rank in range(count)
    ]
    for rank, result in enumerate(results):
        for key in ("arm", "scope", "model", "cap"):
            if result[key] != request[key]:
                raise RuntimeError(f"{path} recorded a different {key}")
        if (
            result["rank"] != rank
            or result["world_size"] != count
            or not result.get("parity_pass", True)
        ):
            raise RuntimeError(
                f"{path} recorded an invalid rank, world size or numerical result"
            )
    samples = list(zip(*(rank["samples"] for rank in results), strict=True))
    slow = [max(group, key=lambda value: value["wall_ms"]) for group in samples]
    return {
        "ranks": count,
        "medians": {
            name: statistics.median(sample[name] for sample in slow)
            for name in ("wall_ms", "submit_ms", "final_wait_ms")
        },
        "gift_total_peak_gib": max(
            sample["gift_total_peak_gib"] for group in samples for sample in group
        ),
        "allocated_peak_bytes": max(
            sample["allocated_peak_bytes"] for group in samples for sample in group
        ),
        "reserved_peak_bytes": max(
            sample["reserved_peak_bytes"] for group in samples for sample in group
        ),
        "allocator_retries": sum(
            sample["allocator_retries"] for group in samples for sample in group
        ),
        "slowest_rank_wall_ms": [sample["wall_ms"] for sample in slow],
        "input_sha256_sample": results[0].get("input_sha256_sample"),
        "weight_sha256_sample": results[0].get("weight_sha256_sample"),
        "normalization_sha256_sample": results[0]["normalization_sha256_sample"],
        "target_sha256_sample": results[0].get(
            "target_sha256_sample", results[0]["fixture"].get("target_sample_sha256")
        ),
        "loss_source_sha256": results[0]["source_loss_sha256"],
        "numerics": [rank["parity"] for rank in results if "parity" in rank],
    }


def summarize(root, entries):
    groups = {}
    pending = []
    for request in entries:
        path = output_for(root, request)
        if not (path / "complete").is_file():
            pending.append(request)
            continue
        key = tuple(request[field] for field in ("scope", "case", "cap", "part"))
        arms = groups.setdefault(key, {})
        arms.setdefault(request["arm"], []).append(read_results(path, request))
    rows = []
    for (scope, case, cap, part), arms in groups.items():
        signatures = {
            (
                row["input_sha256_sample"],
                row["weight_sha256_sample"],
                row["normalization_sha256_sample"],
                row["target_sha256_sample"],
                row["loss_source_sha256"],
            )
            for repeats in arms.values()
            for row in repeats
        }
        if len(signatures) != 1:
            raise RuntimeError(
                f"Mismatched fixtures or source for {scope} {case} {cap} {part}"
            )
        measurements = {}
        for arm, repeats in arms.items():
            measurements[arm] = {
                "medians": {
                    name: statistics.median(row["medians"][name] for row in repeats)
                    for name in ("wall_ms", "submit_ms", "final_wait_ms")
                },
                "gift_total_peak_gib": max(
                    row["gift_total_peak_gib"] for row in repeats
                ),
                "repeats": repeats,
            }
        baseline = measurements.get("baseline")
        if baseline:
            baseline_wall = baseline["medians"]["wall_ms"]
            baseline_gib = baseline["gift_total_peak_gib"]
            for arm, measurement in measurements.items():
                if arm == "baseline":
                    continue
                wall = measurement["medians"]["wall_ms"]
                memory = measurement["gift_total_peak_gib"]
                measurement["relative_to_baseline"] = {
                    "latency_reduction_pct": 100
                    * (baseline_wall - wall)
                    / baseline_wall,
                    "throughput_gain_pct": 100 * (baseline_wall / wall - 1),
                    "peak_delta_gib": memory - baseline_gib,
                    "peak_delta_pct": 100 * (memory - baseline_gib) / baseline_gib,
                }
        rows.append(
            {
                "scope": scope,
                "case": case,
                "cap": cap,
                "part": part,
                "arms": measurements,
            }
        )
    return {"rows": rows, "pending": pending}


def env_for(args, request):
    env = dict(os.environ)
    env.update(
        PYTHONPATH=os.pathsep.join(
            (str(args.source), env.get("PYTHONPATH", ""))
        ).rstrip(os.pathsep),
        PYTHONDONTWRITEBYTECODE="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        OMP_NUM_THREADS="1",
        TORCHINDUCTOR_COMPILE_THREADS="1",
        TORCHINDUCTOR_CUDAGRAPHS="0",
        TORCHINDUCTOR_CACHE_DIR=str(args.out / "cache" / "inductor"),
        TRITON_CACHE_DIR=str(args.out / "cache" / "triton"),
        CUDA_CACHE_PATH=str(args.out / "cache" / "cuda"),
    )
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env.setdefault("TORCH_EXTENSIONS_DIR", str(HERE / "cuda-cache"))
    for name in (
        "GIFT_DIRECT_BF16_DHIDDEN",
        "GIFT_FUSED_HIDDEN_Z_LOSS",
        "GIFT_STABLE_CE_FOLDED_BACKWARD",
        "GIFT_STAGED_HEAD_DW",
        "GIFT_EXPERIMENT_LM_HEAD_MATRIX",
        "GIFT_EXPERIMENT_LM_HEAD_MATRIX_CHUNKS",
        "GIFT_EXACT_FOLDED_CE_LIBRARY",
        "GIFT_EXACT_FOLDED_CE_LIBRARY_SHA256",
        "CUDA_LAUNCH_BLOCKING",
    ):
        env.pop(name, None)
    if request["scope"] == "ce":
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return env


def run(args, entries):
    if not (args.source / "torchtitan" / "ops" / "cuda_ce.py").is_file():
        raise ValueError(
            f"--source does not expose the integrated CUDA CE at {args.source}"
        )
    if args.fixtures:
        for model in {entry["model"] for entry in entries} - {"odd"}:
            path = args.fixtures / f"{model}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Missing recorded model-shape fixture: {path}")
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "source": str(args.source),
        "fixtures": str(args.fixtures) if args.fixtures else None,
        "entries": entries,
        "warmup": args.warmup,
        "samples": args.samples,
        "device_profile": args.device_profile,
        "harness_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), HERE / "benchmark.py")
        },
    }
    manifest = args.out / "manifest.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != metadata:
        raise RuntimeError(f"{args.out} already contains a different campaign")
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    try:
        for request in entries:
            path = output_for(args.out, request)
            if (path / "complete").is_file():
                read_results(path, request)
                continue
            path.mkdir(parents=True, exist_ok=True)
            command = command_for(args, request)
            (path / "command.json").write_text(json.dumps(command, indent=2) + "\n")
            print(f"Starting {path.relative_to(args.out)}", flush=True)
            with (path / "run.log").open("a") as log:
                subprocess.run(
                    command,
                    env=env_for(args, request),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            read_results(path, request)
            (path / "complete").touch()
            print(f"Completed {path.relative_to(args.out)}", flush=True)
    finally:
        result = summarize(args.out, entries)
        (args.out / "summary.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Existing integrated GIFT source tree",
    )
    parser.add_argument(
        "--fixtures",
        type=Path,
        help="Optional directory containing 100b.pt and 700b.pt",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=tuple(CASES)[:3])
    parser.add_argument(
        "--scopes", nargs="+", choices=("ce", "head"), default=("ce", "head")
    )
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument(
        "--caps", nargs="+", type=float, choices=(0.0, 30.0), default=(0.0, 30.0)
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument(
        "--device-profile",
        action="store_true",
        help="Collect kernel-event diagnostics after timing",
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    args.arms = tuple(args.arms)
    for name in ("cases", "scopes", "arms", "caps"):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            parser.error(f"--{name} contains duplicates")
    if min(args.repeats, args.samples) < 1 or args.warmup < 0:
        parser.error("Repeats and samples must be positive and warmup nonnegative")
    args.source = args.source.resolve()
    args.out = args.out.resolve()
    if args.fixtures:
        args.fixtures = args.fixtures.resolve()
    entries = schedule(args)
    if not entries:
        parser.error("No valid benchmark entries selected")
    if args.plan_only:
        print(
            json.dumps(
                [dict(entry, command=command_for(args, entry)) for entry in entries],
                indent=2,
            )
        )
    else:
        run(args, entries)


if __name__ == "__main__":
    main()
