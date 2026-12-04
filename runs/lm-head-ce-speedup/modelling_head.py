"""Benchmark the stock GIFT LM-head monitoring routes on canonical fixtures.

Run one arm per ``torchrun`` invocation so each process starts with a fresh
CUDA allocator. The timed scope is one complete MTPLoss forward/backward plus
the MonitoringCallback lifecycle for a single isolated head microbatch.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor

import benchmark as bench


ARMS = ("plain", "idle", "observed", "native")
MONITORED_ARMS = frozenset(("idle", "observed", "native"))
ACTIVE_ARMS = frozenset(("observed", "native"))
CHUNK_BYTES = 64 * 1024 * 1024
IGNORE_INDEX = -100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--model", choices=tuple(bench.SHAPES), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--cap", type=float, choices=(0.0, 30.0), required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--seq", type=int, help="Shorter fixture prefix for smoke runs")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    if args.samples < 1 or args.warmup < 0 or args.chunks < 1:
        parser.error("--samples and --chunks must be positive; --warmup cannot be negative")
    if not args.fixtures.is_dir():
        parser.error(f"--fixtures must be a directory: {args.fixtures}")
    fixture_path = args.fixtures / f"{args.model}.pt"
    if not fixture_path.is_file():
        parser.error(f"canonical fixture is missing: {fixture_path}")

    args.batch = bench.SHAPES[args.model][0]
    # In benchmark.SHAPES, element 1 is hidden width, not sequence length.
    full_seq = 4096
    args.seq = full_seq if args.seq is None else args.seq
    if args.seq < 1 or args.seq > full_seq:
        parser.error(f"--seq must be between 1 and the canonical length {full_seq}")
    if args.seq % args.chunks:
        parser.error("--seq must be divisible by --chunks")
    return args


def _update_hash_from_tensor(hasher, value: torch.Tensor) -> None:
    """Hash every raw tensor byte while bounding each GPU-to-host copy."""
    if isinstance(value, DTensor):
        value = value.to_local()
    tensor = value.detach()
    if tensor.ndim == 0:
        tensor = tensor.reshape(1)

    row_bytes = tensor.element_size() * math.prod(tensor.shape[1:])
    rows_per_chunk = max(1, CHUNK_BYTES // max(row_bytes, 1))
    for rows in tensor.split(rows_per_chunk, dim=0):
        raw = rows.contiguous().view(torch.uint8).reshape(-1)
        for byte_chunk in raw.split(CHUNK_BYTES):
            hasher.update(byte_chunk.cpu().numpy().tobytes())


def tensor_sha256(value: torch.Tensor) -> str:
    hasher = hashlib.sha256()
    _update_hash_from_tensor(hasher, value)
    return hasher.hexdigest()


def id_chunks_receipt(chunks: list[torch.Tensor]) -> dict | None:
    if not chunks:
        return None
    ids = torch.cat(chunks, dim=1).contiguous()
    return {
        "sha256": tensor_sha256(ids),
        "shape": list(ids.shape),
        "dtype": str(ids.dtype),
        "ordering": "row-major main-head top-20 IDs in descending-score order",
    }


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class MetricSink:
    """The public metrics sink used by ObserverState.publish()."""

    def __init__(self) -> None:
        self.by_step: dict[int, dict[str, float]] = {}

    def log_extra_metrics(self, step: int, metrics) -> None:
        self.by_step[int(step)] = dict(metrics)


class RuntimeConfigView:
    """Keep the loaded config while exposing the fixture's actual batch size."""

    def __init__(self, source, batch_size: int) -> None:
        self._source = source
        self.training = SimpleNamespace(local_batch_size=batch_size)
        self.parallelism = source.parallelism

    def __getattr__(self, name):
        return getattr(self._source, name)


def build_monitoring(args, head, loss, device, world):
    """Build the YAML-configured monitor through public callback interfaces."""
    from torchtitan.callbacks.base import CallbackHandler
    from torchtitan.callbacks.builtin.monitoring import MonitoringCallback
    from torchtitan.config import load_document
    from torchtitan.config.build import prepare_document
    from torchtitan.distributed import ParallelDims
    from torchtitan.distributed.backends import build_sharding_backend

    config_path = bench.TASK / "gift/configs/experiments/gift_moe_debug_monitored.yaml"
    raw_document, _ = load_document(str(config_path))
    prepared = prepare_document(raw_document)
    trainer_config = prepared.trainer_config
    parallelism = replace(
        trainer_config.parallelism,
        data_parallel_replicate_degree=1,
        data_parallel_shard_degree=world,
        fsdp_backend="gfsdp2",
        context_parallel_degree=1,
        tensor_parallel_degree=1,
        pipeline_parallel_degree=1,
        expert_parallel_degree=1,
    )
    parallel_dims = ParallelDims.from_config(parallelism, world)
    parallel_dims.build_mesh()
    sharding_backend = build_sharding_backend(parallelism, prepared.model_config)

    model_part = nn.ModuleDict({"lm_head": head})
    metrics_sink = MetricSink()
    trainer = SimpleNamespace(
        step=0,
        model_parts=[model_part],
        parallel_dims=parallel_dims,
        device=device,
        config=RuntimeConfigView(trainer_config, args.batch),
        loss_fn=loss,
        checkpointer=SimpleNamespace(last_saved_path=None),
        ntokens_seen=torch.zeros((), dtype=torch.int64, device=device),
        gradient_accumulation_steps=1,
        optimizers=SimpleNamespace(optimizers=()),
        metrics_processor=metrics_sink,
    )
    monitor_config = trainer_config.callbacks["monitoring"]
    monitor = MonitoringCallback(monitor_config, sharding_backend=sharding_backend)
    handler = CallbackHandler([monitor])
    from torchtitan.callbacks.base import Event

    handler.emit(Event.fit_start, trainer)
    receipt = {
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "monitor_log_interval": monitor.config.log_interval,
        "metric_store_mode": str(monitor.config.store.mode),
        "source_types": [type(source).__name__ for source in monitor.sources],
        "parallel_dims": {
            "dp_replicate": parallel_dims.dp_replicate,
            "dp_shard": parallel_dims.dp_shard,
            "cp": parallel_dims.cp,
            "tp": parallel_dims.tp,
            "pp": parallel_dims.pp,
            "ep": parallel_dims.ep,
            "world_size": parallel_dims.world_size,
        },
        "sharding_backend": type(sharding_backend).__name__,
        "model_parts": ["lm_head"],
        "callbacks": [type(monitor).__name__],
    }
    return handler, trainer, monitor, metrics_sink, receipt, Event


def main() -> None:
    args = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != 8 or local_rank != rank:
        raise RuntimeError("Run with eight local GPUs: torchrun --nproc_per_node=8")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if torch.cuda.get_device_capability(device) != (9, 0):
        raise RuntimeError("The canonical head comparison requires Hopper SM90")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._inductor.config.triton.cudagraphs = False
    if hasattr(torch._inductor.config.triton, "mix_order_reduction_non_strict_mode"):
        torch._inductor.config.triton.mix_order_reduction_non_strict_mode = True

    args.out.mkdir(parents=True, exist_ok=True)
    dist.init_process_group("nccl", device_id=device)
    handler = trainer = monitor = metrics_sink = None
    noop_handle = None
    try:
        from torchtitan.components import loss as loss_module
        from torchtitan.tools.utils import device_memory_usage

        record, _, fixture_info = bench.fixture(args, device)

        fixture_fingerprints = {
            key: fixture_info[key]
            for key in (
                "hidden_sample_sha256",
                "weight_sample_sha256",
                "target_sample_sha256",
                "normalization_sample_sha256",
            )
        }
        all_fingerprints = [None] * world
        dist.all_gather_object(all_fingerprints, fixture_fingerprints)
        if any(item != fixture_fingerprints for item in all_fingerprints):
            raise RuntimeError("Fixture fingerprints differ across ranks")

        original_mtp_loss = loss_module.MTPLoss
        captured_losses = []

        def capture_mtp_loss(*call_args, **call_kwargs):
            loss = original_mtp_loss(*call_args, **call_kwargs)
            captured_losses.append(loss)
            return loss

        # Preserve the helper's public construction path while retaining its
        # real MTPLoss instance for callback state and untimed route counting.
        capture_mtp_loss.Config = original_mtp_loss.Config
        capture_mtp_loss._shift_labels = original_mtp_loss._shift_labels
        loss_module.MTPLoss = capture_mtp_loss
        try:
            head, base_call, _output = bench.create_head_call(
                args, record, device, world, "cuda"
            )
        finally:
            loss_module.MTPLoss = original_mtp_loss
        if len(captured_losses) != 1:
            raise RuntimeError(f"Expected one MTPLoss instance, got {len(captured_losses)}")
        loss = captured_losses[0]
        call_closure = inspect.getclosurevars(base_call).nonlocals
        hidden = call_closure["h"]
        active_step = 10
        call_step = 11 if args.arm == "idle" else active_step
        if args.arm in MONITORED_ARMS:
            handler, trainer, monitor, metrics_sink, monitor_receipt, Event = (
                build_monitoring(args, head, loss, device, world)
            )
        else:
            monitor_receipt = {"callbacks": [], "model_parts": ["lm_head"]}
            Event = None

        # An unknown extra hook asks MTPLoss to retain logits for the native
        # CE fallback. It exists only for the explicitly selected oracle arm.
        if args.arm == "native":
            noop_handle = head.register_forward_hook(lambda *_: None)

        valid_local = int(record["labels"].ne(IGNORE_INDEX).sum().item())
        global_valid = torch.tensor(
            valid_local * world, dtype=torch.int64, device=device
        )
        labels = record["labels"]

        def reset_call() -> None:
            # Match the benchmark's documented one-step gradient reset across
            # all arms; MTPLoss clears hidden gradients and loss components.
            head.weight.grad = None

        def monitored_call():
            if handler is None:
                return base_call()
            trainer.step = call_step
            handler.emit(Event.batch_start, trainer)
            handler.emit(
                Event.after_dataloader,
                trainer,
                input_dict={},
                labels=labels,
            )
            handler.emit(Event.microbatch_start, trainer, microbatch_idx=0)
            value = base_call()
            handler.emit(
                Event.after_forward,
                trainer,
                input_dict={},
                labels=labels,
                loss=value,
                global_valid_tokens=global_valid,
                microbatch_idx=0,
            )
            handler.emit(
                Event.batch_end,
                trainer,
                loss=value,
                global_valid_tokens=global_valid,
            )
            return value

        samples = bench.elapsed(
            monitored_call,
            device,
            device_memory_usage,
            args.warmup,
            args.samples,
            reset_call,
            dist.barrier,
        )

        # Count implementation APIs and capture exact top-20 IDs on one
        # untimed route-verification call. These Python wrappers are never in
        # the measured loop.
        route_counts = {
            "cuda_ce": 0,
            "cuda_ce_with_topk": 0,
            "cuda_ce_with_stats": 0,
            "native_ce": 0,
            "HeadTopKHook_emit": 0,
        }
        captured_ids: list[torch.Tensor] = []
        api_names = tuple(
            name
            for name in ("cuda_ce", "cuda_ce_with_topk", "cuda_ce_with_stats")
            if hasattr(loss_module, name)
        )
        originals = {name: getattr(loss_module, name) for name in api_names}
        original_fn = loss.fn
        topk_hook_type = None
        original_emit = None
        original_global_topk = None
        trainer_source = None
        if monitor is not None:
            from torchtitan.callbacks.sources import trainer_source

            topk_hook_type = trainer_source.HeadTopKHook
            original_emit = topk_hook_type.emit
            original_global_topk = trainer_source.TrainerSource._global_topk_ids

        def wrap_api(name, original):
            def counted(*call_args, **call_kwargs):
                route_counts[name] += 1
                return original(*call_args, **call_kwargs)

            return counted

        def counted_native(*call_args, **call_kwargs):
            route_counts["native_ce"] += 1
            return original_fn(*call_args, **call_kwargs)

        def counted_emit(hook, ids):
            route_counts["HeadTopKHook_emit"] += 1
            captured_ids.append(ids.detach().cpu())
            return original_emit(hook, ids)

        def counted_global_topk(source, logits):
            ids = original_global_topk(source, logits)
            captured_ids.append(ids[: args.batch].detach().cpu())
            return ids

        try:
            for name, original in originals.items():
                setattr(loss_module, name, wrap_api(name, original))
            loss.fn = counted_native
            if topk_hook_type is not None:
                topk_hook_type.emit = counted_emit
                trainer_source.TrainerSource._global_topk_ids = counted_global_topk
            reset_call()
            profile = bench.profile_call(monitored_call, device, include_device=False)
        finally:
            for name, original in originals.items():
                setattr(loss_module, name, original)
            loss.fn = original_fn
            if topk_hook_type is not None:
                topk_hook_type.emit = original_emit
                trainer_source.TrainerSource._global_topk_ids = original_global_topk

        expected_cuda_ce = args.chunks if args.arm in ("plain", "idle") else 0
        expected_stats = args.chunks if args.arm == "observed" else 0
        expected_native = 2 * args.chunks if args.arm == "native" else 0
        if (
            route_counts["cuda_ce"] != expected_cuda_ce
            or route_counts["cuda_ce_with_topk"] != 0
            or route_counts["cuda_ce_with_stats"] != expected_stats
            or route_counts["native_ce"] != expected_native
        ):
            raise RuntimeError(f"Unexpected MTPLoss route: {route_counts}")
        if args.arm == "observed" and route_counts["HeadTopKHook_emit"] != args.chunks:
            raise RuntimeError(f"Custom top-k IDs were not emitted per chunk: {route_counts}")
        if args.arm == "native" and len(captured_ids) != args.chunks:
            raise RuntimeError(f"Native accuracy IDs were not captured per chunk: {route_counts}")
        if args.arm in ("plain", "idle") and route_counts["HeadTopKHook_emit"] != 0:
            raise RuntimeError(f"Unexpected custom top-k emission: {route_counts}")

        activation = bench.head_activation(
            monitored_call, record["weight"].shape[0], record["weight"].shape[1], world
        )
        # Record the canonical timer's implementation-level event keys as a
        # second, untimed activation receipt beside the explicit API counts.
        profile_route_events = {
            key: value
            for key, value in profile["relevant_events"].items()
            if "cuda_ce" in key.lower() or "cross_entropy" in key.lower()
        }

        monitor_metrics = (
            metrics_sink.by_step.get(call_step, {}) if metrics_sink is not None else {}
        )
        head_metric_tags = {
            name: value
            for name, value in monitor_metrics.items()
            if name.startswith(("activations_", "activations_gradients_"))
            and "/lm_head_" in name
        }
        topk_tags = {
            name: value
            for name, value in monitor_metrics.items()
            if name.startswith("token_accuracy/top")
        }
        if args.arm in ACTIVE_ARMS:
            expected_head_tags = set()
            for metric in monitor.config.sources["modelling"].metrics:
                name = metric.name
                expected_head_tags.update(
                    {
                        f"activations_{name}/lm_head_input.0",
                        f"activations_{name}/lm_head_output.0",
                        f"activations_gradients_{name}/lm_head_grad_input.0",
                        f"activations_gradients_{name}/lm_head_grad_output.0",
                    }
                )
            expected_topk_tags = {
                "token_accuracy/top1",
                "token_accuracy/top5",
                "token_accuracy/top20",
            }
            missing = (expected_head_tags - head_metric_tags.keys()) | (
                expected_topk_tags - topk_tags.keys()
            )
            if missing:
                raise RuntimeError(
                    "The actual MonitoringCallback omitted expected head tags: "
                    f"{sorted(missing)}"
                )
            if len(expected_head_tags) != 52 or len(head_metric_tags) != 52:
                raise RuntimeError(
                    "Expected the stock 13-stat by 4-role head metrics, got "
                    f"{len(head_metric_tags)} tags"
                )
        elif monitor_metrics:
            raise RuntimeError(
                f"Inactive/no-monitor arm unexpectedly emitted tags: {monitor_metrics}"
            )

        top20 = id_chunks_receipt(captured_ids)
        # Match benchmark.output()'s two-microbatch dW accumulation while
        # keeping the real monitor hooks active for both forward/backwards.
        # Each callback lifecycle is untimed; the reset is outside both calls.
        reset_call()
        monitored_call()
        last_loss = monitored_call()
        torch.cuda.synchronize(device)
        dw = head.weight.grad
        if dw is None:
            raise RuntimeError("The GIFT head did not produce an accumulated dW")
        if isinstance(dw, DTensor):
            dw = dw.to_local()
        if hidden.grad is None:
            raise RuntimeError("The GIFT head did not produce dHidden")
        values = {
            "loss": last_loss,
            "dhidden": hidden.grad,
            "dw_shard": dw,
            **loss.components(),
        }
        tensor_receipts = {
            key: {
                "shape": list(values[key].shape),
                "dtype": str(values[key].dtype),
                "sha256": tensor_sha256(values[key]),
            }
            for key in ("loss", "dhidden", "dw_shard")
        }
        component_values = {
            key: float(value)
            for key, value in values.items()
            if isinstance(value, torch.Tensor) and value.ndim == 0
        }

        source_paths = {
            "loss": Path(loss_module.__file__).resolve(),
            "trainer_source": Path(trainer_source.__file__).resolve(),
        }
        if monitor is not None:
            from torchtitan.callbacks.sources import modelling_source

            source_paths["modelling_source"] = Path(modelling_source.__file__).resolve()
        source_hashes = {name: sha256_file(path) for name, path in source_paths.items()}

        if handler is not None:
            handler.close()
            handler = None
        if noop_handle is not None:
            noop_handle.remove()
            noop_handle = None

        result = {
            "arm": args.arm,
            "model": args.model,
            "cap": args.cap,
            "chunks": args.chunks,
            "batch": args.batch,
            "sequence_length": args.seq,
            "warmup": args.warmup,
            "samples_requested": args.samples,
            "rank": rank,
            "world_size": world,
            "local_rank": local_rank,
            "torch": str(torch.__version__),
            "torch_git": torch.version.git_version,
            "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device),
            "fixture": fixture_info,
            "monitoring": monitor_receipt,
            "timer_scope": (
                "one MTPLoss forward/backward plus batch_start, after_dataloader, "
                "microbatch_start, after_forward, and batch_end callbacks; excludes "
                "fixture loading, model setup, gradient reset, and output hashing"
            ),
            "samples": samples,
            "per_rank_gift_total_peak_gib": max(
                sample["gift_total_peak_gib"] for sample in samples
            ),
            "route_counts_untimed": route_counts,
            "profile_route_events_untimed": profile_route_events,
            "head_collectives_untimed": activation["collectives"],
            "top20_ids": top20,
            "monitor_metrics": monitor_metrics,
            "head_metric_tags": head_metric_tags,
            "head_metric_tag_count": len(head_metric_tags),
            "token_accuracy_tags": topk_tags,
            "loss_components": component_values,
            "full_tensor_sha256": tensor_receipts,
            "source_sha256": source_hashes,
            "gradient_contract": (
                "dHidden from the final call; dW is the FP32 local GFSDP shard "
                "accumulated over the two calls in benchmark.output()"
            ),
        }
        rank_path = args.out / f"rank-{rank}.json"
        rank_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        dist.barrier()

        if rank == 0:
            ranks = [
                json.loads((args.out / f"rank-{index}.json").read_text())
                for index in range(world)
            ]
            per_rank_medians = {
                str(item["rank"]): statistics.median(
                    sample["wall_ms"] for sample in item["samples"]
                )
                for item in ranks
            }
            max_rank_series = []
            for sample_index in range(args.samples):
                sample_rows = [item["samples"][sample_index] for item in ranks]
                slowest = max(sample_rows, key=lambda row: row["wall_ms"])
                peak = max(sample_rows, key=lambda row: row["gift_total_peak_gib"])
                max_rank_series.append(
                    {
                        "sample": sample_index,
                        "max_rank_wall_ms": slowest["wall_ms"],
                        "wall_rank": ranks[sample_rows.index(slowest)]["rank"],
                        "max_rank_gift_total_peak_gib": peak["gift_total_peak_gib"],
                        "memory_rank": ranks[sample_rows.index(peak)]["rank"],
                    }
                )
            summary = {
                "arm": args.arm,
                "model": args.model,
                "cap": args.cap,
                "chunks": args.chunks,
                "batch": args.batch,
                "sequence_length": args.seq,
                "samples": args.samples,
                "per_rank_median_wall_ms": per_rank_medians,
                "max_rank_wall_ms_series": max_rank_series,
                "median_max_rank_wall_ms": statistics.median(
                    row["max_rank_wall_ms"] for row in max_rank_series
                ),
                "max_rank_gift_total_peak_gib": max(
                    row["max_rank_gift_total_peak_gib"] for row in max_rank_series
                ),
                "per_rank_gift_total_peak_gib": {
                    str(item["rank"]): item["per_rank_gift_total_peak_gib"]
                    for item in ranks
                },
                "all_ranks": [
                    {
                        "rank": item["rank"],
                        "wall_ms": [sample["wall_ms"] for sample in item["samples"]],
                        "gift_total_peak_gib": item["per_rank_gift_total_peak_gib"],
                    }
                    for item in ranks
                ],
                "top20_ids_sha256_by_rank": {
                    str(item["rank"]): item["top20_ids"] for item in ranks
                },
            }
            (args.out / "summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n"
            )
    finally:
        if handler is not None:
            handler.close()
        if noop_handle is not None:
            noop_handle.remove()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
