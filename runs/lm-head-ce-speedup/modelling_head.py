"""Replay the complete GFSDP head and the real GIFT monitoring callback on eight H100s."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn

import benchmark as bench
from torchtitan.callbacks.base import CallbackHandler, Event, PreparedTokens
from torchtitan.callbacks.builtin.monitoring import MonitoringCallback
from torchtitan.callbacks.sources.trainer_source import TrainerSource
from torchtitan.config import load_document
from torchtitan.config.build import prepare_document
from torchtitan.distributed import ParallelDims
from torchtitan.distributed.backends import build_sharding_backend
from torchtitan.tools.utils import device_memory_usage


def tensor_receipt(tensor):
    # All measured tensors are contiguous. Bound each host copy even for a large dW.
    flat = tensor.detach().reshape(-1).view(torch.uint8)
    digest = hashlib.sha256()
    for chunk in flat.split(64 * 1024**2):
        digest.update(chunk.cpu().numpy())
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "sha256": digest.hexdigest(),
    }


class Capture:
    def __init__(self, args, device, labels, stack):
        self.arm = args.arm
        self.metrics = {}
        self.labels = labels
        self.device = device
        self.stack = stack
        self.valid = labels.ne(-100).sum() * dist.get_world_size()
        self.source = None
        self.step = 0

    def log_extra_metrics(self, step, metrics):
        self.metrics.update(metrics)

    def wrap(self, head, loss, call):
        config_path = (
            bench.TASK / "gift/configs/experiments/gift_moe_debug_monitored.yaml"
        )
        document, _ = load_document(str(config_path))
        prepared = prepare_document(document)
        config = prepared.trainer_config
        parallel = replace(
            config.parallelism,
            fsdp_backend="gfsdp2",
            data_parallel_replicate_degree=1,
            data_parallel_shard_degree=dist.get_world_size(),
            expert_parallel_degree=1,
            tensor_parallel_degree=1,
            pipeline_parallel_degree=1,
            context_parallel=replace(config.parallelism.context_parallel, degree=1),
        )
        dims = ParallelDims.from_config(parallel, dist.get_world_size())
        dims.build_mesh()
        monitor_config = config.callbacks["monitoring"]
        sources = dict(monitor_config.sources)
        if self.arm == "topk":
            del sources["modelling"]
        elif self.arm == "hidden":
            sources["modelling"] = replace(
                sources["modelling"], capture_forward=False, capture_backward=False
            )
            sources["trainer"] = replace(sources["trainer"], topk_accuracy=[])
        monitor = MonitoringCallback(
            replace(monitor_config, sources=sources),
            sharding_backend=build_sharding_backend(parallel, prepared.model_config),
        )
        handler = CallbackHandler([monitor])
        self.stack.callback(handler.close)
        trainer = SimpleNamespace(
            step=0,
            model_parts=[nn.ModuleDict({"lm_head": head})],
            parallel_dims=dims,
            device=self.device,
            loss_fn=loss,
            gradient_accumulation_steps=1,
            config=SimpleNamespace(
                training=replace(config.training, local_batch_size=self.labels.size(0)),
                parallelism=parallel,
            ),
            checkpointer=SimpleNamespace(last_saved_path=None),
            optimizers=SimpleNamespace(optimizers=()),
            ntokens_seen=torch.zeros((), device=self.device, dtype=torch.int64),
            metrics_processor=self,
        )
        handler.emit(Event.fit_start, trainer)
        self.source = monitor.find_source(TrainerSource)
        self.step = monitor_config.log_interval + int(self.arm == "idle")
        if self.arm == "native":
            self.stack.enter_context(head.register_forward_hook(lambda *_: None))

        def monitored_call(reset=False):
            self.metrics.clear()
            trainer.step = self.step
            handler.emit(Event.batch_start, trainer)
            handler.emit(
                Event.after_dataloader, trainer, input_dict={}, labels=self.labels
            )
            handler.emit(
                Event.batch_prepared,
                trainer,
                prepared_tokens=(PreparedTokens(self.labels, None),),
            )
            handler.emit(Event.microbatch_start, trainer, microbatch_idx=0)
            value = call(reset=reset)
            handler.emit(
                Event.after_forward,
                trainer,
                input_dict={},
                labels=self.labels,
                loss=value,
                global_valid_tokens=self.valid,
                microbatch_idx=0,
            )
            handler.emit(
                Event.batch_end, trainer, loss=value, global_valid_tokens=self.valid
            )
            return value

        return monitored_call


def run(args, device, stack):
    record, _, fixture = bench.fixture(args, device, sft_mode=False)
    capture = Capture(args, device, record["labels"], stack)
    head, call, output = bench.create_head_call(
        args,
        record,
        device,
        dist.get_world_size(),
        "cuda",
        wrap_call=capture.wrap if args.arm != "plain" else None,
    )

    def reset():
        head.weight.grad = None

    samples = bench.elapsed(
        call,
        device,
        device_memory_usage,
        args.warmup,
        args.samples,
        reset,
        dist.barrier,
    )
    vocab, width = record["weight"].shape
    collectives = bench.head_activation(call, vocab, width, dist.get_world_size())[
        "collectives"
    ]
    top20 = None
    with ExitStack() as profile_hooks:
        if capture.source is not None:
            stitch = capture.source._stitch_topk_chunks

            def read_ids(labels):
                nonlocal top20
                ids = stitch(labels)
                top20 = tensor_receipt(ids)
                return ids

            profile_hooks.enter_context(
                patch.object(capture.source, "_stitch_topk_chunks", read_ids)
            )
        profile = bench.profile_call(call, device, include_device=False)

    ops = {
        name: event["count"]
        for name, event in profile["relevant_events"].items()
        if name.startswith("torchtitan::cuda_ce_consume")
    }
    num_chunks = len(record["labels"].chunk(args.chunks, dim=1))
    if sum(ops.values()) != (0 if args.arm == "native" else num_chunks):
        raise RuntimeError(f"Unexpected CUDA CE calls for {args.arm}: {ops}")
    tensors = (
        output()
    )  # Two real monitored backwards with one reset, including accumulated dW.
    head_tags = {k: v for k, v in capture.metrics.items() if "/lm_head_" in k}
    accuracy = {
        k: v for k, v in capture.metrics.items() if k.startswith("token_accuracy/")
    }
    expected_tags = {"native": 52, "observed": 52, "hidden": 26}.get(args.arm, 0)
    active_accuracy = args.arm in ("observed", "native", "topk")
    if len(head_tags) != expected_tags or len(accuracy) != (
        3 if active_accuracy else 0
    ):
        raise RuntimeError(
            f"Wrong metric counts for {args.arm}: {len(head_tags)}, {len(accuracy)}"
        )
    if (top20 is not None) != active_accuracy:
        raise RuntimeError(f"Unexpected accuracy capture for {args.arm}")
    receipt = {
        "model": args.model,
        "arm": args.arm,
        "cap": args.cap,
        "chunks": args.chunks,
        "batch": args.batch,
        "sequence_length": args.seq,
        "rank": dist.get_rank(),
        "world_size": dist.get_world_size(),
        "samples_requested": args.samples,
        "warmup": args.warmup,
        "torch": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "fixture": fixture,
        "samples": samples,
        "cuda_ops": ops,
        "direct_dw_calls": profile["direct_head_dw_calls"],
        "head_collectives_untimed": collectives,
        "top20_ids": top20,
        "head_metric_tags": head_tags,
        "token_accuracy_tags": accuracy,
        "full_tensor_sha256": {
            k: tensor_receipt(tensors[k]) for k in ("loss", "dhidden", "dw_shard")
        },
        "loss_components": {k: v.item() for k, v in tensors.items() if v.ndim == 0},
    }
    if args.arm == "observed":
        capture.step += 1
        call(reset=True)
        if capture.metrics:
            raise RuntimeError("The first idle batch after a capture emitted metrics")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=bench.SHAPES, required=True)
    parser.add_argument(
        "--arm",
        choices=("plain", "idle", "observed", "native", "topk", "hidden"),
        required=True,
    )
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--cap", type=float, choices=(0, 30), default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()
    args.batch = bench.SHAPES[args.model][0]
    if not (
        0 < args.chunks <= args.seq <= 4096 and args.samples > 0 and args.warmup >= 0
    ):
        parser.error("invalid chunk, sequence, or sample count")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._inductor.config.triton.cudagraphs = False
    torch._inductor.config.triton.mix_order_reduction_non_strict_mode = True
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        dist.init_process_group("nccl", device_id=device)
        stack.callback(dist.destroy_process_group)
        if dist.get_world_size() != 8 or torch.cuda.get_device_capability(device) != (
            9,
            0,
        ):
            raise RuntimeError("The replay needs eight SM90 ranks")
        result = run(args, device, stack)
        (args.out / f"rank-{dist.get_rank()}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        dist.barrier()
        if dist.get_rank() == 0:
            ranks = [
                json.loads((args.out / f"rank-{i}.json").read_text()) for i in range(8)
            ]
            slowest = [
                max(sample["wall_ms"] for sample in batch)
                for batch in zip(*(r["samples"] for r in ranks), strict=True)
            ]
            summary = {
                "slowest_rank_ms": slowest,
                "median_max_rank_wall_ms": median(slowest),
                "max_rank_gift_total_peak_gib": max(
                    s["gift_total_peak_gib"] for r in ranks for s in r["samples"]
                ),
            }
            (args.out / "summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False)
            )


if __name__ == "__main__":
    main()
