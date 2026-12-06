"""Measure registered TrainerSource capture on the native GFSDP LM-head path."""

import argparse
from dataclasses import replace
import hashlib
from inspect import getclosurevars
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn

import benchmark as bench
from torchtitan.callbacks.base import Event, ObserverState
from torchtitan.callbacks.sources.trainer_source import TrainerSource
from torchtitan.components import loss as loss_module
from torchtitan.tools.utils import device_memory_usage


def input_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--route", choices=("plain", "stock", "idle", "active", "native"), required=True)
    parser.add_argument("--cap", type=float, choices=(0., 30.), required=True)
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--model", choices=("100b", "700b"), default="100b")
    parser.add_argument("--expect-fused", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    args.batch = 2 if args.model == "100b" else 3
    args.seq, args.fixtures = 4096, None
    return args


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def measure(args, rank, world, device):
    record, _, fixture = bench.fixture(args, device)
    head, call, output = bench.create_head_call(args, record, device, world, "cuda")
    loss_fn = getclosurevars(call).nonlocals["loss"]
    monitor = TrainerSource.Config(topk_accuracy=[1, 5, 20]).build()
    parallel_dims = SimpleNamespace(
        pp=1, cp=1, tp=1, pp_enabled=False, cp_enabled=False, tp_enabled=False,
        get_optional_mesh=lambda name: None,
    )
    state_args = {
        "event": Event.fit_start, "step": 10, "model_parts": (nn.ModuleDict({"lm_head": head}),),
        "parallel_dims": parallel_dims, "device": device, "config": None,
        "labels": record["labels"], "loss_fn_type": loss_module.MTPLoss,
        "mtp_loss_weights": record["head_weights"][1:],
    }
    managed = args.route in ("idle", "active", "native") and hasattr(loss_fn, "_head_topk")
    if managed:
        state_args["_head_topk_source"] = loss_fn
    state = ObserverState(**state_args)
    monitor.active = args.route in ("stock", "active", "native")
    if args.route != "plain":
        monitor.fit_start(state)
    batch_state = replace(state, event=Event.batch_start)
    after_state = replace(state, event=Event.after_forward)
    assert (getattr(loss_fn, "_head_topk", None) is not None) == managed
    observe = monitor.active
    if args.route == "native" and hasattr(loss_module, "cuda_ce_with_topk"):
        loss_module.cuda_ce_with_topk = lambda *a, **kw: None
        loss_module.prepare_cuda_ce_topk_lut = lambda *a, **kw: None

    def observed_call():
        monitor.batch_start(batch_state)
        value = call()
        if observe:
            monitor.after_forward(after_state)
        return value

    try:
        samples = bench.elapsed(
            observed_call, device, device_memory_usage, args.warmup, args.samples,
            bench.noop, dist.barrier,
        )
        profile = bench.profile_call(observed_call, device, True)
        fused_calls = sum(
            event["count"] for key, event in profile["relevant_events"].items()
            if key == "torchtitan::cuda_ce_consume_with_topk"
        )
        slots = args.chunks if args.route == "plain" or managed else 0
        assert profile["cuda_ce_calls"] + fused_calls == slots, profile
        assert profile["direct_head_dw_calls"] == slots, profile
        if args.route == "native":
            assert fused_calls == 0
        if args.expect_fused:
            assert fused_calls == args.chunks, profile
        vocab, width = record["weight"].shape
        collectives = bench.head_activation(observed_call, vocab, width, world)
        assert collectives["collectives"] == {"gather": 1, "scatter": 1}, collectives
        counts = monitor._counts.tolist() if observe else None
        monitor.batch_start(batch_state)
        call()
        ids = monitor._stitch_topk_chunks(record["labels"])[:args.batch] if observe else None
        values = output()
        return {
            "config": vars(args), "source": loss_module.__file__, "rank": rank, "world_size": world,
            "fixture": fixture, "samples": samples, "profile": profile, "fused_topk_calls": fused_calls,
            **collectives, "loss": float(values["loss"]), "topk_counts": counts,
            "ids_digest": digest(ids) if ids is not None else None,
            "dhidden_digest": bench.sampled_digest(values["dhidden"]),
            "dw_sample_digest": bench.sampled_digest(values["dw_shard"]),
            "torch": torch.__version__, "torch_git": torch.version.git_version,
        }
    finally:
        monitor.close()


if __name__ == "__main__":
    args = input_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._inductor.config.triton.cudagraphs = False
    args.out.mkdir(parents=True, exist_ok=True)
    dist.init_process_group("nccl", device_id=device)
    try:
        result = measure(args, rank, world, device)
        (args.out / f"rank-{rank}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    finally:
        dist.destroy_process_group()
