"""Measure observation at the native chunked GFSDP LM head with real collectives."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch import nn

import benchmark as bench
from torchtitan.callbacks.sources.trainer_source import TrainerSource
from torchtitan.components import loss as loss_module
from torchtitan.distributed.gfsdp import fully_shard as g_fully_shard
from torchtitan.tools.utils import device_memory_usage


def inspect_grouped_heads(device, world):
    mesh = init_device_mesh("cuda", (world,))
    result = {}
    for name, shard in (("native_fsdp2", fully_shard), ("gfsdp", g_fully_shard)):
        for grouped in (False, True):
            head = nn.Linear(8, 8, device=device, bias=False)
            modules = [nn.Linear(8, 8, device=device, bias=False), head]
            shard(modules if grouped else head, mesh=mesh)
            handle = head._get_fsdp_state()._post_forward_hook_handle
            try:
                status = str(loss_module._head_exposes_logits(head))
            except AttributeError as exception:
                status = str(exception)
            result[f"{name}_{'group' if grouped else 'single'}"] = [type(handle).__name__, status]
    return result


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().cpu().numpy().tobytes()).hexdigest()


def measure(args, rank, world, device):
    record, _, fixture = bench.fixture(args, device)
    stock_arm = "baseline" if args.route == "baseline_observed" else "cuda"
    head, call, output = bench.create_head_call(args, record, device, world, stock_arm)
    monitor = TrainerSource.Config(topk_accuracy=[1, 5, 20]).build()
    parallel_dims = SimpleNamespace(pp_enabled=False)
    state = SimpleNamespace(
        step=10, model_parts=[nn.ModuleDict({"lm_head": head})], parallel_dims=parallel_dims,
        labels=record["labels"], loss_fn_type=loss_module.MTPLoss,
        mtp_loss_weights=record["head_weights"][1:],
    )
    monitor.active = args.route in ("hook_active", "baseline_observed", "observer_before_ce")
    raw_cuda = loss_module.cuda_ce
    if args.route in ("hook_active", "hook_idle", "baseline_observed"):
        monitor.fit_start(state)
    if args.route in ("hook_active", "baseline_observed", "observer_before_ce"):
        counters = torch.zeros(4, dtype=torch.int64, device=device)
        labels = record["labels"]

        def update_counts(ids):
            valid = labels.ne(-100)
            matched = ids.eq(labels.unsqueeze(-1)) & valid.unsqueeze(-1)
            counters.copy_(torch.stack([*(matched[..., :k].any(-1).sum() for k in (1, 5, 20)), valid.sum()]))
    else:
        counters = None

    if args.route == "observer_before_ce":
        softcap = bench.compiled_softcap() if args.cap else None

        def observe_then_consume(logits, targets, scales, cap):
            if softcap is not None:
                observed = logits[:args.batch] if args.main_only else logits
                values = softcap(observed, cap)
            else:
                values = logits[:args.batch] if args.main_only else logits
            monitor._topk_chunks.append(monitor._global_topk_ids(values))
            del values
            return raw_cuda(logits, targets, scales, cap)

        loss_module.cuda_ce = observe_then_consume

    def observed_call():
        monitor._topk_chunks.clear()
        value = call()
        if counters is not None:
            ids = monitor._stitch_topk_chunks(record["labels"])[: args.batch]
            update_counts(ids)
        return value

    try:
        samples = bench.elapsed(
            observed_call, device, device_memory_usage, args.warmup, args.samples,
            bench.noop, dist.barrier,
        )
        profile = bench.profile_call(observed_call, device, False)
        routes = [profile["cuda_ce_calls"], profile["direct_head_dw_calls"]]
        expected = args.chunks if args.route in ("no_hook", "observer_before_ce") else 0
        assert routes == [expected, expected], (args.route, routes, profile)
        vocab, width = record["weight"].shape
        collectives = bench.head_activation(observed_call, vocab, width, world)
        ids = None
        if counters is not None:
            monitor._topk_chunks.clear()
            call()
            ids = monitor._stitch_topk_chunks(record["labels"])[: args.batch]
        monitor._topk_chunks.clear()
        values = output()
        return {
            "fixture": fixture, "samples": samples, "cuda_ce_calls": routes[0],
            "direct_head_dw_calls": routes[1], **collectives, "loss": float(values["loss"]),
            "dhidden_digest": bench.sampled_digest(values["dhidden"]),
            "dw_sample_digest": bench.sampled_digest(values["dw_shard"]),
            "top20_digest": digest(ids) if ids is not None else None,
            "hits_at_1_5_20_and_valid": counters.tolist() if counters is not None else None,
            "observer_calls": args.chunks if ids is not None else 0,
            "torch": torch.__version__, "torch_git": torch.version.git_version,
            "source": loss_module.__file__, "rank": rank, "world_size": world,
            "config": vars(args),
        }
    finally:
        monitor.close()
        loss_module.cuda_ce = raw_cuda


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=("grouped", "no_hook", "hook_idle", "hook_active", "baseline_observed", "observer_before_ce"), required=True)
    parser.add_argument("--cap", type=float, choices=(0., 30.), default=30)
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--main-only", action="store_true")
    args = parser.parse_args()
    if args.main_only and args.route != "observer_before_ce":
        parser.error("--main-only requires observer_before_ce")
    args.model, args.batch, args.seq, args.fixtures = "100b", 2, 4096, None

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    assert torch.cuda.get_device_capability(device) == (9, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._inductor.config.triton.cudagraphs = False
    if hasattr(torch._inductor.config.triton, "mix_order_reduction_non_strict_mode"):
        torch._inductor.config.triton.mix_order_reduction_non_strict_mode = True
    args.out.mkdir(parents=True, exist_ok=True)
    dist.init_process_group("nccl", device_id=device)
    try:
        result = inspect_grouped_heads(device, world) if args.route == "grouped" else measure(args, rank, world, device)
        (args.out / f"rank-{rank}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
