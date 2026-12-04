"""Compare a native FSDP2 head or a four-stage Interleaved1F1B GFSDP2 replay."""

import argparse
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh

import benchmark as bench
from torchtitan.components.loss import MTPLoss
from torchtitan.config import CompileConfig, ParallelismConfig
from torchtitan.distributed.pipeline_parallel import (
    MetadataSilentStage,
    _build_pipeline_schedule,
    _get_pp_rank_to_stage_indices_mapping,
)
from torchtitan.models.common.embeddings.token_debeddings import Unembedding
from torchtitan.protocols.batch import BatchMetadata
from torchtitan.tools.utils import device_memory_usage


def projection(weight, cap, device):
    vocab, width = weight.shape
    with torch.device("meta"):
        head = Unembedding.Config(
            in_features=width, out_features=vocab, bias=False, logit_softcap=cap
        ).build()
    head.weight = nn.Parameter(weight.to(device=device, dtype=torch.float32))
    return head


def native_fsdp_head(weight, world, cap, device):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("fsdp",))
    head = fully_shard(
        projection(weight, cap, device),
        mesh=mesh,
        reshard_after_forward=True,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cast_forward_inputs=False,
        ),
    )
    head.set_force_sum_reduction_for_comms(True)
    head.set_gradient_divide_factor(1.0)
    return head


class ReplayStage(nn.Module):
    def __init__(self, width, device, head):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(width, device=device))
        self.lm_head = head

    def forward(self, inputs, batch_metadata=None):
        hidden = inputs + self.bias
        return hidden.movedim(2, 0).contiguous() if self.lm_head is not None else hidden


def pipeline_call(args, record, device, world):
    from torchtitan.distributed.gfsdp import MixedPrecisionPolicy, fully_shard

    pp = 2
    stage_count = 4
    microbatches = 4
    schedule_name = "Interleaved1F1B"
    mesh = init_device_mesh("cuda", (world // pp, pp), mesh_dim_names=("dp", "pp"))
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        cast_forward_inputs=False,
    )
    pp_rank = mesh["pp"].get_local_rank()
    indices = _get_pp_rank_to_stage_indices_mapping(
        pp_rank, pp, schedule_name, stage_count
    )
    parts = []
    stages = []
    head = None
    for index in indices:
        if index == stage_count - 1:
            head = fully_shard(
                projection(record["weight"], args.cap, device),
                mesh=mesh["dp"],
                mp_policy=mp_policy,
                reshard_after_forward=False,
            )
        part = ReplayStage(record["weight"].size(1), device, head)
        root = fully_shard(part, mesh=mesh["dp"], mp_policy=mp_policy)
        root.set_allow_no_grad_reduce(True)
        root.set_force_sum_reduction_for_comms(True)
        root.set_gradient_divide_factor(1.0)
        parts.append(part)
        stages.append(
            MetadataSilentStage(
                part, index, stage_count, device, group=mesh["pp"].get_group()
            )
        )
    if head is not None:
        head.set_force_sum_reduction_for_comms(True)
        head.set_gradient_divide_factor(1.0)
    loss = MTPLoss(
        MTPLoss.Config(
            num_chunks=args.chunks,
            loss_weights=record["head_weights"][1:],
            use_cuda_ce=args.route != "default",
        ),
        compile_config=CompileConfig(
            enable=True, components=["loss"], backend="inductor"
        ),
    )
    if head is not None:
        loss.set_lm_head(head)
    schedule = _build_pipeline_schedule(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=world // pp,
            fsdp_backend="gfsdp2",
            pipeline_parallel_degree=pp,
            pipeline_parallel_schedule=schedule_name,
            pipeline_parallel_microbatch_size=args.batch,
        ),
        local_batch_size=args.batch * microbatches,
        stages=stages,
        loss_fn=loss,
    )
    loss.execution_scale = 1.0 / (microbatches * (world // pp))
    inputs = record["hidden"].permute(1, 2, 0, 3).contiguous() if 0 in indices else None
    targets = record["labels"]
    metadata = BatchMetadata(
        positions=record["positions"],
        pre_shift_target_counts=record["pre_shift_target_counts"],
    )
    arg_mbs = [(inputs,) if inputs is not None else () for _ in range(microbatches)]
    kwarg_mbs = [{"batch_metadata": metadata} for _ in range(microbatches)]

    def call():
        loss.reset_components()
        losses = [] if head is not None else None
        schedule.step(
            arg_mbs=arg_mbs,
            kwarg_mbs=kwarg_mbs,
            target_mbs=[targets] * microbatches if head is not None else None,
            losses=losses,
            loss_kwargs={"document_aware_loss": True},
            return_outputs=False,
        )
        if losses is not None:
            loss.keep_microbatches(losses)

    def reset():
        for part in parts:
            part.zero_grad(set_to_none=True)

    return head, call, reset, microbatches


def measure(args, device, world, stack):
    record, _, fixture = bench.fixture(args, device)
    if args.backend == "fsdp2":
        if args.route == "ce":
            from torchtitan.distributed import _fsdp2_head_reduce

            stack.enter_context(
                patch.object(
                    _fsdp2_head_reduce,
                    "reuse_head_reduce_scatter_input",
                    lambda *_: nullcontext(),
                )
            )
        arm = "baseline" if args.route == "default" else "cuda"
        with patch.object(bench, "make_head", native_fsdp_head):
            head, call, _ = bench.create_head_call(args, record, device, world, arm)

        def reset():
            head.weight.grad = None

        microbatches = 1
    else:
        if args.route == "ce":
            from torchtitan.distributed.gfsdp import _direct_head_dw

            stack.enter_context(
                patch.object(
                    _direct_head_dw, "select_direct_head_dw", lambda *a, **k: None
                )
            )
        head, call, reset, microbatches = pipeline_call(args, record, device, world)
    del record
    samples = bench.elapsed(
        call,
        device,
        device_memory_usage,
        args.warmup,
        args.samples,
        reset,
        dist.barrier,
    )
    reset()
    dist.barrier()
    profile = bench.profile_call(call, device, include_device=args.device_profile)
    expected_ce = (
        args.chunks * microbatches
        if head is not None and args.route != "default"
        else 0
    )
    expected_direct = (
        expected_ce if args.backend == "gfsdp2-pp" and args.route == "optimized" else 0
    )
    if (profile["cuda_ce_calls"], profile["direct_head_dw_calls"]) != (
        expected_ce,
        expected_direct,
    ):
        raise RuntimeError(f"Unexpected activation: {profile}")
    return {
        "fixture": fixture,
        "samples": samples,
        "profile": profile,
        "owns_head": head is not None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("fsdp2", "gfsdp2-pp"), required=True)
    parser.add_argument(
        "--route", choices=("default", "ce", "optimized"), required=True
    )
    parser.add_argument("--model", choices=bench.SHAPES, required=True)
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--cap", type=float, choices=(0.0, 30.0), default=30.0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device-profile", action="store_true")
    args = parser.parse_args()
    args.batch = bench.SHAPES[args.model][0]
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._inductor.config.triton.cudagraphs = False
    if args.backend == "gfsdp2-pp" and (world < 4 or world % 2):
        parser.error("The PP replay requires an even world size of at least four")
    dist.init_process_group("nccl", device_id=device)
    try:
        with ExitStack() as stack:
            result = measure(args, device, world, stack)
        result.update(
            rank=rank,
            world_size=world,
            torch_version=torch.__version__,
            torch_git=torch.version.git_version,
            gpu=torch.cuda.get_device_name(device),
            arguments={
                key: str(val) if isinstance(val, Path) else val
                for key, val in vars(args).items()
            },
        )
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"rank-{rank}.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
