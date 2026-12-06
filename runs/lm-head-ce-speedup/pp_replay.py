"""Compare GIFT's reference loss and CUDA CE on eight pipeline replay ranks."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from torchtitan.components import loss as loss_module
from torchtitan.components.batch import prepare_batch_metadata
from torchtitan.components.loss import IGNORE_INDEX, MTPLoss
from torchtitan.config import CompileConfig, ParallelismConfig
from torchtitan.config.schema.protocols.sharding import Replicate, Shard
from torchtitan.distributed import gfsdp
from torchtitan.distributed.fsdp import (
    disable_fsdp_gradient_division,
    get_fsdp_reshard_after_forward_policy,
)
from torchtitan.distributed.parallel_dims import ParallelDims
from torchtitan.distributed.pipeline_parallel import (
    MetadataSilentStage,
    _build_pipeline_schedule,
    _get_pp_rank_to_stage_indices_mapping,
)
from torchtitan.models.common.decoder_blocks.sharding import (
    dense_activation_placement,
    dense_param_placement,
)
from torchtitan.models.common.embeddings.token_debeddings import Unembedding
from torchtitan.protocols.sharding import ShardingConfig

TASK = Path(__file__).resolve().parents[2]
sys.path[1:1] = [
    str(TASK / "runs/lm-head-ce-speedup"),
    str(TASK / "runs/head-frontier-nov/shape-matrix"),
]

from benchmark import sampled_digest  # noqa: E402
from matrix_fixture import VOCAB, load_inputs  # noqa: E402
from tp_vocab import (  # noqa: E402
    CollectiveTape,
    group_metadata,
    nccl_since,
    nccl_trace,
    observe_activation,
    sha256,
)

SCHEDULE = "Interleaved1F1B"
SOFTCAP = 30.0
TORCH_REVISION = "8b353065ce260336c5fdfa74d754e8bd9b91b062"
TOLERANCES = {
    "loss": (1e-5, 1e-3),
    "hidden_gradients": (2e-5, 2e-2),
    "parameter_gradients": (2e-4, 2e-2),
}


class ReplayPart(nn.Module):
    def __init__(self, width, device, head):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(width, device=device))
        self.lm_head = head

    def forward(self, inputs, batch_metadata=None):
        hidden = inputs + self.bias
        return hidden.movedim(2, 0).contiguous() if self.lm_head is not None else hidden


class ObservedStage(MetadataSilentStage):
    hidden_grads = None

    def forward_one_chunk(self, fwd_chunk_id, args, kwargs=None, save_forward_output=True):
        output = super().forward_one_chunk(fwd_chunk_id, args, kwargs, save_forward_output)
        if self.hidden_grads is not None:
            output.register_hook(
                lambda grad: self.hidden_grads.__setitem__(fwd_chunk_id, grad.detach())
            )
        return output


def load_workload(args, dims, device, indices, last):
    record = load_inputs("100b", args.fixture)
    provenance = record["provenance"]
    assert provenance["input_type"].startswith("real data-002 targets and positions;")
    assert provenance["model"] == "100b"
    dp_rank = dims.get_mesh("fsdp").get_local_rank()
    microbatches = 2 * dims.pp
    start = dp_rank * microbatches * args.seq
    targets, metadata, inputs, windows = [], [], [], []
    model = SimpleNamespace(training=True, _num_mtp_heads=1)
    for mb in range(microbatches):
        begin = start + mb * args.seq
        end = begin + args.seq
        tokens = slice(begin, end)
        labels = record["labels"][:, tokens].to(device).clone()
        positions = record["positions"][:, tokens].to(device)
        labels[:, -1] = IGNORE_INDEX
        labels.masked_fill_(labels >= args.vocab, IGNORE_INDEX)
        main_counts = labels.ne(IGNORE_INDEX).sum(-1)
        mtp_counts = MTPLoss._shift_labels(labels, 1, positions).ne(IGNORE_INDEX).sum(-1)
        assert main_counts.min().item() > 0 and mtp_counts.min().item() > 0
        metadata.append(prepare_batch_metadata(
            {"positions": positions, "pre_shift_target_counts": main_counts}, labels,
            [model], positions=positions, token_mask=None,
        ))
        targets.append(labels)
        inputs.append(
            (record["hidden"][:, :, tokens].permute(1, 2, 0, 3).contiguous().to(device),)
            if 0 in indices else ()
        )
        windows.append({
            "sequence": [begin, end],
            "main_targets_per_row": main_counts.tolist(),
            "mtp1_targets_per_row": mtp_counts.tolist(),
        })
    weight = record["weight"][:args.vocab] if last in indices else None
    receipt = {
        "path": str(args.fixture.resolve()),
        "provenance": provenance,
        "weight_shape": [args.vocab, record["hidden"].shape[-1]],
        "hidden_microbatch_shape": [2, args.seq, 2, record["hidden"].shape[-1]],
        "head_weights": record["head_weights"],
        "sequence_windows": windows,
        "batch_row_count": targets[0].shape[0],
        "cropped_final_labels_are_ignored": True,
        "labels_outside_vocabulary_prefix_are_ignored": args.vocab != VOCAB,
        "target_sample_sha256": sampled_digest(torch.stack(targets)),
    }
    return SimpleNamespace(
        weight=weight, aux_weights=record["head_weights"][1:],
        width=record["hidden"].shape[-1], targets=targets, inputs=inputs,
        kwargs=[{"batch_metadata": batch} for batch in metadata], receipt=receipt,
    )


def make_head(weight, dims, device):
    activation = dense_activation_placement(tp=Replicate())
    with torch.device("meta"):
        head = Unembedding.Config(
            in_features=weight.shape[1], out_features=weight.shape[0],
            bias=False, logit_softcap=SOFTCAP,
            sharding_config=ShardingConfig(
                state_shardings={"weight": dense_param_placement(tp=Shard(0))},
                in_src_shardings={"input": activation},
                in_dst_shardings={"input": activation},
                out_dst_shardings=dense_activation_placement(tp=Shard(-1)),
            ),
        ).build()
    head.parallelize(dims)
    head.weight = nn.Parameter(weight.to(device=device, dtype=torch.float32))
    return head


def make_arm(args, parallelism, dims, device, data, indices, candidate):
    stages, parts, named_parameters = [], [], {}
    head = tail = None
    total_stages = 2 * dims.pp
    group = dims.get_mesh("pp").get_group()
    is_gfsdp = args.wrapper == "gfsdp2"
    shard = gfsdp.fully_shard if is_gfsdp else fully_shard
    policy = gfsdp.MixedPrecisionPolicy if is_gfsdp else MixedPrecisionPolicy
    shard_options = {
        "mesh": dims.get_mesh("fsdp"),
        "mp_policy": policy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
            cast_forward_inputs=False,
        ),
        "reshard_after_forward": get_fsdp_reshard_after_forward_policy(
            parallelism.fsdp_reshard_after_forward, True,
        ),
    }
    for index in indices:
        part_head = None
        if index == total_stages - 1:
            head = part_head = shard(make_head(data.weight, dims, device), **shard_options)
            wrapper, original, contract_dims = head._parallelized_forward_contract
            assert head.forward is wrapper and original.__func__ is Unembedding.forward
            assert contract_dims is dims and dims.pp_enabled and not dims.tp_enabled
        part = ReplayPart(data.width, device, part_head)
        shard(part, **shard_options)
        if is_gfsdp:
            part.set_allow_no_grad_reduce(True)
        disable_fsdp_gradient_division(part)
        parts.append(part)
        stage = ObservedStage(part, index, total_stages, device, group=group)
        stages.append(stage)
        if stage.is_last:
            tail = stage
        named_parameters.update({f"{index}.{name}": param for name, param in part.named_parameters()})

    loss = MTPLoss.Config(
        num_chunks=args.chunks, loss_weights=data.aux_weights, use_cuda_ce=candidate,
    ).build(compile_config=CompileConfig(
        enable=args.compile_loss, components=["loss"], backend="inductor",
    ))
    loss.execution_scale = 1 / (len(data.inputs) * dims.dp_shard)
    if head is not None:
        loss.set_lm_head(head)
    schedule = _build_pipeline_schedule(
        parallelism=parallelism, local_batch_size=len(data.inputs) * data.targets[0].size(0),
        stages=stages, loss_fn=loss,
    )

    def step():
        for part in parts:
            part.zero_grad(set_to_none=True)
        loss.reset_components()
        losses = []
        schedule.step(
            arg_mbs=data.inputs, kwarg_mbs=data.kwargs,
            target_mbs=data.targets if tail is not None else None, losses=losses,
            loss_kwargs={"document_aware_loss": True}, return_outputs=False,
        )
        return losses

    return SimpleNamespace(
        step=step, head=head, tail=tail, named_parameters=named_parameters,
        schedule=type(schedule).__name__,
    )


@torch.no_grad()
def parameter_snapshot(param):
    assert param.grad is not None and param.grad.dtype == torch.float32
    grad = param.grad.detach()
    while isinstance(grad, (torch.distributed.tensor.DTensor, gfsdp.RaggedShardDTensor)):
        grad = grad.to_local()
    return grad.to(device="cpu", copy=True)


def replay_arm(arm, args, device, backend):
    for _ in range(args.warmup):
        arm.step()
    torch.cuda.synchronize(device)
    dist.barrier(device_ids=[device.index])
    cursor = max((event["record_id"] for event in nccl_trace().get("entries", [])), default=-1)
    tape = CollectiveTape()
    ce_caps = []
    consume = loss_module.cuda_ce

    def count_ce(logits, labels, scales, cap):
        ce_caps.append(cap)
        return consume(logits, labels, scales, cap)

    if arm.tail is not None:
        arm.tail.hidden_grads = {}
    with ExitStack() as stack:
        activation = observe_activation(arm, SimpleNamespace(backend=backend), stack)
        stack.enter_context(patch.object(loss_module, "cuda_ce", count_ce))
        with tape.capture():
            losses = arm.step()
    torch.cuda.synchronize(device)
    nccl = nccl_since(cursor)
    receipts = {
        "collectives": {"c10d": tape.events, "nccl": nccl},
        "activation": {**activation, "cuda_ce": len(ce_caps), "cuda_ce_caps": ce_caps},
        "parallelized_head_forward": arm.head is not None,
        "schedule": arm.schedule,
        "parameter_gradient_dtype": "torch.float32",
        "loss_per_microbatch": [value.item() for value in losses],
    }
    gradients = {
        "loss": {str(mb): loss.detach().cpu() for mb, loss in enumerate(losses)},
        "hidden_gradients": {
            str(mb): grad.cpu() for mb, grad in (arm.tail.hidden_grads or {}).items()
        } if arm.tail is not None else {},
        "parameter_gradients": {
            name: parameter_snapshot(param) for name, param in arm.named_parameters.items()
        },
    }
    return receipts, gradients


def compare_collection(baseline, candidate, dp_group):
    for layer in ("c10d", "nccl"):
        before, after = baseline[layer], candidate[layer]
        assert before and len(before) == len(after), (layer, len(before), len(after))
        for index, (expected, actual) in enumerate(zip(before, after, strict=True)):
            assert actual == expected, (layer, index, expected, actual)
    nccl = baseline["nccl"]
    p2p = [event for event in nccl if event["is_p2p"]]
    assert p2p, "The warmed trace has no pipeline P2P"
    if len(dp_group["ranks"]) > 1:
        operations = {event["profiling_name"] for event in nccl
                      if event["group_ranks"] == dp_group["ranks"]}
        assert any("all_gather" in operation for operation in operations), operations
        assert any("reduce_scatter" in operation for operation in operations), operations
    return {"c10d": len(baseline["c10d"]), "nccl": len(nccl), "p2p": len(p2p)}


def check_activation(activation, args, dp, owns_head, candidate):
    expected = args.chunks * 2 * args.pp if owns_head and candidate else 0
    assert activation["cuda_ce_caps"] == [SOFTCAP] * expected, activation
    assert activation["cuda_ce_tp"] == 0, activation
    assert activation["gfsdp_direct_writes"] == (expected if args.wrapper == "gfsdp2" else 0)
    if args.wrapper == "native" and dp > 1 and owns_head:
        assert activation["native_head_rs"] == 2 * args.pp, activation
        assert activation["native_head_reused"] == (2 * args.pp if candidate else 0), activation
        assert activation["native_head_packs"] == (0 if candidate else 2 * args.pp), activation
    else:
        assert activation["native_head_rs"] == activation["native_head_reused"] == 0, activation


def compare_values(before, after, microbatches, owns_head):
    expected_microbatches = microbatches if owns_head else 0
    assert len(before["loss"]) == len(before["hidden_gradients"]) == expected_microbatches
    if owns_head:
        assert all(grad[0].count_nonzero() and grad[1].count_nonzero()
                   for grad in before["hidden_gradients"].values())
    results = {}
    for kind, (atol, rtol) in TOLERANCES.items():
        assert before[kind].keys() == after[kind].keys(), kind
        tensors = {}
        for name, expected in before[kind].items():
            actual = after[kind][name]
            assert actual.shape == expected.shape and actual.dtype == expected.dtype, (kind, name)
            max_abs = 0.0
            # Full-vocabulary gradients are too large for a whole-tensor float temporary.
            for left, right in zip(expected.flatten().split(1 << 20),
                                   actual.flatten().split(1 << 20), strict=True):
                torch.testing.assert_close(right, left, atol=atol, rtol=rtol,
                                           msg=lambda message: f"{kind} {name}: {message}")
                max_abs = max(max_abs, (right.float() - left.float()).abs().max().item())
            tensors[name] = {"shape": list(actual.shape), "max_abs": max_abs}
        results[kind] = {"atol": atol, "rtol": rtol, "tensors": tensors}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pp", type=int, choices=(4, 8), required=True)
    parser.add_argument("--wrapper", choices=("native", "gfsdp2"), required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seq", type=int, default=64)
    parser.add_argument("--vocab", type=int, default=VOCAB)
    parser.add_argument("--chunks", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--compile-loss", action="store_true")
    args = parser.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    if world != 8:
        parser.error("Use torchrun with eight ranks")
    if args.chunks < 2 or not args.seq % args.chunks == 0 or not 4 <= args.seq <= 256:
        parser.error("Use a sequence of 4 to 256 tokens evenly split into at least two chunks")
    if not 2 <= args.vocab <= VOCAB or args.vocab % 2:
        parser.error("Use an even vocabulary size of 2 to 128256")
    if args.warmup < 1:
        parser.error("At least one step must settle the schedule and model before recording")
    os.environ.setdefault("TORCH_FR_BUFFER_SIZE", "8192")
    if int(os.environ["TORCH_FR_BUFFER_SIZE"]) < 2048:
        parser.error("TORCH_FR_BUFFER_SIZE must be at least 2048")
    if torch.version.git_version != TORCH_REVISION:
        parser.error(f"Expected PyTorch {TORCH_REVISION}, found {torch.version.git_version}")

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    assert torch.cuda.get_device_capability(device)[0] >= 9
    torch.backends.cuda.matmul.allow_tf32 = False
    dp = world // args.pp
    microbatches = 2 * args.pp
    backend = "fsdp2" if args.wrapper == "native" else "gfsdp2"
    dist.init_process_group("nccl", timeout=timedelta(seconds=240), device_id=device)
    rank = dist.get_rank()
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / f"rank-{rank}.json"
    receipt = {
        "rank": rank, "world_size": world, "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__, "torch_revision": torch.version.git_version,
        "cuda": torch.version.cuda, "nccl": torch.cuda.nccl.version(),
        "settings": {key: str(value) if isinstance(value, Path) else value
                     for key, value in vars(args).items()},
        "dp_shard": dp, "tp": 1, "mtp_depth": 1, "microbatches": microbatches,
        "stage_count": 2 * args.pp, "softcap": SOFTCAP, "param_dtype": "torch.bfloat16",
        "dp_gradient_divide_factor": 1.0, "reshard_after_forward": False,
        "trunk": "bias-only", "optimizer_steps": 0,
    }

    def save():
        temporary = output.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(output)

    try:
        parallelism = ParallelismConfig(
            fsdp_backend=backend, data_parallel_shard_degree=dp,
            pipeline_parallel_degree=args.pp, pipeline_parallel_schedule=SCHEDULE,
            pipeline_parallel_microbatch_size=2, enable_sequence_parallel=False,
        )
        dims = ParallelDims.from_config(parallelism, world)
        dims.build_mesh()
        pp_mesh, dp_mesh = dims.get_mesh("pp"), dims.get_mesh("fsdp")
        indices = _get_pp_rank_to_stage_indices_mapping(
            pp_mesh.get_local_rank(), args.pp, SCHEDULE, 2 * args.pp,
        )
        receipt["stages"] = indices
        receipt["groups"] = {"pp": group_metadata(pp_mesh.get_group()),
                             "fsdp": group_metadata(dp_mesh.get_group())}
        last = 2 * args.pp - 1
        data = load_workload(args, dims, device, indices, last)
        fixture_digest = [sha256(args.fixture) if rank == 0 else None]
        dist.broadcast_object_list(fixture_digest, src=0, device=device)
        receipt["fixture"] = {**data.receipt, "file_sha256": fixture_digest[0]}
        results = {}
        for route in ("baseline", "candidate"):
            arm = make_arm(args, parallelism, dims, device, data, indices, route == "candidate")
            receipt[route], results[route] = replay_arm(arm, args, device, backend)
            save()
            del arm
            gc.collect()
            torch.cuda.empty_cache()
        for route in ("baseline", "candidate"):
            check_activation(receipt[route]["activation"], args, dp, last in indices, route == "candidate")
        receipt["identical_collective_counts"] = compare_collection(
            receipt["baseline"]["collectives"], receipt["candidate"]["collectives"],
            receipt["groups"]["fsdp"],
        )
        receipt["numerical"] = compare_values(
            results["baseline"], results["candidate"], microbatches, last in indices,
        )
        receipt["verification"] = "pass"
        save()
        print(f"PP{args.pp} DP{dp} {args.wrapper} rank {rank}: parity and activation passed", flush=True)
    except Exception:
        receipt["verification"] = "failed"
        receipt["error"] = traceback.format_exc()
        save()
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
