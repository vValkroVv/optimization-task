"""Replay the vocab-parallel LM head using GIFT's loss, sharding, and PP schedule.

Verify mode compares the default and optimized routes in the same process group.
Time mode measures one route on the prepared production-tokenizer targets. The
weights and activations in those fixtures are seeded, and the PP trunk is bias-only.
"""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed import _functional_collectives as funcol
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard import _fsdp_param_group
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.parallel import loss_parallel
from torch.utils._python_dispatch import TorchDispatchMode

import benchmark as bench
from torchtitan.components import loss as loss_module
from torchtitan.components.loss import IGNORE_INDEX, MTPLoss
from torchtitan.config import CompileConfig, ParallelismConfig
from torchtitan.config.schema.protocols.sharding import Replicate as ReplicateSpec, Shard as ShardSpec
from torchtitan.distributed import gfsdp
from torchtitan.distributed.fsdp import (
    disable_fsdp_gradient_division,
    get_fsdp_param_groups,
    get_fsdp_reshard_after_forward_policy,
)
from torchtitan.distributed.gfsdp import _direct_head_dw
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
from torchtitan.models.common import regularization
from torchtitan.protocols.sharding import ShardingConfig
from torchtitan.tools.utils import device_memory_usage


ROOT = Path(__file__).resolve().parents[2]
DATA_RUN = ROOT / "runs/production-data-abcd"
FIXTURES = ROOT / "runs/head-frontier-nov/shape-matrix-1125/inputs"
SCHEDULE = "Interleaved1F1B"
MICROBATCHES = 4
FIXTURE_BATCH = {"100b": 2, "700b": 3}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_real_targets(provenance, labels):
    from streaming import LocalDataset

    source = json.loads((DATA_RUN / "data-002.json").read_text())
    data = DATA_RUN / "artifacts/raw/data-002"
    assert provenance["input_type"].startswith("real data-002 targets and positions;")
    assert len(provenance["rows"]) == labels.shape[0]
    tokenizer = Path(source["tokenizer"]["path"])
    assert tokenizer.name == "dclm-7b-128k_digit_tokenizer_FIM"
    assert source["tokenizer"]["vocab_size"] == 128256
    for name, digest in source["tokenizer"]["files"].items():
        assert sha256(tokenizer / name) == digest, name
    assert sha256(data / "train/index.json") == source["dataset"]["index_sha256"]
    dataset = LocalDataset(local=str(data), split="train")
    for row, target in zip(provenance["rows"], labels.cpu(), strict=True):
        raw = dataset[row["index"]]["tokens"]
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        ids = torch.frombuffer(bytearray(raw), dtype=torch.uint32).to(torch.int64)
        torch.testing.assert_close(target[:-1], ids[1:], rtol=0, atol=0)
        assert target[-1] == IGNORE_INDEX
    return {"data": str(data), "tokenizer": str(tokenizer), **source["tokenizer"]}


def workload(args, dims, device):
    if args.mode == "time":
        assert (FIXTURES / f"{args.model}.pt").is_file(), FIXTURES
        fixture_args = SimpleNamespace(
            fixtures=FIXTURES, model=args.model, batch=args.batch, seq=4096, chunks=args.chunks
        )
        record, _, receipt = bench.fixture(fixture_args, device)
        labels, positions = record["labels"], record["positions"]
        receipt["production_input"] = verify_real_targets(record["provenance"], labels)
        hidden = record["hidden"]
        if args.mtp_depth > 1:
            generator = torch.Generator(device=device).manual_seed(record["provenance"]["seed"] + 1)
            extra = torch.randn((args.mtp_depth - 1, *hidden.shape[1:]), dtype=hidden.dtype,
                                device=device, generator=generator)
            hidden = torch.cat((hidden, extra))
        weight = record["weight"]
        aux_weights = [record["head_weights"][1]] * args.mtp_depth
    else:
        dp_rank = dims.get_mesh("fsdp").get_local_rank() if dims.dp_shard > 1 else 0
        generator = torch.Generator().manual_seed(4100 + dp_rank)
        hidden = torch.randn(args.mtp_depth + 1, args.batch, 24, 64, generator=generator)
        hidden = hidden.to(device=device, dtype=torch.bfloat16)
        weight = torch.randn(64, 64, generator=torch.Generator().manual_seed(472)) * 0.125
        labels = torch.randint(64, (args.batch, 24), generator=generator).to(device)
        labels[0, :4] = torch.tensor([0, 7, 31, 63], device=device)
        labels[:, 5::7] = IGNORE_INDEX
        positions = torch.arange(24, device=device).remainder(19).expand_as(labels)
        aux_weights = [0.25] * args.mtp_depth
        if args.mtp_depth == 10:
            aux_weights[2] = 0.0
        receipt = {"seed": 4100 + dp_rank}
    counts = labels.ne(IGNORE_INDEX).sum(-1) + 1
    if args.mode == "time":
        counts = record["pre_shift_target_counts"]
    batch = bench.replay_metadata(labels, counts, positions, args.mtp_depth)
    receipt.update(hidden_shape=list(hidden.shape), weight_shape=list(weight.shape),
                   main_target_count=int(labels.ne(IGNORE_INDEX).sum()),
                   target_digest=bench.sampled_digest(labels), mtp_weights=aux_weights)
    return hidden.permute(1, 2, 0, 3).contiguous(), labels, batch, weight, aux_weights, receipt


class ReplayPart(nn.Module):
    def __init__(self, width, device, head, tp_mesh):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(width, device=device))
        self.lm_head = head
        self.tp_mesh = tp_mesh
        self.hidden_grads = None

    def forward(self, inputs, batch_metadata=None):
        hidden = inputs + self.bias.to(inputs.dtype)
        if self.lm_head is None:
            return hidden
        hidden = hidden.movedim(2, 0).contiguous()
        if self.hidden_grads is not None and hidden.requires_grad:
            hidden.register_hook(lambda grad: self.hidden_grads.append(grad.detach()))
        return DTensor.from_local(hidden, self.tp_mesh, (Replicate(),), run_check=False)


def make_head(args, dims, device, weight):
    activation = dense_activation_placement(tp=ReplicateSpec())
    with torch.device("meta"):
        head = Unembedding.Config(
            in_features=weight.shape[1], out_features=weight.shape[0], logit_softcap=args.cap,
            sharding_config=ShardingConfig(
                state_shardings={"weight": dense_param_placement(tp=ShardSpec(0))},
                in_src_shardings={"input": activation},
                in_dst_shardings={"input": activation},
                out_dst_shardings=dense_activation_placement(tp=ShardSpec(-1)),
            ),
        ).build()
    head.parallelize(dims)
    head.to_empty(device=device)
    tp_mesh = dims.get_mesh("tp")
    with torch.no_grad():
        head.weight.to_local().copy_(weight.chunk(dims.tp, dim=0)[tp_mesh.get_local_rank()])
    assert head.weight.placements == (Shard(0),)
    assert head.weight.device_mesh is tp_mesh
    return head


def make_arm(args, parallelism, dims, device, data, optimized):
    inputs, labels, batch, weight, aux_weights, _ = data
    tp_mesh = dims.get_mesh("tp")
    if args.pp == 2:
        pp_group = dims.get_mesh("pp").get_group()
        indices = _get_pp_rank_to_stage_indices_mapping(dist.get_rank(pp_group), 2, SCHEDULE, 4)
        last = 3
    else:
        indices, last = [0], 0
    shard = gfsdp.fully_shard if args.backend == "gfsdp2" else fully_shard
    precision = gfsdp.MixedPrecisionPolicy if args.backend == "gfsdp2" else MixedPrecisionPolicy
    shard_options = dict(
        mesh=dims.get_mesh("fsdp"),
        reshard_after_forward=get_fsdp_reshard_after_forward_policy(
            parallelism.fsdp_reshard_after_forward, args.pp == 2,
        ),
        mp_policy=precision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                            cast_forward_inputs=False),
    )
    parts, stages = [], []
    head = tail = None
    for index in indices:
        if index == last:
            head = make_head(args, dims, device, weight)
            # Degree-one FSDP supplies the production mixed-precision policy in pure TP.
            shard(head, **shard_options)
        part = ReplayPart(weight.shape[1], device, head if index == last else None, tp_mesh)
        if args.backend == "gfsdp2":
            shard(part, **{**shard_options, "reshard_after_forward": None})
            if args.pp == 2:
                part.set_allow_no_grad_reduce(True)
            elif head is not None:
                head.set_own_grad_buffer()
        else:
            shard(part, **shard_options)
        disable_fsdp_gradient_division(part)
        for module in (part, part.lm_head):
            if module is not None:
                assert all(group.gradient_divide_factor == 1.0
                           for group in get_fsdp_param_groups(module, initialize=False))
        parts.append(part)
        if index == last:
            tail = part
        if args.pp == 2:
            stages.append(MetadataSilentStage(part, index, 4, device, group=pp_group))

    criterion = MTPLoss.Config(
        num_chunks=args.chunks, loss_weights=aux_weights, use_cuda_ce=optimized,
    ).build(compile_config=CompileConfig(enable=args.mode == "time", components=["loss"],
                                         backend="inductor"))
    criterion.execution_scale = 1 / (MICROBATCHES * dims.dp_shard)
    if head is not None:
        criterion.set_lm_head(head)
    schedule = _build_pipeline_schedule(
        parallelism=parallelism, local_batch_size=args.batch * MICROBATCHES,
        stages=stages, loss_fn=criterion,
    ) if stages else None
    parameters = [param for part in parts for param in part.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=0.00022, betas=(0.9, 0.95), eps=1e-20,
                                  weight_decay=2.2e-05, fused=True, foreach=False)

    def forward_backward():
        criterion.reset_components()
        losses = []
        with loss_parallel():
            if schedule is None:
                for _ in range(MICROBATCHES):
                    loss = criterion(tail(inputs), labels, batch_metadata=batch)
                    loss.backward()
                    losses.append(loss.detach())
            else:
                schedule.step(
                    arg_mbs=[(inputs,) if 0 in indices else ()] * MICROBATCHES,
                    kwarg_mbs=[{"batch_metadata": batch}] * MICROBATCHES,
                    target_mbs=[labels] * MICROBATCHES if tail is not None else None,
                    losses=losses, return_outputs=False,
                )
        return losses

    return SimpleNamespace(
        train=forward_backward, optimizer=optimizer, parameters=parameters, head=head, tail=tail,
    )


def group_metadata(group):
    if isinstance(group, str):
        group = torch._C._distributed_c10d._resolve_process_group(group)
    elif isinstance(group, torch.ScriptObject):
        group = dist.ProcessGroup.unbox(group)
    return {"name": group.group_name, "ranks": dist.get_process_group_ranks(group)}


def describe(value):
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype),
                "bytes": value.numel() * value.element_size()}
    if isinstance(value, torch.ScriptObject):
        name = value._type().qualified_name().rsplit(".", 1)[-1]
        if name == "ProcessGroup":
            return group_metadata(value)
        if name == "ReduceOp":
            op = dist.ReduceOp.RedOpType(value.op()).name
            if op == "PREMUL_SUM":
                return {"name": op, "factor_capture": "unavailable_from_boxed_c10d"}
            return op
        raise TypeError(f"Unsupported c10d argument {name}")
    if isinstance(value, (tuple, list)):
        return [describe(item) for item in value]
    if value is None or isinstance(value, (bool, float, int, str)):
        return value
    raise TypeError(f"Unsupported c10d argument {type(value).__qualname__}")


class CollectiveTape(TorchDispatchMode):
    def __init__(self):
        self.events = []
        self._inside_all_reduce = False

    @contextmanager
    def capture(self):
        all_reduce = funcol.all_reduce

        def observe(tensor, reduceOp, group, tag=""):
            self.events.append(dict(
                operation="_c10d_functional::all_reduce", input=describe(tensor),
                reduce_op=reduceOp.lower(), group_name=group_metadata(funcol._resolve_group_name(group, tag)),
            ))
            self._inside_all_reduce = True
            try:
                return all_reduce(tensor, reduceOp, group, tag)
            finally:
                self._inside_all_reduce = False

        # DTensor's native loss handlers can submit reductions outside the dispatcher mode.
        with patch.object(funcol, "all_reduce", observe), self:
            yield self

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        operation = func._schema.name
        if self._inside_all_reduce and operation == "_c10d_functional::all_reduce":
            return func(*args, **kwargs)
        submit = func.namespace == "c10d" or (
            func.namespace == "_c10d_functional"
            and operation.rsplit("::", 1)[-1] not in {"wait_tensor", "_wrap_tensor_autograd"}
        )
        if submit:
            fields = {field.name: value for field, value in zip(func._schema.arguments, args)}
            fields.update(kwargs)
            self.events.append({
                "operation": operation,
                **{name: group_metadata(value) if name == "group_name" else describe(value)
                   for name, value in fields.items()},
            })
        return func(*args, **kwargs)


def nccl_trace():
    return json.loads(torch._C._distributed_c10d._dump_nccl_trace_json(True, False))


def nccl_since(record_id):
    trace = nccl_trace()
    entries = [event for event in trace.get("entries", []) if event["record_id"] > record_id]
    if entries:
        assert entries[0]["record_id"] == record_id + 1, "NCCL recorder ring lost the start of the step"
    keys = ("process_group", "profiling_name", "input_sizes", "input_dtypes",
            "output_sizes", "output_dtypes", "is_p2p")
    return [{**{key: event[key] for key in keys}, "group_ranks": json.loads(
        trace["pg_config"][event["process_group"][0]]["ranks"]),
    } for event in entries]


def observe_activation(arm, args, stack):
    counts = dict(cuda_ce_tp=0, gfsdp_direct_writes=0, native_head_rs=0,
                  native_head_packs=0, native_head_reused=0)
    if arm.head is None:
        return counts

    def count(original, key):
        def wrapped(*pos, **kw):
            counts[key] += 1
            return original(*pos, **kw)
        return wrapped

    stack.enter_context(patch.object(loss_module, "cuda_ce_tp", count(loss_module.cuda_ce_tp, "cuda_ce_tp")))
    if getattr(args, "mode", None) == "verify" and args.backend == "tp" and args.pp == 1:
        from torch.multiprocessing.reductions import StorageWeakRef

        storage_ref = None
        original_consume = loss_module._consume_tp_vocab_ce
        original_hidden_loss_chunk = regularization.hidden_loss_chunk

        def observe_tp_consume(*pos, **kw):
            nonlocal storage_ref
            result = original_consume(*pos, **kw)
            assert result is not None, "TP CUDA CE fell back during lifetime verification"
            storage = result[0].to_local().untyped_storage()
            storage_ref = StorageWeakRef(storage)
            return result

        @contextmanager
        def check_previous_chunk_storage(*pos, **kw):
            with original_hidden_loss_chunk(*pos, **kw):
                if storage_ref is not None:
                    assert storage_ref.expired(), (
                        "previous TP dlogits storage is live at the next projection"
                    )
                yield

        stack.enter_context(patch.object(loss_module, "_consume_tp_vocab_ce", observe_tp_consume))
        stack.enter_context(
            patch.object(regularization, "hidden_loss_chunk", check_previous_chunk_storage)
        )
    if args.backend == "gfsdp2":
        writer = _direct_head_dw.DirectHeadDw
        stack.enter_context(patch.object(writer, "write", count(writer.write, "gfsdp_direct_writes")))
    elif args.backend == "fsdp2":
        (head_group,) = get_fsdp_param_groups(arm.head, initialize=False)
        (head_param,) = head_group.fsdp_params
        ptr = None
        reduce, pack, scatter = _fsdp_param_group.foreach_reduce, torch._chunk_cat, dist.reduce_scatter_single

        def observe_reduce(params, grads, *pos, **kw):
            nonlocal ptr
            is_head = head_param in params
            if is_head:
                assert len(params) == len(grads) == 1 and grads[0].dtype == torch.float32
                grad = grads[0]
                ptr = (grad.to_local() if isinstance(grad, DTensor) else grad).data_ptr()
            try:
                return reduce(params, grads, *pos, **kw)
            finally:
                if is_head:
                    ptr = None

        def observe_pack(*pos, **kw):
            counts["native_head_packs"] += ptr is not None
            return pack(*pos, **kw)

        def observe_scatter(output, input, *pos, **kw):
            if ptr is not None:
                counts["native_head_rs"] += 1
                counts["native_head_reused"] += input.data_ptr() == ptr
            return scatter(output, input, *pos, **kw)

        stack.enter_context(patch.object(_fsdp_param_group, "foreach_reduce", observe_reduce))
        stack.enter_context(patch.object(torch, "_chunk_cat", observe_pack))
        stack.enter_context(patch.object(dist, "reduce_scatter_single", observe_scatter))
    return counts


def check_activation(arm, args, counts, optimized):
    expected = MICROBATCHES * args.chunks if arm.head is not None and optimized else 0
    assert counts["cuda_ce_tp"] == expected, counts
    if arm.head is not None and args.backend == "gfsdp2":
        assert (counts["gfsdp_direct_writes"] > 0) == optimized, counts
    if arm.head is not None and args.backend == "fsdp2":
        assert counts["native_head_rs"] > 0, counts
        assert counts["native_head_reused"] == (counts["native_head_rs"] if optimized else 0), counts
        assert counts["native_head_packs"] == (0 if optimized else counts["native_head_rs"]), counts


def snapshot(tensor):
    tensor = tensor.detach()
    with torch.no_grad():
        while isinstance(tensor, (DTensor, gfsdp.RaggedShardDTensor)):
            tensor = tensor.to_local()
    return tensor.cpu().clone()


def check_local_head_adamw(optimizer, parameter, weight_before, state_before):
    device = parameter.device
    local_parameter = nn.Parameter(weight_before.to(device))
    local_parameter.grad = snapshot(parameter.grad).to(device)
    options = optimizer.defaults.copy()
    decoupled = options.pop("decoupled_weight_decay", True)
    assert decoupled
    replay = torch.optim.AdamW([local_parameter], **options)
    replay.state[local_parameter] = {key: value.to(device) for key, value in state_before.items()}
    replay.step()
    torch.testing.assert_close(snapshot(local_parameter), snapshot(parameter), atol=0, rtol=0)
    torch.testing.assert_close(
        {key: snapshot(value) for key, value in replay.state[local_parameter].items()},
        {key: snapshot(value) for key, value in optimizer.state[parameter].items()},
        atol=0, rtol=0,
    )


def verify_arm(arm, args):
    receipts, tensors = [], []
    head = arm.head.weight if arm.head is not None and args.backend == "gfsdp2" else None
    head_index = None
    if head is not None:
        head_index = next(i for i, param in enumerate(arm.parameters) if param is head)
    for step in range(3):
        arm.optimizer.zero_grad(set_to_none=True)
        if arm.tail is not None:
            arm.tail.hidden_grads = [] if step else None
        tape = CollectiveTape()
        cursor = max((event["record_id"] for event in nccl_trace().get("entries", [])), default=-1)
        weights = [snapshot(param) for param in arm.parameters]
        if step and head is not None:
            head_state = {key: snapshot(value) for key, value in arm.optimizer.state[head].items()}
        with ExitStack() as stack:
            activation = observe_activation(arm, args, stack)
            with tape.capture():
                losses = arm.train()
                arm.optimizer.step()
        nccl = nccl_since(cursor)
        receipts.append({"c10d": tape.events, "nccl": nccl, "activation": activation})
        if step:
            if head_index is not None:
                check_local_head_adamw(arm.optimizer, head, weights[head_index], head_state)
                receipts[-1]["head_adamw_exact_parameter_index"] = head_index
            after = [snapshot(param) for param in arm.parameters]
            state = arm.optimizer.state
            tensors.append(dict(
                loss=[snapshot(loss) for loss in losses],
                dH=[snapshot(grad) for grad in arm.tail.hidden_grads] if arm.tail is not None else [],
                gradients=[snapshot(param.grad) for param in arm.parameters],
                weights=after,
                updates=[new - old for new, old in zip(after, weights, strict=True)],
                exp_avg=[snapshot(state[param]["exp_avg"]) for param in arm.parameters],
                exp_avg_sq=[snapshot(state[param]["exp_avg_sq"]) for param in arm.parameters],
                optimizer_step=[snapshot(state[param]["step"]) for param in arm.parameters],
            ))
    return receipts, tensors


def compare_steps(baseline, candidate, baseline_tensors, candidate_tensors, args, owns_head, tp):
    tolerances = {"loss": (1e-5, 1e-3), "dH": (2e-5, 2e-2), "gradients": (2e-4, 2e-2),
                  "weights": (2e-4, 2e-2), "updates": (2e-5, 2e-2), "exp_avg": (2e-5, 2e-2),
                  "exp_avg_sq": (1e-7, 3e-2), "optimizer_step": (0, 0)}
    numerical = []
    for before, after, before_values, after_values in zip(
        baseline[1:], candidate[1:], baseline_tensors, candidate_tensors, strict=True,
    ):
        for layer in ("c10d", "nccl"):
            left, right = before[layer], after[layer]
            assert left and len(left) == len(right), (layer, len(left), len(right))
            for idx, (expected, actual) in enumerate(zip(left, right, strict=True)):
                assert expected == actual, (layer, idx, expected, actual)
        assert any(event["is_p2p"] for event in before["nccl"]) == (args.pp == 2)
        if owns_head:
            assert len(before_values["loss"]) == len(before_values["dH"]) == MICROBATCHES
            tp_reductions = [event for event in before["c10d"]
                             if event["operation"] == "_c10d_functional::all_reduce"
                             and event["group_name"] == tp]
            ops = [event["reduce_op"].lower() for event in tp_reductions]
            assert ops.count("max") == MICROBATCHES * args.chunks * (args.mtp_depth + 1), ops
            assert all(ops[idx + 1:idx + 3] == ["sum", "sum"]
                       for idx, op in enumerate(ops) if op == "max"), ops
        direct_head_index = None
        if after["activation"]["gfsdp_direct_writes"]:
            direct_head_index = after["head_adamw_exact_parameter_index"]
            assert before["head_adamw_exact_parameter_index"] == direct_head_index
        errors = {}
        for kind, (atol, rtol) in tolerances.items():
            max_abs = 0.0
            for index, (expected, actual) in enumerate(zip(before_values[kind], after_values[kind], strict=True)):
                max_abs = max(max_abs, float((actual.float() - expected.float()).abs().max()))
                if index == direct_head_index and kind in ("updates", "exp_avg", "exp_avg_sq"):
                    # The routes accumulate dW at different precision. Check each
                    # update and its moments bitwise against its own fused AdamW
                    # replay, and report the resulting cross-route differences.
                    continue
                torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, msg=lambda msg: f"{kind}: {msg}")
            errors[kind] = max_abs
        numerical.append(errors)
    return numerical


def measure(arm, args, device, optimized):
    def step():
        arm.train()
        if not args.head_only:
            arm.optimizer.step()

    def reset():
        arm.optimizer.zero_grad(set_to_none=True)

    samples = bench.elapsed(step, device, device_memory_usage, args.warmup, args.samples,
                            reset, dist.barrier)
    reset()
    with ExitStack() as stack:
        activation = observe_activation(arm, args, stack)
        step()
    check_activation(arm, args, activation, optimized)
    return {"samples": samples, "activation": activation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("verify", "time"), required=True)
    parser.add_argument("--backend", choices=("tp", "fsdp2", "gfsdp2"), required=True)
    parser.add_argument("--tp", type=int, choices=(2, 4, 8), required=True)
    parser.add_argument("--pp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--route", choices=("default", "optimized"))
    parser.add_argument("--model", choices=FIXTURE_BATCH, default="100b")
    parser.add_argument("--mtp-depth", type=int, choices=(1, 10), default=1)
    parser.add_argument("--cap", type=float, default=30.0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--head-only", action="store_true", help="Time forward and backward without AdamW")
    args = parser.parse_args()
    if (args.route is not None) != (args.mode == "time"):
        parser.error("--route is required in time mode, which runs one variant per launch")
    if (args.backend == "tp" and args.pp != 1) or (args.backend != "tp" and args.tp != 2):
        parser.error("Use pure TP2/4/8 or TP2 with DP2 and PP1/2")
    if args.mode == "verify" and int(os.environ.get("TORCH_FR_BUFFER_SIZE", "0")) < 2048:
        parser.error("verify mode needs TORCH_FR_BUFFER_SIZE=2048 or larger")
    args.batch = FIXTURE_BATCH[args.model] if args.mode == "time" else 1
    args.chunks = 8 if args.mode == "time" else 2
    dp = 1 if args.backend == "tp" else 2
    world = int(os.environ["WORLD_SIZE"])
    assert world == args.tp * dp * args.pp
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=150), device_id=device)
    try:
        parallelism = ParallelismConfig(
            fsdp_backend="gfsdp2" if args.backend == "gfsdp2" else "fsdp2",
            data_parallel_shard_degree=dp, tensor_parallel_degree=args.tp,
            pipeline_parallel_degree=args.pp, pipeline_parallel_schedule=SCHEDULE,
            pipeline_parallel_microbatch_size=args.batch, enable_sequence_parallel=False,
        )
        dims = ParallelDims.from_config(parallelism, world)
        dims.build_mesh()
        data = workload(args, dims, device)
        rank = dist.get_rank()
        receipt = {"rank": rank, "torch": torch.__version__, "torch_revision": torch.version.git_version,
                   "nccl": torch.cuda.nccl.version(), "cuda": torch.version.cuda,
                   "device": torch.cuda.get_device_name(device), "settings": vars(args).copy(),
                   "microbatches": MICROBATCHES, "fixture": data[-1], "dp_gradient_divide_factor": 1.0}
        receipt["groups"] = {
            axis: group_metadata(mesh.get_group()) for axis in ("tp", "fsdp", "pp")
            if (mesh := dims.get_optional_mesh(axis)) is not None
        }
        receipt["settings"]["out"] = str(args.out)
        args.out.mkdir(parents=True, exist_ok=True)
        output = args.out / f"rank-{rank}.json"
        if args.mode == "verify":
            results = []
            for route in ("default", "optimized"):
                arm = make_arm(args, parallelism, dims, device, data, route == "optimized")
                steps, tensors = verify_arm(arm, args)
                receipt[route] = steps
                output.write_text(json.dumps(receipt, indent=2) + "\n")
                for step in steps[1:]:
                    check_activation(arm, args, step["activation"], route == "optimized")
                results.append((steps, tensors))
                owns_head = arm.head is not None
                del arm
            receipt["numerical_max_abs"] = compare_steps(
                results[0][0], results[1][0], results[0][1], results[1][1],
                args, owns_head, receipt["groups"]["tp"],
            )
            receipt["verification"] = "pass"
        else:
            optimized = args.route == "optimized"
            arm = make_arm(args, parallelism, dims, device, data, optimized)
            receipt.update(measure(arm, args, device, optimized))
        output.write_text(json.dumps(receipt, indent=2) + "\n")
    except Exception:
        traceback.print_exc()
        raise
    else:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
