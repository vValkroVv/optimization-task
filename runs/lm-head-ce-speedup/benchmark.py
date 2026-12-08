"""Measure ready-logits CE or an eight-rank native GIFT LM head."""

import argparse
from functools import cache
import hashlib
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
MATRIX = HERE.parent / "head-frontier-nov" / "shape-matrix"

ARMS = ("baseline", "cuda", "kindulov")
IGNORE = -100
SHAPES = {"100b": (2, 4096, 0.3), "700b": (3, 7168, 0.1)}
VOCAB = 128256
DONOR_REVISION = "b983803337dfcc34fdd571b38aaf5e01df583bbe"
CUDA_EVENT = "torchtitan::cuda_ce_consume"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sampled_digest(tensor):
    sample = (
        tensor.detach().reshape(-1)[::4093].clone(memory_format=torch.contiguous_format)
    ).view(torch.uint8)
    return hashlib.sha256(sample.cpu().numpy().tobytes()).hexdigest()


def load_kindulov():
    donor = TASK / "references" / "kindulov"
    manifest = json.loads((donor / "manifest.json").read_text())
    if manifest["revision"] != DONOR_REVISION:
        raise RuntimeError("The Kindulov source revision changed")
    hashes = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    for name in ("_softcap_cross_entropy", "softcap_cross_entropy"):
        relative = f"source/torchtitan/ops/{name}.py"
        path = donor / relative
        if sha(path) != hashes[relative]:
            raise RuntimeError(f"The Kindulov source digest changed: {path}")
        module_name = f"torchtitan.ops.{name}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return module.softcap_cross_entropy


def elapsed(call, device, memory_usage, warmup, samples, restore, synchronize_ranks):
    for _ in range(warmup):
        restore()
        call()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    restore()
    call()
    torch.cuda.synchronize(device)
    result = []
    for _ in range(samples):
        synchronize_ranks()
        restore()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        retry_before = torch.cuda.memory_stats(device)["num_alloc_retries"]
        start = time.perf_counter()
        call()
        submitted = time.perf_counter()
        torch.cuda.synchronize(device)
        end = time.perf_counter()
        stats = torch.cuda.memory_stats(device)
        non_torch, total = memory_usage(stats)
        result.append(
            {
                "wall_ms": (end - start) * 1000,
                "submit_ms": (submitted - start) * 1000,
                "final_wait_ms": (end - submitted) * 1000,
                "gift_total_peak_gib": total,
                "gift_non_torch_gib": non_torch,
                "allocated_peak_bytes": stats["allocated_bytes.all.peak"],
                "reserved_peak_bytes": stats["reserved_bytes.all.peak"],
                "allocator_retries": stats["num_alloc_retries"] - retry_before,
            }
        )
    return result


def noop():
    pass


def profile_call(call, device, include_device):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if include_device:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities, record_shapes=True) as trace:
        call()
        torch.cuda.synchronize(device)
    events = trace.key_averages()
    return {
        "linear_input_shapes": [
            list(event.input_shapes[0])
            for event in trace.events()
            if event.name == "aten::linear" and event.input_shapes
        ],
        "direct_head_dw_calls": sum(
            event.count for event in events if event.key == "_DirectHeadLinear"
        ),
        "cuda_ce_calls": sum(
            event.count for event in events if event.key == CUDA_EVENT
        ),
        "kindulov_ce_calls": sum(
            event.count for event in events if event.key == "_SoftcapCrossEntropy"
        ),
        "direct_dw_events": {
            event.key: event.count
            for event in events
            if "direct_head_dw" in event.key.lower()
        },
        "relevant_events": {
            event.key: {
                "count": event.count,
                "self_device_us": event.self_device_time_total,
            }
            for event in events
            if any(
                name in event.key.lower()
                for name in (
                    "cuda_ce",
                    "cross_entropy",
                    "chunk_cat",
                    "reduce_scatter",
                    "forward_kernel",
                    "backward_kernel",
                    "compiled",
                    "ordered",
                    "generic_cross",
                    "nccl",
                    "cublas",
                    "gemm",
                )
            )
        },
        "device_activities_included": include_device,
    }


def tensor_comparison(actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise RuntimeError("Output shape or dtype differs from the baseline")
    metrics = torch.zeros(4, dtype=torch.float64, device=actual.device)
    maximum = metrics.new_zeros(())
    for got, want in zip(
        actual.detach().reshape(-1).split(1 << 20),
        reference.detach().reshape(-1).split(1 << 20),
        strict=True,
    ):
        delta = got.float() - want.float()
        metrics += torch.stack(
            (
                delta.square().sum(dtype=torch.float64),
                want.float().square().sum(dtype=torch.float64),
                (got != want).sum(),
                (~torch.isfinite(got) | ~torch.isfinite(want)).sum(),
            )
        )
        maximum = torch.maximum(maximum, delta.abs().max().double())
    error, norm, unequal, nonfinite = metrics.tolist()
    maximum = float(maximum)
    return {
        "relative_l2": math.sqrt(error / norm)
        if norm and math.isfinite(error)
        else None,
        "max_abs": maximum if math.isfinite(maximum) else None,
        "unequal": int(unequal),
        "nonfinite": int(nonfinite),
        "elements": actual.numel(),
        "bitwise_sample_sha256": sampled_digest(actual),
        "baseline_bitwise_sample_sha256": sampled_digest(reference),
    }


def finite_within(metrics, limit):
    error = metrics["relative_l2"]
    return metrics["nonfinite"] == 0 and (
        (error is not None and error <= limit) or metrics["max_abs"] == 0
    )


def synthetic_fixture(args):
    batch, width, aux = SHAPES[args.model]
    generator = torch.Generator().manual_seed(2048)
    tokens = torch.randint(VOCAB, (batch, args.seq), generator=generator)
    rows = torch.arange(batch)[:, None]
    sequence = torch.arange(args.seq)[None, :]
    period = 503 + 83 * rows
    positions = sequence.remainder(period).to(torch.int32)
    supervised = sequence.remainder(29 + 13 * rows).ne(0)
    labels = torch.roll(tokens, -1, dims=1)
    labels.masked_fill_(~torch.roll(supervised, -1, dims=1), IGNORE)
    labels.masked_fill_(positions + 1 == period, IGNORE)
    labels[:, -1] = IGNORE
    valid = int(labels.ne(IGNORE).sum())

    def normal(shape, std):
        tensor = torch.empty(shape, dtype=torch.bfloat16)
        for tile in tensor.view(-1).split(1 << 20):
            tile.copy_(torch.randn(tile.shape, generator=generator).mul_(std))
        return tensor

    record = {
        "labels": labels,
        "positions": positions,
        "head_weights": [1.0, aux],
        "pre_shift_target_counts": supervised.sum(dim=-1),
        "hidden": normal((2, batch, args.seq, width), 1.0),
        "weight": normal((VOCAB, width), 0.006),
        "provenance": {
            "kind": "deterministic synthetic BF16 with packed targets",
            "seed": 2048,
        },
    }
    if args.model == "100b":
        record["z_hidden"] = normal((batch, args.seq, width), 1.0)
    return record, valid


def replay_metadata(labels, counts, positions, depth, *, sft_mode=True):
    from tests.utils import make_loss_metadata
    from torchtitan.components.batch import shift_mtp_labels

    target_positions = positions if sft_mode else None
    targets = tuple(
        shift_mtp_labels(labels, head, target_positions) for head in range(1, depth + 1)
    )
    return make_loss_metadata(labels, counts=counts, mtp_targets=targets)._replace(
        positions=positions
    )


def fixture(args, device, *, sft_mode=True):
    path = args.fixtures / f"{args.model}.pt" if args.fixtures else None
    if path:
        sys.path[1:1] = [str(MATRIX), str(MATRIX / "length-grid")]
        from matrix_fixture import load_inputs
        from replay import resize_inputs

        record = load_inputs(args.model, path)
        record, valid = resize_inputs(record, args.batch, args.seq, device)
    else:
        record, valid = synthetic_fixture(args)
    main = record["labels"].to(device)
    pos = record["positions"].to(device)
    main_counts = record.get("pre_shift_target_counts")
    if main_counts is None:
        # The real-data matrix fixture has complete, unpadded input rows.
        main_counts = (
            main.ne(IGNORE).sum(dim=-1)
            if sft_mode
            else torch.full_like(main[:, 0], main.size(1))
        )
    main_counts = main_counts.to(device)
    metadata = replay_metadata(main, main_counts, pos, 1, sft_mode=sft_mode)
    assert metadata.mtp_loss is not None
    shifted = metadata.mtp_loss.targets[..., 1]
    valid_mtp = int(shifted.ne(IGNORE).sum())
    record["labels"], record["positions"] = main, pos
    record["pre_shift_target_counts"] = main_counts
    counts = torch.cat((main_counts, shifted.ne(IGNORE).sum(dim=-1)))
    record["valid_target_counts"] = counts
    record["batch_metadata"] = metadata
    # Keep the original folded targets for the legacy sharding receipt.
    y = torch.cat((main, shifted))
    receipt = {
        "batch": args.batch,
        "seq": args.seq,
        "chunks_requested": args.chunks,
        "head_weights": record["head_weights"],
        "target_policy": "packed SFT" if sft_mode else "pretrain",
        "valid_target_counts": counts.tolist(),
        "physical_tokens": main.numel(),
        "valid_main": valid,
        "valid_mtp": valid_mtp,
        "fixture": str(path.resolve()) if path else None,
        "fixture_provenance": record["provenance"],
        "hidden_sample_sha256": sampled_digest(record["hidden"]),
        "weight_sample_sha256": sampled_digest(record["weight"]),
        "target_sample_sha256": sampled_digest(y),
        "normalization_sample_sha256": sampled_digest(counts),
    }
    return record, y, receipt


def ce_inputs(args, device):
    from torchtitan.components.batch import row_loss_weights

    if args.model == "odd":
        generator = torch.Generator().manual_seed(2048)
        logits = torch.randn((4, 7, 128253), generator=generator, dtype=torch.float32)
        logits = (logits * 12).to(device=device, dtype=torch.bfloat16)
        labels = torch.randint(logits.size(-1), logits.shape[:-1], generator=generator)
        labels[:, -1] = IGNORE
        labels[1, :-2] = IGNORE
        labels[3] = IGNORE
        labels = labels.to(device)
        counts = torch.tensor([7, 3, 6, 0], device=device)
        # The seeded fixture stores heads before batch rows.
        logits = logits.unflatten(0, (2, args.batch)).movedim(0, 2).contiguous()
        targets = labels.unflatten(0, (2, args.batch)).movedim(0, 2).contiguous()
        ce_weights = torch.stack(
            [
                row_loss_weights(head.ne(IGNORE), head_counts)
                for head, head_counts in zip(
                    labels.chunk(2), counts.chunk(2), strict=True
                )
            ],
            dim=-1,
        )
        return (
            logits,
            targets,
            (1.0, 0.3),
            ce_weights,
            {
                "fixture_provenance": {"seed": 2048, "kind": "odd-vocabulary smoke"},
                "valid_target_counts": counts.tolist(),
            },
        )
    record, _, receipt = fixture(args, device, sft_mode=args.fixtures is None)
    prepared = record["batch_metadata"].mtp_loss
    assert prepared is not None
    hidden = record["hidden"].to(device).movedim(0, 2)
    h_chunks = hidden.chunk(args.chunks, dim=1)
    part = 0 if args.part == "first" else len(h_chunks) - 1
    with torch.no_grad():
        logits = F.linear(
            h_chunks[part].contiguous(),
            record["weight"].to(device=device, dtype=torch.bfloat16),
        )
    receipt.update(
        part=part,
        chunk_widths=[c.size(1) for c in h_chunks],
        hidden_size=hidden.size(-1),
    )
    return (
        logits,
        prepared.targets.chunk(args.chunks, dim=1)[part].contiguous(),
        record["head_weights"],
        prepared.ce_weights.chunk(args.chunks, dim=1)[part].contiguous(),
        receipt,
    )


@cache
def compiled_softcap():
    from torchtitan.models.common.regularization import apply_softcap

    return torch.compile(apply_softcap, backend="inductor", fullgraph=True)


@cache
def compiled_baseline_ce():
    from torchtitan.components.loss import cross_entropy_loss

    return torch.compile(cross_entropy_loss, backend="inductor", fullgraph=True)


def kindulov_ce(donor, logits, targets, ce_weights, cap):
    row_sums = torch.stack(
        [
            donor(row, labels, cap)
            for row, labels in zip(logits.unbind(), targets.unbind(), strict=True)
        ]
    )
    # The donor returns row sums. Every eligible token in a given row
    # shares the prepared coefficient, which is zero for an ignored row.
    return (row_sums * ce_weights.amax(dim=1)).sum()


def ce_route(arm, targets, weights, ce_weights, cap):
    target_heads = targets.unbind(-1)
    weight_heads = ce_weights.unbind(-1)

    def weighted_sum(terms):
        return sum(term * weight for term, weight in zip(terms, weights, strict=True))

    if arm == "cuda":
        from torchtitan.components.loss import _ce_gradient_scales
        from torchtitan.ops.cuda_ce import cuda_ce

        scales = _ce_gradient_scales(ce_weights, 1.0, tuple(weights[1:]))

        def consume(logits):
            consumed = logits.detach()
            row_losses = cuda_ce(consumed, targets, scales, cap)
            terms = [
                (head_losses * head_ce_weights).sum()
                for head_losses, head_ce_weights in zip(
                    row_losses.unbind(-1), weight_heads, strict=True
                )
            ]
            return torch.stack(terms), consumed, row_losses, weighted_sum(terms)

        return consume

    if arm == "baseline":
        softcap, ce = compiled_softcap(), compiled_baseline_ce()
    else:
        donor = load_kindulov()

    def autograd_ce(logits):
        if arm == "baseline":
            values = logits if cap == 0 else softcap(logits, cap)
            terms = [
                ce(x, y, weights=ce_weight)
                for x, y, ce_weight in zip(
                    values.unbind(-2), target_heads, weight_heads, strict=True
                )
            ]
        else:
            terms = [
                kindulov_ce(donor, x, y, ce_weight, cap)
                for x, y, ce_weight in zip(
                    logits.unbind(-2), target_heads, weight_heads, strict=True
                )
            ]
        weighted = weighted_sum(terms)
        (grad,) = torch.autograd.grad(weighted, logits)
        return torch.stack(terms).detach(), grad.detach(), None, weighted.detach()

    return autograd_ce


def run_ce(args, device, memory_usage):
    logits, targets, weights, ce_weights, info = ce_inputs(args, device)
    working = torch.empty_like(logits, requires_grad=True)
    route = ce_route(args.arm, targets, weights, ce_weights, args.cap)

    def restore():
        with torch.no_grad():
            working.copy_(logits)

    def call():
        return route(working)

    series = elapsed(
        call, device, memory_usage, args.warmup, args.samples, restore, noop
    )
    restore()
    profile = profile_call(call, device, args.device_profile)
    expected = int(args.arm == "cuda")
    if profile["cuda_ce_calls"] != expected:
        raise RuntimeError(f"Expected {expected} CUDA CE calls, got {profile}")
    expected_donor = args.batch * len(weights) if args.arm == "kindulov" else 0
    if profile["kindulov_ce_calls"] != expected_donor:
        raise RuntimeError(f"Expected {expected_donor} donor CE calls, got {profile}")
    restore()
    sums, grad, row_losses, weighted = call()
    grad_aliases_input = grad.data_ptr() == working.data_ptr()
    if grad_aliases_input != (args.arm == "cuda"):
        raise RuntimeError(
            "The CE gradient did not follow its backend's ownership contract"
        )
    if grad_aliases_input:
        grad = grad.clone()
    ignored_nonzero = int(torch.count_nonzero(grad[targets == IGNORE]))
    result = {
        "samples": series,
        "activation": profile,
        "shape": list(logits.shape),
        "grad_aliases_input": grad_aliases_input,
        "ignored_gradient_nonzero": ignored_nonzero,
        "head_row_normalized_sums": (sums * args.batch).tolist(),
        "head_weights": list(weights),
        "weighted_loss": float(weighted),
        "input_sha256_sample": sampled_digest(logits),
        "target_sha256_sample": sampled_digest(targets),
        "gradient_sha256_sample": sampled_digest(grad),
        "valid_rows_by_head": [
            int(head.ne(IGNORE).sum()) for head in targets.unbind(-1)
        ],
        "valid_target_counts": info["valid_target_counts"],
        "normalization_sha256_sample": sampled_digest(ce_weights),
        "fixture": info,
    }
    if (
        ignored_nonzero
        or not bool(torch.isfinite(grad).all())
        or not bool(torch.isfinite(sums).all())
    ):
        raise RuntimeError(f"Invalid CE result: {result}")
    if args.arm != "baseline":
        restore()
        ref_sums, ref_grad, _, ref_weighted = ce_route(
            "baseline", targets, weights, ce_weights, args.cap
        )(working)
        parity = {
            "loss": tensor_comparison(sums, ref_sums),
            "weighted_loss": tensor_comparison(weighted, ref_weighted),
            "dlogits": tensor_comparison(grad, ref_grad),
        }
        if row_losses is not None and args.model == "odd":
            from torchtitan.models.common.regularization import apply_softcap

            ref_rows = F.cross_entropy(
                apply_softcap(logits, args.cap).flatten(0, -2).float(),
                targets.flatten(),
                ignore_index=IGNORE,
                reduction="none",
            ).view_as(targets)
            parity["row_loss"] = tensor_comparison(row_losses, ref_rows)
        result["parity"] = parity
        result["parity_pass"] = all(
            finite_within(metric, 5e-3 if key == "dlogits" else 1e-5)
            for key, metric in parity.items()
        )
    return result


def make_head(weight, world, cap, device):
    from torchtitan.distributed import ParallelDims
    from torchtitan.distributed.gfsdp import MixedPrecisionPolicy, fully_shard
    from torchtitan.models.common.decoder_blocks.sharding import (
        set_decoder_sharding_config,
    )
    from torchtitan.models.common.embeddings.token_debeddings import Unembedding

    mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("fsdp",))
    parallel = ParallelDims(
        dp_replicate=1,
        dp_shard=world,
        cp=1,
        tp=1,
        pp=1,
        ep=1,
        world_size=world,
    )
    parallel.build_mesh()
    vocab, width = weight.shape
    cfg = SimpleNamespace(
        tok_embeddings=SimpleNamespace(),
        norm=SimpleNamespace(),
        lm_head=Unembedding.Config(
            in_features=width, out_features=vocab, bias=False, logit_softcap=cap
        ),
    )
    set_decoder_sharding_config(cfg, loss_parallel=True, enable_sp=True)
    with torch.device("meta"):
        head = cfg.lm_head.build()
    head.weight = torch.nn.Parameter(weight.to(device=device, dtype=torch.float32))
    head.parallelize(parallel)
    head = fully_shard(
        head,
        mesh=mesh,
        reshard_after_forward=True,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            cast_forward_inputs=False,
        ),
    )
    head.set_own_grad_buffer()
    head.set_force_sum_reduction_for_comms(True)
    head.set_gradient_divide_factor(1.0)
    (group,) = head._get_fsdp_state()._fsdp_param_groups
    assert group.gradient_divide_factor == 1.0 and group.force_sum_reduction_for_comms
    return head


def create_head_call(
    args, record, device, world, arm, *, wrap_call=None, batch_metadata=None
):
    from torchtitan.components import loss as loss_module
    from torchtitan.config import CompileConfig
    from torchtitan.models.common.embeddings import token_debeddings
    from torchtitan.models.common.regularization import apply_softcap, hidden_z_loss

    token_debeddings.apply_softcap = (
        compiled_softcap() if arm == "baseline" and args.cap > 0 else apply_softcap
    )
    head = make_head(
        record["weight"], world, 0.0 if arm == "kindulov" else args.cap, device
    )
    h = record["hidden"].to(device).detach().requires_grad_()
    z = record.get("z_hidden")
    if z is not None:
        z = z.to(device).detach().requires_grad_()
    with torch.no_grad():
        head(h[:, :, :1].movedim(0, 2).contiguous())
    dist.barrier()
    loss = loss_module.MTPLoss(
        loss_module.MTPLoss.Config(
            num_chunks=args.chunks,
            loss_weights=record["head_weights"][1:],
            use_cuda_ce=arm == "cuda",
        ),
        compile_config=CompileConfig(
            enable=True, components=["loss"], backend="inductor"
        ),
    )
    loss.set_lm_head(head)
    if arm == "kindulov":
        donor = load_kindulov()

        def donor_ce(logits, labels, *, weights):
            return kindulov_ce(donor, logits, labels, weights, args.cap)

        loss.fn = donor_ce

    if batch_metadata is None:
        batch_metadata = record.get("batch_metadata")
        if batch_metadata is None:
            batch_metadata = replay_metadata(
                record["labels"],
                record["pre_shift_target_counts"],
                record["positions"],
                len(record["head_weights"]) - 1,
            )

    def call(reset=False):
        h.grad = None
        if reset:
            head.weight.grad = None
        loss.reset_components()
        if z is not None:
            z.grad = None
            z_value = hidden_z_loss(z, coef=1.0e-7)
        value = loss(h, record["labels"], batch_metadata=batch_metadata)
        if z is not None:
            torch.autograd.backward((value, z_value))
        else:
            value.backward()
        return value.detach()

    if wrap_call is not None:
        call = wrap_call(head, loss, call)

    def output():
        call(reset=True)
        value = call()
        torch.cuda.synchronize(device)
        with torch.no_grad():
            grad = head.weight.grad.to_local()
        if (
            grad.dtype != torch.float32
            or h.grad is None
            or h.grad.dtype != torch.bfloat16
        ):
            raise RuntimeError("Unexpected native GIFT LM head gradient dtype")
        components = {key: val.detach() for key, val in loss.components().items()}
        assert {"loss_ce", "loss_mtp"} <= components.keys()
        return {"loss": value, "dhidden": h.grad, "dw_shard": grad, **components}

    return head, call, output


def head_activation(call, vocab, width, world):
    counts = {"gather": 0, "scatter": 0}
    ag, rs = dist.all_gather_into_tensor, dist.reduce_scatter_tensor

    def gather(output_tensor, input_tensor, *args, **kwargs):
        if output_tensor.numel() == vocab * width:
            assert input_tensor.dtype == output_tensor.dtype == torch.bfloat16
            assert input_tensor.numel() * world == output_tensor.numel()
            counts["gather"] += 1
        return ag(output_tensor, input_tensor, *args, **kwargs)

    def scatter(output, input, *args, **kwargs):
        if input.numel() == vocab * width:
            assert input.dtype == output.dtype == torch.float32
            assert output.numel() * world == input.numel()
            assert (
                kwargs.get("op", args[0] if args else dist.ReduceOp.SUM)
                == dist.ReduceOp.SUM
            )
            counts["scatter"] += 1
        return rs(output, input, *args, **kwargs)

    dist.all_gather_into_tensor, dist.reduce_scatter_tensor = gather, scatter
    try:
        call()
        torch.cuda.synchronize()
    finally:
        dist.all_gather_into_tensor, dist.reduce_scatter_tensor = ag, rs
    if counts != {"gather": 1, "scatter": 1}:
        raise RuntimeError(f"Unexpected native GIFT head collectives: {counts}")
    return {"collectives": counts}


def run_head(args, device, memory_usage, world):
    record, _, info = fixture(args, device, sft_mode=args.fixtures is None)
    vocab, width = record["weight"].shape
    num_heads = len(record["head_weights"])
    prepared = record["batch_metadata"].mtp_loss
    assert prepared is not None
    physical_chunk_widths = [
        x.size(1) for x in record["labels"].chunk(args.chunks, dim=1)
    ]
    _, call, output = create_head_call(args, record, device, world, args.arm)
    series = elapsed(
        call, device, memory_usage, args.warmup, args.samples, noop, dist.barrier
    )
    activation = head_activation(call, vocab, width, world)
    profile = profile_call(call, device, args.device_profile)
    is_cuda = args.arm == "cuda"
    expected_ce_calls = len(physical_chunk_widths) if is_cuda else 0
    if profile["cuda_ce_calls"] != expected_ce_calls:
        raise RuntimeError(f"Expected {expected_ce_calls} CUDA CE calls, got {profile}")
    expected_donor_calls = (
        args.batch * num_heads * len(physical_chunk_widths)
        if args.arm == "kindulov"
        else 0
    )
    if profile["kindulov_ce_calls"] != expected_donor_calls:
        raise RuntimeError(
            f"Expected {expected_donor_calls} donor CE calls, got {profile}"
        )
    expected_shapes = [
        [args.batch, tokens, num_heads, width] for tokens in physical_chunk_widths
    ]
    if profile["linear_input_shapes"] != expected_shapes:
        raise RuntimeError(f"Unexpected physical LM head chunk shapes: {profile}")
    if profile["direct_head_dw_calls"] != expected_ce_calls:
        raise RuntimeError(f"Unexpected native LM-head activation: {profile}")
    values = output()
    result = {
        "samples": series,
        "activation": {**activation, **profile},
        "fixture": info,
        "chunk_widths": physical_chunk_widths,
        "vocab": vocab,
        "hidden_size": width,
        "components": {
            key: float(item) for key, item in values.items() if not item.ndim
        },
        "input_sha256_sample": info["hidden_sample_sha256"],
        "weight_sha256_sample": info["weight_sample_sha256"],
        "normalization_sha256_sample": sampled_digest(prepared.ce_weights),
        "target_sha256_sample": sampled_digest(prepared.targets),
        "accumulation_microbatches_for_parity": 2,
        "gradient_sha256_sample": {
            key: sampled_digest(values[key]) for key in ("dhidden", "dw_shard")
        },
    }
    if args.arm != "baseline":
        _, _, baseline_output = create_head_call(
            args, record, device, world, "baseline"
        )
        baseline = baseline_output()
        result["parity"] = {
            key: tensor_comparison(val, baseline[key]) for key, val in values.items()
        }
        result["parity_pass"] = all(
            finite_within(metric, 1e-2 if key in ("dhidden", "dw_shard") else 1e-5)
            for key, metric in result["parity"].items()
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("ce", "head"), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--model", choices=(*SHAPES, "odd"), required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--seq", type=int, required=True)
    parser.add_argument("--chunks", type=int, required=True)
    parser.add_argument("--cap", type=float, choices=(0.0, 30.0), required=True)
    parser.add_argument("--part", choices=("first", "last"), default="first")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument(
        "--fixtures",
        type=Path,
        help="Optional directory containing 100b.pt and 700b.pt",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device-profile", action="store_true")
    args = parser.parse_args()
    if min(args.batch, args.seq, args.chunks, args.samples) < 1 or args.warmup < 0:
        parser.error("Shape and sample counts must be positive and warmup nonnegative")
    if args.model == "odd" and args.scope != "ce":
        parser.error("Odd vocabulary is a standalone CE smoke")
    if args.model == "odd" and (args.batch, args.seq, args.chunks) != (2, 7, 1):
        parser.error("The odd-vocabulary smoke uses B2/S7/C1")
    if args.model in SHAPES and args.batch != SHAPES[args.model][0]:
        parser.error("The selected model requires its preset local batch")

    rank, world = (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
    )
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world != (8 if args.scope == "head" else 1) or local != rank:
        raise RuntimeError(
            f"Expected a local {'eight' if args.scope == 'head' else 'one'}-GPU replay"
        )
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if torch.cuda.get_device_capability(device) != (9, 0):
        raise RuntimeError("The comparison requires Hopper SM90")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._inductor.config.triton.cudagraphs = False
    if hasattr(torch._inductor.config.triton, "mix_order_reduction_non_strict_mode"):
        torch._inductor.config.triton.mix_order_reduction_non_strict_mode = True
    from torchtitan.components import loss as loss_module
    from torchtitan.tools.utils import device_memory_usage

    args.out.mkdir(parents=True, exist_ok=True)
    if args.scope == "head":
        if rank == 0 and args.arm == "cuda":
            logging.basicConfig(level=logging.WARNING)
            logging.getLogger("gfsdp").setLevel(logging.INFO)
        dist.init_process_group("nccl", device_id=device)
    try:
        if args.scope == "ce":
            result = run_ce(args, device, device_memory_usage)
        else:
            result = run_head(args, device, device_memory_usage, world)
        source = Path(loss_module.__file__).resolve()
        result.update(
            rank=rank,
            local_rank=local,
            world_size=world,
            scope=args.scope,
            arm=args.arm,
            model=args.model,
            cap=args.cap,
            torch_version=str(torch.__version__),
            torch_cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(device),
            source_loss=str(source),
            source_loss_sha256=sha(source),
            donor_revision=DONOR_REVISION if args.arm == "kindulov" else None,
        )
        output = args.out / f"rank-{rank}.json"
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if not result.get("parity_pass", True):
            raise RuntimeError(f"Numerical comparison exceeded tolerance: {output}")
        if args.scope == "head":
            dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
