"""Real EP payload validity and projection gradients on 2/4 H100 ranks.

Run the two markers separately with torchrun; required backends never skip.
"""

import json
import os
from datetime import timedelta
from functools import wraps
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint

from torchtitan.config.schema.models.common.moe.dispatch.all_to_all import (
    AllToAllTokenDispatcherConfig,
)
from torchtitan.config.schema.models.common.moe.dispatch.deepep import (
    DeepEPTokenDispatcherConfig,
)
from torchtitan.config.schema.models.common.moe.dispatch.hybridep import (
    HybridEPTokenDispatcherConfig,
)
from torchtitan.distributed.fsdp import disable_fsdp_gradient_division
from torchtitan.models.common.moe.experts.gmm import GroupedExperts

from torchtitan.protocols.batch import BatchMetadata


class _TestEvidence:
    """Collect rank-local comparison summaries for the bounded GPU cases."""

    def __init__(self, name, rank, device, fallback_dir=None):
        self.name = name
        self.rank = rank
        self.device = device
        self.fallback_dir = fallback_dir
        self.comparisons = {}
        self.details = {}

    def add_detail(self, name, value):
        self.details[name] = value

    def compare(self, name, actual, expected, *, rtol, atol):
        actual = actual.to_local() if isinstance(actual, DTensor) else actual
        expected = expected.to_local() if isinstance(expected, DTensor) else expected
        actual = actual.detach().float()
        expected = expected.detach().to(device=actual.device, dtype=torch.float32)
        assert actual.shape == expected.shape, (
            f"{name}: shape mismatch {tuple(actual.shape)} != {tuple(expected.shape)}"
        )
        difference = (actual - expected).abs()
        close = torch.isclose(actual, expected, rtol=rtol, atol=atol)
        mismatches = int((~close).sum().item())
        finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
        failed = torch.tensor(
            int(mismatches > 0 or not finite), device=self.device, dtype=torch.int32
        )
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        relative = difference / expected.abs().clamp_min(
            torch.finfo(torch.float32).tiny
        )
        self.comparisons[name] = {
            "rtol": rtol,
            "atol": atol,
            "elements": actual.numel(),
            "disagreements": mismatches,
            "max_abs_error": float(difference.max().item()) if actual.numel() else 0.0,
            "max_rel_error": float(relative.max().item()) if actual.numel() else 0.0,
            "finite": finite,
        }
        self.write()
        assert not bool(failed), (
            f"{name}: {mismatches} local element(s) exceeded rtol={rtol}, "
            f"atol={atol}; another rank may also have failed"
        )

    def compare_snapshot_groups(
        self, name, actual, expected, *, rtol, atol, exact=False
    ):
        assert actual.keys() == expected.keys(), (
            f"{name}: tensor names differ: "
            f"{sorted(actual.keys() ^ expected.keys())[:8]}"
        )
        elements = 0
        disagreements = 0
        max_abs_error = 0.0
        max_rel_error = 0.0
        finite = True
        for tensor_name in actual:
            lhs = actual[tensor_name]
            rhs = expected[tensor_name]
            assert lhs["placements"] == rhs["placements"], (
                f"{name}.{tensor_name}: placements differ: "
                f"{lhs['placements']} != {rhs['placements']}"
            )
            if lhs["value"] is None or rhs["value"] is None:
                if lhs["value"] is not rhs["value"]:
                    disagreements += 1
                continue
            a = lhs["value"].float()
            b = rhs["value"].float()
            assert a.shape == b.shape, (
                f"{name}.{tensor_name}: shape mismatch {tuple(a.shape)} != "
                f"{tuple(b.shape)}"
            )
            elements += a.numel()
            delta = (a - b).abs()
            finite = finite and bool(
                torch.isfinite(a).all() and torch.isfinite(b).all()
            )
            max_abs_error = max(
                max_abs_error, float(delta.max().item()) if delta.numel() else 0.0
            )
            relative = delta / b.abs().clamp_min(torch.finfo(torch.float32).tiny)
            max_rel_error = max(
                max_rel_error,
                float(relative.max().item()) if relative.numel() else 0.0,
            )
            if exact:
                disagreements += int(torch.count_nonzero(a != b).item())
            else:
                disagreements += int(
                    torch.count_nonzero(
                        ~torch.isclose(a, b, rtol=rtol, atol=atol)
                    ).item()
                )

        failed = torch.tensor(
            int(disagreements > 0 or not finite), device=self.device, dtype=torch.int32
        )
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
        self.comparisons[name] = {
            "rtol": 0.0 if exact else rtol,
            "atol": 0.0 if exact else atol,
            "tensors": len(actual),
            "elements": elements,
            "disagreements": disagreements,
            "max_abs_error": max_abs_error,
            "max_rel_error": max_rel_error,
            "finite": finite,
        }
        self.write()
        assert not bool(failed), (
            f"{name}: {disagreements} tensor element(s) differed; "
            "another rank may also have failed"
        )

    def write(self):
        result = {
            "test": self.name,
            "rank": self.rank,
            "comparisons": self.comparisons,
            "details": self.details,
        }
        output_dir = os.environ.get("SFT_GPU_ARTIFACTS_DIR") or self.fallback_dir
        if output_dir:
            path = Path(output_dir)
            path.mkdir(parents=True, exist_ok=True)
            output_path = path / f"{self.name}-rank-{self.rank}.json"
            output_path.write_text(json.dumps(result, sort_keys=True) + "\n")
        else:
            print(
                "SFT_FP8_FULL_EP_EVIDENCE " + json.dumps(result, sort_keys=True),
                flush=True,
            )


def _report_errors(fn):
    @wraps(fn)
    def checked(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            import traceback

            traceback.print_exc()
            raise

    return checked


def _assert_close_on_all_ranks(actual, expected, **kwargs):
    error = ""
    try:
        torch.testing.assert_close(actual, expected, **kwargs)
    except AssertionError as exc:
        error = str(exc)
    failed = torch.tensor(bool(error), device=actual.device, dtype=torch.int32)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    assert not bool(failed), error or "Numerical mismatch on another rank"


@pytest.fixture(scope="session")
def cuda_group():
    assert torch.cuda.is_available(), "This suite requires the allocated H100 GPUs"
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=180))
    yield rank, torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    dist.destroy_process_group()


def _dispatcher(backend, mesh, *, fp8=False, fused=True, nonblocking=False):
    configs = {
        "alltoall": lambda: AllToAllTokenDispatcherConfig(),
        "deepep": lambda: DeepEPTokenDispatcherConfig(),
        "hybridep": lambda: HybridEPTokenDispatcherConfig(
            fuse_permute=fused,
            comm_stream=True,
            non_blocking_capacity_factor=1.0 if nonblocking else None,
            pad_multiple=128 if fp8 else None,
        ),
    }
    dispatcher = configs[backend]().build()
    dispatcher.wire_meshes(ep_mesh=mesh)
    return dispatcher


def _batch(rank, device, step=0, *, dim=512):
    values = (torch.arange(64, device=device) % 8 + 1) + 8 * (rank % 2)
    x = values[:, None].expand(-1, dim).contiguous().bfloat16()
    ids = torch.tensor([[0, 4], [0, 1], [1, 4], [0, 4]] * 16, device=device)
    scores = torch.full((64, 2), 0.5, device=device)
    mask = (values + step) % 3 != 0
    counts = torch.bincount(ids.flatten(), minlength=8)
    return x, ids, scores, mask, counts


@pytest.mark.ep_transport
@pytest.mark.parametrize("backend", ["alltoall", "deepep", "hybridep"])
@pytest.mark.parametrize("population", ["mixed", "empty_source", "all_pad"])
@_report_errors
def test_masked_topk_omits_padding_from_native_dispatch(
    backend, population, cuda_group
):
    from torchtitan.models.common.moe.router import TokenChoiceTopKRouter
    from torchtitan.models.common.nn_modules import Linear

    rank, device = cuda_group
    assert dist.get_world_size() == 2
    mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("ep",))
    torch.manual_seed(42)
    router = (
        TokenChoiceTopKRouter.Config(
            gate=Linear.Config(in_features=512, out_features=8, bias=False),
            top_k=2,
        )
        .build()
        .to(device)
    )
    with torch.no_grad():
        router.gate.weight.normal_(std=0.02)
    x = (torch.randn(1, 64, 512, device=device) / 16).bfloat16().requires_grad_()
    mask = torch.arange(64, device=device)[None, :] % 3 != 0
    if population == "all_pad" or (population == "empty_source" and rank == 1):
        mask.fill_(False)
    weights, ids, _, _ = router(x)
    ids = ids.masked_fill(~mask.unsqueeze(-1), -1)
    weights = weights.masked_fill(~mask.unsqueeze(-1), 0)
    counts = torch.bincount(ids[ids >= 0], minlength=8)
    global_counts = counts.clone()
    dist.all_reduce(global_counts)
    dispatcher = _dispatcher(backend, mesh)
    routed, sizes, metadata = dispatcher.dispatch(
        x.flatten(0, 1),
        weights.flatten(0, 1),
        ids.flatten(0, 1),
        counts,
        score_before_experts=False,
    )
    _assert_close_on_all_ranks(
        sizes.long(), global_counts[rank * 4 : (rank + 1) * 4], rtol=0, atol=0
    )
    output = dispatcher.combine(routed, metadata, x.flatten(0, 1)).view_as(x)
    dispatcher.sync_combine()
    expected = (x.float().unsqueeze(-2) * weights.unsqueeze(-1)).sum(-2).to(x.dtype)
    _assert_close_on_all_ranks(output, expected, rtol=0.02, atol=1e-3)
    actual_grads = torch.autograd.grad(
        output.float().sum(), (x, router.gate.weight), retain_graph=True
    )
    expected_grads = torch.autograd.grad(
        expected.float().sum(), (x, router.gate.weight)
    )
    for actual, wanted in zip(actual_grads, expected_grads):
        _assert_close_on_all_ranks(actual, wanted, rtol=0.03, atol=0.01)


@pytest.mark.ep_transport
@pytest.mark.parametrize(
    "backend,fp8,fused,nonblocking,compiled",
    [
        # FP8 native empty-receive placeholders.
        ("deepep", True, True, False, False),
        # Unfused native row-map encoding.
        ("hybridep", False, False, False, False),
        # Compiled custom-op metadata and nonblocking capacity.
        ("hybridep", False, True, True, True),
    ],
)
def test_native_payload_mask(backend, fp8, fused, nonblocking, compiled, cuda_group):
    assert dist.get_world_size() == 2
    rank, device = cuda_group
    mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("ep",))
    dispatcher = _dispatcher(
        backend, mesh, fp8=fp8, fused=fused, nonblocking=nonblocking
    )
    x, ids, scores, _, counts = _batch(rank, device)

    def route(x, scores, ids, counts):
        output, sizes, meta = dispatcher.dispatch(
            x,
            scores,
            ids,
            counts,
            score_before_experts=False,
            **({"use_fp8_dispatch": True} if fp8 else {}),
        )
        payload = (
            meta.state.fp8.padded_tokens if fp8 and backend == "hybridep" else output
        )
        if fp8:
            payload = payload._data.view(
                torch.float8_e4m3fn
            ).float() * payload._scale.repeat_interleave(128, dim=1)
        padded_counts = meta.state.fp8.padded_group_sizes_t if fp8 else sizes
        return payload, sizes, padded_counts

    fn = torch.compile(route, fullgraph=True, dynamic=True) if compiled else route

    def checked_route(*args):
        try:
            return fn(*args)
        except Exception:
            import traceback

            traceback.print_exc()
            raise

    # A second different physical mask catches reused native-handle/context state.
    for step in (0, 1, 2, 3, 4, 5):
        if step == 4:
            ids.copy_(torch.tensor([0, 1], device=device).expand_as(ids))
            counts.copy_(torch.bincount(ids.flatten(), minlength=8))
        elif step == 5:
            ids.copy_(torch.tensor([3, 7], device=device).expand_as(ids))
            counts.copy_(torch.bincount(ids.flatten(), minlength=8))
        physical = (x[:, 0].long() + step) % 3 != 0
        if step == 2:
            physical.fill_(rank == 1)
        elif step == 3:
            physical.zero_()
        routed_ids = ids.masked_fill(~physical[:, None], -1)
        routed_scores = scores.masked_fill(~physical[:, None], 0)
        routed_counts = torch.bincount(routed_ids[routed_ids >= 0], minlength=8)
        payload, actual_counts, padded_counts = checked_route(
            x, routed_scores, routed_ids, routed_counts
        )
        # Check raw and padded group bounds from independently counted routes.
        global_counts = torch.zeros(8, device=device, dtype=torch.int64)
        for source in range(2):
            values = _batch(source, device)[0][:, 0].long()
            selected = (values + step) % 3 != 0
            if step == 2:
                selected.fill_(source == 1)
            elif step == 3:
                selected.zero_()
            global_counts += torch.bincount(ids[selected].flatten(), minlength=8)
        route_counts = global_counts[rank * 4 : (rank + 1) * 4].tolist()
        expected_counts = torch.tensor(
            route_counts, device=device, dtype=actual_counts.dtype
        )
        _assert_close_on_all_ranks(actual_counts, expected_counts, rtol=0, atol=0)
        expected_padded = (
            (expected_counts + 127) // 128 * 128 if fp8 else expected_counts
        )
        _assert_close_on_all_ranks(padded_counts, expected_padded, rtol=0, atol=0)
        assert payload.shape[0] >= int(expected_padded.sum())
    dist.barrier()


def _reference_projection(global_weight, global_w2, global_inputs, step, *, masked):
    """Dense source-identity oracle, independently grouping routes by destination."""
    world_size = global_inputs.shape[0]
    total = global_weight.sum() * 0
    for replica in range(world_size // 2):
        sources = []
        group_valid_assignments = 0
        for source in range(2):
            _, ids, _, mask, _ = _batch(
                source, global_weight.device, step, dim=global_inputs.shape[-1]
            )
            x = global_inputs[replica * 2 + source]
            sources.append((x, ids, mask))
            group_valid_assignments += int(mask.sum()) * 2
        for destination in range(2):
            rows, experts, validity = [], [], []
            for x, ids, mask in sources:
                for token in range(x.shape[0]):
                    for slot in range(2):
                        expert = int(ids[token, slot])
                        if masked and not bool(mask[token]):
                            continue
                        if expert // 4 == destination:
                            rows.append(x[token])
                            experts.append(expert)
                            validity.append(bool(mask[token]))
            x = torch.stack(rows)
            selected_experts = torch.tensor(experts, device=x.device)
            valid = torch.tensor(validity, device=x.device)
            order = selected_experts.argsort(stable=True)
            x, valid, selected_experts = x[order], valid[order], selected_experts[order]
            group_sizes = torch.bincount(selected_experts, minlength=8).tolist()
            projections = []
            offset = 0
            for expert, count in enumerate(group_sizes):
                if count:
                    projections.append(
                        torch.nn.functional.linear(
                            x[offset : offset + count], global_weight[expert].bfloat16()
                        )
                    )
                    offset += count
            projected = torch.cat(projections)
            gate, up = projected.chunk(2, -1)
            intermediate = (
                torch.nn.functional.silu(gate.float()) * up.float()
            ).bfloat16()
            offset = 0
            for expert, count in enumerate(group_sizes):
                if count:
                    output = torch.nn.functional.linear(
                        intermediate[offset : offset + count],
                        global_w2[expert].bfloat16(),
                    )
                    total = total + (output * 0.5).sum()
                    offset += count
            for half in (gate, up):
                selected = half[valid] if masked else half
                penalty_rows = selected.float().abs().logsumexp(-1).square()
                if masked:
                    total = total + (
                        0.02
                        * penalty_rows.sum()
                        * 2
                        / max(group_valid_assignments, 1)
                        / world_size
                    )
                else:
                    total = total + 0.02 * penalty_rows.mean() / world_size
    return total


@pytest.mark.ep_fsdp
@pytest.mark.parametrize(
    "backend,fp8,ac,compiled",
    [
        pytest.param("alltoall", False, False, False, id="alltoall-bf16"),
        pytest.param("alltoall", False, True, True, id="alltoall-bf16-compiled-ac"),
        pytest.param("deepep", False, False, False, id="deepep-bf16"),
        pytest.param("hybridep", False, True, False, id="hybridep-bf16-ac"),
        pytest.param("deepep", True, False, False, id="deepep-fp8"),
        pytest.param("hybridep", True, False, False, id="hybridep-fp8"),
    ],
)
@_report_errors
def test_expert_fsdp_accumulated_gradient(
    backend, fp8, ac, compiled, cuda_group, tmp_path
):
    """EP=2 and expert-FSDP=2, real grouped experts, two microbatches."""
    assert dist.get_world_size() == 4
    rank, device = cuda_group
    dim = 2048 if fp8 else 512
    evidence = _TestEvidence(
        "expert-fsdp-accumulated-gradient", rank, device, fallback_dir=tmp_path
    )
    evidence.add_detail("backend", backend)
    evidence.add_detail("fp8", fp8)
    evidence.add_detail("dim", dim)
    mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("efsdp", "ep"))
    ep_rank = mesh["ep"].get_local_rank()
    dispatcher = _dispatcher(backend, mesh["ep"], fp8=fp8)
    config = GroupedExperts.Config(
        dim=dim,
        hidden_dim=dim,
        num_experts=8,
        w1_hidden_z_loss_coef=0.02,
        w3_hidden_z_loss_coef=0.02,
    )
    if fp8:
        config.token_dispatcher = (
            DeepEPTokenDispatcherConfig()
            if backend == "deepep"
            else HybridEPTokenDispatcherConfig(pad_multiple=128, comm_stream=True)
        )
        config.use_float8_grouped_gemm = True
        config.sparse_fused_swiglu_quant = False
    experts = config.build().to(device=device, dtype=torch.bfloat16)
    generator = torch.Generator().manual_seed(812)
    initial = (
        torch.randn(8, 2 * dim, dim, generator=generator)
        .mul_(0.002)
        .bfloat16()
        .to(device)
    )
    if fp8:
        # Quantization can flip abs() derivatives arbitrarily close to zero.
        # Keep this BF16-oracle comparison away from that discontinuity.
        initial = initial.abs().add_(0.002)
        # Preserve the D=512 fixture's projection scale for constant inputs.
        initial.mul_(512 / dim)
    # EP owns a contiguous expert slice; FSDP shards that slice across replicas.
    experts.w13_E2FD = torch.nn.Parameter(
        initial[ep_rank * 4 : (ep_rank + 1) * 4].reshape(4, 2, dim, dim).clone()
    )
    experts.w2_EDF = torch.nn.Parameter(
        torch.zeros(4, dim, dim, device=device, dtype=torch.bfloat16)
    )
    experts.token_dispatcher = dispatcher
    if compiled:
        experts._apply_hidden_z_loss = torch.compile(
            experts._apply_hidden_z_loss, fullgraph=True, dynamic=True
        )
    fully_shard(experts, mesh=mesh["efsdp"], reshard_after_forward=False)
    disable_fsdp_gradient_division(experts)
    # The grad-only splices contribute each rank's share of the global objective.
    from torchtitan.models.common.regularization import wire_aux_loss

    state = wire_aux_loss(experts, device=device)
    state.execution_scale.fill_(1 / 4)
    input_grads = []
    for step in (0, 1):
        x, ids, scores, mask, counts = _batch(rank, device, step, dim=dim)
        ids = ids.masked_fill(~mask[:, None], -1)
        scores = scores.masked_fill(~mask[:, None], 0)
        counts = torch.bincount(ids[ids >= 0], minlength=8)
        x = x.reshape(1, 64, dim).requires_grad_()

        def forward(value):
            return experts(
                value,
                scores[None],
                ids[None],
                counts,
                token_mask=mask[None],
            )

        output = checkpoint(forward, x, use_reentrant=False) if ac else forward(x)
        experts.sync_combine()
        output.float().sum().backward()
        input_grads.append(x.grad.detach().clone())
    grad = (
        experts.w13_E2FD.grad.full_tensor()
        if isinstance(experts.w13_E2FD.grad, DTensor)
        else experts.w13_E2FD.grad
    )
    oracle_weight = initial.detach().float().clone().requires_grad_()
    oracle_w2 = torch.zeros(
        8, dim, dim, device=device, dtype=torch.float32, requires_grad=True
    )
    oracle_inputs = [
        torch.stack(
            [_batch(source, device, step, dim=dim)[0] for source in range(4)]
        ).requires_grad_()
        for step in (0, 1)
    ]
    reference = sum(
        _reference_projection(
            oracle_weight,
            oracle_w2,
            oracle_inputs[step],
            step,
            masked=True,
        )
        for step in (0, 1)
    )
    reference.backward()
    expected = oracle_weight.grad[ep_rank * 4 : (ep_rank + 1) * 4].reshape_as(grad)
    evidence.compare(
        "w13_gradient",
        grad.float(),
        expected.float(),
        rtol=0.15 if fp8 else 0.025,
        atol=0.002 if fp8 else 1e-4,
    )
    w2_grad = (
        experts.w2_EDF.grad.full_tensor()
        if isinstance(experts.w2_EDF.grad, DTensor)
        else experts.w2_EDF.grad
    )
    expected_w2 = oracle_w2.grad[ep_rank * 4 : (ep_rank + 1) * 4]
    evidence.compare(
        "w2_gradient",
        w2_grad.float(),
        expected_w2.float(),
        rtol=0.15 if fp8 else 0.025,
        atol=0.05 if fp8 else 0.01,
    )
    for step in (0, 1):
        evidence.compare(
            f"input_gradient_step_{step}",
            input_grads[step].float().squeeze(0),
            oracle_inputs[step].grad[rank].float(),
            rtol=0.2 if fp8 else 0.04,
            atol=2e-6 if fp8 else 3e-7,
        )
    scalar = state.totals.sum()
    dist.all_reduce(scalar)
    evidence.compare(
        "hidden_z_loss",
        scalar,
        reference.detach().float(),
        rtol=0.01 if fp8 else 0.002,
        atol=1e-5,
    )
    evidence.write()
    dist.barrier()


def _placement_signature(value):
    if isinstance(value, DTensor):
        mesh = value.device_mesh
        return {
            "placements": tuple(str(placement) for placement in value.placements),
            "mesh_shape": tuple(mesh.mesh.shape),
            "mesh_dim_names": tuple(mesh.mesh_dim_names or ()),
            "mesh_ranks": tuple(mesh.mesh.reshape(-1).tolist()),
        }
    return {
        "placements": (),
        "mesh_shape": (),
        "mesh_dim_names": (),
        "mesh_ranks": (),
    }


def _local_cpu_copy(value):
    if isinstance(value, DTensor):
        value = value.to_local()
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    return value.detach().cpu().clone()


def _snapshot_parameters(model):
    return {
        name: {
            "placements": _placement_signature(parameter),
            "value": _local_cpu_copy(parameter),
        }
        for name, parameter in model.named_parameters()
    }


def _snapshot_gradients(model):
    result = {}
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        result[name] = {
            "placements": _placement_signature(parameter),
            "value": None if grad is None else _local_cpu_copy(grad),
        }
    return result


def _snapshot_optimizer_state(model, optimizers):
    state = optimizers.optimizers[0].state
    result = {}
    for name, parameter in model.named_parameters():
        parameter_state = state.get(parameter, {})
        result[f"{name}/__state_present__"] = {
            "placements": (),
            "value": torch.tensor(bool(parameter_state), dtype=torch.bool),
        }
        for key, value in parameter_state.items():
            result[f"{name}/{key}"] = {
                "placements": _placement_signature(value),
                "value": _local_cpu_copy(value),
            }
    return result


def _snapshot_auxiliary_state(model, aux_loss):
    result = {}
    for name, module in model.named_modules():
        tokens = getattr(module, "tokens_per_expert_E", None)
        if isinstance(tokens, torch.Tensor):
            result[f"router/{name}/tokens_per_expert"] = {
                "placements": _placement_signature(tokens),
                "value": _local_cpu_copy(tokens),
            }
    for state_index, state in enumerate(aux_loss._states):
        for field in ("execution_scale", "totals"):
            value = getattr(state, field)
            result[f"aux/{state_index}/{field}"] = {
                "placements": _placement_signature(value),
                "value": _local_cpu_copy(value),
            }
    return result


def _make_decoder_batches(seed, rank, device, vocab_size):
    generator = torch.Generator().manual_seed(seed + rank * 10007)
    batches = []
    for microbatch in range(2):
        tokens = torch.randint(
            1, vocab_size, (1, 128), generator=generator, dtype=torch.int64
        )
        physical = torch.ones((1, 128), dtype=torch.bool)
        physical[:, -4:] = False
        hole = 12 + ((seed + rank + microbatch * 17) % 80)
        physical[:, hole] = False
        tokens[~physical] = 0

        labels = tokens.roll(-1, dims=1)
        target_physical = physical.roll(-1, dims=1)
        target_physical[:, -1] = False
        labels.masked_fill_(~(physical & target_physical), -100)
        labels[:, (seed + rank + microbatch) % 8] = -100

        batches.append(
            (
                {
                    "input": tokens.to(device),
                    "token_mask": physical.to(device),
                    "pre_shift_target_counts": physical.sum(
                        dim=-1, dtype=torch.int64
                    ).to(device),
                },
                labels.to(device),
            )
        )
    return batches


def _build_decoder_ep_arm(*, compiled, rank, device, dump_folder):
    from torchtitan.components.aux_loss import AuxLossTracker
    from torchtitan.config.build import build_trainer_config
    from torchtitan.config.cli import load_document
    from torchtitan.distributed import ParallelDims
    from torchtitan.distributed.backends import build_sharding_backend

    from torchtitan.tools.utils import TORCH_DTYPE_MAP, set_default_dtype

    config_path = Path(__file__).parents[2] / "configs/experiments/gift_moe_debug.yaml"
    overrides = [
        ("parallelism.data_parallel_shard_degree", "4"),
        ("parallelism.expert_parallel_degree", "2"),
        ("training.local_batch_size", "2"),
        ("training.seq_len", "128"),
        ("training.dtype", "bfloat16"),
        ("training.mixed_precision_param", "bfloat16"),
        ("training.mixed_precision_reduce", "float32"),
        (
            "model.config.blocks.mla_moe.moe.experts.token_dispatcher.type",
            "all_to_all",
        ),
        (
            "model.config.hidden_z_loss_patterns",
            '{"*.moe.experts.w1": {"coef": 0.02}, "*.moe.experts.w3": {"coef": 0.02}}',
        ),
        ("activation_checkpoint.mode", "full"),
        ("compile.enable", "true" if compiled else "false"),
        ("compile.components", "[model, loss]"),
        ("compile.backend", "inductor"),
        ("compile.recompile_limit", "64"),
        ("optimizer.name", "Adam"),
        ("optimizer.weight_decay", "0.0"),
    ]
    raw_document, _ = load_document(str(config_path), raw_overrides=overrides)
    config = build_trainer_config(raw_document)
    assert config.compile.recompile_limit == 64
    config.dump_folder = str(dump_folder)
    config.validate_parallelism()

    parallel_dims = ParallelDims.from_config(config.parallelism, dist.get_world_size())
    assert parallel_dims.dp_shard == 4
    assert parallel_dims.ep == 2
    assert parallel_dims.cp == parallel_dims.tp == parallel_dims.pp == 1
    parallel_dims.build_mesh()

    model_spec = config.model_spec
    assert model_spec is not None
    model_config = model_spec.model
    sharding_backend = build_sharding_backend(
        config.parallelism, model_config, cpu_offload=config.training.enable_cpu_offload
    )
    model_config.owner().prepare_config(model_config, config=config)

    torch.manual_seed(423)
    torch.cuda.manual_seed_all(423)
    with (
        torch.device("meta"),
        set_default_dtype(TORCH_DTYPE_MAP[config.training.dtype]),
    ):
        model = model_config.build()

    model._num_loss_heads = model._num_mtp_heads + 1
    model_spec.parallelize_fn(
        model,
        parallel_dims=parallel_dims,
        training=config.training,
        parallelism=config.parallelism,
        compile_config=config.compile,
        ac_config=config.activation_checkpoint,
        dump_folder=config.dump_folder,
    )

    model.to_empty(device=device)
    torch.manual_seed(423)
    torch.cuda.manual_seed_all(423)
    with torch.no_grad(), sharding_backend.weight_init_context(model):
        model.init_weights(buffer_device=device)
    model.train()

    experts = [
        module for module in model.modules() if hasattr(module, "_hidden_z_loss_coefs")
    ]
    assert len(experts) == 7
    for module in experts:
        assert module._hidden_z_loss_coefs == (0.02, 0.02)
        assert type(module.token_dispatcher).__name__ == "AllToAllTokenDispatcher"

    blocks = [segment for segment in model.named_segments() if segment.is_block]
    assert len(blocks) == 8
    if compiled:
        assert all(
            getattr(segment.module, "_compiled_call_impl", None) is not None
            for segment in blocks
        )
    else:
        assert all(
            getattr(segment.module, "_compiled_call_impl", None) is None
            for segment in blocks
        )

    loss_fn = config.loss.build(compile_config=config.compile)
    loss_fn.set_lm_head(model.lm_head)
    model._skip_lm_head = True
    optimizers = config.optimizer.build(model_parts=[model])
    if model_spec.post_optimizer_build_fn is not None:
        model_spec.post_optimizer_build_fn(optimizers, [model], parallel_dims)
    aux_loss = AuxLossTracker(
        [model], parallel_dims=parallel_dims, device=device, loss_fn=loss_fn
    )
    return {
        "config": config,
        "model": model,
        "model_spec": model_spec,
        "parallel_dims": parallel_dims,
        "loss_fn": loss_fn,
        "optimizers": optimizers,
        "aux_loss": aux_loss,
    }


def _clone_batches(batches):
    return [
        ({name: value.clone() for name, value in inputs.items()}, labels.clone())
        for inputs, labels in batches
    ]


def _prepare_decoder_window(arm, batches, *, device):
    from torchtitan.components.loss import IGNORE_INDEX

    dims = arm["parallel_dims"]
    prepared = _clone_batches(batches)
    contributions = []
    for inputs, labels in prepared:
        contributions.append(
            torch.stack(
                (
                    labels.new_tensor(labels.shape[0], dtype=torch.int64),
                    (labels != IGNORE_INDEX).sum(dtype=torch.int64),
                    inputs["token_mask"].sum(dtype=torch.int64),
                )
            )
        )
    local_counts = torch.stack(contributions).sum(dim=0, dtype=torch.int64).to(device)
    global_counts = local_counts.clone()
    # Aggregate reference counts over the batch/data mesh. EP partitions expert
    # parameters and must not reduce the sample denominator.
    dist.all_reduce(global_counts, group=dims.get_mesh("batch").get_group())
    for inputs, labels in prepared:
        physical = inputs["token_mask"]
        supervised = labels != IGNORE_INDEX
        assert bool((physical & ~supervised).any())
        assert bool((~physical & ~supervised).any())
    return prepared, global_counts


def _independent_mtp_ce(logits, labels, raw_counts, global_rows):
    import torch.nn.functional as F

    components = torch.zeros(3, dtype=torch.float32, device=logits.device)
    for head in range(3):
        if head == 0:
            targets = labels
        else:
            targets = torch.full_like(labels, -100)
            valid_width = labels.shape[1] - head - 1
            if valid_width > 0:
                targets[:, :valid_width] = labels[:, head : head + valid_width]
        token_losses = F.cross_entropy(
            logits[head].float().reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape_as(targets)
        row_counts = (
            raw_counts if head == 0 else (targets != -100).sum(dim=-1)
        ).clamp_min(1)
        components[head] += (token_losses.sum(dim=-1) / row_counts).sum()
    return components / global_rows.to(dtype=torch.float32)


def _metric_tensor(metrics, name, device):
    value = metrics[name]
    return (
        value.detach().to(device=device, dtype=torch.float32).reshape(())
        if isinstance(value, torch.Tensor)
        else torch.tensor(value, device=device, dtype=torch.float32)
    )


def _run_decoder_ep_update(arm, batches, *, evidence, arm_name, update_index, device):
    from torchtitan.components.loss import MTPLoss
    from torchtitan.components.batch import prepare_decoder_batch

    assert isinstance(arm["loss_fn"], MTPLoss)
    config = arm["config"]
    model = arm["model"]
    dims = arm["parallel_dims"]
    loss_fn = arm["loss_fn"]
    optimizers = arm["optimizers"]
    aux_loss = arm["aux_loss"]
    model.train()
    prepared, global_counts = _prepare_decoder_window(arm, batches, device=device)
    global_samples = global_counts[0].clamp_min(1)
    aux_loss.begin_step()
    optimizers.zero_grad(set_to_none=True)

    outputs, losses, prediction_grads = [], [], []
    capture_counts = []
    loss_capture_deltas = []
    local_ce = torch.zeros(3, dtype=torch.float32, device=device)
    logits_chunks = []

    def capture_logits(_module, _args, output):
        logits_chunks.append(output.detach().clone())

    hook = model.lm_head.register_forward_hook(capture_logits)
    try:
        for microbatch_index, (input_dict, labels) in enumerate(prepared):
            inputs, labels, extra_inputs, extra_kwargs = prepare_decoder_batch(
                input_dict,
                labels,
                [model],
                parallel_dims=dims,
                parallelism=config.parallelism,
                device=device,
                sft_mode=False,
            )
            assert inputs is not None
            metadata = extra_kwargs.get("batch_metadata")
            assert metadata is not None
            assert torch.equal(metadata.token_mask, input_dict["token_mask"])
            assert bool((metadata.token_mask & (labels == -100)).any())
            assert bool((~metadata.token_mask & (labels == -100)).any())

            aux_loss.set_execution_scale(labels.shape[0] / int(global_samples.item()))
            loss_fn.is_last_accumulation_step = microbatch_index == len(prepared) - 1
            prediction = model(inputs, **extra_inputs, **extra_kwargs)
            if config.compile.enable:
                capture_counts.append(_dynamo_counter_snapshot()["calls_captured"])
            assert prediction.shape == (3, 1, 128, 256)
            prediction.retain_grad()
            logits_chunks.clear()
            captures_before_loss = _dynamo_counter_snapshot()["calls_captured"]
            loss = loss_fn(
                prediction,
                labels,
                batch_metadata=metadata,
            )
            captures_after_loss = _dynamo_counter_snapshot()["calls_captured"]
            if config.compile.enable:
                loss_capture_deltas.append(captures_after_loss - captures_before_loss)
            loss.backward()
            assert len(logits_chunks) == loss_fn.num_chunks
            logits = torch.cat(logits_chunks, dim=1).reshape(3, 1, 128, -1)
            with torch.no_grad():
                local_ce += _independent_mtp_ce(
                    logits,
                    labels,
                    input_dict["pre_shift_target_counts"],
                    global_samples,
                )
            outputs.append(prediction.detach().cpu().clone())
            losses.append(loss.detach().cpu().clone())
            assert prediction.grad is not None
            prediction_grads.append(prediction.grad.detach().cpu().clone())
    finally:
        hook.remove()

    gradients = _snapshot_gradients(model)
    for name, record in gradients.items():
        value = record["value"]
        if value is not None:
            assert bool(torch.isfinite(value).all()), f"non-finite gradient: {name}"
    for category, predicate in {
        "attention": lambda name: ".attention." in name,
        "router": lambda name: ".router." in name,
        "experts": lambda name: ".experts." in name,
        "shared_experts": lambda name: ".shared_experts." in name,
        "lm_head": lambda name: name.startswith("lm_head."),
    }.items():
        squared_norm = sum(
            record["value"].float().square().sum()
            for name, record in gradients.items()
            if predicate(name) and record["value"] is not None
        )
        active = torch.tensor(
            int(bool(squared_norm) and float(squared_norm) > 0),
            dtype=torch.int32,
            device=device,
        )
        dist.all_reduce(active, op=dist.ReduceOp.MIN)
        assert bool(active), f"no nonzero {category} gradient on at least one rank"

    optimizers.step()
    metrics = aux_loss.metrics()
    metric_names = (
        "loss/train/loss_ce",
        "loss/train/loss_mtp",
        "loss/train/loss_mtp1",
        "loss/train/loss_mtp2",
    )
    assert all(name in metrics for name in metric_names)
    global_ce = local_ce.clone()
    dist.all_reduce(global_ce, group=dims.get_mesh("loss").get_group())
    native_ce = torch.stack(
        [_metric_tensor(metrics, name, device) for name in metric_names]
    )
    independent_ce = torch.stack(
        (global_ce[0], (global_ce[1] + global_ce[2]) / 2, global_ce[1], global_ce[2])
    )
    evidence.compare(
        f"{arm_name}_update_{update_index}_native_ce_components",
        native_ce,
        independent_ce,
        rtol=0.002,
        atol=1e-5,
    )

    result = {
        "outputs": outputs,
        "losses": losses,
        "prediction_grads": prediction_grads,
        "gradients": gradients,
        "parameters": _snapshot_parameters(model),
        "optimizer_state": _snapshot_optimizer_state(model, optimizers),
        "metrics": {
            name: float(_metric_tensor(metrics, name, device).item())
            for name in metrics
        },
        "independent_ce": global_ce.detach().cpu().tolist(),
        "global_counts": global_counts.detach().cpu().tolist(),
        "global_samples": int(global_samples.item()),
        "capture_counts": capture_counts,
        "loss_capture_deltas": loss_capture_deltas,
    }
    evidence.add_detail(
        f"{arm_name}_update_{update_index}",
        {
            "native_metrics": result["metrics"],
            "independent_ce": result["independent_ce"],
            "global_counts": result["global_counts"],
            "global_samples": result["global_samples"],
            "physical_tokens_per_microbatch": [
                int(inputs["token_mask"].sum().item()) for inputs, _ in prepared
            ],
        },
    )
    return result


def _dynamo_counter_snapshot():
    import torch._dynamo.utils

    counters = torch._dynamo.utils.counters
    return {
        "calls_captured": int(counters["stats"].get("calls_captured", 0)),
        "graph_breaks": sum(int(value) for value in counters["graph_break"].values()),
    }


def _run_decoder_ep_eval(arm, batch, *, evidence, arm_name, device):
    from torchtitan.components.batch import prepare_decoder_batch
    from torchtitan.components.sft_state import preserve_sft_validation_state

    model = arm["model"]
    loss_fn = arm["loss_fn"]
    dims = arm["parallel_dims"]
    training_flags = {name: module.training for name, module in model.named_modules()}
    auxiliary_before = _snapshot_auxiliary_state(model, arm["aux_loss"])
    loss_state_before = (
        loss_fn._calls,
        loss_fn._call_outputs,
        loss_fn._committed_calls,
    )
    capture_before = _dynamo_counter_snapshot()

    with preserve_sft_validation_state([model], loss_fn, aux_loss=arm["aux_loss"]):
        model.eval()
        with torch.no_grad():
            prepared, _ = _prepare_decoder_window(arm, [batch], device=device)
            input_dict, labels = prepared[0]
            inputs, labels, extra_inputs, extra_kwargs = prepare_decoder_batch(
                input_dict,
                labels,
                [model],
                parallel_dims=dims,
                parallelism=arm["config"].parallelism,
                device=device,
                sft_mode=False,
            )
            assert inputs is not None
            metadata = extra_kwargs.get("batch_metadata")
            assert metadata is not None
            assert not model.training
            prediction = model(inputs, **extra_inputs, **extra_kwargs)
            assert prediction.shape == (1, 128, 256)
            loss = loss_fn(
                prediction,
                labels,
                batch_metadata=metadata,
            )
            assert bool(torch.isfinite(prediction).all())
            assert bool(torch.isfinite(loss).all())

    training_flags_after = {
        name: module.training for name, module in model.named_modules()
    }
    assert training_flags_after == training_flags
    auxiliary_after = _snapshot_auxiliary_state(model, arm["aux_loss"])
    evidence.compare_snapshot_groups(
        f"{arm_name}_eval_restores_auxiliary_and_router_state",
        auxiliary_after,
        auxiliary_before,
        rtol=0,
        atol=0,
        exact=True,
    )
    assert loss_fn._calls is loss_state_before[0]
    assert loss_fn._call_outputs is loss_state_before[1]
    assert loss_fn._committed_calls == loss_state_before[2]
    result = {
        "prediction": prediction.detach().cpu().clone(),
        "loss": loss.detach().cpu().clone(),
        "capture_count": _dynamo_counter_snapshot()["calls_captured"],
        "capture_count_before": capture_before["calls_captured"],
    }
    evidence.add_detail(
        f"{arm_name}_eval",
        {
            "loss": float(result["loss"].item()),
            "prediction_shape": list(result["prediction"].shape),
            "captures_added": (
                result["capture_count"] - result["capture_count_before"]
            ),
            "training_mode_restored": True,
            "auxiliary_and_router_state_restored": True,
        },
    )
    return result


def _repeat_decoder_forward(arm, batch, *, device):
    from torchtitan.components.batch import prepare_decoder_batch
    from torchtitan.components.sft_state import preserve_sft_validation_state

    model = arm["model"]
    prepared, _ = _prepare_decoder_window(arm, [batch], device=device)
    input_dict, labels = prepared[0]
    inputs, labels, extra_inputs, extra_kwargs = prepare_decoder_batch(
        input_dict,
        labels,
        [model],
        parallel_dims=arm["parallel_dims"],
        parallelism=arm["config"].parallelism,
        device=device,
        sft_mode=False,
    )
    assert inputs is not None
    with preserve_sft_validation_state(
        [model], arm["loss_fn"], aux_loss=arm["aux_loss"]
    ):
        model.train()
        with torch.no_grad():
            prediction = model(inputs, **extra_inputs, **extra_kwargs)
            assert prediction.shape == (3, 1, 128, 256)
    return _dynamo_counter_snapshot()["calls_captured"]


def _compare_update_one(eager, compiled, evidence):
    for microbatch in range(2):
        evidence.compare(
            f"update_one_microbatch_{microbatch}_predictions",
            compiled["outputs"][microbatch],
            eager["outputs"][microbatch],
            rtol=0.025,
            atol=1e-4,
        )
        evidence.compare(
            f"update_one_microbatch_{microbatch}_loss",
            compiled["losses"][microbatch],
            eager["losses"][microbatch],
            rtol=0.002,
            atol=1e-5,
        )
        evidence.compare(
            f"update_one_microbatch_{microbatch}_prediction_gradient",
            compiled["prediction_grads"][microbatch],
            eager["prediction_grads"][microbatch],
            rtol=0.04,
            atol=3e-7,
        )

    evidence.compare_snapshot_groups(
        "update_one_named_parameter_gradients",
        compiled["gradients"],
        eager["gradients"],
        rtol=0.025,
        atol=1e-4,
    )
    evidence.compare_snapshot_groups(
        "update_one_parameters_after_adam",
        compiled["parameters"],
        eager["parameters"],
        rtol=0.025,
        atol=1e-4,
    )
    compiled_moments = {
        name: value
        for name, value in compiled["optimizer_state"].items()
        if name.endswith("/exp_avg") or name.endswith("/exp_avg_sq")
    }
    eager_moments = {
        name: value
        for name, value in eager["optimizer_state"].items()
        if name.endswith("/exp_avg") or name.endswith("/exp_avg_sq")
    }
    evidence.compare_snapshot_groups(
        "update_one_adam_moments",
        compiled_moments,
        eager_moments,
        rtol=0.025,
        atol=1e-4,
    )
    compiled_counters = {
        name: value
        for name, value in compiled["optimizer_state"].items()
        if name.endswith("/step") or name.endswith("/__state_present__")
    }
    eager_counters = {
        name: value
        for name, value in eager["optimizer_state"].items()
        if name.endswith("/step") or name.endswith("/__state_present__")
    }
    evidence.compare_snapshot_groups(
        "update_one_adam_integer_counters",
        compiled_counters,
        eager_counters,
        rtol=0,
        atol=0,
        exact=True,
    )

    metric_names = sorted(eager["metrics"])
    assert metric_names == sorted(compiled["metrics"])
    evidence.compare(
        "update_one_auxiliary_and_loss_metrics",
        torch.tensor(
            [compiled["metrics"][name] for name in metric_names], dtype=torch.float32
        ),
        torch.tensor(
            [eager["metrics"][name] for name in metric_names], dtype=torch.float32
        ),
        rtol=0.002,
        atol=1e-5,
    )


@pytest.mark.ep_fsdp
@_report_errors
def test_compiled_decoder_ep_full_ac_lifecycle(cuda_group, tmp_path):
    """Compare the full compiled GIFT Decoder path with eager full AC under EP."""
    import gc

    import torch._dynamo

    assert dist.get_world_size() == 4
    rank, device = cuda_group
    evidence = _TestEvidence(
        "compiled-decoder-ep-full-ac-lifecycle",
        rank,
        device,
        fallback_dir=tmp_path,
    )
    batches_by_update = {
        seed: _make_decoder_batches(seed, rank, device, vocab_size=2048)
        for seed in (423, 424)
    }
    for microbatch in range(2):
        first_mask = batches_by_update[423][microbatch][0]["token_mask"]
        next_mask = batches_by_update[424][microbatch][0]["token_mask"]
        changed = torch.tensor(
            int(not torch.equal(first_mask, next_mask)),
            device=device,
            dtype=torch.int32,
        )
        dist.all_reduce(changed, op=dist.ReduceOp.MIN)
        assert bool(changed), "the second update must use a fresh physical mask"

    with torch._dynamo.config.patch(suppress_errors=False, recompile_limit=64):
        assert not torch._dynamo.config.suppress_errors
        assert torch._dynamo.config.recompile_limit == 64
        eager = _build_decoder_ep_arm(
            compiled=False,
            rank=rank,
            device=device,
            dump_folder=tmp_path,
        )
        compiled = _build_decoder_ep_arm(
            compiled=True,
            rank=rank,
            device=device,
            dump_folder=tmp_path,
        )

        eager_initial = _snapshot_parameters(eager["model"])
        compiled_initial = _snapshot_parameters(compiled["model"])
        evidence.compare_snapshot_groups(
            "initial_named_parameters_and_placements",
            compiled_initial,
            eager_initial,
            rtol=0,
            atol=0,
            exact=True,
        )
        assert not eager["optimizers"].optimizers[0].state
        assert not compiled["optimizers"].optimizers[0].state
        evidence.add_detail(
            "resolved_configuration",
            {
                "model": "GIFT debug Decoder",
                "trunk_blocks": 6,
                "moe_trunk_blocks": 5,
                "mtp_moe_blocks": 2,
                "expert_modules": 7,
                "repeated_compiled_blocks": 8,
                "dense_dp_shard": 4,
                "expert_parallel": 2,
                "context_parallel": 1,
                "tensor_parallel": 1,
                "pipeline_parallel": 1,
                "fsdp_backend": "fsdp2",
                "parameter_dtype": "bfloat16",
                "reduction_dtype": "float32",
                "activation_checkpoint": "full",
                "activation_checkpoint_preserve_rng_state": (
                    compiled["config"].activation_checkpoint.preserve_rng_state
                ),
                "compile_backend": "inductor",
                "compile_components": list(compiled["config"].compile.components),
                "compile_recompile_limit": compiled["config"].compile.recompile_limit,
                "dynamo_recompile_limit": torch._dynamo.config.recompile_limit,
                "optimizer": "Adam",
                "optimizer_weight_decay": compiled["config"].optimizer.weight_decay,
                "loss_weights": list(compiled["loss_fn"].loss_weights),
                "dispatcher": "AllToAllTokenDispatcher",
                "capacity_factor": "default",
                "corrected_w1_w3_mask_coefficients": [0.02, 0.02],
                "batch_shape": [1, 128],
                "microbatches_per_update": 2,
                "updates": 2,
                "update_seeds": [423, 424],
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "device_name": torch.cuda.get_device_name(device),
            },
        )
        eager_first = _run_decoder_ep_update(
            eager,
            batches_by_update[423],
            evidence=evidence,
            arm_name="eager",
            update_index=1,
            device=device,
        )
        eager_eval = _run_decoder_ep_eval(
            eager,
            batches_by_update[423][0],
            evidence=evidence,
            arm_name="eager",
            device=device,
        )
        eager_second = _run_decoder_ep_update(
            eager,
            batches_by_update[424],
            evidence=evidence,
            arm_name="eager",
            update_index=2,
            device=device,
        )
        eager_second_parameters = _snapshot_parameters(eager["model"])
        eager_second_state = _snapshot_optimizer_state(
            eager["model"], eager["optimizers"]
        )

        counters_before = _dynamo_counter_snapshot()
        compiled_first = _run_decoder_ep_update(
            compiled,
            batches_by_update[423],
            evidence=evidence,
            arm_name="compiled",
            update_index=1,
            device=device,
        )
        compiled_eval = _run_decoder_ep_eval(
            compiled,
            batches_by_update[423][0],
            evidence=evidence,
            arm_name="compiled",
            device=device,
        )
        compiled_second = _run_decoder_ep_update(
            compiled,
            batches_by_update[424],
            evidence=evidence,
            arm_name="compiled",
            update_index=2,
            device=device,
        )
        counters_after = _dynamo_counter_snapshot()
        assert sum(compiled_first["loss_capture_deltas"]) > 0, (
            "the configured MTPLoss compile path did not capture a graph"
        )

        capture_history = [
            *compiled_first["capture_counts"],
            compiled_eval["capture_count"],
            *compiled_second["capture_counts"],
        ]
        probe_captures = []
        for _ in range(2):
            if len(capture_history) >= 2 and capture_history[-1] == capture_history[-2]:
                break
            capture_history.append(
                _repeat_decoder_forward(
                    compiled, batches_by_update[424][1], device=device
                )
            )
            probe_captures.append(capture_history[-1])
        counters_after = _dynamo_counter_snapshot()
        assert counters_after["calls_captured"] > counters_before["calls_captured"]
        assert counters_after["graph_breaks"] == counters_before["graph_breaks"]
        assert len(capture_history) >= 2
        assert capture_history[-1] == capture_history[-2], (
            "compiled graph captures did not stabilize after two repeated probes"
        )
        compiled_blocks = [
            segment
            for segment in compiled["model"].named_segments()
            if segment.is_block
        ]
        assert len(compiled_blocks) == 8
        assert all(
            getattr(segment.module, "_compiled_call_impl", None) is not None
            for segment in compiled_blocks
        )
        evidence.add_detail(
            "compiled_activation",
            {
                "calls_captured_before": counters_before["calls_captured"],
                "calls_captured_after": counters_after["calls_captured"],
                "graph_breaks_before": counters_before["graph_breaks"],
                "graph_breaks_after": counters_after["graph_breaks"],
                "capture_history": capture_history,
                "repeat_probe_captures": probe_captures,
                "mtp_loss_capture_deltas": compiled_first["loss_capture_deltas"],
                "compiled_block_slots": [segment.fqn for segment in compiled_blocks],
                "loss_compile_enabled": (
                    compiled["config"].compile.enable
                    and "loss" in compiled["config"].compile.components
                ),
                "suppressed_errors": torch._dynamo.config.suppress_errors,
            },
        )

        _compare_update_one(eager_first, compiled_first, evidence)
        evidence.compare(
            "eval_predictions_after_restore",
            compiled_eval["prediction"],
            eager_eval["prediction"],
            rtol=0.025,
            atol=1e-4,
        )
        evidence.compare(
            "eval_loss_after_restore",
            compiled_eval["loss"],
            eager_eval["loss"],
            rtol=0.002,
            atol=1e-5,
        )

        for arm_name, update_one, update_two, second_parameters, second_state in (
            (
                "eager",
                eager_first,
                eager_second,
                eager_second_parameters,
                eager_second_state,
            ),
            (
                "compiled",
                compiled_first,
                compiled_second,
                _snapshot_parameters(compiled["model"]),
                _snapshot_optimizer_state(compiled["model"], compiled["optimizers"]),
            ),
        ):
            changed = torch.tensor(0, dtype=torch.int32, device=device)
            for name, value in update_one["parameters"].items():
                if not torch.equal(value["value"], second_parameters[name]["value"]):
                    changed += 1
            dist.all_reduce(changed, op=dist.ReduceOp.MIN)
            assert int(changed.item()) > 0, f"{arm_name} second Adam update was empty"
            step_counters = [
                value["value"]
                for name, value in second_state.items()
                if name.endswith("/step")
            ]
            assert step_counters and all(
                int(step.item()) == 2 for step in step_counters
            )
            evidence.add_detail(
                f"{arm_name}_update_2_lifecycle",
                {
                    "changed_parameter_tensors": int(changed.item()),
                    "adam_step_counters": len(step_counters),
                    "all_adam_steps_equal_two": True,
                    "fresh_masks_checked": True,
                    "loss_metrics": update_two["metrics"],
                },
            )

        evidence.write()
        del eager, compiled
        gc.collect()
        torch.cuda.synchronize(device)


@pytest.mark.ep_transport
@pytest.mark.parametrize("on", ["input", "output"])
def test_cuda_compiled_hook_retains_each_invocations_mask(on, cuda_group):
    from torchtitan.models.common.regularization import (
        attach_hidden_z_loss,
        bind_hidden_token_mask,
    )
    from torchtitan.config.schema.models.common.regularization import HiddenZLoss

    rank, device = cuda_group

    class Owner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 8, bias=False)
            spec = HiddenZLoss(coef=0.02, on=on)
            # Match the CPU helper fixture without selecting a public policy.
            attach_hidden_z_loss(spec, self.linear)
            bind_hidden_token_mask(self)

        def forward(self, x, *, batch_metadata):
            return self.linear(x)

    torch.manual_seed(901)
    owner = Owner().to(device)
    compiled = torch.compile(owner, fullgraph=True)
    data = torch.randn(2, 5, 8, device=device)
    masks = [
        torch.arange(10, device=device).reshape(2, 5) % 3 != 0,
        torch.arange(10, device=device).reshape(2, 5) % 2 != 0,
    ]
    inputs = [(data + index / 10).clone().requires_grad_() for index in range(2)]
    predictions = [
        compiled(x, batch_metadata=BatchMetadata(token_mask=mask))
        for x, mask in zip(inputs, masks)
    ]
    sum(pred.sum() for pred in predictions).backward()
    weight = owner.linear.weight.detach().clone().requires_grad_()
    references = [x.detach().clone().requires_grad_() for x in inputs]
    loss = weight.sum() * 0
    for x, mask in zip(references, masks):
        pred = torch.nn.functional.linear(x, weight)
        activation = x if on == "input" else pred
        loss = (
            loss
            + pred.sum()
            + 0.02
            * torch.stack(
                [
                    row[valid].abs().logsumexp(-1).square().sum()
                    / valid.sum().clamp_min(1)
                    for row, valid in zip(activation, mask, strict=True)
                ]
            ).mean()
        )
    loss.backward()
    _assert_close_on_all_ranks(
        owner.linear.weight.grad, weight.grad, rtol=1e-5, atol=1e-5
    )
    for x, ref in zip(inputs, references):
        _assert_close_on_all_ranks(x.grad, ref.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.ep_transport
@pytest.mark.parametrize("backend", ["alltoall", "deepep", "hybridep"])
@pytest.mark.parametrize("masked", [True])
@_report_errors
def test_real_dtensor_expert_boundary(backend, masked, cuda_group):
    from types import SimpleNamespace
    from torch.distributed.tensor import Shard
    from torchtitan.config.schema.models.common.nn_modules import LinearConfig
    from torchtitan.distributed import ParallelDims
    from torchtitan.models.common.moe.sharding import set_moe_sharding_config
    from torchtitan.models.common.regularization import wire_aux_loss

    assert dist.get_world_size() == 2
    rank, device = cuda_group
    dims = ParallelDims(
        dp_replicate=1,
        dp_shard=2,
        cp=1,
        tp=1,
        pp=1,
        ep=2,
        world_size=2,
        full_dtensor=False,
    )
    dims.build_mesh()
    dispatch_config = {
        "alltoall": AllToAllTokenDispatcherConfig,
        "deepep": DeepEPTokenDispatcherConfig,
        "hybridep": HybridEPTokenDispatcherConfig,
    }[backend]()
    config = GroupedExperts.Config(
        dim=512,
        hidden_dim=512,
        num_experts=8,
        token_dispatcher=dispatch_config,
        w1_hidden_z_loss_coef=0.02,
        w3_hidden_z_loss_coef=0.02,
    )
    owner = SimpleNamespace(
        experts=config,
        router=SimpleNamespace(gate=LinearConfig(in_features=512, out_features=8)),
        shared_experts=None,
    )
    set_moe_sharding_config(
        owner,
        enable_ep=True,
        enable_sp=False,
        expert_param_layout={"w13_E2FD": Shard(2), "w2_EDF": Shard(2)},
    )
    experts = config.build().to(device=device, dtype=torch.bfloat16)
    # Keep public controls at defaults; exercise the inherited helper directly.
    initial = (
        (
            torch.randn(8, 1024, 512, generator=torch.Generator().manual_seed(818))
            * 0.002
        )
        .bfloat16()
        .to(device)
    )
    with torch.no_grad():
        experts.w13_E2FD.copy_(initial.reshape(8, 2, 512, 512))
        experts.w2_EDF.zero_()
    experts.parallelize(dims)
    state = wire_aux_loss(experts, device=device)
    state.execution_scale.fill_(0.5)
    x, ids, scores, mask, counts = _batch(rank, device)
    source = x[None].clone().requires_grad_()
    if masked:
        ids = ids.masked_fill(~mask[:, None], -1)
        scores = scores.masked_fill(~mask[:, None], 0)
        counts = torch.bincount(ids[ids >= 0], minlength=8)

    args = (
        source,
        scores[None],
        ids[None],
        counts,
    )
    kwargs = {"token_mask": mask[None]} if masked else {}
    output = experts(*args, **kwargs)
    experts.sync_combine()
    output.float().sum().backward()
    actual = experts.w13_E2FD.grad.full_tensor()
    weight = initial.float().clone().requires_grad_()
    w2 = torch.zeros(8, 512, 512, device=device, requires_grad=True)
    inputs = torch.stack([_batch(i, device)[0] for i in range(2)]).requires_grad_()
    loss = _reference_projection(weight, w2, inputs, 0, masked=masked)
    loss.backward()
    _assert_close_on_all_ranks(
        actual.float(), weight.grad.reshape_as(actual), rtol=0.025, atol=1e-4
    )
    _assert_close_on_all_ranks(
        source.grad.float().squeeze(0), inputs.grad[rank].float(), rtol=0.04, atol=3e-7
    )
