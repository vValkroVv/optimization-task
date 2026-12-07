"""Selected GIFT 3.5 SFT integration with explicit CPU kernel references.

The CPU cases retain model shapes, all trainable parameters, MLA, real MoE
routing, local dispatch/combine, grouped experts, auxiliary attachment, trainer,
and chunked CE. Router z stays at its selected default zero; separate MoE
component tests cover enabled z with a supplied valid mask. Only unavailable
GDN kernels/output norm and grouped-mm kernels use test-local references. These
checks do not establish CUDA kernel parity.
"""

import importlib.util
import socket
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl

from tests.unit_tests.test_streaming_text_sft import _loader, _write_mds
from tests.unit_tests.streaming_helpers import StubTokenizer
from tests.unit_tests.norm_helpers import (
    CPUReferenceGatedRMSNorm as _CPUReferenceGatedRMSNorm,
)
from torchtitan.callbacks.base import Event
from torchtitan.config.schema.models.common.norms.fused_gated_rmsnorm import (
    FusedRMSNormGatedConfig,
)
from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.loss import ChunkedCELoss
from torchtitan.components.validate import Validator
from torchtitan.datasets.streaming.core.streams import build_streams
from torchtitan.distributed.activation_checkpoint import apply_ac
from torchtitan.distributed import ParallelDims
from torchtitan.distributed.fsdp import apply_fsdp
from torchtitan.models.common.attention import GatedDeltaNet, MLA
from torchtitan.models.common.attention.linear import fla_custom_ops, gdn
from torchtitan.models.common.moe import MoE
from torchtitan.models.common.moe.load_balance import register_moe_load_balancing_hook
from tests.unit_tests.sft_config_helpers import (
    gift_3_5_debugmodel,
    gift_3_5_debugmodel_sft,
)
from torchtitan.protocols.batch import BatchMetadata
from torchtitan.tools import utils
from torchtitan.trainer import Trainer

_DIMS = SimpleNamespace(
    cp_enabled=False,
    pp_enabled=False,
    dp_enabled=False,
    dp_cp_enabled=False,
    full_dtensor=False,
    get_optional_mesh=lambda name: None,
)
_ROWS = [
    ([10, 11, 12, 13, 14, 15], [-100, -100, 12, 13, 14, 15]),
    ([20, 21], [20, -100]),
    ([30, 31, 32, 33], [-100, 31, -100, 33]),
    ([40, 41], [-100, 41]),
]


def _cpu_qkv_conv(
    qkv,
    weight,
    heads,
    value_heads,
    key_dim,
    value_dim,
    cu,
    norm,
    eps,
    *,
    cu_seqlens_cpu=None,
):
    assert cu is None and cu_seqlens_cpu is None
    # FLA packs each key head's q, k, then its grouped value heads.
    width = qkv.shape[-1]
    conv = F.silu(
        F.conv1d(
            qkv.transpose(1, 2).float(),
            weight.float(),
            padding=weight.shape[-1] - 1,
            groups=width,
        )[:, :, : qkv.shape[1]]
    ).transpose(1, 2)
    packed = conv.reshape(*qkv.shape[:2], heads, -1)
    q, k, v = packed.split((key_dim, key_dim, value_heads // heads * value_dim), -1)
    if norm:
        # The fused kernel explicitly rounds Q/K to bf16 before normalization.
        q, k = q.bfloat16().float(), k.bfloat16().float()
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + eps)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + eps)
    return (
        q.to(qkv.dtype),
        k.to(qkv.dtype),
        v.reshape(*qkv.shape[:2], value_heads, value_dim).to(qkv.dtype),
    )


def _cpu_gdn_scan(q, k, v, raw_decay, beta, a_log, dt_bias, cu, *, cu_seqlens_cpu=None):
    assert cu is None and cu_seqlens_cpu is None
    ratio = v.shape[2] // q.shape[2]
    q, k = q.repeat_interleave(ratio, 2), k.repeat_interleave(ratio, 2)
    decay = -a_log.float().exp() * F.softplus(raw_decay.float() + dt_bias.float())
    # Load the preserved upstream PyTorch reference directly, avoiding fla's
    # optional package imports. No production kernel is altered outside tests.
    path = (
        Path(__file__).resolve().parents[2]
        / "contrib/flash-linear-attention/fla/ops/gated_delta_rule/naive.py"
    )
    spec = importlib.util.spec_from_file_location("_sft_gdn_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output, _ = module.naive_recurrent_gated_delta_rule(q, k, v, beta, decay)
    return output.to(v.dtype)


def _cpu_grouped_mm(value, weights, *, offs):
    # Keep production bf16 input/output rounding; CPU matmul accumulates in fp32.
    ends = [0, *offs.tolist()]
    pieces = [
        (value[start:end].float() @ weights[expert].float()).to(value.dtype)
        for expert, (start, end) in enumerate(zip(ends, ends[1:]))
    ]
    return torch.cat(pieces)


def _install_cpu_kernel_references(monkeypatch):
    # Config.build() uses the cached owner even if its module is replaced.
    monkeypatch.setattr(FusedRMSNormGatedConfig, "_owner", _CPUReferenceGatedRMSNorm)
    monkeypatch.setattr(fla_custom_ops, "qkv_conv1d_unpack_op", _cpu_qkv_conv)
    monkeypatch.setattr(gdn, "gdn_chunk_op", _cpu_gdn_scan)
    monkeypatch.setattr(torch, "_grouped_mm", _cpu_grouped_mm)


@pytest.mark.parametrize("prebound", [False, True], ids=["unresolved", "cached"])
def test_cpu_kernel_references_restore_norm_binding(monkeypatch, prebound):
    previous_owner = torch.nn.Identity if prebound else None
    monkeypatch.setattr(FusedRMSNormGatedConfig, "_owner", previous_owner)
    with monkeypatch.context() as cpu_patches:
        _install_cpu_kernel_references(cpu_patches)
        assert FusedRMSNormGatedConfig.owner() is _CPUReferenceGatedRMSNorm
        norm = FusedRMSNormGatedConfig(hidden_size=8).build()
        assert type(norm) is _CPUReferenceGatedRMSNorm
        with torch.no_grad():
            norm.weight.fill_(1)
        assert torch.isfinite(norm(torch.ones(1, 2, 8), torch.ones(1, 2, 8))).all()
    assert FusedRMSNormGatedConfig._owner is previous_owner


def _model(
    device="cpu",
    *,
    router_z_loss_coef=0.0,
    router_balance_without_prefix=False,
):
    config = gift_3_5_debugmodel_sft()
    for layer in config.model_spec.model.layers:
        if layer.moe is not None:
            # The selected preset defaults z-loss off; exercise it explicitly.
            layer.moe.router_z_loss_coef = router_z_loss_coef
            layer.moe.router_balance_without_prefix = router_balance_without_prefix
    model = config.model_spec.model.build().to(device)
    model.init_states(buffer_device=torch.device(device))
    model._skip_lm_head = True
    return model


def _trainer(model, device="cpu", *, parallel_dims=None):
    config = gift_3_5_debugmodel_sft()
    loss = ChunkedCELoss.Config(num_chunks=3).build()
    loss.set_lm_head(model.lm_head)
    trainer = Trainer.__new__(Trainer)
    trainer.model_parts = [model]
    trainer.parallel_dims = _DIMS if parallel_dims is None else parallel_dims
    trainer.config = config
    trainer.device = torch.device(device)
    trainer.train_context = nullcontext
    trainer.loss_fn = loss
    trainer._batch_pad_token_id = config.dataloader.pad_token_id
    trainer.callbacks = SimpleNamespace(
        handler=SimpleNamespace(callbacks=[], schedule={Event.batch_prepared: ()})
    )
    trainer.gradient_accumulation_steps = 2
    trainer.aux_loss = AuxLossTracker(
        [model],
        parallel_dims=trainer.parallel_dims,
        device=trainer.device,
        loss_fn=loss,
    )
    trainer.aux_loss.begin_step()
    return trainer


def _pooled(batches):
    return (
        {
            key: torch.cat([inputs[key] for inputs, _ in batches])
            for key in batches[0][0]
        },
        torch.cat([labels for _, labels in batches]),
    )


def _router_population(moe, inputs, labels):
    """Independent physical population with origin-aligned prefix."""
    mask = inputs["token_mask"]
    if moe.router_balance_without_prefix:
        mask = mask & inputs["token_labels_mask"]
    return mask


def _oracle(model, inputs, labels, *, include_aux=True):
    """Dense row-normalized MAIN plus independent router auxiliary terms."""
    records = []
    hooks = []
    if include_aux:
        for moe in model.modules():
            if isinstance(moe, MoE):
                hooks.append(
                    moe.router.register_forward_hook(
                        lambda _, args, result, moe=moe: records.append(
                            (moe, result[2], result[3])
                        )
                    )
                )
    # Evaluation disables the production gradient-only splices.
    model.eval()
    metadata = BatchMetadata(
        positions=inputs["positions"],
        token_mask=inputs["token_mask"],
        token_labels_mask=inputs["token_labels_mask"],
    )
    try:
        hidden = model(
            inputs["input"],
            batch_metadata=metadata,
        )
    finally:
        for hook in hooks:
            hook.remove()
    logits = model.lm_head(hidden).float()
    token_ce = F.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), reduction="none"
    ).view_as(labels)
    pre_shift_target_counts = inputs.get("pre_shift_target_counts")
    if pre_shift_target_counts is None:
        pre_shift_target_counts = (labels != -100).sum(dim=-1, dtype=torch.int64)
    pre_shift_target_counts = pre_shift_target_counts.to(
        device=token_ce.device, dtype=torch.int64
    )
    main = (token_ce.sum(dim=-1) / pre_shift_target_counts.clamp_min(1)).mean()
    aux = logits.new_zeros(())
    z = logits.new_zeros(())
    for moe, scores, router_logits in records:
        population = _router_population(moe, inputs, labels)
        row_values = []
        for row, mask in zip(scores, population):
            selected = row[mask].float()
            if len(selected) == 0:
                row_values.append(row.sum() * 0)
                continue
            counts = (
                selected.detach()
                .topk(moe.router.top_k, -1)
                .indices.flatten()
                .bincount(minlength=row.shape[-1])
            )
            frequency = (
                counts.float() * row.shape[-1] / (len(selected) * moe.router.top_k)
            )
            probability = selected
            if moe.router.score_func.value == "sigmoid":
                probability = selected / (selected.sum(-1, keepdim=True) + 1e-20)
            row_values.append(
                moe.router_aux_loss_coef * (probability.mean(0) * frequency).sum()
            )
        aux = aux + torch.stack(row_values).mean()
        z_rows = []
        for row_logits, mask in zip(router_logits, population):
            selected = row_logits[mask].float()
            z_rows.append(
                selected.logsumexp(-1).square().mean()
                if len(selected)
                else row_logits.sum() * 0
            )
        z = z + moe.router_z_loss_coef * torch.stack(z_rows).mean()
    return main, aux, z


def _assert_gradients(model, reference):
    expected = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        name = name.replace("_checkpoint_wrapped_module.", "")
        actual = parameter.grad
        assert actual is not None, name
        if isinstance(actual, DTensor):
            actual = actual.full_tensor()
        assert torch.isfinite(actual).all(), name
        assert expected[name].grad is not None, name
        # Dense and chunked head reductions differ in their final fp32 bits.
        # The inherited expert and fused-Q/K bf16 casts can amplify these at
        # rounding boundaries. Check every element within one bf16 unit at
        # the tensor scale, and separately bound the aggregate relative error.
        epsilon = torch.finfo(torch.bfloat16).eps
        reference_gradient = expected[name].grad
        torch.testing.assert_close(
            actual,
            reference_gradient,
            rtol=epsilon,
            atol=epsilon * reference_gradient.abs().max().item() / 2 + 1e-7,
            msg=lambda message: f"{name}: {message}",
        )
        relative_error = (
            actual - reference_gradient
        ).norm() / reference_gradient.norm().clamp_min(1e-20)
        assert relative_error <= epsilon / 2, (name, relative_error)


def _assert_updates(model, reference, *, lr):
    expected = dict(reference.named_parameters())
    epsilon = torch.finfo(torch.bfloat16).eps
    for name, parameter in model.named_parameters():
        name = name.replace("_checkpoint_wrapped_module.", "")
        value = parameter.full_tensor() if isinstance(parameter, DTensor) else parameter
        # SGD propagates the already-checked gradient rounding by exactly lr.
        bound = lr * epsilon * expected[name].grad.abs().max().item() * 1.5
        torch.testing.assert_close(
            value, expected[name], rtol=1e-6, atol=bound + 5e-8, msg=name
        )


def test_selected_preset_resolves_required_sft_defaults():
    config = gift_3_5_debugmodel_sft()
    model = config.model_spec.model
    assert model.dim == 256 and model.vocab_size == 2048 and model.mtp is None
    assert len(model.layers) == 6
    assert (
        sum(isinstance(layer.attention, GatedDeltaNet.Config) for layer in model.layers)
        == 4
    )
    assert sum(isinstance(layer.attention, MLA.Config) for layer in model.layers) == 2
    moes = [layer.moe for layer in model.layers if layer.moe is not None]
    assert len(moes) == 5
    assert all(moe.experts.num_experts == 8 and moe.router.top_k == 3 for moe in moes)
    assert all(moe.router_aux_loss_coef == 1e-4 for moe in moes)
    assert type(config.loss) is ChunkedCELoss.Config
    assert config.training.seq_len == config.dataloader.padding_multiple == 128
    assert (
        config.training.local_batch_size == 2 and config.training.global_batch_size == 4
    )
    assert config.dataloader.sft_mode
    assert config.parallelism.fsdp_backend == "fsdp2"
    assert config.parallelism.data_parallel_shard_degree == -1
    assert config.parallelism.data_parallel_replicate_degree == 1
    assert config.parallelism.expert_parallel_degree == 1
    assert config.parallelism.pipeline_parallel_degree == 1
    assert config.parallelism.tensor_parallel_degree == 1
    assert config.parallelism.context_parallel.degree == 1
    assert not config.parallelism.enable_sequence_parallel
    assert config.activation_checkpoint.mode == "selective"
    assert not config.compile.enable
    assert (
        not config.fp8.dense_include_linear_layers
        and not config.fp8.sparse_use_grouped_gemm
    )
    assert all(rate == 0 for rate in config.dataloader.dataset.fim_rates.values())
    with pytest.raises(ValueError, match="sft.*local and/or remote"):
        build_streams(config.dataloader.dataset.streams)
    pretraining = gift_3_5_debugmodel()
    assert len(pretraining.model_spec.model.mtp.layers) == 2
    assert not getattr(pretraining.dataloader, "sft_mode", False)


@pytest.mark.parametrize("empty_ce", [False, True])
@pytest.mark.parametrize(
    "without_prefix", [False, True], ids=["physical", "physical-prefix"]
)
def test_selected_cpu_model_matches_main_and_aux_oracle(
    tmp_path, monkeypatch, empty_ce, without_prefix
):
    _install_cpu_kernel_references(monkeypatch)
    torch.manual_seed(1003)
    rows = deepcopy(_ROWS)
    # Real EOS matches router PAD=2; the loader's added PAD=0 differs from it.
    rows[0][0][2] = rows[0][1][2] = 2
    _write_mds(tmp_path, rows)
    batches = list(
        _loader(tmp_path, padding_multiple=8, tokenizer=StubTokenizer(eos_id=2))
    )
    if empty_ce:
        batches = [
            (inputs, torch.full_like(labels, -100)) for inputs, labels in batches
        ]
    inputs, labels = _pooled(batches)
    model = _model(router_balance_without_prefix=without_prefix)
    moes = [module for module in model.modules() if isinstance(module, MoE)]
    for moe in moes:
        assert moe.router_balance_without_prefix == without_prefix
    population = _router_population(moes[0], inputs, labels)
    if not without_prefix:
        assert population[0, 2]
        assert not population[0, -1]
        torch.testing.assert_close(population, inputs["token_mask"])
    else:
        assert not (population & ~inputs["token_mask"]).any()
    reference = deepcopy(model)
    assert model.state_dict().keys() == reference.state_dict().keys()
    assert not any(
        "tokens_per_expert" in key or "_aux" in key for key in model.state_dict()
    )
    trainer = _trainer(model)
    losses = [
        trainer.forward_backward_step(
            input_dict=batch_inputs,
            labels=batch_labels,
        ).detach()
        for batch_inputs, batch_labels in batches
    ]
    reference_terms = [
        _oracle(
            reference,
            batch_inputs,
            batch_labels,
        )
        for batch_inputs, batch_labels in batches
    ]
    main = sum(term[0] for term in reference_terms) / len(reference_terms)
    aux = sum(
        term[1] * len(batch_labels) / len(labels)
        for term, (_, batch_labels) in zip(reference_terms, batches)
    )
    z = sum(
        term[2] * len(batch_labels) / len(labels)
        for term, (_, batch_labels) in zip(reference_terms, batches)
    )
    (main + aux + z).backward()
    torch.testing.assert_close(
        torch.stack(losses).sum(), main.detach(), rtol=3e-5, atol=3e-6
    )
    torch.testing.assert_close(
        torch.tensor(trainer.aux_loss.metrics()["aux/router_aux_loss"]),
        aux.detach(),
        rtol=3e-5,
        atol=3e-8,
    )
    torch.testing.assert_close(
        torch.tensor(trainer.aux_loss.metrics()["aux/router_z_loss"]),
        z.detach(),
        rtol=3e-5,
        atol=3e-8,
    )
    _assert_gradients(model, reference)
    for moe in moes:
        assert moe.router.gate.weight.grad.abs().sum() > 0
        assert moe.tokens_per_expert_E.sum() == population.sum() * 3
    if empty_ce:
        assert torch.stack(losses).sum() == 0
        assert model.lm_head.weight.grad.count_nonzero() == 0
        assert model.tok_embeddings.weight.grad[20:22].abs().sum() > 0
    torch.optim.SGD(model.parameters(), lr=0.05).step()
    torch.optim.SGD(reference.parameters(), lr=0.05).step()
    _assert_updates(model, reference, lr=0.05)

    biases = [
        (moe, moe.expert_bias_E.clone())
        for moe in model.modules()
        if isinstance(moe, MoE)
    ]
    with torch.no_grad():
        # This fixture disables optional vocabulary/trunk z and MTP, so its
        # complete returned loss is MAIN pooled over the four original rows.
        expected_validation, _, _ = _oracle(model, inputs, labels, include_aux=False)
    model.train()
    validator = Validator.__new__(Validator)
    validator.parallel_dims = _DIMS
    validator.parallelism = trainer.config.parallelism
    validator.config = SimpleNamespace(steps=-1)
    validator._validation_dataloader = batches
    validator.validation_context = nullcontext
    validator.loss_fn = trainer.loss_fn
    validator._sample_loss = True
    validator.dl_config = trainer.config.dataloader
    validator._batch_pad_token_id = trainer._batch_pad_token_id
    validator.aux_loss = trainer.aux_loss
    validator._builtin_loss = trainer.loss_fn
    metrics = []
    validator.metrics_processor = SimpleNamespace(
        log_validation=lambda **values: metrics.append(values)
    )
    monkeypatch.setattr(utils, "device_type", "cpu")
    validator.validate([model], step=2)
    assert model.training
    torch.testing.assert_close(
        torch.tensor(metrics[0]["loss"]), expected_validation, rtol=3e-5, atol=3e-6
    )
    for moe, bias in biases:
        torch.testing.assert_close(moe.expert_bias_E, bias)


def test_selected_cpu_answer_gradients_depend_on_ignored_prompt(tmp_path, monkeypatch):
    _install_cpu_kernel_references(monkeypatch)
    torch.manual_seed(1003)
    _write_mds(tmp_path, _ROWS)
    inputs, labels = _pooled(list(_loader(tmp_path, padding_multiple=8)))
    model = _model()
    changed = deepcopy(model)
    main, _, _ = _oracle(model, inputs, labels, include_aux=False)
    main.backward()
    assert labels[0, 0] == -100
    assert model.tok_embeddings.weight.grad[10].abs().sum() > 0
    new_inputs = {key: value.clone() for key, value in inputs.items()}
    new_inputs["input"][0, 0] = 60
    changed_main, _, _ = _oracle(changed, new_inputs, labels, include_aux=False)
    changed_main.backward()
    assert not torch.allclose(
        model.lm_head.weight.grad, changed.lm_head.weight.grad, rtol=1e-6, atol=1e-8
    )


def _fsdp_rank(rank, port, inputs, labels, device_kind):
    device = f"cuda:{rank}" if device_kind == "cuda" else "cpu"
    if device_kind == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if device_kind == "cuda" else "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    cpu_patches = pytest.MonkeyPatch()
    try:
        if device_kind == "cpu":
            _install_cpu_kernel_references(cpu_patches)
        torch.set_num_threads(1)
        torch.manual_seed(1003)
        model = _model(device)
        reference = deepcopy(model) if device_kind == "cpu" else None
        inputs = {key: value.to(device) for key, value in inputs.items()}
        labels = labels.to(device)
        config = gift_3_5_debugmodel_sft()
        # CPU references expose the real collective/group/head lifecycle, without
        # claiming the preset's CUDA mixed precision or FLA kernels executed.
        apply_ac(model, config.activation_checkpoint)
        parallel_dims = ParallelDims(
            dp_replicate=1,
            dp_shard=2,
            cp=1,
            tp=1,
            pp=1,
            ep=1,
            world_size=2,
        )
        with patch("torchtitan.distributed.parallel_dims.device_type", device_kind):
            parallel_dims.build_mesh()
        mesh = parallel_dims.get_mesh("fsdp")
        apply_fsdp(
            model,
            mesh,
            param_dtype=torch.bfloat16 if device_kind == "cuda" else torch.float32,
            reduce_dtype=torch.float32,
            pp_enabled=False,
        )
        for module in model.modules():
            if isinstance(module, FSDPModule) and device_kind == "cpu":
                # Gloo has no AVG reduce-scatter; select actual SUM rather than
                # substituting an all-reduce or an artificial gradient hook.
                module.set_force_sum_reduction_for_comms(True)
        trainer = _trainer(model, device, parallel_dims=parallel_dims)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        balancing_dims = SimpleNamespace(
            full_dtensor=False,
            get_optional_mesh=lambda name: mesh if name == "loss" else None,
        )
        register_moe_load_balancing_hook(optimizer, [model], balancing_dims)
        moes = [part for part in model.modules() if isinstance(part, MoE)]
        dispatch_counts = {
            id(moe): torch.zeros_like(moe.tokens_per_expert_E) for moe in moes
        }
        checkpoint_scopes = []
        recomputed = {}
        for fqn, module in model.named_modules():
            if getattr(module, "checkpoint_impl", None) is CheckpointImpl.NO_REENTRANT:
                checkpoint_scopes.append(fqn)
            if isinstance(module, MoE):
                recomputed[id(module)] = any(
                    fqn.startswith(f"{scope}.") for scope in checkpoint_scopes
                )
        current_inputs = current_labels = None

        def record_dispatch(moe, result):
            population = _router_population(moe, current_inputs, current_labels)
            selected = result[1][population].detach().flatten()
            dispatch_counts[id(moe)].add_(
                selected.bincount(minlength=moe.router.num_experts)
            )

        hooks = [
            moe.router.register_forward_hook(
                lambda module, args, result, moe=moe: record_dispatch(moe, result)
            )
            for moe in moes
        ]
        total = torch.zeros((), device=device)
        for microbatch in range(2):
            index = rank * 2 + microbatch
            rows = slice(index, index + 1)
            current_inputs = {key: value[rows] for key, value in inputs.items()}
            current_labels = labels[rows]
            total += trainer.forward_backward_step(
                input_dict=current_inputs,
                labels=current_labels,
            ).detach()
        for hook in hooks:
            hook.remove()
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        state = trainer.aux_loss._states[0]
        aux_total = sum(
            value
            for name, value in zip(state.names, state.totals)
            if name.startswith("router_aux_loss/")
        ).clone()
        z_total = sum(
            value
            for name, value in zip(state.names, state.totals)
            if name.startswith("router_z_loss/")
        ).clone()
        dist.all_reduce(aux_total, op=dist.ReduceOp.SUM)
        dist.all_reduce(z_total, op=dist.ReduceOp.SUM)
        assert (
            torch.isfinite(total)
            and torch.isfinite(aux_total)
            and torch.isfinite(z_total)
        )
        assert total >= 0 and aux_total > 0 and z_total == 0
        if (labels != -100).sum() == 0:
            assert total == 0
        if reference is not None:
            # Match bf16 expert-gradient rounding at each accumulation boundary.
            terms = [
                _oracle(
                    reference,
                    {key: value[row : row + 1] for key, value in inputs.items()},
                    labels[row : row + 1],
                )
                for row in range(4)
            ]
            main = sum(term[0] for term in terms) / len(terms)
            aux = sum(term[1] for term in terms) / len(terms)
            z = sum(term[2] for term in terms) / len(terms)
            (main + aux + z).backward()
            torch.testing.assert_close(total, main.detach(), rtol=3e-5, atol=3e-6)
            torch.testing.assert_close(aux_total, aux.detach(), rtol=3e-5, atol=3e-8)
            torch.testing.assert_close(z_total, z.detach(), rtol=3e-5, atol=3e-8)
            _assert_gradients(model, reference)
        else:
            for name, parameter in model.named_parameters():
                assert parameter.grad is not None, name
                assert torch.isfinite(parameter.grad.to_local()).all(), name
        # Match the baseline hook: full-checkpointed blocks divide each local
        # float counter by two before the distributed reduction. Keep that
        # integer floor in the oracle because it can affect an odd count.
        expected_bias = []
        for moe in moes:
            torch.testing.assert_close(
                moe.tokens_per_expert_E, dispatch_counts[id(moe)], rtol=0, atol=0
            )
            counts = dispatch_counts[id(moe)].clone()
            if recomputed[id(moe)]:
                counts = counts // 2
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            direction = torch.sign(counts.double().mean() - counts.double()).float()
            delta = direction * moe.load_balance_coeff
            expected_bias.append((moe, moe.expert_bias_E + delta - delta.mean()))
        optimizer.step()
        for moe, expected in expected_bias:
            torch.testing.assert_close(moe.expert_bias_E, expected)
            received = [torch.empty_like(expected) for _ in range(2)]
            dist.all_gather(received, moe.expert_bias_E)
            torch.testing.assert_close(received[0], received[1], rtol=0, atol=0)
        assert all(
            moe.tokens_per_expert_E.count_nonzero() == 0
            for moe in model.modules()
            if isinstance(moe, MoE)
        )
        if reference is not None:
            torch.optim.SGD(reference.parameters(), lr=0.05).step()
            _assert_updates(model, reference, lr=0.05)
    finally:
        cpu_patches.undo()
        dist.destroy_process_group()


def _free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@pytest.mark.parametrize("empty_ce", [False, True])
def test_selected_cpu_fsdp2_sum_main_aux_gradients_and_update(
    tmp_path, monkeypatch, empty_ce
):
    _install_cpu_kernel_references(monkeypatch)
    _write_mds(tmp_path, _ROWS)
    inputs, labels = _pooled(list(_loader(tmp_path, padding_multiple=8)))
    if empty_ce:
        labels.fill_(-100)
    mp.start_processes(
        _fsdp_rank,
        args=(_free_port(), inputs, labels, "cpu"),
        nprocs=2,
        join=True,
        start_method="spawn",
    )


@pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="requires two CUDA GPUs and NCCL; CPU references do not cover this gate",
)
def test_selected_cuda_fsdp2_selective_ac_real_kernels(tmp_path):
    # No CPU patches enter this case. Missing GPU dependencies are an explicit
    # skip rather than an import failure during collection on a CPU host.
    pytest.importorskip("fla", reason="real GIFT 3.5 GDN kernels require fla")
    _write_mds(tmp_path, _ROWS)
    inputs, labels = _pooled(list(_loader(tmp_path, padding_multiple=8)))
    mp.start_processes(
        _fsdp_rank,
        args=(_free_port(), inputs, labels, "cuda"),
        nprocs=2,
        join=True,
        start_method="spawn",
    )


@pytest.mark.parametrize("mode", ["full", "selective"])
def test_selected_cpu_checkpoint_matches_off(tmp_path, monkeypatch, mode):
    _install_cpu_kernel_references(monkeypatch)
    torch.manual_seed(1003)
    _write_mds(tmp_path, _ROWS)
    batches = list(_loader(tmp_path, padding_multiple=8))
    pooled_inputs, labels = _pooled(batches)
    baseline = _model()
    checkpointed = deepcopy(baseline)
    ac_config = gift_3_5_debugmodel_sft().activation_checkpoint
    ac_config.mode = mode
    apply_ac(checkpointed, ac_config)
    results = []
    for model in (baseline, checkpointed):
        trainer = _trainer(model)
        losses = [
            trainer.forward_backward_step(
                input_dict=inputs,
                labels=targets,
            ).detach()
            for inputs, targets in batches
        ]
        results.append(
            (
                torch.stack(losses).sum(),
                trainer.aux_loss.metrics()["aux/router_aux_loss"],
                trainer.aux_loss.metrics()["aux/router_z_loss"],
            )
        )
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
    baseline_gradients = {
        name: parameter.grad for name, parameter in baseline.named_parameters()
    }
    # CheckpointWrapper deliberately preserves state_dict paths; named parameter
    # paths expose its wrapper and are normalized only for comparison.
    for name, parameter in checkpointed.named_parameters():
        original = name.replace("_checkpoint_wrapped_module.", "")
        torch.testing.assert_close(
            parameter.grad, baseline_gradients[original], rtol=0, atol=0, msg=original
        )
    assert baseline.state_dict().keys() == checkpointed.state_dict().keys()
