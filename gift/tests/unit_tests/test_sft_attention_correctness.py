"""SFT attention numerics; CPU references are not native CUDA acceptance.

Set SFT004_NATIVE_CUDA=1 to require the native cases. Missing CUDA/FLA then
fails, rather than turning a requested acceptance run into successful skips.
"""

import importlib
import json
import os
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from tests.unit_tests.test_gift_3_5_sft_integration import (
    _cpu_gdn_scan,
    _cpu_qkv_conv,
    _DIMS,
    _install_cpu_kernel_references,
    _model,
    _trainer,
)
from tests.utils import make_loss_metadata
from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.protocols.batch import BatchMetadata
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.validate import Validator
from torchtitan.datasets.streaming.text.collators import TextSFTCollator
from torchtitan.distributed.activation_checkpoint import apply_ac
from torchtitan.models.common.attention import (
    create_varlen_metadata_from_cu_seqlens,
    GatedDeltaNet,
    MLA,
    MaskType,
    VarlenAttention,
    VarlenMetadata,
)
from torchtitan.models.common.attention.linear import fla_custom_ops, gdn
from torchtitan.models.common.attention.softmax.kernels import varlen
from torchtitan.models.common.moe import MoE
from tests.unit_tests.sft_config_helpers import gift_3_5_debugmodel_sft


@pytest.fixture(params=["cpu", "native"])
def kernels(request, monkeypatch):
    original_threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(original_threads))
    torch.set_num_threads(1)
    if request.param == "cpu":
        _install_cpu_kernel_references(monkeypatch)
        monkeypatch.setattr(fla_custom_ops, "qkv_conv1d_unpack_op", _segmented_conv)
        monkeypatch.setattr(gdn, "gdn_chunk_op", _segmented_scan)
        return "cpu"
    if os.environ.get("SFT004_NATIVE_CUDA") != "1":
        pytest.skip("native acceptance requires SFT004_NATIVE_CUDA=1")
    assert torch.cuda.is_available(), "native SFT-004 acceptance requires CUDA"
    # Import failures and pinned FLA backward errors must fail this explicit gate.
    fla_source = Path(__file__).resolve().parents[2] / "contrib/flash-linear-attention"
    for name in ["fla.ops.common.fused_conv_qkv", "fla.ops.gated_delta_rule"]:
        module = importlib.import_module(name)
        assert Path(module.__file__).resolve().is_relative_to(fla_source), (
            f"native acceptance requires pinned FLA source overlay: {module.__file__}"
        )
        print("SFT004_NATIVE_FLA_SOURCE", name, module.__file__)
    triton = importlib.import_module("triton")
    print(
        "SFT004_NATIVE_RUNTIME",
        torch.__version__,
        torch.version.git_version,
        torch.version.cuda,
        triton.__version__,
        torch.cuda.get_device_name(),
    )
    return "cuda"


def _segments(value, cu):
    if cu is None:
        return [(0, value.shape[1])]
    assert value.shape[0] == 1
    ends = cu.tolist()
    return list(zip(ends, ends[1:]))


def _segmented_conv(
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
    pieces = [
        _cpu_qkv_conv(
            qkv[:, start:end],
            weight,
            heads,
            value_heads,
            key_dim,
            value_dim,
            None,
            norm,
            eps,
        )
        for start, end in _segments(qkv, cu)
    ]
    return tuple(torch.cat([piece[i] for piece in pieces], 1) for i in range(3))


def _segmented_scan(q, k, v, decay, beta, a_log, dt_bias, cu, *, cu_seqlens_cpu=None):
    return torch.cat(
        [
            _cpu_gdn_scan(
                q[:, start:end],
                k[:, start:end],
                v[:, start:end],
                decay[:, start:end],
                beta[:, start:end],
                a_log,
                dt_bias,
                None,
            )
            for start, end in _segments(q, cu)
        ],
        1,
    )


def _batch(device):
    # EOS=99 is an interior conversation turn, not an independent document seam.
    rows = [
        ([10, 11, 99, 12, 13, 14, 15, 16], [-100, -100, -100, 12, 13, 14, 15, 16]),
        ([20, 21, 99, 22, 23], [-100, -100, -100, 22, 23]),
    ]
    collate = TextSFTCollator(
        seq_len=128,
        pad_token_id=0,
        padding_multiple=128,
    )
    inputs, labels = collate(
        [
            {"tokens": torch.tensor(tokens), "labels": torch.tensor(targets)}
            for tokens, targets in rows
        ]
    )
    assert inputs["input"].shape == labels.shape == (2, 128)
    assert inputs["token_mask"].sum(-1).tolist() == [8, 5]
    return {key: value.to(device) for key, value in inputs.items()}, labels.to(device)


def _precision(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device == "cuda"
        else nullcontext()
    )


def _gradients(model):
    result = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            result[name.replace("_checkpoint_wrapped_module.", "")] = (
                parameter.grad.detach().clone()
            )
    return result


def _close(actual, expected, device, *, exact=False):
    # Expert bucket sizes/order and native kernels can reassociate reductions
    # before inherited bf16 casts; use one bf16 unit at tensor scale
    # and separately bound aggregate relative error (also near zero elements).
    if exact:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        epsilon = torch.finfo(torch.bfloat16).eps
        bound = epsilon * expected.abs().max().item() + 1e-7
        torch.testing.assert_close(actual, expected, rtol=epsilon, atol=bound)
        error = (actual.float() - expected.float()).norm()
        assert error <= epsilon * expected.float().norm() + 1e-7


def _error_metrics(actual, expected):
    difference = actual.detach().float() - expected.detach().float()
    return {
        "max_abs": difference.abs().max().item(),
        "relative_l2": (
            difference.norm() / expected.detach().float().norm().clamp_min(1e-20)
        ).item(),
        "reference_max": expected.detach().abs().max().item(),
    }


def _padding_metrics(actual, expected):
    return {
        "outputs": {
            key: _error_metrics(actual[key], expected[key])
            for key in ["hidden", "logits", "loss", "aux"]
        },
        "gradients": {
            name: _error_metrics(gradient, expected["grads"][name])
            for name, gradient in actual["grads"].items()
        },
    }


def _snapshot(model, inputs, labels, loss_kind, device):
    trainer = _trainer(model, device)
    if loss_kind == "ordinary":
        model._skip_lm_head = False
        trainer.loss_fn = CrossEntropyLoss.Config().build()
        trainer.aux_loss = AuxLossTracker(
            [model],
            parallel_dims=_DIMS,
            device=trainer.device,
            loss_fn=trainer.loss_fn,
        )
        trainer.aux_loss.begin_step()
    trainer.train_context = lambda: _precision(device)
    hidden = []
    handle = model.norm.register_forward_hook(
        lambda module, args, output: hidden.append(output.detach().clone())
    )
    try:
        loss = trainer.forward_backward_step(
            input_dict=inputs,
            labels=labels,
        )
    finally:
        handle.remove()
    with torch.no_grad(), _precision(device):
        logits = model.lm_head(hidden[0])
    mask = inputs["token_mask"]
    return {
        "hidden": hidden[0][mask],
        "logits": logits[mask],
        "loss": loss.detach(),
        "aux": torch.tensor(
            trainer.aux_loss.metrics()["aux/router_aux_loss"], device=device
        ),
        "counts": [
            part.tokens_per_expert_E.clone()
            for part in model.modules()
            if isinstance(part, MoE)
        ],
        "grads": _gradients(model),
    }


@pytest.mark.parametrize("loss_kind", ["ordinary", "chunked"])
def test_fixed_width_padding_and_checkpoint_numerics(
    kernels, loss_kind, record_property
):
    torch.manual_seed(1004)
    # Padding-value invariance uses the fixed physical router population.
    baseline = _model(kernels)
    inputs, labels = _batch(kernels)
    changed = {key: value.clone() for key, value in inputs.items()}
    changed["input"][~inputs["token_mask"]] = 60
    reference = None
    off_results = []
    for mode in ["none", "full", "selective"]:
        mode_results = []
        for batch in [inputs, changed]:
            model = deepcopy(baseline)
            if mode != "none":
                config = gift_3_5_debugmodel_sft().activation_checkpoint
                config.mode = mode
                apply_ac(model, config)
            result = _snapshot(model, batch, labels, loss_kind, kernels)
            mode_results.append(result)
            if mode == "none":
                off_results.append(result)
                if batch is changed:
                    record_property(
                        "padding_numerics",
                        json.dumps(_padding_metrics(result, reference)),
                    )
            checkpoint_reference = off_results[0 if batch is inputs else 1]
            if reference is None:
                reference = result
            for key in ["hidden", "logits", "loss", "aux"]:
                _close(result[key], reference[key], kernels)
                _close(
                    result[key],
                    checkpoint_reference[key],
                    kernels,
                    exact=kernels == "cpu",
                )
            assert result["grads"].keys() == reference["grads"].keys()
            for name, grad in result["grads"].items():
                _close(grad, reference["grads"][name], kernels)
                _close(
                    grad,
                    checkpoint_reference["grads"][name],
                    kernels,
                    exact=kernels == "cpu",
                )
            assert result["grads"]["tok_embeddings.weight"][60].count_nonzero() == 0
        for actual, expected in zip(
            mode_results[0]["counts"], mode_results[1]["counts"]
        ):
            _close(actual, expected, kernels, exact=True)


def test_prompt_turn_eos_and_future_causality_through_train_eval_preparation(kernels):
    torch.manual_seed(1004)
    model = _model(kernels).eval()
    inputs, labels = _batch(kernels)
    trainer = _trainer(model, kernels)
    validator = Validator.__new__(Validator)
    validator.dl_config = trainer.config.dataloader
    validator.parallel_dims = _DIMS
    validator.parallelism = trainer.config.parallelism
    validator.loss_fn = trainer.loss_fn
    validator.aux_loss = None
    validator._batch_pad_token_id = trainer._batch_pad_token_id
    train = trainer.post_dataloading_process(inputs, labels)
    evaluation = validator.post_dataloading_process(inputs, labels, [model])
    for actual, expected in zip(train[:2], evaluation[:2]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert train[2] == evaluation[2] == {}
    torch.testing.assert_close(
        train[3]["batch_metadata"]._asdict(),
        evaluation[3]["batch_metadata"]._asdict(),
        rtol=0,
        atol=0,
    )
    train_metadata = train[3]["batch_metadata"]
    evaluation_metadata = evaluation[3]["batch_metadata"]
    for actual, expected in zip(
        (train_metadata.positions, train_metadata.token_mask),
        (evaluation_metadata.positions, evaluation_metadata.token_mask),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert train_metadata.positions[0, :8].tolist() == list(range(8))
    assert labels[0, 0] == -100 and train_metadata.token_mask[0, 0]

    def forward(tokens):
        with _precision(kernels):
            return model(tokens, **train[3])

    original = forward(train[0])
    future = train[0].clone()
    future[0, 6] = 61
    altered = forward(future)
    _close(altered[0, :6], original[0, :6], kernels)
    prompt = train[0].clone()
    prompt[0, 0] = 62
    assert (forward(prompt)[0, 3] - original[0, 3]).abs().max() > 1e-5
    # Main CE only after the EOS must reach ignored prompt and turn EOS.
    answer_labels = torch.full_like(labels, -100)
    answer_labels[0, 3] = labels[0, 3]
    with _precision(kernels):
        logits = model.lm_head(original)
    loss = CrossEntropyLoss.Config().build()
    loss(
        logits,
        answer_labels,
        batch_metadata=make_loss_metadata(answer_labels),
    ).backward()
    assert model.tok_embeddings.weight.grad[10].abs().sum() > 0
    assert model.tok_embeddings.weight.grad[99].abs().sum() > 0
    assert model.tok_embeddings.weight.grad[15].count_nonzero() == 0


def _selected_gdn(device):
    config = deepcopy(
        next(
            layer.attention
            for layer in gift_3_5_debugmodel_sft().model_spec.model.layers
            if isinstance(layer.attention, GatedDeltaNet.Config)
        )
    )
    config.mask_type = MaskType.BLOCK_CAUSAL
    module = config.build().to(device)
    module.init_states(buffer_device=torch.device(device))
    return module


def test_gdn_independent_documents_outputs_input_and_parameter_gradients(kernels):
    torch.manual_seed(1004)
    packed = _selected_gdn(kernels)
    separate = deepcopy(packed)
    separate.varlen = False
    ends = [0, 5, 12, 16, 24]
    cu = torch.tensor(ends, dtype=torch.int32, device=kernels)
    meta = VarlenMetadata(cu, cu, 8, 8)
    x = torch.randn(2, 12, 256, device=kernels, requires_grad=True)
    isolated_x = x.detach().clone().requires_grad_(True)
    with _precision(kernels):
        output = packed(x, None, meta)
        flat = isolated_x.reshape(1, 24, 256)
        expected = torch.cat(
            [
                separate(flat[:, start:end], None, None)
                for start, end in zip(ends, ends[1:])
            ],
            1,
        ).reshape_as(output)
    _close(output, expected, kernels)
    # The same weighted scalar objective preserves the physical-row denominator;
    # this attention-only fixture does not assert independently normalized MoE aux.
    upstream = torch.randn_like(output)
    (output.float() * upstream).sum().backward()
    (expected.float() * upstream).sum().backward()
    _close(x.grad, isolated_x.grad, kernels)
    for name, grad in _gradients(packed).items():
        _close(grad, _gradients(separate)[name], kernels)
    changed = x.detach().clone()
    changed[0, :5] += 3
    with torch.no_grad(), _precision(kernels):
        altered = packed(changed, None, meta)
    _close(altered[0, 5:], output.detach()[0, 5:], kernels)
    _close(altered[1], output.detach()[1], kernels)


@pytest.mark.parametrize("missing_reset", ["conv", "scan"])
def test_reference_fixture_detects_each_missing_gdn_reset(monkeypatch, missing_reset):
    _install_cpu_kernel_references(monkeypatch)
    monkeypatch.setattr(fla_custom_ops, "qkv_conv1d_unpack_op", _segmented_conv)
    monkeypatch.setattr(gdn, "gdn_chunk_op", _segmented_scan)
    torch.manual_seed(1004)
    module = _selected_gdn("cpu")
    x = torch.randn(1, 12, 256)
    cu = torch.tensor([0, 5, 12], dtype=torch.int32)
    meta = VarlenMetadata(cu, cu, 7, 7)
    correct = module(x, None, meta)
    if missing_reset == "conv":
        monkeypatch.setattr(
            fla_custom_ops,
            "qkv_conv1d_unpack_op",
            lambda qkv,
            weight,
            heads,
            value_heads,
            key_dim,
            value_dim,
            cu,
            norm,
            eps,
            *,
            cu_seqlens_cpu=None: (
                _cpu_qkv_conv(
                    qkv, weight, heads, value_heads, key_dim, value_dim, None, norm, eps
                )
            ),
        )
    else:
        monkeypatch.setattr(
            gdn,
            "gdn_chunk_op",
            lambda q,
            k,
            v,
            decay,
            beta,
            a_log,
            dt_bias,
            cu,
            *,
            cu_seqlens_cpu=None: _cpu_gdn_scan(
                q, k, v, decay, beta, a_log, dt_bias, None
            ),
        )
    broken = module(x, None, meta)
    with pytest.raises(AssertionError):
        _close(broken[:, 5:], correct[:, 5:], "cpu")


def _fixed_row_grouped_mm(value, weights, *, offs):
    ends = [0, *offs.tolist()]
    pieces = []
    for expert, (start, end) in enumerate(zip(ends, ends[1:])):
        if start == end:
            pieces.append(
                (value[start:end].float() @ weights[expert].float()).to(value.dtype)
            )
        else:
            pieces.append(
                torch.stack(
                    [
                        (row.float() @ weights[expert].float()).to(value.dtype)
                        for row in value[start:end]
                    ]
                )
            )
    return torch.cat(pieces)


@pytest.mark.parametrize("kernels", ["cpu"], indirect=True)
def test_padding_rounding_control_fixed_row_expert_matmul(
    kernels, monkeypatch, record_property
):
    """Diagnostic: hold expert matmul reduction shape fixed across PAD values."""
    monkeypatch.setattr(torch, "_grouped_mm", _fixed_row_grouped_mm)
    torch.manual_seed(1004)
    baseline = _model()
    inputs, labels = _batch("cpu")
    changed = {key: value.clone() for key, value in inputs.items()}
    changed["input"][~inputs["token_mask"]] = 60
    expected = _snapshot(deepcopy(baseline), inputs, labels, "ordinary", "cpu")
    actual = _snapshot(deepcopy(baseline), changed, labels, "ordinary", "cpu")
    record_property(
        "fixed_row_padding_numerics", json.dumps(_padding_metrics(actual, expected))
    )
    for key in ["hidden", "logits", "loss", "aux"]:
        _close(actual[key], expected[key], "cpu", exact=True)
    for name, grad in actual["grads"].items():
        _close(grad, expected["grads"][name], "cpu")


def test_selected_sdpa_matches_explicit_causal_softmax_and_input_gradients(kernels):
    torch.manual_seed(1004)
    config = next(
        layer.attention
        for layer in gift_3_5_debugmodel_sft().model_spec.model.layers
        if isinstance(layer.attention, MLA.Config)
    )
    attention = config.inner_attention.build()
    dtype = torch.bfloat16 if kernels == "cuda" else torch.float32
    q = torch.randn(
        2,
        12,
        config.n_heads,
        config.qk_nope_head_dim + config.qk_rope_head_dim,
        device=kernels,
        dtype=dtype,
        requires_grad=True,
    )
    k = torch.randn_like(q, requires_grad=True)
    v = torch.randn(
        2,
        12,
        config.n_heads,
        config.v_head_dim,
        device=kernels,
        dtype=dtype,
        requires_grad=True,
    )
    reference_inputs = [
        value.detach().clone().requires_grad_(True) for value in (q, k, v)
    ]
    output = attention(q, k, v)
    rq, rk, rv = [value.float().transpose(1, 2) for value in reference_inputs]
    scores = rq @ rk.transpose(-1, -2) / q.shape[-1] ** 0.5
    future = torch.ones(12, 12, device=kernels, dtype=torch.bool).triu(1)
    expected = (
        (scores.masked_fill(future, -torch.inf).softmax(-1) @ rv)
        .transpose(1, 2)
        .to(dtype)
    )
    _close(output, expected, kernels)
    upstream = torch.randn_like(output)
    (output.float() * upstream).sum().backward()
    (expected.float() * upstream).sum().backward()
    for actual, reference in zip((q, k, v), reference_inputs):
        _close(actual.grad, reference.grad, kernels)


def _reference_varlen_softmax(
    q, k, v, cu_q, cu_k, max_q, max_k, *, scale, window_size, **kwargs
):
    assert torch.equal(cu_q, cu_k) and window_size == (-1, 0)
    ends = cu_q.tolist()
    output = []
    for start, end in zip(ends, ends[1:]):
        rq, rk, rv = [value[start:end].float().transpose(0, 1) for value in (q, k, v)]
        logits = rq @ rk.transpose(-1, -2) * scale
        future = torch.ones(end - start, end - start, dtype=torch.bool).triu(1)
        output.append(
            (logits.masked_fill(future, -torch.inf).softmax(-1) @ rv).transpose(0, 1)
        )
    return torch.cat(output).to(v.dtype)


@pytest.mark.parametrize("kernels", ["cpu"], indirect=True)
def test_hybrid_varlen_diagnostic_main_token_ce_document_isolation(
    kernels, monkeypatch
):
    """Existing block-causal variant, distinct from selected causal SDPA preset."""
    monkeypatch.setattr(varlen, "varlen_attn", _reference_varlen_softmax)
    torch.manual_seed(1004)
    config = deepcopy(gift_3_5_debugmodel_sft().model_spec.model)
    for layer in config.layers:
        layer.attention.mask_type = MaskType.BLOCK_CAUSAL
        if isinstance(layer.attention, MLA.Config):
            layer.attention.inner_attention = VarlenAttention.Config()
    packed = config.build()
    packed.init_states(buffer_device=torch.device("cpu"))
    packed.eval()
    separate = deepcopy(packed)
    tokens = torch.arange(10, 34).reshape(2, 12)
    positions = torch.tensor(
        [list(range(5)) + list(range(7)), list(range(4)) + list(range(8))],
        dtype=torch.int32,
    )
    inputs = {
        "input": tokens,
        "positions": positions,
        "token_mask": torch.ones_like(tokens, dtype=torch.bool),
    }
    labels = tokens.roll(-1, dims=1)
    labels[0, [0, 4, 5, 11]] = -100
    labels[1, [0, 3, 4, 11]] = -100
    # Labels are already shifted here; restore their source-token validity.
    inputs["token_labels_mask"] = (labels != -100).roll(1, dims=1)
    inputs["pre_shift_target_counts"] = inputs["token_labels_mask"].sum(-1)
    trainer = _trainer(packed)
    prepared = trainer.post_dataloading_process(inputs, labels)
    validator = Validator.__new__(Validator)
    validator.dl_config = trainer.config.dataloader
    validator.parallel_dims = _DIMS
    validator.parallelism = trainer.config.parallelism
    validator.loss_fn = trainer.loss_fn
    validator.aux_loss = None
    validator._batch_pad_token_id = trainer._batch_pad_token_id
    evaluation = validator.post_dataloading_process(inputs, labels, [packed])
    prepared_metadata = prepared[3]["batch_metadata"]
    evaluation_metadata = evaluation[3]["batch_metadata"]
    for metadata in (prepared_metadata, evaluation_metadata):
        torch.testing.assert_close(metadata.positions, positions, rtol=0, atol=0)
        torch.testing.assert_close(
            metadata.token_mask, inputs["token_mask"], rtol=0, atol=0
        )
    packed_embeddings, separate_embeddings, metadata = [], [], []

    def capture(storage):
        def hook(module, args, output):
            output.retain_grad()
            storage.append(output)

        return hook

    hooks = [
        packed.tok_embeddings.register_forward_hook(capture(packed_embeddings)),
        separate.tok_embeddings.register_forward_hook(capture(separate_embeddings)),
    ]
    hooks += [
        layer.attention.register_forward_pre_hook(
            lambda module, args: metadata.append(args[2])
        )
        for layer in packed.layers.values()
    ]
    try:
        actual = packed(prepared[0], **prepared[3])
        ends = [0, 5, 12, 16, 24]
        flat = tokens.flatten().unsqueeze(0)
        flat_labels_mask = inputs["token_labels_mask"].flatten().unsqueeze(0)
        separate_outputs = []
        for start, end in zip(ends, ends[1:]):
            length = end - start
            separate_outputs.append(
                separate(
                    flat[:, start:end],
                    attention_masks=create_varlen_metadata_from_cu_seqlens(
                        torch.tensor([0, length], dtype=torch.int32)
                    ),
                    batch_metadata=BatchMetadata(
                        token_mask=torch.ones(1, length, dtype=torch.bool),
                        positions=torch.arange(length, dtype=torch.int32).unsqueeze(0),
                        token_labels_mask=flat_labels_mask[:, start:end],
                    ),
                )
            )
        expected = torch.cat(separate_outputs, dim=1).reshape_as(actual)
        assert len(metadata) == 6 and all(item is metadata[0] for item in metadata)
        assert metadata[0].cu_seq_q.tolist() == ends
        _close(actual, expected, "cpu")
        loss = CrossEntropyLoss.Config().build()
        actual_loss = loss(
            actual,
            labels,
            batch_metadata=prepared_metadata,
        )
        expected_loss = loss(
            expected,
            labels,
            batch_metadata=prepared_metadata,
        )
        _close(actual_loss, expected_loss, "cpu")
        actual_loss.backward()
        expected_loss.backward()
        expected_input_grad = torch.cat(
            [embedding.grad for embedding in separate_embeddings], 1
        ).reshape(2, 12, 256)
        _close(packed_embeddings[0].grad, expected_input_grad, "cpu")
        expected_gradients = _gradients(separate)
        for name, grad in _gradients(packed).items():
            _close(grad, expected_gradients[name], "cpu")
    finally:
        for hook in hooks:
            hook.remove()
    changed = tokens.clone()
    changed[0, :5] += 50
    with torch.no_grad():
        altered = packed(changed, **prepared[3])
    _close(altered[0, 5:], actual.detach()[0, 5:], "cpu")
    _close(altered[1], actual.detach()[1], "cpu")


def test_native_gdn_conv_and_scan_match_explicit_reference_gradients(kernels):
    if kernels == "cpu":
        pytest.skip("native-vs-reference kernel parity requires CUDA")
    torch.manual_seed(1004)
    config = next(
        layer.attention
        for layer in gift_3_5_debugmodel_sft().model_spec.model.layers
        if isinstance(layer.attention, GatedDeltaNet.Config)
    )
    width = 2 * config.key_dim + config.value_dim
    qkv = (
        torch.randn(1, 24, width, device=kernels, dtype=torch.bfloat16) * 0.1
    ).requires_grad_()
    weight = (
        torch.randn(width, 1, config.conv_size, device=kernels) * 0.3
    ).requires_grad_()
    decay = torch.randn(1, 24, config.num_v_heads, device=kernels, requires_grad=True)
    beta = torch.rand_like(decay, requires_grad=True)
    a_log = torch.zeros(config.num_v_heads, device=kernels, requires_grad=True)
    dt_bias = torch.full_like(a_log, -2, requires_grad=True)
    leaves = [qkv, weight, decay, beta, a_log, dt_bias]
    reference = [value.detach().clone().requires_grad_(True) for value in leaves]
    cu = torch.tensor([0, 5, 12, 16, 24], dtype=torch.int32, device=kernels)
    static = (
        config.num_k_heads,
        config.num_v_heads,
        config.head_k_dim,
        config.head_v_dim,
        cu,
        config.qkv.normalize_qk,
        config.qkv.eps,
    )
    native_qkv = fla_custom_ops.qkv_conv1d_unpack_op(qkv, weight, *static)
    expected_qkv = _segmented_conv(reference[0], reference[1], *static)
    for actual, expected in zip(native_qkv, expected_qkv):
        _close(actual, expected, kernels)
    actual = fla_custom_ops.gdn_chunk_op(*native_qkv, decay, beta, a_log, dt_bias, cu)
    expected = _segmented_scan(*expected_qkv, *reference[2:], cu)
    _close(actual, expected, kernels)
    upstream = torch.randn_like(actual)
    (actual.float() * upstream).sum().backward()
    (expected.float() * upstream).sum().backward()
    for actual, expected in zip(leaves, reference):
        assert actual.grad is not None and torch.isfinite(actual.grad).all()
        _close(actual.grad, expected.grad, kernels)


def test_native_backend_forward_backward_observables(kernels):
    if kernels == "cpu":
        pytest.skip("backend observables require native CUDA")
    torch.manual_seed(1004)
    model = _model(kernels)
    inputs, labels = _batch(kernels)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        _snapshot(model, inputs, labels, "chunked", kernels)
        torch.cuda.synchronize()
    events = {entry.key for entry in profile.key_averages()}
    backends = sorted(name for name in events if "scaled_dot_product" in name)
    print("SFT004_NATIVE_SDPA_EVENTS", backends)
    print(
        "SFT004_NATIVE_FLA_EVENTS",
        sorted(name for name in events if "torchtitan::" in name),
    )
    assert any(
        "flash_attention" in name
        or "cudnn_attention" in name
        or "attention_math" in name
        for name in backends
    ), backends
    assert "torchtitan::qkv_conv1d_unpack" in events
    assert "torchtitan::gdn_chunk" in events
    assert "torchtitan::fla_vjp" in events
