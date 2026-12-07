"""Check LM-head monitoring at the loss boundary."""

import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.unit_tests.callbacks.trainer_stub import make_trainer, snapshot
from torchtitan.callbacks.base import PreparedTokens
from torchtitan.callbacks.builtin.monitoring import MonitoringCallback
from torchtitan.callbacks.metrics.reducers import ParallelReducer
from torchtitan.callbacks.metrics.stats import apply_stat_op
from torchtitan.callbacks.sources import modelling_source
from torchtitan.callbacks.sources.modelling_source import (
    _HEAD_STATS,
    HeadModellingHook,
    ModellingSource,
)
from torchtitan.callbacks.sources.trainer_source import TrainerSource
from torchtitan.components import _lm_head_observation, loss as loss_module
from torchtitan.components.batch import row_loss_weights, shift_mtp_labels
from torchtitan.components.loss import IGNORE_INDEX, MTPLoss
from torchtitan.config.schema.callbacks.metrics.sample import (
    AxisSpec,
    MetricConfig,
    MetricStepConfig,
    ReduceConfig,
    ReduceStageConfig,
    StatOpConfig,
)
from torchtitan.distributed.backends.fsdp2 import FSDP2Backend
from torchtitan.models.common.embeddings.token_debeddings import Unembedding
from torchtitan.models.common.regularization import (
    HiddenZLoss,
    apply_softcap,
    attach_hidden_z_loss,
)
from torchtitan.protocols.batch import BatchMetadata, HiddenZWeights, MTPLossInputs


def _batch_metadata(labels, num_mtp, token_mask=None):
    targets = torch.stack(
        [shift_mtp_labels(labels, head) for head in range(num_mtp + 1)], dim=-1
    )
    weights = []
    for head_labels in targets.unbind(-1):
        valid = head_labels.ne(IGNORE_INDEX)
        weights.append(row_loss_weights(valid, valid.sum(dim=-1)))
    physical = (
        torch.ones_like(labels, dtype=torch.bool) if token_mask is None else token_mask
    )
    return BatchMetadata(
        ce_weights=weights[0],
        mtp_loss=MTPLossInputs(targets, torch.stack(weights, dim=-1)),
        hidden_z_weights=HiddenZWeights(
            intermediate=row_loss_weights(physical, physical.sum(dim=-1))
        ),
        token_mask=token_mask,
        token_count_mask=None if token_mask is None else token_mask.cpu(),
        num_valid_tokens=None if token_mask is None else int(token_mask.sum()),
    )


def _run(
    cap=0.0,
    *,
    use_cuda_ce=False,
    mode="full",
    hook=None,
    metric=None,
    device="cpu",
    vocab=32,
    loss_weights=(0.3,),
    num_chunks=2,
    label_rows=None,
    padded=False,
):
    if label_rows is None:
        label_rows = [[2, 20, IGNORE_INDEX, 30, 3], [3, 5, 6, 9, IGNORE_INDEX]]
    labels = torch.tensor(label_rows, device=device)
    token_mask = None
    if padded:
        token_mask = torch.ones_like(labels, dtype=torch.bool)
        token_mask[0, -2:] = False
        labels = labels.masked_fill(~token_mask, IGNORE_INDEX)
    config = Unembedding.Config(in_features=4, out_features=vocab, logit_softcap=cap)
    head = config.build().to(device=device, dtype=torch.bfloat16)
    rng = torch.Generator(device=device).manual_seed(7)
    hidden = torch.randn(
        (len(loss_weights) + 1, *labels.shape, config.in_features),
        dtype=torch.bfloat16,
        device=device,
        generator=rng,
    )
    weights = torch.linspace(-32, 32, vocab * 4, device=device).view(vocab, 4)
    with torch.no_grad():
        head.weight.copy_(weights)
        if metric is not None:
            head.weight[: vocab // 2].fill_(-0.5)
            head.weight[vocab // 2 :].fill_(-1)
            hidden.fill_(1)
    if hook == "hidden_z":
        attach_hidden_z_loss(HiddenZLoss(coef=0.1, on="input"), head)

    loss = MTPLoss(
        MTPLoss.Config(
            loss_weights=list(loss_weights),
            num_chunks=num_chunks,
            use_cuda_ce=use_cuda_ce,
        )
    )
    loss.set_lm_head(head)
    batch = _batch_metadata(labels, len(loss_weights), token_mask)
    dims = SimpleNamespace(
        pp=1, cp=1, tp=1, pp_enabled=False, get_optional_mesh=lambda _: None
    )
    model = nn.ModuleDict({"lm_head": head})
    trainer = make_trainer(
        model_parts=[model], parallel_dims=dims, loss_fn=loss, device=device
    )
    state = snapshot(trainer, prepared_tokens=(PreparedTokens(labels, token_mask),))
    accuracy = None
    if mode in ("full", "topk", "hidden+topk"):
        accuracy = TrainerSource(TrainerSource.Config(topk_accuracy=[1, 5, 20]))
    modelling = None
    if mode in ("full", "hidden", "hidden+topk", "output", "grad_output"):
        capture_hidden = mode in ("full", "hidden", "hidden+topk")
        metrics = (
            [metric]
            if metric is not None
            else [
                MetricConfig(
                    name=name,
                    pipeline=list(plan),
                    reduce=ReduceConfig(
                        group="loss",
                        op={"min": "min", "max": "max", "amax": "max"}.get(
                            name, "mean"
                        ),
                    ),
                )
                for name, plan in _HEAD_STATS
            ]
        )
        config = ModellingSource.Config(
            capture_inputs=capture_hidden,
            capture_grad_inputs=capture_hidden,
            capture_forward=mode in ("full", "output"),
            capture_backward=mode in ("full", "grad_output"),
            include_patterns=["^lm_head$"],
            metrics=metrics,
        )
        modelling = ModellingSource(config)
    sources = [source for source in (accuracy, modelling) if source is not None]
    for source in sources:
        source.reducer = ParallelReducer(parallel_dims=dims)
        source.fit_start(state)
        source.active = True
        source.batch_start(state)
        source.batch_prepared(state)

    saved = []

    def install_output_hook(*args):
        remover.remove()

        def save_output(_module, _inputs, output):
            # Keep the original allocation to detect accidental in-place reuse.
            saved.append(output.detach())

        head.register_forward_hook(save_output)

    if hook == "pre":
        remover = head.register_forward_pre_hook(install_output_hook)
    elif hook == "weight":
        remover = head.weight.register_hook(install_output_hook)

    try:
        value = loss(hidden.requires_grad_(), labels, batch_metadata=batch)
        value.backward()
        ids, counts, records = (), None, {}
        if accuracy:
            ids = tuple(accuracy._topk_chunks)
            accuracy.after_forward(state)
            counts = accuracy._counts
        if modelling:
            modelling.batch_end(state)
            records = {record.name: record for record in modelling.drain()}
        training = (value.detach(), hidden.grad, head.weight.grad)
        return training, (ids, counts), records, saved
    finally:
        for source in sources:
            source.close()


def test_pipeline_mtp_accuracy_stitches_prepared_main_targets():
    labels = torch.tensor([[1, 2, IGNORE_INDEX], [4, 5, 6]])
    state = SimpleNamespace(
        labels=torch.full_like(labels, IGNORE_INDEX),
        prepared_tokens=tuple(
            PreparedTokens(row, None) for row in labels.split(1, dim=0)
        ),
    )
    source = TrainerSource(TrainerSource.Config(topk_accuracy=[1]))
    source.active = True
    source._logits_hooked = True
    source.batch_prepared(state)
    for row in labels.split(1, dim=0):
        source._topk_chunks.extend(row.unsqueeze(-1).split((1, 2), dim=1))

    source.after_forward(state)

    torch.testing.assert_close(source._counts, torch.tensor([5, 5]))


def _reference_stats(tensor, *, raw_stats):
    axes = AxisSpec(names=("batch", "sequence", "hidden"))
    values = []
    for name, plan in _HEAD_STATS:
        value = tensor.detach()
        for step in plan:
            value = apply_stat_op(value, axes, step)
        if raw_stats:
            if name in ("mean", "amean"):
                samples = tensor.detach() if name == "mean" else tensor.detach().abs()
                value = samples.sum(dtype=torch.float64)
            elif name == "l2norm":
                value = apply_stat_op(tensor.detach(), axes, plan[0]).sum()
            elif name in (
                "zero_ratio",
                "finite_ratio",
                "actabs_gt_1000",
                "actrel_gt_100",
            ):
                value = (value.double() * tensor.numel()).round()
        values.append(value.double() if raw_stats else value.float())
    return torch.stack(values)


@pytest.fixture
def cuda_calls(monkeypatch):
    # Keep real module/autograd behavior on CPU and substitute only the CUDA ops.
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(loss_module, "prepare_cuda_ce", lambda: None)
    monkeypatch.setattr(modelling_source, "bf16_modelling_stats", _reference_stats)
    calls = []

    def simulate(
        logits,
        labels,
        scales,
        cap,
        *,
        topk=0,
        stats=False,
        grad_stats=False,
        raw_stats=False,
    ):
        raw = logits.detach().clone().requires_grad_()
        public = apply_softcap(raw, cap)
        losses = torch.nn.functional.cross_entropy(
            public.float().flatten(0, -2),
            labels.flatten(),
            reduction="none",
            ignore_index=IGNORE_INDEX,
        ).view_as(labels)
        grad_raw, grad_public = torch.autograd.grad(
            (losses * scales).sum(), (raw, public)
        )
        logits.copy_(grad_raw)
        main = public if public.ndim == 3 else public.select(-2, 0)
        ids = main.detach().topk(topk, dim=-1).indices if topk else None
        out = _reference_stats(public, raw_stats=raw_stats) if stats else None
        grad = (
            _reference_stats(grad_public, raw_stats=raw_stats) if grad_stats else None
        )
        return losses.detach(), ids, out, grad

    def observed(*args, topk, stats, softcap_cache, raw_stats, grad_stats=None):
        if grad_stats is None:
            grad_stats = stats
        calls.append((topk, stats, grad_stats))
        return simulate(
            *args, topk=topk, stats=stats, grad_stats=grad_stats, raw_stats=raw_stats
        )

    def plain(*args):
        calls.append("plain")
        return simulate(*args)[0]

    monkeypatch.setattr(_lm_head_observation, "cuda_ce_observed", observed)
    monkeypatch.setattr(_lm_head_observation, "cuda_ce", plain)
    monkeypatch.setattr(loss_module, "cuda_ce", plain)
    return calls


def test_pipeline_accuracy_keeps_consuming_ce_with_stock_hook(cuda_calls):
    labels = torch.tensor([[1, 2, IGNORE_INDEX], [3, 0, 1]])
    targets = labels.clamp_min(0)
    main_ids = targets.clone()
    main_ids[1, 0] = 0
    main_hidden = torch.nn.functional.one_hot(main_ids, num_classes=4)
    main_hidden = main_hidden + 0.25 * torch.nn.functional.one_hot(
        targets, num_classes=4
    )
    mtp_hidden = torch.nn.functional.one_hot((targets + 1) % 4, num_classes=4)
    hidden = torch.stack((main_hidden, mtp_hidden)).to(torch.bfloat16)
    head = Unembedding.Config(in_features=4, out_features=4).build().to(torch.bfloat16)
    with torch.no_grad():
        head.weight.copy_(torch.eye(4))
    loss = MTPLoss(MTPLoss.Config(loss_weights=[0.3], num_chunks=2, use_cuda_ce=True))
    loss.set_lm_head(head)
    model = nn.ModuleDict({"lm_head": head})
    dims = SimpleNamespace(
        pp=2,
        cp=1,
        tp=1,
        pp_enabled=True,
        tp_enabled=False,
        dp_replicate=1,
        dp_shard=1,
        world_size=2,
        get_optional_mesh=lambda _: None,
    )
    trainer = make_trainer(
        model_parts=[model],
        parallel_dims=dims,
        loss_fn=loss,
        config=SimpleNamespace(training=SimpleNamespace(local_batch_size=2)),
    )
    callback = MonitoringCallback(
        MonitoringCallback.Config(
            log_interval=2,
            sources={"trainer": TrainerSource.Config(topk_accuracy=[1, 2])},
        ),
        sharding_backend=FSDP2Backend(),
    )
    callback.fit_start(snapshot(trainer, step=0))
    observed = (2, False, False)
    expected_dispatch = {1: ["plain"] * 4, 2: [observed] * 4, 3: [], 4: []}
    results = []
    try:
        for step, dispatch in expected_dispatch.items():
            cuda_calls.clear()
            head.zero_grad(set_to_none=True)
            step_hidden = hidden.detach().requires_grad_()
            micro_targets = labels.split(1, dim=0)
            state = snapshot(
                trainer,
                step=step,
                prepared_tokens=tuple(
                    PreparedTokens(row, None) for row in micro_targets
                ),
            )
            callback.batch_start(state)
            callback.batch_prepared(state)
            foreign_outputs = []

            def save_output(_module, _inputs, output):
                foreign_outputs.append(output.detach())

            with (
                head.register_forward_hook(save_output) if step >= 3 else nullcontext()
            ):
                values = []
                for micro_hidden, micro_labels in zip(
                    step_hidden.split(1, dim=1), micro_targets, strict=True
                ):
                    values.append(
                        loss(
                            micro_hidden,
                            micro_labels,
                            batch_metadata=_batch_metadata(micro_labels, 1),
                        )
                    )
                value = torch.stack(values).sum()
                value.backward()
            assert cuda_calls == dispatch
            assert len(foreign_outputs) == (4 if step >= 3 else 0)
            callback.after_forward(state)
            callback.batch_end(state)
            accuracy = {
                record.name: record.value
                for record in state._records
                if record.name.startswith("token_accuracy/")
            }
            expected_accuracy = (
                {
                    "token_accuracy/top1": torch.tensor(0.8),
                    "token_accuracy/top2": torch.tensor(1.0),
                }
                if step % 2 == 0
                else {}
            )
            torch.testing.assert_close(accuracy, expected_accuracy)
            results.append((value.detach(), step_hidden.grad, head.weight.grad))
        for result in results[:3]:
            torch.testing.assert_close(result, results[-1])
    finally:
        callback.close()


@pytest.mark.parametrize(
    "cap,mode,hook,dispatch",
    [
        (0.0, "full", None, (20, True, True)),
        (30.0, "full", None, (20, True, True)),
        (30.0, "output", None, (0, True, False)),
        (30.0, "grad_output", None, (0, False, True)),
        (30.0, "topk", None, (20, False, False)),
        (0.0, "hidden", None, "plain"),
        (30.0, "hidden+topk", None, (20, False, False)),
        (30.0, "full", "pre", None),
        (0.0, "full", "weight", None),
        (0.0, "full", "hidden_z", (20, True, True)),
        (30.0, "full", "hidden_z", None),
        (0.0, "off", "hidden_z", "plain"),
    ],
)
def test_observation_matches_public_hooks(cuda_calls, cap, mode, hook, dispatch):
    kwargs = dict(cap=cap, mode=mode, hook=hook)
    base, (base_ids, base_counts), base_records, base_saved = _run(**kwargs)
    if hook == "hidden_z":
        assert not torch.equal(base[1], _run(cap, mode="off")[0][1])

    training, (ids, counts), records, saved = _run(**kwargs, use_cuda_ce=True)
    assert cuda_calls == ([] if dispatch is None else [dispatch, dispatch])
    torch.testing.assert_close(ids, base_ids)
    torch.testing.assert_close((training, counts), (base, base_counts))
    assert list(records) == list(base_records)
    for name, record in records.items():
        torch.testing.assert_close(record.value, base_records[name].value)
        assert record.pending_stages == base_records[name].pending_stages
        assert record.sum_count == base_records[name].sum_count
    if hook in ("pre", "weight"):
        assert len(saved) == (2 if hook == "pre" else 1)
        torch.testing.assert_close(saved, base_saved)


def test_padded_head_observations_use_native_token_mask(cuda_calls):
    base = _run(cap=30.0, padded=True)
    result = _run(cap=30.0, padded=True, use_cuda_ce=True)
    assert cuda_calls == []
    torch.testing.assert_close(result[:2], base[:2])
    assert list(result[2]) == list(base[2])
    for name, record in result[2].items():
        torch.testing.assert_close(record.value, base[2][name].value)
        assert record.sum_count == base[2][name].sum_count
    pooled = result[2]["activations_amean/lm_head_output.0"]
    assert pooled.sum_count
    assert pooled.value[-1].item() == 8 * 2 * 32  # Valid tokens * heads * vocab.


def test_observed_layout_fallback_keeps_public_metrics(cuda_calls, monkeypatch):
    base = _run(cap=30.0)

    def unsupported(*args, **kwargs):
        cuda_calls.append("unsupported")
        return None

    monkeypatch.setattr(_lm_head_observation, "cuda_ce_observed", unsupported)
    result = _run(cap=30.0, use_cuda_ce=True)
    assert cuda_calls == ["unsupported"] * 2
    torch.testing.assert_close(result[:2], base[:2])
    assert list(result[2]) == list(base[2])
    for name, record in result[2].items():
        torch.testing.assert_close(record.value, base[2][name].value)
        assert record.sum_count == base[2][name].sum_count


def test_compact_head_metrics_preserve_wide_loss_totals():
    metric = MetricConfig(
        name="zero_ratio",
        pipeline=[StatOpConfig(op="zero_ratio")],
        reduce=ReduceConfig(group="loss", op="mean"),
    )
    source = ModellingSource(ModellingSource.Config(metrics=[metric]))
    source.active = True
    hook = HeadModellingHook(source, "lm_head", source._head_stats_plan())
    logits = torch.empty((2, 4096, 2, 4097), device="meta", dtype=torch.bfloat16)
    raw_stats = torch.zeros(len(_HEAD_STATS), dtype=torch.float64)
    zeros = 2**25 + 1
    raw_stats[9] = zeros

    hook.emit(logits, raw_stats, None)
    source.batch_end(snapshot())

    (record,) = source.drain()
    assert record.sum_count
    torch.testing.assert_close(
        record.value,
        torch.tensor([zeros, logits.numel()], dtype=torch.float64),
        rtol=0,
        atol=0,
    )


def test_reduce_first_head_metric_keeps_native_plan(cuda_calls):
    mean = ReduceStageConfig(group=None, op="mean")
    metric = MetricConfig(
        name="amean",
        reduce=ReduceConfig(group="loss"),
        steps=[
            MetricStepConfig(kind="reduce", reduce=mean),
            MetricStepConfig(kind="stat", stat=StatOpConfig(op="mean")),
            MetricStepConfig(kind="reduce", reduce=ReduceStageConfig(group="loss")),
        ],
    )
    _, _, records, _ = _run(use_cuda_ce=True, metric=metric)
    assert cuda_calls == []
    torch.testing.assert_close(
        records["activations_amean/lm_head_output.0"].value, torch.tensor(-3.0)
    )


@pytest.mark.parametrize("exit_mode", ["unused", "normal", "exception"])
def test_head_observation_releases_lut_without_cyclic_gc(exit_mode):
    head = nn.Linear(4, 8)
    source = ModellingSource(ModellingSource.Config())
    source.active = True
    hook = HeadModellingHook(source, "lm_head", source._head_stats_plan())
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        with head.register_forward_hook(hook, with_kwargs=True):
            compatible, observation = _lm_head_observation.select_head_observation(
                head, allow_modelling=True
            )
            assert compatible and observation is not None
            observer_ref = weakref.ref(observation)
            if exit_mode != "unused":
                raises = (
                    pytest.raises(RuntimeError, match="loss failed")
                    if exit_mode == "exception"
                    else nullcontext()
                )
                with raises, observation:
                    assert hook.deferred
                    table = torch.empty(65536, dtype=torch.bfloat16)
                    table_ref = weakref.ref(table)
                    observation.softcap_cache[30.0, table.device] = table
                    del table
                    if exit_mode == "exception":
                        raise RuntimeError("loss failed")
                assert not hook.deferred
                assert not observation.softcap_cache
                assert table_ref() is None
            del observation
            assert observer_ref() is None
    finally:
        if gc_enabled:
            gc.enable()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires CUDA compute capability 9.0 or higher",
)
@pytest.mark.parametrize(
    "num_mtp,vocab,mode",
    [
        (1, 513, "full"),
        (10, 513, "full"),
        (10, 128256, "full"),
        (1, 128256, "output"),
        (1, 128256, "grad_output"),
    ],
    ids=[
        "mtp1-generic",
        "mtp10-generic",
        "mtp10-ordered-vocab",
        "mtp1-ordered-vocab-output",
        "mtp1-ordered-vocab-grad-output",
    ],
)
def test_cuda_observation_preserves_unobserved_training_bits(
    caplog, num_mtp, vocab, mode
):
    kwargs = dict(cap=30.0, device="cuda", vocab=vocab)
    if num_mtp == 10:
        ignore = IGNORE_INDEX
        kwargs.update(
            loss_weights=(0.11, 0.42, 0.03, 0.0, 0.17, 0.25, 0.07, 0.31, 0.02, 0.13),
            num_chunks=3,
            label_rows=[
                [2, 20, ignore, 30, 3, 5, 6, 9, ignore, 12, 4, vocab - 1, 1],
                [3, ignore, 6, 9, ignore, 10, 11] + [ignore] * 6,
            ],
        )
    with caplog.at_level("INFO"):
        expected_training, *_ = _run(**kwargs, use_cuda_ce=True, mode="off")
        assert "CUDA CE active (softcap=30)" in caplog.messages
        assert not any("using reference CE" in message for message in caplog.messages)
        caplog.clear()
        training, (ids, counts), records, _ = _run(
            **kwargs, use_cuda_ce=True, mode=mode
        )
        assert "CUDA CE active (softcap=30)" in caplog.messages
        assert not any("using reference CE" in message for message in caplog.messages)
    for actual, expected in zip(training, expected_training):
        assert torch.equal(
            actual.flatten().view(torch.uint8), expected.flatten().view(torch.uint8)
        )

    # Compare sorted IDs for the main head and public BF16 stats for all heads.
    _, (native_ids, native_counts), native_records, _ = _run(**kwargs, mode=mode)
    if mode == "full":
        assert len(ids) == kwargs.get("num_chunks", 2)
    torch.testing.assert_close(ids, native_ids, rtol=0, atol=0)
    torch.testing.assert_close(counts, native_counts, rtol=0, atol=0)
    assert native_records
    assert list(records) == list(native_records)
    for name, record in records.items():
        assert record.pending_stages == native_records[name].pending_stages
        if name.endswith("_grad_output.0"):
            # CE implementations can differ by a BF16 rounding step.
            torch.testing.assert_close(
                record.value, native_records[name].value, rtol=0.01, atol=1e-5
            )
        elif name.endswith("_output.0"):
            torch.testing.assert_close(record.value, native_records[name].value)
