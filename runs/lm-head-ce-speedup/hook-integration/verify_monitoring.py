"""Verify single-rank head monitoring with the draft overlay on PYTHONPATH."""

import argparse
from collections import Counter
import json
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

import torch
from torch import nn

from torchtitan.callbacks.base import CallbackHandler, Event
from torchtitan.callbacks.builtin.monitoring import MonitoringCallback
from torchtitan.callbacks.sources.modelling_source import ModellingSource
from torchtitan.callbacks.sources.trainer_source import TrainerSource
from torchtitan.components import loss as loss_module
from torchtitan.components.loss import ChunkedCELoss, IGNORE_INDEX
from torchtitan.distributed.backends.fsdp2 import FSDP2Backend
from torchtitan.models.common.embeddings.token_debeddings import Unembedding
from torchtitan.protocols.batch import BatchMetadata


BATCH, SEQUENCE, HIDDEN, VOCAB = 2, 8, 16, 64
CHUNKS, MICROBATCHES, LOG_INTERVAL = 2, 2, 2
TOPK = (1, 5, 20)
TENSOR_ROLES = {
    "activations_amax/lm_head_input.0",
    "activations_amax/lm_head_output.0",
    "activations_gradients_amax/lm_head_grad_input.0",
    "activations_gradients_amax/lm_head_grad_output.0",
}


class StepResult(NamedTuple):
    losses: torch.Tensor
    hidden_gradients: torch.Tensor
    weight_gradient: torch.Tensor
    accuracy: dict[str, float]
    modelling: dict[str, float]
    routes: Counter[str]


def _microbatches(device, step):
    generator = torch.Generator(device=device).manual_seed(742 + step)
    positions = torch.arange(SEQUENCE, device=device)[None].expand(BATCH, -1)
    rows = torch.arange(BATCH, device=device)[:, None]
    for microbatch in range(MICROBATCHES):
        hidden = torch.randn(
            BATCH, SEQUENCE, HIDDEN, device=device, generator=generator
        ).to(torch.bfloat16)
        positive = (positions + rows + microbatch) % 2 == 0
        hidden[..., 0] = positive.float() * 1.5 - 0.75
        # Feed known prediction ranks to exercise all three accuracy prefixes.
        ranks = (positions * 3 + rows + microbatch + step) % (SEQUENCE * 3)
        targets = torch.where(positive, VOCAB - 1 - ranks, ranks)
        valid = positions != SEQUENCE - 1
        targets = targets.masked_fill(~valid, IGNORE_INDEX)
        batch_metadata = BatchMetadata(
            positions=positions.to(torch.int32),
            token_labels_mask=valid,
            pre_shift_target_counts=valid.sum(dim=-1),
        )
        yield hidden, targets, batch_metadata, ranks


def _callback(with_modelling):
    sources = {"trainer": TrainerSource.Config(topk_accuracy=list(TOPK), log_lr=False)}
    if with_modelling:
        sources["modelling"] = ModellingSource.Config(
            include_patterns=["lm_head"],
            capture_inputs=True,
            capture_backward=True,
            capture_grad_inputs=True,
        )
    return MonitoringCallback(
        MonitoringCallback.Config(
            log_interval=LOG_INTERVAL,
            empty_cuda_cache_before_optimizer=False,
            sources=sources,
        ),
        sharding_backend=FSDP2Backend(),
    )


def _run(*, device, cap, use_cuda_ce, with_modelling):
    head = (
        Unembedding.Config(
            in_features=HIDDEN, out_features=VOCAB, bias=False, logit_softcap=cap
        )
        .build()
        .to(device, torch.bfloat16)
    )
    with torch.no_grad():
        head.weight.zero_()
        head.weight[:, 0] = torch.arange(-VOCAB // 2, VOCAB // 2, device=device) / 32
    model = nn.ModuleDict({"lm_head": head})
    loss_fn = ChunkedCELoss(
        ChunkedCELoss.Config(num_chunks=CHUNKS, use_cuda_ce=use_cuda_ce)
    )
    loss_fn.set_lm_head(head)
    loss_fn.execution_scale = 1 / MICROBATCHES
    published = {}
    trainer = SimpleNamespace(
        step=0,
        loss_fn=loss_fn,
        model_parts=[model],
        parallel_dims=SimpleNamespace(
            pp=1,
            cp=1,
            tp=1,
            dp_replicate=1,
            dp_shard=1,
            world_size=1,
            pp_enabled=False,
            get_optional_mesh=lambda _: None,
            get_activated_mesh=lambda _: None,
        ),
        device=device,
        config=SimpleNamespace(training=SimpleNamespace(local_batch_size=BATCH)),
        checkpointer=SimpleNamespace(last_saved_path=None),
        ntokens_seen=0,
        gradient_accumulation_steps=MICROBATCHES,
        optimizers=SimpleNamespace(optimizers=()),
        metrics_processor=SimpleNamespace(log_extra_metrics=published.__setitem__),
    )
    callback = _callback(with_modelling)
    handler = CallbackHandler([callback])
    consume = loss_module.cuda_ce
    routes = Counter()
    steps = {}

    def counted_consume(*args, **kwargs):
        routes["consuming_ce"] += 1
        return consume(*args, **kwargs)

    with patch.object(loss_module, "cuda_ce", counted_consume):
        try:
            handler.emit(Event.fit_start, trainer)
            source = callback.find_source(TrainerSource)
            if use_cuda_ce:
                capture = loss_fn._head_topk
                assert capture is not None
                emit = capture.emit

                def counted_emit(ids):
                    routes["managed_capture"] += 1
                    emit(ids)

                capture.emit = counted_emit
            for step in range(1, 6):
                trainer.step = step
                routes.clear()
                model.zero_grad(set_to_none=True)
                handler.emit(Event.batch_start, trainer)
                microbatches = list(_microbatches(device, step))
                valid_tokens = sum(
                    (targets != IGNORE_INDEX).sum() for _, targets, _, _ in microbatches
                )
                losses, hidden_gradients = [], []
                hits = {k: 0 for k in TOPK}
                for index, (hidden, targets, metadata, ranks) in enumerate(
                    microbatches
                ):
                    handler.emit(Event.microbatch_start, trainer, microbatch_idx=index)
                    hidden.requires_grad_()
                    loss = loss_fn(hidden, targets, batch_metadata=metadata)
                    loss.backward()
                    handler.emit(
                        Event.after_forward,
                        trainer,
                        input_dict={},
                        labels=targets,
                        loss=loss,
                        global_valid_tokens=valid_tokens,
                        microbatch_idx=index,
                    )
                    losses.append(loss.detach())
                    hidden_gradients.append(hidden.grad.detach().cpu())
                    valid = targets != IGNORE_INDEX
                    for k in TOPK:
                        hits[k] += int(((ranks < k) & valid).sum())

                losses = torch.stack(losses)
                handler.emit(
                    Event.batch_end,
                    trainer,
                    loss=losses.sum(),
                    global_valid_tokens=valid_tokens,
                )
                metrics = published.get(step, {})
                accuracy = {
                    name: value
                    for name, value in metrics.items()
                    if name.startswith("token_accuracy/")
                }
                modelling = {
                    name: value
                    for name, value in metrics.items()
                    if name.startswith("activations")
                }
                if step % LOG_INTERVAL == 0:
                    expected = {
                        f"token_accuracy/top{k}": torch.tensor(
                            hits[k] / int(valid_tokens), dtype=torch.float32
                        ).item()
                        for k in TOPK
                    }
                    assert accuracy == expected, (step, accuracy, expected)
                    if with_modelling:
                        assert TENSOR_ROLES.issubset(modelling)
                    else:
                        assert not modelling
                else:
                    assert not metrics, (step, metrics)
                steps[step] = StepResult(
                    losses.cpu(),
                    torch.stack(hidden_gradients),
                    head.weight.grad.detach().cpu(),
                    accuracy,
                    modelling,
                    routes.copy(),
                )
                if step == LOG_INTERVAL:
                    handler.emit(Event.validation_start, trainer)
                    try:
                        model.eval()
                        previous_routes = routes.copy()
                        previous_counts = source._counts.clone()
                        with torch.no_grad():
                            loss_fn(hidden, targets, batch_metadata=metadata)
                        assert routes == previous_routes
                        assert not source._topk_chunks
                        torch.testing.assert_close(source._counts, previous_counts)
                    finally:
                        model.train()
                        handler.emit(Event.validation_end, trainer)
            handler.emit(Event.fit_end, trainer)
        finally:
            handler.close()
    assert loss_fn._head_topk is None
    assert not head._forward_hooks and not head._backward_hooks
    return steps


def verify(device):
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 9:
        raise RuntimeError("The CUDA verification requires SM90 or newer")
    report = {}
    for cap in (0.0, 2.0):
        for with_modelling in (False, True):
            reference = _run(
                device=device, cap=cap, use_cuda_ce=False, with_modelling=with_modelling
            )
            candidate = _run(
                device=device, cap=cap, use_cuda_ce=True, with_modelling=with_modelling
            )
            results = {}
            for step, actual in candidate.items():
                expected = reference[step]
                capture = step % LOG_INTERVAL == 0
                consume = device.type == "cuda" and not (capture and with_modelling)
                assert not expected.routes, expected.routes
                expected_routes = Counter()
                if consume:
                    expected_routes["consuming_ce"] = CHUNKS * MICROBATCHES
                    if capture:
                        expected_routes["managed_capture"] = CHUNKS * MICROBATCHES
                stage = (cap, with_modelling, step)
                assert actual.routes == expected_routes, (stage, actual.routes)
                assert actual.accuracy == expected.accuracy, stage
                assert actual.modelling == expected.modelling, stage
                loss_tol = 1e-5 if consume else 0
                torch.testing.assert_close(
                    actual.losses, expected.losses, rtol=loss_tol, atol=loss_tol
                )
                rtol, atol = (0.02, 2e-4) if consume else (0, 0)
                torch.testing.assert_close(
                    actual.hidden_gradients,
                    expected.hidden_gradients,
                    rtol=rtol,
                    atol=atol,
                )
                torch.testing.assert_close(
                    actual.weight_gradient,
                    expected.weight_gradient,
                    rtol=rtol,
                    atol=atol,
                )
                results[step] = {
                    "routes": dict(actual.routes),
                    "accuracy": actual.accuracy,
                    "modelling_metric_count": len(actual.modelling),
                }
            report[f"cap={cap},modelling={with_modelling}"] = results
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(json.dumps(verify(torch.device(args.device)), indent=2))
