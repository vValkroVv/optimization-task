"""Two native CPU/Gloo stages preserve the original-row SFT objective."""

from copy import deepcopy
from datetime import timedelta
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from torchtitan.models.common.attention import AttentionMaskKind, MaskType


class _DecoderStage(torch.nn.Module):
    _num_mtp_heads = 0
    _needs_token_labels_mask = False
    attention_config = SimpleNamespace(
        mask_type=MaskType.BLOCK_CAUSAL,
        attention_mask_kind=AttentionMaskKind.NONE,
    )


class _FirstStage(_DecoderStage):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(9, 5)
        self.projection = torch.nn.Linear(5, 5)

    def forward(self, tokens, **kwargs):
        return self.projection(self.embedding(tokens)).tanh()


class _LastStage(_DecoderStage):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.projection = torch.nn.Linear(5, 5)
        self.lm_head = torch.nn.Linear(5, 7, bias=False)

    def forward(self, hidden, **kwargs):
        hidden = self.projection(hidden).tanh()
        return self.lm_head(hidden) if self.kind == "ce" else hidden


def _dense_row_oracle(first, last, tokens, labels, raw_counts):
    """Compute dense CE and z-loss without the tested loss or stage forwards."""
    hidden = F.embedding(tokens, first.embedding.weight)
    hidden = F.linear(hidden, first.projection.weight, first.projection.bias).tanh()
    hidden = F.linear(hidden, last.projection.weight, last.projection.bias).tanh()
    logits = F.linear(hidden, last.lm_head.weight).float()
    log_prob = logits.log_softmax(-1)
    selected = log_prob.gather(-1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    token_loss = (-selected + 0.2 * logits.logsumexp(-1).square()).masked_fill(
        labels == -100, 0
    )
    return (token_loss.sum(-1) / raw_counts.clamp_min(1)).sum() / labels.shape[0]


def _assert_parameters(actual, reference, *, gradients):
    actual_named = dict(actual.named_parameters())
    reference_named = dict(reference.named_parameters())
    assert actual_named.keys() == reference_named.keys()
    for name, parameter in actual_named.items():
        wanted = reference_named[name]
        if gradients:
            assert parameter.grad is not None, name
            assert wanted.grad is not None, name
            torch.testing.assert_close(
                parameter.grad, wanted.grad, rtol=2e-5, atol=2e-7
            )
        else:
            torch.testing.assert_close(parameter, wanted, rtol=2e-5, atol=2e-7)


def _pipeline_rank(rank, root, kind, empty):
    # Spawned interpreters do not inherit cpu_pytest.py's early native imports.
    # Resolve compiler dependencies before any optional import-only test shims.
    for name in ("torch._dynamo", "torch._inductor.compile_fx", "transformers"):
        import_module(name)

    from torch.distributed.pipelining import ScheduleGPipe

    from tests.unit_tests.sft_validation_helpers import _validator
    from torchtitan.components.batch import (
        prepare_decoder_batch,
        prepare_pipeline_inputs,
        split_pipeline_batch,
    )
    from torchtitan.components.loss import ChunkedCELoss, CrossEntropyLoss
    from torchtitan.distributed.pipeline_parallel import (
        _schedule_with_batch_metadata,
        MetadataSilentStage,
    )

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=f"file://{root}/rendezvous",
        timeout=timedelta(seconds=60),
    )
    try:
        torch.manual_seed(912)
        first, last = _FirstStage(), _LastStage(kind)
        reference_first, reference_last = deepcopy(first), deepcopy(last)
        model = first if rank == 0 else last
        reference = reference_first if rank == 0 else reference_last
        tokens = torch.tensor(
            [[1, 2, 3, 4, 5], [4, 5, 6, 7, 8], [2, 6, 8, 1, 3], [8, 7, 1, 2, 4]]
        )
        # Count supervision before shifting. The empty row still contributes
        # to the four-original-row denominator. Both uneven chunks have targets
        # in the nonempty case.
        source_labels = torch.tensor(
            [
                [0, 1, 2, -100, -100],
                [-100, -100, -100, -100, -100],
                [0, 3, -100, -100, -100],
                [0, 4, 5, -100, 6],
            ]
        )
        if empty:
            source_labels.fill_(-100)
        labels = F.pad(source_labels[:, 1:], (0, 1), value=-100)
        token_labels_mask = source_labels != -100
        raw_counts = token_labels_mask.sum(dim=-1, dtype=torch.int64)
        local_batch_size, seq_len = labels.shape
        num_microbatches = 2
        loss = (
            CrossEntropyLoss.Config(z_loss_eps=0.2)
            if kind == "ce"
            else ChunkedCELoss.Config(num_chunks=2, z_loss_eps=0.2)
        ).build()
        if kind == "chunked" and rank == 1:
            loss.set_lm_head(last.lm_head)
        stage = MetadataSilentStage(model, rank, 2, torch.device("cpu"))
        assert stage.is_first == (rank == 0)
        assert stage.is_last == (rank == 1)
        schedule_class = _schedule_with_batch_metadata(ScheduleGPipe, loss)
        schedule = schedule_class(
            stage, n_microbatches=num_microbatches, loss_fn=loss, scale_grads=False
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.5)
        reference_optimizer = torch.optim.SGD(
            list(reference_first.parameters()) + list(reference_last.parameters()),
            lr=0.1,
            momentum=0.5,
        )
        inputs = {
            "pre_shift_target_counts": raw_counts,
            "positions": torch.arange(seq_len).expand_as(labels),
            "token_mask": torch.ones_like(labels, dtype=torch.bool),
            "token_labels_mask": token_labels_mask,
        }
        if rank == 0:
            inputs["input"] = tokens
        validator = _validator([(inputs, labels)])
        validator.parallel_dims.pp_enabled = True
        validator.loss_fn = validator._builtin_loss = loss
        validator.pp_schedule = schedule
        validator.pp_has_first_stage = rank == 0
        validator.pp_has_last_stage = rank == 1

        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            reference_optimizer.zero_grad(set_to_none=True)
            loss.reset_components()
            batches = split_pipeline_batch(
                inputs,
                labels,
                batch_size=local_batch_size,
                num_microbatches=num_microbatches,
            )
            prepared = [
                prepare_decoder_batch(
                    data,
                    target,
                    [model],
                    parallel_dims=validator.parallel_dims,
                    parallelism=validator.parallelism,
                    needs_hidden_z_weights=False,
                    needs_final_hidden_z_weights=False,
                    sft_mode=True,
                )
                for data, target in batches
            ]
            arg_mbs, kwarg_mbs = prepare_pipeline_inputs(
                prepared, has_first_stage=stage.is_first
            )
            target_mbs = (
                [target for _, target, _, _ in prepared] if stage.is_last else None
            )
            losses = [] if stage.is_last else None
            if target_mbs is not None:
                assert all(
                    target.shape == (local_batch_size // num_microbatches, seq_len)
                    for target in target_mbs
                )
            loss.execution_scale = 1.0 / num_microbatches
            schedule.step(
                arg_mbs=arg_mbs,
                kwarg_mbs=kwarg_mbs,
                target_mbs=target_mbs,
                losses=losses,
                loss_kwargs={},
                return_outputs=False,
            )
            expected = _dense_row_oracle(
                reference_first, reference_last, tokens, labels, raw_counts
            )
            expected.backward()
            if losses is not None:
                assert len(losses) == num_microbatches
                loss.keep_microbatches(losses)
                torch.testing.assert_close(torch.stack(losses).sum(), expected)
            _assert_parameters(model, reference, gradients=True)
            optimizer.step()
            reference_optimizer.step()
            _assert_parameters(model, reference, gradients=False)
            if step:
                break

            parameters = [p.detach().clone() for p in model.parameters()]
            optimizer_state = deepcopy(optimizer.state_dict())
            rng = torch.get_rng_state()
            calls = loss._calls
            with patch("torchtitan.components.validate.utils.device_type", "cpu"):
                validator.validate([model], step=7)
            if rank == 1:
                reported = validator.metrics_processor.log_validation.call_args.kwargs[
                    "loss"
                ]
                wanted = _dense_row_oracle(
                    reference_first, reference_last, tokens, labels, raw_counts
                )
                torch.testing.assert_close(torch.tensor(reported), wanted)
            assert model.training
            assert not loss._in_metadata_probe
            assert loss._calls is calls
            torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
            for parameter, before in zip(model.parameters(), parameters):
                torch.testing.assert_close(parameter, before, rtol=0, atol=0)
            assert (
                optimizer.state_dict()["param_groups"]
                == optimizer_state["param_groups"]
            )
            for key, state in optimizer.state_dict()["state"].items():
                for name, value in state.items():
                    torch.testing.assert_close(
                        value, optimizer_state["state"][key][name], rtol=0, atol=0
                    )
        Path(root, f"rank{rank}.ok").write_text(
            "train/eval/train: loss, gradients, updates, state passed\n"
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("kind", ["ce", "chunked"])
@pytest.mark.parametrize("empty", [False, True])
def test_two_native_sft_stages_match_dense_train_eval_train(tmp_path, kind, empty):
    """Real P2P separates input/embedding and target/head ownership across ranks."""
    mp.start_processes(
        _pipeline_rank,
        args=(str(tmp_path), kind, empty),
        nprocs=2,
        join=True,
        start_method="spawn",
    )
    assert all((tmp_path / f"rank{rank}.ok").is_file() for rank in range(2))
