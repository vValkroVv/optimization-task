"""Final MAIN counts govern SFT windows without replacing raw row populations."""

from contextlib import nullcontext
from datetime import timedelta
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


def _trainer(*, accumulation=1, pipeline=False, explicit_counts=False, sft_mode=True):
    from tests.unit_tests.test_trainer_token_count import _build_trainer
    from torchtitan.components.aux_loss import AuxLossTracker
    from torchtitan.components.loss import CrossEntropyLoss
    from torchtitan.config import ParallelismConfig
    from torchtitan.models.common.regularization import declare_aux_loss
    from torchtitan.models.common.attention import AttentionMaskKind, MaskType
    from torchtitan.models.common.decoder_blocks import Decoder

    class WindowDecoder(Decoder):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.attention_config = SimpleNamespace(
                mask_type=MaskType.BLOCK_CAUSAL,
                attention_mask_kind=AttentionMaskKind.VARLEN,
            )
            self._num_mtp_heads = 2
            self._needs_token_labels_mask = True
            self._needs_mtp_horizons = True
            self.logits = torch.nn.Parameter(torch.arange(56).reshape(8, 7) / 17)
            self.calls = []
            self.backward_calls = []
            self.logits.register_hook(
                lambda grad: self.backward_calls.append(grad.clone())
            )

        def forward(self, inputs, *, attention_masks=None, batch_metadata=None):
            self.calls.append(batch_metadata)
            return F.embedding(inputs, self.logits)

    trainer = _build_trainer(sft_mode=sft_mode)
    trainer.model_parts = [WindowDecoder()]
    trainer.parallel_dims = SimpleNamespace(
        dp_enabled=False,
        dp_cp_enabled=False,
        cp_enabled=False,
        pp_enabled=pipeline,
        ep_enabled=False,
        get_optional_mesh=lambda name: None,
    )
    trainer.config.parallelism = ParallelismConfig(full_dtensor=False)
    trainer.config.training.max_norm = float("inf")
    trainer.config.training.local_batch_size = 4 if pipeline else 1
    trainer.config.training.seq_len = 4
    trainer.gradient_accumulation_steps = accumulation
    trainer.train_context = nullcontext
    if explicit_counts:
        # Exercise optimizer-window metadata independently of the CE objective.
        declare_aux_loss(trainer.model_parts[0], "hidden_z_loss")

    class RecordingCrossEntropyLoss(CrossEntropyLoss):
        def __init__(self):
            super().__init__(CrossEntropyLoss.Config())
            self.label_calls = []
            self.loss_calls = []

        def __call__(
            self,
            pred,
            labels,
            **kwargs,
        ):
            self.label_calls.append(labels.detach().clone())
            self.loss_calls.append(
                {
                    "execution_scale": self.execution_scale,
                    "batch_metadata": kwargs.get("batch_metadata"),
                }
            )
            return super().__call__(pred, labels, **kwargs)

    trainer.loss_fn = RecordingCrossEntropyLoss()
    trainer.aux_loss = AuxLossTracker(
        trainer.model_parts,
        parallel_dims=trainer.parallel_dims,
        device=trainer.device,
        loss_fn=trainer.loss_fn,
    )
    trainer.optimizers = torch.optim.SGD(trainer.model_parts[0].parameters(), lr=0.05)
    trainer.optimizers.step = Mock(wraps=trainer.optimizers.step)
    trainer.lr_schedulers.step = Mock()
    trainer.pp_has_first_stage = trainer.pp_has_last_stage = True
    if pipeline:

        def step(*, arg_mbs, kwarg_mbs, target_mbs, losses, loss_kwargs=None, **kwargs):
            loss_kwargs = loss_kwargs or {}
            assert "global_valid_tokens" not in loss_kwargs
            for args, inputs, targets in zip(
                arg_mbs, kwarg_mbs, target_mbs, strict=True
            ):
                value = trainer.loss_fn(
                    trainer.model_parts[0](*args, **inputs),
                    targets,
                    **loss_kwargs,
                    batch_metadata=inputs["batch_metadata"],
                )
                losses.append(value)
                value.backward()

        trainer.pp_schedule = SimpleNamespace(_n_microbatches=2, step=step)
    return trainer


def _batch(kind):
    from torchtitan.datasets.streaming.text.collators import TextSFTCollator

    sample = {
        "seam": ([1, 2, 1, 3], [-100, -100, 1, -100]),
        "first": ([1, 4, 3], [1, -100, -100]),
        "answer": ([1, 4, 3], [-100, -100, 3]),
        "truncate": ([1, 2, 1, 3, 4, 2], [-100, -100, 1, -100, -100, -100]),
    }[kind]
    return TextSFTCollator(
        seq_len=8, padding_multiple=1, packed_sft=True, eos_token_id=2, bos_token_id=1
    )([dict(tokens=torch.tensor(sample[0]), labels=torch.tensor(sample[1]))])


def _run(trainer, batches):
    # The production clipper's distributed wrappers are outside this window test.
    with patch(
        "torchtitan.trainer.dist_utils.clip_grad_norm_",
        side_effect=lambda parameters, max_norm, **kwargs: (
            torch.nn.utils.clip_grad_norm_(parameters, max_norm)
        ),
    ):
        trainer.train_step(iter(batches))


def _assert_rejected_without_update(trainer, batches):
    model = trainer.model_parts[0]
    before = model.logits.detach().clone()
    with pytest.raises(
        ValueError, match="SFT optimizer window has no final MAIN targets"
    ):
        _run(trainer, batches)
    assert not model.calls and not model.backward_calls
    assert not trainer.loss_fn.label_calls
    trainer.optimizers.step.assert_not_called()
    trainer.lr_schedulers.step.assert_not_called()
    assert not trainer.optimizers.state
    assert trainer.ntokens_seen.item() == 0
    torch.testing.assert_close(model.logits, before, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["seam", "first", "truncate"])
@pytest.mark.parametrize("explicit_counts", [False, True])
def test_empty_final_main_window_rejects_before_forward(kind, explicit_counts):
    from torchtitan.callbacks import Event
    from torchtitan.callbacks.builtin.seq_length_warmup import SeqLengthWarmup

    trainer = _trainer(explicit_counts=explicit_counts)
    data, labels = _batch(kind)
    if kind == "truncate":
        warmup = SeqLengthWarmup(SeqLengthWarmup.Config(min_seq_len=4))
        emit = trainer.callbacks.emit

        def after_dataloader(event, owner, **fields):
            state = emit(event, owner, **fields)
            if event == Event.after_dataloader:
                state.input_dict, state.labels = warmup.truncate(
                    4, state.input_dict, state.labels
                )
                # The producer already removed BOS targets while preserving
                # their original source-supervision population.
                assert (state.labels != -100).sum().item() == 0
                assert state.input_dict["token_labels_mask"][0, 2]
            return state

        trainer.callbacks.emit = after_dataloader
    _assert_rejected_without_update(trainer, [(data, labels)])
    assert data["pre_shift_target_counts"].item() > 0


@pytest.mark.parametrize("explicit_counts", [False, True])
def test_single_answer_and_empty_accumulation_piece_preserve_selected_objective(
    explicit_counts,
):
    trainer = _trainer(accumulation=2, explicit_counts=explicit_counts)
    empty, answer = _batch("seam"), _batch("answer")
    model = trainer.model_parts[0]
    initial = model.logits.detach().clone().requires_grad_()
    # Both complete microbatches contribute half of their local row mean.
    expected = F.cross_entropy(
        F.embedding(answer[0]["input"], initial)[0, 1:2], torch.tensor([3])
    )
    expected = expected / 2
    expected.backward()
    step_calls = []
    forward_backward_step = trainer.forward_backward_step

    def record_step(**kwargs):
        step_calls.append(kwargs)
        return forward_backward_step(**kwargs)

    trainer.forward_backward_step = record_step
    _run(trainer, [empty, answer])
    assert len(step_calls) == 2
    assert all("global_valid_tokens" not in call for call in step_calls)
    assert trainer.ntokens_seen.item() == 1
    assert len(model.calls) == len(model.backward_calls) == 2
    torch.testing.assert_close(model.logits.grad, initial.grad, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(model.logits, initial.detach() - 0.05 * initial.grad)
    trainer.optimizers.step.assert_called_once()
    trainer.lr_schedulers.step.assert_called_once()
    assert not model.calls[0].ce_weights.any()
    assert trainer.loss_fn.label_calls[0].tolist() == [[-100, -100, -100, -100]]
    assert trainer.loss_fn.label_calls[1].tolist() == [[-100, 3, -100]]
    assert model.calls[0].token_labels_mask.tolist() == [[False, False, True, False]]
    for call in trainer.loss_fn.loss_calls:
        assert call["execution_scale"] == 0.5
    torch.testing.assert_close(
        model.calls[1].ce_weights, torch.tensor([[0.0, 1.0, 0.0]])
    )


@pytest.mark.parametrize("explicit_counts", [False, True])
def test_counting_follows_all_callback_replacements_and_collection_order(
    explicit_counts,
):
    from torchtitan.callbacks import Event
    from torchtitan.callbacks.builtin.seq_length_warmup import SeqLengthWarmup

    trainer = _trainer(accumulation=2, explicit_counts=explicit_counts)
    first_batch, second_batch = _batch("truncate"), _batch("answer")
    original_raw_counts = first_batch[0]["pre_shift_target_counts"].clone()
    warmup = SeqLengthWarmup(SeqLengthWarmup.Config(min_seq_len=4))
    callback_events = []
    callback_batches = []
    forward_token_counts = []
    optimizer_token_counts = []
    after_dataloader_count = 0
    original_emit = trainer.callbacks.emit
    original_step = trainer.forward_backward_step
    step_calls = []

    def record_step(**kwargs):
        assert after_dataloader_count == 2
        assert len(callback_batches) == 2
        step_calls.append(kwargs)
        return original_step(**kwargs)

    trainer.forward_backward_step = record_step

    def emit(event, owner, **fields):
        nonlocal after_dataloader_count
        callback_events.append(event)
        if event == Event.after_forward:
            forward_token_counts.append(fields["global_valid_tokens"].detach().clone())
        elif event == Event.before_optimizer_step:
            optimizer_token_counts.append(
                fields["global_valid_tokens"].detach().clone()
            )
        state = original_emit(event, owner, **fields)
        if event == Event.after_dataloader:
            assert not step_calls
            assert not trainer.model_parts[0].calls
            after_dataloader_count += 1
            if after_dataloader_count == 1:
                state.input_dict, state.labels = warmup.truncate(
                    4, state.input_dict, state.labels
                )
            callback_batches.append((state.input_dict, state.labels))
        return state

    trainer.callbacks.emit = emit
    _run(trainer, [first_batch, second_batch])

    assert callback_batches[0][0] is not first_batch[0]
    assert callback_batches[0][1] is not first_batch[1]
    expected_raw_counts = callback_batches[0][0]["pre_shift_target_counts"]
    assert original_raw_counts.tolist() == [1]
    assert expected_raw_counts.tolist() == [1]
    assert callback_batches[0][1].shape == (1, 4)
    assert callback_batches[0][1][0, -1].item() == -100
    assert len(step_calls) == 2
    for call, (data, target) in zip(step_calls, callback_batches, strict=True):
        assert call["input_dict"] is data
        assert call["labels"] is target
        assert "global_valid_tokens" not in call
    assert [value.item() for value in forward_token_counts] == [1, 1]
    assert [value.item() for value in optimizer_token_counts] == [1]
    assert trainer.ntokens_seen.item() == 1
    assert not trainer.model_parts[0].calls[0].ce_weights.any()
    assert trainer.loss_fn.label_calls[0].tolist() == [[-100, -100, -100, -100]]
    assert trainer.loss_fn.label_calls[1].tolist() == [[-100, 3, -100]]
    assert callback_events == [
        Event.batch_start,
        Event.before_dataloader,
        Event.after_dataloader,
        Event.before_dataloader,
        Event.after_dataloader,
        Event.microbatch_start,
        Event.after_forward,
        Event.microbatch_start,
        Event.after_forward,
        Event.before_optimizer_step,
        Event.after_optimizer_step,
        Event.batch_end,
    ]


@pytest.mark.parametrize("explicit_counts", [False, True])
def test_pipeline_row_splitting_uses_final_count_and_preserves_raw_metadata(
    explicit_counts,
):
    trainer = _trainer(pipeline=True, explicit_counts=explicit_counts)
    seam, answer = _batch("seam"), _batch("answer")
    # Pad the answer to the same static PP width while retaining one answer.
    data = {
        name: value.repeat(4, *([1] * (value.ndim - 1)))
        for name, value in seam[0].items()
    }
    labels = seam[1].repeat(4, 1)
    for row in (1, 3):
        for name, value in answer[0].items():
            if value.ndim == 2:
                data[name][row, :3] = value[0]
                data[name][row, 3] = 0
            else:
                data[name][row] = value[0]
        labels[row] = torch.tensor([-100, 3, -100, -100])
    # The empty rows supervise source BOS tokens, which the producer excludes
    # from aligned CE targets. Row 2 also retains a supervised BOS at the tail.
    data["token_labels_mask"][0] = torch.tensor([True, False, True, False])
    data["token_labels_mask"][2] = torch.tensor([True, False, True, True])
    data["input"][2, -1] = 1
    data["pre_shift_target_counts"] = torch.tensor([2, 1, 3, 1], dtype=torch.int64)
    original_labels = labels.clone()
    _run(trainer, [(data, labels)])
    assert trainer.ntokens_seen.item() == 2
    first, second = trainer.model_parts[0].calls
    expected_weights = torch.tensor([[0, 0, 0, 0], [0, 0.5, 0, 0]])
    torch.testing.assert_close(first.ce_weights, expected_weights)
    torch.testing.assert_close(second.ce_weights, expected_weights)
    expected_answer_labels = [-100, 3, -100, -100]
    assert len(trainer.loss_fn.label_calls) == 2
    for label_mbatch in trainer.loss_fn.label_calls:
        assert label_mbatch.tolist() == [
            [-100, -100, -100, -100],
            expected_answer_labels,
        ]
    assert first.token_labels_mask[0].tolist() == [True, False, True, False]
    assert second.token_labels_mask[0].tolist() == [True, False, True, True]
    assert first.mtp_heads and second.mtp_heads
    torch.testing.assert_close(labels, original_labels, rtol=0, atol=0)


def test_empty_accumulation_window_rejects_and_pretraining_keeps_its_behavior():
    for explicit_counts in (False, True):
        trainer = _trainer(accumulation=2, explicit_counts=explicit_counts)
        _assert_rejected_without_update(trainer, [_batch("seam"), _batch("first")])
    pretrain = _trainer(sft_mode=False)
    _run(pretrain, [_batch("first")])
    assert pretrain.ntokens_seen.item() == 0
    pretrain.optimizers.step.assert_called_once()
    pretrain.lr_schedulers.step.assert_called_once()


def _gloo_rank(rank, root, globally_empty, explicit_counts):
    # Resolve native optional-package detection before macOS's import-only shim.
    for name in ("torch._dynamo", "torch._inductor.compile_fx", "transformers"):
        import_module(name)
    import_module("tests.unit_tests.conftest")
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=f"file://{root}/rendezvous",
        timeout=timedelta(seconds=45),
    )
    try:
        trainer = _trainer(explicit_counts=explicit_counts)
        trainer.parallel_dims.dp_enabled = True
        trainer.parallel_dims.get_mesh = lambda name: SimpleNamespace(
            get_group=lambda: dist.group.WORLD, size=lambda: 2
        )
        batch = _batch("seam" if globally_empty or rank == 0 else "answer")
        reduce = dist.all_reduce
        reductions = []

        def count_reduce(values, *, group):
            expected_shape = ()
            assert values.dtype == torch.int64 and values.shape == expected_shape
            reductions.append(values.clone())
            reduce(values, group=group)

        with patch("torch.distributed.all_reduce", side_effect=count_reduce):
            if globally_empty:
                _assert_rejected_without_update(trainer, [batch])
            else:
                _run(trainer, [batch])
                assert trainer.ntokens_seen.item() == 1
                assert len(trainer.model_parts[0].calls) == 1
                trainer.optimizers.step.assert_called_once()
                assert trainer.loss_fn.execution_scale == 0.5
                if rank == 0:
                    assert torch.count_nonzero(trainer.model_parts[0].logits.grad) == 0
        assert len(reductions) == 1
        assert reductions[0].item() == (0 if globally_empty or rank == 0 else 1)
        Path(root, f"rank{rank}.ok").write_text("window decision completed\n")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("globally_empty", [False, True])
@pytest.mark.parametrize("explicit_counts", [False, True])
def test_two_rank_gloo_final_window_decision(tmp_path, globally_empty, explicit_counts):
    mp.start_processes(
        _gloo_rank,
        args=(str(tmp_path), globally_empty, explicit_counts),
        nprocs=2,
        join=True,
        start_method="spawn",
    )
    assert all((tmp_path / f"rank{rank}.ok").is_file() for rank in range(2))
