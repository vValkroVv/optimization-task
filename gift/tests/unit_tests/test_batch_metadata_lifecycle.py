"""Trainer and Validator split raw rows before constructing explicit contexts."""

from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.pipelining import ScheduleGPipe

from tests.unit_tests.test_batch_metadata import _collate, _samples
from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.callbacks.base import CallbackHandler
from torchtitan.components.batch import prepare_decoder_batch
from torchtitan.components.loss import ChunkedCELoss
from torchtitan.components.validate import Validator
from torchtitan.config import ParallelismConfig
from torchtitan.config.schema.datasets.streaming.text.dataloader import (
    StreamingTextDataLoaderConfig,
)
from torchtitan.distributed.pipeline_parallel import (
    MetadataSilentStage,
    _schedule_with_batch_metadata,
)
from torchtitan.models.common.attention import AttentionMaskKind, MaskType
from torchtitan.models.common.decoder_blocks import Decoder
from torchtitan.trainer import Trainer


class _TokenDecoder(Decoder):
    """Use real Decoder dispatch and native PP with an attention-free CPU body."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.embedding = torch.nn.Embedding(11, 4)
        self.lm_head = torch.nn.Linear(4, 11, bias=False)
        self.attention_config = SimpleNamespace(
            mask_type=MaskType.BLOCK_CAUSAL,
            attention_mask_kind=AttentionMaskKind.VARLEN,
        )
        self._num_mtp_heads = 0
        self._needs_token_labels_mask = False
        self.contexts = []

    def forward(self, tokens, *, batch_metadata, attention_masks):
        assert batch_metadata is not None
        self.contexts.append(batch_metadata)
        return self.embedding(tokens)


@pytest.mark.parametrize("exception", [False, True])
def test_actual_train_validate_train_uses_each_raw_microbatch_context(
    tmp_path, exception
):
    torch.manual_seed(813)
    dist.init_process_group(
        "gloo",
        rank=0,
        world_size=1,
        init_method=f"file://{tmp_path / 'rdzv'}",
        timeout=timedelta(seconds=30),
    )
    try:
        model = _TokenDecoder()
        reference = deepcopy(model)
        loss = ChunkedCELoss.Config(num_chunks=2, z_loss_eps=0.031).build()
        loss.set_lm_head(model.lm_head)
        reference_loss = deepcopy(loss)
        reference_loss.set_lm_head(reference.lm_head)
        dims = SimpleNamespace(
            pp_enabled=True,
            cp_enabled=False,
            dp_enabled=False,
            dp_cp_enabled=False,
            get_optional_mesh=lambda name: None,
            get_mesh=lambda name: SimpleNamespace(get_group=lambda: dist.group.WORLD),
        )
        stage = MetadataSilentStage(model, 0, 1, torch.device("cpu"))
        schedule = _schedule_with_batch_metadata(ScheduleGPipe, loss)(
            stage, n_microbatches=2, loss_fn=loss, scale_grads=False
        )
        aux = AuxLossTracker(
            [model],
            parallel_dims=dims,
            device=torch.device("cpu"),
            loss_fn=loss,
        )
        trainer = Trainer.__new__(Trainer)
        trainer.model_parts, trainer.loss_fn, trainer.aux_loss = [model], loss, aux
        trainer.parallel_dims = dims
        trainer.device, trainer.train_context = torch.device("cpu"), nullcontext
        trainer.config = SimpleNamespace(
            dataloader=StreamingTextDataLoaderConfig(sft_mode=True),
            training=SimpleNamespace(local_batch_size=2, seq_len=8),
            parallelism=ParallelismConfig(),
        )
        trainer.gradient_accumulation_steps = 1
        trainer._batch_pad_token_id = 0
        trainer.callbacks = SimpleNamespace(handler=CallbackHandler([]))
        trainer.pp_schedule = schedule
        trainer.pp_has_first_stage = trainer.pp_has_last_stage = True
        inputs, labels = _collate(_samples()[:2])
        validator = Validator.__new__(Validator)
        validator.aux_loss = aux
        validator.config = SimpleNamespace(steps=1)
        validator.parallel_dims, validator.parallelism = dims, ParallelismConfig()
        validator.loss_fn = validator._builtin_loss = loss
        validator.dl_config = StreamingTextDataLoaderConfig(sft_mode=True)
        validator._sample_loss = True
        validator._batch_pad_token_id = 0
        validator._validation_dataloader = [(inputs, labels)]
        validator.validation_context = torch.no_grad
        validator.seq_len, validator.local_batch_size = 8, 2
        validator.pp_schedule = schedule
        validator.pp_has_first_stage = validator.pp_has_last_stage = True
        log = Mock()
        validator.metrics_processor = SimpleNamespace(log_validation=log)
        tokens, targets, _, kwargs = prepare_decoder_batch(
            inputs,
            labels,
            [reference],
            parallel_dims=dims,
            parallelism=ParallelismConfig(),
            needs_hidden_z_weights=False,
            needs_final_hidden_z_weights=False,
            sft_mode=True,
        )
        reference_context = kwargs["batch_metadata"]
        for iteration in range(2):
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            actual = trainer.forward_backward_step(
                input_dict=inputs,
                labels=labels,
            )
            expected = reference_loss(
                reference(tokens, **kwargs),
                targets,
                batch_metadata=reference_context,
            )
            expected.backward()
            # Native PP sums microbatch reductions; its fp32 reduction order
            # differs from the full-row reference, so compare all elements.
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
            for parameter, wanted in zip(
                model.parameters(), reference.parameters(), strict=True
            ):
                torch.testing.assert_close(
                    parameter.grad, wanted.grad, rtol=2e-6, atol=2e-7
                )
            assert schedule._model_kwargs_for_loss is None
            if iteration:
                break
            gradients = [parameter.grad.clone() for parameter in model.parameters()]
            calls = loss._calls
            original = schedule._compute_loss

            def failing(*args, **call_kwargs):
                original(*args, **call_kwargs)
                raise RuntimeError("validation failed")

            if exception:
                schedule._compute_loss = failing
            try:
                with patch("torchtitan.components.validate.utils.device_type", "cpu"):
                    if exception:
                        with pytest.raises(RuntimeError, match="validation failed"):
                            validator.validate([model], step=3)
                    else:
                        validator.validate([model], step=3)
                        torch.testing.assert_close(
                            torch.tensor(log.call_args.kwargs["loss"]),
                            expected.detach(),
                            rtol=2e-6,
                            atol=2e-7,
                        )
            finally:
                schedule._compute_loss = original
            assert model.training and loss._calls is calls
            assert schedule._model_kwargs_for_loss is None
            assert not loss._in_metadata_probe
            for parameter, gradient in zip(model.parameters(), gradients, strict=True):
                torch.testing.assert_close(parameter.grad, gradient, rtol=0, atol=0)
        counts = inputs["pre_shift_target_counts"]
        row_weights = (labels != -100) / counts.clamp_min(1).unsqueeze(-1)
        assert {
            tuple(context.ce_weights.flatten().tolist()) for context in model.contexts
        } == {tuple(row.tolist()) for row in row_weights}
        assert all(context.token_mask.shape == (1, 8) for context in model.contexts)
    finally:
        dist.destroy_process_group()
