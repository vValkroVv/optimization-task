"""Shared train/eval preparation preserves the text SFT batch contract."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn as nn

from tests.utils import make_loss_metadata
from torchtitan.components.batch import prepare_pipeline_inputs
from torchtitan.callbacks.builtin.seq_length_warmup import SeqLengthWarmup
from torchtitan.components.loss import CrossEntropyLoss, IGNORE_INDEX
from torchtitan.components.validate import Validator
from torchtitan.config import ParallelismConfig
from torchtitan.config.schema.datasets.streaming.text.dataloader import (
    StreamingTextDataLoaderConfig,
)
from torchtitan.datasets.streaming.text.collators import TextSFTCollator
from torchtitan.models.common.decoder_blocks import Decoder
from tests.unit_tests.sft_config_helpers import _load_experiment
from torchtitan.trainer import Trainer


def _preparation_owners(model: nn.Module):
    parallel_dims = SimpleNamespace(cp_enabled=False)
    parallelism = ParallelismConfig(full_dtensor=False)

    trainer = cast(Any, Trainer.__new__(Trainer))
    trainer.parallel_dims = parallel_dims
    trainer.config = SimpleNamespace(
        dataloader=StreamingTextDataLoaderConfig(sft_mode=True),
        parallelism=parallelism,
    )
    trainer.model_parts = [model]
    trainer.aux_loss = SimpleNamespace(
        needs_hidden_z_weights=False,
        needs_final_hidden_z_weights=False,
        needs_cp_full_token_mask=False,
    )
    trainer._batch_pad_token_id = None
    trainer.device = torch.device("cpu")

    validator = cast(Any, Validator.__new__(Validator))
    validator.dl_config = StreamingTextDataLoaderConfig(sft_mode=True)
    validator.parallel_dims = parallel_dims
    validator.parallelism = parallelism
    validator.loss_fn = CrossEntropyLoss.Config().build()
    validator.aux_loss = None
    validator._batch_pad_token_id = None
    return trainer, validator


def _tiny_contextual_decoder() -> Decoder:
    config = _load_experiment(
        "llama3_debug",
        [
            ("model.config.vocab_size", "16"),
            ("model.config.layers", "[{block: dense, repeat: 1}]"),
        ],
    ).model_spec.model
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = cast(Decoder, config.build()).eval()
        model.init_states(buffer_device=torch.device("cpu"))
        return model


def test_prepare_pipeline_inputs_first_stage_merges_without_mutating_sources():
    inputs = torch.arange(6).reshape(2, 3)
    labels = torch.tensor([[1, 2, 3], [4, 5, 6]])
    owner_value = torch.tensor([11])
    context_value = torch.tensor([12])
    owner_collision = object()
    context_collision = object()
    metadata = object()
    extra_inputs = {"owner_only": owner_value, "collision": owner_collision}
    extra_kwargs = {
        "context_only": context_value,
        "collision": context_collision,
        "batch_metadata": metadata,
    }

    arg_mbs, kwarg_mbs = prepare_pipeline_inputs(
        [(inputs, labels, extra_inputs, extra_kwargs)], has_first_stage=True
    )

    assert len(arg_mbs) == len(kwarg_mbs) == 1
    assert len(arg_mbs[0]) == 1
    assert arg_mbs[0][0] is inputs
    assert kwarg_mbs[0] is not extra_inputs and kwarg_mbs[0] is not extra_kwargs
    assert kwarg_mbs[0]["owner_only"] is owner_value
    assert kwarg_mbs[0]["context_only"] is context_value
    assert kwarg_mbs[0]["collision"] is context_collision
    assert kwarg_mbs[0]["batch_metadata"] is metadata
    assert extra_inputs.keys() == {"owner_only", "collision"}
    assert extra_inputs["owner_only"] is owner_value
    assert extra_inputs["collision"] is owner_collision
    assert extra_kwargs.keys() == {"context_only", "collision", "batch_metadata"}
    assert extra_kwargs["context_only"] is context_value
    assert extra_kwargs["collision"] is context_collision
    assert extra_kwargs["batch_metadata"] is metadata


def test_prepare_pipeline_inputs_nonfirst_stage_preserves_context_identity():
    labels = torch.tensor([[1, 2]])
    context_values = [object(), object()]
    owner_values = [torch.tensor([3]), torch.tensor([4])]
    contexts = [
        {"batch_metadata": value, "positions": torch.arange(2)}
        for value in context_values
    ]
    prepared = [
        (torch.tensor([[index]]), labels, {"owner_only": owner}, context)
        for index, (owner, context) in enumerate(zip(owner_values, contexts))
    ]

    arg_mbs, kwarg_mbs = prepare_pipeline_inputs(prepared, has_first_stage=False)

    assert arg_mbs == [(), ()]
    assert kwarg_mbs[0] is contexts[0]
    assert kwarg_mbs[1] is contexts[1]
    assert kwarg_mbs[0]["batch_metadata"] is context_values[0]
    assert kwarg_mbs[1]["batch_metadata"] is context_values[1]
    assert all("owner_only" not in kwargs for kwargs in kwarg_mbs)


def test_prepare_pipeline_inputs_requires_first_stage_input():
    with pytest.raises(AssertionError, match="first PP stage must receive input"):
        prepare_pipeline_inputs(
            [(None, torch.tensor([[1]]), {}, {})], has_first_stage=True
        )


def test_train_and_eval_share_callback_truncated_decoder_inputs():
    """Prompt context stays physical while the callback keeps the cutoff target."""
    model = _tiny_contextual_decoder()
    trainer, validator = _preparation_owners(model)
    input_dict, labels = TextSFTCollator(seq_len=4, padding_multiple=4)(
        [
            {
                "tokens": torch.tensor([3, 5, 6, 7]),
                "labels": torch.tensor([3, IGNORE_INDEX, 6, 7]),
            },
            {"tokens": torch.tensor([4, 8]), "labels": torch.tensor([4, 8])},
        ]
    )

    callback = SeqLengthWarmup(SeqLengthWarmup.Config(min_seq_len=3))
    input_dict, labels = callback.truncate(3, input_dict, labels)

    train_result = trainer.post_dataloading_process(input_dict, labels)
    eval_result = validator.post_dataloading_process(input_dict, labels, [model])
    train_inputs, train_labels, train_extra_inputs, train_kwargs = train_result
    eval_inputs, eval_labels, eval_extra_inputs, eval_kwargs = eval_result

    torch.testing.assert_close(train_inputs, eval_inputs)
    torch.testing.assert_close(train_labels, eval_labels)
    torch.testing.assert_close(train_inputs, torch.tensor([[3, 5, 6], [4, 8, 0]]))
    torch.testing.assert_close(
        train_labels,
        torch.tensor([[IGNORE_INDEX, 6, 7], [8, IGNORE_INDEX, IGNORE_INDEX]]),
    )
    assert train_extra_inputs == eval_extra_inputs == {}
    assert set(train_kwargs) == set(eval_kwargs) == {"batch_metadata"}
    for kwargs in (train_kwargs, eval_kwargs):
        metadata = kwargs["batch_metadata"]
        torch.testing.assert_close(
            metadata.ce_weights,
            make_loss_metadata(
                train_labels, counts=input_dict["pre_shift_target_counts"]
            ).ce_weights,
            rtol=0,
            atol=0,
        )
    torch.testing.assert_close(
        train_kwargs["batch_metadata"].positions,
        eval_kwargs["batch_metadata"].positions,
    )
    torch.testing.assert_close(
        train_kwargs["batch_metadata"].token_mask,
        eval_kwargs["batch_metadata"].token_mask,
    )
    torch.testing.assert_close(
        train_kwargs["batch_metadata"].positions,
        torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int32),
    )
    torch.testing.assert_close(
        train_kwargs["batch_metadata"].token_mask,
        torch.tensor([[True, True, True], [True, True, False]]),
    )
    assert labels[0, 0] == IGNORE_INDEX
    assert train_kwargs["batch_metadata"].token_mask[0, 0]
    assert labels[0, 1] != IGNORE_INDEX
    assert labels[0, -1] != IGNORE_INDEX
    assert labels[1, -1] == IGNORE_INDEX

    with torch.no_grad():
        logits = model(train_inputs, **train_extra_inputs, **train_kwargs)
        changed_prompt = train_inputs.clone()
        changed_prompt[0, 0] = 9
        changed_logits = model(changed_prompt, **train_extra_inputs, **train_kwargs)
    assert not torch.allclose(logits[0, 1], changed_logits[0, 1])
