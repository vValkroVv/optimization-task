"""Physical EOS masking at the real decoder and pipeline boundaries."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.unit_tests.config_helpers import load_model_spec
from tests.unit_tests.test_mtp import _make_tiny_decoder
from torchtitan.components.batch import (
    prepare_decoder_batch,
)
from torchtitan.config import ParallelismConfig
from torchtitan.distributed.pipeline_parallel import _split_module
from torchtitan.models.common.embeddings.token_embeddings import bind_embedding_eos_id
from torchtitan.models.common.regularization import requires_physical_token_mask
from torchtitan.protocols.batch import BatchMetadata

from tests.utils import make_batch_metadata

EOS = 2


def _decoder(*, mtp=0, padding_idx=None, zero_padded_inputs=True):
    config = deepcopy(_make_tiny_decoder(mtp).config)
    config.tok_embeddings.padding_idx = padding_idx
    config.tok_embeddings.zero_padded_inputs = zero_padded_inputs
    bind_embedding_eos_id(config, EOS)
    model = config.build()
    model.init_states()
    return model


def _inputs():
    # Position 1 is prompt EOS; labels are deliberately ignored there. Position
    # 3 uses the same EOS ID as physical padding and must not update input EOS.
    return torch.tensor([[1, EOS, 3, EOS]]), torch.tensor([[True, True, True, False]])


def test_decoder_embedding_mask_consumer_uses_physical_mask():
    torch.manual_seed(17)
    model = _decoder()
    tokens, physical = _inputs()
    captured = []
    hook = model.layers["0"].register_forward_pre_hook(
        lambda _, args: captured.append(args[0])
    )
    output = model(
        tokens,
        batch_metadata=BatchMetadata(token_mask=physical),
    )
    expected = F.embedding(tokens, model.tok_embeddings.weight).masked_fill(
        ~physical[..., None], 0
    )
    assert model._requires_embedding_token_mask
    hook.remove()
    assert torch.isfinite(output).all()
    torch.testing.assert_close(captured[0], expected)


def test_decoder_masks_physical_slots_and_keeps_prompt_eos_input_gradient():
    torch.manual_seed(19)
    model = _decoder()
    tokens, physical = _inputs()
    captured = []
    hook = model.layers["0"].register_forward_pre_hook(
        lambda _, args: captured.append(args[0])
    )
    logits = model(
        tokens,
        batch_metadata=BatchMetadata(token_mask=physical),
    )
    labels = torch.tensor([[-100, -100, 4, -100]])
    F.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), ignore_index=-100
    ).backward()
    hook.remove()
    expected = F.embedding(tokens, model.tok_embeddings.weight).masked_fill(
        ~physical[..., None], 0
    )
    torch.testing.assert_close(captured[0], expected)
    assert captured[0][0, 1].count_nonzero() > 0
    assert model.tok_embeddings.weight.grad[EOS].count_nonzero() > 0
    # The masked raw lookup has zero input gradient even if directly weighted.
    model.zero_grad(set_to_none=True)
    first = _split_module(model, ["tok_embeddings"])
    first._skip_lm_head = True
    first(
        tokens,
        batch_metadata=BatchMetadata(token_mask=physical),
    )[:, -1].sum().backward()
    assert first.tok_embeddings.weight.grad.count_nonzero() == 0


def test_actual_pp_split_carries_masked_mtp_embeddings_without_remasking_hidden():
    torch.manual_seed(23)
    model = _decoder(mtp=1)
    model._skip_lm_head = True
    first = _split_module(model, ["tok_embeddings", "layers.0", "rope"])
    final = _split_module(model, ["layers.1", "norm", "lm_head", "mtp", "rope"])
    tokens, physical = _inputs()
    seen = []
    final.layers["1"].register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    metadata = BatchMetadata(token_mask=physical)
    metadata = metadata._replace(mtp_heads=(metadata,) * len(model.mtp.layers))
    hidden, carried = first(tokens, batch_metadata=metadata)
    expected = F.embedding(tokens, first.tok_embeddings.weight).masked_fill(
        ~physical[..., None], 0
    )
    torch.testing.assert_close(carried, expected)
    assert final.tok_embeddings is None
    assert requires_physical_token_mask(final)
    actual = final(
        hidden,
        carried,
        batch_metadata=metadata,
    )
    torch.testing.assert_close(seen[0], hidden, rtol=0, atol=0)
    reference = model(tokens, batch_metadata=metadata)
    torch.testing.assert_close(actual, reference)
    actual.square().sum().backward()
    assert first.tok_embeddings.weight.grad[EOS].count_nonzero() > 0


def test_explicit_physical_padding_requires_producer_mask_only():
    model = _decoder()
    assert requires_physical_token_mask(model)
    final = _split_module(model, ["layers.1", "norm", "lm_head", "rope"])
    assert requires_physical_token_mask(final)
    tokens, physical = _inputs()
    labels = torch.tensor([[-100, -100, 4, -100]])
    with pytest.raises(ValueError, match="producer physical token_mask"):
        prepare_decoder_batch(
            {"input": tokens},
            labels,
            [final],
            parallel_dims=SimpleNamespace(cp_enabled=False),
            parallelism=ParallelismConfig(),
            needs_hidden_z_weights=False,
            needs_final_hidden_z_weights=False,
            sft_mode=True,
        )
    torch.testing.assert_close(
        model(tokens, batch_metadata=BatchMetadata()),
        model(tokens, batch_metadata=make_batch_metadata(tokens)),
        rtol=0,
        atol=0,
    )
    for padding_idx in (None, 0):
        distinct = _decoder(padding_idx=padding_idx, zero_padded_inputs=False)
        assert not requires_physical_token_mask(distinct)
        distinct(
            tokens,
            batch_metadata=make_batch_metadata(tokens),
        )


@pytest.mark.parametrize("entrypoint", ["forward_backward_step", "train_step"])
def test_nonfirst_stage_trainer_rejects_missing_mask(
    entrypoint,
):
    from tests.unit_tests.test_trainer_token_count import _build_trainer
    from torchtitan.components.aux_loss import AuxLossTracker

    trainer = _build_trainer(sft_mode=True)
    trainer.parallel_dims.cp_enabled = False
    trainer.model_parts = [_split_module(_decoder(), ["layers.1", "norm", "lm_head"])]
    trainer.aux_loss = AuxLossTracker(
        trainer.model_parts, parallel_dims=trainer.parallel_dims, device=trainer.device
    )
    tokens, _ = _inputs()
    with pytest.raises(ValueError, match="producer physical token_mask"):
        if entrypoint == "train_step":
            trainer.train_step(
                iter([({"input": tokens}, torch.full_like(tokens, -100))])
            )
        else:
            trainer.forward_backward_step(
                input_dict={"input": tokens},
                labels=torch.full_like(tokens, -100),
            )


def test_nonfirst_stage_validator_rejects_missing_mask(
    monkeypatch,
):
    from tests.unit_tests.sft_validation_helpers import _validator

    monkeypatch.setattr("torchtitan.components.validate.utils.device_type", "cpu")
    tokens, _ = _inputs()
    validator = _validator([({"input": tokens}, torch.full_like(tokens, -100))])
    final = _split_module(
        _decoder(),
        ["layers.1", "norm", "lm_head", "rope"],
    )
    with pytest.raises(ValueError, match="producer physical token_mask"):
        validator.validate([final], 1)


def test_tied_head_accumulates_input_and_output_eos_gradients():
    torch.manual_seed(29)
    model = _decoder()
    model.lm_head.weight = model.tok_embeddings.weight
    reference = deepcopy(model)
    tokens, physical = _inputs()
    # Separate the head's copy to identify the exact two gradient contributions.
    reference.lm_head.weight = torch.nn.Parameter(
        reference.lm_head.weight.detach().clone()
    )
    weights = torch.randn(1, 4, model.config.vocab_size)
    (
        model(
            tokens,
            batch_metadata=BatchMetadata(token_mask=physical),
        )
        * weights
    ).sum().backward()
    (
        reference(
            tokens,
            batch_metadata=BatchMetadata(token_mask=physical),
        )
        * weights
    ).sum().backward()
    input_grad = reference.tok_embeddings.weight.grad
    output_grad = reference.lm_head.weight.grad
    assert input_grad[EOS].count_nonzero() > 0
    assert output_grad[EOS].count_nonzero() > 0
    torch.testing.assert_close(
        model.tok_embeddings.weight.grad, input_grad + output_grad
    )


def test_qwen_text_forward_resolves_metadata_before_embedding():
    config = load_model_spec(
        "qwen3_vl/debugmodel.yaml",
        {
            "config": {"vocab_size": 16, "enable_weight_tying": True},
        },
    ).model
    config.tok_embeddings.padding_idx = None
    config.tok_embeddings.zero_padded_inputs = True
    bind_embedding_eos_id(config, EOS)
    model = config.build()
    model.init_states()
    tokens, physical = _inputs()
    positions = torch.arange(tokens.shape[1]).expand_as(tokens)
    seen = []
    model.layers["0"].register_forward_pre_hook(
        lambda _, args, kwargs: seen.append((args, kwargs)), with_kwargs=True
    )
    output = model(
        tokens,
        batch_metadata=BatchMetadata(positions=positions, token_mask=physical),
        special_tokens={"image_id": 14, "video_id": 15},
    )
    expected = F.embedding(tokens, model.tok_embeddings.weight).masked_fill(
        ~physical[..., None], 0
    )
    torch.testing.assert_close(seen[0][0][0], expected)
    assert seen[0][1]["batch_metadata"].positions is positions
    assert seen[0][1]["batch_metadata"].token_mask is physical
    output.square().sum().backward()
    assert model.tok_embeddings.weight.grad[EOS].count_nonzero() > 0


def test_qwen_vision_scatter_preserves_valid_vision_and_masks_invalid_slots(
    monkeypatch,
):
    config = load_model_spec(
        "qwen3_vl/debugmodel.yaml",
        {
            "config": {"vocab_size": 16},
        },
    ).model
    config.tok_embeddings.padding_idx = None
    config.tok_embeddings.zero_padded_inputs = True
    bind_embedding_eos_id(config, EOS)
    model = config.build()
    model.init_states()
    tokens = torch.tensor([[EOS, 14, 14, EOS]])
    physical = torch.tensor([[True, True, False, False]])
    vision = torch.randn(1, 2, config.dim, requires_grad=True)
    monkeypatch.setattr(
        model,
        "_get_vision_embeds",
        lambda *args, **kwargs: (
            vision,
            [],
            torch.tensor([2]),
        ),
    )
    output, *_ = model._prepare_multimodal_embeds(
        tokens,
        pixel_values=torch.empty(0),
        pixel_values_videos=None,
        grid_thw=torch.tensor([[1, 2, 4]]),
        grid_thw_videos=None,
        special_tokens={"image_id": 14, "video_id": 15},
        token_mask=physical,
    )
    torch.testing.assert_close(output[0, 0], model.tok_embeddings.weight[EOS])
    torch.testing.assert_close(output[0, 1], vision[0, 0])
    assert output[0, 2:].count_nonzero() == 0
    output.sum().backward()
    assert vision.grad[0, 0].count_nonzero() == config.dim
    assert vision.grad[0, 1].count_nonzero() == 0
    assert model.tok_embeddings.weight.grad[EOS].count_nonzero() == config.dim


def test_decoder_eager_compiled_aot_output_and_gradient_parity():
    torch.manual_seed(37)
    eager = _decoder()
    compiled = deepcopy(eager)
    tokens, physical = _inputs()
    expected = eager(
        tokens,
        batch_metadata=BatchMetadata(token_mask=physical),
    )
    actual = torch.compile(compiled, backend="aot_eager", fullgraph=True)(
        tokens, batch_metadata=BatchMetadata(token_mask=physical)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected.square().sum().backward()
    actual.square().sum().backward()
    for (name, left), (_, right) in zip(
        eager.named_parameters(), compiled.named_parameters()
    ):
        torch.testing.assert_close(right.grad, left.grad, rtol=0, atol=0, msg=name)
