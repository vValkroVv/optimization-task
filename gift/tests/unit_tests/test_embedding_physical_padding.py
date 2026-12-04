"""Native padding rows and physical padding masks have separate controls."""

import pytest
import torch

from torchtitan.config.schema.components.lora import FrozenConfig
from torchtitan.config.schema.protocols.module import Normal
from tests.unit_tests.config_parity import structural_dump
from torchtitan.models.common.embeddings.token_embeddings import (
    Embedding,
    bind_embedding_eos_id,
    mask_embedding_output,
    uses_physical_embedding_padding,
)


def _config(
    *, num_embeddings=8, embedding_dim=4, padding_idx, zero_padded_inputs=False
):
    return Embedding.Config(
        num_embeddings=num_embeddings,
        embedding_dim=embedding_dim,
        padding_idx=padding_idx,
        zero_padded_inputs=zero_padded_inputs,
        param_init={"weight": Normal(std=0.006)},
    )


def test_eos_binding_is_runtime_only_and_survives_copy_and_frozen_wrapper():
    config = _config(padding_idx=None, zero_padded_inputs=True)
    yaml_data = config.to_dict()
    golden_data = structural_dump(config)

    bind_embedding_eos_id(config, eos_id=3)

    assert uses_physical_embedding_padding(config)
    assert config._tokenizer_eos_id == 3
    assert config.to_dict() == yaml_data
    assert structural_dump(config) == golden_data
    assert "_tokenizer_eos_id" not in repr(config)
    assert config._copy()._tokenizer_eos_id == 3

    frozen = FrozenConfig(inner=_config(padding_idx=None, zero_padded_inputs=True))
    bind_embedding_eos_id(frozen, 3)
    assert frozen.inner._tokenizer_eos_id == 3
    copied_frozen = frozen._copy()
    assert copied_frozen.inner._tokenizer_eos_id == 3
    assert uses_physical_embedding_padding(copied_frozen.inner)


@pytest.mark.parametrize("padding_idx", [3, -5])
def test_eos_alias_migration_error_covers_positive_and_negative_indices(padding_idx):
    config = _config(padding_idx=padding_idx, zero_padded_inputs=True)
    with pytest.raises(
        ValueError, match="padding_idx=None and zero_padded_inputs=True"
    ):
        bind_embedding_eos_id(config, eos_id=3)


def test_bound_eos_alias_is_rejected_after_config_mutation_or_copy():
    bound = _config(padding_idx=None, zero_padded_inputs=True)
    bind_embedding_eos_id(bound, eos_id=3)
    bound.padding_idx = -5
    copied = bound._copy(padding_idx=3)

    for config in (bound, copied):
        with pytest.raises(
            ValueError, match="padding_idx=None and zero_padded_inputs=True"
        ):
            config.build()


def test_raw_config_eos_binding_defers_alias_check_until_dimensions_are_filled():
    raw = Embedding.Config(padding_idx=3)
    bind_embedding_eos_id(raw, eos_id=3)

    materialized = raw._copy(num_embeddings=8, embedding_dim=4)
    with pytest.raises(
        ValueError, match="padding_idx=None and zero_padded_inputs=True"
    ):
        materialized.build()


@pytest.mark.parametrize(
    ("padding_idx", "zero_padded_inputs", "expected_native_idx", "expected_mask"),
    [
        (None, False, None, False),
        (None, True, None, True),
        (0, False, 0, False),
        (0, True, 0, True),
        (-1, False, 7, False),
        (-1, True, 7, True),
    ],
)
def test_native_padding_and_physical_mask_flags_are_independent(
    padding_idx, zero_padded_inputs, expected_native_idx, expected_mask
):
    config = _config(padding_idx=padding_idx, zero_padded_inputs=zero_padded_inputs)
    embedding = config.build()

    assert embedding.padding_idx == expected_native_idx
    assert uses_physical_embedding_padding(config) is expected_mask
    if expected_native_idx is not None:
        assert torch.count_nonzero(embedding.weight[expected_native_idx]) == 0


def test_standalone_native_pad_builds_without_a_bound_eos_id():
    config = _config(padding_idx=0)
    embedding = config.build()

    assert config._tokenizer_eos_id is None
    assert embedding.padding_idx == 0
    assert not uses_physical_embedding_padding(config)


@pytest.mark.parametrize("padding_idx", [8, -9])
@pytest.mark.parametrize("direct", [False, True])
def test_mutated_padding_range_is_rejected_before_construction(padding_idx, direct):
    config = _config(padding_idx=None)
    config.padding_idx = padding_idx

    with pytest.raises(ValueError, match="outside the valid range"):
        Embedding(config) if direct else config.build()


@pytest.mark.parametrize("zero_padded_inputs", [False, True])
def test_dedicated_native_pad_and_physical_mask_each_keep_their_behavior(
    zero_padded_inputs,
):
    config = _config(padding_idx=0, zero_padded_inputs=zero_padded_inputs)
    embedding = config.build()
    tokens = torch.tensor([3, 0])
    token_mask = torch.tensor([False, True])
    looked_up = embedding(tokens)
    output = mask_embedding_output(
        looked_up,
        token_mask,
        required=uses_physical_embedding_padding(config),
    )

    torch.testing.assert_close(output[1], torch.zeros_like(output[1]))
    if zero_padded_inputs:
        torch.testing.assert_close(output[0], torch.zeros_like(output[0]))
    else:
        torch.testing.assert_close(output[0], looked_up[0])

    output.sum().backward()
    assert torch.count_nonzero(embedding.weight.grad[0]) == 0
    if zero_padded_inputs:
        assert torch.count_nonzero(embedding.weight.grad[3]) == 0
    else:
        torch.testing.assert_close(
            embedding.weight.grad[3], torch.ones_like(embedding.weight[3])
        )


def test_eos_lookup_and_gradient_match_native_embedding_with_physical_mask():
    eos_id = 3
    config = _config(padding_idx=None, zero_padded_inputs=True)
    bind_embedding_eos_id(config, eos_id)

    torch.manual_seed(101)
    embedding = config.build()
    embedding.init_states()

    torch.manual_seed(101)
    reference = torch.nn.Embedding(config.num_embeddings, config.embedding_dim)
    with torch.no_grad():
        torch.nn.init.normal_(reference.weight, std=0.006)

    torch.testing.assert_close(embedding.weight, reference.weight, rtol=0, atol=0)
    token_ids = torch.tensor([eos_id, 1, eos_id])
    torch.testing.assert_close(
        embedding(token_ids), reference(token_ids), rtol=0, atol=0
    )
    embedding(token_ids).sum().backward()
    reference(token_ids).sum().backward()
    torch.testing.assert_close(
        embedding.weight.grad, reference.weight.grad, rtol=0, atol=0
    )
    assert torch.count_nonzero(embedding.weight.grad[eos_id]) > 0

    embedding.zero_grad(set_to_none=True)
    reference.zero_grad(set_to_none=True)
    head_input = torch.ones(1, config.embedding_dim)
    (
        embedding(torch.tensor([eos_id])).sum()
        + torch.nn.functional.linear(head_input, embedding.weight)[0, eos_id]
    ).backward()
    (
        reference(torch.tensor([eos_id])).sum()
        + torch.nn.functional.linear(head_input, reference.weight)[0, eos_id]
    ).backward()
    torch.testing.assert_close(
        embedding.weight.grad, reference.weight.grad, rtol=0, atol=0
    )
    torch.testing.assert_close(
        embedding.weight.grad[eos_id], 2 * torch.ones_like(embedding.weight[eos_id])
    )


def test_old_checkpoint_loads_without_tokenizer_eos_reconstruction():
    eos_id = 3
    torch.manual_seed(103)
    old_checkpoint = torch.nn.Embedding(8, 4).state_dict()
    config = _config(padding_idx=None, zero_padded_inputs=True)
    restored = config.build()
    restored.load_state_dict(old_checkpoint)

    assert config._tokenizer_eos_id is None
    assert restored.padding_idx is None
    torch.testing.assert_close(
        restored.weight, old_checkpoint["weight"], rtol=0, atol=0
    )

    tokens = torch.tensor([eos_id, eos_id])
    token_mask = torch.tensor([True, False])
    output = mask_embedding_output(
        restored(tokens),
        token_mask,
        required=uses_physical_embedding_padding(config),
    )
    torch.testing.assert_close(output[0], restored.weight[eos_id])
    torch.testing.assert_close(output[1], torch.zeros_like(output[1]))
    output.sum().backward()
    torch.testing.assert_close(
        restored.weight.grad[eos_id], torch.ones_like(restored.weight[eos_id])
    )


def test_zero_eos_checkpoint_row_remains_zero_but_receives_input_gradients():
    eos_id = 3
    config = _config(padding_idx=None, zero_padded_inputs=True)
    embedding = config.build()
    embedding.init_states()
    with torch.no_grad():
        embedding.weight[eos_id].zero_()
    checkpoint = embedding.state_dict()

    restored = config.build()
    restored.init_states()
    restored.load_state_dict(checkpoint)

    assert torch.count_nonzero(restored.weight[eos_id]) == 0
    output = mask_embedding_output(
        restored(torch.tensor([eos_id])), torch.tensor([True]), required=True
    )
    output.sum().backward()
    torch.testing.assert_close(
        restored.weight.grad[eos_id], torch.ones_like(restored.weight[eos_id])
    )


@pytest.mark.parametrize("padding_idx", [8, -9])
def test_out_of_range_native_padding_fails_before_embedding_construction(padding_idx):
    with pytest.raises(ValueError, match="outside the valid range"):
        config = _config(num_embeddings=8, padding_idx=padding_idx)
        config.build()


@pytest.mark.parametrize("padding_idx", [2.0, True])
def test_native_padding_rejects_noninteger_indices(padding_idx):
    with pytest.raises(ValueError, match="must be an integer"):
        _config(padding_idx=padding_idx)


@pytest.mark.parametrize("zero_padded_inputs", [0, 1, None, "true"])
def test_zero_padded_inputs_requires_a_strict_bool(zero_padded_inputs):
    with pytest.raises(ValueError, match="zero_padded_inputs must be a bool"):
        _config(padding_idx=None, zero_padded_inputs=zero_padded_inputs)


def test_mask_helper_requires_a_valid_physical_mask_only_when_needed():
    hidden = torch.ones(2, 3, 4)
    assert mask_embedding_output(hidden, None, required=False) is hidden

    assert mask_embedding_output(hidden, None, required=True) is hidden
    with pytest.raises(ValueError, match="boolean dtype"):
        mask_embedding_output(hidden, torch.ones(2, 3), required=True)
    with pytest.raises(ValueError, match="shape must match"):
        mask_embedding_output(hidden, torch.ones(2, 2, dtype=torch.bool), required=True)
    with pytest.raises(ValueError, match="same device"):
        meta_mask = torch.empty(2, 3, dtype=torch.bool, device="meta")
        mask_embedding_output(hidden, meta_mask, required=True)
