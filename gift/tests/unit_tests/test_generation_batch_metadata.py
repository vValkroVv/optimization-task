"""Generation passes the native Decoder's inference context as its prefix grows."""

import torch

from scripts.generate._generation import generate
from tests.unit_tests.sft_config_helpers import _load_experiment
from torchtitan.protocols.batch import BatchMetadata


def _tiny_decoder():
    config = _load_experiment(
        "llama3_debug",
        [
            ("model.config.dim", "16"),
            ("model.config.vocab_size", "32"),
            ("model.config.rope.dim", "8"),
            ("model.config.rope.max_seq_len", "8"),
            ("model.config.layers", "[{block: dense, repeat: 1}]"),
            ("model.config.blocks.dense.attention.n_heads", "2"),
            ("model.config.blocks.dense.attention.inner_attention.type", "sdpa"),
            ("model.config.blocks.dense.feed_forward.multiple_of", "8"),
        ],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(328)
        model = config.model_spec.model.build()
        model.init_states(buffer_device=torch.device("cpu"))
    model.eval()
    return model


def _reference_generate(model, prompt, *, max_new_tokens, temperature, top_k, seed):
    tokens = prompt.clone()
    rng = torch.Generator(device=tokens.device).manual_seed(seed)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(tokens, batch_metadata=BatchMetadata())[:, -1, :]
            logits = logits / max(temperature, 1e-5)
            values = torch.topk(logits, k=min(top_k, logits.size(-1))).values
            pivot = values.select(dim=-1, index=-1).unsqueeze(-1)
            logits = torch.where(logits < pivot, -float("Inf"), logits)
            probabilities = torch.softmax(logits, dim=-1)
            noise = torch.empty_like(probabilities).exponential_(1, generator=rng)
            next_token = torch.argmax(probabilities / noise, dim=-1, keepdim=True).to(
                dtype=torch.long
            )
            tokens = torch.cat([tokens, next_token], dim=1)

    return tokens


def _assert_inference_metadata(observed, expected_lengths):
    assert [length for length, _ in observed] == expected_lengths
    for _, metadata in observed:
        assert isinstance(metadata, BatchMetadata)
        assert metadata.positions is None
        assert metadata.token_mask is None
        assert metadata.token_labels_mask is None
        assert metadata.pre_shift_target_counts is None
        assert metadata.input_horizon_mask is None
        assert metadata.mtp_heads == ()


def test_generate_uses_native_decoder_metadata_and_continues_multiple_tokens():
    model = _tiny_decoder()
    prompt = torch.tensor([[1, 5, 2], [1, 8, 9]], dtype=torch.int64)
    observed = []
    hook = model.register_forward_pre_hook(
        lambda _, args, kwargs: observed.append(
            (args[0].shape[1], kwargs.get("batch_metadata"))
        ),
        with_kwargs=True,
    )
    try:
        generated = generate(
            model,
            prompt,
            max_new_tokens=3,
            temperature=0.7,
            top_k=4,
            seed=91,
        )
        _assert_inference_metadata(observed, [3, 4, 5])
        assert not model.training
        assert generated.shape == (2, 6)
        assert generated.dtype == torch.int64
        assert torch.equal(generated[:, :3], prompt)
        assert torch.all((generated[:, 3:] >= 0) & (generated[:, 3:] < 32))

        observed.clear()
        repeated = generate(
            model,
            prompt,
            max_new_tokens=3,
            temperature=0.7,
            top_k=4,
            seed=91,
        )
        _assert_inference_metadata(observed, [3, 4, 5])
        torch.testing.assert_close(repeated, generated, rtol=0, atol=0)

        observed.clear()
        reference = _reference_generate(
            model,
            prompt,
            max_new_tokens=3,
            temperature=0.7,
            top_k=4,
            seed=91,
        )
        _assert_inference_metadata(observed, [3, 4, 5])
        torch.testing.assert_close(generated, reference, rtol=0, atol=0)
    finally:
        hook.remove()
