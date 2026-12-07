import pytest
import torch

from tests.unit_tests.config_golden import resolve
from tests.unit_tests.test_mtp import _make_tiny_decoder
from torchtitan.config.schema.components.lr_scheduler import LRSchedulersContainerConfig
from torchtitan.models.common.moe.load_balance import expert_bias_delta

from tests.utils import make_batch_metadata
from torchtitan.protocols.batch import BatchMetadata


def test_crop_selective_regularization_and_init():
    model = resolve("experiments/gift_37b_crop_sft.yaml")["materialized_model"]
    assert model.dim == 2560 and len(model.layers) == 12
    for i, layer in enumerate(model.layers):
        assert layer.post_attn_norm.param_init["weight"].__class__.__name__ == "Zeros"
        assert layer.post_attn_norm.hidden_z_loss.coef == 1e-7
        assert layer.post_ffn_norm.hidden_z_loss.coef == 1e-7
        assert layer.post_attn_norm.hidden_z_loss.abs_zero_grad == 0
        assert layer.post_ffn_norm.hidden_z_loss.abs_zero_grad == 0
        if i in (3, 7, 11):
            assert layer.attention.inner_attention.softcap == (1000 if i == 11 else 0)
            assert layer.attention.kv_latent_hidden_z_loss_coef == (
                1e-8 if i == 11 else 0
            )
        if i > 0:
            assert layer.moe.load_balance_coeff == (0.0015 if i == 1 else 0.001)
            assert layer.moe.load_balance_strategy == "adaptive"
            assert layer.moe.experts.num_experts == 192
            assert layer.moe.experts.hidden_dim == 768
    head = model.mtp.layers[0]
    assert model.mtp.draft_input_postnorm
    assert head.block.feed_forward.hidden_dim == 8192
    assert head.block.post_attn_norm.hidden_z_loss is None
    assert head.block.attention.inner_attention.softcap == 1000
    assert head.block.attention.kv_latent_hidden_z_loss_coef == 1e-8
    assert head.block.attention.kv_latent_hidden_z_loss_abs_zero_grad == 0
    assert model.layers[-1].attention.kv_latent_hidden_z_loss_abs_zero_grad == 0


@pytest.mark.parametrize("postnorm", [False, True])
def test_mtp_first_input_norm_forward_and_backward(postnorm):
    torch.manual_seed(7)
    model = _make_tiny_decoder(1)
    model.init_states()
    model.config.mtp.draft_input_postnorm = postnorm
    h = torch.randn(2, 8, 64, requires_grad=True)
    embeds = torch.randn_like(h, requires_grad=True)
    metadata = make_batch_metadata(h, num_mtp_heads=1)
    result = model._forward_mtp(h, embeds, None, batch_metadata=metadata)
    main = model.norm(h)
    heads = model.mtp(
        main if postnorm else h,
        embeds,
        model.freqs_cis,
        None,
        batch_metadata=metadata,
    )
    expected = torch.cat((main.unsqueeze(0), heads))
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    params = (h, embeds, model.norm.weight)
    actual_grad = torch.autograd.grad(result.square().sum(), params, retain_graph=True)
    expected_grad = torch.autograd.grad(expected.square().sum(), params)
    for actual, reference in zip(actual_grad, expected_grad):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("rate", [0.001, 0.0015])
def test_adaptive_bias_matches_llmf_without_recentering(rate):
    counts = torch.tensor([[0, 1, 3, 20], [0, 0, 0, 0], [4, 4, 4, 4]])
    mean = counts.float().sum(-1, keepdim=True) / counts.shape[-1]
    scale = (1 + (counts.amax(-1, keepdim=True) - mean) / (mean + 1e-6)).clamp(1, 5)
    expected = ((counts < mean).float() - (counts > mean).float()) * rate * scale
    actual = expert_bias_delta(counts, rate, strategy="adaptive")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[0].sum() != 0


@pytest.mark.parametrize("training_steps", [100, 6000])
def test_llmf_zero_based_warmup_then_constant(training_steps):
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([parameter], lr=2.82842712474619e-5)
    scheduler = LRSchedulersContainerConfig(
        warmup_steps=333, warmup_start_factor=0, decay_ratio=0, total_steps=6000
    ).build(optimizers=[optimizer], training_steps=training_steps)
    for step in range(335):
        assert optimizer.param_groups[0]["lr"] == pytest.approx(
            2.82842712474619e-5 * min(step / 333, 1)
        )
        optimizer.step()
        scheduler.step()


def test_adamw_matches_composer_decoupled_decay_during_warmup():
    config = resolve("experiments/gift_37b_crop_sft.yaml")["trainer"].optimizer
    parameter = torch.nn.Parameter(torch.tensor([0.5, -1.0], dtype=torch.float64))
    expected = parameter.detach().clone()
    moment = torch.zeros_like(expected)
    variance = torch.zeros_like(expected)
    optimizer = torch.optim.AdamW(
        [parameter],
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
        weight_decay=config.weight_decay,
    )
    for step in range(335):
        lr = config.lr * min(step / 333, 1)
        grad = torch.tensor([0.2, -0.3], dtype=torch.float64) * (1 + step % 3)
        expected.mul_(1 - 2.44e-6 * lr / config.lr)
        moment.mul_(0.9).add_(grad, alpha=0.1)
        variance.mul_(0.95).addcmul_(grad, grad, value=0.05)
        denom = (variance.sqrt() / (1 - 0.95 ** (step + 1)) ** 0.5).add(config.eps)
        expected.addcdiv_(moment, denom, value=-lr / (1 - 0.9 ** (step + 1)))
        optimizer.param_groups[0]["lr"] = lr
        parameter.grad = grad
        optimizer.step()
        torch.testing.assert_close(parameter, expected, rtol=1e-12, atol=1e-12)


def test_kv_latent_penalty_matches_normalized_scaled_reference():
    from tests.unit_tests.test_z_loss import _block_config
    from torchtitan.models.common.embeddings.rope import ComplexRoPE

    torch.manual_seed(42)
    config = _block_config(0)
    config.attention.kv_latent_hidden_z_loss_coef = 0.01
    config.attention.use_mla_scaling_factor = True
    block = config.build()
    model = block.attention
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.normal_(std=0.02)
        model.kv_norm.weight.fill_(1)
    block.train()
    x = torch.randn(2, 8, 64, requires_grad=True)
    rope = ComplexRoPE.Config(dim=16, max_seq_len=8).build().cache
    output = block(
        x,
        rope,
        batch_metadata=BatchMetadata(
            token_mask=torch.ones(x.shape[:2], dtype=torch.bool)
        ),
    )
    parameters = (x, model.wkv_a.weight, model.kv_norm.weight)
    actual = torch.autograd.grad(output.sum() * 0, parameters)
    attention_input = block.attention_norm(x)
    latent = model.alpha_kv * model.kv_norm(model.wkv_a(attention_input)[..., :32])
    penalty = 0.01 * torch.logsumexp(latent.float().abs(), dim=-1).square().mean()
    expected = torch.autograd.grad(penalty, parameters)
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference)
    assert actual[-1].abs().sum() > 0
