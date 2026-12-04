import torch
from torch import nn


class _Attention(nn.Module):
    def forward(self, hidden_states, **kwargs):
        return hidden_states * 2.0, None


def _bare_decoder(branch_multiplier):
    from models.gigachat3_5.modeling_gigachat3_5 import Gigachat35DecoderLayer

    layer = Gigachat35DecoderLayer.__new__(Gigachat35DecoderLayer)
    nn.Module.__init__(layer)
    layer._use_pre_layernorm = False
    layer._use_post_layernorm = False
    layer._branch_scale = branch_multiplier
    layer.layer_type = "full_attention"
    layer.self_attn = _Attention()
    layer.mlp = nn.Identity()
    return layer


def test_branch_multiplier_is_applied_to_both_residual_branches():
    hidden = torch.ones(1, 1, 2)

    torch.testing.assert_close(_bare_decoder(1.0)(hidden), torch.full_like(hidden, 6.0))
    torch.testing.assert_close(
        _bare_decoder(0.25)(hidden), torch.full_like(hidden, 1.875)
    )


def test_export_config_keeps_runtime_mup_scales():
    from models.gigachat3_5.configuration_gigachat3_5 import Gigachat35Config

    config = Gigachat35Config(
        num_hidden_layers=2,
        branch_multiplier=0.125,
        linear_attn_output_mult=0.5,
    )
    restored = Gigachat35Config.from_dict(config.to_dict())

    assert restored.branch_multiplier == 0.125
    assert restored.linear_attn_output_mult == 0.5
