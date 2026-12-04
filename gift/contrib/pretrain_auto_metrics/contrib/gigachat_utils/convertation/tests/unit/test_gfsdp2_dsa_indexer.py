"""The gfsdp2 mapper's DSA indexer names must match the llm-foundry path's.

Both converters feed the same sglang runtime, which looks the indexer up under
``self_attn.indexer.*`` (``is_gigachat35_dsa_attention_layer``), so a rename that
drifts between them silently produces a checkpoint that cannot be loaded.
"""

import pytest
import torch

from mapper_gfsdp2_dcp_to_hf import TitanToHF
from transformers_utils.deepseek import _DeepseekPerLayerTransformer


def _dsa_config(**overrides):
    """Minimal ``config.json`` of a sparse-MLA model, as hf_config.py writes it."""
    cfg = {
        "num_hidden_layers": 4,
        "num_nextn_predict_layers": 1,
        "hidden_size": 16,
        "num_attention_heads": 4,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 2,
        "v_head_dim": 4,
        "attention_type": "LlamaLatentSparseAttention",
        "index_topk": 2048,
        "index_n_heads": 4,
        "index_head_dim": 8,
        "indexer_norm_type": "LlamaRMSNorm",
        "indexer_norm_eps": 1e-6,
        "dsa_stage": 2,
    }
    cfg.update(overrides)
    return cfg


_INDEXER_LEAVES = ("wq", "wk", "weights_proj", "k_norm")


@pytest.mark.unit
class TestDsaIndexerNames:
    def test_trunk_layer(self):
        block = {
            f"layers.3.attention.indexer.{leaf}.weight": torch.randn(2, 2)
            for leaf in _INDEXER_LEAVES
        }

        out = TitanToHF(_dsa_config())(block)

        # `wq` is the one rename: HF calls the indexer's query projection wq_b.
        assert set(out) == {
            "model.layers.3.self_attn.indexer.wq_b.weight",
            "model.layers.3.self_attn.indexer.wk.weight",
            "model.layers.3.self_attn.indexer.weights_proj.weight",
            "model.layers.3.self_attn.indexer.k_norm.weight",
        }
        assert out["model.layers.3.self_attn.indexer.wq_b.weight"] is (
            block["layers.3.attention.indexer.wq.weight"]
        )

    def test_mtp_head(self):
        """An MTP head's indexer lands at layer index num_hidden_layers + k."""
        block = {
            f"mtp.layers.0.block.attention.indexer.{leaf}.weight": torch.randn(2, 2)
            for leaf in _INDEXER_LEAVES
        }

        out = TitanToHF(_dsa_config())(block)

        assert set(out) == {
            "model.layers.4.self_attn.indexer.wq_b.weight",
            "model.layers.4.self_attn.indexer.wk.weight",
            "model.layers.4.self_attn.indexer.weights_proj.weight",
            "model.layers.4.self_attn.indexer.k_norm.weight",
        }

    def test_agrees_with_llmfoundry_mapper(self):
        """The same four tensors, converted by the mapper PAM runs for
        llm-foundry checkpoints, come out under the same HF names."""
        transformer = _DeepseekPerLayerTransformer(_dsa_config())
        foundry_out = transformer.rename_and_split(
            {
                f"model.layers.3.self_attn._attn.indexer.{leaf}.weight": torch.randn(2, 2)
                for leaf in _INDEXER_LEAVES
            }
        )

        gfsdp2_out = TitanToHF(_dsa_config())(
            {
                f"layers.3.attention.indexer.{leaf}.weight": torch.randn(2, 2)
                for leaf in _INDEXER_LEAVES
            }
        )

        assert set(gfsdp2_out) == set(foundry_out)

    def test_unknown_indexer_tensor_still_raises(self):
        """The table is an allowlist: a tensor it does not name must not be
        renamed by guesswork."""
        with pytest.raises(ValueError, match="unknown titan attention tensor"):
            TitanToHF(_dsa_config())(
                {"layers.3.attention.indexer.softmax_scale": torch.randn(2)}
            )
