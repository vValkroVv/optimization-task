"""One-GPU GRPO policy-scoring check with the actual Qwen3-0.6B decoder."""

import json
import torch

from torchtitan.config.build import build_model_spec
from torchtitan.config.cli import load_document
from torchtitan.config.decode import decode
from torchtitan.config.sections import ModelSection
from torchtitan.tools.utils import set_default_dtype
from torchtitan.experiments.rl.scoring import compute_token_scores
from torchtitan.experiments.rl.observability.metrics.actor import (
    aggregate_forward_backward_metrics,
    sum_response_entropy,
)
from torchtitan.models.common.attention import create_varlen_metadata_for_document
from torchtitan.protocols.batch import BatchMetadata

torch.manual_seed(261)
torch.set_float32_matmul_precision("highest")
cfg, _ = load_document(
    "configs/experiments/rl_grpo_qwen3_0_6b.yaml",
    [("model.config.lm_head", "{type: unembedding, output_in_fp32: true}")],
)
spec = build_model_spec(decode(ModelSection, cfg.data["model"]))
with torch.device("meta"), set_default_dtype(torch.bfloat16):
    model = spec.model.build()
model.to_empty(device="cuda")
with torch.no_grad():
    model.init_weights(buffer_device=None)
assert model.tok_embeddings.weight is model.lm_head.weight
tokens = torch.randint(spec.model.vocab_size, (1, 32), device="cuda")
positions = torch.arange(16, device="cuda").repeat(2).unsqueeze(0)
valid = positions != 15
response = (positions >= 5) & valid
labels = tokens.roll(-1, dims=1).masked_fill(~valid, -100)
metadata = BatchMetadata(
    positions=positions, token_mask=torch.ones_like(valid), token_labels_mask=response
)
attention = create_varlen_metadata_for_document(positions)
parameters = tuple(model.parameters())
# Isolate the head/metric toggle from nondeterminism in attention backward by
# reusing the hidden-state graph across VJPs when comparing head gradients.
hidden_values = []


def capture_head_inputs(module, args):
    hidden_values.append(args[0])


handle = model.lm_head.register_forward_pre_hook(capture_head_inputs)
logits = model(tokens, attention_masks=attention, batch_metadata=metadata)
handle.remove()
assert logits.dtype == torch.float32 and logits.shape == (1, 32, spec.model.vocab_size)
reference_logp = logits.detach().log_softmax(-1)
selected_ref = (
    reference_logp.gather(-1, labels.clamp_min(0).unsqueeze(-1))
    .squeeze(-1)
    .masked_fill(~valid, 0)
)
entropy_ref = -(reference_logp.exp() * reference_logp).sum(-1)
cotangent = torch.randn_like(selected_ref).masked_fill(~response, 0)
grad_ref = None
for enabled in (False, True):
    selected, entropy = compute_token_scores(
        logits, labels, compute_entropy=enabled, fp32_head=True
    )
    torch.testing.assert_close(selected, selected_ref, atol=3e-6, rtol=3e-6)
    dlogits, dhidden = torch.autograd.grad(
        selected, (logits, hidden_values[0]), cotangent, retain_graph=True
    )
    if enabled:
        torch.testing.assert_close(dlogits, grad_ref[0], atol=0, rtol=0)
        torch.testing.assert_close(dhidden, grad_ref[1], atol=0, rtol=0)
        torch.testing.assert_close(selected, grad_ref[2], atol=0, rtol=0)
        torch.testing.assert_close(entropy, entropy_ref, atol=3e-6, rtol=3e-6)
        mean = aggregate_forward_backward_metrics(
            [{"actor/entropy": sum_response_entropy(entropy, response).item()}],
            num_global_valid_tokens=int(response.sum()),
        )["actor/entropy"]
    else:
        assert entropy is None
        grad_ref = dlogits, dhidden, selected.detach()
(selected * cotangent).sum().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
opt = torch.optim.AdamW(parameters, lr=2e-6, fused=True)
opt.step()
print(
    json.dumps(
        {
            "model": "Qwen3-0.6B",
            "tokens": 32,
            "response_tokens": int(response.sum()),
            "parameters": sum(p.numel() for p in parameters),
            "fp32_logits": True,
            "tied_weight": True,
            "entropy_nats": mean,
            "selected_dz_dh_toggle_bitwise": True,
            "full_decoder_backward_adamw": True,
        }
    )
)
