"""Forward/backward cost of projection and policy scoring from identical BF16 inputs."""

import json
import statistics
import time

import torch
from torchtitan.models.common.embeddings.token_debeddings import Unembedding
from torchtitan.experiments.rl.scoring import compute_token_scores

torch.cuda.set_device(0)
torch.manual_seed(261)
torch.set_float32_matmul_precision("highest")
b, s, h, v = 1, 128, 4096, 128256
hidden = torch.randn(b, s, h, device="cuda", dtype=torch.bfloat16).requires_grad_()
weight = torch.empty(v, h, device="cuda", dtype=torch.bfloat16).normal_(std=0.01)
labels = torch.randint(v, (b, s), device="cuda")
scores_upstream = torch.randn(b, s, device="cuda") / s
masks = torch.arange(s, device="cuda")[None, :] % 4 != 0
labels = labels.masked_fill(~masks, -100)
head = (
    Unembedding.Config(
        in_features=h, out_features=v, output_in_fp32=True, logit_softcap=30.0
    )
    .build()
    .to("cuda", torch.bfloat16)
)
with torch.no_grad():
    head.weight.copy_(weight)
del weight


def calc(mode):
    head.output_in_fp32 = mode.startswith("fp32")
    logits = head(hidden)
    if mode == "fp32_dense_entropy":
        logp = logits.log_softmax(dim=-1)
        selected = (
            logp.gather(-1, labels.clamp_min(0).unsqueeze(-1))
            .squeeze(-1)
            .masked_fill(~masks, 0)
        )
        with torch.no_grad():
            entropy = -(logp * logp.exp()).sum(-1)
    else:
        selected, entropy = compute_token_scores(
            logits,
            labels,
            compute_entropy=mode.endswith("entropy"),
            fp32_head=head.output_in_fp32,
        )
    (selected * scores_upstream).sum().backward()
    return selected.detach(), entropy


modes = (
    "bf16_native_logp",
    "fp32_dense_entropy",
    "fp32_cuda_entropy",
    "fp32_cuda_logp",
    "bf16_native_entropy",
)
result = {m: {"wall_ms": [], "peak_allocated_gib": []} for m in modes}
last = {}
for i in range(13):
    index = i % len(modes)
    order = modes[index:] + modes[:index]
    for mode in order:
        head.zero_grad(set_to_none=True)
        hidden.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        selected, entropy = calc(mode)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
        if i >= 3:
            result[mode]["wall_ms"].append(ms)
            result[mode]["peak_allocated_gib"].append(
                torch.cuda.max_memory_allocated() / 2**30
            )
        if i == 12:
            last[mode] = (
                selected.cpu(),
                entropy.cpu() if entropy is not None else None,
            )
        del selected, entropy
torch.testing.assert_close(last[modes[1]][0], last[modes[2]][0], rtol=3e-6, atol=3e-6)
torch.testing.assert_close(last[modes[1]][1], last[modes[2]][1], rtol=3e-6, atol=3e-6)
torch.testing.assert_close(last[modes[2]][0], last[modes[3]][0], rtol=0, atol=0)
torch.testing.assert_close(last[modes[0]][0], last[modes[4]][0], rtol=0, atol=0)
print(
    json.dumps(
        {
            "shape": [b, s, h, v],
            "steps": 10,
            "warmup": 3,
            "cap": 30,
            "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(0),
            "metrics": {
                m: {
                    "median_wall_ms": statistics.median(c["wall_ms"]),
                    "peak_allocated_gib": max(c["peak_allocated_gib"]),
                }
                for m, c in result.items()
            },
            "samples": result,
        }
    )
)
