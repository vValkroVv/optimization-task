"""Distributed projection, scoring, gradients and optimizer under production sharding."""

import os
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, parallelize_module
from torch.distributed.tensor import Replicate
from torchtitan.models.common.embeddings.token_debeddings import Unembedding
from torchtitan.experiments.rl.scoring import compute_token_scores
from torchtitan.distributed import gfsdp
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

rank = int(os.environ["LOCAL_RANK"])
device = torch.device("cuda", rank)
torch.cuda.set_device(device)
dist.init_process_group("nccl", device_id=device)
torch.set_float32_matmul_precision("highest")
v, h = 256, 64
try:
    mesh = init_device_mesh("cuda", (2,), mesh_dim_names=("pair",))
    for backend in ("tp", "fsdp2", "gfsdp2"):
        outputs = []
        for fused in (False, True):
            torch.manual_seed(103)
            head = (
                Unembedding.Config(
                    in_features=h,
                    out_features=v,
                    logit_softcap=3.0,
                    output_in_fp32=True,
                )
                .build()
                .to(device)
            )
            if backend == "tp":
                head = head.bfloat16()
                parallelize_module(
                    head,
                    mesh,
                    ColwiseParallel(
                        input_layouts=Replicate(),
                        output_layouts=Replicate(),
                        use_local_output=True,
                    ),
                )
            else:
                wrap, policy = (
                    (fully_shard, MixedPrecisionPolicy)
                    if backend == "fsdp2"
                    else (gfsdp.fully_shard, gfsdp.MixedPrecisionPolicy)
                )
                wrap(
                    head,
                    mesh=mesh,
                    mp_policy=policy(
                        param_dtype=torch.bfloat16,
                        reduce_dtype=torch.float32,
                        cast_forward_inputs=False,
                    ),
                )
            opt = torch.optim.AdamW(head.parameters(), lr=1e-4)
            torch.manual_seed(200 + (0 if backend == "tp" else rank))
            x = torch.randn(
                2, 7, h, device=device, dtype=torch.bfloat16
            ).requires_grad_()
            y = torch.randint(v, (2, 7), device=device)
            y[:, 0] = -100
            cot = torch.randn(2, 7, device=device)
            z = head(x)
            assert z.dtype == torch.float32
            if fused:
                lp, ent = compute_token_scores(
                    z, y, compute_entropy=True, fp32_head=True
                )
            else:
                logp = z.log_softmax(-1)
                lp = -F.cross_entropy(
                    z.flatten(0, 1), y.flatten(), reduction="none"
                ).view_as(y)
                ent = -(logp * logp.exp()).sum(-1)
            (lp * cot).sum().backward()

            def local(t):
                with torch.no_grad():
                    return (
                        (t.to_local() if hasattr(t, "to_local") else t)
                        .detach()
                        .float()
                        .clone()
                    )

            dw = local(head.weight.grad)
            opt.step()
            outputs.append(
                (lp.detach(), ent.detach(), local(x.grad), dw, local(head.weight))
            )
        for name, a, b in zip(
            ("logp", "entropy", "dH", "dW", "weight"), *outputs, strict=True
        ):
            tol = (2e-6, 2e-6) if name in ("logp", "entropy") else (8e-3, 2e-5)
            torch.testing.assert_close(
                a,
                b,
                rtol=tol[0],
                atol=tol[1],
                msg=lambda msg: f"{backend} {name} {msg}",
            )
        print(
            f"PASS {backend} rank {rank}: FP32 logits, selected logp, entropy, dH, dW, AdamW",
            flush=True,
        )
finally:
    dist.destroy_process_group()
