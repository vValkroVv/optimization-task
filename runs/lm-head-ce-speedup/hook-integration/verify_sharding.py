"""Check grouped LM-head fallback and gradients on real sharding backends."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.nn import functional as F

from torchtitan.components.loss import (
    _head_exposes_logits,
    ChunkedCELoss,
    cross_entropy_loss,
    IGNORE_INDEX,
)
from torchtitan.distributed.gfsdp import (
    fully_shard as fully_shard_gfsdp,
    MixedPrecisionPolicy as GFSDPMixedPrecisionPolicy,
)
from torchtitan.models.common.embeddings.token_debeddings import Unembedding
from torchtitan.models.common.regularization import apply_softcap


CAP = 2.0
CHUNKS = 2
SEED = 254


class GroupedHead(nn.Module):
    def __init__(self, embedding_weight, head_weight, *, tied):
        super().__init__()
        vocab, width = embedding_weight.shape
        self.embedding = nn.Embedding(vocab, width)
        self.head = Unembedding.Config(
            in_features=width, out_features=vocab, bias=False, logit_softcap=CAP
        ).build()
        self.embedding.weight = nn.Parameter(embedding_weight.clone())
        self.head.weight = (
            self.embedding.weight if tied else nn.Parameter(head_weight.clone())
        )

    def forward(self, tokens):
        return self.embedding(tokens)


def tensors(device, *, tied):
    generator = torch.Generator().manual_seed(SEED)
    embedding_weight = torch.randn(32, 8, generator=generator).to(device) * 0.4
    head_weight = (
        embedding_weight
        if tied
        else torch.randn(32, 8, generator=generator).to(device) * 0.4
    )
    tokens = torch.randint(0, 32, (2, 8), generator=generator).to(device)
    labels = torch.randint(0, 32, (2, 8), generator=generator).to(device)
    labels[0, -1] = IGNORE_INDEX
    return embedding_weight, head_weight, tokens, labels


def dense_reference(embedding_weight, head_weight, tokens, labels):
    # Separate leaves recover the two contributions even when the real model
    # ties them to one sharded parameter.
    embedding_weight = embedding_weight.detach().requires_grad_()
    head_weight = head_weight.detach().requires_grad_()
    hidden = F.embedding(tokens, embedding_weight.to(torch.bfloat16))
    hidden.retain_grad()
    counts = labels.ne(IGNORE_INDEX).sum(-1)
    losses = []
    for states, target in zip(hidden.chunk(CHUNKS, dim=1), labels.chunk(CHUNKS, dim=1)):
        scores = apply_softcap(
            F.linear(states.contiguous(), head_weight.bfloat16()), CAP
        )
        losses.append(
            cross_entropy_loss(scores, target.contiguous(), counts) / labels.shape[0]
        )
    loss = sum(losses)
    loss.backward()
    return (
        loss.detach(),
        hidden.detach(),
        hidden.grad,
        embedding_weight.grad,
        head_weight.grad,
    )


def run_sharded(shard, mp_policy, mesh, inputs, *, tied, use_cuda_ce):
    embedding_weight, head_weight, tokens, labels = inputs
    model = GroupedHead(embedding_weight, head_weight, tied=tied)
    shard([model.embedding, model.head], mesh=mesh, mp_policy=mp_policy)
    shard(model, mesh=mesh, mp_policy=mp_policy)
    for module in (model, model.embedding, model.head):
        module.set_gradient_divide_factor(1.0)
        module.set_force_sum_reduction_for_comms(True)

    state = model.head._get_fsdp_state()
    assert state._modules == (model.embedding, model.head)
    assert len(state._fsdp_param_groups) == 1
    assert len(state._fsdp_param_groups[0].fsdp_params) == (1 if tied else 2)
    assert _head_exposes_logits(model.head)
    assert (model.embedding.weight is model.head.weight) == tied

    loss_fn = ChunkedCELoss(
        ChunkedCELoss.Config(num_chunks=CHUNKS, use_cuda_ce=use_cuda_ce)
    )
    loss_fn.set_lm_head(model.head)
    hidden = model(tokens)
    assert hidden.dtype == torch.bfloat16
    hidden.retain_grad()
    loss = loss_fn(hidden, labels)
    loss.backward()
    assert not loss_fn._cuda_ce_logged
    if use_cuda_ce and hidden.is_cuda:
        assert loss_fn._cuda_ce_fallback_logged
    assert (model.embedding.weight is model.head.weight) == tied
    gradients = [model.embedding.weight.grad.full_tensor()]
    if not tied:
        gradients.append(model.head.weight.grad.full_tensor())
    return (loss.detach(), hidden.detach(), hidden.grad, *gradients)


def verify(mesh, device, world):
    results = {}
    for name, shard, policy_type, tied in (
        ("fsdp2_tied", fully_shard, MixedPrecisionPolicy, True),
        ("gfsdp_grouped", fully_shard_gfsdp, GFSDPMixedPrecisionPolicy, False),
    ):
        inputs = tensors(device, tied=tied)
        policy = policy_type(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        flag_off = run_sharded(
            shard, policy, mesh, inputs, tied=tied, use_cuda_ce=False
        )
        flag_on = run_sharded(shard, policy, mesh, inputs, tied=tied, use_cuda_ce=True)
        for actual, expected in zip(flag_on, flag_off, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        loss, hidden, grad_hidden, grad_emb, grad_head = dense_reference(*inputs)
        torch.testing.assert_close(flag_on[0], loss, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(flag_on[1], hidden, rtol=0, atol=0)
        torch.testing.assert_close(flag_on[2], grad_hidden, rtol=0.02, atol=1e-4)
        expected = (grad_emb + grad_head,) if tied else (grad_emb, grad_head)
        gradient_errors = []
        for actual, reference in zip(flag_on[3:], expected, strict=True):
            # Each rank uses identical tokens. The reducer is configured for SUM.
            error = (actual / world - reference).abs().max().item()
            gradient_errors.append(error)
            torch.testing.assert_close(actual / world, reference, rtol=0.02, atol=3e-4)
        if tied:
            # Ensure the oracle would reject dropping either tied contribution.
            assert min(grad_emb.abs().max().item(), grad_head.abs().max().item()) > 0.01
        results[name] = {
            "loss": loss.item(),
            "max_weight_gradient_errors": gradient_errors,
            "flag_on_off_identical": True,
            "weight_gradient_norms": [grad_emb.norm().item(), grad_head.norm().item()],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    assert world > 1, "Expected a multi-rank group"
    device = torch.device(args.device)
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        assert torch.cuda.get_device_capability(device)[0] >= 9
    backend = "nccl" if device.type == "cuda" else "gloo"
    dist.init_process_group(
        backend,
        device_id=device if device.type == "cuda" else None,
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh(device.type, (world,))
        result = verify(mesh, device, world)
        result.update(
            rank=rank,
            world_size=world,
            backend=backend,
            seed=SEED,
            torch=torch.__version__,
            torch_git=torch.version.git_version,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"rank-{rank}.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
