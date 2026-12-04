"""Two-rank router objectives through the production auxiliary-gradient splice."""

from datetime import timedelta
from importlib import import_module

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh


def _oracle(scores, mask, loss_kind):
    selected = mask.sum(1).clamp_min(1)
    if loss_kind == "router_z":
        per_token = 0.07 * scores.logsumexp(-1).square()
        return ((per_token * mask).sum(1) / selected).mean()
    probabilities = scores / scores.sum(-1, keepdim=True)
    assignments = torch.nn.functional.one_hot(scores.argmax(-1), scores.shape[-1])
    counts = (assignments * mask.unsqueeze(-1)).sum(1).float()
    sums = (probabilities * mask.unsqueeze(-1)).sum(1)
    rows = 0.17 * scores.shape[-1] * (counts * sums).sum(-1) / selected.square()
    return rows.mean()


def _distributed_router_oracle(rank, init_method):
    import_module("tests.unit_tests.conftest")
    from torchtitan.models.common.moe.const import ScoreFunc
    from torchtitan.models.common.aux_loss_math import router_z_loss, sequence_aux_loss
    from torchtitan.models.common.regularization import AddAuxiliaryLoss

    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp_shard",))
        torch.manual_seed(713)
        values = torch.rand(4, 6, 3) + 0.1
        original_mask = torch.tensor(
            [
                [1, 0, 0, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 0],
            ],
            dtype=torch.bool,
        )
        for empty in (False, True):
            mask = torch.zeros_like(original_mask) if empty else original_mask
            for loss_kind in ("router_z", "sequence_aux"):
                recorded = torch.zeros(())
                gradients = []
                for start, end in ((0, 2), (2, 4)):
                    scores = values[start:end].chunk(2)[rank].clone().requires_grad_()
                    local_mask = mask[start:end].chunk(2)[rank]
                    sample_share = scores.shape[0] / values.shape[0]
                    if loss_kind == "router_z":
                        loss = router_z_loss(scores, coef=0.07, token_mask=local_mask)
                    else:
                        loss = sequence_aux_loss(
                            scores,
                            top_k=1,
                            score_func=ScoreFunc.SIGMOID,
                            coef=0.17,
                            token_mask=local_mask,
                        )
                    output = AddAuxiliaryLoss.apply(
                        scores * 0.25,
                        loss,
                        torch.tensor(0.41 * sample_share),
                        recorded,
                    )
                    output.sum().backward()
                    rank_gradients = [torch.empty_like(scores.grad) for _ in range(2)]
                    dist.all_gather(rank_gradients, scores.grad, group=mesh.get_group())
                    gradients.append(torch.cat(rank_gradients))
                expected_input = values.clone().requires_grad_()
                expected_aux = 0.41 * _oracle(expected_input, mask, loss_kind)
                (expected_input.sum() * 0.25 + expected_aux).backward()
                torch.testing.assert_close(torch.cat(gradients), expected_input.grad)
                dist.all_reduce(recorded, group=mesh.get_group())
                torch.testing.assert_close(recorded, expected_aux.detach())
    finally:
        dist.destroy_process_group()


def test_two_rank_router_objectives_splice_global_scalar_and_element_gradients(
    tmp_path,
):
    import torch.multiprocessing as mp

    mp.spawn(
        _distributed_router_oracle,
        args=(f"file://{tmp_path / 'router-pg'}",),
        nprocs=2,
        join=True,
    )
