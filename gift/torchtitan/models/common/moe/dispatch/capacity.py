"""Foundry capacity selection over token/expert pairs, before communication."""

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol

from torchtitan.config.moe import TokenDropConfig


def _branchless_capacity_mask(
    weights: torch.Tensor,
    buckets: torch.Tensor,
    valid: torch.Tensor,
    counts: torch.Tensor,
    capacity: int,
) -> torch.Tensor:
    """Rank routed pairs by expert and descending score, with stable token ties."""
    if weights.dtype == torch.float64:
        # Packing float32 bits would turn distinct float64 scores into ties.
        by_score = torch.argsort(weights, descending=True, stable=True)
        order = by_score[torch.argsort(buckets[by_score], stable=True)]
    else:
        # Float16/bfloat16 promote exactly to float32. Map signed IEEE bits to
        # increasing unsigned order; each expert occupies the upper 32 bits.
        bits = weights.float().contiguous().view(torch.int32).to(torch.int64)
        ordered_bits = torch.where(bits < 0, ~bits, bits ^ 0x80000000)
        key = (buckets << 32) | (0xFFFFFFFF - ordered_bits)
        order = torch.argsort(key, stable=True)
    starts = counts.cumsum(0) - counts
    positions = torch.arange(weights.numel(), device=weights.device)
    keep_sorted = (positions - starts[buckets[order]] < capacity) & valid[order]
    keep = torch.empty_like(keep_sorted)
    keep.scatter_(0, order, keep_sorted)
    return keep


def _sorted_capacity_mask(
    scores: torch.Tensor,
    buckets: torch.Tensor,
    valid: torch.Tensor,
    *,
    num_experts: int,
    capacity: int,
) -> torch.Tensor:
    """Stable per-expert selection, returning a mask in compact router layout."""
    # The last column receives inactive slots, so they cannot overwrite a live
    # route. -inf also keeps absent routes behind any negative routed scores.
    probs = scores.new_full((scores.shape[0], num_experts + 1), -torch.inf)
    probs.scatter_(1, buckets.view_as(scores), scores)
    top_indices = torch.argsort(
        probs[:, :num_experts], dim=0, descending=True, stable=True
    )[:capacity]
    mask = torch.zeros_like(probs, dtype=torch.bool)
    mask[:, :num_experts].scatter_(0, top_indices, True)
    return mask.gather(1, buckets.view_as(scores)).reshape(-1) & valid


@torch.library.custom_op(
    "torchtitan::conditional_capacity_mask",
    mutates_args=(),
    tags=(torch.Tag.cudagraph_unsafe,),
)
def _conditional_capacity_mask(
    scores: torch.Tensor,
    buckets: torch.Tensor,
    valid: torch.Tensor,
    needs_drop: torch.Tensor,
    num_experts: int,
    capacity: int,
) -> torch.Tensor:
    """Keep the CPU overload check opaque to fullgraph tracing and checkpointing.

    torch.cond is unsupported by the tested PyTorch checkpoint dispatch mode.
    This operator keeps selection on device and synchronizes only the predicate;
    its boolean output is nondifferentiable. The host check prevents CUDA graph
    capture, so the operator is tagged accordingly.
    """
    if needs_drop:
        return _sorted_capacity_mask(
            scores, buckets, valid, num_experts=num_experts, capacity=capacity
        )
    # Custom operator outputs must not alias their inputs.
    return valid.clone()


@_conditional_capacity_mask.register_fake
def _conditional_capacity_mask_fake(
    scores: torch.Tensor,
    buckets: torch.Tensor,
    valid: torch.Tensor,
    needs_drop: torch.Tensor,
    num_experts: int,
    capacity: int,
) -> torch.Tensor:
    return torch.empty_like(valid)


@torch.no_grad()
def capacity_group_overloaded(
    counts: torch.Tensor,
    *,
    ep_size: int,
    budget: int,
    ep_group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Check destination-group demand, counting each original source once."""
    if ep_group is not None:
        counts = funcol.all_reduce(counts, "sum", ep_group)
    return (counts.view(ep_size, -1).sum(1) > budget).any()


@torch.no_grad()
def prepare_capacity_routes(
    scores: torch.Tensor,
    expert_ids: torch.Tensor,
    *,
    num_experts: int,
    token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build buckets, validity and counts; the last bucket holds inactive routes."""
    if scores.ndim != 2 or expert_ids.shape != scores.shape:
        raise ValueError("Capacity routing expects matching [tokens, top_k] tensors")
    if token_mask is not None and (
        token_mask.shape != scores.shape[:1]
        or token_mask.dtype != torch.bool
        or token_mask.device != scores.device
    ):
        raise ValueError(
            "Capacity token_mask must be boolean [tokens] on the scores device"
        )
    ids = expert_ids.reshape(-1).long()
    weights = scores.detach().reshape(-1)
    valid = (ids >= 0) & (weights != 0)
    if token_mask is not None:
        valid = (valid.view_as(scores) & token_mask.unsqueeze(-1)).reshape(-1)
    buckets = torch.where(valid, ids, num_experts)
    counts = torch.zeros(num_experts + 1, dtype=torch.int64, device=ids.device)
    counts.scatter_add_(0, buckets, torch.ones_like(buckets))
    return buckets, valid, counts


@torch.no_grad()
def local_capacity_keep_mask(
    scores: torch.Tensor,
    expert_ids: torch.Tensor,
    *,
    num_experts: int,
    policy: TokenDropConfig,
    ep_group: dist.ProcessGroup | None = None,
    ep_size: int | None = None,
    max_num_tokens: int | None = None,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Prepare the source quota and EP gate before selecting local routes."""
    buckets, valid, counts = prepare_capacity_routes(
        scores, expert_ids, num_experts=num_experts, token_mask=token_mask
    )
    ep_size = ep_group.size() if ep_group is not None else (ep_size or 1)
    capacity = policy.source_capacity(
        num_tokens=scores.shape[0],
        top_k=scores.shape[1],
        num_experts=num_experts,
        ep_size=ep_size,
        max_num_tokens=max_num_tokens,
    )
    drop_allowed: bool | torch.Tensor = True
    if policy.drop_by_group_capacity:
        # Match Foundry: reduce loads, but keep this source's capacity. Empty
        # sources also enter the collective before either path can return.
        drop_allowed = capacity_group_overloaded(
            counts[:num_experts],
            ep_size=ep_size,
            budget=capacity * num_experts,
            ep_group=ep_group,
        )
    return select_capacity_routes(
        scores,
        buckets,
        valid,
        counts,
        capacity=capacity,
        drop_allowed=drop_allowed,
        branchless_capacity_drop=policy.branchless_capacity_drop,
    )


@torch.no_grad()
def select_capacity_routes(
    scores: torch.Tensor,
    buckets: torch.Tensor,
    valid: torch.Tensor,
    counts: torch.Tensor,
    *,
    capacity: int,
    drop_allowed: bool | torch.Tensor,
    branchless_capacity_drop: bool,
) -> torch.Tensor:
    """Select prepared routes using an explicit quota and drop predicate."""
    num_experts = counts.numel() - 1
    weights = scores.detach().reshape(-1)
    needs_drop = (counts[:num_experts] > capacity).any() & drop_allowed

    if branchless_capacity_drop:
        num_routes = weights.numel()
        if num_routes == 0 or capacity >= num_routes:
            return valid.view_as(scores)
        if weights.is_cuda and weights.dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            from torchtitan.ops.token_drop import MAX_RADIX_ROUTES, capacity_mask

            if num_routes <= MAX_RADIX_ROUTES:
                return capacity_mask(
                    weights, buckets, valid, counts, needs_drop, capacity
                ).view_as(scores)
        keep = _branchless_capacity_mask(weights, buckets, valid, counts, capacity)
        keep = torch.where(needs_drop, keep, valid)
    elif torch.compiler.is_compiling():
        keep = _conditional_capacity_mask(
            scores, buckets, valid, needs_drop, num_experts, capacity
        )
    elif needs_drop:
        keep = _sorted_capacity_mask(
            scores, buckets, valid, num_experts=num_experts, capacity=capacity
        )
    else:
        keep = valid
    return keep.view_as(scores)
