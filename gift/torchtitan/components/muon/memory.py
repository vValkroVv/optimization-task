"""Peak-memory model for the matrix-resident Muon step.

Why a model rather than a measurement: the resident scheme puts a **whole** matrix on
**one** rank. The balancer equalizes Newton-Schulz *cost*, not bytes, so the rank that
gets the largest matrix is not the rank the cost balance is worried about. At a size
where that matters there is usually no spare GPU time to discover it -- an OOM on step
one of a run that cannot be repeated is the expensive failure, and it is entirely
predictable from integers available at construction.

Everything here is torch-free arithmetic over the same ``ItemSpec`` / ``WaveTable``
objects the step uses, so the numbers can be produced offline from a config, and the
same function logs the live figure at init.

The transient estimate is an **upper bound within a copy or two**, not an exact
allocator trace: it counts the buffers the code names, plus the temporaries
``orthogonalize`` is known to materialize (the scaled input, the ``math_dtype`` cast,
its ``contiguous`` copy, and the cast back). Caching allocators reuse blocks, so the
observed peak is typically below this. Treat it as a headroom check, not a promise.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable, Sequence

from torchtitan.components.muon.items import ItemSpec
from torchtitan.components.muon.routing import WaveTable

__all__ = ["MuonMemoryEstimate", "estimate_rank_memory", "format_estimate"]

# Newton-Schulz body dtype, mirroring ortho.SAFE_ORTHO_DTYPE without importing torch.
_MATH_ITEMSIZE = 2


@dataclass(frozen=True)
class MuonMemoryEstimate:
    """Bytes on one rank. ``peak`` is what has to fit."""

    persistent_state: int
    """Momentum (+ NorMuon shadow) over the parameter shards this rank owns."""

    resident_normuon: int
    """Live NorMuon second moments for the items this rank is resident for."""

    wave_buffers: int
    """Current wave's buffers plus the prefetched next wave's forward buffers."""

    resident_workspace: int
    """Peak over (wave, shape group) of assembly + Newton-Schulz temporaries."""

    largest_item_bytes: int
    """The single biggest matrix this rank must hold whole. The tail that bites."""

    largest_item_fqn: str = ""

    combined_buffers: int = 0
    """Local Nesterov buffers retained together until all routed waves finish."""

    @property
    def transient(self) -> int:
        return self.combined_buffers + self.wave_buffers + self.resident_workspace

    @property
    def peak(self) -> int:
        return self.persistent_state + self.resident_normuon + self.transient


def _ns_workspace_bytes(
    n: int,
    rows: int,
    cols: int,
    state_itemsize: int,
    math_itemsize: int = _MATH_ITEMSIZE,
) -> int:
    """Temporaries ``orthogonalize`` holds for an ``(n, rows, cols)`` batch.

    It transposes so the short side leads, then keeps ``X`` and ``C`` of the iterate
    shape and ``A``/``B`` of the square gram shape, all in ``math_dtype``. The fp32
    scaled input and the ``contiguous`` copy of ``X`` are alive across the cast.
    """
    r, c = min(rows, cols), max(rows, cols)
    iterate = n * r * c
    gram = n * r * r
    # G*scale (state dtype) + X + X.contiguous() + C (math dtype) + A + B (math dtype)
    loop_peak = iterate * state_itemsize + 3 * iterate * math_itemsize
    loop_peak += 2 * gram * math_itemsize
    # At the end the math-dtype result and its state-dtype copy coexist.
    cast_peak = iterate * (math_itemsize + state_itemsize)
    # FP16 normalization briefly holds its FP32 result, FP16 scaled input,
    # and the promoted FP32 fallback. Item size alone cannot distinguish
    # FP16 from BF16, so use the conservative FP16 bound for both.
    normalization_peak = iterate * (10 if state_itemsize == 2 else 2 * state_itemsize)
    return max(loop_peak, cast_peak, normalization_peak)


def _normuon_numel(block: tuple[int, int], row_only: bool) -> int:
    h, w = block
    return h if (row_only or h >= w) else w


def estimate_rank_memory(
    tables: Sequence[WaveTable],
    *,
    local_numels: Iterable[int],
    state_itemsize: int = 4,
    wire_itemsize: int = 4,
    math_itemsize: int = _MATH_ITEMSIZE,
    use_normuon: bool = False,
    normuon_row_only: bool = False,
    normuon_shadow_numel: int | None = None,
) -> MuonMemoryEstimate:
    """Model one rank's Muon footprint.

    ``local_numels`` is the element count of each Muon parameter's **local shard** on
    this rank -- what the momentum costs. ``tables`` is this rank's wave tables, which
    carry both its share of the traffic and the items it is resident for.
    ``normuon_shadow_numel`` is the full replicated reduced-shape state over all
    logical matrices, including those resident on other ranks; it is required
    with NorMuon. It must not be approximated from local parameter shard sizes.
    """
    numels = list(local_numels)
    if use_normuon and normuon_shadow_numel is None:
        raise ValueError(
            "NorMuon memory estimates require the full replicated shadow size"
        )
    if normuon_shadow_numel is not None and (
        type(normuon_shadow_numel) is not int or normuon_shadow_numel < 0
    ):
        raise ValueError("normuon_shadow_numel must be a nonnegative integer")
    persistent = sum(numels) * state_itemsize
    if use_normuon:
        assert normuon_shadow_numel is not None
        persistent += normuon_shadow_numel * state_itemsize

    resident_normuon = 0
    if use_normuon:
        for table in tables:
            for item in table.my_items:
                resident_normuon += (
                    _normuon_numel(item.block_shape, normuon_row_only) * state_itemsize
                )

    wave_buffers = 0
    workspace = 0
    largest_bytes, largest_fqn = 0, ""
    for wave, table in enumerate(tables):
        next_forward = 0
        if wave + 1 < len(tables):
            next_table = tables[wave + 1]
            next_forward = next_table.fwd_send_total + next_table.fwd_recv_total
        wave_buffers = max(
            wave_buffers,
            (
                table.fwd_send_total
                + table.fwd_recv_total
                + table.rev_send_total
                + table.rev_recv_total
                + table.local_reverse_total
                + next_forward
            )
            * wire_itemsize,
        )
        groups: dict[tuple[int, int], int] = {}
        for item in table.my_items:
            groups[item.block_shape] = groups.get(item.block_shape, 0) + 1
            item_bytes = item.block_shape[0] * item.block_shape[1] * state_itemsize
            if item_bytes > largest_bytes:
                largest_bytes, largest_fqn = item_bytes, item.fqn
        for (rows, cols), n in groups.items():
            assemble = n * rows * cols * state_itemsize
            workspace = max(
                workspace,
                assemble
                + _ns_workspace_bytes(n, rows, cols, state_itemsize, math_itemsize),
            )

    return MuonMemoryEstimate(
        persistent_state=persistent,
        resident_normuon=resident_normuon,
        wave_buffers=wave_buffers,
        resident_workspace=workspace,
        largest_item_bytes=largest_bytes,
        largest_item_fqn=largest_fqn,
        combined_buffers=sum(numels) * state_itemsize,
    )


def estimate_reference_memory(
    items: Sequence[ItemSpec], *, state_itemsize: int = 4
) -> int:
    """Peak transient bytes of the *reference* path, which every rank pays.

    It materializes each parameter whole (``full_tensor``) and orthogonalizes it
    locally, so its footprint is world-independent and is the thing routing exists to
    avoid. Useful as the baseline the routed number is quoted against.
    """
    if not items:
        return 0
    # The reference path walks one parameter at a time and batches only *that*
    # parameter's items, so the peak is per parameter, not across the whole model.
    per_param: dict[int, list[ItemSpec]] = {}
    for item in items:
        per_param.setdefault(item.param_idx, []).append(item)

    worst = 0
    for param_items in per_param.values():
        numel = sum(i.block_shape[0] * i.block_shape[1] for i in param_items)
        groups: dict[tuple[int, int], int] = {}
        for item in param_items:
            groups[item.block_shape] = groups.get(item.block_shape, 0) + 1
        worst_group = max(
            n * rows * cols * state_itemsize
            + _ns_workspace_bytes(n, rows, cols, state_itemsize)
            for (rows, cols), n in groups.items()
        )
        # combined + full + update_full for the parameter, plus its biggest group.
        worst = max(worst, 3 * numel * state_itemsize + worst_group)
    return worst


def _gib(n: int) -> str:
    return f"{n / (1 << 30):.3f} GiB"


def format_estimate(est: MuonMemoryEstimate) -> str:
    parts = [
        f"peak {_gib(est.peak)}",
        f"state {_gib(est.persistent_state)}",
        f"a2a buffers {_gib(est.wave_buffers)}",
        f"nesterov buffers {_gib(est.combined_buffers)}",
        f"resident workspace {_gib(est.resident_workspace)}",
    ]
    if est.resident_normuon:
        parts.append(f"normuon {_gib(est.resident_normuon)}")
    if est.largest_item_fqn:
        parts.append(
            f"largest resident item {_gib(est.largest_item_bytes)} "
            f"({est.largest_item_fqn})"
        )
    return "; ".join(parts)
