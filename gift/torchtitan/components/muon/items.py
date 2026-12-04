"""Lowering from parameters to Muon *items*.

An **item** is one matrix that Newton-Schulz orthogonalizes on its own. This module
turns a parameter's FQN and logical shape into the list of items it contributes,
which is the abstraction that replaces llm-foundry's flat super-tensor metadata: in
torchtitan every parameter is its own tensor with a known logical shape, so the item
decomposition is a pure function of ``(fqn, shape, config)``.

Three item kinds, per the design doc:

- **head-split blocks** for attention projections (rows for q/k/v-style projections,
  columns for the output projection),
- **per-expert** matrices for 3-D MoE expert stacks,
- **whole-matrix** for everything else that Muon touches (MLP, MLA latent
  down-projections).

Items are pure index descriptions -- a tuple of slices into the *logical* parameter.
Nothing here knows about sharding; mapping an item's logical range onto the ranks that
hold it is the routing layer's job (the design document).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from torchtitan.protocols.optim import OptimParamSpec, MatrixSplitOptions

if TYPE_CHECKING:
    from torchtitan.components.muon.contract import OptimPlan

__all__ = [
    "NS_ITERS",
    "HeadSplitSpec",
    "ItemSpec",
    "LogicalSource",
    "MuonSelection",
    "DEFAULT_ROUTER_PATTERNS",
    "derive_head_split_specs",
    "lower_param",
    "ns_cost",
]

# Newton-Schulz iteration count, used only for the cost model that balances residents.
NS_ITERS = 5

# FQN substrings that force AdamW regardless of shape. Mirrors llm-foundry's
# EXCLUSIVE_SUBSTRINGS. "_gate"/"router" catch the MoE router without touching a dense
# MLP's gate_proj. Overridable through the optimizer config.
DEFAULT_ADAMW_PATTERNS: tuple[str, ...] = (
    r"norm",
    r"bias",
    # Linear-attention gating. Constant-RMS isotropic Muon kicks on the delta rule's
    # stability knob can walk a head's beta to the boundary (beta -> 2), where the
    # recurrent state grows exponentially in sequence length within a single forward.
    # ba_proj is a 2-D Linear weight (models/common/attention/linear/gdn.py), so the
    # shape rule alone does not exclude it.
    r"ba_proj",
    r"A_log",
    r"\bembed",
    r"tok_embeddings",
    r"output\.weight$",
    r"lm_head",
    r"router",
    r"\.gate\.",
)

# FQN substrings marking a 3-D stack whose leading dim is the expert dim.
DEFAULT_EXPERT_PATTERNS: tuple[str, ...] = (r"experts",)

# MoE router gate weights whose Frobenius norm can be pinned after each step. These are
# AdamW parameters -- the router is in DEFAULT_ADAMW_PATTERNS -- but the projection is
# optimizer-agnostic, so it is applied to whatever matches.
DEFAULT_ROUTER_PATTERNS: tuple[str, ...] = (
    r"router\.gate\.weight$",
    r"\.gate\.weight$",
)


def _module_leaf(fqn: str) -> str:
    """Leaf module name owning this parameter: ``layers.0.attention.wq.weight`` -> ``wq``."""
    parts = fqn.split(".")
    if len(parts) >= 2 and parts[-1] in ("weight", "bias"):
        return parts[-2]
    return parts[-1]


def ns_cost(rows: int, cols: int) -> int:
    """Cost model for one Newton-Schulz run on a ``(rows, cols)`` matrix.

    Each iteration is two ``s^2 * l`` matmuls (the gram ``X X^T`` and the combine
    ``B X``) plus one ``s^3`` matmul (``A @ A`` inside the polynomial), where
    ``s, l = sorted((rows, cols))``. Only the *ratio between items* matters, since this
    exists to balance resident assignment -- but the ratio is what the ``s^3`` term
    changes: dropping it (the earlier ``s^2 * l`` form) understates a square matrix by
    3x relative to a tall one, which misranks exactly the matrices that dominate a
    dense MLP against the head-split blocks around them.

    Matches upstream torchtitan's ``_estimate_muon_compute_cost``
    (``distributed/flex_shard/dist_muon.py``), which arrived at the same scheme
    independently; see docs/muon_design.md under Distributed execution.
    """
    short, long = sorted((rows, cols))
    return NS_ITERS * short * short * (2 * long + short)


@dataclass(frozen=True)
class HeadSplitSpec:
    """How one parameter's matrix is cut into per-head blocks.

    ``num_blocks``  number of head blocks before grouping.
    ``dim``         0 when heads run along rows (q/k/v-style), 1 when along columns
                    (output projections, whose heads concatenate on the input dim).
    ``sub_splits``  optional sizes that further cut *each* block along ``dim``. Used
                    for MLA's fused ``wkv_b``, where one head block holds that head's
                    nope-K rows followed by its V rows and the two must not be coupled
                    through a single polar factor (the design document).
    """

    num_blocks: int
    dim: int = 0
    sub_splits: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {self.num_blocks}")
        if self.dim not in (0, 1):
            raise ValueError(f"dim must be 0 or 1, got {self.dim}")


@dataclass(frozen=True)
class LogicalSource:
    """A parameter rectangle placed within one assembled logical matrix.

    ``slices`` contains explicit parameter-space bounds, including any leading
    singleton batch dimensions. ``matrix_ranges`` addresses the resulting 2-D matrix.
    """

    param_idx: int
    slices: tuple[slice, ...]
    matrix_ranges: tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True)
class ItemSpec:
    """One matrix to orthogonalize, described as a slice of its parameter."""

    fqn: str
    param_idx: int
    # Slices into the LOGICAL parameter, one per dim. Indexing the parameter with
    # these and squeezing leading singleton dims yields the 2-D block.
    slices: tuple[slice, ...]
    # The 2-D shape Newton-Schulz sees.
    block_shape: tuple[int, int]
    # Expert index for 3-D stacks, else None. Kept for diagnostics and for the
    # per-expert NorMuon buffer offset.
    expert_idx: int | None = None
    # Stable within a param; assigned globally by the caller.
    item_id: int = -1
    # Empty for ordinary slices; multi-piece matrices address their storage here.
    sources: tuple[LogicalSource, ...] = ()

    @property
    def cost(self) -> int:
        return ns_cost(*self.block_shape)

    @property
    def numel(self) -> int:
        return self.block_shape[0] * self.block_shape[1]


@dataclass
class MuonSelection:
    """Which parameters Muon owns, and how each decomposes.

    ``adamw_patterns`` wins over everything: a matching FQN goes to AdamW whatever its
    shape. Anything that is not 2-D and not a recognized expert stack also goes to
    AdamW, since Newton-Schulz is only defined for matrices.
    """

    adamw_patterns: Sequence[str] = DEFAULT_ADAMW_PATTERNS
    expert_patterns: Sequence[str] = DEFAULT_EXPERT_PATTERNS
    router_patterns: Sequence[str] = DEFAULT_ROUTER_PATTERNS
    head_split_specs: dict[str, HeadSplitSpec] = field(default_factory=dict)
    head_split_group_size: int = 1
    # None disables head split entirely; every matrix is orthogonalized whole.
    head_split_grouping: str | None = None

    _adamw_re: list[re.Pattern] = field(init=False, repr=False)
    _expert_re: list[re.Pattern] = field(init=False, repr=False)
    _router_re: list[re.Pattern] = field(init=False, repr=False)
    _spec_order: list[tuple[str, HeadSplitSpec]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.head_split_grouping not in (None, "adjacent"):
            # 'interval' is a static permutation of exchangeable heads, so it is
            # statistically identical to 'adjacent' except under GQA; 'random'
            # invalidates NorMuon's per-block second moments, whose slots are
            # statistics over that block's current members.
            raise NotImplementedError(
                f"head_split_grouping={self.head_split_grouping!r} is not implemented; "
                "use None or 'adjacent'"
            )
        if self.head_split_group_size < 1:
            raise ValueError(
                f"head_split_group_size must be >= 1, got {self.head_split_group_size}"
            )
        self._adamw_re = [re.compile(p) for p in self.adamw_patterns]
        self._expert_re = [re.compile(p) for p in self.expert_patterns]
        self._router_re = [re.compile(p) for p in self.router_patterns]
        # Longest key first so the most specific rule wins, as in llm-foundry.
        self._spec_order = sorted(
            self.head_split_specs.items(), key=lambda kv: len(kv[0]), reverse=True
        )

    def is_adamw(self, fqn: str, shape: Sequence[int]) -> bool:
        if any(r.search(fqn) for r in self._adamw_re):
            return True
        if len(shape) == 2:
            return False
        if (
            len(shape) == 3 or self.is_fused_expert_stack(fqn, shape)
        ) and self.is_expert_stack(fqn):
            return False
        return True

    def is_fused_expert_stack(self, fqn: str, shape: Sequence[int]) -> bool:
        """Main's fused gate/up weights retain two independent matrices per expert."""
        return (
            self.is_expert_stack(fqn)
            and _module_leaf(fqn) == "w13_E2FD"
            and len(shape) == 4
            and shape[1] == 2
        )

    def is_expert_stack(self, fqn: str) -> bool:
        return any(r.search(fqn) for r in self._expert_re)

    def is_router_weight(self, fqn: str) -> bool:
        return any(r.search(fqn) for r in self._router_re)

    def head_split_for(self, fqn: str) -> HeadSplitSpec | None:
        """Spec for this parameter, matched on its owning module's leaf name.

        Matching is exact on the leaf rather than a substring search over the whole
        FQN, because the MLA names nest: ``"wq" in "wq_a"`` is true, and ``wq_a`` is a
        latent down-projection that must *not* be head-split. A substring rule would
        silently give it ``wq``'s spec and cut a matrix that has no head structure.
        """
        if self.head_split_grouping is None:
            return None
        leaf = _module_leaf(fqn)
        for key, spec in self._spec_order:
            if key == leaf:
                return spec
        return None


def _grouped_block_count(spec: HeadSplitSpec, group_size: int) -> int:
    if spec.num_blocks % group_size:
        raise ValueError(
            f"num_blocks={spec.num_blocks} is not divisible by "
            f"head_split_group_size={group_size}"
        )
    return spec.num_blocks // group_size


def _split_sizes(spec: HeadSplitSpec, group_size: int, dim_len: int) -> list[int]:
    """Sizes of the consecutive segments this spec cuts ``dim_len`` into.

    Each grouped head block contributes either one segment, or -- when ``sub_splits``
    is set -- one segment per sub-split, repeated ``group_size`` times so that the
    K and V halves of every head inside the group stay separate items.
    """
    n_groups = _grouped_block_count(spec, group_size)
    if dim_len % spec.num_blocks:
        raise ValueError(
            f"dim length {dim_len} is not divisible by {spec.num_blocks} head blocks"
        )
    per_head = dim_len // spec.num_blocks

    if not spec.sub_splits:
        return [per_head * group_size] * n_groups

    if group_size > 1:
        # The sub-split halves of one head are adjacent, so a group of g heads is
        # K0 V0 K1 V1 ... -- grouping the K parts would need a gather, not a slice.
        raise NotImplementedError(
            "head_split_group_size > 1 with sub_splits (MLA wkv_b) is not supported: "
            "grouped K blocks are not contiguous in the parameter"
        )
    if sum(spec.sub_splits) != per_head:
        raise ValueError(
            f"sub_splits {spec.sub_splits} sum to {sum(spec.sub_splits)}, expected the "
            f"per-head extent {per_head}"
        )
    # Grouping does not merge across a sub-split boundary: the point of the sub-split
    # is that those halves are different objects (K vs V), so they stay apart even when
    # adjacent heads are grouped.
    return [s for _ in range(spec.num_blocks) for s in spec.sub_splits]


def _segments(sizes: Iterable[int]) -> list[tuple[int, int]]:
    out, off = [], 0
    for s in sizes:
        out.append((off, off + s))
        off += s
    return out


def lower_param(
    fqn: str,
    shape: Sequence[int],
    param_idx: int,
    selection: MuonSelection | OptimPlan,
) -> list[ItemSpec]:
    """Items contributed by one parameter. Empty when Muon does not own it."""
    if not isinstance(selection, MuonSelection):
        return selection.lower_param(fqn, shape, param_idx)
    shape = tuple(shape)
    if selection.is_adamw(fqn, shape):
        return []

    if selection.is_fused_expert_stack(fqn, shape):
        n_experts, _, rows, cols = shape
        return [
            ItemSpec(
                fqn=fqn,
                param_idx=param_idx,
                slices=(
                    slice(e, e + 1),
                    slice(part, part + 1),
                    slice(0, rows),
                    slice(0, cols),
                ),
                block_shape=(rows, cols),
                expert_idx=e,
            )
            for e in range(n_experts)
            for part in range(2)
        ]

    if len(shape) == 3:
        # Expert stack (E, a, b): one item per expert, each the full inner matrix.
        n_experts, rows, cols = shape
        return [
            ItemSpec(
                fqn=fqn,
                param_idx=param_idx,
                slices=(slice(e, e + 1), slice(0, rows), slice(0, cols)),
                block_shape=(rows, cols),
                expert_idx=e,
            )
            for e in range(n_experts)
        ]

    rows, cols = shape
    spec = selection.head_split_for(fqn)
    if spec is None:
        return [
            ItemSpec(
                fqn=fqn,
                param_idx=param_idx,
                slices=(slice(0, rows), slice(0, cols)),
                block_shape=(rows, cols),
            )
        ]

    dim_len = shape[spec.dim]
    sizes = _split_sizes(spec, selection.head_split_group_size, dim_len)
    if len(sizes) <= 1:
        # A single block is just the unsplit matrix; keep it on the plain 2-D path.
        return [
            ItemSpec(
                fqn=fqn,
                param_idx=param_idx,
                slices=(slice(0, rows), slice(0, cols)),
                block_shape=(rows, cols),
            )
        ]

    items: list[ItemSpec] = []
    for lo, hi in _segments(sizes):
        if spec.dim == 0:
            slices = (slice(lo, hi), slice(0, cols))
            block = (hi - lo, cols)
        else:
            slices = (slice(0, rows), slice(lo, hi))
            block = (rows, hi - lo)
        items.append(
            ItemSpec(fqn=fqn, param_idx=param_idx, slices=slices, block_shape=block)
        )
    return items


def lower_declared_param(
    fqn: str,
    shape: Sequence[int],
    param_idx: int,
    policy: OptimParamSpec,
    options: MatrixSplitOptions,
) -> list[ItemSpec]:
    """Lower an explicit module policy without name or shape classification."""
    from itertools import product

    if policy.kind == "adam":
        return []
    shape = tuple(shape)
    split = policy.split
    batch_ndim = split.batch_ndim if split else 0
    if len(shape) != batch_ndim + 2 or any(size < 1 for size in shape):
        raise ValueError(
            f"{fqn}: shape {shape} must have two matrix dimensions after "
            f"{batch_ndim} leading batch dimensions"
        )
    rows, cols = shape[-2:]
    dim = split.dim if split else 0
    sizes = (
        _split_sizes(
            HeadSplitSpec(split.num_blocks, dim, split.sub_splits),
            split.group_size,
            (rows, cols)[dim],
        )
        if split
        else [(rows, cols)[dim]]
    )
    items = []
    for batch_coords in product(*(range(size) for size in shape[:batch_ndim])):
        for lo, hi in _segments(sizes):
            matrix_slices = (
                (slice(lo, hi), slice(0, cols))
                if dim == 0
                else (slice(0, rows), slice(lo, hi))
            )
            items.append(
                ItemSpec(
                    fqn=fqn,
                    param_idx=param_idx,
                    slices=tuple(slice(index, index + 1) for index in batch_coords)
                    + matrix_slices,
                    block_shape=(hi - lo, cols) if dim == 0 else (rows, hi - lo),
                    expert_idx=batch_coords[0] if batch_coords else None,
                )
            )
    return items


# --------------------------------------------------------------------------- #
# head-split spec derivation
# --------------------------------------------------------------------------- #
# torchtitan attention parameter leaf names. These are NOT llm-foundry's names --
# llm-foundry's helper covers MLA under uq_proj/uk_proj/uv_proj/kr_proj, which do not
# exist here -- so the mapping is written rather than ported.
#
# Row-split (heads along rows):
#   wq      dense / MLA without q-LoRA, out = n_heads * qk_head_dim
#   wq_b    MLA query up-projection, same row structure
#   wk, wv  GQA key/value, n_kv_heads blocks
#   wkv_b   MLA kv up-projection: per head [nope-K rows | V rows], sub-split
# Column-split (heads along the input dim):
#   wo      out projection, in = n_heads * v_head_dim
#
# Deliberately absent:
#   wq_a, wkv_a   low-rank latent down-projections, no head structure at all
#   wqkv          FusedQKVLinear interleaves per KV group as
#                 [q_0..q_{heads_per_kv-1}, k, v] with r_dim = heads_per_kv + 2, so a
#                 uniform per-head split is only well defined for some head configs.
#                 Requires an explicit spec, following llm-foundry's precedent for
#                 LlamaPackedAttention.


def derive_head_split_specs(
    *,
    n_heads: int,
    n_kv_heads: int | None = None,
    qk_nope_head_dim: int | None = None,
    v_head_dim: int | None = None,
    split_kv_up_projection: bool = True,
    include_output_projection: bool = True,
) -> dict[str, HeadSplitSpec]:
    """Build the FQN-substring -> spec map for a torchtitan attention block.

    ``include_output_projection`` gates ``wo``, the one projection whose heads run
    along columns. Splitting it is a described technique and it is usually the
    worst-conditioned attention matrix under full-matrix Muon, but the published
    recommendations cover only the input-side projections and at least one report saw
    higher loss with it split -- so it stays separately ablatable, as in llm-foundry.

    ``split_kv_up_projection`` controls MLA's ``wkv_b``. When True (the default) each
    head yields two items, cut at the ``qk_nope_head_dim`` / ``v_head_dim`` boundary.
    That reproduces llm-foundry's semantics, where the MLA key and value
    up-projections are separate parameters and were therefore never coupled.
    """
    if n_heads < 1:
        raise ValueError(f"n_heads must be >= 1, got {n_heads}")
    kv_heads = n_kv_heads or n_heads

    specs: dict[str, HeadSplitSpec] = {
        "wq": HeadSplitSpec(n_heads, dim=0),
        "wq_b": HeadSplitSpec(n_heads, dim=0),
        "wk": HeadSplitSpec(kv_heads, dim=0),
        "wv": HeadSplitSpec(kv_heads, dim=0),
    }

    if qk_nope_head_dim is not None and v_head_dim is not None:
        sub = (qk_nope_head_dim, v_head_dim) if split_kv_up_projection else ()
        specs["wkv_b"] = HeadSplitSpec(n_heads, dim=0, sub_splits=sub)

    if include_output_projection:
        specs["wo"] = HeadSplitSpec(n_heads, dim=1)

    return specs


def head_split_signature(selection: MuonSelection | OptimPlan) -> str:
    """Stable description of the head-split configuration.

    Stored alongside the optimizer state so that a resume whose head-split config has
    changed fails loudly: the NorMuon second-moment buffers are per-block statistics,
    so changing block membership silently changes what every slot means; see the
    checkpoint contract.
    """
    if not isinstance(selection, MuonSelection):
        return selection.signature
    parts = [
        f"grouping={selection.head_split_grouping}",
        f"group_size={selection.head_split_group_size}",
    ]
    for key, spec in sorted(selection.head_split_specs.items()):
        parts.append(f"{key}:{spec.num_blocks}:{spec.dim}:{spec.sub_splits}")
    return "|".join(parts)
