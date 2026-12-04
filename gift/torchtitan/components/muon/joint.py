"""Resolved joint matrices for module-owned Muon declarations."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
import math

from torchtitan.components.muon.items import ItemSpec, LogicalSource


@dataclass(frozen=True)
class JointPiece:
    param_idx: int
    slices: tuple[slice, ...] = ()


@dataclass(frozen=True)
class JointMatrix:
    name: str
    pieces: tuple[JointPiece, ...]
    dim: int = 0


def lower_joint_matrices(
    specs: Sequence[JointMatrix],
    shapes: Sequence[tuple[int, ...]],
    names: Sequence[str],
    *,
    item_id_start: int = 0,
) -> list[ItemSpec]:
    """Describe joint matrices with the same logical items used by resident routing.

    The first source owns scalar hyperparameters and optimizer state. Sources may
    otherwise span distinct parameters and sharding layouts; their coordinates
    remain in parameter space until the routing layer intersects rank slabs.
    """
    validate_joint_matrices(specs, shapes, names)
    if type(item_id_start) is not int or item_id_start < 0:
        raise ValueError("Joint item IDs must start at a nonnegative integer")
    items: list[ItemSpec] = []
    for matrix in specs:
        offset = 0
        sources = []
        block_shape = [0, 0]
        for piece in matrix.pieces:
            shape = shapes[piece.param_idx]
            selections = piece.slices or (slice(None),) * len(shape)
            selections = tuple(
                slice(
                    0 if selection.start is None else selection.start,
                    size if selection.stop is None else selection.stop,
                )
                for selection, size in zip(selections, shape)
            )
            rows, cols = tuple(
                selection.stop - selection.start for selection in selections[-2:]
            )
            ranges = [(0, rows), (0, cols)]
            extent = (rows, cols)[matrix.dim]
            ranges[matrix.dim] = (offset, offset + extent)
            sources.append(
                LogicalSource(piece.param_idx, selections, (ranges[0], ranges[1]))
            )
            offset += extent
            block_shape[matrix.dim] = offset
            block_shape[1 - matrix.dim] = (rows, cols)[1 - matrix.dim]
        items.append(
            ItemSpec(
                fqn=matrix.name,
                param_idx=matrix.pieces[0].param_idx,
                slices=(),
                block_shape=(block_shape[0], block_shape[1]),
                item_id=item_id_start + len(items),
                sources=tuple(sources),
            )
        )
    return items


def validate_joint_matrices(
    specs: Sequence[JointMatrix],
    shapes: Sequence[tuple[int, ...]],
    names: Sequence[str],
) -> None:
    """Validate reversible joint assembly using logical shapes, without torch.

    Every referenced parameter must be partitioned exactly by nonoverlapping,
    contiguous pieces. Leading singleton axes may describe individual experts.
    """
    if len(shapes) != len(names):
        raise ValueError("Joint validation requires one name per parameter shape")
    ranges_by_param: dict[int, list[tuple[tuple[int, int], ...]]] = {}
    matrix_names = set()
    for matrix in specs:
        if not isinstance(matrix, JointMatrix):
            raise ValueError("Joint specifications must be JointMatrix instances")
        if not isinstance(matrix.name, str) or not matrix.name:
            raise ValueError("Joint matrices require nonempty names")
        if matrix.name in matrix_names:
            raise ValueError(f"Duplicate joint matrix name {matrix.name!r}")
        matrix_names.add(matrix.name)
        if not matrix.pieces or type(matrix.dim) is not int or matrix.dim not in (0, 1):
            raise ValueError("Joint Muon matrices require pieces and dim 0 or 1")
        piece_shapes = []
        for piece in matrix.pieces:
            if (
                not isinstance(piece, JointPiece)
                or type(piece.param_idx) is not int
                or not 0 <= piece.param_idx < len(shapes)
            ):
                raise ValueError(
                    "Joint Muon piece references an invalid parameter index"
                )
            name = names[piece.param_idx]
            shape = shapes[piece.param_idx]
            slices = piece.slices or tuple(slice(0, size) for size in shape)
            if len(slices) != len(shape):
                raise ValueError(
                    f"{name}: joint slice rank differs from parameter rank"
                )
            bounds = []
            for selection, size in zip(slices, shape):
                if not isinstance(selection, slice):
                    raise ValueError(f"{name}: joint slices must use contiguous ranges")
                lo = 0 if selection.start is None else selection.start
                hi = size if selection.stop is None else selection.stop
                if (
                    type(lo) is not int
                    or type(hi) is not int
                    or selection.step not in (None, 1)
                    or not 0 <= lo < hi <= size
                ):
                    raise ValueError(
                        f"{name}: joint slices must be nonempty in-bounds contiguous ranges"
                    )
                bounds.append((lo, hi))
            ranges_by_param.setdefault(piece.param_idx, []).append(tuple(bounds))
            extents = tuple(hi - lo for lo, hi in bounds)
            while len(extents) > 2 and extents[0] == 1:
                extents = extents[1:]
            if len(extents) != 2:
                raise ValueError(f"{name}: joint source must resolve to a matrix")
            piece_shapes.append(extents)
        if len({shape[1 - matrix.dim] for shape in piece_shapes}) != 1:
            raise ValueError(
                f"{matrix.name}: joint source shapes cannot concatenate on dim {matrix.dim}"
            )
    for idx, ranges in ranges_by_param.items():
        for left, right in combinations(ranges, 2):
            if all(max(a, c) < min(b, d) for (a, b), (c, d) in zip(left, right)):
                raise ValueError(f"{names[idx]}: overlapping joint source pieces")
        if sum(
            math.prod(hi - lo for lo, hi in bounds) for bounds in ranges
        ) != math.prod(shapes[idx]):
            raise ValueError(
                f"{names[idx]}: joint pieces must cover the entire parameter"
            )
