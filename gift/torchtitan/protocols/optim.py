"""Module-owned parameter classification and logical matrix declarations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Literal


def _validate_path(path: str, description: str) -> None:
    if (
        not isinstance(path, str)
        or not path
        or any(not part for part in path.split("."))
    ):
        raise ValueError(f"Invalid optimizer specification {description} {path!r}")


@dataclass(frozen=True)
class MatrixSplitOptions:
    head_split_grouping: str | None = None
    head_split_group_size: int = 1
    head_split_output_projection: bool = True
    split_kv_up_projection: bool = True

    def __post_init__(self) -> None:
        if (
            type(self.head_split_output_projection) is not bool
            or type(self.split_kv_up_projection) is not bool
        ):
            raise ValueError("Matrix split option flags must be booleans")
        if self.head_split_grouping not in (None, "adjacent"):
            raise ValueError("head_split_grouping must be None or 'adjacent'")
        if (
            type(self.head_split_group_size) is not int
            or self.head_split_group_size < 1
        ):
            raise ValueError("head_split_group_size must be positive")


@dataclass(frozen=True)
class MatrixSplitSpec:
    """Independent matrix blocks, with optional leading batch dimensions.

    ``batch_ndim`` counts leading dimensions that index independent matrices;
    the remaining two dimensions form each matrix. ``dim`` selects its row or
    column dimension for further splitting. ``group_size`` joins that many
    adjacent blocks without ``sub_splits``; global attention options never change
    a literal split.
    """

    num_blocks: int = 1
    dim: int = 0
    sub_splits: tuple[int, ...] = ()
    batch_ndim: int = 0
    group_size: int = 1

    def __post_init__(self) -> None:
        if (
            type(self.num_blocks) is not int
            or self.num_blocks < 1
            or type(self.dim) is not int
            or self.dim not in (0, 1)
        ):
            raise ValueError("Matrix splits require positive num_blocks and dim 0 or 1")
        if (
            type(self.group_size) is not int
            or self.group_size < 1
            or self.num_blocks % self.group_size
        ):
            raise ValueError("group_size must be positive and divide num_blocks")
        if (
            type(self.batch_ndim) is not int
            or self.batch_ndim < 0
            or not isinstance(self.sub_splits, tuple)
            or any(type(size) is not int or size < 1 for size in self.sub_splits)
        ):
            raise ValueError("batch_ndim must be nonnegative and sub_splits positive")
        if self.sub_splits and self.group_size != 1:
            raise ValueError("sub_splits require group_size=1")


@dataclass(frozen=True)
class OptimParamSpec:
    """A parameter policy, or a uniform unsplit policy for a module subtree."""

    path: str
    kind: Literal["muon", "adam", "adamw"]
    split: MatrixSplitSpec | None = None
    router: bool = False

    def __post_init__(self) -> None:
        _validate_path(self.path, "parameter path")
        if type(self.router) is not bool:
            raise ValueError("Muon router flag must be a boolean")
        if self.kind == "adamw":
            object.__setattr__(self, "kind", "adam")
        if self.split is not None and not isinstance(self.split, MatrixSplitSpec):
            raise ValueError("Parameter splits must be MatrixSplitSpec instances")
        if self.kind not in ("muon", "adam"):
            raise ValueError(f"Unknown Muon parameter policy {self.kind!r}")
        if self.kind == "adam" and self.split is not None:
            raise ValueError("AdamW parameters cannot declare Muon splits")
        if self.router and self.kind != "adam":
            raise ValueError("Router norm projection requires an AdamW policy")


@dataclass(frozen=True)
class MatrixPieceSpec:
    path: str
    slices: tuple[slice, ...] = ()

    def __post_init__(self) -> None:
        _validate_path(self.path, "piece path")
        if not isinstance(self.slices, tuple) or any(
            not isinstance(selection, slice) for selection in self.slices
        ):
            raise ValueError("Muon pieces require an immutable tuple of slices")


@dataclass(frozen=True)
class MatrixSpec:
    name: str
    pieces: tuple[MatrixPieceSpec, ...]
    dim: int = 0

    def __post_init__(self) -> None:
        _validate_path(self.name, "matrix name")
        if not isinstance(self.pieces, tuple) or any(
            not isinstance(piece, MatrixPieceSpec) for piece in self.pieces
        ):
            raise ValueError("Matrices require a tuple of MatrixPieceSpec instances")
        if (
            not self.name
            or not self.pieces
            or type(self.dim) is not int
            or self.dim not in (0, 1)
        ):
            raise ValueError("Joint matrices require a name, pieces, and dim 0 or 1")


@dataclass(frozen=True)
class ModuleOptimSpec:
    policies: tuple[OptimParamSpec, ...] = ()
    matrices: tuple[MatrixSpec, ...] = ()
    generic: bool = False

    def extend(
        self,
        *policies: OptimParamSpec,
        matrices: tuple[MatrixSpec, ...] = (),
    ) -> "ModuleOptimSpec":
        """Append declarations without losing inherited matrices or precedence.

        This does not override existing policies: the collector still rejects
        conflicting ownership and validates complete matrix coverage.
        """
        return ModuleOptimSpec(
            policies=self.policies + policies,
            matrices=self.matrices + matrices,
            generic=self.generic,
        )

    def __post_init__(self) -> None:
        if type(self.generic) is not bool:
            raise ValueError("Muon generic flag must be a boolean")
        if not isinstance(self.policies, tuple) or any(
            not isinstance(policy, OptimParamSpec) for policy in self.policies
        ):
            raise ValueError(
                "Module policies must be a tuple of OptimParamSpec instances"
            )
        if not isinstance(self.matrices, tuple) or any(
            not isinstance(matrix, MatrixSpec) for matrix in self.matrices
        ):
            raise ValueError("Module matrices must be a tuple of MatrixSpec instances")


class IOptimSpecProvider(ABC):
    """Declare explicit parameter policies without constructing runtime objects."""

    @abstractmethod
    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        """Describe this module's parameters and explicitly owned descendants."""
        raise NotImplementedError


class DeclarativeOptimSpec(IOptimSpecProvider):
    """Build an optimizer declaration from configuration-independent tables.

    Declare parameter-relative paths in ``optim_policies`` and optional joint
    matrices in ``optim_matrices``. The ordinary collector still validates complete
    coverage, ownership, and geometry; no parameter roles are inferred. Override
    ``optim_spec`` instead when declarations depend on configuration or split options.
    """

    optim_policies: ClassVar[tuple[OptimParamSpec, ...]] = ()
    optim_matrices: ClassVar[tuple[MatrixSpec, ...]] = ()
    optim_generic: ClassVar[bool] = False

    def optim_spec(self, *, options: MatrixSplitOptions) -> ModuleOptimSpec:
        return ModuleOptimSpec(
            policies=self.optim_policies,
            matrices=self.optim_matrices,
            generic=self.optim_generic,
        )
