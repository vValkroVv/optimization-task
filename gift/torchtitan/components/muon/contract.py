"""Collect and validate module-owned Muon policies against live parameters."""

from __future__ import annotations

import hashlib
import json
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TypeVar

from torchtitan.components.muon.joint import JointMatrix, JointPiece

from torch import nn
from torch.distributed.fsdp import FSDPModule

from torchtitan.components.muon.items import (
    ItemSpec,
    MuonSelection,
    lower_declared_param,
    lower_param,
)
from torchtitan.protocols.optim import (
    IOptimSpecProvider,
    ModuleOptimSpec,
    MatrixSpec,
    OptimParamSpec,
    MatrixPieceSpec,
    MatrixSplitOptions,
)
from torchtitan.tools.parameter_names import canonical_fqn


_Matrix = TypeVar("_Matrix")


def _policy_signature(policy: OptimParamSpec, options: MatrixSplitOptions) -> str:
    """Keep legacy hashes when explicit grouping preserves the original layout."""
    split = policy.split
    split_repr = (
        "None"
        if split is None
        else f"MuonSplitSpec(num_blocks={split.num_blocks}, dim={split.dim}, "
        f"sub_splits={split.sub_splits!r}, expert_axes={split.batch_ndim})"
    )
    if split is not None:
        legacy_group_size = (
            options.head_split_group_size if split.batch_ndim == 0 else 1
        )
        if split.group_size != legacy_group_size:
            split_repr = split_repr[:-1] + f", group_size={split.group_size})"
    return (
        f"MuonParamSpec(path={policy.path!r}, "
        f"kind={('adamw' if policy.kind == 'adam' else policy.kind)!r}, "
        f"split={split_repr}, router={policy.router!r})"
    )


@dataclass(frozen=True)
class OptimPlan:
    policies: Mapping[str, OptimParamSpec]
    options: MatrixSplitOptions
    matrices: tuple[MatrixSpec, ...]
    aliases: Mapping[str, str]
    shapes: Mapping[str, tuple[int, ...]]

    joint_paths: frozenset[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "joint_paths",
            frozenset(
                piece.path for matrix in self.matrices for piece in matrix.pieces
            ),
        )

    @property
    def legacy_signature(self) -> str:
        """Original declaration hash, used only for explicit checkpoint migration."""
        payload = {
            "version": 1,
            "options": (
                "MuonSplitOptions("
                f"head_split_grouping={self.options.head_split_grouping!r}, "
                f"head_split_group_size={self.options.head_split_group_size!r}, "
                f"head_split_output_projection={self.options.head_split_output_projection!r}, "
                f"split_kv_up_projection={self.options.split_kv_up_projection!r})"
            ),
            "policies": sorted(
                (
                    canonical_fqn(key),
                    _policy_signature(
                        replace(value, path=canonical_fqn(key)), self.options
                    ),
                    self.shapes[key],
                )
                for key, value in self.policies.items()
            ),
            "matrices": [
                "MuonMatrixSpec("
                f"name={canonical_fqn(matrix.name)!r}, pieces=("
                + ", ".join(
                    f"MuonPieceSpec(path={canonical_fqn(piece.path)!r}, slices={piece.slices!r})"
                    for piece in matrix.pieces
                )
                + ("," if len(matrix.pieces) == 1 else "")
                + f"), dim={matrix.dim!r})"
                for matrix in self.matrices
            ],
            "aliases": sorted(
                {
                    (canonical_fqn(alias), canonical_fqn(owner))
                    for alias, owner in self.aliases.items()
                }
            ),
        }
        return (
            "module-plan-v1:"
            + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        )

    @property
    def signature(self) -> str:
        """Hash resolved matrix semantics rather than unused declaration options."""
        names = tuple(self.policies)
        return prepare_optim_plan(
            self, names, [self.shapes[name] for name in names]
        ).signature

    def is_adamw(self, fqn: str, shape: Sequence[int]) -> bool:
        return self.policies[self.aliases[fqn]].kind == "adam"

    def is_router_weight(self, fqn: str) -> bool:
        return self.policies[self.aliases[fqn]].router

    def validate_binding(
        self, fqns: Sequence[str], shapes: Sequence[Sequence[int]]
    ) -> None:
        """Bind every planned parameter exactly once at its declared logical shape."""
        if len(fqns) != len(shapes):
            raise ValueError(
                "Muon binding requires one logical shape per parameter name"
            )
        canonical_names = []
        for fqn, shape in zip(fqns, shapes):
            if fqn not in self.aliases:
                raise ValueError(f"{fqn}: parameter is absent from the Muon plan")
            canonical = self.aliases[fqn]
            if tuple(shape) != self.shapes[canonical]:
                raise ValueError(f"{fqn}: parameter shape changed after Muon planning")
            canonical_names.append(canonical)
        if len(set(canonical_names)) != len(canonical_names):
            raise ValueError("Muon binding contains duplicate parameter aliases")
        if set(canonical_names) != set(self.policies):
            raise ValueError(
                "Muon binding must include every planned trainable parameter"
            )

    def lower_param(
        self, fqn: str, shape: Sequence[int], param_idx: int
    ) -> list[ItemSpec]:
        canonical = self.aliases[fqn]
        if tuple(shape) != self.shapes[canonical]:
            raise ValueError(f"{fqn}: parameter shape changed after Muon planning")
        if canonical in self.joint_paths:
            return []
        return lower_declared_param(
            fqn, shape, param_idx, self.policies[canonical], self.options
        )

    def resolve_joints(self, fqns: Sequence[str]) -> tuple[JointMatrix, ...]:
        indices = {self.aliases[fqn]: idx for idx, fqn in enumerate(fqns)}
        return tuple(
            JointMatrix(
                matrix.name,
                tuple(
                    JointPiece(indices[piece.path], piece.slices)
                    for piece in matrix.pieces
                ),
                matrix.dim,
            )
            for matrix in self.matrices
        )


@dataclass(frozen=True)
class BoundOptimPlan:
    """One bound representation shared by declarative and legacy selection inputs."""

    fqns: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    aliases: Mapping[str, str]
    items_by_param: tuple[tuple[ItemSpec, ...], ...]
    joint_specs: tuple[JointMatrix, ...]
    joint_items: tuple[ItemSpec, ...]
    adam: tuple[bool, ...]
    routers: tuple[bool, ...]

    def parameter_signature(self, param_idx: int, *, joint_state_slots: bool) -> str:
        """Describe only this parameter and matrices that consume its slices."""

        def source(
            index: int,
            selections: tuple[slice, ...],
            ranges: tuple[tuple[int, int], ...] | None,
        ) -> tuple:
            return (
                canonical_fqn(self.aliases[self.fqns[index]]),
                tuple(
                    s.indices(size) for s, size in zip(selections, self.shapes[index])
                ),
                ranges,
            )

        ordinary = [
            (item.block_shape, source(param_idx, item.slices, None))
            for item in self.items_by_param[param_idx]
        ]
        joint = []
        for slot, item in enumerate(self.joint_items):
            if not any(piece.param_idx == param_idx for piece in item.sources):
                continue
            joint.append(
                (
                    slot if joint_state_slots else None,
                    item.block_shape,
                    tuple(
                        source(p.param_idx, p.slices, p.matrix_ranges)
                        for p in item.sources
                    ),
                )
            )
        payload = (
            canonical_fqn(self.aliases[self.fqns[param_idx]]),
            self.shapes[param_idx],
            self.adam[param_idx],
            self.routers[param_idx],
            ordinary,
            joint,
        )
        return "parameter-plan-v3:" + hashlib.sha256(repr(payload).encode()).hexdigest()

    @property
    def signature(self) -> str:
        def source(
            param_idx: int,
            selections: tuple[slice, ...],
            ranges: tuple[tuple[int, int], ...],
        ) -> tuple:
            shape = self.shapes[param_idx]
            bounds = tuple(
                selection.indices(size) for selection, size in zip(selections, shape)
            )
            return (canonical_fqn(self.aliases[self.fqns[param_idx]]), bounds, ranges)

        matrices = []
        for item in (
            *[item for items in self.items_by_param for item in items],
            *self.joint_items,
        ):
            sources = (
                tuple(
                    source(piece.param_idx, piece.slices, piece.matrix_ranges)
                    for piece in item.sources
                )
                if item.sources
                else (
                    source(
                        item.param_idx,
                        item.slices,
                        ((0, item.block_shape[0]), (0, item.block_shape[1])),
                    ),
                )
            )
            matrices.append((item.block_shape, sources))
        payload = {
            "version": 2,
            # Resident joint variance uses global declaration indices as state keys.
            "joint_slots": [
                (index, canonical_fqn(self.aliases[self.fqns[item.param_idx]]), matrix)
                for index, (item, matrix) in enumerate(
                    zip(
                        self.joint_items, matrices[sum(map(len, self.items_by_param)) :]
                    )
                )
            ],
            "parameters": sorted(
                (canonical_fqn(self.aliases[name]), shape, adam, router)
                for name, shape, adam, router in zip(
                    self.fqns, self.shapes, self.adam, self.routers
                )
            ),
            # NorMuon statistics occupy slots in per-parameter lowering order.
            # Sorting only parameter owners preserves that state-slot meaning.
            "matrices": sorted(
                (canonical_fqn(self.aliases[name]), tuple(matrices_for_param))
                for name, matrices_for_param in self._matrix_groups(matrices)
            ),
        }
        return (
            "module-plan-v2:"
            + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        )

    def _matrix_groups(
        self, matrices: list[_Matrix]
    ) -> Iterator[tuple[str, list[_Matrix]]]:
        offset = 0
        for name, items in zip(self.fqns, self.items_by_param):
            yield name, matrices[offset : offset + len(items)]
            offset += len(items)
        # Joint statistics follow the declared joint order on their first source.
        grouped: dict[str, list[_Matrix]] = {}
        for item, matrix in zip(self.joint_items, matrices[offset:]):
            grouped.setdefault(self.fqns[item.param_idx], []).append(matrix)
        yield from grouped.items()

    def is_adamw(self, fqn: str, shape: Sequence[int]) -> bool:
        idx = self.fqns.index(fqn)
        if tuple(shape) != self.shapes[idx]:
            raise ValueError(f"{fqn}: parameter shape changed after Muon planning")
        return self.adam[idx]

    def is_router_weight(self, fqn: str) -> bool:
        return self.routers[self.fqns.index(fqn)]

    def lower_param(
        self, fqn: str, shape: Sequence[int], param_idx: int
    ) -> list[ItemSpec]:
        if self.fqns[param_idx] != fqn or tuple(shape) != self.shapes[param_idx]:
            raise ValueError(f"{fqn}: binding differs from the prepared Muon plan")
        return list(self.items_by_param[param_idx])


def prepare_optim_plan(
    selection: MuonSelection | OptimPlan,
    fqns: Sequence[str],
    shapes: Sequence[Sequence[int]],
    *,
    joint_specs: Sequence = (),
) -> BoundOptimPlan:
    """Resolve classifications, slices and joint assembly once before runtime use."""
    from torchtitan.components.muon.joint import lower_joint_matrices

    names = tuple(fqns)
    logical_shapes = tuple(tuple(shape) for shape in shapes)
    if len(names) != len(logical_shapes) or len(set(names)) != len(names):
        raise ValueError(
            "Muon preparation requires unique names and one shape per parameter"
        )
    if isinstance(selection, OptimPlan):
        selection.validate_binding(names, logical_shapes)
        planned_joints = selection.resolve_joints(names)
        if joint_specs and tuple(joint_specs) != planned_joints:
            raise ValueError("Joint specifications differ from the module-owned plan")
        joint_specs = planned_joints
        aliases = selection.aliases
    else:
        aliases = MappingProxyType({name: name for name in names})
    joints = tuple(joint_specs)
    joint_params = {piece.param_idx for matrix in joints for piece in matrix.pieces}
    items_by_param = []
    next_id = 0
    for idx, (name, shape) in enumerate(zip(names, logical_shapes)):
        items = [] if idx in joint_params else lower_param(name, shape, idx, selection)
        stamped = tuple(
            replace(item, item_id=next_id + offset) for offset, item in enumerate(items)
        )
        next_id += len(stamped)
        items_by_param.append(stamped)
    joint_items = tuple(
        lower_joint_matrices(joints, logical_shapes, names, item_id_start=next_id)
    )
    return BoundOptimPlan(
        names,
        logical_shapes,
        aliases,
        tuple(items_by_param),
        joints,
        joint_items,
        tuple(
            selection.is_adamw(name, shape)
            for name, shape in zip(names, logical_shapes)
        ),
        tuple(selection.is_router_weight(name) for name in names),
    )


def _builtin_spec(module: nn.Module) -> ModuleOptimSpec | None:
    module_type = type(module)
    bases = module_type.__bases__
    # fully_shard adds an FSDP mixin ahead of the original class, retaining its
    # parameter semantics. Inspect only that wrapper; arbitrary Linear/norm
    # subclasses still require their own declaration.
    if len(bases) == 2 and issubclass(bases[0], FSDPModule):
        module_type = bases[1]
    if module_type is nn.Linear:
        return ModuleOptimSpec(
            tuple(
                OptimParamSpec(name, "muon" if name == "weight" else "adam")
                for name, _ in module.named_parameters(recurse=False)
            )
        )
    adam_types = (
        nn.Embedding,
        nn.EmbeddingBag,
        nn.LayerNorm,
        nn.RMSNorm,
        nn.GroupNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
    )
    if module_type in adam_types:
        return ModuleOptimSpec(
            tuple(
                OptimParamSpec(name, "adam")
                for name, _ in module.named_parameters(recurse=False)
            )
        )
    return None


def _qualify(prefix: str, path: str) -> str:
    if (
        not isinstance(path, str)
        or not path
        or any(part in ("", "..") for part in path.split("."))
    ):
        raise ValueError(f"Invalid Muon parameter path {path!r}")
    return f"{prefix}.{path}" if prefix else path


def _validate_joints(plan: OptimPlan) -> None:
    from torchtitan.components.muon.joint import validate_joint_matrices

    for matrix in plan.matrices:
        for piece in matrix.pieces:
            policy = plan.policies[piece.path]
            if policy.kind != "muon" or policy.split is not None:
                raise ValueError(
                    f"{piece.path}: joint sources require unsplit Muon policies"
                )
    names = tuple(plan.policies)
    validate_joint_matrices(
        plan.resolve_joints(names), [plan.shapes[name] for name in names], names
    )


def collect_optim_plan(
    model: nn.Module,
    *,
    options: MatrixSplitOptions,
    unsupported_module_policy: str = "error",
) -> OptimPlan:
    """Require one explicit policy per trainable parameter, including tied aliases."""
    if unsupported_module_policy not in ("error", "adam"):
        raise ValueError("unsupported_module_policy must be 'error' or 'adam'")
    parameters = dict(model.named_parameters(remove_duplicate=False))
    paths_by_identity: dict[int, str] = {}
    logical_identities: dict[str, int] = {}
    for path, param in parameters.items():
        paths_by_identity.setdefault(id(param), path)
        logical = canonical_fqn(path)
        if logical in logical_identities and logical_identities[logical] != id(param):
            raise ValueError(
                f"{logical}: framework wrapper names collide across different parameters"
            )
        logical_identities[logical] = id(param)
    trainable = {
        name: param for name, param in parameters.items() if param.requires_grad
    }
    claims: dict[int, list[tuple[int, tuple[int, int], OptimParamSpec]]] = {}
    matrices = []
    for prefix, module in model.named_modules(remove_duplicate=False):
        spec: ModuleOptimSpec | None
        if isinstance(module, IOptimSpecProvider):
            spec = module.optim_spec(options=options)
            if not isinstance(spec, ModuleOptimSpec):
                raise ValueError(f"{prefix}: optim_spec must return ModuleOptimSpec")
            priority = 1 if spec.generic else 2
        else:
            spec = _builtin_spec(module)
            priority = 0
        if spec is None:
            continue
        if not isinstance(spec, ModuleOptimSpec):
            raise ValueError(f"{prefix}: optim_spec must return ModuleOptimSpec")
        local_identities = {id(param) for param in module.parameters()}

        def resolve_path(relative_path: str) -> str:
            qualified = _qualify(prefix, relative_path)
            try:
                param = module.get_parameter(relative_path)
            except (AttributeError, ValueError) as exc:
                raise ValueError(
                    f"{prefix}: declaration references unknown parameter {relative_path!r}"
                ) from exc
            identity = id(param)
            if identity not in local_identities or identity not in paths_by_identity:
                raise ValueError(
                    f"{prefix}: declaration references a parameter outside its subtree"
                )
            if qualified in parameters and parameters[qualified] is param:
                return qualified
            return paths_by_identity[identity]

        for policy_index, policy in enumerate(spec.policies):
            _qualify(prefix, policy.path)
            try:
                module.get_parameter(policy.path)
            except (AttributeError, ValueError):
                try:
                    child = module.get_submodule(policy.path)
                except (AttributeError, ValueError) as exc:
                    raise ValueError(
                        f"{prefix}: declaration references unknown parameter or "
                        f"module {policy.path!r}"
                    ) from exc
                if policy.split is not None or policy.router:
                    raise ValueError(
                        f"{prefix}: module path {policy.path!r} requires a plain "
                        "unsplit policy; Muon splits and router projection require "
                        "individual parameter paths"
                    ) from None
                paths = [
                    resolve_path(_qualify(policy.path, child_path))
                    for child_path, _ in child.named_parameters(remove_duplicate=False)
                ]
            else:
                paths = [resolve_path(policy.path)]
            for path in paths:
                if path not in trainable:
                    continue
                claims.setdefault(id(parameters[path]), []).append(
                    (priority, (id(module), policy_index), replace(policy, path=path))
                )
        for matrix_index, matrix in enumerate(spec.matrices):
            pieces = []
            for piece in matrix.pieces:
                path = resolve_path(piece.path)
                pieces.append(MatrixPieceSpec(path, piece.slices))
            if all(piece.path not in trainable for piece in pieces):
                continue
            if any(piece.path not in trainable for piece in pieces):
                raise ValueError(
                    f"{matrix.name}: joint matrix mixes frozen and trainable parameters"
                )
            matrices.append(
                (
                    (id(module), matrix_index),
                    MatrixSpec(
                        _qualify(prefix, matrix.name), tuple(pieces), matrix.dim
                    ),
                )
            )
    canonical_by_id: dict[int, str] = {}
    for path in sorted(trainable, key=lambda name: (canonical_fqn(name), name)):
        param = trainable[path]
        canonical_by_id.setdefault(id(param), path)
    aliases = {path: canonical_by_id[id(param)] for path, param in trainable.items()}
    policies = {}
    uncovered = []
    for identity, canonical in canonical_by_id.items():
        candidates = claims.get(identity, [])
        if not candidates:
            uncovered.append(canonical)
            policies[canonical] = OptimParamSpec(canonical, "adam")
            continue
        best = max(priority for priority, _, _ in candidates)
        owners = {owner for priority, owner, _ in candidates if priority == best}
        winners = [policy for priority, _, policy in candidates if priority == best]
        normalized = [replace(policy, path=canonical) for policy in winners]
        if best == 2 and len(owners) > 1:
            raise ValueError(
                f"{canonical}: duplicate custom ownership claims (including tied aliases)"
            )
        if any(policy != normalized[0] for policy in normalized[1:]):
            raise ValueError(f"{canonical}: conflicting tied alias policies")
        policies[canonical] = normalized[0]
    if uncovered:
        owner_types = {
            id(param): type(module).__name__
            for module in model.modules()
            for param in module.parameters(recurse=False)
        }
        descriptions = [
            f"{path} ({owner_types[id(parameters[path])]})" for path in uncovered
        ]
        message = (
            f"Muon has {len(uncovered)} uncovered trainable parameters: "
            + ", ".join(descriptions)
        )
        if unsupported_module_policy == "error":
            raise ValueError(
                message
                + "; implement IOptimSpecProvider or set unsupported_module_policy='adam'"
            )
        warnings.warn(message + "; using AdamW fallback", UserWarning, stacklevel=2)
    matrices_by_owner: dict[tuple[int, int], MatrixSpec] = {}
    for owner, matrix in matrices:
        bound = replace(
            matrix,
            pieces=tuple(
                replace(piece, path=aliases[piece.path]) for piece in matrix.pieces
            ),
        )
        previous = matrices_by_owner.get(owner)
        if previous is not None:
            if replace(previous, name=bound.name) != bound:
                raise ValueError(
                    f"{matrix.name}: shared module returned inconsistent joint declarations"
                )
            bound = min(
                (previous, bound),
                key=lambda value: (canonical_fqn(value.name), value.name),
            )
        matrices_by_owner[owner] = bound
    bound_matrices = tuple(
        sorted(
            matrices_by_owner.values(),
            key=lambda value: (canonical_fqn(value.name), value.name),
        )
    )
    plan = OptimPlan(
        MappingProxyType(policies),
        options,
        bound_matrices,
        MappingProxyType(aliases),
        MappingProxyType(
            {canonical: tuple(trainable[canonical].shape) for canonical in policies}
        ),
    )
    _validate_joints(plan)
    joint_paths = {piece.path for matrix in bound_matrices for piece in matrix.pieces}
    for canonical, policy in policies.items():
        if policy.router and (
            len(plan.shapes[canonical]) != 2
            or any(size < 1 for size in plan.shapes[canonical])
        ):
            raise ValueError(
                f"{canonical}: router norm projection requires a nonempty 2D weight matrix"
            )
        if canonical not in joint_paths:
            lower_declared_param(canonical, plan.shapes[canonical], 0, policy, options)
    return plan
