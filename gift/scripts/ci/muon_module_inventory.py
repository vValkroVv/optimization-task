"""Discover repository module classes without importing Torch or optional backends.

This inventory resolves syntactic inheritance and import aliases, not dynamic base
expressions, monkey-patching, or conditional constructor behavior. It includes
abstract classes: callers decide which classes require construction fixtures.
"""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModuleClass:
    qualified_name: str
    source: Path
    line: int
    bases: tuple[str, ...]
    has_local_optim_declaration: bool
    is_abstract: bool


_INTERFACES = {
    "torchtitan.protocols.optim.IOptimSpecProvider",
    "torchtitan.protocols.optim.DeclarativeOptimSpec",
    "torchtitan.protocols.IOptimSpecProvider",
    "torchtitan.protocols.DeclarativeOptimSpec",
}
_DECLARATIONS = {"optim_spec", "optim_policies", "optim_matrices"}


def _branches(node: ast.stmt) -> tuple[list[ast.stmt], ...]:
    if isinstance(node, ast.If):
        return (node.body, node.orelse)
    if isinstance(node, (ast.Try, ast.TryStar)):
        return (
            node.body,
            node.orelse,
            node.finalbody,
            *(h.body for h in node.handlers),
        )
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return (node.body,)
    return ()


def _reference(node: ast.expr, aliases: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        parent = _reference(node.value, aliases)
        return f"{parent}.{node.attr}" if parent else None
    if isinstance(node, ast.Subscript):
        return _reference(node.value, aliases)
    return None


def _imports(body: list[ast.stmt], *, package: str, aliases: dict[str, str]) -> None:
    for node in body:
        if isinstance(node, ast.Import):
            for item in node.names:
                aliases[item.asname or item.name.split(".")[0]] = (
                    item.name if item.asname else item.name.split(".")[0]
                )
        elif isinstance(node, ast.ImportFrom):
            prefix = node.module or ""
            if node.level:
                parts = package.split(".")
                prefix = ".".join(parts[: len(parts) - node.level + 1])
                if node.module:
                    prefix += f".{node.module}"
            for item in node.names:
                if item.name != "*":
                    aliases[item.asname or item.name] = f"{prefix}.{item.name}"
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            reference = _reference(node.value, aliases) if node.value else None
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if reference:
                for target in targets:
                    if isinstance(target, ast.Name):
                        aliases[target.id] = reference
        else:
            for branch in _branches(node):
                _imports(branch, package=package, aliases=aliases)


def _classes(
    body: list[ast.stmt],
    *,
    prefix: str,
    package: str,
    source: Path,
    aliases: dict[str, str],
) -> list[ModuleClass]:
    scope = dict(aliases)
    for node in body:
        if isinstance(node, ast.ClassDef):
            scope[node.name] = f"{prefix}.{node.name}"
    _imports(body, package=package, aliases=scope)
    result = []
    for node in body:
        if isinstance(node, ast.ClassDef):
            name = f"{prefix}.{node.name}"
            bases = tuple(
                reference
                for base in node.bases
                if (reference := _reference(base, scope)) is not None
            )
            declarations = set()
            abstract = any(base in {"abc.ABC", "abc.ABCMeta"} for base in bases)
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    declarations.add(member.name)
                    abstract |= any(
                        (_reference(decorator, scope) or "").endswith("abstractmethod")
                        for decorator in member.decorator_list
                    )
                elif isinstance(member, ast.Assign):
                    declarations.update(
                        target.id
                        for target in member.targets
                        if isinstance(target, ast.Name)
                    )
                elif isinstance(member, ast.AnnAssign) and isinstance(
                    member.target, ast.Name
                ):
                    declarations.add(member.target.id)
            result.append(
                ModuleClass(
                    name,
                    source,
                    node.lineno,
                    bases,
                    bool(declarations & _DECLARATIONS or set(bases) & _INTERFACES),
                    abstract,
                )
            )
            result.extend(
                _classes(
                    node.body,
                    prefix=name,
                    package=package,
                    source=source,
                    aliases=scope,
                )
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function_scope = dict(scope)
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                annotation = arg.annotation
                if isinstance(annotation, ast.Subscript) and _reference(
                    annotation.value, scope
                ) in {"type", "typing.Type"}:
                    parent = _reference(annotation.slice, scope)
                    if parent is not None:
                        function_scope[arg.arg] = parent
            result.extend(
                _classes(
                    node.body,
                    prefix=f"{prefix}.{node.name}.<locals>",
                    package=package,
                    source=source,
                    aliases=function_scope,
                )
            )
        else:
            for branch in _branches(node):
                result.extend(
                    _classes(
                        branch,
                        prefix=prefix,
                        package=package,
                        source=source,
                        aliases=scope,
                    )
                )
    return result


def discover_module_classes(root: Path) -> tuple[ModuleClass, ...]:
    """Inventory all ``torchtitan`` sources, including optional/experimental modules.

    ``root`` is the repository root. Abstractness is reported only when explicitly
    declared in source; inherited abstract methods require runtime inspection.
    Production wildcard imports and computed bases fail instead of hiding classes.
    Factory-local classes with unresolved argument bases remain candidates.
    A ``type[Base]`` argument annotation resolves that base normally; local
    structs without bases are not modules. Factory candidates require executable
    coverage; nested Config classes are schemas rather than module candidates.
    """
    classes = []
    exports: dict[str, str] = {}
    factory_bases: set[str] = set()
    for source in sorted((root / "torchtitan").rglob("*.py")):
        relative = source.relative_to(root).with_suffix("")
        parts = list(relative.parts)
        is_package = parts[-1] == "__init__"
        if is_package:
            parts.pop()
        module = ".".join(parts)
        package = module if is_package else module.rpartition(".")[0]
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        factory_bases.update(
            f"{module}.{target.id}"
            for node in ast.walk(tree)
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance(node.value, ast.Call)
            for target in (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
            if isinstance(target, ast.Name)
        )
        if "experiments" not in relative.parts:
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and any(
                    name.name == "*" for name in node.names
                ):
                    raise ValueError(
                        f"{source}:{node.lineno}: use explicit imports for module discovery"
                    )
                if isinstance(node, ast.ClassDef) and any(
                    _reference(base, {}) is None for base in node.bases
                ):
                    raise ValueError(
                        f"{source}:{node.lineno}: computed class bases require explicit module inventory support"
                    )
        aliases: dict[str, str] = {
            node.name: f"{module}.{node.name}"
            for node in tree.body
            if isinstance(node, ast.ClassDef)
        }
        _imports(tree.body, package=package, aliases=aliases)
        exports.update({f"{module}.{name}": value for name, value in aliases.items()})
        classes.extend(
            _classes(
                tree.body,
                prefix=module,
                package=package,
                source=source,
                aliases={},
            )
        )

    def resolve(base: str) -> str:
        visited = set()
        while base in exports and base not in visited:
            visited.add(base)
            base = exports[base]
        return base

    known = {
        entry.qualified_name
        for entry in classes
        if (
            (
                "<locals>" in entry.qualified_name
                and any("." not in resolve(base) for base in entry.bases)
            )
            or any(
                resolve(base) in factory_bases
                or f"{entry.qualified_name.rpartition('.')[0]}.{base}" in factory_bases
                for base in entry.bases
            )
        )
        and entry.qualified_name.rsplit(".", 1)[-1] != "Config"
    }
    changed = True
    while changed:
        changed = False
        for entry in classes:
            if entry.qualified_name not in known and any(
                resolve(base).startswith("torch.nn.") or resolve(base) in known
                for base in entry.bases
            ):
                known.add(entry.qualified_name)
                changed = True
    return tuple(entry for entry in classes if entry.qualified_name in known)


def check_coverage_manifest(root: Path, manifest: dict) -> dict[str, ModuleClass]:
    """Require a reviewed constructor case for every production module class."""
    inventory = {
        entry.qualified_name: entry
        for entry in discover_module_classes(root)
        if "experiments" not in entry.source.relative_to(root / "torchtitan").parts
    }
    missing = sorted(set(inventory) - set(manifest))
    stale = sorted(set(manifest) - set(inventory))
    if missing or stale:
        raise ValueError(
            "New modules need an explicit Muon coverage case: "
            f"{missing}; stale entries: {stale}. Add a meta constructor and "
            "classify its parameters. Inherited/parent policies do not waive this check."
        )
    modes = {"declared", "inherited", "children", "parameterless", "abstract", "frozen"}
    for name, case in manifest.items():
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("reason"), str)
            or not case["reason"].strip()
        ):
            raise ValueError(f"{name}: explain the Muon coverage decision")
        if case.get("contract") not in modes:
            raise ValueError(f"{name}: invalid coverage contract")
        if not case.get("fixture"):
            raise ValueError(f"{name}: a constructor fixture is required")
        runtime_names = case.get("runtime_names")
        if runtime_names is not None:
            if (
                ".<locals>." not in name
                or not isinstance(runtime_names, list)
                or not runtime_names
                or any(
                    not isinstance(value, str) or not value for value in runtime_names
                )
                or len(set(runtime_names)) != len(runtime_names)
            ):
                raise ValueError(
                    f"{name}: runtime_names must list distinct factory output classes"
                )
        if (
            case["contract"] == "declared"
            and not inventory[name].has_local_optim_declaration
        ):
            raise ValueError(f"{name}: local Muon declaration removed")
    return inventory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    path = args.manifest or args.root / "tests/unit_tests/muon_module_coverage.json"
    try:
        inventory = check_coverage_manifest(args.root, json.loads(path.read_text()))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Muon module coverage: {exc}\n")
        return
    print(f"Muon coverage cases verified for {len(inventory)} core module classes")


if __name__ == "__main__":
    main()
