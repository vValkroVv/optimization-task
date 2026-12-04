"""Require an explicit, executable Muon coverage decision for every core module."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from tests.unit_tests.config_helpers import load_model_spec
from tests.unit_tests.muon_inventory import check_coverage_manifest
from tests.unit_tests.muon_model_cases import MODEL_CASES
from torchtitan.components.muon.contract import collect_optim_plan
from torchtitan.protocols.optim import IOptimSpecProvider, MatrixSplitOptions

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("muon_module_coverage.json")


def test_every_core_module_has_a_muon_coverage_case() -> None:
    check_coverage_manifest(ROOT, json.loads(MANIFEST.read_text()))


@pytest.fixture(scope="module")
def coverage_trees() -> Iterator[dict[str, list[torch.nn.Module]]]:
    from tests.unit_tests.muon_component_cases import build_component_cases

    with pytest.MonkeyPatch.context() as monkeypatch, torch.device("meta"):
        models = []
        for family, flavor, kwargs in MODEL_CASES:
            models.append(load_model_spec(flavor, kwargs).model.build())
        components = build_component_cases(monkeypatch)
        yield {"registered_models": models, "components": list(components.values())}


@pytest.mark.parametrize("grouping", [None, "adjacent"])
def test_repository_module_constructors_have_strict_muon_coverage(
    coverage_trees: dict[str, list[torch.nn.Module]], grouping: None | str
) -> None:
    manifest = json.loads(MANIFEST.read_text())
    inventory = check_coverage_manifest(ROOT, manifest)
    instances: dict[tuple[str, str], list[torch.nn.Module]] = {}
    options = MatrixSplitOptions(head_split_grouping=grouping)
    for fixture, trees in coverage_trees.items():
        for tree in trees:
            collect_optim_plan(tree, options=options, unsupported_module_policy="error")
            for module in tree.modules():
                cls = type(module)
                instances.setdefault(
                    (fixture, f"{cls.__module__}.{cls.__qualname__}"), []
                ).append(module)
    for name, case in manifest.items():
        contract = case["contract"]
        if contract == "abstract":
            assert (
                case["fixture"],
                name,
            ) not in instances, (
                f"{name}: a concrete instance cannot use the abstract exemption"
            )
            descendants = [
                module
                for (fixture, _), modules in instances.items()
                if fixture == case["fixture"]
                for module in modules
                if any(
                    f"{base.__module__}.{base.__qualname__}" == name
                    for base in type(module).__mro__[1:]
                )
            ]
            assert descendants, (
                f"{name}: construct a concrete implementation of this base"
            )
            continue
        reached = []
        for runtime_name in case.get("runtime_names", [name]):
            matches = instances.get((case["fixture"], runtime_name), [])
            assert matches, (
                f"{name}: fixture {case['fixture']!r} never constructs {runtime_name}"
            )
            reached.extend(matches)
        if contract == "declared":
            assert inventory[name].has_local_optim_declaration, (
                f"{name}: local declaration removed"
            )
        for module in reached:
            if contract in {"declared", "inherited"}:
                assert isinstance(module, IOptimSpecProvider), (
                    f"{name}: implement IOptimSpecProvider"
                )
            if contract == "children":
                assert not list(module.parameters(recurse=False)), (
                    f"{name}: new own parameters need explicit policies"
                )
            if contract == "parameterless":
                assert not list(module.parameters()), (
                    f"{name}: new parameters need a coverage decision"
                )
            if contract == "frozen":
                assert not any(p.requires_grad for p in module.parameters()), (
                    f"{name}: frozen fixture acquired trainable parameters"
                )
            collect_optim_plan(
                module, options=options, unsupported_module_policy="error"
            )


def test_new_inherited_module_cannot_silently_join_coverage(tmp_path: Path) -> None:
    package = tmp_path / "torchtitan"
    package.mkdir()
    (package / "new.py").write_text(
        "from torch import nn\nclass Parent(nn.Module): pass\nclass NewNorm(Parent): pass\n"
    )
    with pytest.raises(ValueError, match="New modules need"):
        check_coverage_manifest(tmp_path, {})
