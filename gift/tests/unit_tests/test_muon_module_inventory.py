"""Portable inheritance discovery; fixture files are parsed, never imported."""

from __future__ import annotations

from pathlib import Path

from tests.unit_tests.muon_inventory import (
    check_coverage_manifest,
    discover_module_classes,
)


def _write(root: Path, name: str, source: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)


def test_aliases_relative_imports_and_transitive_inheritance(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "torchtitan/base.py",
        "from torch import nn as layers\nclass Base(layers.Module): pass\n",
    )
    _write(
        tmp_path,
        "torchtitan/models/model.py",
        "from ..base import Base as Parent\nclass New(Parent): pass\n",
    )
    entries = {
        entry.qualified_name: entry for entry in discover_module_classes(tmp_path)
    }
    assert set(entries) == {"torchtitan.base.Base", "torchtitan.models.model.New"}
    assert entries["torchtitan.models.model.New"].line == 2
    assert not entries["torchtitan.models.model.New"].has_local_optim_declaration


def test_local_intent_is_not_inherited_and_nested_classes_are_found(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "torchtitan/models/new.py",
        """
import torch.nn as nn
from torchtitan.protocols.optim import DeclarativeOptimSpec as Enabled
class Parent(nn.Module, Enabled):
    optim_policies = ()
class Child(Parent): pass
class Outer:
    class Nested(nn.Linear):
        optim_matrices: tuple = ()
class Explicit(Child):
    def optim_spec(self, *, options): pass
""",
    )
    entries = {
        entry.qualified_name: entry for entry in discover_module_classes(tmp_path)
    }
    assert len(entries) == 4
    assert entries["torchtitan.models.new.Parent"].has_local_optim_declaration
    assert not entries["torchtitan.models.new.Child"].has_local_optim_declaration
    assert entries["torchtitan.models.new.Outer.Nested"].has_local_optim_declaration
    assert entries["torchtitan.models.new.Explicit"].has_local_optim_declaration


def test_abstract_classes_and_conditional_imports_are_inventory_not_imported(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "torchtitan/models/abstract.py",
        """
from abc import ABC, abstractmethod
if True:
    import torch
class Abstract(torch.nn.Module, ABC):
    @abstractmethod
    def forward(self): pass
raise RuntimeError("must never import source")
""",
    )
    entries = discover_module_classes(tmp_path)
    assert len(entries) == 1
    assert entries[0].is_abstract


def test_package_relative_import_and_experimental_modules(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "torchtitan/base.py",
        "from torch.nn import Module\nclass Base(Module): pass\n",
    )
    _write(
        tmp_path,
        "torchtitan/experiments/demo/__init__.py",
        "from ...base import Base\nclass Experimental(Base): pass\n",
    )
    assert {entry.qualified_name for entry in discover_module_classes(tmp_path)} == {
        "torchtitan.base.Base",
        "torchtitan.experiments.demo.Experimental",
    }


def test_reexported_base_and_qualified_torch_reference(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "torchtitan/protocols/module.py",
        "import torch\nclass Module(torch.nn.Module): pass\n",
    )
    _write(tmp_path, "torchtitan/protocols/__init__.py", "from .module import Module\n")
    _write(
        tmp_path,
        "torchtitan/models/new.py",
        "from torchtitan.protocols import Module as Parent\nclass New(Parent): pass\n",
    )
    entries = discover_module_classes(tmp_path)
    assert {entry.qualified_name for entry in entries} == {
        "torchtitan.protocols.module.Module",
        "torchtitan.models.new.New",
    }


def test_assigned_alias_reexport_and_try_with_classes(tmp_path: Path) -> None:
    _write(
        tmp_path, "torchtitan/base.py", "from torch import nn\nModuleBase = nn.Module\n"
    )
    _write(
        tmp_path,
        "torchtitan/model.py",
        """
from .base import ModuleBase
try:
    class InTry(ModuleBase): pass
except ImportError:
    class InHandler(ModuleBase): pass
with scope():
    class InWith(ModuleBase): pass
""",
    )
    assert {entry.qualified_name for entry in discover_module_classes(tmp_path)} == {
        "torchtitan.model.InTry",
        "torchtitan.model.InHandler",
        "torchtitan.model.InWith",
    }


def test_unsupported_production_syntax_fails_closed(tmp_path: Path) -> None:
    for source, message in (
        ("from torch.nn import *\nclass New(Module): pass\n", "explicit imports"),
        ("class New(make_base()): pass\n", "computed class bases"),
    ):
        _write(tmp_path, "torchtitan/new.py", source)
        try:
            discover_module_classes(tmp_path)
        except ValueError as error:
            assert message in str(error)
        else:
            raise AssertionError("unsupported production syntax must fail inventory")


def test_experimental_dynamic_bases_do_not_block_production_inventory(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "torchtitan/experiments/new.py",
        "from torch.nn import *\nclass New(make_base()): pass\n",
    )
    assert discover_module_classes(tmp_path) == ()


def test_factory_classes_require_inventory_even_with_argument_bases(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "torchtitan/factory.py",
        """
def make_module(parent_cls):
    class NewModule(parent_cls):
        class Config(parent_cls.Config): pass
    return NewModule
""",
    )
    entries = discover_module_classes(tmp_path)
    assert [entry.qualified_name for entry in entries] == [
        "torchtitan.factory.make_module.<locals>.NewModule",
    ]
    assert not entries[0].has_local_optim_declaration


def test_assignment_alias_to_repo_class_is_transitive(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "torchtitan/base.py",
        "from torch import nn\nclass Parent(nn.Module): pass\nAlias = Parent\nclass Child(Alias): pass\n",
    )
    _write(
        tmp_path,
        "torchtitan/new.py",
        "from .base import Alias\nclass New(Alias): pass\n",
    )
    assert {entry.qualified_name for entry in discover_module_classes(tmp_path)} == {
        "torchtitan.base.Parent",
        "torchtitan.base.Child",
        "torchtitan.new.New",
    }


def test_factory_bound_alias_requires_constructor_case_without_running_factory(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "torchtitan/base.py",
        "ModuleBase = make_base()\nclass New(ModuleBase): pass\n",
    )
    _write(
        tmp_path,
        "torchtitan/new.py",
        "from .base import ModuleBase\nclass Other(ModuleBase): pass\n",
    )
    assert {entry.qualified_name for entry in discover_module_classes(tmp_path)} == {
        "torchtitan.base.New",
        "torchtitan.new.Other",
    }


def test_empty_factory_output_list_cannot_bypass_constructor_coverage(
    tmp_path: Path,
) -> None:
    import pytest

    _write(
        tmp_path,
        "torchtitan/new.py",
        "from torch import nn\ndef factory():\n class New(nn.Module): pass\n return New\n",
    )
    manifest = {
        "torchtitan.new.factory.<locals>.New": {
            "contract": "inherited",
            "fixture": "components",
            "reason": "Reuses parent",
            "runtime_names": [],
        }
    }
    with pytest.raises(ValueError, match="runtime_names"):
        check_coverage_manifest(tmp_path, manifest)


def test_abstract_decision_still_requires_a_constructor_case(tmp_path: Path) -> None:
    import pytest

    _write(
        tmp_path,
        "torchtitan/new.py",
        "from torch import nn\nclass Base(nn.Module): pass\n",
    )
    with pytest.raises(ValueError, match="constructor fixture"):
        check_coverage_manifest(
            tmp_path,
            {
                "torchtitan.new.Base": {
                    "contract": "abstract",
                    "reason": "Strategy base",
                }
            },
        )


def test_local_structs_and_typed_nonmodule_factories_are_not_modules(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "torchtitan/factory.py",
        """
from torch.distributed.pipelining.schedules import _PipelineSchedule
from torch import nn

def kernel():
    @cute.struct
    class SharedStorage:
        size: int
    return SharedStorage

def schedule(parent: type[_PipelineSchedule]):
    class Schedule(parent): pass
    return Schedule

def module(parent: type[nn.Module]):
    class Module(parent): pass
    return Module
""",
    )
    assert {entry.qualified_name for entry in discover_module_classes(tmp_path)} == {
        "torchtitan.factory.module.<locals>.Module",
    }
