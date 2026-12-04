"""Muon optimizer API, with runtime imports deferred until requested."""

from importlib import import_module
from typing import Any, TYPE_CHECKING

from torchtitan.components.muon.items import (
    derive_head_split_specs,
    HeadSplitSpec,
    ItemSpec,
    MuonSelection,
)

if TYPE_CHECKING:
    from torchtitan.components.muon.container import MuonOptimizersContainer
    from torchtitan.components.muon.muon import Muon
    from torchtitan.components.muon.ortho import orthogonalize

__all__ = [
    "derive_head_split_specs",
    "HeadSplitSpec",
    "ItemSpec",
    "Muon",
    "MuonOptimizersContainer",
    "MuonSelection",
    "orthogonalize",
]

_RUNTIME_EXPORTS = {
    "Muon": "muon",
    "MuonOptimizersContainer": "container",
    "orthogonalize": "ortho",
}


def __getattr__(name: str) -> Any:
    if name not in _RUNTIME_EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f"{__name__}.{_RUNTIME_EXPORTS[name]}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
