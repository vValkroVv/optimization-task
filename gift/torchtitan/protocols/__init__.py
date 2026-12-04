# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Protocol API with independent declarations importable without runtime builders."""

from importlib import import_module
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from torchtitan.config import Configurable

    from .blocks import Block, Segment
    from .model import BaseModel
    from .model_spec import ModelSpec
    from .module import Module
    from .optim import DeclarativeOptimSpec, IOptimSpecProvider
    from .state_dict_adapter import BaseStateDictAdapter, StateDictAdapter

__all__ = [
    "BaseModel",
    "Block",
    "Segment",
    "Configurable",
    "ModelSpec",
    "Module",
    "StateDictAdapter",
    "BaseStateDictAdapter",
    "IOptimSpecProvider",
    "DeclarativeOptimSpec",
]


_EXPORT_MODULES = {
    "BaseModel": "model",
    "Block": "blocks",
    "Segment": "blocks",
    "ModelSpec": "model_spec",
    "Module": "module",
    "StateDictAdapter": "state_dict_adapter",
    "BaseStateDictAdapter": "state_dict_adapter",
    "IOptimSpecProvider": "optim",
    "DeclarativeOptimSpec": "optim",
}


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def __getattr__(name: str) -> Any:
    if name == "Configurable":
        value = getattr(import_module("torchtitan.config"), name)
    elif name in _EXPORT_MODULES:
        value = getattr(import_module(f"{__name__}.{_EXPORT_MODULES[name]}"), name)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
