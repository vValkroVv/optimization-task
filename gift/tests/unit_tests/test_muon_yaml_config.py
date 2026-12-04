"""Muon remains a typed, lightweight optimizer after merging YAML configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from torchtitan.config.pre_submit import run_pre_submit
from torchtitan.config.schema.components.muon import MuonOptimizersContainerConfig
from torchtitan.config.schema.components.optimizer import OptimizersContainerConfig

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "filename", ["gift_moe_debug_muon.yaml", "gift_moe_debug_muon_ep.yaml"]
)
def test_muon_yaml_experiments_validate(filename: str) -> None:
    result = run_pre_submit(str(ROOT / "configs/experiments" / filename))
    assert result.ok, result.report.to_dict()
    assert result.data["optimizer"]["type"] == "muon"


def test_schema_owns_muon_runtime_type_and_defaults() -> None:
    config = MuonOptimizersContainerConfig()
    assert (
        config._owner_spec
        == "torchtitan.components.muon.container:MuonOptimizersContainer"
    )
    assert config.name == "Muon"
    assert config.ortho_dtype == config.wire_dtype == "bfloat16"


@pytest.mark.parametrize(
    "config_class,name",
    [
        (OptimizersContainerConfig, "Muon"),
        (MuonOptimizersContainerConfig, "AdamW"),
    ],
)
def test_optimizer_name_must_match_registered_runtime(
    config_class: type[OptimizersContainerConfig], name: str
) -> None:
    with pytest.raises(ValueError, match="Unsupported optimizer name"):
        config_class(name=name)


@pytest.mark.parametrize("value", [-0.1, 1.0, float("nan"), float("inf"), True])
def test_momentum_is_validated_before_runtime_import(value: float | bool) -> None:
    with pytest.raises(ValueError, match="muon_momentum must be finite"):
        MuonOptimizersContainerConfig(muon_momentum=value)
