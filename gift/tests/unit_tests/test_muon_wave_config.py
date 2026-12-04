"""Explicit routing wave-count configuration."""

from __future__ import annotations

from typing import cast

import pytest

from torchtitan.components.muon import MuonOptimizersContainer


def test_wave_count_default() -> None:
    assert MuonOptimizersContainer.Config().num_waves == 4


@pytest.mark.parametrize("count", [1, 4, 16])
def test_wave_count_accepts_positive_integer(count: int) -> None:
    assert MuonOptimizersContainer.Config(num_waves=count).num_waves == count


@pytest.mark.parametrize("count", [0, -1, True, False, 1.5, "auto", "4", None])
def test_wave_count_rejects_other_values(
    count: int | bool | float | str | None,
) -> None:
    with pytest.raises(ValueError, match="num_waves must be a positive integer"):
        MuonOptimizersContainer.Config(num_waves=cast(int, count))
