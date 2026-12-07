import pytest
import torch

from torchtitan.callbacks.metrics import stats
from torchtitan.config.schema.callbacks.metrics.sample import AxisSpec, StatOpConfig


@pytest.mark.parametrize("name", ["quantile", "min_median_ratio", "gini"])
def test_exact_order_stats_limit_and_histogram_default(monkeypatch, name):
    monkeypatch.setattr(stats, "_ORDER_STAT_LIMIT", 4)
    value = torch.tensor([1, 2, 3, 4, 5], dtype=torch.bfloat16)
    op = StatOpConfig(op=name, use_allgather=True)
    within_limit = stats.apply_stat_op(value[:4], AxisSpec(), op)
    assert torch.isfinite(within_limit)
    with pytest.raises(ValueError, match=r"5 elements.*limit is 4"):
        stats.apply_stat_op(value, AxisSpec(), op)
    histogram = StatOpConfig(op=name)
    result = stats.apply_stat_op(value, AxisSpec(), histogram)
    expected = {"quantile": 3.0, "min_median_ratio": 1 / 3, "gini": 4 / 15}
    assert result.item() == pytest.approx(expected[name])
