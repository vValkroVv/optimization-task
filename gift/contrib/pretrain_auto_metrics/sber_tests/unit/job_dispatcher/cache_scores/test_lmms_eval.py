from pathlib import Path

import pytest

from node_runner.src.job_dispatcher.cache_scores import LmmsEvalMetricsDirCacheBuilder

pytestmark = pytest.mark.unit


def test_metrics_dir_cache_builder_no_sources(tmp_path: Path) -> None:
    source = tmp_path / "run.json"
    run_files = {source}
    builder = LmmsEvalMetricsDirCacheBuilder(tmp_path, run_files=run_files)

    assert builder.cache_subdir is None
    assert builder.metrics_dir == tmp_path
    assert builder.run_files == run_files
    assert builder.spec.merge_keys == ()
    assert list(builder.iter_source_files()) == []
    assert builder.derived_fields(source) == {}
    assert builder.build(tmp_path) is None
