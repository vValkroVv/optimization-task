import json
import os
from pathlib import Path

import numpy as np
import pytest

from node_runner.src.trace.report.reader import SamplesReader
from sber_tests.test_support.helpers import compact_metrics

pytestmark = pytest.mark.unit


def test_parallel_read_matches_serial_read(tmp_path):
    rows = [
        {"metric": "tokens", "kind": "counter", "ts": float(i), "value": float(i * 2)}
        for i in range(300)
    ]
    path = tmp_path / "metrics.jsonl"
    path.write_text(compact_metrics(rows[:150]) + compact_metrics(rows[150:]))
    other = tmp_path / "other.jsonl"
    other.write_text(compact_metrics([{"metric": "gauge", "ts": 1, "value": 3}]))
    paths = [(str(path), "node-a"), (str(other), "node-b")]

    serial = SamplesReader.read(paths, 1)
    parallel = SamplesReader.read(paths, 2)

    assert parallel[0] == serial[0]
    for actual, expected in zip(parallel[1:], serial[1:], strict=True):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(parallel[2][:-1], np.arange(300))
    np.testing.assert_array_equal(parallel[3][:-1], 2 * parallel[2][:-1])


def test_legacy_metric_samples_are_read(tmp_path):
    sample = {
        "log_profile": "default",
        "model_name": "model",
        "source": "engine",
        "endpoint": "http://node:8000",
        "metric": "tokens",
        "kind": "counter",
        "labels": {"tp": "0"},
    }
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {**sample, "ts": 1, "value": 10},
                {**sample, "metric": "requests", "labels": {}, "ts": 2, "value": 3},
                {**sample, "ts": 3, "value": 20},
            ]
        )
    )

    definitions, ids, timestamps, values = SamplesReader.read([(str(path), "node")], 1)

    assert definitions == [
        (
            "node",
            "default",
            "model",
            "engine",
            "http://node:8000",
            "tokens",
            "counter",
            (("tp", "0"),),
        ),
        (
            "node",
            "default",
            "model",
            "engine",
            "http://node:8000",
            "requests",
            "counter",
            (),
        ),
    ]
    assert ids.tolist() == [0, 1, 0]
    assert timestamps.tolist() == [1.0, 2.0, 3.0]
    assert values.tolist() == [10.0, 3.0, 20.0]


@pytest.mark.parametrize("empty_file", [False, True])
def test_empty_input_has_typed_empty_columns(tmp_path, empty_file):
    path = tmp_path / "empty.jsonl"
    path.write_text("\n  \n")
    definitions, ids, timestamps, values = SamplesReader.read(
        [(str(path), "node")] if empty_file else [], 2
    )
    assert definitions == []
    assert ids.dtype == np.uint32
    assert timestamps.dtype == values.dtype == np.float64
    assert len(ids) == len(timestamps) == len(values) == 0


@pytest.mark.parametrize(
    "limits,allocation,expected",
    [
        ({}, "", 16),
        ({"/sys/fs/cgroup/cpu.max": "250000 100000"}, "", 3),
        ({"/sys/fs/cgroup/cpu.max": "max 100000"}, "2", 2),
        ({"/sys/fs/cgroup/cpu.max": "400000 100000"}, "32", 4),
        ({"/sys/fs/cgroup/cpu.max": "400000 100000"}, "invalid", 4),
        ({"/sys/fs/cgroup/cpu.max": "400000 100000"}, "0", 4),
        (
            {
                "/proc/self/cgroup": "5:cpu:/legacy\n0::/pod/job",
                "/sys/fs/cgroup/cpu.max": "max 100000",
                "/sys/fs/cgroup/pod/cpu.max": "200000 100000",
                "/sys/fs/cgroup/pod/job/cpu.max": "400000 100000",
            },
            "",
            2,
        ),
        (
            {
                "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "-1",
                "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000",
            },
            "",
            16,
        ),
        (
            {
                "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "200000",
                "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000",
            },
            "",
            2,
        ),
    ],
)
def test_workers_respect_affinity_container_and_slurm_limits(
    monkeypatch, limits, allocation, expected
):
    def read_limit(path):
        if str(path) not in limits:
            raise FileNotFoundError(path)
        return limits[str(path)]

    monkeypatch.setattr(Path, "read_text", read_limit)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(16)))
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", allocation)

    assert SamplesReader.available_workers() == expected


@pytest.mark.parametrize(
    "description",
    [
        [1, None, "engine", "", "tokens", "counter", []],
        ["", 7, "engine", "", "tokens", "counter", []],
        ["", None, "engine", "", "tokens", "counter", [["key"]]],
        ["", None, "engine", "", "tokens", "counter", [["key", 7]]],
    ],
)
def test_invalid_compact_series_is_rejected(tmp_path, description):
    path = tmp_path / "metrics.jsonl"
    path.write_text(json.dumps({"format": "pam-metrics-v2", "series": [description]}))

    with pytest.raises(OSError, match="invalid series description"):
        SamplesReader.read([(str(path), "node")], 1)


@pytest.mark.parametrize(
    "points",
    [
        [[0, 1.0]],
        [[0, 1.0, 2.0, 3.0]],
        [[0, 1.0, 2.0], [0]],
        [[0, 1.0], [0, 2.0, 3.0, 4.0]],
    ],
)
def test_ragged_compact_points_are_rejected(tmp_path, points):
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        json.dumps(
            {
                "format": "pam-metrics-v2",
                "series": [["", None, "engine", "", "tokens", "counter", []]],
                "points": points,
            }
        )
    )

    with pytest.raises(OSError, match=r"not \(series, ts, value\)"):
        SamplesReader.read([(str(path), "node")], 1)
