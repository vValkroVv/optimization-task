import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from node_runner.src.trace.metrics.model import MetricSample
from node_runner.src.trace.metrics.stream import MetricsStream
from node_runner.src.trace.report.backend import PythonSamples
from node_runner.src.trace.report.collect import TraceLogs
from node_runner.src.trace.report.model import VIEWS
from node_runner.src.trace.report.reader import SamplesReader
from node_runner.src.trace.report.stats import RunBuilder
from sber_tests.test_support.helpers import compact_metrics

pytestmark = pytest.mark.unit


@pytest.fixture
def trace_case(tmp_path):
    events = [
        {"kind": "job", "event": "start", "ts": 100.0, "run_name": "experiment"},
        {
            "kind": "shooter",
            "event": "start",
            "event_id": "one",
            "name": "one",
            "phase": "single",
            "ts": 102.0,
        },
        {
            "kind": "shooter",
            "event": "end",
            "event_id": "one",
            "name": "one",
            "phase": "single",
            "status": "ok",
            "ts": 115.0,
        },
        {"kind": "job", "event": "start", "ts": 180.0},
        {
            "kind": "shooter",
            "event": "start",
            "event_id": "two",
            "name": "two",
            "phase": "scoring",
            "ts": 182.0,
        },
    ]
    rows = {}
    for node in ("a", "b"):
        samples = []
        for profile in ("evaluated", "scoring"):
            for ts, running, tokens in (
                (100.0, 1.0, 50.0),
                (105.0, 2.0, 80.0),
                (115.0, 3.0, 5.0),
                (180.0, 0.0, 2.0),
                (190.0, 1.0, 8.0),
            ):
                common = dict(
                    log_profile=profile,
                    model_name=None,
                    source="engine",
                    endpoint=":30001",
                    labels={},
                    ts=ts,
                )
                for metric, kind, value in (
                    ("sglang:num_running_reqs", "gauge", running),
                    ("sglang:gen_throughput", "gauge", running * 0.1),
                    ("sglang:generation_tokens_total", "counter", tokens),
                    ("sglang:prompt_tokens_total", "counter", tokens * 2.0),
                    (
                        "sglang:time_to_first_token_seconds_sum",
                        "histogram",
                        tokens * 0.3,
                    ),
                    ("sglang:time_to_first_token_seconds_count", "histogram", tokens),
                ):
                    samples.append(
                        MetricSample(**common, metric=metric, kind=kind, value=value)
                    )
                for bound, value in (
                    ("0.1", tokens * 0.5),
                    ("1", tokens * 0.8),
                    ("+Inf", tokens),
                ):
                    samples.append(
                        MetricSample(
                            **{**common, "labels": {"le": bound}},
                            metric="sglang:time_to_first_token_seconds_bucket",
                            kind="histogram",
                            value=value,
                        )
                    )
                if ts >= 105:
                    samples.append(
                        MetricSample(
                            **common,
                            metric="late_requests",
                            kind="counter",
                            value=tokens,
                        )
                    )
        for ts in (100.0, 115.0, 190.0):
            for metric, value in (
                ("nvidia_smi:utilization_gpu", 0.1),
                ("nvidia_smi:power_usage_watts", 130.0),
                ("nvidia_smi:clocks_throttle_reasons", 4.0),
            ):
                samples.append(
                    MetricSample(
                        log_profile="node",
                        model_name=None,
                        source="nvidia_smi",
                        endpoint="gpu:0",
                        labels={"uuid": "GPU-" + node},
                        ts=ts,
                        metric=metric,
                        kind="gauge",
                        value=value,
                    )
                )
        if node == "b":
            for sample in samples:
                sample.ts += 3.0
        samples.sort(key=lambda s: s.ts)
        rows[node] = samples
    return events, rows


def _write_case(
    path: Path, events: list[dict], rows: dict[str, list[MetricSample]]
) -> TraceLogs:
    for node, samples in rows.items():
        MetricsStream.setup(
            SimpleNamespace(artifacts_path=path, node_name=node, job_id="job")
        )
        MetricsStream.write(samples[: len(samples) // 2])
        MetricsStream.write(samples[len(samples) // 2 :])
        MetricsStream.close()
    (path / "traces/a/events-job.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events)
    )
    return TraceLogs(path / "traces")


@pytest.mark.parametrize("workers", [1, 64, None])
def test_jit_matches_saved_python_result_with_resets_windows_and_histograms(
    tmp_path, trace_case, workers
):
    from node_runner.src.trace.report.native import SampleSet

    logs = _write_case(tmp_path, *trace_case)
    expected = json.loads(
        (Path(__file__).parent / "fixtures/native_report.json").read_text()
    )
    paths = sorted(logs.traces_dir.glob("*/metrics-job.jsonl"))
    samples = SampleSet(
        PythonSamples.read([(str(path), path.parent.name) for path in paths], workers)
    )
    actual = RunBuilder(
        "job", logs.events("job"), samples, logs.job_meta("job")
    ).build()
    assert json.loads(json.dumps(dataclasses.asdict(actual))) == expected["run"]
    assert [
        dataclasses.asdict(row) for row in samples.node_rows(logs, "job")
    ] == expected["nodes"]


def test_python_window_can_move_backwards(tmp_path, trace_case):
    from node_runner.src.trace.report.native import SampleSet

    logs = _write_case(tmp_path, *trace_case)
    native = SampleSet.read(logs.traces_dir, "job")
    windows = json.loads(
        (Path(__file__).parent / "fixtures/native_report.json").read_text()
    )["windows"]
    for (start, end), expected in zip(
        ((180.0, 190.0), (102.0, 115.0), (105.0, 105.0)), windows, strict=True
    ):
        actual = native.window(start, end, {"evaluated"}).profile_rows()
        assert [dataclasses.asdict(row) for row in actual] == expected


def test_python_reader_handles_a_partial_batch_followed_by_restart(
    tmp_path, trace_case
):
    from node_runner.src.trace.report.native import SampleSet

    logs = _write_case(tmp_path, *trace_case)
    path = tmp_path / "traces/a/metrics-job.jsonl"
    with path.open("a") as handle:
        handle.write('{"format":"pam-metrics-v2","series":')
    MetricsStream.setup(
        SimpleNamespace(artifacts_path=tmp_path, node_name="a", job_id="job")
    )
    MetricsStream.write(
        [
            MetricSample(
                log_profile="evaluated",
                model_name="judge",
                source="engine",
                endpoint=":30002",
                metric="new_counter",
                kind="counter",
                labels={},
                ts=195.0,
                value=4.0,
            )
        ]
    )
    events, meta = logs.events("job"), logs.job_meta("job")
    native = SampleSet.read(logs.traces_dir, "job")
    actual = RunBuilder("job", events, native, meta).build()
    reference = json.loads(
        (Path(__file__).parent / "fixtures/native_report.json").read_text()
    )["run"]
    assert actual.job.samples == reference["job"]["samples"] + 1
    counter = next(row for row in actual.constants if row.metric == "new_counter")
    assert counter.delta == 0.0


@pytest.mark.parametrize(
    "record",
    [
        {
            "format": "pam-metrics-v2",
            "reset": True,
            "series": [],
            "points": [[7, 1.0, 1.0]],
        },
    ],
)
def test_python_reader_rejects_unsupported_records_instead_of_dropping_points(
    tmp_path, record
):
    from node_runner.src.trace.report.native import SampleSet

    directory = tmp_path / "traces/a"
    directory.mkdir(parents=True)
    (directory / "metrics-job.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(OSError, match="undefined series"):
        SampleSet.read(tmp_path / "traces", "job")


def test_automatic_pool_uses_available_cpus_within_slurm_allocation(monkeypatch):
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    available = SamplesReader.available_workers()
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "3")
    samples = PythonSamples.read([])
    assert samples.workers == min(available, 3)


@pytest.mark.parametrize("mean,expected", [(False, 16.0), (True, 8.0)])
def test_gauge_chart_uses_last_value_of_each_label_in_the_same_second(
    tmp_path, mean, expected
):
    path = tmp_path / "metrics.jsonl"
    records = [
        {"ts": 1.1, "value": 2, "metric": "running", "labels": {"rank": "0"}},
        {"ts": 1.2, "value": 3, "metric": "running", "labels": {"rank": "1"}},
        {"ts": 1.9, "value": 5, "metric": "running", "labels": {"rank": "0"}},
    ]
    path.write_text(compact_metrics(records))
    samples = PythonSamples.read([(str(path), "node")], 1)

    assert samples.series("running", "gauge", mean, 2.0) == [
        (("node", "", ""), [(1.0, expected)])
    ]


@pytest.mark.parametrize(("mean", "expected"), [(False, 40.0), (True, 20.0)])
def test_bins_of_two_nodes_merge_into_one_engine_line(mean, expected):
    from node_runner.src.trace.report.native import SampleSet

    nodes = [
        SampleSet.grouped({"a|:30005|judge": [(100.0, 5.0), (110.0, 15.0)]}, 20.0),
        SampleSet.grouped({"b|:30005|judge": [(105.0, 30.0)]}, 20.0),
    ]
    merged = {view: SampleSet.merged([node[view] for node in nodes]) for view in VIEWS}

    series, hidden = SampleSet.view_series(merged, mean, 240)

    assert series == {
        "engine": {"judge": [(100.0, expected)]},
        "node": {"a": [(100.0, 10.0)], "b": [(100.0, 30.0)]},
    }
    assert hidden == {"engine": 0, "node": 0}


def test_gpu_readings_stay_per_node_in_the_engine_view():
    from node_runner.src.trace.report.native import SampleSet

    parts = SampleSet.grouped(
        {"a|gpu:0|node": [(100.0, 50.0)], "a|gpu:1|node": [(100.0, 70.0)]},
        20.0,
        engines=False,
    )

    series, _ = SampleSet.view_series(parts, True, 240)

    assert series == {"engine": {"a": [(100.0, 60.0)]}, "node": {"a": [(100.0, 60.0)]}}
