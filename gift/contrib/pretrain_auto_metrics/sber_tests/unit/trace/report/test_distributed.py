import json
import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from unittest.mock import Mock

import pytest

import node_runner.src.trace.report.distributed as distributed_module
from node_runner.src.logger import Logger
from node_runner.src.trace.paths import TracePaths
from node_runner.src.trace.report.collect import TraceLogs
from node_runner.src.trace.report.backend import PythonSamples
from node_runner.src.trace.report.distributed import DistributedReport
from node_runner.src.trace.report.model import LabeledHistogram
from node_runner.src.trace.report.native import SampleSet
from node_runner.src.trace.report.prepared import (
    NodePreparation,
    PreparedSamples,
    make_plan,
)
from node_runner.src.trace.report.report import TraceReport
from node_runner.src.trace.report.stats import RunBuilder
from sber_tests.test_support.helpers import compact_metrics

pytestmark = pytest.mark.unit
NODES = ["mpimaster-0", "mpiworker-0"]


@pytest.fixture
def traces(tmp_path, monkeypatch):
    monkeypatch.setattr(Logger, "logger", logging.getLogger("test-distributed-report"))
    for node, shift, throughput in [
        (NODES[0], 0, [100, 0, 20, 0]),
        (NODES[1], 5, [0, 100, 0, 50]),
    ]:
        directory = tmp_path / "traces" / node
        directory.mkdir(parents=True)
        rows = []
        for i, offset in enumerate((0, 10, 60, 70)):
            for metric, kind, values, labels in [
                ("sglang:gen_throughput", "gauge", throughput, {}),
                ("sglang:generation_tokens_total", "counter", [100, 130, 3, 10], {}),
                (
                    "sglang:time_to_first_token_seconds_sum",
                    "histogram",
                    [0, 10, 0, 20],
                    {},
                ),
                (
                    "sglang:time_to_first_token_seconds_count",
                    "histogram",
                    [0, 2, 0, 3],
                    {},
                ),
                (
                    "sglang:time_to_first_token_seconds_bucket",
                    "histogram",
                    [0, 1, 0, 2],
                    {"le": "5"},
                ),
                (
                    "sglang:time_to_first_token_seconds_bucket",
                    "histogram",
                    [0, 2, 0, 3],
                    {"le": "+Inf"},
                ),
            ]:
                rows.append(
                    dict(
                        ts=1000 + offset + shift,
                        log_profile="evaluated",
                        source="engine",
                        endpoint=":30000",
                        model_name="model",
                        metric=metric,
                        kind=kind,
                        value=values[i],
                        labels=labels,
                    )
                )
            egress = {
                "shooter": "terminal_bench",
                "status_class": "2xx",
                "target": "rli",
            }
            for metric, values, labels in [
                ("pam_egress_request_duration_seconds_count", [1, 3, 3, 4], egress),
                ("pam_egress_request_duration_seconds_sum", [0.5, 1.5, 1.5, 2], egress),
                (
                    "pam_egress_request_duration_seconds_bucket",
                    [1, 3, 3, 4],
                    {**egress, "le": "+Inf"},
                ),
            ]:
                rows.append(
                    dict(
                        ts=1000 + offset + shift,
                        log_profile="evaluated",
                        source="obm_proxy",
                        endpoint=f":29999/{'first' if offset < 60 else 'second'}",
                        model_name="model",
                        metric=metric,
                        kind="histogram",
                        value=values[i],
                        labels=labels,
                    )
                )
            for gpu in range(19, -1, -1):
                rows.append(
                    dict(
                        ts=1000 + offset + shift,
                        log_profile="node",
                        source="nvidia_smi",
                        endpoint=f"gpu:{gpu}",
                        model_name=None,
                        metric="nvidia_smi:utilization_gpu",
                        kind="gauge",
                        value=10 if i % 2 else 90,
                        labels={"uuid": f"{node}-{gpu}"},
                    )
                )
        path = directory / "metrics-check.jsonl"
        path.write_text(compact_metrics(rows))
        marker = TracePaths.done_marker(path)
        marker.parent.mkdir()
        marker.touch()
    events = [
        dict(
            ts=1000,
            kind="job",
            event="start",
            event_id="job",
            name="job",
            global_nnodes=2,
        ),
        dict(
            ts=1007,
            kind="shooter",
            event="start",
            event_id="old",
            name="old",
            phase="single",
        ),
        dict(
            ts=1060,
            kind="job",
            event="start",
            event_id="restart",
            name="job",
            global_nnodes=2,
        ),
        dict(
            ts=1060,
            kind="shooter",
            event="start",
            event_id="open",
            name="open",
            phase="single",
        ),
    ]
    (tmp_path / "traces/mpimaster-0/events-check.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events)
    )
    return tmp_path


def controller(source, node):
    return DistributedReport(source, "check", node, NODES, is_master=node == NODES[0])


@pytest.mark.parametrize("node", NODES)
@pytest.mark.parametrize("stage", ["MERGE_HF_DONE", "INFERENCE_READY", "ROUTER_START"])
def test_startup_failure_skips_report_without_waiting(
    traces, monkeypatch, trace_report_upload, node, stage
):
    path = traces / "traces/mpimaster-0/events-check.jsonl"
    path.write_text(
        json.dumps(
            dict(
                ts=1000,
                kind="barrier",
                event="start",
                name=stage,
                event_id=f"barrier:{stage}",
            )
        )
        + "\n"
    )
    monkeypatch.setattr(DistributedReport, "WAIT_TIMEOUT", 0.01)
    report = controller(traces, node)
    report.start()

    report.close()

    assert not (report.directory / node / "ready.json").exists()
    assert not (traces / "traces/check.html").exists()
    trace_report_upload.assert_not_called()


def test_ready_inference_without_shooters_keeps_report(traces):
    path = traces / "traces/mpimaster-0/events-check.jsonl"
    event = dict(
        ts=1000, kind="barrier", name="ROUTER_START", event_id="barrier:ROUTER_START"
    )
    path.write_text(
        json.dumps(dict(event, event="start"))
        + "\n"
        + json.dumps(dict(event, ts=1001, event="end", status="ok"))
        + "\n"
    )
    report = controller(traces, NODES[0])
    report.nodes = [NODES[0]]
    report.start()

    report.close()

    assert (traces / "traces/check.html").exists()


def prepare_all(traces) -> tuple[TraceLogs, list, PreparedSamples]:
    logs = TraceLogs(traces / "traces")
    local = [NodePreparation(traces, "check", node, 1) for node in NODES]
    events = make_plan(logs, "check", [part.event_timestamps() for part in local])
    output = traces / "prepared"
    for node, part in zip(NODES, local, strict=True):
        part.write(output / node, events)
    return logs, events, PreparedSamples(output, NODES)


def test_prepared_statistics_equal_raw_traces_across_restarts(traces):
    logs, events, samples = prepare_all(traces)
    actual = RunBuilder("check", events, samples, logs.job_meta("check")).build()
    raw = SampleSet.read(traces / "traces", "check")
    expected = RunBuilder(
        "check", logs.events("check"), raw, logs.job_meta("check")
    ).build()

    assert asdict(actual) == asdict(expected)
    assert samples.node_rows(logs, "check") == raw.node_rows(logs, "check")
    assert actual.egress == [
        LabeledHistogram(
            labels=(
                ("shooter", "terminal_bench"),
                ("status_class", "2xx"),
                ("target", "rli"),
            ),
            count=14.0,
            total=7.0,
            buckets={math.inf: 14.0},
        )
    ]
    assert actual.job.peak_tok_s == 100
    assert actual.job.gen_tokens == 80
    assert actual.job.gpu_util_avg == 60
    assert [event.finish_ts for event in events] == [1015, 1075]


def test_engine_view_adds_up_nodes_and_node_view_keeps_them_apart(traces):
    logs, events, samples = prepare_all(traces)

    run = RunBuilder("check", events, samples, logs.job_meta("check")).build()

    assert run.series["engine"].throughput == {
        "evaluated": [(1000.0, 100.0), (1060.0, 35.0)]
    }
    assert run.series["node"].throughput == {
        "mpimaster-0": [(1000.0, 50.0), (1060.0, 10.0)],
        "mpiworker-0": [(1000.0, 50.0), (1060.0, 25.0)],
    }
    gpu = next(p for p in run.gpu_panels if p.metric == "nvidia_smi:utilization_gpu")
    per_node = {node: [(1000.0, 50.0), (1060.0, 50.0)] for node in NODES}
    assert gpu.series == {"engine": per_node, "node": per_node}


def test_worker_waits_until_master_publishes_html(
    traces, monkeypatch, trace_report_upload
):
    master, worker = [controller(traces, node) for node in NODES]
    master.start()
    rendering, release = threading.Event(), threading.Event()
    write = TraceReport.write

    def slow_write(self, **kwargs):
        rendering.set()
        assert release.wait(10)
        return write(self, **kwargs)

    monkeypatch.setattr(TraceReport, "write", slow_write)
    with ThreadPoolExecutor(2) as pool:
        workers = pool.submit(worker.close)
        masters = pool.submit(master.close)
        try:
            assert rendering.wait(10)
            assert not workers.done()
            assert not (traces / "traces/check.html").exists()
        finally:
            release.set()
        masters.result(timeout=10)
        workers.result(timeout=10)
    assert (traces / "traces/check.html").exists()
    assert (traces / "traces/check.summary.json").exists()
    trace_report_upload.assert_called_once_with(traces / "traces/check.html")


def test_restart_removes_failed_attempt_with_prepared_data(traces, monkeypatch):
    failed = controller(traces, NODES[0])
    failed.start()
    failed.nodes = [NODES[0]]
    monkeypatch.setattr(TraceReport, "write", Mock(return_value=None))
    failed.close()
    assert (failed.directory / NODES[0] / "prepared.json").exists()

    master = controller(traces, NODES[0])
    master.start()

    assert list(master.directory.iterdir()) == []


def test_missing_node_produces_incomplete_report_without_stale_summary(
    traces, monkeypatch
):
    monkeypatch.setattr(DistributedReport, "WAIT_TIMEOUT", 0.01)
    master = controller(traces, NODES[0])
    master.start()
    summary = traces / "traces/check.summary.json"
    summary.write_text('{"version": 2, "samples": 999}')
    master.close()

    html = (traces / "traces/check.html").read_text()
    assert "node analysis not received" in html
    assert "nodes with incomplete data" in html
    assert not summary.exists()


@pytest.mark.parametrize("filename", ["prepared.json", "gauges.npz"])
def test_corrupt_preparation_is_excluded_and_marked_incomplete(traces, filename):
    output = traces / "prepared"
    logs = TraceLogs(traces / "traces")
    part = NodePreparation(traces, "check", NODES[0], 1)
    events = make_plan(logs, "check", [part.event_timestamps()])
    part.write(output / NODES[0], events)
    broken = output / NODES[1]
    NodePreparation(traces, "check", NODES[1], 1).write(broken, events)
    (broken / filename).write_bytes(b"")

    samples = PreparedSamples(output, NODES, NODES)

    assert samples.missing_nodes == [NODES[1]]
    assert samples.nodes() == {NODES[0]}
    assert not samples.node_rows(logs, "check")[1].metrics_complete


def test_dead_master_does_not_block_worker_forever(traces, monkeypatch):
    master = controller(traces, NODES[0])
    master.start()
    monkeypatch.setattr(DistributedReport, "WAIT_TIMEOUT", 0.01)
    worker = controller(traces, NODES[1])

    with ThreadPoolExecutor(1) as pool:
        pool.submit(worker.close).result(timeout=5)

    assert not (traces / "traces/check.html").exists()


def test_failed_master_releases_waiting_worker(traces, monkeypatch):
    master, worker = [controller(traces, node) for node in NODES]
    master.start()

    def fail(self, **kwargs):
        raise OSError("report disk full")

    monkeypatch.setattr(TraceReport, "write", fail)
    with ThreadPoolExecutor(2) as pool:
        workers = pool.submit(worker.close)
        masters = pool.submit(master.close)
        masters.result(timeout=10)
        workers.result(timeout=10)
    assert json.loads((master.directory / "finished.json").read_text()) == {
        "html": None
    }
    assert not (traces / "traces/check.html").exists()


def test_master_failure_before_plan_releases_worker(traces, monkeypatch, caplog):
    master, worker = [controller(traces, node) for node in NODES]
    master.start()
    master.nodes = [NODES[0]]
    monkeypatch.setattr(
        distributed_module, "make_plan", Mock(side_effect=OSError("events unavailable"))
    )

    master.close()
    worker.close()

    assert "events unavailable" in caplog.text
    assert "Master finished the report before this node was prepared" in caplog.text
    assert not (master.directory / "plan.json").exists()
    assert not (worker.directory / NODES[1] / "prepared.json").exists()


@pytest.mark.parametrize("phase", ["read", "write"])
def test_node_preparation_failure_produces_partial_html(traces, monkeypatch, phase):
    master = controller(traces, NODES[0])
    master.start()
    master.nodes = [NODES[0]]
    failure = Mock(side_effect=OSError("trace storage unavailable"))
    if phase == "read":
        monkeypatch.setattr(PythonSamples, "read", failure)
    else:
        monkeypatch.setattr(NodePreparation, "write", failure)

    master.close()

    error = json.loads((master.directory / NODES[0] / "error.json").read_text())
    assert "trace storage unavailable" in error["error"]
    assert not (master.directory / NODES[0] / "prepared.json").exists()
    html = traces / "traces/check.html"
    assert "node analysis not received" in html.read_text()
    assert json.loads((master.directory / "finished.json").read_text()) == {
        "html": str(html)
    }
    assert not (traces / "traces/check.summary.json").exists()


def test_published_report_removes_prepared_data(traces):
    master = controller(traces, NODES[0])
    master.start()
    master.nodes = [NODES[0]]

    master.close()

    assert (traces / "traces/check.html").exists()
    assert not (master.directory / NODES[0] / "prepared.json").exists()
    assert not (master.directory / NODES[0] / "gauges.npz").exists()


def test_prepared_data_is_kept_when_nothing_was_published(
    traces, monkeypatch, trace_report_upload
):
    master = controller(traces, NODES[0])
    master.start()
    master.nodes = [NODES[0]]
    monkeypatch.setattr(TraceReport, "write", Mock(return_value=None))

    master.close()

    assert (master.directory / NODES[0] / "prepared.json").exists()
    assert json.loads((master.directory / "finished.json").read_text()) == {
        "html": None
    }
    trace_report_upload.assert_not_called()


def test_constant_and_single_sample_metrics_remain_in_statistics(traces):
    path = traces / "traces" / NODES[0] / "metrics-check.jsonl"
    rows = [
        dict(
            ts=ts,
            log_profile="evaluated",
            source="engine",
            endpoint=":30000",
            model_name="model",
            metric=metric,
            kind=kind,
            value=10,
        )
        for metric, kind, timestamps in [
            ("sglang:fixed_gauge", "gauge", [1000, 1010]),
            ("sglang:single_counter_total", "counter", [1000]),
        ]
        for ts in timestamps
    ]
    with path.open("a") as handle:
        handle.write(compact_metrics(rows))
    part = NodePreparation(traces, "check", NODES[0], 1)
    events = make_plan(part.logs, "check", [part.event_timestamps()])
    output = traces / "prepared"
    part.write(output / NODES[0], events)

    step = RunBuilder("check", events, part.samples, part.logs.job_meta("check")).grid(
        SampleSet.PANEL_MAX_POINTS
    )

    actual = PreparedSamples(output, [NODES[0]]).panels("engine", step)

    assert actual == part.samples.panels("engine", step)
    assert {stat.metric for stat in actual[1]} == {
        "sglang:fixed_gauge",
        "sglang:single_counter_total",
    }
