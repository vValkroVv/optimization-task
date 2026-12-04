import json
import os
import re
import shutil
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from node_runner.src.trace.metrics.model import (
    ENGINE_METRICS,
    NVIDIA_SMI_METRICS,
    ROUTER_METRICS,
)
from node_runner.src.trace.metrics.scraper import SCRAPE_INTERVAL_SECONDS
from node_runner.src.trace.paths import TracePaths
from node_runner.src.trace.report.report import TraceReport
from node_runner.src.trace.report.catalog import MetricCatalog
from node_runner.src.trace.report.native import SampleSet
from node_runner.src.trace.report.report import SUMMARY_VERSION

pytestmark = pytest.mark.perf

GIB = 1024**3
DATASET_BYTES = int(float(os.environ.get("PAM_TRACE_PERF_GIB", "0.2")) * GIB)
SECONDS_PER_GIB = 30.0
MINIMUM_BUDGET_SECONDS = 30.0
MAX_PAGE_BYTES = 32 * 1024 * 1024

JOB = "job-perf"
OLDER_JOBS = ("job-perf-older", "job-perf-oldest")
T0 = 1_700_000_000.0
IDLE_BETWEEN_RUNS_SECONDS = 3600.0
RUN_NAME = "perf-10b"
NODES = 8
NODE_NAMES = ("mpimaster-0", *(f"mpiworker-{index}" for index in range(1, NODES)))
GPUS_PER_NODE = 8
GPUS = NODES * GPUS_PER_NODE
ENGINE_ENDPOINTS = (":30000", ":30001")
ROUTER_ENDPOINT = ":40000"
BUCKETS = ("0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30", "+Inf")
SHOOTERS = 12
OLDER_PEAK_TOK_S = 1_500.0

GAUGE_BASE = 100.0
SWING_PERIOD = 7
COUNTER_RATE = 1000.0
HISTOGRAM_SUM_RATE = 10.0
HISTOGRAM_COUNT_RATE = 20.0
GPU_GAUGES = {
    "utilization.gpu": (85.0, 1.0),
    "utilization.memory": (60.0, 1.0),
    "memory.used": (70_000.0, 1.0),
    "memory.total": (81_920.0, 0.0),
    "temperature.gpu": (65.0, 1.0),
    "power.draw": (400.0, 1.0),
    "enforced.power.limit": (700.0, 0.0),
    "clocks.sm": (1_700.0, 1.0),
    "clocks_throttle_reasons.active": (0.0, 0.0),
}

ENGINE_INSTANCES = NODES * len(ENGINE_ENDPOINTS)
PEAK_GAUGE = ENGINE_INSTANCES * (GAUGE_BASE + SWING_PERIOD - 1)
METRIC_FAMILIES = len(ENGINE_METRICS) + len(ROUTER_METRICS) + len(NVIDIA_SMI_METRICS)
SECTIONS = (
    "What to check",
    "Summary",
    "Run timeline",
    "Metrics by shooter",
    "Attempts / restarts",
    "Engines and routers",
    "Pipeline barriers",
    "Model and launch",
    "Engine arguments",
    "Nodes and trace files",
    "GPU totals",
    "GPU per card",
    "Chart overlay",
    "Scraper catalog coverage",
    "All metrics",
    "Metric summary",
    "Metrics unchanged over the run",
    "Runs in this artifacts_path",
)


class Sample(NamedTuple):
    series: list[Any]
    base: float
    rate: float
    swing: float


def _series(
    profile: str,
    source: str,
    endpoint: str,
    metric: str,
    kind: str,
    labels: dict[str, str],
) -> list[Any]:
    return [
        profile,
        None,
        source,
        endpoint,
        metric,
        kind,
        [[name, value] for name, value in labels.items()],
    ]


def _process_samples(
    source: str, endpoint: str, catalog: dict[str, str]
) -> list[Sample]:
    def series(metric: str, kind: str, labels: dict[str, str]) -> list[Any]:
        return _series("evaluated", source, endpoint, metric, kind, labels)

    samples = []
    for metric, kind in catalog.items():
        if kind == "histogram":
            samples.append(
                Sample(series(f"{metric}_sum", kind, {}), 0.0, HISTOGRAM_SUM_RATE, 0.0)
            )
            samples.append(
                Sample(
                    series(f"{metric}_count", kind, {}), 0.0, HISTOGRAM_COUNT_RATE, 0.0
                )
            )
            samples.extend(
                Sample(
                    series(f"{metric}_bucket", kind, {"le": le}),
                    0.0,
                    HISTOGRAM_COUNT_RATE * index / len(BUCKETS),
                    0.0,
                )
                for index, le in enumerate(BUCKETS, 1)
            )
        elif kind == "counter":
            samples.append(Sample(series(metric, kind, {}), 0.0, COUNTER_RATE, 0.0))
        else:
            samples.append(Sample(series(metric, kind, {}), GAUGE_BASE, 0.0, 1.0))
    return samples


def _node_samples(node: str, *, router: bool) -> list[Sample]:
    samples = [
        sample
        for endpoint in ENGINE_ENDPOINTS
        for sample in _process_samples(MetricCatalog.ENGINE, endpoint, ENGINE_METRICS)
    ]
    if router:
        samples += _process_samples(
            MetricCatalog.ROUTER, ROUTER_ENDPOINT, ROUTER_METRICS
        )
    for index in range(GPUS_PER_NODE):
        labels = {"uuid": f"GPU-{node}-{index}"}
        for field, metric in NVIDIA_SMI_METRICS.items():
            base, swing = GPU_GAUGES[field]
            samples.append(
                Sample(
                    _series(
                        "node",
                        MetricCatalog.NVIDIA_SMI,
                        f"gpu:{index}",
                        metric,
                        "gauge",
                        labels,
                    ),
                    base,
                    0.0,
                    swing,
                )
            )
    return samples


def _batch(samples: list[Sample], *, first: bool) -> bytes:
    head = {
        "format": "pam-metrics-v2",
        "reset": first,
        "series": [sample.series for sample in samples] if first else [],
    }
    points = ",".join(f"[{index},%.3f,%.3f]" for index in range(len(samples)))
    dumped = json.dumps(head, separators=(",", ":"))[:-1]
    return f'\n{dumped},"points":[{points}]}}\n'.encode()


def _step_values(samples: list[Sample], step: int) -> tuple[float, ...]:
    ts = T0 + step * SCRAPE_INTERVAL_SECONDS
    phase = step % SWING_PERIOD
    return tuple(
        value
        for _, base, rate, swing in samples
        for value in (ts, base + rate * step + swing * phase)
    )


def _step_bytes(cluster: dict[str, list[Sample]], step: int) -> int:
    return sum(
        len(_batch(samples, first=False) % _step_values(samples, step))
        for samples in cluster.values()
    )


def _steps(cluster: dict[str, list[Sample]]) -> int:
    rough = max(2, DATASET_BYTES // _step_bytes(cluster, 0))
    return max(2, DATASET_BYTES // _step_bytes(cluster, rough // 2))


def _write_metrics(path: Path, samples: list[Sample], steps: int) -> None:
    dictionary, batch = _batch(samples, first=True), _batch(samples, first=False)
    with open(path, "wb", buffering=1024 * 1024) as handle:
        for step in range(steps):
            template = dictionary if step == 0 else batch
            handle.write(template % _step_values(samples, step))


def _events(trace_id: str, start: float, duration: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "kind": "job",
            "event": "start",
            "name": "job",
            "ts": start,
            "trace_id": trace_id,
            "event_id": "job",
            "run_name": RUN_NAME,
            "model_class": "gigachat",
            "model_size": "10b",
            "global_nnodes": NODES,
            "inference_args": {"tp": 8, "mem-fraction-static": 0.85},
        }
    ]
    span = duration / SHOOTERS
    for index in range(SHOOTERS):
        event_id = f"shooter:single:bench{index}:"
        rows.append(
            {
                "kind": "shooter",
                "event": "start",
                "name": f"bench{index}",
                "ts": start + span * index + 5,
                "trace_id": trace_id,
                "event_id": event_id,
                "phase": "single",
            }
        )
        rows.append(
            {
                "kind": "shooter",
                "event": "end",
                "name": f"bench{index}",
                "ts": start + span * (index + 1) - 5,
                "trace_id": trace_id,
                "event_id": event_id,
                "phase": "single",
                "status": "ok",
            }
        )
    rows.append(
        {
            "kind": "barrier",
            "event": "start",
            "name": "CLEANUP",
            "ts": start + duration - 4,
            "trace_id": trace_id,
            "event_id": "barrier:CLEANUP",
        }
    )
    rows.append(
        {
            "kind": "barrier",
            "event": "end",
            "name": "CLEANUP",
            "ts": start + duration - 2,
            "trace_id": trace_id,
            "event_id": "barrier:CLEANUP",
            "status": "ok",
        }
    )
    return rows


def _summary(start: float, duration: float) -> dict[str, Any]:
    return {
        "version": SUMMARY_VERSION,
        "start_ts": start,
        "end_ts": start + duration,
        "nodes": NODES,
        "gpus": GPUS,
        "samples": 1_000_000,
        "metrics": METRIC_FAMILIES,
        "engine_restarts": 0,
        "peak_tok_s": OLDER_PEAK_TOK_S,
        "peak_running": 1_200.0,
        "gen_tokens": 500_000_000.0,
        "prompt_tokens": 400_000_000.0,
        "gpu_util_avg": 80.0,
        "gpu_power_max": 390.0,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@dataclass(frozen=True)
class Dataset:
    artifacts: Path
    bytes: int
    steps: int
    series: int
    seconds: float


def _write_dataset(artifacts: Path) -> Dataset:
    traces = TracePaths.traces_dir(artifacts)
    cluster = {
        node: _node_samples(node, router=node == NODE_NAMES[0]) for node in NODE_NAMES
    }
    steps = _steps(cluster)
    started = time.perf_counter()
    for node, samples in cluster.items():
        node_dir = traces / node
        node_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = node_dir / f"metrics-{JOB}.jsonl"
        _write_metrics(metrics_path, samples, steps)
        marker = TracePaths.done_marker(metrics_path)
        marker.parent.mkdir(exist_ok=True)
        marker.touch()
    seconds = time.perf_counter() - started

    duration = (steps - 1) * SCRAPE_INTERVAL_SECONDS
    master = traces / NODE_NAMES[0]
    _write_jsonl(master / f"events-{JOB}.jsonl", _events(JOB, T0, duration))
    for index, older in enumerate(OLDER_JOBS, 1):
        start = T0 - index * (duration + IDLE_BETWEEN_RUNS_SECONDS)
        _write_jsonl(master / f"events-{older}.jsonl", _events(older, start, duration))
        if older == OLDER_JOBS[0]:
            (traces / f"{older}.summary.json").write_text(
                json.dumps(_summary(start, duration)), encoding="utf-8"
            )
    return Dataset(
        artifacts=artifacts,
        bytes=sum(path.stat().st_size for path in traces.rglob(f"metrics-{JOB}.jsonl")),
        steps=steps,
        series=sum(len(samples) for samples in cluster.values()),
        seconds=seconds,
    )


@dataclass(frozen=True)
class Report:
    dataset: Dataset
    path: Path
    page: str
    seconds: float

    @property
    def budget(self) -> float:
        return max(MINIMUM_BUDGET_SECONDS, SECONDS_PER_GIB * self.dataset.bytes / GIB)


CGROUP_MEMORY_LIMITS = (
    Path("/sys/fs/cgroup/memory.max"),
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
)


def _memory_limit() -> int:
    limit = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    for path in CGROUP_MEMORY_LIMITS:
        try:
            value = path.read_text().strip()
        except OSError:
            continue
        if value.isdecimal():
            limit = min(limit, int(value))
    return limit


def _skip_unless_measurable(basetemp: Path) -> None:
    if os.environ.get("NUMBA_DISABLE_JIT", "0") not in ("", "0"):
        pytest.skip("NUMBA_DISABLE_JIT: без скомпилированных ядер замер бессмыслен")
    if sys.gettrace() is not None:
        pytest.skip("под трассировкой (coverage, отладчик) время не измеряется")
    free = shutil.disk_usage(basetemp).free
    if free < DATASET_BYTES * 13 // 10:
        pytest.skip(
            f"в {basetemp} свободно {free / GIB:.1f} ГиБ, "
            f"набору на {DATASET_BYTES / GIB:.1f} ГиБ мало"
        )
    memory = _memory_limit()
    if memory < DATASET_BYTES * 3 // 2:
        pytest.skip(
            f"доступно {memory / GIB:.1f} ГиБ памяти, набору на "
            f"{DATASET_BYTES / GIB:.1f} ГиБ нужно в полтора раза больше"
        )


@pytest.fixture(scope="session")
def report(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Report]:
    _skip_unless_measurable(tmp_path_factory.getbasetemp())
    artifacts = tmp_path_factory.mktemp("trace-perf")
    try:
        dataset = _write_dataset(artifacts)
        started = time.perf_counter()
        path = TraceReport(artifacts).write(job_id=JOB, compare_runs=True)
        seconds = time.perf_counter() - started
        assert path is not None
        page = path.read_text(encoding="utf-8")
        print(
            f"\ntrace report: {dataset.bytes / GIB:.2f} ГиБ "
            f"({dataset.steps} скрейпов × {dataset.series} серий) записаны за "
            f"{dataset.seconds:.1f}с, отчёт собран за {seconds:.1f}с "
            f"({seconds / (dataset.bytes / GIB):.1f} с/ГиБ), "
            f"страница {len(page) / 1024**2:.1f} МиБ"
        )
        yield Report(dataset=dataset, path=path, page=page, seconds=seconds)
    finally:
        shutil.rmtree(artifacts, ignore_errors=True)


@pytest.fixture(scope="session")
def payloads(report: Report) -> dict[str, Any]:
    return {
        match.group(1): json.loads(match.group(2))
        for match in re.finditer(
            r"<script type='application/json' id='trace-data-([\w-]+)'>(.*?)</script>",
            report.page,
            re.DOTALL,
        )
    }


@pytest.fixture(scope="session")
def summary(report: Report) -> dict[str, Any]:
    path = TraceReport(report.dataset.artifacts).summary_path(JOB)
    return json.loads(path.read_text(encoding="utf-8"))


def _section(page: str, title: str) -> str:
    start = page.index(f"<h2>{title}</h2>")
    return page[start : page.index("</section>", start)]


def _rows(block: str) -> list[list[str]]:
    return [
        [re.sub(r"<[^>]+>", " ", cell).strip() for cell in cells]
        for cells in (
            re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.DOTALL)
            for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", block, re.DOTALL)
        )
    ]


def _kpi(page: str, label: str) -> str:
    match = re.search(rf"<b>([^<]*)</b><span>{re.escape(label)}</span>", page)
    assert match is not None, f"нет KPI {label!r}"
    return match.group(1)


def _panels(payloads: dict[str, Any]) -> list[dict[str, Any]]:
    return [payload for payload in payloads.values() if "title" in payload]


def _points(payload: dict[str, Any]) -> list[int]:
    return [
        len(points) for group in payload["hover"] for points in group["series"].values()
    ]


class TestGenerationTime:
    def test_report_fits_the_time_budget(self, report: Report) -> None:
        assert report.seconds < report.budget, (
            f"{report.dataset.bytes / GIB:.2f} ГиБ трассы собрались за "
            f"{report.seconds:.1f}с при бюджете {report.budget:.1f}с"
        )

    def test_the_dataset_is_as_large_as_ordered(self, report: Report) -> None:
        assert report.dataset.bytes == pytest.approx(DATASET_BYTES, rel=0.05)


class TestPageStaysBounded:
    def test_the_page_stays_within_its_size_cap(self, report: Report) -> None:
        assert len(report.page.encode()) < MAX_PAGE_BYTES

    def test_run_chart_series_are_downsampled(self, payloads: dict[str, Any]) -> None:
        points = _points(payloads["1"])

        assert points and max(points) <= SampleSet.MAX_POINTS

    def test_panel_series_are_downsampled(self, payloads: dict[str, Any]) -> None:
        points = [count for panel in _panels(payloads) for count in _points(panel)]

        assert points and max(points) <= SampleSet.PANEL_MAX_POINTS

    def test_panels_keep_at_most_the_largest_series(
        self, payloads: dict[str, Any]
    ) -> None:
        shown = [
            len(group["series"])
            for panel in _panels(payloads)
            for group in panel["hover"]
        ]

        assert shown and max(shown) <= SampleSet.PANEL_MAX_SERIES

    def test_every_chart_has_its_payload(
        self, report: Report, payloads: dict[str, Any]
    ) -> None:
        charts = set(re.findall(r"id='tooltip-([\w-]+)'", report.page))

        assert charts == set(payloads)


class TestPageStructure:
    def test_every_section_is_rendered(self, report: Report) -> None:
        titles = re.findall(r"<h2>(.*?)</h2>", report.page)

        assert [title for title in titles if title in SECTIONS] == list(SECTIONS)

    def test_the_page_is_closed(self, report: Report) -> None:
        assert report.page.startswith("<!DOCTYPE html>")
        assert report.page.endswith("</body></html>")
        assert report.page.count("<section") == report.page.count("</section>")

    def test_navigation_points_at_rendered_sections(self, report: Report) -> None:
        nav = re.search(r"<nav class='section-nav'>(.*?)</nav>", report.page, re.DOTALL)
        assert nav is not None

        assert re.findall(r"<a href='#section-([\w-]+)'>", nav.group(1)) == re.findall(
            r"<div id='section-([\w-]+)'", report.page
        )


class TestTraceIsFullyRead:
    def test_every_sample_is_counted(
        self, report: Report, summary: dict[str, Any]
    ) -> None:
        assert summary["samples"] == report.dataset.steps * report.dataset.series

    def test_the_run_has_no_findings(self, report: Report) -> None:
        assert "no obvious problems" in _section(report.page, "What to check")

    def test_every_node_is_listed(self, report: Report) -> None:
        rows = _rows(_section(report.page, "Nodes and trace files"))[1:]

        assert len(rows) == NODES
        assert {row[6] for row in rows} == {"fully written"}

    def test_every_gpu_is_listed(self, report: Report) -> None:
        rows = _rows(_section(report.page, "GPU per card"))[1:]

        assert len(rows) == GPUS
        assert _kpi(report.page, "GPUs in trace") == str(GPUS)

    def test_every_shooter_is_listed(self, report: Report) -> None:
        rows = [
            row
            for row in _rows(_section(report.page, "Metrics by shooter"))
            if row[0].startswith("bench")
        ]

        assert {row[0].split()[0] for row in rows} == {
            f"bench{index}" for index in range(SHOOTERS)
        }
        assert {row[3] for row in rows} == {"ok"}
        assert _kpi(report.page, "shooters") == str(SHOOTERS)
        assert _kpi(report.page, "failed") == "0"

    def test_peak_gauges_sum_every_engine(self, summary: dict[str, Any]) -> None:
        assert summary["peak_tok_s"] == PEAK_GAUGE
        assert summary["peak_running"] == PEAK_GAUGE

    def test_counters_are_summed_over_the_whole_run(
        self, report: Report, summary: dict[str, Any]
    ) -> None:
        expected = COUNTER_RATE * (report.dataset.steps - 1) * ENGINE_INSTANCES

        assert summary["gen_tokens"] == expected
        assert summary["prompt_tokens"] == expected

    def test_the_whole_scraper_catalog_reaches_the_report(
        self, report: Report, summary: dict[str, Any]
    ) -> None:
        rows = _rows(_section(report.page, "Scraper catalog coverage"))[1:]

        assert [(row[1], row[2]) for row in rows] == [
            (str(len(ENGINE_METRICS)), str(len(ENGINE_METRICS))),
            (str(len(ROUTER_METRICS)), str(len(ROUTER_METRICS))),
            (str(len(NVIDIA_SMI_METRICS)), str(len(NVIDIA_SMI_METRICS))),
        ]
        assert summary["metrics"] == METRIC_FAMILIES

    def test_older_runs_join_the_comparison(self, report: Report) -> None:
        rows = _rows(_section(report.page, "Runs in this artifacts_path"))[1:]

        assert [row[3] for row in rows] == [*reversed(OLDER_JOBS), JOB]
        assert rows[1][11] == f"{OLDER_PEAK_TOK_S:,.0f} (—)"
        assert rows[0][11] == "— (—)"
