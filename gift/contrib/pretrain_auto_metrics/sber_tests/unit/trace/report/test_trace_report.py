import json
import os
import re
import runpy
from pathlib import Path
from typing import Optional

import pytest

import node_runner.src.trace.report.report as report_module
from node_runner.src.trace.paths import TracePaths
from node_runner.src.trace.report.report import TraceReport
from node_runner.src.trace.report.catalog import MetricCatalog
from node_runner.src.trace.report.chart import Chart
from node_runner.src.trace.report.collect import TraceLogs
from node_runner.src.trace.report.model import Lane, LaneSegment, Run
from node_runner.src.trace.report.native import SampleSet
from node_runner.src.trace.report.stats import RunBuilder
from sber_tests.test_support.helpers import compact_metrics

pytestmark = pytest.mark.unit

JOB = "job-42"
T0 = 1_700_000_000.0
BUCKETS = ("0.1", "1.0", "+Inf")


def _event(kind: str, event: str, name: str, ts: float, **fields) -> dict:
    return {
        "kind": kind,
        "event": event,
        "name": name,
        "ts": ts,
        "trace_id": fields.pop("trace_id", JOB),
        "event_id": fields.pop("event_id", f"{kind}:{name}"),
        **fields,
    }


def _shooter(
    name: str,
    start: float,
    end: float,
    status: str = "ok",
    *,
    phase: str = "single",
    secondary_model: Optional[str] = None,
    **fields,
) -> list:
    event_id = f"shooter:{phase}:{name}:"
    return [
        _event(
            "shooter",
            "start",
            name,
            start,
            phase=phase,
            event_id=event_id,
            secondary_model=secondary_model,
        ),
        _event(
            "shooter",
            "end",
            name,
            end,
            phase=phase,
            status=status,
            event_id=event_id,
            **fields,
        ),
    ]


def _sample(metric: str, ts: float, value: float, **fields) -> dict:
    return {
        "log_profile": fields.pop("log_profile", "evaluated"),
        "model_name": None,
        "source": fields.pop("source", "engine"),
        "endpoint": fields.pop("endpoint", ":30001"),
        "metric": metric,
        "kind": fields.pop("kind", "gauge"),
        "labels": fields.pop("labels", {}),
        "ts": ts,
        "value": value,
    }


def _gpu(metric: str, ts: float, value: float, index: int = 0) -> dict:
    return _sample(
        metric,
        ts,
        value,
        log_profile="node",
        source="nvidia_smi",
        endpoint=f"gpu:{index}",
        labels={"uuid": f"GPU-{index}"},
    )


def _write(artifacts: Path, node: str, name: str, rows: list[dict]) -> Path:
    node_dir = artifacts / "traces" / node
    node_dir.mkdir(parents=True, exist_ok=True)
    path = node_dir / name
    with open(path, "a") as f:
        if name.startswith("metrics-"):
            f.write(compact_metrics(rows))
        else:
            f.writelines(json.dumps(row) + "\n" for row in rows)
    return path


def _write_events(artifacts: Path, rows: list[dict], node: str = "mpimaster-0") -> None:
    _write(artifacts, node, f"events-{JOB}.jsonl", rows)


def _touch_marker(metrics_path: Path) -> Path:
    marker = TracePaths.done_marker(metrics_path)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    return marker


def _write_samples(
    artifacts: Path, node: str, rows: list[dict], job_id: str = JOB
) -> None:
    _write(artifacts, node, f"metrics-{job_id}.jsonl", rows)
    _touch_marker(artifacts / "traces" / node / f"metrics-{job_id}.jsonl")


def _minimal_run(artifacts: Path, inference_args: Optional[dict] = None) -> None:
    job_fields = {"inference_args": inference_args} if inference_args else {}
    _write_events(
        artifacts,
        [
            _event(
                "job",
                "start",
                "job",
                T0,
                event_id="job",
                run_name="sft-7b",
                **job_fields,
            )
        ]
        + _shooter("mmlu_ru", T0 + 10, T0 + 70),
    )


def _build(artifacts: Path, **kwargs) -> str:
    path = TraceReport(artifacts).write(**kwargs)
    assert path is not None
    return path.read_text()


def _run(artifacts: Path) -> Run:
    logs = TraceLogs(artifacts / "traces")
    return RunBuilder(
        JOB,
        logs.events(JOB),
        SampleSet.read(artifacts / "traces", JOB),
        logs.job_meta(JOB),
    ).build()


def _engine_samples(artifacts: Path, node: str, start: int, end: int, **fields) -> None:
    _write_samples(
        artifacts,
        node,
        [
            _sample("sglang:num_running_reqs", T0 + ts, float(ts), **fields)
            for ts in range(start, end + 1, 10)
        ],
    )


def _section(page: str, title: str) -> str:
    start = page.index(f"<h2>{title}</h2>")
    return page[start : page.index("</section>", start)]


def _kpi(page: str, label: str) -> str:
    match = re.search(rf"<b>([^<]*)</b><span>{re.escape(label)}</span>", page)
    assert match is not None, f"нет KPI {label!r}"
    return match.group(1)


def _has_chart(page: str, metric: str) -> bool:
    return f"data-metric='{metric.lower()}'" in page


def _chart_payload(page: str, chart_id: str) -> dict:
    match = re.search(
        rf"<script type='application/json' id='trace-data-{chart_id}'>(.*?)</script>",
        page,
        re.DOTALL,
    )
    assert match is not None, f"нет payload графика {chart_id}"
    return json.loads(match.group(1))


def _main_chart_payload(page: str) -> dict:
    return _chart_payload(page, "1")


def _hover_group(payload: dict, prefix: str) -> dict:
    groups = [g for g in payload["hover"] if g["prefix"] == prefix]
    assert len(groups) == 1, f"группа {prefix!r}: {len(groups)}"
    return groups[0]


def _metric_row(page: str, metric: str) -> list[str]:
    return next(
        row for row in _rows(_section(page, "Metric summary"))[1:] if row[0] == metric
    )


def _rows(block: str) -> list[list[str]]:
    return [
        [re.sub(r"<[^>]+>", " ", cell).strip() for cell in cells]
        for cells in (
            re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.DOTALL)
            for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", block, re.DOTALL)
        )
    ]


def _open_shooter(name: str, start: float) -> list[dict]:
    return [
        _event(
            "shooter",
            "start",
            name,
            start,
            phase="single",
            event_id=f"shooter:single:{name}:",
        )
    ]


def _shooter_row(page: str, name: str) -> list[str]:
    return next(
        row
        for row in _rows(_section(page, "Metrics by shooter"))[1:]
        if row[0].startswith(name)
    )


class TestOpenEvents:
    def test_a_shooter_without_an_end_lasts_until_the_trace_ends(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + _open_shooter("mmlu", T0 + 10)
            + [_event("job", "end", "job", T0 + 110)],
        )
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample(
                    "sglang:generation_tokens_total", T0 + 20, 100.0, kind="counter"
                ),
                _sample(
                    "sglang:generation_tokens_total", T0 + 100, 700.0, kind="counter"
                ),
            ],
        )

        page = _build(tmp_path)
        row = _shooter_row(page, "mmlu")

        assert row[2] == "1m 30s"
        assert row[3] == "open"
        assert row[7] == "600"
        assert "for an open shooter “time” runs to the end" in page

    def test_an_open_shooter_of_a_dead_attempt_ends_with_its_attempt(
        self, tmp_path: Path
    ):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + _open_shooter("mmlu", T0 + 10)
            + [_event("job", "start", "job", T0 + 500, event_id="job")]
            + _shooter("gsm8k", T0 + 510, T0 + 600),
        )
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:gen_throughput", T0 + 20, 100.0),
                _sample("sglang:gen_throughput", T0 + 70, 100.0),
                _gpu("nvidia_smi:utilization_gpu", T0 + 505, 80.0),
                _sample("sglang:gen_throughput", T0 + 520, 300.0),
            ],
        )

        row = _shooter_row(_build(tmp_path), "mmlu")

        assert row[2] == "1m"
        assert row[8] == "100 / 100"


class TestRestartsStayOnOneRun:
    def test_second_job_start_becomes_a_second_attempt(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job", run_name="r")]
            + [
                _event(
                    "shooter",
                    "start",
                    "mmlu",
                    T0 + 10,
                    phase="single",
                    event_id="shooter:single:mmlu:",
                )
            ]
            + [_event("job", "start", "job", T0 + 500, event_id="job", run_name="r")]
            + _shooter("mmlu", T0 + 510, T0 + 600)
            + [
                _event("barrier", "start", "CLEANUP", T0 + 610),
                _event("barrier", "end", "CLEANUP", T0 + 611, status="ok"),
            ],
        )

        page = _build(tmp_path)

        assert _kpi(page, "restarts") == "1"
        attempts = _rows(_section(page, "Attempts / restarts"))[1:]
        assert [row[0] for row in attempts] == ["1", "2"]
        assert attempts[0][4] == "interrupted (restart)"
        assert attempts[1][4] == "completed"

    def test_an_attempt_that_died_before_its_first_event_is_still_a_restart(
        self, tmp_path: Path
    ):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + [_event("job", "start", "job", T0 + 500, event_id="job")]
            + _shooter("mmlu", T0 + 510, T0 + 600)
            + [
                _event("barrier", "start", "CLEANUP", T0 + 610),
                _event("barrier", "end", "CLEANUP", T0 + 611, status="ok"),
            ],
        )

        page = _build(tmp_path)

        assert _kpi(page, "restarts") == "1"
        attempts = _rows(_section(page, "Attempts / restarts"))[1:]
        assert [row[0] for row in attempts] == ["1", "2"]
        assert attempts[0][4] == "interrupted (restart)"
        assert attempts[1][4] == "completed"

    def test_repeated_event_id_in_one_attempt_is_two_events(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + _shooter("mmlu", T0 + 10, T0 + 20)
            + _shooter("mmlu", T0 + 30, T0 + 90),
        )

        page = _build(tmp_path)

        assert _kpi(page, "shooters") == "2"


class TestJobSelection:
    def test_report_is_named_after_the_job(self, tmp_path: Path):
        _minimal_run(tmp_path)

        path = TraceReport(tmp_path).write()

        assert path == tmp_path / "traces" / f"{JOB}.html"

    def test_an_explicit_job_id_wins_over_the_latest(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write(
            tmp_path,
            "mpimaster-0",
            "events-job-7.jsonl",
            [
                _event(
                    "job", "start", "job", T0 + 9000, event_id="job", trace_id="job-7"
                ),
                _event(
                    "shooter",
                    "start",
                    "gsm8k",
                    T0 + 9001,
                    phase="single",
                    trace_id="job-7",
                    event_id="s",
                ),
                _event(
                    "shooter",
                    "end",
                    "gsm8k",
                    T0 + 9002,
                    status="ok",
                    phase="single",
                    trace_id="job-7",
                    event_id="s",
                ),
            ],
        )

        assert TraceReport(tmp_path).write().name == "job-7.html"
        assert TraceReport(tmp_path).write(job_id=JOB).name == f"{JOB}.html"

    def test_the_latest_run_is_the_one_that_started_last(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")
        events = tmp_path / "traces" / "mpimaster-0"
        os.utime(events / f"events-{JOB}.jsonl", (T0, T0))
        os.utime(events / "events-job-7.jsonl", (T0 + 5000, T0 + 5000))

        assert TraceReport(tmp_path).write().name == f"{JOB}.html"

    def test_samples_of_another_job_do_not_leak_in(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path, "mpimaster-0", [_sample("sglang:gen_throughput", T0 + 20, 100.0)]
        )
        _write(
            tmp_path,
            "mpimaster-0",
            "metrics-job-7.jsonl",
            [_sample("sglang:gen_throughput", T0 + 20, 99999.0)],
        )

        assert _kpi(_build(tmp_path, job_id=JOB), "peak tok/s") == "100"


class TestPeakAcrossUnsynchronisedScrapers:
    def test_nodes_scraped_seconds_apart_still_add_up(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path, "mpimaster-0", [_sample("sglang:gen_throughput", T0 + 20, 100.0)]
        )
        _write_samples(
            tmp_path, "mpiworker-0", [_sample("sglang:gen_throughput", T0 + 23, 100.0)]
        )

        assert _kpi(_build(tmp_path), "peak tok/s") == "200"

    def test_the_chart_adds_up_instances_scraped_a_second_apart(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:gen_throughput", T0 + 20.1, 100.0, endpoint=":30001"),
                _sample("sglang:gen_throughput", T0 + 21.1, 100.0, endpoint=":30002"),
            ],
        )

        page = _build(tmp_path)
        series = _hover_group(_main_chart_payload(page), "throughput")["series"]

        assert _kpi(page, "peak tok/s") == "200"
        assert max(value for points in series.values() for _, value in points) == 200.0

    def test_a_stopped_engine_is_not_carried_into_the_next_phase(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path, "mpiworker-0", [_sample("sglang:gen_throughput", T0 + 20, 50.0)]
        )
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:gen_throughput", T0 + 200, 100.0),
                _sample("sglang:gen_throughput", T0 + 210, 100.0),
            ],
        )

        assert _kpi(_build(tmp_path), "peak tok/s") == "100"

    def test_a_dead_engine_stops_counting_after_two_ticks(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path, "mpiworker-0", [_sample("sglang:gen_throughput", T0 + 20, 500.0)]
        )
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:gen_throughput", T0 + 20, 100.0),
                _sample("sglang:gen_throughput", T0 + 60, 300.0),
            ],
        )

        assert _kpi(_build(tmp_path), "peak tok/s") == "600"


class TestNvidiaSmiAnalytics:
    def test_every_gpu_gets_a_row_with_its_peaks(self, tmp_path: Path):
        _minimal_run(tmp_path)
        rows = []
        for index in (0, 1):
            for tick, util in enumerate((10.0, 90.0)):
                ts = T0 + 10 + tick * 10
                rows += [
                    _gpu("nvidia_smi:utilization_gpu", ts, util, index),
                    _gpu("nvidia_smi:memory_used_mib", ts, 40000.0, index),
                    _gpu("nvidia_smi:memory_total_mib", ts, 81920.0, index),
                    _gpu("nvidia_smi:power_usage_watts", ts, 100.0 + util, index),
                    _gpu("nvidia_smi:power_limit_watts", ts, 400.0, index),
                    _gpu("nvidia_smi:temperature_celsius", ts, 50.0 + util / 2, index),
                ]
        _write_samples(tmp_path, "mpimaster-0", rows)

        page = _build(tmp_path)
        table = _rows(_section(page, "GPU per card"))[1:]

        assert [row[1] for row in table] == ["0", "1"]
        assert table[0][3] == "50.0 / 90.0"
        assert _kpi(page, "GPUs in trace") == "2"
        assert _kpi(page, "GPU power max") == "190.0 W"

    def test_idle_is_not_reported_as_throttling(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _gpu("nvidia_smi:clocks_throttle_reasons", T0 + 10, 0x1),
                _gpu("nvidia_smi:clocks_throttle_reasons", T0 + 20, 0x2),
            ],
        )

        page = _build(tmp_path)

        assert _kpi(page, "throttled GPUs") == "0"
        assert "no throttling" in page

    def test_peaks_of_a_metric_that_never_arrived_are_dashes(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _gpu("nvidia_smi:clocks_throttle_reasons", T0 + 10, 0x1, index=0),
                _gpu("nvidia_smi:clocks_throttle_reasons", T0 + 10, 0x1, index=1),
            ],
        )

        page = _build(tmp_path)

        assert _kpi(page, "GPUs in trace") == "2"
        assert _kpi(page, "util max, %") == "—"
        assert _kpi(page, "temp max") == "—"

    def test_a_real_throttle_reason_is_named(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _gpu("nvidia_smi:clocks_throttle_reasons", T0 + 10, 0x1),
                _gpu("nvidia_smi:clocks_throttle_reasons", T0 + 20, 0x4),
            ],
        )

        page = _build(tmp_path)

        assert _kpi(page, "throttled GPUs") == "1"
        assert "sw power cap" in page
        assert "gpu idle" not in page

    @pytest.mark.parametrize(
        ("second_mask", "expected"),
        [(0x4, "sw power cap"), (0xC, "sw power cap, hw slowdown")],
    )
    def test_one_reason_on_many_samples_is_listed_once(
        self, tmp_path: Path, second_mask: int, expected: str
    ):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _gpu("nvidia_smi:clocks_throttle_reasons", T0 + 10, 0x4),
                _gpu("nvidia_smi:clocks_throttle_reasons", T0 + 20, second_mask),
            ],
        )

        gpu = _rows(_section(_build(tmp_path), "GPU per card"))[1]

        assert gpu[15] == expected

    def test_a_full_catalog_leaves_no_missing_metrics(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _gpu(metric, T0 + 10 + tick * 10, float(tick))
                for metric in MetricCatalog.KNOWN_METRICS[MetricCatalog.NVIDIA_SMI]
                for tick in (0, 1)
            ]
            + [
                _sample("sglang:gen_throughput", T0 + 10 + tick * 10, float(tick))
                for tick in (0, 1)
            ],
        )

        coverage = _rows(_section(_build(tmp_path), "Scraper catalog coverage"))[1:]

        assert coverage[2][1] == coverage[2][2] == "9"
        assert coverage[2][3] == "—"

    def test_without_nvidia_smi_the_tab_says_so(self, tmp_path: Path):
        _minimal_run(tmp_path)

        assert "nvidia-smi left no samples" in _build(tmp_path)


class TestEveryMetricIsReported:
    def test_a_metric_the_report_never_heard_of_still_gets_a_panel(
        self, tmp_path: Path
    ):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:num_paused_reqs", T0 + 10, 1.0),
                _sample("sglang:num_paused_reqs", T0 + 20, 7.0),
            ],
        )

        page = _build(tmp_path)

        assert _metric_row(page, "sglang:num_paused_reqs")[1] == "gauge"
        assert _has_chart(page, "sglang:num_paused_reqs")

    def test_a_metric_that_never_moved_goes_to_the_constants_table(
        self, tmp_path: Path
    ):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:max_total_num_tokens", T0 + 10, 524288.0),
                _sample("sglang:max_total_num_tokens", T0 + 20, 524288.0),
            ],
        )

        page = _build(tmp_path)
        constants = _rows(_section(page, "Metrics unchanged over the run"))[1:]

        assert constants[0][1] == "sglang:max_total_num_tokens"
        assert constants[0][4] == "524,288 tok"

    def test_a_gauge_split_by_dp_rank_is_summed_not_overwritten(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample(
                    "sglang:num_running_reqs", T0 + 10, 4.0, labels={"dp_rank": "0"}
                ),
                _sample(
                    "sglang:num_running_reqs", T0 + 10, 6.0, labels={"dp_rank": "1"}
                ),
                _sample(
                    "sglang:num_running_reqs", T0 + 20, 1.0, labels={"dp_rank": "0"}
                ),
                _sample(
                    "sglang:num_running_reqs", T0 + 20, 1.0, labels={"dp_rank": "1"}
                ),
            ],
        )

        assert _kpi(_build(tmp_path), "peak running") == "10"

    def test_a_ratio_gauge_is_averaged_and_shown_in_percent(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:token_usage", T0 + 10, 0.4, labels={"dp_rank": "0"}),
                _sample("sglang:token_usage", T0 + 10, 0.6, labels={"dp_rank": "1"}),
                _sample("sglang:token_usage", T0 + 20, 0.1, labels={"dp_rank": "0"}),
                _sample("sglang:token_usage", T0 + 20, 0.1, labels={"dp_rank": "1"}),
            ],
        )

        usage = _metric_row(_build(tmp_path), "sglang:token_usage")

        assert usage[6] == "50.0 %"

    def test_a_counter_is_reported_as_a_rate_and_a_total(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:generation_tokens_total", T0 + 10, 0.0, kind="counter"),
                _sample(
                    "sglang:generation_tokens_total", T0 + 20, 1000.0, kind="counter"
                ),
            ],
        )

        row = _metric_row(_build(tmp_path), "sglang:generation_tokens_total")

        assert row[6] == "100.0/s"
        assert row[8] == "1,000"

    def test_histogram_quantiles_come_from_the_buckets(self, tmp_path: Path):
        _minimal_run(tmp_path)
        rows = []
        for tick, cumulative in enumerate(((0, 0, 0), (50, 90, 100))):
            ts = T0 + 10 + tick * 10
            for bucket, count in zip(BUCKETS, cumulative):
                rows.append(
                    _sample(
                        "sglang:time_to_first_token_seconds_bucket",
                        ts,
                        float(count),
                        kind="histogram",
                        labels={"le": bucket},
                    )
                )
            rows += [
                _sample(
                    "sglang:time_to_first_token_seconds_sum",
                    ts,
                    60.0 * tick,
                    kind="histogram",
                ),
                _sample(
                    "sglang:time_to_first_token_seconds_count",
                    ts,
                    100.0 * tick,
                    kind="histogram",
                ),
            ]
        _write_samples(tmp_path, "mpimaster-0", rows)

        row = _metric_row(_build(tmp_path), "sglang:time_to_first_token_seconds")

        assert row[9] == "100"
        assert row[10] == "0.1 s"
        assert row[11] == "1 s"

    def test_catalog_coverage_counts_what_arrived(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:num_running_reqs", T0 + 10, 1.0),
                _sample("sglang:num_running_reqs", T0 + 20, 2.0),
                _sample(
                    "smg_worker_pool_size",
                    T0 + 10,
                    2.0,
                    source="router",
                    endpoint=":8080",
                ),
            ],
        )

        coverage = _rows(_section(_build(tmp_path), "Scraper catalog coverage"))[1:]

        assert [row[1] for row in coverage] == ["1", "1", "0"]


def _other_run(
    artifacts: Path,
    job_id: str,
    start: float,
    run_name: str,
    inference_args: Optional[dict] = None,
) -> None:
    job_fields = {"inference_args": inference_args} if inference_args else {}
    _write(
        artifacts,
        "mpimaster-0",
        f"events-{job_id}.jsonl",
        [
            _event(
                "job",
                "start",
                "job",
                start,
                event_id="job",
                trace_id=job_id,
                run_name=run_name,
                **job_fields,
            ),
            _event(
                "shooter",
                "start",
                "mmlu_ru",
                start + 1,
                phase="single",
                trace_id=job_id,
                event_id="shooter:single:mmlu_ru:",
            ),
            _event(
                "shooter",
                "end",
                "mmlu_ru",
                start + 100,
                status="ok",
                phase="single",
                trace_id=job_id,
                event_id="shooter:single:mmlu_ru:",
            ),
            _event("barrier", "start", "CLEANUP", start + 101, trace_id=job_id),
            _event(
                "barrier", "end", "CLEANUP", start + 102, status="ok", trace_id=job_id
            ),
        ],
    )


class TestComparisonWithNeighbouringRuns:
    def test_the_tab_lists_every_run_oldest_first(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")

        page = _build(tmp_path, job_id=JOB, compare_runs=True)
        table = _rows(_section(page, "Runs in this artifacts_path"))[1:]

        assert [row[1] for row in table] == ["прошлый замер", "sft-7b"]
        assert [row[3] for row in table] == ["job-7", JOB]

    def test_the_reports_own_run_is_marked(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")

        page = _build(tmp_path, job_id=JOB, compare_runs=True)
        current = re.search(r"<tr class='current'>(.*?)</tr>", page, re.DOTALL)

        assert current is not None
        assert JOB in current.group(1)
        assert page.count("<tr class='current'>") == 1

    def test_deltas_are_counted_against_the_previous_run(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [_sample("sglang:gen_throughput", T0 + 20, 150.0)],
        )
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [_sample("sglang:gen_throughput", T0 - 4990, 100.0)],
            job_id="job-7",
        )
        TraceReport(tmp_path).write(job_id="job-7")

        table = _rows(
            _section(
                _build(tmp_path, job_id=JOB, compare_runs=True),
                "Runs in this artifacts_path",
            )
        )[1:]

        assert table[0][11] == "100 (—)"
        assert table[1][11] == "150 (+50)"

    def test_a_single_run_gets_no_comparison_tab(self, tmp_path: Path):
        _minimal_run(tmp_path)

        page = _build(tmp_path, job_id=JOB, compare_runs=True)

        assert "Run comparison" not in page

    def test_comparison_is_off_by_default(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")

        assert "Run comparison" not in _build(tmp_path, job_id=JOB)

    def test_neighbours_do_not_bring_their_metrics_into_this_report(
        self, tmp_path: Path
    ):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path, "mpimaster-0", [_sample("sglang:gen_throughput", T0 + 20, 1.0)]
        )
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")
        _write(
            tmp_path,
            "mpimaster-0",
            "metrics-job-7.jsonl",
            [_sample("sglang:num_paused_reqs", T0 - 4990, 5.0)],
        )

        page = _build(tmp_path, job_id=JOB, compare_runs=True)

        assert not _has_chart(page, "sglang:num_paused_reqs")
        assert "sglang:num_paused_reqs" not in _section(page, "Metric summary")


class TestEngineArgsInTheComparison:
    @pytest.mark.parametrize(
        "before, now, expected",
        [
            ({"tp-size": "8"}, {"tp-size": "16"}, "tp-size: 8 → 16"),
            ({"tp-size": "8"}, {"tp-size": "8"}, "unchanged"),
            (
                {"tp-size": "8"},
                {"tp-size": "8", "enable-mfu-metrics": "True"},
                "enable-mfu-metrics: unset → True",
            ),
            (None, {"tp-size": "8"}, "unknown"),
        ],
        ids=[
            "флаг изменился",
            "флаги те же",
            "флаг появился",
            "у прошлого прогона флагов нет",
        ],
    )
    def test_the_column_compares_args_with_the_previous_row(
        self,
        tmp_path: Path,
        before: Optional[dict],
        now: dict,
        expected: str,
    ):
        _minimal_run(tmp_path, inference_args=now)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер", inference_args=before)

        table = _rows(
            _section(
                _build(tmp_path, job_id=JOB, compare_runs=True),
                "Runs in this artifacts_path",
            )
        )[1:]

        assert table[1][-1] == expected

    def test_the_oldest_row_has_nothing_to_compare_with(self, tmp_path: Path):
        _minimal_run(tmp_path, inference_args={"tp-size": "16"})
        _other_run(
            tmp_path,
            "job-7",
            T0 - 5000,
            "прошлый замер",
            inference_args={"tp-size": "8"},
        )

        rows = _rows(
            _section(
                _build(tmp_path, job_id=JOB, compare_runs=True),
                "Runs in this artifacts_path",
            )
        )

        assert rows[0][-1] == "engine (Δ)"
        assert rows[1][-1] == "—"


class TestCountersSurviveARestart:
    @staticmethod
    def _counter(tmp_path: Path, values: list[float]) -> None:
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample(
                    "sglang:generation_tokens_total",
                    T0 + 10 + i * 10,
                    value,
                    kind="counter",
                )
                for i, value in enumerate(values)
            ],
        )

    def test_tokens_from_both_incarnations_are_counted(self, tmp_path: Path):
        self._counter(tmp_path, [0.0, 5000.0, 0.0, 6000.0])

        assert _kpi(_build(tmp_path), "gen tokens") == "11,000"

    def test_a_counter_without_a_restart_is_unchanged(self, tmp_path: Path):
        self._counter(tmp_path, [0.0, 4000.0, 9000.0])

        assert _kpi(_build(tmp_path), "gen tokens") == "9,000"

    def test_histogram_observations_survive_a_restart(self, tmp_path: Path):
        _minimal_run(tmp_path)
        rows = []
        for i, (count, total) in enumerate(
            ((0.0, 0.0), (40.0, 40.0), (0.0, 0.0), (30.0, 90.0))
        ):
            ts = T0 + 10 + i * 10
            rows += [
                _sample(
                    "sglang:time_to_first_token_seconds_count",
                    ts,
                    count,
                    kind="histogram",
                ),
                _sample(
                    "sglang:time_to_first_token_seconds_sum",
                    ts,
                    total,
                    kind="histogram",
                ),
            ]
        _write_samples(tmp_path, "mpimaster-0", rows)

        row = _metric_row(_build(tmp_path), "sglang:time_to_first_token_seconds")

        assert row[9] == "70"


class TestPrefixCacheShare:
    def test_cached_tokens_are_a_share_of_prompt_tokens(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample(metric, T0 + 10 + i * 10, value, kind="counter")
                for metric, values in (
                    ("sglang:prompt_tokens_total", (0.0, 4000.0)),
                    ("sglang:cached_tokens_total", (0.0, 1000.0)),
                )
                for i, value in enumerate(values)
            ],
        )

        assert _kpi(_build(tmp_path), "from prefix cache") == "25.0%"


class TestAggregatesUseRawSamples:
    def test_avg_and_min_are_not_taken_from_downsampled_peaks(self, tmp_path: Path):
        _minimal_run(tmp_path)
        values = [1000.0 if i % 10 == 0 else 0.0 for i in range(1000)]
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:num_running_reqs", T0 + 10 + i * 10, value)
                for i, value in enumerate(values)
            ],
        )

        row = _metric_row(_build(tmp_path), "sglang:num_running_reqs")

        assert row[4] == "0"
        assert row[5] == "100.0"
        assert row[6] == "1,000.0"


class TestShooterErrorIsVisible:
    def test_the_exception_line_lands_in_the_table(self, tmp_path: Path):
        traceback = (
            "Traceback (most recent call last):\n"
            '  File "run.py", line 3, in main\n'
            "    raise RuntimeError(...)\n"
            "RuntimeError: sglang returned 500 on /v1/completions"
        )
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job", run_name="sft-7b")]
            + _shooter("mmlu_ru", T0 + 10, T0 + 70, status="error", error=traceback),
        )

        page = _build(tmp_path)

        assert "RuntimeError: sglang returned 500 on /v1/completions" in page
        assert "<span class='err-line'" in page

    def test_an_error_without_text_adds_no_line(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + _shooter("mmlu_ru", T0 + 10, T0 + 70, status="error", error="\n   \n"),
        )

        page = _build(tmp_path)

        assert _kpi(page, "failed") == "1"
        assert "<span class='err-line'" not in page


class TestGpuStaysOffTheTimeline:
    def test_gpu_instances_are_not_gantt_rows(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:gen_throughput", T0 + 10, 1.0),
                _gpu("nvidia_smi:utilization_gpu", T0 + 10, 50.0, index=0),
                _gpu("nvidia_smi:utilization_gpu", T0 + 20, 60.0, index=1),
            ],
        )

        page = _build(tmp_path)
        components = _rows(_section(page, "Engines and routers"))[1:]

        assert [row[0] for row in components] == ["engine"]
        assert "gpu:0" not in _section(page, "Engines and routers")
        assert len(_rows(_section(page, "GPU per card"))[1:]) == 2


class TestModelLanes:
    def test_a_lane_counts_live_instances_of_a_model(self, tmp_path: Path):
        _minimal_run(tmp_path)
        judge = {"endpoint": ":30005", "log_profile": "judge-7b"}
        _engine_samples(tmp_path, "mpiworker-0", 0, 200, **judge)
        _engine_samples(tmp_path, "mpiworker-1", 100, 300, **judge)

        lanes = _run(tmp_path).lanes

        assert lanes["engine"] == [
            Lane(
                "judge-7b",
                [
                    LaneSegment(T0, T0 + 100, ("mpiworker-0 :30005",)),
                    LaneSegment(
                        T0 + 100,
                        T0 + 200,
                        ("mpiworker-0 :30005", "mpiworker-1 :30005"),
                    ),
                    LaneSegment(T0 + 200, T0 + 300, ("mpiworker-1 :30005",)),
                ],
            )
        ]
        assert lanes["node"] == [
            Lane("mpiworker-0", [LaneSegment(T0, T0 + 200, ("judge-7b :30005",))]),
            Lane(
                "mpiworker-1", [LaneSegment(T0 + 100, T0 + 300, ("judge-7b :30005",))]
            ),
        ]

    def test_an_unloaded_model_leaves_a_hole_in_its_lane(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpiworker-0",
            [
                _sample("sglang:num_running_reqs", T0 + ts, 1.0, log_profile="judge-7b")
                for ts in (*range(0, 101, 10), *range(400, 501, 10))
            ],
        )

        [lane] = _run(tmp_path).lanes["engine"]

        assert [(s.start_ts, s.end_ts) for s in lane.segments] == [
            (T0, T0 + 100),
            (T0 + 400, T0 + 500),
        ]

    def test_the_main_model_leads_and_nodes_sort_by_number(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _engine_samples(tmp_path, "mpiworker-10", 0, 100, log_profile="judge-7b")
        _engine_samples(tmp_path, "mpiworker-2", 50, 100)

        lanes = _run(tmp_path).lanes

        assert [lane.key for lane in lanes["engine"]] == ["evaluated", "judge-7b"]
        assert [lane.key for lane in lanes["node"]] == ["mpiworker-2", "mpiworker-10"]

    def test_a_short_segment_keeps_its_count_only_in_the_tooltip(self, tmp_path: Path):
        _minimal_run(tmp_path)
        judge = {"endpoint": ":30005", "log_profile": "judge-7b"}
        _engine_samples(tmp_path, "mpiworker-0", 0, 3000, **judge)
        _engine_samples(tmp_path, "mpiworker-1", 1000, 1060, **judge)

        timeline = _section(_build(tmp_path), "Run timeline")

        assert "<title>judge-7b ×2: 1m " in timeline
        assert ">×2</text>" not in timeline
        assert ">×1</text>" in timeline


class TestShootersOnTheCharts:
    def test_every_chart_marks_shooter_start_and_end(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _engine_samples(tmp_path, "mpimaster-0", 10, 30)

        page = _build(tmp_path)

        charts = re.findall(r"<svg viewBox.*?</svg>", page, re.DOTALL)
        assert len(charts) > 2
        for chart in charts:
            assert "<title>mmlu_ru: start</title>" in chart
            assert "<title>mmlu_ru: end</title>" in chart

    def test_the_legend_names_each_shooter_by_its_line_colour(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + _shooter("mmlu_ru", T0 + 10, T0 + 70)
            + _shooter("gsm8k", T0 + 30, T0 + 90),
        )
        _engine_samples(tmp_path, "mpimaster-0", 10, 90)

        page = _build(tmp_path)

        legend = re.findall(
            r"<span><i style='background:([^']+)'></i>([^<]+)</span>", page
        )
        assert [label for _, label in legend] == ["mmlu_ru", "gsm8k"]
        assert legend[0][0] != legend[1][0]
        events = _main_chart_payload(page)["events"]
        assert [(e["color"], e["label"]) for e in events] == legend
        for color, _ in legend:
            assert f"stroke='{color}' stroke-width='1.4'" in page


class TestViewSwitch:
    def test_each_metric_is_drawn_for_both_views(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _engine_samples(tmp_path, "mpimaster-0", 10, 30)
        _engine_samples(tmp_path, "mpiworker-0", 10, 30)

        page = _build(tmp_path)

        start = page.index("data-metric='sglang:num_running_reqs'")
        card = page[start : page.index("</details>", start)]
        charts = dict(re.findall(r"data-overlay-(engine|node)='(\d+)'", card))
        assert re.findall(r"data-view='(\w+)'", card) == ["engine", "node"]
        assert list(_chart_payload(page, charts["engine"])["hover"][0]["series"]) == [
            "evaluated model"
        ]
        assert list(_chart_payload(page, charts["node"])["hover"][0]["series"]) == [
            "mpimaster-0",
            "mpiworker-0",
        ]


class TestTornPairsDoNotInventEvents:
    def test_an_end_without_a_start_is_dropped(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [
                _event("job", "start", "job", T0, event_id="job", run_name="sft-7b"),
                _event(
                    "shooter",
                    "end",
                    "gsm8k",
                    T0 + 5,
                    phase="single",
                    status="ok",
                    event_id="shooter:single:gsm8k:",
                ),
            ]
            + _shooter("mmlu_ru", T0 + 10, T0 + 70),
        )

        page = _build(tmp_path)

        assert _kpi(page, "shooters") == "1"
        assert "gsm8k" not in page


class TestComparisonReadsSummariesNotSamples:
    def test_a_summary_is_written_next_to_the_report(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path, "mpimaster-0", [_sample("sglang:gen_throughput", T0 + 20, 7.0)]
        )

        TraceReport(tmp_path).write(job_id=JOB)
        summary = json.loads((tmp_path / "traces" / f"{JOB}.summary.json").read_text())

        assert summary["peak_tok_s"] == 7.0
        assert summary["nodes"] == 1

    def test_neighbour_samples_are_never_opened(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _minimal_run(tmp_path)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [_sample("sglang:gen_throughput", T0 - 4990, 100.0)],
            job_id="job-7",
        )
        TraceReport(tmp_path).write(job_id="job-7")

        report = TraceReport(tmp_path)
        opened: list[str] = []
        original = SampleSet.read
        monkeypatch.setattr(
            SampleSet,
            "read",
            lambda traces_dir, job_id: (
                opened.append(job_id),
                original(traces_dir, job_id),
            )[1],
        )
        report.write(job_id=JOB, compare_runs=True)

        assert opened == [JOB]

    def test_a_run_without_a_summary_shows_dashes_not_numbers(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")

        table = _rows(
            _section(
                _build(tmp_path, job_id=JOB, compare_runs=True),
                "Runs in this artifacts_path",
            )
        )[1:]

        assert table[0][1] == "прошлый замер"
        assert table[0][11] == "— (—)"
        assert table[0][10] == "—"

    def test_a_truncated_run_does_not_become_the_baseline(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write(
            tmp_path,
            "mpiworker-0",
            f"metrics-{JOB}.jsonl",
            [_sample("sglang:gen_throughput", T0 + 20, 5.0)],
        )

        assert TraceReport(tmp_path).write(job_id=JOB) is not None
        assert not (tmp_path / "traces" / f"{JOB}.summary.json").exists()

    def test_a_complete_run_is_written_even_without_waiting(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path, "mpiworker-0", [_sample("sglang:gen_throughput", T0 + 20, 5.0)]
        )

        TraceReport(tmp_path).write(job_id=JOB)

        assert (tmp_path / "traces" / f"{JOB}.summary.json").exists()


class TestMetricGrouping:
    def test_no_metric_matches_two_groups(self):
        ambiguous = {
            metric: sorted(
                title
                for title, needles in MetricCatalog.METRIC_GROUPS
                if any(needle in metric for needle in needles)
            )
            for metric in list(MetricCatalog.KNOWN_METRICS[MetricCatalog.ENGINE])
            + list(MetricCatalog.KNOWN_METRICS[MetricCatalog.ROUTER])
        }
        assert {m: g for m, g in ambiguous.items() if len(g) > 1} == {}

    @pytest.mark.parametrize(
        ("metric", "group"),
        [
            ("sglang:lora_pool_utilization", "LoRA"),
            ("sglang:pending_prealloc_token_usage", "KV-cache and memory"),
            ("sglang:num_decode_prealloc_queue_reqs", "PD disaggregation"),
            ("sglang:utilization", "Throughput"),
            ("sglang:num_retracted_requests_total", "Retractions and errors"),
            ("sglang:evicted_tokens_total", "KV-cache and memory"),
            ("sglang:num_grammar_aborted_total", "Grammar"),
            ("sglang:dp_cooperation_realtime_tokens_total", "EPLB and routing"),
            ("smg_worker_cb_state", "Router workers"),
            ("smg_worker_routing_keys_active", "Router workers"),
        ],
    )
    def test_a_metric_lands_in_its_subsystem(self, metric: str, group: str):
        assert MetricCatalog.group_of(metric) == group

    @pytest.mark.parametrize(
        ("family", "group"),
        [
            ("token_usage", "KV-cache and memory"),
            ("swa_", "KV-cache and memory"),
            ("routing_key", "EPLB and routing"),
            ("grammar", "Grammar"),
            ("spec_", "Speculative decoding"),
            ("lora", "LoRA"),
        ],
    )
    def test_a_family_does_not_split_across_groups(self, family: str, group: str):
        stray = {
            metric: MetricCatalog.group_of(metric)
            for metric in list(MetricCatalog.KNOWN_METRICS[MetricCatalog.ENGINE])
            + list(MetricCatalog.KNOWN_METRICS[MetricCatalog.ROUTER])
            if family in metric
            and metric.startswith("sglang:")
            and MetricCatalog.group_of(metric) != group
        }
        assert stray == {}

    def test_every_catalog_metric_has_a_group(self):
        orphans = [
            metric
            for metric in list(MetricCatalog.KNOWN_METRICS[MetricCatalog.ENGINE])
            + list(MetricCatalog.KNOWN_METRICS[MetricCatalog.ROUTER])
            if MetricCatalog.group_of(metric) not in MetricCatalog.group_order()
        ]
        assert orphans == []


class TestUnits:
    @pytest.mark.parametrize(
        ("metric", "kind", "unit"),
        [
            ("sglang:kv_transfer_latency_ms", "histogram", "ms"),
            ("sglang:kv_transfer_total_mb", "histogram", "MB"),
            ("sglang:kv_transfer_speed_gb_s", "histogram", "GB/s"),
            ("sglang:time_to_first_token_seconds", "histogram", "s"),
            ("sglang:prompt_tokens_histogram", "histogram", ""),
            ("sglang:eplb_balancedness", "histogram", ""),
            ("sglang:token_usage", "gauge", "%"),
            ("nvidia_smi:utilization_gpu", "gauge", "%"),
            ("sglang:generation_tokens_total", "counter", "/s"),
        ],
    )
    def test_unit_of(self, metric: str, kind: str, unit: str):
        assert MetricCatalog.unit_of(metric, kind) == unit


class TestBrokenFilesDegradeTheReport:
    def test_a_torn_last_line_does_not_kill_the_build(self, tmp_path: Path):
        _minimal_run(tmp_path)
        path = _write(
            tmp_path,
            "mpimaster-0",
            f"metrics-{JOB}.jsonl",
            [_sample("sglang:gen_throughput", T0 + 10, 42.0)],
        )
        with open(path, "a") as f:
            f.write('{"source":"engi')

        assert _kpi(_build(tmp_path), "peak tok/s") == "42"

    def test_a_trace_without_a_single_readable_row_writes_nothing(self, tmp_path: Path):
        node_dir = tmp_path / "traces" / "mpimaster-0"
        node_dir.mkdir(parents=True)
        (node_dir / f"events-{JOB}.jsonl").write_text("\n")

        assert TraceReport(tmp_path).write() is None

    def test_a_traces_dir_without_trace_files_writes_nothing(self, tmp_path: Path):
        (tmp_path / "traces").mkdir()

        assert TraceReport(tmp_path).write() is None

    def test_a_record_without_an_id_is_not_an_event(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + [_event("shooter", "start", "битый", T0 + 5, event_id=None)]
            + _shooter("mmlu_ru", T0 + 10, T0 + 70),
        )

        page = _build(tmp_path)

        assert _kpi(page, "shooters") == "1"
        assert "битый" not in page

    def test_a_node_dir_of_another_job_is_not_in_the_table(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write(
            tmp_path,
            "mpiworker-9",
            "events-job-7.jsonl",
            [_event("job", "start", "job", T0, event_id="job", trace_id="job-7")],
        )

        page = _build(tmp_path, job_id=JOB)
        nodes = _rows(_section(page, "Nodes and trace files"))[1:]

        assert [row[0] for row in nodes] == ["mpimaster-0"]

    def test_a_node_without_the_done_marker_is_flagged(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write(
            tmp_path,
            "mpiworker-0",
            f"metrics-{JOB}.jsonl",
            [_sample("sglang:gen_throughput", T0 + 10, 1.0)],
        )

        page = _build(tmp_path)

        assert "the node did not mark the end of recording" in page

    def test_a_node_with_the_marker_is_reported_complete(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path, "mpiworker-0", [_sample("sglang:gen_throughput", T0 + 10, 1.0)]
        )

        assert "the node did not mark the end of recording" not in _build(tmp_path)

    def test_an_empty_artifacts_path_writes_nothing(self, tmp_path: Path):
        assert TraceReport(tmp_path).write() is None
        assert TraceReport.generate(artifacts_path=tmp_path) is None

    def test_a_failing_build_never_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _minimal_run(tmp_path)
        monkeypatch.setattr(
            report_module.ReportPage,
            "render",
            lambda self: (_ for _ in ()).throw(RuntimeError("boom")),
        )

        assert TraceReport.generate(artifacts_path=tmp_path) is None


class TestEngineLifetime:
    def test_a_gap_in_samples_counts_as_an_engine_restart(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [_sample("sglang:gen_throughput", T0 + i * 10, 1.0) for i in range(5)]
            + [
                _sample("sglang:gen_throughput", T0 + 600 + i * 10, 1.0)
                for i in range(5)
            ],
        )

        page = _build(tmp_path)

        assert _kpi(page, "engine restarts") == "1"
        assert len(_rows(_section(page, "Engines and routers"))[1:]) == 2

    def test_a_stop_between_phases_is_not_a_restart(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job", run_name="sft-7b")]
            + _shooter("mmlu_ru", T0 + 10, T0 + 70, phase="single")
            + _shooter("gsm8k", T0 + 700, T0 + 800, phase="parallel"),
        )
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [_sample("sglang:gen_throughput", T0 + i * 10, 1.0) for i in range(8)]
            + [
                _sample("sglang:gen_throughput", T0 + 690 + i * 10, 1.0)
                for i in range(12)
            ],
        )

        page = _build(tmp_path)

        assert _kpi(page, "engine restarts") == "0"
        assert len(_rows(_section(page, "Engines and routers"))[1:]) == 2


class TestUntrustedTextIsEscaped:
    def test_a_run_name_cannot_close_the_script_tag(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [
                _event(
                    "job",
                    "start",
                    "job",
                    T0,
                    event_id="job",
                    run_name="</script><script>alert(1)</script>",
                )
            ]
            + _shooter("<img src=x onerror=alert(2)>", T0 + 10, T0 + 20),
        )

        page = _build(tmp_path)

        assert "<script>alert(1)" not in page
        assert "<img src=x" not in page
        assert "&lt;img src=x onerror=alert(2)&gt;" in page
        assert page.count("<script") == page.count("</script>")


class TestStandaloneEntrypoint:
    def test_main_rebuilds_the_report_from_artifacts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ):
        _minimal_run(tmp_path)
        monkeypatch.setattr("sys.argv", ["report", str(tmp_path)])

        assert TraceReport.main() == 0
        assert (tmp_path / "traces" / f"{JOB}.html").exists()
        assert capsys.readouterr().out.strip().endswith(f"{JOB}.html")

    def test_main_accepts_an_explicit_job_id(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ):
        _minimal_run(tmp_path)
        monkeypatch.setattr("sys.argv", ["report", str(tmp_path), JOB])

        assert TraceReport.main() == 0
        assert capsys.readouterr().out.strip().endswith(f"{JOB}.html")

    def test_main_reports_that_nothing_was_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ):
        monkeypatch.setattr("sys.argv", ["report", str(tmp_path)])

        assert TraceReport.main() == 1
        assert "was not written" in capsys.readouterr().err

    def test_main_rejects_a_wrong_argument_count(
        self, monkeypatch: pytest.MonkeyPatch, capsys
    ):
        monkeypatch.setattr("sys.argv", ["report"])

        assert TraceReport.main() == 2
        assert "usage:" in capsys.readouterr().err

    def test_python_m_returns_the_exit_code(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ):
        _minimal_run(tmp_path)
        monkeypatch.setattr("sys.argv", ["report", str(tmp_path)])

        with pytest.raises(SystemExit) as exit_info:
            runpy.run_module("node_runner.src.trace.report", run_name="__main__")

        assert exit_info.value.code == 0
        assert (tmp_path / "traces" / f"{JOB}.html").exists()

    def test_importing_entrypoint_does_not_generate_a_report(
        self, tmp_path, monkeypatch
    ):
        _minimal_run(tmp_path)
        monkeypatch.setattr("sys.argv", ["report", str(tmp_path)])

        runpy.run_module(
            "node_runner.src.trace.report.__main__", run_name="report_entrypoint"
        )

        assert not (tmp_path / "traces" / f"{JOB}.html").exists()


class TestRunsWithoutEvents:
    @pytest.mark.parametrize(
        "mode,with_shooter,warns",
        [
            ("autometrics", False, True),
            ("inference", False, False),
            ("autometrics", True, False),
        ],
    )
    def test_only_an_autometrics_run_without_shooters_warns_about_missing_evaluation(
        self, tmp_path: Path, mode, with_shooter, warns
    ):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job", mode=mode)]
            + (_shooter("mmlu_ru", T0 + 10, T0 + 70) if with_shooter else [])
            + [
                _event("barrier", "start", "CLEANUP", T0 + 80),
                _event("barrier", "end", "CLEANUP", T0 + 81, status="ok"),
            ],
        )

        findings = _section(_build(tmp_path), "What to check")

        assert ("no shooter start events" in findings) is warns
        assert (
            "a successful job exit does not confirm that the measurement ran"
            in findings
        ) is warns

    def test_metrics_alone_still_make_a_report(self, tmp_path: Path):
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:gen_throughput", T0 + 10, 100.0),
                _sample("sglang:gen_throughput", T0 + 20, 150.0),
            ],
        )

        page = _build(tmp_path)

        assert _kpi(page, "peak tok/s") == "150"
        assert "no shooter events" in page
        assert "Attempts / restarts" not in page


class TestACleanRunIsSaidToBeClean:
    def test_a_run_without_problems_says_so(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job", run_name="sft-7b")]
            + _shooter("mmlu_ru", T0 + 10, T0 + 70)
            + [
                _event("barrier", "start", "CLEANUP", T0 + 80),
                _event("barrier", "end", "CLEANUP", T0 + 81, status="ok"),
            ],
        )
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _gpu("nvidia_smi:utilization_gpu", T0 + 10 + tick * 10, util)
                for tick, util in enumerate((10.0, 90.0))
            ],
        )

        findings = _section(_build(tmp_path), "What to check")

        assert "no obvious problems" in findings
        assert "warning" not in findings


class TestPhasesAreVisibleOnTheTimeline:
    def test_a_phase_gets_its_band(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + [
                _event(
                    "phase", "start", "single", T0 + 5, phase="single", event_id="ph"
                ),
                _event(
                    "phase", "end", "single", T0 + 80, phase="single", event_id="ph"
                ),
            ]
            + _shooter("mmlu_ru", T0 + 10, T0 + 70),
        )

        page = _build(tmp_path)

        assert "#5b9fd718" in page


class TestJudgeShootersAreMarked:
    def test_a_scoring_shooter_is_labelled(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + _shooter("mmlu_ru", T0 + 10, T0 + 70, phase="scoring"),
        )

        page = _build(tmp_path)

        assert "mmlu_ru (scoring)" in page

    def test_a_parallel_shooter_with_a_judge_is_labelled(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + _shooter(
                "mmlu_ru",
                T0 + 10,
                T0 + 70,
                phase="parallel",
                secondary_model="judge-7b",
            )
            + _shooter("gsm8k", T0 + 10, T0 + 70, phase="parallel"),
        )

        page = _build(tmp_path)

        assert "mmlu_ru (judge)" in page
        assert "gsm8k" in page


class TestPanelsStayReadable:
    def test_only_the_largest_series_are_drawn(self, tmp_path: Path):
        _minimal_run(tmp_path)
        for index in range(17):
            _write_samples(
                tmp_path,
                f"mpiworker-{index}",
                [
                    _sample(
                        "sglang:num_running_reqs",
                        T0 + 10 + tick * 10,
                        float(index + tick),
                    )
                    for tick in (0, 1)
                ],
            )

        page = _build(tmp_path)

        assert "showing the 16 largest series of 17" in page
        assert _metric_row(page, "sglang:num_running_reqs")[3] == "17"

    def test_the_main_chart_is_cut_the_same_way(self, tmp_path: Path):
        _minimal_run(tmp_path)
        for index in range(17):
            _write_samples(
                tmp_path,
                f"mpiworker-{index}",
                [
                    _sample(
                        "sglang:cache_hit_rate",
                        T0 + 10 + tick * 10,
                        0.01 * (index + tick),
                    )
                    for tick in (0, 1)
                ],
            )

        page = _build(tmp_path)

        timeline = _section(page, "Run timeline")
        assert "cache hit, %" in timeline
        assert "largest series shown: 16 of 17" in timeline
        cache_hit = _hover_group(_chart_payload(page, "2"), "cache hit")
        assert len(cache_hit["series"]) == 16

    def test_each_tooltip_group_is_bound_to_its_panel(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:gen_throughput", T0 + 20, 100.0),
                _sample("sglang:num_running_reqs", T0 + 20, 4.0),
                _sample("sglang:num_queue_reqs", T0 + 20, 1.0),
                _sample("sglang:cache_hit_rate", T0 + 20, 0.5),
            ],
        )

        payload = _main_chart_payload(page := _build(tmp_path))

        throughput = _hover_group(payload, "throughput")
        running = _hover_group(payload, "running")
        queue = _hover_group(payload, "queue")
        cache_hit = _hover_group(payload, "cache hit")
        assert all(g["y0"] < g["y1"] for g in payload["hover"])
        assert (running["y0"], running["y1"]) == (queue["y0"], queue["y1"])
        assert throughput["y1"] <= running["y0"] < running["y1"] <= cache_hit["y0"]
        assert "group.y0 !== undefined" in page

    def test_the_tooltip_hides_points_older_than_the_series_step(self, tmp_path: Path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + _shooter("mmlu", T0 + 10, T0 + 6 * 3600),
        )
        _write_samples(
            tmp_path, "mpimaster-0", [_sample("sglang:gen_throughput", T0 + 20, 100.0)]
        )

        page = _build(tmp_path)

        main, panel = _main_chart_payload(page), _chart_payload(page, "3")
        span = main["t1"] - main["t0"]
        assert span == pytest.approx(6 * 3600 - 10)
        assert main["stale"] == pytest.approx(2 * span / 2000)
        assert panel["stale"] == pytest.approx(2 * span / 240)
        assert "nearest(series, t, data.stale)" in page

    def test_a_short_run_keeps_the_scrape_window_as_the_floor(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path, "mpimaster-0", [_sample("sglang:gen_throughput", T0 + 20, 100.0)]
        )

        assert _main_chart_payload(_build(tmp_path))["stale"] == 20.0

    def test_a_metric_outside_the_catalog_goes_to_the_other_group(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:совсем_новая_метрика", T0 + 10, 1.0),
                _sample("sglang:совсем_новая_метрика", T0 + 20, 2.0),
            ],
        )

        page = _build(tmp_path)

        assert f"<h4>{MetricCatalog.OTHER_GROUP}</h4>" in page
        assert _has_chart(page, "sglang:совсем_новая_метрика")


class TestHistogramsWithoutTheirParts:
    @staticmethod
    def _histogram(tmp_path: Path, rows: list[dict]) -> str:
        _minimal_run(tmp_path)
        _write_samples(tmp_path, "mpimaster-0", rows)
        return _build(tmp_path)

    @staticmethod
    def _hist_sample(metric: str, ts: float, value: float, **fields) -> dict:
        return _sample(
            f"sglang:time_to_first_token_seconds_{metric}",
            ts,
            value,
            kind="histogram",
            **fields,
        )

    @pytest.mark.parametrize(
        ("counts", "sums"),
        [((0.0, 40.0), None), ((40.0, 40.0), (10.0, 10.0))],
        ids=["без сумм", "счётчик не растёт"],
    )
    def test_ttft_is_not_invented(
        self,
        tmp_path: Path,
        counts: tuple[float, float],
        sums: Optional[tuple[float, float]],
    ):
        rows = [
            self._hist_sample("count", T0 + 20 + i * 10, value)
            for i, value in enumerate(counts)
        ]
        if sums is not None:
            rows += [
                self._hist_sample("sum", T0 + 20 + i * 10, value)
                for i, value in enumerate(sums)
            ]

        shooter = _rows(_section(self._histogram(tmp_path, rows), "Metrics by shooter"))

        assert shooter[1][11] == "— s"

    def test_a_bucket_without_a_readable_le_is_ignored(self, tmp_path: Path):
        rows = []
        for tick, cumulative in enumerate(((0, 0, 0), (50, 90, 100))):
            ts = T0 + 20 + tick * 10
            for bucket, count in zip(BUCKETS, cumulative):
                rows.append(
                    self._hist_sample("bucket", ts, float(count), labels={"le": bucket})
                )
            rows += [
                self._hist_sample("bucket", ts, 999.0, labels={"le": "почти ноль"}),
                self._hist_sample("bucket", ts, 999.0),
                self._hist_sample("sum", ts, 60.0 * tick),
                self._hist_sample("count", ts, 100.0 * tick),
            ]

        row = _metric_row(
            self._histogram(tmp_path, rows), "sglang:time_to_first_token_seconds"
        )

        assert row[10] == "0.1 s"
        assert row[11] == "1 s"

    def test_quantiles_are_not_invented_from_idle_buckets(self, tmp_path: Path):
        rows = []
        for tick in (0, 1):
            ts = T0 + 20 + tick * 10
            rows += [
                self._hist_sample("bucket", ts, 0.0, labels={"le": bucket})
                for bucket in BUCKETS
            ]
            rows += [
                self._hist_sample("sum", ts, 60.0 * tick),
                self._hist_sample("count", ts, 100.0 * tick),
            ]

        row = _metric_row(
            self._histogram(tmp_path, rows), "sglang:time_to_first_token_seconds"
        )

        assert row[9] == "100"
        assert row[10] == "—"

    def test_a_histogram_without_role_suffixes_stays_one_metric(self, tmp_path: Path):
        page = self._histogram(
            tmp_path,
            [
                _sample("sglang:странная_гистограмма", T0 + 20, 1.0, kind="histogram"),
                _sample("sglang:странная_гистограмма", T0 + 30, 2.0, kind="histogram"),
            ],
        )
        constants = _rows(_section(page, "Metrics unchanged over the run"))[1:]

        assert [row[1] for row in constants] == ["sglang:странная_гистограмма"]


class TestCountersFromOneScrape:
    def test_a_repeated_scrape_does_not_inflate_the_rate(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:generation_tokens_total", ts, value, kind="counter")
                for ts, value in (
                    (T0 + 10, 0.0),
                    (T0 + 10, 0.0),
                    (T0 + 20, 1000.0),
                )
            ],
        )

        row = _metric_row(_build(tmp_path), "sglang:generation_tokens_total")

        assert row[6] == "100.0/s"
        assert row[8] == "1,000"


class TestShooterCountersStartAtTheWindowEdge:
    def test_cached_baselines_survive_overlaps_profile_changes_and_rewinds(
        self, tmp_path
    ):
        metric = "sglang:generation_tokens_total"
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample(
                    metric, T0 + ts, ts * scale, kind="counter", log_profile=profile
                )
                for profile, scale in (("evaluated", 10), ("scoring", 100))
                for ts in range(0, 51, 10)
            ],
        )
        samples = SampleSet.read(tmp_path / "traces", JOB)
        first = samples.window(T0 + 11, T0 + 31, {"evaluated"})

        assert first.counter_delta(metric) == 200
        for start, end, profiles, expected in (
            (11, 21, {"scoring"}, 1000),
            (21, 41, None, 2200),
            (1, 11, {"evaluated"}, 100),
        ):
            assert (
                samples.window(T0 + start, T0 + end, profiles).counter_delta(metric)
                == expected
            )
        assert first.counter_delta(metric) == 200

    @pytest.mark.parametrize("offset", [0, 1])
    def test_each_shooter_counts_from_its_previous_scrape(self, tmp_path, offset):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + _shooter("mmlu", T0 + offset, T0 + 100 + offset)
            + _shooter("gsm8k", T0 + 110 + offset, T0 + 210 + offset),
        )
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample(
                    "sglang:generation_tokens_total",
                    T0 + ts,
                    float(ts * 100),
                    kind="counter",
                )
                for ts in range(0, 221, 10)
            ],
        )

        page = _build(tmp_path)

        assert _shooter_row(page, "mmlu")[7] == "10,000"
        assert _shooter_row(page, "gsm8k")[7] == "10,000"

    def test_histograms_use_the_baseline_but_gauges_stay_inside_the_window(
        self, tmp_path
    ):
        family = "sglang:time_to_first_token_seconds"
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample(f"{family}_{role}", T0 + ts, value, kind="histogram")
                for role, points in (
                    ("sum", [(10, 100), (20, 102), (30, 110)]),
                    ("count", [(10, 10), (20, 11), (30, 12)]),
                )
                for ts, value in points
            ]
            + [
                _sample("sglang:gen_throughput", T0 + ts, value)
                for ts, value in ((10, 999), (20, 100), (30, 100))
            ],
        )

        window = SampleSet.read(tmp_path / "traces", JOB).window(
            T0 + 11, T0 + 31, {"evaluated"}
        )

        assert window.histogram_mean(family) == 5
        assert window.gauge_stat("sglang:gen_throughput", "mean") == 100


class TestAJudgeOnTheSamePortKeepsTheBaseline:
    def test_gauges_follow_the_current_process_on_a_reused_port(self, tmp_path):
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:gen_throughput", T0 + ts, value, log_profile=profile)
                for ts, value, profile in (
                    (0, 100, "evaluated"),
                    (10, 10, "scoring"),
                    (20, 120, "evaluated"),
                )
            ],
        )

        samples = SampleSet.read(tmp_path / "traces", JOB)

        assert samples.gauge_stat("sglang:gen_throughput", "max") == 120

    def test_the_next_shooter_and_job_keep_their_counter_baselines(self, tmp_path):
        _write_events(
            tmp_path,
            [_event("job", "start", "job", T0, event_id="job")]
            + _shooter("mmlu_ru", T0 + 1, T0 + 61)
            + _shooter("gsm8k", T0 + 71, T0 + 121, phase="scoring")
            + _shooter("arc", T0 + 131, T0 + 191),
        )
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample(
                    "sglang:generation_tokens_total",
                    T0 + ts,
                    value,
                    kind="counter",
                    log_profile=profile,
                )
                for ts, value, profile in (
                    (10, 0.0, "evaluated"),
                    (20, 5000.0, "evaluated"),
                    (60, 9000.0, "evaluated"),
                    (80, 0.0, "scoring"),
                    (120, 900.0, "scoring"),
                    (140, 1000.0, "evaluated"),
                    (180, 3000.0, "evaluated"),
                )
            ],
        )

        page = _build(tmp_path)

        assert _shooter_row(page, "arc")[7] == "3,000"
        assert _kpi(page, "gen tokens") == "12,900"


class TestALazyCounterCountsItsFirstValue:
    @pytest.mark.parametrize("gauge_times", [(10, 20, 30, 40, 50, 60), (0,)])
    def test_a_single_abort_is_not_lost(self, tmp_path, gauge_times):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [_sample("sglang:gen_throughput", T0 + ts, 100.0) for ts in gauge_times]
            + [
                _sample(
                    "sglang:num_aborted_requests_total", T0 + ts, 1.0, kind="counter"
                )
                for ts in (40, 50, 60)
            ],
        )

        page = _build(tmp_path)

        assert _shooter_row(page, "mmlu_ru")[16] == "1"
        _, constants = SampleSet.read(tmp_path / "traces", JOB).panels(
            MetricCatalog.ENGINE, 20.0
        )
        assert (
            next(
                s for s in constants if s.metric == "sglang:num_aborted_requests_total"
            ).delta
            == 1
        )

    def test_a_large_counter_on_the_first_scrape_remains_a_baseline(self, tmp_path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample(
                    "sglang:generation_tokens_total", T0 + ts, value, kind="counter"
                )
                for ts, value in ((20, 1_000_000.0), (30, 1_000_500.0))
            ],
        )

        assert _kpi(_build(tmp_path), "gen tokens") == "500"


def _egress(
    start: str, ts: float, labels: dict, count: float, total: float, buckets: dict
) -> list[dict]:
    family = "pam_egress_request_duration_seconds"
    proxy = {"source": "obm_proxy", "endpoint": f":29999/{start}", "kind": "histogram"}
    return [
        _sample(f"{family}_count", T0 + ts, count, labels=labels, **proxy),
        _sample(f"{family}_sum", T0 + ts, total, labels=labels, **proxy),
    ] + [
        _sample(
            f"{family}_bucket", T0 + ts, value, labels={**labels, "le": le}, **proxy
        )
        for le, value in buckets.items()
    ]


class TestExternalServices:
    def test_requests_are_counted_by_service_shooter_and_status_from_the_proxy_start(
        self, tmp_path
    ):
        _minimal_run(tmp_path)
        ok = {"shooter": "terminal_bench", "status_class": "2xx", "target": "rli"}
        failed = {**ok, "status_class": "5xx"}
        unanswered = {
            "shooter": "bfcl",
            "status_class": "transport_error",
            "target": "search",
        }
        _write_samples(
            tmp_path,
            "mpimaster-0",
            _egress("first", 20, ok, 3, 1.5, {"0.1": 0, "1.0": 3, "+Inf": 3})
            + _egress("first", 30, ok, 5, 4.5, {"0.1": 0, "1.0": 4, "+Inf": 5})
            + _egress("first", 30, failed, 1, 0.05, {"0.1": 1, "1.0": 1, "+Inf": 1})
            + _egress("second", 40, ok, 6, 5.0, {"0.1": 0, "1.0": 5, "+Inf": 6})
            + _egress(
                "second", 50, unanswered, 2, 120.0, {"0.1": 0, "1.0": 0, "+Inf": 2}
            ),
        )

        rows = _rows(_section(_build(tmp_path), "External services"))

        assert rows == [
            ["service", "shooter", "status", "requests", "share"]
            + ["time avg", "p50", "p90", "p99"],
            ["rli", "terminal_bench", "2xx", "11", "91.7%"]
            + ["0.864 s", "0.65 s", "1 s", "1 s"],
            ["rli", "terminal_bench", "5xx", "1", "8.3%"]
            + ["0.05 s", "0.05 s", "0.09 s", "0.099 s"],
            ["search", "bfcl", "transport_error", "2", "100.0%"]
            + ["60.0 s", "1 s", "1 s", "1 s"],
        ]

    def test_a_run_without_external_requests_has_no_such_section(self, tmp_path):
        _minimal_run(tmp_path)
        _engine_samples(tmp_path, "mpimaster-0", 0, 60)

        assert "<h2>External services</h2>" not in _build(tmp_path)


class TestReportPublication:
    @pytest.mark.parametrize("existing", [False, True])
    def test_interrupted_html_write_preserves_the_previous_report(
        self, tmp_path, monkeypatch, existing
    ):
        _minimal_run(tmp_path)
        report = TraceReport(tmp_path)
        path = tmp_path / "traces" / f"{JOB}.html"
        previous = _build(tmp_path) if existing else None
        write_text = Path.write_text

        def interrupted_write(target, content, **kwargs):
            if target.name.endswith(".html.tmp"):
                write_text(target, content[:20], **kwargs)
                raise OSError("write interrupted")
            return write_text(target, content, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "write_text", interrupted_write)
            with pytest.raises(OSError, match="write interrupted"):
                report.write(job_id=JOB)

        assert (path.read_text() if path.exists() else None) == previous
        assert not list(path.parent.glob("*.html.tmp"))
        assert report.write(job_id=JOB) == path
        assert path.read_text().endswith("</html>")


class TestCompletionMarkers:
    def test_the_marker_allows_a_summary(self, tmp_path):
        _minimal_run(tmp_path)
        metrics = _write(
            tmp_path,
            "mpiworker-0",
            f"metrics-{JOB}.jsonl",
            [_sample("sglang:gen_throughput", T0 + 20, 5.0)],
        )
        _touch_marker(metrics)

        report = TraceReport(tmp_path)
        page = report.write(job_id=JOB).read_text()

        assert report.summary_path(JOB).exists()
        assert "data may be truncated" not in page


class TestBrokenSummariesDoNotBreakComparison:
    @pytest.mark.parametrize(
        "payload", ["{ недописанный", "[]"], ids=["битый json", "не объект"]
    )
    def test_a_summary_that_cannot_be_read_is_ignored(
        self, tmp_path: Path, payload: str
    ):
        _minimal_run(tmp_path)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")
        (tmp_path / "traces" / "job-7.summary.json").write_text(payload)

        table = _rows(
            _section(
                _build(tmp_path, job_id=JOB, compare_runs=True),
                "Runs in this artifacts_path",
            )
        )[1:]

        assert table[0][11] == "— (—)"

    def test_a_summary_of_another_version_is_ignored(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [_sample("sglang:gen_throughput", T0 - 4990, 100.0)],
            job_id="job-7",
        )
        TraceReport(tmp_path).write(job_id="job-7")
        summary = tmp_path / "traces" / "job-7.summary.json"
        payload = json.loads(summary.read_text())
        payload["version"] = report_module.SUMMARY_VERSION + 1
        summary.write_text(json.dumps(payload))

        table = _rows(
            _section(
                _build(tmp_path, job_id=JOB, compare_runs=True),
                "Runs in this artifacts_path",
            )
        )[1:]

        assert table[0][11] == "— (—)"

    def test_a_neighbour_without_events_is_not_a_run(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")
        _other_run(tmp_path, "job-8", T0 - 3000, "позапрошлый замер")
        _write(
            tmp_path,
            "mpimaster-0",
            "metrics-job-9.jsonl",
            [_sample("sglang:gen_throughput", T0 - 100, 1.0)],
        )

        table = _rows(
            _section(
                _build(tmp_path, job_id=JOB, compare_runs=True),
                "Runs in this artifacts_path",
            )
        )[1:]

        assert [row[3] for row in table] == ["job-7", "job-8", JOB]


def _svg_overflow(page: str) -> list[str]:
    over = []
    for svg in re.findall(r"<svg viewBox[^>]*>.*?</svg>", page, re.DOTALL):
        width = float(re.match(r"<svg viewBox='0 0 (\d+)", svg).group(1))
        for attrs, body in re.findall(r"<text ([^>]*)>(.*?)</text>", svg, re.DOTALL):
            label = re.sub(r"<[^>]+>", "", re.sub(r"<title>.*?</title>", "", body))
            shown = dict(re.findall(r"([\w-]+)='([^']*)'", attrs))
            text_w = Chart._text_w(label, float(shown.get("font-size", 12)))
            x, anchor = float(shown["x"]), shown.get("text-anchor", "start")
            left = x - text_w if anchor == "end" else x - text_w / 2
            left = left if anchor in ("end", "middle") else x
            if left < 0 or left + text_w > width:
                over.append(label)
    return over


class TestLabelsStayInsideTheChart:
    @staticmethod
    def _long_named_run(tmp_path: Path) -> str:
        node = (
            "mpimaster-with-a-really-long-kubernetes-hostname-of-the-statefulset-pod-0"
        )
        _write(
            tmp_path,
            node,
            f"events-{JOB}.jsonl",
            [_event("job", "start", "job", T0, event_id="job")]
            + _shooter("mmlu_ru", T0 + 10, T0 + 300),
        )
        _write_samples(
            tmp_path,
            node,
            [
                _sample(
                    "sglang:gen_throughput",
                    T0 + 20 + tick * 10,
                    100.0 + tick,
                    endpoint=f":{30001 + index}",
                )
                for index in range(3)
                for tick in range(3)
            ],
        )
        return _build(tmp_path, job_id=JOB)

    def test_no_label_leaves_its_chart(self, tmp_path: Path):
        assert _svg_overflow(self._long_named_run(tmp_path)) == []

    def test_a_shortened_label_keeps_its_full_text_on_hover(self, tmp_path: Path):
        page = self._long_named_run(tmp_path)

        assert "…" in page
        assert (
            "<title>mpimaster-with-a-really-long-kubernetes-hostname-of-the-statefulset-pod-0"
            "</title>"
        ) in page

    def test_a_plain_run_needs_no_shortening(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:gen_throughput", T0 + 20, 100.0),
                _sample("sglang:gen_throughput", T0 + 30, 150.0),
            ],
        )

        page = _build(tmp_path)

        assert _svg_overflow(page) == []
        assert "…" not in _section(page, "Run timeline")


class TestLegendMatchesTheLines:
    @staticmethod
    def _run_with_queue(tmp_path: Path) -> str:
        _minimal_run(tmp_path)
        for node in ("mpimaster-0", "mpiworker-0"):
            _write_samples(
                tmp_path,
                node,
                [
                    _sample(metric, T0 + 20 + tick * 10, base + tick)
                    for metric, base in (
                        ("sglang:num_running_reqs", 5.0),
                        ("sglang:num_queue_reqs", 1.0),
                    )
                    for tick in range(3)
                ],
            )
        return _section(_build(tmp_path), "Run timeline")

    @staticmethod
    def _swatches(chart: str) -> dict[str, str]:
        return {
            label: color
            for color, label in re.findall(
                r"rx='2' fill='([^']+)'/><text[^>]*font-size='11'>([^<]+)</text>", chart
            )
        }

    def test_every_legend_swatch_lands_on_a_line(self, tmp_path: Path):
        chart = self._run_with_queue(tmp_path)
        marks = set(re.findall(r"stroke='([^']+)' stroke-width='1.7'", chart))
        marks |= set(re.findall(r"r='2.5' fill='([^']+)'", chart))

        assert set(self._swatches(chart).values()) - marks == set()

    def test_queue_shares_the_colour_and_differs_by_dash(self, tmp_path: Path):
        chart = self._run_with_queue(tmp_path)
        swatches = self._swatches(chart)
        running = swatches["running req (mpimaster-0)"]

        assert swatches["queue (mpimaster-0)"] == running
        assert (
            f"stroke='{running}' stroke-width='1.7' stroke-dasharray='7 4'/>" in chart
        )


class TestComparisonMeasuresOneWindow:
    def test_a_neighbour_keeps_the_window_of_its_own_report(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:gen_throughput", T0 - 5200 + tick * 10, 100.0)
                for tick in range(51)
            ],
            job_id="job-7",
        )
        TraceReport(tmp_path).write(job_id="job-7")

        table = _rows(
            _section(
                _build(tmp_path, job_id=JOB, compare_runs=True),
                "Runs in this artifacts_path",
            )
        )[1:]

        assert table[0][5] == "8m 20s (—)"


class TestHistogramAverage:
    def test_avg_is_weighted_by_observations(self, tmp_path: Path):
        _minimal_run(tmp_path)
        rows = []
        for tick, (count, total) in enumerate(
            ((0.0, 0.0), (1.0, 10.0), (100.0, 109.0))
        ):
            ts = T0 + 20 + tick * 10
            rows += [
                _sample(
                    f"sglang:time_to_first_token_seconds_{role}",
                    ts,
                    value,
                    kind="histogram",
                )
                for role, value in (("count", count), ("sum", total))
            ]
        _write_samples(tmp_path, "mpimaster-0", rows)

        row = _metric_row(_build(tmp_path), "sglang:time_to_first_token_seconds")

        assert row[9] == "100"
        assert row[5] == "1.09 s"
        assert (row[4], row[6]) == ("1 s", "10.0 s")


class TestLastValueIsOneInstance:
    def test_last_shows_one_instance_and_the_caption_says_so(self, tmp_path: Path):
        _minimal_run(tmp_path)
        for node, value, shift in (("mpimaster-0", 7.0, 0), ("mpiworker-0", 3.0, 10)):
            _write_samples(
                tmp_path,
                node,
                [
                    _sample(
                        "sglang:num_running_reqs", T0 + 20 + shift + tick * 10, value
                    )
                    for tick in range(2)
                ],
            )
        page = _build(tmp_path)

        assert _metric_row(page, "sglang:num_running_reqs")[7] == "3"
        assert "last is the last sample of one instance, not a sum over all" in page


class TestHistogramSeriesSplitByLabels:
    @pytest.mark.parametrize(
        ("family", "label", "values"),
        (
            ("sglang:time_to_first_token_seconds", "worker_addr", ("w-0", "w-1")),
            ("sglang:per_stage_req_latency_seconds", "stage", ("prefill", "decode")),
        ),
    )
    def test_both_label_groups_land_on_one_line(
        self, tmp_path: Path, family: str, label: str, values: tuple[str, str]
    ):
        _minimal_run(tmp_path)
        rows = [
            _sample(
                f"{family}_{role}",
                T0 + 20 + tick * 10,
                value,
                kind="histogram",
                labels={label: group},
            )
            for tick, totals in enumerate(((0.0, 0.0), (1.0, 9.0)))
            for group, total in zip(values, totals)
            for role, value in (("count", float(tick)), ("sum", total))
        ]
        _write_samples(tmp_path, "mpimaster-0", rows)

        row = _metric_row(_build(tmp_path), family)

        assert (row[4], row[5], row[6]) == ("5 s", "5 s", "5 s")
        assert row[9] == "2"


class TestOldSummariesKeepTheirWindow:
    def test_a_summary_without_start_ts_gives_no_window_at_all(self, tmp_path: Path):
        _minimal_run(tmp_path)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [
                _sample("sglang:gen_throughput", T0 - 5200 + tick * 10, 100.0)
                for tick in range(51)
            ],
            job_id="job-7",
        )
        TraceReport(tmp_path).write(job_id="job-7")
        summary = tmp_path / "traces" / "job-7.summary.json"
        payload = json.loads(summary.read_text())
        del payload["start_ts"]
        summary.write_text(json.dumps(payload))

        table = _rows(
            _section(
                _build(tmp_path, job_id=JOB, compare_runs=True),
                "Runs in this artifacts_path",
            )
        )[1:]

        assert table[0][5] == "1m 41s (—)"
        assert table[0][11] == "100 (—)"


class TestSummariesDoNotSurviveARestart:
    def test_a_restart_with_the_same_job_id_drops_the_earlier_summary(
        self, tmp_path: Path
    ):
        _minimal_run(tmp_path)
        _other_run(tmp_path, "job-7", T0 - 5000, "прошлый замер")
        _write_samples(
            tmp_path,
            "mpimaster-0",
            [_sample("sglang:gen_throughput", T0 - 4990, 100.0)],
            job_id="job-7",
        )
        TraceReport(tmp_path).write(job_id="job-7")
        _write(
            tmp_path,
            "mpimaster-0",
            "events-job-7.jsonl",
            [
                _event(
                    "job", "start", "job", T0 - 2000, event_id="job", trace_id="job-7"
                ),
                _event(
                    "shooter",
                    "start",
                    "gsm8k",
                    T0 - 1990,
                    phase="single",
                    trace_id="job-7",
                    event_id="shooter:single:gsm8k:",
                ),
                _event(
                    "shooter",
                    "end",
                    "gsm8k",
                    T0 - 1900,
                    status="ok",
                    phase="single",
                    trace_id="job-7",
                    event_id="shooter:single:gsm8k:",
                ),
            ],
        )

        table = _rows(
            _section(
                _build(tmp_path, job_id=JOB, compare_runs=True),
                "Runs in this artifacts_path",
            )
        )[1:]

        assert table[0][11] == "— (—)"


class TestHistogramRestartStaysOnTheLine:
    def test_the_first_scrape_after_a_restart_is_a_point(self, tmp_path: Path):
        _minimal_run(tmp_path)
        family = "sglang:time_to_first_token_seconds"
        rows = [
            _sample(f"{family}_{role}", T0 + 20 + tick * 10, value, kind="histogram")
            for tick, (count, total) in enumerate(
                ((0.0, 0.0), (100.0, 200.0), (5.0, 50.0))
            )
            for role, value in (("count", count), ("sum", total))
        ]
        _write_samples(tmp_path, "mpimaster-0", rows)

        row = _metric_row(_build(tmp_path), family)

        assert (row[4], row[5], row[6]) == ("2 s", "2.38 s", "10.0 s")
        assert row[9] == "105"


class TestHalfScrapedHistogramMakesNoPoint:
    def test_an_interval_without_its_sum_is_skipped(self, tmp_path: Path):
        _minimal_run(tmp_path)
        family = "sglang:time_to_first_token_seconds"
        rows = [
            _sample(f"{family}_count", T0 + 20, 0.0, kind="histogram"),
            _sample(f"{family}_count", T0 + 30, 10.0, kind="histogram"),
            _sample(f"{family}_sum", T0 + 30, 20.0, kind="histogram"),
            _sample("sglang:gen_throughput", T0 + 20, 100.0),
            _sample("sglang:gen_throughput", T0 + 30, 120.0),
        ]
        _write_samples(tmp_path, "mpimaster-0", rows)

        page = _build(tmp_path)

        assert _rows(_section(page, "Metrics unchanged over the run"))[1:] == [
            ["engine (sglang)", family, "histogram", "1", "—"]
        ]
        assert family not in [
            row[0] for row in _rows(_section(page, "Metric summary"))[1:]
        ]


class TestComparisonKeepsOnlyTheLatestRuns:
    def test_runs_older_than_the_limit_do_not_reach_the_table(self, tmp_path: Path):
        _minimal_run(tmp_path)
        limit = TraceReport.COMPARISON_RUNS
        for i in range(limit + 2):
            job = f"job-{i:02d}"
            _other_run(tmp_path, job, T0 - 10_000 + i * 200, f"замер {i}")
            stamp = T0 + i
            os.utime(
                tmp_path / "traces" / "mpimaster-0" / f"events-{job}.jsonl",
                (stamp, stamp),
            )

        table = _rows(
            _section(
                _build(tmp_path, job_id=JOB, compare_runs=True),
                "Runs in this artifacts_path",
            )
        )[1:]
        jobs = [row[3] for row in table]

        assert len(jobs) == limit + 1
        assert jobs[:2] == ["job-02", "job-03"]
        assert jobs[-1] == JOB
