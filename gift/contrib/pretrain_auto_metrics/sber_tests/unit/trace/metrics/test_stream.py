import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import node_runner.src.trace.metrics.stream as stream_module
from node_runner.src.trace.metrics.model import MetricSample
from node_runner.src.trace.metrics.stream import MetricsStream
from node_runner.src.trace.paths import TracePaths

pytestmark = pytest.mark.unit


def _sample(metric: str, value: float = 1.0) -> MetricSample:
    return MetricSample(
        log_profile="evaluated",
        model_name=None,
        source="engine",
        endpoint=":30001",
        metric=metric,
        kind="gauge",
        labels={},
        ts=1710000123.4,
        value=value,
    )


def _setup(artifacts_path: Path) -> None:
    MetricsStream.setup(
        SimpleNamespace(
            job_id="job-a",
            artifacts_path=artifacts_path,
            node_name="mpimaster-0",
        )
    )


def _metrics(text: str) -> list[str]:
    return [
        series[4]
        for line in text.splitlines()
        if line
        for series in json.loads(line)["series"]
    ]


@pytest.fixture(autouse=True)
def unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MetricsStream, "_path", None)
    monkeypatch.setattr(MetricsStream, "_done_path", None)


@pytest.fixture
def trace_dir(tmp_path: Path) -> Path:
    _setup(tmp_path)
    return Path(tmp_path, "traces", "mpimaster-0")


@pytest.fixture
def warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    reported: list[str] = []
    monkeypatch.setattr(stream_module.Logger, "warning", reported.append)
    return reported


class TestSamples:
    def test_batches_define_each_series_once(self, trace_dir: Path):
        MetricsStream.write([_sample("a"), _sample("b")])
        MetricsStream.write([_sample("c"), _sample("a", 2.0)])

        text = Path(trace_dir, "metrics-job-a.jsonl").read_text()
        assert _metrics(text) == ["a", "b", "c"]

    def test_writing_before_setup_is_a_noop(self):
        MetricsStream.write([_sample("a")])  # must not raise

    def test_setup_that_cannot_create_the_trace_dir_is_a_noop(
        self, tmp_path: Path, warnings: list[str]
    ):
        not_a_dir = Path(tmp_path, "artifacts")
        not_a_dir.write_text("")

        _setup(not_a_dir)
        MetricsStream.write([_sample("a")])
        MetricsStream.close()

        assert "metrics stream disabled" in warnings[0]

    def test_an_empty_batch_leaves_no_file(self, trace_dir: Path):
        MetricsStream.write([])

        assert not Path(trace_dir, "metrics-job-a.jsonl").exists()

    def test_a_non_finite_sample_is_omitted_and_the_rest_of_the_batch_is_kept(
        self, trace_dir: Path
    ):
        MetricsStream.write(
            [
                _sample("ok"),
                _sample("sglang:fwd_occupancy", float("nan")),
                _sample("sglang:fwd_occupancy", float("inf")),
                _sample("sglang:fwd_occupancy", float("-inf")),
            ]
        )

        text = Path(trace_dir, "metrics-job-a.jsonl").read_text()
        assert "NaN" not in text
        assert "Infinity" not in text
        assert _metrics(text) == ["ok"]

    def test_a_batch_of_only_non_finite_samples_leaves_no_file(self, trace_dir: Path):
        MetricsStream.write([_sample("sglang:fwd_occupancy", float("nan"))])

        assert not Path(trace_dir, "metrics-job-a.jsonl").exists()

    def test_a_batch_it_cannot_write_is_dropped_with_a_warning(
        self, trace_dir: Path, warnings: list[str]
    ):
        Path(trace_dir, "metrics-job-a.jsonl").mkdir()

        MetricsStream.write([_sample("a")])

        assert "1 rows" in warnings[0]


class TestCompactRestart:
    @pytest.mark.parametrize("partial_line", [False, True])
    def test_a_restarted_writer_resets_the_series_dictionary(
        self, tmp_path, partial_line
    ):
        from node_runner.src.trace.report.native import SampleSet

        _setup(tmp_path)
        MetricsStream.write([_sample("before")])
        path = tmp_path / "traces" / "mpimaster-0" / "metrics-job-a.jsonl"
        if partial_line:
            with path.open("a") as handle:
                handle.write('{"format":"pam-metrics-v2"')

        _setup(tmp_path)
        MetricsStream.write([_sample("after")])
        MetricsStream.write([_sample("after", 2.0)])

        rows = SampleSet.read(tmp_path / "traces", "job-a")
        assert len(rows) == 3
        assert rows.metric_names() == {"before", "after"}
        assert rows.gauge_stat("before", "max") == 1.0
        assert rows.gauge_stat("after", "max") == 2.0

    @pytest.mark.parametrize("complete_line", [False, True])
    def test_a_failed_append_cannot_desynchronize_the_dictionary(
        self, tmp_path, monkeypatch, warnings, complete_line
    ):
        from node_runner.src.trace.report.native import SampleSet

        _setup(tmp_path)
        MetricsStream.write([_sample("before")])

        class InterruptedWriter:
            def __init__(self, handle):
                self.handle = handle

            def write(self, text):
                self.handle.write(text if complete_line else text[: len(text) // 2])
                raise OSError("append interrupted")

        @contextmanager
        def interrupted_open(path, mode):
            with open(path, mode) as handle:
                yield InterruptedWriter(handle)

        with monkeypatch.context() as patch:
            patch.setattr(stream_module, "open", interrupted_open, raising=False)
            MetricsStream.write([_sample("interrupted")])
        MetricsStream.write([_sample("after")])

        rows = SampleSet.read(tmp_path / "traces", "job-a")
        expected = (
            ["before", "interrupted", "after"] if complete_line else ["before", "after"]
        )
        assert len(rows) == len(expected)
        assert rows.metric_names() == set(expected)
        assert all(rows.gauge_stat(metric, "max") == 1.0 for metric in expected)
        assert "append interrupted" in warnings[0]


class TestCompletionMarker:
    def test_marker_is_written_in_its_own_directory(self, trace_dir: Path):
        marker = TracePaths.done_marker(Path(trace_dir, "metrics-job-a.jsonl"))
        assert marker.parent == Path(trace_dir, ".done")
        assert not marker.exists()

        MetricsStream.close()

        assert marker.exists()

    def test_setup_drops_the_marker_of_the_previous_session(self, tmp_path: Path):
        _setup(tmp_path)
        metrics = Path(tmp_path, "traces", "mpimaster-0", "metrics-job-a.jsonl")
        marker = TracePaths.done_marker(metrics)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        assert marker.exists()

        _setup(tmp_path)

        assert not marker.exists()

    def test_a_marker_it_cannot_drop_is_reported(
        self, trace_dir: Path, warnings: list[str], tmp_path: Path
    ):
        TracePaths.done_marker(Path(trace_dir, "metrics-job-a.jsonl")).mkdir(
            parents=True
        )

        _setup(tmp_path)

        assert "stale metrics completion marker kept" in warnings[0]

    def test_closing_before_setup_is_a_noop(self):
        MetricsStream.close()  # must not raise

    def test_a_marker_it_cannot_write_is_reported(
        self, trace_dir: Path, warnings: list[str]
    ):
        Path(trace_dir, ".done").write_text("")

        MetricsStream.close()

        assert "marker not written" in warnings[0]
