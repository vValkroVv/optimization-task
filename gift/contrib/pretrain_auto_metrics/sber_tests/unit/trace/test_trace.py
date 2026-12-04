import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import node_runner.src.trace.trace as trace_module
from node_runner.src.logger import Logger
from node_runner.src.trace.paths import TracePaths
from node_runner.src.trace.report.distributed import DistributedReport
from node_runner.src.trace.trace import Trace

pytestmark = pytest.mark.unit


class _FakeSampler:
    def __init__(self, order: list[str]) -> None:
        self.started = 0
        self.order = order

    def start(self) -> None:
        self.started += 1

    def stop(self) -> None:
        self.order.append("sampler")


def _config_manager(tmp_path: Path, *, is_master: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        artifacts_path=tmp_path,
        job_id="job-42",
        node_name="mpimaster-0" if is_master else "mpiworker-0",
        is_master=is_master,
        is_slurm=False,
        is_cloud=False,
        config=SimpleNamespace(
            run_name="sft-7b",
            autometrics=SimpleNamespace(
                model_info=SimpleNamespace(model_class="sft", size="7b", username="u"),
                inference=SimpleNamespace(trace_args=dict),
            ),
        ),
        checkpoint_path=tmp_path / "ckpt",
        global_nnodes=2,
    )


@pytest.fixture
def traced(monkeypatch: pytest.MonkeyPatch) -> dict:
    calls: dict = {"order": []}
    calls["sampler"] = _FakeSampler(calls["order"])
    monkeypatch.setattr(Trace, "_nvidia_smi", calls["sampler"])
    monkeypatch.setattr(Trace, "_report", None)
    monkeypatch.setattr(trace_module.EventsStream, "_writer", None)
    monkeypatch.setattr(trace_module.MetricsStream, "_path", None)
    monkeypatch.setattr(trace_module.MetricsStream, "_done_path", None)
    monkeypatch.setattr(Logger, "logger", logging.getLogger("test-trace"))
    monkeypatch.setattr(DistributedReport, "WAIT_TIMEOUT", 0.01)
    return calls


@pytest.fixture
def reporting(tmp_path, traced):
    return _config_manager(tmp_path)


class TestTraceClose:
    @pytest.mark.parametrize("is_master", [True, False])
    @pytest.mark.parametrize("status", ["ok", "error"])
    def test_flushes_traces(self, tmp_path, traced, is_master, status):
        manager = _config_manager(tmp_path, is_master=is_master)
        Trace.setup(manager)
        with trace_module.EventsStream.shooter("mmlu", phase="single"):
            pass

        Trace.close(status)

        node_dir = tmp_path / "traces" / manager.node_name
        assert TracePaths.done_marker(node_dir / "metrics-job-42.jsonl").exists()
        if is_master:
            events = [
                json.loads(line)
                for line in (node_dir / "events-job-42.jsonl").read_text().splitlines()
            ]
            assert events[-1]["status"] == status

    def test_the_sampler_stops_before_the_metrics_are_sealed(
        self, tmp_path: Path, traced: dict, monkeypatch
    ):
        monkeypatch.setattr(
            trace_module.MetricsStream,
            "close",
            classmethod(lambda cls: traced["order"].append("metrics")),
        )
        Trace.setup(_config_manager(tmp_path))
        Trace.close()

        assert traced["sampler"].started == 1
        assert traced["order"].index("sampler") < traced["order"].index("metrics")

    def test_html_exists_before_close_returns(self, reporting, traced):
        reporting.global_nnodes = 1
        Trace.setup(reporting)
        with trace_module.EventsStream.shooter("mmlu", phase="single"):
            pass

        Trace.close()

        assert (reporting.artifacts_path / "traces/job-42.html").exists()
        assert Trace._report is None

    def test_report_failure_is_raised_after_traces_are_sealed(
        self, reporting, traced, monkeypatch
    ):
        Trace.setup(reporting)
        monkeypatch.setattr(
            Trace._report, "close", Mock(side_effect=OSError("disk full"))
        )

        with pytest.raises(OSError, match="disk full"):
            Trace.close("error")
        Trace.close("error")

        assert Trace._report is None
        metrics = reporting.artifacts_path / "traces/mpimaster-0/metrics-job-42.jsonl"
        assert TracePaths.done_marker(metrics).exists()
        events = (metrics.parent / "events-job-42.jsonl").read_text().splitlines()
        assert json.loads(events[-1])["status"] == "error"
