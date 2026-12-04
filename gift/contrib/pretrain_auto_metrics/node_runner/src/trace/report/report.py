import json
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Optional
from uuid import uuid4

from ...logger import Logger
from ..paths import TracePaths
from .collect import TraceLogs
from .model import Event, Job
from .native import SampleSet
from .page import ReportPage
from .stats import RunBuilder

if TYPE_CHECKING:
    from .prepared import PreparedSamples

WINDOW_FIELDS = ("start_ts", "end_ts")

SUMMARY_VERSION = 2

SUMMARY_FIELDS = (
    *WINDOW_FIELDS,
    "nodes",
    "gpus",
    "samples",
    "metrics",
    "engine_restarts",
    "peak_tok_s",
    "peak_running",
    "gen_tokens",
    "prompt_tokens",
    "gpu_util_avg",
    "gpu_power_max",
)


class TraceReport:
    SUMMARY_SUFFIX = ".summary.json"
    COMPARISON_RUNS = 20

    def __init__(self, artifacts_path: str | Path) -> None:
        self.artifacts_path = Path(artifacts_path)
        self.traces_dir = TracePaths.traces_dir(self.artifacts_path)
        self.logs = TraceLogs(self.traces_dir)

    def write(
        self,
        *,
        job_id: Optional[str] = None,
        compare_runs: bool = False,
        prepared: "PreparedSamples | None" = None,
        events: list[Event] | None = None,
    ) -> Optional[Path]:
        if not self.traces_dir.is_dir():
            Logger.info(f"trace report skipped: no {self.traces_dir}")
            return None
        job_id = job_id or self.latest_job_id()
        if job_id is None:
            Logger.info("trace report skipped: no trace files")
            return None

        pending = self.logs.unflushed_nodes(job_id)
        if prepared is not None:
            pending = sorted(set(pending) | set(prepared.missing_nodes))
        if pending:
            Logger.warning(
                f"trace report has incomplete node data: {', '.join(pending)}"
            )

        events = self.logs.events(job_id) if events is None else events
        started = time.perf_counter()
        if prepared is None:
            samples = SampleSet.read(self.traces_dir, job_id)
            Logger.info(
                f"Python/JIT trace report: {samples.data.workers} CPU workers; "
                f"read and index {len(samples)} samples in {time.perf_counter() - started:.3f}s"
            )
        else:
            samples = prepared
        if not events and not samples:
            Logger.info(f"trace report skipped: nothing recorded for job {job_id}")
            return None

        started = time.perf_counter()
        run = RunBuilder(job_id, events, samples, self.logs.job_meta(job_id)).build()
        nodes = samples.node_rows(self.logs, job_id)
        Logger.info(f"trace report statistics: {time.perf_counter() - started:.3f}s")
        if pending:
            run = replace(run, job=replace(run.job, metrics_known=False))
            self.summary_path(job_id).unlink(missing_ok=True)
            Logger.info(
                f"trace summary not written for {job_id}: "
                f"{len(pending)} node(s) have incomplete data"
            )
        else:
            self._write_summary(run.job)
        comparison = self._comparison(job_id, run.job) if compare_runs else []
        html_path = self.traces_dir / f"{job_id}.html"
        started = time.perf_counter()
        page = ReportPage(run, nodes, comparison).render()
        Logger.info(f"trace report HTML render: {time.perf_counter() - started:.3f}s")
        temporary_path = self.traces_dir / f".{job_id}.{uuid4().hex}.html.tmp"
        try:
            temporary_path.write_text(page, encoding="utf-8")
            temporary_path.replace(html_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        Logger.info(f"trace report written to {html_path}")
        return html_path

    def latest_job_id(self) -> Optional[str]:
        job_ids = self.logs.trace_ids()
        return job_ids[-1] if job_ids else None

    def summary_path(self, job_id: str) -> Path:
        return self.traces_dir / f"{job_id}{self.SUMMARY_SUFFIX}"

    def _comparison(self, job_id: str, current: Job) -> list[Job]:
        others = [other for other in self.logs.trace_ids() if other != job_id]
        jobs = [current]
        for other in others[-self.COMPARISON_RUNS :]:
            neighbour = self._neighbour(other)
            if neighbour is not None:
                jobs.append(neighbour)
        jobs.sort(key=lambda job: job.start_ts)
        return jobs

    def _neighbour(self, job_id: str) -> Optional[Job]:
        events = self.logs.events(job_id)
        if not events:
            return None
        job = replace(
            RunBuilder(
                job_id, events, SampleSet.empty(), self.logs.job_meta(job_id)
            ).job(),
            metrics_known=False,
        )
        return self._with_summary(job)

    def _write_summary(self, job: Job) -> None:
        payload = {
            "version": SUMMARY_VERSION,
            **{field: getattr(job, field) for field in SUMMARY_FIELDS},
        }
        self.summary_path(job.trace_id).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    def _with_summary(self, job: Job) -> Job:
        path = self.summary_path(job.trace_id)
        if not path.exists():
            return job
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            Logger.warning(f"trace summary ignored for {job.trace_id}: {e}")
            return job
        if not isinstance(payload, dict) or payload.get("version") != SUMMARY_VERSION:
            return job
        known = {
            field: payload[field]
            for field in SUMMARY_FIELDS
            if isinstance(payload.get(field), (int, float))
        }
        latest = max([job.end_ts, *job.meta.attempt_starts.values()])
        if known.get("end_ts", latest) < latest:
            return job
        if not all(field in known for field in WINDOW_FIELDS):
            for field in WINDOW_FIELDS:
                known.pop(field, None)
        return replace(job, metrics_known=True, **known) if known else job

    @classmethod
    def generate(
        cls,
        *,
        artifacts_path: str | Path,
        job_id: Optional[str] = None,
        compare_runs: bool = False,
    ) -> Optional[Path]:
        try:
            return cls(artifacts_path).write(
                job_id=job_id,
                compare_runs=compare_runs,
            )
        except Exception:  # noqa: BLE001
            Logger.error(f"trace report failed:\n{traceback.format_exc()}")
            return None

    @classmethod
    def main(cls) -> int:
        import sys

        from ...logger import create_stdout_logger

        if not 2 <= len(sys.argv) <= 3:
            print(
                "usage: python -m node_runner.src.trace.report <artifacts_path> [job_id]",
                file=sys.stderr,
            )
            return 2
        Logger.logger = create_stdout_logger("trace-report")
        report = cls(Path(sys.argv[1]))
        job_id = sys.argv[2] if len(sys.argv) == 3 else report.latest_job_id()
        result = None
        if job_id is not None:
            result = cls.generate(
                artifacts_path=report.artifacts_path, job_id=job_id, compare_runs=True
            )
        if result is None:
            print("trace report was not written — see the log above", file=sys.stderr)
            return 1
        print(result)
        return 0
