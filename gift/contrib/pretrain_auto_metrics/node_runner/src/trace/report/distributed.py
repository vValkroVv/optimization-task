import json
import shutil
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from pydantic import TypeAdapter

from ...job_dispatcher import JD
from ...logger import Logger
from .model import Event
from .prepared import NodePreparation, PreparedSamples, make_plan, write_json
from .report import TraceReport


class DistributedReport:
    POLL_SECONDS = 0.2
    CPUS = 3
    WAIT_TIMEOUT = 300.0

    def __init__(
        self,
        artifacts_path: Path,
        job_id: str,
        node: str,
        nodes: list[str],
        *,
        is_master: bool,
    ) -> None:
        self.report = TraceReport(artifacts_path)
        self.job_id = job_id
        self.node = node
        self.nodes = nodes
        self.is_master = is_master
        self.directory = self.report.traces_dir / ".reports" / job_id

    def start(self) -> None:
        if not self.is_master:
            return
        if self.directory.exists():
            shutil.rmtree(self.directory)
        self.directory.mkdir(parents=True)
        self.report.summary_path(self.job_id).unlink(missing_ok=True)

    def _wait_nodes(self, filename: str, nodes: list[str]) -> list[str]:
        deadline = time.monotonic() + self.WAIT_TIMEOUT
        while True:
            ready = [
                node for node in nodes if (self.directory / node / filename).exists()
            ]
            pending = [
                node
                for node in nodes
                if node not in ready
                and not (self.directory / node / "error.json").exists()
            ]
            if not pending or time.monotonic() >= deadline:
                if pending:
                    Logger.warning(
                        f"Trace report timed out waiting for {filename}: {pending}"
                    )
                return ready
            time.sleep(self.POLL_SECONDS)

    def _wait_file(self, name: str, timeout: float) -> Path:
        deadline = time.monotonic() + timeout
        path = self.directory / name
        while not path.exists():
            if (self.directory / "finished.json").exists():
                raise RuntimeError(
                    "Master finished the report before this node was prepared"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Trace report timed out waiting for {path}")
            time.sleep(self.POLL_SECONDS)
        return path

    def _prepare(self) -> NodePreparation | None:
        output = self.directory / self.node
        output.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        try:
            prepared = NodePreparation(
                self.report.artifacts_path, self.job_id, self.node, self.CPUS
            )
            write_json(output / "ready.json", prepared.event_timestamps())
            Logger.info(
                f"Trace report {self.node}: read/index in {time.perf_counter() - started:.3f}s"
            )
            return prepared
        except Exception:
            self._node_error()
            return None

    def _node_error(self) -> None:
        error = traceback.format_exc()
        Logger.error(f"Trace report preparation failed on {self.node}:\n{error}")
        write_json(self.directory / self.node / "error.json", {"error": error})

    def _discard_prepared(self, nodes: list[str]) -> None:
        for node in nodes:
            for name in ("prepared.json", "gauges.npz"):
                (self.directory / node / name).unlink(missing_ok=True)

    def close(self) -> None:
        started = time.perf_counter()
        result = None
        try:
            if not any(
                event.kind == "shooter"
                or (event.name == "ROUTER_START" and event.status == "ok")
                for event in self.report.logs.events(self.job_id)
            ):
                Logger.info("Trace report skipped: no measurements or ready inference")
                return
            preparation = self._prepare()
            if self.is_master:
                ready = self._wait_nodes("ready.json", self.nodes)
                events = make_plan(
                    self.report.logs,
                    self.job_id,
                    [
                        json.loads((self.directory / node / "ready.json").read_text())
                        for node in ready
                    ],
                )
                write_json(
                    self.directory / "plan.json", [asdict(event) for event in events]
                )
            else:
                path = self._wait_file("plan.json", 2 * self.WAIT_TIMEOUT)
                events = TypeAdapter(list[Event]).validate_json(path.read_bytes())
            if preparation is not None:
                try:
                    prepare_started = time.perf_counter()
                    preparation.write(self.directory / self.node, events)
                    Logger.info(
                        f"Trace report {self.node}: statistics prepared in "
                        f"{time.perf_counter() - prepare_started:.3f}s"
                    )
                except Exception:
                    self._node_error()
                finally:
                    del preparation
            if self.is_master:
                ready = self._wait_nodes("prepared.json", ready)
                expected = sorted(
                    set(self.nodes)
                    | {row.node for row in self.report.logs.node_rows(self.job_id)}
                )
                samples = PreparedSamples(self.directory, ready, expected)
                result = self.report.write(
                    job_id=self.job_id,
                    compare_runs=True,
                    prepared=samples,
                    events=events,
                )
                if result is not None:
                    self._discard_prepared(ready)
            else:
                path = self._wait_file("finished.json", 2 * self.WAIT_TIMEOUT)
                result = json.loads(path.read_text())["html"]
            Logger.info(
                f"Trace report {self.node}: finished in {time.perf_counter() - started:.3f}s; HTML: {result}"
            )
        except Exception:
            Logger.error(
                f"Distributed trace report failed on {self.node}:\n{traceback.format_exc()}"
            )
        finally:
            if self.is_master:
                write_json(
                    self.directory / "finished.json",
                    {"html": str(result) if result else None},
                )
        if self.is_master and result is not None:
            JD.upload_trace_report(result)
