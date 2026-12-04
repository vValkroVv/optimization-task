import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Optional

from pydantic_core import from_json

from ..paths import TracePaths
from .model import Event, JobMeta, NodeRow


class TraceLogs:
    EVENTS_GLOB = "*/events-*.jsonl"
    JOB_KIND = "job"

    def __init__(self, traces_dir: Path) -> None:
        self.traces_dir = traces_dir
        self._raw: dict[str, list[dict]] = {}

    def trace_ids(self) -> list[str]:
        newest: dict[str, float] = {}
        for path in self._trace_files():
            trace_id = self._trace_id_of(path)
            newest[trace_id] = max(newest.get(trace_id, 0.0), path.stat().st_mtime)
        return sorted(newest, key=lambda t: (self._started_at(t, newest[t]), t))

    def _started_at(self, trace_id: str, default: float) -> float:
        starts = self.job_meta(trace_id).attempt_starts
        return min(starts.values()) if starts else default

    def _raw_events(self, trace_id: str) -> list[dict]:
        cached = self._raw.get(trace_id)
        if cached is not None:
            return cached
        rows = [
            event
            for path in sorted(self.traces_dir.glob(f"*/events-{trace_id}.jsonl"))
            for event in self._iter_jsonl(path)
            if event.get("ts") is not None
        ]
        rows.sort(key=lambda e: float(e["ts"]))
        attempt = 0
        for event in rows:
            if event.get("kind") == self.JOB_KIND and event.get("event") == "start":
                attempt += 1
            event["attempt"] = max(attempt, 1)
        self._raw[trace_id] = rows
        return rows

    def job_meta(self, trace_id: str) -> JobMeta:
        meta = JobMeta()
        for event in self._raw_events(trace_id):
            if event.get("kind") != self.JOB_KIND:
                continue
            starts = dict(meta.attempt_starts)
            if event.get("event") == "start":
                starts.setdefault(int(event.get("attempt") or 1), float(event["ts"]))
            meta = JobMeta(
                mode=event.get("mode") or meta.mode,
                run_name=event.get("run_name") or meta.run_name,
                checkpoint_path=event.get("checkpoint_path") or meta.checkpoint_path,
                model_class=event.get("model_class") or meta.model_class,
                model_size=event.get("model_size") or meta.model_size,
                model_username=event.get("model_username") or meta.model_username,
                global_nnodes=event.get("global_nnodes") or meta.global_nnodes,
                tz_offset_seconds=float(
                    event.get("tz_offset_seconds") or meta.tz_offset_seconds
                ),
                inference_args=self._inference_args(event) or meta.inference_args,
                attempt_starts=starts,
            )
        return meta

    @staticmethod
    def _inference_args(event: dict) -> dict[str, str]:
        args = event.get("inference_args")
        if not isinstance(args, dict):
            return {}
        return {str(key): str(value) for key, value in args.items()}

    def events(self, trace_id: str) -> list[Event]:
        open_starts: dict[tuple[int, str], list[dict]] = defaultdict(list)
        pairs: list[tuple[dict, Optional[dict]]] = []
        for event in self._raw_events(trace_id):
            if event.get("kind") == self.JOB_KIND:
                continue
            event_id = event.get("event_id")
            if event_id is None or "name" not in event or "kind" not in event:
                continue
            key = (event["attempt"], event_id)
            if event.get("event") == "start":
                open_starts[key].append(event)
            elif open_starts[key]:
                pairs.append((open_starts[key].pop(), event))
        pairs += [(start, None) for group in open_starts.values() for start in group]
        return [self._event(start, end) for start, end in pairs]

    def node_rows(self, trace_id: str) -> list[NodeRow]:
        rows = []
        for node_dir in self._node_dirs():
            events_path = node_dir / f"events-{trace_id}.jsonl"
            metrics_path = node_dir / f"metrics-{trace_id}.jsonl"
            has_events = events_path.exists()
            has_metrics = metrics_path.exists()
            if not has_events and not has_metrics:
                continue
            complete = self._is_flushed(metrics_path)
            if not has_metrics:
                status = "no data"
            elif not complete:
                status = (
                    "the node did not mark the end of recording, data may be truncated"
                )
            else:
                status = "fully written"
            rows.append(
                NodeRow(
                    node=node_dir.name,
                    role="master" if has_events else "worker",
                    events_file=events_path.name if has_events else "—",
                    metrics_file=metrics_path.name if has_metrics else "no data",
                    metrics_status=status,
                    metrics_complete=complete,
                    samples=0,
                    gpus=0,
                )
            )
        return rows

    def unflushed_nodes(self, trace_id: str) -> list[str]:
        return [
            node_dir.name
            for node_dir in self._node_dirs()
            if (node_dir / f"metrics-{trace_id}.jsonl").exists()
            and not self._is_flushed(node_dir / f"metrics-{trace_id}.jsonl")
        ]

    def _trace_files(self) -> Iterator[Path]:
        for pattern in (self.EVENTS_GLOB, "*/metrics-*.jsonl"):
            yield from self.traces_dir.glob(pattern)

    def _node_dirs(self) -> list[Path]:
        return sorted(
            p
            for p in self.traces_dir.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )

    @staticmethod
    def _is_flushed(metrics_path: Path) -> bool:
        return (
            TracePaths.done_marker(metrics_path).exists()
            or metrics_path.with_suffix(".done").exists()
        )

    @staticmethod
    def _trace_id_of(path: Path) -> str:
        return path.stem.split("-", 1)[1]

    @staticmethod
    def _event(start: dict, end: Optional[dict]) -> Event:
        return Event(
            kind=start["kind"],
            name=start["name"],
            start_ts=float(start["ts"]),
            end_ts=float(end["ts"]) if end else None,
            status=(end or {}).get("status") or "open",
            phase=start.get("phase"),
            secondary_model=start.get("secondary_model"),
            error=(end or {}).get("error"),
            attempt=int(start.get("attempt") or 1),
        )

    @staticmethod
    def _iter_jsonl(path: Path) -> Iterator[dict]:
        with open(path, "rb") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = from_json(line)
                except ValueError:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                if isinstance(row, dict):
                    yield row
