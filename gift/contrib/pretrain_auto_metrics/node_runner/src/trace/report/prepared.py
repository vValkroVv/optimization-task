from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from pydantic import TypeAdapter

from ...logger import Logger

from .backend import PythonSamples
from .catalog import MetricCatalog
from .collect import TraceLogs
from .format import PROFILE_LABELS
from .model import (
    VIEWS,
    Event,
    GpuStats,
    LabeledHistogram,
    MetricPanel,
    MetricStats,
    NodeRow,
    Partial,
    ProfileStats,
)
from .native import SampleSet
from .reader import SamplesReader, SeriesDefinition
from .stats import RunBuilder

SOURCES = (MetricCatalog.NVIDIA_SMI, MetricCatalog.ENGINE, MetricCatalog.ROUTER)
GAUGES = (
    "sglang:gen_throughput",
    "sglang:num_running_reqs",
    MetricCatalog.UTILIZATION_GPU,
)


@dataclass(frozen=True)
class PreparedPanel:
    source: str
    metric: str
    kind: str
    instances: int
    series_count: int
    points: int
    total: float
    minimum: float | None
    maximum: float | None
    tails: list[tuple[str, tuple[float, float]]]
    delta: float | None
    observations: float | None
    histogram_sum: float
    histogram_count: float
    buckets: dict[float, float]
    parts: dict[str, Partial]


@dataclass(frozen=True)
class PreparedWindow:
    start: float
    end: float
    profiles: list[str]
    rows: list[ProfileStats]

    def profile_rows(self) -> list[ProfileStats]:
        return self.rows


@dataclass(frozen=True)
class PreparedNode:
    node: str
    bounds: tuple[float, float] | None
    samples: int
    metrics: list[str]
    definitions: list[SeriesDefinition]
    components: list[Event]
    gpus: list[GpuStats]
    windows: list[PreparedWindow]
    panels: list[PreparedPanel]
    curves: dict[str, dict[str, Partial]]
    counters: dict[str, float | None]
    egress: list[LabeledHistogram]


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def make_plan(logs: TraceLogs, job_id: str, ready: list[list[float]]) -> list[Event]:
    stamps = sorted({t for part in ready for t in part})
    definition: list[SeriesDefinition] = [("plan", "", None, "", "", "", "gauge", ())]
    samples = SampleSet(
        PythonSamples(
            (
                definition,
                np.zeros(len(stamps), dtype=np.uint32),
                np.array(stamps, dtype=np.float64),
                np.zeros(len(stamps)),
            ),
            1,
        )
    )
    return RunBuilder(
        job_id, logs.events(job_id), samples, logs.job_meta(job_id)
    ).events


def panel_parts(samples: SampleSet, step: float) -> list[PreparedPanel]:
    result = []
    for source in SOURCES:
        data = samples.data.source(source)
        families = data.families()
        specs = [
            (
                name,
                kind,
                MetricCatalog.is_mean_gauge(name),
                100.0 if MetricCatalog.is_fraction(name) else 1.0,
            )
            for name, kind in families
        ]
        for (name, kind), (rows, chart, _, _, delta, observations) in zip(
            families, data.panel_data(specs), strict=True
        ):
            series = SampleSet._chart(chart)
            if kind == "histogram":
                series = dict(sorted(series.items()))
            values = [v for points in series.values() for _, v in points]
            buckets = {}
            histogram_sum = histogram_count = 0.0
            if kind == "histogram":
                buckets = rows.histogram_buckets(name)
                histogram_sum, histogram_count = rows.histogram_totals(name)
            tails = [(key, points[-1]) for key, points in series.items() if points]
            result.append(
                PreparedPanel(
                    source=source,
                    metric=name,
                    kind=kind,
                    instances=rows.instances(),
                    series_count=len(series),
                    points=len(values),
                    total=sum(values),
                    minimum=min(values) if values else None,
                    maximum=max(values) if values else None,
                    tails=tails,
                    delta=delta,
                    observations=observations,
                    histogram_sum=histogram_sum,
                    histogram_count=histogram_count,
                    buckets=buckets,
                    parts=SampleSet.grouped(
                        series, step, source != MetricCatalog.NVIDIA_SMI
                    ),
                )
            )
    return result


class NodePreparation:
    def __init__(self, source: Path, job_id: str, node: str, cpus: int) -> None:
        self.node = node
        self.path = source / "traces" / node / f"metrics-{job_id}.jsonl"
        self.logs = TraceLogs(source / "traces")
        self.job_id = job_id
        cpus = min(cpus, SamplesReader.available_workers())
        self.samples = (
            SampleSet(PythonSamples.read([(str(self.path), node)], cpus))
            if self.path.exists()
            else SampleSet.empty()
        )

    def event_timestamps(self) -> list[float]:
        timestamps = self.samples.timestamps()
        meta = self.logs.job_meta(self.job_id)
        events = self.logs.events(self.job_id)
        starts = list(meta.attempt_starts.values()) + [e.start_ts for e in events]
        needed = timestamps[:1] + timestamps[-1:]
        for start in starts:
            index = np.searchsorted(timestamps, start)
            if index:
                needed.append(timestamps[index - 1])
        return sorted(set(needed))

    def write(self, node_output: Path, events: list[Event]) -> None:
        node_output.mkdir(parents=True, exist_ok=True)
        samples, node = self.samples, self.node
        builder = RunBuilder(
            self.job_id, events, samples, self.logs.job_meta(self.job_id)
        )
        windows = []
        for event in sorted(builder.shooters, key=lambda e: e.start_ts):
            profiles = builder._profiles_for_event(event)
            rows = samples.window(
                event.start_ts, event.finish_ts, profiles
            ).profile_rows()
            windows.append(
                PreparedWindow(
                    start=event.start_ts,
                    end=event.finish_ts,
                    profiles=sorted(profiles),
                    rows=rows,
                )
            )
        panels = panel_parts(samples, builder.grid(SampleSet.PANEL_MAX_POINTS))
        curves = samples.curves(builder.grid(SampleSet.MAX_POINTS))
        data = samples.data
        selected = [
            i
            for i in data.rows
            if data.definitions[i][5] in GAUGES
            and data.definitions[i][3]
            == (
                MetricCatalog.NVIDIA_SMI
                if data.definitions[i][5] == MetricCatalog.UTILIZATION_GPU
                else MetricCatalog.ENGINE
            )
        ]
        indices = data.indices(selected)
        mapping = np.zeros(len(data.definitions), dtype=np.uint32)
        mapping[selected] = np.arange(len(selected), dtype=np.uint32)
        np.savez(
            node_output / "gauges.npz",
            ids=mapping[data.ids[indices]],
            ts=data.ts[indices],
            values=data.values[indices],
        )
        engine = samples.engine()
        payload = PreparedNode(
            node=node,
            bounds=samples.ts_range(),
            samples=len(samples),
            metrics=sorted(samples.metric_names()),
            definitions=[data.definitions[i] for i in selected],
            components=samples.component_events(),
            gpus=samples.gpu_rows(),
            windows=windows,
            panels=panels,
            curves=curves,
            counters={
                m: engine.counter_delta(m)
                for m in (
                    "sglang:generation_tokens_total",
                    "sglang:prompt_tokens_total",
                )
            },
            egress=samples.egress(),
        )
        write_json(node_output / "prepared.json", asdict(payload))


def sum_present(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) if present else None


class PreparedEngine:
    def __init__(self, parts: list[PreparedNode], gauges: SampleSet) -> None:
        self.parts, self.gauges = parts, gauges.engine()

    def counter_delta(self, metric: str) -> float | None:
        return sum_present([part.counters[metric] for part in self.parts])

    def gauge_stat(self, metric: str, how: str) -> float | None:
        return self.gauges.gauge_stat(metric, how)


class PreparedSamples:
    def __init__(
        self,
        output: Path,
        node_names: list[str],
        expected_nodes: list[str] | None = None,
    ) -> None:
        self.parts: list[PreparedNode] = []
        arrays = []
        for node in sorted(node_names):
            try:
                part = TypeAdapter(PreparedNode).validate_json(
                    (output / node / "prepared.json").read_bytes()
                )
                with np.load(output / node / "gauges.npz", allow_pickle=False) as data:
                    ids, ts, values = data["ids"], data["ts"], data["values"]
            except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
                Logger.warning(
                    f"Trace report ignores invalid preparation of {node}: {error}"
                )
                continue
            self.parts.append(part)
            arrays.append((part.definitions, ids, ts, values))
        self.missing_nodes = sorted(
            set(expected_nodes or node_names) - {p.node for p in self.parts}
        )
        self.gauges = SampleSet(PythonSamples(SamplesReader.merge(arrays), 1))
        self.windows: dict[
            tuple[float, float, tuple[str, ...]], list[ProfileStats]
        ] = {}
        for part in self.parts:
            for window in part.windows:
                key = (window.start, window.end, tuple(window.profiles))
                self.windows.setdefault(key, []).extend(window.rows)

    def __len__(self) -> int:
        return sum(part.samples for part in self.parts)

    def ts_range(self) -> tuple[float, float] | None:
        bounds = [part.bounds for part in self.parts if part.bounds]
        return (
            (min(b[0] for b in bounds), max(b[1] for b in bounds)) if bounds else None
        )

    def nodes(self) -> set[str]:
        return {part.node for part in self.parts if part.samples}

    def metric_names(self) -> set[str]:
        return {name for part in self.parts for name in part.metrics}

    def component_events(self) -> list[Event]:
        return sorted(
            [event for part in self.parts for event in part.components],
            key=lambda e: (e.source or "", e.log_profile or "", e.start_ts),
        )

    def gpu_rows(self) -> list[GpuStats]:
        return [row for part in self.parts for row in part.gpus]

    def egress(self) -> list[LabeledHistogram]:
        return LabeledHistogram.merged(
            [row for part in self.parts for row in part.egress]
        )

    def window(self, start: float, end: float, profiles: set[str]) -> PreparedWindow:
        rows = list(
            dict.fromkeys(self.windows.get((start, end, tuple(sorted(profiles))), []))
        )
        labels = {label: name for name, label in PROFILE_LABELS.items()}
        return PreparedWindow(
            start,
            end,
            sorted(profiles),
            sorted(
                rows,
                key=lambda r: (
                    labels.get(r.profile_label, r.profile_label),
                    r.node,
                    r.endpoint,
                ),
            ),
        )

    def curves(self, step: float) -> dict[str, dict[str, Partial]]:
        return {
            name: {
                view: SampleSet.merged([p.curves[name][view] for p in self.parts])
                for view in VIEWS
            }
            for name in SampleSet.CURVES
        }

    def engine(self) -> PreparedEngine:
        return PreparedEngine(self.parts, self.gauges)

    def of_source(self, source: str) -> SampleSet:
        return self.gauges.of_source(source)

    def panels(
        self, source: str, step: float
    ) -> tuple[list[MetricPanel], list[MetricStats]]:
        grouped = defaultdict(list)
        for part in self.parts:
            for panel in part.panels:
                if panel.source == source:
                    grouped[(panel.metric, panel.kind)].append(panel)
        panels, constants = [], []
        for (name, kind), group in sorted(grouped.items()):
            buckets: defaultdict[float, float] = defaultdict(float)
            for p in group:
                for bound, bucket_count in p.buckets.items():
                    buckets[bound] += bucket_count
            qs = dict(PythonSamples.histogram_quantiles(buckets))
            count = sum(p.points for p in group)
            hist_count = sum(p.histogram_count for p in group)
            average = (
                (
                    sum(p.histogram_sum for p in group) / hist_count
                    if hist_count
                    else None
                )
                if kind == "histogram"
                else (sum(p.total for p in group) / count if count else None)
            )
            tails = [tail for p in group for tail in p.tails]
            if kind == "histogram":
                tails.sort(key=lambda item: item[0])
            values_min = [p.minimum for p in group if p.minimum is not None]
            values_max = [p.maximum for p in group if p.maximum is not None]
            stats = MetricStats(
                source,
                name,
                kind,
                sum(p.series_count for p in group),
                sum(p.instances for p in group),
                count,
                min(values_min) if values_min else None,
                max(values_max) if values_max else None,
                average,
                max(tails, key=lambda tail: tail[1][0])[1][1] if tails else None,
                sum_present([p.delta for p in group]),
                MetricCatalog.unit_of(name, kind),
                sum_present([p.observations for p in group]),
                qs.get(0.5),
                qs.get(0.9),
                qs.get(0.99),
            )
            if not stats.series or stats.constant:
                constants.append(stats)
                continue
            shown, hidden = SampleSet.view_series(
                {
                    view: SampleSet.merged([p.parts[view] for p in group])
                    for view in VIEWS
                },
                MetricCatalog.combines_mean(source, name, kind),
                SampleSet.PANEL_MAX_POINTS,
            )
            panels.append(
                MetricPanel(
                    source,
                    name,
                    SampleSet._panel_title(name, kind, stats.unit),
                    stats.unit,
                    shown,
                    stats,
                    hidden,
                )
            )
        return panels, constants

    def node_rows(self, logs: TraceLogs, job_id: str) -> list[NodeRow]:
        counts = {part.node: (part.samples, len(part.gpus)) for part in self.parts}
        rows = [
            replace(
                row,
                samples=counts.get(row.node, (0, 0))[0],
                gpus=counts.get(row.node, (0, 0))[1],
            )
            for row in logs.node_rows(job_id)
        ]

        known = {row.node for row in rows}
        rows.extend(
            NodeRow(
                node,
                "master" if node == "mpimaster-0" else "worker",
                "—",
                "no data",
                "node analysis not received",
                False,
                0,
                0,
            )
            for node in self.missing_nodes
            if node not in known
        )
        return sorted(
            [
                replace(
                    row,
                    metrics_complete=False,
                    metrics_status="node analysis not received",
                )
                if row.node in self.missing_nodes
                else row
                for row in rows
            ],
            key=lambda row: row.node,
        )
