import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..metrics.model import EGRESS_DURATION
from ..metrics.scraper import SCRAPE_INTERVAL_SECONDS
from .backend import PythonSamples
from .catalog import MetricCatalog
from .collect import TraceLogs
from .format import PROFILE_LABELS, ReportFormat
from .model import (
    ENGINE_VIEW,
    VIEWS,
    Event,
    GpuStats,
    LabeledHistogram,
    MetricPanel,
    MetricStats,
    NodeRow,
    Partial,
    ProfileStats,
    Series,
)

COMPONENT_GAP_SECONDS = 60.0
STALE_SERIES_SECONDS = 2 * SCRAPE_INTERVAL_SECONDS


class SampleSet:
    MAX_POINTS = 2000
    PANEL_MAX_POINTS = 240
    PANEL_MAX_SERIES = 16
    CURVES = {
        "throughput": ("sglang:gen_throughput", "gauge"),
        "running": ("sglang:num_running_reqs", "gauge"),
        "queue": ("sglang:num_queue_reqs", "gauge"),
        "cache_hit": ("sglang:cache_hit_rate", "gauge"),
        "prompt": ("sglang:prompt_tokens_total", "counter"),
        "generation": ("sglang:generation_tokens_total", "counter"),
        "kv_used": ("sglang:kv_used_tokens", "gauge"),
    }

    def __init__(self, data: PythonSamples) -> None:
        self._gauge_stats: dict[tuple[str, str], tuple[float, float]] = {}
        self.data = data

    @classmethod
    def read(cls, traces_dir: Path, job_id: str) -> "SampleSet":
        paths = sorted(traces_dir.glob(f"*/metrics-{job_id}.jsonl"))
        return cls(
            PythonSamples.read([(str(path), path.parent.name) for path in paths])
        )

    @classmethod
    def empty(cls) -> "SampleSet":
        return cls(PythonSamples.read([], 1))

    def engine(self) -> "SampleSet":
        return self.of_source(MetricCatalog.ENGINE)

    def __len__(self) -> int:
        return len(self.data)

    def of_source(self, source: str) -> "SampleSet":
        return SampleSet(self.data.source(source))

    def egress(self) -> list[LabeledHistogram]:
        rows = self.data.source(MetricCatalog.OBM_PROXY)
        sums = rows.deltas(EGRESS_DURATION + "_sum", from_zero=True)
        buckets: dict[tuple, dict[float, float]] = defaultdict(dict)
        for key, value in rows.deltas(
            EGRESS_DURATION + "_bucket", from_zero=True
        ).items():
            labels = dict(key[-1])
            bound = float(labels.pop("le"))
            buckets[(*key[:-1], tuple(sorted(labels.items())))][bound] = value
        return LabeledHistogram.merged(
            [
                LabeledHistogram(key[-1], count, sums[key], buckets[key])
                for key, count in rows.deltas(
                    EGRESS_DURATION + "_count", from_zero=True
                ).items()
            ]
        )

    def window(
        self, start_ts: float, end_ts: float, profiles: set[str] | None
    ) -> "SampleSet":
        return SampleSet(
            self.data.window(
                start_ts, end_ts, sorted(profiles) if profiles is not None else None
            )
        )

    def nodes(self) -> set[str]:
        return self.data.nodes()

    def metric_names(self) -> set[str]:
        return {name for name, _ in self.data.families()}

    def ts_range(self) -> tuple[float, float] | None:
        return self.data.bounds()

    def timestamps(self) -> list[float]:
        return self.data.timestamps()

    def counter_delta(self, metric: str) -> float | None:
        return self.data.counter_delta(metric)

    def gauge_stat(self, metric: str, how: str, combine: str = "sum") -> float | None:
        key = (metric, combine)
        stats = self._gauge_stats.get(key)
        if stats is None:
            stats = self.data.gauge_stats(
                metric, combine == "mean", STALE_SERIES_SECONDS
            )
            if stats is None:
                return None
            self._gauge_stats[key] = stats
        return stats[1] if how == "max" else stats[0]

    def histogram_mean(self, metric: str) -> float | None:
        return self.data.histogram_mean(metric)

    @staticmethod
    def _chart(
        rows: list[tuple[tuple[str, str, str], list[tuple[float, float]]]],
    ) -> Series:
        return {
            ReportFormat.instance_series_key(node, endpoint, profile): points
            for (node, endpoint, profile), points in rows
        }

    def curves(self, step: float) -> dict[str, dict[str, Partial]]:
        engine = self.data.source(MetricCatalog.ENGINE)
        return {
            name: self.grouped(
                self._chart(
                    engine.series(
                        metric,
                        kind,
                        MetricCatalog.is_mean_gauge(metric),
                        100.0 if MetricCatalog.is_fraction(metric) else 1.0,
                    )
                ),
                step,
            )
            for name, (metric, kind) in self.CURVES.items()
        }

    @staticmethod
    def grid_step(span: float, max_points: int) -> float:
        return float(max(2 * SCRAPE_INTERVAL_SECONDS, math.ceil(span / max_points)))

    @classmethod
    def grouped(
        cls, series: Series, step: float, engines: bool = True
    ) -> dict[str, Partial]:
        result = {}
        for view in VIEWS:
            groups: dict[str, list[list[tuple[float, float]]]] = defaultdict(list)
            for key, points in series.items():
                node, _, profile = key.split("|", 2)
                by_engine = view == ENGINE_VIEW and engines
                groups[profile if by_engine else node].append(points)
            result[view] = {
                group: cls._binned(lines, step) for group, lines in groups.items()
            }
        return result

    @classmethod
    def _binned(
        cls, lines: list[list[tuple[float, float]]], step: float
    ) -> list[tuple[float, float, float]]:
        stamps, means = [], []
        for points in lines:
            data = np.asarray(points, dtype=np.float64)
            bins, inverse = np.unique(
                np.floor(data[:, 0] / step) * step, return_inverse=True
            )
            stamps.append(bins)
            means.append(np.bincount(inverse, data[:, 1]) / np.bincount(inverse))
        means_all = np.concatenate(means)
        return cls._summed(np.concatenate(stamps), means_all, np.ones_like(means_all))

    @staticmethod
    def _summed(
        stamps: np.ndarray, totals: np.ndarray, counts: np.ndarray
    ) -> list[tuple[float, float, float]]:
        bins, inverse = np.unique(stamps, return_inverse=True)
        return list(
            zip(
                bins.tolist(),
                np.bincount(inverse, totals).tolist(),
                np.bincount(inverse, counts).tolist(),
            )
        )

    @classmethod
    def merged(cls, partials: list[Partial]) -> Partial:
        rows: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        for partial in partials:
            for key, points in partial.items():
                rows[key].extend(points)
        result = {}
        for key, points in rows.items():
            data = np.asarray(points, dtype=np.float64).reshape(-1, 3)
            result[key] = cls._summed(data[:, 0], data[:, 1], data[:, 2])
        return result

    @classmethod
    def view_series(
        cls, parts: dict[str, Partial], mean: bool, max_points: int
    ) -> tuple[dict[str, Series], dict[str, int]]:
        series, hidden = {}, {}
        for view in VIEWS:
            full = {
                key: [
                    (t, total / count if mean else total) for t, total, count in points
                ]
                for key, points in sorted(
                    parts[view].items(),
                    key=lambda item: ReportFormat.natural_key(item[0]),
                )
            }
            shown = cls.largest(full, cls.PANEL_MAX_SERIES)
            series[view] = cls._downsampled(shown, max_points)
            hidden[view] = len(full) - len(shown)
        return series, hidden

    def component_events(self) -> list[Event]:
        events = []
        for (source, profile, model, node, endpoint), windows in self.data.components(
            COMPONENT_GAP_SECONDS
        ):
            name = self._component_label(source, profile, model, node, endpoint)
            for incarnation, (start, end) in enumerate(windows, 1):
                events.append(
                    Event(
                        kind="component",
                        name=name,
                        start_ts=start,
                        end_ts=end,
                        status="ok",
                        secondary_model=model or None,
                        source=source,
                        log_profile=profile,
                        model_name=model or None,
                        endpoint=endpoint,
                        node=node or None,
                        incarnation=incarnation,
                    )
                )
        return sorted(
            events, key=lambda e: (e.source or "", e.log_profile or "", e.start_ts)
        )

    def profile_rows(self) -> list[ProfileStats]:
        rows = []
        for (profile, node, endpoint), data in self.data.profiles():
            engine = SampleSet(data)
            rows.append(
                ProfileStats(
                    profile_label=PROFILE_LABELS.get(profile, profile),
                    node=node,
                    endpoint=endpoint,
                    gen_tokens=engine.counter_delta("sglang:generation_tokens_total"),
                    prompt_tokens=engine.counter_delta("sglang:prompt_tokens_total"),
                    tok_s_avg=engine.gauge_stat("sglang:gen_throughput", "mean"),
                    tok_s_max=engine.gauge_stat("sglang:gen_throughput", "max"),
                    running_avg=engine.gauge_stat("sglang:num_running_reqs", "mean"),
                    running_max=engine.gauge_stat("sglang:num_running_reqs", "max"),
                    queue_max=engine.gauge_stat("sglang:num_queue_reqs", "max"),
                    token_usage=engine.gauge_stat("sglang:token_usage", "mean", "mean"),
                    cache_hit=engine.gauge_stat(
                        "sglang:cache_hit_rate", "mean", "mean"
                    ),
                    ttft=engine.histogram_mean("sglang:time_to_first_token_seconds"),
                    e2e=engine.histogram_mean("sglang:e2e_request_latency_seconds"),
                    retracted=engine.counter_delta(
                        "sglang:num_retracted_requests_total"
                    ),
                    aborted=engine.counter_delta("sglang:num_aborted_requests_total"),
                    kv_used_avg=engine.gauge_stat("sglang:kv_used_tokens", "mean"),
                    kv_used_max=engine.gauge_stat("sglang:kv_used_tokens", "max"),
                )
            )
        return rows

    def gpu_rows(self) -> list[GpuStats]:
        rows = []
        for (node, endpoint, uuid), masks, data in self.data.gpus():
            gpu = SampleSet(data)
            reasons = []
            for mask, _ in masks:
                for reason in MetricCatalog.throttle_causes(mask):
                    if reason not in reasons:
                        reasons.append(reason)
            rows.append(
                GpuStats(
                    node=node,
                    index=endpoint.partition(":")[2] or endpoint,
                    uuid=uuid,
                    util_avg=gpu.gauge_stat(MetricCatalog.UTILIZATION_GPU, "mean"),
                    util_max=gpu.gauge_stat(MetricCatalog.UTILIZATION_GPU, "max"),
                    mem_util_avg=gpu.gauge_stat(
                        MetricCatalog.UTILIZATION_MEMORY, "mean"
                    ),
                    mem_used_avg=gpu.gauge_stat(MetricCatalog.MEMORY_USED, "mean"),
                    mem_used_max=gpu.gauge_stat(MetricCatalog.MEMORY_USED, "max"),
                    mem_total=gpu.gauge_stat(MetricCatalog.MEMORY_TOTAL, "max"),
                    power_avg=gpu.gauge_stat(MetricCatalog.POWER_USAGE, "mean"),
                    power_max=gpu.gauge_stat(MetricCatalog.POWER_USAGE, "max"),
                    power_limit=gpu.gauge_stat(MetricCatalog.POWER_LIMIT, "max"),
                    temp_avg=gpu.gauge_stat(MetricCatalog.TEMPERATURE, "mean"),
                    temp_max=gpu.gauge_stat(MetricCatalog.TEMPERATURE, "max"),
                    clock_avg=gpu.gauge_stat(MetricCatalog.CLOCK_SM, "mean"),
                    clock_max=gpu.gauge_stat(MetricCatalog.CLOCK_SM, "max"),
                    samples=sum(count for _, count in masks),
                    throttled_samples=sum(
                        count
                        for mask, count in masks
                        if MetricCatalog.is_throttled(mask)
                    ),
                    throttle_reasons=tuple(reasons),
                )
            )
        return rows

    def panels(
        self, source: str, step: float
    ) -> tuple[list[MetricPanel], list[MetricStats]]:
        data = self.data.source(source)
        panels, constants = [], []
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
        for (family, kind), (
            rows,
            chart,
            quantile_rows,
            average,
            delta,
            observations,
        ) in zip(families, data.panel_data(specs), strict=True):
            series = self._chart(chart)
            if kind == "histogram":
                series = dict(sorted(series.items()))
            values = [value for points in series.values() for _, value in points]
            quantiles = dict(quantile_rows)
            stats = MetricStats(
                source=source,
                metric=family,
                kind=kind,
                series=len(series),
                instances=rows.instances(),
                points=len(values),
                minimum=min(values) if values else None,
                maximum=max(values) if values else None,
                average=(
                    average
                    if kind == "histogram"
                    else sum(values) / len(values)
                    if values
                    else None
                ),
                last=self._last_value(series),
                delta=delta,
                unit=MetricCatalog.unit_of(family, kind),
                observations=observations,
                p50=quantiles.get(0.5),
                p90=quantiles.get(0.9),
                p99=quantiles.get(0.99),
            )
            if not series or stats.constant:
                constants.append(stats)
                continue
            shown, hidden = self.view_series(
                self.grouped(series, step, source != MetricCatalog.NVIDIA_SMI),
                MetricCatalog.combines_mean(source, family, kind),
                self.PANEL_MAX_POINTS,
            )
            panels.append(
                MetricPanel(
                    source=source,
                    metric=family,
                    title=self._panel_title(family, kind, stats.unit),
                    unit=stats.unit,
                    series=shown,
                    stats=stats,
                    hidden_series=hidden,
                )
            )
        return panels, constants

    def node_rows(self, logs: TraceLogs, job_id: str) -> list[NodeRow]:
        counts = {
            node: (samples, gpus) for node, samples, gpus in self.data.node_counts()
        }
        return [
            replace(
                row,
                samples=counts.get(row.node, (0, 0))[0],
                gpus=counts.get(row.node, (0, 0))[1],
            )
            for row in logs.node_rows(job_id)
        ]

    @staticmethod
    def _last_value(series: Series) -> float | None:
        tail = [points[-1] for points in series.values() if points]
        if not tail:
            return None
        return max(tail, key=lambda p: p[0])[1]

    @staticmethod
    def largest(series: Series, limit: int) -> Series:
        if len(series) <= limit:
            return series
        ranked = sorted(
            series,
            key=lambda k: max((v for _, v in series[k]), default=0.0),
            reverse=True,
        )
        return {key: series[key] for key in sorted(ranked[:limit])}

    @staticmethod
    def _panel_title(family: str, kind: str, unit: str) -> str:
        if kind == "counter":
            return f"{family} · rate{f', {unit}' if unit else ''}"
        if kind == "histogram":
            return f"{family} · mean observation{f', {unit}' if unit else ''}"
        return f"{family}{f', {unit}' if unit else ''}"

    @classmethod
    def _downsampled(cls, series: Series, max_points: int) -> Series:
        return {
            key: cls._downsample(points, max_points) for key, points in series.items()
        }

    @classmethod
    def _downsample(
        cls, points: list[tuple[float, float]], max_points: int | None = None
    ) -> list[tuple[float, float]]:
        limit = max_points or cls.MAX_POINTS
        if len(points) <= limit:
            return points
        bin_size = len(points) / limit
        out = []
        for i in range(limit):
            chunk = points[int(i * bin_size) : int((i + 1) * bin_size)]
            out.append(max(chunk, key=lambda p: p[1]))
        return out

    @staticmethod
    def _component_label(
        source: str, profile: str, model_name: str, node: str, endpoint: str
    ) -> str:
        return " · ".join(p for p in (source, profile, model_name, node, endpoint) if p)
