from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace
from itertools import pairwise
from typing import TYPE_CHECKING, Optional

from .catalog import MetricCatalog
from .format import ReportFormat
from .model import (
    ENGINE_VIEW,
    VIEWS,
    Attempt,
    Event,
    GpuStats,
    Job,
    JobMeta,
    Lane,
    LaneSegment,
    MetricPanel,
    Run,
    RunSeries,
    Series,
    ShooterStats,
)
from .native import SampleSet

if TYPE_CHECKING:
    from .prepared import PreparedSamples


class RunBuilder:
    OK_STATUSES = ("ok", "open")
    CLEANUP_BARRIER = "CLEANUP"

    def __init__(
        self,
        trace_id: str,
        events: list[Event],
        samples: "SampleSet | PreparedSamples",
        meta: JobMeta,
    ) -> None:
        self.trace_id = trace_id
        self.meta = meta
        self.samples = samples
        self.events = self._closed(events)
        self.shooters = [s for s in self.events if s.kind == "shooter"]
        self.phases = [s for s in self.events if s.kind == "phase"]
        self.barriers = [s for s in self.events if s.kind == "barrier"]

    def _closed(self, events: list[Event]) -> list[Event]:
        if all(event.end_ts is not None for event in events):
            return events
        first_start: dict[int, float] = {}
        for event in events:
            known = first_start.get(event.attempt, event.start_ts)
            first_start[event.attempt] = min(known, event.start_ts)
        assert isinstance(self.samples, SampleSet)
        timestamps = self.samples.timestamps()
        trace_end = max([e.finish_ts for e in events] + timestamps[-1:])
        closed = []
        for event in events:
            if event.end_ts is not None:
                closed.append(event)
                continue
            next_start = self.meta.attempt_starts.get(
                event.attempt + 1, first_start.get(event.attempt + 1)
            )
            if next_start is None:
                end = trace_end
            else:
                before = bisect_left(timestamps, next_start)
                end = timestamps[before - 1] if before else next_start
            closed.append(replace(event, end_ts=max(end, event.start_ts)))
        return closed

    def build(self) -> Run:
        t0, t1 = self._bounds()
        attempts = self._attempts()
        components = [
            event
            for event in self.samples.component_events()
            if event.source in MetricCatalog.PROCESS_SOURCES
        ]
        step = self.grid(SampleSet.PANEL_MAX_POINTS)
        gpu_panels, gpu_constants = self.samples.panels(MetricCatalog.NVIDIA_SMI, step)
        engine_panels, engine_constants = self.samples.panels(
            MetricCatalog.ENGINE, step
        )
        router_panels, router_constants = self.samples.panels(
            MetricCatalog.ROUTER, step
        )
        gpus = self.samples.gpu_rows()
        return Run(
            job=self._job(t0, t1, attempts, components, gpus),
            t0=t0,
            t1=t1,
            attempts=attempts,
            gantt_rows=sorted(self.shooters or self.phases, key=lambda s: s.start_ts),
            lanes={view: self._lanes(components, view) for view in VIEWS},
            phases=self.phases,
            barriers=self.barriers,
            shooter_stats=[
                self._shooter_stats(event)
                for event in sorted(self.shooters, key=lambda s: s.start_ts)
            ],
            components=components,
            series=self._series(),
            gpus=gpus,
            gpu_panels=self._ordered_gpu_panels(gpu_panels),
            engine_panels=engine_panels,
            router_panels=router_panels,
            constants=gpu_constants + engine_constants + router_constants,
            egress=self.samples.egress(),
        )

    def job(self) -> Job:
        t0, t1 = self._bounds()
        components = self.samples.component_events()
        return self._job(t0, t1, self._attempts(), components, self.samples.gpu_rows())

    def grid(self, max_points: int) -> float:
        bounds = (
            (
                min(e.start_ts for e in self.events),
                max(e.finish_ts for e in self.events),
            )
            if self.events
            else self.samples.ts_range()
        )
        span = bounds[1] - bounds[0] if bounds else 0.0
        return SampleSet.grid_step(span, max_points)

    def _bounds(self) -> tuple[float, float]:
        starts = [s.start_ts for s in self.events]
        finishes = [s.finish_ts for s in self.events]
        sample_range = self.samples.ts_range()
        if sample_range is not None:
            starts.append(sample_range[0])
            finishes.append(sample_range[1])
        t0, t1 = min(starts), max(finishes)
        return t0, (t1 if t1 > t0 else t0 + 1.0)

    def _attempts(self) -> list[Attempt]:
        starts = self.meta.attempt_starts
        by_attempt: dict[int, list[Event]] = {attempt: [] for attempt in starts}
        for event in self.events:
            by_attempt.setdefault(event.attempt, []).append(event)

        attempts = []
        for attempt, group in sorted(by_attempt.items()):
            shooters = [s for s in group if s.kind == "shooter"]
            if group:
                start_ts = min(s.start_ts for s in group)
                end_ts = max(s.finish_ts for s in group)
            else:
                start_ts = starts[attempt]
                end_ts = starts.get(attempt + 1, start_ts)
            attempts.append(
                Attempt(
                    attempt=attempt,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    completed=any(
                        s.kind == "barrier"
                        and s.name == self.CLEANUP_BARRIER
                        and s.status == "ok"
                        for s in group
                    ),
                    shooters=len(shooters),
                    failed=len([s for s in shooters if not self._is_ok(s)]),
                )
            )
        attempts.sort(key=lambda a: a.start_ts)
        return attempts

    def _shooter_stats(self, event: Event) -> ShooterStats:
        window = self.samples.window(
            event.start_ts, event.finish_ts, self._profiles_for_event(event)
        )
        return ShooterStats(
            event=event,
            label=ReportFormat.event_label(event),
            duration=event.duration,
            status=event.status,
            phase=event.phase,
            error=event.error,
            profiles=window.profile_rows(),
        )

    @staticmethod
    def _lanes(components: list[Event], view: str) -> list[Lane]:
        spans: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
        for c in components:
            if c.source != MetricCatalog.ENGINE:
                continue
            profile = ReportFormat.group_label(c.log_profile or "")
            if view == ENGINE_VIEW:
                key, member = c.log_profile or "", f"{c.node} {c.endpoint}"
            else:
                key, member = c.node or "", f"{profile} {c.endpoint}"
            spans[key].append((c.start_ts, c.finish_ts, member))
        lanes = []
        for key, group in spans.items():
            stamps = sorted({t for start, end, _ in group for t in (start, end)})
            segments = []
            for a, b in pairwise(stamps):
                members = tuple(sorted(m for s, e, m in group if s <= a and b <= e))
                if members:
                    segments.append(LaneSegment(a, b, members))
            lanes.append(Lane(key, segments))
        if view == ENGINE_VIEW:
            return sorted(
                lanes,
                key=lambda lane: (
                    lane.key != "evaluated",
                    min((s.start_ts for s in lane.segments), default=0.0),
                ),
            )
        return sorted(lanes, key=lambda lane: ReportFormat.natural_key(lane.key))

    def _series(self) -> dict[str, RunSeries]:
        curves = self.samples.curves(self.grid(SampleSet.MAX_POINTS))
        result: dict[str, dict[str, Series]] = {view: {} for view in VIEWS}
        hidden: dict[str, dict[str, int]] = {view: {} for view in VIEWS}
        for name, parts in curves.items():
            metric, kind = SampleSet.CURVES[name]
            shown, counts = SampleSet.view_series(
                parts,
                MetricCatalog.combines_mean(MetricCatalog.ENGINE, metric, kind),
                SampleSet.MAX_POINTS,
            )
            for view in VIEWS:
                result[view][name] = shown[view]
                if counts[view]:
                    hidden[view][name] = counts[view]
        return {view: RunSeries(**result[view], hidden=hidden[view]) for view in VIEWS}

    def _job(
        self,
        t0: float,
        t1: float,
        attempts: list[Attempt],
        components: list[Event],
        gpus: list[GpuStats],
    ) -> Job:
        engine = self.samples.engine()
        gpu_set = self.samples.of_source(MetricCatalog.NVIDIA_SMI)
        return Job(
            trace_id=self.trace_id,
            meta=self.meta,
            start_ts=t0,
            end_ts=t1,
            shooters=len(self.shooters),
            failed=len([s for s in self.shooters if not self._is_ok(s)]),
            restarts=max(0, len(attempts) - 1),
            engine_restarts=self._engine_restarts(components),
            completed=bool(attempts and attempts[-1].completed),
            nodes=len(self.samples.nodes()),
            gpus=len(gpus),
            samples=len(self.samples),
            metrics=len(self.samples.metric_names()),
            peak_tok_s=engine.gauge_stat("sglang:gen_throughput", "max"),
            peak_running=engine.gauge_stat("sglang:num_running_reqs", "max"),
            gen_tokens=engine.counter_delta("sglang:generation_tokens_total"),
            prompt_tokens=engine.counter_delta("sglang:prompt_tokens_total"),
            gpu_util_avg=gpu_set.gauge_stat(
                MetricCatalog.UTILIZATION_GPU, "mean", combine="mean"
            ),
            gpu_power_max=max(
                (g.power_max for g in gpus if g.power_max is not None), default=None
            ),
        )

    @staticmethod
    def _ordered_gpu_panels(panels: list[MetricPanel]) -> list[MetricPanel]:
        order = [metric for metric, _ in MetricCatalog.GPU_PANELS]
        titles = dict(MetricCatalog.GPU_PANELS)
        renamed = [
            MetricPanel(
                source=panel.source,
                metric=panel.metric,
                title=titles.get(panel.metric, panel.title),
                unit=panel.unit,
                series=panel.series,
                stats=panel.stats,
                hidden_series=panel.hidden_series,
            )
            for panel in panels
        ]
        return sorted(
            renamed,
            key=lambda p: (
                order.index(p.metric) if p.metric in order else len(order),
                p.metric,
            ),
        )

    @classmethod
    def _is_ok(cls, event: Event) -> bool:
        return event.status in cls.OK_STATUSES

    def _engine_restarts(self, components: list[Event]) -> int:
        groups: dict[tuple, list[Event]] = defaultdict(list)
        for component in components:
            if component.source != MetricCatalog.ENGINE:
                continue
            groups[
                (
                    component.log_profile,
                    component.model_name,
                    component.node,
                    component.endpoint,
                )
            ].append(component)
        restarts = 0
        for same in groups.values():
            same.sort(key=lambda c: c.start_ts)
            for prev, cur in pairwise(same):
                if self._shooter_spans(prev.finish_ts, cur.start_ts, prev.log_profile):
                    restarts += 1
        return restarts

    def _shooter_spans(
        self, gap_start: float, gap_end: float, profile: Optional[str]
    ) -> bool:
        return any(
            shooter.start_ts < gap_end
            and shooter.finish_ts > gap_start
            and profile in self._profiles_for_event(shooter)
            for shooter in self.shooters
        )

    @staticmethod
    def _profiles_for_event(event: Event) -> set[str]:
        if event.phase == "scoring":
            return {event.secondary_model or "scoring"}
        if event.phase == "parallel" and event.secondary_model:
            return {"evaluated", event.secondary_model}
        return {"evaluated"}
