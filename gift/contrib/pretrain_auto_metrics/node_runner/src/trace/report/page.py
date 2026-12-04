import html
import json
from collections.abc import Iterable
from typing import Optional

from .assets import CSS, JS
from .backend import PythonSamples
from .catalog import MetricCatalog
from .chart import MetricChart, RunChart
from .native import SampleSet
from .format import SOURCE_LABELS, Palette, ReportFormat
from .model import (
    ENGINE_VIEW,
    NODE_VIEW,
    VIEWS,
    Attempt,
    Event,
    GpuStats,
    Job,
    MetricPanel,
    MetricStats,
    NodeRow,
    ProfileStats,
    Run,
    ShooterStats,
)

MAX_ERROR_CHARS = 200

VIEW_LABELS = {ENGINE_VIEW: "by engine", NODE_VIEW: "by node"}


class ReportPage:
    NO_DATA = "—"
    UNSET = "unset"

    def __init__(
        self,
        run: Run,
        nodes: list[NodeRow],
        comparison: Iterable[Job] = (),
    ) -> None:
        self.run = run
        self.nodes = nodes
        self.job = run.job
        self.comparison = list(comparison)
        self._charts: list[str] = []
        self._next_chart_id = 0
        self.palette = Palette(self._palette_keys())

    def _palette_keys(self) -> list[str]:
        run = self.run
        keys = {
            key
            for view in VIEWS
            for series in [
                *(getattr(run.series[view], name) for name in SampleSet.CURVES),
                *(p.series[view] for p in self._all_panels()),
            ]
            for key in series
        } | {lane.key for view in VIEWS for lane in run.lanes[view]}
        engines = [lane.key for lane in run.lanes[ENGINE_VIEW]]
        return engines + sorted(keys, key=ReportFormat.natural_key)

    def _all_panels(self) -> list[MetricPanel]:
        return self.run.engine_panels + self.run.router_panels + self.run.gpu_panels

    def render(self) -> str:
        sections = [
            ("overview", "Overview", self._overview_tab()),
            ("gpu", f"GPU · nvidia-smi ({self.job.gpus})", self._gpu_tab()),
            ("overlay", "Chart overlay", self._overlay_section()),
            ("metrics", f"All metrics ({self._metrics_count()})", self._metrics_tab()),
        ]
        if len(self.comparison) > 1:
            sections.append(
                (
                    "runs",
                    f"Run comparison ({len(self.comparison)})",
                    self._comparison_tab(),
                )
            )
        links = "".join(
            f"<a href='#section-{key}'>{html.escape(label)}</a>"
            for key, label, _ in sections
        )
        panels = "".join(
            f"<div id='section-{key}' class='report-section'>{body}</div>"
            for key, _, body in sections
        )
        return (
            "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>PAM trace · {html.escape(self._title())}</title>"
            f"<style>{CSS}</style></head><body class='view-{ENGINE_VIEW}'>"
            f"<div class='page-head'><h1>{html.escape(self._title())}</h1>"
            f"<div class='sub'>{html.escape(self._subtitle())}</div></div>"
            f"<nav class='section-nav'>{links}{self._view_controls()}</nav>"
            + panels
            + "".join(self._charts)
            + f"<script>{JS}</script></body></html>"
        )

    def _view_controls(self) -> str:
        buttons = "".join(
            f"<button type='button' data-view-switch='{view}'>{label}</button>"
            for view, label in VIEW_LABELS.items()
        )
        legend = "".join(
            f"<span><i style='background:{Palette.color(i)}'></i>"
            f"{html.escape(ReportFormat.event_label(event))}</span>"
            for i, event in enumerate(self.run.gantt_rows)
        )
        return (
            f"<span class='view-switch'><span class='muted'>view:</span>{buttons}</span>"
            "<label class='shooter-toggle'><input id='show-shooters' type='checkbox'> "
            "shooters on charts</label>"
            f"<div class='shooter-legend'>{legend}"
            "<span class='muted'>solid — start, dashed — end</span></div>"
        )

    def _metrics_count(self) -> int:
        return len(self._all_panels())

    def _title(self) -> str:
        return self.job.meta.run_name or self.job.trace_id or "PAM trace"

    def _subtitle(self) -> str:
        bits = [
            f"job {self.job.trace_id or self.NO_DATA}",
            self.job.model_label,
            f"{ReportFormat.fmt_dur(self.job.duration)}",
            f"{self.job.nodes} nodes · {self.job.gpus} GPU",
            f"{ReportFormat.fmt_num(self.job.samples)} samples · {self.job.metrics} metrics",
        ]
        return "  ·  ".join(b for b in bits if b)

    def _overview_tab(self) -> str:
        boxes = ""
        for view in VIEWS:
            chart_id = self._new_chart_id()
            svg, payload = RunChart(self.run, chart_id, view, self.palette).render()
            self._stash(chart_id, payload)
            boxes += (
                f"<div class='chart-box' data-view='{view}'>{svg}"
                f"<div id='tooltip-{chart_id}' class='tooltip' hidden></div></div>"
            )
        chart = (
            "<section class='panel charts'><h2>Run timeline</h2>"
            "<div class='muted'>“by engine” — one line per model: model instances "
            "are summed, shares and latencies are averaged; “by node” — one line "
            "per node across all its instances, regardless of model. A point is "
            "the instance average over a grid step. GPU in both views is per node, "
            f"averaged over cards</div>{boxes}</section>"
        )
        return (
            self._findings_section()
            + self._summary_section()
            + chart
            + self._shooter_table()
            + self._egress_table()
            + self._attempts_table()
            + self._component_table()
            + self._barrier_table()
            + self._model_section()
            + self._engine_section()
            + self._nodes_table()
        )

    def _findings_section(self) -> str:
        findings: list[tuple[str, str, str]] = []
        job = self.job
        if not job.completed:
            findings.append(
                (
                    "err",
                    "job did not finish cleanly",
                    "the last attempt was interrupted",
                )
            )
        if job.failed:
            failed = [
                s for s in self.run.shooter_stats if s.status not in ("ok", "open")
            ]
            findings.append(
                (
                    "err",
                    f"failed shooters: {job.failed}",
                    ", ".join(s.label for s in failed[:6]),
                )
            )
        if job.meta.mode == "autometrics" and not job.shooters:
            findings.append(
                (
                    "warn",
                    "no shooter start events",
                    "a successful job exit does not confirm that the measurement ran; "
                    "check the config and the engine startup logs",
                )
            )
        if job.restarts:
            findings.append(("warn", f"job restarts: {job.restarts}", "see “Attempts”"))
        if job.engine_restarts:
            findings.append(
                (
                    "warn",
                    f"engine restarts: {job.engine_restarts}",
                    "a sample gap of over a minute while a shooter was running",
                )
            )
        throttled = [g for g in self.run.gpus if g.throttled_samples]
        if throttled:
            reasons = sorted({r for g in throttled for r in g.throttle_reasons})
            findings.append(
                (
                    "warn",
                    f"throttling on {len(throttled)} of {len(self.run.gpus)} GPUs",
                    ", ".join(reasons),
                )
            )
        truncated = [n for n in self.nodes if not n.metrics_complete]
        if truncated:
            findings.append(
                (
                    "warn",
                    f"nodes with incomplete data: {len(truncated)}",
                    ", ".join(n.node for n in truncated[:6]),
                )
            )
        if not self.run.gpus:
            findings.append(
                (
                    "warn",
                    "no nvidia-smi samples",
                    "the GPU section of the report is empty",
                )
            )
        if not findings:
            findings.append(
                ("ok", "no obvious problems", "job finished, all shooters passed")
            )
        body = "".join(
            f"<div class='finding {kind}'><span class='tag'>"
            f"{'problem' if kind == 'err' else 'warning' if kind == 'warn' else 'ok'}"
            f"</span><span class='what'>{html.escape(what)}</span>"
            f"<span class='where'>{html.escape(where)}</span></div>"
            for kind, what, where in findings
        )
        return self._panel("What to check", f"<div class='findings'>{body}</div>")

    def _summary_section(self) -> str:
        job = self.job
        kpis = [
            ("duration", ReportFormat.fmt_dur(job.duration)),
            ("shooters", str(job.shooters)),
            ("failed", str(job.failed)),
            ("restarts", str(job.restarts)),
            ("engine restarts", str(job.engine_restarts)),
            ("peak tok/s", ReportFormat.fmt_num(job.peak_tok_s)),
            ("peak running", ReportFormat.fmt_num(job.peak_running)),
            ("GPU util avg, %", ReportFormat.fmt_num(job.gpu_util_avg, 1)),
            ("GPU power max", ReportFormat.fmt_unit(job.gpu_power_max, "W")),
        ]
        gpu_hours = job.gpus * job.duration / 3600 if job.gpus else None
        tokens = [t for t in (job.prompt_tokens, job.gen_tokens) if t is not None]
        cached = self._engine_stats("sglang:cached_tokens_total")
        efficiency = [
            ("prompt tokens", ReportFormat.fmt_num(job.prompt_tokens)),
            ("gen tokens", ReportFormat.fmt_num(job.gen_tokens)),
            ("prefill tok/s", self._rate(job.prompt_tokens, job.duration)),
            ("decode tok/s", self._rate(job.gen_tokens, job.duration)),
            (
                "from prefix cache",
                self._share(
                    cached.delta if cached is not None else None, job.prompt_tokens
                ),
            ),
            ("GPUs in job", str(job.gpus)),
            ("GPU·h", ReportFormat.fmt_num(gpu_hours, 1)),
            ("tok/(GPU·h)", self._rate(sum(tokens) if tokens else None, gpu_hours)),
            ("prefill tok/(GPU·h)", self._rate(job.prompt_tokens, gpu_hours)),
            ("decode tok/(GPU·h)", self._rate(job.gen_tokens, gpu_hours)),
        ]
        requests = self._engine_stats("sglang:num_requests_total")
        aborted = self._engine_stats("sglang:num_aborted_requests_total")
        retracted = self._engine_stats("sglang:num_retracted_requests_total")
        running = self._engine_stats("sglang:num_running_reqs")
        queue = self._engine_stats("sglang:num_queue_reqs")
        kv_usage = self._engine_stats("sglang:token_usage")
        cache_hit = self._engine_stats("sglang:cache_hit_rate")
        load = [
            (
                "requests",
                ReportFormat.fmt_num(requests.delta if requests is not None else None),
            ),
            (
                "aborted",
                ReportFormat.fmt_num(aborted.delta if aborted is not None else None),
            ),
            (
                "retracted",
                ReportFormat.fmt_num(
                    retracted.delta if retracted is not None else None
                ),
            ),
            (
                "running avg",
                ReportFormat.fmt_num(
                    running.average if running is not None else None, 1
                ),
            ),
            (
                "queue max",
                ReportFormat.fmt_num(queue.maximum if queue is not None else None),
            ),
            (
                "KV usage avg",
                self._stat_unit(
                    kv_usage, kv_usage.average if kv_usage is not None else None
                ),
            ),
            (
                "cache hit avg",
                self._stat_unit(
                    cache_hit, cache_hit.average if cache_hit is not None else None
                ),
            ),
            ("TTFT p50 / p99", self._quantiles("sglang:time_to_first_token_seconds")),
            ("ITL p50 / p99", self._quantiles("sglang:inter_token_latency_seconds")),
            ("e2e p50 / p99", self._quantiles("sglang:e2e_request_latency_seconds")),
        ]
        return self._panel(
            "Summary",
            f"<div class='sub'>start: {self._abs(job.start_ts)}"
            f" &nbsp;·&nbsp; end: {self._abs(job.end_ts)}</div>"
            f"<div class='kpis' style='margin-top:12px'>{self._kpi_cards(kpis)}</div>"
            "<h4 style='margin-top:14px'>Tokens and efficiency</h4>"
            "<div class='muted'>prompt = prefill, gen = decode; tokens of all job "
            "engines, judges included. tok/s and GPU·h cover the whole measurement, "
            "not only active inference</div>"
            f"<div class='kpis'>{self._kpi_cards(efficiency)}</div>"
            "<h4 style='margin-top:14px'>Engine load</h4>"
            "<div class='muted'>requests are summed over all engines; running, queue, "
            "KV usage and cache hit are per instance, as in “Metric summary”; "
            "quantiles come from histogram buckets</div>"
            f"<div class='kpis'>{self._kpi_cards(load)}</div>",
        )

    def _engine_stats(self, metric: str) -> Optional[MetricStats]:
        candidates = [p.stats for p in self.run.engine_panels] + self.run.constants
        return next(
            (
                s
                for s in candidates
                if s.source == MetricCatalog.ENGINE and s.metric == metric
            ),
            None,
        )

    def _quantiles(self, metric: str) -> str:
        stats = self._engine_stats(metric)
        if stats is None:
            return self.NO_DATA
        return (
            f"{ReportFormat.fmt_unit(stats.p50, stats.unit)} / "
            f"{ReportFormat.fmt_unit(stats.p99, stats.unit)}"
        )

    @staticmethod
    def _stat_unit(stats: Optional[MetricStats], value: Optional[float]) -> str:
        return ReportFormat.fmt_unit(value, stats.unit if stats else "", 1)

    @staticmethod
    def _rate(amount: Optional[float], per: Optional[float]) -> str:
        if amount is None or not per:
            return ReportFormat.fmt_num(None)
        return ReportFormat.fmt_num(amount / per)

    @staticmethod
    def _share(part: Optional[float], whole: Optional[float]) -> str:
        if part is None or not whole:
            return ReportFormat.fmt_pct(None)
        return ReportFormat.fmt_pct(part / whole)

    def _model_section(self) -> str:
        meta = self.job.meta
        named = [
            ("run", meta.run_name),
            ("model", meta.model_class),
            ("size", meta.model_size),
            ("username", meta.model_username),
            ("checkpoint", meta.checkpoint_path),
            ("job", self.job.trace_id),
        ]
        counts = [
            ("nodes in config", meta.global_nnodes),
            ("nodes that sent metrics", self.job.nodes),
            ("GPUs in trace", self.job.gpus),
        ]
        cards = self._kpi_cards(
            [(label, value) for label, value in named if value]
        ) + self._kpi_cards(
            [(label, value) for label, value in counts if value is not None]
        )
        return self._panel("Model and launch", f"<div class='kpis'>{cards}</div>")

    def _engine_section(self) -> str:
        args = self.job.meta.inference_args
        if not args:
            return self._panel(
                "Engine arguments",
                "<div class='sub'>unknown: the trace was recorded before engine "
                "arguments were written to it</div>",
            )
        rows = [
            f"<tr><td class='mono'>{html.escape(key)}</td>"
            f"<td class='mono'>{html.escape(args[key])}</td></tr>"
            for key in sorted(args)
        ]
        return self._panel("Engine arguments", self._table(["argument", "value"], rows))

    def _attempts_table(self) -> str:
        attempts: list[Attempt] = self.run.attempts
        if not attempts:
            return ""
        rows = []
        total = len(attempts)
        for i, attempt in enumerate(attempts, start=1):
            if attempt.completed:
                status, status_cls = "completed", "status-ok"
            elif i < total:
                status, status_cls = "interrupted (restart)", "status-error"
            else:
                status, status_cls = "not completed", "status-error"
            rows.append(
                "<tr>"
                f"<td>{attempt.attempt}</td>"
                f"<td>{self._abs(attempt.start_ts)}</td>"
                f"<td>{self._abs(attempt.end_ts)}</td>"
                f"<td>{html.escape(ReportFormat.fmt_dur(attempt.duration))}</td>"
                f"<td class='{status_cls}'>{status}</td>"
                f"<td>{attempt.shooters}</td>"
                f"<td>{attempt.failed}</td>"
                "</tr>"
            )
        note = (
            "the job was restarted — each row is one attempt on the shared "
            "timeline of this run; attempts are counted by repeated "
            "kind=job events"
            if total > 1
            else "the job ran without restarts"
        )
        return self._panel(
            "Attempts / restarts",
            f"<div class='muted'>{note}</div>"
            + self._table(
                ["#", "start", "end", "duration", "status", "shooters", "failed"],
                rows,
            ),
        )

    def _shooter_table(self) -> str:
        stats: list[ShooterStats] = self.run.shooter_stats
        if not stats:
            return self._panel("Shooters", "<div class='muted'>no shooter events</div>")
        rows = []
        for item in stats:
            profiles = item.profiles or [
                ProfileStats(profile_label=self.NO_DATA, node="", endpoint="")
            ]
            for i, profile in enumerate(profiles):
                head = (
                    f"<td rowspan='{len(profiles)}'><b>{html.escape(item.label)}</b>"
                    f"<div class='muted'>{html.escape(item.phase or '')}</div></td>"
                    f"<td rowspan='{len(profiles)}'>"
                    f"{self._abs(item.event.start_ts)}</td>"
                    f"<td rowspan='{len(profiles)}'>"
                    f"{html.escape(ReportFormat.fmt_dur(item.duration))}</td>"
                    f"<td rowspan='{len(profiles)}' "
                    f"class='status-{html.escape(item.status)}'>"
                    f"{html.escape(item.status)}{self._error_cell(item)}</td>"
                    if i == 0
                    else ""
                )
                rows.append(
                    "<tr>" + head + f"<td>{html.escape(profile.profile_label)}</td>"
                    f"<td>{self._cell(profile.node)}</td>"
                    f"<td>{self._cell(profile.endpoint)}</td>"
                    f"<td>{ReportFormat.fmt_num(profile.gen_tokens)}</td>"
                    f"<td>{self._pair(profile.tok_s_avg, profile.tok_s_max)}</td>"
                    f"<td>{self._pair(profile.running_avg, profile.running_max, 1)}"
                    "</td>"
                    f"<td>{ReportFormat.fmt_num(profile.queue_max)}</td>"
                    f"<td>{ReportFormat.fmt_num(profile.ttft, 2)} s</td>"
                    f"<td>{ReportFormat.fmt_num(profile.e2e, 2)} s</td>"
                    f"<td>{ReportFormat.fmt_pct(profile.token_usage)}</td>"
                    f"<td>{ReportFormat.fmt_pct(profile.cache_hit)}</td>"
                    f"<td>{ReportFormat.fmt_num(profile.retracted)}</td>"
                    f"<td>{ReportFormat.fmt_num(profile.aborted)}</td>"
                    f"<td>{ReportFormat.fmt_num(profile.prompt_tokens)}</td>"
                    f"<td>{self._pair(profile.kv_used_avg, profile.kv_used_max)}</td>"
                    "</tr>"
                )
        return self._panel(
            "Metrics by shooter",
            "<div class='muted'>a row = one engine (node + port) over the shooter "
            "lifetime; a failed shooter shows the last traceback line, the full "
            "text is in the tooltip; for an open shooter “time” runs to the end "
            "of the attempt, an upper bound rather than a measurement</div>"
            + self._table(
                [
                    "shooter",
                    "start",
                    "time",
                    "status",
                    "engine",
                    "node",
                    "instance",
                    "gen tokens",
                    "tok/s avg/max",
                    "running avg/max",
                    "queue max",
                    "ttft",
                    "e2e",
                    "kv usage",
                    "cache hit",
                    "retracted",
                    "aborted",
                    "prompt tokens",
                    "kv tokens avg/max",
                ],
                rows,
            ),
        )

    def _egress_table(self) -> str:
        if not self.run.egress:
            return ""
        calls = sorted(
            ((dict(row.labels), row) for row in self.run.egress),
            key=lambda call: (
                call[0]["target"],
                call[0]["shooter"],
                call[0]["status_class"],
            ),
        )
        totals: dict[tuple[str, str], float] = {}
        for labels, row in calls:
            key = (labels["target"], labels["shooter"])
            totals[key] = totals.get(key, 0.0) + row.count
        rows = []
        for labels, row in calls:
            quantiles = dict(PythonSamples.histogram_quantiles(row.buckets))
            rows.append(
                "<tr>"
                f"<td>{html.escape(labels['target'])}</td>"
                f"<td>{html.escape(labels['shooter'])}</td>"
                f"<td>{html.escape(labels['status_class'])}</td>"
                f"<td>{ReportFormat.fmt_num(row.count)}</td>"
                f"<td>{self._share(row.count, totals[(labels['target'], labels['shooter'])])}"
                "</td>"
                f"<td>{ReportFormat.fmt_unit(row.total / row.count, 's')}</td>"
                f"<td>{ReportFormat.fmt_unit(quantiles.get(0.5), 's')}</td>"
                f"<td>{ReportFormat.fmt_unit(quantiles.get(0.9), 's')}</td>"
                f"<td>{ReportFormat.fmt_unit(quantiles.get(0.99), 's')}</td>"
                "</tr>"
            )
        return self._panel(
            "External services",
            "<div class='muted'>shooter requests to RLI and search via obm_proxy; "
            "time is from forwarding the request to the full service response; "
            "transport_error means the service did not respond (connection drop, "
            "timeout); share is of the shooter's requests to that service</div>"
            + self._table(
                [
                    "service",
                    "shooter",
                    "status",
                    "requests",
                    "share",
                    "time avg",
                    "p50",
                    "p90",
                    "p99",
                ],
                rows,
            ),
        )

    @classmethod
    def _error_cell(cls, item: ShooterStats) -> str:
        if not item.error:
            return ""
        lines = [line.strip() for line in item.error.splitlines() if line.strip()]
        if not lines:
            return ""
        return (
            f"<span class='err-line' title='{html.escape(item.error)}'>"
            f"{html.escape(lines[-1][:MAX_ERROR_CHARS])}</span>"
        )

    def _component_table(self) -> str:
        components: list[Event] = self.run.components
        if not components:
            return self._panel(
                "Engines and routers",
                "<div class='muted'>no samples — engines and routers were not "
                "scraped in this measurement</div>",
            )
        rows = [
            "<tr>"
            f"<td>{html.escape(event.source or '')}</td>"
            f"<td>{html.escape(event.log_profile or '')}</td>"
            f"<td>{self._cell(event.model_name)}</td>"
            f"<td>{self._cell(event.node)}</td>"
            f"<td>{html.escape(event.endpoint or '')}</td>"
            f"<td>{self._abs(event.start_ts)}</td>"
            f"<td>{self._abs(event.finish_ts)}</td>"
            f"<td>{html.escape(ReportFormat.fmt_dur(event.duration))}</td>"
            f"<td class='muted'>{event.incarnation}</td>"
            "</tr>"
            for event in components
        ]
        return self._panel(
            "Engines and routers",
            "<div class='muted'>an incarnation is a continuous run of samples; there "
            "is more than one if the process did not respond for over a minute. "
            "GPUs have their own tab</div>"
            + self._table(
                [
                    "source",
                    "profile",
                    "model",
                    "node",
                    "endpoint",
                    "start",
                    "end",
                    "uptime",
                    "incarnation",
                ],
                rows,
            ),
        )

    def _barrier_table(self) -> str:
        barriers: list[Event] = self.run.barriers
        if not barriers:
            return ""
        rows = []
        for event in sorted(barriers, key=lambda s: s.start_ts):
            waited = (
                ReportFormat.fmt_dur(event.duration)
                if event.duration >= 0.05
                else self.NO_DATA
            )
            status = html.escape(event.status)
            rows.append(
                "<tr>"
                f"<td>{html.escape(event.name)}</td>"
                f"<td>{self._abs(event.start_ts)}</td>"
                f"<td>{html.escape(waited)}</td>"
                f"<td class='status-{status}'>{status}</td>"
                "</tr>"
            )
        return self._panel(
            "Pipeline barriers",
            self._table(["barrier", "start", "wait", "status"], rows),
        )

    def _nodes_table(self) -> str:
        rows = [
            "<tr>"
            f"<td>{html.escape(node.node)}</td>"
            f"<td>{html.escape(node.role)}</td>"
            f"<td class='mono'>{html.escape(node.events_file)}</td>"
            f"<td class='mono'>{html.escape(node.metrics_file)}</td>"
            f"<td>{ReportFormat.fmt_num(node.samples)}</td>"
            f"<td>{node.gpus}</td>"
            f"<td class='{'' if node.metrics_complete else 'status-error'}'>"
            f"{html.escape(node.metrics_status)}</td>"
            "</tr>"
            for node in self.nodes
        ]
        return self._panel(
            "Nodes and trace files",
            "<div class='muted'>events-&lt;job&gt;.jsonl is written only by master; "
            "metrics-&lt;job&gt;.jsonl (compact pam-metrics-v2 batches; "
            "older per-line traces are still supported) is written by each node to "
            "artifacts/traces/&lt;node&gt;/</div>"
            + self._table(
                ["node", "role", "events", "metrics", "samples", "GPU", "recording"],
                rows,
            ),
        )

    def _comparison_tab(self) -> str:
        rows = []
        previous: Optional[Job] = None
        for i, job in enumerate(self.comparison, start=1):
            marker = " class='current'" if job.trace_id == self.job.trace_id else ""
            status_cls = "status-ok" if job.completed else "status-error"
            status = "completed" if job.completed else "not completed"
            d_dur = (
                html.escape(
                    ReportFormat.fmt_dur_delta(job.duration - previous.duration)
                )
                if previous
                else self.NO_DATA
            )
            d_tok = self._delta(
                job.peak_tok_s, previous.peak_tok_s if previous else None
            )
            d_gen = self._delta(
                job.gen_tokens, previous.gen_tokens if previous else None
            )
            d_engine = self._engine_delta(job, previous)
            rows.append(
                f"<tr{marker}>"
                f"<td>{i}</td>"
                f"<td>{self._cell(job.meta.run_name)}</td>"
                f"<td>{self._cell(job.model_label)}</td>"
                f"<td class='muted mono'>{self._cell(job.trace_id)}</td>"
                f"<td>{html.escape(ReportFormat.fmt_abs(job.start_ts, job.tz_offset_seconds))}</td>"
                f"<td>{html.escape(ReportFormat.fmt_dur(job.duration))} ({d_dur})</td>"
                f"<td class='{status_cls}'>{status}</td>"
                f"<td>{job.shooters}</td>"
                f"<td>{job.failed}</td>"
                f"<td>{job.restarts}</td>"
                f"<td>{self._nodes_gpus(job)}</td>"
                f"<td>{ReportFormat.fmt_num(job.peak_tok_s)} ({d_tok})</td>"
                f"<td>{ReportFormat.fmt_num(job.gen_tokens)} ({d_gen})</td>"
                f"<td>{ReportFormat.fmt_num(job.gpu_util_avg, 1)}</td>"
                f"<td class='mono'>{d_engine}</td>"
                "</tr>"
            )
            previous = job
        return self._panel(
            "Runs in this artifacts_path",
            "<div class='muted'>a row = a separate run (job) of the same "
            "checkpoint, oldest to newest; the table holds the latest runs of this "
            "artifacts_path, older measurements are left out. Δ is against the "
            "previous row, the run of this report is highlighted. Metric numbers "
            "come from the summary the run left next to its report. A dash means "
            "there is no summary: the measurement predates it, its samples were "
            "truncated or another report version computed the summary. "
            "“Engine” shows how the main engine arguments differ from the previous "
            "row. “Unchanged” means only the main engine flags matched; the router, "
            "judge and shooter settings are not compared and also move tok/s and "
            "duration. "
            "“Unknown” means one of the traces was recorded before arguments were "
            "written to it, so they cannot be compared. A dash only appears in the "
            "first row: there is nothing to compare it with</div>"
            + self._table(
                [
                    "#",
                    "run",
                    "model",
                    "job",
                    "start",
                    "duration (Δ)",
                    "status",
                    "shooters",
                    "failed",
                    "restarts",
                    "nodes / GPUs",
                    "peak tok/s (Δ)",
                    "gen tokens (Δ)",
                    "GPU util avg, %",
                    "engine (Δ)",
                ],
                rows,
            ),
        )

    def _engine_delta(self, job: Job, previous: Optional[Job]) -> str:
        if previous is None:
            return self.NO_DATA
        args = job.meta.inference_args
        before = previous.meta.inference_args
        if not args or not before:
            return "unknown"
        changes = [
            f"{key}: {before.get(key, self.UNSET)} → {args.get(key, self.UNSET)}"
            for key in sorted(set(args) | set(before))
            if args.get(key) != before.get(key)
        ]
        return self._folded(changes, 2) if changes else "unchanged"

    def _gpu_tab(self) -> str:
        if not self.run.gpus and not self.run.gpu_panels:
            return self._panel(
                "GPU",
                "<div class='muted'>nvidia-smi left no samples: either it was missing "
                "on the node or the sampler did not start</div>",
            )
        return self._gpu_summary() + self._gpu_table()

    def _gpu_summary(self) -> str:
        gpus: list[GpuStats] = self.run.gpus
        throttled = [g for g in gpus if g.throttled_samples]
        reasons = sorted({r for g in throttled for r in g.throttle_reasons})
        kpis = [
            ("GPUs in trace", str(len(gpus))),
            ("util avg, %", ReportFormat.fmt_num(self.job.gpu_util_avg, 1)),
            (
                "util max, %",
                ReportFormat.fmt_num(self._max(g.util_max for g in gpus), 1),
            ),
            ("power max", ReportFormat.fmt_unit(self.job.gpu_power_max, "W")),
            (
                "temp max",
                ReportFormat.fmt_unit(self._max(g.temp_max for g in gpus), "°C"),
            ),
            ("throttled GPUs", str(len(throttled))),
        ]
        warning = (
            f"<div class='sub status-warn'>throttling: {html.escape(', '.join(reasons))}"
            "</div>"
            if throttled
            else "<div class='sub status-ok'>no throttling "
            "(idle and the regular clock ceiling are not counted)</div>"
        )
        return self._panel(
            "GPU totals",
            f"{warning}<div class='kpis' style='margin-top:12px'>"
            f"{self._kpi_cards(kpis)}</div>",
        )

    def _gpu_table(self) -> str:
        gpus: list[GpuStats] = self.run.gpus
        rows = []
        for gpu in gpus:
            throttle_cls = "status-warn" if gpu.throttled_samples else ""
            rows.append(
                "<tr>"
                f"<td>{html.escape(gpu.node)}</td>"
                f"<td>{html.escape(gpu.index)}</td>"
                f"<td class='muted mono'>{html.escape(gpu.uuid)}</td>"
                f"<td>{self._pair(gpu.util_avg, gpu.util_max, 1)}</td>"
                f"<td>{ReportFormat.fmt_num(gpu.mem_util_avg, 1)}</td>"
                f"<td>{self._pair(gpu.mem_used_avg, gpu.mem_used_max)}</td>"
                f"<td>{ReportFormat.fmt_num(gpu.mem_total)}</td>"
                f"<td>{ReportFormat.fmt_pct(gpu.mem_used_pct)}</td>"
                f"<td>{self._pair(gpu.power_avg, gpu.power_max, 1)}</td>"
                f"<td>{ReportFormat.fmt_num(gpu.power_limit)}</td>"
                f"<td>{ReportFormat.fmt_pct(gpu.power_pct)}</td>"
                f"<td>{self._pair(gpu.temp_avg, gpu.temp_max, 1)}</td>"
                f"<td>{self._pair(gpu.clock_avg, gpu.clock_max)}</td>"
                f"<td>{ReportFormat.fmt_num(gpu.samples)}</td>"
                f"<td class='{throttle_cls}'>{ReportFormat.fmt_pct(gpu.throttled_share)}</td>"
                f"<td class='{throttle_cls}'>"
                f"{self._cell(', '.join(gpu.throttle_reasons))}</td>"
                "</tr>"
            )
        return self._panel(
            "GPU per card",
            "<div class='muted'>a row = one physical GPU over the whole run; "
            "mem in MiB, power in W. A card that stopped responding shows up as "
            "a lower sample count</div>"
            + self._table(
                [
                    "node",
                    "gpu",
                    "uuid",
                    "util avg/max, %",
                    "mem util avg, %",
                    "mem used avg/max",
                    "mem total",
                    "mem peak",
                    "power avg/max",
                    "power limit",
                    "power peak",
                    "temp avg/max, °C",
                    "clock avg/max, MHz",
                    "samples",
                    "throttling",
                    "reasons",
                ],
                rows,
            ),
        )

    def _overlay_section(self) -> str:
        return self._panel(
            "Chart overlay",
            "<div class='overlay-controls'>"
            "<a href='#section-metrics'>Pick metrics ↓</a>"
            "<label><input id='overlay-shared-scale' type='checkbox'> "
            "Shared Y scale (for matching units)</label>"
            "<button id='overlay-clear' type='button'>Clear selection</button></div>"
            "<div class='muted' id='overlay-scale-note'>"
            "Tick “Overlay” on the charts below. "
            "Time is shared; each metric has its own Y scale, shown in the legend.</div>"
            "<div id='overlay-legend' class='overlay-legend'></div>"
            "<div class='chart-box' id='overlay-chart' hidden>"
            "<svg id='trace-svg-overlay' viewBox='0 0 1180 340' width='100%' "
            "role='img' aria-label='Overlay of selected metrics'>"
            "<g id='overlay-plot'></g>"
            "<line id='hover-line-overlay' class='hover-line'/></svg>"
            "<div id='tooltip-overlay' class='tooltip' hidden></div></div>"
            "<script type='application/json' id='trace-data-overlay'>{}</script>",
        )

    def _metrics_tab(self) -> str:
        panels = self._all_panels()
        if not panels and not self.run.constants:
            return self._panel("Metrics", "<div class='muted'>no samples</div>")
        grouped = self._by_group(self.run.engine_panels + self.run.router_panels)
        if self.run.gpu_panels:
            grouped.append(("GPU · nvidia-smi", self.run.gpu_panels))
        nav = "".join(
            f"<a href='#group-{self._slug(title)}'>{html.escape(title)} "
            f"({len(group)})</a>"
            for title, group in grouped
        )
        sections = "".join(
            f"<section class='metric-group' id='group-{self._slug(title)}'>"
            f"<h4>{html.escape(title)}</h4>"
            f"<div class='grid'>{self._panels(group)}</div></section>"
            for title, group in grouped
        )
        return (
            self._coverage_section()
            + self._panel(
                "All metrics",
                "<div class='filter'>"
                "<input id='metric-filter' type='search' "
                "placeholder='filter by metric name, e.g. kv or latency'>"
                "<span class='count' id='metric-filter-count'></span></div>"
                f"<div class='group-nav'>{nav}</div>"
                f"{sections}",
            )
            + self._stats_table(panels)
            + self._constants_table()
        )

    @staticmethod
    def _by_group(panels: list[MetricPanel]) -> list[tuple[str, list[MetricPanel]]]:
        buckets: dict[str, list[MetricPanel]] = {}
        for panel in panels:
            buckets.setdefault(MetricCatalog.group_of(panel.metric), []).append(panel)
        for group in buckets.values():
            group.sort(key=lambda p: p.metric)
        return [
            (title, buckets[title])
            for title in MetricCatalog.group_order()
            if title in buckets
        ]

    def _coverage_section(self) -> str:
        rows = []
        for source in (
            MetricCatalog.ENGINE,
            MetricCatalog.ROUTER,
            MetricCatalog.NVIDIA_SMI,
        ):
            known = MetricCatalog.KNOWN_METRICS[source]
            seen = {panel.metric for panel in self._panels_of(source)} | {
                stats.metric for stats in self.run.constants if stats.source == source
            }
            rows.append(
                "<tr>"
                f"<td>{html.escape(SOURCE_LABELS.get(source, source))}</td>"
                f"<td>{len(seen)}</td>"
                f"<td>{len(known)}</td>"
                f"<td class='muted mono'>{self._missing(known, seen)}</td>"
                "</tr>"
            )
        return self._panel(
            "Scraper catalog coverage",
            "<div class='muted'>a metric is missing if the engine does not export it "
            "in this build or the feature is off, which is not necessarily a bug</div>"
            + self._table(["source", "collected", "in catalog", "not seen"], rows),
        )

    def _panels_of(self, source: str) -> list[MetricPanel]:
        if source == MetricCatalog.ENGINE:
            return self.run.engine_panels
        if source == MetricCatalog.ROUTER:
            return self.run.router_panels
        return self.run.gpu_panels

    def _stats_table(self, panels: list[MetricPanel]) -> str:
        rows = []
        for panel in sorted(panels, key=lambda p: (p.source, p.metric)):
            stats = panel.stats
            rows.append(
                "<tr>"
                f"<td class='metric-name'>{html.escape(stats.metric)}</td>"
                f"<td class='muted'>{html.escape(stats.kind)}</td>"
                f"<td>{stats.instances}</td>"
                f"<td>{stats.series}</td>"
                f"<td>{ReportFormat.fmt_unit(stats.minimum, stats.unit)}</td>"
                f"<td>{ReportFormat.fmt_unit(stats.average, stats.unit)}</td>"
                f"<td>{ReportFormat.fmt_unit(stats.maximum, stats.unit)}</td>"
                f"<td>{ReportFormat.fmt_unit(stats.last, stats.unit)}</td>"
                f"<td>{ReportFormat.fmt_num(stats.delta)}</td>"
                f"<td>{ReportFormat.fmt_num(stats.observations)}</td>"
                f"<td>{ReportFormat.fmt_unit(stats.p50, stats.unit)}</td>"
                f"<td>{ReportFormat.fmt_unit(stats.p90, stats.unit)}</td>"
                f"<td>{ReportFormat.fmt_unit(stats.p99, stats.unit)}</td>"
                "</tr>"
            )
        return self._panel(
            "Metric summary",
            "<div class='muted'>min/avg/max are per instance over all its "
            "samples: not cluster-wide like “peak tok/s” in the header, and not "
            "from the thinned chart; for histograms avg is the observation sum "
            "over their count, like ttft in the shooter table; last is the last "
            "sample of one instance, not a sum over all; delta is the counter "
            "increase over the run accounting for restarts; p50/p90/p99 come from "
            "histogram buckets</div>"
            + self._table(
                [
                    "metric",
                    "type",
                    "instances",
                    "series",
                    "min",
                    "avg",
                    "max",
                    "last",
                    "delta",
                    "observations",
                    "p50",
                    "p90",
                    "p99",
                ],
                rows,
            ),
        )

    def _panels(self, panels: list[MetricPanel]) -> str:
        return "".join(self._metric_card(panel) for panel in panels)

    def _metric_card(self, panel: MetricPanel) -> str:
        boxes, picks = "", ""
        for view in VIEWS:
            chart_id = self._new_chart_id()
            svg, payload = MetricChart(
                self.run, chart_id, panel, view, self.palette
            ).render()
            self._stash(chart_id, payload)
            picks += f" data-overlay-{view}='{chart_id}'"
            hidden = (
                f"<div class='muted'>showing the {len(panel.series[view])} largest "
                f"series of {len(panel.series[view]) + panel.hidden_series[view]}"
                "</div>"
                if panel.hidden_series.get(view)
                else ""
            )
            boxes += (
                f"<div class='chart-box' data-view='{view}'>{hidden}{svg}"
                f"<div id='tooltip-{chart_id}' class='tooltip' hidden></div></div>"
            )
        stats = panel.stats
        chips = [("avg", ReportFormat.fmt_unit(stats.average, stats.unit))]
        chips.append(("max", ReportFormat.fmt_unit(stats.maximum, stats.unit)))
        if stats.delta is not None:
            chips.append(("Δ", ReportFormat.fmt_num(stats.delta)))
        if stats.p99 is not None:
            chips.append(("p99", ReportFormat.fmt_unit(stats.p99, stats.unit)))
        return (
            f"<details class='metric' open data-metric='{html.escape(panel.metric.lower())}'>"
            f"<summary><h3>{html.escape(panel.title)}</h3>"
            "<div class='chips'>"
            + "".join(
                f"<span>{html.escape(label)} <b>{html.escape(value)}</b></span>"
                for label, value in chips
            )
            + "</div></summary>"
            f"<label class='overlay-pick'><input type='checkbox'{picks}> Overlay</label>"
            f"{boxes}</details>"
        )

    def _constants_table(self) -> str:
        constants: list[MetricStats] = self.run.constants
        if not constants:
            return ""
        rows = [
            "<tr>"
            f"<td>{html.escape(SOURCE_LABELS.get(stats.source, stats.source))}</td>"
            f"<td class='metric-name'>{html.escape(stats.metric)}</td>"
            f"<td class='muted'>{html.escape(stats.kind)}</td>"
            f"<td>{stats.instances}</td>"
            f"<td>{ReportFormat.fmt_unit(stats.maximum, stats.unit)}</td>"
            "</tr>"
            for stats in sorted(constants, key=lambda s: (s.source, s.metric))
        ]
        return self._panel(
            "Metrics unchanged over the run",
            "<div class='muted'>the value never changed and the chart would be "
            "flat; these are mostly engine capacities and settings</div>"
            + self._table(["source", "metric", "type", "instances", "value"], rows),
        )

    def _new_chart_id(self) -> str:
        self._next_chart_id += 1
        return str(self._next_chart_id)

    def _stash(self, chart_id: str, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
        self._charts.append(
            f"<script type='application/json' id='trace-data-{chart_id}'>"
            f"{body}</script>"
        )

    @classmethod
    def _nodes_gpus(cls, job: Job) -> str:
        return f"{job.nodes} / {job.gpus}" if job.metrics_known else cls.NO_DATA

    @staticmethod
    def _slug(title: str) -> str:
        return "".join(c if c.isalnum() else "-" for c in title.lower())

    @staticmethod
    def _max(values: Iterable[Optional[float]]) -> Optional[float]:
        known = [v for v in values if v is not None]
        return max(known) if known else None

    @classmethod
    def _missing(cls, known: dict, seen: set[str]) -> str:
        absent = sorted(set(known) - seen)
        return cls._folded(absent, 6) if absent else cls.NO_DATA

    @staticmethod
    def _folded(items: list[str], head: int) -> str:
        shown = html.escape(", ".join(items[:head]))
        if len(items) <= head:
            return shown
        return (
            f"<details class='more'><summary>{shown} … "
            f"<b>+{len(items) - head}</b></summary>"
            f"{html.escape(', '.join(items[head:]))}</details>"
        )

    @staticmethod
    def _panel(title: str, body: str) -> str:
        return f"<section class='panel'><h2>{title}</h2>{body}</section>"

    @staticmethod
    def _table(headers: list[str], rows: list[str]) -> str:
        head = "".join(f"<th>{h}</th>" for h in headers)
        return (
            f"<div class='scroll-x'><table><thead><tr>{head}</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
        )

    @staticmethod
    def _kpi_cards(items: Iterable[tuple[str, object]]) -> str:
        return "".join(
            f"<div class='kpi'><b>{html.escape(str(value))}</b>"
            f"<span>{html.escape(label)}</span></div>"
            for label, value in items
        )

    @staticmethod
    def _pair(avg: Optional[float], peak: Optional[float], digits: int = 0) -> str:
        return f"{ReportFormat.fmt_num(avg, digits)} / {ReportFormat.fmt_num(peak, digits)}"

    @classmethod
    def _cell(cls, value: Optional[str]) -> str:
        return html.escape(value) if value else cls.NO_DATA

    @classmethod
    def _delta(cls, current: Optional[float], previous: Optional[float]) -> str:
        if current is None or previous is None:
            return cls.NO_DATA
        return ReportFormat.fmt_delta(current - previous)

    def _abs(self, ts: Optional[float]) -> str:
        return html.escape(ReportFormat.fmt_abs(ts, self.job.tz_offset_seconds))
