import html
import math
from collections.abc import Callable
from math import ceil
from typing import Any, ClassVar, Optional

from .format import DEFAULT_COLOR, Palette, ReportFormat
from .model import ENGINE_VIEW, MetricPanel, Run, Series
from .native import STALE_SERIES_SECONDS, SampleSet

ColorOf = Callable[[str], Optional[str]]
Legend = list[tuple[str, str, str]]


class Chart:
    WIDTH = 1180
    RIGHT_W = 92
    X_TICKS = 8
    TITLE_H = 22
    AXIS_PAD = 36
    LEGEND_ROW_H = 14
    LEGEND_PAD = 8
    LEGEND_FONT = 11
    LABEL_FONT = 12
    GLYPH_W = 0.62

    GRID = "#1e2a40"
    MUTED = "#8b9bb4"
    PLOT_BG = "#0b1220"
    TEXT = "#d7e0ee"
    RESTART = "#e85d5d"

    @staticmethod
    def nice_max(vmax: float) -> float:
        if vmax <= 0:
            return 1.0
        exp = 10 ** math.floor(math.log10(vmax))
        steps = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
        return min((m * exp for m in steps if m * exp >= vmax), default=10.0 * exp)

    @staticmethod
    def x_ticks(t0: float, t1: float, count: int = 8) -> list[tuple[float, str]]:
        length = t1 - t0
        if length <= 0:
            return [(t0, "0:00")]
        if length < 3600:
            step = next(
                (c for c in (30, 60, 120, 180, 300, 600, 900) if length / c <= count),
                900,
            )
        elif length < 12 * 3600:
            step = max(1800.0, round(length / count / 1800) * 1800)
        else:
            step = max(3600.0, round(length / count / 3600) * 3600)
        ticks = []
        t = 0.0
        while t <= length + 1e-6:
            ticks.append((t0 + t, ReportFormat.fmt_clock(t, total=length)))
            t += step
        return ticks

    def __init__(self, run: Run, chart_id: str, label_w: int, palette: Palette) -> None:
        self.run = run
        self.chart_id = chart_id
        self.palette = palette
        self.shooter_colors = [Palette.color(i) for i in range(len(run.gantt_rows))]
        self.t0 = run.t0
        self.t1 = run.t1
        self.tz_offset_seconds = run.job.tz_offset_seconds
        self.plot_x = label_w
        self.plot_w = self.WIDTH - label_w - self.RIGHT_W

    def _stale_seconds(self, max_points: int) -> float:
        return max(STALE_SERIES_SECONDS, 2 * (self.t1 - self.t0) / max_points)

    def _gap_seconds(self, max_points: int) -> float:
        return 3 * SampleSet.grid_step(self.t1 - self.t0, max_points)

    def _svg(self, parts: list[str], height: float) -> str:
        return (
            f"<svg viewBox='0 0 {self.WIDTH} {height}' width='100%' role='img' "
            f"id='trace-svg-{self.chart_id}'>"
            + "".join(parts)
            + f"<line id='hover-line-{self.chart_id}' x1='0' x2='0' y1='0' y2='0' "
            "class='hover-line'/></svg>"
        )

    @classmethod
    def _text_w(cls, text: str, font_size: float) -> float:
        return len(text) * font_size * cls.GLYPH_W

    @classmethod
    def _fit(cls, text: str, width: float, font_size: float) -> str:
        if cls._text_w(text, font_size) <= width:
            return text
        keep = max(1, int(width / (font_size * cls.GLYPH_W)) - 1)
        head = keep // 2
        return f"{text[:head]}…{text[len(text) - (keep - head) :]}"

    def _map_x(self, ts: float) -> float:
        return self.plot_x + (ts - self.t0) / (self.t1 - self.t0) * self.plot_w

    def _panel_title(self, title: str, y: float) -> str:
        if not title:
            return ""
        return (
            f"<text x='12' y='{y + 14}' fill='{self.MUTED}' font-size='11'>"
            f"{html.escape(title)}</text>"
        )

    def _y_grid(self, plot_y: float, plot_h: float, ymax: float) -> str:
        parts = []
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = plot_y + plot_h * (1 - frac)
            parts.append(
                f"<line x1='{self.plot_x}' x2='{self.plot_x + self.plot_w}' "
                f"y1='{yy:.1f}' y2='{yy:.1f}' stroke='{self.GRID}'/>"
            )
            parts.append(
                f"<text x='{self.plot_x - 8}' y='{yy + 4:.1f}' text-anchor='end' "
                f"fill='{self.MUTED}' font-size='10'>{ReportFormat.fmt_num(ymax * frac)}</text>"
            )
        return "".join(parts)

    def _line(
        self,
        points: list[tuple[float, float]],
        *,
        color: str,
        plot_y: float,
        plot_h: float,
        ymax: float,
        fill: bool,
        gap: float,
        dash: str = "",
    ) -> str:
        pieces: list[list[tuple[float, float, float]]] = []
        for ts, value in points:
            point = (
                ts,
                self._map_x(ts),
                plot_y + plot_h * (1 - (value / ymax if ymax else 0)),
            )
            if pieces and ts - pieces[-1][-1][0] <= gap:
                pieces[-1].append(point)
            else:
                pieces.append([point])
        dash_attr = f" stroke-dasharray='{dash}'" if dash else ""
        parts = []
        for piece in pieces:
            mapped = [(px, py) for _, px, py in piece]
            if fill and len(mapped) >= 2:
                area = (
                    f"M {mapped[0][0]:.1f},{plot_y + plot_h:.1f} "
                    + " ".join(f"L {px:.1f},{py:.1f}" for px, py in mapped)
                    + f" L {mapped[-1][0]:.1f},{plot_y + plot_h:.1f} Z"
                )
                parts.append(f"<path d='{area}' fill='{color}' fill-opacity='0.18'/>")
            if len(mapped) == 1:
                px, py = mapped[0]
                parts.append(
                    f"<circle cx='{px:.1f}' cy='{py:.1f}' r='2.5' fill='{color}'/>"
                )
            else:
                d = " ".join(
                    f"{'M' if i == 0 else 'L'} {px:.1f},{py:.1f}"
                    for i, (px, py) in enumerate(mapped)
                )
                parts.append(
                    f"<path d='{d}' fill='none' stroke='{color}' "
                    f"stroke-width='1.7'{dash_attr}/>"
                )
        return "".join(parts)

    def _legend_entries(
        self, series: Series, color_of: ColorOf, legend: Optional[Legend]
    ) -> Legend:
        if legend is not None:
            return legend
        return [
            (k, ReportFormat.group_label(k), color_of(k) or DEFAULT_COLOR)
            for k in series
        ]

    def _legend_layout(
        self, entries: Legend
    ) -> list[tuple[float, int, str, str, str, str]]:
        left = self.plot_x + 8
        layout = []
        lx, row = left, 0
        for key, label, color in entries:
            shown = self._fit(label, self.plot_w - 30, self.LEGEND_FONT)
            width = 12 + self._text_w(shown, self.LEGEND_FONT) + 18
            if lx > left and lx + width > self.plot_x + self.plot_w:
                lx, row = left, row + 1
            layout.append((lx, row, key, label, shown, color))
            lx += width
        return layout

    def _legend_h(self, entries: Legend) -> float:
        layout = self._legend_layout(entries)
        rows = layout[-1][1] + 1 if layout else 1
        return max(self.TITLE_H, self.LEGEND_PAD + rows * self.LEGEND_ROW_H)

    def _legend(self, entries: Legend, y: float) -> str:
        parts = []
        for lx, row, key, label, shown, color in self._legend_layout(entries):
            ly = y + 2 + row * self.LEGEND_ROW_H
            parts.append(
                f"<g class='legend-item' data-series='{html.escape(key)}' "
                f"data-label='{html.escape(label)}'>"
                f"<title>{html.escape(label)}: hide / show</title>"
                f"<rect x='{lx:.1f}' y='{ly}' width='10' height='10' rx='2' "
                f"fill='{color}'/>"
                f"<text x='{lx + 14:.1f}' y='{ly + 9}' fill='{self.MUTED}' "
                f"font-size='{self.LEGEND_FONT}'>{html.escape(shown)}</text></g>"
            )
        return "".join(parts)

    def _x_axis(self, y: float) -> str:
        unit = "h:mm" if (self.t1 - self.t0) >= 3600 else "mm:ss"
        parts = [
            (
                f"<line x1='{self.plot_x}' x2='{self.plot_x + self.plot_w}' "
                f"y1='{y}' y2='{y}' stroke='{self.GRID}'/>"
            ),
            (
                f"<text x='{self.plot_x + self.plot_w / 2}' y='{y + 28}' "
                f"text-anchor='middle' fill='{self.MUTED}' font-size='11'>"
                f"active time since measurement start, {unit}</text>"
            ),
        ]
        for ts, label in Chart.x_ticks(self.t0, self.t1, self.X_TICKS):
            xx = self._map_x(ts)
            parts.append(
                f"<line x1='{xx:.1f}' x2='{xx:.1f}' y1='{y}' y2='{y + 4}' "
                f"stroke='{self.MUTED}'/>"
            )
            parts.append(
                f"<text x='{xx:.1f}' y='{y + 16}' text-anchor='middle' "
                f"fill='{self.MUTED}' font-size='10'>{label}</text>"
            )
        return "".join(parts)

    def _series_panel(
        self,
        *,
        title: str,
        series: Series,
        color_of: ColorOf,
        y: float,
        title_h: float,
        plot_h: float,
        fill: bool,
        gap: float,
        entries: Legend,
        dashes: Optional[dict[str, str]] = None,
    ) -> str:
        plot_y = y + title_h
        vmax = max(
            (max(v for _, v in points) for points in series.values() if points),
            default=0.0,
        )
        ymax = Chart.nice_max(vmax)

        parts = ["<g class='series-panel'>", self._panel_title(title, y)]
        parts.append(
            f"<rect x='{self.plot_x}' y='{plot_y}' width='{self.plot_w}' "
            f"height='{plot_h}' fill='{self.PLOT_BG}' stroke='{self.GRID}'/>"
        )
        parts.append(self._y_grid(plot_y, plot_h, ymax))
        for key, points in series.items():
            parts.append(f"<g data-line='{html.escape(key)}'>")
            parts.append(
                self._line(
                    points,
                    color=color_of(key) or DEFAULT_COLOR,
                    plot_y=plot_y,
                    plot_h=plot_h,
                    ymax=ymax,
                    fill=fill,
                    gap=gap,
                    dash=(dashes or {}).get(key) or "",
                )
            )
            parts.append("</g>")
        parts.append(self._legend(entries, y))
        parts.append("</g>")
        return "".join(parts)

    def _payload_events(self) -> list[dict[str, Any]]:
        return [
            {
                "label": ReportFormat.event_label(event),
                "start": event.start_ts - self.t0,
                "end": event.finish_ts - self.t0,
                "color": color,
            }
            for event, color in zip(self.run.gantt_rows, self.shooter_colors)
        ]

    def _shooter_marks(self, y: float, h: float) -> str:
        parts = []
        for event, color in zip(self.run.gantt_rows, self.shooter_colors):
            label = html.escape(ReportFormat.event_label(event))
            for ts, dash, what in (
                (event.start_ts, "", "start"),
                (event.finish_ts, " stroke-dasharray='5 3'", "end"),
            ):
                xx = self._map_x(ts)
                parts.append(
                    f"<line x1='{xx:.1f}' x2='{xx:.1f}' y1='{y:.1f}' "
                    f"y2='{y + h:.1f}' stroke='{color}' stroke-width='1.4'{dash}>"
                    f"<title>{label}: {what}</title></line>"
                )
        return f"<g class='shooter-marks'>{''.join(parts)}</g>"

    def _hover(
        self,
        prefix: str,
        unit: str,
        series: Series,
        label_of: Callable[[str], str] = ReportFormat.group_label,
    ) -> dict[str, Any]:
        return {
            "prefix": prefix,
            "unit": unit,
            "series": {
                label_of(key): [[ts - self.t0, value] for ts, value in points]
                for key, points in series.items()
            },
        }


class RunChart(Chart):
    LABEL_W = 240
    LABEL_MAX_W = 520
    LABEL_PAD = 16
    ROW_H = 26
    SERIES_PLOT_H = 168
    PAD_TOP = 28
    GAP = 18
    GANTT_MIN_H = 48
    PANEL_PAD = 28

    PHASE_FILLS: ClassVar[dict[str, str]] = {
        "single": "#5b9fd718",
        "scoring": "#e6c35c14",
        "parallel": "#6fbf7314",
    }

    def __init__(self, run: Run, chart_id: str, view: str, palette: Palette) -> None:
        self.view = view
        self.lanes = run.lanes[view]
        self.series = run.series[view]
        super().__init__(run, chart_id, self._label_w(run, view), palette)

        self.lanes_y = self.PAD_TOP
        self.lanes_h = self._rows_h(len(self.lanes))
        self.gantt_y = self.lanes_y + self.lanes_h + self.GAP
        self.gantt_h = self._rows_h(len(run.gantt_rows))
        self._panels = self._panel_specs()
        self._hovers = [panel.pop("hover") for panel in self._panels]
        for panel in self._panels:
            panel["entries"] = self._legend_entries(
                panel["series"], panel["color_of"], panel.pop("legend", None)
            )
            panel["title_h"] = self._legend_h(panel["entries"])
        self._panel_ys = []
        y = self.gantt_y + self.gantt_h + self.GAP
        for panel in self._panels:
            self._panel_ys.append(y)
            y += panel["title_h"] + self.SERIES_PLOT_H + self.GAP
        self.height = y - self.GAP + self.AXIS_PAD

    @classmethod
    def _rows_h(cls, rows: int) -> float:
        return max(cls.GANTT_MIN_H, cls.PANEL_PAD + rows * cls.ROW_H)

    @classmethod
    def _label_w(cls, run: Run, view: str) -> int:
        labels = [ReportFormat.event_label(s) for s in run.gantt_rows] + [
            ReportFormat.group_label(lane.key) for lane in run.lanes[view]
        ]
        needed = max(
            (cls._text_w(label, cls.LABEL_FONT) for label in labels), default=0.0
        )
        return int(min(max(cls.LABEL_W, ceil(needed) + cls.LABEL_PAD), cls.LABEL_MAX_W))

    def render(self) -> tuple[str, dict[str, Any]]:
        band_h = self.height - self.lanes_y - self.PANEL_PAD
        last = self._panels[-1]
        bottom = self._panel_ys[-1] + last["title_h"] + self.SERIES_PLOT_H
        parts = [
            self._defs(),
            self._phase_bands(band_h),
            self._restart_markers(band_h),
            self._lanes_panel(),
            self._gantt_panel(),
        ]
        parts += [
            self._series_panel(
                y=y,
                plot_h=self.SERIES_PLOT_H,
                gap=self._gap_seconds(SampleSet.MAX_POINTS),
                **panel,
            )
            for y, panel in zip(self._panel_ys, self._panels)
        ]
        parts.append(
            self._shooter_marks(
                self.gantt_y + self.TITLE_H, self.gantt_h - self.TITLE_H
            )
        )
        parts += [
            self._shooter_marks(y + panel["title_h"], self.SERIES_PLOT_H)
            for y, panel in zip(self._panel_ys, self._panels)
        ]
        parts.append(self._x_axis(bottom))
        return self._svg(parts, self.height), self._payload()

    def _panel_specs(self) -> list[dict[str, Any]]:
        series = self.series
        color_of = self.palette.get
        label_of = ReportFormat.group_label
        return [
            {
                "title": self._title("gen throughput, tok/s", "throughput"),
                "series": series.throughput,
                "color_of": color_of,
                "fill": True,
                "hover": [
                    self._hover("throughput", " tok/s", series.throughput),
                ],
            },
            {
                "title": self._title(
                    "#running-req / #queue  ·  dashed = queue", "running", "queue"
                ),
                "fill": False,
                **self._overlay(
                    (
                        ("running", series.running, "", "running req ({label})"),
                        ("queue", series.queue, "7 4", "queue ({label})"),
                    ),
                    color_of,
                    label_of,
                ),
                "hover": [
                    self._hover("running", "", series.running),
                    self._hover("queue", "", series.queue),
                ],
            },
            {
                "title": self._title("cache hit, %", "cache_hit"),
                "series": series.cache_hit,
                "color_of": color_of,
                "fill": False,
                "hover": [self._hover("cache hit", "%", series.cache_hit)],
            },
            {
                "title": self._title(
                    "in / out, tok/s  ·  dashed = in",
                    "prompt",
                    "generation",
                ),
                "fill": False,
                **self._overlay(
                    (
                        ("in", series.prompt, "7 4", "{label} in"),
                        ("out", series.generation, "", "{label} out"),
                    ),
                    color_of,
                    label_of,
                ),
                "hover": [
                    self._hover("prompt", " tok/s", series.prompt),
                    self._hover("output", " tok/s", series.generation),
                ],
            },
            {
                "title": self._title("KV-cache, tokens (kv_used_tokens)", "kv_used"),
                "series": series.kv_used,
                "color_of": color_of,
                "fill": True,
                "hover": [self._hover("kv", " tok", series.kv_used)],
            },
        ]

    def _title(self, title: str, *fields: str) -> str:
        hidden = sum(self.series.hidden.get(name, 0) for name in fields)
        if not hidden:
            return title
        shown = sum(len(getattr(self.series, name)) for name in fields)
        return f"{title}  ·  largest series shown: {shown} of {shown + hidden}"

    def _overlay(
        self,
        layers: tuple[tuple[str, Series, str, str], ...],
        color_of: Callable[[str], str],
        label_of: Callable[[str], str],
    ) -> dict[str, Any]:
        merged: Series = {}
        colors: dict[str, str] = {}
        dashes: dict[str, str] = {}
        legend: Legend = []
        for prefix, source, dash, template in layers:
            for key, points in source.items():
                mapped = f"{prefix}:{key}"
                merged[mapped] = points
                colors[mapped] = color_of(key)
                dashes[mapped] = dash
                legend.append(
                    (mapped, template.format(label=label_of(key)), colors[mapped])
                )
        return {
            "series": merged,
            "color_of": colors.get,
            "legend": legend,
            "dashes": dashes,
        }

    def _defs(self) -> str:
        return (
            "<defs>"
            f"<pattern id='hatch-{self.chart_id}' width='6' height='6' "
            "patternUnits='userSpaceOnUse' patternTransform='rotate(35)'>"
            "<line x1='0' y1='0' x2='0' y2='6' stroke='#0b1220' "
            "stroke-opacity='0.55' stroke-width='2'/>"
            "</pattern>"
            "</defs>"
        )

    def _phase_bands(self, h: float) -> str:
        parts = []
        for phase in self.run.phases:
            x1 = self._map_x(phase.start_ts)
            x2 = self._map_x(phase.finish_ts)
            fill = self.PHASE_FILLS.get(phase.phase or phase.name, "#ffffff08")
            parts.append(
                f"<rect x='{x1:.1f}' y='{self.lanes_y:.1f}' "
                f"width='{max(x2 - x1, 1):.1f}' height='{h:.1f}' fill='{fill}'/>"
            )
        return "".join(parts)

    def _restart_markers(self, h: float) -> str:
        parts = []
        for i, attempt in enumerate(self.run.attempts):
            if i == 0:
                continue
            xx = self._map_x(attempt.start_ts)
            parts.append(
                f"<line x1='{xx:.1f}' x2='{xx:.1f}' y1='{self.lanes_y:.1f}' "
                f"y2='{self.lanes_y + h:.1f}' stroke='{self.RESTART}' "
                "stroke-width='1.5' stroke-dasharray='6 3'/>"
            )
            parts.append(
                f"<text x='{xx + 4:.1f}' y='{self.lanes_y + 12:.1f}' "
                f"fill='{self.RESTART}' font-size='10'>restart {i}</text>"
            )
        return "".join(parts)

    def _row_text(self, label: str, value: str, y: float) -> str:
        shown = self._fit(label, self.plot_x - self.LABEL_PAD, self.LABEL_FONT)
        return (
            f"<text x='{self.plot_x - 8}' y='{y + 14}' text-anchor='end' "
            f"fill='{self.TEXT}' font-size='{self.LABEL_FONT}'>"
            f"{html.escape(shown)}<title>{html.escape(label)}</title></text>"
            f"<text x='{self.plot_x + self.plot_w + 8}' y='{y + 15}' "
            f"fill='{self.MUTED}' font-size='11'>"
            f"{html.escape(self._fit(value, self.RIGHT_W - 12, 11))}</text>"
        )

    def _baseline(self, y: float) -> str:
        return (
            f"<line x1='{self.plot_x}' x2='{self.plot_x + self.plot_w}' "
            f"y1='{y}' y2='{y}' stroke='{self.GRID}'/>"
        )

    def _span(self, start: float, end: float) -> str:
        return (
            f"{ReportFormat.fmt_abs(start, self.tz_offset_seconds)} → "
            f"{ReportFormat.fmt_abs(end, self.tz_offset_seconds)}"
        )

    def _lanes_panel(self) -> str:
        title = (
            "models: uptime  ·  ×N = live instances"
            if self.view == ENGINE_VIEW
            else "nodes: engine uptime  ·  ×N = live instances on the node"
        )
        parts = [self._panel_title(title, self.lanes_y)]
        top = self.lanes_y + self.TITLE_H
        for i, lane in enumerate(self.lanes):
            yy = top + i * self.ROW_H
            label = ReportFormat.group_label(lane.key)
            color = self.palette.get(lane.key)
            parts.append(self._row_text(label, ReportFormat.fmt_dur(lane.uptime), yy))
            for segment in lane.segments:
                x1 = self._map_x(segment.start_ts)
                width = max(self._map_x(segment.end_ts) - x1, 2.0)
                count = len(segment.members)
                title = (
                    f"{label} ×{count}: "
                    f"{ReportFormat.fmt_dur(segment.end_ts - segment.start_ts)} "
                    f"({self._span(segment.start_ts, segment.end_ts)})\n"
                    + ", ".join(segment.members)
                )
                parts.append(
                    f"<rect x='{x1:.1f}' y='{yy + 4:.1f}' width='{width:.1f}' "
                    f"height='16' rx='3' fill='{color}' opacity='0.92'>"
                    f"<title>{html.escape(title)}</title></rect>"
                )
                if width >= 26:
                    parts.append(
                        f"<text x='{x1 + width / 2:.1f}' y='{yy + 16:.1f}' "
                        "text-anchor='middle' fill='#0b1220' font-size='10' "
                        f"pointer-events='none'>×{count}</text>"
                    )
        parts.append(self._baseline(self.lanes_y + self.lanes_h))
        return "".join(parts)

    def _gantt_panel(self) -> str:
        parts = [self._panel_title("shooters", self.gantt_y)]
        top = self.gantt_y + self.TITLE_H
        for i, (event, color) in enumerate(
            zip(self.run.gantt_rows, self.shooter_colors)
        ):
            yy = top + i * self.ROW_H
            x1 = self._map_x(event.start_ts)
            width = max(self._map_x(event.finish_ts) - x1, 2.0)
            label = ReportFormat.event_label(event)
            duration = ReportFormat.fmt_dur(event.duration)
            title = (
                f"{label}: {duration} ({self._span(event.start_ts, event.finish_ts)})"
            )
            parts.append(self._row_text(label, duration, yy))
            bar = (
                f"x='{x1:.1f}' y='{yy + 4:.1f}' width='{width:.1f}' height='16' rx='4'"
            )
            parts.append(
                f"<rect {bar} fill='{color}' opacity='0.92'>"
                f"<title>{html.escape(title)}</title></rect>"
            )
            if ReportFormat.is_judge_event(event):
                parts.append(
                    f"<rect {bar} fill='url(#hatch-{self.chart_id})' "
                    "pointer-events='none'/>"
                )
        parts.append(self._baseline(self.gantt_y + self.gantt_h))
        return "".join(parts)

    def _payload(self) -> dict[str, Any]:
        hover = []
        for y, panel, groups in zip(self._panel_ys, self._panels, self._hovers):
            y1 = y + panel["title_h"] + self.SERIES_PLOT_H
            hover += [{**group, "y0": y, "y1": y1} for group in groups]
        return {
            "t0": self.t0,
            "t1": self.t1,
            "tzOffsetSeconds": self.tz_offset_seconds,
            "plotX": self.plot_x,
            "plotW": self.plot_w,
            "stale": self._stale_seconds(SampleSet.MAX_POINTS),
            "hover": hover,
            "events": self._payload_events(),
        }


class MetricChart(Chart):
    WIDTH = 700
    LABEL_W = 78
    RIGHT_W = 16
    X_TICKS = 5
    PLOT_H = 132

    def __init__(
        self, run: Run, chart_id: str, panel: MetricPanel, view: str, palette: Palette
    ) -> None:
        super().__init__(run, chart_id, self.LABEL_W, palette)
        self.panel = panel
        self.series = panel.series[view]
        self.entries = self._legend_entries(self.series, palette.get, None)
        self.title_h = self._legend_h(self.entries)
        self.height = self.title_h + self.PLOT_H + self.AXIS_PAD

    def render(self) -> tuple[str, dict[str, Any]]:
        gap = self._gap_seconds(SampleSet.PANEL_MAX_POINTS)
        parts = [
            self._series_panel(
                title="",
                series=self.series,
                color_of=self.palette.get,
                y=0,
                title_h=self.title_h,
                plot_h=self.PLOT_H,
                fill=len(self.series) == 1,
                gap=gap,
                entries=self.entries,
            ),
            self._shooter_marks(self.title_h, self.PLOT_H),
            self._x_axis(self.title_h + self.PLOT_H),
        ]
        payload = {
            "title": self.panel.title,
            "yMax": Chart.nice_max(
                max(
                    (v for points in self.series.values() for _, v in points),
                    default=0.0,
                )
            ),
            "t0": self.t0,
            "t1": self.t1,
            "tzOffsetSeconds": self.tz_offset_seconds,
            "plotX": self.plot_x,
            "plotW": self.plot_w,
            "stale": self._stale_seconds(SampleSet.PANEL_MAX_POINTS),
            "gap": gap,
            "hover": [self._hover(self.panel.metric, self.panel.unit, self.series)],
            "events": self._payload_events(),
        }
        return self._svg(parts, self.height), payload
