from typing import Optional

import pytest

from node_runner.src.trace.report.chart import Chart
from node_runner.src.trace.report.format import ReportFormat
from node_runner.src.trace.report.model import Event

pytestmark = pytest.mark.unit

T0 = 1_700_000_000.0


def _event(kind: str, **fields) -> Event:
    return Event(
        kind=kind,
        name=fields.pop("name", "mmlu_ru"),
        start_ts=T0,
        end_ts=T0 + 10,
        status="ok",
        **fields,
    )


class TestDurations:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [
            (None, "—"),
            (-5.0, "0s"),
            (0.0, "0s"),
            (45.4, "45s"),
            (90.0, "1m 30s"),
            (3600.0, "1h"),
            (90061.0, "1d 1h 1m 1s"),
        ],
    )
    def test_fmt_dur(self, seconds: Optional[float], expected: str):
        assert ReportFormat.fmt_dur(seconds) == expected

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, "—"), (0.2, "0s"), (-0.4, "0s"), (65.0, "+1m 5s"), (-65.0, "-1m 5s")],
    )
    def test_fmt_dur_delta(self, value: Optional[float], expected: str):
        assert ReportFormat.fmt_dur_delta(value) == expected


class TestNumbers:
    @pytest.mark.parametrize(
        ("value", "digits", "expected"),
        [
            (None, 0, "—"),
            (2_500_000.0, 0, "2.50M"),
            (12_345.0, 0, "12,345"),
            (42.6, 0, "43"),
            (12.34, 1, "12.3"),
            (0.1234, 1, "0.123"),
        ],
    )
    def test_fmt_num(self, value: Optional[float], digits: int, expected: str):
        assert ReportFormat.fmt_num(value, digits) == expected

    @pytest.mark.parametrize(
        ("value", "expected"), [(None, "—"), (50.0, "+50"), (-50.0, "-50")]
    )
    def test_fmt_delta(self, value: Optional[float], expected: str):
        assert ReportFormat.fmt_delta(value) == expected

    @pytest.mark.parametrize(("value", "expected"), [(None, "—"), (0.5, "50.0%")])
    def test_fmt_pct(self, value: Optional[float], expected: str):
        assert ReportFormat.fmt_pct(value) == expected

    @pytest.mark.parametrize(
        ("value", "unit", "expected"),
        [(None, "W", "—"), (12.5, "W", "12.5 W"), (100.0, "/s", "100.0/s")],
    )
    def test_fmt_unit(self, value: Optional[float], unit: str, expected: str):
        assert ReportFormat.fmt_unit(value, unit) == expected

    def test_fmt_abs_without_a_timestamp(self):
        assert ReportFormat.fmt_abs(None) == "—"


class TestAxis:
    @pytest.mark.parametrize(
        ("vmax", "expected"), [(0.0, 1.0), (7.0, 8.0), (87.0, 100.0), (1000.0, 1000.0)]
    )
    def test_nice_max_rounds_up_to_a_readable_bound(self, vmax: float, expected: float):
        assert Chart.nice_max(vmax) == expected

    def test_a_run_without_duration_gets_one_tick(self):
        assert Chart.x_ticks(T0, T0) == [(T0, "0:00")]

    def test_short_runs_are_ticked_in_minutes(self):
        ticks = Chart.x_ticks(T0, T0 + 600)

        assert [label for _, label in ticks] == [
            "0:00",
            "2:00",
            "4:00",
            "6:00",
            "8:00",
            "10:00",
        ]

    def test_a_multi_hour_run_is_ticked_in_hours(self):
        ticks = Chart.x_ticks(T0, T0 + 24 * 3600)

        assert [label for _, label in ticks] == [
            "0:00",
            "3:00",
            "6:00",
            "9:00",
            "12:00",
            "15:00",
            "18:00",
            "21:00",
            "24:00",
        ]


class TestEventLabels:
    @pytest.mark.parametrize(
        ("event", "expected"),
        [
            (_event("shooter", secondary_model="judge-7b"), "mmlu_ru (judge)"),
            (_event("shooter", phase="scoring"), "mmlu_ru (scoring)"),
            (_event("shooter", phase="single"), "mmlu_ru"),
            (_event("barrier", name="CLEANUP"), "CLEANUP"),
        ],
    )
    def test_event_label(self, event: Event, expected: str):
        assert ReportFormat.event_label(event) == expected


class TestSeriesLabels:
    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("evaluated", "evaluated model"),
            ("pollux-judge-32b", "pollux-judge-32b"),
            ("mpiworker-3", "mpiworker-3"),
        ],
    )
    def test_group_label(self, key: str, expected: str):
        assert ReportFormat.group_label(key) == expected
