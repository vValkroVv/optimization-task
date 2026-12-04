import re
from datetime import datetime, timedelta, timezone
from typing import Optional

from .model import Event

SHOOTER_COLORS = (
    "#5b9fd7",
    "#2ec4b6",
    "#e6c35c",
    "#9b8afb",
    "#e07a5f",
    "#6fbf73",
    "#d45d8c",
    "#f4a261",
    "#4cc9f0",
    "#b8c0cc",
)

PROFILE_LABELS = {
    "evaluated": "evaluated model",
    "scoring": "scoring",
    "node": "node",
}

SOURCE_LABELS = {
    "engine": "engine (sglang)",
    "router": "router (smg)",
    "nvidia_smi": "nvidia-smi",
}

OWN_PROFILES = frozenset({"evaluated", "node"})

DEFAULT_COLOR = "#5b9fd7"


def is_judge_profile(profile: Optional[str]) -> bool:
    return bool(profile) and profile not in OWN_PROFILES


class Palette:
    def __init__(self, keys: list[str]) -> None:
        self._colors = {key: self.color(i) for i, key in enumerate(dict.fromkeys(keys))}

    @staticmethod
    def color(index: int) -> str:
        if index < len(SHOOTER_COLORS):
            return SHOOTER_COLORS[index]
        return f"hsl({index * 137.508 % 360:.0f},60%,66%)"

    def get(self, key: str) -> str:
        return self._colors.get(key, DEFAULT_COLOR)


class ReportFormat:
    @staticmethod
    def instance_series_key(node: str, endpoint: str, profile: str) -> str:
        return f"{node}|{endpoint}|{profile}"

    @staticmethod
    def group_label(key: str) -> str:
        return PROFILE_LABELS.get(key, key)

    @staticmethod
    def natural_key(text: str) -> list[int | str]:
        return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", text)]

    @staticmethod
    def event_label(event: Event) -> str:
        if event.kind == "shooter":
            if event.secondary_model:
                return f"{event.name} (judge)"
            if event.phase == "scoring":
                return f"{event.name} (scoring)"
        return event.name

    @staticmethod
    def is_judge_event(event: Event) -> bool:
        return bool(
            event.secondary_model
            or event.phase == "scoring"
            or is_judge_profile(event.log_profile)
        )

    @staticmethod
    def fmt_dur(seconds: Optional[float]) -> str:
        if seconds is None:
            return "—"
        total = max(0, round(seconds))
        days, rem = divmod(total, 86400)
        hours, rem = divmod(rem, 3600)
        minutes, secs = divmod(rem, 60)
        parts = []
        if days:
            parts.append(f"{days}d")
        if hours:
            parts.append(f"{hours}h")
        if minutes:
            parts.append(f"{minutes}m")
        if secs or not parts:
            parts.append(f"{secs}s")
        return " ".join(parts)

    @staticmethod
    def fmt_dur_delta(value: Optional[float]) -> str:
        if value is None:
            return "—"
        if abs(value) < 0.5:
            return "0s"
        sign = "+" if value > 0 else "-"
        return f"{sign}{ReportFormat.fmt_dur(abs(value))}"

    @staticmethod
    def fmt_clock(seconds: float, *, total: Optional[float] = None) -> str:
        total_s = max(0, round(seconds))
        hours, rem = divmod(total_s, 3600)
        minutes, secs = divmod(rem, 60)
        if (total or 0) >= 3600 or hours > 0:
            return f"{hours}:{minutes:02d}"
        return f"{minutes}:{secs:02d}"

    @staticmethod
    def fmt_abs(ts: Optional[float], tz_offset_seconds: float = 0.0) -> str:
        if ts is None:
            return "—"
        tz = timezone(timedelta(seconds=tz_offset_seconds))
        return datetime.fromtimestamp(ts, tz=tz).strftime("%Y-%m-%d %H:%M:%S %z")

    @staticmethod
    def fmt_num(value: Optional[float], digits: int = 0) -> str:
        if value is None:
            return "—"
        if abs(value) >= 1_000_000:
            return f"{value / 1_000_000:.2f}M"
        if abs(value) >= 10_000:
            return f"{value:,.0f}"
        if digits == 0 and abs(value) >= 1:
            return f"{value:,.0f}"
        if abs(value) >= 10:
            return f"{value:,.1f}"
        return f"{value:.3g}"

    @staticmethod
    def fmt_delta(value: Optional[float]) -> str:
        if value is None:
            return "—"
        sign = "+" if value > 0 else ""
        return f"{sign}{ReportFormat.fmt_num(value)}"

    @staticmethod
    def fmt_pct(value: Optional[float]) -> str:
        if value is None:
            return "—"
        return f"{value * 100:.1f}%"

    @staticmethod
    def fmt_unit(value: Optional[float], unit: str, digits: int = 2) -> str:
        if value is None:
            return "—"
        suffix = f" {unit}" if unit and not unit.startswith("/") else unit
        return f"{ReportFormat.fmt_num(value, digits)}{suffix}"
