from dataclasses import dataclass, field
from typing import Optional

Series = dict[str, list[tuple[float, float]]]
Partial = dict[str, list[tuple[float, float, float]]]

ENGINE_VIEW = "engine"
NODE_VIEW = "node"
VIEWS = (ENGINE_VIEW, NODE_VIEW)


@dataclass(frozen=True)
class Event:
    kind: str
    name: str
    start_ts: float
    end_ts: Optional[float]
    status: str
    phase: Optional[str] = None
    secondary_model: Optional[str] = None
    error: Optional[str] = None
    attempt: int = 0
    source: Optional[str] = None
    log_profile: Optional[str] = None
    model_name: Optional[str] = None
    endpoint: Optional[str] = None
    node: Optional[str] = None
    incarnation: int = 0

    @property
    def finish_ts(self) -> float:
        return self.end_ts if self.end_ts is not None else self.start_ts

    @property
    def duration(self) -> float:
        return self.finish_ts - self.start_ts


@dataclass(frozen=True)
class JobMeta:
    mode: Optional[str] = None
    run_name: Optional[str] = None
    checkpoint_path: Optional[str] = None
    model_class: Optional[str] = None
    model_size: Optional[str] = None
    model_username: Optional[str] = None
    global_nnodes: Optional[int] = None
    tz_offset_seconds: float = 0.0
    inference_args: dict[str, str] = field(default_factory=dict)
    attempt_starts: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class NodeRow:
    node: str
    role: str
    events_file: str
    metrics_file: str
    metrics_status: str
    metrics_complete: bool
    samples: int
    gpus: int


@dataclass(frozen=True)
class Attempt:
    attempt: int
    start_ts: float
    end_ts: float
    completed: bool
    shooters: int
    failed: int

    @property
    def duration(self) -> float:
        return self.end_ts - self.start_ts


@dataclass(frozen=True)
class ProfileStats:
    profile_label: str
    node: str
    endpoint: str
    gen_tokens: Optional[float] = None
    prompt_tokens: Optional[float] = None
    tok_s_avg: Optional[float] = None
    tok_s_max: Optional[float] = None
    running_avg: Optional[float] = None
    running_max: Optional[float] = None
    queue_max: Optional[float] = None
    token_usage: Optional[float] = None
    cache_hit: Optional[float] = None
    ttft: Optional[float] = None
    e2e: Optional[float] = None
    retracted: Optional[float] = None
    aborted: Optional[float] = None
    kv_used_avg: Optional[float] = None
    kv_used_max: Optional[float] = None


@dataclass(frozen=True)
class ShooterStats:
    event: Event
    label: str
    duration: float
    status: str
    phase: Optional[str]
    error: Optional[str]
    profiles: list[ProfileStats]


@dataclass(frozen=True)
class GpuStats:
    node: str
    index: str
    uuid: str
    util_avg: Optional[float] = None
    util_max: Optional[float] = None
    mem_util_avg: Optional[float] = None
    mem_used_avg: Optional[float] = None
    mem_used_max: Optional[float] = None
    mem_total: Optional[float] = None
    power_avg: Optional[float] = None
    power_max: Optional[float] = None
    power_limit: Optional[float] = None
    temp_avg: Optional[float] = None
    temp_max: Optional[float] = None
    clock_avg: Optional[float] = None
    clock_max: Optional[float] = None
    samples: int = 0
    throttled_samples: int = 0
    throttle_reasons: tuple[str, ...] = ()

    @property
    def mem_used_pct(self) -> Optional[float]:
        if not self.mem_total or self.mem_used_max is None:
            return None
        return self.mem_used_max / self.mem_total

    @property
    def power_pct(self) -> Optional[float]:
        if not self.power_limit or self.power_max is None:
            return None
        return self.power_max / self.power_limit

    @property
    def throttled_share(self) -> Optional[float]:
        if not self.samples:
            return None
        return self.throttled_samples / self.samples


@dataclass(frozen=True)
class MetricStats:
    source: str
    metric: str
    kind: str
    series: int
    instances: int
    points: int
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    average: Optional[float] = None
    last: Optional[float] = None
    delta: Optional[float] = None
    unit: str = ""
    observations: Optional[float] = None
    p50: Optional[float] = None
    p90: Optional[float] = None
    p99: Optional[float] = None

    @property
    def constant(self) -> bool:
        return (
            self.points > 1
            and self.minimum is not None
            and self.maximum is not None
            and self.maximum - self.minimum <= abs(self.maximum) * 1e-9
        )


@dataclass(frozen=True)
class LabeledHistogram:
    labels: tuple[tuple[str, str], ...]
    count: float
    total: float
    buckets: dict[float, float]

    @classmethod
    def merged(cls, items: list["LabeledHistogram"]) -> list["LabeledHistogram"]:
        merged: dict[tuple[tuple[str, str], ...], LabeledHistogram] = {}
        for item in items:
            known = merged.get(item.labels)
            if known is None:
                merged[item.labels] = item
                continue
            buckets = dict(known.buckets)
            for bound, count in item.buckets.items():
                buckets[bound] = buckets.get(bound, 0.0) + count
            merged[item.labels] = cls(
                item.labels, known.count + item.count, known.total + item.total, buckets
            )
        return [merged[labels] for labels in sorted(merged)]


@dataclass(frozen=True)
class MetricPanel:
    source: str
    metric: str
    title: str
    unit: str
    series: dict[str, Series]
    stats: MetricStats
    hidden_series: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Job:
    trace_id: str
    meta: JobMeta
    start_ts: float
    end_ts: float
    shooters: int
    failed: int
    restarts: int
    engine_restarts: int
    completed: bool
    nodes: int
    gpus: int
    samples: int
    metrics: int
    peak_tok_s: Optional[float] = None
    peak_running: Optional[float] = None
    gen_tokens: Optional[float] = None
    prompt_tokens: Optional[float] = None
    gpu_util_avg: Optional[float] = None
    gpu_power_max: Optional[float] = None
    metrics_known: bool = True

    @property
    def duration(self) -> float:
        return self.end_ts - self.start_ts

    @property
    def tz_offset_seconds(self) -> float:
        return self.meta.tz_offset_seconds

    @property
    def model_label(self) -> str:
        bits = [b for b in (self.meta.model_class, self.meta.model_size) if b]
        return " / ".join(bits)


@dataclass(frozen=True)
class RunSeries:
    throughput: Series = field(default_factory=dict)
    running: Series = field(default_factory=dict)
    queue: Series = field(default_factory=dict)
    cache_hit: Series = field(default_factory=dict)
    prompt: Series = field(default_factory=dict)
    generation: Series = field(default_factory=dict)
    kv_used: Series = field(default_factory=dict)
    hidden: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class LaneSegment:
    start_ts: float
    end_ts: float
    members: tuple[str, ...]


@dataclass(frozen=True)
class Lane:
    key: str
    segments: list[LaneSegment]

    @property
    def uptime(self) -> float:
        return sum(s.end_ts - s.start_ts for s in self.segments)


@dataclass(frozen=True)
class Run:
    job: Job
    t0: float
    t1: float
    attempts: list[Attempt]
    gantt_rows: list[Event]
    lanes: dict[str, list[Lane]]
    phases: list[Event]
    barriers: list[Event]
    shooter_stats: list[ShooterStats]
    components: list[Event]
    series: dict[str, RunSeries]
    gpus: list[GpuStats]
    gpu_panels: list[MetricPanel]
    engine_panels: list[MetricPanel]
    router_panels: list[MetricPanel]
    constants: list[MetricStats]
    egress: list[LabeledHistogram]
