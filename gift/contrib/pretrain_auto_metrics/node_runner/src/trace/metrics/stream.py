import json
import math
import threading
from pathlib import Path
from typing import Optional

from ...logger import Logger
from ..paths import TracePaths
from .model import MetricSample


class MetricsStream:
    """The file belongs to the node, not to a scraper: every engine on the node runs
    its own scraper thread and they all append here, so writes are serialized.

    Compact batches append series definitions to a dictionary and store points as
    (series index, timestamp, value). A reset starts a new dictionary after restart
    or a failed append.
    """

    _path: Optional[Path] = None
    _done_path: Optional[Path] = None
    _non_finite: set[str] = set()
    _series: dict[tuple, int] = {}
    _lock = threading.Lock()

    @classmethod
    def setup(cls, config_manager) -> None:
        cls._non_finite = set()
        cls._series = {}
        trace_dir = TracePaths.node_trace_dir(
            config_manager.artifacts_path, config_manager.node_name
        )
        try:
            trace_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            Logger.warning(f"metrics stream disabled, cannot create {trace_dir}: {e}")
            cls._path = None
            cls._done_path = None
            return
        trace_id = str(config_manager.job_id)
        cls._path = Path(trace_dir, f"metrics-{trace_id}.jsonl")
        cls._done_path = TracePaths.done_marker(cls._path)
        try:
            cls._done_path.unlink(missing_ok=True)
        except OSError as e:
            Logger.warning(f"stale metrics completion marker kept: {e}")

    @classmethod
    def write(cls, samples: list[MetricSample]) -> None:
        if cls._path is None or not samples:
            return
        finite = [sample for sample in samples if cls._is_finite(sample)]
        if not finite:
            return
        with cls._lock:
            try:
                definitions = []
                new_series = {}
                points = []
                reset = not cls._series
                for sample in finite:
                    key = (
                        sample.log_profile,
                        sample.model_name,
                        sample.source,
                        sample.endpoint,
                        sample.metric,
                        sample.kind,
                        tuple(sorted(sample.labels.items())),
                    )
                    index = cls._series.get(key)
                    if index is None:
                        index = new_series.get(key)
                        if index is None:
                            index = len(cls._series) + len(new_series)
                            new_series[key] = index
                            definitions.append(key)
                    points.append((index, sample.ts, sample.value))
                batch = {
                    "format": "pam-metrics-v2",
                    "reset": reset,
                    "series": definitions,
                    "points": points,
                }
                with open(cls._path, "a") as f:
                    f.write("\n" + json.dumps(batch, separators=(",", ":")) + "\n")
                cls._series.update(new_series)
            except Exception as e:
                cls._series = {}
                Logger.warning(
                    f"metrics sample batch dropped ({len(finite)} rows): {e}"
                )

    @classmethod
    def _is_finite(cls, sample: MetricSample) -> bool:
        if math.isfinite(sample.value):
            return True
        if sample.metric not in cls._non_finite:
            cls._non_finite.add(sample.metric)
            Logger.warning(
                f"{sample.metric} reported a non-finite value: such samples are "
                "left out of the trace, its finite ones are kept"
            )
        return False

    @classmethod
    def close(cls) -> None:
        if cls._done_path is None:
            return
        try:
            cls._done_path.parent.mkdir(parents=True, exist_ok=True)
            cls._done_path.touch()
        except Exception as e:
            Logger.warning(f"metrics completion marker not written: {e}")
