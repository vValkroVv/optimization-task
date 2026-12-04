import math
import multiprocessing
import os
from array import array
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np
import orjson

SeriesDefinition = tuple[
    str, str, str | None, str, str, str, str, tuple[tuple[str, str], ...]
]


class SamplesReader:
    @staticmethod
    def available_workers() -> int:
        count = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1
        )
        limits = [Path("/sys/fs/cgroup/cpu.max")]
        try:
            for line in Path("/proc/self/cgroup").read_text().splitlines():
                if line.startswith("0::"):
                    directory = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
                    limits.extend(
                        parent / "cpu.max"
                        for parent in (directory, *directory.parents)
                        if parent.is_relative_to("/sys/fs/cgroup")
                    )
        except OSError:
            pass
        for path in limits:
            try:
                quota, period = path.read_text().split()
                if quota != "max":
                    count = min(count, max(1, math.ceil(int(quota) / int(period))))
            except (OSError, ValueError, ZeroDivisionError):
                continue
        try:
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if quota > 0 and period > 0:
                count = min(count, max(1, math.ceil(quota / period)))
        except (OSError, ValueError):
            pass
        allocated = os.environ.get("SLURM_CPUS_PER_TASK", "")
        if allocated.isdecimal() and int(allocated) > 0:
            count = min(count, int(allocated))
        return max(count, 1)

    @classmethod
    def read_part(cls, task):
        path, node = task
        definitions = {}
        ids, timestamps, values = array("I"), array("d"), array("d")
        local = []
        mapping = np.empty(0, dtype=np.uint32)
        with path.open("rb", buffering=1024 * 1024) as handle:
            for line in handle:
                if line.isspace():
                    continue
                try:
                    row = orjson.loads(line)
                except orjson.JSONDecodeError:
                    continue
                try:
                    # legacy trace: one MetricSample per line
                    if "metric" in row:
                        key = (
                            node,
                            row["log_profile"],
                            row["model_name"],
                            row["source"],
                            row["endpoint"],
                            row["metric"],
                            row["kind"],
                            tuple(sorted(row["labels"].items())),
                        )
                        ids.append(definitions.setdefault(key, len(definitions)))
                        timestamps.append(float(row["ts"]))
                        values.append(float(row["value"]))
                        continue
                    if row.get("reset"):
                        local = []
                    descriptions = row.get("series", [])
                    for description in descriptions:
                        profile, model, source, endpoint, metric, kind, labels = (
                            description
                        )
                        if (
                            not all(
                                isinstance(v, str)
                                for v in (profile, source, endpoint, metric, kind)
                            )
                            or model is not None
                            and not isinstance(model, str)
                            or not all(
                                len(pair) == 2 and all(isinstance(v, str) for v in pair)
                                for pair in labels
                            )
                        ):
                            raise ValueError("invalid series description")
                        key = (
                            node,
                            profile,
                            model,
                            source,
                            endpoint,
                            metric,
                            kind,
                            tuple(sorted(tuple(pair) for pair in labels)),
                        )
                        local.append(definitions.setdefault(key, len(definitions)))
                    if descriptions or row.get("reset"):
                        mapping = np.array(local, dtype=np.uint32)

                    points = row.get("points", [])
                    if any(len(point) != 3 for point in points):
                        raise ValueError("point is not (series, ts, value)")
                    table = np.fromiter(
                        chain.from_iterable(points),
                        dtype=np.float64,
                        count=3 * len(points),
                    ).reshape(-1, 3)
                    series = table[:, 0].astype(np.int64)
                    undefined = (
                        (series != table[:, 0]) | (series < 0) | (series >= len(local))
                    )
                    if undefined.any():
                        raise OSError(
                            f"{path}: undefined series index {table[undefined, 0][0]:g}"
                        )
                    ids.frombytes(mapping[series].tobytes())
                    timestamps.frombytes(table[:, 1].tobytes())
                    values.frombytes(table[:, 2].tobytes())
                except (AttributeError, TypeError, ValueError, KeyError) as error:
                    raise OSError(
                        f"{path}: unsupported metric record ({error})"
                    ) from error
        return list(definitions), ids, timestamps, values

    @staticmethod
    def merge(parts):
        definitions = {}
        all_ids, all_ts, all_values = [], [], []
        for descriptions, ids, ts, values in parts:
            remap = np.array(
                [definitions.setdefault(key, len(definitions)) for key in descriptions],
                dtype=np.uint32,
            )
            all_ids.append(remap[np.frombuffer(ids, dtype=np.uint32)])
            all_ts.append(np.frombuffer(ts, dtype=np.float64))
            all_values.append(np.frombuffer(values, dtype=np.float64))
        if not all_ids:
            return [], np.empty(0, dtype=np.uint32), np.empty(0), np.empty(0)
        return (
            list(definitions),
            np.concatenate(all_ids),
            np.concatenate(all_ts),
            np.concatenate(all_values),
        )

    @classmethod
    def read(cls, paths: list[tuple[str, str]], workers: int):
        tasks = [(Path(path), node) for path, node in paths]
        if workers == 1 or len(tasks) <= 1:
            return cls.merge(map(cls.read_part, tasks))
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            return cls.merge(pool.map(cls.read_part, tasks))
