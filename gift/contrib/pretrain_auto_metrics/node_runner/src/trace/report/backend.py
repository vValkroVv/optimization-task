from __future__ import annotations

import math
from collections.abc import Callable, Collection, Hashable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

from .kernels import SampleKernels
from .reader import SamplesReader, SeriesDefinition

SampleOrigin = tuple[str, str, str | None, str, str]
CounterKey = tuple[str, str, str | None, str, str, tuple[tuple[str, str], ...]]
ChartSeries = list[tuple[tuple[str, str, str], list[tuple[float, float]]]]
PanelSpec = tuple[str, str, bool, float]
GroupKey = TypeVar("GroupKey", bound=Hashable)


class PythonSamples:
    @staticmethod
    def family_name(definition: SeriesDefinition) -> str:
        metric = definition[5]
        if definition[6] == "histogram":
            for suffix in ("_bucket", "_sum", "_count"):
                if metric.endswith(suffix):
                    return metric[: -len(suffix)]
        return metric

    @classmethod
    def read(
        cls, paths: list[tuple[str, str]], workers: int | None = None
    ) -> PythonSamples:
        workers = (
            SamplesReader.available_workers() if workers is None else max(1, workers)
        )
        return cls(SamplesReader.read(paths, workers), workers)

    def __init__(
        self,
        data: tuple[
            list[SeriesDefinition],
            NDArray[np.uint32],
            NDArray[np.float64],
            NDArray[np.float64],
        ],
        workers: int,
        rows: dict[int, NDArray[np.int64]] | None = None,
        before: dict[int, NDArray[np.int64]] | None = None,
        first: dict[SampleOrigin, float] | None = None,
        time_order: bool = False,
    ) -> None:
        self.definitions, self.ids, self.ts, self.values = data
        self.workers = workers
        if rows is None:
            order, offsets = SampleKernels.stable_order(self.ids, len(self.definitions))
            rows = {
                i: order[offsets[i] : offsets[i + 1]]
                for i in range(len(self.definitions))
                if offsets[i + 1] > offsets[i]
            }
        self.rows = rows
        self.before = before or {}
        self.time_order = time_order
        self._before_groups: dict[tuple[str, CounterKey], list[NDArray[np.int64]]] = {}
        for i, r in self.before.items():
            d = self.definitions[i]
            self._before_groups.setdefault((d[5], (*d[:5], d[7])), []).append(r)
        self._first = first
        self._metrics: dict[str, list[int]] = {}
        for i in rows:
            self._metrics.setdefault(self.definitions[i][5], []).append(i)

    def view(
        self,
        rows: dict[int, NDArray[np.int64]],
        before: dict[int, NDArray[np.int64]] | None = None,
        first: dict[SampleOrigin, float] | None = None,
    ) -> PythonSamples:
        return PythonSamples(
            (self.definitions, self.ids, self.ts, self.values),
            self.workers,
            rows,
            before,
            first,
            self.time_order,
        )

    def __len__(self) -> int:
        return sum(len(rows) for rows in self.rows.values())

    def source(self, name: str) -> PythonSamples:
        return self.view(
            {i: r for i, r in self.rows.items() if self.definitions[i][3] == name},
            {i: r for i, r in self.before.items() if self.definitions[i][3] == name},
        )

    def bounds(self) -> tuple[float, float] | None:
        if not self.rows:
            return None
        return (
            min(float(self.ts[r].min()) for r in self.rows.values()),
            max(float(self.ts[r].max()) for r in self.rows.values()),
        )

    def timestamps(self) -> list[float]:
        if not self.rows:
            return []
        return np.unique(
            np.concatenate([np.unique(self.ts[r]) for r in self.rows.values()])
        ).tolist()

    def nodes(self) -> set[str]:
        return {self.definitions[i][0] for i in self.rows}

    def families(self) -> list[tuple[str, str]]:
        result: dict[str, str] = {}
        for i in sorted(self.rows, key=lambda i: self.rows[i][0]):
            d = self.definitions[i]
            result.setdefault(self.family_name(d), d[6])
        return sorted(result.items())

    def first_seen(self) -> dict[SampleOrigin, float]:
        if self._first is None:
            self._first = {}
            for collection in (self.before, self.rows):
                for i, rows in collection.items():
                    key = self.definitions[i][:5]
                    self._first[key] = min(
                        self._first.get(key, math.inf), float(self.ts[rows].min())
                    )
        return self._first

    def family(self, name: str) -> PythonSamples:
        return self.view(
            {
                i: r
                for i, r in self.rows.items()
                if self.family_name(self.definitions[i]) == name
            },
            first=self.first_seen(),
        )

    def instances(self) -> int:
        return len(
            {(self.definitions[i][0], self.definitions[i][4]) for i in self.rows}
        )

    def indices(self, definitions: list[int]) -> NDArray[np.int64]:
        if not definitions:
            return np.empty(0, dtype=np.int64)
        if len(definitions) == 1:
            result = self.rows[definitions[0]]
        else:
            result = np.sort(np.concatenate([self.rows[i] for i in definitions]))
        return self.chronological(result) if self.time_order else result

    def chronological(self, indices: NDArray[np.int64]) -> NDArray[np.int64]:
        if SampleKernels.ordered_times(indices, self.ts):
            return indices
        return indices[np.argsort(self.ts[indices], kind="stable")]

    def groups(
        self, metric: str, key: Callable[[SeriesDefinition], GroupKey]
    ) -> list[tuple[GroupKey, list[int]]]:
        groups: dict[GroupKey, list[int]] = {}
        for i in self._metrics.get(metric, []):
            groups.setdefault(key(self.definitions[i]), []).append(i)
        if self.time_order:
            return sorted(
                groups.items(),
                key=lambda item: min(
                    (
                        float(self.ts[self.rows[i]].min()),
                        int(self.rows[i][np.argmin(self.ts[self.rows[i]])]),
                    )
                    for i in item[1]
                ),
            )
        return sorted(
            groups.items(), key=lambda item: min(self.rows[i][0] for i in item[1])
        )

    def counter_groups(
        self, metric: str, baseline: bool = True
    ) -> dict[CounterKey, tuple[NDArray[np.int64], NDArray[np.float64]]]:
        result = {}
        first = self.first_seen() if baseline else {}
        for key, definitions in self.groups(metric, lambda d: (*d[:5], d[7])):
            indices = self.chronological(self.indices(definitions))
            values = self.values[indices]
            if baseline:
                before = self._before_groups.get((metric, key), [])
                if before:
                    prior = self.chronological(np.sort(np.concatenate(before)))
                    values = np.concatenate((self.values[prior], values))
                elif self.ts[indices[0]] > first[self.definitions[definitions[0]][:5]]:
                    values = np.r_[0.0, values]
            result[key] = (indices, values)
        return result

    def deltas(self, metric: str, from_zero: bool = False) -> dict[CounterKey, float]:
        return {
            key: float(
                SampleKernels.counter(
                    values, np.array([0, len(values)]), np.array([from_zero])
                )[0]
            )
            for key, (_, values) in self.counter_groups(metric, not from_zero).items()
        }

    def counter_delta(self, metric: str) -> float | None:
        values = self.deltas(metric)
        return sum(values.values()) if values else None

    def histogram_totals(self, family: str) -> tuple[float, float]:
        sums, counts = self.deltas(family + "_sum"), self.deltas(family + "_count")
        total = count = 0.0
        for key, value in counts.items():
            if key in sums and value > 0:
                count += value
                total += sums[key]
        return total, count

    def histogram_mean(self, family: str) -> float | None:
        total, count = self.histogram_totals(family)
        return total / count if count > 0 else None

    def histogram_buckets(self, family: str) -> dict[float, float]:
        totals: dict[float, float] = {}
        for key, value in self.deltas(family + "_bucket").items():
            raw = dict(key[-1]).get("le")
            if raw is None:
                continue
            try:
                bound = float(raw)
            except ValueError:
                continue
            totals[bound] = totals.get(bound, 0.0) + value
        return totals

    def quantiles(self, family: str) -> list[tuple[float, float | None]]:
        return self.histogram_quantiles(self.histogram_buckets(family))

    @staticmethod
    def histogram_quantiles(
        totals: dict[float, float],
    ) -> list[tuple[float, float | None]]:
        buckets = sorted(totals.items())
        if not buckets or buckets[-1][1] <= 0:
            return []
        result = []
        for q in (0.5, 0.9, 0.99):
            rank = buckets[-1][1] * q
            lower = previous = 0.0
            value = None
            for bound, count in buckets:  # pragma: no branch
                if count < rank:
                    lower, previous = bound, count
                    continue
                value = (
                    (lower or None)
                    if bound == math.inf
                    else lower
                    + (bound - lower) * (rank - previous) / (count - previous)
                )
                break
            result.append((q, value))
        return result

    def alive(
        self, indices: NDArray[np.int64], mean: bool, stale: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        indices = self.chronological(indices)
        definitions = np.unique(self.ids[indices])
        groups: dict[tuple[str, str, tuple[tuple[str, str], ...]], int] = {}
        mapping = np.zeros(len(self.definitions), dtype=np.uint32)
        for i in definitions:
            d = self.definitions[i]
            mapping[i] = groups.setdefault((d[0], d[4], d[7]), len(groups))
        labels = SampleKernels.chronological_groups(
            mapping[self.ids[indices]], len(groups)
        )
        ts = self.ts[indices]
        values = SampleKernels.gauge(
            ts, self.values[indices], labels, len(groups), mean, stale
        )
        return np.unique(ts), values

    def gauge_stats(
        self, metric: str, mean: bool, stale: float
    ) -> tuple[float, float] | None:
        definitions = self._metrics.get(metric, [])
        if not definitions:
            return None
        _, values = self.alive(self.indices(definitions), mean, stale)
        return sum(map(float, values)) / len(values), float(max(values))

    def series(self, metric: str, kind: str, mean: bool, scale: float) -> ChartSeries:
        if kind == "histogram":
            return self.histogram_series(metric)
        result = []
        for key, definitions in self.groups(metric, lambda d: (d[0], d[4], d[1])):
            indices = self.indices(definitions)
            labels: dict[tuple[tuple[str, str], ...], int] = {}
            mapping = np.zeros(len(self.definitions), dtype=np.uint32)
            for i in definitions:
                mapping[i] = labels.setdefault(self.definitions[i][7], len(labels))
            if kind == "counter":
                indices = self.chronological(indices)
                groups = SampleKernels.chronological_groups(
                    mapping[self.ids[indices]], len(labels)
                )
                order, offsets = SampleKernels.stable_order(groups, len(labels))
                buckets = SampleKernels.rate_chart(
                    self.ts[indices][order], self.values[indices][order], offsets
                )
                points = [(float(t), float(v)) for t, v in sorted(buckets.items())]
                if points:
                    result.append((key, points))
            else:
                order = np.argsort(self.ts[indices].astype(np.int64), kind="stable")
                indices = indices[order]
                stamps, values = SampleKernels.gauge_chart(
                    self.ts[indices],
                    self.values[indices],
                    mapping[self.ids[indices]],
                    len(labels),
                    mean,
                    scale,
                )
                result.append((key, list(zip(stamps.tolist(), values.tolist()))))
        return result

    def histogram_series(self, family: str) -> ChartSeries:
        sums = self.counter_groups(family + "_sum", False)
        counts = self.counter_groups(family + "_count", False)
        result: dict[tuple[str, str, str], dict[float, tuple[float, float]]] = {}
        for key, (indices, count_values) in counts.items():
            if key not in sums:
                continue
            sum_indices, sum_values = sums[key]
            stamps, totals, observations = SampleKernels.histogram_steps(
                self.ts[sum_indices], sum_values, self.ts[indices], count_values
            )
            chart_key = (key[0], key[4], key[1])
            for t, total, count in zip(
                stamps.tolist(), totals.tolist(), observations.tolist()
            ):
                buckets = result.setdefault(chart_key, {})
                a, b = buckets.get(t, (0.0, 0.0))
                buckets[t] = (a + total, b + count)
        return [
            (key, [(float(t), a / b) for t, (a, b) in sorted(buckets.items())])
            for key, buckets in result.items()
        ]

    def panel(
        self, spec: PanelSpec
    ) -> tuple[
        PythonSamples,
        ChartSeries,
        list[tuple[float, float | None]],
        float | None,
        float | None,
        float | None,
    ]:
        name, kind, mean, scale = spec
        rows = self.family(name)
        return (
            rows,
            rows.series(name, kind, mean, scale),
            rows.quantiles(name) if kind == "histogram" else [],
            rows.histogram_mean(name) if kind == "histogram" else None,
            rows.counter_delta(name) if kind == "counter" else None,
            rows.counter_delta(name + "_count") if kind == "histogram" else None,
        )

    def panel_data(
        self, specs: Iterable[PanelSpec]
    ) -> list[
        tuple[
            PythonSamples,
            ChartSeries,
            list[tuple[float, float | None]],
            float | None,
            float | None,
            float | None,
        ]
    ]:
        self.first_seen()
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self.panel, specs))

    def window(
        self, start: float, end: float, profiles: Collection[str] | None = None
    ) -> PythonSamples:
        rows, before = {}, {}
        for i, indices in self.rows.items():
            d = self.definitions[i]
            if d[3] != "engine" or (profiles is not None and d[1] not in profiles):
                continue
            stamps = self.ts[indices]
            chosen = indices[(stamps >= start) & (stamps <= end)]
            if len(chosen):
                rows[i] = chosen
            prior = indices[stamps <= start]
            if len(prior):
                before[i] = self.chronological(prior)[-1:]
        view = self.view(rows, before)
        view.time_order = True
        return view

    def profiles(self) -> list[tuple[tuple[str, str, str], PythonSamples]]:
        groups: dict[tuple[str, str, str], dict[int, NDArray[np.int64]]] = {}
        for i, rows in self.rows.items():
            d = self.definitions[i]
            groups.setdefault((d[1], d[0], d[4]), {})[i] = rows
        return [
            (
                key,
                self.view(
                    rows,
                    {
                        i: r
                        for i, r in self.before.items()
                        if (
                            self.definitions[i][1],
                            self.definitions[i][0],
                            self.definitions[i][4],
                        )
                        == key
                    },
                ),
            )
            for key, rows in sorted(groups.items())
        ]

    def gpus(
        self,
    ) -> list[tuple[tuple[str, str, str], list[tuple[int, int]], PythonSamples]]:
        groups: dict[tuple[str, str], dict[int, NDArray[np.int64]]] = {}
        for i, rows in self.rows.items():
            d = self.definitions[i]
            if d[3] == "nvidia_smi":
                groups.setdefault((d[0], d[4]), {})[i] = rows
        result = []
        for (node, endpoint), gpu_rows in sorted(groups.items()):
            view = self.view(gpu_rows)
            first = min(gpu_rows, key=lambda i: gpu_rows[i][0])
            uuid = dict(self.definitions[first][7]).get("uuid", "")
            masks: dict[int, int] = {}
            for value in self.values[
                view.indices(
                    view._metrics.get("nvidia_smi:clocks_throttle_reasons", [])
                )
            ]:
                mask = int(value)
                masks[mask] = masks.get(mask, 0) + 1
            result.append(((node, endpoint, uuid), list(masks.items()), view))
        return result

    def components(
        self, gap: float
    ) -> list[tuple[tuple[str, str, str, str, str], list[tuple[float, float]]]]:
        groups: dict[tuple[str, str, str, str, str], list[int]] = {}
        for i in self.rows:
            d = self.definitions[i]
            groups.setdefault((d[3], d[1], d[2] or "", d[0], d[4]), []).append(i)
        result = []
        for key, definitions in groups.items():
            times = np.unique(
                np.concatenate([np.unique(self.ts[self.rows[i]]) for i in definitions])
            )
            cuts = np.r_[0, np.flatnonzero(np.diff(times) > gap) + 1, len(times)]
            result.append(
                (
                    key,
                    [
                        (float(times[a]), float(times[b - 1]))
                        for a, b in zip(cuts[:-1], cuts[1:])
                    ],
                )
            )
        return result

    def node_counts(self) -> list[tuple[str, int, int]]:
        counts: dict[str, int] = {}
        gpus: dict[str, set[str]] = {}
        for i, rows in self.rows.items():
            d = self.definitions[i]
            counts[d[0]] = counts.get(d[0], 0) + len(rows)
            if d[3] == "nvidia_smi":
                gpus.setdefault(d[0], set()).add(d[4])
        return [
            (node, count, len(gpus.get(node, ()))) for node, count in counts.items()
        ]
