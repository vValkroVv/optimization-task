import numpy as np
from numba import njit


class SampleKernels:
    @staticmethod
    @njit(nogil=True)
    def compensated(high, low, value):
        next_value = high + value
        if abs(high) >= abs(value):
            low += (high - next_value) + value
        else:
            low += (value - next_value) + high
        return next_value, low

    @staticmethod
    @njit(nogil=True)
    def counter(values, offsets, zero):
        results = np.empty(len(zero))
        for group in range(len(zero)):
            start, end = offsets[group], offsets[group + 1]
            high, low = (values[start] if zero[group] else 0.0), 0.0
            for index in range(start + 1, end):
                previous, current = values[index - 1], values[index]
                value = current if current < previous else current - previous
                high, low = _compensated(high, low, value)
            results[group] = high + low
        return results

    @staticmethod
    @njit(nogil=True)
    def gauge(ts, values, groups, count, mean, stale):
        seen = np.full(count, -np.inf)
        last = np.zeros(count)
        totals = np.empty(len(ts))
        output = index = 0
        while index < len(ts):
            stamp = ts[index]
            while index < len(ts) and ts[index] == stamp:
                group = groups[index]
                seen[group], last[group] = stamp, values[index]
                index += 1
            high = low = 0.0
            alive = 0
            for group in range(count):
                if stamp - seen[group] <= stale:
                    high, low = _compensated(high, low, last[group])
                    alive += 1
            totals[output] = (high + low) / alive if mean else high + low
            output += 1
        return totals[:output]

    @staticmethod
    @njit(nogil=True)
    def stable_order(groups, count):
        offsets = np.zeros(count + 1, dtype=np.int64)
        for group in groups:
            offsets[group + 1] += 1
        for index in range(count):
            offsets[index + 1] += offsets[index]
        next_index = offsets[:-1].copy()
        order = np.empty(len(groups), dtype=np.int64)
        for index in range(len(groups)):
            group = groups[index]
            order[next_index[group]] = index
            next_index[group] += 1
        return order, offsets

    @staticmethod
    @njit(nogil=True)
    def chronological_groups(groups, count):
        mapping = np.full(count, -1, dtype=np.int64)
        result = np.empty(len(groups), dtype=np.uint32)
        next_group = 0
        for index in range(len(groups)):
            group = groups[index]
            if mapping[group] == -1:
                mapping[group] = next_group
                next_group += 1
            result[index] = mapping[group]
        return result

    @staticmethod
    @njit(nogil=True)
    def ordered_times(indices, timestamps):
        for i in range(1, len(indices)):
            if timestamps[indices[i]] < timestamps[indices[i - 1]]:
                return False
        return True

    @staticmethod
    @njit(nogil=True)
    def gauge_chart(ts, values, labels, count, mean, scale):
        seconds = ts.astype(np.int64)
        stamps = np.empty(len(ts))
        totals = np.empty(len(ts))
        last = np.empty(count)
        seen = np.full(count, -1, dtype=np.int64)
        sequence = np.empty(count, dtype=np.int64)
        i = output = 0
        while i < len(ts):
            stamp = seconds[i]
            used = 0
            while i < len(ts) and seconds[i] == stamp:
                label = labels[i]
                if seen[label] != output:
                    seen[label] = output
                    sequence[used] = label
                    used += 1
                last[label] = values[i]
                i += 1
            high = low = 0.0
            for j in range(used):
                high, low = _compensated(high, low, last[sequence[j]])
            stamps[output] = stamp
            totals[output] = ((high + low) / used if mean else high + low) * scale
            output += 1
        return stamps[:output], totals[:output]

    @staticmethod
    @njit(nogil=True)
    def rate_chart(ts, values, offsets):
        buckets = {np.int64(0): 0.0}
        buckets.clear()
        for group in range(len(offsets) - 1):
            for i in range(offsets[group] + 1, offsets[group + 1]):
                dt = ts[i] - ts[i - 1]
                if dt > 0:
                    value = (
                        values[i]
                        if values[i] < values[i - 1]
                        else values[i] - values[i - 1]
                    )
                    stamp = np.int64(ts[i])
                    buckets[stamp] = buckets.get(stamp, 0.0) + value / dt
        return buckets

    @staticmethod
    @njit(nogil=True)
    def histogram_steps(sum_ts, sums, count_ts, counts):
        by_ts = {np.int64(0): 0.0}
        by_ts.clear()
        for i in range(len(sums)):
            by_ts[np.int64(sum_ts[i])] = sums[i]
        stamps = np.empty(len(counts), dtype=np.int64)
        totals = np.empty(len(counts))
        observations = np.empty(len(counts))
        used = 0
        for i in range(1, len(counts)):
            previous, current = np.int64(count_ts[i - 1]), np.int64(count_ts[i])
            if previous not in by_ts or current not in by_ts:
                continue
            count = (
                counts[i] if counts[i] < counts[i - 1] else counts[i] - counts[i - 1]
            )
            a, b = by_ts[previous], by_ts[current]
            total = b if b < a else b - a
            if count > 0 and total >= 0:
                stamps[used], totals[used], observations[used] = current, total, count
                used += 1
        return stamps[:used], totals[:used], observations[:used]


_compensated = SampleKernels.compensated
