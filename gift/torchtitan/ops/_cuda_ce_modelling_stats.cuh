#pragma once

// A BF16 histogram retains the exact samples needed by the threshold which
// depends on their mean magnitude. Row squares are reduced separately because
// a tensor-wide histogram cannot recover row membership.
constexpr int stats_bins = 65536;
constexpr int stats_shards = 16;
constexpr int stats_cache_bins = 1024;
constexpr int stats_values_per_part = 16384;
constexpr int stats_blocks = stats_bins / threads;
constexpr int stats_width = 13;
using StatsCount = unsigned long long;

struct StatsRowSquares {
    double output;
    double gradient;
};

struct CEStats {
    StatsCount* output_histogram;
    StatsCount* gradient_histogram;
    double* output_row_squares;
    double* gradient_row_squares;
};

__device__ __forceinline__ float stats_value(uint32_t bits) {
    return __uint_as_float(bits << 16);
}

__device__ __forceinline__ StatsCount* stats_shard(StatsCount* histogram) {
    return histogram + (blockIdx.x % stats_shards) * stats_bins;
}

__device__ __forceinline__ void clear_stats_cache(uint32_t* cache) {
    for (int i = threadIdx.x; i < stats_cache_bins; i += threads) cache[i] = 0;
}

__device__ __forceinline__ void count_stats_value(
    uint32_t bits, uint32_t* cache, StatsCount* histogram
) {
    if ((bits & 0x7fffU) > 0x7f80U) bits = 0x7fc0U;
    const uint32_t peers = __match_any_sync(__activemask(), bits);
    if (static_cast<int>(threadIdx.x % 32) != __ffs(peers) - 1) return;
    const uint32_t count = __popc(peers);
    // Each CTA visits at most 16384 values per tensor, so the low 16 bits
    // hold the local count; the upper half holds a nonzero key tag. All
    // cross-CTA counts, including collisions, are accumulated in int64.
    const uint32_t tag = (bits + 1U) << 16;
    const uint32_t slot = (bits ^ (bits >> 6) ^ (bits >> 11)) & (stats_cache_bins - 1);
    const uint32_t prior = atomicCAS(cache + slot, 0U, tag | count);
    if (prior == 0) return;
    if ((prior & 0xffff0000U) == tag) atomicAdd(cache + slot, count);
    else atomicAdd(histogram + bits, static_cast<StatsCount>(count));
}

__device__ __forceinline__ void flush_stats_cache(
    const uint32_t* cache, StatsCount* histogram
) {
    for (int i = threadIdx.x; i < stats_cache_bins; i += threads) {
        const uint32_t entry = cache[i];
        if (entry != 0) {
            atomicAdd(histogram + (entry >> 16) - 1, static_cast<StatsCount>(entry & 0xffffU));
        }
    }
}

__device__ __forceinline__ double observe_stats_pair(
    uint32_t pair, uint32_t* cache, StatsCount* histogram
) {
    const uint32_t lo = pair & 0xffffU;
    const uint32_t hi = pair >> 16;
    count_stats_value(lo, cache, histogram);
    count_stats_value(hi, cache, histogram);
    const double x = stats_value(lo);
    const double y = stats_value(hi);
    return x * x + y * y;
}

template <bool softcap>
__device__ __forceinline__ uint32_t public_output_pair(uint32_t raw, const uint16_t* lut) {
    if constexpr (softcap) return (static_cast<uint32_t>(lut[raw >> 16]) << 16) | lut[raw & 0xffffU];
    return raw;
}

struct AddStatsRowSquares {
    __device__ StatsRowSquares operator()(const StatsRowSquares& a, const StatsRowSquares& b) const {
        return {a.output + b.output, a.gradient + b.gradient};
    }
};

template <bool output_stats, bool grad_stats>
__device__ void finish_ce_stats_part(
    uint32_t* output_cache, uint32_t* gradient_cache, const CEStats& stats,
    int64_t index, StatsRowSquares squares
) {
    __syncthreads();
    if constexpr (output_stats && grad_stats) {
        using Reduce = cub::BlockReduce<StatsRowSquares, threads>;
        __shared__ typename Reduce::TempStorage reduce;
        flush_stats_cache(output_cache, stats_shard(stats.output_histogram));
        flush_stats_cache(gradient_cache, stats_shard(stats.gradient_histogram));
        const auto totals = Reduce(reduce).Reduce(squares, AddStatsRowSquares{});
        if (threadIdx.x == 0) {
            stats.output_row_squares[index] = totals.output;
            stats.gradient_row_squares[index] = totals.gradient;
        }
    } else {
        using Reduce = cub::BlockReduce<double, threads>;
        __shared__ typename Reduce::TempStorage reduce;
        auto* cache = output_stats ? output_cache : gradient_cache;
        auto* histogram = output_stats ? stats.output_histogram : stats.gradient_histogram;
        auto* row_squares = output_stats ? stats.output_row_squares : stats.gradient_row_squares;
        flush_stats_cache(cache, stats_shard(histogram));
        const auto total = Reduce(reduce).Sum(output_stats ? squares.output : squares.gradient);
        if (threadIdx.x == 0) row_squares[index] = total;
    }
}

__device__ void observe_ignored_gradient(const CEStats& stats, int valid, bool invalid_normalization) {
    if (threadIdx.x == 0) {
        const uint32_t bin = invalid_normalization ? 0x7fc0U : 0U;
        atomicAdd(stats_shard(stats.gradient_histogram) + bin, static_cast<StatsCount>(valid));
        stats.gradient_row_squares[blockIdx.x] = invalid_normalization ? CUDART_NAN : 0.0;
    }
}

template <bool use_lut>
__global__ void collect_bf16_stats(
    const uint16_t* values, int64_t width, int64_t parts,
    StatsCount* histogram, double* row_squares, const uint16_t* lut
) {
    using Reduce = cub::BlockReduce<double, threads>;
    __shared__ typename Reduce::TempStorage reduce;
    __shared__ uint32_t cache[stats_cache_bins];
    clear_stats_cache(cache);
    __syncthreads();
    const int64_t part = blockIdx.x;
    const int64_t column = (part % parts) * stats_values_per_part;
    const int64_t start = (part / parts) * width + column;
    const int64_t remaining = width - column;
    const int count = remaining < stats_values_per_part ? remaining : stats_values_per_part;
    auto* local_histogram = stats_shard(histogram);
    double squares = 0.0;
    for (int i = threadIdx.x; i < count; i += threads) {
        const uint16_t raw = values[start + i];
        const uint16_t bits = use_lut ? lut[raw] : raw;
        count_stats_value(bits, cache, local_histogram);
        const double value = stats_value(bits);
        squares += value * value;
    }
    __syncthreads();
    flush_stats_cache(cache, local_histogram);
    const double total = Reduce(reduce).Sum(squares);
    if (threadIdx.x == 0) row_squares[part] = total;
}

struct StatsTotals {
    double minimum;
    double maximum;
    double sum;
    double abs_sum;
    double squares;
    StatsCount zeros;
    StatsCount finite;
    StatsCount absolute_hits;
};

struct AddStatsTotals {
    __device__ StatsTotals operator()(const StatsTotals& a, const StatsTotals& b) const {
        return {
            isnan(a.minimum) || isnan(b.minimum) ? CUDART_NAN : fmin(a.minimum, b.minimum),
            isnan(a.maximum) || isnan(b.maximum) ? CUDART_NAN : fmax(a.maximum, b.maximum),
            a.sum + b.sum, a.abs_sum + b.abs_sum, a.squares + b.squares,
            a.zeros + b.zeros, a.finite + b.finite, a.absolute_hits + b.absolute_hits
        };
    }
};

__global__ void compute_stats_totals(StatsCount* histogram, StatsTotals* partials) {
    using Reduce = cub::BlockReduce<StatsTotals, threads>;
    __shared__ typename Reduce::TempStorage reduce;
    const uint32_t bits = blockIdx.x * threads + threadIdx.x;
    auto* tensor_histogram = histogram + blockIdx.y * stats_shards * stats_bins;
    StatsCount count = 0;
    for (int i = 0; i < stats_shards; ++i) count += tensor_histogram[i * stats_bins + bits];
    tensor_histogram[bits] = count;
    StatsTotals subtotal{CUDART_INF, -CUDART_INF, 0.0, 0.0, 0.0, 0, 0, 0};
    if (count != 0) {
        const double value = stats_value(bits);
        const double abs_value = fabs(value);
        subtotal = {
            value, value, value * count, abs_value * count, value * value * count,
            value == 0.0 ? count : 0, isfinite(value) ? count : 0,
            abs_value > 1000.0 ? count : 0
        };
    }
    const auto total = Reduce(reduce).Reduce(subtotal, AddStatsTotals{});
    if (threadIdx.x == 0) partials[blockIdx.y * stats_blocks + blockIdx.x] = total;
}

template <typename Result>
__global__ void finish_stats_totals(
    const StatsTotals* partials, double* centers, Result* results, int64_t elements
) {
    static_assert(stats_blocks == threads);
    using Reduce = cub::BlockReduce<StatsTotals, threads>;
    __shared__ typename Reduce::TempStorage reduce;
    const int tensor = blockIdx.x;
    const auto total = Reduce(reduce).Reduce(partials[tensor * stats_blocks + threadIdx.x], AddStatsTotals{});
    if (threadIdx.x != 0) return;
    auto* out = results + tensor * stats_width;
    centers[2 * tensor] = total.sum / elements;
    centers[2 * tensor + 1] = total.abs_sum / elements;
    out[0] = total.minimum;
    out[1] = total.maximum;
    out[2] = isnan(total.minimum) ? CUDART_NAN : fmax(fabs(total.minimum), fabs(total.maximum));
    out[5] = sqrt(total.squares / elements);
    if constexpr (std::is_same_v<Result, double>) {
        out[3] = total.sum;
        out[4] = total.abs_sum;
        out[9] = total.zeros;
        out[10] = total.finite;
        out[11] = total.absolute_hits;
    } else {
        out[3] = centers[2 * tensor];
        out[4] = centers[2 * tensor + 1];
        out[9] = static_cast<double>(total.zeros) / elements;
        out[10] = static_cast<double>(total.finite) / elements;
        out[11] = static_cast<double>(total.absolute_hits) / elements;
    }
}

struct StatsCentered {
    double second;
    double fourth;
    double row_norms;
    StatsCount relative_hits;
};

struct AddStatsCentered {
    __device__ StatsCentered operator()(const StatsCentered& a, const StatsCentered& b) const {
        return {
            a.second + b.second, a.fourth + b.fourth,
            a.row_norms + b.row_norms, a.relative_hits + b.relative_hits
        };
    }
};

__global__ void compute_stats_centered(
    const StatsCount* histogram, const double* row_squares, const double* centers,
    StatsCentered* partials, int64_t rows, int64_t parts
) {
    using Reduce = cub::BlockReduce<StatsCentered, threads>;
    __shared__ typename Reduce::TempStorage reduce;
    const uint32_t bits = blockIdx.x * threads + threadIdx.x;
    const int tensor = blockIdx.y;
    const StatsCount count = histogram[tensor * stats_shards * stats_bins + bits];
    const float mean = static_cast<float>(centers[2 * tensor]);
    // ATen's BF16 comparison casts the FP64 scalar through the BF16
    // float constructor, including its rounding at BF16 midpoints.
    const float bar = static_cast<float>(100.0 * centers[2 * tensor + 1]);
    const float relative_bar = __bfloat162float(__float2bfloat16_rn(bar));
    StatsCentered subtotal{};
    if (count != 0) {
        const float value = stats_value(bits);
        const double residual = value - mean;
        const double squared = residual * residual;
        subtotal.second = squared * count;
        subtotal.fourth = squared * squared * count;
        subtotal.relative_hits = fabsf(value) > relative_bar ? count : 0;
    }
    const auto* tensor_squares = row_squares + tensor * rows * parts;
    for (int64_t row = bits; row < rows; row += stats_bins) {
        double sum = 0.0;
        for (int64_t i = 0; i < parts; ++i) sum += tensor_squares[row * parts + i];
        subtotal.row_norms += sqrt(sum);
    }
    const auto total = Reduce(reduce).Reduce(subtotal, AddStatsCentered{});
    if (threadIdx.x == 0) partials[tensor * stats_blocks + blockIdx.x] = total;
}

template <typename Result>
__global__ void finish_stats_centered(
    const StatsCentered* partials, Result* results, int64_t rows, int64_t elements
) {
    using Reduce = cub::BlockReduce<StatsCentered, threads>;
    __shared__ typename Reduce::TempStorage reduce;
    const int tensor = blockIdx.x;
    const auto total = Reduce(reduce).Reduce(partials[tensor * stats_blocks + threadIdx.x], AddStatsCentered{});
    if (threadIdx.x != 0) return;
    auto* out = results + tensor * stats_width;
    const double variance = total.second / elements;
    const double square = variance * variance;
    out[7] = sqrt(variance);
    out[8] = (total.fourth / elements) / (square < 1e-24 ? 1e-24 : square);
    if constexpr (std::is_same_v<Result, double>) {
        out[6] = total.row_norms;
        out[12] = total.relative_hits;
    } else {
        out[6] = total.row_norms / rows;
        out[12] = static_cast<double>(total.relative_hits) / elements;
    }
}

struct ModellingStatsScratch {
    at::Tensor histogram;
    at::Tensor row_squares;

    ModellingStatsScratch(const at::Tensor& like, int tensors, int64_t rows, int64_t parts)
        : histogram(at::zeros({tensors, stats_shards, stats_bins}, like.options().dtype(at::kLong))),
          row_squares(at::empty({tensors, rows, parts}, like.options().dtype(at::kDouble))) {}

    StatsCount* counts() {
        return reinterpret_cast<StatsCount*>(histogram.data_ptr<int64_t>());
    }

    CEStats ce_observation(bool output_stats, bool grad_stats) {
        auto* hist = counts();
        auto* squares = row_squares.data_ptr<double>();
        const int grad_index = output_stats ? 1 : 0;
        return {
            output_stats ? hist : nullptr,
            grad_stats ? hist + grad_index * stats_shards * stats_bins : nullptr,
            output_stats ? squares : nullptr,
            grad_stats ? squares + grad_index * row_squares.size(1) * row_squares.size(2) : nullptr
        };
    }

    void collect(
        cudaStream_t stream, int tensor, const at::Tensor& values, const uint16_t* lut = nullptr
    ) {
        const int64_t parts = row_squares.size(2);
        const int64_t blocks = row_squares.size(1) * parts;
        const auto* bits = reinterpret_cast<const uint16_t*>(values.data_ptr<c10::BFloat16>());
        auto* histogram = counts() + tensor * stats_shards * stats_bins;
        auto* squares = row_squares.data_ptr<double>() + tensor * blocks;
        if (lut) {
            collect_bf16_stats<true><<<blocks, threads, 0, stream>>>(
                bits, values.size(-1), parts, histogram, squares, lut
            );
        } else {
            collect_bf16_stats<false><<<blocks, threads, 0, stream>>>(
                bits, values.size(-1), parts, histogram, squares, nullptr
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    at::Tensor finish(cudaStream_t stream, int64_t width, bool raw_stats) {
        static_assert(sizeof(StatsTotals) % sizeof(double) == 0);
        static_assert(sizeof(StatsCentered) % sizeof(double) == 0);
        const int64_t tensors = histogram.size(0);
        const int64_t rows = row_squares.size(1);
        const int64_t parts = row_squares.size(2);
        auto results = at::empty(
            {tensors, stats_width}, histogram.options().dtype(raw_stats ? at::kDouble : at::kFloat)
        );
        auto centers = at::empty({tensors, 2}, row_squares.options());
        auto partials = at::empty(
            {tensors, stats_blocks, sizeof(StatsTotals) / sizeof(double)}, row_squares.options()
        );
        auto* totals = reinterpret_cast<StatsTotals*>(partials.data_ptr<double>());
        auto* centered = reinterpret_cast<StatsCentered*>(partials.data_ptr<double>());
        auto* means = centers.data_ptr<double>();
        const dim3 grid(stats_blocks, tensors);
        compute_stats_totals<<<grid, threads, 0, stream>>>(counts(), totals);
        const auto finish = [&](auto* out) {
            finish_stats_totals<<<tensors, threads, 0, stream>>>(totals, means, out, rows * width);
            compute_stats_centered<<<grid, threads, 0, stream>>>(
                counts(), row_squares.data_ptr<double>(), means, centered, rows, parts
            );
            finish_stats_centered<<<tensors, threads, 0, stream>>>(centered, out, rows, rows * width);
        };
        if (raw_stats) finish(results.data_ptr<double>());
        else finish(results.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return results;
    }
};
