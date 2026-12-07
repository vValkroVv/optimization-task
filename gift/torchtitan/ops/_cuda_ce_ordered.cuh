#pragma once

// The native kernel reduces 4096 adjacent vocabulary entries at a time.
// Each 128-thread logical tile uses 8 adjacent columns per lane, then 4
// striped vectors per lane. Sum within the lane, then within the warp,
// then combine warp 0 with 2 and warp 1 with 3.
constexpr int tile_width = 4096;
constexpr int fast_vocab = 128256;
constexpr int padded_vocab = 131072;
constexpr int tiles_per_row = padded_vocab / tile_width;

template <bool propagate_nan = false>
__device__ __forceinline__ unsigned int bf16_pair_max(unsigned int a, unsigned int b) {
    unsigned int output;
    if constexpr (propagate_nan) {
        asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(output) : "r"(a), "r"(b));
    } else {
        asm("max.bf16x2 %0, %1, %2;" : "=r"(output) : "r"(a), "r"(b));
    }
    return output;
}

template <bool reciprocal>
__device__ __forceinline__ float divide_by_cap(float value, float cap, float inv_cap) {
    if constexpr (reciprocal) return value * inv_cap;
    return value / cap;
}

template <bool reciprocal>
__device__ __forceinline__ unsigned int softcap_pair(unsigned int pair, float cap, float inv_cap) {
    const float low = tanhf(divide_by_cap<reciprocal>(unpack(pair, 0), cap, inv_cap));
    const float high = tanhf(divide_by_cap<reciprocal>(unpack(pair, 1), cap, inv_cap));
    return pack(cap * low, cap * high);
}

template <bool reciprocal>
__device__ __forceinline__ float softcap_backward(float grad, float tangent, float cap, float inv_cap) {
    return divide_by_cap<reciprocal>((grad * cap) * (1.0f - tangent * tangent), cap, inv_cap);
}

template <bool softcap, bool reciprocal>
__device__ __forceinline__ float ignored_ce_gradient(float maximum, float cap, float inv_cap) {
    // The softcap preserves the row maximum, including its saturation and BF16 rounding.
    if constexpr (softcap) {
        maximum = __bfloat162float(__float2bfloat16_rn(cap * tanhf(divide_by_cap<reciprocal>(maximum, cap, inv_cap))));
    }
    // Native log-softmax backward multiplies exp(log_probability) by zero.
    // Any NaN, +inf, or an all -inf public row makes that product NaN
    // everywhere. The softcap VJP preserves both uniform gradients.
    return isfinite(maximum) ? 0.0f : CUDART_NAN_F;
}

#include "_cuda_ce_topk.cuh"

template <int part, int threads, int ctas, bool softcap, bool reciprocal, bool grad_stats, bool save_dy>
__device__ __noinline__ void write_ignored_ordered_row(
    const uint4* scores, uint4* vectors, float* row_loss, int base,
    float cap, float inv_cap, CEStats observation, uint4* public_gradient, cg::cluster_group cluster
) {
    __shared__ uint32_t warp_maxima[threads / 32];
    __shared__ uint32_t output_pair;
    const int count = min(part, fast_vocab - base) / vector_width;
    uint32_t packed_max = 0xff80ff80U;
    for (int i = threadIdx.x; i < count; i += threads) {
        const uint4 values = scores[i];
        packed_max = bf16_pair_max<true>(packed_max, values.x);
        packed_max = bf16_pair_max<true>(packed_max, values.y);
        packed_max = bf16_pair_max<true>(packed_max, values.z);
        packed_max = bf16_pair_max<true>(packed_max, values.w);
    }
    const uint32_t key = max(topk_score(static_cast<uint16_t>(packed_max)), topk_score(packed_max >> 16));
    const uint32_t warp_max = __reduce_max_sync(0xffffffff, key);
    const int lane = threadIdx.x % 32;
    if (lane == 0) warp_maxima[threadIdx.x / 32] = warp_max;
    cluster.sync();
    if (threadIdx.x < 32) {
        static_assert(32 % ctas == 0);
        const auto* remote_maxima = cluster.map_shared_rank(warp_maxima, lane % ctas);
        uint32_t partial = 0;
        #pragma unroll
        for (int warp = lane / ctas; warp < threads / 32; warp += 32 / ctas) {
            partial = max(partial, remote_maxima[warp]);
        }
        const uint32_t row_key = __reduce_max_sync(0xffffffff, partial);
        if (lane == 0) {
            const uint32_t bits = row_key ^ ((row_key & 0x8000U) ? 0x8000U : 0xffffU);
            const float maximum = __uint_as_float(bits << 16);
            const float gradient = ignored_ce_gradient<softcap, reciprocal>(maximum, cap, inv_cap);
            output_pair = pack(gradient, gradient);
        }
    }
    // All CTAs must finish reading the row before any of them can exit.
    cluster.sync();

    const uint32_t pair = output_pair;
    const uint4 output = make_uint4(pair, pair, pair, pair);
    for (int i = threadIdx.x; i < count; i += threads) {
        vectors[i] = output;
        if constexpr (save_dy) public_gradient[i] = output;
    }
    if constexpr (grad_stats) observe_ignored_gradient(observation, count * vector_width, pair != 0);
    if (base == 0 && threadIdx.x == 0) *row_loss = 0.0f;
}

template <
    int ctas, int threads, bool softcap, bool reciprocal, bool topk,
    bool output_stats, bool grad_stats, bool save_dy
>
__global__ __launch_bounds__(threads) void ordered_cross_entropy(
    __nv_bfloat16* logits, const int64_t* target, float* loss,
    const float* scales, int64_t legacy_row_width, float cap, float inv_cap,
    const uint16_t* softcap_lut, uint64_t* candidates, int64_t capture_rows, int64_t heads,
    CEStats observation, __nv_bfloat16* public_gradient
) {
    constexpr int tiles = tiles_per_row / ctas;
    constexpr int part = tiles * tile_width;
    constexpr int vector_tile = tile_width / vector_width;
    constexpr int warps_per_tile = (threads / 32) / tiles;
    constexpr bool stats = output_stats || grad_stats;
    static_assert(4 % warps_per_tile == 0);
    static_assert(!reciprocal || softcap);
    static_assert(!topk || !softcap || reciprocal);
    static_assert(!stats || part <= stats_values_per_part);
    const auto cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    const int64_t row = static_cast<int64_t>(blockIdx.x) / ctas;
    const int lane = threadIdx.x % 32;
    const int thread_warp = threadIdx.x / 32;
    const int tile = thread_warp / warps_per_tile;
    const int warp = thread_warp % warps_per_tile;
    const int base = rank * part;
    const int64_t vector_offset = (row * fast_vocab + base) / vector_width;
    auto* vectors = reinterpret_cast<uint4*>(logits) + vector_offset;
    const int64_t source_label = target[row];
    const bool ignored = source_label == ignore_index;
    const bool capture = topk && row < capture_rows && row % heads == 0;
    if (ignored && !capture && !output_stats) {
        write_ignored_ordered_row<part, threads, ctas, softcap, reciprocal, grad_stats, save_dy>(
            vectors, vectors, loss + row, base, cap, inv_cap, observation,
            save_dy ? reinterpret_cast<uint4*>(public_gradient) + vector_offset : nullptr, cluster
        );
        return;
    }
    CUDA_KERNEL_ASSERT(ignored || (source_label >= 0 && source_label < fast_vocab));
    const int label = static_cast<int>(source_label);

    extern __shared__ uint4 staged[];
    auto* output_cache = reinterpret_cast<uint32_t*>(staged + part / vector_width);
    auto* gradient_cache = output_cache + (output_stats ? stats_cache_bins : 0);
    __shared__ float tile_max[tiles], tile_sum[tiles];
    __shared__ uint32_t metric_raw_tile_max[topk ? tiles : 1];
    __shared__ float warp_data[tiles][4];
    __shared__ float prefix[tiles_per_row];
    __shared__ float log_denominator;
    auto* tile_vectors = vectors + tile * vector_tile;
    auto* tile_staged = staged + tile * vector_tile;
    const int tile_base = base + tile * tile_width;

    // Keep the whole BF16 row in cluster-local shared memory through the
    // prefix maximum, native sum, and gradient phases.
    float local_max = -CUDART_INF_F;
    unsigned int packed_max = 0xff80ff80U;
    #pragma unroll
    for (int i = 0; i < 16 / warps_per_tile; ++i) {
        const int vector = threadIdx.x % (32 * warps_per_tile) + i * 32 * warps_per_tile;
        const bool valid = tile_base + vector * vector_width < fast_vocab;
        uint4 values = valid ? tile_vectors[vector] : make_uint4(
            0xff80ff80U, 0xff80ff80U, 0xff80ff80U, 0xff80ff80U
        );
        tile_staged[vector] = values;
        const unsigned int pairs[] = {values.x, values.y, values.z, values.w};
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            unsigned int value = pairs[pair];
            if constexpr (softcap && !reciprocal) {
                // Padding must stay at -infinity, outside the softcap.
                if (valid) value = softcap_pair<reciprocal>(value, cap, inv_cap);
            }
            if constexpr (!softcap || reciprocal) packed_max = bf16_pair_max(packed_max, value);
            else local_max = fmaxf(local_max, fmaxf(unpack(value, 0), unpack(value, 1)));
        }
    }
    if constexpr (!softcap || reciprocal) {
        local_max = fmaxf(unpack(packed_max, 0), unpack(packed_max, 1));
    }
    #pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, step));
    }
    if (lane == 0) warp_data[tile][warp] = local_max;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        local_max = warp_data[tile][0];
        #pragma unroll
        for (int i = 1; i < warps_per_tile; ++i) {
            local_max = fmaxf(local_max, warp_data[tile][i]);
        }
        if constexpr (topk) {
            if (capture) metric_raw_tile_max[tile] = topk_score(__float_as_uint(local_max) >> 16);
        }
        if constexpr (reciprocal) {
            // Softcap and the BF16 conversion are monotone. Each physical
            // tile has valid values, so raw -inf padding cannot raise its max.
            local_max = __bfloat162float(__float2bfloat16_rn(cap * tanhf(local_max * inv_cap)));
        }
        tile_max[tile] = local_max;
    }
    cluster.sync();
    if constexpr (topk) {
        if (capture) {
            emit_topk_candidates<part, threads, softcap>(
                staged, metric_raw_tile_max, base, tiles, softcap_lut,
                candidates + (row / heads) * topk_candidate_slots, cluster
            );
        }
    }
    if constexpr (topk || stats) {
        if (ignored) {
            // All blocks must finish reading the cluster's cutoff state.
            if (capture) cluster.sync();
            if constexpr (output_stats) {
                clear_stats_cache(output_cache);
                __syncthreads();
                StatsRowSquares squares{};
                auto* histogram = stats_shard(observation.output_histogram);
                for (int i = threadIdx.x; i < part / vector_width; i += threads) {
                    if (base + i * vector_width < fast_vocab) {
                        const uint4 values = staged[i];
                        const unsigned int pairs[] = {values.x, values.y, values.z, values.w};
                        #pragma unroll
                        for (const auto raw : pairs) {
                            squares.output += observe_stats_pair(
                                public_output_pair<softcap>(raw, softcap_lut), output_cache, histogram
                            );
                        }
                    }
                }
                finish_ce_stats_part<true, false>(
                    output_cache, gradient_cache, observation, blockIdx.x, squares
                );
            }
            write_ignored_ordered_row<part, threads, ctas, softcap, reciprocal, grad_stats, save_dy>(
                staged, vectors, loss + row, base, cap, inv_cap, observation,
                save_dy ? reinterpret_cast<uint4*>(public_gradient) + vector_offset : nullptr, cluster
            );
            return;
        }
    }
    StatsRowSquares squares{};
    if constexpr (stats) {
        if constexpr (output_stats) clear_stats_cache(output_cache);
        if constexpr (grad_stats) clear_stats_cache(gradient_cache);
        __syncthreads();
    }

    if (thread_warp == 0) {
        float value = cluster.map_shared_rank(tile_max, lane / tiles)[lane % tiles];
        #pragma unroll
        for (int step = 1; step < tiles_per_row; step *= 2) {
            const float earlier = __shfl_up_sync(0xffffffff, value, step);
            if (lane >= step) value = fmaxf(value, earlier);
        }
        prefix[lane] = value;
    }
    __syncthreads();

    const float center = prefix[rank * tiles + tile];
    // An all-negative-infinity prefix contributes zero, except for any NaNs.
    const float exp_center = center == -CUDART_INF_F ? 0.0f : center;
    #pragma unroll
    for (int logical_warp = warp; logical_warp < 4; logical_warp += warps_per_tile) {
        float stripe_sum[4];
        #pragma unroll
        for (int stripe = 0; stripe < 4; ++stripe) {
            const int vector = (stripe * 4 + logical_warp) * 32 + lane;
            if constexpr (softcap) {
                if (tile_base + vector * vector_width >= fast_vocab) {
                    stripe_sum[stripe] = 0.0f;
                    continue;
                }
            }
            const auto values = tile_staged[vector];
            const unsigned int pairs[] = {values.x, values.y, values.z, values.w};
            float pair_sum[4];
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                unsigned int value = pairs[pair];
                if constexpr (softcap) value = softcap_pair<reciprocal>(value, cap, inv_cap);
                const float low = centered_exp(unpack(value, 0) - exp_center);
                const float high = centered_exp(unpack(value, 1) - exp_center);
                pair_sum[pair] = low + high;
            }
            stripe_sum[stripe] = (pair_sum[0] + pair_sum[1]) + (pair_sum[2] + pair_sum[3]);
        }
        float subtotal = (stripe_sum[0] + stripe_sum[1]) + (stripe_sum[2] + stripe_sum[3]);
        #pragma unroll
        for (int step = 16; step > 0; step /= 2) {
            subtotal += __shfl_xor_sync(0xffffffff, subtotal, step);
        }
        if (lane == 0) warp_data[tile][logical_warp] = subtotal;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        const auto* partial = warp_data[tile];
        tile_sum[tile] = (partial[0] + partial[2]) + (partial[1] + partial[3]);
    }
    cluster.sync();

    if (thread_warp == 0) {
        const float subtotal = cluster.map_shared_rank(tile_sum, lane / tiles)[lane % tiles];
        const float lane_center = prefix[lane];
        float denominator = 0.0f;
        float last = -CUDART_INF_F;
        for (int i = 0; i < tiles_per_row; ++i) {
            const float next = __shfl_sync(0xffffffff, lane_center, i);
            const float add = __shfl_sync(0xffffffff, subtotal, i);
            // A prefix with only -inf values has no mass to rescale.
            denominator = last == -CUDART_INF_F ? denominator + add
                : denominator * centered_exp(last - next) + add;
            last = next;
        }
        if (lane == 0) log_denominator = logf(denominator);
    }
    __syncthreads();
    const float maximum = prefix[tiles_per_row - 1];
    const float logsum = log_denominator;
    if (rank == label / part && threadIdx.x == 0) {
        uint4 values = staged[(label - base) / vector_width];
        const unsigned int pairs[] = {values.x, values.y, values.z, values.w};
        float chosen = unpack(pairs[(label / 2) % 4], label % 2);
        if constexpr (softcap) {
            chosen = __bfloat162float(__float2bfloat16_rn(cap * tanhf(divide_by_cap<reciprocal>(chosen, cap, inv_cap))));
        }
        loss[row] = -((chosen - maximum) - logsum);
    }
    const float scale = token_scale(scales, row, legacy_row_width);
    #pragma unroll (stats ? 1 : part / (threads * vector_width))
    for (int i = 0; i < part / (threads * vector_width); ++i) {
        const int vector = threadIdx.x + i * threads;
        const int start = base + vector * vector_width;
        if (start < fast_vocab) {
            uint4 values = staged[vector];
            const unsigned int pairs[] = {values.x, values.y, values.z, values.w};
            unsigned int output[4], dy[save_dy ? 4 : 1];
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int index = start + pair * 2;
                unsigned int value = pairs[pair];
                float tanh_low, tanh_high;
                if constexpr (softcap) {
                    tanh_low = tanhf(divide_by_cap<reciprocal>(unpack(value, 0), cap, inv_cap));
                    tanh_high = tanhf(divide_by_cap<reciprocal>(unpack(value, 1), cap, inv_cap));
                    value = pack(cap * tanh_low, cap * tanh_high);
                }
                const float low = centered_exp((unpack(value, 0) - maximum) - logsum);
                const float high = centered_exp((unpack(value, 1) - maximum) - logsum);
                output[pair] = pack(
                    (low - static_cast<float>(label == index)) * scale,
                    (high - static_cast<float>(label == index + 1)) * scale
                );
                if constexpr (save_dy) dy[pair] = output[pair];
                if constexpr (output_stats) {
                    squares.output += observe_stats_pair(
                        public_output_pair<softcap>(pairs[pair], softcap_lut),
                        output_cache, stats_shard(observation.output_histogram)
                    );
                }
                if constexpr (grad_stats) {
                    squares.gradient += observe_stats_pair(
                        output[pair], gradient_cache, stats_shard(observation.gradient_histogram)
                    );
                }
                if constexpr (softcap) {
                    // Cross entropy returns BF16 before the FP32 softcap VJP.
                    const unsigned int grad = output[pair];
                    output[pair] = pack(
                        softcap_backward<reciprocal>(unpack(grad, 0), tanh_low, cap, inv_cap),
                        softcap_backward<reciprocal>(unpack(grad, 1), tanh_high, cap, inv_cap)
                    );
                }
            }
            vectors[vector] = make_uint4(output[0], output[1], output[2], output[3]);
            if constexpr (save_dy) {
                reinterpret_cast<uint4*>(public_gradient)[vector_offset + vector] =
                    make_uint4(dy[0], dy[1], dy[2], dy[3]);
            }
        }
    }
    if constexpr (stats) {
        finish_ce_stats_part<output_stats, grad_stats>(
            output_cache, gradient_cache, observation, blockIdx.x, squares
        );
    }
    cluster.sync();
}
