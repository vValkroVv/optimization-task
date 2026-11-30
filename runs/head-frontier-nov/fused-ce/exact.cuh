// The native kernel reduces 4096 adjacent vocabulary entries at a time.
// Each 128-thread logical tile uses 8 adjacent columns per lane, then 4
// striped vectors per lane. Sum within the lane, then within the warp,
// then combine warp 0 with 2 and warp 1 with 3.
constexpr int tile_width = 4096;
constexpr int tiles_per_row = padded_vocab / tile_width;

__device__ __forceinline__ unsigned int bf16_pair_max(unsigned int a, unsigned int b) {
    unsigned int output;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(output) : "r"(a), "r"(b));
    return output;
}

__device__ __forceinline__ unsigned int replace_bf16(unsigned int pair, float value, int position) {
    unsigned short adjusted;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(adjusted) : "f"(value));
    const unsigned int replacement = adjusted;
    return position == 0 ? (pair & 0xffff0000U) | replacement
                         : (pair & 0x0000ffffU) | (replacement << 16);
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

template <int ctas, int threads, int optimization = 0, bool softcap = false,
          bool reciprocal = false>
__global__ __launch_bounds__(threads) void exact_ce(
    uint4* logits, const int64_t* target, float* loss,
    const float* scales, int rows_per_head, float cap, float inv_cap
) {
    constexpr int tiles = tiles_per_row / ctas;
    constexpr int part = tiles * tile_width;
    constexpr int vector_tile = tile_width / vector_width;
    constexpr int warps_per_tile = (threads / 32) / tiles;
    static_assert(4 % warps_per_tile == 0);
    static_assert(!softcap || optimization == 0);
    static_assert(!reciprocal || softcap);
    const auto cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    const int row = blockIdx.x / ctas;
    const int lane = threadIdx.x % 32;
    const int thread_warp = threadIdx.x / 32;
    const int tile = thread_warp / warps_per_tile;
    const int warp = thread_warp % warps_per_tile;
    const int base = rank * part;
    const int width = vocab / vector_width;
    auto* vectors = logits + static_cast<size_t>(row) * width + base / vector_width;
    const int64_t source_label = target[row];
    if (source_label == -100) {
        for (int i = threadIdx.x; i < part / vector_width; i += threads) {
            if (base + i * vector_width < vocab) vectors[i] = {};
        }
        if (rank == 0 && threadIdx.x == 0) loss[row] = 0.0f;
        return;
    }
    assert(source_label >= 0 && source_label < vocab);
    const int label = static_cast<int>(source_label);

    extern __shared__ uint4 staged[];
    __shared__ float tile_max[tiles], tile_sum[tiles];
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
        const bool valid = tile_base + vector * vector_width < vocab;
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
            if constexpr (optimization > 0 || reciprocal) packed_max = bf16_pair_max(packed_max, value);
            else local_max = fmaxf(local_max, fmaxf(unpack(value, 0), unpack(value, 1)));
        }
    }
    if constexpr (optimization > 0 || reciprocal) {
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
        if constexpr (reciprocal) {
            // Softcap and the BF16 conversion are monotone. Each physical
            // tile has valid values, so raw -inf padding cannot raise its max.
            local_max = __bfloat162float(__float2bfloat16_rn(cap * tanhf(local_max * inv_cap)));
        }
        tile_max[tile] = local_max;
    }
    cluster.sync();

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
    #pragma unroll
    for (int logical_warp = warp; logical_warp < 4; logical_warp += warps_per_tile) {
        float stripe_sum[4];
        #pragma unroll
        for (int stripe = 0; stripe < 4; ++stripe) {
            const int vector = (stripe * 4 + logical_warp) * 32 + lane;
            if constexpr (softcap) {
                if (tile_base + vector * vector_width >= vocab) {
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
                const float low = centered_exp(unpack(value, 0) - center);
                const float high = centered_exp(unpack(value, 1) - center);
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
            denominator = denominator * centered_exp(last - next) + add;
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
    const float scale = scales[softcap ? row / rows_per_head : row >= rows_per_head];
    #pragma unroll
    for (int i = 0; i < part / (threads * vector_width); ++i) {
        const int vector = threadIdx.x + i * threads;
        const int start = base + vector * vector_width;
        if (start < vocab) {
            uint4 values = staged[vector];
            const unsigned int pairs[] = {values.x, values.y, values.z, values.w};
            unsigned int output[4];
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
                if constexpr (optimization == 2) {
                    output[pair] = pack(low * scale, high * scale);
                } else {
                    output[pair] = pack(
                        (low - static_cast<float>(label == index)) * scale,
                        (high - static_cast<float>(label == index + 1)) * scale
                    );
                    if constexpr (softcap) {
                        // Cross entropy returns BF16 before the FP32 softcap VJP.
                        const unsigned int grad = output[pair];
                        output[pair] = pack(
                            softcap_backward<reciprocal>(unpack(grad, 0), tanh_low, cap, inv_cap),
                            softcap_backward<reciprocal>(unpack(grad, 1), tanh_high, cap, inv_cap)
                        );
                    }
                }
            }
            if constexpr (optimization == 2) {
                if (start / vector_width == label / vector_width) {
                    const int pair = (label / 2) % 4;
                    const int position = label % 2;
                    const float item = unpack(pairs[pair], position);
                    const float grad = (centered_exp((item - maximum) - logsum) - 1.0f) * scale;
                    output[pair] = replace_bf16(output[pair], grad, position);
                }
            }
            vectors[vector] = make_uint4(output[0], output[1], output[2], output[3]);
        }
    }
    cluster.sync();
}
