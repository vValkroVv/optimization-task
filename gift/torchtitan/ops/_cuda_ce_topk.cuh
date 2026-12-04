#pragma once

constexpr int accuracy_topk = 20;
constexpr int topk_candidate_slots = 2 * cluster_ctas * accuracy_topk;
constexpr int radix_digits = 256;
constexpr uint32_t first_numeric_key = 0x007fU;
constexpr uint32_t numeric_keys_end = 0xff81U;
constexpr uint32_t nan_key = 0xffffU;

__device__ __forceinline__ uint32_t topk_score(uint16_t bits) {
    // ATen CUDA radix selection ranks all NaNs first and +0 above -0.
    if ((bits & 0x7fffU) > 0x7f80U) return nan_key;
    return bits ^ ((bits & 0x8000U) ? 0xffffU : 0x8000U);
}

__device__ __forceinline__ uint16_t score_bits(const uint4& value, int i) {
    const uint32_t pairs[] = {value.x, value.y, value.z, value.w};
    return static_cast<uint16_t>(pairs[i / 2] >> ((i % 2) * 16));
}

__device__ __forceinline__ uint32_t capped_key(const uint16_t* lut, uint32_t raw_key) {
    const uint16_t bits = raw_key ^ ((raw_key & 0x8000U) ? 0x8000U : 0xffffU);
    return topk_score(lut[bits]);
}

// The ordered BF16 numeric keys are contiguous. NaNs share a separate key.
template <bool upper>
__device__ uint32_t equal_range_bound(const uint16_t* lut, uint32_t cutoff, uint32_t raw_cutoff) {
    uint32_t begin = upper ? raw_cutoff : first_numeric_key;
    uint32_t end = upper ? numeric_keys_end : raw_cutoff;
    while (begin < end) {
        const uint32_t mid = (begin + end) / 2;
        const uint32_t key = capped_key(lut, mid);
        if (key < cutoff || (upper && key == cutoff)) begin = mid + 1;
        else end = mid;
    }
    return begin;
}

template <bool high_digit, int part, int threads>
__device__ void count_score_digits(
    const uint4* staged, int base, uint32_t min_key, uint32_t high, uint32_t* bins
) {
    bins[threadIdx.x] = 0;
    __syncthreads();
    #pragma unroll 1
    for (int i = 0; i < part / (threads * vector_width); ++i) {
        const int vector = threadIdx.x + i * threads;
        const bool valid = base + vector * vector_width < fast_vocab;
        const uint4 scores = staged[vector];
        #pragma unroll
        for (int j = 0; j < vector_width; ++j) {
            const uint32_t key = topk_score(score_bits(scores, j));
            const bool qualifies = valid && key >= min_key && (high_digit || (key >> 8) == high);
            if (qualifies) {
                const uint32_t digit = high_digit ? key >> 8 : key & 0xffU;
                // Combine each active subgroup to avoid one atomic per lane
                // for a row with many equal scores.
                const uint32_t peers = __match_any_sync(__activemask(), digit);
                if (int(threadIdx.x % 32) == __ffs(peers) - 1) {
                    atomicAdd(bins + digit, __popc(peers));
                }
            }
        }
    }
}

template <int part, int threads, bool softcap>
__device__ void emit_topk_candidates(
    const uint4* staged, const uint32_t* tile_maxima, int base, int tiles,
    const uint16_t* lut, uint64_t* candidates, cg::cluster_group cluster
) {
    static_assert(threads == radix_digits);
    using Scan = cub::BlockScan<uint32_t, threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ uint32_t bins[radix_digits];
    __shared__ uint32_t min_key, high, remaining;
    __shared__ uint32_t first_tie, above_tie;

    const int rank = cluster.block_rank();
    if (threadIdx.x < tiles_per_row) {
        const int lane = threadIdx.x;
        const uint32_t tile_max = cluster.map_shared_rank(tile_maxima, lane / tiles)[lane % tiles];
        // At least one real score in each disjoint tile is at least this
        // bound, even when the CE maximum ignored a NaN.
        const uint32_t bound = __reduce_min_sync(0xffffffff, tile_max);
        if (lane == 0) min_key = bound;
    }
    __syncthreads();

    count_score_digits<true, part, threads>(staged, base, min_key, 0, bins);
    cluster.sync();
    if (rank == 0) {
        const int digit = radix_digits - 1 - threadIdx.x;
        uint32_t count = 0;
        #pragma unroll
        for (int other = 0; other < cluster_ctas; ++other) {
            count += cluster.map_shared_rank(bins, other)[digit];
        }
        uint32_t preceding;
        Scan(scan).ExclusiveSum(count, preceding);
        if (preceding < accuracy_topk && preceding + count >= accuracy_topk) {
            high = digit;
            remaining = accuracy_topk - preceding;
        }
    }
    cluster.sync();
    const uint32_t high_digit = *cluster.map_shared_rank(&high, 0);
    const uint32_t remaining_k = *cluster.map_shared_rank(&remaining, 0);

    count_score_digits<false, part, threads>(staged, base, min_key, high_digit, bins);
    cluster.sync();
    if (rank == 0) {
        const int digit = radix_digits - 1 - threadIdx.x;
        uint32_t count = 0;
        #pragma unroll
        for (int other = 0; other < cluster_ctas; ++other) {
            count += cluster.map_shared_rank(bins, other)[digit];
        }
        uint32_t preceding;
        Scan(scan).ExclusiveSum(count, preceding);
        if (preceding < remaining_k && preceding + count >= remaining_k) {
            const uint32_t raw_cutoff = (high_digit << 8) | digit;
            first_tie = raw_cutoff;
            above_tie = raw_cutoff + 1;
            if constexpr (softcap) {
                // In the pinned eager-cap LUT, the numeric mapping is
                // monotone. Include the whole raw interval for a capped tie.
                if (raw_cutoff != nan_key) {
                    const uint32_t cutoff = capped_key(lut, raw_cutoff);
                    first_tie = equal_range_bound<false>(lut, cutoff, raw_cutoff);
                    above_tie = equal_range_bound<true>(lut, cutoff, raw_cutoff);
                }
            }
        }
    }
    cluster.sync();
    const uint32_t tie_begin = *cluster.map_shared_rank(&first_tie, 0);
    const uint32_t tie_end = *cluster.map_shared_rank(&above_tie, 0);

    uint64_t* above = candidates + rank * accuracy_topk;
    uint64_t* equal = above + cluster_ctas * accuracy_topk;
    if (threadIdx.x < accuracy_topk) {
        above[threadIdx.x] = 0;
        equal[threadIdx.x] = 0;
    }
    __syncthreads();

    static_assert(part < (1 << 16));
    uint32_t accumulated = 0;
    #pragma unroll 1
    for (int i = 0; i < part / (threads * vector_width); ++i) {
        const int vector = threadIdx.x + i * threads;
        const int first = base + vector * vector_width;
        const bool valid = first < fast_vocab;
        const uint4 scores = staged[vector];
        uint32_t count = 0;
        uint8_t group[vector_width];
        #pragma unroll
        for (int j = 0; j < vector_width; ++j) {
            const uint32_t key = topk_score(score_bits(scores, j));
            const bool better = valid && key >= tie_end;
            const bool tied = valid && !better && key >= tie_begin;
            group[j] = better + 2 * tied;
            // Each CTA covers 16,384 entries, so neither half can carry.
            count += better + (static_cast<uint32_t>(tied) << 16);
        }

        uint32_t position, total;
        Scan(scan).ExclusiveSum(count, position, total);
        __syncthreads();
        position += accumulated;
        accumulated += total;
        #pragma unroll
        for (int j = 0; j < vector_width; ++j) {
            if (group[j] != 0) {
                const bool better = group[j] == 1;
                const auto offset = better ? position & 0xffffU : position >> 16;
                if (offset < accuracy_topk) {
                    uint16_t bits = score_bits(scores, j);
                    if constexpr (softcap) bits = lut[bits];
                    auto* destination = better ? above : equal;
                    destination[offset] = (static_cast<uint64_t>(first + j + 1) << 16) | bits;
                }
                position += better ? 1 : 0x10000U;
            }
        }
    }
}

constexpr int merge_topk_threads = 128;

__global__ void assemble_topk_scores(
    const uint64_t* input, uint16_t* scores, int64_t* indices
) {
    using Scan = cub::BlockScan<uint32_t, merge_topk_threads>;
    __shared__ typename Scan::TempStorage scan;
    const auto row = static_cast<int64_t>(blockIdx.x);
    input += row * topk_candidate_slots;
    scores += row * accuracy_topk;
    indices += row * accuracy_topk;
    uint32_t written = 0;
    for (int begin = 0; begin < topk_candidate_slots; begin += merge_topk_threads) {
        const int i = begin + threadIdx.x;
        const uint64_t candidate = i < topk_candidate_slots ? input[i] : 0;
        uint32_t position, total;
        Scan(scan).ExclusiveSum(candidate != 0, position, total);
        __syncthreads();
        const uint32_t output = written + position;
        if (candidate != 0 && output < accuracy_topk) {
            scores[output] = static_cast<uint16_t>(candidate);
            indices[output] = (candidate >> 16) - 1;
        }
        written += total;
        if (written >= accuracy_topk) break;
    }
}
