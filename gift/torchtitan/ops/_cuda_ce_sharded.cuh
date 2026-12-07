#pragma once

template <bool maximum, bool softcap, bool reciprocal>
__global__ __launch_bounds__(threads) void sharded_row_stat(
    const __nv_bfloat16* logits, const float* maxima, float* stats,
    int64_t vocab, float cap, float inv_cap
) {
    const int64_t row = blockIdx.x;
    const auto* row_logits = logits + row * vocab;
    const float global_max = maximum ? 0.0f : maxima[row];
    float partial = maximum ? -CUDART_INF_F : 0.0f;
    for (int64_t col = threadIdx.x; col < vocab; col += threads) {
        if constexpr (maximum) {
            // The increasing softcap preserves the maximum under BF16 rounding.
            partial = reduce_pair<true, true>(partial, __bfloat162float(row_logits[col]));
        } else {
            const float value = transform_logit<softcap, reciprocal>(row_logits[col], cap, inv_cap);
            partial += centered_exp(value - global_max);
        }
    }
    __shared__ float warp_values[threads / 32];
    const float stat = block_reduce<maximum, maximum>(partial, warp_values);
    if (threadIdx.x == 0) {
        if constexpr (maximum && softcap) {
            stats[row] = transform_logit<true, reciprocal>(__float2bfloat16_rn(stat), cap, inv_cap);
        } else {
            stats[row] = stat;
        }
    }
}

template <bool softcap, bool reciprocal>
__global__ __launch_bounds__(threads) void sharded_cross_entropy(
    __nv_bfloat16* logits, const int64_t* labels, const float* scales,
    const float* maxima, const float* sumexp, float* losses,
    int64_t tokens, int64_t vocab, int64_t vocab_start, int64_t global_vocab,
    float cap, float inv_cap
) {
    const int64_t row = blockIdx.x;
    auto* row_logits = logits + row * vocab;
    const int64_t label = labels[row];
    if (label == ignore_index) {
        if (threadIdx.x == 0) losses[row] = 0.0f;
        // The global sum also carries NaNs from shards whose maxima were
        // overwritten by the MAX collective.
        const float denominator = sumexp[row];
        const bool valid = isfinite(maxima[row]) && isfinite(denominator) && denominator > 0.0f;
        const auto gradient = __float2bfloat16_rn(valid ? 0.0f : CUDART_NAN_F);
        for (int64_t col = threadIdx.x; col < vocab; col += threads) {
            row_logits[col] = gradient;
        }
        return;
    }
    CUDA_KERNEL_ASSERT(label >= 0 && label < global_vocab);
    const int64_t local_label = label - vocab_start;
    // Exactly one shard contributes the target's negative log-probability.
    if (threadIdx.x == 0 && (local_label < 0 || local_label >= vocab)) losses[row] = 0.0f;
    const float maximum = maxima[row];
    const float logsum = logf(sumexp[row]);
    const float scale = scales[row / tokens];
    for (int64_t col = threadIdx.x; col < vocab; col += threads) {
        float value = __bfloat162float(row_logits[col]);
        float tangent;
        if constexpr (softcap) {
            tangent = tanhf(divide_by_cap<reciprocal>(value, cap, inv_cap));
            value = __bfloat162float(__float2bfloat16_rn(cap * tangent));
        }
        const bool chosen = col == local_label;
        const float log_probability = (value - maximum) - logsum;
        if (chosen) losses[row] = -log_probability;
        const float grad = (centered_exp(log_probability) - static_cast<float>(chosen)) * scale;
        auto output = __float2bfloat16_rn(grad);
        if constexpr (softcap) {
            output = __float2bfloat16_rn(
                softcap_backward<reciprocal>(__bfloat162float(output), tangent, cap, inv_cap)
            );
        }
        row_logits[col] = output;
    }
}

int64_t sharded_ce_rows(const at::Tensor& logits, double softcap) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kBFloat16 &&
        logits.dim() == 3 && logits.size(2) > 0 && logits.is_contiguous() &&
        !logits.requires_grad(), "TP CUDA CE expects detached contiguous CUDA BF16 logits "
        "[batch, tokens, local_vocab] with a nonempty vocabulary shard");
    const int64_t rows = logits.numel() / logits.size(2);
    TORCH_CHECK(rows <= INT_MAX, "TP CUDA CE token count exceeds the CUDA grid limit");
    const float cap = static_cast<float>(softcap);
    TORCH_CHECK(softcap >= 0.0 && std::isfinite(cap) && (softcap == 0.0 || cap > 0.0f),
        "TP CUDA CE softcap must be zero or a finite positive FP32 value");
    TORCH_CHECK(at::cuda::getDeviceProperties(logits.get_device())->major >= 9,
        "TP CUDA CE requires compute capability 9.0 or higher");
    return rows;
}

void check_sharded_ce_stat(const at::Tensor& stat, const at::Tensor& logits, int64_t rows) {
    TORCH_CHECK(stat.device() == logits.device() && stat.scalar_type() == at::kFloat &&
        stat.dim() == 2 && stat.size(0) == rows && stat.size(1) == 1 && stat.is_contiguous(),
        "TP CUDA CE row statistics must be contiguous FP32 [batch * tokens, 1]");
}

at::Tensor cuda_ce_tp_row_stat(
    const at::Tensor& logits, const std::optional<at::Tensor>& maxima, double softcap
) {
    const int64_t rows = sharded_ce_rows(logits, softcap);
    if (maxima) check_sharded_ce_stat(*maxima, logits, rows);
    const c10::cuda::CUDAGuard guard(logits.device());
    auto stats = at::empty({rows, 1}, logits.options().dtype(at::kFloat));
    if (rows == 0) return stats;
    const auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    const auto* data = reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<c10::BFloat16>());
    auto* output = stats.data_ptr<float>();
    const int64_t vocab = logits.size(2);
    const float cap = static_cast<float>(softcap);
    dispatch_softcap(softcap, [&](auto capped, auto use_reciprocal, float inverse) {
        constexpr bool use_cap = decltype(capped)::value;
        constexpr bool reciprocal = decltype(use_reciprocal)::value;
        if (maxima) {
            sharded_row_stat<false, use_cap, reciprocal><<<rows, threads, 0, stream>>>(
                data, maxima->data_ptr<float>(), output, vocab, cap, inverse
            );
        } else {
            sharded_row_stat<true, use_cap, reciprocal><<<rows, threads, 0, stream>>>(
                data, nullptr, output, vocab, cap, inverse
            );
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return stats;
}

at::Tensor cuda_ce_tp_consume(
    const at::Tensor& logits, const at::Tensor& labels, const at::Tensor& scales,
    const at::Tensor& maxima, const at::Tensor& sumexp, double softcap,
    int64_t vocab_start, int64_t global_vocab
) {
    const int64_t rows = sharded_ce_rows(logits, softcap);
    const int64_t vocab = logits.size(2);
    TORCH_CHECK(labels.device() == logits.device() && labels.scalar_type() == at::kLong &&
        labels.dim() == 2 && labels.size(0) == logits.size(0) && labels.size(1) == logits.size(1) &&
        labels.is_contiguous(), "TP CUDA CE expects contiguous int64 labels [batch, tokens]");
    TORCH_CHECK(scales.device() == logits.device() && scales.scalar_type() == at::kFloat &&
        scales.dim() == 1 && scales.size(0) == logits.size(0) && scales.is_contiguous() &&
        !scales.requires_grad(), "TP CUDA CE expects one detached FP32 gradient scale per batch row");
    TORCH_CHECK(global_vocab >= vocab && vocab_start >= 0 && vocab_start <= global_vocab - vocab,
        "TP CUDA CE vocabulary shard lies outside the global vocabulary");
    check_sharded_ce_stat(maxima, logits, rows);
    check_sharded_ce_stat(sumexp, logits, rows);
    const c10::cuda::CUDAGuard guard(logits.device());
    auto losses = at::empty({rows, 1}, logits.options().dtype(at::kFloat));
    if (rows == 0) return losses;
    const auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    auto* data = reinterpret_cast<__nv_bfloat16*>(logits.data_ptr<c10::BFloat16>());
    dispatch_softcap(softcap, [&](auto capped, auto use_reciprocal, float inverse) {
        constexpr bool use_cap = decltype(capped)::value;
        constexpr bool reciprocal = decltype(use_reciprocal)::value;
        sharded_cross_entropy<use_cap, reciprocal><<<rows, threads, 0, stream>>>(
            data, labels.data_ptr<int64_t>(), scales.data_ptr<float>(),
            maxima.data_ptr<float>(), sumexp.data_ptr<float>(), losses.data_ptr<float>(),
            labels.size(1), vocab, vocab_start, global_vocab, static_cast<float>(softcap), inverse
        );
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // The local shard and its aliases share the version counter.
    if (!logits.is_inference()) logits.unsafeGetTensorImpl()->bump_version();
    return losses;
}
