template <bool cross_entropy, typename scalar_t>
__device__ __forceinline__ void write_selected_gradient(
    const scalar_t* logits, scalar_t* output, int64_t vocab, int64_t label,
    float maximum, float logsum, float scale, float* loss
) {
    for (int64_t col = threadIdx.x; col < vocab; col += threads) {
        const float logp = (static_cast<float>(logits[col]) - maximum) - logsum;
        const float probability = centered_exp(logp);
        const float chosen = static_cast<float>(col == label);
        if constexpr (cross_entropy) {
            if (col == label) *loss = -logp;
            output[col] = static_cast<scalar_t>((probability - chosen) * scale);
        } else {
            output[col] = static_cast<scalar_t>((chosen - probability) * scale);
        }
    }
}

template <typename scalar_t>
__device__ __forceinline__ void write_ignored_gradient(scalar_t* output, int64_t vocab, float maximum) {
    // Native CE backpropagates zero through log-softmax on ignored rows.
    // An undefined softmax still produces NaNs in that backward.
    const float value = isfinite(maximum) ? 0.0f : CUDART_NAN_F;
    for (int64_t col = threadIdx.x; col < vocab; col += threads) {
        output[col] = static_cast<scalar_t>(value);
    }
}

// Each block owns a complete vocabulary row. The entropy moment shares the
// normalization pass and never materializes a vocabulary-sized intermediate.
template <bool consume_ce, bool compute_entropy, typename scalar_t>
__global__ __launch_bounds__(threads) void selected_logprobs_forward_kernel(
    const scalar_t* logits, const int64_t* labels, int64_t vocab, float* scores,
    float* entropy, float* row_stats, const float* scales, scalar_t* output_grad
) {
    const int64_t row = blockIdx.x;
    const int64_t label = labels[row];
    const bool ignored = label == ignore_index;
    if constexpr (!consume_ce && !compute_entropy) {
        if (ignored && row_stats == nullptr) {
            if (threadIdx.x == 0) scores[row] = 0.0f;
            return;
        }
    }
    CUDA_KERNEL_ASSERT(ignored || (label >= 0 && label < vocab));

    const auto* row_logits = logits + row * vocab;
    __shared__ float warp_values[threads / 32];
    float maximum = -CUDART_INF_F;
    for (int64_t col = threadIdx.x; col < vocab; col += threads) {
        maximum = reduce_pair<true, true>(maximum, static_cast<float>(row_logits[col]));
    }
    maximum = block_reduce<true, true>(maximum, warp_values);
    if constexpr (consume_ce || !compute_entropy) {
        if (ignored) {
            if (threadIdx.x == 0) scores[row] = 0.0f;
            if constexpr (consume_ce) {
                write_ignored_gradient(output_grad + row * vocab, vocab, maximum);
            } else if (threadIdx.x == 0) {
                // Backward needs only the maximum for an ignored row.
                row_stats[2 * row] = maximum;
                row_stats[2 * row + 1] = 0.0f;
            }
            return;
        }
    }

    float sum = 0.0f;
    float moment = 0.0f;
    for (int64_t col = threadIdx.x; col < vocab; col += threads) {
        const float centered = static_cast<float>(row_logits[col]) - maximum;
        const float weight = centered_exp(centered);
        sum += weight;
        if constexpr (compute_entropy) {
            // A zero-probability entry contributes zero even for -infinity.
            moment += weight == 0.0f ? 0.0f : weight * centered;
        }
    }
    __shared__ float warp_sums[threads / 32];
    sum = block_reduce<false>(sum, warp_sums);
    const float logsum = logf(sum);
    if constexpr (compute_entropy) {
        __shared__ float warp_moments[threads / 32];
        moment = block_reduce<false>(moment, warp_moments);
        if (threadIdx.x == 0) entropy[row] = logsum - moment / sum;
    }

    if constexpr (consume_ce) {
        write_selected_gradient<true>(
            row_logits, output_grad + row * vocab, vocab, label,
            maximum, logsum, scales[row], scores + row
        );
    } else {
        if (threadIdx.x == 0) {
            scores[row] = ignored ? 0.0f : (static_cast<float>(row_logits[label]) - maximum) - logsum;
            if (row_stats != nullptr) {
                row_stats[2 * row] = maximum;
                row_stats[2 * row + 1] = logsum;
            }
        }
    }
}

template <typename scalar_t>
__global__ __launch_bounds__(threads) void selected_logprobs_backward_kernel(
    const scalar_t* logits, const int64_t* labels, const float* row_stats,
    const float* grad_scores, int64_t vocab, scalar_t* grad_logits
) {
    const int64_t row = blockIdx.x;
    const int64_t label = labels[row];
    auto* row_grad = grad_logits + row * vocab;
    if (label == ignore_index) {
        write_ignored_gradient(row_grad, vocab, row_stats[2 * row]);
        return;
    }
    write_selected_gradient<false>(
        logits + row * vocab, row_grad, vocab, label,
        row_stats[2 * row], row_stats[2 * row + 1], grad_scores[row], nullptr
    );
}

void check_selected_logprobs_inputs(const at::Tensor& logits, const at::Tensor& labels, bool consume_ce) {
    TORCH_CHECK(logits.is_cuda() && logits.is_contiguous() &&
        (logits.dim() == 3 || (consume_ce && logits.dim() == 4)) &&
        (logits.scalar_type() == at::kFloat || (!consume_ce && logits.scalar_type() == at::kBFloat16)),
        "CUDA selected logprobs and consuming CE require contiguous local logits with a supported shape and dtype");
    TORCH_CHECK(labels.device() == logits.device() && labels.scalar_type() == at::kLong &&
        labels.is_contiguous() && labels.sizes() == logits.sizes().slice(0, logits.dim() - 1),
        "CUDA selected logprobs and consuming CE require matching contiguous int64 token labels");
    TORCH_CHECK(logits.size(-1) > 0 && ce_head_count(logits) > 0 && labels.numel() <= INT_MAX,
        "CUDA selected logprobs and consuming CE require a nonempty vocabulary and head axis and a valid grid size");
    TORCH_CHECK(at::cuda::getDeviceProperties(logits.get_device())->major >= 9,
        "CUDA selected logprobs and consuming CE require compute capability 9.0 or higher");
}

template <typename scalar_t>
void launch_selected_logprobs(
    const at::Tensor& logits, const at::Tensor& labels, at::Tensor& scores,
    OptionalTensor& entropy, OptionalTensor& row_stats, cudaStream_t stream
) {
    const auto kernel = entropy ? selected_logprobs_forward_kernel<false, true, scalar_t>
                                : selected_logprobs_forward_kernel<false, false, scalar_t>;
    kernel<<<labels.numel(), threads, 0, stream>>>(
        logits.data_ptr<scalar_t>(), labels.data_ptr<int64_t>(), logits.size(-1),
        scores.data_ptr<float>(), entropy ? entropy->data_ptr<float>() : nullptr,
        row_stats ? row_stats->data_ptr<float>() : nullptr, nullptr, nullptr
    );
}

std::tuple<at::Tensor, OptionalTensor, OptionalTensor> cuda_selected_logprobs_forward(
    const at::Tensor& logits, const at::Tensor& labels, bool compute_entropy, bool save_stats
) {
    check_selected_logprobs_inputs(logits, labels, false);
    const c10::cuda::CUDAGuard guard(logits.device());
    const auto options = logits.options().dtype(at::kFloat);
    auto scores = at::empty(labels.sizes(), options);
    OptionalTensor entropy, row_stats;
    if (compute_entropy) entropy = at::empty(labels.sizes(), options);
    if (save_stats) row_stats = at::empty({labels.numel(), 2}, options);
    if (labels.numel() > 0) {
        const auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
        if (logits.scalar_type() == at::kFloat) {
            launch_selected_logprobs<float>(logits, labels, scores, entropy, row_stats, stream);
        } else {
            launch_selected_logprobs<c10::BFloat16>(logits, labels, scores, entropy, row_stats, stream);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {scores, entropy, row_stats};
}

at::Tensor cuda_selected_logprobs_backward(
    const at::Tensor& logits, const at::Tensor& labels, const at::Tensor& row_stats,
    const at::Tensor& grad_scores
) {
    check_selected_logprobs_inputs(logits, labels, false);
    TORCH_CHECK(row_stats.device() == logits.device() && row_stats.scalar_type() == at::kFloat &&
        row_stats.is_contiguous() && row_stats.dim() == 2 &&
        row_stats.size(0) == labels.numel() && row_stats.size(1) == 2,
        "CUDA selected logprobs backward requires contiguous FP32 normalization statistics");
    TORCH_CHECK(grad_scores.device() == logits.device() && grad_scores.scalar_type() == at::kFloat &&
        grad_scores.is_contiguous() && grad_scores.sizes() == labels.sizes(),
        "CUDA selected logprobs backward requires a matching contiguous FP32 upstream gradient");
    const c10::cuda::CUDAGuard guard(logits.device());
    auto grad_logits = at::empty_like(logits);
    if (labels.numel() == 0) return grad_logits;

    const auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    if (logits.scalar_type() == at::kFloat) {
        selected_logprobs_backward_kernel<float><<<labels.numel(), threads, 0, stream>>>(
            logits.data_ptr<float>(), labels.data_ptr<int64_t>(), row_stats.data_ptr<float>(),
            grad_scores.data_ptr<float>(), logits.size(-1), grad_logits.data_ptr<float>()
        );
    } else {
        selected_logprobs_backward_kernel<c10::BFloat16><<<labels.numel(), threads, 0, stream>>>(
            logits.data_ptr<c10::BFloat16>(), labels.data_ptr<int64_t>(), row_stats.data_ptr<float>(),
            grad_scores.data_ptr<float>(), logits.size(-1), grad_logits.data_ptr<c10::BFloat16>()
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_logits;
}

at::Tensor cuda_ce_consume_fp32(
    const at::Tensor& logits, const at::Tensor& labels, const at::Tensor& scales
) {
    check_selected_logprobs_inputs(logits, labels, true);
    TORCH_CHECK(!logits.requires_grad(), "CUDA FP32 CE expects detached logits storage");
    TORCH_CHECK(scales.device() == logits.device() && scales.scalar_type() == at::kFloat &&
        scales.is_contiguous() && scales.sizes() == labels.sizes() && !scales.requires_grad(),
        "CUDA FP32 CE expects matching contiguous FP32 per-token gradient scales");
    const c10::cuda::CUDAGuard guard(logits.device());
    auto scores = at::empty(labels.sizes(), logits.options());
    if (labels.numel() == 0) return scores;

    const auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    auto* storage = logits.data_ptr<float>();
    selected_logprobs_forward_kernel<true, false, float><<<labels.numel(), threads, 0, stream>>>(
        storage, labels.data_ptr<int64_t>(), logits.size(-1), scores.data_ptr<float>(),
        nullptr, nullptr, scales.data_ptr<float>(), storage
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (!logits.is_inference()) logits.unsafeGetTensorImpl()->bump_version();
    return scores;
}
