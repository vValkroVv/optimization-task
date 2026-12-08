#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cooperative_groups.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <limits>
#include <math_constants.h>
#include <optional>
#include <tuple>
#include <type_traits>

namespace {

namespace cg = cooperative_groups;

constexpr int vector_width = 8;
constexpr int cluster_ctas = 8;
constexpr int threads = 256;
constexpr int64_t ignore_index = -100;

__device__ __forceinline__ float token_scale(
    const float* scales, int64_t row, int64_t legacy_row_width
) {
    return scales[legacy_row_width == 0 ? row : row / legacy_row_width];
}

__device__ __forceinline__ float centered_exp(float input) {
    float output;
    const float base2 = input * 0x1.715476p+0f;
    asm("ex2.approx.f32 %0, %1;" : "=f"(output) : "f"(base2));
    return output;
}

__device__ __forceinline__ float unpack(unsigned int pair, int index) {
    return __uint_as_float(index == 0 ? pair << 16 : pair & 0xffff0000U);
}

__device__ __forceinline__ unsigned int pack(float low, float high) {
    unsigned int pair;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(high), "f"(low));
    return pair;
}

#include "_cuda_ce_modelling_stats.cuh"
#include "_cuda_ce_ordered.cuh"

template <bool maximum, bool propagate_nan = false>
__device__ __forceinline__ float reduce_pair(float left, float right) {
    if constexpr (maximum && propagate_nan) {
        float result;
        asm("max.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(left), "f"(right));
        return result;
    }
    if constexpr (maximum) return fmaxf(left, right);
    return left + right;
}

template <bool maximum, bool propagate_nan = false>
__device__ __forceinline__ float block_reduce(float value, float* warp_values) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    #pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        value = reduce_pair<maximum, propagate_nan>(value, __shfl_xor_sync(0xffffffff, value, step));
    }
    if (lane == 0) warp_values[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < threads / 32 ? warp_values[lane] : (maximum ? -CUDART_INF_F : 0.0f);
        #pragma unroll
        for (int step = threads / 64; step > 0; step /= 2) {
            value = reduce_pair<maximum, propagate_nan>(value, __shfl_xor_sync(0xffffffff, value, step));
        }
        if (lane == 0) warp_values[0] = value;
    }
    __syncthreads();
    return warp_values[0];
}

template <bool softcap, bool reciprocal>
__device__ __forceinline__ float transform_logit(
    __nv_bfloat16 logit, float cap, float inv_cap
) {
    const float value = __bfloat162float(logit);
    if constexpr (softcap) {
        const float tangent = tanhf(divide_by_cap<reciprocal>(value, cap, inv_cap));
        return __bfloat162float(__float2bfloat16_rn(cap * tangent));
    }
    return value;
}

// One block processes an arbitrary-width token row in coalesced stripes. The
// three passes need no vocabulary-sized scratch or aligned vector loads.
template <bool softcap, bool reciprocal, bool save_dy>
__global__ __launch_bounds__(threads) void generic_cross_entropy(
    __nv_bfloat16* logits, const int64_t* target, float* loss, const float* scales,
    int64_t legacy_row_width, int64_t vocab, float cap, float inv_cap, __nv_bfloat16* public_gradient
) {
    const int64_t row = blockIdx.x;
    auto* row_logits = logits + row * vocab;
    const int64_t label = target[row];
    __shared__ float warp_maxima[threads / 32], warp_sums[threads / 32];
    if (label == ignore_index) {
        float maximum = -CUDART_INF_F;
        for (int64_t col = threadIdx.x; col < vocab; col += threads) {
            maximum = reduce_pair<true, true>(maximum, __bfloat162float(row_logits[col]));
        }
        maximum = block_reduce<true, true>(maximum, warp_maxima);
        const auto output = __float2bfloat16_rn(ignored_ce_gradient<softcap, reciprocal>(maximum, cap, inv_cap));
        for (int64_t col = threadIdx.x; col < vocab; col += threads) {
            row_logits[col] = output;
            if constexpr (save_dy) public_gradient[row * vocab + col] = output;
        }
        if (threadIdx.x == 0) loss[row] = 0.0f;
        return;
    }
    CUDA_KERNEL_ASSERT(label >= 0 && label < vocab);

    float maximum = -CUDART_INF_F;
    for (int64_t col = threadIdx.x; col < vocab; col += threads) {
        const float value = transform_logit<softcap, reciprocal>(row_logits[col], cap, inv_cap);
        maximum = fmaxf(maximum, value);
    }
    maximum = block_reduce<true>(maximum, warp_maxima);

    float sum = 0.0f;
    for (int64_t col = threadIdx.x; col < vocab; col += threads) {
        const float value = transform_logit<softcap, reciprocal>(row_logits[col], cap, inv_cap);
        sum += centered_exp(value - maximum);
    }
    const float logsum = logf(block_reduce<false>(sum, warp_sums));
    const float scale = token_scale(scales, row, legacy_row_width);
    for (int64_t col = threadIdx.x; col < vocab; col += threads) {
        float value = __bfloat162float(row_logits[col]);
        float tangent;
        if constexpr (softcap) {
            tangent = tanhf(divide_by_cap<reciprocal>(value, cap, inv_cap));
            value = __bfloat162float(__float2bfloat16_rn(cap * tangent));
        }
        const bool chosen = col == label;
        const float log_probability = (value - maximum) - logsum;
        if (chosen) loss[row] = -log_probability;
        const float grad = (centered_exp(log_probability) - static_cast<float>(chosen)) * scale;
        auto output = __float2bfloat16_rn(grad);
        if constexpr (save_dy) public_gradient[row * vocab + col] = output;
        if constexpr (softcap) {
            output = __float2bfloat16_rn(
                softcap_backward<reciprocal>(__bfloat162float(output), tangent, cap, inv_cap)
            );
        }
        row_logits[col] = output;
    }
}

template <typename Launch>
auto dispatch_softcap(double softcap, Launch launch) {
    if (softcap == 0.0) return launch(std::false_type{}, std::false_type{}, 0.0f);
    // Eager divides by a scalar using its FP32 reciprocal. Use strict
    // division for extreme caps when that reciprocal is outside the normal range.
    const double inv_cap = 1.0 / softcap;
    if (inv_cap >= std::numeric_limits<float>::min() &&
        inv_cap <= std::numeric_limits<float>::max()) {
        return launch(std::true_type{}, std::true_type{}, static_cast<float>(inv_cap));
    }
    return launch(std::true_type{}, std::false_type{}, 0.0f);
}

int64_t ce_head_count(const at::Tensor& logits) {
    return logits.dim() == 4 ? logits.size(2) : 1;
}

int64_t check_ce_targets(
    const at::Tensor& logits, const at::Tensor& labels, const at::Tensor& scales
) {
    const auto token_shape = logits.sizes().slice(0, logits.dim() - 1);
    TORCH_CHECK(labels.device() == logits.device() && labels.scalar_type() == at::kLong &&
        labels.sizes() == token_shape && labels.is_contiguous(),
        "CUDA CE expects contiguous int64 labels matching the logits token layout");
    const bool legacy_scales = labels.dim() == 2 && scales.dim() == 1 &&
        scales.size(0) == labels.size(0);
    TORCH_CHECK(scales.device() == logits.device() && scales.scalar_type() == at::kFloat &&
        (scales.sizes() == token_shape || legacy_scales) && scales.is_contiguous() &&
        !scales.requires_grad(), "CUDA CE expects detached contiguous FP32 gradient scales "
        "matching the labels or legacy per-batch-row scales");
    return legacy_scales ? labels.size(1) : 0;
}

#include "_cuda_ce_sharded.cuh"

struct CEChunk {
    __nv_bfloat16* logits;
    const int64_t* labels;
    float* losses;
    const float* scales;
    double softcap;
    int64_t rows, tokens, heads, vocab, legacy_row_width;
    cudaStream_t stream;

    bool supports_ordered() const {
        return vocab == fast_vocab && rows <= INT_MAX / cluster_ctas &&
            reinterpret_cast<std::uintptr_t>(logits) % alignof(uint4) == 0;
    }

    template <bool topk, bool output_stats = false, bool grad_stats = false, bool save_dy = false>
    bool launch_ordered(
        const uint16_t* lut = nullptr, uint64_t* candidates = nullptr,
        int64_t capture_tokens = 0, CEStats observation = {},
        __nv_bfloat16* public_gradient = nullptr
    ) const {
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim = {cluster_ctas, 1, 1};
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(rows * cluster_ctas);
        config.blockDim = dim3(threads);
        config.dynamicSmemBytes = padded_vocab * sizeof(__nv_bfloat16) / cluster_ctas;
        config.dynamicSmemBytes += (output_stats + grad_stats) * stats_cache_bins * sizeof(uint32_t);
        config.stream = stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        const auto status = dispatch_softcap(softcap, [&](auto capped, auto use_reciprocal, float inverse) {
            constexpr bool cap = decltype(capped)::value;
            constexpr bool reciprocal = decltype(use_reciprocal)::value;
            if constexpr (topk && cap && !reciprocal) {
                // Validation restricts fused top-k to caps 0 and 30.
                return cudaErrorInvalidValue;
            } else {
                const auto kernel = ordered_cross_entropy<
                    cluster_ctas, threads, cap, reciprocal, topk, output_stats, grad_stats, save_dy && cap
                >;
                return cudaLaunchKernelEx(
                    &config, kernel, logits, labels, losses, scales, legacy_row_width,
                    static_cast<float>(softcap), inverse,
                    lut, candidates, capture_tokens * heads, heads, observation, public_gradient
                );
            }
        });
        if (status == cudaSuccess) return true;
        // A GPU partition may decline the eight-SM cluster.
        if (status != cudaErrorInvalidClusterSize) C10_CUDA_CHECK(status);
        cudaGetLastError();
        return false;
    }

    template <bool topk>
    bool launch_observed_ordered(
        bool output_stats, bool grad_stats, const uint16_t* lut,
        uint64_t* candidates, int64_t capture_tokens, CEStats observation
    ) const {
        if (output_stats && grad_stats) {
            return launch_ordered<topk, true, true>(lut, candidates, capture_tokens, observation);
        }
        if (output_stats) {
            return launch_ordered<topk, true, false>(lut, candidates, capture_tokens, observation);
        }
        if (grad_stats) {
            return launch_ordered<topk, false, true>(lut, candidates, capture_tokens, observation);
        }
        return launch_ordered<topk>(lut, candidates, capture_tokens);
    }

    template <bool save_dy = false>
    void launch_generic(__nv_bfloat16* public_gradient = nullptr) const {
        dispatch_softcap(softcap, [&](auto capped, auto use_reciprocal, float inverse) {
            constexpr bool cap = decltype(capped)::value;
            constexpr bool reciprocal = decltype(use_reciprocal)::value;
            generic_cross_entropy<cap, reciprocal, save_dy && cap><<<rows, threads, 0, stream>>>(
                logits, labels, losses, scales, legacy_row_width, vocab,
                static_cast<float>(softcap), inverse, public_gradient
            );
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

using OptionalTensor = std::optional<at::Tensor>;

#include "_cuda_ce_selected.cuh"

template <bool observed>
std::tuple<OptionalTensor, OptionalTensor, OptionalTensor> cuda_ce_consume_impl(
    const at::Tensor& logits, const at::Tensor& labels, const at::Tensor& gradient_scales,
    double softcap, int64_t main_rows = 0, bool output_stats = false, bool grad_stats = false,
    const OptionalTensor& softcap_lut = std::nullopt, bool raw_stats = false
) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kBFloat16 &&
        (logits.dim() == 3 || logits.dim() == 4) && logits.is_contiguous() &&
        !logits.requires_grad(), "CUDA CE expects detached contiguous CUDA BF16 logits "
        "[batch, tokens, (heads), vocab]");
    const auto legacy_row_width = check_ce_targets(logits, labels, gradient_scales);
    TORCH_CHECK(logits.size(-1) > 0 && ce_head_count(logits) > 0 && labels.numel() <= INT_MAX,
        "CUDA CE requires a nonempty vocabulary and head axis and a token count within the CUDA grid limit");
    const float cap = static_cast<float>(softcap);
    TORCH_CHECK(softcap >= 0.0 && std::isfinite(cap) && (softcap == 0.0 || cap > 0.0f),
        "CUDA CE softcap must be zero or a finite positive FP32 value");

    const c10::cuda::CUDAGuard guard(logits.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(logits.get_device())->major >= 9,
        "CUDA CE requires compute capability 9.0 or higher");
    auto losses = at::empty(labels.sizes(), logits.options().dtype(at::kFloat));
    if (labels.numel() == 0) return {losses, std::nullopt, std::nullopt};

    const CEChunk chunk{
        reinterpret_cast<__nv_bfloat16*>(logits.data_ptr<c10::BFloat16>()),
        labels.data_ptr<int64_t>(), losses.data_ptr<float>(), gradient_scales.data_ptr<float>(),
        softcap, labels.numel(), labels.size(1), ce_head_count(logits), logits.size(-1),
        legacy_row_width,
        c10::cuda::getCurrentCUDAStream(logits.get_device()).stream()
    };
    const bool ordered = chunk.supports_ordered();
    const auto bump_version = [&] {
        // data_ptr writes must update the version shared by aliases.
        if (!logits.is_inference()) logits.unsafeGetTensorImpl()->bump_version();
    };
    OptionalTensor ids, values;
    if constexpr (!observed) {
        if (!ordered || !chunk.launch_ordered<false>()) chunk.launch_generic();
        bump_version();
    } else {
        const int num_stats = output_stats + grad_stats;
        const int64_t parts = (chunk.vocab - 1) / stats_values_per_part + 1;
        TORCH_CHECK(num_stats == 0 || chunk.rows * parts <= INT_MAX, "Modelling statistics exceed the CUDA grid limit");
        TORCH_CHECK(main_rows >= 0 && main_rows <= labels.size(0), "Invalid main row count");
        TORCH_CHECK(num_stats > 0 || main_rows > 0, "CUDA CE observation requires top-k or statistics");
        TORCH_CHECK(main_rows == 0 || (chunk.vocab == fast_vocab && (softcap == 0.0 || softcap == 30.0)),
            "Fused CUDA top-k requires the tuned vocabulary and softcap");
        const uint16_t* lut = nullptr;
        if (softcap > 0 && (main_rows > 0 || output_stats)) {
            TORCH_CHECK(softcap_lut && softcap_lut->device() == logits.device() &&
                softcap_lut->scalar_type() == at::kBFloat16 && softcap_lut->is_contiguous() &&
                softcap_lut->numel() == 65536, "CUDA CE requires the eager BF16 softcap lookup table");
            lut = reinterpret_cast<const uint16_t*>(softcap_lut->data_ptr<c10::BFloat16>());
        }

        bool launched = false;
        if (ordered) {
            std::optional<ModellingStatsScratch> scratch;
            CEStats observation{};
            if (num_stats > 0) {
                scratch.emplace(logits, num_stats, chunk.rows, cluster_ctas);
                observation = scratch->ce_observation(output_stats, grad_stats);
            }
            if (main_rows > 0) {
                const int64_t capture_tokens = main_rows * chunk.tokens;
                auto workspace = at::empty(
                    {capture_tokens, topk_candidate_slots}, logits.options().dtype(at::kLong)
                );
                auto* candidates = reinterpret_cast<uint64_t*>(workspace.data_ptr<int64_t>());
                launched = chunk.launch_observed_ordered<true>(
                    output_stats, grad_stats, lut, candidates, capture_tokens, observation
                );
                if (launched) {
                    bump_version();
                    auto scores = at::empty({capture_tokens, accuracy_topk}, logits.options());
                    auto indices = at::empty(scores.sizes(), logits.options().dtype(at::kLong));
                    assemble_topk_scores<<<capture_tokens, merge_topk_threads, 0, chunk.stream>>>(
                        candidates, reinterpret_cast<uint16_t*>(scores.data_ptr<c10::BFloat16>()),
                        indices.data_ptr<int64_t>()
                    );
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    // ATen top-k also finishes with the unstable CUDA width-20 sort.
                    const auto sorted = at::sort(scores, std::optional<bool>(false), -1, true);
                    ids = indices.gather(-1, std::get<1>(sorted)).view({main_rows, chunk.tokens, accuracy_topk});
                }
            } else {
                launched = chunk.launch_observed_ordered<false>(
                    output_stats, grad_stats, lut, nullptr, 0, observation
                );
                if (launched) bump_version();
            }
            if (launched && scratch) values = scratch->finish(chunk.stream, chunk.vocab, raw_stats);
        }
        // Native top-k needs the original storage, so let Python select it first.
        if (!launched && main_rows > 0) return {};
        if (!launched) {
            ModellingStatsScratch scratch(logits, num_stats, chunk.rows, parts);
            if (output_stats) scratch.collect(chunk.stream, 0, logits, lut);
            // Capture the same CE gradient before the VJP. At cap zero the
            // consumed allocation already holds it.
            OptionalTensor dy;
            if (grad_stats && cap > 0.0f) {
                dy = at::empty_like(logits);
                auto* dy_data = reinterpret_cast<__nv_bfloat16*>(dy->data_ptr<c10::BFloat16>());
                if (!ordered ||
                    !chunk.launch_ordered<false, false, false, true>(nullptr, nullptr, 0, {}, dy_data)) {
                    chunk.launch_generic<true>(dy_data);
                }
            } else if (!ordered || !chunk.launch_ordered<false>()) {
                chunk.launch_generic();
            }
            bump_version();
            if (grad_stats) scratch.collect(chunk.stream, static_cast<int>(output_stats), dy ? *dy : logits);
            values = scratch.finish(chunk.stream, chunk.vocab, raw_stats);
        }
    }
    return {losses, ids, values};
}

at::Tensor cuda_ce_consume(
    const at::Tensor& logits, const at::Tensor& labels, const at::Tensor& gradient_scales,
    double softcap
) {
    return *std::get<0>(cuda_ce_consume_impl<false>(logits, labels, gradient_scales, softcap));
}

std::tuple<OptionalTensor, OptionalTensor, OptionalTensor> cuda_ce_consume_observed(
    const at::Tensor& logits, const at::Tensor& labels, const at::Tensor& gradient_scales,
    double softcap, int64_t main_rows, bool output_stats, bool grad_stats,
    const OptionalTensor& softcap_lut, bool raw_stats
) {
    return cuda_ce_consume_impl<true>(
        logits, labels, gradient_scales, softcap, main_rows, output_stats, grad_stats, softcap_lut,
        raw_stats
    );
}

at::Tensor bf16_modelling_stats(const at::Tensor& tensor, bool raw_stats) {
    TORCH_CHECK(tensor.is_cuda() && tensor.scalar_type() == at::kBFloat16 &&
        tensor.is_contiguous() && tensor.dim() > 0 && tensor.numel() > 0,
        "Modelling statistics require a nonempty contiguous CUDA BF16 tensor with a row axis");
    const int64_t width = tensor.size(-1);
    const int64_t rows = tensor.numel() / width;
    const int64_t parts = (width - 1) / stats_values_per_part + 1;
    TORCH_CHECK(rows * parts <= INT_MAX, "Modelling statistics exceed the CUDA grid limit");
    const c10::cuda::CUDAGuard guard(tensor.device());
    const auto* properties = at::cuda::getDeviceProperties(tensor.get_device());
    TORCH_CHECK(properties->major == 9 && properties->minor == 0,
        "Modelling statistics require compute capability 9.0");
    const auto stream = c10::cuda::getCurrentCUDAStream(tensor.get_device()).stream();
    ModellingStatsScratch scratch(tensor, 1, rows, parts);
    scratch.collect(stream, 0, tensor);
    return scratch.finish(stream, width, raw_stats).select(0, 0);
}

} // namespace

TORCH_LIBRARY_FRAGMENT(torchtitan, m) {
    m.def("cuda_ce_consume(Tensor(a!) logits, Tensor labels, Tensor gradient_scales, "
          "float cap) -> Tensor");
    m.def("cuda_ce_consume_observed(Tensor(a!) logits, Tensor labels, Tensor gradient_scales, "
          "float cap, int main_rows, bool output_stats, bool grad_stats, Tensor? softcap_lut, "
          "bool raw_stats=False) "
          "-> (Tensor?, Tensor?, Tensor?)");
    m.def("cuda_ce_tp_row_stat(Tensor logits, Tensor? maxima, float cap, int head=0) -> Tensor");
    m.def("cuda_ce_tp_consume(Tensor(a!) logits, Tensor labels, Tensor gradient_scales, "
          "Tensor maxima, Tensor sumexp, float cap, int vocab_start, int global_vocab, int head=0) -> Tensor");
    m.def("bf16_modelling_stats(Tensor tensor, bool raw_stats=False) -> Tensor");
    m.def("cuda_selected_logprobs_forward(Tensor logits, Tensor labels, bool compute_entropy, "
          "bool save_stats) -> (Tensor, Tensor?, Tensor?)");
    m.def("cuda_selected_logprobs_backward(Tensor logits, Tensor labels, Tensor row_stats, "
          "Tensor grad_scores) -> Tensor");
    m.def("cuda_ce_consume_fp32(Tensor(a!) logits, Tensor labels, Tensor gradient_scales) -> Tensor");
}

TORCH_LIBRARY_IMPL(torchtitan, CUDA, m) {
    m.impl("cuda_ce_consume", &cuda_ce_consume);
    m.impl("cuda_ce_consume_observed", &cuda_ce_consume_observed);
    m.impl("cuda_ce_tp_row_stat", &cuda_ce_tp_row_stat);
    m.impl("cuda_ce_tp_consume", &cuda_ce_tp_consume);
    m.impl("bf16_modelling_stats", &bf16_modelling_stats);
    m.impl("cuda_selected_logprobs_forward", &cuda_selected_logprobs_forward);
    m.impl("cuda_selected_logprobs_backward", &cuda_selected_logprobs_backward);
    m.impl("cuda_ce_consume_fp32", &cuda_ce_consume_fp32);
}
