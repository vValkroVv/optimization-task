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
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <limits>
#include <math_constants.h>

namespace {

namespace cg = cooperative_groups;

constexpr int vector_width = 8;
constexpr int cluster_ctas = 8;
constexpr int threads = 256;
constexpr int64_t ignore_index = -100;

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

#include "_cuda_ce_ordered.cuh"

template <bool maximum>
__device__ __forceinline__ float reduce_pair(float left, float right) {
    if constexpr (maximum) return fmaxf(left, right);
    return left + right;
}

template <bool maximum>
__device__ __forceinline__ float block_reduce(float value, float* warp_values) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    #pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        value = reduce_pair<maximum>(value, __shfl_xor_sync(0xffffffff, value, step));
    }
    if (lane == 0) warp_values[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < threads / 32 ? warp_values[lane] : (maximum ? -CUDART_INF_F : 0.0f);
        #pragma unroll
        for (int step = threads / 64; step > 0; step /= 2) {
            value = reduce_pair<maximum>(value, __shfl_xor_sync(0xffffffff, value, step));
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
template <bool softcap, bool reciprocal>
__global__ __launch_bounds__(threads) void generic_cross_entropy(
    __nv_bfloat16* logits, const int64_t* target, float* loss, const float* scales,
    int64_t chunk_tokens, int64_t vocab, float cap, float inv_cap
) {
    const int64_t row = blockIdx.x;
    auto* row_logits = logits + row * vocab;
    const int64_t label = target[row];
    if (label == ignore_index) {
        for (int64_t col = threadIdx.x; col < vocab; col += threads) {
            row_logits[col] = __float2bfloat16_rn(0.0f);
        }
        if (threadIdx.x == 0) loss[row] = 0.0f;
        return;
    }
    CUDA_KERNEL_ASSERT(label >= 0 && label < vocab);

    __shared__ float warp_maxima[threads / 32], warp_sums[threads / 32];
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
    const float scale = scales[row / chunk_tokens];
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
        if constexpr (softcap) {
            output = __float2bfloat16_rn(
                softcap_backward<reciprocal>(__bfloat162float(output), tangent, cap, inv_cap)
            );
        }
        row_logits[col] = output;
    }
}

template <bool softcap, bool reciprocal>
void launch(
    __nv_bfloat16* logits, const int64_t* labels, float* loss, const float* scales,
    int64_t rows, int64_t chunk_tokens, int64_t vocab, float cap, float inv_cap,
    cudaStream_t stream
) {
    // CUDA gridDim.x is limited to INT_MAX; each tuned row uses eight CTAs.
    if (vocab == fast_vocab && rows <= INT_MAX / cluster_ctas &&
        reinterpret_cast<std::uintptr_t>(logits) % alignof(uint4) == 0) {
        cudaLaunchAttribute attribute{};
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim.x = cluster_ctas;
        attribute.val.clusterDim.y = 1;
        attribute.val.clusterDim.z = 1;
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(rows * cluster_ctas);
        config.blockDim = dim3(threads);
        config.dynamicSmemBytes = padded_vocab * sizeof(__nv_bfloat16) / cluster_ctas;
        config.stream = stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
        const auto status = cudaLaunchKernelEx(
            &config, ordered_cross_entropy<cluster_ctas, threads, softcap, reciprocal>,
            logits, labels, loss, scales, chunk_tokens, cap, inv_cap
        );
        if (status == cudaSuccess) return;
        // A smaller GPU partition can have fewer SMs in its largest cluster.
        if (status != cudaErrorInvalidClusterSize) C10_CUDA_CHECK(status);
        cudaGetLastError();
    }
    generic_cross_entropy<softcap, reciprocal><<<rows, threads, 0, stream>>>(
        logits, labels, loss, scales, chunk_tokens, vocab, cap, inv_cap
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor cuda_ce_consume(
    const at::Tensor& logits, const at::Tensor& labels, const at::Tensor& gradient_scales,
    double softcap
) {
    TORCH_CHECK(logits.is_cuda() && labels.device() == logits.device() &&
        gradient_scales.device() == logits.device(), "CUDA CE requires the same CUDA device");
    TORCH_CHECK(logits.scalar_type() == at::kBFloat16 && labels.scalar_type() == at::kLong &&
        gradient_scales.scalar_type() == at::kFloat, "CUDA CE requires BF16 logits, "
        "int64 labels, and FP32 gradient scales");
    TORCH_CHECK(logits.dim() == 3 && labels.dim() == 2 && gradient_scales.dim() == 1 &&
        labels.size(0) == logits.size(0) && labels.size(1) == logits.size(1) &&
        gradient_scales.size(0) == logits.size(0), "CUDA CE expects logits [batch, tokens, "
        "vocab], labels [batch, tokens], and one gradient scale per batch row");
    TORCH_CHECK(logits.is_contiguous() && labels.is_contiguous() &&
        gradient_scales.is_contiguous(), "CUDA CE expects contiguous inputs");
    TORCH_CHECK(!logits.requires_grad() && !gradient_scales.requires_grad(),
        "CUDA CE consumes detached logits and gradient scales");
    TORCH_CHECK(logits.size(2) > 0 && labels.numel() <= INT_MAX, "CUDA CE requires a "
        "non-empty vocabulary and a token count within the CUDA grid limit");
    const float cap = static_cast<float>(softcap);
    TORCH_CHECK(softcap >= 0.0 && std::isfinite(cap) && (softcap == 0.0 || cap > 0.0f),
        "CUDA CE softcap must be zero or a finite positive FP32 value");

    const c10::cuda::CUDAGuard guard(logits.device());
    TORCH_CHECK(at::cuda::getDeviceProperties(logits.get_device())->major >= 9,
        "CUDA CE requires compute capability 9.0 or higher");
    const auto stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    auto losses = at::empty(labels.sizes(), logits.options().dtype(at::kFloat));
    const int64_t rows = labels.numel();
    if (rows == 0) return losses;

    auto* x = reinterpret_cast<__nv_bfloat16*>(logits.data_ptr<c10::BFloat16>());
    const auto* y = labels.data_ptr<int64_t>();
    auto* out = losses.data_ptr<float>();
    const auto* scales = gradient_scales.data_ptr<float>();
    const auto chunk_tokens = labels.size(1);
    const auto vocab = logits.size(2);
    if (cap == 0.0f) {
        launch<false, false>(x, y, out, scales, rows, chunk_tokens, vocab, cap, 0.0f, stream);
    } else {
        // CUDA eager division by a scalar uses a float32 reciprocal. Extreme
        // caps need strict division so the reciprocal itself cannot overflow.
        const double inv_cap = 1.0 / softcap;
        if (inv_cap >= std::numeric_limits<float>::min() &&
            inv_cap <= std::numeric_limits<float>::max()) {
            launch<true, true>(x, y, out, scales, rows, chunk_tokens, vocab, cap,
                static_cast<float>(inv_cap), stream);
        } else {
            launch<true, false>(x, y, out, scales, rows, chunk_tokens, vocab, cap, 0.0f, stream);
        }
    }
    // The CUDA kernel writes through data_ptr. Bump the shared version counter
    // so autograd can detect any saved aliases of the consumed storage.
    if (!logits.is_inference()) logits.unsafeGetTensorImpl()->bump_version();
    return losses;
}

} // namespace

TORCH_LIBRARY_FRAGMENT(torchtitan, m) {
    m.def("cuda_ce_consume(Tensor(a!) logits, Tensor labels, Tensor gradient_scales, "
          "float cap) -> Tensor");
}

TORCH_LIBRARY_IMPL(torchtitan, CUDA, m) {
    m.impl("cuda_ce_consume", &cuda_ce_consume);
}
