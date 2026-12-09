// SPDX-License-Identifier: Apache-2.0
// Modified for R2O: Gemma (+1) weights, fused add, and validation.
// Adapted from opengfx1030/vllm-rdna csrc/rocm/layernorm.cu;
// reviewed source reference: c6d99ca30580f0ce6a97a168fa53bf9c6ee6b2af.
// See docs/R2O_THIRD_PARTY.md for attribution and review scope.
// Gemma-flavoured fused RMSNorm for AMD RDNA (gfx1030/gfx1100).
//
// The Qwen3.8 model (vLLM `GemmaRMSNorm`) normalizes as  x -> (1 + w) * x / sqrt(E[x^2]+eps)
// (note the `+ 1` on the learned weight, weight initialized to 0). The 0.10.0 tree has no fused
// Gemma norm on ROCm: `GemmaRMSNorm.forward_cuda` falls through to `forward_native -> ir.ops.rms_norm`,
// which only gets fused by inductor. Since the RDNA2 W4A16 GEMM requires compilation mode 0
// (inductor corrupts it under CUDA-graph replay), that path runs as an eager 5-kernel torch chain
// (fp16->fp32 cast, reduce-Mean, pow, add, cast-back) ~480x per prefill and 128x per decode step.
//
// This file provides a single AOT-compiled HIP kernel per op (cudagraph-safe, no Triton JIT):
//   gemma_rms_norm(out, input, weight, eps)          -> out = (1+w) * input * rstd
//   fused_add_gemma_rms_norm(input, residual, w, eps)-> residual += input (in place);
//                                                       input = (1+w) * (residual) * rstd  (in place)
// rstd = rsqrt(mean(x^2) + eps). Weight read as fp16, +1 and all math in fp32, output fp16
// (matches `GemmaRMSNorm.forward_native` numerics: weight.float()+1, (x*w).to(orig_dtype)).
//
// Ported/adapted from opengfx1030/vllm-rdna csrc/rocm/layernorm.cu (block_reduce + launch pattern),
// adding the Gemma (+1) flavour the fork did not have.

#include <cmath>
#include <limits>
#include <string>
#include <torch/all.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace vllm {
namespace rocm_gemma_norm {

constexpr int WARP_SIZE = 32;

template <int BLOCK_DIM>
__device__ __forceinline__ float block_reduce_sum(float local) {
  static_assert(BLOCK_DIM % WARP_SIZE == 0, "BLOCK_DIM must be a multiple of warp size");
  constexpr int NUM_WARPS = BLOCK_DIM / WARP_SIZE;
  #pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    local += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, local, offset);
  }
  __shared__ float s_partial[NUM_WARPS];
  const int lane = threadIdx.x & (WARP_SIZE - 1);
  const int wid = threadIdx.x / WARP_SIZE;
  if (lane == 0) s_partial[wid] = local;
  __syncthreads();
  if (wid == 0) {
    float v = (threadIdx.x < NUM_WARPS) ? s_partial[threadIdx.x] : 0.0f;
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, v, offset);
    }
    if (threadIdx.x == 0) s_partial[0] = v;
  }
  __syncthreads();
  return s_partial[0];
}

// out = (1 + w) * x * rstd,  rstd = rsqrt(mean(x^2)+eps). One CTA per row.
template <int BLOCK_DIM>
__global__ void gemma_rms_norm_kernel(const __half* __restrict__ input,
                                      const __half* __restrict__ weight,
                                      __half* __restrict__ output, int N,
                                      float epsilon) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const __half* x_row = input + (size_t)row * N;
  __half* y_row = output + (size_t)row * N;
  float ssq = 0.0f;
  for (int i = tid; i < N; i += BLOCK_DIM) {
    float v = __half2float(x_row[i]);
    ssq += v * v;
  }
  ssq = block_reduce_sum<BLOCK_DIM>(ssq);
  const float rstd = rsqrtf(ssq / (float)N + epsilon);
  for (int i = tid; i < N; i += BLOCK_DIM) {
    float v = __half2float(x_row[i]);
    float w = __half2float(weight[i]) + 1.0f;  // Gemma: (1 + w), fp32
    y_row[i] = __float2half(v * rstd * w);
  }
}

// residual += x (in place); out = (1 + w) * (x+residual) * rstd, written back to `input` (in place).
template <int BLOCK_DIM>
__global__ void fused_add_gemma_rms_norm_kernel(__half* __restrict__ input,
                                                __half* __restrict__ residual,
                                                const __half* __restrict__ weight,
                                                int N,
                                                float epsilon) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const __half* x_row = input + (size_t)row * N;
  __half* r_row = residual + (size_t)row * N;
  __half* y_row = input + (size_t)row * N;
  float ssq = 0.0f;
  for (int i = tid; i < N; i += BLOCK_DIM) {
    float v = __half2float(x_row[i]);
    float r = __half2float(r_row[i]);
    float s = v + r;
    ssq += s * s;
  }
  ssq = block_reduce_sum<BLOCK_DIM>(ssq);
  const float rstd = rsqrtf(ssq / (float)N + epsilon);
  for (int i = tid; i < N; i += BLOCK_DIM) {
    // Preserve the unrounded FP32 sum for normalization. Only the saved
    // residual is rounded to FP16 (matches ir.ops.fused_add_rms_norm).
    const float v = __half2float(x_row[i]) + __half2float(r_row[i]);
    r_row[i] = __float2half_rn(v);
    const float w = __half2float(weight[i]) + 1.0f;
    y_row[i] = __float2half_rn(v * rstd * w);
  }
}

// RDNA2 (gfx1030) max workgroup size is 256; RDNA3 (gfx1100) is 512. Cap at 256
// so the same source compiles and launches safely on both (1024/512 would fail
// the hipLaunchKernelGGL occupancy check on gfx1030).
constexpr int pick_block_dim(int N) {
  if (N <= 256) return 128;
  if (N <= 2048) return 256;
  return 256;
}

template <int BLOCK_DIM>
static void launch_gemma(const __half* in, const __half* w, __half* out, int M, int N,
                         float eps, hipStream_t stream) {
  dim3 grid(M);
  dim3 block(BLOCK_DIM);
  hipLaunchKernelGGL((gemma_rms_norm_kernel<BLOCK_DIM>), grid, block, 0, stream, in, w, out, N, eps);
}

template <int BLOCK_DIM>
static void launch_fused_add_gemma(__half* in, __half* res, const __half* w,
                                   int M, int N, float eps, hipStream_t stream) {
  dim3 grid(M);
  dim3 block(BLOCK_DIM);
  hipLaunchKernelGGL((fused_add_gemma_rms_norm_kernel<BLOCK_DIM>), grid, block, 0, stream, in, res, w, N, eps);
}

// Both entry points use a signed int loop counter for the hidden dimension.
static void validate_norm_shape(const at::Tensor& input, double epsilon) {
  const std::string arch = at::cuda::getDeviceProperties(input.get_device())->gcnArchName;
  TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx1030",
              "R2O Gemma RMSNorm requires gfx1030 wave32; got ", arch);
  constexpr int64_t limit = std::numeric_limits<int>::max();
  TORCH_CHECK(input.size(0) <= limit && input.size(1) > 0 &&
                  input.size(1) <= limit - 256,
              "Gemma RMSNorm: unsupported M/N dimensions");
  const float eps = static_cast<float>(epsilon);
  TORCH_CHECK(std::isfinite(eps) && eps >= 0.0f,
              "Gemma RMSNorm: epsilon must be finite and nonnegative");
}

static void check_norm_launch() {
  const auto error = hipGetLastError();
  TORCH_CHECK(error == hipSuccess, "Gemma RMSNorm HIP launch failed: ",
              hipGetErrorString(error));
}

}  // namespace rocm_gemma_norm
}  // namespace vllm

void gemma_rms_norm(at::Tensor& out, const at::Tensor& input, const at::Tensor& weight,
                    double epsilon) {
  using namespace vllm::rocm_gemma_norm;
  TORCH_CHECK(input.is_cuda() && weight.is_cuda() && out.is_cuda(), "all tensors must be CUDA/HIP");
  TORCH_CHECK(input.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf &&
                  out.scalar_type() == at::kHalf,
              "gemma_rms_norm: fp16 only");
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 1, "input 2D [M,N]; weight 1D [N]");
  TORCH_CHECK(input.size(1) == weight.size(0), "input.size(1) == weight.size(0)");
  TORCH_CHECK(out.sizes() == input.sizes(), "out shape must match input");
  TORCH_CHECK(weight.device() == input.device() && out.device() == input.device(),
              "gemma_rms_norm: all tensors must be on the same device");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() && out.is_contiguous(),
              "gemma_rms_norm: contiguous only");
  validate_norm_shape(input, epsilon);
  if (input.size(0) == 0) return;
  at::assert_no_overlap(out, input);
  at::assert_no_overlap(out, weight);
  const float eps = (float)epsilon;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int M = (int)input.size(0);
  const int N = (int)input.size(1);
  const __half* in_p = (const __half*)input.data_ptr();
  const __half* w_p = (const __half*)weight.data_ptr();
  __half* out_p = (__half*)out.data_ptr();
  if (pick_block_dim(N) == 128) {
    launch_gemma<128>(in_p, w_p, out_p, M, N, eps, stream);
  } else {
    launch_gemma<256>(in_p, w_p, out_p, M, N, eps, stream);
  }
  check_norm_launch();
}

// In-place: `input` is read once, `residual` updated to input+residual, `input` overwritten with
// the normalized (1+w)*(residual)*rstd. Matches vLLM's CUDA fused_add_rms_norm in-place contract.
void fused_add_gemma_rms_norm(at::Tensor& input, at::Tensor& residual,
                              const at::Tensor& weight, double epsilon) {
  using namespace vllm::rocm_gemma_norm;
  TORCH_CHECK(input.is_cuda() && residual.is_cuda() && weight.is_cuda(), "all tensors must be CUDA/HIP");
  TORCH_CHECK(input.scalar_type() == at::kHalf && residual.scalar_type() == at::kHalf &&
                  weight.scalar_type() == at::kHalf,
              "fused_add_gemma_rms_norm: fp16 only");
  TORCH_CHECK(input.dim() == 2 && residual.dim() == 2 && weight.dim() == 1, "input/residual 2D; weight 1D");
  TORCH_CHECK(input.sizes() == residual.sizes(), "input and residual must match shape");
  TORCH_CHECK(weight.device() == input.device() && residual.device() == input.device(),
              "fused_add_gemma_rms_norm: all tensors must be on the same device");
  TORCH_CHECK(input.size(1) == weight.size(0), "input.size(1) == weight.size(0)");
  TORCH_CHECK(input.is_contiguous() && residual.is_contiguous() && weight.is_contiguous(),
              "fused_add_gemma_rms_norm: contiguous only");
  validate_norm_shape(input, epsilon);
  if (input.size(0) == 0) return;
  at::assert_no_overlap(input, residual);
  at::assert_no_overlap(input, weight);
  at::assert_no_overlap(residual, weight);
  const float eps = (float)epsilon;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int M = (int)input.size(0);
  const int N = (int)input.size(1);
  __half* in_p = (__half*)input.data_ptr();
  __half* res_p = (__half*)residual.data_ptr();
  const __half* w_p = (const __half*)weight.data_ptr();
  if (pick_block_dim(N) == 128) {
    launch_fused_add_gemma<128>(in_p, res_p, w_p, M, N, eps, stream);
  } else {
    launch_fused_add_gemma<256>(in_p, res_p, w_p, M, N, eps, stream);
  }
  check_norm_launch();
}
