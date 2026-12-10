// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the LLMM1 skinny GEMM; kernels in skinny_gemms.cuh.
#include <cstdint>

#include "r2o_skinny_shape.h"
#include "skinny_gemms.cuh"

torch::Tensor LLMM1(at::Tensor& in_a, at::Tensor& in_b,
                    const int64_t rows_per_block) {
  TORCH_CHECK(in_a.is_cuda() && in_b.is_cuda() &&
                  in_a.device() == in_b.device(),
              "LLMM1: operands must be on the same CUDA/HIP device");
  TORCH_CHECK(in_a.dim() == 2 && in_b.dim() == 2 &&
                  in_a.size(1) == in_b.size(1),
              "LLMM1: expected matching 2D K dimensions");
  const auto M = in_a.size(0);
  const auto K = in_a.size(1);
  const auto N = in_b.size(0);
  TORCH_CHECK(vllm::rocm::llmm1_shape_valid(M, K, N, rows_per_block),
              "LLMM1: invalid shape, row tile or int32 indexing extent");
  TORCH_CHECK(in_a.dtype() == in_b.dtype() &&
                  (in_b.dtype() == torch::kFloat16 ||
                   in_b.dtype() == torch::kBFloat16),
              "LLMM1: operands must have matching fp16/bf16 dtype");
  TORCH_CHECK(in_a.is_contiguous() && in_b.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(in_a.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(in_b.data_ptr()) % 4 == 0,
              "LLMM1: invalid or unaligned contiguous operands");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_b));
  const auto* props = at::cuda::getCurrentDeviceProperties();
  const int64_t wave = props->warpSize;
  TORCH_CHECK(wave == 32 || wave == 64, "LLMM1: unsupported wavefront size");

  // Match the compiled kernel's wave reduction and keep the original
  // launch geometry. Query the selected device before computing it.
  const int NUM_THREADS = std::max(rows_per_block * 16,
                                  ((K / 8 + wave - 1) / wave) * wave);
  const int NUM_BLOCKS = M / rows_per_block;
  TORCH_CHECK(NUM_THREADS > 0 && NUM_THREADS <= props->maxThreadsPerBlock &&
                  NUM_BLOCKS > 0 && NUM_BLOCKS <= props->maxGridSize[0],
              "LLMM1: launch exceeds selected device limits");
  auto out_c = torch::empty(
      {N, M}, torch::TensorOptions().dtype(in_b.dtype()).device(in_b.device()));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_REDUCED_FLOATING_TYPES(in_b.scalar_type(), "LLGemm1", [&] {
    auto a_ptr = in_a.data_ptr<scalar_t>();
    auto b_ptr = in_b.data_ptr<scalar_t>();
    auto c_ptr = out_c.data_ptr<scalar_t>();
    if (rows_per_block == 2) {
      LLGemm1_kernel<scalar_t, 2>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 4) {
      LLGemm1_kernel<scalar_t, 4>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 8) {
      LLGemm1_kernel<scalar_t, 8>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 16) {
      LLGemm1_kernel<scalar_t, 16>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    }
  });
  const auto launch_error = hipGetLastError();
  TORCH_CHECK(launch_error == hipSuccess, "LLMM1 HIP launch failed: ",
              hipGetErrorString(launch_error));
  return out_c;
}
