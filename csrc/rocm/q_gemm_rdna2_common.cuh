// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Shared W4A16 GPTQ primitives for RDNA2 (gfx1030) kernels.
//
// Used by:
//   * csrc/rocm/q_gemm_rdna2.cu       (decode kernel)
//   * csrc/rocm/q_gemm_rdna2_prefill.cu (prefill kernel)
//
// All helpers assume fp16 activations / scales. The bit-trick dequant lives
// in qdq_4_rdna2.cuh.

#ifndef _Q_GEMM_RDNA2_COMMON_CUH
#define _Q_GEMM_RDNA2_COMMON_CUH

#include <cstdint>
#include <limits>
#include <string>
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_fp16.h>

#include "qdq_4_rdna2.cuh"

namespace vllm {
namespace gptq_rdna2 {

// Host-side contract shared by both public GPTQ entry points. The kernels
// use int32 indexing, vectorized int4 weight loads and 32-wide K steps.
// Do not inspect GPU data or synchronize in this hot path.
struct Rdna2GemmShape {
  int m, k, n, groups;
};

inline Rdna2GemmShape validate_rdna2_gptq(
    const at::Tensor& a, const at::Tensor& qweight,
    const at::Tensor& qzeros, const at::Tensor& scales,
    const at::Tensor& g_idx) {
  TORCH_CHECK(a.is_cuda() && qweight.is_cuda() && qzeros.is_cuda() &&
                  scales.is_cuda(),
              "RDNA2 GPTQ: all input/weight tensors must be CUDA/HIP");
  TORCH_CHECK(qweight.device() == a.device() && qzeros.device() == a.device() &&
                  scales.device() == a.device(),
              "RDNA2 GPTQ: tensors must be on the same device");
  // A multi-architecture build can contain no-op device stubs for other GPUs.
  // Use the runtime-reported architecture (including an intentional HSA
  // override), not the current device or the build-time architecture list.
  const std::string arch = at::cuda::getDeviceProperties(a.get_device())->gcnArchName;
  TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx1030",
              "RDNA2 GPTQ: requires gfx1030; got ", arch);
  TORCH_CHECK(a.dim() == 2 && qweight.dim() == 2 && qzeros.dim() == 2 &&
                  scales.dim() == 2,
              "RDNA2 GPTQ: activation, weight, zeros and scales must be 2D");
  TORCH_CHECK(a.scalar_type() == at::kHalf &&
                  scales.scalar_type() == at::kHalf,
              "RDNA2 GPTQ: activation and scales must be fp16");
  TORCH_CHECK(qweight.scalar_type() == at::kInt &&
                  qzeros.scalar_type() == at::kInt,
              "RDNA2 GPTQ: packed weight and zeros must be int32");
  TORCH_CHECK(qweight.is_contiguous() && qzeros.is_contiguous() &&
                  scales.is_contiguous(),
              "RDNA2 GPTQ: packed weight, zeros and scales must be contiguous");
  const int64_t m = a.size(0), k = a.size(1), n = qweight.size(1);
  const int64_t groups = qzeros.size(0);
  TORCH_CHECK(k > 0 && k % 32 == 0,
              "RDNA2 GPTQ: K must be positive and divisible by 32");
  TORCH_CHECK(n > 0 && n % 8 == 0,
              "RDNA2 GPTQ: N must be positive and divisible by 8");
  TORCH_CHECK(groups > 0 && k % groups == 0,
              "RDNA2 GPTQ: group count must be positive and divide K");
  const int64_t group_size = k / groups;
  TORCH_CHECK(group_size >= 32 && group_size % 32 == 0,
              "RDNA2 GPTQ: group_size must be a positive multiple of 32");
  TORCH_CHECK(qweight.size(0) == k / 8 &&
                  qzeros.size(1) == n / 8 &&
                  scales.size(0) == groups && scales.size(1) == n,
              "RDNA2 GPTQ: inconsistent packed weight/zeros/scales shapes");
  // The production GPTQv1 dispatch rejects desc_act; accepting an unchecked
  // device permutation here would allow out-of-range activation reads.
  TORCH_CHECK(g_idx.numel() == 0,
              "RDNA2 GPTQ: nonempty g_idx (act-order) is unsupported");
  constexpr int64_t limit = std::numeric_limits<int>::max();
  // Leave room for the largest tile's ceil-div and padded LDS stride.
  TORCH_CHECK(m <= limit - 2048 && k <= limit - 2048 && n <= limit - 2048 &&
                  m <= limit / k && m <= limit / n &&
                  k / 8 <= limit / n && groups <= limit / n,
              "RDNA2 GPTQ: shape exceeds int32 indexing limits");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(qweight.data_ptr()) % 16 == 0,
              "RDNA2 GPTQ: packed weight must be 16-byte aligned");
  return {static_cast<int>(m), static_cast<int>(k), static_cast<int>(n),
          static_cast<int>(groups)};
}


// Type-generic zero — half in HIP/ROCm has a converting constructor from
// float, but going through __float2half_rn is the unambiguously correct
// path on every ROCm version.
template <typename T>
__forceinline__ __device__ T tzero();

template <>
__forceinline__ __device__ half tzero<half>() {
  return __float2half_rn(0.0f);
}

// 4 V_DOT2_F32_F16 calls covering 8 consecutive K positions.
// Use __builtin_amdgcn_fdot2 explicitly. hipcc does not lower the obvious
// hfma2+cast+add pattern to v_dot2 on gfx1030, and keeping the accumulator
// in fp32 avoids the ~3 bits of precision loss from accumulating in fp16.
__forceinline__ __device__ float dot22_8_f(half2 (&dq)[4], const half* a_ptr) {
  float result = 0.0f;
  const half2* a2_ptr = reinterpret_cast<const half2*>(a_ptr);
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    result = __builtin_amdgcn_fdot2(dq[i], *a2_ptr++, result, /*clamp=*/false);
  }
  return result;
}

// Packed atomic-add via CAS-loop on a 64-bit word (4 fp16 lanes per CAS).
// RDNA2 (gfx1030) does NOT have native v_global_atomic_pk_add_f16 (that
// landed on gfx940), so this lowers to global_atomic_cmpswap_b64 plus retry.
// Writes 4 output columns per row in one atomic op. The (m, n) target is
// 8-byte aligned because n is a multiple of 4 and N is a multiple of 8.
__forceinline__ __device__ void atomic_add_pk4_f16(half* addr, half2 v01,
                                                   half2 v23) {
  unsigned long long* addr_u = reinterpret_cast<unsigned long long*>(addr);
  unsigned long long old = *addr_u;
  while (true) {
    union {
      unsigned long long u;
      half2 h2[2];
    } cur, sum;
    cur.u = old;
    sum.h2[0] = __hadd2(cur.h2[0], v01);
    sum.h2[1] = __hadd2(cur.h2[1], v23);
    unsigned long long prev = atomicCAS(addr_u, old, sum.u);
    if (prev == old) break;
    old = prev;
  }
}

// Scalar fp16 atomic-add via CAS-loop on a 16-bit word. HIP on gfx1030
// does NOT expose atomicAdd(__half*, __half), so we lower to
// global_atomic_cmpswap_b16 plus retry. Use this only for the tail of an
// N-tile that falls short of the 4-column aligned bulk path. Relies on
// __half being layout-compatible with unsigned short (true on both CUDA
// and HIP).
__forceinline__ __device__ void atomic_add_f16(half* addr, half v) {
  unsigned short* addr_u = reinterpret_cast<unsigned short*>(addr);
  unsigned short old = *addr_u;
  while (true) {
    half cur = *reinterpret_cast<half*>(&old);
    half sum = __hadd(cur, v);
    unsigned short sum_u = *reinterpret_cast<unsigned short*>(&sum);
    unsigned short prev = atomicCAS(addr_u, old, sum_u);
    if (prev == old) break;
    old = prev;
  }
}

// Precondition: n is a multiple of 4, so the 4 nibbles for columns n..n+3
// fit in one uint32 from the [groups, N/8] packed-zeros tensor.
__forceinline__ __device__ void load4_zeros(const uint32_t* qzeros_row, int n,
                                            int (&zeros)[4]) {
  int qcol = n / 8;
  int shift = (n & 0x07) * 4;
  uint32_t d = qzeros_row[qcol] >> shift;
  zeros[0] = (int)(d & 0xF);
  zeros[1] = (int)((d >> 4) & 0xF);
  zeros[2] = (int)((d >> 8) & 0xF);
  zeros[3] = (int)((d >> 12) & 0xF);
}

template <typename T>
__forceinline__ __device__ void load4_scales(const T* scales_row, int n,
                                             T (&scales)[4]) {
  scales[0] = scales_row[n + 0];
  scales[1] = scales_row[n + 1];
  scales[2] = scales_row[n + 2];
  scales[3] = scales_row[n + 3];
}

// Refresh the (z1z16, y1y16) dequant constants for group g and N_COLS
// consecutive columns starting at n.
template <int N_COLS>
__forceinline__ __device__ void refresh_group(
    int g, int n, const uint32_t* b_qzeros, const half* b_scales,
    int size_n, int zero_offset,
    half2 (&z1z16_h)[N_COLS][2], half2 (&y1y16_h)[N_COLS][2]) {
  const uint32_t* qz_row = b_qzeros + g * (size_n / 8);
  const half* sc_row = b_scales + g * size_n;
  int zeros[N_COLS];
  half scales[N_COLS];
  load4_zeros(qz_row, n, zeros);
  load4_scales<half>(sc_row, n, scales);
  #pragma unroll
  for (int i = 0; i < N_COLS; ++i) {
    prep_zero_scale_fp16(static_cast<uint32_t>(zeros[i] + zero_offset),
                         scales[i], z1z16_h[i], y1y16_h[i]);
  }
}

// fp32-precision variant (see qdq_4_rdna2.cuh for the derivation). Same
// loads as refresh_group; fills the (z1_f32, z16_f32, scale_f32) triplet per
// column. Call sites pick ONE of the two — do not mix within a kernel.
template <int N_COLS>
__forceinline__ __device__ void refresh_group_fp32(
    int g, int n, const uint32_t* b_qzeros, const half* b_scales,
    int size_n, int zero_offset,
    float (&z1_f32)[N_COLS], float (&z16_f32)[N_COLS],
    float (&scale_f32)[N_COLS]) {
  const uint32_t* qz_row = b_qzeros + g * (size_n / 8);
  const half* sc_row = b_scales + g * size_n;
  int zeros[N_COLS];
  half scales[N_COLS];
  load4_zeros(qz_row, n, zeros);
  load4_scales<half>(sc_row, n, scales);
  #pragma unroll
  for (int i = 0; i < N_COLS; ++i) {
    prep_zero_scale_fp32(static_cast<uint32_t>(zeros[i] + zero_offset),
                         scales[i], z1_f32[i], z16_f32[i], scale_f32[i]);
  }
}

// Epilogue: write M_TILE rows of 4 consecutive N-columns via packed f16 CAS.
// Output tensor c must be zero-initialized.
template <int M_TILE>
__forceinline__ __device__ void epilogue(
    const float block_c[M_TILE][4], int m_tile, int size_m, int size_n,
    int n, half* c) {
  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    const int m_row = m_tile + m;
    if (m_row >= size_m) continue;
    half* c_row = c + m_row * size_n + n;
    half2 r01 = __halves2half2(__float2half_rn(block_c[m][0]),
                               __float2half_rn(block_c[m][1]));
    half2 r23 = __halves2half2(__float2half_rn(block_c[m][2]),
                               __float2half_rn(block_c[m][3]));
    atomic_add_pk4_f16(c_row, r01, r23);
  }
}

}  // namespace gptq_rdna2
}  // namespace vllm

#endif  // _Q_GEMM_RDNA2_COMMON_CUH
