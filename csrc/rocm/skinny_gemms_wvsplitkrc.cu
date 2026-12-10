// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the wvSplitKrc skinny GEMM; kernels in
// skinny_gemms.cuh.
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

#include "r2o_skinny_shape.h"
#include "skinny_gemms.cuh"

// Pre-allocated split-K workspace pool (see WvSplitKrcPool below):
// ~7.5 MiB per eager stream slot. Graph capture is deliberately withheld.
static constexpr int64_t kWvSlots = 8;

torch::Tensor wvSplitKrc(const at::Tensor& in_a, const at::Tensor& in_b,
                         const std::optional<at::Tensor>& in_bias,
                         const int64_t CuCount) {
  static constexpr bool _DTRMNSTC = true;

  TORCH_CHECK(in_a.is_cuda() && in_b.is_cuda() &&
                  in_a.device() == in_b.device(),
              "wvSplitKrc: operands must be on the same CUDA/HIP device");
  TORCH_CHECK(in_a.dim() == 2 && in_b.dim() == 2 &&
                  in_a.size(1) == in_b.size(1),
              "wvSplitKrc: expected matching 2D K dimensions");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_a));
  TORCH_CHECK(vllm::rocm::current_arch_name() == "gfx950",
              "wvSplitKrc: only gfx950 is supported");
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(vllm::rocm::wvsplitkrc_shape_valid(
                  in_a.size(0), in_b.size(0), in_b.size(1), CuCount,
                  props->multiProcessorCount),
              "wvSplitKrc: invalid shape, CU count or int32 indexing extent");
  TORCH_CHECK(in_a.is_contiguous() && in_b.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(in_a.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(in_b.data_ptr()) % 16 == 0,
              "wvSplitKrc: invalid or unaligned contiguous operands");
  if (in_bias.has_value() && in_bias->numel() > 0) {
    const auto& bias = *in_bias;
    TORCH_CHECK(bias.device() == in_a.device() &&
                    bias.dtype() == in_a.dtype() && bias.is_contiguous() &&
                    reinterpret_cast<uintptr_t>(bias.data_ptr()) % 16 == 0 &&
                    ((bias.dim() == 1 && bias.size(0) == in_b.size(0)) ||
                     (bias.dim() == 2 && bias.size(1) == in_b.size(0) &&
                      (bias.size(0) == 1 || bias.size(0) == in_a.size(0)))),
                "wvSplitKrc: invalid bias shape, dtype, device or alignment");
  }
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  unsigned long long capture_id = 0;
  TORCH_CHECK(cudaStreamGetCaptureInfo(stream, &capture_status, &capture_id) ==
                  cudaSuccess,
              "wvSplitKrc: unable to determine capture state");
  TORCH_CHECK(capture_status == cudaStreamCaptureStatusNone,
              "wvSplitKrc: graph-owned workspace is not qualified; eager only");

  auto M_in = in_b.size(0);
  auto N_in = in_a.size(0);
  auto K_in = in_b.size(1);
  auto Kap_in = in_a.stride(0);

  auto Bx_in =
      (in_bias.has_value() && in_bias->numel() > 0)
          ? (in_bias->sizes().size() == 2) ? in_bias->size(1) : in_bias->size(0)
          : 1;
  auto By_in = (in_bias.has_value() && in_bias->numel() > 0 &&
                in_bias->sizes().size() == 2)
                   ? in_bias->size(0)
                   : 1;

  TORCH_CHECK(in_a.dtype() == in_b.dtype());
  TORCH_CHECK(K_in % 8 == 0, "k % 8 == 0");
  TORCH_CHECK(in_a.dtype() == torch::kFloat16 ||
              in_a.dtype() == torch::kBFloat16);

  auto out_c = torch::empty(
      {N_in, M_in},
      torch::TensorOptions().dtype(in_a.dtype()).device(in_a.device()));

  auto N_p2 = 1U << (32 - __builtin_clz(N_in - 1));

  dim3 grid(CuCount);

  // With 64 Ms per CU (each of 4 SIMDs working on a 16x16 tile),
  // and each working on a 512-shard of K, how many CUs would we need?
  const int64_t rndup_cus = ((M_in + 64 - 1) / 64) * ((K_in + 512 - 1) / 512);

  // How many of 4 waves in a group can work on same 16 Ms at same time? First
  // try to maximize this. This reduces the Ms each group works on, i.e.
  // increasing the number of CUs needed.
  const int64_t GrpsShrB = std::min<int64_t>(N_p2 / 16, 4);

  // Given the above, how many CUs would we need?
  const int64_t CuNeeded = rndup_cus * GrpsShrB;

  if (CuNeeded > CuCount) throw std::runtime_error("Invalid wvSplitKrc size");

  // Can we increase SplitK by shrinking the K-shard to 256? That doubles both
  // the CUs needed and the k-shards to read back, and the readback is serial in
  // the shard count, so it pays only up to a crossover. The crossover is not a
  // constant -- it falls as M grows -- so one cap cannot sit on it for every
  // shape; this value minimizes total time over the admitted shapes. Retune it
  // if the readback cost changes, and note the directions are not symmetric:
  // capping too high costs about twice what capping too low does.
  // Mirrored by rocm_unquantized_gemm_impl() in
  // vllm/model_executor/layers/utils.py; both must pick the same chunkk or the
  // host-side fit check bounds the wrong k_rnd.
  constexpr int64_t CHUNKK2_MAX_SHARDS = 11;
  const int64_t shards_chunkk2 = (K_in + 256 - 1) / 256;  // 256 == 512 / 2
  const int chunkk = (N_p2 != 16 && CuNeeded * 2 <= CuCount &&
                      shards_chunkk2 <= CHUNKK2_MAX_SHARDS)
                         ? 2
                         : 1;

  // One fp32 partial per (M, N, k-shard) must fit the split-K workspace.
  const int64_t k_rnd = (K_in + 512 / chunkk - 1) / (512 / chunkk);
  constexpr int64_t glbl_cap = 128 * 1024 * (_DTRMNSTC ? 12 : 1);
  const int64_t glbl_needed =
      _DTRMNSTC ? (int64_t)N_p2 * M_in * k_rnd : (int64_t)N_p2 * M_in;
  TORCH_CHECK(glbl_needed <= glbl_cap,
              "wvSplitKrc: split-K workspace too small", " (need ", glbl_needed,
              " > ", glbl_cap, " floats) for N=", N_in, " K=", K_in,
              " M=", M_in);

  // Eager-only split-K workspaces: one partitioned pool per device.
  // Captures on the same stream do not establish graph ownership: different
  // graphs can replay concurrently. Do not reuse these slots in capture.
  // Eager calls on the same stream are ordered; excess streams spill to
  // independent allocations. Publish the pool only after both zero fills
  // have completed successfully.
  struct WvSplitKrcPool {
    torch::Tensor glbl, cntr;
    int64_t glbl_stride = 0, cntr_stride = 0;
    int next_slot = 0;
    std::map<cudaStream_t, int> slot_of;
  };
  // mutex not strictly necessary if caller is always single-threaded (Python)
  // but this preserves Torch thread_local semantics for the C++ API
  static std::mutex wv_pool_mu;
  static std::map<int, WvSplitKrcPool> wv_pools;

  float* glbl;
  int* cntr;
  // Fallback space
  torch::Tensor spill_glbl, spill_cntr;
  {
    std::lock_guard<std::mutex> wv_lk(wv_pool_mu);
    const int wv_dev = static_cast<int>(in_a.device().index());
    WvSplitKrcPool& P = wv_pools[wv_dev];
    constexpr int64_t wv_gf = 128 * 1024 * (_DTRMNSTC ? 12 : 1);
    constexpr int64_t wv_ci = wv_gf / 4;
    if (!P.glbl.defined()) {
      auto glbl_new = torch::zeros(
          wv_gf * kWvSlots,
          torch::TensorOptions().dtype(torch::kFloat32).device(in_a.device())).detach();
      auto cntr_new = torch::zeros(
          wv_ci * kWvSlots,
          torch::TensorOptions().dtype(torch::kInt).device(in_a.device())).detach();
      const cudaError_t wv_err = cudaStreamSynchronize(stream);
      TORCH_CHECK(wv_err == cudaSuccess,
                  "wvSplitKrc: failed to zero the split-K workspace pool: ",
                  cudaGetErrorString(wv_err));
      P.glbl_stride = wv_gf;
      P.cntr_stride = wv_ci;
      P.glbl = std::move(glbl_new);
      P.cntr = std::move(cntr_new);
    }

    int wv_slot = -1;
    auto slot_it = P.slot_of.find(stream);
    if (slot_it != P.slot_of.end()) {
      wv_slot = slot_it->second;
    } else if (P.next_slot < kWvSlots) {
      wv_slot = P.next_slot++;
      P.slot_of.emplace(stream, wv_slot);
    }

    if (wv_slot >= 0) {
      glbl = P.glbl.data_ptr<float>() + wv_slot * P.glbl_stride;
      cntr = P.cntr.data_ptr<int>() + wv_slot * P.cntr_stride;
    } else {
      spill_glbl = torch::zeros(
          wv_gf,
          torch::TensorOptions().dtype(torch::kFloat32).device(in_a.device()));
      spill_cntr = torch::zeros(
          wv_ci,
          torch::TensorOptions().dtype(torch::kInt).device(in_a.device()));
      glbl = spill_glbl.data_ptr<float>();
      cntr = spill_cntr.data_ptr<int>();
    }
  }

#define WVSPLITKrc(_N, _GrpsShrB, _CHUNKK)                                     \
  {                                                                            \
    dim3 block(64, 4);                                                         \
    if constexpr (_DTRMNSTC)                                                   \
      wvSplitKrc_<fptype, 64, 16, 4, 8, 1, _N, _GrpsShrB, _CHUNKK, 1>          \
          <<<grid, block, 0, stream>>>(N_in, K_in, Kap_in, M_in, Bx_in, By_in, \
                                       af4, bf4, biasf4, glbl, cntr, c,        \
                                       CuCount);                               \
    else                                                                       \
      wvSplitKrc_<fptype, 64, 16, 4, 8, 1, _N, _GrpsShrB, _CHUNKK, 0>          \
          <<<grid, block, 0, stream>>>(N_in, K_in, Kap_in, M_in, Bx_in, By_in, \
                                       af4, bf4, biasf4, glbl, cntr, c,        \
                                       CuCount);                               \
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(in_a.scalar_type(), "wvSplitKrc", [&] {
    using fptype = typename scalar<scalar_t>::type;
    const fptype* af4 = reinterpret_cast<const fptype*>(in_a.data_ptr());
    const fptype* bf4 = reinterpret_cast<const fptype*>(in_b.data_ptr());
    const fptype* biasf4 =
        (in_bias.has_value() && in_bias->numel() > 0)
            ? reinterpret_cast<const fptype*>(in_bias->data_ptr())
            : nullptr;
    fptype* c = reinterpret_cast<fptype*>(out_c.data_ptr());

    switch (N_p2) {
      case 16:
        WVSPLITKrc(16, 1, 1) break;
      case 32:
        if (chunkk == 2) WVSPLITKrc(32, 2, 2) else WVSPLITKrc(32, 2, 1) break;
      case 64:
        if (chunkk == 2) WVSPLITKrc(64, 4, 2) else WVSPLITKrc(64, 4, 1) break;
      case 128:
        if (chunkk == 2) WVSPLITKrc(128, 4, 2) else WVSPLITKrc(128, 4, 1) break;
      default:
        throw std::runtime_error(
            "Unsupported N value: " + std::to_string(M_in) + "," +
            std::to_string(K_in) + "," + std::to_string(N_in));
    }
  });
  const auto launch_error = hipGetLastError();
  TORCH_CHECK(launch_error == hipSuccess, "wvSplitKrc HIP launch failed: ",
              hipGetErrorString(launch_error));
  return out_c;
}
