// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the wvSplitK skinny GEMM; kernels in skinny_gemms.cuh.
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "skinny_gemms.cuh"

torch::Tensor wvSplitK(const at::Tensor& in_a, const at::Tensor& in_b,
                       const std::optional<at::Tensor>& in_bias,
                       const int64_t CuCount) {
  TORCH_CHECK(in_a.is_cuda() && in_b.is_cuda() &&
                  in_a.device() == in_b.device(),
              "wvSplitK: operands must be on the same CUDA/HIP device");
  TORCH_CHECK(in_a.dim() == 2 && in_b.dim() == 2 &&
                  in_a.size(1) == in_b.size(1),
              "wvSplitK: expected matching 2D K dimensions");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_a));
  auto M_in = in_a.size(0);
  auto K_in = in_a.size(1);
  auto N_in = in_b.size(0);
  auto Kap_in = in_a.stride(0);
  auto Kbp_in = in_b.stride(0);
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

  // Keep upstream layout behavior on other architectures; the R2O wave32
  // path uses vectorized eight-element loads, including row padding.
  const auto* dprops = at::cuda::getCurrentDeviceProperties();
  const std::string guard_arch = dprops->gcnArchName;
  const bool is_gfx1030 = guard_arch.find("gfx1030") != std::string::npos;
  if (is_gfx1030) {
    constexpr int64_t limit = std::numeric_limits<int>::max();
    TORCH_CHECK(M_in > 0 && K_in > 0 && N_in >= 1 && N_in <= 25,
                "wvSplitK gfx1030: invalid M/K or batch outside 1..25");
    TORCH_CHECK(CuCount > 0 && CuCount <= limit / 4 &&
                    M_in <= limit - CuCount * 4 && M_in <= limit / N_in,
                "wvSplitK gfx1030: invalid CU count or output indexing");
    auto check_layout = [&](const at::Tensor& t) {
      const int64_t stride = t.stride(0), rows = t.size(0);
      TORCH_CHECK(t.stride(1) == 1 && stride >= K_in && stride % 8 == 0 &&
                      reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0 &&
                      rows <= limit / stride,
                  "wvSplitK gfx1030: invalid or unaligned operand layout");
      const auto required = static_cast<uint64_t>(rows * stride) +
                            static_cast<uint64_t>(t.storage_offset());
      TORCH_CHECK(required <= t.storage().nbytes() / t.element_size(),
                  "wvSplitK gfx1030: padded rows exceed backing storage");
    };
    check_layout(in_a);
    check_layout(in_b);
    if (in_bias.has_value() && in_bias->numel() > 0) {
      const auto& bias = *in_bias;
      TORCH_CHECK(bias.device() == in_a.device() &&
                      bias.scalar_type() == in_a.scalar_type() &&
                      bias.is_contiguous() &&
                      ((bias.dim() == 1 && bias.size(0) == M_in) ||
                       (bias.dim() == 2 && bias.size(1) == M_in &&
                        (bias.size(0) == 1 || bias.size(0) == N_in))),
                  "wvSplitK gfx1030: unsupported bias device, dtype or shape");
    }
  }

  auto out_c = torch::empty(
      {N_in, M_in},
      torch::TensorOptions().dtype(in_b.dtype()).device(in_b.device()));

  // gfx1030 (RDNA2, wave32) safety (R2O): the wave32 wvSplitK kernels exist in
  // this build, but gfx1030 may only dispatch to them when the build was
  // configured with VLLM_ROCM_GFX1030_WVSPLITK=1 (which also compiles them
  // under __HIP__GFX1X__). Without the opt-in, gfx1030 would otherwise fall
  // into the GFX9 wave64 path and hit a device-side assertion (GPU hang).
  {
    if (is_gfx1030 && !on_gfx1x()) {
      throw std::runtime_error(
          "wvSplitK: gfx1030 dispatch requires _rocm_C to be built with "
          "VLLM_ROCM_GFX1030_WVSPLITK=1 (wave32 RDNA2 path). Rebuild the "
          "_rocm_C extension with that environment variable set, or keep the "
          "M=1 LLMM1 decode path.");
    }
  }

  dim3 grid(CuCount);

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int max_lds_len = get_lds_size() / 2;

// WVSPLITK_CFG_AC arguments are: (THRDS, WVPRGRP, YTILE, UNRL, N, A_CHUNK).
//   THRDS   = wavefront width (32 on GFX11/GFX12, 64 on GFX9)
//   WVPRGRP = waves per group
//   YTILE   = output rows per thread tile
//   UNRL    = K-loop unroll factor
//   N       = batch size (passed through from the switch in wvSplitK)
//   A_CHUNK = elements per thread per load; above 8 it needs K % A_CHUNK == 0
#define WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, _YTILE, _UNRL, _N, _AC)             \
  {                                                                           \
    dim3 block(_THRDS, _WVPRGRP);                                             \
    int __wvPrGrp = mindiv(M_in, CuCount * _YTILE, _WVPRGRP);                 \
    if ((Kbp_in * N_in <= max_lds_len) && (M_in % _YTILE == 0))               \
      wvSplitK_hf_sml_<fptype, _THRDS, _YTILE, _WVPRGRP, _AC, _UNRL, _N>      \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,     \
                                       By_in, af4, bf4, biasf4, c, __wvPrGrp, \
                                       CuCount);                              \
    else if (Kbp_in * N_in <= max_lds_len * 1.2)                              \
      wvSplitK_hf_<fptype, _THRDS, _YTILE, _WVPRGRP, _AC, _UNRL, _N>          \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,     \
                                       By_in, af4, bf4, biasf4, c, __wvPrGrp, \
                                       CuCount);                              \
    else                                                                      \
      wvSplitK_hf_big_<fptype, _THRDS, _YTILE, _WVPRGRP, _AC, _UNRL, _N>      \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,     \
                                       By_in, af4, bf4, biasf4, c, __wvPrGrp, \
                                       CuCount);                              \
  }

#define WVSPLITK_CFG(_THRDS, _WVPRGRP, _YTILE, _UNRL, _N) \
  WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, _YTILE, _UNRL, _N, 8)

#define WVSPLIT_TILE_GENERIC(_THRDS, _WVPRGRP, _sYT, __N) \
  {                                                       \
    bool fit_lds = (Kbp_in * N_in <= max_lds_len);        \
    if (_sYT <= 1)                                        \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 1, 4, __N)           \
    else if ((__N == 1) || (!fit_lds) || (_sYT <= 4 * 2)) \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 2, 2, __N)           \
    else if (_sYT <= 4 * 3)                               \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 3, 2, __N)           \
    else if (__N == 4)                                    \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 4, 1, __N)           \
    else                                                  \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 4, 2, __N)           \
  }

// gfx1151 and the gfx1150 class take the tile that a sweep of every
// non-spilling (YTILE, UNRL, A_CHUNK, WVPRGRP) found within ~1% of the best
// one for nearly every (M, K, N) on that arch: 99.3-99.5% of the per-shape
// best on average (benchmarks/kernels/sweep_bf16_kernel.py). The other archs
// keep the generic rows.
#define WVSPLIT_TILE_CFG(_THRDS, _WVPRGRP, _sYT, __N)      \
  {                                                        \
    if constexpr (_THRDS == 32) {                          \
      if (on_gfx1151()) {                                  \
        if (K_in < 1024 || K_in % 16 != 0)                 \
          WVSPLITK_CFG(_THRDS, _WVPRGRP, 2, 4, __N)        \
        else                                               \
          WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, 1, 4, __N, 16) \
      } else if (on_gfx1150_class()) {                     \
        if (K_in % 16 != 0)                                \
          WVSPLITK_CFG(_THRDS, _WVPRGRP, 1, 4, __N)        \
        else if (_sYT <= 8)                                \
          WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, 1, 2, __N, 16) \
        else                                               \
          WVSPLITK_CFG_AC(_THRDS, _WVPRGRP, 2, 1, __N, 16) \
      } else                                               \
        WVSPLIT_TILE_GENERIC(_THRDS, _WVPRGRP, _sYT, __N)  \
    } else                                                 \
      WVSPLIT_TILE_GENERIC(_THRDS, _WVPRGRP, _sYT, __N)    \
  }

#define WVSPLIT_TILE(_sYT, __N)                                 \
  {                                                             \
    if (on_gfx1x()) { /* gfx11/GFX12, wave32 */                 \
      WVSPLIT_TILE_CFG(/*THRDS=*/32, /*WVPRGRP=*/16, _sYT, __N) \
    } else { /* GFX9, wave64 */                                 \
      WVSPLIT_TILE_CFG(/*THRDS=*/64, /*WVPRGRP=*/16, _sYT, __N) \
    }                                                           \
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(in_b.scalar_type(), "wvSplitK", [&] {
    using fptype = typename scalar<scalar_t>::type;
    fptype* af4 = reinterpret_cast<fptype*>(in_a.data_ptr());
    const fptype* bf4 = reinterpret_cast<const fptype*>(in_b.data_ptr());
    const fptype* biasf4 =
        (in_bias.has_value() && in_bias->numel() > 0)
            ? reinterpret_cast<const fptype*>(in_bias->data_ptr())
            : nullptr;
    fptype* c = reinterpret_cast<fptype*>(out_c.data_ptr());

    // first shoot for biggest tile-size that keeps all simd busy,
    // then cut the active waves to balance their distribution...
    int sYT = (M_in + CuCount * 4 - 1) / (CuCount * 4);

    switch (N_in) {
      case 1:
        WVSPLIT_TILE(sYT, 1)
        break;
      case 2:
        WVSPLIT_TILE(sYT, 2)
        break;
      case 3:
        WVSPLIT_TILE(sYT, 3)
        break;
      case 4:
        WVSPLIT_TILE(sYT, 4)
        break;
      case 5:
        WVSPLIT_TILE(sYT, 5)
        break;
      case 6:
        WVSPLIT_TILE(sYT, 6)
        break;
      case 7:
        WVSPLIT_TILE(sYT, 7)
        break;
      case 8:
        WVSPLIT_TILE(sYT, 8)
        break;
      case 9:
        WVSPLIT_TILE(sYT, 9)
        break;
      case 10:
        WVSPLIT_TILE(sYT, 10)
        break;
      case 11:
        WVSPLIT_TILE(sYT, 11)
        break;
      case 12:
        WVSPLIT_TILE(sYT, 12)
        break;
      case 13:
        WVSPLIT_TILE(sYT, 13)
        break;
      case 14:
        WVSPLIT_TILE(sYT, 14)
        break;
      case 15:
        WVSPLIT_TILE(sYT, 15)
        break;
      case 16:
        WVSPLIT_TILE(sYT, 16)
        break;
      case 17:
        WVSPLIT_TILE(sYT, 17)
        break;
      case 18:
        WVSPLIT_TILE(sYT, 18)
        break;
      case 19:
        WVSPLIT_TILE(sYT, 19)
        break;
      case 20:
        WVSPLIT_TILE(sYT, 20)
        break;
      case 21:
        WVSPLIT_TILE(sYT, 21)
        break;
      case 22:
        WVSPLIT_TILE(sYT, 22)
        break;
      case 23:
        WVSPLIT_TILE(sYT, 23)
        break;
      case 24:
        WVSPLIT_TILE(sYT, 24)
        break;
      case 25:
        WVSPLIT_TILE(sYT, 25)
        break;
      // opt-1b (2026-10-09, R2O): n=6..25 = MTP verify batches n = C x (1+K).
      // The kernel is batch-generic (weight-stationary: one launch reads the
      // weight once and streams all n rows; the runtime fit_lds check in
      // WVSPLITK_CFG picks the _sml/_big variant). Single launch at n>=6 was
      // previously impossible because this switch threw -> rocBLAS fallback
      // (3.7x slower per weight-byte).
      default:
        throw std::runtime_error(
            "Unsupported N value: " + std::to_string(M_in) + "," +
            std::to_string(K_in) + "," + std::to_string(N_in));
    }
  });
  const auto launch_error = hipGetLastError();
  TORCH_CHECK(launch_error == hipSuccess, "wvSplitK HIP launch failed: ",
              hipGetErrorString(launch_error));
  return out_c;
}
