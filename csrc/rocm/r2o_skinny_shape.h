// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>
#include <limits>

namespace vllm::rocm {

// Host arithmetic shared with dependency-light CPU regression tests.
// Bound products before multiplication: kernels use int32 offsets.
inline bool llmm1_shape_valid(int64_t m, int64_t k, int64_t n,
                              int64_t rows) {
  constexpr int64_t lim = std::numeric_limits<int>::max();
  return (rows == 2 || rows == 4 || rows == 8 || rows == 16) &&
         n == 1 && m >= rows && m % rows == 0 &&
         k > 0 && k <= 8192 && k % 8 == 0 && m <= lim / k;
}

inline bool wvsplitkrc_shape_valid(int64_t n, int64_t m, int64_t k,
                                  int64_t cu, int64_t device_cu) {
  constexpr int64_t lim = std::numeric_limits<int>::max();
  return n >= 10 && n <= 128 && m > 0 && m <= lim - 64 && m % 16 == 0 &&
         k > 512 && k <= lim - 512 && k % 8 == 0 &&
         m <= lim / k && n <= lim / k && n <= lim / m &&
         cu > 0 && cu <= device_cu && cu <= lim / 256;
}

}  // namespace vllm::rocm
