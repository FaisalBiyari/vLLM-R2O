// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <ATen/cuda/CUDAContext.h>

#include <string_view>

namespace vllm::rocm {

inline std::string_view canonical_arch_name(std::string_view name) {
  return name.substr(0, name.find(':'));
}

// PyTorch caches properties per device. Keep the runtime-reported name so an
// explicit HSA_OVERRIDE_GFX_VERSION remains effective.
inline std::string_view device_arch_name(int device) {
  return canonical_arch_name(
      at::cuda::getDeviceProperties(device)->gcnArchName);
}

// Callers must guard the owning tensor's device before using this helper.
inline std::string_view current_arch_name() {
  return canonical_arch_name(
      at::cuda::getCurrentDeviceProperties()->gcnArchName);
}

inline bool is_rdna_family(std::string_view name, std::string_view family) {
  // gfx1250 is CDNA5 despite its gfx12 prefix.
  return name != "gfx1250" && name.size() == family.size() + 2 &&
         name.substr(0, family.size()) == family &&
         name[family.size()] >= '0' && name[family.size()] <= '9' &&
         name[family.size() + 1] >= '0' && name[family.size() + 1] <= '9';
}

}  // namespace vllm::rocm
