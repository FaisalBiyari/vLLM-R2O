// Modified by the R2O fork from the pinned upstream vLLM source.
// Preserve upstream and third-party notices; see docs/R2O_THIRD_PARTY.md.

/*
 * Copyright (c) 2024, The vLLM team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Runtime dispatch for the ROCm paged attention kernels.
//
// The kernels themselves (and the expensive template instantiation they
// trigger) live in the generated attention_paged_attn_*.cu translation units,
// one per (dtype, kv-cache dtype, head size, block size) combination, so ninja
// compiles them in parallel instead of serializing the whole attention kernel
// set onto a single core. Those translation units, their prototypes and the
// dispatch below are all emitted from the variant list in
// csrc/rocm/generate_paged_attn.py.
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>

#include "arch_utils.h"
#include "attention_kernels.cuh"
#include "ops.h"

// One prototype per generated entry point.
#include "attention_paged_attn_entries.inc"

// gfx11/gfx12 (RDNA) need a different kernel set than gfx9 (CDNA). Keep this
// predicate in sync with the arch filter in CMakeLists.txt, which defines
// VLLM_ROCM_ATTN_NO_NAVI when no Navi arch is targeted.
bool is_navi_gpu() {
  const auto arch = vllm::rocm::current_arch_name();
  return vllm::rocm::is_rdna_family(arch, "gfx11") ||
         vllm::rocm::is_rdna_family(arch, "gfx12");
}

// clang-format off
void paged_attention(
    torch::Tensor& out,         // [num_seqs, num_heads, head_size]
    torch::Tensor& exp_sums,    // [num_seqs, num_heads, max_num_partitions]
    torch::Tensor& max_logits,  // [num_seqs, num_heads, max_num_partitions]
    torch::Tensor& tmp_out,     // [num_seqs, num_heads, max_num_partitions, head_size]
    torch::Tensor& query,       // [num_seqs, num_heads, head_size]
    torch::Tensor& key_cache,   // [num_blocks, num_heads, head_size/x, block_size, x]
    torch::Tensor& value_cache, // [num_blocks, num_heads, head_size, block_size]
    int64_t num_kv_heads, 
    double scale,
    torch::Tensor& block_tables, // [num_seqs, max_num_blocks_per_seq]
    torch::Tensor& seq_lens, // [num_seqs]
    const std::optional<torch::Tensor>& query_start_loc, // [num_seqs]
    int64_t block_size, int64_t max_seq_len,
    const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale,
    const std::optional<torch::Tensor>& fp8_out_scale,
    const std::string& mfma_type,
    bool use_interleaved_v_cache) {
  // clang-format on
  TORCH_CHECK(query.is_cuda(), "paged_attention: query must be on the GPU");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(query));
  TORCH_CHECK(vllm::rocm::current_arch_name() != "gfx1250",
              "paged_attention: gfx1250 is not supported by the custom ROCm "
              "attention kernels");
  bool is_navi = is_navi_gpu();
  const int head_size = query.size(2);
  // clang-format off
  #include "attention_paged_attn_dispatch.inc"
  // clang-format on
}

#undef ATTN_ENTRY
#undef ATTN_FWD
#undef ATTN_PARAMS
