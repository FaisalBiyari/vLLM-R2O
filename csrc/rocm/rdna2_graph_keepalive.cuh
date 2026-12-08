// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <torch/all.h>

// Each GPTQ invocation owns its output. The former process-wide persistent
// slots aliased simultaneously live results, retained old allocations forever,
// and could overwrite graph storage from eager calls or other streams.
//
// Use PyTorch's stream-aware caching allocator, including its graph-private
// pool during capture. The returned tensor owns its allocation; graph memory
// follows the graph/pool lifetime, not a process-global keepalive vector.
// No manual HIP allocation, forced stream synchronization or capture-state
// query is needed. Normal PyTorch cross-stream ordering rules still apply.
//
// The old gfx1030 workaround was introduced after mixed-prefill graph replay
// corruption. The independent-output implementation must be qualified on
// hardware before enabling the native GPTQ path under managed graph serving.
inline at::Tensor rdna2_owned_zeros(at::IntArrayRef shape,
                                    const at::TensorOptions& opts) {
  return torch::zeros(shape, opts);
}
