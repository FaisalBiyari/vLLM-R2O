// Modified by the R2O fork from the pinned upstream vLLM source.
// Preserve upstream and third-party notices; see docs/R2O_THIRD_PARTY.md.

#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>

#ifdef USE_ROCM
#define R2O_QR_CURRENT_STREAM() at::cuda::getCurrentHIPStreamMasqueradingAsCUDA()
#include "quick_reduce_api.h"
#endif  // USE_ROCM
