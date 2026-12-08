#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>

#ifdef USE_ROCM
#define R2O_QUICKREDUCE_GFX1030 1
#define R2O_QR_CURRENT_STREAM() at::cuda::getCurrentHIPStreamMasqueradingAsCUDA()
#include "../../../../csrc/rocm/quickreduce/quick_reduce_api.h"
#endif  // USE_ROCM
