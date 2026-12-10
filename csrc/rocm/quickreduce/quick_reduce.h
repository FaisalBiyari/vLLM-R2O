// Modified by the R2O fork from the pinned upstream vLLM source.
// Preserve upstream and third-party notices; see docs/R2O_THIRD_PARTY.md.

#pragma once

#include <algorithm>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>
#include <hip/hip_runtime.h>
#include "quick_reduce_impl.cuh"

#define HIP_CHECK(err)                                                     \
  do {                                                                     \
    hipError_t err_ = (err);                                               \
    if (err_ != hipSuccess) {                                              \
      std::printf("HIP error %d at %s:%d. %s\n", err_, __FILE__, __LINE__, \
                  hipGetErrorString(err_));                                \
      throw std::runtime_error("HIP error");                               \
    }                                                                      \
  } while (0)

namespace quickreduce {
using fptr_t = int64_t;
static_assert(sizeof(void*) == sizeof(fptr_t));

template <typename AllReduceKernel, typename T>
__global__ __quickreduce_launch_bounds_two_shot__ static void
allreduce_prototype_twoshot(T const* A, T* B, uint32_t N, uint32_t num_blocks,
                            int rank, uint8_t** dbuffer_list,
                            uint32_t data_offset, uint32_t* d_flag_counters,
                            int64_t data_size_per_phase) {
  int block = blockIdx.x;
  int grid = gridDim.x;

  // Each slot advances once per tile. The two-phase handshake prevents a
  // peer from lapping a slot, so unsigned wrap differs from its predecessor.
  uint32_t flag_color = d_flag_counters[blockIdx.x];

  while (block < num_blocks) {
    AllReduceKernel::run(A, B, N, block, rank, dbuffer_list, data_offset,
                         flag_color, data_size_per_phase);
    block += grid;
    flag_color++;
  }
  // All threads compute the same final value; one writer per block is enough.
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    d_flag_counters[blockIdx.x] = flag_color;
  }
}

#define TWOSHOT_DISPATCH(__codec)                                           \
  if (world_size == 2) {                                                    \
    using LineCodec = __codec<T, 2>;                                        \
    using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;   \
    hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),   \
                       dim3(grid), dim3(kBlockTwoShot), 0, stream, A, B, N, \
                       num_blocks, rank, dbuffer_list, data_offset,         \
                       d_flag_counters, this->phase_buffer_bytes);          \
  } else if (world_size == 4) {                                             \
    using LineCodec = __codec<T, 4>;                                        \
    using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;   \
    hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),   \
                       dim3(grid), dim3(kBlockTwoShot), 0, stream, A, B, N, \
                       num_blocks, rank, dbuffer_list, data_offset,         \
                       d_flag_counters, this->phase_buffer_bytes);          \
  } else if (world_size == 8) {                                             \
    using LineCodec = __codec<T, 8>;                                        \
    using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;   \
    hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),   \
                       dim3(grid), dim3(kBlockTwoShot), 0, stream, A, B, N, \
                       num_blocks, rank, dbuffer_list, data_offset,         \
                       d_flag_counters, this->phase_buffer_bytes);          \
  }

// INT3 only retains good performance on TP2 (world_size == 2). On TP4/TP8
// the 3-bit codec's pack/unpack overhead outweighs the reduced communication
// volume, so INT3 is restricted to a TP2-only dispatch here.
#define TWOSHOT_DISPATCH_TP2_ONLY(__codec)                                  \
  if (world_size == 2) {                                                    \
    using LineCodec = __codec<T, 2>;                                        \
    using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;   \
    hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),   \
                       dim3(grid), dim3(kBlockTwoShot), 0, stream, A, B, N, \
                       num_blocks, rank, dbuffer_list, data_offset,         \
                       d_flag_counters, this->phase_buffer_bytes);          \
  } else {                                                                  \
    throw std::runtime_error(                                               \
        "INT3 quick all-reduce is only supported for world_size == 2 "      \
        "(TP2); use INT4/NONE for larger world sizes.");                    \
  }

enum QuickReduceQuantLevel {
  // Keep these ids in sync with Python QuickReduceRegime enum.
  F16 = 0,   // full-precision fp16/bf16 communication
  INT8 = 1,  // symmetric int8 + per-block scale
  INT6 = 2,  // symmetric int6 + per-block scale
  INT4 = 3,  // symmetric int4 + per-block scale
  INT3 = 4,  // symmetric int3 + per-block scale (TP2 only)
};

struct DeviceComms {
  static constexpr int64_t kDefaultMaxBytes = int64_t{1} << 31;
  static constexpr int kMaxWorldSize = 8;

  int64_t kMaxProblemSize = kDefaultMaxBytes;
  int64_t phase_buffer_bytes = 0;
  bool initialized = false;
  bool peers_open = false;
  bool stream_bound = false;
  bool launched = false;
  bool event_recorded = false;
  bool poisoned = false;
  int device_index = -1;
  int world_size = 1;
  int rank = 0;
  hipStream_t stream = nullptr;
  hipEvent_t completion = nullptr;
  uint32_t* d_flag_counters = nullptr;
  uint8_t* dbuffer = nullptr;
  uint8_t** dbuffer_list = nullptr;
  hipIpcMemHandle_t buffer_ipc_handle{};
  std::vector<uint8_t*> buffer_list;
  uint32_t data_offset = 0;

  DeviceComms() = default;
  DeviceComms(const DeviceComms&) = delete;
  DeviceComms& operator=(const DeviceComms&) = delete;

  // Live contexts remain in the registry until explicit coordinated teardown.
  // This destructor normally only runs after destroy(), or failed local init.
  ~DeviceComms() noexcept { release_local_noexcept(); }

  void init(int size, int local_rank, std::optional<int64_t> max_bytes) {
    if (size != 2 && size != 4 && size != 8) {
      throw std::invalid_argument("QuickReduce: world size must be 2, 4 or 8");
    }
    if (local_rank < 0 || local_rank >= size) {
      throw std::invalid_argument("QuickReduce: invalid rank");
    }
    kMaxProblemSize = max_bytes.value_or(kDefaultMaxBytes);
    if (kMaxProblemSize <= 0 || kMaxProblemSize > kDefaultMaxBytes ||
        kMaxProblemSize % 16 != 0) {
      throw std::invalid_argument(
          "QuickReduce: capacity must be a positive multiple of 16 bytes "
          "and at most 2 GiB");
    }
    HIP_CHECK(hipGetDevice(&device_index));
    world_size = size;
    rank = local_rank;
    buffer_list.assign(world_size, nullptr);
    const int64_t flags_bytes =
        2 * world_size * kMaxNumBlocks * sizeof(uint32_t);
    phase_buffer_bytes =
        ((kMaxProblemSize + kTileSize - 1) / kTileSize) * kTileSize;
    const int64_t total_bytes = flags_bytes + 2 * phase_buffer_bytes;
    data_offset = static_cast<uint32_t>(flags_bytes);
    HIP_CHECK(hipExtMallocWithFlags(
        reinterpret_cast<void**>(&dbuffer), total_bytes, hipDeviceMallocUncached));
    HIP_CHECK(hipMemset(dbuffer, 0, flags_bytes));
    HIP_CHECK(hipMalloc(&d_flag_counters, kMaxNumBlocks * sizeof(uint32_t)));
    const std::vector<uint32_t> initial_colors(kMaxNumBlocks, 1u);
    HIP_CHECK(hipMemcpy(d_flag_counters, initial_colors.data(),
                        kMaxNumBlocks * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&dbuffer_list, world_size * sizeof(uint8_t*)));
    HIP_CHECK(hipIpcGetMemHandle(&buffer_ipc_handle, dbuffer));
    HIP_CHECK(hipEventCreateWithFlags(&completion, hipEventDisableTiming));
    initialized = true;
  }

  void open_ipc_handles(const std::vector<hipIpcMemHandle_t>& handles) {
    if (!initialized || peers_open || has_imports() ||
        handles.size() != static_cast<size_t>(world_size)) {
      throw std::runtime_error("QuickReduce: invalid IPC initialization state");
    }
    for (int i = 0; i < world_size; ++i) {
      if (i == rank) {
        buffer_list[i] = dbuffer;
      } else {
        HIP_CHECK(hipIpcOpenMemHandle(
            reinterpret_cast<void**>(&buffer_list[i]), handles[i],
            hipIpcMemLazyEnablePeerAccess));
      }
    }
    HIP_CHECK(hipMemcpy(dbuffer_list, buffer_list.data(),
                        world_size * sizeof(uint8_t*), hipMemcpyHostToDevice));
    peers_open = true;
  }

  bool has_imports() const {
    for (int i = 0; i < static_cast<int>(buffer_list.size()); ++i) {
      if (i != rank && buffer_list[i] != nullptr) return true;
    }
    return false;
  }

  void quiesce() {
    if (!launched) return;
    if (event_recorded) {
      HIP_CHECK(hipEventSynchronize(completion));
    } else {
      HIP_CHECK(hipStreamSynchronize(stream));
    }
    launched = false;
  }

  void close_peers() {
    quiesce();
    peers_open = false;
    hipError_t first_error = hipSuccess;
    for (int i = 0; i < static_cast<int>(buffer_list.size()); ++i) {
      if (i == rank || buffer_list[i] == nullptr) continue;
      const hipError_t error = hipIpcCloseMemHandle(buffer_list[i]);
      if (error == hipSuccess) {
        buffer_list[i] = nullptr;
      } else if (first_error == hipSuccess) {
        first_error = error;
      }
    }
    HIP_CHECK(first_error);
  }

  void destroy() {
    quiesce();
    if (has_imports()) {
      throw std::runtime_error(
          "QuickReduce: close peer mappings before destroying the exporter");
    }
    if (d_flag_counters != nullptr) {
      HIP_CHECK(hipFree(d_flag_counters));
      d_flag_counters = nullptr;
    }
    if (dbuffer_list != nullptr) {
      HIP_CHECK(hipFree(dbuffer_list));
      dbuffer_list = nullptr;
    }
    if (dbuffer != nullptr) {
      HIP_CHECK(hipFree(dbuffer));
      dbuffer = nullptr;
    }
    if (completion != nullptr) {
      HIP_CHECK(hipEventDestroy(completion));
      completion = nullptr;
    }
    initialized = false;
    peers_open = false;
  }

  void release_local_noexcept() noexcept {
    if (has_imports() || launched) return;
    int previous_device = -1;
    if (device_index >= 0) {
      if (hipGetDevice(&previous_device) != hipSuccess ||
          hipSetDevice(device_index) != hipSuccess) return;
    }
    if (d_flag_counters != nullptr) (void)hipFree(d_flag_counters);
    if (dbuffer_list != nullptr) (void)hipFree(dbuffer_list);
    if (dbuffer != nullptr) (void)hipFree(dbuffer);
    if (completion != nullptr) (void)hipEventDestroy(completion);
    if (previous_device >= 0) (void)hipSetDevice(previous_device);
  }

  template <typename T, bool cast_bf2half>
  void allreduce(T const* A, T* B, uint32_t N, int quant_level,
                 hipStream_t current_stream) {
    if (!initialized || !peers_open || poisoned) {
      throw std::runtime_error("QuickReduce: communicator is not ready");
    }
    if (stream_bound && stream != current_stream) {
      throw std::runtime_error("QuickReduce: changing streams is not supported");
    }
    stream = current_stream;
    stream_bound = true;
    launched = true;
    event_recorded = false;
    const uint32_t msg_size = N * sizeof(T);
    const uint32_t num_blocks = divceil(msg_size, kTileSize);
    const uint32_t grid = std::min<uint32_t>(kMaxNumBlocks, num_blocks);
    try {
      switch (quant_level) {
        case QuickReduceQuantLevel::F16:
          TWOSHOT_DISPATCH(CodecFP)
          break;
        case QuickReduceQuantLevel::INT8:
          TWOSHOT_DISPATCH(CodecQ8)
          break;
        case QuickReduceQuantLevel::INT6:
          TWOSHOT_DISPATCH(CodecQ6)
          break;
        case QuickReduceQuantLevel::INT4:
          TWOSHOT_DISPATCH(CodecQ4)
          break;
        case QuickReduceQuantLevel::INT3:
          TWOSHOT_DISPATCH_TP2_ONLY(CodecQ3)
          break;
        default:
          throw std::invalid_argument("QuickReduce: invalid codec");
      }
      HIP_CHECK(hipGetLastError());
      HIP_CHECK(hipEventRecord(completion, stream));
      event_recorded = true;
    } catch (...) {
      poisoned = true;
      throw;
    }
  }
};
}  // namespace quickreduce
