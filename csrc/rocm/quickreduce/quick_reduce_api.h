// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <torch/types.h>

#include "quick_reduce.h"

namespace {

#ifdef R2O_QUICKREDUCE_GFX1030
constexpr int64_t kQrProfileMaxBytes = 327680;
#else
constexpr int64_t kQrProfileMaxBytes =
    quickreduce::DeviceComms::kDefaultMaxBytes;
#endif

class QuickReduceDeviceGuard {
 public:
  explicit QuickReduceDeviceGuard(int device) {
    HIP_CHECK(hipGetDevice(&previous_));
    HIP_CHECK(hipSetDevice(device));
  }
  ~QuickReduceDeviceGuard() noexcept { (void)hipSetDevice(previous_); }

 private:
  int previous_ = -1;
};

struct QuickReduceRegistry {
  std::mutex mutex;
  int64_t next_id = 1;
  std::unordered_map<int64_t, std::unique_ptr<quickreduce::DeviceComms>> contexts;
};

QuickReduceRegistry& qr_registry() {
  // Unclosed IPC exporters must outlive Python finalizers and peer mappings.
  // Only the explicit distributed shutdown protocol may release them.
  static auto* registry = new QuickReduceRegistry;
  return *registry;
}

quickreduce::DeviceComms& qr_lookup(int64_t handle) {
  auto& contexts = qr_registry().contexts;
  const auto found = contexts.find(handle);
  TORCH_CHECK(handle > 0 && found != contexts.end(),
              "QuickReduce: invalid or stale communicator handle");
  return *found->second;
}

void qr_require_eager(hipStream_t stream) {
  hipStreamCaptureStatus status;
  HIP_CHECK(hipStreamIsCapturing(stream, &status));
  TORCH_CHECK(status == hipStreamCaptureStatusNone,
              "QuickReduce: graph capture is not qualified");
}

void qr_validate_device(int64_t device) {
  int count = 0;
  HIP_CHECK(hipGetDeviceCount(&count));
  TORCH_CHECK(device >= 0 && device < count,
              "QuickReduce: invalid visible device ordinal");
}

void qr_require_arch(int device) {
  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, device));
  std::string arch(properties.gcnArchName);
  arch = arch.substr(0, arch.find(':'));
#ifdef R2O_QUICKREDUCE_GFX1030
  TORCH_CHECK(arch == "gfx1030",
              "QuickReduce: gfx1030 module requires runtime gfx1030");
#else
  TORCH_CHECK(arch == "gfx942" || arch == "gfx950",
              "QuickReduce: built-in module requires runtime gfx942 or gfx950");
#endif
}

}  // namespace

int64_t qr_abi_version() { return 1; }

std::string qr_profile() {
#ifdef R2O_QUICKREDUCE_GFX1030
  return "gfx1030-fp16-fp-v1";
#else
  return "rocm-fp16-bf16-v1";
#endif
}

std::string qr_device_identity(int64_t device) {
  qr_validate_device(device);
  char bus_id[64]{};
  HIP_CHECK(hipDeviceGetPCIBusId(bus_id, sizeof(bus_id),
                                static_cast<int>(device)));
  std::string identity(bus_id);
  std::transform(identity.begin(), identity.end(), identity.begin(),
                 [](unsigned char value) { return std::tolower(value); });
  return identity;
}

bool qr_peer_access(int64_t device, const std::string& peer_bus_id) {
  qr_validate_device(device);
  int peer = -1;
  if (hipDeviceGetByPCIBusId(&peer, peer_bus_id.c_str()) != hipSuccess ||
      peer == device) {
    return false;
  }
  int access = 0;
  int atomics = 0;
  if (hipDeviceCanAccessPeer(&access, static_cast<int>(device), peer) !=
          hipSuccess ||
      access != 1) {
    return false;
  }
  return hipDeviceGetP2PAttribute(&atomics, hipDevP2PAttrNativeAtomicSupported,
                                  static_cast<int>(device), peer) == hipSuccess &&
         atomics == 1;
}

quickreduce::fptr_t init_custom_qr(int64_t rank, int64_t world_size,
                                  std::optional<int64_t> max_bytes) {
  TORCH_CHECK(world_size == 2 || world_size == 4 || world_size == 8,
              "QuickReduce: world size must be 2, 4 or 8");
#ifdef R2O_QUICKREDUCE_GFX1030
  TORCH_CHECK(world_size == 2 || world_size == 4,
              "QuickReduce: gfx1030 supports only world size 2 or 4");
#endif
  TORCH_CHECK(rank >= 0 && rank < world_size, "QuickReduce: invalid rank");
  const int64_t capacity = max_bytes.value_or(kQrProfileMaxBytes);
  TORCH_CHECK(capacity > 0 && capacity % 16 == 0 &&
                  capacity <= kQrProfileMaxBytes,
              "QuickReduce: invalid byte capacity");
  int device = -1;
  HIP_CHECK(hipGetDevice(&device));
  qr_require_arch(device);
  qr_require_eager(R2O_QR_CURRENT_STREAM());
  auto context = std::make_unique<quickreduce::DeviceComms>();
  context->init(static_cast<int>(world_size), static_cast<int>(rank), capacity);
  auto& registry = qr_registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  TORCH_CHECK(registry.next_id < std::numeric_limits<int64_t>::max(),
              "QuickReduce: communicator handle space exhausted");
  const int64_t handle = registry.next_id++;
  registry.contexts.emplace(handle, std::move(context));
  return handle;
}

torch::Tensor qr_get_handle(quickreduce::fptr_t handle) {
  std::lock_guard<std::mutex> lock(qr_registry().mutex);
  auto& context = qr_lookup(handle);
  TORCH_CHECK(context.initialized, "QuickReduce: communicator is not initialized");
  auto result = torch::empty(
      {static_cast<int64_t>(sizeof(hipIpcMemHandle_t))},
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
  std::memcpy(result.data_ptr(), &context.buffer_ipc_handle,
              sizeof(hipIpcMemHandle_t));
  return result;
}

void qr_open_handles(quickreduce::fptr_t handle,
                     const std::vector<torch::Tensor>& handles,
                     const std::vector<std::string>& peer_bus_ids) {
  std::lock_guard<std::mutex> lock(qr_registry().mutex);
  auto& context = qr_lookup(handle);
  QuickReduceDeviceGuard device_guard(context.device_index);
  qr_require_eager(R2O_QR_CURRENT_STREAM());
  TORCH_CHECK(handles.size() == static_cast<size_t>(context.world_size) &&
                  peer_bus_ids.size() == handles.size(),
              "QuickReduce: IPC handles and peer identities must match world size");
  TORCH_CHECK(peer_bus_ids[context.rank] ==
                  qr_device_identity(context.device_index),
              "QuickReduce: local peer identity does not match communicator");
  std::unordered_set<std::string> identities;
  std::vector<hipIpcMemHandle_t> native_handles(handles.size());
  for (size_t i = 0; i < handles.size(); ++i) {
    int visible_peer = -1;
    TORCH_CHECK(hipDeviceGetByPCIBusId(&visible_peer, peer_bus_ids[i].c_str()) ==
                    hipSuccess &&
                    identities.insert(qr_device_identity(visible_peer)).second,
                "QuickReduce: peer identities must be visible and unique");
    if (i != static_cast<size_t>(context.rank)) {
      TORCH_CHECK(qr_peer_access(context.device_index, peer_bus_ids[i]),
                  "QuickReduce: peer access and native atomics are required");
    }
    const auto& tensor = handles[i];
    TORCH_CHECK(tensor.device().is_cpu() &&
                    tensor.scalar_type() == at::ScalarType::Byte &&
                    tensor.layout() == c10::kStrided && tensor.dim() == 1 &&
                    tensor.is_contiguous() &&
                    tensor.numel() == static_cast<int64_t>(sizeof(hipIpcMemHandle_t)),
                "QuickReduce: IPC handle must be a contiguous CPU uint8 vector "
                "with the exact native handle length");
    std::memcpy(&native_handles[i], tensor.data_ptr(), sizeof(hipIpcMemHandle_t));
    for (size_t j = 0; j < i; ++j) {
      TORCH_CHECK(std::memcmp(&native_handles[i], &native_handles[j],
                              sizeof(hipIpcMemHandle_t)) != 0,
                  "QuickReduce: duplicate IPC handles are not allowed");
    }
  }
  TORCH_CHECK(std::memcmp(&native_handles[context.rank],
                          &context.buffer_ipc_handle,
                          sizeof(hipIpcMemHandle_t)) == 0,
              "QuickReduce: local IPC handle does not match communicator");
  context.open_ipc_handles(native_handles);
}

void qr_all_reduce(quickreduce::fptr_t handle, torch::Tensor& input,
                   torch::Tensor& output, int64_t quant_level,
                   bool cast_bf2half) {
  std::lock_guard<std::mutex> lock(qr_registry().mutex);
  auto& context = qr_lookup(handle);
  TORCH_CHECK(context.initialized && context.peers_open && !context.poisoned,
              "QuickReduce: communicator is not ready");
  TORCH_CHECK(input.is_cuda() && output.is_cuda() &&
                  input.get_device() == context.device_index &&
                  output.device() == input.device(),
              "QuickReduce: input and output must use the communicator device");
  TORCH_CHECK(input.layout() == c10::kStrided &&
                  output.layout() == c10::kStrided &&
                  input.is_contiguous() && output.is_contiguous(),
              "QuickReduce: input and output must be contiguous strided tensors");
  TORCH_CHECK(input.scalar_type() == output.scalar_type() &&
                  (input.scalar_type() == at::ScalarType::Half ||
                   input.scalar_type() == at::ScalarType::BFloat16),
              "QuickReduce: input and output must have matching FP16/BF16 dtypes");
  TORCH_CHECK(input.sizes() == output.sizes(),
              "QuickReduce: input and output shapes must match");
  TORCH_CHECK(input.numel() > 0 &&
                  input.numel() <= context.kMaxProblemSize / input.element_size(),
              "QuickReduce: tensor byte size must be positive and within capacity");
  const auto bytes = input.numel() * input.element_size();
  const auto input_address = reinterpret_cast<uintptr_t>(input.data_ptr());
  const auto output_address = reinterpret_cast<uintptr_t>(output.data_ptr());
  TORCH_CHECK(bytes % 16 == 0 && input_address % 16 == 0 &&
                  output_address % 16 == 0,
              "QuickReduce: tensor bytes and addresses must be aligned to 16");
  TORCH_CHECK(input_address + bytes <= output_address ||
                  output_address + bytes <= input_address,
              "QuickReduce: input and output must not overlap");
  TORCH_CHECK(quant_level >= quickreduce::F16 &&
                  quant_level <= quickreduce::INT3 &&
                  (quant_level != quickreduce::INT3 || context.world_size == 2),
              "QuickReduce: invalid codec for this world size");
#ifdef R2O_QUICKREDUCE_GFX1030
  TORCH_CHECK(input.scalar_type() == at::ScalarType::Half &&
                  quant_level == quickreduce::F16 && !cast_bf2half,
              "QuickReduce: gfx1030 requires FP16, FP codec and no casting");
#endif
  QuickReduceDeviceGuard device_guard(context.device_index);
  auto stream = R2O_QR_CURRENT_STREAM();
  qr_require_eager(stream);
  if (input.scalar_type() == at::ScalarType::Half) {
    context.allreduce<half, false>(
        reinterpret_cast<const half*>(input.data_ptr()),
        reinterpret_cast<half*>(output.data_ptr()), input.numel(), quant_level,
        stream);
  } else if (cast_bf2half) {
    context.allreduce<half, true>(
        reinterpret_cast<const half*>(input.data_ptr()),
        reinterpret_cast<half*>(output.data_ptr()), input.numel(), quant_level,
        stream);
  } else {
    context.allreduce<quickreduce::nv_bfloat16, false>(
        reinterpret_cast<const quickreduce::nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<quickreduce::nv_bfloat16*>(output.data_ptr()),
        input.numel(), quant_level, stream);
  }
}

void qr_quiesce(quickreduce::fptr_t handle) {
  std::lock_guard<std::mutex> lock(qr_registry().mutex);
  auto& context = qr_lookup(handle);
  QuickReduceDeviceGuard device_guard(context.device_index);
  qr_require_eager(R2O_QR_CURRENT_STREAM());
  context.quiesce();
}

void qr_close_peers(quickreduce::fptr_t handle) {
  std::lock_guard<std::mutex> lock(qr_registry().mutex);
  auto& context = qr_lookup(handle);
  QuickReduceDeviceGuard device_guard(context.device_index);
  qr_require_eager(R2O_QR_CURRENT_STREAM());
  context.close_peers();
}

void qr_destroy(quickreduce::fptr_t handle) {
  if (handle == 0) return;
  auto& registry = qr_registry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  auto& context = qr_lookup(handle);
  QuickReduceDeviceGuard device_guard(context.device_index);
  qr_require_eager(R2O_QR_CURRENT_STREAM());
  context.poisoned = true;
  context.peers_open = false;
  context.destroy();
  registry.contexts.erase(handle);
}

int64_t qr_max_size() { return kQrProfileMaxBytes; }
