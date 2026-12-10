// Modified by the R2O fork from the pinned upstream vLLM source.
// Preserve upstream and third-party notices; see docs/R2O_THIRD_PARTY.md.

#include <torch/all.h>
#include "core/registration.h"
#include <torch/library.h>
#include <torch/version.h>

#include <optional>
#include <string>
#include <vector>

#ifdef USE_ROCM
// Defined in custom_quickreduce.cu.
using fptr_t = int64_t;
fptr_t init_custom_qr(int64_t rank, int64_t world_size,
                      std::optional<int64_t> qr_max_size = std::nullopt);
void qr_destroy(fptr_t _fa);
torch::Tensor qr_get_handle(fptr_t _fa);
void qr_open_handles(fptr_t _fa, const std::vector<torch::Tensor>& handles,
                     const std::vector<std::string>& peer_bus_ids);
void qr_quiesce(fptr_t _fa);
void qr_close_peers(fptr_t _fa);
void qr_all_reduce(fptr_t _fa, torch::Tensor& inp, torch::Tensor& out,
                   int64_t quant_level, bool cast_bf2half = false);
int64_t qr_max_size();
int64_t qr_abi_version();
std::string qr_profile();
std::string qr_device_identity(int64_t device);
bool qr_peer_access(int64_t device, const std::string& peer_bus_id);
#endif

// Note on op signatures:
// The X_meta signatures are for the meta functions corresponding to op X.
// They must be kept in sync with the signature for X. Generally, only
// functions that return Tensors require a meta function.
//
// See the following links for detailed docs on op registration and function
// schemas.
// https://docs.google.com/document/d/1_W62p8WJOQQUzPsJYa7s701JXt0qf2OfLub2sbkHOaU/edit#heading=h.ptttacy8y1u9
// https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#annotations

#ifdef USE_ROCM
TORCH_LIBRARY_FRAGMENT(CONCAT(TORCH_EXTENSION_NAME, _custom_ar), custom_ar) {
  // Quick Reduce all-reduce kernels (ROCm-only; stays on legacy _C).
  custom_ar.def(
      "qr_all_reduce(int fa, Tensor inp, Tensor(a!) out, int quant_level, bool "
      "cast_bf2half) -> ()");
  custom_ar.impl("qr_all_reduce", torch::kCUDA, &qr_all_reduce);

  custom_ar.def("init_custom_qr", &init_custom_qr);
  custom_ar.def("qr_destroy", &qr_destroy);
  custom_ar.def("qr_get_handle", &qr_get_handle);

  custom_ar.def(
      "qr_open_handles(int _fa, Tensor[] handles, str[] peer_bus_ids) -> ()");
  custom_ar.impl("qr_open_handles", torch::kCPU, &qr_open_handles);

  custom_ar.def("qr_max_size", &qr_max_size);
  custom_ar.def("qr_abi_version", &qr_abi_version);
  custom_ar.def("qr_profile", &qr_profile);
  custom_ar.def("qr_device_identity", &qr_device_identity);
  custom_ar.def("qr_peer_access", &qr_peer_access);
  custom_ar.def("qr_quiesce", &qr_quiesce);
  custom_ar.def("qr_close_peers", &qr_close_peers);
}
#endif

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
