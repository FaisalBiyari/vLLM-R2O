// R2O wrapper for the canonical upstream-derived QuickReduce implementation.
// See docs/R2O_THIRD_PARTY.md for provenance and pending distribution review.

#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <pybind11/stl.h>

int64_t init_custom_qr(
    int64_t rank,
    int64_t world_size,
    std::optional<int64_t> qr_max_size
);

void qr_destroy(int64_t ptr);
void qr_quiesce(int64_t ptr);
void qr_close_peers(int64_t ptr);

torch::Tensor qr_get_handle(int64_t ptr);

void qr_open_handles(
    int64_t ptr,
    const std::vector<torch::Tensor>& handles,
    const std::vector<std::string>& peer_bus_ids
);

void qr_all_reduce(
    int64_t ptr,
    torch::Tensor& inp,
    torch::Tensor& out,
    int64_t quant_level,
    bool cast_bf2half
);

int64_t qr_max_size();
int64_t qr_abi_version();
std::string qr_profile();
std::string qr_device_identity(int64_t device);
bool qr_peer_access(int64_t device, const std::string& peer_bus_id);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_custom_qr", &init_custom_qr, pybind11::arg("rank"),
          pybind11::arg("world_size"),
          pybind11::arg("qr_max_size") = pybind11::none());

    m.def("qr_destroy", &qr_destroy);
    m.def("qr_get_handle", &qr_get_handle);
    m.def("qr_open_handles", &qr_open_handles);
    m.def("qr_all_reduce", &qr_all_reduce);
    m.def("qr_max_size", &qr_max_size);
    m.def("qr_abi_version", &qr_abi_version);
    m.def("qr_profile", &qr_profile);
    m.def("qr_device_identity", &qr_device_identity);
    m.def("qr_peer_access", &qr_peer_access);
    m.def("qr_quiesce", &qr_quiesce);
    m.def("qr_close_peers", &qr_close_peers);
}
