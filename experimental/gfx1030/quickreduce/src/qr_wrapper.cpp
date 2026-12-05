#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <vector>

#include <pybind11/stl.h>

int64_t init_custom_qr(
    int64_t rank,
    int64_t world_size,
    std::optional<int64_t> qr_max_size
);

void qr_destroy(int64_t ptr);

torch::Tensor qr_get_handle(int64_t ptr);

void qr_open_handles(
    int64_t ptr,
    const std::vector<torch::Tensor>& handles
);

void qr_all_reduce(
    int64_t ptr,
    torch::Tensor& inp,
    torch::Tensor& out,
    int64_t quant_level,
    bool cast_bf2half
);

int64_t qr_max_size();

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "init_custom_qr",
        [](int64_t rank, int64_t world_size, int64_t max_size) {
            std::optional<int64_t> requested;
            if (max_size > 0) {
                requested = max_size;
            }
            return init_custom_qr(rank, world_size, requested);
        }
    );

    m.def("qr_destroy", &qr_destroy);
    m.def("qr_get_handle", &qr_get_handle);
    m.def("qr_open_handles", &qr_open_handles);
    m.def("qr_all_reduce", &qr_all_reduce);
    m.def("qr_max_size", &qr_max_size);
}
