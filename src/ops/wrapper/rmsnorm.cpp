// ninfer::ops - rmsnorm wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/gated_rmsnorm.h"

#include "ops/launcher/rmsnorm.h" // detail::rmsnorm_launch

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t, const char* label) {
    bool has_zero = false;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument(std::string("rmsnorm: ") + label +
                                        " dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { has_zero = true; }
    }
    if (has_zero) { return 0; }

    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("rmsnorm: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

void require_same_shape(const Tensor& a, const Tensor& b, const char* b_label) {
    for (int d = 0; d < 4; ++d) {
        if (a.ne[d] != b.ne[d]) {
            throw std::invalid_argument(std::string("rmsnorm: x/") + b_label +
                                        " shapes must match");
        }
    }
}

} // namespace

namespace {

void rmsnorm_impl(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                  const Tensor* z, bool sigmoid_gate, Tensor& out, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        (z != nullptr && z->dtype != DType::BF16)) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out must be BF16");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("rmsnorm: eps must be positive and finite");
    }

    const std::int64_t n = numel_allow_zero(x, "x");
    (void)numel_allow_zero(out, "out");
    (void)numel_allow_zero(weight, "weight");
    require_same_shape(x, out, "out");
    if (z != nullptr) {
        (void)numel_allow_zero(*z, "z");
        require_same_shape(x, *z, "z");
    }
    if (weight.ne[0] != x.ne[0] || weight.ne[1] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument("rmsnorm: weight must be 1-D with ne[0] == x.ne[0]");
    }
    if (n == 0) { return; }
    const std::int64_t rows = n / x.ne[0];
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }

    if (!x.is_contiguous() || !weight.is_contiguous() || !out.is_contiguous() ||
        (z != nullptr && !z->is_contiguous())) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out must be contiguous");
    }
    if (x.data == nullptr || weight.data == nullptr || out.data == nullptr ||
        (z != nullptr && z->data == nullptr)) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out data must be non-null");
    }

    detail::rmsnorm_launch(x, weight, eps, unit_offset, z, sigmoid_gate, out, stream);
}

} // namespace

void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             cudaStream_t stream) {
    rmsnorm_impl(x, weight, eps, unit_offset, nullptr, false, out, stream);
}

void rmsnorm_pair(const Tensor& x0, const Tensor& weight0, Tensor& out0, const Tensor& x1,
                  const Tensor& weight1, Tensor& out1, float eps, bool unit_offset,
                  cudaStream_t stream) {
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("rmsnorm_pair: eps must be positive and finite");
    }
    const auto require_pair = [&](const Tensor& x, const Tensor& weight, const Tensor& out,
                                  const char* which) {
        if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || out.dtype != DType::BF16) {
            throw std::invalid_argument(std::string("rmsnorm_pair: ") + which +
                                        " must be BF16");
        }
        for (int d = 0; d < 4; ++d) {
            if (x.ne[d] != out.ne[d]) {
                throw std::invalid_argument(std::string("rmsnorm_pair: ") + which +
                                            " x/out shapes must match");
            }
        }
        if (weight.ne[0] != x.ne[0] || weight.ne[1] != 1 || weight.ne[2] != 1 ||
            weight.ne[3] != 1) {
            throw std::invalid_argument(std::string("rmsnorm_pair: ") + which +
                                        " weight must be 1-D with ne[0] == x.ne[0]");
        }
        if (!x.is_contiguous() || !weight.is_contiguous() || !out.is_contiguous()) {
            throw std::invalid_argument(std::string("rmsnorm_pair: ") + which +
                                        " tensors must be contiguous");
        }
        if (x.data == nullptr || weight.data == nullptr || out.data == nullptr) {
            throw std::invalid_argument(std::string("rmsnorm_pair: ") + which +
                                        " data must be non-null");
        }
    };
    require_pair(x0, weight0, out0, "the first");
    require_pair(x1, weight1, out1, "the second");
    if (x0.ne[0] != x1.ne[0]) {
        throw std::invalid_argument("rmsnorm_pair: both pairs must share ne[0]");
    }
    if (numel_allow_zero(x0, "x") == 0 || numel_allow_zero(x1, "x") == 0) { return; }
    detail::rmsnorm_pair_launch(x0, weight0, out0, x1, weight1, out1, eps, unit_offset, stream);
}

void gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, GateActivation gate,
                   float eps, Tensor& out, cudaStream_t stream) {
    rmsnorm_impl(x, weight, eps, false, &z, gate == GateActivation::Sigmoid, out, stream);
}

} // namespace ninfer::ops
