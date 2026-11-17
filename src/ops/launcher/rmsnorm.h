#pragma once

// ninfer::ops::detail - private launch prototype for rmsnorm.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// A non-null z gates the output with SiLU(z), or with sigmoid(z) when sigmoid_gate is set.
void rmsnorm_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                    const Tensor* z, bool sigmoid_gate, Tensor& out, cudaStream_t stream);

// Two ungated norms of the same geometry (x0/weight0 -> out0, x1/weight1 -> out1) in one launch
// where the device has a shared row kernel for it; otherwise it issues the two `rmsnorm_launch`
// calls, so a caller never has to know which happened. Results are the two calls' results.
void rmsnorm_pair_launch(const Tensor& x0, const Tensor& weight0, Tensor& out0, const Tensor& x1,
                         const Tensor& weight1, Tensor& out1, float eps, bool unit_offset,
                         cudaStream_t stream);

} // namespace ninfer::ops::detail
