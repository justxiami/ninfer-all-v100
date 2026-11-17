#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Applies RMSNorm over the fastest dimension D=ne[0]. For each logical row r:
 *
 *   inv_r    = 1 / sqrt((1/D) * sum_d x[d,r]^2 + eps)
 *   gain[d]  = unit_offset ? 1 + weight[d] : weight[d]
 *   ideal[d,r] = x[d,r] * inv_r * gain[d].
 *
 * `x` and `out` are same-shaped contiguous BF16 tensors, weight is contiguous BF16 [D], and eps
 * is positive and finite. Input, weight, and output must not overlap. The oracle evaluates `ideal`
 * naively in FP64 from the represented inputs. The BF16 output is promoted and compared directly
 * with that result; output storage rounding belongs to the Op's numerical criterion, not the
 * oracle. Kernel reduction, staging, and accumulator precision are implementation choices. There
 * is no workspace or persistent state side effect.
 */
void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             cudaStream_t stream);

/**
 * Two RMSNorms of one geometry in a single launch:
 *   out0 = rmsnorm(x0, weight0), out1 = rmsnorm(x1, weight1), both with `unit_offset` as above.
 *
 * Each pair keeps the one-tensor contract term for term: same formula, same eps, same gain rule,
 * and the same per-row reduction the single-tensor Op performs. Both tensors must satisfy that
 * Op's requirements and share `ne[0]`; they need not share a row count. A device or geometry the
 * fused form does not cover falls back to the two `rmsnorm` calls inside this Op, so the result is
 * always the two calls' result -- there is no second numerical contract to reason about.
 */
void rmsnorm_pair(const Tensor& x0, const Tensor& weight0, Tensor& out0, const Tensor& x1,
                  const Tensor& weight1, Tensor& out1, float eps, bool unit_offset,
                  cudaStream_t stream);

} // namespace ninfer::ops
