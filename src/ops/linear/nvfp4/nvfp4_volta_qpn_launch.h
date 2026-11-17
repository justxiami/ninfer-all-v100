#pragma once

// Host-side surface of the ported NVFP4 QPN decode GEMM (nvfp4_volta_qpn_gemm.cuh), the V100
// tensor-core path the local ninfer-v100-tp4 fork runs its whole decode on. Upstream routes decode
// through the SIMT `sm70::small_project_kernel<Nvfp4Decoder,...>` instead, which measures ~4.6x the
// DRAM floor on a 27B NVFP4 model (see docs/ninfer_all_decode_attribution_2026-11-16.md).

#include "core/tensor.h"
#include "core/tensor_parallel.h"
#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Mirrors Nvfp4VoltaQpnSchedule::kRowsPerTile; the launcher static_asserts they agree.
inline constexpr std::int32_t kNvfp4VoltaQpnRowsPerTile = 8;
// Widest token count the schedule table covers (kTiles=4 buckets).
inline constexpr std::int32_t kNvfp4VoltaQpnMaxTokens = 32;

[[nodiscard]] bool nvfp4_volta_qpn_supported(std::int32_t n, std::int32_t k,
                                             std::int32_t t) noexcept;

// out[t * n + r] = sum_k w[r, k] * x[t, k], BF16 out, BF16 activation, global weight scale.
void nvfp4_volta_qpn_project_direct(const __nv_bfloat16* x, const Weight& w, __nv_bfloat16* out,
                                    std::int32_t n, std::int32_t k, std::int32_t t,
                                    bool accumulate, cudaStream_t stream);
// Same product into the FP32 partial-sum plane a tensor-parallel rank hands to its reduce.
// `push`, where given, is the exchange's Words rows for this plane (core/tensor_parallel.h,
// NINFER_QPN_PUSH): the epilogue then stores every value into those rows as it produces it, and
// the reduce polls them instead of the plane's publish. nullptr -- the default -- is the plain
// store, bit for bit.
void nvfp4_volta_qpn_project_direct_fp32(const __nv_bfloat16* x, const Weight& w, float* out,
                                         std::int32_t n, std::int32_t k, std::int32_t t,
                                         bool accumulate, cudaStream_t stream,
                                         const TensorParallelPushTargets* push = nullptr);

void launch_nvfp4_volta_qpn(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
