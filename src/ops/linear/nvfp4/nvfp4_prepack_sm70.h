#pragma once

#include "core/weight.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// In-place, load-time permutation from the portable NVFP4 artifact layout
// (QuantLayout::BlockScaleK16M128x4) to the quadpair-split-N fragment order the Volta QPN decode
// GEMM reads, after which `weight.layout` is QuantLayout::VoltaQpnPrepacked. The payload size is
// unchanged and no transformed copy is retained; the codes and scales planes are overwritten.
//
// Ported from the local V100 fork (nvfp4_prepack_sm70.cu); the packed form is the one
// nvfp4_volta_qpn_prepacked_kernel reads (ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh).
//
// DESTRUCTIVE to every other reader: after this call the native-layout consumers of the same bytes
// (the sm70 dequantize routes a prompt wider than the QPN schedule takes) read permuted bytes. Only
// call it for a weight every consumer reaches through the prepacked QPN route -- see
// docs/qpn_prepack_2026-11-16.md.
void nvfp4_prepack_qpn_sm70(Weight& weight, cudaStream_t stream = nullptr);

// Whether this weight is one the transform can be applied to: NVFP4 in the portable layout, with
// the whole 32-row / 64-k tiling the packed form addresses. Does not look at consumers.
[[nodiscard]] bool nvfp4_prepack_qpn_supported(const Weight& weight) noexcept;

} // namespace ninfer::ops::detail
