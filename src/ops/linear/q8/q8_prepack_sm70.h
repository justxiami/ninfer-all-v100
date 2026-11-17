#pragma once

// Load-time QPN prepack for the Q8 (signed int8 codes, one FP16 scale per 32 k, RowSplit layout)
// decode GEMM -- the Q8 sibling of ops/linear/nvfp4/nvfp4_prepack_sm70.h, ported from the local
// V100 fork (w8_prepack_sm70.cu), which is the kernel production has been running for the 27B
// vocabulary shard since 2026-10-25.
//
// Why it exists. The quadpair-split-N decode GEMM (q8_volta_qpn_gemm.cuh) streams one whole weight
// row per lane: a warp's 32 lanes each read a 128-byte record from a different row, i.e. 32 distinct
// cache lines per load instruction. The plane is fully used but the load/store unit issues 16x the
// transactions a contiguous read of the same bytes would, and on the 27B vocabulary shard
// ([62080, 5120] per TP4 rank, 179 MB, read once per round for five verify tokens) that is the
// difference between 263 and 377 GB/s -- measured 681 us against the fork's 474.6 us on the same
// card at the same grid/block.
//
// The transform is a *pure permutation of the global addresses*: the prepacked kernels below read
// exactly the same code bytes and scale words, in the same k order, and reduce them with the same
// split and the same association. Nothing about the arithmetic changes, so a prepacked head is
// bit-identical to the row-split route (the fork's note: "permutes only the global addresses of the
// codes/scales planes, so the prepacked route is bit-identical"), and that is the property this
// port is gated on.
//
// DESTRUCTIVE to every other reader, exactly like the NVFP4 transform: after this call the bytes are
// in QPN lane order and only the prepacked kernels below read them. Apply it only to a weight every
// consumer reaches through this route -- in this tree that is the vocabulary shard alone (see
// docs/r3_head.md; the fork measured that prepacking the MTP projections as well costs acceptance
// rate because their prefill widths take a different route).
//
// Scope switch. NINFER_QPN_PREPACK (parameters.cpp) is the master gate and is off by default;
// NINFER_QPN_PREPACK_Q8 then selects which Q8 weights it covers:
//     head (default) -- the vocabulary shard [62080, 5120] only, the shape the fork proved
//     mtp            -- plus the MTP module's projections (the shapes below)
//     0 / off        -- none

#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Which destination plane the prepacked kernel writes; one per sm70::DestinationEpilogue case, the
// same four the QPN route already distinguishes (ops/common/volta_qpn_output.cuh).
enum class Q8PrepackedOutput : std::uint8_t {
    Bf16,      // out[token, row]  = bf16(value)
    Bf16Accum, // out[token, row]  = residual_add_bf16(value, out[token, row])
    Fp32,      // out[token, row]  = value
    Fp32Accum, // out[token, row] += value
};

// Whether this weight is one the transform can be applied to: Q8_G32_FP16, RowSplit, FP16 group
// scales, unpadded (n, k) with both a multiple of the 32-row tile and a whole number of groups, and
// a shape inside NINFER_QPN_PREPACK_Q8's scope. Does not look at consumers.
[[nodiscard]] bool q8_prepack_qpn_supported(const Weight& weight) noexcept;

// In-place permutation into QPN lane order, after which `weight.layout` is
// QuantLayout::VoltaQpnPrepacked. The payload size is unchanged and no copy is retained.
void q8_prepack_qpn_sm70(Weight& weight, cudaStream_t stream = nullptr);

// out = w * x on a prepacked plane, for every width: rows are tiled at eight tokens (the kernel's
// A tile) so a wider call runs as consecutive <=8-token launches, exactly as the fork does.
// `x` is the BF16 activation plane (t x k), `n`/`t` the call's geometry.
void q8_qpn_prepacked_project(const __nv_bfloat16* x, const Weight& weight, void* out,
                              Q8PrepackedOutput kind, std::int32_t n, std::int32_t t,
                              cudaStream_t stream);

// NINFER_MTP_FC_KSHARD: one rank's contiguous group range of the contracted axis, as an FP32
// partial. `k_begin`/`k_end` bound the groups this launch contracts and `x_k` is the activation's
// row stride (the whole axis), so a row's slice sits at `x + row * x_k + k_begin`; the plane's row
// pitches and the scale plane's base stay the full axis's. The caller reduces the partials.
void q8_qpn_prepacked_project_k_shard(const __nv_bfloat16* x, const Weight& weight, float* out,
                                      std::int32_t n, std::int32_t t, std::int32_t k_begin,
                                      std::int32_t k_end, std::int32_t x_k, cudaStream_t stream);

} // namespace ninfer::ops::detail
