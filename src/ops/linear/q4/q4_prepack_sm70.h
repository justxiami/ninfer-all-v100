#pragma once

// Load-time Q4 prepack for the QPN decode GEMM -- the Q4 sibling of ops/linear/q8/q8_prepack_sm70.h,
// and the same measurement again: the draft head is a Q4 [32768, 5120] row-split plane read once per
// draft step at t = 1 (89.1 MB), and the row-split mainloop makes each lane stream one whole weight
// row, so a warp's 32 lanes touch 32 distinct cache lines per load instruction. Measured on the g21
// trace: 284.2 us, 314 GB/s, against the production fork's equivalent 191.9 us / 464 GB/s. The fork
// gets there with a one-row-per-CTA GEMV, which also changes the reduction order (8 warp slices of
// contiguous pairs, summed by scalar FMA chains) and therefore the values.
//
// This transform keeps the values: it only rewrites where each record lives. The plane becomes
// [tile32][group][lane], so the same warp reads 32 contiguous 32-byte records, and the mainloop's
// group split, magic-number nibble decode, mma chain and epilogue stay the kernel's own.
// `q4_volta_qpn_gemm_kernel`'s `Prepacked` template parameter is the only reader.

#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Which destination plane the prepacked kernel writes; the same four the QPN route distinguishes.
enum class Q4PrepackedOutput : std::uint8_t { Bf16, Bf16Accum, Fp32, Fp32Accum };

// Whether this weight is one the transform applies to: Q4_G64_FP16, RowSplit, FP16 group scales,
// unpadded (n, k) tiled by 32 rows and whole 64-k groups, and a shape inside NINFER_Q4_PREPACK's
// scope (the draft head). Does not look at consumers.
[[nodiscard]] bool q4_prepack_qpn_supported(const Weight& weight) noexcept;

// In-place permutation into QPN lane order, after which `weight.layout` is
// QuantLayout::VoltaQpnPrepacked. Payload size unchanged, nothing retained.
void q4_prepack_qpn_sm70(Weight& weight, cudaStream_t stream = nullptr);

// out = w * x on a prepacked plane, tiled at eight tokens like the row-split route.
void q4_qpn_prepacked_project(const __nv_bfloat16* x, const Weight& weight, void* out,
                              Q4PrepackedOutput kind, std::int32_t n, std::int32_t t,
                              cudaStream_t stream);

} // namespace ninfer::ops::detail
