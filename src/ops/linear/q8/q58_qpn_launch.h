#pragma once

// Host-side surface of the ported Q8 and Q4 QPN decode GEMMs (q8_volta_qpn_gemm.cuh,
// q4_volta_qpn_gemm.cuh) -- the Q8/Q4 members of the same quadpair-split-N family whose NVFP4
// member this tree already runs (ops/linear/nvfp4/nvfp4_volta_qpn_launch.h).
//
// Why: with the NVFP4 matrices on QPN, the last SIMT decode left in the profile is this pair. The
// 2026-11-16 nsys of the QPN build measured, rank0, decode window:
//
//     sm70::small_project_kernel<Q8Decoder,1,true,8>   5.94 s / 71,691 calls (median  33.0 us)
//     sm70::small_project_kernel<Q4Decoder,1,true,8>   2.46 s /  8,416 calls (median 291.8 us)
//
// which is 4.1 ms/round over the window's ~619 rounds (16.5% of kernel time): see
// docs/ninfer_qpn_port_2026-11-16.md section 7 and docs/ninfer_qpn_q48_port_2026-11-16.md.
//
// The two entries below are the whole integration surface. Both formats share them, so a caller
// gates once and calls once, and picking the format, the tile height and the output destination is
// this file's job rather than the caller's:
//
//     if (v100_qpn_q48_supported(w, t)) {
//         v100_qpn_q48_project(x_bf16, w, dest, fp32, accumulate, w.n, w.k, t, stream);
//     }
//
// The output semantics are sm70::DestinationEpilogue's, term for term (see
// ops/common/volta_qpn_output.cuh for the four policies and their one-line proofs):
//
//     fp32 == false, accumulate == false:  out[token, row]  = bf16(value)
//     fp32 == false, accumulate == true:   out[token, row]  = residual_add_bf16(value, out[token,row])
//     fp32 == true,  accumulate == false:  out[token, row]  = value
//     fp32 == true,  accumulate == true:   out[token, row] += value
//
// The destination plane is contiguous with `n` parents per column, i.e. `out[token * n + row]` --
// the geometry linear.cpp builds for the decode route (leading == n, no row offset). A destination
// with another leading dimension is not this entry's shape; extend the policies rather than passing
// a stride here, so the one place that decides the address stays the one place.

#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// Mirrors Q8VoltaQpnSchedule/Q4VoltaQpnSchedule::kRowsPerTile; the launcher static_asserts that all
// three agree, so a schedule change cannot leave a stale bound here.
inline constexpr std::int32_t kQ48QpnRowsPerTile = 8;

// Widest token count each arm covers. Q8 instantiates one 8-row A tile (its live widths are the
// decode/verify ones; the fork measured a two-tile form for the wide output head and it loses at
// every width above 8). Q4 instantiates one and two tiles, because a two-lane MTP verify carries
// T=10 -- past a single tile's reach.
inline constexpr std::int32_t kQ48QpnMaxTokensQ8 = 8;
inline constexpr std::int32_t kQ48QpnMaxTokensQ4 = 16;

// Whether the weights' planes and this width are the ported kernels' to take. `t` is the token
// count of the call (the A-tile column count), `w.n` / `w.k` the parent's geometry.
//
// Accepted: QType::Q8_G32_FP16 and QType::Q4_G64_FP16, in RowSplit or RowSplitPanel layout with
// FP16 group scales (both layouts are addressed through the same formula; see the kernels' row-pitch
// note). Rejected: every other format and layout, and the two plane shapes a single-source scalar
// kernel cannot serve -- `weight_divisors` (a plane assembled from several sources, whose per-row
// divisor index the NVFP4 route passes to its kernel and this one has no use for) and
// `input_columns` (a permuted-column GGUF matrix, which needs an input gather no route here does).
[[nodiscard]] bool v100_qpn_q48_supported(const Weight& w, std::int32_t t) noexcept;

// One part of a grouped Q8 decode launch: a weight, the first row of its own destination plane, and
// that plane's leading dimension. The parts share one activation, one k and one width, which is what
// lets one grid write all of them (the NVFP4 sibling's Nvfp4QpnPart).
struct Q8QpnPart {
    const Weight* weight    = nullptr;
    __nv_bfloat16* out      = nullptr; // the part's first destination row
    std::int32_t leading    = 0;       // the destination plane's row stride
};

// Projects every part in one launch: grid = sum of the parts' ceil(n/32) blocks, each CTA resolving
// its part from the prefix sums. Returns false when the knob is off or any part is outside the
// single-shape route's own admission (format, layout, k, width), so the caller keeps its per-part
// loop. Every output value is the value that part's own launch writes, in the same order.
[[nodiscard]] bool v100_qpn_q48_project_grouped(const __nv_bfloat16* x, const Q8QpnPart* parts,
                                               std::size_t count, std::int32_t k, std::int32_t t,
                                               cudaStream_t stream);

// out[token * n + row] = sum_k w[row, k] * x[token, k] over the whole k axis, BF16 activations.
//
// `n` and `k` must be the weight's own (`w.n`, `w.k`); the row pitch comes from `w.padded_shape[1]`,
// so a padded plane is fine but a mismatched pair is not -- this throws std::invalid_argument rather
// than writing a wrong plane. `supported(w, t)` must hold; it throws likewise if it does not, so a
// mis-wired route fails loudly instead of falling through to a garbage answer.
//
// No CUDA error check beyond the launch's own (CUDA_CHECK(cudaGetLastError()) inside); the caller
// owns the arena and its stream.
void v100_qpn_q48_project(const __nv_bfloat16* x, const Weight& w, void* out, bool fp32,
                          bool accumulate, std::int32_t n, std::int32_t k, std::int32_t t,
                          cudaStream_t stream);

// NINFER_MTP_FC_KSHARD: one rank's contiguous slice of the contracted axis, as an FP32 partial.
// `k_begin` is where the slice starts (a multiple of the Q8 group of 32), `k` its length and `x_k`
// the activation's own row stride -- the whole axis, so a row's slice sits at
// `x + row * x_k + k_begin`. The weight, the scale plane and the code plane keep their whole-axis
// pitches (`padded_shape` is the weight's own), so this contracts exactly the k the whole-axis GEMM
// would and only the loop's bounds move. The caller reduces the partials.
void v100_qpn_q48_project_k_shard(const __nv_bfloat16* x, const Weight& w, float* out,
                                  std::int32_t n, std::int32_t k, std::int32_t k_begin,
                                  std::int32_t x_k, std::int32_t t, cudaStream_t stream);

} // namespace ninfer::ops::detail
