#pragma once

// Host-side surface of the ported NVFP4 QPN decode GEMM (nvfp4_volta_qpn_gemm.cuh), the V100
// tensor-core path the local ninfer-v100-tp4 fork runs its whole decode on. Upstream routes decode
// through the SIMT `sm70::small_project_kernel<Nvfp4Decoder,...>` instead, which measures ~4.6x the
// DRAM floor on a 27B NVFP4 model (see docs/ninfer_all_decode_attribution_2026-11-16.md).

#include "core/arena.h"
#include "core/tensor.h"
#include "core/tensor_parallel.h"
#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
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

// NINFER_QPN_GATEUP_PAIRED: gate and up through one PairedProjection launch (two SPLITK warp
// groups per CTA, one wave instead of 1.7), with SwiGLU in the epilogue. Its per-parent reduction
// tree splits k across 8 warps rather than the split path's 16, so the two routes are not
// interchangeable bit for bit -- this is a deliberate numerical exception, default off.
[[nodiscard]] bool nvfp4_volta_qpn_gateup_paired_enabled();
[[nodiscard]] bool nvfp4_volta_qpn_gateup_paired_applies(const Weight& gate, const Weight& up,
                                                         std::int32_t t);
void nvfp4_volta_qpn_project_prepacked_paired(const __nv_bfloat16* x, const Weight& gate,
                                              const Weight& up, __nv_bfloat16* out, std::int32_t t,
                                              cudaStream_t stream);

// NINFER_QPN_WIDE_PRECAST (default off): the wide decode projections -- down (n=5120, k=4352),
// o_proj/out_proj (n=5120, k=1536 or 3072) -- read an FP16 activation image instead of converting
// bf16 per CTA. These shapes contract the whole k in every CTA, so the conversion runs once per CTA
// per activation value against one image per call; the port's own gate names exactly these widths
// (nvfp4_volta_qpn_precast.h). The image is built with `__float2half_rn(__bfloat162float(v))`, the
// same function the kernel's bf16 arm calls, so the values are the ones it would have computed.
//
// These two entries are the bf16 ones (`project_direct`, `project_direct_fp32`) over that image.
void nvfp4_volta_qpn_project_direct_fp16(const half* x, const Weight& w, __nv_bfloat16* out,
                                         std::int32_t n, std::int32_t k, std::int32_t t,
                                         bool accumulate, cudaStream_t stream);
void nvfp4_volta_qpn_project_direct_fp32_fp16(const half* x, const Weight& w, float* out,
                                              std::int32_t n, std::int32_t k, std::int32_t t,
                                              bool accumulate, cudaStream_t stream,
                                              const TensorParallelPushTargets* push = nullptr);

// Whether the switch is on and this geometry is one the image is built for; and the image's bytes
// for a call of at most `max_tokens` columns (0 when it never applies).
[[nodiscard]] bool nvfp4_volta_qpn_wide_precast_applies(std::int32_t n, std::int32_t k,
                                                        std::int32_t t) noexcept;
[[nodiscard]] std::size_t nvfp4_volta_qpn_wide_precast_bytes(std::int32_t n, std::int32_t k,
                                                             std::int32_t max_tokens) noexcept;
// Fills `out` with `elements` converted values (row-major, the activation's own order).
void nvfp4_volta_qpn_wide_precast_cast(const __nv_bfloat16* x, half* out, std::int32_t elements,
                                       cudaStream_t stream);

// NINFER_QPN_GROUPED: one decode-width launch over several projections that share their activation,
// their k and their narrow schedule, in place of one launch per shard. The production fork covers a
// layer's q/k/v/z shards in one kernel (n=4096 at its GDN layers); on this engine each shard on its
// own pays the narrow main loop's ~18.6 us per-launch floor, four times a layer. Each part writes
// its own rows of its own destination, with that destination's leading dimension, so the arithmetic
// per value -- and therefore every output -- is the single-shape launch's, bit for bit.
struct Nvfp4QpnPart {
    const Weight* weight;
    __nv_bfloat16* out;  // this part's first row of the destination
    std::int32_t rows;   // the destination's leading dimension
};

// Whether `parts` may take one launch: all NVFP4 in the checkpoint-native layout, one k, the narrow
// schedule's shape gate, and every destination a BF16 plane. Off unless NINFER_QPN_GROUPED is set.
[[nodiscard]] bool nvfp4_volta_qpn_grouped_supported(std::int32_t k, std::int32_t t,
                                                     const Nvfp4QpnPart* parts,
                                                     std::size_t count) noexcept;

// Launches the group, or returns false where `nvfp4_volta_qpn_grouped_supported` says no -- the
// caller then runs the parts one at a time, exactly as before.
//
// NINFER_QPN_GROUPED_PRECAST (default off): where `workspace` is given, the call first converts the
// activation to one FP16 image and runs the group's FP16 arm, instead of every CTA converting the
// same values again inside the main loop. The conversion is the one the kernel performs itself
// (`__float2half_rn(__bfloat162float(v))`, which IS what the bf16 arm calls), so the image carries
// the same bytes and the outputs do not move -- see nvfp4_volta_qpn_precast.h. A null workspace, a
// width outside the port's gate or the switch off all keep the bf16 arm.
[[nodiscard]] bool nvfp4_volta_qpn_project_grouped(const __nv_bfloat16* x,
                                                   const Nvfp4QpnPart* parts, std::size_t count,
                                                   std::int32_t k, std::int32_t t,
                                                   cudaStream_t stream,
                                                   WorkspaceArena* workspace = nullptr);

// Bytes of that FP16 image, for a call whose token count is at most `max_tokens`; 0 when the switch
// is off or the geometry never takes the path, so a capacity query can fold it straight in.
[[nodiscard]] std::size_t nvfp4_volta_qpn_grouped_precast_bytes(std::int32_t k,
                                                               std::int32_t max_tokens) noexcept;

// NINFER_QPN_PAIR_GROUPED: the same one-launch treatment for a pair of *prepacked* parents of one
// geometry -- the FFN gate and up planes, which the loader packs since 2026-11-17 and which the
// single-shape table then sends to one instantiation each. Two launches become one over
// n = first.n + second.n, each parent keeping its own weight base, its own row count and its own
// FP32 destination, so every value is what the per-parent launch writes, bit for bit. The pair's
// SwiGLU combine is not part of this: the callers keep their separate silu_mul launch, because the
// two parents' tiles are different CTAs of this launch and one cannot read the other's output.
//
// Gate and up are two complete device objects on a tensor-parallel rank (parameters.cpp), which is
// why the pair form is keyed on the parents rather than on one joined plane.
[[nodiscard]] bool nvfp4_volta_qpn_fp32_pair_supported(const Weight& first, const Weight& second,
                                                       std::int32_t k, std::int32_t t) noexcept;

// Writes out[t][r] of each parent's FP32 plane. Off unless NINFER_QPN_PAIR_GROUPED is set.
[[nodiscard]] bool nvfp4_volta_qpn_project_fp32_pair(const __nv_bfloat16* x, const Weight& first,
                                                     float* first_out, const Weight& second,
                                                     float* second_out, std::int32_t k,
                                                     std::int32_t t, cudaStream_t stream);

} // namespace ninfer::ops::detail
