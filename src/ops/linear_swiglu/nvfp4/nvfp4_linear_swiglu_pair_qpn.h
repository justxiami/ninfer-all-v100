#pragma once

// Fused NVFP4 gate/up pair for the two-parent linear_swiglu overload, on the sm_70 QPN decode GEMM
// (nvfp4_volta_qpn_gemm.cuh).
//
// WHY. A tensor-parallel rank holds gate and up as two separate NVFP4 parents of the same shape, so
// the two-parent overload composes linear(gate) + linear(up) + silu_mul: two QPN launches into two
// FP32 planes, then a third launch that reads both planes and rounds once. This entry keeps the
// same two products but hands the second one the SwiGLU epilogue, so:
//
//   launch 1  gate -> FP32 plane          (Nvfp4Fp32ContiguousOutput, unrounded)
//   launch 2  up   -> the caller's BF16   (Nvfp4SwiGluFromGateOutput: out = silu(plane[i]) * up)
//
// i.e. one launch and one [n, T] FP32 plane fewer per layer. It is the split-projection shape of
// the local V100 fork's fused SwiGLU (src/ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_qpn_split.cu,
// Nvfp4SwiGluFromGateOutput and its note on why FP32 scratch rather than composing linear +
// silu_mul), except that our NVFP4 QPN has a native BF16 activation arm, so the fork's
// bf16->fp16 activation pass is not needed either.
//
// NUMERIC EQUIVALENCE. Both launches are the *same* kernel with the *same* schedule the generic
// path's two linear() calls select (the launcher below reuses launch_nvfp4_volta_qpn_with_activation
// verbatim), so each FP32 accumulator is bit-identical to what linear() would have produced. The
// gate half is stored unrounded in FP32 and read back unmodified (an FP32 store/load is exact), and
// silu(gate) * up is evaluated in FP32 with exactly one BF16 round at the store -- the arithmetic of
// ops/kernel/silu_and_mul.cuh's silu_and_mul_fp32_kernel, which is what silu_mul() runs today.
// The result is therefore bit-identical to the current composition, not merely close to it.
//
// SCOPE. Only the shape the QPN route already serves is accepted (see the predicate), and every
// other format, layout, width or policy keeps the generic path untouched.

#include "core/arena.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear_policy.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// The widest token count the fused entry takes. Every width below it is a decode width, where the
// two parents are launch-bound rather than compute-bound and the QPN schedule's kTiles=1 bucket
// covers the whole range; wider calls keep the generic composition, whose sm_70 route is the cuBLAS
// projection and whose gates are a different set of kernels entirely.
inline constexpr std::int32_t kNvfp4LinearSwiGluPairMaxTokens = 8;

// True exactly when the two-parent overload may hand this call to the fused entry: both parents are
// the checkpoint-native NVFP4 plane at one source divisor and the same n/k, the result is BF16, the
// width is a decode width, and the generic path's own routing (sm70::covers -> its qpn_route) would
// have sent each parent to the QPN GEMM at this shape and width. False keeps the generic path, so a
// false answer costs nothing but the check.
[[nodiscard]] bool nvfp4_linear_swiglu_pair_qpn_supported(const Tensor& x, const Weight& gate_weight,
                                                          const Weight& up_weight, const Tensor& out,
                                                          LinearPolicy policy);

// NINFER_QPN_GATEUP_PAIRED: the *prepacked* pair (both parents permuted at load) through one paired
// launch -- one wave of n/32 CTAs instead of two, SwiGLU in the epilogue. Its own entry because the
// split predicate below is only offered for un-prepacked parents, and the prepacked default takes
// the grouped pair instead; the wrapper asks this first so the switch can reach the arm at all.
[[nodiscard]] bool nvfp4_linear_swiglu_pair_qpn_gateup_paired_supported(const Tensor& x,
                                                                      const Weight& gate_weight,
                                                                      const Weight& up_weight,
                                                                      const Tensor& out,
                                                                      LinearPolicy policy);

// out[i, t] = silu(gate[i] . x[t]) * (up[i] . x[t]) through the two launches described above.
// `out` is BF16 [n, T] and `x` contiguous BF16 [k, T]; the FP32 gate plane comes from `workspace`.
// Throws std::invalid_argument when nvfp4_linear_swiglu_pair_qpn_supported says false (a caller
// that skipped the predicate) and std::logic_error in a build with no sm_70 code.
void nvfp4_linear_swiglu_pair_qpn_launch(const Tensor& x, const Weight& gate_weight,
                                         const Weight& up_weight, Tensor& out, LinearPolicy policy,
                                         WorkspaceArena& workspace, cudaStream_t stream);

// `NINFER_QPN_PAIR_FUSED=1` (default 0) — the same pair through ONE launch instead of two: one CTA
// owns both parents' 32-column tile through two independent warp groups, so gate and up share the
// launch, the grid and the activation reads, and the SwiGLU combine lands in the shared-reduce
// epilogue (still FP32, still one BF16 round). That is this tree's own PairedProjection shape;
// nvfp4_linear_swiglu_pair_qpn.cu says why it is not the fork's doubled-accumulator kernel.
//
// Bit-identical to nvfp4_linear_swiglu_pair_qpn_launch: each group runs the standalone QPN kernel's
// chunk split, accumulators and reduction order, so both entries may be swapped in an A/B with the
// output compared byte for byte. It also needs no workspace: with the combine in the epilogue there
// is no FP32 plane to carry between the parents.
[[nodiscard]] bool nvfp4_linear_swiglu_pair_qpn_fused_supported(const Tensor& x,
                                                                const Weight& gate_weight,
                                                                const Weight& up_weight,
                                                                const Tensor& out,
                                                                LinearPolicy policy);

void nvfp4_linear_swiglu_pair_qpn_fused_launch(const Tensor& x, const Weight& gate_weight,
                                               const Weight& up_weight, Tensor& out,
                                               LinearPolicy policy, cudaStream_t stream);

// `NINFER_QPN_PAIR_GROUPED=1` (default 0) — the pair form for *prepacked* parents, through ONE
// launch instead of two. Since 2026-11-17 the loader packs gate and up (parameters.cpp), and the
// packed launcher table sends both to one instantiation, so a single launch over
// n = 2 * parent rows covers them: each parent keeps its own FP32 plane, its own weight base and its
// own rows, and each CTA is the single-shape CTA it would have been.
//
// This is not the fused entry above and not PairedProjection: no CTA carries two parents, so the
// register budget and the 512-thread block stay the standalone kernel's (the reason the paired shape
// is not used here). What it buys is one launch floor, not a faster kernel.
//
// The SwiGLU combine is deliberately NOT part of it: gate's tiles and up's tiles are different CTAs
// of the same launch, and a CTA may not read a tile another CTA writes. The caller keeps its
// separate silu_mul launch, exactly as the generic composition does -- so this entry writes the same
// two FP32 planes the two linear() calls would have, and the result stays bit-identical.
[[nodiscard]] bool nvfp4_linear_swiglu_pair_qpn_grouped_supported(const Tensor& x,
                                                                  const Weight& gate_weight,
                                                                  const Weight& up_weight,
                                                                  const Tensor& gate_plane,
                                                                  const Tensor& up_plane,
                                                                  LinearPolicy policy);

void nvfp4_linear_swiglu_pair_qpn_grouped_launch(const Tensor& x, const Weight& gate_weight,
                                                 Tensor& gate_plane, const Weight& up_weight,
                                                 Tensor& up_plane, cudaStream_t stream);

} // namespace ninfer::ops::detail
