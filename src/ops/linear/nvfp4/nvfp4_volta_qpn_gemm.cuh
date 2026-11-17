#pragma once

// Fused-dequant NVFP4 (E2M1 + E4M3 K16 block scale) x BF16 GEMM on Volta tensor cores,
// quadpair-split-N form (sm_70 only). Fourth sibling of q4/w8/fp8_volta_qpn_gemm.cuh: same
// geometry, same fragment maps, same one-barrier cross-warp K reduce. What changes is the decoder
// and the scale cadence.
//
// This is v100-skinny's skinny_nvfp4_qpn2 (kernels/skinny_kernels.cu), adapted to ninfer's
// checkpoint-native (non-prepacked) weight layout instead of their load-time fragment-order
// prepack -- see the pairing note below for why that adaptation is exact rather than approximate.
// Copy the decoder and scale-cadence choices; do not re-derive them.
//
//   - e2m1 -> half2, TurboMind's shift+rebias decode (Apache-2.0, 1Cat-vLLM). Shifting the sign
//     and three EM bits into fp16 lane positions reproduces the value scaled by 2^-14; v100-skinny
//     folds the correction into the group scale (gscale * 16384) rather than paying an extra
//     multiply per value, and their note says this fold is also the fix for FP16 overflow on real
//     activation outliers -- code * raw fp8 scale reaches ~2.7e3 without it.
//   - e4m3 -> half2, the same shift decode QPN8 already ships (fp8_volta_qpn_gemm.cuh,
//     fp8_decode_quad). Mask 0x3F80, not 0x7F80: with the wider mask bit 14 catches the sign,
//     which lands in the fp16 exponent, and every negative scale overflows to inf.
//   - Pairing is load-bearing, and it is where this kernel earns its keep over a straight port.
//     dequant8_tm decodes one 32-bit word (8 e2m1 codes = half an NVFP4 group) by shifting each
//     nibble into a fixed fp16 lane; the geometry of that shift makes out[j] hold codes (j, j+4)
//     of the word, not (j, j+1). v100-skinny's checkpoint prepacks codes into an order where that
//     structural (j, j+4) grouping already IS adjacent k, so their consumer reads activations
//     sequentially. Ours does not prepack -- the code plane is plain row-major, adjacent-k nibble
//     packing (validated against nvfp4_codec.cuh's pack routine) -- so decoding it directly with
//     dequant8_tm's shift trick yields (k, k+4) pairs. The fix is not to prepack the weights but to
//     apply the *same* permutation to the activations: two __byte_perm calls turn eight
//     sequential-k halves into the identical (k, k+4) grouping the decoder emits, entirely in
//     registers, no shared memory, no extra loads (nvfp4_stage_pairs, ported from
//     skinny_kernels.cu's stage_pairs, the non-prepacked SIMT kernel's version of this same trick).
//     Because both operands go through the same permutation, every mma slice still contracts the
//     matching k on both sides -- the permutation is a relabeling of the reduction, not a
//     reordering of which values multiply which.
//   - Scale cadence is 4x tighter than Q4's: a new group scale every 4 mma slices (one 16-k NVFP4
//     group) instead of every 16 (one 64-k Q4 group). The saving grace is the swizzled scale plane
//     (BlockScaleK16M128x4): for one output row, scale bytes for four *consecutive* groups sit
//     contiguously (the "scale_lane" term in nvfp4_scale_offset has unit stride), so one aligned
//     4-byte read covers a whole 64-k chunk's worth of group scales -- the same physical chunk
//     size as Q4's group, just decoded into four scales instead of held as one.
//
// No shared memory or barrier in the main loop for the same reason as the other three siblings:
// activations are read redundantly by quadpair siblings (L1/L2-resident, KB-scale) and weights
// stream global -> register. The single __syncthreads() is the cross-warp K reduction at the
// output.

#include "core/arena.h"   // WorkspaceArena (the FP16 activation image)
#include "core/device.h"
#include "ops/common/volta_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_output.cuh"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_precast.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace ninfer::ops::detail {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700

struct Nvfp4VoltaQpnSchedule {
    static constexpr int kColsPerCta  = 32; // output rows per CTA (mma's N axis)
    static constexpr int kRowsPerTile = 8;  // tokens per A tile (mma's M axis)
    static constexpr int kGroupK       = 16; // k-values per NVFP4 block-scale group
    static constexpr int kChunkGroups  = 4;  // groups per scale-plane contiguous run
    static constexpr int kChunkK       = kGroupK * kChunkGroups; // 64: one Q4-sized K unit
    static constexpr int kCodeBytesPerChunk = kChunkK / 2;       // 32
};

// One 32-bit word = 8 e2m1 codes = half of one 16-k group. Output pairing is (j, j+4) -- see the
// file header. The shift decode gives 2^-14 * true magnitude; `rebias16384` (the constant 2^14,
// hoisted by the caller) corrects it back to the true 0..6 range. That correction has to land here
// rather than folded into the group scale: the group scale can be arbitrarily large (weight's
// global divisor composed with an e4m3 byte up to 448), and gscale * 2^14 overflows fp16 long
// before the *actual* weight value -- shift_decoded(<=6 * 2^-14) * 2^14 -- ever could. Splitting
// the multiply costs one extra hmul2 per value; both factors stay within fp16 range throughout.
__device__ __forceinline__ void nvfp4_decode_e2m1_quad(std::uint32_t q, half2 rebias16384,
                                                        half2 (&out)[4]) {
    constexpr std::uint32_t kSign = 0x80008000u;
    constexpr std::uint32_t kExpM = 0x0E000E00u;
    std::uint32_t v0 = ((q << 12) & kSign) | ((q << 9) & kExpM);
    std::uint32_t v1 = ((q << 8) & kSign) | ((q << 5) & kExpM);
    std::uint32_t v2 = ((q << 4) & kSign) | ((q << 1) & kExpM);
    std::uint32_t v3 = (q & kSign) | ((q >> 3) & kExpM);
    out[0]           = __hmul2(*reinterpret_cast<half2*>(&v0), rebias16384);
    out[1]           = __hmul2(*reinterpret_cast<half2*>(&v1), rebias16384);
    out[2]           = __hmul2(*reinterpret_cast<half2*>(&v2), rebias16384);
    out[3]           = __hmul2(*reinterpret_cast<half2*>(&v3), rebias16384);
}

// e4m3 group-scale decode (mirrors fp8_volta_qpn_gemm.cuh's fp8_decode_quad exactly): sign to fp16
// bit 15, seven exponent+mantissa bits up by 7. fp16's exponent bias (15) sits 8 above e4m3's (7),
// so this reproduces the value scaled by 2^-8; the caller folds that 256x correction into the
// divisor constant instead of paying a second multiply here (safe: unlike the e2m1 rebias, 256 is
// small enough that dividing it into the weight's global divisor never approaches fp16's range).
__device__ __forceinline__ half2 nvfp4_decode_e4m3_scale(std::uint8_t b) {
    const std::uint16_t hb = static_cast<std::uint16_t>((b & 0x80u) << 8) |
                             static_cast<std::uint16_t>((b & 0x7Fu) << 7);
    return __half2half2(__ushort_as_half(hb));
}

// Reorders eight sequential-k activations into the decoder's (j, j+4) grouping -- two PRMTs,
// register-only. `seq` and `out` do not alias.
__device__ __forceinline__ void nvfp4_stage_pairs(const half* seq, half2* out) {
    const auto* r          = reinterpret_cast<const std::uint32_t*>(seq);
    std::uint32_t o0 = __byte_perm(r[0], r[2], 0x5410);
    std::uint32_t o1 = __byte_perm(r[0], r[2], 0x7632);
    std::uint32_t o2 = __byte_perm(r[1], r[3], 0x5410);
    std::uint32_t o3 = __byte_perm(r[1], r[3], 0x7632);
    out[0]            = *reinterpret_cast<half2*>(&o0);
    out[1]            = *reinterpret_cast<half2*>(&o1);
    out[2]            = *reinterpret_cast<half2*>(&o2);
    out[3]            = *reinterpret_cast<half2*>(&o3);
}

// `kTiles` is the number of 8-row A tiles, so T <= 8 * kTiles. `SPLITK` is the number of warps per
// CTA splitting K (generalizing the fixed 4 the first three siblings still use); `NACC` is the
// number of independent accumulator fragments the four MMA slices of one group round-robin into,
// breaking the RAW dependency chain between consecutive mma.sync instructions into the same
// registers. Both are v100-skinny's own generation-2 knobs (the NVFP4 decode sweep):
// SPLITK in {4,8,16}, NACC in {1,2}, measured 441 -> 637 GB/s at M=8 on their kernel. The shared
// reduce buffer is SPLITK * kTiles * 256 floats, so the caller must keep that under Volta's 48 KB
// static limit -- SPLITK=16 at kTiles=4 does not fit and is not instantiated.
// Per-thread register need doesn't grow with SPLITK (each thread still does the same per-k work,
// just a shorter K loop), so the occupancy target below holds the *total* resident-block-warp
// count roughly fixed at what the SPLITK=4 design measured well -- 32 for kTiles=1, 16 for
// kTiles=2, 4 for kTiles=4 -- rather than holding minBlocksPerSm itself fixed while the block
// quadruples in size underneath it. Getting this wrong doesn't corrupt results, but it silently
// invalidates a sweep: an over-tight target at large SPLITK forces spills that have nothing to do
// with the SPLITK/NACC question being asked (measured 75-141 GB/s "SPLITK8" candidates before this
// fix, against SPLITK4's 230 -- a regression from the register budget, not from the schedule).
// NINFER_QPN_GROUPED: one launch over several projections that share their activation, their k and
// their schedule, which is how the production fork covers a layer's q/k/v/z shards in one kernel.
// The gain is not bytes -- it is the ~18.6 us per-launch floor of the narrow native main loop, which
// a rank pays four times a layer when each shard launches on its own (the trace measures grid
// 8/16/48 at 18.4/19.0/21.5 us for 0.74/1.47/4.42 MB). A CTA resolves which part it belongs to
// from `first_block`, so the body below is the single-shape body unchanged.
struct Nvfp4QpnGroup {
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    // This part's first output row: a BF16 plane for the native grouped launch, an FP32 plane for
    // the prepacked pair below. The kernel rebinds it into the policy it was launched with, so the
    // type is the policy's, not the group list's (see nvfp4_qpn_group_rebind).
    void* out;
    std::int32_t n;           // output rows of this part
    std::int32_t rows;        // its destination's leading dimension
    std::int32_t first_block; // the first CTA of this part
    float inverse_weight_divisor;
};

// At most four parts tile one layer's shards today; eight leaves room without spilling the kernel's
// parameter space on sm_70 (8 x 40 B).
struct Nvfp4QpnGroupList {
    Nvfp4QpnGroup part[8];
    std::int32_t count;
};

// Rebind a whole-plane output policy to the part a grouped CTA belongs to. Only the policies whose
// destination the group list can carry take one -- the BF16 plane the native shard launch writes
// and the FP32 plane the prepacked pair writes; every other policy is the caller's own and is left
// exactly as it was launched.
template <class OutputPolicy>
__device__ __forceinline__ void nvfp4_qpn_group_rebind(OutputPolicy& output, void* data,
                                                       std::int32_t rows) {
    if constexpr (std::is_same_v<OutputPolicy, Nvfp4ContiguousOutput> ||
                  std::is_same_v<OutputPolicy, Nvfp4Fp32ContiguousOutput>) {
        output.data = static_cast<decltype(output.data)>(data);
        output.rows = rows;
    }
}

// NINFER_QPN_SHORT_K: the eight-warp schedule for the k=1536 output projection. Off by default --
// it divides that shape's 24 scale tiles evenly (three a warp, against one and nine) for +1.2% e2e,
// but a different K split sums in a different order, so it is a numerics A/B, not a free win.
[[nodiscard]] inline bool qpn_short_k_enabled() noexcept {
    const char* raw = std::getenv("NINFER_QPN_SHORT_K");
    return raw != nullptr && raw[0] != '\0' && std::strcmp(raw, "0") != 0;
}

template <int kTiles, int SPLITK, int NACC, class OutputPolicy, class Activation>
__global__ __launch_bounds__(
    SPLITK * 32, (kTiles == 1 ? 32 : kTiles == 2 ? 16 : 4) / SPLITK < 1
        ? 1
        : (kTiles == 1 ? 32 : kTiles == 2 ? 16 : 4) / SPLITK) void nvfp4_volta_qpn_gemm_kernel(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    const Activation* __restrict__ x, int n, int k, int t, float inverse_weight_divisor,
    OutputPolicy output, const Nvfp4QpnGroupList groups = Nvfp4QpnGroupList{}) {
    using S = Nvfp4VoltaQpnSchedule;

    // Which of a grouped launch's parts this CTA writes, and where it starts among them. The
    // single-shape launch passes an empty list and keeps blockIdx.x, so both paths run the same
    // code from here on.
    int part_block = static_cast<int>(blockIdx.x);
    if (groups.count != 0) {
        int part = 0;
        while (part + 1 < groups.count && part_block >= groups.part[part + 1].first_block) {
            ++part;
        }
        part_block -= groups.part[part].first_block;
        codes                   = groups.part[part].codes;
        scales                  = groups.part[part].scales;
        n                       = groups.part[part].n;
        inverse_weight_divisor  = groups.part[part].inverse_weight_divisor;
        nvfp4_qpn_group_rebind(output, groups.part[part].out, groups.part[part].rows);
    }

    __shared__ float cs[SPLITK][kTiles * S::kRowsPerTile * S::kColsPerCta];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) != 0 ? 4 : 0);

    const int col  = part_block * S::kColsPerCta + qp * 8 + r;
    const int good = col < n;
    const int use_col = good ? col : 0;

    const int scale_tiles = k / S::kChunkK;
    const int stq          = scale_tiles / SPLITK;
    const int st0           = warp * stq;
    const int stend         = (warp == SPLITK - 1) ? scale_tiles : st0 + stq;

    // BlockScaleK16M128x4 addressing (nvfp4_gemv.cuh's nvfp4_scale_offset, group = st * 4): scale
    // bytes for one row's four-group chunk are four contiguous bytes at this base, then a 512-byte
    // stride to the next chunk.
    const int m_tile      = use_col / 128;
    const int row_inner    = use_col - m_tile * 128;
    const int row_mod32    = row_inner & 31;
    const int row_quartile = row_inner >> 5;
    const std::int64_t scale_row_base = static_cast<std::int64_t>(m_tile) * scale_tiles * 512 +
                                        row_mod32 * 16 + row_quartile * 4;

    const std::uint8_t* crow = codes + static_cast<std::int64_t>(use_col) * (k / 2);

    const half2 rebias  = __float2half2_rn(16384.0f);
    const half2 divisor2 = __float2half2_rn(inverse_weight_divisor * 256.0f);

    float c[kTiles][NACC][8];
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int a = 0; a < NACC; ++a) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][a][i] = 0.0f; }
        }
    }

    for (int st = st0; st < stend; ++st) {
        const std::uint8_t* cp = crow + static_cast<std::int64_t>(st) * S::kCodeBytesPerChunk;
        const uint4 code01 = __ldg(reinterpret_cast<const uint4*>(cp));
        const uint4 code23 = __ldg(reinterpret_cast<const uint4*>(cp + 16));
        const std::uint32_t scale_word = *reinterpret_cast<const std::uint32_t*>(
            scales + scale_row_base + static_cast<std::int64_t>(st) * 512);

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const std::uint32_t word_lo = g == 0 ? code01.x : g == 1 ? code01.z
                                          : g == 2 ? code23.x         : code23.z;
            const std::uint32_t word_hi = g == 0 ? code01.y : g == 1 ? code01.w
                                          : g == 2 ? code23.y         : code23.w;
            const std::uint8_t scale_byte =
                static_cast<std::uint8_t>(scale_word >> (8 * g));
            const half2 sc2 = __hmul2(nvfp4_decode_e4m3_scale(scale_byte), divisor2);
            half2 b[8];
            nvfp4_decode_e2m1_quad(word_lo, rebias, *reinterpret_cast<half2(*)[4]>(&b[0]));
            nvfp4_decode_e2m1_quad(word_hi, rebias, *reinterpret_cast<half2(*)[4]>(&b[4]));
#pragma unroll
            for (int j = 0; j < 8; ++j) { b[j] = __hmul2(b[j], sc2); }
            const unsigned* B = reinterpret_cast<const unsigned*>(b);
            const int kbase   = st * S::kChunkK + g * S::kGroupK;

#pragma unroll
            for (int tile = 0; tile < kTiles; ++tile) {
                const int row = tile * S::kRowsPerTile + r;
                half2 a[8];
                if (row < t) {
                    const Activation* xrow = x + static_cast<std::int64_t>(row) * k + kbase;
                    const uint4 raw0 = *reinterpret_cast<const uint4*>(xrow);
                    const uint4 raw1 = *reinterpret_cast<const uint4*>(xrow + 8);
                    const auto* src0 = reinterpret_cast<const Activation*>(&raw0);
                    const auto* src1 = reinterpret_cast<const Activation*>(&raw1);
                    half seq0[8];
                    half seq1[8];
                    if constexpr (std::is_same_v<Activation, half>) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) { seq0[j] = src0[j]; }
#pragma unroll
                        for (int j = 0; j < 8; ++j) { seq1[j] = src1[j]; }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            seq0[j] = __float2half(__bfloat162float(src0[j]));
                        }
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            seq1[j] = __float2half(__bfloat162float(src1[j]));
                        }
                    }
                    nvfp4_stage_pairs(seq0, &a[0]);
                    nvfp4_stage_pairs(seq1, &a[4]);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) { a[j] = __half2half2(__ushort_as_half(0)); }
                }
                const unsigned* A = reinterpret_cast<const unsigned*>(a);
                volta_mma_qp_n(c[tile][0 % NACC], A[0], A[1], B[0], B[1]);
                volta_mma_qp_n(c[tile][1 % NACC], A[2], A[3], B[2], B[3]);
                volta_mma_qp_n(c[tile][2 % NACC], A[4], A[5], B[4], B[5]);
                volta_mma_qp_n(c[tile][3 % NACC], A[6], A[7], B[6], B[7]);
            }
        }
    }

    // Fold the independent accumulator chains together before the cross-warp reduce.
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int a = 1; a < NACC; ++a) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][0][i] += c[tile][a][i]; }
        }
    }

    // C map (v100-skinny mma8_probe.cu, roles swapped): identical to the other three siblings.
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (i & 2) | ((lane & 16) != 0 ? 4 : 0) | (lane & 1);
            const int cl  = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            cs[warp][(tile * S::kRowsPerTile + row) * S::kColsPerCta + qp * 8 + cl] = c[tile][0][i];
        }
    }
    __syncthreads(); // the only barrier: cross-warp K reduce

    constexpr int kOut = kTiles * S::kRowsPerTile * S::kColsPerCta;
    for (int e = static_cast<int>(threadIdx.x); e < kOut; e += SPLITK * 32) {
        const int row  = e / S::kColsPerCta;
        const int cl   = e % S::kColsPerCta;
        const int ocol = part_block * S::kColsPerCta + cl;
        if (row < t && ocol < n) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < SPLITK; ++w) { v += cs[w][e]; }
            // The group scale (and the 2^-14 rebias correction) was already applied per value
            // during decode, so unlike the FP8 sibling the epilogue needs no further multiply --
            // matching Q4, whose per-group scale is likewise folded in before the mma.
            output.store(ocol, row, v);
        }
    }
}

// Load-time-prepacked companion. Codes are [N/32 tile][K/16 group][lane32][8B], with
// the nibble order chosen so the shift decoder's structural (i,i+4) pairs become adjacent K.
// This is v100-skinny's QPN2 main loop: no activation PRMTs and one scale byte per group.
// [port 2026-10-25] PairedProjection=true covers gate and up in one CTA through two independent
// warp groups (kProjectionGroups=2): each projection keeps its own SPLITK warp groups, register
// schedule and FP32 K reduction, so this is NOT the "double the accumulators per thread" fused
// kernel that the split path below was written to avoid. The caller owns the paired epilogue.
template <int kTiles, int SPLITK, int NACC, class OutputPolicy, class Activation,
          bool PairedProjection = false, bool ColumnOutput = false,
          // [port 2026-10-26] upstream v0.2.0's `Streaming`: the weight planes are read once per
          // call, so `__ldcs` (evict-first) keeps them from displacing the activation tile and the
          // output in L2. Cache hint only -- no arithmetic changes, so this stays bit-exact.
          bool Streaming = false,
          // [2026-10-25] upstream v0.2.0's group-loop unroll: paired gate/up keeps 8, everything
          // else 2, and the GDN input projection (4096 rows) overrides to 4 at its launch site.
          // Our tree had no directive on this loop at all, which is part of why the GDN record
          // kernel measured 24.3 us against upstream's 21.4 us.
          int GroupUnroll = (PairedProjection ? 8 : 2)>
__global__ __launch_bounds__(
    SPLITK * 32 * (PairedProjection ? 2 : 1),
    (kTiles == 1 ? 32 : kTiles == 2 ? 16 : 4) / (SPLITK * (PairedProjection ? 2 : 1)) < 1
        ? 1
        : (kTiles == 1 ? 32 : kTiles == 2 ? 16 : 4) / (SPLITK * (PairedProjection ? 2 : 1)))
void nvfp4_volta_qpn_prepacked_kernel(const std::uint8_t* __restrict__ codes,
                                      const std::uint8_t* __restrict__ scales,
                                      const Activation* __restrict__ x, int n, int k, int t,
                                      float inverse_weight_divisor, OutputPolicy output,
                                      // NINFER_QPN_PAIR_GROUPED: the parts of a grouped launch,
                                      // empty for a single-shape one (the default every existing
                                      // caller takes). Same map as the native kernel's: a CTA
                                      // resolves its part from `first_block` and the body below is
                                      // the single-shape body with that part's planes.
                                      const Nvfp4QpnGroupList part_list = Nvfp4QpnGroupList{}) {
    using S = Nvfp4VoltaQpnSchedule;
    constexpr int kProjectionGroups = PairedProjection ? 2 : 1;
    __shared__ float cs[SPLITK * kProjectionGroups][kTiles * S::kRowsPerTile * S::kColsPerCta];

    int part_block = static_cast<int>(blockIdx.x);
    if constexpr (!PairedProjection) {
        if (part_list.count != 0) {
            int part = 0;
            while (part + 1 < part_list.count &&
                   part_block >= part_list.part[part + 1].first_block) {
                ++part;
            }
            part_block -= part_list.part[part].first_block;
            codes                  = part_list.part[part].codes;
            scales                 = part_list.part[part].scales;
            n                      = part_list.part[part].n;
            inverse_weight_divisor = part_list.part[part].inverse_weight_divisor;
            nvfp4_qpn_group_rebind(output, part_list.part[part].out, part_list.part[part].rows);
        }
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int k_warp = PairedProjection ? warp % SPLITK : warp;
    const int projection = PairedProjection ? warp / SPLITK : 0;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int groups = k / S::kGroupK;
    const int quotient = groups / SPLITK;
    const int g0       = k_warp * quotient;
    const int gend     = k_warp == SPLITK - 1 ? groups : g0 + quotient;
    const std::int64_t tile_base =
        static_cast<std::int64_t>(part_block + static_cast<std::int64_t>(projection) * (n / 32)) *
            groups * 32 + lane;
    const half2 rebias   = __float2half2_rn(16384.0f);
    const half2 divisor2 = __float2half2_rn(inverse_weight_divisor * 256.0f);

    float c[kTiles][NACC][8];
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int a = 0; a < NACC; ++a) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][a][i] = 0.0f; }
        }
    }

#pragma unroll GroupUnroll
    for (int group = g0; group < gend; ++group) {
        const std::int64_t packed_index = tile_base + static_cast<std::int64_t>(group) * 32;
        const auto* code_pointer = reinterpret_cast<const uint2*>(codes + packed_index * 8);
        const uint2 q2 = Streaming ? __ldcs(code_pointer) : __ldg(code_pointer);
        const std::uint8_t scale_byte =
            Streaming ? __ldcs(scales + packed_index) : scales[packed_index];
        const half2 sc2 = __hmul2(nvfp4_decode_e4m3_scale(scale_byte), divisor2);
        half2 b[8];
        nvfp4_decode_e2m1_quad(q2.x, rebias, *reinterpret_cast<half2(*)[4]>(&b[0]));
        nvfp4_decode_e2m1_quad(q2.y, rebias, *reinterpret_cast<half2(*)[4]>(&b[4]));
#pragma unroll
        for (int j = 0; j < 8; ++j) { b[j] = __hmul2(b[j], sc2); }
        const unsigned* B = reinterpret_cast<const unsigned*>(b);
        const int kbase   = group * S::kGroupK;

#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
            const int row = tile * S::kRowsPerTile + r;
            half values[16];
            if (row < t) {
                const Activation* source = x + static_cast<std::int64_t>(row) * k + kbase;
                const uint4 raw0 = *reinterpret_cast<const uint4*>(source);
                const uint4 raw1 = *reinterpret_cast<const uint4*>(source + 8);
                const auto* src0 = reinterpret_cast<const Activation*>(&raw0);
                const auto* src1 = reinterpret_cast<const Activation*>(&raw1);
                if constexpr (std::is_same_v<Activation, half>) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) { values[j] = src0[j]; }
#pragma unroll
                    for (int j = 0; j < 8; ++j) { values[j + 8] = src1[j]; }
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        values[j] = __float2half(__bfloat162float(src0[j]));
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        values[j + 8] = __float2half(__bfloat162float(src1[j]));
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) { values[j] = __ushort_as_half(0); }
            }
            const unsigned* A = reinterpret_cast<const unsigned*>(values);
            volta_mma_qp_n(c[tile][0 % NACC], A[0], A[1], B[0], B[1]);
            volta_mma_qp_n(c[tile][1 % NACC], A[2], A[3], B[2], B[3]);
            volta_mma_qp_n(c[tile][2 % NACC], A[4], A[5], B[4], B[5]);
            volta_mma_qp_n(c[tile][3 % NACC], A[6], A[7], B[6], B[7]);
        }
    }

#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int a = 1; a < NACC; ++a) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][0][i] += c[tile][a][i]; }
        }
    }
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            cs[warp][(tile * S::kRowsPerTile + row) * S::kColsPerCta + qp * 8 + col] =
                c[tile][0][i];
        }
    }
    __syncthreads();

    if constexpr (ColumnOutput) {
        static_assert(!PairedProjection);
        // [port 2026-10-25] One lane owns every token of one output channel, so this block's
        // shared tile already holds the complete chronological convolution window. Consumers
        // (e.g. the GDN projection+conv+record route) take all tokens at once.
        for (int col = static_cast<int>(threadIdx.x); col < S::kColsPerCta; col += SPLITK * 32) {
            const int output_row = part_block * S::kColsPerCta + col;
            float projected[kTiles * S::kRowsPerTile];
#pragma unroll
            for (int token = 0; token < kTiles * S::kRowsPerTile; ++token) {
                float value = 0.0F;
#pragma unroll
                for (int w = 0; w < SPLITK; ++w) { value += cs[w][token * S::kColsPerCta + col]; }
                projected[token] = value;
            }
            if (output_row < n) { output.store(output_row, projected); }
        }
    } else {

    constexpr int kOut = kTiles * S::kRowsPerTile * S::kColsPerCta;
    for (int e = static_cast<int>(threadIdx.x); e < kOut; e += SPLITK * kProjectionGroups * 32) {
        const int row  = e / S::kColsPerCta;
        const int col  = e % S::kColsPerCta;
        const int ocol = part_block * S::kColsPerCta + col;
        if (row < t && ocol < n) {
            float value = 0.0f;
#pragma unroll
            for (int w = 0; w < SPLITK; ++w) { value += cs[w][e]; }
            if constexpr (PairedProjection) {
                // Gate and up keep independent warp groups, so their FP32 K reductions and
                // register schedules are the same as two separate launches.
                float up = 0.0f;
#pragma unroll
                for (int w = 0; w < SPLITK; ++w) { up += cs[w + SPLITK][e]; }
                output.store(ocol, row, value, up);
            } else {
                output.store(ocol, row, value);
            }
        }
    }
    }
}

// Shared launcher. Every NVFP4 consumer that wants the plain contiguous output takes this
// directly; a fused consumer supplies its own OutputPolicy.
//
// Generation-2 SPLITK/NACC winners from a private sweep (bench/ops/nvfp4_qpn2_splitk_sweep.cu,
// the NVFP4 decode sweep for the measured envelope). Per-shape, not
// universal -- CTA count (n/32) is what actually decides it, and the three measured shapes land in
// three different places:
//   - gate_up (34816 rows, 1088 CTAs): SPLITK=16 at kTiles=1, SPLITK=8 at kTiles=2 (16 is *worse*
//     there -- 217.1 vs 236.5 GB/s at T=16).
//   - the split SwiGLU kernel's per-half shape (17408 rows, 544 CTAs): SPLITK=16 at *both*
//     kTiles=1 and kTiles=2 (344.2 vs 279.8 GB/s at T=4; 214.4 vs 209.3 at T=16) --
//     bench/ops/nvfp4_qpn2_split_shape_sweep.cu, deleted.
//   - down (5120 rows, 160 CTAs): SPLITK=8 tops out, 16 is worse.
// NACC barely moves any of them once SPLITK is right, so it only varies where it measured a real
// (if small) edge. Geometries this dispatch doesn't name (attn/gdn input, the 6144-residual)
// aren't reached by the mixed artifact's routing and fall to the SPLITK=8 default, which was never
// worse than production's SPLITK=4 baseline on any measured shape.
// `NINFER_TP4_QPN_STREAM` -- the two cache/unroll knobs below. Default ON since 2026-10-26:
// same-binary A/B, two alternating rounds, four widths, spec counters identical field by field:
// 512 -0.63%, 8k -0.35%, 32k -0.60%, 65k -0.65%. `=0` restores plain `__ldg` + the default unroll.
// Read once; a mid-run change has no effect.
inline bool qpn_streaming_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_TP4_QPN_STREAM");
        if (raw == nullptr || raw[0] == '\0') { return true; }
        return std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

// Upstream v0.2.0's per-shape table for the two knobs that leave the arithmetic alone: the decode
// residual pair and the attention/GDN input projections stream their weights (`__ldcs`) and unroll
// the group loop 4x; everything else keeps `__ldg` and the default unroll. The shapes listed are the
// tp4 shards this engine actually runs (1536/4352 at n=5120, and 3584/4096/4352 at k=5120); the
// tp2 extents are kept so a tp2 run inherits the same policy.
inline bool qpn_streaming_shape(int n, int k) noexcept {
    return (k == 5120 && (n == 3584 || n == 4096 || n == 4352)) ||
           (n == 5120 && (k == 1536 || k == 4352 || k == 3072)) ||
           (k == 5120 && (n == 7168 || n == 8192));
}

inline bool qpn_group_unroll_four(int n, int k) noexcept {
    return (k == 5120 && (n == 3584 || n == 4096 || n == 4352)) ||
           (n == 5120 && (k == 1536 || k == 4352));
}

template <int kTiles, int SPLITK, int NACC, class Activation, class OutputPolicy>
void launch_nvfp4_qpn_schedule(bool prepacked, dim3 grid, const std::uint8_t* codes,
                               const std::uint8_t* scales, const Activation* x, int n, int k,
                               int t, float inverse_weight_divisor, OutputPolicy output,
                               cudaStream_t stream) {
    if (prepacked) {
        const bool stream_knobs = qpn_streaming_enabled();
        const bool streaming    = stream_knobs && qpn_streaming_shape(n, k);
        const bool unroll_four  = stream_knobs && qpn_group_unroll_four(n, k);
        const bool any          = streaming || unroll_four;
        if (any) {
            if (streaming) {
                if (unroll_four) {
                    nvfp4_volta_qpn_prepacked_kernel<kTiles, SPLITK, NACC, OutputPolicy,
                                                     Activation, false, false, true, 4>
                        <<<grid, SPLITK * 32, 0, stream>>>(codes, scales, x, n, k, t,
                                                           inverse_weight_divisor, output);
                } else {
                    nvfp4_volta_qpn_prepacked_kernel<kTiles, SPLITK, NACC, OutputPolicy,
                                                     Activation, false, false, true>
                        <<<grid, SPLITK * 32, 0, stream>>>(codes, scales, x, n, k, t,
                                                           inverse_weight_divisor, output);
                }
            } else {
                nvfp4_volta_qpn_prepacked_kernel<kTiles, SPLITK, NACC, OutputPolicy,
                                                 Activation, false, false, false, 4>
                    <<<grid, SPLITK * 32, 0, stream>>>(codes, scales, x, n, k, t,
                                                       inverse_weight_divisor, output);
            }
            return;
        }
        nvfp4_volta_qpn_prepacked_kernel<kTiles, SPLITK, NACC>
            <<<grid, SPLITK * 32, 0, stream>>>(codes, scales, x, n, k, t,
                                               inverse_weight_divisor, output);
    } else {
        nvfp4_volta_qpn_gemm_kernel<kTiles, SPLITK, NACC>
            <<<grid, SPLITK * 32, 0, stream>>>(codes, scales, x, n, k, t,
                                               inverse_weight_divisor, output);
    }
}

// NINFER_QPN_GROUPED_8W: the grouped shard launch runs the eight-warp schedule instead of sixteen.
// Off by default, and it is a NUMERICS experiment, not a free win: SPLITK 16 -> 8 repartitions the
// 80 scale chunks of a k=5120 shard (ten a warp instead of five), so the cross-warp FP32 K reduction
// adds different partials in a different order.
//
// Why it is worth one measurement: with `__launch_bounds__(SPLITK*32, ...)` the sixteen-warp kernel
// compiles to exactly 64 registers (65536/512/2) and so runs 2 CTAs/SM, while the eight-warp one
// keeps 64 registers at 256 threads and runs 4 CTAs/SM -- the same 32 warps per SM, but twice the
// independent memory streams per SM. The production fork's equal-shape launch is the eight-warp one
// and measures ~1.9x our sixteen-warp grouped launch, after the *weight order* was ruled out (a
// packed-order grouped launch measured no change). CTA/warp geometry is the one difference left.
[[nodiscard]] inline bool qpn_grouped_8w_enabled() noexcept {
    // Read once: a grouped launch happens twice a layer, and this answers on the host path.
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_QPN_GROUPED_8W");
        return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
    }();
    return enabled;
}

// NINFER_QPN_GROUPED: one grouped launch of the native main loop's narrow schedule. Every part is
// the shape the table sends to <1, 16, 2>, so one instantiation covers them all and each part's
// arithmetic is the single-shape arithmetic, bit for bit. NINFER_QPN_GROUPED_8W swaps that one
// instantiation for its eight-warp sibling for the whole group (never a mix: one launch is one
// schedule), and leaves every other launch alone.
template <class Activation>
void launch_nvfp4_qpn_grouped_schedule(const Nvfp4QpnGroupList& groups, dim3 grid,
                                       const Activation* x, int k, int t, cudaStream_t stream) {
    const Nvfp4QpnGroup& first = groups.part[0];
    const Nvfp4ContiguousOutput output{static_cast<__nv_bfloat16*>(first.out), first.rows};
    if (qpn_grouped_8w_enabled()) {
        nvfp4_volta_qpn_gemm_kernel<1, 8, 2><<<grid, 8 * 32, 0, stream>>>(
            first.codes, first.scales, x, first.n, k, t, first.inverse_weight_divisor, output,
            groups);
        return;
    }
    nvfp4_volta_qpn_gemm_kernel<1, 16, 2><<<grid, 16 * 32, 0, stream>>>(
        first.codes, first.scales, x, first.n, k, t, first.inverse_weight_divisor, output, groups);
}

// NINFER_QPN_PAIR_GROUPED: one grouped launch of the *prepacked* main loop, for a pair of parents
// that share their activation, their k and their launcher-table entry -- the FFN gate/up pair,
// whose two parents are separate prepacked planes. The shard grouped launch above cannot cover
// them: the packed order is a different main loop (no activation PRMTs, one scale byte per group),
// so it gets its own entry rather than a template argument on the native one.
//
// Only the two table entries whose single-shape instantiation is unique are wired -- <1, 16, 1> with
// the streaming hint and the 4x group unroll (the packed table's gate/up, o_proj and down rows) and
// the narrow <1, 16, 2> -- so a grouped launch always runs exactly the instantiation each part's own
// launch would have, and every part's arithmetic stays the single-shape arithmetic bit for bit.
// `nvfp4_qpn_grouped_prepacked_shape` is the gate the caller's predicate must consult.
[[nodiscard]] inline bool nvfp4_qpn_grouped_prepacked_shape(int n, int k) noexcept {
    // The streaming split below is the read-once knob, so a run that turns it off keeps the
    // per-parent launches instead of mixing two instantiations in one A/B.
    if (!qpn_streaming_enabled()) { return false; }
    // NINFER_QPN_SHORT_K moves the k=1536 shape to its own instantiation; the grouped launch does
    // not mirror that table entry, so it declines rather than mix two reduction trees.
    if (k == 1536 && qpn_short_k_enabled()) { return false; }
    return (n == 4352 && k == 5120) || (n == 5120 && (k == 1536 || k == 4352)) ||
           (k == 5120 && n <= 1536);
}

template <class Activation, class OutputPolicy>
void launch_nvfp4_qpn_grouped_prepacked_schedule(const Nvfp4QpnGroupList& part_list,
                                                 const Activation* x, int k, int t,
                                                 OutputPolicy output, cudaStream_t stream) {
    const Nvfp4QpnGroup& first = part_list.part[0];
    unsigned blocks = 0;
    for (int i = 0; i < part_list.count; ++i) {
        blocks += static_cast<unsigned>((part_list.part[i].n + Nvfp4VoltaQpnSchedule::kColsPerCta -
                                         1) /
                                        Nvfp4VoltaQpnSchedule::kColsPerCta);
    }
    const dim3 grid(blocks);
    const int n = first.n;
    if ((n == 4352 && k == 5120) || (n == 5120 && (k == 1536 || k == 4352))) {
        // The packed table's <1, 16, 1> entry: both of these shapes stream their weights and unroll
        // the group loop 4x, which is the instantiation the per-parent launches take.
        nvfp4_volta_qpn_prepacked_kernel<1, 16, 1, OutputPolicy, Activation, false, false, true, 4>
            <<<grid, 16 * 32, 0, stream>>>(first.codes, first.scales, x, n, k, t,
                                           first.inverse_weight_divisor, output, part_list);
    } else {
        // The narrow entry (k == 5120 && n <= 1536): no streaming hint, default unroll.
        nvfp4_volta_qpn_prepacked_kernel<1, 16, 2, OutputPolicy, Activation>
            <<<grid, 16 * 32, 0, stream>>>(first.codes, first.scales, x, n, k, t,
                                           first.inverse_weight_divisor, output, part_list);
    }
}

template <class Activation, class OutputPolicy>
void launch_nvfp4_volta_qpn_with_activation(const Tensor& x, const Weight& w,
                                            const Activation* xd, OutputPolicy output,
                                            std::int32_t n, float inverse_weight_divisor,
                                            cudaStream_t stream) {
    using S              = Nvfp4VoltaQpnSchedule;
    const std::int32_t k = x.ne[0];
    const std::int32_t t = x.ne[1];

    const dim3 grid(static_cast<unsigned>((n + S::kColsPerCta - 1) / S::kColsPerCta));
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint8_t*>(w.scales);
    const bool prepacked  = w.layout == QuantLayout::VoltaQpnPrepacked;
    const bool gate_up    = (n == 34816 && k == 5120);
    const bool split_half = (n == 17408 && k == 5120);
    const bool tp2_down   = (n == 5120 && k == 8704);
    // [2026-11-16] The tp4 decode shards this engine actually runs are narrow in n (256/512/1536 at
    // k=5120), so the plain schedule puts only ceil(n/32) = 8-48 CTAs on 80 SMs and the kernel turns
    // latency-bound: the n=512 shape measures ~28 us against a 1.5 us DRAM floor. A 16-warp CTA
    // doubles the warps those few SMs hold, which is the same trade the fork's sweep made for its
    // 17408-row output projection (344 vs 279.8 GB/s).
    const bool narrow_n   = (k == 5120 && n <= 1536);
    // [2026-11-16 sweep] The microbenchmark's last remaining win (4352x5120 with <1,16,1>, -2.4% in
    // isolation) measured 93.0 tok/s in situ against 95.2, so the table stays as it was: every shape
    // is at the schedule the engine actually runs best.
    // [2026-11-17 sweep] The packed order changes which schedule wins, so the two layouts cannot
    // share one table: with fragment-order weights the narrow shards want 32 warps (16.2-16.8 us
    // against 19.5-23.3 native) while every wide shard wants 16 warps with a single accumulator
    // set (4352x5120 27.9, 5120x4352 27.3, 5120x1536 14.4). Only reached when the loader permuted
    // the weight (NINFER_QPN_PREPACK=1); the native table below is unchanged.
    if (t <= S::kRowsPerTile) {
        if (prepacked) {
            if (k == 5120 && n <= 1536) {
                launch_nvfp4_qpn_schedule<1, 16, 2>(prepacked, grid, codes, scales, xd, n, k, t,
                                                    inverse_weight_divisor, output, stream);
            } else if (n == 5120 && k == 1536 && qpn_short_k_enabled()) {
                // [2026-11-17] k=1536 has scale_tiles 24: SPLITK 16 gives stq=1, so fifteen warps
                // take one chunk and the last takes nine (measured 12.3 us against a 4.9 us DRAM
                // floor, 40%). Eight warps divide it exactly (stq=3, last also three), so the CTA's
                // critical path is three chunks instead of nine: +1.2% e2e. Off by default because
                // eight warps is a different FP32 K-reduction tree -- the values shift by ~1e-7
                // relative and a greedy step that was a near tie can pick the other token (four
                // 160-token prompts: two diverge), so it is a numerics A/B and not a free win.
                launch_nvfp4_qpn_schedule<1, 8, 1>(prepacked, grid, codes, scales, xd, n, k, t,
                                                   inverse_weight_divisor, output, stream);
            } else if ((n == 4352 && k == 5120) || (n == 5120 && (k == 1536 || k == 4352))) {
                launch_nvfp4_qpn_schedule<1, 16, 1>(prepacked, grid, codes, scales, xd, n, k, t,
                                                    inverse_weight_divisor, output, stream);
            } else {
                launch_nvfp4_qpn_schedule<1, 8, 2>(prepacked, grid, codes, scales, xd, n, k, t,
                                                   inverse_weight_divisor, output, stream);
            }
        } else if (narrow_n) {
            launch_nvfp4_qpn_schedule<1, 16, 2>(prepacked, grid, codes, scales, xd, n, k, t,
                                                inverse_weight_divisor, output, stream);
        } else if (gate_up || split_half || tp2_down) {
            launch_nvfp4_qpn_schedule<1, 16, 2>(prepacked, grid, codes, scales, xd, n, k, t,
                                                inverse_weight_divisor, output, stream);
        } else {
            launch_nvfp4_qpn_schedule<1, 8, 2>(prepacked, grid, codes, scales, xd, n, k, t,
                                               inverse_weight_divisor, output, stream);
        }
    } else if (t <= 2 * S::kRowsPerTile) {
        if (split_half) {
            // NACC1 and NACC2 tied exactly at T=16 (233.8us both); NACC1 for the smaller register
            // footprint.
            launch_nvfp4_qpn_schedule<2, 16, 1>(prepacked, grid, codes, scales, xd, n, k, t,
                                                inverse_weight_divisor, output, stream);
        } else {
            launch_nvfp4_qpn_schedule<2, 8, 1>(prepacked, grid, codes, scales, xd, n, k, t,
                                               inverse_weight_divisor, output, stream);
        }
    } else {
        launch_nvfp4_qpn_schedule<4, 8, 1>(prepacked, grid, codes, scales, xd, n, k, t,
                                           inverse_weight_divisor, output, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class OutputPolicy>
void launch_nvfp4_volta_qpn_with_output(const Tensor& x, const Weight& w, OutputPolicy output,
                                        std::int32_t n, float inverse_weight_divisor,
                                        cudaStream_t stream) {
    launch_nvfp4_volta_qpn_with_activation(
        x, w, static_cast<const __nv_bfloat16*>(x.data), output, n, inverse_weight_divisor,
        stream);
}

template <class OutputPolicy>
void launch_nvfp4_volta_qpn_with_fp16_activation(const Tensor& x, const Weight& w,
                                                 const half* x_fp16, OutputPolicy output,
                                                 std::int32_t n, float inverse_weight_divisor,
                                                 cudaStream_t stream) {
    launch_nvfp4_volta_qpn_with_activation(x, w, x_fp16, output, n, inverse_weight_divisor,
                                           stream);
}

// --- Precast FP16 activation image (upstream v0.2.0's small-T path) ------------------------------
//
// WHY. Every CTA of this GEMM contracts over the whole k axis, so *every* CTA has to convert the
// activation slice it reads: `Activation == __nv_bfloat16` costs 8 cvt per 16-byte load, and with
// kColsPerCta = 32 the grid is n/32 CTAs wide -- for the 3584x5120 attention input projection at
// T=5 that is 112 CTAs converting the same 5120x5 image, 112 times over. Upstream v0.2.0 casts the
// image once into a workspace (bf16 -> fp16, `__float2half_rn`) and launches the `half` template
// arm. Same conversion, same rounding (this file's bf16 arm already uses
// `__float2half(__bfloat162float(v))`, which IS round-to-nearest-even), so the two paths are
// bit-identical -- only the number of times the conversion runs changes.
//
// Measured on the 3584x5120 attention input projection at T=5 (nsys, both sides' switches off):
// upstream 18.9 us/call, ours 36.1 us/call before this path, tight distributions on both sides.
//
// The shape gate is upstream's, verbatim: the decode verify widths (T 4..6) plus the GDN output
// projection's n=5120/k=3072 at T 1..8. `NINFER_TP4_QPN_PRECAST=0` keeps the in-kernel arm.
// Templated only so this header's multiple including translation units get one weak definition
// instead of an nvlink "multiple definition" (a plain __global__ in a header cannot be shared).
template <int = 0>
__global__ void nvfp4_volta_qpn_cast_activation_kernel(const __nv_bfloat16* __restrict__ input,
                                                       half* __restrict__ output, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { output[i] = __float2half_rn(__bfloat162float(input[i])); }
}

template <class OutputPolicy>
void launch_nvfp4_volta_qpn_with_precast_output(const Tensor& x, const Weight& w,
                                                OutputPolicy output, std::int32_t n,
                                                WorkspaceArena& workspace, cudaStream_t stream) {
    auto scope        = workspace.scope();
    Tensor activation = workspace.alloc(DType::FP16, {x.ne[0], x.ne[1]});
    const int count   = static_cast<int>(x.numel());
    nvfp4_volta_qpn_cast_activation_kernel<><<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<half*>(activation.data), count);
    CUDA_CHECK(cudaGetLastError());
    launch_nvfp4_volta_qpn_with_fp16_activation(
        activation, w, static_cast<const half*>(activation.data), output, n,
        1.0F / w.weight_scale_divisor, stream);
}

#endif // sm_70

} // namespace ninfer::ops::detail
