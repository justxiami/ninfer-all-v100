#pragma once

// Fused-dequant Q4 (nibble codes over [-8, 7], one FP16 scale per 64 k values, RowSplit layout) x
// BF16 GEMM on Volta tensor cores, in the quadpair-split-N form (sm_70 only).
//
// [port 2026-11-16] Copied from the local ninfer-v100-tp4 fork's `q4_volta_qpn_gemm.cuh`. Sibling of
// q8_volta_qpn_gemm.cuh and of the NVFP4 QPN decode GEMM this tree already runs: same 8(T) x 32(N)
// warp tile, same fragment maps (v100-skinny's, byte-verified on real V100 hardware -- do not
// re-derive them), same one-barrier cross-warp K reduce. The main loop is the fork's arithmetic
// unchanged; the port's edits are the output-policy epilogue (ops/common/volta_qpn_output.cuh,
// which reproduces sm70::DestinationEpilogue exactly), the include paths, and the indentation of the
// group/block loops.
//
// Why it exists. The companion route (q4_a16_mma) maps T to mma.sync.m8n8k4's 32-row A axis and N
// to its 8-row B axis, giving a 32x8 warp tile -- right at T=24-32, badly wrong below: at T=4 and T=8
// it pads 28 and 24 of its 32 A rows with zeros, so 87% / 75% of every MMA is wasted work. Those are
// exactly the widths decode/verify produces, which is why those points fell to the SIMT
// `sm70::small_project_kernel<Q4Decoder,1,true,8>` -- which the 2026-11-16 nsys of the QPN build
// measured at 2.46 s over 8,416 calls (median 291.8 us, and the median is what hurts: this is the
// wide down/output-projection plane, so each call streams a large weight).
//
// This kernel is the other assignment of the same instruction. m8n8k4 is issued per *quadpair*: one
// warp instruction is four independent 8x8x4 MMAs. The companion kernel gives all four quadpairs the
// same B (the I-major-mirrored replication volta_load_k implements) and splits the A rows between
// them; here the four quadpairs split N instead -- quadpair q owns output rows q*8..q*8+7 -- and all
// four share the same 8x4 activation tile, because the A fragment map depends only on lane position
// *inside* the quadpair. So the warp tile is 8(T) x 32(N), and activation traffic per weight byte
// drops 4x because one A fragment feeds four MMAs instead of one.
//
// Three things follow from the mapping and are load-bearing:
//
//   - No shared memory and no barrier in the main loop (see the Q8 sibling). The `__syncthreads()`
//     at the output is the cross-warp K reduce, which also replaces every split-K artifact.
//   - Q4's stored nibble order already IS the B-fragment order. Decoding one code byte as
//     ((b & 0x0f) | ((b & 0xf0) << 12)) puts weights k and k+1 in one half2, and a mma.sync.m8n8k4
//     slice consumes exactly two such half2 as its four k. Nothing to repack.
//   - One fp16 group scale is held in a register across exactly its group's 16 MMA slices
//     (Q4's kGroupK = 64 = 16 slices x 4 k).
//
// The one cost the fork's source does not pay: its activations are already FP16, while this tree's
// are BF16, so every lane converts the 8 activations of its row per MMA pair. Quadpair siblings
// convert the same values, so that work is 4x redundant -- the price of keeping activations out of
// shared memory.

#include "ops/common/volta_mma.cuh"
#include "ops/common/volta_qpn_output.cuh"
#include "ops/linear/q4/q4_rowsplit_storage.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700

struct Q4VoltaQpnSchedule {
    static constexpr int kWarps       = 4;  // warps per CTA; they split K, not N
    static constexpr int kColsPerCta  = 32; // output rows per CTA (mma's N axis)
    static constexpr int kRowsPerTile = 8;  // tokens per A tile (mma's M axis)
    static constexpr int kThreads     = kWarps * 32;
};

// `kTiles` is the number of 8-row A tiles, so T <= 8 * kTiles. The two-tile form decodes each weight
// group once and feeds both A tiles from it, so T=9..16 costs close to T=8 rather than double. Both
// arms are instantiated: unlike the Q8 sibling, Q4's live widths straddle 8 (a two-lane MTP verify
// carries T=10).
//
// `kBlk` is how many Q4 groups a lane reads before consuming any of them; kBlk * kCodeBytesPerGroup
// bytes. It trades registers for read efficiency -- see the block below -- and the right value
// depends on n, which is why it is the launcher's to pick.
template <int kTiles, int kBlk, class OutputPolicy, bool Prepacked = false>
__global__ __launch_bounds__(Q4VoltaQpnSchedule::kThreads, 8) void q4_volta_qpn_gemm_kernel(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, int n, int k, int t, int padded_groups, int panel_shift,
    OutputPolicy output) {
    using S = Q4VoltaQpnSchedule;
    constexpr int kGroupK = Q4RowSplitStorage::kGroupK;
    constexpr int kCodeB  = Q4RowSplitStorage::kCodeBytesPerGroup;

    __shared__ float cs[S::kWarps][kTiles * S::kRowsPerTile * S::kColsPerCta];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    // Quadpair index, and this lane's position inside it. `r` is both the A row (token) and the
    // B column local to the quadpair -- that identity is what makes quadpair siblings share A.
    const int qp = (lane >> 2) & 3;
    const int r  = (lane & 3) + ((lane & 16) != 0 ? 4 : 0);

    const int col  = static_cast<int>(blockIdx.x) * S::kColsPerCta + qp * 8 + r;
    const int good = col < n;

    const int groups = k / kGroupK;
    const int gq     = groups / S::kWarps;
    const int g0     = warp * gq;
    const int gend   = (warp == S::kWarps - 1) ? groups : g0 + gq;

    // Row pitch, written as sm70_small.cuh's RowSplitView::record formula so the Q4/Q8 SIMT route's
    // addressing and this one cannot drift. RowSplit (`panel_shift` 0) is the plain row-major form:
    // row base `row * groups_per_row * bytes`, group stride `bytes`. RowSplitPanel groups
    // kRowSplitPanelRows consecutive rows into a panel whose base advances by
    // `2^shift * groups_per_row * bytes`; inside it a row's records are `bytes` apart and the group
    // stride widens to `bytes * 2^shift` (artifact/permute_row_split.cu: within a panel, row-major
    // (row, group) becomes group-major (group, row)). Shifts and multiplies collapse to the same
    // code when the shift is zero, so there is no second path to keep in sync. Scales stay row-major
    // in both layouts (permute_row_split.cu), so srow is layout-independent.
    // `padded_groups` is the padded k over the group size, not the caller's k: a padded row's tail
    // groups are simply never read.
    const std::int64_t out_row     = good ? col : 0;
    const std::int64_t row_mask    = (std::int64_t{1} << panel_shift) - 1;
    const std::int64_t group_bytes = static_cast<std::int64_t>(kCodeB) << panel_shift;
    const std::uint8_t* crow =
        codes + ((out_row & ~row_mask) * padded_groups + (out_row & row_mask)) * kCodeB;
    const std::uint16_t* srow = reinterpret_cast<const std::uint16_t*>(
        scales + out_row * padded_groups * Q4RowSplitStorage::kScaleBytesPerGroup);

    // A load-time prepacked plane (q4_prepack_sm70.cu) carries the same records in
    // [tile32][group][lane] order, so a warp's 32 lanes read one contiguous 32-byte record each
    // instead of 32 rows' records strided by the row pitch. Only the addresses below change: the
    // group split, the decode, the mma chain and the epilogue are the row-split kernel's.
    constexpr std::int64_t kTileBytes = 32 * 32; // 32 rows x 32 code bytes per group
    const std::uint8_t* tile_codes =
        Prepacked ? codes + static_cast<std::int64_t>(blockIdx.x) * padded_groups * kTileBytes
                  : nullptr;
    // One scale word per (tile, group, lane): the tile stride is 32 lanes x 32 groups-worth of
    // words, i.e. `padded_groups * 32` ELEMENTS -- kScaleBytesPerGroup of them per element. Writing
    // it as a byte offset on `scales` and then indexing as uint16 is how this read was half the
    // right stride for a day: every tile but the first took its neighbour's scales.
    const std::uint16_t* tile_scales =
        Prepacked ? reinterpret_cast<const std::uint16_t*>(
                        scales + static_cast<std::int64_t>(blockIdx.x) * padded_groups * 32 *
                                     Q4RowSplitStorage::kScaleBytesPerGroup)
                  : nullptr;
    const int lane_in_tile = static_cast<int>(lane);

    float c[kTiles][8];
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { c[tile][i] = 0.0f; }
    }

    const half2 bias = __half2half2(__ushort_as_half(0x6408)); // 1032.0

    // Weight loads are the DRAM traffic and they are scattered: lane L owns output row qp*8 + r, so
    // a warp's 32 lanes read 32 *different* rows at the same group offset, strided by the row pitch.
    // Nothing coalesces, so each is a separate long-latency request -- and with the loads issued
    // immediately before the MMAs that consume them, ncu measured 25.53 of the warp-cycles-per-
    // issued-instruction in long_scoreboard, with the SM retiring 0.25 instructions per cycle. So the
    // group loop issues a block of weight reads up front and then runs their MMA slices while the
    // rest are still in flight. It is blocked by kBlk groups for a second reason: a lane streams its
    // own weight row sequentially, but a warp's 32 lanes stream 32 *different* rows at once, and at
    // 640 resident CTAs that is ~82k concurrent streams whose 128B lines would all have to stay
    // resident in a 6 MB L2 to be reused. They cannot -- at n=34816 DRAM read measured 2.44x the
    // weight with L2 at 38%, against 1.05x and 64% at n=6144, which is where 128B x streams stops
    // fitting. Consuming a whole line per lane per iteration means each line is touched once and
    // fully used, so residency stops mattering, and it puts 2*kBlk loads in flight to cover their
    // latency. Double-buffering the blocks on top of this does not work: at kBlk=4 the two live
    // blocks are 16 uint4 = 64 registers of weight data alone, against the 64-register budget
    // __launch_bounds__(128, 8) allows, so it spills and costs 1.6x (n=34816 T=5: 327.7us ->
    // 531.4). The block itself is the latency hiding.
    uint4 cw[2 * kBlk];
    std::uint16_t scv[kBlk];

    for (int gb = g0; gb < gend; gb += kBlk) {
        const int blk  = min(kBlk, gend - gb);
        const int last = gend - 1;
#pragma unroll
        for (int e = 0; e < kBlk; ++e) {
            const int g           = min(gb + e, last);
            const std::uint8_t* p = Prepacked
                                        ? tile_codes + static_cast<std::int64_t>(g) * kTileBytes +
                                              static_cast<std::int64_t>(lane_in_tile) * 32
                                        : crow + static_cast<std::int64_t>(g) * group_bytes;
            cw[2 * e]             = __ldg(reinterpret_cast<const uint4*>(p));
            cw[2 * e + 1]         = __ldg(reinterpret_cast<const uint4*>(p + 16));
            scv[e] = Prepacked ? tile_scales[static_cast<std::int64_t>(g) * 32 + lane_in_tile]
                               : (good ? srow[g] : static_cast<std::uint16_t>(0));
        }

        for (int e = 0; e < blk; ++e) {
            const int g     = gb + e;
            const half2 sc2 = __half2half2(__ushort_as_half(scv[e]));
            // 32 code bytes = one Q4 group = 64 k-elements.
            const std::uint32_t words[8] = {cw[2 * e].x,     cw[2 * e].y,     cw[2 * e].z,
                                            cw[2 * e].w,     cw[2 * e + 1].x, cw[2 * e + 1].y,
                                            cw[2 * e + 1].z, cw[2 * e + 1].w};

#pragma unroll
            for (int w = 0; w < 8; ++w) {
                // One uint32 = 4 code bytes = 8 adjacent k. Byte j decodes straight into
                // half2(k=2j, k=2j+1), which is already the B-fragment register pair.
                const std::uint32_t p4 = words[w] ^ 0x88888888u;
                half2 b[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::uint32_t byte = (p4 >> (8 * j)) & 0xffu;
                    std::uint32_t bits = ((byte & 0x0fu) | ((byte & 0xf0u) << 12)) | 0x64006400u;
                    b[j] = __hmul2(__hsub2(half2_from_bits(bits), bias), sc2);
                }
                const unsigned* B = reinterpret_cast<const unsigned*>(b);
                const int kbase   = g * kGroupK + w * 8;

#pragma unroll
                for (int tile = 0; tile < kTiles; ++tile) {
                    const int row = tile * S::kRowsPerTile + r;
                    half2 a[4];
                    if (row < t) {
                        const __nv_bfloat16* xrow = x + static_cast<std::int64_t>(row) * k + kbase;
                        const uint4 raw           = *reinterpret_cast<const uint4*>(xrow);
                        const auto* src           = reinterpret_cast<const __nv_bfloat16*>(&raw);
                        __half tmp[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            tmp[j] = __float2half(__bfloat162float(src[j]));
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            a[j] = *reinterpret_cast<const half2*>(tmp + 2 * j);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) { a[j] = __half2half2(__ushort_as_half(0)); }
                    }
                    const unsigned* A = reinterpret_cast<const unsigned*>(a);
                    volta_mma_qp_n(c[tile], A[0], A[1], B[0], B[1]); // k slice 0
                    volta_mma_qp_n(c[tile], A[2], A[3], B[2], B[3]); // k slice 1
                }
            }
        }
    }

    // C map (v100-skinny mma8_probe.cu, roles swapped): register i of lane L holds
    //   A row  (i & 2) | ((L & 16) ? 4 : 0) | (L & 1)
    //   B col  (i & 1) | (((L >> 1) & 1) << 1) | ((i >> 2) << 2)   -- quadpair-local, + qp * 8
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (i & 2) | ((lane & 16) != 0 ? 4 : 0) | (lane & 1);
            const int cl  = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            cs[warp][(tile * S::kRowsPerTile + row) * S::kColsPerCta + qp * 8 + cl] = c[tile][i];
        }
    }
    __syncthreads(); // the only barrier: cross-warp K reduce

    constexpr int kOut = kTiles * S::kRowsPerTile * S::kColsPerCta;
    for (int e = static_cast<int>(threadIdx.x); e < kOut; e += S::kThreads) {
        const int row  = e / S::kColsPerCta;
        const int cl   = e % S::kColsPerCta;
        const int ocol = static_cast<int>(blockIdx.x) * S::kColsPerCta + cl;
        if (row < t && ocol < n) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < S::kWarps; ++w) { v += cs[w][e]; }
            // The group scale was folded into B before the mma, so the epilogue's arithmetic is the
            // destination's alone (matching the Q8 and NVFP4 siblings' unscaled stores).
            output.store(ocol, row, v);
        }
    }
}

#endif // sm_70

} // namespace ninfer::ops::detail
