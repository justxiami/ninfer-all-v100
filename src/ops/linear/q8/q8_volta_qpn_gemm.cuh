#pragma once

// Fused-dequant Q8 (signed int8 codes, one FP16 scale per 32 k values, RowSplit layout) x BF16 GEMM
// on Volta tensor cores, in the quadpair-split-N form (sm_70 only).
//
// [port 2026-11-16] Copied from the local ninfer-v100-tp4 fork's `w8_volta_qpn_gemm.cuh` (there
// called "W8"; this tree names the format Q8 and keeps its planes in
// `ops/linear/q8/q8_rowsplit_storage.cuh`, whose group constants are byte-identical). It is the Q8
// sibling of the NVFP4 QPN decode GEMM this tree already runs
// (`ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh`): same 8(T) x 32(N) warp tile, same fragment maps
// (v100-skinny's, byte-verified on real V100 hardware -- do not re-derive them), same single
// `__syncthreads()` cross-warp K reduce. What differs is the decoder and the scale cadence only, so
// the main loop below is the fork's arithmetic unchanged; the port's only edits are the storage
// struct's name, the output-policy epilogue (see ops/common/volta_qpn_output.cuh, which reproduces
// sm70::DestinationEpilogue exactly) and the include paths.
//
// Why it exists at all. Upstream routes every T<65 width through the SIMT
// `sm70::small_project_kernel<Q8Decoder,1,true,8>`, which the 2026-11-16 nsys of the QPN build
// measured at 5.94 s over 71,691 calls (median 33.0 us) -- 4.1 ms/round over 619 rounds, against a
// 27B-class weight plane that should stream in a fraction of that. Quadpair-split-N puts T on
// mma.sync.m8n8k4's 8-row A axis instead of its 32-row one (the 32x8 fused route pads 28 of 32 rows
// at T=4), and all four quadpairs share one A fragment, so activation traffic per weight byte drops
// 4x.
//
// Two mapping consequences are load-bearing:
//
//   - No shared memory and no barrier in the main loop. Activations are read straight from global
//     (x is KB-scale, L1/L2-resident, and quadpair-sibling lanes hit the same line); weights stream
//     global -> register. The `__syncthreads()` at the output is the cross-warp K reduce, which
//     also replaces the split-K workspace, memset and atomics a split-K kernel would need: the
//     CTA's four warps split K so the grid can stay at N/32.
//   - kGroupK is 32 and kCodeBytesPerGroup is 32, so one group is 32 code bytes covering 32 k --
//     half the k per byte of the Q4 sibling, but the same 128B blocked read covers 4 groups, so the
//     loop structure is identical. The decode is the 8-bit magic-number identity the SIMT atom
//     uses: 0x6400 | u is exactly 1024 + u as FP16, so biasing a code byte by XOR 0x80 into
//     u = b + 128 makes it 1152 + b, and one `__hsub2` against 1152.0 recovers the signed code --
//     exact, because FP16 represents every integer this drills through. One uint2 of codes is 8
//     adjacent k, decoding straight into the four half2 that two mma slices consume; no repacking.

#include "ops/common/volta_mma.cuh"
#include "ops/common/volta_qpn_output.cuh"
#include "ops/linear/q8/q8_rowsplit_storage.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700

struct Q8VoltaQpnSchedule {
    static constexpr int kWarps       = 4;  // warps per CTA; they split K, not N
    static constexpr int kColsPerCta  = 32; // output rows per CTA (mma's N axis)
    static constexpr int kRowsPerTile = 8;  // tokens per A tile (mma's M axis)
    static constexpr int kThreads     = kWarps * 32;
};

// One part of a grouped launch (the NVFP4 sibling's Nvfp4QpnGroup): the part's own planes and
// destination, and the CTA its rows start at. `n`/`first_block` are the part's output rows and the
// prefix sum of every earlier part's ceil(n/32) blocks, so a CTA finds its part by comparison alone.
// All parts of one launch share k, the padded group count, the row-split panel shift and the width.
struct Q8QpnGroup {
    const std::uint8_t* codes;
    const std::uint8_t* scales; // the plane's bytes; the kernel reinterprets them as fp16 scales
    void* out;                  // the part's first destination row, as the policy's element type
    std::int32_t n;
    std::int32_t first_block;
};

struct Q8QpnGroupList {
    Q8QpnGroup part[8];
    std::int32_t count;
};

// `kTiles` is the number of 8-row A tiles, so T <= 8 * kTiles. Only kTiles=1 is instantiated: the
// fork measured a two-tile form for the wide output head and it loses (it doubles the MMA work for
// a second tile the decode shape does not need -- 5115-5658 us against the 32x8 fused route's
// 5390-5502 over T=9..16), and Q4's sibling shows the same crossover. Q8's live widths are the
// decode/verify ones (T <= 8), so the width gate in q8_volta_qpn_supported() stops there.
//
// `kBlk` is how many Q8 groups a lane reads before consuming any of them, in units of
// kCodeBytesPerGroup. A lane streams its own weight row, but a warp's 32 lanes stream 32 *different*
// rows at once; consuming a whole 128B line per lane per iteration is what keeps those scattered
// reads off DRAM (the Q4 sibling carries the measurement: 2.44x the weight read at n=34816 with L2
// at 38%, against 1.05x where 128B x streams still fit). See the launcher for the value used.
template <int kTiles, int kBlk, class OutputPolicy>
__global__ __launch_bounds__(Q8VoltaQpnSchedule::kThreads, 8) void q8_volta_qpn_gemm_kernel(
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, int n, int k, int t, int padded_groups, int panel_shift,
    OutputPolicy output, const Q8QpnGroupList group_list = Q8QpnGroupList{},
    // NINFER_MTP_FC_KSHARD: `k` may be one contiguous slice of the contracted axis, starting at
    // `k_begin` (in values, a multiple of the group) of a plane whose activation row stride is
    // `x_k`. Both default to the whole axis (k_begin 0, x_k 0 == k), which is the previous
    // addressing to the byte: `padded_groups` above is already the full plane's, so the weight's
    // row pitch, the scale plane's and the code plane's never move.
    int k_begin = 0, int x_k = 0) {
    using S = Q8VoltaQpnSchedule;
    constexpr int kGroupK = Q8RowSplitStorage::kGroupK;
    constexpr int kCodeB  = Q8RowSplitStorage::kCodeBytesPerGroup;
    static_assert(kGroupK == kCodeB, "Q8 stores one code byte per k");

    __shared__ float cs[S::kWarps][kTiles * S::kRowsPerTile * S::kColsPerCta];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    // Quadpair index, and this lane's position inside it. `r` is both the A row (token) and the
    // B column local to the quadpair -- that identity is what makes quadpair siblings share A.
    const int qp = (lane >> 2) & 3;
    const int r  = (lane & 3) + ((lane & 16) != 0 ? 4 : 0);

    // Which of a grouped launch's parts this CTA writes, and where it starts among them. The
    // single-shape launch passes an empty list and keeps blockIdx.x, so both paths run the same code
    // from here on -- the same reduction, the same epilogue, only a different destination plane.
    int part_block = static_cast<int>(blockIdx.x);
    if (group_list.count != 0) {
        int part = 0;
        while (part + 1 < group_list.count && part_block >= group_list.part[part + 1].first_block) {
            ++part;
        }
        part_block -= group_list.part[part].first_block;
        codes       = group_list.part[part].codes;
        scales      = group_list.part[part].scales;
        n           = group_list.part[part].n;
        output.retarget(group_list.part[part].out, group_list.part[part].n);
    }

    const int col  = part_block * S::kColsPerCta + qp * 8 + r;
    const int good = col < n;

    const int groups = k / kGroupK;                 // this launch's slice, in groups
    const int goff   = k_begin / kGroupK;           // where the slice starts in the plane
    const int gq     = groups / S::kWarps;
    const int g0     = warp * gq + goff;
    const int gend   = (warp == S::kWarps - 1) ? groups + goff : g0 + gq;
    // The activation's row stride: the slice's own k only when it is the whole axis.
    const int x_stride = x_k > 0 ? x_k : k;

    // Row pitch, written as sm70_small.cuh's RowSplitView::record formula so the Q8/Q4 SIMT route's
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
        scales + out_row * padded_groups * Q8RowSplitStorage::kScaleBytesPerGroup);

    float c[kTiles][8];
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { c[tile][i] = 0.0f; }
    }

    const half2 bias = __half2half2(__ushort_as_half(0x6480)); // 1152.0

    static_assert(kBlk == 4, "the vector scale load below assumes kBlk fp16 scales are 8 bytes");
    // Whether the 8-byte vector read below is legal. A row's scale base is cudaMalloc-aligned plus
    // `out_row * padded_groups * 2` bytes, so what decides it is the row pitch: the read needs
    // padded_groups * 2 % 8 == 0, i.e. a padded group count that is a multiple of four. Every shape
    // the fork ran satisfied that (k's group count is 4 x an integer for every k it served), but a
    // padded plane does not have to, and reading one as uint2 faults with "misaligned address" --
    // found by the numeric check on k=640 with one padded group, not by inspection. The flag is
    // uniform across the warp, so the fallback costs a branch and no divergence.
    const bool scale_vector = (padded_groups & 3) == 0;
    // 32 code bytes per group, so kBlk groups is kBlk * 2 uint4 and kBlk * 32 k-elements.
    uint4 cw[2 * kBlk];
    std::uint16_t scv[kBlk];

    for (int gb = g0; gb < gend; gb += kBlk) {
        const int blk  = min(kBlk, gend - gb);
        const int last = gend - 1;
#pragma unroll
        for (int e = 0; e < kBlk; ++e) {
            const int g           = min(gb + e, last);
            const std::uint8_t* p = crow + static_cast<std::int64_t>(g) * group_bytes;
            cw[2 * e]             = __ldg(reinterpret_cast<const uint4*>(p));
            cw[2 * e + 1]         = __ldg(reinterpret_cast<const uint4*>(p + 16));
        }
        // Scales blocked as well, and this matters more than it looks. One fp16 scale per 32 k
        // means the plane is 2x the Q4 sibling's on the same shape, and a 2-byte load per lane
        // fetches a whole 32B sector for it -- a 16x amplification. Reading the block's kBlk scales
        // as one 8-byte vector cuts that to 4x. `gb % kBlk` is why the guard is there rather than
        // just `blk == kBlk`: g0 starts at a warp's own offset, which need not be block-aligned.
        if (scale_vector && blk == kBlk && (gb % kBlk) == 0) {
            const uint2 packed =
                __ldg(reinterpret_cast<const uint2*>(srow + gb)); // kBlk == 4 fp16 scales
            const auto* sc = reinterpret_cast<const std::uint16_t*>(&packed);
#pragma unroll
            for (int e = 0; e < kBlk; ++e) { scv[e] = good ? sc[e] : static_cast<std::uint16_t>(0); }
        } else {
#pragma unroll
            for (int e = 0; e < kBlk; ++e) {
                const int g = min(gb + e, last);
                scv[e]      = good ? srow[g] : static_cast<std::uint16_t>(0);
            }
        }

        for (int e = 0; e < blk; ++e) {
            const int g     = gb + e;
            const half2 sc2 = __half2half2(__ushort_as_half(scv[e]));
            const std::uint32_t words[8] = {cw[2 * e].x,     cw[2 * e].y,     cw[2 * e].z,
                                            cw[2 * e].w,     cw[2 * e + 1].x, cw[2 * e + 1].y,
                                            cw[2 * e + 1].z, cw[2 * e + 1].w};

#pragma unroll
            for (int u = 0; u < 4; ++u) {
                // One uint2 = 8 code bytes = 8 adjacent k, decoding into the four half2 that two
                // mma slices consume: byte j becomes half lane j of the pair, so b[2*jj] and
                // b[2*jj+1] hold k = 8u + 4jj .. 8u + 4jj + 3 in PTX fragment order.
                const std::uint32_t w0 = words[2 * u] ^ 0x80808080u;
                const std::uint32_t w1 = words[2 * u + 1] ^ 0x80808080u;
                half2 b[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::uint32_t src = (j < 2) ? w0 : w1;
                    const int shift         = (j & 1) * 16;
                    std::uint32_t bits =
                        (((src >> shift) & 0xffu) | (((src >> shift) & 0xff00u) << 8)) |
                        0x64006400u;
                    b[j] = __hmul2(__hsub2(half2_from_bits(bits), bias), sc2);
                }
                const unsigned* B = reinterpret_cast<const unsigned*>(b);
                const int kbase   = g * kGroupK + u * 8;

#pragma unroll
                for (int tile = 0; tile < kTiles; ++tile) {
                    const int row = tile * S::kRowsPerTile + r;
                    half2 a[4];
                    if (row < t) {
                        const __nv_bfloat16* xrow =
                            x + static_cast<std::int64_t>(row) * x_stride + kbase;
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
        const int ocol = part_block * S::kColsPerCta + cl;
        if (row < t && ocol < n) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < S::kWarps; ++w) { v += cs[w][e]; }
            // The group scale was folded into B before the mma, so unlike NVFP4's e4m3 scale there
            // is no remaining factor here: the epilogue's arithmetic is the destination's alone.
            output.store(ocol, row, v);
        }
    }
}

#endif // sm_70

} // namespace ninfer::ops::detail
