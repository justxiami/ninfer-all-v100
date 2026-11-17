#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_pair_qpn.h"

#include "core/device_launch.h"
#include "ops/common/math.cuh"
#include "ops/linear/nvfp4/nvfp4_output.cuh"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_launch.h"
#include "ops/linear/sm70/sm70_project.h"

#include <cuda_bf16.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

// The fused gate/up pair this file adds to the two-parent linear_swiglu overload; see the header for
// why it exists, why it is bit-identical to linear + linear + silu_mul, and what it rejects.
//
// The whole port is two launches of the ported QPN kernel with different epilogues -- no new main
// loop, no new schedule, no change to nvfp4_volta_qpn_gemm.cuh. That is deliberate: the fork's own
// split implementation measured this shape of the fusion ahead of its one-kernel paired variant
// (nvfp4_linear_swiglu_qpn_split.cuh: two plain QPN2 passes read 371.6 GB/s each against the fused
// kernel's 225.4 GB/s on the gate_up shape at T=4), so the pair kernel the fusion would need is not
// where this deployment's seconds are.

namespace ninfer::ops::detail {
#if defined(NINFER_TIER_VOLTA)
namespace {

bool aligned16(const void* pointer) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & 15U) == 0;
}

// `NINFER_QPN_PAIR=0` keeps the generic linear + linear + silu_mul composition for this shape, so
// the fusion can be rolled back inside one binary; on by default. Read once, like the port's other
// switches -- a mid-run change has no effect.
bool pair_fusion_enabled() {
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_QPN_PAIR");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

// The QPN port's own kill switch, sm70_project.cu's qpn_env_enabled, which is file-local there and
// so has to be answered here too: with NINFER_QPN=0 every NVFP4 projection runs the original SIMT
// route, and this entry must not sneak past it.
bool qpn_route_enabled() {
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_QPN");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

// One line per accepted call while `NINFER_QPN_PAIR_LOG=1`, capped like sm70_project.cu's qpn_trace.
// Both routes launch the same QPN kernel at the same schedule, so a trace (or the missing
// silu_and_mul_fp32_kernel launch) is the only way to tell which one ran.
void pair_trace(const char* entry, const Tensor& x, const Weight& gate) {
    if (std::getenv("NINFER_QPN_PAIR_LOG") == nullptr) { return; }
    static std::atomic<int> lines{0};
    if (lines.fetch_add(1) >= 24) { return; }
    std::fprintf(stderr, "[qpn-pair] %s n=%d k=%d t=%d layout=%d div=%g\n", entry, gate.n,
                 gate.k, x.ne[1], static_cast<int>(gate.layout),
                 static_cast<double>(gate.weight_scale_divisor));
}

// One source per plane: the QPN route reads a single `weight_scale_divisor`, so a plane assembled
// from several sources (one divisor per block of rows) is not something it can execute. Mirrors
// sm70_project.cu's qpn_route, which accepts a null divisor array and refuses a multi-source one.
bool single_source_divisor(const Weight& w) {
    return !(w.weight_divisors != nullptr && w.weight_divisor_rows != w.n);
}

// The up projection's epilogue: the gate half is already in the FP32 plane the first launch wrote,
// so SwiGLU happens here, in FP32, and the result crosses to BF16 exactly once. This is the
// arithmetic of ops/kernel/silu_and_mul.cuh's silu_and_mul_fp32_kernel -- the kernel silu_mul()
// launches today -- with the FP32 plane read folded into the store.
struct Nvfp4SwiGluFromGateOutput {
    const float* gate;
    __nv_bfloat16* out;
    std::int32_t rows;

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float up) const {
        const std::int64_t index = static_cast<std::int64_t>(token) * rows + parent_row;
        out[index]               = __float2bfloat16_rn(silu(gate[index]) * up);
    }
};

// Launch one parent through the ported QPN GEMM, into whichever epilogue the caller names.
template <class Output>
void project_parent(const Tensor& x, const Weight& w, Output output, std::int32_t n,
                    cudaStream_t stream) {
    launch_nvfp4_volta_qpn_with_activation(
        x, w, static_cast<const __nv_bfloat16*>(x.data), output, n,
        1.0F / w.weight_scale_divisor, stream);
}

// --- The fused pair ---------------------------------------------------------------------------
//
// `NINFER_QPN_PAIR_FUSED=1` collapses the two launches above into one: one CTA owns both parents'
// 32-column tile, with two independent warp groups (group 0 = gate, group 1 = up) inside it. That
// is this repo's own PairedProjection shape (nvfp4_volta_qpn_gemm.cuh:296-299 -- "each projection
// keeps its own SPLITK warp groups, register schedule and FP32 K reduction ... NOT the 'double the
// accumulators per thread' fused kernel that the split path below was written to avoid"), and it is
// deliberately not the fork's nvfp4_linear_swiglu_volta_qpn_kernel: that one keeps both parents'
// accumulators and decode registers in every thread, and the fork measured it at 225.4 GB/s against
// 371.6 GB/s for two plain passes on the same weight bytes (nvfp4_linear_swiglu_qpn_split.cuh's
// file header). Here each thread still owns exactly one projection's `c[kTiles][NACC][8]`, so the
// register budget and launch_bounds target are the standalone kernel's, and the win is one launch,
// one grid (n = the parent's rows, not its sum), 16 warps per CTA instead of 8 (our 136-CTA grid
// leaves the card at ~14 resident warps/SM), and one activation read per (row, k-group) instead of
// two.
//
// Numerics: each group runs the standalone kernel's loop verbatim -- same chunk split across the
// same SPLITK warps, same NACC chains, same C map -- and the epilogue sums cs[w][e] in the same
// warp order, so each parent's FP32 sum is bit-identical to its own launch; silu(gate) * up then
// happens in FP32 with the single BF16 round, i.e. exactly what Nvfp4SwiGluFromGateOutput does. The
// fused and split entries are therefore interchangeable bit for bit.
} // namespace

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 700
template <int kTiles, int SPLITK, int NACC>
__global__ __launch_bounds__(SPLITK * 64, (kTiles == 1 ? 32 : 16) / (SPLITK * 2) < 1
                                                    ? 1
                                                    : (kTiles == 1 ? 32 : 16) / (SPLITK * 2))
void nvfp4_swiglu_pair_qpn_fused_kernel(const std::uint8_t* __restrict__ gate_codes,
                                        const std::uint8_t* __restrict__ gate_scales,
                                        float gate_inverse_divisor,
                                        const std::uint8_t* __restrict__ up_codes,
                                        const std::uint8_t* __restrict__ up_scales,
                                        float up_inverse_divisor,
                                        const __nv_bfloat16* __restrict__ x, int n, int k, int t,
                                        __nv_bfloat16* __restrict__ out) {
    using S = Nvfp4VoltaQpnSchedule;
    static_assert(2 * SPLITK * (kTiles * S::kRowsPerTile * S::kColsPerCta) * sizeof(float) <=
                      48 * 1024,
                  "the two groups' FP32 reduce buffers must fit Volta's 48 KB static limit");

    __shared__ float cs[2][SPLITK][kTiles * S::kRowsPerTile * S::kColsPerCta];

    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int group = warp / SPLITK;   // 0 = gate, 1 = up
    const int kwarp = warp - group * SPLITK;
    const int qp    = (lane >> 2) & 3;
    const int r     = (lane & 3) + ((lane & 16) != 0 ? 4 : 0);

    const int col     = static_cast<int>(blockIdx.x) * S::kColsPerCta + qp * 8 + r;
    const int good    = col < n;
    const int use_col = good ? col : 0;

    const int scale_tiles = k / S::kChunkK;
    const int stq         = scale_tiles / SPLITK;
    const int st0         = kwarp * stq;
    const int stend       = (kwarp == SPLITK - 1) ? scale_tiles : st0 + stq;

    const std::uint8_t* const codes  = group == 0 ? gate_codes : up_codes;
    const std::uint8_t* const scales = group == 0 ? gate_scales : up_scales;
    const float inverse              = group == 0 ? gate_inverse_divisor : up_inverse_divisor;

    // Both parents' rows are the same index here (gate row i pairs with up row i), and each parent
    // carries its own plane, so this one swizzle base serves both -- the fork's
    // kNvfp4SwigluMTileOffset (= kHalf / 128) exists only because its parents are two halves of one
    // joined plane. A joined parent would arrive here already offset (its Weight.qdata/scales point
    // into the joined payload), so this form needs no kHalf arithmetic at all.
    const int m_tile       = use_col / 128;
    const int row_inner    = use_col - m_tile * 128;
    const int row_mod32    = row_inner & 31;
    const int row_quartile = row_inner >> 5;
    const std::int64_t scale_row_base = static_cast<std::int64_t>(m_tile) * scale_tiles * 512 +
                                        row_mod32 * 16 + row_quartile * 4;

    const std::uint8_t* crow = codes + static_cast<std::int64_t>(use_col) * (k / 2);

    const half2 rebias   = __float2half2_rn(16384.0f);
    const half2 divisor2 = __float2half2_rn(inverse * 256.0f);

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
                    // The activation tile is the one thing the two groups share: same rows, same k,
                    // one load per group into L1 instead of two launches' worth of it.
                    const __nv_bfloat16* xrow = x + static_cast<std::int64_t>(row) * k + kbase;
                    const uint4 raw0 = *reinterpret_cast<const uint4*>(xrow);
                    const uint4 raw1 = *reinterpret_cast<const uint4*>(xrow + 8);
                    const auto* src0 = reinterpret_cast<const __nv_bfloat16*>(&raw0);
                    const auto* src1 = reinterpret_cast<const __nv_bfloat16*>(&raw1);
                    half seq0[8];
                    half seq1[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) { seq0[j] = __float2half(__bfloat162float(src0[j])); }
#pragma unroll
                    for (int j = 0; j < 8; ++j) { seq1[j] = __float2half(__bfloat162float(src1[j])); }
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

#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int a = 1; a < NACC; ++a) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][0][i] += c[tile][a][i]; }
        }
    }

    // C map, identical to the standalone kernel's.
#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (i & 2) | ((lane & 16) != 0 ? 4 : 0) | (lane & 1);
            const int cl  = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            cs[group][kwarp][(tile * S::kRowsPerTile + row) * S::kColsPerCta + qp * 8 + cl] =
                c[tile][0][i];
        }
    }
    __syncthreads(); // the only barrier: cross-warp K reduce for both groups at once

    constexpr int kOut = kTiles * S::kRowsPerTile * S::kColsPerCta;
    for (int e = static_cast<int>(threadIdx.x); e < kOut; e += SPLITK * 64) {
        const int row  = e / S::kColsPerCta;
        const int cl   = e % S::kColsPerCta;
        const int ocol = static_cast<int>(blockIdx.x) * S::kColsPerCta + cl;
        if (row < t && ocol < n) {
            float gate = 0.0f;
            float up   = 0.0f;
#pragma unroll
            for (int w = 0; w < SPLITK; ++w) {
                gate += cs[0][w][e];
                up += cs[1][w][e];
            }
            // silu(gate) * up entirely in FP32; the store is the only BF16 round.
            out[static_cast<std::int64_t>(row) * n + ocol] = __float2bfloat16_rn(silu(gate) * up);
        }
    }
}
#endif // sm_70

namespace {

// `NINFER_QPN_PAIR_FUSED=1` upgrades the pair entry from two launches to the one launch above;
// default 0 keeps the two-launch form. Read once, like the port's other switches.
bool pair_fused_enabled() {
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_QPN_PAIR_FUSED");
        return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
    }();
    return enabled;
}

// `NINFER_QPN_PAIR_GROUPED=1` (default 0): one grouped launch for a pair of *prepacked* parents.
// Read once, like the other switches.
bool pair_grouped_enabled() {
    // Default on (measured -0.25 ms/round, byte-identical); NINFER_QPN_PAIR_GROUPED=0 restores the
    // two per-parent launches. This is the second reader of the switch -- ops/linear/nvfp4's
    // nvfp4_volta_qpn_fp32_pair_enabled() gates the launcher, this one the caller -- and both must
    // agree on the default or the default run silently keeps the two-launch path.
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_QPN_PAIR_GROUPED");
        if (raw == nullptr || raw[0] == '\0') { return true; }
        return std::strcmp(raw, "0") != 0 && std::strcmp(raw, "off") != 0;
    }();
    return enabled;
}

// NINFER_QPN_PUSH has the projection's own epilogue store a tensor-parallel exchange's words; that
// is the per-parent launch's epilogue, so a run that turns it on keeps the two launches.
bool qpn_push_knob_on() {
    const char* raw = std::getenv("NINFER_QPN_PUSH");
    return raw != nullptr && raw[0] != '\0' && std::strcmp(raw, "0") != 0;
}


} // namespace
#endif // NINFER_TIER_VOLTA

// NINFER_QPN_GATEUP_PAIRED: both parents carry the loader's QPN prepack, so the pair route is the
// prepacked QPN kernel's PairedProjection arm rather than the native pair below. Outside that shape
// or with the knob off, nothing here matches and the caller keeps its existing route.
// One line, once, naming the first condition that refused the arm and the values it saw. Three
// windows in a row measured a silent zero here, and a zero cannot tell "never ran" from "ran and did
// not pay"; this is the same lesson the loader's `q8prepack skipped` line records.
void pair_prepacked_paired_report(const char* reason, const Tensor& x, const Weight& gate_weight,
                                  const Weight& up_weight, const Tensor& out) {
    static bool reported = false;
    if (reported) { return; }
    reported = true;
    std::fprintf(stderr,
                 "[qpn-gateup] skipped: %s (n=%d k=%d t=%d gate_layout=%d up_layout=%d "
                 "gate_div=%d up_div=%d gate_divisors=%d knob=%d x=[%d,%d] out=[%d,%d])\n",
                 reason, static_cast<int>(gate_weight.n), static_cast<int>(gate_weight.k),
                 static_cast<int>(x.ne[1]), static_cast<int>(gate_weight.layout),
                 static_cast<int>(up_weight.layout),
                 gate_weight.weight_divisors == nullptr ? -1 : gate_weight.weight_divisor_rows,
                 up_weight.weight_divisors == nullptr ? -1 : up_weight.weight_divisor_rows,
                 gate_weight.weight_divisors != nullptr || up_weight.weight_divisors != nullptr,
                 nvfp4_volta_qpn_gateup_paired_enabled() ? 1 : 0, static_cast<int>(x.ne[0]),
                 static_cast<int>(x.ne[1]), static_cast<int>(out.ne[0]), static_cast<int>(out.ne[1]));
}

bool pair_prepacked_paired_supported(const Tensor& x, const Weight& gate_weight,
                                     const Weight& up_weight, const Tensor& out,
                                     LinearPolicy policy) {
    const auto refuse = [&](const char* reason) {
        pair_prepacked_paired_report(reason, x, gate_weight, up_weight, out);
        return false;
    };
    if (policy == LinearPolicy::AllowNvfp4Int8) { return refuse("policy is the int8 one"); }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) { return refuse("dtype"); }
    if (!x.is_contiguous() || !out.is_contiguous() || x.ne[2] != 1 || x.ne[3] != 1 ||
        out.ne[2] != 1 || out.ne[3] != 1) {
        return refuse("contiguity or trailing dims");
    }
    const std::int32_t n = gate_weight.n;
    const std::int32_t k = gate_weight.k;
    const std::int32_t t = x.ne[1];
    if (up_weight.n != n || up_weight.k != k || x.ne[0] != k || out.ne[0] != n ||
        out.ne[1] != t) {
        return refuse("geometry (parents disagree, or x/out do not match them)");
    }
    if (!nvfp4_volta_qpn_gateup_paired_applies(gate_weight, up_weight, t)) {
        return refuse("applies() refused -- knob off, a parent is not VoltaQpnPrepacked, n/k is not "
                      "4352/5120, t is outside 4..6, or the divisors differ");
    }
    return true;
}

bool nvfp4_linear_swiglu_pair_qpn_gateup_paired_supported(const Tensor& x,
                                                         const Weight& gate_weight,
                                                         const Weight& up_weight,
                                                         const Tensor& out, LinearPolicy policy) {
    return pair_prepacked_paired_supported(x, gate_weight, up_weight, out, policy);
}

bool nvfp4_linear_swiglu_pair_qpn_supported(const Tensor& x, const Weight& gate_weight,
                                            const Weight& up_weight, const Tensor& out,
                                            LinearPolicy policy) {
#if defined(NINFER_TIER_VOLTA)
    // The generic path's own routing, condition for condition: linear() under this policy sends
    // each parent to sm70::project_for (linear.cpp:100, sm70_route), whose qpn_route accepts an
    // NVFP4 weight of this layout, divisor, geometry and width; an FP32 destination makes both of
    // them nvfp4_volta_qpn_project_direct_fp32. Everything below is that same envelope, plus the
    // two facts the pair form adds: the widths it fuses (a decode width) and that both parents must
    // land on the same route.
    if (policy == LinearPolicy::AllowNvfp4Int8) { return false; } // that policy is not this route
    if (pair_prepacked_paired_supported(x, gate_weight, up_weight, out, policy)) { return true; }
    if (!pair_fusion_enabled() || !qpn_route_enabled()) { return false; }
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) { return false; }
    if (!x.is_contiguous() || !out.is_contiguous() || x.ne[2] != 1 || x.ne[3] != 1 ||
        out.ne[2] != 1 || out.ne[3] != 1) {
        return false;
    }
    if (!aligned16(x.data)) { return false; }

    const std::int32_t k = gate_weight.k;
    const std::int32_t n = gate_weight.n;
    const std::int32_t t = x.ne[1];
    if (n <= 0 || k <= 0 || t < 1 || t > kNvfp4LinearSwiGluPairMaxTokens) { return false; }
    if (up_weight.n != n || up_weight.k != k || x.ne[0] != k || out.ne[0] != n ||
        out.ne[1] != t) {
        return false;
    }
    // Both parents: the checkpoint-native NVFP4 plane at the layout the QPN GEMM reads.
    if (gate_weight.qtype != QType::NVFP4 || up_weight.qtype != QType::NVFP4) { return false; }
    if (gate_weight.layout != QuantLayout::BlockScaleK16M128x4 ||
        up_weight.layout != QuantLayout::BlockScaleK16M128x4) {
        return false;
    }
    if (gate_weight.qdata == nullptr || gate_weight.scales == nullptr ||
        up_weight.qdata == nullptr || up_weight.scales == nullptr) {
        return false;
    }
    if (!single_source_divisor(gate_weight) || !single_source_divisor(up_weight)) { return false; }
    if (!(gate_weight.weight_scale_divisor > 0.0F) || !(up_weight.weight_scale_divisor > 0.0F)) {
        return false;
    }
    // The route each parent would take anyway, and the shape/width its QPN launch covers.
    if (!sm70::covers(gate_weight, t) || !sm70::covers(up_weight, t)) { return false; }
    if (!nvfp4_volta_qpn_supported(n, k, t)) { return false; }
    return true;
#else
    (void)x;
    (void)gate_weight;
    (void)up_weight;
    (void)out;
    (void)policy;
    return false;
#endif
}

void nvfp4_linear_swiglu_pair_qpn_launch(const Tensor& x, const Weight& gate_weight,
                                         const Weight& up_weight, Tensor& out, LinearPolicy policy,
                                         WorkspaceArena& workspace, cudaStream_t stream) {
#if defined(NINFER_TIER_VOLTA)
    if (!nvfp4_linear_swiglu_pair_qpn_supported(x, gate_weight, up_weight, out, policy)) {
        throw std::invalid_argument(
            "nvfp4 linear_swiglu pair QPN: call does not take the fused route");
    }
    const std::int32_t n = gate_weight.n;
    const std::int32_t t = x.ne[1];
    if (pair_prepacked_paired_supported(x, gate_weight, up_weight, out, policy)) {
        pair_trace("paired", x, gate_weight);
        nvfp4_volta_qpn_project_prepacked_paired(static_cast<const __nv_bfloat16*>(x.data),
                                                 gate_weight, up_weight,
                                                 static_cast<__nv_bfloat16*>(out.data), t, stream);
        return;
    }
    pair_trace("split", x, gate_weight);
    auto scope        = workspace.scope();
    // The gate half unrounded, exactly as the pair composition stored it; then the up half straight
    // into the caller's result with SwiGLU in the epilogue. One launch and one [n, T] FP32 plane
    // fewer than linear(gate) + linear(up) + silu_mul at the same two products.
    Tensor gate_plane = workspace.alloc(DType::FP32, {n, t});
    project_parent(x, gate_weight,
                   Nvfp4Fp32ContiguousOutput{static_cast<float*>(gate_plane.data), n}, n, stream);
    project_parent(x, up_weight,
                   Nvfp4SwiGluFromGateOutput{static_cast<const float*>(gate_plane.data),
                                             static_cast<__nv_bfloat16*>(out.data), n},
                   n, stream);
    CUDA_CHECK(cudaGetLastError());
#else
    (void)x;
    (void)gate_weight;
    (void)up_weight;
    (void)out;
    (void)policy;
    (void)workspace;
    (void)stream;
    throw std::logic_error("nvfp4 linear_swiglu pair QPN: this build carries no sm_70 code");
#endif
}

// The schedule the split entry's launches pick must be the one this kernel runs, or the two entries
// stop being bit-identical: `launch_nvfp4_volta_qpn_with_activation` gives the three named shapes
// SPLITK=16 and everything else SPLITK=8 at kTiles=1 (nvfp4_volta_qpn_gemm.cuh:569-576), so this
// repeats that choice verbatim rather than assuming the deployment's own n.
#if defined(NINFER_TIER_VOLTA)
namespace {
void nvfp4_swiglu_pair_qpn_fused_dispatch(const std::uint8_t* gate_codes,
                                          const std::uint8_t* gate_scales,
                                          float gate_inverse_divisor,
                                          const std::uint8_t* up_codes,
                                          const std::uint8_t* up_scales, float up_inverse_divisor,
                                          const __nv_bfloat16* xd, __nv_bfloat16* outd,
                                          std::int32_t n, std::int32_t k, std::int32_t t,
                                          cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>((n + Nvfp4VoltaQpnSchedule::kColsPerCta - 1) /
                                          Nvfp4VoltaQpnSchedule::kColsPerCta));
    const bool wide = (n == 34816 && k == 5120) || (n == 17408 && k == 5120) ||
                      (n == 5120 && k == 8704);
    if (wide) {
        nvfp4_swiglu_pair_qpn_fused_kernel<1, 16, 2><<<grid, 16 * 64, 0, stream>>>(
            gate_codes, gate_scales, gate_inverse_divisor, up_codes, up_scales, up_inverse_divisor,
            xd, n, k, t, outd);
    } else {
        nvfp4_swiglu_pair_qpn_fused_kernel<1, 8, 2><<<grid, 8 * 64, 0, stream>>>(
            gate_codes, gate_scales, gate_inverse_divisor, up_codes, up_scales, up_inverse_divisor,
            xd, n, k, t, outd);
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace
#endif // NINFER_TIER_VOLTA

bool nvfp4_linear_swiglu_pair_qpn_fused_supported(const Tensor& x, const Weight& gate_weight,
                                                  const Weight& up_weight, const Tensor& out,
                                                  LinearPolicy policy) {
#if defined(NINFER_TIER_VOLTA)
    return pair_fused_enabled() &&
           nvfp4_linear_swiglu_pair_qpn_supported(x, gate_weight, up_weight, out, policy);
#else
    (void)x;
    (void)gate_weight;
    (void)up_weight;
    (void)out;
    (void)policy;
    return false;
#endif
}

void nvfp4_linear_swiglu_pair_qpn_fused_launch(const Tensor& x, const Weight& gate_weight,
                                               const Weight& up_weight, Tensor& out,
                                               LinearPolicy policy, cudaStream_t stream) {
#if defined(NINFER_TIER_VOLTA)
    if (!nvfp4_linear_swiglu_pair_qpn_fused_supported(x, gate_weight, up_weight, out, policy)) {
        throw std::invalid_argument(
            "nvfp4 linear_swiglu pair QPN (fused): call does not take this route");
    }
    pair_trace("fused", x, gate_weight);
    // No arena at all: the SwiGLU combine lives in the launch's epilogue, so unlike the split entry
    // there is no [n, T] FP32 plane to hold between the two parents.
    nvfp4_swiglu_pair_qpn_fused_dispatch(
        static_cast<const std::uint8_t*>(gate_weight.qdata),
        static_cast<const std::uint8_t*>(gate_weight.scales),
        1.0F / gate_weight.weight_scale_divisor,
        static_cast<const std::uint8_t*>(up_weight.qdata),
        static_cast<const std::uint8_t*>(up_weight.scales),
        1.0F / up_weight.weight_scale_divisor, static_cast<const __nv_bfloat16*>(x.data),
        static_cast<__nv_bfloat16*>(out.data), gate_weight.n, gate_weight.k, x.ne[1], stream);
#else
    (void)x;
    (void)gate_weight;
    (void)up_weight;
    (void)out;
    (void)policy;
    (void)stream;
    throw std::logic_error("nvfp4 linear_swiglu pair QPN (fused): this build carries no sm_70 code");
#endif
}

// --- The packed pair, one launch ---------------------------------------------------------------
//
// NINFER_QPN_PAIR_GROUPED: gate and up are two complete prepacked device objects of one geometry
// (parameters.cpp packs both since 2026-11-17, which is also why the two-launch pair entry above --
// it reads the native order -- is skipped for them). The packed launcher table sends both parents to
// the same instantiation, so the grouped launch in ops/linear/nvfp4 covers them: one grid of
// n = 2 * parent rows, each CTA the single-shape CTA it would have been, each parent writing its own
// FP32 plane through its own rows.
//
// The two planes are the ones the generic composition's two linear() calls fill, unrounded, so the
// caller's silu_mul launch -- which runs right after, unchanged -- reads exactly what it read before.
// The combine cannot move into this launch: gate's tile and up's tile are different CTAs, and a CTA
// may not read a tile another CTA of the same launch writes.

bool nvfp4_linear_swiglu_pair_qpn_grouped_supported(const Tensor& x, const Weight& gate_weight,
                                                   const Weight& up_weight,
                                                   const Tensor& gate_plane,
                                                   const Tensor& up_plane, LinearPolicy policy) {
#if defined(NINFER_TIER_VOLTA)
    if (policy == LinearPolicy::AllowNvfp4Int8) { return false; }
    if (!pair_grouped_enabled() || !pair_fusion_enabled() || !qpn_route_enabled()) { return false; }
    if (qpn_push_knob_on()) { return false; }
    if (x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[2] != 1 || x.ne[3] != 1) {
        return false;
    }
    if (!aligned16(x.data)) { return false; }
    const std::int32_t k = gate_weight.k;
    const std::int32_t t = x.ne[1];
    if (x.ne[0] != k) { return false; }
    // The two planes the generic composition would have filled: FP32, [n, t], contiguous.
    if (gate_plane.dtype != DType::FP32 || up_plane.dtype != DType::FP32) { return false; }
    if (!gate_plane.is_contiguous() || !up_plane.is_contiguous()) { return false; }
    if (gate_plane.data == nullptr || up_plane.data == nullptr) { return false; }
    if (gate_plane.ne[0] != gate_weight.n || gate_plane.ne[1] != t ||
        up_plane.ne[0] != up_weight.n || up_plane.ne[1] != t) {
        return false;
    }
    if (!single_source_divisor(gate_weight) || !single_source_divisor(up_weight)) { return false; }
    // The grouped launch's own envelope: both packed, one geometry, and the launcher table entry the
    // grouped instantiation mirrors.
    return nvfp4_volta_qpn_fp32_pair_supported(gate_weight, up_weight, k, t);
#else
    (void)x;
    (void)gate_weight;
    (void)up_weight;
    (void)gate_plane;
    (void)up_plane;
    (void)policy;
    return false;
#endif
}

void nvfp4_linear_swiglu_pair_qpn_grouped_launch(const Tensor& x, const Weight& gate_weight,
                                                 Tensor& gate_plane, const Weight& up_weight,
                                                 Tensor& up_plane, cudaStream_t stream) {
#if defined(NINFER_TIER_VOLTA)
    // The caller has already put the call through the predicate above; this entry only reports a
    // route that changed its mind between the two (the switch is read once, so it cannot).
    pair_trace("grouped", x, gate_weight);
    if (!nvfp4_volta_qpn_project_fp32_pair(
            static_cast<const __nv_bfloat16*>(x.data), gate_weight,
            static_cast<float*>(gate_plane.data), up_weight,
            static_cast<float*>(up_plane.data), gate_weight.k, x.ne[1], stream)) {
        throw std::invalid_argument(
            "nvfp4 linear_swiglu pair QPN (grouped): call does not take this route");
    }
    CUDA_CHECK(cudaGetLastError());
#else
    (void)x;
    (void)gate_weight;
    (void)gate_plane;
    (void)up_weight;
    (void)up_plane;
    (void)stream;
    throw std::logic_error("nvfp4 linear_swiglu pair QPN (grouped): this build carries no sm_70 code");
#endif
}

} // namespace ninfer::ops::detail
