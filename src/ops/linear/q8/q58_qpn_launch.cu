#include "core/device.h"
#include "core/device_launch.h"
#include "core/qtype.h"
#include "core/weight_view.h"
#include "ops/linear/q4/q4_rowsplit_storage.cuh"
#include "ops/linear/q4/q4_volta_qpn_gemm.cuh"
#include "ops/linear/q8/q58_qpn_launch.h"
#include "ops/linear/q8/q8_rowsplit_storage.cuh"
#include "ops/linear/q8/q8_volta_qpn_gemm.cuh"

#include <cuda_bf16.h>

#include <cstring>

#include <stdexcept>

namespace ninfer::ops::detail {

#if defined(NINFER_TIER_VOLTA)

namespace {

// The launch header's bounds are the schedules' own; a schedule edit that moved them would
// otherwise leave the gate silently admitting widths the instantiated arms do not cover.
static_assert(kQ48QpnRowsPerTile == Q8VoltaQpnSchedule::kRowsPerTile,
              "the Q8 arm's tile height is the header's kQ48QpnRowsPerTile");
static_assert(kQ48QpnRowsPerTile == Q4VoltaQpnSchedule::kRowsPerTile,
              "the Q4 arm's tile height is the header's kQ48QpnRowsPerTile");
static_assert(kQ48QpnMaxTokensQ8 == Q8VoltaQpnSchedule::kRowsPerTile,
              "the Q8 arm instantiates one 8-row A tile");
static_assert(kQ48QpnMaxTokensQ4 == 2 * Q4VoltaQpnSchedule::kRowsPerTile,
              "the Q4 arm instantiates one and two 8-row A tiles");

// How many groups a lane reads before consuming any, i.e. one 128-byte line per lane per iteration
// (4 groups x 32 code bytes). The fork swept this and settled here on both formats; the Q4 kernel's
// block comment carries the measurement and the double-buffering counter-example.
constexpr int kQpnGroupBlock = 4;

// One call's planes and geometry, resolved once so the two arms and their four destinations share
// one description instead of an eight-argument launch each.
struct Q48Planes {
    const std::uint8_t* codes     = nullptr;
    const std::uint8_t* scales    = nullptr;
    const __nv_bfloat16* x        = nullptr;
    std::int32_t rows             = 0; // n: output rows in this plane
    std::int32_t k                = 0; // the contracted axis (== w.k, checked by the caller's entry)
    std::int32_t tokens           = 0; // t: the A-tile column count
    std::int32_t groups_per_row   = 0; // padded k / the format's group size
    std::int32_t panel_shift      = 0; // row_split_panel_shift(w.layout): 0 for row-major planes
    // NINFER_MTP_FC_KSHARD: the slice this launch contracts, and the whole axis's row stride.
    // Both 0 is the whole axis, i.e. every pre-existing caller.
    std::int32_t k_begin          = 0;
    std::int32_t x_k              = 0;
};

template <class OutputPolicy>
void launch_q8_arm(const Q48Planes& p, OutputPolicy output, cudaStream_t stream) {
    constexpr int kCols = Q8VoltaQpnSchedule::kColsPerCta;
    const dim3 grid(static_cast<unsigned>((p.rows + kCols - 1) / kCols));
    q8_volta_qpn_gemm_kernel<1, kQpnGroupBlock, OutputPolicy>
        <<<grid, Q8VoltaQpnSchedule::kThreads, 0, stream>>>(p.codes, p.scales, p.x, p.rows, p.k,
                                                            p.tokens, p.groups_per_row,
                                                            p.panel_shift, output, Q8QpnGroupList{},
                                                            p.k_begin, p.x_k);
    CUDA_CHECK(cudaGetLastError());
}

template <class OutputPolicy>
void launch_q4_arm(const Q48Planes& p, OutputPolicy output, cudaStream_t stream) {
    constexpr int kCols = Q4VoltaQpnSchedule::kColsPerCta;
    const dim3 grid(static_cast<unsigned>((p.rows + kCols - 1) / kCols));
    if (p.tokens <= Q4VoltaQpnSchedule::kRowsPerTile) {
        q4_volta_qpn_gemm_kernel<1, kQpnGroupBlock, OutputPolicy>
            <<<grid, Q4VoltaQpnSchedule::kThreads, 0, stream>>>(p.codes, p.scales, p.x, p.rows,
                                                                p.k, p.tokens, p.groups_per_row,
                                                                p.panel_shift, output);
    } else {
        q4_volta_qpn_gemm_kernel<2, kQpnGroupBlock, OutputPolicy>
            <<<grid, Q4VoltaQpnSchedule::kThreads, 0, stream>>>(p.codes, p.scales, p.x, p.rows,
                                                                p.k, p.tokens, p.groups_per_row,
                                                                p.panel_shift, output);
    }
    CUDA_CHECK(cudaGetLastError());
}

// NINFER_Q8_GROUPED: a layer's Q8 shards that share this activation, its k and the decode width
// cross as one launch instead of one each -- what the production fork does with a fused n=3584 bank
// (its `w8_rowsplit_gemm_simt grid=448`). Off by default; every part keeps its own rows of its own
// destination and the kernel body is unchanged, so the outputs are the per-part launches' outputs.
bool q8_grouped_enabled() {
    static const bool enabled = [] {
        // Default on: measured -0.63 ms/round and byte-identical (R3 W10 + verify_numerics).
        const char* raw = std::getenv("NINFER_Q8_GROUPED");
        if (raw == nullptr || raw[0] == '\0') { return true; }
        return std::strcmp(raw, "0") != 0 && std::strcmp(raw, "off") != 0;
    }();
    return enabled;
}

} // namespace

bool v100_qpn_q48_supported(const Weight& w, std::int32_t t) noexcept {
    if (w.n <= 0 || w.k <= 0 || t <= 0) { return false; }
    if (w.qdata == nullptr || w.scales == nullptr) { return false; }
    // Both row-split layouts, through one addressing formula (see the kernels' row-pitch note).
    // Everything else -- Contiguous, GgufBlocks, RowInterleaved, RowScale, BlockScaleK16M128x4,
    // VoltaQpnPrepacked -- stores its records in an order these decoders do not read.
    if (!is_row_split(w.layout)) { return false; }
    // The kernels read the scale plane as binary16 (kScaleBytesPerGroup == 2): Q8_G32_FP16 and
    // Q4_G64_FP16 both promise that, and a plane whose artifact said otherwise would be misread.
    if (w.scale_dtype != DType::FP16) { return false; }
    // A plane assembled from several sources carries one divisor per source and its kernel would
    // have to index them; a permuted-column GGUF matrix would need an input gather. Neither is this
    // kernel's shape, and both are one scalar switch away from a silently wrong answer.
    if (w.weight_divisors != nullptr) { return false; }
    if (w.input_columns != nullptr) { return false; }

    // The row pitch is the *padded* k, so a stub or unset padded shape must not reach the kernels:
    // groups_per_row would come out short and every row's records would land on its neighbour.
    if (w.padded_shape[1] < w.k) { return false; }

    switch (w.qtype) {
    case QType::Q8_G32_FP16: {
        constexpr std::int32_t kGroup = Q8RowSplitStorage::kGroupK;
        if (w.k % kGroup != 0) { return false; }
        if (w.padded_shape[1] % kGroup != 0) { return false; }
        // The CTA's four warps split K by whole groups, so every warp needs at least one.
        if (w.k / kGroup < Q8VoltaQpnSchedule::kWarps) { return false; }
        return t <= kQ48QpnMaxTokensQ8;
    }
    case QType::Q4_G64_FP16: {
        constexpr std::int32_t kGroup = Q4RowSplitStorage::kGroupK;
        if (w.k % kGroup != 0) { return false; }
        if (w.padded_shape[1] % kGroup != 0) { return false; }
        if (w.k / kGroup < Q4VoltaQpnSchedule::kWarps) { return false; }
        return t <= kQ48QpnMaxTokensQ4;
    }
    default: return false;
    }
}

void v100_qpn_q48_project(const __nv_bfloat16* x, const Weight& w, void* out, bool fp32,
                          bool accumulate, std::int32_t n, std::int32_t k, std::int32_t t,
                          cudaStream_t stream) {
    // The row pitch comes from the weight, the loop bound from the caller: a mismatched pair would
    // read the wrong rows of a padded plane, so it is a wiring error and says so.
    if (n != w.n || k != w.k) {
        throw std::invalid_argument("q48 QPN: n and k must be the weight's own geometry");
    }
    if (!v100_qpn_q48_supported(w, t)) {
        throw std::invalid_argument("q48 QPN: weight format, layout or width not supported");
    }

    const bool q8            = w.qtype == QType::Q8_G32_FP16;
    const std::int32_t group = q8 ? Q8RowSplitStorage::kGroupK : Q4RowSplitStorage::kGroupK;

    Q48Planes p;
    p.codes          = static_cast<const std::uint8_t*>(w.qdata);
    p.scales         = static_cast<const std::uint8_t*>(w.scales);
    p.x              = x;
    p.rows           = n;
    p.k              = k;
    p.tokens         = t;
    p.groups_per_row = w.padded_shape[1] / group;
    p.panel_shift    = row_split_panel_shift(w.layout);

    // Four destinations, one per combination sm70::DestinationEpilogue distinguishes. Written out
    // rather than dispatched through a tag so this file is the single readable record of which
    // flag reaches which policy.
    if (q8) {
        if (fp32) {
            auto* plane = static_cast<float*>(out);
            if (accumulate) {
                launch_q8_arm(p, VoltaQpnFp32AccumOutput{plane, n}, stream);
            } else {
                launch_q8_arm(p, VoltaQpnFp32Output{plane, n}, stream);
            }
        } else {
            auto* plane = static_cast<__nv_bfloat16*>(out);
            if (accumulate) {
                launch_q8_arm(p, VoltaQpnBf16AccumOutput{plane, n}, stream);
            } else {
                launch_q8_arm(p, VoltaQpnBf16Output{plane, n}, stream);
            }
        }
        return;
    }

    if (fp32) {
        auto* plane = static_cast<float*>(out);
        if (accumulate) {
            launch_q4_arm(p, VoltaQpnFp32AccumOutput{plane, n}, stream);
        } else {
            launch_q4_arm(p, VoltaQpnFp32Output{plane, n}, stream);
        }
    } else {
        auto* plane = static_cast<__nv_bfloat16*>(out);
        if (accumulate) {
            launch_q4_arm(p, VoltaQpnBf16AccumOutput{plane, n}, stream);
        } else {
            launch_q4_arm(p, VoltaQpnBf16Output{plane, n}, stream);
        }
    }
}

void v100_qpn_q48_project_k_shard(const __nv_bfloat16* x, const Weight& w, float* out,
                                  std::int32_t n, std::int32_t k, std::int32_t k_begin,
                                  std::int32_t x_k, std::int32_t t, cudaStream_t stream) {
    // The plane's geometry is the weight's; the slice is the caller's, and every one of its
    // coordinates is checked against the plane it will index.
    if (x == nullptr || out == nullptr) {
        throw std::invalid_argument("q48 QPN k-slice: a null plane");
    }
    if (n != w.n || k <= 0) { throw std::invalid_argument("q48 QPN k-slice: bad geometry"); }
    if (w.qtype != QType::Q8_G32_FP16) {
        throw std::invalid_argument("q48 QPN k-slice: this entry serves the Q8 plane");
    }
    const std::int32_t group = Q8RowSplitStorage::kGroupK;
    if (k_begin < 0 || k_begin % group != 0 || k_begin + k > w.k || x_k < k_begin + k) {
        throw std::invalid_argument("q48 QPN k-slice: the slice does not tile the contracted axis");
    }
    if (!v100_qpn_q48_supported(w, t)) {
        throw std::invalid_argument("q48 QPN k-slice: weight format, layout or width not supported");
    }
    Q48Planes p;
    p.codes          = static_cast<const std::uint8_t*>(w.qdata);
    p.scales         = static_cast<const std::uint8_t*>(w.scales);
    p.x              = x;
    p.rows           = n;
    p.k              = k;
    p.tokens         = t;
    p.groups_per_row = w.padded_shape[1] / group;
    p.panel_shift    = row_split_panel_shift(w.layout);
    p.k_begin        = k_begin;
    p.x_k            = x_k;
    launch_q8_arm(p, VoltaQpnFp32Output{out, n}, stream);
}

bool v100_qpn_q48_project_grouped(const __nv_bfloat16* x, const Q8QpnPart* parts,
                                   std::size_t count, std::int32_t k, std::int32_t t,
                                   cudaStream_t stream) {
    if (!q8_grouped_enabled() || x == nullptr || parts == nullptr || count < 2 || count > 8 ||
        k <= 0 || t <= 0) {
        return false;
    }
    constexpr int kCols = Q8VoltaQpnSchedule::kColsPerCta;
    Q8QpnGroupList list{};
    std::int32_t first_block = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const Weight* weight = parts[i].weight;
        if (weight == nullptr || parts[i].out == nullptr || parts[i].leading <= 0) { return false; }
        if (weight->qtype != QType::Q8_G32_FP16 || weight->k != k) { return false; }
        // The single-shape route's own admission, so a part this launch takes is one the per-part
        // loop would also have taken (format, layout, scales, padded geometry, width).
        if (!v100_qpn_q48_supported(*weight, t)) { return false; }
        if (parts[i].leading < weight->n) { return false; }
        list.part[i].codes       = static_cast<const std::uint8_t*>(weight->qdata);
        list.part[i].scales      = static_cast<const std::uint8_t*>(weight->scales);
        list.part[i].out         = parts[i].out;
        list.part[i].n           = weight->n;
        list.part[i].first_block = first_block;
        first_block += static_cast<std::int32_t>((weight->n + kCols - 1) / kCols);
    }
    list.count = static_cast<std::int32_t>(count);
    // One activation plane, one k and one width for every part; the per-part row pitch is each
    // part's own (a part is its destination's whole width here, which the caller checks).
    const Weight& first  = *parts[0].weight;
    const std::int32_t groups_per_row = first.padded_shape[1] / Q8RowSplitStorage::kGroupK;
    const std::int32_t panel_shift    = row_split_panel_shift(first.layout);
    for (std::size_t i = 1; i < count; ++i) {
        const Weight& w = *parts[i].weight;
        if (w.padded_shape[1] != first.padded_shape[1] || w.layout != first.layout) { return false; }
    }
    q8_volta_qpn_gemm_kernel<1, kQpnGroupBlock, VoltaQpnBf16Output>
        <<<static_cast<unsigned>(first_block), Q8VoltaQpnSchedule::kThreads, 0, stream>>>(
            list.part[0].codes, list.part[0].scales, x, list.part[0].n, k, t, groups_per_row,
            panel_shift, VoltaQpnBf16Output{static_cast<__nv_bfloat16*>(list.part[0].out),
                                            list.part[0].n},
            list);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // NINFER_TIER_VOLTA

} // namespace ninfer::ops::detail
