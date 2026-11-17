#include "core/device.h"
#include "core/device_launch.h"
#include "core/qtype.h"
#include "ops/linear/nvfp4/nvfp4_qpn_push.h"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_launch.h"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh"

#include <cuda_bf16.h>

#include <cstdlib>
#include <cstring>

namespace ninfer::ops::detail {

#if defined(NINFER_TIER_VOLTA)

namespace {
using S = Nvfp4VoltaQpnSchedule;
static_assert(kNvfp4VoltaQpnRowsPerTile == S::kRowsPerTile,
              "dispatch mirrors the tile height for host code");
} // namespace

bool nvfp4_volta_qpn_supported(std::int32_t n, std::int32_t k, std::int32_t t) noexcept {
    if (n <= 0 || t <= 0) { return false; }
    // The scale plane's BlockScaleK16M128x4 swizzle tiles on 128 output rows.
    if (n % 128 != 0) { return false; }
    // A lane consumes whole 64-k chunks (four NVFP4 groups, matching the swizzle's contiguous
    // scale-byte run), and the CTA's SPLITK warps split K by whole chunks. SPLITK=8 is the
    // production floor across every kTiles bucket (see launch_nvfp4_volta_qpn_with_output).
    if (k % S::kChunkK != 0) { return false; }
    if (k / S::kChunkK < 8) { return false; }
    // Prepacked runtime weights also use QPN2 at T=1; checkpoint-native weights keep the existing
    // SIMT decode route through the semantic-op plan.
    return t >= 1 && t <= 4 * S::kRowsPerTile;
}

void nvfp4_volta_qpn_project_direct(const __nv_bfloat16* x, const Weight& w, __nv_bfloat16* out,
                                    std::int32_t n, std::int32_t k, std::int32_t t,
                                    bool accumulate, cudaStream_t stream) {
    // The Tensor view only carries ne[0]=k / ne[1]=t for the schedule; the activation pointer is
    // passed separately so no arena or owner is involved.
    Tensor x_view(static_cast<void*>(const_cast<__nv_bfloat16*>(x)), DType::BF16, {k, t});
    const float inverse = 1.0F / w.weight_scale_divisor;
    if (accumulate) {
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, Nvfp4AccumContiguousOutput{out, n}, n,
                                               inverse, stream);
    } else {
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, Nvfp4ContiguousOutput{out, n}, n,
                                               inverse, stream);
    }
}

void nvfp4_volta_qpn_project_direct_fp32(const __nv_bfloat16* x, const Weight& w, float* out,
                                         std::int32_t n, std::int32_t k, std::int32_t t,
                                         bool accumulate, cudaStream_t stream,
                                         const TensorParallelPushTargets* push) {
    Tensor x_view(static_cast<void*>(const_cast<__nv_bfloat16*>(x)), DType::BF16, {k, t});
    const float inverse = 1.0F / w.weight_scale_divisor;
    if (accumulate) {
        // An accumulated plane is the caller's running sum, not the exchange's partial: there is
        // no value to publish, so a push target is refused rather than ignored.
        if (push != nullptr && push->count != 0) {
            throw std::invalid_argument(
                "nvfp4 qpn: an accumulated FP32 output cannot be pushed to tensor-parallel words");
        }
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, Nvfp4Fp32AccumContiguousOutput{out, n},
                                               n, inverse, stream);
    } else if (push != nullptr && push->count > 0) {
        Nvfp4Fp32PushOutput output{};
        output.data = out;
        output.rows = n;
        output.push = *push;
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, output, n, inverse, stream);
    } else {
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, Nvfp4Fp32ContiguousOutput{out, n}, n,
                                               inverse, stream);
    }
}

// NINFER_QPN_WIDE_PRECAST: on only when the knob names 1. Off by default; the fallback is the bf16
// arm, i.e. exactly the launch this engine ran before the switch existed.
bool nvfp4_volta_qpn_wide_precast_enabled() {
    // Read once: prepare() asks this on every wide projection, twice a layer.
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_QPN_WIDE_PRECAST");
        return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
    }();
    return enabled;
}

bool nvfp4_volta_qpn_wide_precast_applies(std::int32_t n, std::int32_t k,
                                          std::int32_t t) noexcept {
    // The port's own shape gate (nvfp4_volta_qpn_precast.h) behind its read-once switch, so the
    // image is only ever built where the footprint query below also sees it -- the two must agree or
    // the arena would be sized without the plane prepare() then allocates from it.
    return nvfp4_volta_qpn_wide_precast_enabled() && nvfp4_volta_qpn_precast_enabled() &&
           nvfp4_volta_qpn_precast_supported(n, k, t);
}

std::size_t nvfp4_volta_qpn_wide_precast_bytes(std::int32_t n, std::int32_t k,
                                               std::int32_t max_tokens) noexcept {
    if (!nvfp4_volta_qpn_wide_precast_enabled()) { return 0; }
    return nvfp4_volta_qpn_precast_workspace_bytes(n, k, max_tokens);
}

void nvfp4_volta_qpn_wide_precast_cast(const __nv_bfloat16* x, half* out, std::int32_t elements,
                                       cudaStream_t stream) {
    if (elements <= 0) { return; }
    nvfp4_volta_qpn_cast_activation_kernel<><<<(elements + 255) / 256, 256, 0, stream>>>(x, out,
                                                                                         elements);
    CUDA_CHECK(cudaGetLastError());
}

void nvfp4_volta_qpn_project_direct_fp16(const half* x, const Weight& w, __nv_bfloat16* out,
                                         std::int32_t n, std::int32_t k, std::int32_t t,
                                         bool accumulate, cudaStream_t stream) {
    Tensor x_view(static_cast<void*>(const_cast<half*>(x)), DType::FP16, {k, t});
    const float inverse = 1.0F / w.weight_scale_divisor;
    if (accumulate) {
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, Nvfp4AccumContiguousOutput{out, n}, n,
                                               inverse, stream);
    } else {
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, Nvfp4ContiguousOutput{out, n}, n,
                                               inverse, stream);
    }
}

void nvfp4_volta_qpn_project_direct_fp32_fp16(const half* x, const Weight& w, float* out,
                                              std::int32_t n, std::int32_t k, std::int32_t t,
                                              bool accumulate, cudaStream_t stream,
                                              const TensorParallelPushTargets* push) {
    Tensor x_view(static_cast<void*>(const_cast<half*>(x)), DType::FP16, {k, t});
    const float inverse = 1.0F / w.weight_scale_divisor;
    if (accumulate) {
        // An accumulated plane is the caller's running sum, not the exchange's partial: there is no
        // value to publish, so a push target is refused rather than ignored (as the bf16 entry does).
        if (push != nullptr && push->count != 0) {
            throw std::invalid_argument(
                "nvfp4 qpn: an accumulated FP32 output cannot be pushed to tensor-parallel words");
        }
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, Nvfp4Fp32AccumContiguousOutput{out, n},
                                               n, inverse, stream);
    } else if (push != nullptr && push->count > 0) {
        Nvfp4Fp32PushOutput output{};
        output.data = out;
        output.rows = n;
        output.push = *push;
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, output, n, inverse, stream);
    } else {
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, Nvfp4Fp32ContiguousOutput{out, n}, n,
                                               inverse, stream);
    }
}

// NINFER_QPN_GROUPED: on by default, NINFER_QPN_GROUPED=0 restores one launch per shard.
bool nvfp4_volta_qpn_grouped_enabled() {
    const char* raw = std::getenv("NINFER_QPN_GROUPED");
    return raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") != 0;
}

// The narrow schedule's own gate, which is what lets one instantiation cover every part: the
// launcher table sends `k == 5120 && n <= 1536` to <1, 16, 2> for a native weight.
constexpr std::int32_t kNvfp4QpnGroupedWidth = 5120;
constexpr std::int32_t kNvfp4QpnGroupedRows  = 1536;

bool nvfp4_volta_qpn_grouped_supported(std::int32_t k, std::int32_t t, const Nvfp4QpnPart* parts,
                                       std::size_t count) noexcept {
    if (!nvfp4_volta_qpn_grouped_enabled() || parts == nullptr) { return false; }
    if (count < 2 || count > 8) { return false; }
    if (k != kNvfp4QpnGroupedWidth) { return false; }
    // The k / t feasibility of the shared schedule, with a shape-free n.
    if (!nvfp4_volta_qpn_supported(128, k, t)) { return false; }
    for (std::size_t i = 0; i < count; ++i) {
        const Weight& w = *parts[i].weight;
        if (w.qtype != QType::NVFP4 || w.layout != QuantLayout::BlockScaleK16M128x4) { return false; }
        if (w.k != k || w.n <= 0 || w.n > kNvfp4QpnGroupedRows) { return false; }
        if (w.qdata == nullptr || w.scales == nullptr) { return false; }
        if (!nvfp4_volta_qpn_supported(w.n, w.k, t)) { return false; }
        if (parts[i].out == nullptr || parts[i].rows < w.n) { return false; }
    }
    return true;
}

// NINFER_QPN_GROUPED_PRECAST: on only when the knob names 1. Off by default -- the fallback is the
// bf16 arm, i.e. exactly the launch this engine ran before the switch existed.
bool nvfp4_volta_qpn_grouped_precast_enabled() {
    // Read once: the grouped launch asks on the host path, twice a layer in eager mode.
    static const bool enabled = [] {
        // Default on: measured -0.29 ms/round and byte-identical (R3 W9 + verify_numerics).
        const char* raw = std::getenv("NINFER_QPN_GROUPED_PRECAST");
        if (raw == nullptr || raw[0] == '\0') { return true; }
        return std::strcmp(raw, "0") != 0 && std::strcmp(raw, "off") != 0;
    }();
    return enabled;
}

// The port's own precast gate (nvfp4_volta_qpn_precast.h): the decode verify widths it was measured
// at, extended to the batched-decode widths by NINFER_TP4_QPN_PRECAST_WIDE, on a k this group can
// take, with a workspace to hold the [k, t] image.
bool nvfp4_volta_qpn_grouped_precast_applies(std::int32_t k, std::int32_t t,
                                             const WorkspaceArena* workspace) {
    if (workspace == nullptr || !nvfp4_volta_qpn_grouped_precast_enabled()) { return false; }
    if (k != kNvfp4QpnGroupedWidth) { return false; }
    return t >= 4 && t <= nvfp4_volta_qpn_precast_last_tokens();
}

std::size_t nvfp4_volta_qpn_grouped_precast_bytes(std::int32_t k,
                                                  std::int32_t max_tokens) noexcept {
    if (!nvfp4_volta_qpn_grouped_precast_enabled() || k != kNvfp4QpnGroupedWidth) { return 0; }
    // The widest image any call in [.., max_tokens] can take: the gate starts at 4 and the port
    // never images more than 8 columns, so anything above that is the same footprint as 8.
    const std::int32_t t = max_tokens < 8 ? max_tokens : 8;
    if (t < 4) { return 0; }
    const std::size_t bytes = static_cast<std::size_t>(k) * static_cast<std::size_t>(t) * 2U;
    return (bytes + 255U) & ~static_cast<std::size_t>(255U);
}

bool nvfp4_volta_qpn_project_grouped(const __nv_bfloat16* x, const Nvfp4QpnPart* parts,
                                     std::size_t count, std::int32_t k, std::int32_t t,
                                     cudaStream_t stream, WorkspaceArena* workspace) {
    if (!nvfp4_volta_qpn_grouped_supported(k, t, parts, count)) { return false; }
    Nvfp4QpnGroupList groups{};
    groups.count     = static_cast<std::int32_t>(count);
    std::int32_t first_block = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const Weight& w  = *parts[i].weight;
        Nvfp4QpnGroup& g = groups.part[i];
        g.codes          = static_cast<const std::uint8_t*>(w.qdata);
        g.scales         = static_cast<const std::uint8_t*>(w.scales);
        g.out            = parts[i].out;
        g.n              = w.n;
        g.rows           = parts[i].rows;
        g.first_block    = first_block;
        g.inverse_weight_divisor = 1.0F / w.weight_scale_divisor;
        first_block += (w.n + S::kColsPerCta - 1) / S::kColsPerCta;
    }
    const dim3 grid(static_cast<unsigned>(first_block));
    if (nvfp4_volta_qpn_grouped_precast_applies(k, t, workspace)) {
        // One conversion for the whole group instead of one per CTA per value: the same
        // `__float2half_rn(__bfloat162float(v))` the bf16 arm performs in-register, so the image
        // holds the bytes the kernel would have computed and the launch below is the fp16 arm.
        auto scope = workspace->scope();
        Tensor image = workspace->alloc(DType::FP16, {k, t});
        const int elements = k * t;
        nvfp4_volta_qpn_cast_activation_kernel<><<<(elements + 255) / 256, 256, 0, stream>>>(
            x, static_cast<half*>(image.data), elements);
        CUDA_CHECK(cudaGetLastError());
        launch_nvfp4_qpn_grouped_schedule(groups, grid, static_cast<const half*>(image.data), k, t,
                                          stream);
        return true;
    }
    launch_nvfp4_qpn_grouped_schedule(groups, grid, x, k, t, stream);
    return true;
}

// NINFER_QPN_PAIR_GROUPED: on only when the knob names 1. The default is off -- this is the
// same-binary A/B switch, and the caller's fallback is the two per-parent launches it runs today.
bool nvfp4_volta_qpn_fp32_pair_enabled() {
    // Default on: measured -0.25 ms/round and byte-identical (R3 W1 + verify_numerics).
    // NINFER_QPN_PAIR_GROUPED=0 restores the two per-parent launches.
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_QPN_PAIR_GROUPED");
        if (raw == nullptr || raw[0] == '\0') { return true; }
        return std::strcmp(raw, "0") != 0 && std::strcmp(raw, "off") != 0;
    }();
    return enabled;
}

bool nvfp4_volta_qpn_fp32_pair_supported(const Weight& first, const Weight& second,
                                         std::int32_t k, std::int32_t t) noexcept {
    if (!nvfp4_volta_qpn_fp32_pair_enabled()) { return false; }
    if (first.qtype != QType::NVFP4 || second.qtype != QType::NVFP4) { return false; }
    // Both parents must be the load-time packed order: this entry launches the packed main loop,
    // and mixing it with a native parent would read the wrong bytes.
    if (first.layout != QuantLayout::VoltaQpnPrepacked ||
        second.layout != QuantLayout::VoltaQpnPrepacked) {
        return false;
    }
    // One geometry: the parts share the activation, the k, the schedule and (below) the launch.
    if (first.n != second.n || first.k != k || second.k != k || first.n <= 0) { return false; }
    if (first.qdata == nullptr || first.scales == nullptr || second.qdata == nullptr ||
        second.scales == nullptr) {
        return false;
    }
    if (!(first.weight_scale_divisor > 0.0F) || !(second.weight_scale_divisor > 0.0F)) {
        return false;
    }
    // One source per plane, the QPN route's own condition: a plane assembled from several divisors
    // is not something a single `inverse_weight_divisor` can execute.
    if (first.weight_divisors != nullptr && first.weight_divisor_rows != first.n) { return false; }
    if (second.weight_divisors != nullptr && second.weight_divisor_rows != second.n) { return false; }
    // The kTiles=1 bucket only: the grouped launcher below wires that bucket's entries.
    if (t < 1 || t > kNvfp4VoltaQpnRowsPerTile) { return false; }
    if (!nvfp4_volta_qpn_supported(first.n, k, t)) { return false; }
    return nvfp4_qpn_grouped_prepacked_shape(first.n, k);
}

bool nvfp4_volta_qpn_project_fp32_pair(const __nv_bfloat16* x, const Weight& first,
                                       float* first_out, const Weight& second, float* second_out,
                                       std::int32_t k, std::int32_t t, cudaStream_t stream) {
    if (first_out == nullptr || second_out == nullptr ||
        !nvfp4_volta_qpn_fp32_pair_supported(first, second, k, t)) {
        return false;
    }
    Nvfp4QpnGroupList groups{};
    groups.count = 2;
    for (int i = 0; i < 2; ++i) {
        const Weight& w  = i == 0 ? first : second;
        Nvfp4QpnGroup& g = groups.part[i];
        g.codes          = static_cast<const std::uint8_t*>(w.qdata);
        g.scales         = static_cast<const std::uint8_t*>(w.scales);
        g.out            = i == 0 ? static_cast<void*>(first_out) : static_cast<void*>(second_out);
        g.n              = w.n;
        g.rows           = w.n;
        g.first_block    = i == 0 ? 0 : (w.n + S::kColsPerCta - 1) / S::kColsPerCta;
        g.inverse_weight_divisor = 1.0F / w.weight_scale_divisor;
    }
    launch_nvfp4_qpn_grouped_prepacked_schedule(
        groups, x, k, t, Nvfp4Fp32ContiguousOutput{nullptr, 0}, stream);
    return true;
}

void launch_nvfp4_volta_qpn(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const std::int32_t n                   = out.ne[0];
    const float inverse_weight_divisor = 1.0F / w.weight_scale_divisor;
    launch_nvfp4_volta_qpn_with_output(
        x, w, Nvfp4ContiguousOutput{static_cast<__nv_bfloat16*>(out.data), n}, n,
        inverse_weight_divisor, stream);
}

void launch_nvfp4_volta_qpn_precast(const Tensor& x, const Weight& w, Tensor& out,
                                    WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t n = out.ne[0];
    launch_nvfp4_volta_qpn_with_precast_output(
        x, w, Nvfp4ContiguousOutput{static_cast<__nv_bfloat16*>(out.data), n}, n, workspace,
        stream);
}

#else // !NINFER_TIER_VOLTA

bool nvfp4_volta_qpn_grouped_supported(std::int32_t, std::int32_t, const Nvfp4QpnPart*,
                                       std::size_t) noexcept {
    return false;
}

bool nvfp4_volta_qpn_wide_precast_applies(std::int32_t, std::int32_t, std::int32_t) noexcept {
    return false;
}

std::size_t nvfp4_volta_qpn_wide_precast_bytes(std::int32_t, std::int32_t,
                                               std::int32_t) noexcept {
    return 0;
}

void nvfp4_volta_qpn_wide_precast_cast(const __nv_bfloat16*, half*, std::int32_t, cudaStream_t) {}

void nvfp4_volta_qpn_project_direct_fp16(const half*, const Weight&, __nv_bfloat16*, std::int32_t,
                                         std::int32_t, std::int32_t, bool, cudaStream_t) {}

void nvfp4_volta_qpn_project_direct_fp32_fp16(const half*, const Weight&, float*, std::int32_t,
                                              std::int32_t, std::int32_t, bool, cudaStream_t,
                                              const TensorParallelPushTargets*) {}

bool nvfp4_volta_qpn_project_grouped(const __nv_bfloat16*, const Nvfp4QpnPart*, std::size_t,
                                     std::int32_t, std::int32_t, cudaStream_t, WorkspaceArena*) {
    return false;
}

std::size_t nvfp4_volta_qpn_grouped_precast_bytes(std::int32_t, std::int32_t) noexcept { return 0; }

bool nvfp4_volta_qpn_fp32_pair_supported(const Weight&, const Weight&, std::int32_t,
                                         std::int32_t) noexcept {
    return false;
}

bool nvfp4_volta_qpn_project_fp32_pair(const __nv_bfloat16*, const Weight&, float*,
                                       const Weight&, float*, std::int32_t, std::int32_t,
                                       cudaStream_t) {
    return false;
}

#endif // NINFER_TIER_VOLTA

// NINFER_QPN_GATEUP_PAIRED: gate and up as one PairedProjection launch. Each parent keeps its own
// SPLITK warp groups, its own FP32 K reduction and its own register schedule, so the epilogue is the
// only place they meet: silu(gate) * up in FP32, one BF16 round -- the same arithmetic
// silu_and_mul_fp32_kernel performs on the split path's two planes.
//
// Why it is worth a launch: the split form runs two n=4352 launches of 272 CTAs, which is 1.7 waves
// on 160 resident CTAs; pairing them halves the CTA count to 136 -- one wave -- and removes the
// separate silu pass. The reduction tree is *not* the same as the split form's, though: each parent
// now splits k across 8 warps instead of 16, so the split path and this one are not interchangeable
// bit for bit. That is why it is a knob and not a default.
bool nvfp4_volta_qpn_gateup_paired_enabled() {
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_QPN_GATEUP_PAIRED");
        return raw != nullptr && raw[0] != '0';
    }();
    return enabled;
}

bool nvfp4_volta_qpn_gateup_paired_applies(const Weight& gate, const Weight& up, std::int32_t t) {
    if (!nvfp4_volta_qpn_gateup_paired_enabled()) { return false; }
    if (gate.layout != QuantLayout::VoltaQpnPrepacked ||
        up.layout != QuantLayout::VoltaQpnPrepacked) {
        return false;
    }
    if (gate.qdata == nullptr || gate.scales == nullptr || up.qdata == nullptr ||
        up.scales == nullptr) {
        return false;
    }
    // The shapes this route was measured on, and the decode widths it is meant for.
    if (gate.n != 4352 || gate.k != 5120 || up.n != gate.n || up.k != gate.k) { return false; }
    if (t < 4 || t > 6) { return false; }
    if (gate.weight_divisors != nullptr || up.weight_divisors != nullptr) { return false; }
    // One divisor reaches both warp groups, so the two planes must agree on it.
    if (!(gate.weight_scale_divisor > 0.0F) ||
        gate.weight_scale_divisor != up.weight_scale_divisor) {
        return false;
    }
    return true;
}

void nvfp4_volta_qpn_project_prepacked_paired(const __nv_bfloat16* x, const Weight& gate,
                                              const Weight& up, __nv_bfloat16* out, std::int32_t t,
                                              cudaStream_t stream) {
    if (x == nullptr || out == nullptr || !nvfp4_volta_qpn_gateup_paired_applies(gate, up, t)) {
        throw std::invalid_argument("qpn gate/up paired: call does not take this route");
    }
    constexpr int kSplitK  = 8;
    constexpr int kThreads = kSplitK * 32 * 2;
    const std::int32_t n   = gate.n;
    const std::int32_t k   = gate.k;
    // One line, once: without it a zero A/B cannot tell "the arm never ran" from "it ran and did not
    // pay", which this round has already cost twice.
    static bool announced = false;
    if (!announced) {
        announced = true;
        std::fprintf(stderr,
                     "[qpn-gateup] gate/up paired into one launch (n=%d k=%d t=%d grid=%d block=%d)\n",
                     static_cast<int>(n), static_cast<int>(k), static_cast<int>(t),
                     static_cast<int>(n / 32), kThreads);
    }
    const auto* gate_codes = static_cast<const std::uint8_t*>(gate.qdata);
    const auto* gate_scales = static_cast<const std::uint8_t*>(gate.scales);
    const auto* up_codes    = static_cast<const std::uint8_t*>(up.qdata);
    const auto* up_scales   = static_cast<const std::uint8_t*>(up.scales);
    nvfp4_volta_qpn_prepacked_kernel<1, kSplitK, 2, Nvfp4PairedSwiGluOutput, __nv_bfloat16,
                                     /*PairedProjection=*/true>
        <<<n / 32, kThreads, 0, stream>>>(gate_codes, gate_scales, x, n, k, t,
                                         1.0F / gate.weight_scale_divisor,
                                         Nvfp4PairedSwiGluOutput{out, n}, Nvfp4QpnGroupList{},
                                         up_codes, up_scales);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
