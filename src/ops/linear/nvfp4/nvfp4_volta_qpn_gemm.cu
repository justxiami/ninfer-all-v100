#include "core/device.h"
#include "core/device_launch.h"
#include "core/qtype.h"
#include "ops/linear/nvfp4/nvfp4_qpn_push.h"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_launch.h"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh"

#include <cuda_bf16.h>

#include <cstdlib>
#include <cstring>
#include <optional>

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

// NINFER_QPN_GROUPED: on by default, NINFER_QPN_GROUPED=0 restores one launch per shard.
bool nvfp4_volta_qpn_grouped_enabled() {
    const char* raw = std::getenv("NINFER_QPN_GROUPED");
    return raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") != 0;
}

// The narrow schedule's own gate, which is what lets one instantiation cover every part: the
// launcher table sends `k == 5120 && n <= 1536` to <1, 16, 2> for a native weight.
constexpr std::int32_t kNvfp4QpnGroupedWidth = 5120;
constexpr std::int32_t kNvfp4QpnGroupedRows  = 1536;

// The one weight order a group's parts share. One launch runs one main loop, so a packed part and a
// native part cannot cross together -- a mixed group keeps the per-part launches, and each part then
// reads its own order. NINFER_QPN_PREPACK_INPUTS packs the input projection's four pieces
// (parameters.cpp), which is what makes the narrow group a candidate for the packed main loop.
enum class Nvfp4QpnGroupOrder { Native, Prepacked };

// The group's order when every part agrees, and nullopt when they do not (or a part is neither
// order). Kept separate so the caller's build of the parameter table can rely on it too.
namespace {
std::optional<Nvfp4QpnGroupOrder> nvfp4_volta_qpn_group_order(const Nvfp4QpnPart* parts,
                                                              std::size_t count) noexcept {
    std::optional<Nvfp4QpnGroupOrder> order;
    for (std::size_t i = 0; i < count; ++i) {
        const Weight& w = *parts[i].weight;
        std::optional<Nvfp4QpnGroupOrder> part_order;
        if (w.layout == QuantLayout::BlockScaleK16M128x4) {
            part_order = Nvfp4QpnGroupOrder::Native;
        } else if (w.layout == QuantLayout::VoltaQpnPrepacked) {
            part_order = Nvfp4QpnGroupOrder::Prepacked;
        } else {
            return std::nullopt;
        }
        if (!order.has_value()) {
            order = part_order;
        } else if (*order != *part_order) {
            return std::nullopt;
        }
    }
    return order;
}
} // namespace

bool nvfp4_volta_qpn_grouped_supported(std::int32_t k, std::int32_t t, const Nvfp4QpnPart* parts,
                                       std::size_t count) noexcept {
    if (!nvfp4_volta_qpn_grouped_enabled() || parts == nullptr) { return false; }
    if (count < 2 || count > 8) { return false; }
    if (k != kNvfp4QpnGroupedWidth) { return false; }
    // The k / t feasibility of the shared schedule, with a shape-free n.
    if (!nvfp4_volta_qpn_supported(128, k, t)) { return false; }
    const auto order = nvfp4_volta_qpn_group_order(parts, count);
    if (!order.has_value()) { return false; }
    // A packed group runs one instantiation for all parts, so every part must land on the same
    // launcher-table family; the native narrow group has one family by construction.
    const int family = *order == Nvfp4QpnGroupOrder::Prepacked
                           ? nvfp4_qpn_grouped_prepacked_family(parts[0].weight->n, k)
                           : 2;
    if (family == 0) { return false; }
    for (std::size_t i = 0; i < count; ++i) {
        const Weight& w = *parts[i].weight;
        if (w.qtype != QType::NVFP4) { return false; }
        if (w.k != k || w.n <= 0 || w.n > kNvfp4QpnGroupedRows) { return false; }
        if (w.qdata == nullptr || w.scales == nullptr) { return false; }
        if (!nvfp4_volta_qpn_supported(w.n, w.k, t)) { return false; }
        if (*order == Nvfp4QpnGroupOrder::Prepacked &&
            nvfp4_qpn_grouped_prepacked_family(w.n, k) != family) {
            return false;
        }
        if (parts[i].out == nullptr || parts[i].rows < w.n) { return false; }
    }
    return true;
}

bool nvfp4_volta_qpn_project_grouped(const __nv_bfloat16* x, const Nvfp4QpnPart* parts,
                                     std::size_t count, std::int32_t k, std::int32_t t,
                                     cudaStream_t stream) {
    if (!nvfp4_volta_qpn_grouped_supported(k, t, parts, count)) { return false; }
    const auto order = nvfp4_volta_qpn_group_order(parts, count);
    if (!order.has_value()) { return false; }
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
    if (*order == Nvfp4QpnGroupOrder::Prepacked) {
        // The same per-part map through the packed main loop: each part's single-shape instantiation
        // is the one the packed table names for its geometry, so the values do not move.
        launch_nvfp4_qpn_grouped_prepacked_schedule(
            groups, x, k, t, Nvfp4ContiguousOutput{nullptr, 0}, stream);
        return true;
    }
    launch_nvfp4_qpn_grouped_schedule(groups, dim3(static_cast<unsigned>(first_block)), x, k, t,
                                      stream);
    return true;
}

// NINFER_QPN_PAIR_GROUPED: on only when the knob names 1. The default is off -- this is the
// same-binary A/B switch, and the caller's fallback is the two per-parent launches it runs today.
bool nvfp4_volta_qpn_fp32_pair_enabled() {
    const char* raw = std::getenv("NINFER_QPN_PAIR_GROUPED");
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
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

bool nvfp4_volta_qpn_project_grouped(const __nv_bfloat16*, const Nvfp4QpnPart*, std::size_t,
                                     std::int32_t, std::int32_t, cudaStream_t) {
    return false;
}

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

} // namespace ninfer::ops::detail
