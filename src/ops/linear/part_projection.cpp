#include "ops/linear/part_projection.h"

#include "core/device_launch.h"
#include "core/layout.h"
#include "core/qtype.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_launch.h"
#include "ops/linear/q8/q58_qpn_launch.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninfer::ops::detail {
namespace {

bool linear_part(QType format) { return !is_gguf(format) && linear_writes_fp32(format); }

// Whether a part's rows of its output are one contiguous block: one column, or the whole output.
bool contiguous_rows(const Tensor& out, const ProjectionPart& part) {
    return out.ne[1] == 1 || (part.row == 0 && part.weight.n == out.ne[0]);
}

} // namespace

bool gguf_parts(const PartProjectionWeights& weights) {
    if (weights.parts.empty()) { throw std::invalid_argument("a part projection needs parts"); }
    const bool gguf = is_gguf(weights.parts.front().weight.qtype);
    for (const auto& part : weights.parts) {
        if (is_gguf(part.weight.qtype) != gguf || (!gguf && !linear_part(part.weight.qtype))) {
            throw std::invalid_argument("a part projection takes all GGUF parts, or all BF16, "
                                        "row-split, FP8 and NVFP4 parts");
        }
    }
    return gguf;
}

void project_parts(const Tensor& x, const PartProjectionWeights& weights,
                   std::span<Tensor* const> outputs, WorkspaceArena& workspace,
                   cudaStream_t stream) {
    if (gguf_parts(weights)) {
        std::vector<GgufProduct> products;
        products.reserve(weights.parts.size());
        for (const auto& part : weights.parts) {
            GgufProduct product;
            product.weight = &part.weight;
            product.out    = outputs[static_cast<std::size_t>(part.output)];
            product.row    = part.row;
            products.push_back(product);
        }
        gguf_project(x, products, workspace, stream);
        return;
    }
    const std::int32_t columns = x.ne[1];
    // NINFER_QPN_GROUPED: a layer's q/k/v/z shards share this activation, this k and (at decode
    // widths) one narrow schedule, so they can cross as one launch instead of one each -- which is
    // what the production fork does (n=4096 for its GDN layers). Each part keeps its own rows of its
    // own destination, so every value is the value the per-part launch writes; the policy is the
    // license to write straight into a row offset of a strided destination rather than through a
    // workspace block and a copy.
    if (weights.parts.size() >= 2 && weights.parts.size() <= 8 && x.dtype == DType::BF16 &&
        x.data != nullptr && columns >= 1 && columns <= 8) {
        std::array<Nvfp4QpnPart, 8> group{};
        bool groupable = true;
        for (std::size_t i = 0; i < weights.parts.size(); ++i) {
            const ProjectionPart& part = weights.parts[i];
            const Tensor& out          = *outputs[static_cast<std::size_t>(part.output)];
            if (out.dtype != DType::BF16 || out.data == nullptr || out.ne[1] != columns ||
                part.weight.qtype != QType::NVFP4 || part.row < 0 ||
                out.ne[0] < part.row + part.weight.n) {
                groupable = false;
                break;
            }
            group[i].weight = &part.weight;
            group[i].out =
                static_cast<__nv_bfloat16*>(out.data) + static_cast<std::size_t>(part.row);
            group[i].rows = out.ne[0];
        }
        // The arena is handed over so the group may convert this one activation to FP16 once
        // (NINFER_QPN_GROUPED_PRECAST) instead of every CTA converting it again in the main loop;
        // with the switch off, or a width outside the port's gate, it is the bf16 launch as before.
        if (groupable && nvfp4_volta_qpn_project_grouped(static_cast<const __nv_bfloat16*>(x.data),
                                                         group.data(), weights.parts.size(),
                                                         x.ne[0], columns, stream, &workspace)) {
            return;
        }
    }
    // NINFER_Q8_GROUPED: the same one-launch idea for Q8 parts -- a dense MTP module's four
    // attention-input shards share this activation and this k, so they cross as one grid exactly as
    // the NVFP4 shards above do. Off by default; each part keeps its own rows of its own
    // destination, the kernel body and its reduction are unchanged, and the launcher refuses any
    // part the per-part loop would not itself have taken.
    if (weights.parts.size() >= 2 && weights.parts.size() <= 8 && x.dtype == DType::BF16 &&
        x.data != nullptr && columns >= 1 && columns <= 8) {
        std::array<Q8QpnPart, 8> group{};
        bool groupable = true;
        for (std::size_t i = 0; i < weights.parts.size(); ++i) {
            const ProjectionPart& part = weights.parts[i];
            const Tensor& out          = *outputs[static_cast<std::size_t>(part.output)];
            // A part is the whole of its destination here (the fused bank's rank shard): a part that
            // writes a row offset would need its own leading dimension, which this entry does not
            // carry, and it keeps the per-part loop.
            if (out.dtype != DType::BF16 || out.data == nullptr || out.ne[1] != columns ||
                part.row != 0 || out.ne[0] != part.weight.n ||
                !contiguous_rows(out, part)) {
                groupable = false;
                break;
            }
            group[i].weight  = &part.weight;
            group[i].out     = static_cast<__nv_bfloat16*>(out.data);
            group[i].leading = out.ne[0];
        }
        if (groupable &&
            v100_qpn_q48_project_grouped(static_cast<const __nv_bfloat16*>(x.data), group.data(),
                                         weights.parts.size(), x.ne[0], columns, stream)) {
            return;
        }
    }
    for (const auto& part : weights.parts) {
        Tensor& out = *outputs[static_cast<std::size_t>(part.output)];
        if (contiguous_rows(out, part)) {
            Tensor rows(static_cast<std::byte*>(out.data) + std::size_t(part.row) * sizeof(std::uint16_t),
                        DType::BF16, {part.weight.n, columns});
            linear(x, part.weight, rows, weights.policy, workspace, stream);
            continue;
        }
        auto scope   = workspace.scope();
        Tensor block = workspace.alloc(DType::BF16, {part.weight.n, columns});
        linear(x, part.weight, block, weights.policy, workspace, stream);
        CUDA_CHECK(cudaMemcpy2DAsync(
            static_cast<std::byte*>(out.data) + std::size_t(part.row) * sizeof(std::uint16_t),
            std::size_t(out.ne[0]) * sizeof(std::uint16_t), block.data,
            std::size_t(part.weight.n) * sizeof(std::uint16_t),
            std::size_t(part.weight.n) * sizeof(std::uint16_t), std::size_t(columns),
            cudaMemcpyDeviceToDevice, stream));
    }
}

std::size_t project_parts_workspace_bytes(const PartProjectionWeights& weights,
                                          std::int32_t min_tokens, std::int32_t max_tokens) {
    if (gguf_parts(weights)) {
        std::vector<GgufShape> shapes;
        for (const auto& part : weights.parts) {
            shapes.push_back({part.weight.qtype, part.weight.n, part.weight.k});
        }
        return gguf_project_workspace_bytes(shapes, min_tokens, max_tokens);
    }
    std::size_t widest = 0;
    for (const auto& part : weights.parts) {
        WorkspaceLayoutBuilder layout;
        (void)layout.alloc(DType::BF16, {part.weight.n, max_tokens});
        (void)layout.alloc_bytes(linear_workspace_capacity_bytes(
            part.weight.qtype, part.weight.n, part.weight.k, weights.policy, min_tokens,
            max_tokens));
        widest = std::max(widest, layout.peak_bytes(1));
    }
    // NINFER_QPN_GROUPED_PRECAST: the grouped launch's FP16 activation image also comes from this
    // arena. Zero unless the switch is on and the geometry can take it, and the grouped path holds
    // that image instead of a part's block, so the maximum of the two is the peak either path needs.
    widest = std::max(widest, nvfp4_volta_qpn_grouped_precast_bytes(
                                  weights.parts.front().weight.k, max_tokens));
    return widest;
}

} // namespace ninfer::ops::detail
