#pragma once

// Load-time fusion of the MTP module's attention-input projection.
//
// The artifact stores one bank `mtp/layer/attention/query_key_gate_value [14336, 5120]`; a
// tensor-parallel rank projects its own heads' rows, so the dense (non-MoE) MTP module carries four
// separate row shards -- `MtpProjectionParameters::rows` = query, key, gate, value -- and
// `mtp_projection` issues one GEMM per shard. At TP4 that is four launches of n=1536/256/1536/256:
// measured 61.8 + 54.6 + 54.1 + 53.8 = 224 us per MTP step, of which the two n=256 launches move
// 1.4 MB each and are pure launch floor (eight CTAs on eighty SMs). The production fork instead
// issues one GEMM of n=3584 (its `w8_rowsplit_gemm_simt grid=448`) followed by the 2 us
// `mtp_split_attn_in` copy.
//
// That path already exists in this tree: `mtp.cpp`'s packed branch does exactly
// "one `ops::linear` + `mtp_split_attn_in`" and is taken whenever `MtpProjectionParameters::rows`
// is empty and `packed.weight` names a real plane. This file builds that plane: the rank's four row
// shards concatenated in the order the split kernel reads them (query, key, gate, value).
//
// Bit-identical to the four calls it replaces. Neither the values nor their order change: every
// output row is still the dot product of that weight row with the same k-ordered activation, and
// the split kernel is a pure copy. The Q8 row-split plane is row-major with a row pitch of exactly
// k code bytes and k/32 scale words, so each shard's plane is one contiguous copy.
//
// Cost: the fused plane is a second copy of the bank (19.5 MB at TP4). It is allocated once at load
// and never freed -- the model outlives every caller, and `Weight` is a non-owning view, so there is
// no owner to release it at the right time.

#include "models/qwen3_5/execution/parameters.h"

#include "core/device_launch.h"
#include "core/qtype.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>

namespace ninfer::models::qwen3_5::execution {
namespace fused_attn_in {

inline bool attn_in_fusion_enabled() {
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_MTP_ATTN_IN_FUSED");
        return raw != nullptr && raw[0] != '\0' && std::strcmp(raw, "0") != 0 &&
               std::strcmp(raw, "off") != 0;
    }();
    return enabled;
}

// Why a weight cannot be one row slice of a fused row-major plane, or nullptr when it can.
inline const char* rejects(const LinearParameters& p, std::int32_t k) {
    const Weight& w = p.weight;
    if (w.qtype != QType::Q8_G32_FP16) { return "not Q8"; }
    if (w.layout != QuantLayout::RowSplit) { return "not a row-split plane"; }
    if (w.scale_dtype != DType::FP16) { return "scales are not FP16"; }
    if (w.group != 32 || w.group_size != 32) { return "not 32-k groups"; }
    if (w.qdata == nullptr || w.scales == nullptr) { return "missing code/scale plane"; }
    if (w.qhigh != nullptr || w.high_plane_bytes != 0) { return "has a high plane"; }
    if (w.k != k || w.padded_shape[1] != w.k) { return "padded or mismatched k"; }
    if (w.padded_shape[0] != w.n) { return "padded rows"; }
    if (w.weight_divisors != nullptr || w.input_columns != nullptr) {
        return "multi-source or permuted-column plane";
    }
    if (p.hadamard_signs.data != nullptr) { return "Hadamard-rotated rows"; }
    return nullptr;
}

} // namespace fused_attn_in

// The rank's four attention-input shards as one `LinearParameters` over a freshly allocated RowSplit
// plane, or nothing (with a one-line reason on stderr) when the shapes or the switch do not allow it.
[[nodiscard]] inline std::optional<LinearParameters>
fuse_q8_attention_rows(const std::array<LinearParameters, 4>& rows, const char* label) {
    if (!fused_attn_in::attn_in_fusion_enabled()) { return std::nullopt; }
    const std::int32_t k = rows[0].weight.k;
    if (k <= 0) { return std::nullopt; }
    std::int32_t n = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (const char* why = fused_attn_in::rejects(rows[i], k)) {
            std::fprintf(stderr, "[mtp-fuse] %s row %zu skipped: %s\n", label, i, why);
            return std::nullopt;
        }
        if (rows[i].weight.n <= 0) { return std::nullopt; }
        // The four shards must agree on everything the fused plane does not carry per row.
        if (rows[i].weight.weight_scale_divisor != rows[0].weight.weight_scale_divisor ||
            rows[i].policy != rows[0].policy) {
            std::fprintf(stderr, "[mtp-fuse] %s row %zu skipped: diverging divisor or policy\n",
                         label, i);
            return std::nullopt;
        }
        n += rows[i].weight.n;
    }
    const std::int32_t groups = k / 32;
    const std::size_t code_bytes   = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
    const std::size_t scale_bytes  = static_cast<std::size_t>(n) * static_cast<std::size_t>(groups) *
                                    sizeof(std::uint16_t);
    void* device_codes  = nullptr;
    void* device_scales = nullptr;
    if (cudaMalloc(&device_codes, code_bytes) != cudaSuccess ||
        cudaMalloc(&device_scales, scale_bytes) != cudaSuccess) {
        std::fprintf(stderr, "[mtp-fuse] %s skipped: device allocation failed\n", label);
        if (device_codes != nullptr) { (void)cudaFree(device_codes); }
        return std::nullopt;
    }
    auto* plane_codes  = static_cast<std::uint8_t*>(device_codes);
    auto* plane_scales = static_cast<std::uint8_t*>(device_scales);
    std::int32_t row0 = 0;
    for (const LinearParameters& p : rows) {
        const Weight& w              = p.weight;
        const std::size_t part_code  = static_cast<std::size_t>(w.n) * static_cast<std::size_t>(k);
        const std::size_t part_scale = static_cast<std::size_t>(w.n) *
                                      static_cast<std::size_t>(groups) * sizeof(std::uint16_t);
        CUDA_CHECK(cudaMemcpyAsync(plane_codes + static_cast<std::size_t>(row0) * k, w.qdata,
                                   part_code, cudaMemcpyDeviceToDevice, nullptr));
        CUDA_CHECK(cudaMemcpyAsync(plane_scales + static_cast<std::size_t>(row0) * groups * 2,
                                   w.scales, part_scale, cudaMemcpyDeviceToDevice, nullptr));
        row0 += w.n;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    LinearParameters fused;
    Weight& w                    = fused.weight;
    w.payload                    = plane_codes;
    w.payload_bytes              = code_bytes + scale_bytes;
    w.qtype                      = QType::Q8_G32_FP16;
    w.group_size                 = 32;
    w.shape[0]                   = n;
    w.shape[1]                   = k;
    w.shape[2]                   = 1;
    w.shape[3]                   = 1;
    w.padded_shape[0]            = n;
    w.padded_shape[1]            = k;
    w.padded_shape[2]            = 1;
    w.padded_shape[3]            = 1;
    w.ndim                       = 2;
    w.qdata                      = plane_codes;
    w.scales                     = plane_scales;
    w.n                          = n;
    w.k                          = k;
    w.group                      = 32;
    w.layout                     = QuantLayout::RowSplit;
    w.scale_dtype                = DType::FP16;
    w.scale_ne[0]                = groups;
    w.scale_ne[1]                = n;
    w.scale_ne[2]                = 1;
    w.scale_ne[3]                = 1;
    w.scale_nb[0]                = static_cast<std::int64_t>(sizeof(std::uint16_t));
    w.scale_nb[1]                = static_cast<std::int64_t>(groups) * sizeof(std::uint16_t);
    w.scale_nb[2]                = 0;
    w.scale_nb[3]                = 0;
    w.weight_scale_divisor       = rows[0].weight.weight_scale_divisor;
    w.input_scale_divisor        = rows[0].weight.input_scale_divisor;
    w.weight_divisors            = nullptr;
    w.weight_divisor_rows        = 0;
    w.input_columns              = nullptr;
    fused.policy                 = rows[0].policy;
    fused.hadamard_signs         = rows[0].hadamard_signs;
    std::fprintf(stderr, "[mtp-fuse] %s fused n=%d k=%d (%.2f MB)\n", label, n, k,
                 static_cast<double>(code_bytes + scale_bytes) / (1024.0 * 1024.0));
    return fused;
}

} // namespace ninfer::models::qwen3_5::execution
