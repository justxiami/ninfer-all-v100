#pragma once

// The QPN "precast FP16 activation image" gate and footprint, as plain C++ so that capacity
// planners compiled by the host compiler (e.g. ops/wrapper/gdn_input_proj.cpp) can ask the same
// questions the .cu dispatchers ask. The machinery itself lives in nvfp4_volta_qpn_gemm.cuh;
// see the long note there for why precasting exists (112 CTAs re-converting one activation image
// for the 3584x5120 attention input projection at T=5) and why it is bit-identical.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ninfer::ops::detail {

// `NINFER_TP4_QPN_PRECAST=0` keeps the in-kernel bf16 activation arm (the pre-2026-10-25 path).
inline bool nvfp4_volta_qpn_precast_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_TP4_QPN_PRECAST");
        if (raw == nullptr || raw[0] == '\0') { return true; }
        return std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}

// Upstream v0.2.0's shape gate is the single-lane verify widths (4..6). A two-lane decode makes
// the layer tensors carry T = width * lanes, i.e. 8 (mtp3) or 10 (mtp4), which the upstream gate
// does not cover. `NINFER_TP4_QPN_PRECAST_WIDE=1` extends the window to 10 so the batched decode
// can use the same path. It is OFF by default on purpose: the arithmetic is identical (one
// bf16->fp16 cast, same GEMM, same rounding) and the arena image is only 2*k*T bytes, but a
// two-lane serve run is NOT deterministic in this engine (the same arm run twice produces
// different greedy text -- measured 2026-10-25), so there is no in-situ numeric oracle for T>=7
// and the batched-decode speed effect cannot be separated from prefill noise. Turn it on when a
// batch-aware harness exists.
inline bool nvfp4_volta_qpn_precast_wide() noexcept {
    static const bool wide = [] {
        const char* raw = std::getenv("NINFER_TP4_QPN_PRECAST_WIDE");
        if (raw == nullptr || raw[0] == '\0') { return false; }
        return std::strcmp(raw, "0") != 0;
    }();
    return wide;
}

inline std::int32_t nvfp4_volta_qpn_precast_last_tokens() noexcept {
    return nvfp4_volta_qpn_precast_wide() ? 10 : 6;
}

inline bool nvfp4_volta_qpn_precast_supported(std::int32_t n, std::int32_t k,
                                             std::int32_t tokens) noexcept {
    const bool gdn_output = n == 5120 && k == 3072 && tokens >= 1 && tokens <= 8;
    return gdn_output || ((tokens >= 4 && tokens <= nvfp4_volta_qpn_precast_last_tokens()) &&
                          ((k == 5120 && (n == 3584 || n == 4096 || n == 7168 || n == 8192)) ||
                           (n == 5120 && (k == 1536 || k == 4352 || k == 8704))));
}

// Bytes for the FP16 image of a call whose token count is at most `max_tokens`; 0 when the path
// does not apply or is switched off, so callers can fold it straight into a capacity query.
inline std::size_t nvfp4_volta_qpn_precast_workspace_bytes(std::int32_t n, std::int32_t k,
                                                          std::int32_t max_tokens) {
    if (!nvfp4_volta_qpn_precast_enabled()) { return 0; }
    const bool gdn_output    = n == 5120 && k == 3072;
    const std::int32_t first = gdn_output ? 1 : 4;
    const std::int32_t last  = gdn_output ? 8 : nvfp4_volta_qpn_precast_last_tokens();
    if (max_tokens < first || !nvfp4_volta_qpn_precast_supported(n, k, first)) { return 0; }
    const std::int32_t tokens = max_tokens < last ? max_tokens : last;
    const std::size_t bytes = static_cast<std::size_t>(k) * static_cast<std::size_t>(tokens) * 2U;
    return (bytes + 255U) & ~static_cast<std::size_t>(255U);
}

} // namespace ninfer::ops::detail
