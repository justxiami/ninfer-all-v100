#include "ops/linear/sm70/sm70_project.h"

#include "core/device_launch.h"
#include "core/layout.h"
#include "core/qtype.h"
#include "core/tensor_parallel.h"
#include "ops/common/math.cuh"
#include "ops/linear/sm70/sm70_dequantize.h"
#include "ops/linear/sm70/sm70_epilogue.cuh"
#include "ops/linear/sm70/sm70_gemm.cuh"
#include "ops/linear/sm70/sm70_integer.h"
#include "ops/linear/sm70/sm70_small.h"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_launch.h"
#include "ops/linear/q8/q58_qpn_launch.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail::sm70 {
namespace {

// plane [t][2 * count]: gate rows then up rows of one slab (weights likewise).
__global__ void swiglu_epilogue_kernel(const float* __restrict__ plane,
                                       const __half* __restrict__ weights, Saturation saturation,
                                       std::int32_t count, std::int32_t tokens, std::int32_t row0,
                                       std::int32_t rows, RowFactor gate_factor,
                                       std::int32_t gate_first, RowFactor up_factor,
                                       std::int32_t up_first, __nv_bfloat16* __restrict__ out) {
    const std::int32_t r = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= count) { return; }
    const float gate_scale = gate_factor(gate_first + row0 + r);
    const float up_scale   = up_factor(up_first + row0 + r);
    for (std::int32_t t = static_cast<std::int32_t>(blockIdx.y); t < tokens;
         t += static_cast<std::int32_t>(gridDim.y)) {
        const float gate = saturated_product(plane, weights, saturation, 2 * count, r, t);
        const float up   = saturated_product(plane, weights, saturation, 2 * count, count + r, t);
        out[static_cast<std::size_t>(t) * rows + row0 + r] =
            __float2bfloat16_rn(silu(gate * gate_scale) * (up * up_scale));
    }
}

std::int32_t pass_columns(std::int32_t tokens) { return std::min(tokens, kWideColumns); }

// body(x16, saturation, first, count) for each pass over the call's columns: one over the FP16
// plane prepare() converted, or one per kWideColumns columns converted here.
template <class Body>
void by_pass(const Activation& x, cudaStream_t stream, Body&& body) {
    if (x.data != nullptr) {
        body(x.data, Saturation{x.bf16, beyond_columns(x.data, x.k, x.tokens), x.k}, 0, x.tokens);
        return;
    }
    for (std::int32_t first = 0; first < x.tokens; first += kWideColumns) {
        const std::int32_t count = std::min(kWideColumns, x.tokens - first);
        const __nv_bfloat16* bf16 = x.bf16 + static_cast<std::size_t>(first) * x.k;
        convert_activation(bf16, x.k, count, x.pass, stream);
        body(x.pass, Saturation{bf16, beyond_columns(x.pass, x.k, count), x.k}, first, count);
    }
}

} // namespace

std::size_t workspace_bytes(std::int32_t max_rows, std::int32_t k, std::int32_t tokens) {
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(activation_bytes(k, pass_columns(tokens)));
    (void)layout.alloc_bytes(slab_bytes(max_rows, k, pass_columns(tokens)));
    // NINFER_QPN_WIDE_PRECAST: prepare() also images this call for the QPN decode GEMM. Zero unless
    // the switch is on and this geometry takes it, so every other caller is unchanged.
    (void)layout.alloc_bytes(nvfp4_volta_qpn_wide_precast_bytes(max_rows, k, tokens));
    return layout.peak_bytes(1);
}

Activation prepare(const Tensor& x, std::int32_t max_rows, WorkspaceArena& workspace,
                   cudaStream_t stream) {
    if (x.dtype != DType::BF16 || x.data == nullptr || !x.is_contiguous() || x.ne[2] != 1 ||
        x.ne[3] != 1 || max_rows <= 0) {
        throw std::invalid_argument("sm70 projection: x must be a contiguous BF16 [K, T]");
    }
    Activation out;
    out.k                     = x.ne[0];
    out.tokens                = x.ne[1];
    out.max_rows              = max_rows;
    const std::int32_t columns = pass_columns(out.tokens);
    auto* f16 = static_cast<__half*>(workspace.alloc_bytes(activation_bytes(out.k, columns)).data);
    out.scratch = workspace.alloc_bytes(slab_bytes(max_rows, out.k, columns)).data;
    const auto* bf16 = static_cast<const __nv_bfloat16*>(x.data);
    // The BF16 plane stays the source of what the FP16 one saturates (Saturation).
    out.bf16 = bf16;
    if (columns == out.tokens) {
        convert_activation(bf16, out.k, out.tokens, f16, stream);
        out.data = f16;
    } else {
        out.pass = f16;
    }
    // NINFER_QPN_WIDE_PRECAST: a second, non-saturating image for the QPN decode GEMM's fp16 arm.
    // `convert_activation` above saturates beyond FP16 (that plane belongs to the sm70 route, whose
    // epilogue adds the saturation back); the QPN kernel has no such correction and computes the
    // conversion itself with `__float2half`, so the image it needs is that same conversion, one cast
    // per call instead of one per CTA per value.
    if (nvfp4_volta_qpn_wide_precast_applies(max_rows, out.k, out.tokens)) {
        auto* qpn = static_cast<__half*>(
            workspace.alloc_bytes(nvfp4_volta_qpn_wide_precast_bytes(max_rows, out.k, out.tokens))
                .data);
        nvfp4_volta_qpn_wide_precast_cast(bf16, qpn, out.k * out.tokens, stream);
        out.qpn_fp16 = qpn;
    }
    return out;
}

void project(const Activation& x, const Weight& w, std::span<const Destination> destinations,
             cudaStream_t stream) {
    if (w.k != x.k || w.n > x.max_rows || destinations.empty() ||
        destinations.size() > kMaxDestinations || !dequantizable(w)) {
        throw std::invalid_argument("sm70 projection: unsupported weight or destinations");
    }
    const auto dequantize = [&](std::int32_t row0, std::int32_t count, __half* dst) {
        dequantize_rows(w, row0, count, dst, stream);
    };
    by_pass(x, stream,
            [&](const __half* x16, const Saturation& saturation, std::int32_t first,
                std::int32_t columns) {
                DestinationEpilogue epilogue;
                for (Destination d : destinations) {
                    const std::size_t skip = static_cast<std::size_t>(first) * d.leading;
                    if (d.fp32 != nullptr) {
                        d.fp32 += skip;
                    } else {
                        d.data += skip;
                    }
                    epilogue.set[epilogue.count++] = d;
                }
                epilogue.factor = row_factor(w);
                product(x16, saturation, columns, w.n, w.k, dequantize, epilogue, x.scratch,
                        stream);
            });
}

void swiglu(const Activation& x, const Weight& gate, const Weight* up, Tensor& out,
            cudaStream_t stream) {
    const std::int32_t rows = out.ne[0];
    const bool joined       = up == nullptr;
    if (out.dtype != DType::BF16 || out.ne[1] != x.tokens || gate.k != x.k ||
        (joined ? gate.n != 2 * rows : (gate.n != rows || up->n != rows || up->k != x.k)) ||
        !dequantizable(gate) || (!joined && !dequantizable(*up))) {
        throw std::invalid_argument("sm70 swiglu: unsupported weights or output");
    }
    const std::int32_t slab = std::max(1, slab_rows(x.max_rows, x.k) / 2);
    auto* weights           = static_cast<__half*>(x.scratch);
    auto* plane             = reinterpret_cast<float*>(
        static_cast<std::byte*>(x.scratch) +
        (static_cast<std::size_t>(slab_rows(x.max_rows, x.k)) * x.k * sizeof(__half) + 255) / 256 *
            256);
    const Weight& up_weight     = joined ? gate : *up;
    const std::int32_t up_first = joined ? rows : 0;
    constexpr int kThreads      = 256;
    by_pass(x, stream, [&](const __half* x16, const Saturation& saturation, std::int32_t first,
                           std::int32_t columns) {
        auto* destination =
            static_cast<__nv_bfloat16*>(out.data) + static_cast<std::size_t>(first) * rows;
        for (std::int32_t row0 = 0; row0 < rows; row0 += slab) {
            const std::int32_t count = std::min(slab, rows - row0);
            dequantize_rows(gate, row0, count, weights, stream);
            dequantize_rows(up_weight, up_first + row0, count,
                            weights + static_cast<std::size_t>(count) * x.k, stream);
            gemm(weights, 2 * count, x.k, x16, columns, plane, 2 * count, stream);
            const dim3 grid(static_cast<unsigned>((count + kThreads - 1) / kThreads),
                            static_cast<unsigned>(std::min<std::int32_t>(columns, 65535)));
            swiglu_epilogue_kernel<<<grid, kThreads, 0, stream>>>(
                plane, weights, saturation, count, columns, row0, rows, row_factor(gate), 0,
                row_factor(up_weight), up_first, destination);
            CUDA_CHECK(cudaGetLastError());
        }
    });
}

bool covered_format(QType format, std::int32_t k) {
    // The small-T route's chunks: one T2 G128 group, 64 values of the other formats.
    const std::int32_t chunk = format == QType::T2_G128_FP16 ? 128 : 64;
    return dequantizable_format(format) && k % chunk == 0;
}

bool covers(const Weight& w, std::int32_t tokens) {
    if (!enabled() || tokens < 1 || !covered_format(w.qtype, w.k)) { return false; }
    // A prepacked NVFP4 weight is deliberately not `dequantizable`: its bytes are in the QPN
    // fragment order only the packed GEMM reads. It still belongs to this route -- project_for
    // hands it to packed_project, which issues <=32-token QPN launches (and refuses destinations
    // the QPN epilogue cannot write, rather than letting a native route read permuted bytes).
    if (w.qtype == QType::NVFP4 && w.layout == QuantLayout::VoltaQpnPrepacked) { return true; }
    return dequantizable(w);
}

std::size_t covered_bytes(QType format, std::int32_t max_rows, std::int32_t k,
                          std::int32_t min_tokens, std::int32_t max_tokens, LinearPolicy policy) {
    std::size_t bytes = 0;
    if (small_takes(min_tokens)) {
        bytes = small_workspace_bytes(k, std::min(max_tokens, cublas_min_tokens() - 1));
    }
    if (integer_format(format, k, min_tokens, policy)) {
        bytes = std::max(bytes, integer_bytes(k, std::min(max_tokens, kIntegerMaxTokens)));
    }
    if (takes(max_tokens)) { bytes = std::max(bytes, workspace_bytes(max_rows, k, max_tokens)); }
    return bytes;
}

Activation prepare_for(const Tensor& x, std::int32_t max_rows, WorkspaceArena& workspace,
                       cudaStream_t stream, bool integer) {
    if (takes(x.ne[1])) { return prepare(x, max_rows, workspace, stream); }
    Activation out = small_prepare(x, workspace, stream);
    if (integer) { integer_prepare(x, workspace, stream, out); }
    return out;
}

bool direct_tokens(std::int32_t tokens) {
    return small_takes(tokens) && tokens <= kSmallDirectTokens;
}

Activation prepare_direct(const Tensor& x) {
    if (!direct_tokens(x.ne[1])) {
        throw std::invalid_argument(
            "sm70 projection: a direct activation is at most eight columns");
    }
    return small_direct(x);
}


namespace {
// [port 2026-11-16] The local V100 fork's NVFP4 QPN decode GEMM (docs/
// ninfer_all_decode_attribution_2026-11-16.md): upstream's small-T route is a SIMT kernel at ~4.6x
// the DRAM floor, this one is the card's tensor-core rate. Gated to the destination shape
// linear.cpp builds (one contiguous BF16 plane, nothing accumulated, no FP32 partial) so the
// ported kernel writes exactly the bytes the small-T route would have written; every other caller
// keeps the original route. NINFER_QPN=0 disables it.
bool qpn_env_enabled() {
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_QPN");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

void qpn_trace(const char* what, const Weight& w, const Activation& x) {
    if (std::getenv("NINFER_QPN_LOG") == nullptr) { return; }
    // NINFER_QPN_LOG=2 logs every call, including prefill widths, so the reason histogram can be
    // taken over a whole request; =1 keeps the old 24-line decode-only head.
    const char* mode = std::getenv("NINFER_QPN_LOG");
    static std::atomic<int> lines{0};
    if (mode != nullptr && mode[0] == '2') {
        if (lines.fetch_add(1) >= 40000) { return; }
    } else {
        if (x.tokens > 8) { return; }
        if (lines.fetch_add(1) >= 24) { return; }
    }
    std::fprintf(stderr,
                 "[qpn] %-18s n=%d k=%d t=%d qtype=%d layout=%d sdt=%d grp=%d div=%p divrows=%d "
                 "wsd=%.7g bf16=%p data=%p dsts=%s\n",
                 what, w.n, w.k, x.tokens, static_cast<int>(w.qtype),
                 static_cast<int>(w.layout), static_cast<int>(w.scale_dtype), w.group,
                 w.weight_divisors, w.weight_divisor_rows,
                 static_cast<double>(w.weight_scale_divisor), static_cast<const void*>(x.bf16),
                 static_cast<const void*>(x.data), "n/a");
}
// NINFER_QPN_Q48: on by default; =0 sends the Q8/Q4 decode widths back to the rowsplit SIMT route.
bool q48_qpn_enabled() {
    static const bool enabled = [] {
        const char* raw = std::getenv("NINFER_QPN_Q48");
        return raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") != 0;
    }();
    return enabled;
}


// 0 = not this route, 1 = NVFP4 QPN, 2 = Q8/Q4 QPN (the QPN2 family's three members).
int qpn_route(const Activation& x, const Weight& w, std::span<const Destination> d) {
    const char* reason = nullptr;
    if (!qpn_env_enabled()) { reason = "env-off"; }
    else if (x.bf16 == nullptr) { reason = "no-bf16"; }
    else if (x.tokens < 1) { reason = "tokens"; }
    else if (d.size() != 1) { reason = "dests"; }
    else if ((d.front().data == nullptr) == (d.front().fp32 == nullptr)) {
        reason = "dest-shape";
    } else if (d.front().row_begin != 0 || d.front().row_offset != 0 || d.front().rows != w.n ||
               d.front().leading != w.n) {
        reason = "dest-geom";
    }
    if (reason != nullptr) { qpn_trace(reason, w, x); return 0; }

    if (w.qtype == QType::NVFP4) {
        // QPN's schedule covers T<=32; the sm70 small-T activation keeps its BF16 pointer up to
        // that width when a workspace is present (a two-lane mtp4 decode carries T=10, past the
        // direct route's 8, which is why this bound is the kernel's and not kSmallDirectTokens).
        if (x.tokens > kNvfp4VoltaQpnMaxTokens) { qpn_trace("tokens", w, x); return 0; }
        // Checkpoint-native, or load-time prepacked into the packed kernel's fragment order
        // (NINFER_QPN_PREPACK). Both read as QPN; which kernel the launch picks is `w.layout`.
        if (w.layout != QuantLayout::BlockScaleK16M128x4 &&
            w.layout != QuantLayout::VoltaQpnPrepacked) {
            qpn_trace("layout", w, x);
            return 0;
        }
        if (w.weight_divisors != nullptr && w.weight_divisor_rows != w.n) {
            qpn_trace("multi-src", w, x);
            return 0;
        }
        if (!(w.weight_scale_divisor > 0.0F)) { qpn_trace("divisor", w, x); return 0; }
        if (!nvfp4_volta_qpn_supported(w.n, w.k, x.tokens)) {
            qpn_trace("unsupported", w, x);
            return 0;
        }
        qpn_trace("ACCEPT-nvfp4", w, x);
        return 1;
    }
    if (w.qtype == QType::Q8_G32_FP16 || w.qtype == QType::Q4_G64_FP16) {
        // NINFER_QPN_Q48=0 keeps the Q8/Q4 decode widths on the route they took before the Q48 port
        // (the rowsplit SIMT kernels), so the two can be compared in one binary. The production
        // fork splits the two duties -- a QPN kernel for the output head, a rowsplit SIMT one for
        // the draft module -- and this switch is how that split is measured here.
        if (!q48_qpn_enabled()) { qpn_trace("q48-env-off", w, x); return 0; }
        if (!v100_qpn_q48_supported(w, x.tokens)) { qpn_trace("q48-unsupported", w, x); return 0; }
        qpn_trace("ACCEPT-q48", w, x);
        return 2;
    }
    qpn_trace("qtype", w, x);
    return 0;
}

// A call wider than the QPN schedule takes, or one the single-shot route declines, on a weight
// whose bytes are in the packed fragment order (NINFER_QPN_PREPACK). Only the packed QPN kernel
// reads that order, so the call is issued as consecutive <=32-token QPN launches -- what the local
// V100 fork does for every wide prompt -- and a destination the QPN epilogue cannot write is
// refused rather than handed to the dequantize route, which would read permuted bytes.
void packed_project(const Activation& x, const Weight& w,
                    std::span<const Destination> destinations, cudaStream_t stream) {
    const Destination only = destinations.size() == 1 ? destinations.front() : Destination{};
    const bool eligible =
        destinations.size() == 1 && x.bf16 != nullptr && x.tokens >= 1 &&
        ((only.data == nullptr) != (only.fp32 == nullptr)) && only.row_begin == 0 &&
        only.row_offset == 0 && only.rows == w.n && only.leading == w.n &&
        nvfp4_volta_qpn_supported(w.n, w.k, kNvfp4VoltaQpnMaxTokens);
    if (!eligible) {
        throw std::runtime_error(
            "a QPN-prepacked NVFP4 weight (n=" + std::to_string(w.n) + ", k=" +
            std::to_string(w.k) + ", t=" + std::to_string(x.tokens) +
            ") reached a route that reads its permuted bytes; NINFER_QPN_PREPACK needs a single "
            "plain destination on a QPN-scheduled shape");
    }
    for (std::int32_t first = 0; first < x.tokens; first += kNvfp4VoltaQpnMaxTokens) {
        const std::int32_t active = std::min(kNvfp4VoltaQpnMaxTokens, x.tokens - first);
        const auto* slice =
            x.bf16 + static_cast<std::size_t>(first) * static_cast<std::size_t>(w.k);
        const std::size_t skip =
            static_cast<std::size_t>(first) * static_cast<std::size_t>(only.leading);
        if (only.fp32 != nullptr) {
            nvfp4_volta_qpn_project_direct_fp32(slice, w, only.fp32 + skip, w.n, w.k, active,
                                                only.accumulate, stream);
        } else {
            nvfp4_volta_qpn_project_direct(slice, w, only.data + skip, w.n, w.k, active,
                                           only.accumulate, stream);
        }
    }
}

} // namespace

void project_for(const Activation& x, const Weight& w, std::span<const Destination> destinations,
                 cudaStream_t stream) {
    if (x.codes != nullptr && w.qtype == QType::T2_G128_FP16) {
        integer_project(x, w, destinations, stream);
    } else if (const int route = qpn_route(x, w, destinations); route != 0) {
        const Destination& only = destinations.front();
        if (route == 2) {
            v100_qpn_q48_project(x.bf16, w, only.fp32 != nullptr ? static_cast<void*>(only.fp32)
                                                                 : static_cast<void*>(only.data),
                                 only.fp32 != nullptr, only.accumulate, w.n, w.k, x.tokens,
                                 stream);
        } else if (only.fp32 != nullptr) {
            // NINFER_QPN_PUSH: where this FP32 plane is a tensor-parallel exchange's partial, the
            // epilogue also stores the partial's words into the exchange's rows, so the other
            // ranks' reduces poll data that is already on their cards instead of waiting for this
            // rank's publish event (docs/ninfer_tp_push_impl_2026-11-16.md). The lookup answers
            // only for an exchange that reduces exactly these values as words, and the push is off
            // by default, so every other caller keeps the plain store.
            TensorParallelPushTargets push{};
            const bool pushed =
                !only.accumulate && x.tokens <= kNvfp4VoltaQpnRowsPerTile &&
                ::ninfer::tensor_parallel_partial_push(
                    only.fp32, static_cast<std::size_t>(w.n) * static_cast<std::size_t>(x.tokens),
                    push);
            if (x.qpn_fp16 != nullptr) {
                nvfp4_volta_qpn_project_direct_fp32_fp16(
                    x.qpn_fp16, w, only.fp32, w.n, w.k, x.tokens, only.accumulate, stream,
                    pushed ? &push : nullptr);
            } else {
                nvfp4_volta_qpn_project_direct_fp32(x.bf16, w, only.fp32, w.n, w.k, x.tokens,
                                                    only.accumulate, stream,
                                                    pushed ? &push : nullptr);
            }
        } else if (x.qpn_fp16 != nullptr) {
            nvfp4_volta_qpn_project_direct_fp16(x.qpn_fp16, w, only.data, w.n, w.k, x.tokens,
                                                only.accumulate, stream);
        } else {
            nvfp4_volta_qpn_project_direct(x.bf16, w, only.data, w.n, w.k, x.tokens,
                                           only.accumulate, stream);
        }
    } else if (w.layout == QuantLayout::VoltaQpnPrepacked) {
        packed_project(x, w, destinations, stream);
    } else if (takes(x.tokens)) {
        project(x, w, destinations, stream);
    } else {
        small_project(x, w, destinations, stream);
    }
}

void swiglu_for(const Activation& x, const Weight& gate, const Weight* up, Tensor& out,
                cudaStream_t stream) {
    if (gate.layout == QuantLayout::VoltaQpnPrepacked ||
        (up != nullptr && up->layout == QuantLayout::VoltaQpnPrepacked)) {
        // The loader refuses to prepack a weight consumed as a SwiGLU parent, so reaching here
        // means a caller built one that way; the dequantize route would read permuted bytes.
        throw std::runtime_error("a QPN-prepacked NVFP4 weight reached the SwiGLU route");
    }
    if (x.codes != nullptr && gate.qtype == QType::T2_G128_FP16) {
        integer_swiglu(x, gate, up, out, stream);
    } else if (takes(x.tokens)) {
        swiglu(x, gate, up, out, stream);
    } else {
        small_swiglu(x, gate, up, out, stream);
    }
}

} // namespace ninfer::ops::detail::sm70
