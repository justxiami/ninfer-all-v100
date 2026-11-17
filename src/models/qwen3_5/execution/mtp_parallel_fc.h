#pragma once

// NINFER_MTP_FC_PARALLEL: the MTP stem's input projection runs on every tensor-parallel rank
// instead of rank 0 alone.
//
// Measured on the g21 decode trace (dev0, one round), the draft step's serial chain is
//   stem prep 23 us  ->  fc 186 us (n=5120, k=10240 replicated weight, 55.7 MB)  ->  link 66 us
// and the three peer ranks sit idle from the round's anchor until 278 us, when the stem output
// lands. `StageLink` has no peer transport (core/stage_link.h: StagedHost or Local only), so the
// 51 KB stem output costs a D2H+H2D per peer: the trace shows 3 x (10.7 us D2H + 7.6 us H2D) plus
// fences inside that 66 us window.
//
// This module splits the stem where its two halves have different inputs: rank 0 keeps the half
// that needs the token embedding table (embed -> rmsnorm x2 -> mtp_pack_fc_input), and the fc GEMM
// runs on every rank. Rank 0 broadcasts `fc_in` [2*hidden, T] before it starts its own GEMM, so the
// GEMMs of all four ranks overlap the broadcast instead of waiting behind it; mtp_divided_layer then
// stops sending the stem output, because each rank computed its own.
//
// Byte-identical: every rank multiplies the same `fc_in` by the same weight bytes with the same
// kernel, so each rank's x is the value rank 0 produced before. No reduction, no rounding and no
// destination boundary changes.
//
// The weights: `mtp/input_projection` is materialized on rank 0 only (load.cpp's head_stage_bytes
// counts every MTP parameter into stage 0 and moves only the FFN/attention to `divided`). The knob
// therefore replicates its two planes to the other ranks once, at first use, through host memory --
// deliberately not cudaMemcpyPeer, so the copy works without peer access and can only ever fall
// back, never fault. +55.7 MB per peer rank.
//
// Any of these keep today's path (rank 0 stem + broadcast), silently:
//   knob off; no tensor-parallel runtime; the rank count does not match the link/shares; a
//   caller-supplied embedding (the multimodal bridge's composed column exists on rank 0 only); the
//   fc_in payload does not fit a forward-link slot; a plane copy fails; a weight whose qtype/layout
//   is not the row-split Q8 this module knows how to copy.

#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ninfer::models::qwen3_5::execution {
namespace mtp_fc {

// Ranks this module can serve. The engine's kMaxRanks is 8; a run with more simply falls back.
inline constexpr std::size_t kRanks = 8;
// The token axis a decode step can carry: draft tokens plus the verify column (kMtpDecodeMaximumDrafts
// is 15 at most). The per-rank stem buffer is sized once for this and reused.
inline constexpr std::int32_t kMaxColumns = 16;

// NINFER_MTP_FC_KSHARD: the stem's fc contracts one rank's slice of k per rank instead of the
// whole axis on one (execution/text.cpp). That arm needs the same per-rank copy of the weight, so
// this switch implies the replication below; the replication's own switch is unchanged and still
// off by default on its own (it measured no gain: the broadcast does not overlap the GEMM).
inline bool kshard_requested() {
    // Default on: measured -0.21 ms/round and byte-identical (R3 W16/W18 + verify_numerics; the
    // BF16 stem plane absorbs the FP32 association difference of the four k-slices).
    // NINFER_MTP_FC_KSHARD=0 restores the rank-0-only projection.
    static const bool on = [] {
        const char* raw = std::getenv("NINFER_MTP_FC_KSHARD");
        if (raw == nullptr || raw[0] == '\0') { return true; }
        return std::strcmp(raw, "0") != 0 && std::strcmp(raw, "off") != 0;
    }();
    return on;
}

inline bool requested() {
    static const bool on = [] {
        if (kshard_requested()) { return true; }
        const char* raw = std::getenv("NINFER_MTP_FC_PARALLEL");
        return raw != nullptr && raw[0] != '\0' && std::strcmp(raw, "0") != 0 &&
               std::strcmp(raw, "off") != 0;
    }();
    return on;
}

// One rank's copy of the projection and the stem buffer its GEMM writes.
struct Slot {
    ninfer::Weight weight{};
    void* x_data = nullptr;   // [hidden, kMaxColumns] BF16
    std::size_t x_bytes = 0;
    bool copied = false;      // the weight planes were copied here
};

inline std::array<Slot, kRanks>& slots() {
    static std::array<Slot, kRanks> state{};
    return state;
}

inline bool published = false;
inline std::int32_t published_ranks = 0;
inline std::int32_t published_hidden = 0;

inline bool active() { return published && requested(); }
inline std::int32_t active_ranks() { return published_ranks; }

// One rank's copy of the projection: rank 0's own weight before publication, its clone after.
inline const ninfer::Weight* weight_for_rank(std::int32_t rank) {
    if (!active() || rank < 0 || rank >= active_ranks()) { return nullptr; }
    return &slots()[static_cast<std::size_t>(rank)].weight;
}

// A view of one rank's stem buffer, empty unless this module published it.
inline ninfer::Tensor stem_output(std::int32_t rank, std::int32_t hidden, std::int32_t columns) {
    if (!active() || rank < 0 || rank >= active_ranks() || hidden != published_hidden ||
        columns <= 0 || columns > kMaxColumns) {
        return {};
    }
    return ninfer::Tensor(slots()[static_cast<std::size_t>(rank)].x_data, ninfer::DType::BF16,
                          {hidden, columns});
}

// Why `weight` cannot be replicated, or nullptr when it can. Row-split Q8 only: it is the format
// the MTP projections carry and the one whose plane sizes are exact and layout-free here.
inline const char* rejects(const ninfer::Weight& w) {
    using ninfer::QType;
    using ninfer::QuantLayout;
    if (w.qtype != QType::Q8_G32_FP16) { return "not Q8"; }
    // The copy below is byte-level and the two layouts are the same size with the same bytes
    // (core/weight.h: the prepacked form is RowSplit's bytes permuted, "same size, same bytes, same
    // scales"), so a weight NINFER_Q8_PREPACK already permuted replicates just as well -- and the
    // clone inherits the layout, so each rank's project() takes the same prepacked kernel rank 0
    // does. Requiring RowSplit here rejected exactly the configuration that has the prepack on.
    if (w.layout != QuantLayout::RowSplit && w.layout != QuantLayout::VoltaQpnPrepacked) {
        return "not a row-split plane";
    }
    if (w.scale_dtype != ninfer::DType::FP16) { return "scales are not FP16"; }
    if (w.group != 32) { return "not 32-k groups"; }
    if (w.qdata == nullptr || w.scales == nullptr) { return "missing plane"; }
    if (w.qhigh != nullptr || w.high_plane_bytes != 0) { return "has a high plane"; }
    if (w.padded_shape[0] != w.n || w.padded_shape[1] != w.k) { return "padded plane"; }
    if (w.weight_divisors != nullptr || w.input_columns != nullptr) { return "multi-source"; }
    return nullptr;
}

// Copy `weight`'s planes and allocate the stem buffer on ranks 1..ranks-1 (rank 0 keeps the
// original planes). Host-staged: one D2H of each plane, then an H2D per rank. Returns false with a
// one-line reason when anything refuses; nothing is left half-built (the slots stay inactive).
inline bool publish(const ninfer::Weight& weight, const std::vector<int>& devices,
                    std::int32_t hidden) {
    if (!requested() || published) { return published; }
    const std::size_t ranks = devices.size();
    if (ranks < 2 || ranks > kRanks || hidden <= 0 || hidden > 1 << 16) { return false; }
    if (const char* why = rejects(weight)) {
        std::fprintf(stderr, "[mtp-fc] rank0 fc not replicated: %s\n", why);
        return false;
    }
    const std::size_t code_bytes =
        static_cast<std::size_t>(weight.n) * static_cast<std::size_t>(weight.k);
    const std::size_t scale_bytes =
        static_cast<std::size_t>(weight.n) * static_cast<std::size_t>(weight.k / 32) *
        sizeof(std::uint16_t);

    // Planes once to the host (rank 0's device holds them).
    if (cudaSetDevice(devices[0]) != cudaSuccess) { return false; }
    std::vector<std::byte> host(code_bytes + scale_bytes);
    if (cudaMemcpy(host.data(), weight.qdata, code_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(host.data() + code_bytes, weight.scales, scale_bytes,
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "[mtp-fc] rank0 fc plane read failed; keeping the rank0 stem\n");
        return false;
    }

    auto& state = slots();
    state[0].weight = weight;
    state[0].copied = true;
    for (std::size_t rank = 1; rank < ranks; ++rank) {
        if (cudaSetDevice(devices[rank]) != cudaSuccess) { return false; }
        void* codes = nullptr;
        void* scales = nullptr;
        void* x = nullptr;
        if (cudaMalloc(&codes, code_bytes) != cudaSuccess ||
            cudaMalloc(&scales, scale_bytes) != cudaSuccess ||
            cudaMalloc(&x, static_cast<std::size_t>(hidden) * kMaxColumns * sizeof(std::uint16_t)) !=
                cudaSuccess) {
            if (codes != nullptr) { (void)cudaFree(codes); }
            if (scales != nullptr) { (void)cudaFree(scales); }
            if (x != nullptr) { (void)cudaFree(x); }
            std::fprintf(stderr, "[mtp-fc] rank %zu fc clone allocation failed\n", rank);
            return false;
        }
        if (cudaMemcpy(codes, host.data(), code_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(scales, host.data() + code_bytes, scale_bytes, cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            std::fprintf(stderr, "[mtp-fc] rank %zu fc clone upload failed\n", rank);
            return false;
        }
        state[rank].weight = weight;
        state[rank].weight.qdata = codes;
        state[rank].weight.scales = scales;
        state[rank].x_data = x;
        state[rank].x_bytes = static_cast<std::size_t>(hidden) * kMaxColumns * sizeof(std::uint16_t);
        state[rank].copied = true;
    }
    // Rank 0 writes into a buffer of its own as well, so one path serves every rank.
    if (cudaSetDevice(devices[0]) != cudaSuccess) { return false; }
    void* x0 = nullptr;
    if (cudaMalloc(&x0, static_cast<std::size_t>(hidden) * kMaxColumns * sizeof(std::uint16_t)) !=
        cudaSuccess) {
        std::fprintf(stderr, "[mtp-fc] rank 0 stem buffer allocation failed\n");
        return false;
    }
    state[0].x_data = x0;
    state[0].x_bytes = static_cast<std::size_t>(hidden) * kMaxColumns * sizeof(std::uint16_t);
    (void)cudaDeviceSynchronize();
    published = true;
    published_ranks = static_cast<std::int32_t>(ranks);
    published_hidden = hidden;
    std::fprintf(stderr, "[mtp-fc] replicated the MTP input projection to %zu ranks (%.1f MB each)\n",
                 ranks, static_cast<double>(code_bytes + scale_bytes) / (1024.0 * 1024.0));
    return true;
}

} // namespace mtp_fc
} // namespace ninfer::models::qwen3_5::execution
