#pragma once

// NINFER_MTP_STEM_STREAMS: the MTP stem's fan-out to the peer ranks runs on one side stream per peer.
//
// The stem packs `fc_in` [2*hidden, T] BF16 (102 KB at the verify width) on rank 0 and hands it to
// every rank on its `runtime.forward` link before the ranks' fc slices start. `StageLink` stages a
// cross-device copy through host memory -- `LinkTransport` is StagedHost or Local only, and its
// direct-peer alternative is impossible here because `cudaMemcpyPeerAsync` cannot be captured while
// this fan-out runs inside the captured decode round (all 5,778 of the 51,200-byte copies in the
// g21 trace are graph nodes) -- so each peer costs a D2H and an H2D, and three of them queue on
// rank 0's one stream: measured 55-70 us per draft step.
//
// These are 51-102 KB copies, i.e. latency, not bandwidth, so the fix is concurrency: one
// non-blocking stream per peer, each forked from the caller's stream with an event, as the CUDA
// multi-stream capture rules require (`cudaStreamCaptureModeThreadLocal`, so a side stream that is
// not forked from the capturing stream would be left out of the graph and its copies would never
// replay). `fanout` records the fork, issues the link's own send on the side stream, and records a
// join event; `join` makes the caller's stream wait on those. Nothing about the payload, the slot
// ring or the receiver changes -- the receiver already waits on the `filled` events the send
// records, which are stream-agnostic -- so the bytes moved are the bytes moved before.
//
// Not joining inside `fanout` is deliberate: rank 0's own slice GEMM should run beside the copies.
// The join lands before the stem's workspace is released, which is the only lifetime the payload
// needs (the send's own `wait_drained` covers the slot ring).
//
// Knob off, no tensor-parallel runtime, no side streams created (they must be made outside any
// capture, which is why program_impl.cpp makes them at startup), or any CUDA call failing, and the
// caller keeps its serial loop.

#include "core/device.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ninfer::models::qwen3_5::execution {
namespace mtp_stem_streams {

inline constexpr std::size_t kMaxPeers = kMaxRanks - 1;

inline bool requested() {
    static const bool on = [] {
        const char* raw = std::getenv("NINFER_MTP_STEM_STREAMS");
        return raw != nullptr && raw[0] != '\0' && std::strcmp(raw, "0") != 0 &&
               std::strcmp(raw, "off") != 0;
    }();
    return on;
}

struct State {
    std::array<cudaStream_t, kMaxPeers> aux{};
    std::array<cudaEvent_t, kMaxPeers> fork{};
    std::array<cudaEvent_t, kMaxPeers> join{};
    std::size_t count = 0;
    std::size_t issued = 0; // peers `fanout` handed a send on this call
};

inline State& state() {
    static State value{};
    return value;
}

inline bool active() { return requested() && state().count != 0; }
inline std::size_t peers() { return state().count; }

// Create the side streams once, on rank 0's device, outside any capture (program_impl.cpp calls
// this where the forward links are built). Idempotent; a failure leaves the serial loop in place.
inline bool create(int device, std::size_t peers) {
    if (!requested() || peers == 0 || peers > kMaxPeers || state().count != 0) {
        return state().count >= peers && peers != 0;
    }
    DeviceBinding binding(device);
    State& slot = state();
    for (std::size_t i = 0; i < peers; ++i) {
        if (cudaStreamCreateWithFlags(&slot.aux[i], cudaStreamNonBlocking) != cudaSuccess) {
            std::fprintf(stderr, "[mtp-stem] side stream %zu creation failed; serial fan-out kept\n",
                         i);
            return false;
        }
        if (cudaEventCreateWithFlags(&slot.fork[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&slot.join[i], cudaEventDisableTiming) != cudaSuccess) {
            std::fprintf(stderr, "[mtp-stem] side stream %zu events failed; serial fan-out kept\n",
                         i);
            return false;
        }
    }
    slot.count = peers;
    std::fprintf(stderr, "[mtp-stem] %zu side streams for the MTP stem fan-out\n", peers);
    return true;
}

// Hand `payload` to peers 1..ranks-1 on the side streams. False when the caller should fall back to
// its serial loop (knob off, streams missing, fewer peers than ranks, or a CUDA call failed).
template <class Links>
inline bool fanout(Links& links, std::size_t ranks, const void* payload, std::size_t bytes,
                   std::size_t slot, cudaStream_t stream) {
    if (!active() || ranks < 2 || ranks - 1 > state().count) { return false; }
    State& s = state();
    s.issued = 0;
    for (std::size_t rank = 1; rank < ranks; ++rank) {
        const std::size_t i = rank - 1;
        bool ok = cudaEventRecord(s.fork[i], stream) == cudaSuccess &&
                  cudaStreamWaitEvent(s.aux[i], s.fork[i], 0) == cudaSuccess;
        if (ok) {
            links[rank - 1].send(payload, bytes, slot, s.aux[i]);
            ok = cudaEventRecord(s.join[i], s.aux[i]) == cudaSuccess;
        }
        if (!ok) {
            // Peers already issued keep their side stream -- sending them again would race the slot
            // ring -- and the rest go out on the caller's own stream, as before.
            std::fprintf(stderr, "[mtp-stem] side stream %zu failed; the rest go out serially\n", i);
            for (std::size_t rest = rank; rest < ranks; ++rest) {
                links[rest - 1].send(payload, bytes, slot, stream);
            }
            return true;
        }
        ++s.issued;
    }
    return true;
}

// Make the caller's stream wait for the copies `fanout` issued. Called before the payload's
// workspace is released, not before rank 0's own GEMM.
inline bool join(cudaStream_t stream) {
    if (!active() || state().issued == 0) { return false; }
    State& s = state();
    for (std::size_t i = 0; i < s.issued; ++i) {
        if (cudaStreamWaitEvent(stream, s.join[i], 0) != cudaSuccess) { return false; }
    }
    s.issued = 0;
    return true;
}

} // namespace mtp_stem_streams
} // namespace ninfer::models::qwen3_5::execution
