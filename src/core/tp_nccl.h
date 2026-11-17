#pragma once

// A 4-rank NCCL communicator group for the tensor-parallel reduce (NINFER_TP_NCCL=1), and the thin
// all-reduce wrapper the exchange calls.
//
// WHY THIS EXISTS. The exchange's own protocol (core/tensor_parallel.h) records a publish event on
// every rank's stream and makes every rank's reduce wait on the three peers' events. That is legal
// and cheap to measure in a captured graph, but when the decode step is launched eagerly the same
// waits cost a cross-device event round trip on every exchange, and the reduce can only be issued
// once the host has wired all four events -- the measured "QPN -> TP reduce" gap of 21-72 us.
// NCCL keeps the rendezvous inside its own kernel: the host launches ncclAllReduce on the
// producer's stream immediately after the producer, and the kernel waits for its peers itself.
// Nothing here is needed for correctness of the exchange; the branch is an experiment, and every
// failure falls back to the protocol above.
//
// This header never includes nccl.h: that happens in tp_nccl.cu alone, so a build without NCCL
// (NINFER_HAVE_NCCL is not defined at configure time) compiles the inline stubs below and links.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

// The build defines it to 1 when CMake found NCCL and compiled src/core/tp_nccl.cu.
#ifndef NINFER_HAVE_NCCL
#define NINFER_HAVE_NCCL 0
#endif

namespace ninfer {

// Whether NINFER_TP_NCCL asks for the NCCL reduce path: unset, empty or "0" means no, anything else
// means yes. Read when an exchange is built, so a missing environment variable keeps the exchange's
// own protocol.
[[nodiscard]] inline bool tp_nccl_enabled() noexcept {
    const char* value = std::getenv("NINFER_TP_NCCL");
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

// Whether NINFER_TP_NCCL_HEAD asks for the NCCL head gather: the divided vocabulary head's rows
// are gathered with the group's collective instead of the head link's host staging. Unset, empty
// or "0" means no, which is the default; every failure falls back to the staged path.
[[nodiscard]] inline bool tp_nccl_head_enabled() noexcept {
    const char* value = std::getenv("NINFER_TP_NCCL_HEAD");
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

// One sentence for the startup log: why the NCCL path cannot run, or "" where it can.
[[nodiscard]] inline std::string tp_nccl_build_note() {
#if NINFER_HAVE_NCCL
    return {};
#else
    return "NCCL was not found at configure time (this build has no NCCL reduce)";
#endif
}

#if NINFER_HAVE_NCCL

// One communicator per rank over `devices`, every rank on its own device. The constructor
// initialises the comms (ncclCommInitAll, which is the supported single-process form), then warms
// the collective at a few message sizes from one host thread per rank: the first collective's
// channel handshake is a host rendezvous, and a single thread issuing ranks 0..N-1 blocks forever
// (the same trap fork's src/core/tp_comm.cu documents for its warmup). Each size is
// verified -- the ranks all-reduce ones, and every rank must read back the rank count -- because a
// cold size class was once seen to return a partial reduction, and a silent wrong sum would be far
// more expensive than a startup failure.
//
// Throws std::runtime_error with NCCL's own message where initialisation, warmup or verification
// fails; the caller reports it and keeps its own protocol.
class NcclGroup {
public:
    // `warm_bytes` is the largest partial the caller will hand this group, and the size of the
    // per-rank warmup buffer (a few MiB at most; smaller sizes are covered explicitly).
    NcclGroup(std::vector<int> devices, std::size_t warm_bytes);
    ~NcclGroup();

    NcclGroup(const NcclGroup&)            = delete;
    NcclGroup& operator=(const NcclGroup&) = delete;
    NcclGroup(NcclGroup&&)                 = delete;
    NcclGroup& operator=(NcclGroup&&)      = delete;

    [[nodiscard]] std::size_t ranks() const noexcept;
    // The opaque `ncclComm_t` of `rank`; null past the end.
    [[nodiscard]] void* comm(std::size_t rank) const noexcept;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// recv = sum over ranks of send, `values` FP32 values, on `stream`. Returns false and fills `error`
// where the launch failed; the caller reports it once and falls back to its own reduce.
[[nodiscard]] bool tp_nccl_all_reduce(void* comm, const void* send, void* recv, std::int64_t values,
                                      cudaStream_t stream, std::string* error);

// recv holds every rank's `send` in rank order: `elements` values of `element_bytes` each (2 or 4)
// per rank, and `recv` must hold ranks * elements values on every rank, which is why the head
// gather passes a scratch buffer on the ranks that do not read the result. Rank-major
// concatenation of equal shares, so one column of a [rows, columns] share lands as one contiguous
// run -- exactly the layout a head's logits column has. Returns false and fills `error` where the
// launch failed; the caller falls back to its own exchange.
[[nodiscard]] bool tp_nccl_all_gather(void* comm, const void* send, void* recv,
                                      std::int64_t elements, std::size_t element_bytes,
                                      cudaStream_t stream, std::string* error);

#else // !NINFER_HAVE_NCCL

// Inline stubs for a build without NCCL: no translation unit implements these, so nothing links
// NCCL and the exchange never takes the branch.
class NcclGroup {
public:
    NcclGroup(std::vector<int>, std::size_t) {
        throw std::runtime_error("NCCL is not linked into this build");
    }
    ~NcclGroup() = default;
    [[nodiscard]] std::size_t ranks() const noexcept { return 0; }
    [[nodiscard]] void* comm(std::size_t) const noexcept { return nullptr; }
};

[[nodiscard]] inline bool tp_nccl_all_reduce(void*, const void*, void*, std::int64_t,
                                             cudaStream_t, std::string* error) {
    if (error != nullptr) { *error = "NCCL is not linked into this build"; }
    return false;
}

[[nodiscard]] inline bool tp_nccl_all_gather(void*, const void*, void*, std::int64_t, std::size_t,
                                             cudaStream_t, std::string* error) {
    if (error != nullptr) { *error = "NCCL is not linked into this build"; }
    return false;
}

#endif // NINFER_HAVE_NCCL

} // namespace ninfer
