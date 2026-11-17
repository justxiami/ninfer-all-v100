// Implements core/tp_nccl.h. The only translation unit that includes nccl.h: the exchange reaches
// the collective through the declarations in the header, so a NCCL change is a change here.
//
// The initialisation follows the pattern fork's src/core/tp_comm.cu runs on these four V100s:
// ncclCommInitAll (the supported single-process form -- ncclGetUniqueId + ncclCommInitRank issued
// from one thread deadlocks on the first collective's host rendezvous), then the first collective
// from one host thread per rank. Every size the decode step will hand NCCL is warmed and verified,
// because a cold size class was once measured to return a partial reduction; a wrong sum here would
// be a silent numerics bug, so the constructor refuses to come up instead.

#include "core/tp_nccl.h"

#if NINFER_HAVE_NCCL

#include <nccl.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace ninfer {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

void check_nccl(ncclResult_t status, const char* what) {
    if (status != ncclSuccess) {
        fail(std::string("tensor-parallel NCCL: ") + what + ": " + ncclGetErrorString(status));
    }
}

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        fail(std::string("tensor-parallel NCCL: ") + what + ": " + cudaGetErrorName(status));
    }
}

// Restores the calling thread's current device on scope exit. NCCL and cudaMalloc must run with
// their own rank's device current, and leaving the last rank current would make every later launch
// on rank 0's stream fail with cudaErrorInvalidResourceHandle (the trap fork's tp_comm.cu records).
class CurrentDeviceRestore {
public:
    CurrentDeviceRestore() : ok_(cudaGetDevice(&previous_) == cudaSuccess) {}
    ~CurrentDeviceRestore() {
        if (ok_) { (void)cudaSetDevice(previous_); }
    }
    CurrentDeviceRestore(const CurrentDeviceRestore&)            = delete;
    CurrentDeviceRestore& operator=(const CurrentDeviceRestore&) = delete;

private:
    int previous_ = 0;
    bool ok_      = false;
};

// The sizes the warmup walks, ascending and de-duplicated, none above `limit`. They straddle the
// algorithm/size classes NCCL switches on, and 20 KiB (5120 FP32 values) is the decode partial.
std::vector<std::size_t> warm_sizes(std::size_t limit) {
    constexpr std::size_t kSizes[] = {4U << 10U, 20U << 10U, 64U << 10U, 256U << 10U, 1U << 20U};
    std::vector<std::size_t> sizes;
    for (const std::size_t size : kSizes) {
        if (size < limit) { sizes.push_back(size); }
    }
    sizes.push_back(limit);
    return sizes;
}

} // namespace

struct NcclGroup::Impl {
    std::vector<ncclComm_t> comms;
    std::vector<int> devices;
    // Destroying the comms here covers the constructor's failure paths as well: the group is the
    // only owner and a teardown failure is reported, never thrown.
    ~Impl() {
        for (ncclComm_t& comm : comms) {
            if (comm != nullptr) {
                const ncclResult_t status = ncclCommDestroy(comm);
                if (status != ncclSuccess) {
                    std::fprintf(stderr, "tensor-parallel NCCL: ncclCommDestroy: %s\n",
                                 ncclGetErrorString(status));
                }
                comm = nullptr;
            }
        }
    }
};

NcclGroup::NcclGroup(std::vector<int> devices, std::size_t warm_bytes)
    : impl_(std::make_unique<Impl>()) {
    if (devices.size() < 2) { fail("a NCCL group needs at least two ranks"); }
    for (std::size_t a = 0; a < devices.size(); ++a) {
        for (std::size_t b = a + 1; b < devices.size(); ++b) {
            if (devices[a] == devices[b]) {
                fail("two NCCL ranks name one device (" + std::to_string(devices[a]) + ")");
            }
        }
    }
    if (warm_bytes < sizeof(float) || warm_bytes % sizeof(float) != 0) {
        fail("the NCCL warmup size is not a positive number of FP32 values");
    }
    impl_->devices = std::move(devices);
    const int ranks = static_cast<int>(impl_->devices.size());
    impl_->comms.assign(static_cast<std::size_t>(ranks), nullptr);
    check_nccl(ncclCommInitAll(impl_->comms.data(), ranks, impl_->devices.data()),
               "ncclCommInitAll");

    const CurrentDeviceRestore restore_device;
    std::vector<cudaStream_t> streams(static_cast<std::size_t>(ranks), nullptr);
    std::vector<void*> buffers(static_cast<std::size_t>(ranks), nullptr);
    try {
        for (int r = 0; r < ranks; ++r) {
            check_cuda(cudaSetDevice(impl_->devices[static_cast<std::size_t>(r)]),
                       "cudaSetDevice (NCCL warmup)");
            check_cuda(cudaStreamCreateWithFlags(&streams[static_cast<std::size_t>(r)],
                                                 cudaStreamNonBlocking),
                       "NCCL warmup stream");
            check_cuda(cudaMalloc(&buffers[static_cast<std::size_t>(r)], warm_bytes),
                       "NCCL warmup cudaMalloc");
        }
        const std::size_t values = warm_bytes / sizeof(float);
        std::vector<float> ones(values, 1.0F);
        std::vector<float> readback(values, 0.0F);
        std::vector<std::string> errors(static_cast<std::size_t>(ranks));
        for (const std::size_t size : warm_sizes(warm_bytes)) {
            for (int r = 0; r < ranks; ++r) {
                const auto slot = static_cast<std::size_t>(r);
                check_cuda(cudaSetDevice(impl_->devices[slot]), "cudaSetDevice (NCCL warmup fill)");
                check_cuda(cudaMemcpyAsync(buffers[slot], ones.data(), size,
                                           cudaMemcpyHostToDevice, streams[slot]),
                           "NCCL warmup fill");
                check_cuda(cudaStreamSynchronize(streams[slot]), "NCCL warmup fill sync");
            }
            // The first collective of a communicator is a host rendezvous: one thread per rank
            // issues it at the same time.
            std::vector<std::thread> threads;
            threads.reserve(static_cast<std::size_t>(ranks));
            for (int r = 0; r < ranks; ++r) {
                threads.emplace_back([&, r] {
                    const auto slot = static_cast<std::size_t>(r);
                    std::string& error = errors[slot];
                    if (cudaSetDevice(impl_->devices[slot]) != cudaSuccess) {
                        error = "cudaSetDevice (NCCL warmup thread)";
                        return;
                    }
                    const ncclResult_t status =
                        ncclAllReduce(buffers[slot], buffers[slot], size / sizeof(float), ncclFloat,
                                      ncclSum, impl_->comms[slot], streams[slot]);
                    if (status != ncclSuccess) {
                        error = std::string("NCCL warmup allreduce: ") + ncclGetErrorString(status);
                        return;
                    }
                    if (cudaStreamSynchronize(streams[slot]) != cudaSuccess) {
                        error = "NCCL warmup synchronize";
                        return;
                    }
                    if (cudaMemcpy(readback.data(), buffers[slot], size, cudaMemcpyDeviceToHost) !=
                        cudaSuccess) {
                        error = "NCCL warmup readback";
                        return;
                    }
                    for (std::size_t i = 0; i < size / sizeof(float); ++i) {
                        if (readback[i] != static_cast<float>(ranks)) {
                            error = "NCCL warmup allreduce of " + std::to_string(size) +
                                    " bytes returned " + std::to_string(readback[i]) +
                                    " at element " + std::to_string(i) + ", expected " +
                                    std::to_string(ranks);
                            return;
                        }
                    }
                });
            }
            for (std::thread& thread : threads) { thread.join(); }
            for (int r = 0; r < ranks; ++r) {
                if (!errors[static_cast<std::size_t>(r)].empty()) {
                    fail("rank " + std::to_string(r) + ": " +
                         errors[static_cast<std::size_t>(r)]);
                }
            }
        }
    } catch (...) {
        for (int r = 0; r < ranks; ++r) {
            const auto slot = static_cast<std::size_t>(r);
            (void)cudaSetDevice(impl_->devices[slot]);
            if (buffers[slot] != nullptr) { (void)cudaFree(buffers[slot]); }
            if (streams[slot] != nullptr) { (void)cudaStreamDestroy(streams[slot]); }
        }
        throw;
    }
    for (int r = 0; r < ranks; ++r) {
        const auto slot = static_cast<std::size_t>(r);
        check_cuda(cudaSetDevice(impl_->devices[slot]), "cudaSetDevice (NCCL warmup free)");
        check_cuda(cudaFree(buffers[slot]), "NCCL warmup cudaFree");
        check_cuda(cudaStreamDestroy(streams[slot]), "NCCL warmup stream destroy");
    }
}

NcclGroup::~NcclGroup() = default;

std::size_t NcclGroup::ranks() const noexcept { return impl_->devices.size(); }

void* NcclGroup::comm(std::size_t rank) const noexcept {
    if (rank >= impl_->comms.size()) { return nullptr; }
    return static_cast<void*>(impl_->comms[rank]);
}

bool tp_nccl_all_reduce(void* comm, const void* send, void* recv, std::int64_t values,
                        cudaStream_t stream, std::string* error) {
    if (comm == nullptr) {
        if (error != nullptr) { *error = "the NCCL group has no communicator for this rank"; }
        return false;
    }
    if (values <= 0) {
        if (error != nullptr) { *error = "a NCCL all-reduce needs a positive number of values"; }
        return false;
    }
    const ncclResult_t status =
        ncclAllReduce(send, recv, static_cast<std::size_t>(values), ncclFloat, ncclSum,
                      static_cast<ncclComm_t>(comm), stream);
    if (status != ncclSuccess) {
        if (error != nullptr) {
            *error = std::string("ncclAllReduce: ") + ncclGetErrorString(status);
        }
        return false;
    }
    return true;
}

bool tp_nccl_all_gather(void* comm, const void* send, void* recv, std::int64_t elements,
                        std::size_t element_bytes, cudaStream_t stream, std::string* error) {
    if (comm == nullptr) {
        if (error != nullptr) { *error = "the NCCL group has no communicator for this rank"; }
        return false;
    }
    if (elements <= 0 || recv == nullptr) {
        if (error != nullptr) { *error = "a NCCL all-gather needs values and a receive buffer"; }
        return false;
    }
    // A head's logits are FP32 where the head writes them unrounded and BF16 otherwise; nothing
    // else reaches this wrapper, and a wrong width would gather the wrong bytes.
    ncclDataType_t type = ncclFloat;
    if (element_bytes == sizeof(float)) {
        type = ncclFloat;
    } else if (element_bytes == sizeof(std::uint16_t)) {
        type = ncclBfloat16;
    } else {
        if (error != nullptr) { *error = "a NCCL all-gather needs 2- or 4-byte values"; }
        return false;
    }
    const ncclResult_t status =
        ncclAllGather(send, recv, static_cast<std::size_t>(elements), type,
                      static_cast<ncclComm_t>(comm), stream);
    if (status != ncclSuccess) {
        if (error != nullptr) {
            *error = std::string("ncclAllGather: ") + ncclGetErrorString(status);
        }
        return false;
    }
    return true;
}

} // namespace ninfer

#endif // NINFER_HAVE_NCCL
