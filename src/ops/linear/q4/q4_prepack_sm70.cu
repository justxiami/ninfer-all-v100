// Device side of the Q4 QPN prepack: the permutation and the launcher that runs the row-split
// kernel's `Prepacked` form. See q4_prepack_sm70.h for why, and ops/linear/q8/q8_prepack_sm70.cu
// for the Q8 sibling this is modelled on.
//
// One difference from the Q8 port worth keeping in mind: a Q4 record is 32 bytes per 64-k group
// (two nibbles per byte), so a lane's group load is two uint4 and the permuted slot is 32 bytes --
// `kTileBytes = 32 rows x 32 bytes`. Nothing about the decode changes: the mainloop still XORs
// 0x88888888, turns byte j into half2(k=2j, 2j+1) through 0x64006400 and subtracts the 1032 bias,
// then feeds `volta_mma_qp_n` the same B fragments in the same order.

#include "ops/linear/q4/q4_prepack_sm70.h"

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/qtype.h"
#include "ops/common/volta_qpn_output.cuh"
#include "ops/linear/q4/q4_rowsplit_storage.cuh"
#include "ops/linear/q4/q4_volta_qpn_gemm.cuh"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ninfer::ops::detail {

#if defined(NINFER_TIER_VOLTA)

namespace {

constexpr int kQtile       = 32;                // output rows one CTA / one permuted tile owns
constexpr std::int64_t kTileBytes = 32 * Q4RowSplitStorage::kCodeBytesPerGroup; // rows x bytes

// Which Q4 shapes NINFER_Q4_PREPACK covers. The draft head is the shape that pays: 89.1 MB read once
// per draft step at t = 1. Anything else would need its own measurement, so it declines.
enum class Q4PrepackScope { Off, Head };

Q4PrepackScope q4_prepack_scope() {
    static const Q4PrepackScope scope = [] {
        const char* raw = std::getenv("NINFER_Q4_PREPACK");
        // Default on: measured -0.17 ms/round on the draft head and byte-identical (R3 W32 + verify).
        // NINFER_Q4_PREPACK=0 restores the row-split order.
        if (raw == nullptr || raw[0] == '\0') { return Q4PrepackScope::Head; }
        if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "off") == 0) { return Q4PrepackScope::Off; }
        return Q4PrepackScope::Head;
    }();
    return scope;
}

bool q4_prepack_shape_in_scope(const Weight& w) noexcept {
    if (q4_prepack_scope() == Q4PrepackScope::Off) { return false; }
    // The draft head: 131072 rows of the artifact's draft_head, tp4-sharded to 32768.
    return w.n == 32768 && w.k == 5120;
}

// One slot per (tile, group, lane): copy the lane's 32 code bytes and its scale word unchanged.
__global__ void prepack_q4_qpn_kernel(const std::uint8_t* __restrict__ input_codes,
                                      const std::uint16_t* __restrict__ input_scales,
                                      std::uint8_t* __restrict__ output_codes,
                                      std::uint16_t* __restrict__ output_scales, int n, int k) {
    const int groups = k / Q4RowSplitStorage::kGroupK;
    const std::int64_t index =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t count = static_cast<std::int64_t>(n / kQtile) * groups * kQtile;
    if (index >= count) { return; }
    const int lane  = static_cast<int>(index % kQtile);
    const int group = static_cast<int>((index / kQtile) % groups);
    const int tile  = static_cast<int>(index / (static_cast<std::int64_t>(kQtile) * groups));
    // The A-tile row this lane represents: quadpair q = (lane >> 2) & 3 owns rows q*8..q*8+7 and
    // r = (lane & 3) + ((lane & 16) ? 4 : 0) is the row inside it -- the map the kernel's epilogue
    // inverts.
    const int row = tile * kQtile + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    const auto* source = reinterpret_cast<const uint4*>(
        input_codes + static_cast<std::int64_t>(row) * groups * Q4RowSplitStorage::kCodeBytesPerGroup +
        static_cast<std::int64_t>(group) * Q4RowSplitStorage::kCodeBytesPerGroup);
    auto* destination = reinterpret_cast<uint4*>(
        output_codes + static_cast<std::int64_t>(tile * groups + group) * kTileBytes +
        static_cast<std::int64_t>(lane) * Q4RowSplitStorage::kCodeBytesPerGroup);
    destination[0] = __ldg(source);
    destination[1] = __ldg(source + 1);
    output_scales[static_cast<std::int64_t>(tile * groups + group) * kQtile + lane] =
        input_scales[static_cast<std::int64_t>(row) * groups + group];
}

} // namespace

bool q4_prepack_qpn_supported(const Weight& weight) noexcept {
    if (weight.qtype != QType::Q4_G64_FP16) { return false; }
    if (weight.qdata == nullptr || weight.scales == nullptr) { return false; }
    if (weight.layout != QuantLayout::RowSplit) { return false; }
    if (weight.scale_dtype != DType::FP16) { return false; }
    if (weight.group != Q4RowSplitStorage::kGroupK) { return false; }
    if (weight.qhigh != nullptr || weight.high_plane_bytes != 0) { return false; }
    if (weight.weight_divisors != nullptr || weight.input_columns != nullptr) { return false; }
    if (weight.n <= 0 || weight.k <= 0) { return false; }
    if (weight.n % kQtile != 0) { return false; }
    if (weight.k % Q4RowSplitStorage::kGroupK != 0) { return false; }
    if (weight.padded_shape[0] != weight.n || weight.padded_shape[1] != weight.k) { return false; }
    return q4_prepack_shape_in_scope(weight);
}

void q4_prepack_qpn_sm70(Weight& weight, cudaStream_t stream) {
    if (!q4_prepack_qpn_supported(weight)) {
        throw std::invalid_argument("Q4 QPN prepack: weight is not a packable Q4 matrix");
    }
    const std::size_t code_bytes =
        static_cast<std::size_t>(weight.n) * static_cast<std::size_t>(weight.k) / 2;
    const std::size_t scale_bytes = static_cast<std::size_t>(weight.n) *
                                    static_cast<std::size_t>(weight.k / Q4RowSplitStorage::kGroupK) *
                                    sizeof(std::uint16_t);
    DeviceBuffer scratch(code_bytes + scale_bytes);
    auto* packed_codes  = static_cast<std::uint8_t*>(scratch.p);
    auto* packed_scales = reinterpret_cast<std::uint16_t*>(packed_codes + code_bytes);
    const std::int64_t slots = static_cast<std::int64_t>(weight.n / kQtile) *
                               (weight.k / Q4RowSplitStorage::kGroupK) * kQtile;
    prepack_q4_qpn_kernel<<<static_cast<unsigned>((slots + 255) / 256), 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint16_t*>(weight.scales), packed_codes, packed_scales, weight.n,
        weight.k);
    CUDA_CHECK(cudaGetLastError());
    // Scratch copy, not an in-place permutation: threads read one row's records while others write
    // the packed stream.
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.qdata), packed_codes, code_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.scales), packed_scales, scale_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    weight.layout = QuantLayout::VoltaQpnPrepacked;
}

void q4_qpn_prepacked_project(const __nv_bfloat16* x, const Weight& weight, void* out,
                              Q4PrepackedOutput kind, std::int32_t n, std::int32_t t,
                              cudaStream_t stream) {
    if (x == nullptr || out == nullptr || n != weight.n || t < 1) {
        throw std::invalid_argument("Q4 QPN prepacked: x, out, n and t must match the weight");
    }
    if (weight.layout != QuantLayout::VoltaQpnPrepacked) {
        throw std::invalid_argument("Q4 QPN prepacked: weight is not in the prepacked layout");
    }
    const auto* codes  = static_cast<const std::uint8_t*>(weight.qdata);
    const auto* scales = static_cast<const std::uint8_t*>(weight.scales);
    const dim3 grid(static_cast<unsigned>(n / kQtile));
    constexpr int kThreads = Q4VoltaQpnSchedule::kThreads;
    constexpr int kGroupBlock = 4;
    constexpr int kPaddedGroups = 0; // taken from the weight below
    (void)kPaddedGroups;
    const std::int32_t padded_groups = weight.padded_shape[1] / Q4RowSplitStorage::kGroupK;
    const std::int32_t chunk_rows    = t > 8 ? 8 : t;
    for (std::int32_t row0 = 0; row0 < t; row0 += chunk_rows) {
        const std::int32_t remaining = t - row0;
        const std::int32_t rows      = remaining < chunk_rows ? remaining : chunk_rows;
        const auto* chunk_input =
            x + static_cast<std::int64_t>(row0) * static_cast<std::int64_t>(weight.k);
        const auto issue = [&](auto policy) {
            if (rows <= Q4VoltaQpnSchedule::kRowsPerTile) {
                q4_volta_qpn_gemm_kernel<1, kGroupBlock, decltype(policy), true>
                    <<<grid, kThreads, 0, stream>>>(codes, scales, chunk_input, n, weight.k, rows,
                                                    padded_groups, 0, policy);
            } else {
                q4_volta_qpn_gemm_kernel<2, kGroupBlock, decltype(policy), true>
                    <<<grid, kThreads, 0, stream>>>(codes, scales, chunk_input, n, weight.k, rows,
                                                    padded_groups, 0, policy);
            }
        };
        switch (kind) {
        case Q4PrepackedOutput::Bf16: {
            auto* plane = static_cast<__nv_bfloat16*>(out);
            issue(VoltaQpnBf16Output{plane + static_cast<std::int64_t>(row0) * n, n});
            break;
        }
        case Q4PrepackedOutput::Bf16Accum: {
            auto* plane = static_cast<__nv_bfloat16*>(out);
            issue(VoltaQpnBf16AccumOutput{plane + static_cast<std::int64_t>(row0) * n, n});
            break;
        }
        case Q4PrepackedOutput::Fp32: {
            auto* plane = static_cast<float*>(out);
            issue(VoltaQpnFp32Output{plane + static_cast<std::int64_t>(row0) * n, n});
            break;
        }
        case Q4PrepackedOutput::Fp32Accum: {
            auto* plane = static_cast<float*>(out);
            issue(VoltaQpnFp32AccumOutput{plane + static_cast<std::int64_t>(row0) * n, n});
            break;
        }
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

#else

bool q4_prepack_qpn_supported(const Weight&) noexcept { return false; }

void q4_prepack_qpn_sm70(Weight&, cudaStream_t) {
    throw std::runtime_error("the Q4 QPN weight prepack needs a Volta build");
}

void q4_qpn_prepacked_project(const __nv_bfloat16*, const Weight&, void*, Q4PrepackedOutput,
                              std::int32_t, std::int32_t, cudaStream_t) {
    throw std::runtime_error("the Q4 QPN prepacked route needs a Volta build");
}

#endif

} // namespace ninfer::ops::detail
