#include "ops/linear/nvfp4/nvfp4_prepack_sm70.h"

#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_launch.h"

#include "core/qtype.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

#if defined(NINFER_TIER_VOLTA)

namespace {

__device__ __forceinline__ std::uint8_t native_nibble(const std::uint8_t* row, int k) {
    const std::uint8_t byte = row[k >> 1];
    return (k & 1) == 0 ? byte & 0x0fu : byte >> 4;
}

// One thread per (32-row tile, k/16 group, lane), writing the group's 8 bytes for the row the QPN
// kernel's lane reads and the group's scale byte at the group's packed place. The nibble order puts
// the shift decoder's structural (i, i+4) pairs at adjacent k, which is what removes the activation
// PRMTs from the prepacked main loop.
__global__ void prepack_qpn_kernel(const std::uint8_t* __restrict__ input_codes,
                                   const std::uint8_t* __restrict__ input_scales,
                                   std::uint8_t* __restrict__ output_codes,
                                   std::uint8_t* __restrict__ output_scales, int n, int k) {
    const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int groups         = k / 16;
    const std::int64_t count = static_cast<std::int64_t>(n / 32) * groups * 32;
    if (index >= count) { return; }

    const int lane  = static_cast<int>(index % 32);
    const int group = static_cast<int>((index / 32) % groups);
    const int tile  = static_cast<int>(index / (static_cast<std::int64_t>(groups) * 32));
    const int row   = tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    const std::uint8_t* source_row = input_codes + static_cast<std::int64_t>(row) * (k / 2);
    constexpr int order[16] = {0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15};
    std::uint8_t* destination = output_codes + index * 8;
#pragma unroll
    for (int byte = 0; byte < 8; ++byte) {
        const int low_k  = group * 16 + order[2 * byte];
        const int high_k = group * 16 + order[2 * byte + 1];
        destination[byte] = static_cast<std::uint8_t>(native_nibble(source_row, low_k) |
                                                      (native_nibble(source_row, high_k) << 4));
    }

    // BlockScaleK16M128x4 groups four 16-k groups in a 64-k chunk: a chunk's four scale bytes sit at
    // (m_tile, chunk, row_mod32, row_quartile, group_in_chunk) and the packed form stores one byte
    // per (tile, group, lane) in index order.
    const int scale_tile      = group / 4;
    const int scale_lane      = group & 3;
    const int row_inner       = row & 127;
    const int scales_per_m128 = k / 64;
    const std::int64_t scale_offset =
        static_cast<std::int64_t>((row / 128) * scales_per_m128 + scale_tile) * 512 +
        (row_inner & 31) * 16 + (row_inner >> 5) * 4 + scale_lane;
    output_scales[index] = input_scales[scale_offset];
}

} // namespace

bool nvfp4_prepack_qpn_supported(const Weight& weight) noexcept {
    // n % 32 / k % 64 is what the transform needs; the QPN schedule's own shape gate (n % 128, whole
    // 64-k chunk count) is required too, because the packed bytes have exactly one reader.
    return weight.qtype == QType::NVFP4 && weight.layout == QuantLayout::BlockScaleK16M128x4 &&
           weight.qdata != nullptr && weight.scales != nullptr &&
           nvfp4_volta_qpn_supported(weight.n, weight.k, kNvfp4VoltaQpnMaxTokens);
}

void nvfp4_prepack_qpn_sm70(Weight& weight, cudaStream_t stream) {
    const Nvfp4WeightGeometry geometry = validate_nvfp4_weight(weight, "NVFP4 QPN prepack");
    if (!nvfp4_prepack_qpn_supported(weight)) {
        throw std::invalid_argument("NVFP4 QPN prepack: weight is not a packable NVFP4 matrix");
    }
    DeviceBuffer scratch(static_cast<std::size_t>(geometry.code_plane_bytes +
                                                  geometry.scale_plane_bytes));
    auto* packed_codes  = static_cast<std::uint8_t*>(scratch.p);
    auto* packed_scales = packed_codes + geometry.code_plane_bytes;
    const std::int64_t tuples = static_cast<std::int64_t>(weight.n / 32) * (weight.k / 16) * 32;
    prepack_qpn_kernel<<<static_cast<int>((tuples + 255) / 256), 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales), packed_codes, packed_scales, weight.n,
        weight.k);
    CUDA_CHECK(cudaGetLastError());
    // A scratch copy, not an in-place permutation: the transform reads one row's bytes while other
    // threads write the packed stream, so overlapped in-place reads would see half-written data.
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.qdata), packed_codes,
                               static_cast<std::size_t>(geometry.code_plane_bytes),
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.scales), packed_scales,
                               static_cast<std::size_t>(geometry.scale_plane_bytes),
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    weight.layout = QuantLayout::VoltaQpnPrepacked;
}

#else

bool nvfp4_prepack_qpn_supported(const Weight&) noexcept { return false; }

void nvfp4_prepack_qpn_sm70(Weight&, cudaStream_t) {
    throw std::runtime_error("the QPN weight prepack needs a Volta build");
}

#endif

} // namespace ninfer::ops::detail
