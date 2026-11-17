// Device side of the Q8 QPN prepack: the permutation, the coalesced decode GEMM that reads it, and
// the chunking launcher. See q8_prepack_sm70.h for why this exists and what it is allowed to touch.
//
// Ported from the local V100 fork's w8_prepack_sm70.cu (w8_prepack_qpn_sm70 / prepack_w8_qpn_kernel,
// and w8_qpn_prepacked_kernel) with three deliberate differences:
//
//   1. The destination is an output policy (ops/common/volta_qpn_output.cuh) instead of a bare
//      `__nv_bfloat16*` + out_ld, so this route covers the FP32 planes the vocabulary head writes
//      here as well as the BF16 ones. The store arithmetic is the policy's, i.e. the same four
//      cases the row-split QPN route already distinguishes.
//   2. The fork's private FP16 activation image is not ported: it needs a workspace the Q8/Q4 entry
//      point does not carry, and the coalescing above is what the speedup is made of. The BF16
//      activation is converted per use exactly as q8_volta_qpn_gemm.cuh does, so the two routes
//      feed the tensor cores the same half2 values.
//   3. The prepacked MTP-only GEMV forms (w8_qpn_mtp_gemv_kernel, w8_qpn_simt_kernel) are not
//      ported: they reduce k with a different number of warps, i.e. they change the FP32 summation
//      association, and this port is gated on being bit-identical. Only the split-4 kernel the
//      vocabulary shard uses -- the same four contiguous group ranges, summed in the same order as
//      q8_volta_qpn_gemm.cuh's epilogue -- is instantiated.
//
// Bits-in, bits-out. The permutation only moves whole records: a lane's 8 code bytes and its scale
// word are copied unchanged, and the prepacked kernel reads, decodes, multiplies and reduces exactly
// the values the row-split kernel reads for the same (row, k). The four k partitions are the same
// four contiguous group ranges, and the epilogue adds them in the same w = 0,1,2,3 order.

#include "ops/linear/q8/q8_prepack_sm70.h"

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/qtype.h"
#include "ops/common/math.cuh"
#include "ops/common/volta_mma.cuh"
#include "ops/common/volta_qpn_output.cuh"
#include "ops/linear/q8/q8_rowsplit_storage.cuh"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ninfer::ops::detail {

#if defined(NINFER_TIER_VOLTA)

namespace {

constexpr int kQtile = 32; // output columns one CTA owns (32 rows of the weight plane)
constexpr int kSplit = 4;  // warps, i.e. the four contiguous k partitions of the reduction

// Which Q8 shapes NINFER_Q8_PREPACK covers. `head` is the fork's proven scope: the TP4 vocabulary
// shard. `mtp` adds the MTP module's projections; the fork marks that scope wrong for its own
// launcher (its MTP prefill widths reach an MMA route that reads the row-split order) but this
// launcher tiles the token axis and serves every width, so the switch is kept for measurement.
enum class Q8PrepackScope { Off, Head, Mtp };

Q8PrepackScope q8_prepack_scope() {
    static const Q8PrepackScope scope = [] {
        const char* raw = std::getenv("NINFER_Q8_PREPACK");
        // Default: the full measured scope (vocabulary shard + MTP projections), which is
        // -0.24 + -0.31 ms/round and byte-identical (R3 W4/W7 + verify_numerics).
        if (raw == nullptr || raw[0] == '\0') { return Q8PrepackScope::Mtp; }
        if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "off") == 0) {
            return Q8PrepackScope::Off;
        }
        if (std::strcmp(raw, "mtp") == 0 || std::strcmp(raw, "all") == 0) {
            return Q8PrepackScope::Mtp;
        }
        return Q8PrepackScope::Head;
    }();
    return scope;
}

bool q8_prepack_shape_in_scope(const Weight& w) noexcept {
    const Q8PrepackScope scope = q8_prepack_scope();
    if (scope == Q8PrepackScope::Off) { return false; }
    // The vocabulary shard: 248320 rows of the artifact's head, TP4-sharded to 62080.
    if (w.n == 62080 && w.k == 5120) { return true; }
    if (scope != Q8PrepackScope::Mtp) { return false; }
    // The MTP module's Q8 projections (artifact sizes / TP4): input_projection [5120, 10240] is
    // replicated rather than k-sharded here, the four attention-input shards share k=5120, and the
    // o/down row-parallel projections take their sharded k.
    return (w.n == 5120 && (w.k == 10240 || w.k == 1536 || w.k == 4352)) ||
           (w.n == 1536 && w.k == 5120) || (w.n == 256 && w.k == 5120) ||
           (w.n == 4352 && w.k == 5120);
}

// A lane's eight-code record and its per-group scale, copied unchanged into QPN lane order.
//
// The destination stream is [tile][slice][lane]: tile = 32 weight rows, slice = one eight-k record
// of a row, lane = the row's position inside the quadpair A-tile map. Consecutive lanes therefore
// read consecutive records, which is the whole point -- a warp's load becomes one 256-byte line
// group instead of 32 distinct cache lines. Scales are stored [tile][group][lane] so the kernel's
// scale read is coalesced the same way.
__global__ void prepack_q8_qpn_kernel(const std::uint8_t* __restrict__ input_codes,
                                      const std::uint16_t* __restrict__ input_scales,
                                      std::uint8_t* __restrict__ output_codes,
                                      std::uint16_t* __restrict__ output_scales, int n, int k) {
    const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t count = static_cast<std::int64_t>(n) * (k / 8);
    if (index >= count) { return; }
    const int lane  = static_cast<int>(index % 32);
    const int slice = static_cast<int>((index / 32) % (k / 8));
    const int tile  = static_cast<int>(index / (static_cast<std::int64_t>(k / 8) * 32));
    // The A-tile row this lane represents: quadpair q = (lane >> 2) & 3 owns rows q*8..q*8+7, and
    // r = (lane & 3) + ((lane & 16) ? 4 : 0) is the row inside it -- the same map the kernel's
    // epilogue inverts.
    const int row = tile * kQtile + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
    reinterpret_cast<uint2*>(output_codes)[index] =
        reinterpret_cast<const uint2*>(input_codes)[static_cast<std::int64_t>(row) * (k / 8) + slice];
    if ((slice & 3) == 0) {
        output_scales[(static_cast<std::int64_t>(tile) * (k / 32) + slice / 4) * kQtile + lane] =
            input_scales[static_cast<std::int64_t>(row) * (k / 32) + slice / 4];
    }
}

// One CTA owns 32 weight rows and one 8-token A tile; `kSplit` warps split the k groups into four
// contiguous ranges. Grid = n / 32, block = kSplit * 32.
template <class OutputPolicy>
__global__ __launch_bounds__(kSplit * 32, 32 / kSplit) void q8_qpn_prepacked_kernel(
    const std::uint8_t* __restrict__ codes, const std::uint16_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, int n, int k, int t, OutputPolicy output,
    // NINFER_MTP_FC_KSHARD: `k` is the *plane's* contracted axis, so every row pitch and the scale
    // plane's base stay its; `k_begin`/`k_end` bound the group range this launch contracts and
    // `x_k` is the activation's own row stride. All default to the whole axis, which is the
    // previous addressing exactly.
    int k_begin = 0, int k_end = 0, int x_k = 0) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) != 0 ? 4 : 0);
    const int groups   = k / Q8RowSplitStorage::kGroupK;   // the plane's, for every pitch below
    const int slice_be = k_begin / Q8RowSplitStorage::kGroupK;
    const int slice_en = (k_end > 0 ? k_end : k) / Q8RowSplitStorage::kGroupK;
    const int count    = slice_en - slice_be;
    const int first    = slice_be + warp * (count / kSplit);
    const int end      = warp == kSplit - 1 ? slice_en : first + count / kSplit;
    const std::int64_t x_stride = x_k > 0 ? x_k : static_cast<std::int64_t>(k);
    const std::int64_t scale_base =
        static_cast<std::int64_t>(blockIdx.x) * groups * kQtile + lane;

    __shared__ float sums[kSplit][8 * kQtile];
    float c[8] = {};
    const half2 bias = __half2half2(__ushort_as_half(0x6480)); // 1152.0

    for (int group = first; group < end; ++group) {
        const half2 scale = __half2half2(__ushort_as_half(scales[scale_base + group * kQtile]));
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            // Eight code bytes = eight adjacent k, one coalesced uint2 per lane.
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(codes) +
                                    (static_cast<std::int64_t>(blockIdx.x) * (k / 8) + group * 4 +
                                     sub) *
                                            32 +
                                        lane);
            const unsigned words[2] = {raw.x ^ 0x80808080U, raw.y ^ 0x80808080U};
            half2 b[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned bits =
                    __byte_perm(words[j / 2], 0x64646464U, (j & 1) ? 0x4342U : 0x4140U);
                b[j] = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&bits), bias), scale);
            }
            half2 a[4];
            if (r < t) {
                const uint4 raw_x = *reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(r) * x_stride + group * 32 + sub * 8);
                const auto* value = reinterpret_cast<const __nv_bfloat16*>(&raw_x);
                half sequential[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sequential[j] = __float2half(__bfloat162float(value[j]));
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    a[j] = *reinterpret_cast<const half2*>(sequential + 2 * j);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) { a[j] = __half2half2(__ushort_as_half(0)); }
            }
            const auto* A = reinterpret_cast<const unsigned*>(a);
            const auto* B = reinterpret_cast<const unsigned*>(b);
            volta_mma_qp_n(c, A[0], A[1], B[0], B[1]); // k slice 0
            volta_mma_qp_n(c, A[2], A[3], B[2], B[3]); // k slice 1
        }
    }

    // C map, the same one q8_volta_qpn_gemm.cuh inverts: register i of lane L holds
    //   A row  (i & 2) | ((L & 16) ? 4 : 0) | (L & 1)
    //   B col  (i & 1) | (((L >> 1) & 1) << 1) | ((i >> 2) << 2)   -- quadpair-local, + qp * 8
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = (i & 2) + ((lane & 16) != 0 ? 4 : 0) + (lane & 1);
        const int col = (i & 1) + (((lane >> 1) & 1) << 1) + ((i >> 2) << 2);
        sums[warp][row * kQtile + qp * 8 + col] = c[i];
    }
    __syncthreads(); // the only barrier: the cross-warp K reduce

    for (int index = static_cast<int>(threadIdx.x); index < 8 * kQtile; index += kSplit * 32) {
        const int row = index / kQtile;
        const int col = static_cast<int>(blockIdx.x) * kQtile + index % kQtile;
        if (row < t && col < n) {
            float sum = 0.0F;
#pragma unroll
            for (int w = 0; w < kSplit; ++w) { sum += sums[w][index]; }
            // The group scale was folded into B before the mma, so the epilogue's arithmetic is the
            // destination's alone -- the same contract q8_volta_qpn_gemm.cuh's epilogue has.
            output.store(col, row, sum);
        }
    }
}

} // namespace

bool q8_prepack_qpn_supported(const Weight& weight) noexcept {
    if (weight.qtype != QType::Q8_G32_FP16) { return false; }
    if (weight.qdata == nullptr || weight.scales == nullptr) { return false; }
    if (weight.layout != QuantLayout::RowSplit) { return false; }
    if (weight.scale_dtype != DType::FP16) { return false; }
    if (weight.group != Q8RowSplitStorage::kGroupK) { return false; }
    if (weight.weight_divisors != nullptr || weight.input_columns != nullptr) { return false; }
    if (weight.n <= 0 || weight.k <= 0) { return false; }
    // The kernel owns a 32-row tile and whole 32-k groups, and reads the plane as row-major: a
    // padded row pitch or a panelled row split is not its addressing.
    if (weight.n % kQtile != 0) { return false; }
    if (weight.k % Q8RowSplitStorage::kGroupK != 0) { return false; }
    if (weight.padded_shape[0] != weight.n || weight.padded_shape[1] != weight.k) { return false; }
    return q8_prepack_shape_in_scope(weight);
}

void q8_prepack_qpn_sm70(Weight& weight, cudaStream_t stream) {
    if (!q8_prepack_qpn_supported(weight)) {
        throw std::invalid_argument("Q8 QPN prepack: weight is not a packable Q8 matrix");
    }
    const std::size_t code_bytes  = static_cast<std::size_t>(weight.n) * weight.k;
    const std::size_t scale_bytes = code_bytes / Q8RowSplitStorage::kGroupK * sizeof(std::uint16_t);
    DeviceBuffer scratch(code_bytes + scale_bytes);
    auto* packed_codes  = static_cast<std::uint8_t*>(scratch.p);
    auto* packed_scales = reinterpret_cast<std::uint16_t*>(packed_codes + code_bytes);
    const std::int64_t tuples = static_cast<std::int64_t>(code_bytes) / 8;
    prepack_q8_qpn_kernel<<<static_cast<unsigned>((tuples + 255) / 256), 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint16_t*>(weight.scales), packed_codes, packed_scales, weight.n,
        weight.k);
    CUDA_CHECK(cudaGetLastError());
    // A scratch copy rather than an in-place permutation: threads read one row's records while
    // others write the packed stream, so an overlapped in-place read would see half-written bytes.
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.qdata), packed_codes, code_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(weight.scales), packed_scales, scale_bytes,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    weight.layout = QuantLayout::VoltaQpnPrepacked;
}

void q8_qpn_prepacked_project_k_shard(const __nv_bfloat16* x, const Weight& weight, float* out,
                                      std::int32_t n, std::int32_t t, std::int32_t k_begin,
                                      std::int32_t k_end, std::int32_t x_k, cudaStream_t stream) {
    if (x == nullptr || out == nullptr || n != weight.n || t < 1) {
        throw std::invalid_argument("Q8 QPN prepacked k-slice: x, out, n and t must match the weight");
    }
    if (weight.layout != QuantLayout::VoltaQpnPrepacked) {
        throw std::invalid_argument("Q8 QPN prepacked k-slice: weight is not in the prepacked layout");
    }
    constexpr std::int32_t kGroup = Q8RowSplitStorage::kGroupK;
    if (n % kQtile != 0 || weight.k % kGroup != 0 || k_begin < 0 || k_begin % kGroup != 0 ||
        k_end > weight.k || k_end <= k_begin || x_k < k_end) {
        throw std::invalid_argument("Q8 QPN prepacked k-slice: the slice does not tile the axis");
    }
    const auto* codes  = static_cast<const std::uint8_t*>(weight.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(weight.scales);
    const dim3 grid(static_cast<unsigned>(n / kQtile));
    constexpr int kThreads = kSplit * 32;
    const std::int32_t chunk_rows = t > 8 ? 8 : t;
    for (std::int32_t row0 = 0; row0 < t; row0 += chunk_rows) {
        const std::int32_t remaining = t - row0;
        const std::int32_t rows      = remaining < chunk_rows ? remaining : chunk_rows;
        const auto* chunk_input =
            x + static_cast<std::int64_t>(row0) * static_cast<std::int64_t>(x_k);
        q8_qpn_prepacked_kernel<VoltaQpnFp32Output>
            <<<grid, kThreads, 0, stream>>>(codes, scales, chunk_input, n, weight.k, rows,
                                            VoltaQpnFp32Output{
                                                out + static_cast<std::int64_t>(row0) * n, n},
                                            k_begin, k_end, x_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void q8_qpn_prepacked_project(const __nv_bfloat16* x, const Weight& weight, void* out,
                              Q8PrepackedOutput kind, std::int32_t n, std::int32_t t,
                              cudaStream_t stream) {
    if (x == nullptr || out == nullptr || n != weight.n || t < 1) {
        throw std::invalid_argument("Q8 QPN prepacked: x, out, n and t must match the weight");
    }
    if (weight.layout != QuantLayout::VoltaQpnPrepacked) {
        throw std::invalid_argument("Q8 QPN prepacked: weight is not in the prepacked layout");
    }
    if (n % kQtile != 0 || weight.k % Q8RowSplitStorage::kGroupK != 0) {
        throw std::invalid_argument("Q8 QPN prepacked: unsupported plane geometry");
    }
    const auto* codes  = static_cast<const std::uint8_t*>(weight.qdata);
    const auto* scales = static_cast<const std::uint16_t*>(weight.scales);
    const dim3 grid(static_cast<unsigned>(n / kQtile));
    constexpr int kThreads = kSplit * 32;
    // The kernel owns one 8-token A tile, so a wider call runs as consecutive chunks. Each chunk is
    // the same per-row dot product over the whole k, so the values -- and their order -- are the
    // ones the row-split route produces for those tokens.
    const std::int32_t chunk_rows = t > 8 ? 8 : t;
    for (std::int32_t row0 = 0; row0 < t; row0 += chunk_rows) {
        const std::int32_t remaining = t - row0;
        const std::int32_t rows      = remaining < chunk_rows ? remaining : chunk_rows;
        const auto* chunk_input =
            x + static_cast<std::int64_t>(row0) * static_cast<std::int64_t>(weight.k);
        switch (kind) {
        case Q8PrepackedOutput::Bf16: {
            auto* plane = static_cast<__nv_bfloat16*>(out);
            q8_qpn_prepacked_kernel<VoltaQpnBf16Output>
                <<<grid, kThreads, 0, stream>>>(codes, scales, chunk_input, n, weight.k, rows,
                                                VoltaQpnBf16Output{
                                                    plane + static_cast<std::int64_t>(row0) * n,
                                                    n});
            break;
        }
        case Q8PrepackedOutput::Bf16Accum: {
            auto* plane = static_cast<__nv_bfloat16*>(out);
            q8_qpn_prepacked_kernel<VoltaQpnBf16AccumOutput>
                <<<grid, kThreads, 0, stream>>>(codes, scales, chunk_input, n, weight.k, rows,
                                                VoltaQpnBf16AccumOutput{
                                                    plane + static_cast<std::int64_t>(row0) * n,
                                                    n});
            break;
        }
        case Q8PrepackedOutput::Fp32: {
            auto* plane = static_cast<float*>(out);
            q8_qpn_prepacked_kernel<VoltaQpnFp32Output>
                <<<grid, kThreads, 0, stream>>>(codes, scales, chunk_input, n, weight.k, rows,
                                                VoltaQpnFp32Output{
                                                    plane + static_cast<std::int64_t>(row0) * n,
                                                    n});
            break;
        }
        case Q8PrepackedOutput::Fp32Accum: {
            auto* plane = static_cast<float*>(out);
            q8_qpn_prepacked_kernel<VoltaQpnFp32AccumOutput>
                <<<grid, kThreads, 0, stream>>>(codes, scales, chunk_input, n, weight.k, rows,
                                                VoltaQpnFp32AccumOutput{
                                                    plane + static_cast<std::int64_t>(row0) * n,
                                                    n});
            break;
        }
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

#else

bool q8_prepack_qpn_supported(const Weight&) noexcept { return false; }

void q8_prepack_qpn_sm70(Weight&, cudaStream_t) {
    throw std::runtime_error("the Q8 QPN weight prepack needs a Volta build");
}

void q8_qpn_prepacked_project(const __nv_bfloat16*, const Weight&, void*, Q8PrepackedOutput,
                              std::int32_t, std::int32_t, cudaStream_t) {
    throw std::runtime_error("the Q8 QPN prepacked route needs a Volta build");
}

#endif

} // namespace ninfer::ops::detail
