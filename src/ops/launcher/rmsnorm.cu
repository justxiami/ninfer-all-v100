// ninfer::ops - RMSNorm launcher: finite semantic dispatch over general row geometries.
#include "ops/launcher/rmsnorm.h"

#include "ops/kernel/rmsnorm.cuh"
#include "ops/kernel/rmsnorm_pair.cuh"
#include "core/device_launch.h"
#include "core/pdl.cuh"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// Past this many blocks the gated epilogue gives up its hoisted loads. Below one block per SM the
// prefetch is the only source of overlap and those kernels run at 0.83x to 0.96x; above it a
// second resident block already supplies that overlap and only the register cost is left (35 -> 50
// on the warp kernel), which measures 1.02x to 1.14x. Swept over grid size on both gated shapes of
// a 170-SM part the crossing sits between 176 and 192 blocks: one block per SM, so the cutoff is
// the SM count of the current device, cached per device index because a model split over several
// GPUs launches each stage on its own device. A failed query keeps the swept part's 170.
// On the 3090 (82 SMs) the per-device cutoff measured indistinguishable from 170 at the timer's
// 1 us resolution for gated27 T=8..64.
std::int64_t rms_prefetch_blocks() noexcept {
    constexpr std::int64_t kSweptPartSms = 170;
    constexpr int kCachedDevices         = 64;
    static std::array<std::atomic<std::int32_t>, kCachedDevices> cache{};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kCachedDevices) {
        return kSweptPartSms;
    }
    const std::int32_t known =
        cache[static_cast<std::size_t>(device)].load(std::memory_order_relaxed);
    if (known > 0) { return known; }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        sms <= 0) {
        return kSweptPartSms;
    }
    cache[static_cast<std::size_t>(device)].store(static_cast<std::int32_t>(sms),
                                                  std::memory_order_relaxed);
    return sms;
}

template <RmsEpilogue Epilogue>
void launch_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor* z, Tensor& out,
                    std::int32_t d, std::int64_t rows, float eps, bool aligned2,
                    cudaStream_t stream) {
    const auto* x_bf16 = static_cast<const __nv_bfloat16*>(x.data);
    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(weight.data);
    const auto* z_bf16 = z != nullptr ? static_cast<const __nv_bfloat16*>(z->data) : nullptr;
    auto* out_bf16     = static_cast<__nv_bfloat16*>(out.data);

    // The hoisted weight and gate cost registers. Measured at 512-thread blocks, only the
    // gated epilogue loses a block per SM for them: warp 35 -> 50 and the wide row 38 -> 48, both
    // three blocks to two, while every other instantiation stays at three. So only that epilogue
    // consults the grid, and the un-prefetched instantiation is compiled only where it is reached.
    constexpr bool kGateOnGrid = rms_has_gate(Epilogue);

    if constexpr (!rms_has_gate(Epilogue)) {
        if (aligned2 && d == 5120) {
            // Fixed width removes the dynamic pair-count predicates. Ten pairs per thread
            // with hoisted gains wins the hidden-row sweep through prefill.
            CUDA_CHECK(
                pdl::launch_consumer({dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream},
                                     rmsnorm_cta_bf16x2_kernel<Epilogue, 256, 10, true, 5120>,
                                     reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                     reinterpret_cast<const __nv_bfloat162*>(w_bf16), nullptr,
                                     reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps));
            return;
        }
    }
    if constexpr (Epilogue == RmsEpilogue::Offset) {
        if (aligned2 && d == 256) {
            // One warp per row, four rows per CTA across both query and key projections.
            constexpr int block = 128;
            CUDA_CHECK(pdl::launch_consumer(
                {dim3(static_cast<unsigned>((rows + 3) / 4)), dim3(block), 0, stream},
                rmsnorm_warp_bf16x2_kernel<Epilogue, block, true, 256>,
                reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                reinterpret_cast<const __nv_bfloat162*>(w_bf16), nullptr,
                reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps));
            return;
        }
    }
    if (aligned2 && d == 128 && Epilogue == RmsEpilogue::Plain) {
        // Plain per-head D128 is latency-bound for Q32/KV8 rows. Four rows per CTA follows the
        // measured lower envelope from T=1 through the 1024-token prefill point.
        constexpr int kBlock         = 128;
        constexpr int kWarpsPerBlock = kBlock / kWarpSize;
        const auto blocks = static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        rmsnorm_d128_bf16x2_kernel<Epilogue, kBlock>
            <<<blocks, kBlock, 0, stream>>>(reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                                            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, eps);
    } else if (aligned2 && d >= 64 && d <= 256 && d % 64 == 0) {
        constexpr int kBlock         = 512;
        constexpr int kWarpsPerBlock = kBlock / kWarpSize;
        const auto blocks = static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        if constexpr (kGateOnGrid) {
            if (blocks > rms_prefetch_blocks()) {
                CUDA_CHECK(pdl::launch_consumer({dim3(blocks), dim3(kBlock), 0, stream},
                                                rmsnorm_warp_bf16x2_kernel<Epilogue, kBlock, false>,
                                                reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                                reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                                                reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                                reinterpret_cast<__nv_bfloat162*>(out_bf16), d,
                                                rows, eps));
                return;
            }
        }
        CUDA_CHECK(pdl::launch_consumer({dim3(blocks), dim3(kBlock), 0, stream},
                                        rmsnorm_warp_bf16x2_kernel<Epilogue, kBlock, true>,
                                        reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                        reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                                        reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                        reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps));
    } else if (aligned2 && d == 2048 && Epilogue == RmsEpilogue::Plain) {
        // The 512-thread CTA is faster than 128/256-thread alternatives at every measured DFlash
        // extent and reaches the same-topology payload floor at the prefill endpoint.
        rmsnorm_d2048_bf16x2_kernel<Epilogue><<<static_cast<unsigned int>(rows), 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x_bf16),
            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, eps);
    } else if (aligned2 && d >= 512 && d <= 3072 && d % 512 == 0) {
        // 30 -> 34 registers at Block=256, which is 6 blocks per SM either way under the
        // 1536-thread cap, so this route pays no occupancy for the prefetch and is not gated.
        CUDA_CHECK(
            pdl::launch_consumer({dim3(static_cast<unsigned int>(rows)), dim3(256), 0, stream},
                                 rmsnorm_cta_bf16x2_kernel<Epilogue, 256, 6, true>,
                                 reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                 reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                                 reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                 reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps));
    } else if (aligned2 && d > 3072 && d <= 8192 && d % 1024 == 0) {
        if constexpr (kGateOnGrid) {
            if (rows > rms_prefetch_blocks()) {
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned int>(rows)), dim3(512), 0, stream},
                    rmsnorm_cta_bf16x2_kernel<Epilogue, 512, 8, false>,
                    reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                    reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                    reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                    reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps));
                return;
            }
        }
        CUDA_CHECK(
            pdl::launch_consumer({dim3(static_cast<unsigned int>(rows)), dim3(512), 0, stream},
                                 rmsnorm_cta_bf16x2_kernel<Epilogue, 512, 8, true>,
                                 reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                 reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                                 reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                 reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps));
    } else {
        rmsnorm_generic_kernel<Epilogue><<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
            x_bf16, w_bf16, z_bf16, out_bf16, d, rows, eps);
    }
}

// The pair form's one covered geometry: the same instantiation the single-row launcher picks for
// d == 5120 and an ungated epilogue (256 threads, ten pairs per thread, hoisted gains, fixed width),
// one CTA per row over both parts.
template <RmsEpilogue Epilogue>
void launch_rmsnorm_pair5120(const Tensor& x0, const Tensor& weight0, Tensor& out0,
                             const Tensor& x1, const Tensor& weight1, Tensor& out1,
                             std::int64_t rows0, std::int32_t d, float eps, cudaStream_t stream) {
    static_assert(!rms_has_gate(Epilogue), "only the ungated epilogues reach the pair form");
    constexpr int kBlock = 256;
    const dim3 grid(static_cast<unsigned>(rows0 + out1.numel() / d));
    CUDA_CHECK(pdl::launch_consumer(
        {grid, dim3(kBlock), 0, stream},
        rmsnorm_cta_pair_bf16x2_kernel<Epilogue, kBlock, 10, true, 5120>,
        reinterpret_cast<const __nv_bfloat162*>(x0.data),
        reinterpret_cast<const __nv_bfloat162*>(weight0.data),
        reinterpret_cast<__nv_bfloat162*>(out0.data), rows0,
        reinterpret_cast<const __nv_bfloat162*>(x1.data),
        reinterpret_cast<const __nv_bfloat162*>(weight1.data),
        reinterpret_cast<__nv_bfloat162*>(out1.data), d, eps));
}

} // namespace

void rmsnorm_pair_launch(const Tensor& x0, const Tensor& weight0, Tensor& out0, const Tensor& x1,
                         const Tensor& weight1, Tensor& out1, float eps, bool unit_offset,
                         cudaStream_t stream) {
    const std::int32_t d = x0.ne[0];
    const bool pair = d > 0 && d == x1.ne[0] && weight0.ne[0] == d && weight1.ne[0] == d &&
                      out0.ne[0] == d && out1.ne[0] == d && d == 5120;
    const auto aligned2 = [](const void* p) {
        return (reinterpret_cast<std::uintptr_t>(p) & (alignof(__nv_bfloat162) - 1)) == 0;
    };
    if (!pair || !aligned2(x0.data) || !aligned2(x1.data) || !aligned2(weight0.data) ||
        !aligned2(weight1.data) || !aligned2(out0.data) || !aligned2(out1.data)) {
        // Any geometry this form does not cover takes the two calls it would have taken.
        rmsnorm_launch(x0, weight0, eps, unit_offset, nullptr, false, out0, stream);
        rmsnorm_launch(x1, weight1, eps, unit_offset, nullptr, false, out1, stream);
        return;
    }
    const std::int64_t rows0 = out0.numel() / d;
    const std::int64_t rows1 = out1.numel() / d;
    if (rows0 <= 0 || rows1 <= 0 || rows0 + rows1 > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm pair: row count exceeds CUDA grid limit");
    }
    // The instantiation the single-row launcher picks for d == 5120 and an ungated epilogue:
    // 256 threads, ten pairs per thread, hoisted gains, fixed width (launch_rmsnorm_pair5120).
    (void)rows1;
    if (unit_offset) {
        launch_rmsnorm_pair5120<RmsEpilogue::Offset>(x0, weight0, out0, x1, weight1, out1, rows0, d,
                                                    eps, stream);
    } else {
        launch_rmsnorm_pair5120<RmsEpilogue::Plain>(x0, weight0, out0, x1, weight1, out1, rows0, d,
                                                    eps, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                    const Tensor* z, bool sigmoid_gate, Tensor& out, cudaStream_t stream) {
    const std::int32_t d = x.ne[0];
    if (d <= 0) { throw std::invalid_argument("rmsnorm: ne[0] must be positive"); }
    const std::int64_t rows = out.numel() / d;
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }

    const auto x_addr = reinterpret_cast<std::uintptr_t>(x.data);
    const auto w_addr = reinterpret_cast<std::uintptr_t>(weight.data);
    const auto z_addr = z != nullptr ? reinterpret_cast<std::uintptr_t>(z->data) : 0;
    const auto o_addr = reinterpret_cast<std::uintptr_t>(out.data);
    const bool aligned2 =
        ((x_addr | w_addr | z_addr | o_addr) & (alignof(__nv_bfloat162) - 1)) == 0;

    if (z != nullptr && sigmoid_gate) {
        launch_rmsnorm<RmsEpilogue::GatedSigmoid>(x, weight, z, out, d, rows, eps, aligned2,
                                                  stream);
    } else if (z != nullptr) {
        launch_rmsnorm<RmsEpilogue::Gated>(x, weight, z, out, d, rows, eps, aligned2, stream);
    } else if (unit_offset) {
        launch_rmsnorm<RmsEpilogue::Offset>(x, weight, nullptr, out, d, rows, eps, aligned2,
                                            stream);
    } else {
        launch_rmsnorm<RmsEpilogue::Plain>(x, weight, nullptr, out, d, rows, eps, aligned2, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
