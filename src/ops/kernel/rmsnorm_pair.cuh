#pragma once

// Two ungated RMSNorm reductions in one launch -- the MTP stem's pair of [5120, T] norms
// (embedding and hidden), which are separate tensors and separate weight vectors but the same
// geometry, the same eps and adjacent in the schedule.
//
// Why: the MTP draft step issues 26 kernels and the launch count is what the draft->verify
// boundary's push_ar spends its spin on (each launch is issued per rank, rank 0 to rank 3, so the
// skew grows with the count). Two 3.4-6.1 us norms are two of them; one launch of twice the grid
// is one.
//
// Why a copy instead of a new template parameter on the shared kernel: `rmsnorm_cta_bf16x2_kernel`
// serves every model's wide-row norm, and its instantiation set is what the launchers and the
// generated units are compiled against. This form keeps that set untouched: same block, same
// pairs-per-thread, same FixedD, same `pdl` protocol, and the body below is the shared kernel's
// body with (x, weight, out, row) selected from the block index. Every arithmetic expression, the
// block reduction, the rsqrtf and the epilogue are the ones that kernel uses, on the same per-row
// inputs, so the two outputs are bit-identical to two launches of it.
//
// A blockIdx below `rows0` owns part 0's row blockIdx; the rest own part 1's row blockIdx-rows0.

#include "ops/kernel/rmsnorm.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {

template <RmsEpilogue Epilogue, int Block, int MaxPairsPerThread, bool Prefetch, int FixedD>
__launch_bounds__(Block) __global__ void rmsnorm_cta_pair_bf16x2_kernel(
    const __nv_bfloat162* x0, const __nv_bfloat162* weight0, __nv_bfloat162* out0,
    std::int64_t rows0, const __nv_bfloat162* x1, const __nv_bfloat162* weight1,
    __nv_bfloat162* out1, std::int32_t input_d, float eps) {
    pdl::enter();
    static_assert(!rms_has_gate(Epilogue), "the pair form serves the ungated epilogues only");
    static_assert(Block % kWarpSize == 0);
    const int d = FixedD ? FixedD : input_d;

    const std::int64_t block = static_cast<std::int64_t>(blockIdx.x);
    const bool second        = block >= rows0;
    const std::int64_t row   = second ? block - rows0 : block;
    const __nv_bfloat162* x  = second ? x1 : x0;
    const __nv_bfloat162* w  = second ? weight1 : weight0;
    __nv_bfloat162* out      = second ? out1 : out0;

    const int pairs            = d / 2;
    const int pairs_per_thread = pairs / Block;
    const std::int64_t row_base = row * static_cast<std::int64_t>(pairs);
    __nv_bfloat162 values[MaxPairsPerThread];
    __nv_bfloat162 weights[MaxPairsPerThread];
    float sum = 0.0F;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        if (k < pairs_per_thread) {
            const int pair = static_cast<int>(threadIdx.x) + k * Block;
            values[k]      = x[row_base + pair];
            if constexpr (Prefetch) { weights[k] = w[pair]; }
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    __shared__ float warp_sums[Block / kWarpSize];
    __shared__ float inv_shared;
    const float block_sum = block_reduce_sum<Block>(sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(block_sum / static_cast<float>(d) + eps); }
    __syncthreads();
    const float inv = inv_shared;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        if (k < pairs_per_thread) {
            const int pair  = static_cast<int>(threadIdx.x) + k * Block;
            const float2 xf = __bfloat1622float2(values[k]);
            __nv_bfloat162 w_pair;
            if constexpr (Prefetch) {
                w_pair = weights[k];
            } else {
                w_pair = w[pair];
            }
            const float2 wf = __bfloat1622float2(w_pair);
            out[row_base + pair] =
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, 0.0F),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, 0.0F));
        }
    }
}

} // namespace ninfer::ops::detail
