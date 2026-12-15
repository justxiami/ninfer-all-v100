#pragma once

// Products of INT8 codes: out[token][m] = sum_k weight[m][k] * x[token][k], where every kGroup
// inputs of a matrix row and of an activation row carry one scale.
//
// GeForce cards multiply INT8 at several times the rate at which they accumulate BF16 products in
// FP32, and a code is half the bytes. A group's integer sum is exact; its FP32 value times the two
// scales joins the row's sum.

#include "core/device_launch.h"
#include "models/dexter/kernels.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::dexter::kernels {

// 1.5 * 2^23: an integer n below 2^22 in magnitude added to its bits is the float 1.5 * 2^23 + n,
// so both conversions are one addition, at the full rate.
inline constexpr int kIntegerBits = 0x4b400000;
inline constexpr float kIntegerBase = 12582912.0f;
static_assert(kGroup * 127 * 127 < (1 << 22));

// The codes of neighbouring values, a byte each: `value` times `steps`, rounded.
template <int N>
__device__ __forceinline__ std::uint32_t to_codes(const float (&value)[N], float steps) {
    std::uint32_t codes = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        codes |= (__float_as_uint(__fmaf_rn(value[i], steps, kIntegerBase)) & 255u) << (8 * i);
    }
    return codes;
}

// What rounding `value` to whole steps left, in 1 / kFineSteps of a step.
template <int N>
__device__ __forceinline__ std::uint32_t to_fine_codes(const float (&value)[N], float steps) {
    float rest[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float whole = __fmaf_rn(value[i], steps, kIntegerBase) - kIntegerBase;
        rest[i]           = __fmaf_rn(value[i], steps, -whole);
    }
    return to_codes(rest, float(kFineSteps));
}

// Writes four neighbouring values of row `row` at column `at`, a group's 64 in the sixteen lanes
// that share lane >> 4. `stride` is a row's width, `rows` the rows of the scales.
__device__ __forceinline__ void encode_group(const Int8Rows& out, int stride, int rows, int row,
                                             int at, const float (&value)[4], int lane) {
    static_assert(kGroup == 64);
    float peak = fmaxf(fmaxf(fabsf(value[0]), fabsf(value[1])),
                       fmaxf(fabsf(value[2]), fabsf(value[3])));
#pragma unroll
    for (int step = 8; step > 0; step >>= 1) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    }
    const float steps = peak > 0 ? 127.0f / peak : 0.0f;
    ops::store_vec(out.code + std::size_t(row) * stride + at, to_codes(value, steps));
    if (row >= out.fine_from) {
        ops::store_vec(out.fine + std::size_t(row - out.fine_from) * stride + at,
                       to_fine_codes(value, steps));
    }
    if ((lane & 15) == 0) {
        out.scale[std::size_t(at / kGroup) * rows + row] = peak * (1.0f / 127.0f);
    }
}

// A block makes BM outputs of kTile tokens: warps of 32 x 32 over a ring of two stages of two
// groups. Then the threads transpose the block through the shared memory, and `output` takes each
// token's outputs four at a time, all of one token's in neighbouring lanes:
//   output(row, first, token, chunk, lane): `row` points at the token's BM values in shared memory,
//   the first of which is output `first`; the lane takes values [4 * chunk, 4 * chunk + 4) of those
//   it makes of them, one per Output::kOutputsPerValue.
// A block of fine rows runs over the matrix twice, the second time against the fine codes.
template <int M, int K, int BM, int Blocks, class Output>
__global__ void __launch_bounds__(BM * 2, Blocks)
    int8_product_kernel(Int8Rows x, Int8Matrix weight, Output output, int tokens) {
    constexpr int BN = kTile, BK = 2 * kGroup, Stages = 2, Threads = BM * 2;
    constexpr int MT = 2, NT = 4, Chunks = BK / 16, Steps = BK / 32;
    static_assert(M % BM == 0 && K % BK == 0 && BM % 64 == 0);
    static_assert(BN * BM * int(sizeof(float)) <= Stages * (BM + BN) * BK);
    extern __shared__ __align__(16) std::uint8_t shared[];
    std::uint8_t* const a_s = shared;
    std::uint8_t* const b_s = shared + Stages * BM * BK;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    // The last tokens first: their blocks may be the long ones.
    const int tile_n = tokens / BN - 1 - int(blockIdx.x) / (M / BM), tile_m = blockIdx.x % (M / BM);
    const int m0 = tile_m * BM, n0 = tile_n * BN;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
    const auto swizzled = [](int row, int chunk) { return (chunk ^ (row & 7)) * 16; };
    constexpr int tiles = K / BK;
    const bool fine     = n0 >= x.fine_from;
    const int passes    = fine ? 2 * tiles : tiles;
    const auto stage    = [&](int slot, int pass) {
        const int tile = pass < tiles ? pass : pass - tiles;
        const std::int8_t* const codes =
            pass < tiles ? x.code + std::size_t(n0) * K : x.fine + std::size_t(n0 - x.fine_from) * K;
#pragma unroll 1
        for (int i = tid; i < BM * Chunks; i += Threads) {
            const int row = i / Chunks, chunk = i - row * Chunks;
            ops::cp_async<16, ops::Cache::cg>(
                a_s + (slot * BM + row) * BK + swizzled(row, chunk),
                weight.code + std::size_t(m0 + row) * K + tile * BK + chunk * 16);
        }
#pragma unroll 1
        for (int i = tid; i < BN * Chunks; i += Threads) {
            const int row = i / Chunks, chunk = i - row * Chunks;
            ops::cp_async<16, ops::Cache::cg>(
                b_s + (slot * BN + row) * BK + swizzled(row, chunk),
                codes + std::size_t(row) * K + tile * BK + chunk * 16);
        }
    };
#pragma unroll
    for (int slot = 0; slot < Stages; ++slot) {
        stage(slot, slot);
        ops::cp_commit();
    }

    const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8, a_chunk = lane >> 4;
    const int b_row = lane & 7, b_chunk = (lane >> 3) & 1;
    float sum[MT][NT][4] = {};
    int part[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int c = 0; c < 4; ++c) { part[i][j][c] = kIntegerBits; }
        }
    }
#pragma unroll 1
    for (int pass = 0; pass < passes; ++pass) {
        const int slot = pass % Stages, tile = pass < tiles ? pass : pass - tiles;
        const float step_size = pass < tiles ? 1.0f : 1.0f / float(kFineSteps);
        float a_scale[2][MT][2];
        float2 b_scale[2][NT];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
#pragma unroll
            for (int i = 0; i < MT; ++i) {
#pragma unroll
                for (int high = 0; high < 2; ++high) {
                    const int row = m0 + wm + i * 16 + gid + high * 8;
                    a_scale[g][i][high] =
                        step_size *
                        __half2float(weight.scale[std::size_t(row) * (K / kGroup) + tile * 2 + g]);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                b_scale[g][j] = ops::load_vec<float2>(
                    x.scale + std::size_t(tile * 2 + g) * tokens + n0 + wn + j * 8 + 2 * lid);
            }
        }
        if (pass + Stages <= passes) {
            ops::cp_wait<Stages - 1>();
        } else {
            ops::cp_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (int step = 0; step < Steps; ++step) {
            unsigned a[MT][4], b[NT][2];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int row = wm + i * 16 + a_row;
                ops::ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3],
                                 ops::smem_addr(a_s + (slot * BM + row) * BK +
                                                swizzled(row, step * 2 + a_chunk)));
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int row = wn + j * 8 + b_row;
                ops::ldmatrix_x2(b[j][0], b[j][1],
                                 ops::smem_addr(b_s + (slot * BN + row) * BK +
                                                swizzled(row, step * 2 + b_chunk)));
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    ops::mma_s8(part[i][j][0], part[i][j][1], part[i][j][2], part[i][j][3], a[i][0],
                                a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
                }
            }
            if (step % (Steps / 2) != Steps / 2 - 1) { continue; }
            const int g = step / (Steps / 2);
#pragma unroll
            for (int i = 0; i < MT; ++i) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float scale =
                            a_scale[g][i][c >> 1] * (c & 1 ? b_scale[g][j].y : b_scale[g][j].x);
                        sum[i][j][c]  = __fmaf_rn(__int_as_float(part[i][j][c]) - kIntegerBase,
                                                  scale, sum[i][j][c]);
                        part[i][j][c] = kIntegerBits;
                    }
                }
            }
        }
        __syncthreads();
        if (pass + Stages < passes) {
            stage(slot, pass + Stages);
            ops::cp_commit();
        }
    }

    float* const turned = reinterpret_cast<float*>(shared);
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                turned[(wn + j * 8 + 2 * lid + (c & 1)) * BM + wm + i * 16 + (c >> 1) * 8 + gid] =
                    sum[i][j][c];
            }
        }
    }
    __syncthreads();
    constexpr int chunks = BM / Output::kOutputsPerValue / 4;
#pragma unroll
    for (int i = tid; i < BN * chunks; i += Threads) {
        const int token = i / chunks;
        output(turned + token * BM, m0, n0 + token, i - token * chunks, lane);
    }
}

template <int M, int K, int BM, int Blocks, class Output>
void int8_product(const Int8Rows& x, const Int8Matrix& weight, const Output& output, int rows,
                  cudaStream_t stream) {
    const int count      = tiled(rows);
    constexpr int shared = 2 * (BM + kTile) * 2 * kGroup;
    static_assert(shared <= 48 * 1024);
    int8_product_kernel<M, K, BM, Blocks, Output>
        <<<M / BM * (count / kTile), BM * 2, shared, stream>>>(x, weight, output, count);
}

} // namespace ninfer::models::dexter::kernels
