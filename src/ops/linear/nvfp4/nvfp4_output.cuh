#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// PairedProjection's epilogue: both parents' FP32 accumulators reach one store, so SwiGLU happens
// in FP32 with a single BF16 round -- the arithmetic of ops/kernel/silu_and_mul.cuh's
// silu_and_mul_fp32_kernel, with the gate plane read folded into the store.
struct Nvfp4PairedSwiGluOutput {
    __nv_bfloat16* out;
    std::int32_t rows;

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token, float gate,
                                          float up) const {
        out[static_cast<std::int64_t>(token) * rows + parent_row] =
            __float2bfloat16_rn(silu(gate) * up);
    }
};

// apply_scaled follows the contract in ops/linear/common/epilogue.cuh.
struct Nvfp4IdentityEpilogue {
    __device__ __forceinline__ float apply(std::int32_t, std::int32_t, float value) const {
        return value;
    }

    __device__ __forceinline__ float apply_scaled(std::int32_t, std::int32_t, float value,
                                                  float scale) const {
        return value * scale;
    }
};

struct Nvfp4ContiguousOutput {
    __nv_bfloat16* data;
    std::int32_t rows;

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float value) const {
        data[static_cast<std::int64_t>(token) * rows + parent_row] = __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ void store_vector(std::int32_t parent_row, std::int32_t token,
                                                 uint4 values) const {
        auto* destination = data + static_cast<std::int64_t>(token) * rows + parent_row;
        store_vec(destination, values);
    }
};


// [port 2026-11-16] Straight-through FP32 store, for the tensor-parallel partial-sum plane: the
// caller reduces these across ranks afterwards, so no BF16 round happens here.
struct Nvfp4Fp32ContiguousOutput {
    float* data;
    std::int32_t rows;

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float value) const {
        data[static_cast<std::int64_t>(token) * rows + parent_row] = value;
    }
};


// [port 2026-11-16] Residual forms: the sm70 small-T route's DestinationEpilogue adds with
// residual_add_bf16 (or += on the FP32 plane), so these mirror it bit for bit.
struct Nvfp4AccumContiguousOutput {
    __nv_bfloat16* data;
    std::int32_t rows;

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float value) const {
        auto* p = data + static_cast<std::int64_t>(token) * rows + parent_row;
        *p      = residual_add_bf16(value, *p);
    }
};

struct Nvfp4Fp32AccumContiguousOutput {
    float* data;
    std::int32_t rows;

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float value) const {
        data[static_cast<std::int64_t>(token) * rows + parent_row] += value;
    }
};

} // namespace ninfer::ops::detail
