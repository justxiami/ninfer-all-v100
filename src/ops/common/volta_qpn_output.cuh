#pragma once

// Output policies of the quadpair-split-N Volta (sm_70) decode GEMMs.
//
// A QPN kernel's epilogue is the sm_70 small-T route's DestinationEpilogue applied to one
// contiguous plane: a parent row lands either rounded to BF16, added onto the BF16 residual, stored
// unrounded to the FP32 plane a tensor-parallel rank reduces, or added into that FP32 plane. These
// four policies carry the destination and its leading dimension so that epilogue is one call, and
// they reproduce sm70_epilogue.cuh's arithmetic exactly:
//
//     fp32:  at = token * leading + parent_row;  fp32[at] = accumulate ? fp32[at] + value : value;
//     bf16:  *p = accumulate ? residual_add_bf16(value, *p) : __float2bfloat16_rn(value);
//
// [port 2026-11-16] These mirror ops/linear/nvfp4/nvfp4_output.cuh's four `Nvfp4*Output` types
// one for one. They are duplicated here rather than shared because the NVFP4 set is owned by the
// NVFP4 dir and the Q8/Q4 siblings should not have to include a sibling format's header; collapsing
// the two sets into this header is a follow-up for whoever owns that file next. Behavior is
// identical -- a caller may swap one set for the other without changing a byte.
//
// `token` is the A-tile column (the token), `parent_row` the output channel: the argument order the
// NVFP4 policies use, so the four kernels' epilogue lines read the same.

#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// out[token, parent_row] = value, rounded to BF16 (the decode route's normal destination).
struct VoltaQpnBf16Output {
    __nv_bfloat16* data;
    std::int32_t leading;

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                         float value) const {
        data[static_cast<std::int64_t>(token) * leading + parent_row] =
            __float2bfloat16_rn(value);
    }
    // A grouped launch gives each part its own destination plane; the single-shape launch never
    // calls this. The store arithmetic above is unchanged either way.
    __device__ __forceinline__ void retarget(void* plane, std::int32_t n) {
        data    = static_cast<__nv_bfloat16*>(plane);
        leading = n;
    }
};

// out[token, parent_row] += value in BF16: the residual stream's `linear_add` destination.
struct VoltaQpnBf16AccumOutput {
    __nv_bfloat16* data;
    std::int32_t leading;

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                         float value) const {
        auto* p = data + static_cast<std::int64_t>(token) * leading + parent_row;
        *p      = residual_add_bf16(value, *p);
    }
    // A grouped launch gives each part its own destination plane; the single-shape launch never
    // calls this. The store arithmetic above is unchanged either way.
    __device__ __forceinline__ void retarget(void* plane, std::int32_t n) {
        data    = static_cast<__nv_bfloat16*>(plane);
        leading = n;
    }
};

// out[token, parent_row] = value, unrounded: a tensor-parallel rank's partial sum.
struct VoltaQpnFp32Output {
    float* data;
    std::int32_t leading;

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                         float value) const {
        data[static_cast<std::int64_t>(token) * leading + parent_row] = value;
    }
    // A grouped launch gives each part its own destination plane; the single-shape launch never
    // calls this. The store arithmetic above is unchanged either way.
    __device__ __forceinline__ void retarget(void* plane, std::int32_t n) {
        data    = static_cast<float*>(plane);
        leading = n;
    }
};

// out[token, parent_row] += value, unrounded: a partial sum accumulated across parents or ranks.
struct VoltaQpnFp32AccumOutput {
    float* data;
    std::int32_t leading;

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                         float value) const {
        data[static_cast<std::int64_t>(token) * leading + parent_row] += value;
    }
    // A grouped launch gives each part its own destination plane; the single-shape launch never
    // calls this. The store arithmetic above is unchanged either way.
    __device__ __forceinline__ void retarget(void* plane, std::int32_t n) {
        data    = static_cast<float*>(plane);
        leading = n;
    }
};

} // namespace ninfer::ops::detail
