#include "core/device.h"
#include "core/device_launch.h"
#include "ops/linear/nvfp4/nvfp4_qpn_push.h"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_launch.h"
#include "ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh"

#include <cuda_bf16.h>

namespace ninfer::ops::detail {

#if defined(NINFER_TIER_VOLTA)

namespace {
using S = Nvfp4VoltaQpnSchedule;
static_assert(kNvfp4VoltaQpnRowsPerTile == S::kRowsPerTile,
              "dispatch mirrors the tile height for host code");
} // namespace

bool nvfp4_volta_qpn_supported(std::int32_t n, std::int32_t k, std::int32_t t) noexcept {
    if (n <= 0 || t <= 0) { return false; }
    // The scale plane's BlockScaleK16M128x4 swizzle tiles on 128 output rows.
    if (n % 128 != 0) { return false; }
    // A lane consumes whole 64-k chunks (four NVFP4 groups, matching the swizzle's contiguous
    // scale-byte run), and the CTA's SPLITK warps split K by whole chunks. SPLITK=8 is the
    // production floor across every kTiles bucket (see launch_nvfp4_volta_qpn_with_output).
    if (k % S::kChunkK != 0) { return false; }
    if (k / S::kChunkK < 8) { return false; }
    // Prepacked runtime weights also use QPN2 at T=1; checkpoint-native weights keep the existing
    // SIMT decode route through the semantic-op plan.
    return t >= 1 && t <= 4 * S::kRowsPerTile;
}

void nvfp4_volta_qpn_project_direct(const __nv_bfloat16* x, const Weight& w, __nv_bfloat16* out,
                                    std::int32_t n, std::int32_t k, std::int32_t t,
                                    bool accumulate, cudaStream_t stream) {
    // The Tensor view only carries ne[0]=k / ne[1]=t for the schedule; the activation pointer is
    // passed separately so no arena or owner is involved.
    Tensor x_view(static_cast<void*>(const_cast<__nv_bfloat16*>(x)), DType::BF16, {k, t});
    const float inverse = 1.0F / w.weight_scale_divisor;
    if (accumulate) {
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, Nvfp4AccumContiguousOutput{out, n}, n,
                                               inverse, stream);
    } else {
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, Nvfp4ContiguousOutput{out, n}, n,
                                               inverse, stream);
    }
}

void nvfp4_volta_qpn_project_direct_fp32(const __nv_bfloat16* x, const Weight& w, float* out,
                                         std::int32_t n, std::int32_t k, std::int32_t t,
                                         bool accumulate, cudaStream_t stream,
                                         const TensorParallelPushTargets* push) {
    Tensor x_view(static_cast<void*>(const_cast<__nv_bfloat16*>(x)), DType::BF16, {k, t});
    const float inverse = 1.0F / w.weight_scale_divisor;
    if (accumulate) {
        // An accumulated plane is the caller's running sum, not the exchange's partial: there is
        // no value to publish, so a push target is refused rather than ignored.
        if (push != nullptr && push->count != 0) {
            throw std::invalid_argument(
                "nvfp4 qpn: an accumulated FP32 output cannot be pushed to tensor-parallel words");
        }
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, Nvfp4Fp32AccumContiguousOutput{out, n},
                                               n, inverse, stream);
    } else if (push != nullptr && push->count > 0) {
        Nvfp4Fp32PushOutput output{};
        output.data = out;
        output.rows = n;
        output.push = *push;
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, output, n, inverse, stream);
    } else {
        launch_nvfp4_volta_qpn_with_activation(x_view, w, x, Nvfp4Fp32ContiguousOutput{out, n}, n,
                                               inverse, stream);
    }
}

void launch_nvfp4_volta_qpn(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const std::int32_t n                   = out.ne[0];
    const float inverse_weight_divisor = 1.0F / w.weight_scale_divisor;
    launch_nvfp4_volta_qpn_with_output(
        x, w, Nvfp4ContiguousOutput{static_cast<__nv_bfloat16*>(out.data), n}, n,
        inverse_weight_divisor, stream);
}

void launch_nvfp4_volta_qpn_precast(const Tensor& x, const Weight& w, Tensor& out,
                                    WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t n = out.ne[0];
    launch_nvfp4_volta_qpn_with_precast_output(
        x, w, Nvfp4ContiguousOutput{static_cast<__nv_bfloat16*>(out.data), n}, n, workspace,
        stream);
}

#endif // NINFER_TIER_VOLTA

} // namespace ninfer::ops::detail
