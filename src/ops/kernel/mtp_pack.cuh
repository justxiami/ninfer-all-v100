#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

// The packed attention-input bank's row geometry: query rows, key rows, gate rows, value rows, in
// that order. A tensor-parallel rank projects its own heads' rows of the same bank, so the map is
// the same at 1/2 and 1/4 the rows -- the shard is exactly the parent over the TP degree.
inline constexpr int kMtpAttnRows    = 14336; // tp1
inline constexpr int kMtpQRows       = 6144;
inline constexpr int kMtpKvRows      = 1024;
inline constexpr int kMtpAttnRowsTp2 = 7168; // tp2
inline constexpr int kMtpQRowsTp2    = 3072;
inline constexpr int kMtpKvRowsTp2   = 512;
inline constexpr int kMtpAttnRowsTp4 = 3584; // tp4
inline constexpr int kMtpQRowsTp4    = 1536;
inline constexpr int kMtpKvRowsTp4   = 256;

__global__ void mtp_pack_fc_input_kernel(const __nv_bfloat16* embedding_norm,
                                         const __nv_bfloat16* hidden_norm, __nv_bfloat16* out,
                                         std::int32_t rows) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) { return; }

    const int token             = static_cast<int>(blockIdx.y);
    const std::int64_t in_idx   = static_cast<std::int64_t>(token) * rows + row;
    const std::int64_t out_base = static_cast<std::int64_t>(token) * (2 * rows);
    out[out_base + row]         = embedding_norm[in_idx];
    out[out_base + rows + row]  = hidden_norm[in_idx];
}

// One row geometry per tensor-parallel degree: the packed bank is [AttnRows, tokens] and each
// rank's destination is [QRows] + [KvRows] + [QRows] + [KvRows]. Instantiating the geometry rather
// than reading it from the tensors keeps the index math in registers; the host launcher picks the
// arm from `attn_in.ne[0]`, so a bank that is not one of the three registered shards is refused
// instead of split with the wrong map.
template <int AttnRows, int QRows, int KvRows>
__global__ void mtp_split_attn_in_kernel(const __nv_bfloat16* attn_in, __nv_bfloat16* q,
                                         __nv_bfloat16* k, __nv_bfloat16* gate, __nv_bfloat16* v,
                                         std::int32_t tokens) {
    static_assert(AttnRows == 2 * QRows + 2 * KvRows,
                  "a packed attention-input bank is query, key, gate, value rows in that order");
    const std::int64_t idx = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t n   = static_cast<std::int64_t>(AttnRows) * tokens;
    if (idx >= n) { return; }

    const int row             = static_cast<int>(idx % AttnRows);
    const int token           = static_cast<int>(idx / AttnRows);
    const __nv_bfloat16 value = attn_in[idx];

    if (row < QRows) {
        q[static_cast<std::int64_t>(token) * QRows + row] = value;
        return;
    }
    if (row < QRows + KvRows) {
        const int local                                    = row - QRows;
        k[static_cast<std::int64_t>(token) * KvRows + local] = value;
        return;
    }
    if (row < QRows + KvRows + QRows) {
        const int local                                      = row - QRows - KvRows;
        gate[static_cast<std::int64_t>(token) * QRows + local] = value;
        return;
    }

    const int local = row - QRows - KvRows - QRows;
    v[static_cast<std::int64_t>(token) * KvRows + local] = value;
}

} // namespace ninfer::ops
