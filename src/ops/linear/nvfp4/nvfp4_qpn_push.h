#pragma once

// NINFER_QPN_PUSH: the epilogue of the NVFP4 QPN decode GEMM into a tensor-parallel rank's FP32
// partial plane, which also stores that partial into the exchange's Words rows while it is being
// produced (core/tensor_parallel.h, Words). The exchange's reduce then polls data that is already
// on its card instead of waiting for the producing rank's publish event and its partial in turn,
// so the wait for the slowest rank's projection overlaps that projection's own tail.
//
// Why one word per value needs no fence and no flag: a Words row entry is
// `(epoch << 32) | float bits`, and the reduce's poll accepts a value only when the high half
// carries the exchange's epoch. Tag and value are one 8-byte, 8-byte-aligned store, so a poll that
// sees this exchange's epoch has seen this exchange's value -- the store is the publication. A
// separate flag would need a `__threadfence()` before it to promise the values behind it, and the
// producer has no block-wide barrier after its last value: the epilogue loop gives every output
// element to exactly one thread of exactly one CTA, and no CTA owns a whole row, so "last store"
// is not a thing one thread can name. The word form sidesteps that entirely.
//
// The producer's stores are pure redundancy: tensor_parallel_words_kernel stores the same words
// again, with the same bits, when the rank's reduce runs, so what this file changes is *when* a
// peer can see a value, never which value it is. That is what keeps the result bit-identical to
// the exchange without it (see docs/ninfer_tp_push_impl_2026-11-16.md).
//
// Off unless NINFER_QPN_PUSH is set; the plain `Nvfp4Fp32ContiguousOutput` is the default path and
// this policy is a separate kernel instantiation, so `=0` keeps the existing cubin and arguments.

#include "core/tensor_parallel.h"

#include <cstdint>

namespace ninfer::ops::detail {

// Bit-for-bit the store of Nvfp4Fp32ContiguousOutput (ops/linear/nvfp4/nvfp4_output.cuh), plus the
// partial's word in every row `push.rows` names.
struct Nvfp4Fp32PushOutput {
    float* data              = nullptr;
    std::int32_t rows        = 0;
    TensorParallelPushTargets push{};

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float value) const {
        const std::int64_t index = static_cast<std::int64_t>(token) * rows + parent_row;
        data[index]              = value;
        if (push.count == 0) { return; }
        // The exchange's epoch for this partial, read the way the words kernel reads it: the count
        // is the last exchange's epoch, advanced only by a words kernel that this rank's stream
        // finished before this kernel began (so every CTA of this launch reads one value).
        const std::uint32_t epoch = next_tensor_parallel_words_epoch(
            *reinterpret_cast<const volatile std::uint32_t*>(push.epoch));
        const unsigned long long word =
            (static_cast<unsigned long long>(epoch) << 32U) | __float_as_uint(value);
        const std::int64_t at = static_cast<std::int64_t>(epoch & 1U) * push.capacity + index;
        for (int i = 0; i < push.count; ++i) {
            reinterpret_cast<volatile unsigned long long*>(push.rows[i])[at] = word;
        }
    }
};

} // namespace ninfer::ops::detail
