// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Exact radix top-k over one row of fp32 scores, used by the GPU recovery
// (fp8_recovery_kernel) and by selector rows whose pivot bin overflows the tie
// buffer, plus the recovery's scratch-slot semaphore.
#pragma once

#include "device_utils.cuh"
#include <cstdint>

namespace fused_mqa_topk::device::litetopk_recovery {

struct alignas(16) Scratch {
  uint32_t hist[256];
  uint64_t prefix;
  uint32_t rank, written;
};

// A slot can only be owned by a resident CTA, so waiting CTAs cannot prevent
// its owner from finishing. The bitset is zero again when the grid completes.
FMT_DEVICE uint32_t acquire_slot(uint32_t* state, uint32_t slots) {
  const uint32_t allowed = slots == 32 ? 0xffffffffu : (1u << slots) - 1u;
  for (;;) {
    const uint32_t observed = atomicCAS(state, 0u, 0u);
    const uint32_t available = allowed & ~observed;
    if (available) {
      const uint32_t slot = __ffs(available) - 1;
      if (atomicCAS(state, observed, observed | (1u << slot)) == observed)
        return slot;
    }
    __nanosleep(256);
  }
}

FMT_DEVICE void release_slot(uint32_t* state, uint32_t slot) {
  atomicAnd(state, ~(1u << slot));
}

FMT_DEVICE uint32_t ordered_key(float value) {
  uint32_t bits = __float_as_uint(value);
  const uint32_t magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) return 0;  // NaNs rank below finite values.
  if (magnitude == 0) bits = 0;           // Both signed zeros are the same tie.
  return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

FMT_DEVICE uint32_t reserve_warp(uint32_t mask, uint32_t* counter) {
  const uint32_t lane = threadIdx.x & 31u;
  uint32_t base = 0;
  if (lane == 0 && mask) base = atomicAdd(counter, __popc(mask));
  base = __shfl_sync(0xffffffffu, base, 0);
  return base + __popc(mask & ((1u << lane) - 1u));
}

// All threads participate. Only a 256-bin histogram is needed, irrespective of
// row length or tie population. `Caller` gives each calling kernel its own
// copy: kernels of one translation unit sharing this __noinline__ callee get
// different SASS.
template <typename Caller>
__device__ __noinline__ void exact_topk(const float* scores,
                                        const int32_t* indices, uint32_t n,
                                        uint32_t topk, int32_t* out,
                                        Scratch& scratch) {
  const uint32_t tx = threadIdx.x;
  if (n <= topk) {
    for (uint32_t i = tx; i < topk; i += blockDim.x)
      out[i] = i < n ? (indices ? __ldcg(indices + i) : int32_t(i)) : -1;
    __syncthreads();
    return;
  }
  // Rank by fp32 score, then by the original key, independent of the order
  // in which the producer appended candidates. Key indices fit in 20 bits.
  const auto index = [&](uint32_t i) {
    return indices ? __ldcg(indices + i) : int32_t(i);
  };
  const auto key = [&](uint32_t i) {
    return (uint64_t{ordered_key(__ldcg(scores + i))} << 24) |
           (0xffffffu - static_cast<uint32_t>(index(i)));
  };
  if (tx == 0) {
    scratch.prefix = 0;
    scratch.rank = topk;
    scratch.written = 0;
  }
  for (int shift = 48; shift >= 0; shift -= 8) {
    if (tx < 256) scratch.hist[tx] = 0;
    __syncthreads();
    const uint64_t prefix = scratch.prefix;
    for (uint32_t base = 0; base < n; base += blockDim.x) {
      const uint32_t i = base + tx;
      const uint64_t part = i < n ? key(i) >> shift : 0;
      const bool active = i < n && (part >> 8) == prefix;
      const uint32_t voters = __ballot_sync(0xffffffffu, active);
      if (active) {
        const uint32_t bin = part & 255u;
        const uint32_t peers = __match_any_sync(voters, bin);
        if ((tx & 31u) == uint32_t(__ffs(peers) - 1))
          atomicAdd(scratch.hist + bin, __popc(peers));
      }
    }
    __syncthreads();
    if (tx == 0) {
      uint32_t rank = scratch.rank;
      for (int bin = 255; bin >= 0; --bin) {
        if (rank <= scratch.hist[bin]) {
          scratch.prefix = (prefix << 8) | bin;
          scratch.rank = rank;
          break;
        }
        rank -= scratch.hist[bin];
      }
    }
    __syncthreads();
  }
  for (uint32_t base = 0; base < n; base += blockDim.x) {
    const uint32_t i = base + tx;
    const bool take = i < n && key(i) >= scratch.prefix;
    const uint32_t slot =
        reserve_warp(__ballot_sync(0xffffffffu, take), &scratch.written);
    if (take) out[slot] = index(i);
  }
  __syncthreads();
}

}  // namespace fused_mqa_topk::device::litetopk_recovery
