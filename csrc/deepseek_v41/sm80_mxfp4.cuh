// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace vllm::dsv41 {
struct alignas(8) Pair {
  uint32_t lo, hi;
};

__device__ __forceinline__ uint32_t pair_bits(uint32_t x) {
  x = (x & 255u) * 0x1001u;
  return ((x << 12) & 0x80008000u) | ((x << 6) & 0x01c001c0u);
}

__device__ __forceinline__ uint32_t product2(uint32_t x, uint32_t y) {
  uint32_t out;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;"
      : "=r"(out)
      : "r"(x), "r"(y), "r"(0x80008000u));
  return out;
}

// Normalize the embedded E2M1 nibbles before applying the UE8M0 exponent.
// The first multiply consumes BF16 subnormals.
__device__ __forceinline__ uint32_t unpack(uint32_t pair, uint32_t scale) {
  return product2(product2(pair_bits(pair), 0x7e807e80u), scale);
}
}  // namespace vllm::dsv41
