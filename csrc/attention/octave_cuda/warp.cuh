// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// CUDA port of the warp helpers of csrc/attention/octave_attn.cu:
// __shfl_xor -> __shfl_xor_sync, explicit round-to-nearest ops (see
// store.cu); moved out of
// the store so the decode kernel uses the same rotation.
//
// One warp owns one 256-dim vector, each lane DPL = 8 consecutive dims.

#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "format.cuh"

namespace octave {

constexpr int DPL = D / 32;  // dims per lane when a warp owns one slot

template <typename T>
__device__ __forceinline__ float to_f(T x) {
  return (float)x;
}
template <>
__device__ __forceinline__ float to_f<half>(half x) {
  return __half2float(x);
}
template <>
__device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

__device__ __forceinline__ uint16_t f_to_half_bits(float x) {
  return __half_as_ushort(__float2half_rn(x));
}

template <int MASK>
__device__ __forceinline__ float xor_sum(float v) {
#pragma unroll
  for (int m = 1; m <= MASK; m <<= 1)
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
template <int MASK>
__device__ __forceinline__ float xor_max(float v) {
#pragma unroll
  for (int m = 1; m <= MASK; m <<= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
template <int MASK>
__device__ __forceinline__ uint32_t xor_or(uint32_t v) {
#pragma unroll
  for (int m = 1; m <= MASK; m <<= 1) v |= __shfl_xor_sync(0xffffffffu, v, m);
  return v;
}

// Walsh-Hadamard butterflies over DPL consecutive dims per lane (h = 1, 2, 4),
// then across lanes with xor distance 1..LANE_MASK (h = 8, 16, ...): the same
// stage order and the same a + b / a - b as reference fwht_blocks.
// Unnormalized.
template <int LANE_MASK>
__device__ __forceinline__ void fwht_warp(float (&x)[DPL], int lane) {
#pragma unroll
  for (int h = 1; h < DPL; h <<= 1) {
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
      if ((i & h) == 0) {
        const float a = x[i], b = x[i + h];
        x[i] = __fadd_rn(a, b);
        x[i + h] = __fsub_rn(a, b);
      }
    }
  }
#pragma unroll
  for (int m = 1; m <= LANE_MASK; m <<= 1) {
    const bool hi = lane & m;
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, x[i], m);
      x[i] = hi ? __fsub_rn(o, x[i]) : __fadd_rn(x[i], o);
    }
  }
}

__device__ __forceinline__ float sign_of(const int* bits, int i) {
  return ((bits[i >> 5] >> (i & 31)) & 1) ? -1.0f : 1.0f;
}

// Sign flips + orthonormal WHT over blocks of 64 (K block layout) or over all
// 256 dims (compact K, V). 1/sqrt(block) is a power of two: exact.
template <int LANE_MASK>
__device__ __forceinline__ void rotate(float (&x)[DPL], int lane,
                                       const int* signs) {
#pragma unroll
  for (int i = 0; i < DPL; ++i)
    x[i] = __fmul_rn(x[i], sign_of(signs, lane * DPL + i));
  fwht_warp<LANE_MASK>(x, lane);
  constexpr float norm = LANE_MASK == 4 ? 0.125f : 0.0625f;
#pragma unroll
  for (int i = 0; i < DPL; ++i) x[i] = __fmul_rn(x[i], norm);
}

}  // namespace octave
