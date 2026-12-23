// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "geometry.hip"

namespace octave_rdna4::geometry {
namespace {
namespace d128 {

using Layout = Format<false, 4, 128>;

constexpr int Head = Layout::D;
constexpr int Heads = 32;
constexpr float Log2e = 1.4426950408889634f;
constexpr float ProbabilityScale = 16384.f;

__device__ __forceinline__ float other_half(float x) {
  return __uint_as_float(
      __builtin_amdgcn_permlanex16(__float_as_uint(x), __float_as_uint(x),
                                   0x76543210u, 0xfedcba98u, true, false));
}

// Each wave owns 16 query/head rows and their 128 output channels. Put
// keys on the first WMMA's rows so the 8 probabilities in each lane go
// straight into the second WMMA. Only the two halves of a wave reduce.
struct Wave {
  H8 query[8];
  F8 accum[8] = {};
  float max_score = -INFINITY, mass = 0.f;

  template <int Tiles, bool Packed>
  __device__ __forceinline__ void step(const H8* data, int start, int first,
                                       int last, float log_scale) {
    const int lane = threadIdx.x % 32, col = lane % 16, half = lane / 16;
    F8 score[Tiles] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
      for (int j = 0; j < Tiles; ++j) {
        const int index =
            Packed ? col * 16 + ((2 * i + half) ^ col) : i * 32 + lane;
        H8 key = data[j * 512 + index];
        score[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
            key, query[i], score[j]);
      }
    }
    accumulate<Tiles, Packed>(data + 256, score, start, first, last, log_scale);
  }

  template <int Tiles, bool Packed>
  __device__ __forceinline__ void accumulate(const H8* values,
                                             F8 (&score)[Tiles], int start,
                                             int first, int last,
                                             float log_scale) {
    const int lane = threadIdx.x % 32, col = lane % 16, half = lane / 16;
    if (start < first || start + Tiles * 16 > last) {
#pragma unroll
      for (int j = 0; j < Tiles; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int k = start + j * 16 + half * 8 + e;
          if (k < first || k >= last) score[j][e] = -INFINITY;
        }
      }
    }
    float m = -INFINITY;
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
#pragma unroll
      for (int e = 0; e < 8; ++e) m = fmaxf(m, score[j][e]);
    }
    m = fmaxf(m, other_half(m)) * log_scale;
    // Allow a probability up to two before rescaling the accumulator.
    // The exact power of two preserves small probabilities in FP16.
    bool update = m > max_score + 1.f;
    float alpha = 1.f;
    if (__builtin_amdgcn_ballot_w32(update)) {
      float next = update ? m : max_score;
      alpha =
          __builtin_amdgcn_exp2f(max_score - (next == -INFINITY ? 0.f : next));
      max_score = next;
#pragma unroll
      for (int i = 0; i < 8; ++i) accum[i] *= alpha;
    }
    H8 prob[Tiles];
    float pm = 0.f;
    const float safe_max = max_score == -INFINITY ? 0.f : max_score;
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
      F8 p;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        p[e] = __builtin_amdgcn_exp2f(fmaf(score[j][e], log_scale, -safe_max));
        pm += p[e];
      }
      prob[j] = __builtin_convertvector(p * ProbabilityScale, H8);
    }
    mass = fmaf(mass, alpha, pm + other_half(pm));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int x = 2 * i + col / 8;
      const int index =
          Packed ? x * 16 + ((col % 8 + 8 * half) ^ x) : i * 32 + lane;
#pragma unroll
      for (int j = 0; j < Tiles; ++j) {
        H8 v = values[j * 512 + index];
        accum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v, prob[j],
                                                                    accum[i]);
      }
    }
  }

  template <bool Split>
  __device__ __forceinline__ void write(float* dst) const {
    const int half = threadIdx.x % 32 / 16;
    const float norm = (1.f / ProbabilityScale) * (Split ? 1.f : 1.f / mass);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      F8 value = accum[i] * norm;
      __builtin_memcpy(dst + 16 * i + 8 * half, &value, sizeof(value));
    }
    if constexpr (Split) {
      if (!half) {
        dst[Head] = max_score / Log2e;
        dst[Head + 1] = mass;
        // Propagate an invalid split even when another split has valid mass.
        if (!__builtin_isfinite(mass)) {
          dst[0] = __builtin_nanf("");
          dst[Head] = 0.f;
          dst[Head + 1] = 1.f;
        }
      }
    }
  }
};

template <class T>
__device__ __forceinline__ bool rotate(float (&v)[4], Activation query, int row,
                                       const uint32_t* signs_ptr, float scale) {
  int lane = threadIdx.x % 32;
  load<Layout, T>(v, query, row / Heads, row % Heads, lane);
  bool safe = true;
#pragma unroll
  for (int i = 0; i < 4; ++i) safe &= fabsf(v[i]) <= 65504.f;
  signs<Layout>(v, signs_ptr, lane);
  transform<Layout, false>(v, lane);
#pragma unroll
  for (int i = 0; i < 4; ++i) safe &= fabsf(v[i]) * scale <= 2.f;
  return __all(safe);
}

__device__ __forceinline__ bool safe_output(const float (&v)[4]) {
  float peak = 0;
  bool safe = true;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    safe &= __builtin_isfinite(v[i]);
    peak = fmaxf(peak, fabsf(v[i]));
  }
  return __all(safe) && maximum(peak) >= 1.e-4f;
}

}  // namespace d128
}  // namespace
}  // namespace octave_rdna4::geometry
