// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Kernels and shared helpers of the "skinny" (wave-split-K) GEMMs. The host
// launchers live in one translation unit per kernel family, see
// skinny_gemms_{llmm1,wvsplitk,wvsplitkrc,wvsplitkq}.cu.

#pragma once

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <optional>
#include <string>
#include <utility>

#include "core/cuda_compat.h"
#include "core/utils.hpp"
#include "../dispatch_utils.h"
#include "torch_utils.h"

// TODO(rasmith): The kernels in this file are susceptible to integer overflow
// issues, do not take strides, and are unable to handle PyTorch tensors that
// return is_contiguous() as False (the tensors may actually be contiguous
// in memory).
//
// However, it may be possible to fix these kernels to handle both issues.

#if defined(__HIPCC__) && \
    (defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__))
  #define __HIP__GFX9__
#endif

// Combined RDNA macro (gfx11 + gfx12) - both use 32-wide wavefronts
#if defined(__GFX11__) || defined(__GFX12__)
  #define __HIP__GFX1X__
#endif

#if defined(__HIPCC__) && (defined(__gfx942__) || defined(__gfx950__))
  #define __HIP__MI3XX__
#endif

// gfx1170 and gfx1171 predefine __GFX11__ but have the RDNA4 FP8 dot
// instruction (v_dot4_f32_fp8_fp8), so wvSplitKQ uses the __GFX12__ path.
#if defined(__gfx1170__) || defined(__gfx1171__)
  #define __HIP__GFX117X__
#endif

// Defined unconditionally: a TU that already has a different LDS_SIZE (e.g.
// skinny_gemms_int4.cuh, which uses 64 KiB and no gfx950 case) must not
// silently size these kernels' LDS window from it.
#ifdef LDS_SIZE
  #error "LDS_SIZE already defined"
#endif
#if defined(__gfx950__)
  #define LDS_SIZE 160 * 1024
#else
  #define LDS_SIZE 64 * 1024
#endif

// Traps unconditionally, so it does not depend on NDEBUG or on <assert.h> being
// included with a particular state (this used to #undef/#define NDEBUG around
// the include, which is order-dependent now that the file is a header). Note
// this trades the device-assert message (file/line) for a bare trap: these
// stubs are never launched, they only exist so the arch-specific #if in the
// launchers has something to call.
#define UNREACHABLE_CODE __builtin_trap()

// The helpers below keep function-local statics (device properties); because
// they are inline, the C++ rules make that one object for the whole program
// instead of one per translation unit, which is what the callers want.
inline int get_lds_size() {
  static const int result = [] {
    const auto* dprops = get_device_prop();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx95") == std::string::npos ? 64 * 1024
                                                          : 160 * 1024;
  }();
  return result;
}

inline bool on_gfx1x() {
  static const bool result = [] {
    const auto* dprops = get_device_prop();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx11") != std::string::npos ||
           device_arch.find("gfx12") != std::string::npos;
  }();
  return result;
}

inline bool on_gfx11() {
  static const bool result = [] {
    const auto* dprops = get_device_prop();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx11") != std::string::npos;
  }();
  return result;
}

inline bool on_gfx12() {
  static const bool result = [] {
    const auto* dprops = get_device_prop();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx12") != std::string::npos;
  }();
  return result;
}

inline bool on_gfx117x() {
  static const bool result = [] {
    const auto* dprops = get_device_prop();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx1170") != std::string::npos ||
           device_arch.find("gfx1171") != std::string::npos;
  }();
  return result;
}

inline bool on_gfx120x() {
  static const bool result = [] {
    const auto* dprops = get_device_prop();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx1200") != std::string::npos ||
           device_arch.find("gfx1201") != std::string::npos;
  }();
  return result;
}

inline bool on_gfx1151() {
  static const bool result = [] {
    const auto* dprops = get_device_prop();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx1151") != std::string::npos;
  }();
  return result;
}

// gfx1150, gfx1152 and gfx1153: 1024 VGPRs a lane and a 128-bit memory bus.
inline bool on_gfx1150_class() {
  static const bool result = [] {
    const auto* dprops = get_device_prop();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx1150") != std::string::npos ||
           device_arch.find("gfx1152") != std::string::npos ||
           device_arch.find("gfx1153") != std::string::npos;
  }();
  return result;
}

inline bool on_gfx950() {
  static const bool result = [] {
    const auto* dprops = get_device_prop();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx950") != std::string::npos;
  }();
  return result;
}
template <typename T>
struct scalar {};

template <typename T>
struct scalar2 {};

template <typename T>
__device__ __forceinline__ float2 __s22float2(T v);

template <typename T>
__device__ __forceinline__ T __float2s(float v);

template <typename T>
__device__ __forceinline__ T __float22s2_rn(float2 v);

// Definitions and cvt functions for fp16
template <>
struct scalar<c10::Half> {
  using type = half;
};

template <>
struct scalar2<c10::Half> {
  using type = __half2;
};

template <>
__device__ __forceinline__ half __float2s(float v) {
  return __float2half(v);
}

template <>
__device__ __forceinline__ float2 __s22float2(__half2 v) {
  return __half22float2(v);
}

template <>
__device__ __forceinline__ __half2 __float22s2_rn(float2 v) {
  return __float22half2_rn(v);
}

// Definitions and cvt functions for bf16
template <>
struct scalar<c10::BFloat16> {
  using type = __hip_bfloat16;
};

template <>
struct scalar2<c10::BFloat16> {
  using type = __hip_bfloat162;
};

template <>
__device__ __forceinline__ __hip_bfloat16 __float2s(float v) {
  return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ float2 __s22float2(__hip_bfloat162 v) {
  return __bfloat1622float2(v);
}

template <>
__device__ __forceinline__ __hip_bfloat162 __float22s2_rn(float2 v) {
  return __float22bfloat162_rn(v);
}

template <typename T>
__device__ __forceinline__ T loadnt(T* addr) {
  return __builtin_nontemporal_load(addr);
}

__device__ __forceinline__ float4 load_ntmprl(const float4* addr) {
  auto addr_alias = reinterpret_cast<const float*>(addr);
  auto dat0 = loadnt(addr_alias);
  auto dat1 = loadnt(addr_alias + 1);
  auto dat2 = loadnt(addr_alias + 2);
  auto dat3 = loadnt(addr_alias + 3);
  return make_float4(dat0, dat1, dat2, dat3);
}

using swmmac_i16x8 = short __attribute__((ext_vector_type(8)));
using swmmac_i16x16 = short __attribute__((ext_vector_type(16)));
using swmmac_f16x8 = __fp16 __attribute__((ext_vector_type(8)));
using swmmac_f16x16 = __fp16 __attribute__((ext_vector_type(16)));
using swmmac_f32x8 = float __attribute__((ext_vector_type(8)));
using swmmac_i32x4 = int32_t __attribute__((__vector_size__(16)));

// TBlock fetches entire rows of A, and entire col of B (K dimension); assume
// N=1 for time being grid is M/A_NUM_ROWS blocks
template <typename scalar_t, int NUM_A_ROWS_PER_BLOCK>
__global__ void LLGemm1_kernel(const scalar_t* in_a, const scalar_t* in_b,
                               scalar_t* out_c, const int K) {
  using scalar2_t = typename scalar2<scalar_t>::type;
  auto af4 = reinterpret_cast<const float4*>(in_a);
  auto bf4 = reinterpret_cast<const scalar2_t*>(in_b);
  auto c = reinterpret_cast<scalar2_t*>(out_c);
  __shared__ float red_smem[NUM_A_ROWS_PER_BLOCK][WARP_SIZE];
  const int row_addr = blockIdx.x * NUM_A_ROWS_PER_BLOCK * K / 8;
  const int threadid = threadIdx.x;
  const int warp = threadIdx.x / WARP_SIZE;
  const int lane = threadIdx.x % WARP_SIZE;
  const int num_warps = blockDim.x / WARP_SIZE;
  const int qwarpid = threadid / 16;
  const int qthreadid = threadid % 16;
  float4 rowA_elem4[NUM_A_ROWS_PER_BLOCK];
  scalar2_t colB_elem4x, colB_elem4y, colB_elem4z, colB_elem4w;
  float acc[NUM_A_ROWS_PER_BLOCK];
  scalar2_t acch2;
  scalar2_t oval;

  // As we later use warp shuffle operations, we may have more threads in the
  // block than the actual available data, hence the if guard here.
  if (threadid * 8 < K) {
#pragma unroll
    for (int i = 0; i < NUM_A_ROWS_PER_BLOCK; i++) {
      // rowA_elem4[i] holds 8 * half numbers seen as a single float4.
      rowA_elem4[i] = load_ntmprl(&af4[row_addr + threadid + K / 8 * i]);
    }
    colB_elem4x = bf4[threadid * 4 + 0];
    colB_elem4y = bf4[threadid * 4 + 1];
    colB_elem4z = bf4[threadid * 4 + 2];
    colB_elem4w = bf4[threadid * 4 + 3];
  }

  scalar2_t Af2;
  float2 S;

  auto Ah2ptr = reinterpret_cast<scalar2_t*>(&rowA_elem4);
  scalar2_t* ah2lptr;

#pragma unroll
  for (int i = 0; i < NUM_A_ROWS_PER_BLOCK; i++) {
    // Multiply-add on 8 scalar_t.
    ah2lptr = Ah2ptr + i * 4;
    Af2 = *(ah2lptr);
    acch2 = __hmul2(Af2, colB_elem4x);
    Af2 = *(ah2lptr + 1);
    acch2 = __hfma2(Af2, colB_elem4y, acch2);
    Af2 = *(ah2lptr + 2);
    acch2 = __hfma2(Af2, colB_elem4z, acch2);
    Af2 = *(ah2lptr + 3);
    acch2 = __hfma2(Af2, colB_elem4w, acch2);
    S = __s22float2(acch2);

    // See comment above concerning the if guard.
    acc[i] = (threadid * 8 < K ? S.x + S.y : 0.f);
  }

// all reduce across warp.
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask >= 1; mask /= 2) {
#pragma unroll
    for (int i = 0; i < NUM_A_ROWS_PER_BLOCK; i++) {
      acc[i] += __shfl_xor(acc[i], mask);
    }
  }

  // Warp leaders store the data to shared memory.
  if (lane < NUM_A_ROWS_PER_BLOCK) {
    red_smem[lane][warp] = acc[lane];
  }

  // Make sure the data is in shared memory.
  __syncthreads();

  if (qwarpid < NUM_A_ROWS_PER_BLOCK) {
    acc[qwarpid] = qthreadid < num_warps ? red_smem[qwarpid][qthreadid] : 0.f;
#pragma unroll
    for (int mask = 16 / 2; mask >= 1; mask /= 2) {
      acc[qwarpid] += __shfl_xor(acc[qwarpid], mask);
    }
    float oval2 = __shfl_xor(acc[qwarpid], 16);

    if (lane % 32 == 0) {
      oval = __float22s2_rn<scalar2_t>(make_float2(acc[qwarpid], oval2));
      c[blockIdx.x * NUM_A_ROWS_PER_BLOCK / 2 + qwarpid / 2] = oval;
    }
  }
}

#if defined(__HIP__GFX1X__) || defined(__gfx950__)
  // VOP3-P dots; gfx942/gfx90a have no packed bf16 form and widen it below.
  #define DOT2C(V0, V2, V3)                                                \
    if constexpr (std::is_same_v<scalar_t, half>) {                        \
      asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(V0) : "v"(V2), "v"(V3));  \
    } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {       \
      asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(V0) : "v"(V2), "v"(V3)); \
    }
#elif defined(__HIP__GFX9__)
  #define DOT2C(V0, V2, V3)                                          \
    if constexpr (std::is_same_v<scalar_t, half>) {                  \
      asm("v_dot2c_f32_f16 %0, %2, %3"                               \
          : "=v"(V0)                                                 \
          : "0"(V0), "v"(V2), "v"(V3));                              \
    } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) { \
      float2 s = __bfloat1622float2(*((__hip_bfloat162*)(&(V2)))) *  \
                 __bfloat1622float2(*((__hip_bfloat162*)(&(V3))));   \
      V0 += (s.x + s.y);                                             \
    }
#endif

// To avoid LLVM silently upcasting to double
__device__ inline unsigned int min__(uint32_t a, uint32_t b) {
  return min(a, b);
}

#if defined(__gfx1200__) || defined(__gfx1201__)

// Selectors used by the SWMMAC sparse A operand. Even/odd lanes choose
// different 16-bit pairs from the A fragment.
static constexpr int32_t kSwmmacSelect01 = static_cast<int32_t>(0x44444444u);
static constexpr int32_t kSwmmacSelect23 = static_cast<int32_t>(0xEEEEEEEEu);

template <typename scalar_t>
struct swmmac_traits;

template <>
struct swmmac_traits<__hip_bfloat16> {
  using a_frag_t = swmmac_i16x8;
  using b_frag_t = swmmac_i16x16;

  __device__ __forceinline__ static swmmac_f32x8 mma(const a_frag_t a,
                                                     const b_frag_t b,
                                                     const swmmac_f32x8 acc,
                                                     const int sparse_idx) {
    return __builtin_amdgcn_swmmac_f32_16x16x32_bf16_w32(a, b, acc, sparse_idx);
  }

  __device__ __forceinline__ static float to_float(const __hip_bfloat16 value) {
    return __bfloat162float(value);
  }

  __device__ __forceinline__ static __hip_bfloat16 from_float(
      const float value) {
    return __float2bfloat16(value);
  }
};

template <>
struct swmmac_traits<half> {
  using a_frag_t = swmmac_f16x8;
  using b_frag_t = swmmac_f16x16;

  __device__ __forceinline__ static swmmac_f32x8 mma(const a_frag_t a,
                                                     const b_frag_t b,
                                                     const swmmac_f32x8 acc,
                                                     const int sparse_idx) {
    return __builtin_amdgcn_swmmac_f32_16x16x32_f16_w32(a, b, acc, sparse_idx);
  }

  __device__ __forceinline__ static float to_float(const half value) {
    return __half2float(value);
  }

  __device__ __forceinline__ static half from_float(const float value) {
    return __float2half(value);
  }
};

// Build the A fragment for SWMMAC.
//
// B stays row-major. Each lane reads one contiguous 16-value half row from LDS:
//   lane_half 0 -> B[k +  0 : k + 16]
//   lane_half 1 -> B[k + 16 : k + 32]
template <typename scalar_t, int N, int K_PER_INSTRUCTION>
__device__ __forceinline__ typename swmmac_traits<scalar_t>::a_frag_t
load_swmmac_a_direct(const scalar_t* __restrict__ A, const int A_stride,
                     const int global_kblock, const int lane) {
  using a_frag_t = typename swmmac_traits<scalar_t>::a_frag_t;
  a_frag_t frag{};

  const int sparse_row = lane & 15;
  const int original_n = sparse_row >> 1;
  if (original_n >= N) {
    return frag;
  }

  const int lane_half = lane >> 4;
  const bool select_high_pair = (sparse_row & 1) != 0;

  const auto* src_aligned =
      reinterpret_cast<const int32_t*>(A) +
      (original_n * A_stride + global_kblock * K_PER_INSTRUCTION +
       lane_half * 16) /
          2;

  const auto* src_vec = reinterpret_cast<const swmmac_i32x4*>(src_aligned);

  const auto load0 = src_vec[0];
  const auto load1 = src_vec[1];

  auto* frag_i32 = reinterpret_cast<int32_t*>(&frag);

  if (select_high_pair) {
    frag_i32[0] = load0[1];
    frag_i32[1] = load0[3];
    frag_i32[2] = load1[1];
    frag_i32[3] = load1[3];
  } else {
    frag_i32[0] = load0[0];
    frag_i32[1] = load0[2];
    frag_i32[2] = load1[0];
    frag_i32[3] = load1[2];
  }

  return frag;
}

// B panels are streamed through the kernel, so use nontemporal vector loads.
template <typename frag_t>
__device__ __forceinline__ frag_t
load_swmmac_b(const frag_t* __restrict__ ptr) {
  return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ int swmmac_bias_index(const int row, const int col,
                                                 const int N, const int M,
                                                 const int Bx, const int By) {
  if (Bx == 1 && By == 1) return 0;
  if (Bx == M && By == 1) return col;
  if (Bx == 1 && By == N) return row;
  if (Bx == M && By == N) return row * M + col;
  return (row % By) * Bx + (col % Bx);
}

__device__ __forceinline__ void swmmac_lds_wave_fence() {
  // Wait for wave-local LDS operations before reading from, or reusing, the
  // LDS panel.
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __syncwarp();
}

// Prefetch one row-major B panel from global memory into VGPRs.
//
// For one wave, the panel is:
//
//   B[m + 0 ][k_start : k_start + K_LOAD]
//   B[m + 1 ][k_start : k_start + K_LOAD]
//   ...
//   B[m + COLUMNS_PER_WAVE - 1][k_start : k_start + K_LOAD]
template <typename scalar_t, int K_LOAD, int COLUMNS_PER_WAVE,
          int THREADS_PER_WAVE>
__device__ __forceinline__ void prefetch_swmmac_b_panel(
    swmmac_i32x4* __restrict__ prefetched, const scalar_t* __restrict__ B,
    const int K, const int M, const int m, const int k_start,
    const int valid_kblocks) {
  constexpr int scalars_per_vec = 8;
  constexpr int vecs_per_row = K_LOAD / scalars_per_vec;
  constexpr int panel_vecs = COLUMNS_PER_WAVE * vecs_per_row;
  static_assert(panel_vecs % THREADS_PER_WAVE == 0);
  constexpr int vecs_per_lane = panel_vecs / THREADS_PER_WAVE;

  const int lane = static_cast<int>(threadIdx.x);
  const int valid_k = valid_kblocks * 32;

  #pragma unroll
  for (int v = 0; v < vecs_per_lane; ++v) {
    const int flat_vec = v * THREADS_PER_WAVE + lane;
    const int row = flat_vec / vecs_per_row;
    const int scalar_col = (flat_vec % vecs_per_row) * scalars_per_vec;

    swmmac_i32x4 value{};

    if (m + row < M && scalar_col + scalars_per_vec <= valid_k) {
      const auto* src = reinterpret_cast<const swmmac_i32x4*>(
          B + static_cast<size_t>(m + row) * K + k_start + scalar_col);
      value = load_swmmac_b(src);
    }

    prefetched[v] = value;
  }
}

// Commit the prefetched VGPR panel into LDS.
template <typename scalar_t, int K_LOAD, int K_LOAD_PAD, int COLUMNS_PER_WAVE,
          int THREADS_PER_WAVE>
__device__ __forceinline__ void commit_swmmac_b_panel(
    scalar_t* __restrict__ lds_panel,
    const swmmac_i32x4* __restrict__ prefetched) {
  constexpr int scalars_per_vec = 8;
  constexpr int vecs_per_row = K_LOAD / scalars_per_vec;
  constexpr int panel_vecs = COLUMNS_PER_WAVE * vecs_per_row;
  static_assert(panel_vecs % THREADS_PER_WAVE == 0);
  constexpr int vecs_per_lane = panel_vecs / THREADS_PER_WAVE;

  const int lane = static_cast<int>(threadIdx.x);

  #pragma unroll
  for (int v = 0; v < vecs_per_lane; ++v) {
    const int flat_vec = v * THREADS_PER_WAVE + lane;
    const int row = flat_vec / vecs_per_row;
    const int scalar_col = (flat_vec % vecs_per_row) * scalars_per_vec;

    auto* dst = reinterpret_cast<swmmac_i32x4*>(
        lds_panel + static_cast<size_t>(row) * K_LOAD_PAD + scalar_col);
    *dst = prefetched[v];
  }
}

// Read one SWMMAC B fragment from the row-major LDS panel. Each lane owns
// one output column and one 16-value half of the current K block.
template <typename scalar_t, int K_LOAD_PAD, int TILE_COLUMNS,
          int K_PER_INSTRUCTION>
__device__ __forceinline__ typename swmmac_traits<scalar_t>::b_frag_t
load_swmmac_b_lds_row_major(const scalar_t* __restrict__ lds_panel,
                            const int tile, const int u, const int lane) {
  using b_frag_t = typename swmmac_traits<scalar_t>::b_frag_t;

  const int row = tile * TILE_COLUMNS + (lane & 15);
  const int lane_half = lane >> 4;
  const int scalar_col = u * K_PER_INSTRUCTION + lane_half * 16;

  const auto* src = reinterpret_cast<const b_frag_t*>(
      lds_panel + static_cast<size_t>(row) * K_LOAD_PAD + scalar_col);
  return *src;
}

// Regular SWMMAC path. Each active wave computes one 16-column output tile.
//
// Two LDS panels are used as ping-pong buffers for B:
//   prefetch next B panel into VGPRs
//   compute current B panel from LDS
//   commit next B panel into the alternate LDS panel
template <typename scalar_t, int N, bool HAS_BIAS, int LOAD_GROUP,
          bool ALIGNED_K, int TILE_COLUMNS, int M_TILES_PER_WAVE,
          int K_PER_INSTRUCTION, int WV_PER_GROUP, int THREADS_PER_WAVE>
__global__ void __launch_bounds__(WV_PER_GROUP* THREADS_PER_WAVE)
    swmmacGemmRegular(const int K, const int A_stride, const int M,
                      const int Bx, const int By,
                      const scalar_t* __restrict__ A,
                      const scalar_t* __restrict__ B,
                      const scalar_t* __restrict__ BIAS,
                      scalar_t* __restrict__ C) {
  static_assert(N >= 5 && N <= 8);

  using traits_t = swmmac_traits<scalar_t>;
  using a_frag_t = typename traits_t::a_frag_t;
  using b_frag_t = typename traits_t::b_frag_t;

  constexpr int columns_per_wave = TILE_COLUMNS * M_TILES_PER_WAVE;
  constexpr int k_load = LOAD_GROUP * K_PER_INSTRUCTION;
  constexpr int k_load_pad = k_load + 8;
  constexpr int vecs_per_lane =
      (columns_per_wave * k_load) / (8 * THREADS_PER_WAVE);

  // Two B panels per wave. They are used as ping-pong buffers.
  __shared__ __align__(16)
      scalar_t b_lds[WV_PER_GROUP][2][columns_per_wave][k_load_pad];

  const int total_num_kblocks = K / K_PER_INSTRUCTION;
  const int lane = static_cast<int>(threadIdx.x);
  const int wave_id = static_cast<int>(threadIdx.y);
  const int j = lane & 15;
  const int row_base = (lane >> 4) * 4;
  const int32_t sparse_idx = (lane & 1) ? kSwmmacSelect23 : kSwmmacSelect01;

  // Some blocks need fewer than four waves when M is small.
  const int columns_per_grid_round =
      static_cast<int>(gridDim.x) * columns_per_wave;
  const int required_waves =
      (M + columns_per_grid_round - 1) / columns_per_grid_round;
  const int active_waves =
      required_waves < WV_PER_GROUP ? required_waves : WV_PER_GROUP;

  if (wave_id >= active_waves) return;

  uint32_t m =
      (static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(active_waves) +
       static_cast<uint32_t>(wave_id)) *
      columns_per_wave;

  while (m < static_cast<uint32_t>(M)) {
    // Accumulate even and odd K blocks separately, then merge before store.
    swmmac_f32x8 acc0[M_TILES_PER_WAVE]{};
    swmmac_f32x8 acc1[M_TILES_PER_WAVE]{};

    // Load the first B panel and place it in LDS buffer 0.
    swmmac_i32x4 initial_panel[vecs_per_lane];
    const int first_valid_kblocks =
        total_num_kblocks < LOAD_GROUP ? total_num_kblocks : LOAD_GROUP;

    prefetch_swmmac_b_panel<scalar_t, k_load, columns_per_wave,
                            THREADS_PER_WAVE>(
        initial_panel, B, K, M, static_cast<int>(m), 0, first_valid_kblocks);

    commit_swmmac_b_panel<scalar_t, k_load, k_load_pad, columns_per_wave,
                          THREADS_PER_WAVE>(&b_lds[wave_id][0][0][0],
                                            initial_panel);

    swmmac_lds_wave_fence();

    for (int group_base = 0; group_base < total_num_kblocks;
         group_base += LOAD_GROUP) {
      // Current buffer is consumed by SWMMAC; next buffer receives the next
      // prefetched panel.
      const int current_buffer = (group_base / LOAD_GROUP) & 1;
      const int next_buffer = current_buffer ^ 1;
      const int next_group_base = group_base + LOAD_GROUP;
      const bool has_next = next_group_base < total_num_kblocks;

      const int current_valid_kblocks =
          ALIGNED_K ? LOAD_GROUP
                    : ((total_num_kblocks - group_base) < LOAD_GROUP
                           ? (total_num_kblocks - group_base)
                           : LOAD_GROUP);

      // A is small, so keep the current group of A fragments in registers.
      a_frag_t frag_a[LOAD_GROUP]{};

      // Compute this group from the current LDS panel.
  #pragma unroll
      for (int u = 0; u < LOAD_GROUP; ++u) {
        if constexpr (!ALIGNED_K) {
          if (u >= current_valid_kblocks) continue;
        }

        frag_a[u] = load_swmmac_a_direct<scalar_t, N, K_PER_INSTRUCTION>(
            A, A_stride, group_base + u, lane);
      }

      // Prefetch the next B panel into VGPRs before computing this group.
      swmmac_i32x4 next_panel[vecs_per_lane];

      if (has_next) {
        const int next_valid_kblocks =
            ALIGNED_K ? LOAD_GROUP
                      : ((total_num_kblocks - next_group_base) < LOAD_GROUP
                             ? (total_num_kblocks - next_group_base)
                             : LOAD_GROUP);

        prefetch_swmmac_b_panel<scalar_t, k_load, columns_per_wave,
                                THREADS_PER_WAVE>(
            next_panel, B, K, M, static_cast<int>(m),
            next_group_base * K_PER_INSTRUCTION, next_valid_kblocks);
      }

  #pragma unroll
      for (int u = 0; u < LOAD_GROUP; ++u) {
        if constexpr (!ALIGNED_K) {
          if (u >= current_valid_kblocks) continue;
        }

        const int global_kblock = group_base + u;

  #pragma unroll
        for (int tile = 0; tile < M_TILES_PER_WAVE; ++tile) {
          const uint32_t tile_m =
              m + static_cast<uint32_t>(tile * TILE_COLUMNS);
          if (tile_m >= static_cast<uint32_t>(M)) continue;

          const b_frag_t frag_b =
              load_swmmac_b_lds_row_major<scalar_t, k_load_pad, TILE_COLUMNS,
                                          K_PER_INSTRUCTION>(
                  &b_lds[wave_id][current_buffer][0][0], tile, u, lane);

          if (global_kblock & 1) {
            acc1[tile] =
                traits_t::mma(frag_a[u], frag_b, acc1[tile], sparse_idx);
          } else {
            acc0[tile] =
                traits_t::mma(frag_a[u], frag_b, acc0[tile], sparse_idx);
          }
        }
      }

      // Commit the prefetched next panel into the alternate LDS buffer.
      if (has_next) {
        commit_swmmac_b_panel<scalar_t, k_load, k_load_pad, columns_per_wave,
                              THREADS_PER_WAVE>(
            &b_lds[wave_id][next_buffer][0][0], next_panel);

        swmmac_lds_wave_fence();
      }
    }

    // Merge even/odd K-block accumulators.
  #pragma unroll
    for (int tile = 0; tile < M_TILES_PER_WAVE; ++tile) {
  #pragma unroll
      for (int r = 0; r < 8; ++r) {
        acc0[tile][r] += acc1[tile][r];
      }
    }

    // Store the final C tile. Each lane owns one output column.
  #pragma unroll
    for (int tile = 0; tile < M_TILES_PER_WAVE; ++tile) {
      const int col = static_cast<int>(m) + tile * TILE_COLUMNS + j;
      if (col >= M) continue;

  #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = row_base + r;
        if (row >= N) continue;

        float value = acc0[tile][2 * r] + acc0[tile][2 * r + 1];

        if constexpr (HAS_BIAS) {
          value += traits_t::to_float(
              BIAS[swmmac_bias_index(row, col, N, M, Bx, By)]);
        }

        C[row * M + col] = traits_t::from_float(value);
      }
    }

    m += static_cast<uint32_t>(gridDim.x) *
         static_cast<uint32_t>(active_waves) * columns_per_wave;
  }
}

// Split-K SWMMAC path. Compute different K shards for the same output
// tile, then reduce the partial sums through LDS.
template <typename scalar_t, int N, bool HAS_BIAS, int SPLIT_K, int LOAD_GROUP,
          bool ALIGNED_SHARDS, int TILE_COLUMNS, int M_TILES_PER_WAVE,
          int K_PER_INSTRUCTION, int WV_PER_GROUP, int THREADS_PER_WAVE>
__global__ void __launch_bounds__(WV_PER_GROUP* THREADS_PER_WAVE)
    swmmacGemmSplitK(const int K, const int A_stride, const int M, const int Bx,
                     const int By, const scalar_t* __restrict__ A,
                     const scalar_t* __restrict__ B,
                     const scalar_t* __restrict__ BIAS,
                     scalar_t* __restrict__ C) {
  static_assert(N >= 5 && N <= 8);

  using traits_t = swmmac_traits<scalar_t>;
  using a_frag_t = typename traits_t::a_frag_t;
  using b_frag_t = typename traits_t::b_frag_t;

  constexpr int columns_per_wave = TILE_COLUMNS * M_TILES_PER_WAVE;
  constexpr int k_load = LOAD_GROUP * K_PER_INSTRUCTION;
  constexpr int k_load_pad = k_load + 8;
  constexpr int vecs_per_lane =
      (columns_per_wave * k_load) / (8 * THREADS_PER_WAVE);

  // One partial C tile per K shard. The +1 column padding helps avoid LDS
  // bank conflicts during the reduction.
  __shared__ float partials_lds[SPLIT_K][N][columns_per_wave + 1];

  // Each K shard owns its own pair of B ping-pong panels.
  __shared__ __align__(16)
      scalar_t b_lds[SPLIT_K][2][columns_per_wave][k_load_pad];

  const int total_num_kblocks = K / K_PER_INSTRUCTION;

  // threadIdx.y selects which K shard this wave computes.
  const int shard_id = static_cast<int>(threadIdx.y);
  const int shard_begin_kblock = (total_num_kblocks * shard_id) / SPLIT_K;
  const int shard_end_kblock = (total_num_kblocks * (shard_id + 1)) / SPLIT_K;
  const int shard_num_kblocks = shard_end_kblock - shard_begin_kblock;

  const int lane = static_cast<int>(threadIdx.x);
  const int j = lane & 15;
  const int row_base = (lane >> 4) * 4;
  const int32_t sparse_idx = (lane & 1) ? kSwmmacSelect23 : kSwmmacSelect01;

  uint32_t m = static_cast<uint32_t>(blockIdx.x) * columns_per_wave;

  while (m < static_cast<uint32_t>(M)) {
    swmmac_f32x8 acc0[M_TILES_PER_WAVE]{};
    swmmac_f32x8 acc1[M_TILES_PER_WAVE]{};

    // Load this shard's first B panel into LDS buffer 0.
    swmmac_i32x4 initial_panel[vecs_per_lane];
    const int first_valid_kblocks =
        shard_num_kblocks < LOAD_GROUP ? shard_num_kblocks : LOAD_GROUP;

    prefetch_swmmac_b_panel<scalar_t, k_load, columns_per_wave,
                            THREADS_PER_WAVE>(
        initial_panel, B, K, M, static_cast<int>(m),
        shard_begin_kblock * K_PER_INSTRUCTION, first_valid_kblocks);

    commit_swmmac_b_panel<scalar_t, k_load, k_load_pad, columns_per_wave,
                          THREADS_PER_WAVE>(&b_lds[shard_id][0][0][0],
                                            initial_panel);

    swmmac_lds_wave_fence();

    for (int local_group_base = 0; local_group_base < shard_num_kblocks;
         local_group_base += LOAD_GROUP) {
      // Ping-pong between this shard's two B LDS buffers.
      const int current_buffer = (local_group_base / LOAD_GROUP) & 1;
      const int next_buffer = current_buffer ^ 1;
      const int next_local_group_base = local_group_base + LOAD_GROUP;
      const bool has_next = next_local_group_base < shard_num_kblocks;

      const int current_valid_kblocks =
          ALIGNED_SHARDS ? LOAD_GROUP
                         : ((shard_num_kblocks - local_group_base) < LOAD_GROUP
                                ? (shard_num_kblocks - local_group_base)
                                : LOAD_GROUP);

      // Keep this shard-local group of A fragments in registers.
      a_frag_t frag_a[LOAD_GROUP]{};

      // Compute this shard's partial sums from the current LDS panel.
  #pragma unroll
      for (int u = 0; u < LOAD_GROUP; ++u) {
        if constexpr (!ALIGNED_SHARDS) {
          if (u >= current_valid_kblocks) continue;
        }

        frag_a[u] = load_swmmac_a_direct<scalar_t, N, K_PER_INSTRUCTION>(
            A, A_stride, shard_begin_kblock + local_group_base + u, lane);
      }

      // Prefetch this shard's next B panel into VGPRs.
      swmmac_i32x4 next_panel[vecs_per_lane];

      if (has_next) {
        const int next_valid_kblocks =
            ALIGNED_SHARDS
                ? LOAD_GROUP
                : ((shard_num_kblocks - next_local_group_base) < LOAD_GROUP
                       ? (shard_num_kblocks - next_local_group_base)
                       : LOAD_GROUP);

        prefetch_swmmac_b_panel<scalar_t, k_load, columns_per_wave,
                                THREADS_PER_WAVE>(
            next_panel, B, K, M, static_cast<int>(m),
            (shard_begin_kblock + next_local_group_base) * K_PER_INSTRUCTION,
            next_valid_kblocks);
      }

  #pragma unroll
      for (int u = 0; u < LOAD_GROUP; ++u) {
        if constexpr (!ALIGNED_SHARDS) {
          if (u >= current_valid_kblocks) continue;
        }

        const int global_kblock = shard_begin_kblock + local_group_base + u;

  #pragma unroll
        for (int tile = 0; tile < M_TILES_PER_WAVE; ++tile) {
          const uint32_t tile_m =
              m + static_cast<uint32_t>(tile * TILE_COLUMNS);
          if (tile_m >= static_cast<uint32_t>(M)) continue;

          const b_frag_t frag_b =
              load_swmmac_b_lds_row_major<scalar_t, k_load_pad, TILE_COLUMNS,
                                          K_PER_INSTRUCTION>(
                  &b_lds[shard_id][current_buffer][0][0], tile, u, lane);

          if (global_kblock & 1) {
            acc1[tile] =
                traits_t::mma(frag_a[u], frag_b, acc1[tile], sparse_idx);
          } else {
            acc0[tile] =
                traits_t::mma(frag_a[u], frag_b, acc0[tile], sparse_idx);
          }
        }
      }

      // Commit the prefetched next panel into the alternate LDS buffer.
      if (has_next) {
        commit_swmmac_b_panel<scalar_t, k_load, k_load_pad, columns_per_wave,
                              THREADS_PER_WAVE>(
            &b_lds[shard_id][next_buffer][0][0], next_panel);

        swmmac_lds_wave_fence();
      }
    }

    // Merge even/odd K-block accumulators for this shard.
  #pragma unroll
    for (int tile = 0; tile < M_TILES_PER_WAVE; ++tile) {
  #pragma unroll
      for (int r = 0; r < 8; ++r) {
        acc0[tile][r] += acc1[tile][r];
      }
    }

    // Store this shard's partial C tile into LDS.
  #pragma unroll
    for (int tile = 0; tile < M_TILES_PER_WAVE; ++tile) {
      const int local_col = tile * TILE_COLUMNS + j;
      const int col = static_cast<int>(m) + local_col;
      if (col >= M) continue;

  #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = row_base + r;
        if (row < N) {
          partials_lds[shard_id][row][local_col] =
              acc0[tile][2 * r] + acc0[tile][2 * r + 1];
        }
      }
    }

    // Wait for all K shards, then reduce partials and write final C.
    __syncthreads();

    const int epilogue_local_col = lane;
    const int epilogue_col = static_cast<int>(m) + epilogue_local_col;

    if (lane < columns_per_wave && epilogue_col < M) {
  #pragma unroll
      for (int r_step = 0; r_step < 2; ++r_step) {
        const int row = shard_id + r_step * SPLIT_K;
        if (row >= N) continue;

        float value = 0.0f;

  #pragma unroll
        for (int shard = 0; shard < SPLIT_K; ++shard) {
          value += partials_lds[shard][row][epilogue_local_col];
        }

        if constexpr (HAS_BIAS) {
          value += traits_t::to_float(
              BIAS[swmmac_bias_index(row, epilogue_col, N, M, Bx, By)]);
        }

        C[row * M + epilogue_col] = traits_t::from_float(value);
      }
    }

    __syncthreads();

    m += static_cast<uint32_t>(gridDim.x) * columns_per_wave;
  }
}

#else

// Matching host-compilation stubs. HIP-Clang parses kernel launches in the
// host pass as well, so the signatures must exactly match the device branch.

template <typename scalar_t, int N, bool HAS_BIAS, int LOAD_GROUP,
          bool ALIGNED_K, int TILE_COLUMNS, int M_TILES_PER_WAVE,
          int K_PER_INSTRUCTION, int WV_PER_GROUP, int THREADS_PER_WAVE>
__global__ void __launch_bounds__(WV_PER_GROUP* THREADS_PER_WAVE)
    swmmacGemmRegular(const int, const int, const int, const int, const int,
                      const scalar_t*, const scalar_t*, const scalar_t*,
                      scalar_t*) {
  UNREACHABLE_CODE;
}

template <typename scalar_t, int N, bool HAS_BIAS, int SPLIT_K, int LOAD_GROUP,
          bool ALIGNED_SHARDS, int TILE_COLUMNS, int M_TILES_PER_WAVE,
          int K_PER_INSTRUCTION, int WV_PER_GROUP, int THREADS_PER_WAVE>
__global__ void __launch_bounds__(WV_PER_GROUP* THREADS_PER_WAVE)
    swmmacGemmSplitK(const int, const int, const int, const int, const int,
                     const scalar_t*, const scalar_t*, const scalar_t*,
                     scalar_t*) {
  UNREACHABLE_CODE;
}

#endif

#if defined(__GFX11__)

template <typename scalar_t>
struct gfx11_wmma_traits;

template <>
struct gfx11_wmma_traits<__hip_bfloat16> {
  using frag_t = swmmac_i16x16;

  __device__ __forceinline__ static swmmac_f32x8 mma(const frag_t a,
                                                     const frag_t b,
                                                     const swmmac_f32x8 acc) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
  }

  __device__ __forceinline__ static float to_float(const __hip_bfloat16 value) {
    return __bfloat162float(value);
  }

  __device__ __forceinline__ static __hip_bfloat16 from_float(
      const float value) {
    return __float2bfloat16(value);
  }
};

template <>
struct gfx11_wmma_traits<half> {
  using frag_t = swmmac_f16x16;

  __device__ __forceinline__ static swmmac_f32x8 mma(const frag_t a,
                                                     const frag_t b,
                                                     const swmmac_f32x8 acc) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
  }

  __device__ __forceinline__ static float to_float(const half value) {
    return __half2float(value);
  }

  __device__ __forceinline__ static half from_float(const float value) {
    return __float2half(value);
  }
};

__device__ __forceinline__ int gfx11_wmma_bias_index(const int row,
                                                     const int col,
                                                     const int Bx,
                                                     const int By) {
  return (By == 1 ? 0 : row) * Bx + (Bx == 1 ? 0 : col);
}

// Wave-independent K_TILE=64 GFX11 WMMA skinny GEMM (N in [1, 16]).
// Each Wave32 owns a 16-row tile of W [M, K] and streams 128-byte coalesced
// rows into per-wave padded LDS with K-phase staggering and no block syncs.
template <typename scalar_t, int M_WAVES, bool HAS_BIAS>
__global__ void __launch_bounds__(32 * M_WAVES)
    wmmaSkinnyK64Indep(const scalar_t* __restrict__ W,
                       const scalar_t* __restrict__ X,
                       const scalar_t* __restrict__ BIAS,
                       scalar_t* __restrict__ C, const int M, const int K,
                       const int N, const int K_w, const int Bx, const int By) {
  using traits = gfx11_wmma_traits<scalar_t>;
  using frag_t = typename traits::frag_t;

  constexpr int K_PAD = 72;  // 64 + 8 padding avoids LDS bank conflicts.
  __shared__ __align__(16) scalar_t w_lds[M_WAVES][16][K_PAD];
  __shared__ __align__(16) scalar_t x_lds[M_WAVES][16][K_PAD];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int r = lane & 15;
  const int ld_col = (lane & 7) << 3;
  const int ld_r0 = lane >> 3;

  const int mt = static_cast<int>(blockIdx.x) * M_WAVES + wid;
  const int m_base = mt << 4;
  if (m_base >= M) return;

  swmmac_f32x8 acc{};
  const int num_ktiles = K >> 6;
  const int k_rem = K & 63;

  auto load_tile = [&](const int kt, swmmac_i32x4 w_reg[4],
                       swmmac_i32x4 x_reg[4]) {
    const int k_off = (kt << 6) + ld_col;
  #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int row = m_base + ld_r0 + (rr << 2);
      w_reg[rr] = (row < M)
                      ? __builtin_nontemporal_load(
                            reinterpret_cast<const swmmac_i32x4*>(
                                W + static_cast<size_t>(row) * K_w + k_off))
                      : swmmac_i32x4{0, 0, 0, 0};
    }
  #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int b = ld_r0 + (rr << 2);
      x_reg[rr] = (b < N) ? *reinterpret_cast<const swmmac_i32x4*>(
                                X + static_cast<size_t>(b) * K + k_off)
                          : swmmac_i32x4{0, 0, 0, 0};
    }
  };

  auto store_lds = [&](const swmmac_i32x4 w_reg[4],
                       const swmmac_i32x4 x_reg[4]) {
  #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int lr = ld_r0 + (rr << 2);
      *reinterpret_cast<swmmac_i32x4*>(&w_lds[wid][lr][ld_col]) = w_reg[rr];
      *reinterpret_cast<swmmac_i32x4*>(&x_lds[wid][lr][ld_col]) = x_reg[rr];
    }
  };

  auto compute_lds = [&]() {
    __builtin_amdgcn_wave_barrier();
  #pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int ks = s << 4;
      frag_t xf, wf;
      const auto* xp =
          reinterpret_cast<const swmmac_i32x4*>(&x_lds[wid][r][ks]);
      const auto* wp =
          reinterpret_cast<const swmmac_i32x4*>(&w_lds[wid][r][ks]);
      auto* xd = reinterpret_cast<swmmac_i32x4*>(&xf);
      auto* wd = reinterpret_cast<swmmac_i32x4*>(&wf);
      xd[0] = xp[0];
      xd[1] = xp[1];
      wd[0] = wp[0];
      wd[1] = wp[1];
      acc = traits::mma(xf, wf, acc);
    }
    __builtin_amdgcn_wave_barrier();
  };

  if (num_ktiles > 0) {
    int kt = mt % num_ktiles;
    swmmac_i32x4 w_reg[4], x_reg[4];
    load_tile(kt, w_reg, x_reg);
    for (int step = 0; step < num_ktiles - 1; ++step) {
      int kt_next = kt + 1;
      if (kt_next == num_ktiles) kt_next = 0;
      store_lds(w_reg, x_reg);
      swmmac_i32x4 w_next[4], x_next[4];
      load_tile(kt_next, w_next, x_next);
      compute_lds();
  #pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        w_reg[rr] = w_next[rr];
        x_reg[rr] = x_next[rr];
      }
      kt = kt_next;
    }
    store_lds(w_reg, x_reg);
    compute_lds();
  }

  if (k_rem > 0) {
    const int k_base = num_ktiles << 6;
    const bool k_in = (ld_col < k_rem);
  #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int lr = ld_r0 + (rr << 2);
      const int row = m_base + lr;
      *reinterpret_cast<swmmac_i32x4*>(&w_lds[wid][lr][ld_col]) =
          (k_in && row < M)
              ? __builtin_nontemporal_load(
                    reinterpret_cast<const swmmac_i32x4*>(
                        W + static_cast<size_t>(row) * K_w + k_base + ld_col))
              : swmmac_i32x4{0, 0, 0, 0};
      *reinterpret_cast<swmmac_i32x4*>(&x_lds[wid][lr][ld_col]) =
          (k_in && lr < N)
              ? *reinterpret_cast<const swmmac_i32x4*>(
                    X + static_cast<size_t>(lr) * K + k_base + ld_col)
              : swmmac_i32x4{0, 0, 0, 0};
    }
    __builtin_amdgcn_wave_barrier();
    const int n_subs = k_rem >> 4;
    for (int s = 0; s < n_subs; ++s) {
      const int ks = s << 4;
      frag_t xf, wf;
      const auto* xp =
          reinterpret_cast<const swmmac_i32x4*>(&x_lds[wid][r][ks]);
      const auto* wp =
          reinterpret_cast<const swmmac_i32x4*>(&w_lds[wid][r][ks]);
      auto* xd = reinterpret_cast<swmmac_i32x4*>(&xf);
      auto* wd = reinterpret_cast<swmmac_i32x4*>(&wf);
      xd[0] = xp[0];
      xd[1] = xp[1];
      wd[0] = wp[0];
      wd[1] = wp[1];
      acc = traits::mma(xf, wf, acc);
    }
  }

  const int g_row = m_base + r;
  if (g_row < M) {
  #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int b = 2 * i + (lane >> 4);
      if (b < N) {
        float val = acc[i];
        if constexpr (HAS_BIAS) {
          val +=
              traits::to_float(BIAS[gfx11_wmma_bias_index(b, g_row, Bx, By)]);
        }
        C[static_cast<size_t>(b) * M + g_row] = traits::from_float(val);
      }
    }
  }
}

// Cooperative NWAVES-wave K_TILE=256 GFX11 WMMA skinny GEMM (N in [1, 16]).
// Each wave reads full 512-byte contiguous segments (32 lanes x 16B) with
// K-phase staggering to prevent power-of-2 DRAM/MALL channel conflicts.
template <typename scalar_t, int NWAVES, bool HAS_BIAS>
__global__ void __launch_bounds__(32 * NWAVES)
    wmmaSkinnyK256Coop(const scalar_t* __restrict__ W,
                       const scalar_t* __restrict__ X,
                       const scalar_t* __restrict__ BIAS,
                       scalar_t* __restrict__ C, const int M, const int K,
                       const int N, const int K_w, const int Bx, const int By) {
  static_assert(NWAVES == 4 || NWAVES == 8);
  using traits = gfx11_wmma_traits<scalar_t>;
  using frag_t = typename traits::frag_t;

  constexpr int K_PAD = 264;
  constexpr int ROWS_PER_WAVE = 16 / NWAVES;
  constexpr int SUBS_PER_WAVE = 16 / NWAVES;

  __shared__ __align__(16) scalar_t x_lds[16][K_PAD];
  __shared__ __align__(16) scalar_t w_lds[16][K_PAD];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int r = lane & 15;
  const int k_col = lane << 3;

  const int num_ktiles = K >> 8;
  const int k_rem = K & 255;
  const int mt = static_cast<int>(blockIdx.x);
  const int m_base = mt << 4;
  if (m_base >= M) return;

  swmmac_f32x8 acc{};

  auto load_tile = [&](const int kt, swmmac_i32x4 w_reg[ROWS_PER_WAVE],
                       swmmac_i32x4 x_reg[ROWS_PER_WAVE]) {
    const int k_off = (kt << 8) + k_col;
  #pragma unroll
    for (int i = 0; i < ROWS_PER_WAVE; ++i) {
      const int lr = wid * ROWS_PER_WAVE + i;
      const int gr = m_base + lr;
      w_reg[i] = (gr < M) ? __builtin_nontemporal_load(
                                reinterpret_cast<const swmmac_i32x4*>(
                                    W + static_cast<size_t>(gr) * K_w + k_off))
                          : swmmac_i32x4{0, 0, 0, 0};
      x_reg[i] = (lr < N) ? *reinterpret_cast<const swmmac_i32x4*>(
                                X + static_cast<size_t>(lr) * K + k_off)
                          : swmmac_i32x4{0, 0, 0, 0};
    }
  };

  auto store_lds = [&](const swmmac_i32x4 w_reg[ROWS_PER_WAVE],
                       const swmmac_i32x4 x_reg[ROWS_PER_WAVE]) {
  #pragma unroll
    for (int i = 0; i < ROWS_PER_WAVE; ++i) {
      const int lr = wid * ROWS_PER_WAVE + i;
      *reinterpret_cast<swmmac_i32x4*>(&w_lds[lr][k_col]) = w_reg[i];
      *reinterpret_cast<swmmac_i32x4*>(&x_lds[lr][k_col]) = x_reg[i];
    }
  };

  auto compute_lds = [&]() {
    const int sub0 = wid * SUBS_PER_WAVE;
  #pragma unroll
    for (int s = 0; s < SUBS_PER_WAVE; ++s) {
      const int ks = (sub0 + s) << 4;
      frag_t xf, wf;
      const auto* xp = reinterpret_cast<const swmmac_i32x4*>(&x_lds[r][ks]);
      const auto* wp = reinterpret_cast<const swmmac_i32x4*>(&w_lds[r][ks]);
      auto* xd = reinterpret_cast<swmmac_i32x4*>(&xf);
      auto* wd = reinterpret_cast<swmmac_i32x4*>(&wf);
      xd[0] = xp[0];
      xd[1] = xp[1];
      wd[0] = wp[0];
      wd[1] = wp[1];
      acc = traits::mma(xf, wf, acc);
    }
  };

  if (num_ktiles > 0) {
    int kt = mt % num_ktiles;
    swmmac_i32x4 w_reg[ROWS_PER_WAVE], x_reg[ROWS_PER_WAVE];
    load_tile(kt, w_reg, x_reg);
    for (int step = 0; step < num_ktiles - 1; ++step) {
      int kt_next = kt + 1;
      if (kt_next == num_ktiles) kt_next = 0;
      store_lds(w_reg, x_reg);
      __syncthreads();
      swmmac_i32x4 w_next[ROWS_PER_WAVE], x_next[ROWS_PER_WAVE];
      load_tile(kt_next, w_next, x_next);
      compute_lds();
      __syncthreads();
  #pragma unroll
      for (int i = 0; i < ROWS_PER_WAVE; ++i) {
        w_reg[i] = w_next[i];
        x_reg[i] = x_next[i];
      }
      kt = kt_next;
    }
    store_lds(w_reg, x_reg);
    __syncthreads();
    compute_lds();
    __syncthreads();
  }

  if (k_rem > 0) {
    const int k_base = num_ktiles << 8;
    const bool k_in = (k_col < k_rem);
  #pragma unroll
    for (int i = 0; i < ROWS_PER_WAVE; ++i) {
      const int lr = wid * ROWS_PER_WAVE + i;
      const int gr = m_base + lr;
      *reinterpret_cast<swmmac_i32x4*>(&w_lds[lr][k_col]) =
          (k_in && gr < M)
              ? __builtin_nontemporal_load(
                    reinterpret_cast<const swmmac_i32x4*>(
                        W + static_cast<size_t>(gr) * K_w + k_base + k_col))
              : swmmac_i32x4{0, 0, 0, 0};
      *reinterpret_cast<swmmac_i32x4*>(&x_lds[lr][k_col]) =
          (k_in && lr < N)
              ? *reinterpret_cast<const swmmac_i32x4*>(
                    X + static_cast<size_t>(lr) * K + k_base + k_col)
              : swmmac_i32x4{0, 0, 0, 0};
    }
    __syncthreads();
    const int n_subs = k_rem >> 4;
    for (int s = wid; s < n_subs; s += NWAVES) {
      const int ks = s << 4;
      frag_t xf, wf;
      const auto* xp = reinterpret_cast<const swmmac_i32x4*>(&x_lds[r][ks]);
      const auto* wp = reinterpret_cast<const swmmac_i32x4*>(&w_lds[r][ks]);
      auto* xd = reinterpret_cast<swmmac_i32x4*>(&xf);
      auto* wd = reinterpret_cast<swmmac_i32x4*>(&wf);
      xd[0] = xp[0];
      xd[1] = xp[1];
      wd[0] = wp[0];
      wd[1] = wp[1];
      acc = traits::mma(xf, wf, acc);
    }
    __syncthreads();
  }

  // Reuse w_lds for inter-wave reduction (NWAVES <= 8 => <= 8 KiB < 8.45 KiB).
  auto* red = reinterpret_cast<float*>(&w_lds[0][0]);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    red[(wid * 8 + i) * 32 + lane] = acc[i];
  }
  __syncthreads();

  if (wid == 0) {
    const int g_row = m_base + r;
    if (g_row < M) {
  #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int b = 2 * i + (lane >> 4);
        if (b < N) {
          float val = red[i * 32 + lane];
  #pragma unroll
          for (int w = 1; w < NWAVES; ++w) {
            val += red[(w * 8 + i) * 32 + lane];
          }
          if constexpr (HAS_BIAS) {
            val +=
                traits::to_float(BIAS[gfx11_wmma_bias_index(b, g_row, Bx, By)]);
          }
          C[static_cast<size_t>(b) * M + g_row] = traits::from_float(val);
        }
      }
    }
  }
}

#else

template <typename scalar_t, int M_WAVES, bool HAS_BIAS>
__global__ void __launch_bounds__(32 * M_WAVES)
    wmmaSkinnyK64Indep(const scalar_t*, const scalar_t*, const scalar_t*,
                       scalar_t*, const int, const int, const int, const int,
                       const int, const int) {
  UNREACHABLE_CODE;
}

template <typename scalar_t, int NWAVES, bool HAS_BIAS>
__global__ void __launch_bounds__(32 * NWAVES)
    wmmaSkinnyK256Coop(const scalar_t*, const scalar_t*, const scalar_t*,
                       scalar_t*, const int, const int, const int, const int,
                       const int, const int) {
  UNREACHABLE_CODE;
}

#endif

#if defined(__HIP__GFX9__) || defined(__HIP__GFX1X__)
// This version targets cases where A[] fits LDS capacity
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    wvSplitK_hf_sml_(const int K, const int Kbp, const int Kap, const int M,
                     const int Bx, const int By, const scalar_t* B,
                     const scalar_t* __restrict__ A,
                     const scalar_t* __restrict__ BIAS, scalar_t* C,
                     const int _WvPrGrp, const int CuCount) {
  constexpr int max_lds_len = LDS_SIZE / 2;
  // MI350 uses the packed bf16 dot instead; the MFMA path's floatx4
  // accumulators spill at YTILE 3/4.
  #if defined(__gfx942__)
  constexpr bool use_mfma = (std::is_same_v<scalar_t, __hip_bfloat16>);
  #else
  constexpr bool use_mfma = false;
  #endif
  using scalar8 =
      __attribute__((__vector_size__((A_CHUNK / 2) * sizeof(float)))) float;
  using half4 = __attribute__((__vector_size__(4 * sizeof(__bf16)))) __bf16;
  using floatx4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;
  union bigType {
    scalar_t h[A_CHUNK];
    float f[A_CHUNK / 2];
    float2 f2[A_CHUNK / 4];
    double d[A_CHUNK / 4];
    half4 h4[A_CHUNK / 4];
    scalar8 h8;
  };

  //----------------------------------------------------
  // Reserving 64/160 KB of LDS to have 1 WG / CU
  // Goal is to bring the activation matrix A to the LDS
  // and use it across the lifetime of the work group
  // TODO: When activation matrix is larger than 64 KB
  //	     then this is not going to work!
  //----------------------------------------------------
  __shared__ scalar_t s[max_lds_len];

  //----------------------------------------------------
  // Fetch the activation matrix to LDS
  // Loop iteration:
  // - Each thread (lane) is fetching 8 elements (A_Chunk)
  // - Each wave will fetch 64*8=> 512 elements
  // - Each WG will fetch 512 * 16 => 8K elements
  // - Then the WG will move to another 8 K elements
  // TODO: Logic below will only work when K is multiple of 8
  //----------------------------------------------------
  for (uint32_t k = (threadIdx.y * THRDS + threadIdx.x) * A_CHUNK;
       k < min__(Kap * N, max_lds_len); k += THRDS * WvPrGrp * A_CHUNK) {
  #if defined(__gfx950__)
    __builtin_amdgcn_global_load_lds((int*)(&A[k]), (int*)(&s[k]), 16, 0, 0);
  #else
    *((bigType*)(&s[k])) = *((bigType*)(&A[k]));
  #endif
  }
  __syncthreads();

  if (threadIdx.y >= _WvPrGrp) return;

  uint32_t m = (blockIdx.x * _WvPrGrp + (threadIdx.y % _WvPrGrp)) * YTILE;

  //----------------------------------------------------
  // Each wave works on a single column of weight matrix.
  // There are 16 waves per WG, and hence, each WG is
  // working on 16 columns of weight matrix. Moreover,
  // we tile in column direction by YTILE, so when YTILE=1
  // the above math is right, however, when YTILE=2 then
  // each wave  will be working on 2 columns and WG will
  // be working on 32 columns.
  //
  // Top level loop that makes WGs persistent!
  // - WGs iterates across columns of weight matrix
  // - Each wave within WG works on a given column(s)
  // - After completing first set of columns, WGs start
  //   working on the next set of available columns
  //----------------------------------------------------
  while (m < M) {
    //----------------------------------------------------
    // 'sum' accumulates the matrix A x B computation
    // split across 64 lanes.
    //
    // YTILE represents how many column of weight matrix
    // are being worked on by each wave.
    //----------------------------------------------------
    float sum[N][YTILE] = {};
    floatx4 sum4[N][YTILE] = {};

    for (uint32_t k1 = 0; k1 < K; k1 += THRDS * A_CHUNK * UNRL) {
      bigType bigA[N][UNRL] = {};
      bigType bigB[YTILE][UNRL];
      // Fetch the weight matrix from memory!
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        const scalar_t* B_ = &B[min__(k_, K - A_CHUNK)];
        for (int y = 0; y < YTILE; y++)
          bigB[y][k2].h8 = (loadnt((scalar8*)(&B_[min__(y + m, M - 1) * Kbp])));
      }

      // Fetch activation matrix from either just LDS or from both LDS / memory
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        if (k_ >= K) break;
        for (int n = 0; n < N; n++) {
          bigA[n][k2] = *((const bigType*)(&(s[k_ + Kap * n])));
        }
      }

      // Do the matrix multiplication in interleaved manner
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        for (uint32_t n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if constexpr (!use_mfma)
              for (uint32_t b = 0; b < A_CHUNK / 2; b++) {
                DOT2C(sum[n][y], bigA[n][k2].f[b], bigB[y][k2].f[b])
              }
            else
              for (uint32_t b = 0; b < A_CHUNK / 4; b++)
                sum4[n][y] = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(
                    bigA[n][k2].h4[b], bigB[y][k2].h4[b], sum4[n][y], 0, 0, 0);
          }
        }
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    //----------------------------------------------------
    // Final reduction step using shuffle
    //----------------------------------------------------
    if constexpr (!use_mfma) {
      for (int n = 0; n < N; n++) {
        for (int y = 0; y < YTILE; y++) {
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x118, 0xf, 0xf,
                                                1);  // row_shr8
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x114, 0xf, 0xf,
                                                1);  // row_shr4
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x112, 0xf, 0xf,
                                                1);  // row_shr2
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x111, 0xf, 0xf,
                                                1);  // row_shr1
  #if defined(__HIP__GFX9__)
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x142, 0xf, 0xf,
                                                1);  // ROW_BCAST15
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x143, 0xf, 0xf,
                                                1);  // ROW_BCAST31
  #else
          sum[n][y] += __shfl_xor(sum[n][y], 16);
  #endif
        }
      }

      if (threadIdx.x == (THRDS - 1)) {
        scalar_t biases[N][YTILE] = {};
        if (BIAS)
          for (int n = 0; n < N; n++) {
            for (int y = 0; y < YTILE; y++) {
              biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
            }
          }
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if constexpr (std::is_same_v<scalar_t, half>) {
              sum[n][y] += __half2float(biases[n][y]);
            } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
              sum[n][y] += __bfloat162float(biases[n][y]);
            }
            C[m + y + n * M] = __float2s<scalar_t>(sum[n][y]);
          }
        }
      }
    } else {
  #ifdef __HIP__GFX9__
    #pragma unroll
      for (int n = 0; n < N; n++) {
    #pragma unroll
        for (int y = 0; y < YTILE; y++) {
          /*float accm1 = 0;
           for (int i=0; i<64; i++)
              accm1 += __shfl(sum4[n][y][i%4], i);
          sum4[n][y][0] = accm1;*/
          float accm = sum4[n][y][0];
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][1], 0x101, 0xf, 0xf,
                                           1);  // row_shl1
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][2], 0x102, 0xf, 0xf,
                                           1);  // row_shl2
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][3], 0x103, 0xf, 0xf,
                                           1);  // row_shl3
          accm += __builtin_amdgcn_mov_dpp(accm, 0x104, 0xf, 0xf,
                                           1);  // row_shl4
          accm += __builtin_amdgcn_mov_dpp(accm, 0x108, 0xf, 0xf,
                                           1);  // row_shl8
          accm = __builtin_amdgcn_mov_dpp(accm, 0x11f, 0xf, 0xf,
                                          1);  // row_shr15
          accm += __builtin_amdgcn_mov_dpp(accm, 0x142, 0xf, 0xf,
                                           1);  // ROW_BCAST15
          accm += __builtin_amdgcn_mov_dpp(accm, 0x143, 0xf, 0xf,
                                           1);  // ROW_BCAST31

          sum4[n][y][0] = accm;
        }
      }
      if (threadIdx.x == (THRDS - 1)) {
        scalar_t biases[N][YTILE] = {};
        if (BIAS)
          for (int n = 0; n < N; n++) {
            for (int y = 0; y < YTILE; y++) {
              biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
            }
          }
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            sum4[n][y][0] += __bfloat162float(biases[n][y]);
            C[m + y + n * M] = __float2bfloat16(sum4[n][y][0]);
          }
        }
      }
  #endif  // __HIP__GFX9__ (MFMA path)
    }
    m += CuCount * _WvPrGrp * YTILE;
  }
}
#else
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N>
__global__ void wvSplitK_hf_sml_(const int K, const int Kbp, const int Kap,
                                 const int M, const int Bx, const int By,
                                 const scalar_t* B,
                                 const scalar_t* __restrict__ A,
                                 const scalar_t* __restrict__ BIAS, scalar_t* C,
                                 const int _WvPrGrp, const int CuCount) {
  UNREACHABLE_CODE;
}
#endif

#if defined(__HIP__GFX9__) || defined(__HIP__GFX1X__)
// This version targets cases where A[] marginally exceeds LDS capacity
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    wvSplitK_hf_(const int K, const int Kbp, const int Kap, const int M,
                 const int Bx, const int By, const scalar_t* B,
                 const scalar_t* __restrict__ A,
                 const scalar_t* __restrict__ BIAS, scalar_t* C,
                 const int _WvPrGrp, const int CuCount) {
  constexpr int max_lds_len = LDS_SIZE / 2;
  #if defined(__gfx942__)
  constexpr bool use_mfma = (std::is_same_v<scalar_t, __hip_bfloat16>);
  #else
  constexpr bool use_mfma = false;
  #endif

  using scalar8 =
      __attribute__((__vector_size__((A_CHUNK / 2) * sizeof(float)))) float;
  using half4 = __attribute__((__vector_size__(4 * sizeof(__bf16)))) __bf16;
  using floatx4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;
  union bigType {
    scalar_t h[A_CHUNK];
    float f[A_CHUNK / 2];
    float2 f2[A_CHUNK / 4];
    double d[A_CHUNK / 4];
    half4 h4[A_CHUNK / 4];
    scalar8 h8;
  };

  __shared__ scalar_t s[max_lds_len];

  //----------------------------------------------------
  // Computation of columns that need to be committed to memory!
  //----------------------------------------------------
  uint32_t commitColumn[YTILE];
  for (uint32_t i = 0; i < YTILE; i++) {
    commitColumn[i] = 1;
  }

  uint32_t m = (blockIdx.x * _WvPrGrp + threadIdx.y) * YTILE;

  // Check whether there will be fragmentation!
  // This will happen only for the last wave!
  if (m < M && (m + YTILE) >= M) {
    uint32_t startColumn = M - YTILE;
    for (uint32_t i = 0; i < (m - startColumn); i++) {
      commitColumn[i] = 0;
    }
    m = startColumn;
  }

  for (uint32_t k = (threadIdx.y * THRDS + threadIdx.x) * A_CHUNK;
       k < min__(Kap * N, max_lds_len); k += THRDS * WvPrGrp * A_CHUNK) {
  #if defined(__gfx950__)
    __builtin_amdgcn_global_load_lds((int*)(&A[k]), (int*)(&s[k]), 16, 0, 0);
  #else
    *((bigType*)(&s[k])) = *((bigType*)(&A[k]));
  #endif
  }

  __syncthreads();

  if (threadIdx.y >= _WvPrGrp) return;

  while (m < M) {
    float sum[N][YTILE] = {};
    floatx4 sum4[N][YTILE] = {};

    for (uint32_t k1 = 0; k1 < K; k1 += THRDS * A_CHUNK * UNRL) {
      bigType bigA[N][UNRL] = {};
      bigType bigB[YTILE][UNRL];
      // Fetch the weight matrix from memory!
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        const scalar_t* B_ = &B[min__(k_, K - A_CHUNK)];
        for (int y = 0; y < YTILE; y++)
          bigB[y][k2].h8 = (loadnt((scalar8*)(&B_[min__(y + m, M - 1) * Kbp])));
      }

      // Fetch activation matrix from either just LDS or from both LDS / memory
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        if (k_ >= K) break;
        for (int n = 0; n < N; n++) {
          if (k_ + Kap * n < max_lds_len)
            bigA[n][k2] = *((const bigType*)(&(s[k_ + Kap * n])));
          else
            bigA[n][k2] = *((const bigType*)(&(A[k_ + Kap * n])));
        }
      }

      // Do the matrix multiplication in interleaved manner
      for (uint32_t n = 0; n < N; n++) {
        for (uint32_t k2 = 0; k2 < UNRL; k2++) {
          for (int y = 0; y < YTILE; y++) {
            if constexpr (!use_mfma)
              for (uint32_t b = 0; b < A_CHUNK / 2; b++) {
                DOT2C(sum[n][y], bigA[n][k2].f[b], bigB[y][k2].f[b])
              }
            else
              for (uint32_t b = 0; b < A_CHUNK / 4; b++)
                sum4[n][y] = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(
                    bigA[n][k2].h4[b], bigB[y][k2].h4[b], sum4[n][y], 0, 0, 0);
          }
        }
      }
    }

    //----------------------------------------------------
    // Final reduction step using shuffle
    //----------------------------------------------------
    if constexpr (!use_mfma) {
      for (int n = 0; n < N; n++) {
        for (int y = 0; y < YTILE; y++) {
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x118, 0xf, 0xf,
                                                1);  // row_shr8
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x114, 0xf, 0xf,
                                                1);  // row_shr4
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x112, 0xf, 0xf,
                                                1);  // row_shr2
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x111, 0xf, 0xf,
                                                1);  // row_shr1
  #if defined(__HIP__GFX9__)
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x142, 0xf, 0xf,
                                                1);  // ROW_BCAST15
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x143, 0xf, 0xf,
                                                1);  // ROW_BCAST31
  #else
          sum[n][y] += __shfl_xor(sum[n][y], 16);
  #endif
        }
      }

      if (threadIdx.x == (THRDS - 1)) {
        scalar_t biases[N][YTILE] = {};
        if (BIAS)
          for (int n = 0; n < N; n++) {
            for (int y = 0; y < YTILE; y++) {
              biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
            }
          }
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if (commitColumn[y]) {
              if constexpr (std::is_same_v<scalar_t, half>) {
                sum[n][y] += __half2float(biases[n][y]);
              } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
                sum[n][y] += __bfloat162float(biases[n][y]);
              }
              C[m + y + n * M] = __float2s<scalar_t>(sum[n][y]);
            }
          }
        }
      }
    } else {
  #ifdef __HIP__GFX9__
    #pragma unroll
      for (int n = 0; n < N; n++) {
    #pragma unroll
        for (int y = 0; y < YTILE; y++) {
          // float accm1 = 0;
          // for (int i=0; i<64; i++)
          //    accm1 += __shfl(sum4[n][y][i%4], i);
          float accm = sum4[n][y][0];
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][1], 0x101, 0xf, 0xf,
                                           1);  // row_shl1
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][2], 0x102, 0xf, 0xf,
                                           1);  // row_shl2
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][3], 0x103, 0xf, 0xf,
                                           1);  // row_shl3
          accm += __builtin_amdgcn_mov_dpp(accm, 0x104, 0xf, 0xf,
                                           1);  // row_shl4
          accm += __builtin_amdgcn_mov_dpp(accm, 0x108, 0xf, 0xf,
                                           1);  // row_shl8
          accm = __builtin_amdgcn_mov_dpp(accm, 0x11f, 0xf, 0xf,
                                          1);  // row_shr15
          accm += __builtin_amdgcn_mov_dpp(accm, 0x142, 0xf, 0xf,
                                           1);  // ROW_BCAST15
          accm += __builtin_amdgcn_mov_dpp(accm, 0x143, 0xf, 0xf,
                                           1);  // ROW_BCAST31
          sum4[n][y][0] = accm;
        }
      }
      if (threadIdx.x == (THRDS - 1)) {
        scalar_t biases[N][YTILE] = {};
        if (BIAS)
          for (int n = 0; n < N; n++) {
            for (int y = 0; y < YTILE; y++) {
              biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
            }
          }
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if (commitColumn[y]) {
              sum4[n][y][0] += __bfloat162float(biases[n][y]);
              C[m + y + n * M] = __float2bfloat16(sum4[n][y][0]);
            }
          }
        }
      }
  #endif  // __HIP__GFX9__ (MFMA path)
    }

    m += CuCount * _WvPrGrp * YTILE;

    // Check whether there will be fragmentation!
    // This will happen only for the last wave!
    if (m < M && (m + YTILE) >= M) {
      uint32_t startColumn = M - YTILE;
      for (uint32_t i = 0; i < (m - startColumn); i++) {
        commitColumn[i] = 0;
      }
      m = startColumn;
    }
  }
}

#else
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N>
__global__ void wvSplitK_hf_(const int K, const int Kbp, const int Kap,
                             const int M, const int Bx, const int By,
                             const scalar_t* B, const scalar_t* __restrict__ A,
                             const scalar_t* __restrict__ BIAS, scalar_t* C,
                             const int _WvPrGrp, const int CuCount) {
  UNREACHABLE_CODE;
}
#endif

#if defined(__HIP__GFX9__) || defined(__HIP__GFX1X__)
// This version targets big A[] cases, where it is much larger than LDS capacity
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    wvSplitK_hf_big_(const int K, const int Kbp, const int Kap, const int M,
                     const int Bx, const int By, const scalar_t* B,
                     const scalar_t* __restrict__ A,
                     const scalar_t* __restrict__ BIAS, scalar_t* C,
                     const int _WvPrGrp, const int CuCount) {
  constexpr int max_lds_len = LDS_SIZE / 2;
  #if defined(__gfx942__)
  constexpr bool use_mfma = (std::is_same_v<scalar_t, __hip_bfloat16>);
  #else
  constexpr bool use_mfma = false;
  #endif

  using scalar8 =
      __attribute__((__vector_size__((A_CHUNK / 2) * sizeof(float)))) float;
  using half4 = __attribute__((__vector_size__(4 * sizeof(__bf16)))) __bf16;
  using floatx4 = __attribute__((__vector_size__(4 * sizeof(float)))) float;
  union bigType {
    scalar_t h[A_CHUNK];
    float f[A_CHUNK / 2];
    float2 f2[A_CHUNK / 4];
    double d[A_CHUNK / 4];
    half4 h4[A_CHUNK / 4];
    scalar8 h8;
  };

  //----------------------------------------------------
  // Reserving 64/160 KB of LDS to have 1 WG / CU
  // Goal is to bring the activation matrix A to the LDS
  // and use it across the lifetime of the work group
  // TODO: When activation matrix is larger than 64 KB
  //	     then this is not going to work!
  //----------------------------------------------------
  __shared__ scalar_t s[max_lds_len];

  //----------------------------------------------------
  // Computation of columns that need to be committed to memory!
  //----------------------------------------------------
  uint32_t commitColumn[YTILE];
  for (uint32_t i = 0; i < YTILE; i++) {
    commitColumn[i] = 1;
  }

  // int _WvPrGrp = mindiv(N, CuCount * YTILE, WvPrGrp);
  if (threadIdx.y >= _WvPrGrp) return;

  //----------------------------------------------------
  // Indexing function into the column of weight matrix B
  // Algorithm does 64 lane k-splitting / wave and uses
  // WG ID and Thread ID to find the index.
  //----------------------------------------------------
  uint32_t m = (blockIdx.x * _WvPrGrp + threadIdx.y) * YTILE;

  // Check whether there will be fragmentation!
  // This will happen only for the last wave!
  if (m < M && (m + YTILE) >= M) {
    uint32_t startColumn = M - YTILE;
    for (uint32_t i = 0; i < (m - startColumn); i++) {
      commitColumn[i] = 0;
    }
    m = startColumn;
  }

  //----------------------------------------------------
  // Fetch the activation matrix to LDS
  // Loop iteration:
  // - Each thread (lane) is fetching 8 elements (A_Chunk)
  // - Each wave will fetch 64*8=> 512 elements
  // - Each WG will fetch 512 * 16 => 8K elements
  // - Then the WG will move to another 8 K elements
  // TODO: Logic below will only work when K is multiple of 8
  //----------------------------------------------------
  #define PCML
  #ifndef PCML
  for (uint32_t k = (threadIdx.y * THRDS + threadIdx.x) * A_CHUNK;
       k < min__(Kap * N, max_lds_len); k += THRDS * WvPrGrp * A_CHUNK) {
    #if defined(__gfx950__)
    __builtin_amdgcn_global_load_lds((int*)(&A[k]), (int*)(&s[k]), 16, 0, 0);
    #else
    *((bigType*)(&s[k])) = *((bigType*)(&A[k]));
    #endif
  }
  __syncthreads();
  #endif

  #define TUC (THRDS * UNRL * A_CHUNK)
  uint32_t kBase = 0;
  // find biggest k size that fits in LDS
  uint32_t kFit = (max_lds_len) / N;
  // kFit = (kFit%TWC==0) ? kFit : (kFit-kFit%TWC+TWC); //round up to multiple
  // of TUC
  kFit = (kFit % TUC == 0)
             ? kFit
             : (kFit - kFit % TUC);  // round up to multiple of TUC
  // if (kFit == 0) kFit = TUC;
  kFit = min__(kFit, Kap);

  //----------------------------------------------------
  // Each wave works on a single column of weight matrix.
  // There are 16 waves per WG, and hence, each WG is
  // working on 16 columns of weight matrix. Moreover,
  // we tile in column direction by YTILE, so when YTILE=1
  // the above math is right, however, when YTILE=2 then
  // each wave  will be working on 2 columns and WG will
  // be working on 32 columns.
  //
  // Top level loop that makes WGs persistent!
  // - WGs iterates across columns of weight matrix
  // - Each wave within WG works on a given column(s)
  // - After completing first set of columns, WGs start
  //   working on the next set of available columns
  //----------------------------------------------------
  #ifdef PCML
  int YW = (YTILE * _WvPrGrp);
  uint32_t Mrndp = (M % YW == 0) ? M : (M - M % YW + YW);
  while (m < Mrndp) {
  #else
  while (m < M) {
  #endif
    //----------------------------------------------------
    // 'sum' accumulates the matrix A x B computation
    // split across 64 lanes.
    //
    // YTILE represents how many column of weight matrix
    // are being worked on by each wave.
    //----------------------------------------------------
    float sum[N][YTILE] = {};
    floatx4 sum4[N][YTILE] = {};

    //----------------------------------------------------
    // Fetch weight matrix B in interleaved K-split!
    // - Each thread (lane) is fetching 8 elements (A_Chunk)
    // - Each wave will fetch 64*8=> 512 elements (1024B)
    // - YTILE represents the number of column being serviced
    //   by wave
    // - Loop for fetching weight matrix (B) are unrolled
    //
    // Fetch activation matrix A from LDS
    // - Loop for fetching activation matrix (A) are unrolled
    //
    // Finally, do the matrix multiplication in an unrolled
    // fashion. This provides lot of food for compiler
    // scheduling.
    //
    // TODO: Logic below will only work when K is multiple of 8
    //----------------------------------------------------
    for (uint32_t k1 = 0; k1 < K; k1 += THRDS * A_CHUNK * UNRL) {
      bigType bigA[N][UNRL] = {};
      bigType bigB[YTILE][UNRL];

  #ifdef PCML
      if ((k1 == 0) || (k1 == kBase + kFit)) {  // load next chunk of A[] to LDS
        if (k1 != 0) kBase += kFit;
        __syncthreads();
        for (uint32_t k = 0; k < kFit; k += THRDS * _WvPrGrp * A_CHUNK) {
          uint32_t kOff = k + ((threadIdx.y * THRDS + threadIdx.x) * A_CHUNK);
          if (kBase + kOff >= Kap) break;
          if (kOff >= kFit) break;
          for (uint32_t n = 0; n < N; n++) {
            uint32_t k_in = kBase + n * Kap + kOff;
            uint32_t k_ot = n * kFit + kOff;
    #if defined(__gfx950__)
            __builtin_amdgcn_global_load_lds((int*)(&A[k_in]), (int*)(&s[k_ot]),
                                             16, 0, 0);
    #else
            *((bigType*)(&s[k_ot])) = *((bigType*)(&A[k_in]));
    #endif
          }
        }
        __syncthreads();
      }
      if (m >= M) continue;
  #endif

      // Fetch the weight matrix from memory!
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        const scalar_t* B_ = &B[min__(k_, K - A_CHUNK)];
        for (int y = 0; y < YTILE; y++)
          bigB[y][k2].h8 = (loadnt((scalar8*)(&B_[min__(y + m, M - 1) * Kbp])));
      }

      // Fetch activation matrix from either just LDS or from both LDS / memory
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        if (k_ >= K) break;
        for (int n = 0; n < N; n++) {
  #ifdef PCML
          bigA[n][k2] = *((const bigType*)(&(s[k_ - kBase + kFit * n])));
  #else
          if (k_ + Kap * n < max_lds_len)
            bigA[n][k2] = *((const bigType*)(&(s[k_ + Kap * n])));
          else
            bigA[n][k2] = *((const bigType*)(&(A[k_ + Kap * n])));
  #endif
        }
      }

      // Do the matrix multiplication in interleaved manner
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        for (uint32_t n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if constexpr (!use_mfma)
              for (uint32_t b = 0; b < A_CHUNK / 2; b++) {
                DOT2C(sum[n][y], bigA[n][k2].f[b], bigB[y][k2].f[b])
              }
            else
              for (uint32_t b = 0; b < A_CHUNK / 4; b++)
                sum4[n][y] = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(
                    bigA[n][k2].h4[b], bigB[y][k2].h4[b], sum4[n][y], 0, 0, 0);
          }
        }
      }
    }

  #ifdef PCML
    if (m >= M) {
      m += CuCount * _WvPrGrp * YTILE;
      kBase = 0;
      continue;
    }
  #endif

    //----------------------------------------------------
    // Final reduction step using shuffle
    //----------------------------------------------------
    if constexpr (!use_mfma) {
      for (int n = 0; n < N; n++) {
        for (int y = 0; y < YTILE; y++) {
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x118, 0xf, 0xf,
                                                1);  // row_shr8
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x114, 0xf, 0xf,
                                                1);  // row_shr4
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x112, 0xf, 0xf,
                                                1);  // row_shr2
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x111, 0xf, 0xf,
                                                1);  // row_shr1
  #if defined(__HIP__GFX9__)
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x142, 0xf, 0xf,
                                                1);  // ROW_BCAST15
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x143, 0xf, 0xf,
                                                1);  // ROW_BCAST31
  #else
          sum[n][y] += __shfl_xor(sum[n][y], 16);
  #endif
        }
      }

      if (threadIdx.x == (THRDS - 1)) {
        scalar_t biases[N][YTILE] = {};
        if (BIAS)
          for (int n = 0; n < N; n++) {
            for (int y = 0; y < YTILE; y++) {
              biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
            }
          }
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if (commitColumn[y]) {
              if constexpr (std::is_same_v<scalar_t, half>) {
                sum[n][y] += __half2float(biases[n][y]);
              } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
                sum[n][y] += __bfloat162float(biases[n][y]);
              }
              C[m + y + n * M] = __float2s<scalar_t>(sum[n][y]);
            }
          }
        }
      }
    } else {
  #ifdef __HIP__GFX9__
    #pragma unroll
      for (int n = 0; n < N; n++) {
    #pragma unroll
        for (int y = 0; y < YTILE; y++) {
          float accm = sum4[n][y][0];
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][1], 0x101, 0xf, 0xf,
                                           1);  // row_shl1
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][2], 0x102, 0xf, 0xf,
                                           1);  // row_shl2
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][3], 0x103, 0xf, 0xf,
                                           1);  // row_shl3
          accm += __builtin_amdgcn_mov_dpp(accm, 0x104, 0xf, 0xf,
                                           1);  // row_shl4
          accm += __builtin_amdgcn_mov_dpp(accm, 0x108, 0xf, 0xf,
                                           1);  // row_shl8
          accm = __builtin_amdgcn_mov_dpp(accm, 0x11f, 0xf, 0xf,
                                          1);  // row_shr15
          accm += __builtin_amdgcn_mov_dpp(accm, 0x142, 0xf, 0xf,
                                           1);  // ROW_BCAST15
          accm += __builtin_amdgcn_mov_dpp(accm, 0x143, 0xf, 0xf,
                                           1);  // ROW_BCAST31
          sum4[n][y][0] = accm;
        }
      }
      if (threadIdx.x == (THRDS - 1)) {
        scalar_t biases[N][YTILE] = {};
        if (BIAS)
          for (int n = 0; n < N; n++) {
            for (int y = 0; y < YTILE; y++) {
              biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
            }
          }
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if (commitColumn[y]) {
              sum4[n][y][0] += __bfloat162float(biases[n][y]);
              C[m + y + n * M] = __float2bfloat16(sum4[n][y][0]);
            }
          }
        }
      }
  #endif  // __HIP__GFX9__ (MFMA path)
    }

    m += CuCount * _WvPrGrp * YTILE;
    kBase = 0;

    // Check whether there will be fragmentation!
    // This will happen only for the last wave!
    if (m < M && (m + YTILE) >= M) {
      uint32_t startColumn = M - YTILE;
      for (uint32_t i = 0; i < (m - startColumn); i++) {
        commitColumn[i] = 0;
      }
      m = startColumn;
    }
  }
}
#else
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N>
__global__ void wvSplitK_hf_big_(const int K, const int Kbp, const int Kap,
                                 const int M, const int Bx, const int By,
                                 const scalar_t* B,
                                 const scalar_t* __restrict__ A,
                                 const scalar_t* __restrict__ BIAS, scalar_t* C,
                                 const int _WvPrGrp, const int CuCount) {
  UNREACHABLE_CODE;
}
#endif

// Find the min val of div2 that doesn't increase N/(div1*div2)
inline int mindiv(int N, int div1, int div2) {
  int nPrRnd = div1 * div2;
  int rnds[13];
  for (int i = 0; i < 13; i++) {
    rnds[i] = (N + nPrRnd - 1) / nPrRnd;
    nPrRnd -= div1;
  }
  for (int i = 12; i >= 0; i--)
    if (rnds[0] == rnds[i]) return (div2 - i);
  return 0;
}

// This version targets cases skinny where CUs are not filled
// Wave-SplitK is used with reduction done via atomics.
#if defined(__gfx950__)
  #define WVSPLITKRC_1KPASS
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N, int GrpsShrB, int CHUNKK, int DTRMNSTC>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    __attribute__((amdgpu_waves_per_eu(1, 1)))
    wvSplitKrc_(const int actlN, const int K, const int Kap, const int M,
                const int Bx, const int By, const scalar_t* __restrict__ A,
                const scalar_t* __restrict__ B,
                const scalar_t* __restrict__ BIAS, float* glbl, int* cntr,
                scalar_t* C, const int CuCount) {
  constexpr int NTILE = 16;
  constexpr int APAD = 1;
  constexpr int ASTRD = 64;
  constexpr int BPAD = 1;
  constexpr int WVLDS_ = THRDS * A_CHUNK / CHUNKK;
  constexpr int WVLDS = ((WVLDS_ + A_CHUNK * BPAD)) * YTILE;

  constexpr int max_lds_len = LDS_SIZE / 2;

  using scalar16 =
      __attribute__((__vector_size__((A_CHUNK * 2) * sizeof(float)))) float;
  using scalar8 =
      __attribute__((__vector_size__((A_CHUNK / 2) * sizeof(float)))) float;
  using half4 = __attribute__((__vector_size__(4 * sizeof(__bf16)))) __bf16;
  union bigType {
    scalar_t h[A_CHUNK];
    float f[A_CHUNK / 2];
    unsigned int i[A_CHUNK / 2];
    float2 f2[A_CHUNK / 4];
    unsigned long l[A_CHUNK / 4];
    double d[A_CHUNK / 4];
    half4 h4[A_CHUNK / 4];
    scalar8 h8;
  };
  using big4 = __attribute__((__vector_size__(4 * sizeof(bigType)))) __bf16;

  // The main-loop staging areas are separated from the split-K readback by a
  // __syncthreads(), so the readback may reuse all of LDS.
  __shared__ union {
    struct {
      scalar_t stg[WvPrGrp * WVLDS / GrpsShrB];
      scalar_t s[max_lds_len - WvPrGrp * WVLDS / GrpsShrB];
    } mainloop;
    scalar_t all[max_lds_len];
  } lds;
  auto& stg = lds.mainloop.stg;
  auto& s = lds.mainloop.s;
  unsigned int* myStg = (unsigned int*)(&stg[WVLDS * (threadIdx.y / GrpsShrB)]);

  #ifndef WVSPLITKRC_1KPASS
  constexpr int TUC_ = (THRDS * UNRL * A_CHUNK);
  // find biggest k size that fits padded into LDS
  constexpr uint32_t kFit__ = (max_lds_len - WvPrGrp * WVLDS / GrpsShrB) / N;
  constexpr uint32_t kFit_ = (kFit__ * ASTRD) / (APAD + ASTRD);
  uint32_t kFit = kFit_ - (kFit_ % TUC_);
  uint32_t kfitsPerRdc = (K + kFit - 1) / kFit;

  // find best k split to fill the CUs
  if (((K + kfitsPerRdc * kFit - 1) / (kfitsPerRdc * kFit)) * numCuWithFullK <=
      CuCount)
    while (true) {
      while (kFit > TUC_) {
        uint32_t kFit_ = kFit - TUC_;
        if (((K + (kfitsPerRdc * kFit_ - 1)) / (kfitsPerRdc * kFit_)) *
                numCuWithFullK >
            CuCount)
          break;
        kFit = kFit_;
      }
      if (((K + ((kfitsPerRdc - 1) * kFit - 1)) / ((kfitsPerRdc - 1) * kFit)) *
              numCuWithFullK <=
          CuCount)
        kfitsPerRdc--;
      else
        break;
    }
  #else
  int constexpr kFit = 512 / CHUNKK;
  int constexpr kfitsPerRdc = 1;
  #endif

  bool doRdc = true;  // Assuming (kfitsPerRdc * kFit < K) is always true
  uint32_t numCuWithFullK =
      ((M + (WvPrGrp * YTILE / GrpsShrB) - 1) / (WvPrGrp * YTILE / GrpsShrB));
  uint32_t Mmod = numCuWithFullK * (WvPrGrp * YTILE / GrpsShrB);

  // given above k-split, find this wave's position
  uint32_t kFitPdd = kFit * CHUNKK + ((kFit * CHUNKK) / ASTRD) * APAD;
  uint32_t m0 = (blockIdx.x * WvPrGrp / GrpsShrB) * YTILE;
  uint32_t m1 = ((threadIdx.y % WvPrGrp) / GrpsShrB) * YTILE;
  uint32_t m = (m0 + m1) % Mmod;
  const uint32_t k_str = (m0 / Mmod) * kFit * kfitsPerRdc;
  uint32_t k_end = (m0 / Mmod + 1) * kFit * kfitsPerRdc;
  const uint32_t k_rnd = (K + kFit * kfitsPerRdc - 1) / (kFit * kfitsPerRdc);

  scalar8 sum4[N / NTILE / GrpsShrB][1] = {0};
  bigType bigB_[YTILE / GrpsShrB / CHUNKK][UNRL];
  const uint32_t bLoader = (threadIdx.y % GrpsShrB);
  uint32_t kBase = 0;
  if (k_str >= K) return;
  if (m >= Mmod) return;

  bool noreloada = false;
  constexpr bool FAST_UNSAFE_RDC_INIT = false;

  #ifdef WVSPLITKRC_1KPASS
  // Early glbl init, B[] loading, if 1KPASS
  if constexpr (FAST_UNSAFE_RDC_INIT) {
    if (m + (threadIdx.x % 16) < M)
      if (doRdc)
        if (k_str == 0) {
          int mindx = m + (threadIdx.x % 16);
          int nindx_ = (0 + (threadIdx.x / 16) * 4) + 0 * NTILE +
                       (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
          int adr_ = mindx + M * nindx_ / 4;
          __scoped_atomic_store_n(&cntr[adr_], 0, __ATOMIC_RELAXED,
                                  __MEMORY_SCOPE_DEVICE);
          for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
            for (uint32_t j = 0; j < 4; j++) {
              int nindx = (j + (threadIdx.x / 16) * 4) + nt * NTILE +
                          (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
              int adr = mindx + M * nindx;
              __scoped_atomic_store_n(&glbl[adr], 0, __ATOMIC_RELAXED,
                                      __MEMORY_SCOPE_DEVICE);
            }
          }
        }
  }

    // Load first B[] chunk
    #pragma unroll
  for (uint32_t k2 = 0; k2 < UNRL; k2++) {
    uint32_t k = k_str + k2 * THRDS * A_CHUNK;
    uint32_t k_ = k + (threadIdx.x % (THRDS / CHUNKK)) * A_CHUNK;
    const scalar_t* B_ = &B[min__(k_, K - A_CHUNK)];
    #pragma unroll
    for (uint32_t y = 0; y < YTILE / GrpsShrB; y += CHUNKK)
      bigB_[y / CHUNKK][k2].h8 = (loadnt(
          (scalar8*)(&B_[min__((y + threadIdx.x / (THRDS / CHUNKK)) * GrpsShrB +
                                   bLoader + m,
                               M - 1) *
                         K])));
  }
  {
  #else
  while (m < Mmod) {
  #endif

  #ifndef WVSPLITKRC_1KPASS
    if constexpr (FAST_UNSAFE_RDC_INIT) {
      if (m + (threadIdx.x % 16) < M)
        if (doRdc)
          if (k_str == 0) {
            int mindx = m + (threadIdx.x % 16);
            int nindx_ = (0 + (threadIdx.x / 16) * 4) + 0 * NTILE +
                         (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
            int adr_ = mindx + M * nindx_ / 4;
            __scoped_atomic_store_n(&cntr[adr_], 0, __ATOMIC_RELAXED,
                                    __MEMORY_SCOPE_DEVICE);
            for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
              for (uint32_t j = 0; j < 4; j++) {
                int nindx = (j + (threadIdx.x / 16) * 4) + nt * NTILE +
                            (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
                int adr = mindx + M * nindx;
                __scoped_atomic_store_n(&glbl[adr], 0, __ATOMIC_RELAXED,
                                        __MEMORY_SCOPE_DEVICE);
              }
            }
          }
    }

  #endif

  #ifndef WVSPLITKRC_1KPASS
    for (uint32_t k1 = k_str; k1 < k_end; k1 += THRDS * A_CHUNK * UNRL) {
  #else
    const uint32_t k1 = k_str;
    {
  #endif
  #ifndef WVSPLITKRC_1KPASS
      const bool reloada = (!noreloada) &&
                           ((k1 == k_str) || (k1 == k_str + kBase + kFit)) &&
                           (k1 < k_end);
      // load next chunk of A[] to LDS
      if (reloada) {
        if (k1 != k_str) kBase += kFit;
        __syncthreads();
  #else
      const bool reloada = (!noreloada) &&
                           ((k1 == k_str) || (k1 == k_str + kBase + kFit)) &&
                           (k1 < k_end);
      if (reloada) {
  #endif
        constexpr int sprdN = 4;
        const uint32_t thrd = threadIdx.x % (THRDS / CHUNKK);

  #ifndef WVSPLITKRC_1KPASS
    #pragma unroll
        for (int k = 0; k < kFit;
             k += (THRDS * (WvPrGrp / sprdN) * A_CHUNK) / CHUNKK) {
  #else
        const unsigned int k = 0;
        {
  #endif
          unsigned int kOff = k + (thrd * A_CHUNK);
          unsigned int kOffcp = min__(K - A_CHUNK, k_str + kOff);
          for (unsigned int n = 0; n < N; n += CHUNKK * sprdN) {
            __builtin_amdgcn_global_load_lds(
                (int*)(&A[min__(Kap * actlN - A_CHUNK,
                                kOffcp + Kap * (n / CHUNKK +
                                                (N / CHUNKK) * (threadIdx.x /
                                                                (64 / CHUNKK)) +
                                                (threadIdx.y % sprdN)))]),
                (int*)(&s[(k +
                           kFitPdd * ((n / CHUNKK) + (threadIdx.y % sprdN)))]),
                16, 0, 0);
          }

          // Stage loaded B[] to LDS for MFMA swizzling...
          for (uint32_t k2 = 0; k2 < UNRL; k2++) {
            uint32_t k = k1 + k2 * THRDS * A_CHUNK;
            uint32_t k_ = k + (threadIdx.x % (THRDS / CHUNKK)) * A_CHUNK;
            const bool oob_k = (k_ >= K);
            for (uint32_t y = 0; y < YTILE / GrpsShrB; y += CHUNKK) {
              uint32_t idx =
                  (threadIdx.x % (THRDS / CHUNKK)) * 4 +
                  ((y + threadIdx.x / (THRDS / CHUNKK)) * GrpsShrB + bLoader) *
                      ((THRDS / CHUNKK + BPAD) * 4);
              // zero out if oob
              *((scalar8*)&myStg[idx]) =
                  (oob_k)  // TODO: ever necessary (y*GrpsShrB+bLoader+m>=M) ?
                      ? 0
                      : bigB_[y / CHUNKK][k2].h8;
            }
          }
        }
      }
    }
  #ifndef WVSPLITKRC_1KPASS
    // Fire load of next B[] chunk...
    if ((k1 + THRDS * A_CHUNK * UNRL < k_end) &&
        (k1 + THRDS * A_CHUNK * UNRL < K))
    #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + THRDS * A_CHUNK * UNRL + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        const scalar_t* B_ = &B[min__(k_, K - A_CHUNK)];
    #pragma unroll
        for (uint32_t y = 0; y < YTILE / GrpsShrB; y += CHUNKK)
          bigB_[y / CHUNKK][k2].h8 = (loadnt(
              (scalar8*)(&B_[min__((y + threadIdx.x / (THRDS / CHUNKK)) *
                                           GrpsShrB +
                                       bLoader + m,
                                   M - 1) *
                             K])));
      }
  #endif

    // B[] staging is cooperative across GrpsShrB, so sync here before reading
    // back. This wait is currently inserted by compiler, but not guaranteed.
    asm volatile("s_waitcnt 0");
    __syncthreads();

    // read back B[] swizzled for MFMA...
    bigType bigB[YTILE / CHUNKK][UNRL];
    for (uint32_t k2 = 0; k2 < UNRL; k2++) {
      for (uint32_t y = 0; y < YTILE / CHUNKK; y++) {
        unsigned int idx =
            (threadIdx.x % YTILE) * ((THRDS / CHUNKK + BPAD) * 4) +
            (threadIdx.x / YTILE) * 4 + y * 16;
        bigB[y][k2].h8 = *((scalar8*)&myStg[idx]);
      }
    }

    // rReadback A[] swizzled for MFMA...
    bigType bigA[N / GrpsShrB / CHUNKK][UNRL];
  #pragma unroll
    for (uint32_t k2 = 0; k2 < UNRL; k2++) {
      uint32_t k = k1 + k2 * THRDS * A_CHUNK - kBase - k_str;
  #pragma unroll
      for (uint32_t nt = 0; nt < N / GrpsShrB; nt += NTILE)
  #pragma unroll
        for (uint32_t n = 0; n < NTILE / CHUNKK; n++) {
          uint32_t idxa =
              ((nt + (N / GrpsShrB) * (threadIdx.y % GrpsShrB)) % (N / CHUNKK) +
               (threadIdx.x % NTILE)) *
                  kFitPdd +
              ((nt + (N / GrpsShrB) * (threadIdx.y % GrpsShrB)) /
               (N / CHUNKK)) *
                  A_CHUNK * (64 / CHUNKK) +
              A_CHUNK * ((threadIdx.x / NTILE) + n * 4) + k;
          bigA[nt / CHUNKK + n][k2] = *((const bigType*)(&(s[idxa])));
        }
    }

    // Do the MFMAs
  #pragma unroll
    for (uint32_t k2 = 0; k2 < UNRL; k2++) {
  #pragma unroll
      for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
  #pragma unroll
        for (uint32_t j = 0; j < YTILE / CHUNKK; j++) {
          if constexpr (std::is_same_v<scalar_t, half>) {
            sum4[nt][0] = __builtin_amdgcn_mfma_f32_16x16x32_f16(
                bigA[nt * (YTILE / CHUNKK) + j][k2].h8, bigB[j][k2].h8,
                sum4[nt][0], 0, 0, 0);
          } else {  // bf16
            sum4[nt][0] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
                bigA[nt * (YTILE / CHUNKK) + j][k2].h8, bigB[j][k2].h8,
                sum4[nt][0], 0, 0, 0);
          }
        }
      }
    }
  }

  union flt4 {
    scalar8 s8;
    float2 f2[2];
    float4 f4;
  };
  if (m + (threadIdx.x % 16) < M) {
    int my_cntr;
    int mindx = m + (threadIdx.x % 16);
    int g_mindx = m * 4 + (threadIdx.x % 64);  // coalesced atomic reduction
    scalar_t biases[N / NTILE / GrpsShrB][4] = {};
    // Atomic add the output, read biases
    for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
      int g_nindx =
          (nt * NTILE + (N / GrpsShrB) * (threadIdx.y % GrpsShrB)) / 4;
      int g_adr = g_mindx * 4 + 0 + M * g_nindx * 4;
      if (DTRMNSTC) {
        flt4 flt4_ = {.s8 = sum4[nt][0]};
        __scoped_atomic_store((float2*)&glbl[g_adr + M * N * (m0 / Mmod)],
                              &flt4_.f2[0], __ATOMIC_RELAXED,
                              __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_store((float2*)&glbl[g_adr + 2 + M * N * (m0 / Mmod)],
                              &flt4_.f2[1], __ATOMIC_RELAXED,
                              __MEMORY_SCOPE_DEVICE);
      } else {
        for (uint32_t j = 0; j < 4; j++)
          atomicAdd((&glbl[g_adr + j]), sum4[nt][0][j]);
      }
    }

    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __atomic_signal_fence(__ATOMIC_SEQ_CST);

    int nindx_ = (0 + (threadIdx.x / 16) * 4) + 0 * NTILE +
                 (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
    int adr_ = mindx + M * nindx_ / 4;
    my_cntr = atomicAdd(&cntr[adr_], 1);

    // make sure LDS is free for write out staging
    if (DTRMNSTC) __syncthreads();

    // Update the complete counter
    flt4 vals[N / NTILE / GrpsShrB] = {};
    // If we're the last k-shard, read back the value and convert...
    if (my_cntr + 1 == k_rnd) {
      cntr[adr_] = 0;  // clear for next round
      if constexpr (DTRMNSTC) {
        constexpr uint32_t NT = N / NTILE / GrpsShrB;
        // The readback stages k-shard partials through LDS, which bounds how
        // many shards may be in flight at once.
        constexpr uint32_t LDS_F4 =
            max_lds_len * sizeof(scalar_t) / sizeof(float4);
        constexpr uint32_t KSBMAX = LDS_F4 / (THRDS * 4 * NT);
        static_assert(KSBMAX >= 1, "LDS cannot stage even one k-shard");
        const uint32_t KSB = (k_rnd < KSBMAX) ? k_rnd : KSBMAX;

        // First batch is peeled; it is the only batch for most shapes.
  #pragma unroll
        for (uint32_t kb = 0; kb < KSB; kb++) {
          for (uint32_t nt = 0; nt < NT; nt++) {
            int g_nindx =
                (nt * NTILE + (N / GrpsShrB) * (threadIdx.y % GrpsShrB)) / 4;
            int g_adr = g_mindx * 4 + 0 + M * g_nindx * 4;
            __builtin_amdgcn_global_load_lds(
                (float4*)(&glbl[g_adr + M * N * kb]),
                &(((float4*)lds.all)[(threadIdx.y * THRDS) + kb * THRDS * 4 +
                                     nt * THRDS * 4 * KSB]),
                16, 0, 0);
          }
        }
        if (BIAS)  // overlaps the DMAs above
          for (uint32_t nt = 0; nt < NT; nt++) {
            for (uint32_t j = 0; j < 4; j++) {
              int nindx = (j + (threadIdx.x / 16) * 4) + nt * NTILE +
                          (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
              biases[nt][j] = BIAS[(mindx % Bx) + (nindx % By) * Bx];
            }
          }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        for (uint32_t kb = 0; kb < KSB; kb++) {
          for (uint32_t nt = 0; nt < NT; nt++) {
            vals[nt].f4 +=
                ((float4*)lds.all)[(threadIdx.x + threadIdx.y * THRDS) +
                                   kb * THRDS * 4 + nt * THRDS * 4 * KSB];
          }
        }

        for (uint32_t ks0 = KSB; ks0 < k_rnd; ks0 += KSB) {
          const uint32_t ksn = (k_rnd - ks0 < KSB) ? (k_rnd - ks0) : KSB;
          // prior reads must retire before the staging is overwritten
          asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
          for (uint32_t kb = 0; kb < ksn; kb++) {
            for (uint32_t nt = 0; nt < NT; nt++) {
              int g_nindx =
                  (nt * NTILE + (N / GrpsShrB) * (threadIdx.y % GrpsShrB)) / 4;
              int g_adr = g_mindx * 4 + 0 + M * g_nindx * 4;
              __builtin_amdgcn_global_load_lds(
                  (float4*)(&glbl[g_adr + M * N * (ks0 + kb)]),
                  &(((float4*)lds.all)[(threadIdx.y * THRDS) + kb * THRDS * 4 +
                                       nt * THRDS * 4 * KSB]),
                  16, 0, 0);
            }
          }
          asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
          for (uint32_t kb = 0; kb < ksn; kb++) {
            for (uint32_t nt = 0; nt < NT; nt++) {
              vals[nt].f4 +=
                  ((float4*)lds.all)[(threadIdx.x + threadIdx.y * THRDS) +
                                     kb * THRDS * 4 + nt * THRDS * 4 * KSB];
            }
          }
        }
      } else {
        for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
          int g_nindx =
              (nt * NTILE + (N / GrpsShrB) * (threadIdx.y % GrpsShrB)) / 4;
          int g_adr = g_mindx * 4 + 0 + M * g_nindx * 4;
          vals[nt].f4 = *(float4*)(&glbl[g_adr]);
          *(float4*)(&glbl[g_adr]) = {};  // clear out for next round
        }
        if (BIAS)
          for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
            for (uint32_t j = 0; j < 4; j++) {
              int nindx = (j + (threadIdx.x / 16) * 4) + nt * NTILE +
                          (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
              biases[nt][j] = BIAS[(mindx % Bx) + (nindx % By) * Bx];
            }
          }
      }
      __builtin_amdgcn_sched_barrier(0);
      for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
        for (uint32_t j = 0; j < 4; j++) {
          int nindx = (j + (threadIdx.x / 16) * 4) + nt * NTILE +
                      (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
          if (nindx < actlN) {
            int adr = mindx + M * nindx;
            if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
              vals[nt].s8[j] += __bfloat162float(biases[nt][j]);
              C[adr] = __float2bfloat16(vals[nt].s8[j]);
            } else {
              vals[nt].s8[j] += __half2float(biases[nt][j]);
              C[adr] = __float2half(vals[nt].s8[j]);
            }
          }
        }
      }
    }

  #ifndef WVSPLITKRC_1KPASS
    m0 += CuCount * WvPrGrp * YTILE / GrpsShrB;
    m = (m0 + m1) % Mmod;
    k_str = (m0 / Mmod) * kFit * kfitsPerRdc;
    k_end = (m0 / Mmod + 1) * kFit * kfitsPerRdc;
    if (k_str >= K) break;
    kBase = 0;
  #endif
  }
}
#else
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N, int GrpsShrB, int CHUNKK, int DTRMNSTC>
__global__ void wvSplitKrc_(const int actlN, const int K, const int Kap,
                            const int M, const int Bx, const int By,
                            const scalar_t* B, const scalar_t* __restrict__ A,
                            const scalar_t* __restrict__ BIAS, float* glbl,
                            int* cntr, scalar_t* C, const int CuCount) {
  UNREACHABLE_CODE;
}
#endif  // defined(__HIP__GFX9__) TODO: Add NAVI support

#if defined(__HIP__MI3XX__) || defined(__GFX12__) || defined(__HIP__GFX117X__)
template <typename scalar_t, typename fp8_t, int THRDS, int YTILE, int WvPrGrp,
          int A_CHUNK, int UNRL, int N>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    wvSplitKQ_hf_sml_(const int K, const int Kap, const int Kbp, const int M,
                      const int Bx, const int By, const fp8_t* B,
                      const fp8_t* __restrict__ A,
                      const scalar_t* __restrict__ BIAS, scalar_t* C,
                      const float* __restrict__ s_A,
                      const float* __restrict__ s_B, const int _WvPrGrp,
                      const int CuCount) {
  constexpr int max_lds_len = LDS_SIZE;
  using scalar8 =
      __attribute__((__vector_size__((A_CHUNK / 4) * sizeof(float)))) float;
  using intx2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;
  using intx4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
  union bigType {
    char f8[A_CHUNK];
    char2 c2[A_CHUNK / 2];
    scalar_t h[A_CHUNK / 2];
    float f[A_CHUNK / 4];
    int i[A_CHUNK / 4];
    long l[A_CHUNK / 8];
    intx4 l2[A_CHUNK / 16];
    scalar8 h8;
  };

  __shared__ fp8_t s[max_lds_len];

  for (uint32_t k = (threadIdx.y * THRDS + threadIdx.x) * A_CHUNK;
       k < min__(Kap * N, max_lds_len); k += THRDS * WvPrGrp * A_CHUNK) {
  #if defined(__gfx950__)
    __builtin_amdgcn_global_load_lds((int*)(&A[k]), (int*)(&s[k]), 16, 0, 0);
  #else
    *((bigType*)(&s[k])) = *((bigType*)(&A[k]));
  #endif
  }
  asm volatile("s_waitcnt vmcnt(0)");
  __syncthreads();

  if (threadIdx.y >= _WvPrGrp) return;

  uint32_t m = (blockIdx.x * _WvPrGrp + (threadIdx.y % _WvPrGrp)) * YTILE;

  float sA = *s_A;
  float sB = *s_B;

  while (m < M) {
  #if defined(__GFX12__) || defined(__HIP__GFX117X__)
    // gfx12: per-lane scalar accumulation via v_dot4_f32_fp8_fp8
    float sum[N][YTILE] = {};
  #else
    // gfx9: MFMA accumulation
    scalar8 sum[N][YTILE] = {};
  #endif
    for (uint32_t k1 = 0; k1 < K; k1 += THRDS * A_CHUNK * UNRL) {
      bigType bigA[N][UNRL] = {};
      bigType bigB[YTILE][UNRL];

      // Fetch the weight matrix from memory!
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        const fp8_t* B_ = &B[min__(k_, K - A_CHUNK)];
  #pragma unroll
        for (uint32_t y = 0; y < YTILE; ++y) {
          bigB[y][k2].h8 = (loadnt((scalar8*)(&B_[min__(y + m, M - 1) * Kbp])));
        }
      }

  // Fetch activation matrix from either just LDS or from both LDS / memory
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        if (k_ >= K) break;
        for (int n = 0; n < N; n++) {
          bigA[n][k2] = *((const bigType*)(&(s[k_ + Kap * n])));
        }
      }

  // Do the matrix multiplication in interleaved manner
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        for (uint32_t n = 0; n < N; n++) {
  #if defined(__GFX12__) || defined(__HIP__GFX117X__)
          // gfx12: 4 x dot4 per A_CHUNK=16 bytes (4 FP8 per dot4)
          for (int y = 0; y < YTILE; ++y) {
    #pragma unroll
            for (int i = 0; i < A_CHUNK / 4; i++) {
              sum[n][y] = __builtin_amdgcn_dot4_f32_fp8_fp8(
                  bigA[n][k2].i[i], bigB[y][k2].i[i], sum[n][y]);
            }
          }
  #else
          // gfx9: MFMA path
          for (int i = 0; i < A_CHUNK; i += 8) {
            for (int y = 0; y < YTILE; ++y) {
              sum[n][y] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                  bigA[n][k2].l[i / 8], bigB[y][k2].l[i / 8], sum[n][y], 0, 0,
                  0);
            }
          }
  #endif
        }
      }
    }

    // Final reduction
  #if defined(__GFX12__) || defined(__HIP__GFX117X__)
    // gfx12 wave32: DPP row_shr within 16-lane rows + cross-row shuffle
    for (int n = 0; n < N; n++) {
      for (int y = 0; y < YTILE; y++) {
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:8 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:4 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:2 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:1 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        sum[n][y] += __shfl_xor(sum[n][y], 16);
      }
    }
  #else
    // gfx9 MFMA reduction
    for (int n = 0; n < N; n++) {
      for (int y = 0; y < YTILE; y++) {
        float accm0 = sum[n][y][0];
        accm0 += __builtin_amdgcn_mov_dpp(sum[n][y][1], 0x101, 0xf, 0xf,
                                          1);  // row_shl1
        accm0 += __builtin_amdgcn_mov_dpp(sum[n][y][2], 0x102, 0xf, 0xf,
                                          1);  // row_shl2
        accm0 += __builtin_amdgcn_mov_dpp(sum[n][y][3], 0x103, 0xf, 0xf,
                                          1);  // row_shl3
        accm0 += __shfl_down(accm0, 20);
        accm0 += __shfl_down(accm0, 40);
        sum[n][y][0] = accm0;
      }
    }
  #endif

    const bool writeback_lane =
  #if defined(__GFX12__) || defined(__HIP__GFX117X__)
        threadIdx.x == (THRDS - 1);
  #else
        threadIdx.x == 0;
  #endif
    if (writeback_lane) {
      scalar_t biases[N][YTILE] = {};
      if (BIAS)
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
          }
        }
      for (int n = 0; n < N; n++) {
        for (int y = 0; y < YTILE; y++) {
          if (y + m >= M) break;  // To avoid mem access fault.
  #if defined(__GFX12__) || defined(__HIP__GFX117X__)
          float result = sum[n][y] * sA * sB;
  #else
          float result = sum[n][y][0] * sA * sB;
  #endif
          if constexpr (std::is_same_v<scalar_t, half>) {
            result += __half2float(biases[n][y]);
          } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
            result += __bfloat162float(biases[n][y]);
          }
          C[m + y + n * M] = __float2s<scalar_t>(result);
        }
      }
    }

    m += CuCount * _WvPrGrp * YTILE;
  }
}
#else   // !__HIP__MI3XX__ && !__GFX12__ && !__HIP__GFX117X__
template <typename scalar_t, typename fp8_t, int THRDS, int YTILE, int WvPrGrp,
          int A_CHUNK, int UNRL, int N>
__global__ void wvSplitKQ_hf_sml_(const int K, const int Kap, const int Kbp,
                                  const int M, const int Bx, const int By,
                                  const fp8_t* B, const fp8_t* __restrict__ A,
                                  const scalar_t* __restrict__ BIAS,
                                  scalar_t* C, const float* __restrict__ s_A,
                                  const float* __restrict__ s_B,
                                  const int _WvPrGrp, const int CuCount) {
  UNREACHABLE_CODE;
}
#endif  // __HIP__MI3XX__ || __GFX12__ || __HIP__GFX117X__

#if defined(__HIP__MI3XX__) || defined(__GFX12__) || defined(__HIP__GFX117X__)
template <typename scalar_t, typename fp8_t, int THRDS, int YTILE, int WvPrGrp,
          int A_CHUNK, int UNRL, int N>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    wvSplitKQ_hf_(const int K, const int Kap, const int Kbp, const int M,
                  const int Bx, const int By, const fp8_t* B,
                  const fp8_t* __restrict__ A,
                  const scalar_t* __restrict__ BIAS, scalar_t* C,
                  const float* __restrict__ s_A, const float* __restrict__ s_B,
                  const int _WvPrGrp, const int CuCount) {
  constexpr int max_lds_len = LDS_SIZE;
  using scalar8 =
      __attribute__((__vector_size__((A_CHUNK / 4) * sizeof(float)))) float;
  using intx2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;
  using intx4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
  union bigType {
    char f8[A_CHUNK];
    char2 c2[A_CHUNK / 2];
    scalar_t h[A_CHUNK / 2];
    float f[A_CHUNK / 4];
    int i[A_CHUNK / 4];
    long l[A_CHUNK / 8];
    intx4 l2[A_CHUNK / 16];
    scalar8 h8;
  };

  __shared__ fp8_t s[max_lds_len];

  for (uint32_t k = (threadIdx.y * THRDS + threadIdx.x) * A_CHUNK;
       k < min__(Kap * N, max_lds_len); k += THRDS * WvPrGrp * A_CHUNK) {
  #if defined(__gfx950__)
    __builtin_amdgcn_global_load_lds((int*)(&A[k]), (int*)(&s[k]), 16, 0, 0);
  #else
    *((bigType*)(&s[k])) = *((bigType*)(&A[k]));
  #endif
  }
  asm volatile("s_waitcnt vmcnt(0)");
  __syncthreads();

  if (threadIdx.y >= _WvPrGrp) return;

  uint32_t m = (blockIdx.x * _WvPrGrp + (threadIdx.y % _WvPrGrp)) * YTILE;

  float sA = *s_A;
  float sB = *s_B;

  while (m < M) {
  #if defined(__GFX12__) || defined(__HIP__GFX117X__)
    // gfx12: per-lane scalar accumulation via v_dot4_f32_fp8_fp8
    float sum[N][YTILE] = {};
  #else
    // gfx9: MFMA accumulation
    scalar8 sum[N][YTILE] = {};
  #endif
    for (uint32_t k1 = 0; k1 < K; k1 += THRDS * A_CHUNK * UNRL) {
      bigType bigA[N][UNRL] = {};
      bigType bigB[YTILE][UNRL];

      // Fetch the weight matrix from memory!
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        const fp8_t* B_ = &B[min__(k_, K - A_CHUNK)];
        for (int y = 0; y < YTILE; ++y) {
          bigB[y][k2].h8 = (loadnt((scalar8*)(&B_[min__(y + m, M - 1) * Kbp])));
        }
      }

  // Fetch activation matrix from either just LDS or from both LDS / memory
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        if (k_ >= K) break;
        for (int n = 0; n < N; n++) {
          if (k_ + Kap * n < max_lds_len)
            bigA[n][k2] = *((const bigType*)(&(s[k_ + Kap * n])));
          else
            bigA[n][k2] = *((const bigType*)(&(A[k_ + Kap * n])));
        }
      }

  // Do the matrix multiplication in interleaved manner
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        for (uint32_t n = 0; n < N; n++) {
  #if defined(__GFX12__) || defined(__HIP__GFX117X__)
          // gfx12: 4 x dot4 per A_CHUNK=16 bytes (4 FP8 per dot4)
          for (int y = 0; y < YTILE; ++y) {
    #pragma unroll
            for (int i = 0; i < A_CHUNK / 4; i++) {
              sum[n][y] = __builtin_amdgcn_dot4_f32_fp8_fp8(
                  bigA[n][k2].i[i], bigB[y][k2].i[i], sum[n][y]);
            }
          }
  #else
          // gfx9: MFMA path
          for (int i = 0; i < A_CHUNK; i += 8) {
            for (int y = 0; y < YTILE; ++y) {
              sum[n][y] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                  bigA[n][k2].l[i / 8], bigB[y][k2].l[i / 8], sum[n][y], 0, 0,
                  0);
            }
          }
  #endif
        }
      }
    }

    // Final reduction
  #if defined(__GFX12__) || defined(__HIP__GFX117X__)
    // gfx12 wave32: DPP row_shr within 16-lane rows + cross-row shuffle
    for (int n = 0; n < N; n++) {
      for (int y = 0; y < YTILE; y++) {
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:8 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:4 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:2 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:1 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        sum[n][y] += __shfl_xor(sum[n][y], 16);
      }
    }
  #else
    // gfx9 MFMA reduction
    for (int n = 0; n < N; n++) {
      for (int y = 0; y < YTILE; y++) {
        float accm0 = sum[n][y][0];
        accm0 += __builtin_amdgcn_mov_dpp(sum[n][y][1], 0x101, 0xf, 0xf,
                                          1);  // row_shl1
        accm0 += __builtin_amdgcn_mov_dpp(sum[n][y][2], 0x102, 0xf, 0xf,
                                          1);  // row_shl2
        accm0 += __builtin_amdgcn_mov_dpp(sum[n][y][3], 0x103, 0xf, 0xf,
                                          1);  // row_shl3
        accm0 += __shfl_down(accm0, 20);
        accm0 += __shfl_down(accm0, 40);
        sum[n][y][0] = accm0;
      }
    }
  #endif

    const bool writeback_lane =
  #if defined(__GFX12__) || defined(__HIP__GFX117X__)
        threadIdx.x == (THRDS - 1);
  #else
        threadIdx.x == 0;
  #endif
    if (writeback_lane) {
      scalar_t biases[N][YTILE] = {};
      if (BIAS)
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
          }
        }
      for (int n = 0; n < N; n++) {
        for (int y = 0; y < YTILE; y++) {
          if (y + m >= M) break;  // To avoid mem access fault.
  #if defined(__GFX12__) || defined(__HIP__GFX117X__)
          float result = sum[n][y] * sA * sB;
  #else
          float result = sum[n][y][0] * sA * sB;
  #endif
          if constexpr (std::is_same_v<scalar_t, half>) {
            result += __half2float(biases[n][y]);
          } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
            result += __bfloat162float(biases[n][y]);
          }
          C[m + y + n * M] = __float2s<scalar_t>(result);
        }
      }
    }

    m += CuCount * _WvPrGrp * YTILE;
  }
}
#else   // !__HIP__MI3XX__ && !__GFX12__ && !__HIP__GFX117X__
template <typename scalar_t, typename fp8_t, int THRDS, int YTILE, int WvPrGrp,
          int A_CHUNK, int UNRL, int N>
__global__ void wvSplitKQ_hf_(const int K, const int Kap, const int Kbp,
                              const int M, const int Bx, const int By,
                              const fp8_t* B, const fp8_t* __restrict__ A,
                              const scalar_t* __restrict__ BIAS, scalar_t* C,
                              const float* __restrict__ s_A,
                              const float* __restrict__ s_B, const int _WvPrGrp,
                              const int CuCount) {
  UNREACHABLE_CODE;
}
#endif  // __HIP__MI3XX__ || __GFX12__ || __HIP__GFX117X__

// Do not leak this into the including translation units: skinny_gemms_int4.cuh
// defines its own LDS_SIZE (64 KiB, no gfx950 case), so a shared TU must
// never pick up one definition from the other by accident.
#undef LDS_SIZE
