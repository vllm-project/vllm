// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Fused HyperConnection (Qwen4) down+SiLU/inject and up+gate-mix for devices
// with compute capability 7.5 or newer, with float16 and bfloat16 element
// types.
//
// Shapes (Qwen4-35B-A3B):
//   hidden = 2048, hc_count = 4, hyper_hidden = 8192, hc_lowrank = 256
//   down weight: [rank + hc (padded), 8192] (combine) or [rank, 8192]
//   up   weight: [8192, 256]
//
// WMMA kernels use HMMA for float16 on compute capability 7.5+ and BF16 MMA
// for bfloat16 on compute capability 8.0+. The host launcher selects the BF16
// MMA path or the scalar fallback at runtime from the device's major version;
// the device-side __CUDA_ARCH__ guard only omits the MMA body for older
// targets (reaching it there traps). Small-M (decode / CUDA graph,
// 1 <= M <= 32) down projection is split-K: one 2D grid launch over output
// tiles and split-K tiles, followed by a small reduction+SiLU kernel that also
// splits the injection columns. The up projection fuses the four stream gates
// and sigmoid-weighted mean into the GEMM epilogue. Prefill-sized batches
// (M > 32) use the fused up+gate-mix kernel with larger M tiles.
//
// Bit-level behaviour mirrors the eager path:
//   * GEMM result is rounded to the element dtype (like F.linear).
//   * down: lowrank = SiLU(round(x) / hc); injection = round(x).
//   * up: gate = round(gemm); out = mean_s(sigmoid(gate_s) * xn_s) in FP32.

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "../core/registration.h"
#include "../torch_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdlib>
#include <limits>
#include <optional>

namespace hc_qwen4 {

using namespace nvcuda;

constexpr int kK = 8192;
constexpr int kRank = 256;
constexpr int kHC = 4;
constexpr int kHidden = 2048;
constexpr int kNPad = 272;

template <typename T>
struct ElemTraits;

template <>
struct ElemTraits<__half> {
  static __device__ __forceinline__ float to_float(__half v) {
    return __half2float(v);
  }
  static __device__ __forceinline__ __half from_float(float v) {
    return __float2half_rn(v);
  }
  static __device__ __forceinline__ void unpack8(uint4 v, float out[8]) {
    const unsigned int w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[2 * i] =
          __half2float(__ushort_as_half((unsigned short)(w[i] & 0xffffu)));
      out[2 * i + 1] =
          __half2float(__ushort_as_half((unsigned short)(w[i] >> 16)));
    }
  }
  static __device__ __forceinline__ uint4 pack8(const float in[8]) {
    unsigned int w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      unsigned int lo =
          (unsigned int)__half_as_ushort(__float2half_rn(in[2 * i]));
      unsigned int hi =
          (unsigned int)__half_as_ushort(__float2half_rn(in[2 * i + 1]));
      w[i] = lo | (hi << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
  }
};

template <>
struct ElemTraits<__nv_bfloat16> {
  static __device__ __forceinline__ float to_float(__nv_bfloat16 v) {
    return __bfloat162float(v);
  }
  static __device__ __forceinline__ __nv_bfloat16 from_float(float v) {
    return __float2bfloat16_rn(v);
  }
  static __device__ __forceinline__ void unpack8(uint4 v, float out[8]) {
    const unsigned int w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[2 * i] = __bfloat162float(
          __ushort_as_bfloat16((unsigned short)(w[i] & 0xffffu)));
      out[2 * i + 1] =
          __bfloat162float(__ushort_as_bfloat16((unsigned short)(w[i] >> 16)));
    }
  }
  static __device__ __forceinline__ uint4 pack8(const float in[8]) {
    unsigned int w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      unsigned int lo =
          (unsigned int)__bfloat16_as_ushort(__float2bfloat16_rn(in[2 * i]));
      unsigned int hi = (unsigned int)__bfloat16_as_ushort(
          __float2bfloat16_rn(in[2 * i + 1]));
      w[i] = lo | (hi << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
  }
};

// ---------------------------------------------------------------------------
// Up projection: lowrank [M, 256] x w_up [8192, 256]^T -> gate [M, 8192],
// then out[m, h] = mean_s sigmoid(fp16(gate[m, s*H + h])) * xn[m, s*H + h].
// One block covers BN_H=16 hidden columns across all 4 streams (64 W rows).
// Grid: H / BN_H = 128 blocks.
// ---------------------------------------------------------------------------
template <typename T, int BM, int BN_H, int BK>
__device__ __forceinline__ void hc_up_wmma_body(const T* __restrict__ lowrank,
                                                const T* __restrict__ w_up,
                                                const T* __restrict__ xn,
                                                T* __restrict__ out, int M) {
  constexpr int HC = kHC;
  constexpr int H = kHidden;
  constexpr int RANK = kRank;
  constexpr int STRIDE = BK + 16;
  constexpr int W_ROWS = HC * BN_H;
  constexpr int NUM_WARPS = (BM / 16) * HC * (BN_H / 16);
  constexpr int THREADS = NUM_WARPS * 32;

  __shared__ __align__(32) T sA[BM][STRIDE];
  __shared__ __align__(32) T sW[W_ROWS][STRIDE];
  __shared__ __align__(32) float sGate[BM][HC * BN_H];

  const int tid = threadIdx.x;
  const int h0 = blockIdx.x * BN_H;
  if (h0 >= H) return;

  const int warp = tid >> 5;
  constexpr int N_TILES_H = BN_H / 16;
  const int stream = warp % HC;
  const int mtile = (warp / HC) % (BM / 16);
  const int htile = warp / (HC * (BM / 16));

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
  wmma::fill_fragment(c_frag, 0.0f);

  for (int k0 = 0; k0 < RANK; k0 += BK) {
    const int a_chunks = BM * (BK / 8);
    for (int t = tid; t < a_chunks; t += THREADS) {
      int r = t / (BK / 8);
      int seg = t % (BK / 8);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (r < M) {
        v = *reinterpret_cast<const uint4*>(lowrank + (size_t)r * RANK + k0 +
                                            seg * 8);
      }
      *reinterpret_cast<uint4*>(&sA[r][seg * 8]) = v;
    }
    const int w_chunks = W_ROWS * (BK / 8);
    for (int t = tid; t < w_chunks; t += THREADS) {
      int r = t / (BK / 8);
      int seg = t % (BK / 8);
      int s = r / BN_H;
      int hi = r % BN_H;
      int grow = s * H + h0 + hi;
      uint4 v = *reinterpret_cast<const uint4*>(w_up + (size_t)grow * RANK +
                                                k0 + seg * 8);
      *reinterpret_cast<uint4*>(&sW[r][seg * 8]) = v;
    }
    __syncthreads();

    if (htile < N_TILES_H) {
      for (int kk = 0; kk < BK; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b_frag;
        wmma::load_matrix_sync(a_frag, &sA[mtile * 16][kk], STRIDE);
        int wrow = stream * BN_H + htile * 16;
        wmma::load_matrix_sync(b_frag, &sW[wrow][kk], STRIDE);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
      }
    }
    __syncthreads();
  }

  if (htile < N_TILES_H) {
    wmma::store_matrix_sync(&sGate[mtile * 16][stream * BN_H + htile * 16],
                            c_frag, HC * BN_H, wmma::mem_row_major);
  }
  __syncthreads();

  const int total = M * BN_H;
  for (int idx = tid; idx < total; idx += THREADS) {
    int m = idx / BN_H;
    int hi = idx % BN_H;
    int hidx = h0 + hi;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      float g = ElemTraits<T>::to_float(
          ElemTraits<T>::from_float(sGate[m][s * BN_H + hi]));
      float xv =
          ElemTraits<T>::to_float(xn[(size_t)m * (HC * H) + s * H + hidx]);
      acc += (1.0f / (1.0f + __expf(-g))) * xv;
    }
    out[(size_t)m * H + hidx] = ElemTraits<T>::from_float(acc * 0.25f);
  }
}

template <int BM, int BN_H, int BK>
__global__ void __launch_bounds__((BM / 16) * kHC * (BN_H / 16) * 32)
    hc_up_kernel(const __half* __restrict__ lowrank,
                 const __half* __restrict__ w_up, const __half* __restrict__ xn,
                 __half* __restrict__ out, int M) {
  hc_up_wmma_body<__half, BM, BN_H, BK>(lowrank, w_up, xn, out, M);
}

template <int BM, int BN_H, int BK>
__global__ void __launch_bounds__((BM / 16) * kHC * (BN_H / 16) * 32)
    hc_up_bfloat16_wmma_kernel(const __nv_bfloat16* __restrict__ lowrank,
                               const __nv_bfloat16* __restrict__ w_up,
                               const __nv_bfloat16* __restrict__ xn,
                               __nv_bfloat16* __restrict__ out, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  hc_up_wmma_body<__nv_bfloat16, BM, BN_H, BK>(lowrank, w_up, xn, out, M);
#else
  asm("trap;");
#endif
}

// ---------------------------------------------------------------------------
// Down projection split-K: x [M, 8192] x w_down [n_eff, 8192]^T.
// Accumulates raw FP32 split products into partial[S, M, kNPad]; the reduce
// kernel performs the element-dtype rounding.
// Grid: ((n_eff + 15) / 16, SPLIT_K).
// ---------------------------------------------------------------------------
template <typename T, int BM, int BN, int BK, int SPLIT_K>
__device__ __forceinline__ void hc_down_splitk_wmma_body(
    const T* __restrict__ x, const T* __restrict__ w_down,
    float* __restrict__ partial, int M, int n_eff) {
  constexpr int STRIDE = BK + 16;
  constexpr int N_TILES = BN / 16;
  constexpr int M_TILES = BM / 16;
  constexpr int K_BLOCKS = kK / BK;
  constexpr int THREADS = N_TILES * M_TILES * 32;

  __shared__ __align__(32) T sA[BM][STRIDE];
  __shared__ __align__(32) T sW[BN][STRIDE];
  __shared__ __align__(32) float sTile[N_TILES * M_TILES][16][16];

  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * BN;
  const int ks = blockIdx.y;
  const int warp = tid >> 5;
  const int ntile = warp % N_TILES;
  const int mtile = warp / N_TILES;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
  wmma::fill_fragment(c_frag, 0.0f);

  const int ib0 = (ks * K_BLOCKS) / SPLIT_K;
  const int ib1 = ((ks + 1) * K_BLOCKS) / SPLIT_K;
  for (int ib = ib0; ib < ib1; ++ib) {
    int k0 = ib * BK;
    for (int t = tid; t < BM * (BK / 8); t += THREADS) {
      int r = t / (BK / 8);
      int seg = t % (BK / 8);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (r < M) {
        v = *reinterpret_cast<const uint4*>(x + (size_t)r * kK + k0 + seg * 8);
      }
      *reinterpret_cast<uint4*>(&sA[r][seg * 8]) = v;
    }
    for (int t = tid; t < BN * (BK / 8); t += THREADS) {
      int r = t / (BK / 8);
      int seg = t % (BK / 8);
      int gn = n0 + r;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gn < n_eff) {
        v = *reinterpret_cast<const uint4*>(w_down + (size_t)gn * kK + k0 +
                                            seg * 8);
      }
      *reinterpret_cast<uint4*>(&sW[r][seg * 8]) = v;
    }
    __syncthreads();
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a_frag;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b_frag;
      wmma::load_matrix_sync(a_frag, &sA[mtile * 16][kk], STRIDE);
      wmma::load_matrix_sync(b_frag, &sW[ntile * 16][kk], STRIDE);
      wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    __syncthreads();
  }

  const int warp_local = ntile + mtile * N_TILES;
  const int colbase = n0 + ntile * 16;
  if (M == BM) {
    float* dst = partial + ((size_t)ks * M + mtile * 16) * kNPad + colbase;
    wmma::store_matrix_sync(dst, c_frag, kNPad, wmma::mem_row_major);
  } else {
    wmma::store_matrix_sync(&sTile[warp_local][0][0], c_frag, 16,
                            wmma::mem_row_major);
    __syncwarp();
    const int lane = tid & 31;
    const int rowbase = mtile * 16;
    const int tile_rows = (M - rowbase < 16) ? (M - rowbase) : 16;
    for (int t = lane; t < tile_rows * 16; t += 32) {
      int r = t >> 4;
      int c = t & 15;
      if (colbase + c < n_eff) {
        partial[((size_t)ks * M + rowbase + r) * kNPad + colbase + c] =
            sTile[warp_local][r][c];
      }
    }
  }
}

template <int BM, int BN, int BK, int SPLIT_K>
__global__ void __launch_bounds__((BN / 16) * (BM / 16) * 32)
    hc_down_splitk_kernel(const __half* __restrict__ x,
                          const __half* __restrict__ w_down,
                          float* __restrict__ partial, int M, int n_eff) {
  hc_down_splitk_wmma_body<__half, BM, BN, BK, SPLIT_K>(x, w_down, partial, M,
                                                        n_eff);
}

template <int BM, int BN, int BK, int SPLIT_K>
__global__ void __launch_bounds__((BN / 16) * (BM / 16) * 32)
    hc_down_splitk_bfloat16_wmma_kernel(
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ w_down, float* __restrict__ partial,
        int M, int n_eff) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  hc_down_splitk_wmma_body<__nv_bfloat16, BM, BN, BK, SPLIT_K>(
      x, w_down, partial, M, n_eff);
#else
  asm("trap;");
#endif
}

// Reduction over splits, fp16 rounding, then SiLU for lowrank columns and
// plain fp16 copy for injection columns.
template <int SPLIT_K>
__global__ void hc_down_reduce_kernel(const float* __restrict__ partial,
                                      __half* __restrict__ lowrank,
                                      __half* __restrict__ inj, int M,
                                      int n_eff, int rank, int hc) {
  int m = blockIdx.x;
  if (m >= M) return;
  for (int n = threadIdx.x; n < n_eff; n += blockDim.x) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
      sum += partial[((size_t)s * M + m) * kNPad + n];
    }
    __half h = __float2half_rn(sum);
    if (n < rank) {
      float x = __half2float(h) / (float)hc;
      float y = x / (1.0f + __expf(-x));
      lowrank[(size_t)m * rank + n] = __float2half_rn(y);
    } else if (inj != nullptr) {
      inj[(size_t)m * hc + (n - rank)] = h;
    }
  }
}

__device__ __forceinline__ float bf16_to_float(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 float_to_bf16(float v) {
  return __float2bfloat16_rn(v);
}

// Bfloat16 scalar fallback for the down projection split-K kernel. Uses the
// same split layout, partial buffer and rounding points as the WMMA path.
template <int BM, int BN, int BK, int SPLIT_K>
__global__ void __launch_bounds__(BM* BN)
    hc_down_splitk_bfloat16_kernel(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ w_down,
                                   float* __restrict__ partial, int M,
                                   int n_eff) {
  constexpr int THREADS = BM * BN;
  constexpr int K_BLOCKS = kK / BK;
  __shared__ __align__(32) __nv_bfloat16 sA[BM][BK];
  __shared__ __align__(32) __nv_bfloat16 sW[BN][BK];

  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * BN;
  const int ks = blockIdx.y;
  const int lm = tid / BN;
  const int ln = tid % BN;

  float acc = 0.0f;
  const int ib0 = (ks * K_BLOCKS) / SPLIT_K;
  const int ib1 = ((ks + 1) * K_BLOCKS) / SPLIT_K;
  for (int ib = ib0; ib < ib1; ++ib) {
    const int k0 = ib * BK;
    for (int t = tid; t < BM * BK; t += THREADS) {
      const int r = t / BK;
      const int c = t % BK;
      sA[r][c] = (r < M) ? x[(size_t)r * kK + k0 + c] : float_to_bf16(0.0f);
    }
    for (int t = tid; t < BN * BK; t += THREADS) {
      const int r = t / BK;
      const int c = t % BK;
      const int gn = n0 + r;
      sW[r][c] =
          (gn < n_eff) ? w_down[(size_t)gn * kK + k0 + c] : float_to_bf16(0.0f);
    }
    __syncthreads();
    if (lm < M) {
#pragma unroll
      for (int kk = 0; kk < BK; ++kk) {
        acc += bf16_to_float(sA[lm][kk]) * bf16_to_float(sW[ln][kk]);
      }
    }
    __syncthreads();
  }
  if (lm < M && n0 + ln < n_eff) {
    partial[((size_t)ks * M + lm) * kNPad + n0 + ln] = acc;
  }
}

template <int SPLIT_K>
__global__ void hc_down_reduce_bfloat16_kernel(
    const float* __restrict__ partial, __nv_bfloat16* __restrict__ lowrank,
    __nv_bfloat16* __restrict__ inj, int M, int n_eff, int rank, int hc) {
  int m = blockIdx.x;
  if (m >= M) return;
  for (int n = threadIdx.x; n < n_eff; n += blockDim.x) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
      sum += partial[((size_t)s * M + m) * kNPad + n];
    }
    __nv_bfloat16 h = float_to_bf16(sum);
    if (n < rank) {
      float x = bf16_to_float(h) / (float)hc;
      float y = x / (1.0f + __expf(-x));
      lowrank[(size_t)m * rank + n] = float_to_bf16(y);
    } else if (inj != nullptr) {
      inj[(size_t)m * hc + (n - rank)] = h;
    }
  }
}

inline bool ForceHcScalarFallback() {
  const char* value = std::getenv("VLLM_QWEN4_HC_FORCE_SCALAR");
  if (value == nullptr) return false;
  char* end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  return end != value && parsed != 0;
}

inline bool UseBfloat16Mma() {
  return !ForceHcScalarFallback() && get_device_prop()->major >= 8;
}

inline cudaError_t LaunchDownBFloat16(const void* xn, const void* w_down,
                                      void* lowrank, void* inj, void* partial,
                                      int M, int n_eff, int rank, int hc,
                                      cudaStream_t stream) {
  const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(xn);
  const __nv_bfloat16* w = static_cast<const __nv_bfloat16*>(w_down);
  __nv_bfloat16* lo = static_cast<__nv_bfloat16*>(lowrank);
  __nv_bfloat16* in = static_cast<__nv_bfloat16*>(inj);
  float* part = static_cast<float*>(partial);
  const int grid_x = (n_eff + 15) / 16;
  const bool use_wmma = UseBfloat16Mma();
  cudaError_t err = cudaSuccess;
  if (M <= 16) {
    constexpr int SK = 32;
    if (use_wmma) {
      hc_down_splitk_bfloat16_wmma_kernel<16, 16, 64, SK>
          <<<dim3(grid_x, SK), 32, 0, stream>>>(x, w, part, M, n_eff);
    } else {
      hc_down_splitk_bfloat16_kernel<16, 16, 64, SK>
          <<<dim3(grid_x, SK), 256, 0, stream>>>(x, w, part, M, n_eff);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    hc_down_reduce_bfloat16_kernel<SK>
        <<<dim3(M), 256, 0, stream>>>(part, lo, in, M, n_eff, rank, hc);
  } else if (M <= 24) {
    constexpr int SK = 16;
    if (use_wmma) {
      hc_down_splitk_bfloat16_wmma_kernel<32, 16, 64, SK>
          <<<dim3(grid_x, SK), 64, 0, stream>>>(x, w, part, M, n_eff);
    } else {
      hc_down_splitk_bfloat16_kernel<32, 16, 64, SK>
          <<<dim3(grid_x, SK), 512, 0, stream>>>(x, w, part, M, n_eff);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    hc_down_reduce_bfloat16_kernel<SK>
        <<<dim3(M), 256, 0, stream>>>(part, lo, in, M, n_eff, rank, hc);
  } else {
    constexpr int SK = 24;
    if (use_wmma) {
      hc_down_splitk_bfloat16_wmma_kernel<32, 16, 64, SK>
          <<<dim3(grid_x, SK), 64, 0, stream>>>(x, w, part, M, n_eff);
    } else {
      hc_down_splitk_bfloat16_kernel<32, 16, 64, SK>
          <<<dim3(grid_x, SK), 512, 0, stream>>>(x, w, part, M, n_eff);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    hc_down_reduce_bfloat16_kernel<SK>
        <<<dim3(M), 256, 0, stream>>>(part, lo, in, M, n_eff, rank, hc);
  }
  return cudaGetLastError();
}

template <int BM, int BN_H, int BK>
__global__ void __launch_bounds__(256)
    hc_up_bfloat16_kernel(const __nv_bfloat16* __restrict__ lowrank,
                          const __nv_bfloat16* __restrict__ w_up,
                          const __nv_bfloat16* __restrict__ xn,
                          __nv_bfloat16* __restrict__ out, int M) {
  constexpr int HC = kHC;
  constexpr int H = kHidden;
  constexpr int RANK = kRank;
  constexpr int W_ROWS = HC * BN_H;
  constexpr int THREADS = 256;
  constexpr int NE = BM * W_ROWS;
  constexpr int PER = (NE + THREADS - 1) / THREADS;
  __shared__ __align__(32) __nv_bfloat16 sA[BM][BK];
  __shared__ __align__(32) __nv_bfloat16 sW[W_ROWS][BK];
  __shared__ __align__(32) float sGate[BM][W_ROWS];

  const int tid = threadIdx.x;
  const int h0 = blockIdx.x * BN_H;
  if (h0 >= H) return;

  float acc[PER];
#pragma unroll
  for (int q = 0; q < PER; ++q) acc[q] = 0.0f;

  for (int k0 = 0; k0 < RANK; k0 += BK) {
    for (int t = tid; t < BM * BK; t += THREADS) {
      const int r = t / BK;
      const int c = t % BK;
      sA[r][c] =
          (r < M) ? lowrank[(size_t)r * RANK + k0 + c] : float_to_bf16(0.0f);
    }
    for (int t = tid; t < W_ROWS * BK; t += THREADS) {
      const int r = t / BK;
      const int c = t % BK;
      const int s = r / BN_H;
      const int hi = r % BN_H;
      const int grow = s * H + h0 + hi;
      sW[r][c] = w_up[(size_t)grow * RANK + k0 + c];
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < PER; ++q) {
      const int e = tid + q * THREADS;
      if (e < NE) {
        const int m = e / W_ROWS;
        const int r = e % W_ROWS;
        if (m < M) {
#pragma unroll
          for (int kk = 0; kk < BK; ++kk) {
            acc[q] += bf16_to_float(sA[m][kk]) * bf16_to_float(sW[r][kk]);
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int q = 0; q < PER; ++q) {
    const int e = tid + q * THREADS;
    if (e < NE) {
      const int m = e / W_ROWS;
      const int r = e % W_ROWS;
      if (m < M) {
        sGate[m][r] = bf16_to_float(float_to_bf16(acc[q]));
      }
    }
  }
  __syncthreads();

  for (int idx = tid; idx < M * BN_H; idx += THREADS) {
    const int m = idx / BN_H;
    const int hi = idx % BN_H;
    const int hidx = h0 + hi;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const float g = sGate[m][s * BN_H + hi];
      const float xv = bf16_to_float(xn[(size_t)m * (HC * H) + s * H + hidx]);
      sum += (1.0f / (1.0f + __expf(-g))) * xv;
    }
    out[(size_t)m * H + hidx] = float_to_bf16(sum * 0.25f);
  }
}

inline cudaError_t LaunchUpBFloat16(const void* lowrank, const void* w_up,
                                    const void* xn, void* out, int M,
                                    cudaStream_t stream) {
  const __nv_bfloat16* lo = static_cast<const __nv_bfloat16*>(lowrank);
  const __nv_bfloat16* w = static_cast<const __nv_bfloat16*>(w_up);
  const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(xn);
  __nv_bfloat16* o = static_cast<__nv_bfloat16*>(out);
  constexpr int grid_x = kHidden / 16;
  const bool use_wmma = UseBfloat16Mma();
  if (M <= 16) {
    if (use_wmma) {
      hc_up_bfloat16_wmma_kernel<16, 16, 64>
          <<<grid_x, 128, 0, stream>>>(lo, w, x, o, M);
    } else {
      hc_up_bfloat16_kernel<16, 16, 64>
          <<<grid_x, 256, 0, stream>>>(lo, w, x, o, M);
    }
  } else {
    if (use_wmma) {
      hc_up_bfloat16_wmma_kernel<32, 16, 64>
          <<<grid_x, 256, 0, stream>>>(lo, w, x, o, M);
    } else {
      hc_up_bfloat16_kernel<32, 16, 64>
          <<<grid_x, 256, 0, stream>>>(lo, w, x, o, M);
    }
  }
  return cudaGetLastError();
}

template <int BM, int BK>
__global__ void __launch_bounds__(BM * 16)
    hc_up_gate_mix_bfloat16_kernel(const __nv_bfloat16* __restrict__ lowrank,
                                   const __nv_bfloat16* __restrict__ w_up,
                                   const __nv_bfloat16* __restrict__ xn,
                                   __nv_bfloat16* __restrict__ out, int M,
                                   int64_t sx) {
  constexpr int HC = kHC;
  constexpr int H = kHidden;
  constexpr int RANK = kRank;
  constexpr int BN_H = 16;
  constexpr int W_ROWS = HC * BN_H;
  constexpr int THREADS = BM * BN_H;
  __shared__ __align__(32) __nv_bfloat16 sA[BM][BK];
  __shared__ __align__(32) __nv_bfloat16 sW[W_ROWS][BK];

  const int tid = threadIdx.x;
  const int lm = tid / BN_H;
  const int hi = tid % BN_H;
  const int h0 = blockIdx.x * BN_H;
  const int m0 = blockIdx.y * BM;
  const int gm = m0 + lm;
  if (h0 >= H) return;

  float acc[HC];
#pragma unroll
  for (int s = 0; s < HC; ++s) acc[s] = 0.0f;

  for (int k0 = 0; k0 < RANK; k0 += BK) {
    for (int t = tid; t < BM * BK; t += THREADS) {
      const int r = t / BK;
      const int c = t % BK;
      const int row = m0 + r;
      sA[r][c] = (row < M) ? lowrank[(size_t)row * RANK + k0 + c]
                           : float_to_bf16(0.0f);
    }
    for (int t = tid; t < W_ROWS * BK; t += THREADS) {
      const int r = t / BK;
      const int c = t % BK;
      const int s = r / BN_H;
      const int hidx = r % BN_H;
      const int grow = s * H + h0 + hidx;
      sW[r][c] = w_up[(size_t)grow * RANK + k0 + c];
    }
    __syncthreads();
    if (gm < M) {
#pragma unroll
      for (int kk = 0; kk < BK; ++kk) {
        const float a = bf16_to_float(sA[lm][kk]);
#pragma unroll
        for (int s = 0; s < HC; ++s) {
          acc[s] += a * bf16_to_float(sW[s * BN_H + hi][kk]);
        }
      }
    }
    __syncthreads();
  }

  if (gm < M) {
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      const float g = bf16_to_float(float_to_bf16(acc[s]));
      const float xv = bf16_to_float(xn[(size_t)gm * sx + s * H + h0 + hi]);
      sum += (1.0f / (1.0f + __expf(-g))) * xv;
    }
    out[(size_t)gm * H + h0 + hi] = float_to_bf16(sum * 0.25f);
  }
}

inline cudaError_t LaunchDown(const void* xn, const void* w_down, void* lowrank,
                              void* inj, void* partial, int M, int n_eff,
                              int rank, int hc, bool bfloat16,
                              cudaStream_t stream) {
  if (bfloat16) {
    return LaunchDownBFloat16(xn, w_down, lowrank, inj, partial, M, n_eff, rank,
                              hc, stream);
  }
  const __half* x = static_cast<const __half*>(xn);
  const __half* w = static_cast<const __half*>(w_down);
  __half* lo = static_cast<__half*>(lowrank);
  __half* in = static_cast<__half*>(inj);
  float* part = static_cast<float*>(partial);
  const int grid_x = (n_eff + 15) / 16;
  cudaError_t err = cudaSuccess;
  if (M <= 16) {
    constexpr int SK = 32;
    hc_down_splitk_kernel<16, 16, 64, SK>
        <<<dim3(grid_x, SK), 32, 0, stream>>>(x, w, part, M, n_eff);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    hc_down_reduce_kernel<SK>
        <<<dim3(M), 256, 0, stream>>>(part, lo, in, M, n_eff, rank, hc);
  } else if (M <= 24) {
    constexpr int SK = 16;
    hc_down_splitk_kernel<32, 16, 64, SK>
        <<<dim3(grid_x, SK), 64, 0, stream>>>(x, w, part, M, n_eff);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    hc_down_reduce_kernel<SK>
        <<<dim3(M), 256, 0, stream>>>(part, lo, in, M, n_eff, rank, hc);
  } else {
    constexpr int SK = 24;
    hc_down_splitk_kernel<32, 16, 64, SK>
        <<<dim3(grid_x, SK), 64, 0, stream>>>(x, w, part, M, n_eff);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    hc_down_reduce_kernel<SK>
        <<<dim3(M), 256, 0, stream>>>(part, lo, in, M, n_eff, rank, hc);
  }
  return cudaGetLastError();
}

inline cudaError_t LaunchUp(const void* lowrank, const void* w_up,
                            const void* xn, void* out, int M, bool bfloat16,
                            cudaStream_t stream) {
  if (bfloat16) {
    return LaunchUpBFloat16(lowrank, w_up, xn, out, M, stream);
  }
  const __half* lo = static_cast<const __half*>(lowrank);
  const __half* w = static_cast<const __half*>(w_up);
  const __half* x = static_cast<const __half*>(xn);
  __half* o = static_cast<__half*>(out);
  constexpr int grid_x = kHidden / 16;
  if (M <= 16) {
    hc_up_kernel<16, 16, 64><<<grid_x, 128, 0, stream>>>(lo, w, x, o, M);
  } else {
    hc_up_kernel<32, 16, 64><<<grid_x, 256, 0, stream>>>(lo, w, x, o, M);
  }
  return cudaGetLastError();
}

// Fused up projection + gate mix for prefill-sized batches (M > 32):
//   gate = fp16(lowrank [M, 256] @ w_up [8192, 256]^T)
//   out[m, j] = fp16(0.25 * sum_s sigmoid(gate[m, s*H + j]) * xn[m, s*H + j])
// The gate activation never leaves the epilogue, avoiding the [M, 8192] FP16
// intermediate write and read of the eager path.
//
// Each block owns BN_H=16 hidden columns across all 4 streams (64 w_up rows).
// BM rows x BK rank are double-buffered through shared memory (BK+8 stride to
// avoid bank conflicts) when PIPE is enabled. The epilogue reuses the shared
// memory as a per-warp 16x16 FP32 tile scratch.
template <typename T, int BM, int BK, int MT, bool PIPE>
__device__ __forceinline__ void hc_up_gate_mix_fused_wmma_body(
    const T* __restrict__ lowrank, const T* __restrict__ w_up,
    const T* __restrict__ xn, T* __restrict__ out, int M, int64_t sx) {
  constexpr int HC = kHC;
  constexpr int H = kHidden;
  constexpr int RANK = kRank;
  constexpr int BN_H = 16;
  constexpr int W_ROWS = HC * BN_H;
  constexpr int STRIDE = BK + 8;
  constexpr int NWARPS = (BM / 16) / MT;
  constexpr int NTHREADS = NWARPS * 32;
  constexpr int STAGE_BYTES = (BM * STRIDE + W_ROWS * STRIDE) * (int)sizeof(T);
  constexpr int SCRATCH_BYTES = NWARPS * 16 * 16 * (int)sizeof(float);
  constexpr int PIPE_BYTES = STAGE_BYTES * (PIPE ? 2 : 1);
  constexpr int SMEM_BYTES =
      PIPE_BYTES > SCRATCH_BYTES ? PIPE_BYTES : SCRATCH_BYTES;
  __shared__ __align__(32) unsigned char smem_raw[SMEM_BYTES];

  const int tid = threadIdx.x;
  const int h0 = blockIdx.x * BN_H;
  const int m0 = blockIdx.y * BM;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[MT][HC];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int s = 0; s < HC; ++s) wmma::fill_fragment(c[i][s], 0.0f);

  constexpr int A_CHUNKS = BM * (BK / 8);
  constexpr int W_CHUNKS = W_ROWS * (BK / 8);
  constexpr int TOT_CHUNKS = A_CHUNKS + W_CHUNKS;
  constexpr int CPC = (TOT_CHUNKS + NTHREADS - 1) / NTHREADS;
  constexpr int NITER = RANK / BK;

  uint4 regs[CPC];
  auto load_regs = [&](int k0) {
#pragma unroll
    for (int q = 0; q < CPC; ++q) {
      int t = tid + q * NTHREADS;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (t < A_CHUNKS) {
        int r = t / (BK / 8);
        int seg = t % (BK / 8);
        int gm = m0 + r;
        if (gm < M)
          v = *reinterpret_cast<const uint4*>(lowrank + (size_t)gm * RANK + k0 +
                                              seg * 8);
      } else if (t < TOT_CHUNKS) {
        int tt = t - A_CHUNKS;
        int r = tt / (BK / 8);
        int seg = tt % (BK / 8);
        int s = r / BN_H;
        int hi = r % BN_H;
        int grow = s * H + h0 + hi;
        v = *reinterpret_cast<const uint4*>(w_up + (size_t)grow * RANK + k0 +
                                            seg * 8);
      }
      regs[q] = v;
    }
  };
  auto store_regs = [&](int stage) {
    T* sA = reinterpret_cast<T*>(smem_raw + stage * STAGE_BYTES);
    T* sW = sA + BM * STRIDE;
#pragma unroll
    for (int q = 0; q < CPC; ++q) {
      int t = tid + q * NTHREADS;
      if (t < A_CHUNKS) {
        int r = t / (BK / 8);
        int seg = t % (BK / 8);
        *reinterpret_cast<uint4*>(&sA[r * STRIDE + seg * 8]) = regs[q];
      } else if (t < TOT_CHUNKS) {
        int tt = t - A_CHUNKS;
        int r = tt / (BK / 8);
        int seg = tt % (BK / 8);
        *reinterpret_cast<uint4*>(&sW[r * STRIDE + seg * 8]) = regs[q];
      }
    }
  };
  auto compute = [&](int stage) {
    const T* sA = reinterpret_cast<const T*>(smem_raw + stage * STAGE_BYTES);
    const T* sW = sA + BM * STRIDE;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a[MT];
#pragma unroll
      for (int i = 0; i < MT; ++i)
        wmma::load_matrix_sync(a[i], &sA[(warp * MT + i) * 16 * STRIDE + kk],
                               STRIDE);
#pragma unroll
      for (int s = 0; s < HC; ++s) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b;
        wmma::load_matrix_sync(b, &sW[s * BN_H * STRIDE + kk], STRIDE);
#pragma unroll
        for (int i = 0; i < MT; ++i) wmma::mma_sync(c[i][s], a[i], b, c[i][s]);
      }
    }
  };

  if (PIPE) {
    load_regs(0);
    store_regs(0);
    __syncthreads();
#pragma unroll
    for (int kb = 0; kb < NITER; ++kb) {
      if (kb + 1 < NITER) load_regs((kb + 1) * BK);
      compute(kb & 1);
      if (kb + 1 < NITER) {
        store_regs((kb + 1) & 1);
        __syncthreads();
      }
    }
  } else {
    T* sA = reinterpret_cast<T*>(smem_raw);
    T* sW = sA + BM * STRIDE;
    for (int kb = 0; kb < NITER; ++kb) {
      const int k0 = kb * BK;
      for (int t = tid; t < TOT_CHUNKS; t += NTHREADS) {
        if (t < A_CHUNKS) {
          int r = t / (BK / 8);
          int seg = t % (BK / 8);
          int gm = m0 + r;
          uint4 v = make_uint4(0, 0, 0, 0);
          if (gm < M)
            v = *reinterpret_cast<const uint4*>(lowrank + (size_t)gm * RANK +
                                                k0 + seg * 8);
          *reinterpret_cast<uint4*>(&sA[r * STRIDE + seg * 8]) = v;
        } else {
          int tt = t - A_CHUNKS;
          int r = tt / (BK / 8);
          int seg = tt % (BK / 8);
          int s = r / BN_H;
          int hi = r % BN_H;
          int grow = s * H + h0 + hi;
          uint4 v = *reinterpret_cast<const uint4*>(w_up + (size_t)grow * RANK +
                                                    k0 + seg * 8);
          *reinterpret_cast<uint4*>(&sW[r * STRIDE + seg * 8]) = v;
        }
      }
      __syncthreads();
      compute(0);
      __syncthreads();
    }
  }
  __syncthreads();

  float* scratch = reinterpret_cast<float*>(smem_raw) + warp * 256;
  const int row_off = lane >> 1;
  const int col_off = (lane & 1) * 8;
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
      __syncwarp();
      wmma::store_matrix_sync(scratch, c[i][s], 16, wmma::mem_row_major);
      __syncwarp();
      const int gm = m0 + (warp * MT + i) * 16 + row_off;
      if (gm < M) {
        float gv[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
          gv[k] = ElemTraits<T>::to_float(
              ElemTraits<T>::from_float(scratch[row_off * 16 + col_off + k]));
        uint4 xv = *reinterpret_cast<const uint4*>(xn + (size_t)gm * sx +
                                                   s * H + h0 + col_off);
        float xf[8];
        ElemTraits<T>::unpack8(xv, xf);
#pragma unroll
        for (int k = 0; k < 8; ++k)
          acc[k] += (1.0f / (1.0f + __expf(-gv[k]))) * xf[k];
      }
    }
    const int gm = m0 + (warp * MT + i) * 16 + row_off;
    if (gm < M) {
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] *= 0.25f;
      *reinterpret_cast<uint4*>(out + (size_t)gm * H + h0 + col_off) =
          ElemTraits<T>::pack8(acc);
    }
  }
}

template <int BM, int BK, int MT, bool PIPE>
__global__ void __launch_bounds__(((BM / 16) / MT) * 32)
    hc_up_gate_mix_fused_kernel(const __half* __restrict__ lowrank,
                                const __half* __restrict__ w_up,
                                const __half* __restrict__ xn,
                                __half* __restrict__ out, int M, int64_t sx) {
  hc_up_gate_mix_fused_wmma_body<__half, BM, BK, MT, PIPE>(lowrank, w_up, xn,
                                                           out, M, sx);
}

template <int BM, int BK, int MT, bool PIPE>
__global__ void __launch_bounds__(((BM / 16) / MT) * 32)
    hc_up_gate_mix_fused_bfloat16_wmma_kernel(
        const __nv_bfloat16* __restrict__ lowrank,
        const __nv_bfloat16* __restrict__ w_up,
        const __nv_bfloat16* __restrict__ xn, __nv_bfloat16* __restrict__ out,
        int M, int64_t sx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  hc_up_gate_mix_fused_wmma_body<__nv_bfloat16, BM, BK, MT, PIPE>(
      lowrank, w_up, xn, out, M, sx);
#else
  asm("trap;");
#endif
}

inline cudaError_t LaunchUpGateMixFusedBFloat16(const void* lowrank,
                                                const void* w_up,
                                                const void* xn, void* out,
                                                int M, int64_t sx,
                                                cudaStream_t stream) {
  const __nv_bfloat16* a = static_cast<const __nv_bfloat16*>(lowrank);
  const __nv_bfloat16* w = static_cast<const __nv_bfloat16*>(w_up);
  const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(xn);
  __nv_bfloat16* o = static_cast<__nv_bfloat16*>(out);
  if (M < 33) {
    return cudaErrorNotSupported;
  }
  const int gx = kHidden / 16;
  const bool use_wmma = UseBfloat16Mma();
  if (use_wmma) {
    if (M <= 64) {
      hc_up_gate_mix_fused_bfloat16_wmma_kernel<64, 32, 1, true>
          <<<dim3(gx, 1), 128, 0, stream>>>(a, w, x, o, M, sx);
    } else if (M <= 128) {
      hc_up_gate_mix_fused_bfloat16_wmma_kernel<128, 32, 1, true>
          <<<dim3(gx, 1), 256, 0, stream>>>(a, w, x, o, M, sx);
    } else if (M <= 192) {
      hc_up_gate_mix_fused_bfloat16_wmma_kernel<192, 32, 1, false>
          <<<dim3(gx, 1), 384, 0, stream>>>(a, w, x, o, M, sx);
    } else if (M <= 256) {
      hc_up_gate_mix_fused_bfloat16_wmma_kernel<256, 32, 2, false>
          <<<dim3(gx, 1), 256, 0, stream>>>(a, w, x, o, M, sx);
    } else {
      hc_up_gate_mix_fused_bfloat16_wmma_kernel<128, 32, 2, false>
          <<<dim3(gx, (M + 127) / 128), 128, 0, stream>>>(a, w, x, o, M, sx);
    }
  } else {
    constexpr int BM = 64;
    const int gy = (M + BM - 1) / BM;
    hc_up_gate_mix_bfloat16_kernel<BM, 64>
        <<<dim3(gx, gy), BM * 16, 0, stream>>>(a, w, x, o, M, sx);
  }
  return cudaGetLastError();
}

inline cudaError_t LaunchUpGateMixFused(const void* lowrank, const void* w_up,
                                        const void* xn, void* out, int M,
                                        int64_t sx, bool bfloat16,
                                        cudaStream_t stream) {
  if (bfloat16) {
    return LaunchUpGateMixFusedBFloat16(lowrank, w_up, xn, out, M, sx, stream);
  }
  const __half* a = static_cast<const __half*>(lowrank);
  const __half* w = static_cast<const __half*>(w_up);
  const __half* x = static_cast<const __half*>(xn);
  __half* o = static_cast<__half*>(out);
  const int gx = kHidden / 16;
  if (M >= 33 && M <= 64) {
    hc_up_gate_mix_fused_kernel<64, 32, 1, true>
        <<<dim3(gx, 1), 128, 0, stream>>>(a, w, x, o, M, sx);
  } else if (M >= 65 && M <= 128) {
    hc_up_gate_mix_fused_kernel<128, 32, 1, true>
        <<<dim3(gx, 1), 256, 0, stream>>>(a, w, x, o, M, sx);
  } else if (M >= 129 && M <= 192) {
    hc_up_gate_mix_fused_kernel<192, 32, 1, false>
        <<<dim3(gx, 1), 384, 0, stream>>>(a, w, x, o, M, sx);
  } else if (M >= 193 && M <= 256) {
    hc_up_gate_mix_fused_kernel<256, 32, 2, false>
        <<<dim3(gx, 1), 256, 0, stream>>>(a, w, x, o, M, sx);
  } else if (M >= 257) {
    hc_up_gate_mix_fused_kernel<128, 32, 2, false>
        <<<dim3(gx, (M + 127) / 128), 128, 0, stream>>>(a, w, x, o, M, sx);
  } else {
    return cudaErrorNotSupported;
  }
  return cudaGetLastError();
}

}  // namespace hc_qwen4

namespace {

using torch::headeronly::ScalarType;

constexpr int64_t kHcHidden = 2048;
constexpr int64_t kHcCount = 4;
constexpr int64_t kHcRank = 256;
constexpr int64_t kHcK = 8192;
constexpr int64_t kHcPad = 272;

bool is_aligned(const torch::stable::Tensor& t, uintptr_t alignment) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0;
}

bool check_fused_tensor(const torch::stable::Tensor& t, const char* name) {
  STD_TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  const auto dtype = t.scalar_type();
  STD_TORCH_CHECK(dtype == ScalarType::Half || dtype == ScalarType::BFloat16,
                  name, " must be float16 or bfloat16");
  return dtype == ScalarType::BFloat16;
}

void check_same_dtype(const torch::stable::Tensor& a, const char* a_name,
                      const torch::stable::Tensor& b, const char* b_name,
                      const char* op) {
  STD_TORCH_CHECK(a.scalar_type() == b.scalar_type(), op, ": ", a_name, " and ",
                  b_name, " must have the same dtype");
}

void check_supported_device(const char* op) {
  const cudaDeviceProp* prop = get_device_prop();
  STD_TORCH_CHECK(prop->major * 10 + prop->minor >= 75, op,
                  " requires compute capability 7.5 or newer (got ",
                  prop->major, ".", prop->minor, ")");
}

void qwen4_exp_hc_down_silu_fused(torch::stable::Tensor& lowrank,
                                  std::optional<torch::stable::Tensor> inj_out,
                                  torch::stable::Tensor const& xn,
                                  torch::stable::Tensor const& w_down,
                                  torch::stable::Tensor& partial) {
  const bool combine = inj_out.has_value();
  const bool bfloat16 = check_fused_tensor(xn, "xn");
  check_fused_tensor(w_down, "w_down");
  check_fused_tensor(lowrank, "lowrank");
  check_same_dtype(xn, "xn", w_down, "w_down", "qwen4_exp_hc_down_silu_fused");
  check_same_dtype(xn, "xn", lowrank, "lowrank",
                   "qwen4_exp_hc_down_silu_fused");
  if (combine) {
    check_fused_tensor(*inj_out, "inj_out");
    check_same_dtype(xn, "xn", *inj_out, "inj_out",
                     "qwen4_exp_hc_down_silu_fused");
  }
  STD_TORCH_CHECK(xn.dim() == 2 && w_down.dim() == 2 && lowrank.dim() == 2,
                  "qwen4_exp_hc_down_silu_fused: expected 2D tensors");
  const int64_t M = xn.size(0);
  const int64_t n_eff = combine ? kHcRank + kHcCount : kHcRank;
  STD_TORCH_CHECK(M >= 1 && M <= 32,
                  "qwen4_exp_hc_down_silu_fused: num_tokens must be 1..32");
  STD_TORCH_CHECK(M <= std::numeric_limits<int>::max(),
                  "qwen4_exp_hc_down_silu_fused: num_tokens is too large");
  STD_TORCH_CHECK(xn.size(1) == kHcK, "xn must be [M, 8192]");
  STD_TORCH_CHECK(lowrank.size(0) == M && lowrank.size(1) == kHcRank,
                  "lowrank must be [M, 256]");
  STD_TORCH_CHECK(w_down.size(1) == kHcK && w_down.size(0) >= n_eff,
                  "w_down must be [rows >= rank + hc, 8192]");
  if (combine) {
    STD_TORCH_CHECK(inj_out->dim() == 2 && inj_out->size(0) == M &&
                        inj_out->size(1) == kHcCount,
                    "inj_out must be [M, 4]");
  }
  STD_TORCH_CHECK(
      xn.is_contiguous() && w_down.is_contiguous() && lowrank.is_contiguous(),
      "xn, w_down and lowrank must be contiguous");
  if (combine) {
    STD_TORCH_CHECK(inj_out->is_contiguous(), "inj_out must be contiguous");
  }
  const int32_t dev = xn.get_device_index();
  STD_TORCH_CHECK(w_down.get_device_index() == dev &&
                      lowrank.get_device_index() == dev &&
                      partial.get_device_index() == dev,
                  "all tensors must be on the same device");
  if (combine) {
    STD_TORCH_CHECK(inj_out->get_device_index() == dev,
                    "inj_out must be on the same device as xn");
  }
  STD_TORCH_CHECK(
      partial.scalar_type() == ScalarType::Float && partial.is_contiguous(),
      "partial workspace must be contiguous float32");
  const int64_t split_k = M <= 16 ? 32 : (M <= 24 ? 16 : 24);
  STD_TORCH_CHECK(partial.numel() >= split_k * M * kHcPad,
                  "partial workspace is too small");
  STD_TORCH_CHECK(
      is_aligned(xn, 16) && is_aligned(w_down, 16) && is_aligned(lowrank, 16),
      "inputs must be 16-byte aligned");
  STD_TORCH_CHECK(is_aligned(partial, 32),
                  "partial workspace must be 32-byte aligned");
  if (combine) {
    STD_TORCH_CHECK(is_aligned(*inj_out, 16),
                    "inj_out must be 16-byte aligned");
  }
  const torch::stable::accelerator::DeviceGuard device_guard(dev);
  check_supported_device("qwen4_exp_hc_down_silu_fused");
  const cudaError_t status = hc_qwen4::LaunchDown(
      xn.data_ptr(), w_down.data_ptr(), lowrank.data_ptr(),
      combine ? inj_out->data_ptr() : nullptr, partial.data_ptr(),
      static_cast<int>(M), static_cast<int>(n_eff), static_cast<int>(kHcRank),
      static_cast<int>(kHcCount), bfloat16, get_current_cuda_stream(dev));
  STD_TORCH_CHECK(status == cudaSuccess,
                  "qwen4_exp_hc_down_silu_fused launch failed: ",
                  cudaGetErrorString(status));
}

void qwen4_exp_hc_up_gate_mix_fused(torch::stable::Tensor& out,
                                    torch::stable::Tensor const& lowrank,
                                    torch::stable::Tensor const& xn,
                                    torch::stable::Tensor const& w_up) {
  const bool bfloat16 = check_fused_tensor(xn, "xn");
  check_fused_tensor(lowrank, "lowrank");
  check_fused_tensor(w_up, "w_up");
  check_fused_tensor(out, "out");
  check_same_dtype(xn, "xn", lowrank, "lowrank",
                   "qwen4_exp_hc_up_gate_mix_fused");
  check_same_dtype(xn, "xn", w_up, "w_up", "qwen4_exp_hc_up_gate_mix_fused");
  check_same_dtype(xn, "xn", out, "out", "qwen4_exp_hc_up_gate_mix_fused");
  STD_TORCH_CHECK(
      xn.dim() == 2 && lowrank.dim() == 2 && w_up.dim() == 2 && out.dim() == 2,
      "qwen4_exp_hc_up_gate_mix_fused: expected 2D tensors");
  const int64_t M = xn.size(0);
  STD_TORCH_CHECK(M >= 1 && M <= 32,
                  "qwen4_exp_hc_up_gate_mix_fused: num_tokens must be 1..32");
  STD_TORCH_CHECK(xn.size(1) == kHcK && lowrank.size(0) == M &&
                      lowrank.size(1) == kHcRank && w_up.size(0) == kHcK &&
                      w_up.size(1) == kHcRank && out.size(0) == M &&
                      out.size(1) == kHcHidden,
                  "expected xn [M, 8192], lowrank [M, 256], "
                  "w_up [8192, 256], out [M, 2048]");
  STD_TORCH_CHECK(xn.is_contiguous() && lowrank.is_contiguous() &&
                      w_up.is_contiguous() && out.is_contiguous(),
                  "all tensors must be contiguous");
  const int32_t dev = xn.get_device_index();
  STD_TORCH_CHECK(lowrank.get_device_index() == dev &&
                      w_up.get_device_index() == dev &&
                      out.get_device_index() == dev,
                  "all tensors must be on the same device");
  STD_TORCH_CHECK(is_aligned(xn, 16) && is_aligned(lowrank, 16) &&
                      is_aligned(w_up, 16) && is_aligned(out, 16),
                  "tensors must be 16-byte aligned");

  const torch::stable::accelerator::DeviceGuard device_guard(dev);
  check_supported_device("qwen4_exp_hc_up_gate_mix_fused");
  const cudaError_t status = hc_qwen4::LaunchUp(
      lowrank.data_ptr(), w_up.data_ptr(), xn.data_ptr(), out.data_ptr(),
      static_cast<int>(M), bfloat16, get_current_cuda_stream(dev));
  STD_TORCH_CHECK(status == cudaSuccess,
                  "qwen4_exp_hc_up_gate_mix_fused launch failed: ",
                  cudaGetErrorString(status));
}

void qwen4_exp_hc_up_gate_mix_large_fused(torch::stable::Tensor& out,
                                          torch::stable::Tensor const& lowrank,
                                          torch::stable::Tensor const& xn,
                                          torch::stable::Tensor const& w_up) {
  const bool bfloat16 = check_fused_tensor(xn, "xn");
  check_fused_tensor(lowrank, "lowrank");
  check_fused_tensor(w_up, "w_up");
  check_fused_tensor(out, "out");
  check_same_dtype(xn, "xn", lowrank, "lowrank",
                   "qwen4_exp_hc_up_gate_mix_large_fused");
  check_same_dtype(xn, "xn", w_up, "w_up",
                   "qwen4_exp_hc_up_gate_mix_large_fused");
  check_same_dtype(xn, "xn", out, "out",
                   "qwen4_exp_hc_up_gate_mix_large_fused");
  STD_TORCH_CHECK(
      xn.dim() == 2 && lowrank.dim() == 2 && w_up.dim() == 2 && out.dim() == 2,
      "qwen4_exp_hc_up_gate_mix_large_fused: expected 2D tensors");
  const int64_t M = xn.size(0);
  STD_TORCH_CHECK(
      M >= 33 && M <= std::numeric_limits<int>::max(),
      "qwen4_exp_hc_up_gate_mix_large_fused: num_tokens must be >= 33");
  STD_TORCH_CHECK(xn.size(1) == kHcK && lowrank.size(0) == M &&
                      lowrank.size(1) == kHcRank && w_up.size(0) == kHcK &&
                      w_up.size(1) == kHcRank && out.size(0) == M &&
                      out.size(1) == kHcHidden,
                  "expected xn [M, 8192], lowrank [M, 256], "
                  "w_up [8192, 256], out [M, 2048]");
  STD_TORCH_CHECK(xn.stride(1) == 1 && xn.stride(0) % 8 == 0 &&
                      lowrank.is_contiguous() && w_up.is_contiguous() &&
                      out.is_contiguous(),
                  "tensors must be contiguous with 16-byte aligned xn rows");
  const int32_t dev = xn.get_device_index();
  STD_TORCH_CHECK(lowrank.get_device_index() == dev &&
                      w_up.get_device_index() == dev &&
                      out.get_device_index() == dev,
                  "all tensors must be on the same device");
  STD_TORCH_CHECK(is_aligned(xn, 16) && is_aligned(lowrank, 16) &&
                      is_aligned(w_up, 16) && is_aligned(out, 16),
                  "tensors must be 16-byte aligned");

  const torch::stable::accelerator::DeviceGuard device_guard(dev);
  check_supported_device("qwen4_exp_hc_up_gate_mix_large_fused");
  const cudaError_t status = hc_qwen4::LaunchUpGateMixFused(
      lowrank.data_ptr(), w_up.data_ptr(), xn.data_ptr(), out.data_ptr(),
      static_cast<int>(M), static_cast<int64_t>(xn.stride(0)), bfloat16,
      get_current_cuda_stream(dev));
  STD_TORCH_CHECK(status == cudaSuccess,
                  "qwen4_exp_hc_up_gate_mix_large_fused launch failed: ",
                  cudaGetErrorString(status));
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("qwen4_exp_hc_down_silu_fused",
         TORCH_BOX(&qwen4_exp_hc_down_silu_fused));
  m.impl("qwen4_exp_hc_up_gate_mix_fused",
         TORCH_BOX(&qwen4_exp_hc_up_gate_mix_fused));
  m.impl("qwen4_exp_hc_up_gate_mix_large_fused",
         TORCH_BOX(&qwen4_exp_hc_up_gate_mix_large_fused));
}

}  // namespace
