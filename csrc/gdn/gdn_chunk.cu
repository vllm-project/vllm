// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Tensor-core (WMMA) kernels for chunked gated delta rule (GDN), with
// float16 and bfloat16 element types.
//
// These kernels replace the Triton chunked prefill ops for the common Qwen4
// GDN shape (K=V=128, BT=64, packed varlen sequences with int32 metadata):
//
//   * chunk output   o = ((q h^T) * exp(g_i) + A v) * scale
//   * KKT Gram       A = beta_i * exp(g_i - g_j) * (k_i . k_j), j < i
//   * WY recompute   u = A @ (v * beta), w = A @ (k * beta * exp(g))
//   * state recur.   per-chunk h, v_new and optional final state
//
// All four kernels accumulate in FP32 and round to the element dtype where
// the Triton reference does. The WMMA bodies are templated on the element
// type and shared by float16 and bfloat16; bfloat16 tensor cores require
// compute capability 8.0+, so its wrapper is compiled behind a
// __CUDA_ARCH__ guard and devices below 8.0 use the scalar FP32-accumulation
// kernels with the same rounding points. Other shapes, dtypes or layouts keep
// the Triton path.

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "../core/registration.h"
#include "../torch_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>

namespace gdn_chunk {

namespace wmma = nvcuda::wmma;

inline bool ForceGdnChunkScalarFallback() {
  const char* value = std::getenv("VLLM_GDN_CHUNK_FORCE_SCALAR");
  if (value == nullptr) return false;
  // Match the Python boolean parser: "1" or "true" (case-insensitive).
  char lowered[5];
  int length = 0;
  while (value[length] != '\0' && length < 5) {
    const char ch = value[length];
    lowered[length] =
        (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
    ++length;
  }
  if (length == 1) return lowered[0] == '1';
  if (length == 4) {
    return lowered[0] == 't' && lowered[1] == 'r' && lowered[2] == 'u' &&
           lowered[3] == 'e';
  }
  return false;
}

inline bool UseBfloat16Mma() {
  return !ForceGdnChunkScalarFallback() && get_device_prop()->major >= 8;
}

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

__device__ __forceinline__ float load_state_value(const void* state, int format,
                                                  size_t off) {
  if (format == 0) return static_cast<const float*>(state)[off];
  if (format == 1) return __half2float(static_cast<const __half*>(state)[off]);
  return __bfloat162float(static_cast<const __nv_bfloat16*>(state)[off]);
}

__device__ __forceinline__ void store_state_value(void* state, int format,
                                                  size_t off, float value) {
  if (format == 0) {
    static_cast<float*>(state)[off] = value;
  } else if (format == 1) {
    static_cast<__half*>(state)[off] = __float2half_rn(value);
  } else {
    static_cast<__nv_bfloat16*>(state)[off] = __float2bfloat16_rn(value);
  }
}

template <typename Kernel>
inline cudaError_t configure_max_dynamic_smem(Kernel kernel, int bytes) {
  static std::atomic<uint64_t> configured_mask{0};
  static std::mutex configure_mutex;
  int device = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  if (device < 0) return cudaErrorInvalidDevice;
  if (device < 64) {
    const uint64_t bit = uint64_t{1} << device;
    if (!(configured_mask.load(std::memory_order_acquire) & bit)) {
      std::lock_guard<std::mutex> lock(configure_mutex);
      if (!(configured_mask.load(std::memory_order_relaxed) & bit)) {
        status = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (status != cudaSuccess) return status;
        configured_mask.fetch_or(bit, std::memory_order_release);
      }
    }
  } else {
    status = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}

// ---------------------------------------------------------------------------
// GDN chunk output kernel (FP16 WMMA tensor cores).
//
// Computes, for one (chunk, value-head) tile of BT=64 tokens and V=128 dims:
//
//   A   = (q @ k^T) * exp(g_i - g_j)   masked to j <= i, cast to FP16
//   out = ( (q @ h^T) * exp(g_i) + A @ v ) * scale
//
// q/k are [T, Hg, 128] (shared across H/Hg value heads), v is
// [T, H, 128]. h is the per-chunk state [NT, H, 128 (V), 128 (K)]. Only the
// varlen (cu_seqlens + chunk_indices) layout with int32 indices is handled
// here; the Python wrapper falls back to Triton for other layouts.
// ---------------------------------------------------------------------------

constexpr int kGdnBT = 64;
constexpr int kGdnK = 128;
constexpr int kGdnV = 128;
constexpr int kGdnThreads = 256;
// Q/V tile (16 KiB) + A16 tile (8 KiB) + main staging (32 KiB: A_fp32 / h /
// acc_o) + g row (256 B).
constexpr int kGdnSmemBytes = 16384 + 8192 + 32768 + 256;

inline cudaError_t LaunchGdnChunkFwdO_BFloat16(
    const void* q, const void* k, const void* v, const void* h, const void* g,
    void* o, const void* cu_seqlens, const void* chunk_indices, float scale,
    int num_chunks, int H, int Hg, cudaStream_t stream);
inline cudaError_t LaunchGdnKktFwd_BFloat16(const void* k, const void* beta,
                                            const void* g, void* A,
                                            const void* cu_seqlens,
                                            const void* chunk_indices,
                                            int num_chunks, int H, int Hg,
                                            cudaStream_t stream);
inline cudaError_t LaunchGdnRecomputeWu_BFloat16(
    const void* k, const void* v, const void* beta, const void* g,
    const void* A, void* w, void* u, const void* cu_seqlens,
    const void* chunk_indices, int num_chunks, int H, int Hg,
    cudaStream_t stream);
inline cudaError_t LaunchGdnDeltaH_BFloat16(
    const void* k, const void* w, const void* u, const void* g, void* h,
    void* v_new, const void* initial_state, void* final_state,
    void* checkpoint_state, const void* checkpoint_offsets,
    int checkpoint_offsets_int64, int checkpoint_format, const void* cu_seqlens,
    const void* chunk_offsets, int offsets_int64, int h_chunks, int N, int H,
    int Hg, int initial_format, int store_final, cudaStream_t stream);

__device__ __forceinline__ float fast_exp_f32(float x) {
  float y;
  const float scaled = x * 1.4426950408889634f;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(scaled));
  return y;
}

template <typename T>
__device__ __forceinline__ void gdn_chunk_fwd_o_wmma_body(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
    const T* __restrict__ h, const float* __restrict__ g, T* __restrict__ o,
    const int* __restrict__ cu_seqlens, const int* __restrict__ chunk_indices,
    float scale, int H, int Hg, unsigned char* smem_raw) {
  T* sQ = reinterpret_cast<T*>(smem_raw);
  T* sA = reinterpret_cast<T*>(smem_raw + 16384);
  float* sBigF = reinterpret_cast<float*>(smem_raw + 24576);
  T* sK = reinterpret_cast<T*>(smem_raw + 24576 + 16384);
  T* sH = reinterpret_cast<T*>(smem_raw + 24576);
  float* sG = reinterpret_cast<float*>(smem_raw + 57344);

  const int i_tg = blockIdx.x;
  const int i_h = blockIdx.y;
  const int i_n = chunk_indices[i_tg * 2];
  const int i_t = chunk_indices[i_tg * 2 + 1];
  const int bos = cu_seqlens[i_n];
  const int eos = cu_seqlens[i_n + 1];
  const int seq_T = eos - bos;
  const int chunk_tok = i_t * kGdnBT;
  int rem = seq_T - chunk_tok;
  if (rem < 0) rem = 0;
  if (rem > kGdnBT) rem = kGdnBT;
  if (rem <= 0) return;

  const int hg = i_h / (H / Hg);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;

  if (tid < kGdnBT) {
    sG[tid] = (tid < rem) ? g[(size_t)(bos + chunk_tok + tid) * H + i_h] : 0.0f;
  }

  // Stage q and k (zero-padded beyond the sequence tail).
  const T* q_head = q + ((size_t)(bos + chunk_tok) * Hg + hg) * kGdnK;
  const T* k_head = k + ((size_t)(bos + chunk_tok) * Hg + hg) * kGdnK;
  for (int idx = tid; idx < kGdnBT * 16; idx += kGdnThreads) {
    const int r = idx >> 4;
    const int c = idx & 15;
    uint4 vq = make_uint4(0u, 0u, 0u, 0u);
    uint4 vk = make_uint4(0u, 0u, 0u, 0u);
    if (r < rem) {
      const size_t row_off = (size_t)r * Hg * kGdnK + c * 8;
      vq = *reinterpret_cast<const uint4*>(q_head + row_off);
      vk = *reinterpret_cast<const uint4*>(k_head + row_off);
    }
    *reinterpret_cast<uint4*>(sQ + r * kGdnK + c * 8) = vq;
    *reinterpret_cast<uint4*>(sK + r * kGdnK + c * 8) = vk;
  }
  __syncthreads();

  // A = q @ k^T, 64x64 output: 4 M tiles x 4 N tiles over 8 warps.
  {
    const int wm = warp >> 1;
    const int wn0 = (warp & 1) * 2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accA[2];
    wmma::fill_fragment(accA[0], 0.0f);
    wmma::fill_fragment(accA[1], 0.0f);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a;
      wmma::load_matrix_sync(a, sQ + (wm * 16) * kGdnK + kk * 16, kGdnK);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int tn = wn0 + j;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b;
        wmma::load_matrix_sync(b, sK + (tn * 16) * kGdnK + kk * 16, kGdnK);
        wmma::mma_sync(accA[j], a, b, accA[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int tn = wn0 + j;
      wmma::store_matrix_sync(sBigF + (wm * 16) * 64 + tn * 16, accA[j], 64,
                              wmma::mem_row_major);
    }
  }
  __syncthreads();

  // Causal mask + gate scaling, cast to the element dtype for the A @ v MMA.
  for (int idx = tid; idx < kGdnBT * kGdnBT; idx += kGdnThreads) {
    const int i = idx >> 6;
    const int j = idx & 63;
    float val = 0.0f;
    if (i < rem && j <= i) {
      val = sBigF[idx] * fast_exp_f32(sG[i] - sG[j]);
    }
    sA[idx] = ElemTraits<T>::from_float(val);
  }
  __syncthreads();

  // Stage this chunk's h [V=128, K=128].
  const T* h_base = h + ((size_t)i_tg * H + i_h) * (kGdnV * kGdnK);
  for (int idx = tid; idx < 2048; idx += kGdnThreads) {
    reinterpret_cast<uint4*>(sH)[idx] =
        reinterpret_cast<const uint4*>(h_base)[idx];
  }
  __syncthreads();

  // acc_o = q @ h^T, 64x128 output: 4 M tiles x 8 N tiles over 8 warps.
  const int wm = warp & 3;
  const int wn0 = (warp >> 2) * 4;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) wmma::fill_fragment(accO[j], 0.0f);
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a;
    wmma::load_matrix_sync(a, sQ + (wm * 16) * kGdnK + kk * 16, kGdnK);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int tn = wn0 + j;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b;
      wmma::load_matrix_sync(b, sH + (tn * 16) * kGdnK + kk * 16, kGdnK);
      wmma::mma_sync(accO[j], a, b, accO[j]);
    }
  }
  __syncthreads();

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int tn = wn0 + j;
    wmma::store_matrix_sync(sBigF + (wm * 16) * kGdnV + tn * 16, accO[j], kGdnV,
                            wmma::mem_row_major);
  }
  __syncthreads();

  // Apply exp(g_i) to the state term.
  for (int idx = tid; idx < kGdnBT * kGdnV; idx += kGdnThreads) {
    const int i = idx >> 7;
    sBigF[idx] = (i < rem) ? sBigF[idx] * fast_exp_f32(sG[i]) : 0.0f;
  }

  // Stage v into the Q buffer (q is no longer needed).
  for (int idx = tid; idx < kGdnBT * 16; idx += kGdnThreads) {
    const int r = idx >> 4;
    const int c = idx & 15;
    uint4 vv = make_uint4(0u, 0u, 0u, 0u);
    if (r < rem) {
      const T* vp = v + (size_t)(bos + chunk_tok + r) * H * kGdnV +
                    (size_t)i_h * kGdnV + c * 8;
      vv = *reinterpret_cast<const uint4*>(vp);
    }
    *reinterpret_cast<uint4*>(sQ + r * kGdnV + c * 8) = vv;
  }
  __syncthreads();

  // Reload the scaled state term and accumulate A @ v.
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int tn = wn0 + j;
    wmma::load_matrix_sync(accO[j], sBigF + (wm * 16) * kGdnV + tn * 16, kGdnV,
                           wmma::mem_row_major);
  }
  __syncthreads();
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a;
    wmma::load_matrix_sync(a, sA + (wm * 16) * kGdnBT + kk * 16, kGdnBT);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int tn = wn0 + j;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> b;
      wmma::load_matrix_sync(b, sQ + (kk * 16) * kGdnV + tn * 16, kGdnV);
      wmma::mma_sync(accO[j], a, b, accO[j]);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int e = 0; e < accO[j].num_elements; ++e) {
      accO[j].x[e] *= scale;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int tn = wn0 + j;
    wmma::store_matrix_sync(sBigF + (wm * 16) * kGdnV + tn * 16, accO[j], kGdnV,
                            wmma::mem_row_major);
  }
  __syncthreads();

  // Write output rows belonging to this sequence.
  for (int idx = tid; idx < kGdnBT * 16; idx += kGdnThreads) {
    const int r = idx >> 4;
    const int c = idx & 15;
    if (r < rem) {
      const float* sp = sBigF + r * kGdnV + c * 8;
      T* op = o + (size_t)(bos + chunk_tok + r) * H * kGdnV +
              (size_t)i_h * kGdnV + c * 8;
      *reinterpret_cast<uint4*>(op) = ElemTraits<T>::pack8(sp);
    }
  }
}

__global__ void __launch_bounds__(kGdnThreads) gdn_chunk_fwd_o_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k,
    const __half* __restrict__ v, const __half* __restrict__ h,
    const float* __restrict__ g, __half* __restrict__ o,
    const int* __restrict__ cu_seqlens, const int* __restrict__ chunk_indices,
    float scale, int H, int Hg) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  gdn_chunk_fwd_o_wmma_body<__half>(q, k, v, h, g, o, cu_seqlens, chunk_indices,
                                    scale, H, Hg, smem_raw);
}

__global__ void __launch_bounds__(kGdnThreads)
    gdn_chunk_fwd_o_bfloat16_wmma_kernel(const __nv_bfloat16* __restrict__ q,
                                         const __nv_bfloat16* __restrict__ k,
                                         const __nv_bfloat16* __restrict__ v,
                                         const __nv_bfloat16* __restrict__ h,
                                         const float* __restrict__ g,
                                         __nv_bfloat16* __restrict__ o,
                                         const int* __restrict__ cu_seqlens,
                                         const int* __restrict__ chunk_indices,
                                         float scale, int H, int Hg) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char smem_raw[];
  gdn_chunk_fwd_o_wmma_body<__nv_bfloat16>(
      q, k, v, h, g, o, cu_seqlens, chunk_indices, scale, H, Hg, smem_raw);
#else
  asm("trap;");
#endif
}

inline cudaError_t LaunchGdnChunkFwdO(
    const void* q, const void* k, const void* v, const void* h, const void* g,
    void* o, const void* cu_seqlens, const void* chunk_indices, float scale,
    int num_chunks, int H, int Hg, bool bfloat16, cudaStream_t stream) {
  if (bfloat16) {
    return LaunchGdnChunkFwdO_BFloat16(q, k, v, h, g, o, cu_seqlens,
                                       chunk_indices, scale, num_chunks, H, Hg,
                                       stream);
  }
  const cudaError_t status =
      configure_max_dynamic_smem(gdn_chunk_fwd_o_kernel, kGdnSmemBytes);
  if (status != cudaSuccess) return status;
  const dim3 grid(num_chunks, H);
  gdn_chunk_fwd_o_kernel<<<grid, kGdnThreads, kGdnSmemBytes, stream>>>(
      static_cast<const __half*>(q), static_cast<const __half*>(k),
      static_cast<const __half*>(v), static_cast<const __half*>(h),
      static_cast<const float*>(g), static_cast<__half*>(o),
      static_cast<const int*>(cu_seqlens),
      static_cast<const int*>(chunk_indices), scale, H, Hg);
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// GDN KKT Gram matrix kernel (FP16 WMMA).
//
// For each (chunk, head) of BT=64 tokens:
//   A[i, j] = beta_i * exp(g_i - g_j) * (k_i . k_j),   j < i
// written as FP32 in the token-major [B, T, H, BT] layout expected by
// solve_tril. Rows past the sequence tail are not written, matching the
// Triton kernel.
// ---------------------------------------------------------------------------

constexpr int kKktSmemBytes = 16384 + 16384 + 256 + 256;

template <typename T>
__device__ __forceinline__ void gdn_kkt_fwd_wmma_body(
    const T* __restrict__ k, const float* __restrict__ beta,
    const float* __restrict__ g, float* __restrict__ A,
    const int* __restrict__ cu_seqlens, const int* __restrict__ chunk_indices,
    int H, int Hg, unsigned char* smem_raw) {
  T* sK = reinterpret_cast<T*>(smem_raw);
  float* sA = reinterpret_cast<float*>(smem_raw + 16384);
  float* sG = reinterpret_cast<float*>(smem_raw + 32768);
  float* sBeta = reinterpret_cast<float*>(smem_raw + 33024);

  const int i_tg = blockIdx.x;
  const int i_h = blockIdx.y;
  const int i_n = chunk_indices[i_tg * 2];
  const int i_t = chunk_indices[i_tg * 2 + 1];
  const int bos = cu_seqlens[i_n];
  const int eos = cu_seqlens[i_n + 1];
  const int seq_T = eos - bos;
  const int chunk_tok = i_t * kGdnBT;
  int rem = seq_T - chunk_tok;
  if (rem < 0) rem = 0;
  if (rem > kGdnBT) rem = kGdnBT;
  if (rem <= 0) return;

  const int hg = i_h / (H / Hg);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;

  if (tid < kGdnBT) {
    if (tid < rem) {
      const size_t off = (size_t)(bos + chunk_tok + tid) * H + i_h;
      sG[tid] = g[off];
      sBeta[tid] = beta[off];
    } else {
      sG[tid] = 0.0f;
      sBeta[tid] = 0.0f;
    }
  }

  const T* k_head = k + ((size_t)(bos + chunk_tok) * Hg + hg) * kGdnK;
  for (int idx = tid; idx < kGdnBT * 16; idx += kGdnThreads) {
    const int r = idx >> 4;
    const int c = idx & 15;
    uint4 vk = make_uint4(0u, 0u, 0u, 0u);
    if (r < rem) {
      vk = *reinterpret_cast<const uint4*>(k_head + (size_t)r * Hg * kGdnK +
                                           c * 8);
    }
    *reinterpret_cast<uint4*>(sK + r * kGdnK + c * 8) = vk;
  }
  __syncthreads();

  // Gram matrix k @ k^T, 64x64: 4x4 tiles over 8 warps.
  {
    const int wm = warp >> 1;
    const int tn0 = (warp & 1) * 2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a;
      wmma::load_matrix_sync(a, sK + (wm * 16) * kGdnK + kk * 16, kGdnK);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int tn = tn0 + j;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b;
        wmma::load_matrix_sync(b, sK + (tn * 16) * kGdnK + kk * 16, kGdnK);
        wmma::mma_sync(acc[j], a, b, acc[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int tn = tn0 + j;
      wmma::store_matrix_sync(sA + (wm * 16) * kGdnBT + tn * 16, acc[j], kGdnBT,
                              wmma::mem_row_major);
    }
  }
  __syncthreads();

  for (int idx = tid; idx < kGdnBT * kGdnBT; idx += kGdnThreads) {
    const int i = idx >> 6;
    const int j = idx & 63;
    if (i < rem) {
      float val = 0.0f;
      if (j < rem && j < i) {
        val = sA[idx] * fast_exp_f32(sG[i] - sG[j]) * sBeta[i];
      }
      const size_t off = ((size_t)(bos + chunk_tok + i) * H + i_h) * kGdnBT + j;
      A[off] = val;
    }
  }
}

__global__ void __launch_bounds__(kGdnThreads)
    gdn_kkt_fwd_kernel(const __half* __restrict__ k,
                       const float* __restrict__ beta,
                       const float* __restrict__ g, float* __restrict__ A,
                       const int* __restrict__ cu_seqlens,
                       const int* __restrict__ chunk_indices, int H, int Hg) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  gdn_kkt_fwd_wmma_body<__half>(k, beta, g, A, cu_seqlens, chunk_indices, H, Hg,
                                smem_raw);
}

__global__ void __launch_bounds__(kGdnThreads) gdn_kkt_fwd_bfloat16_wmma_kernel(
    const __nv_bfloat16* __restrict__ k, const float* __restrict__ beta,
    const float* __restrict__ g, float* __restrict__ A,
    const int* __restrict__ cu_seqlens, const int* __restrict__ chunk_indices,
    int H, int Hg) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char smem_raw[];
  gdn_kkt_fwd_wmma_body<__nv_bfloat16>(k, beta, g, A, cu_seqlens, chunk_indices,
                                       H, Hg, smem_raw);
#else
  asm("trap;");
#endif
}

inline cudaError_t LaunchGdnKktFwd(const void* k, const void* beta,
                                   const void* g, void* A,
                                   const void* cu_seqlens,
                                   const void* chunk_indices, int num_chunks,
                                   int H, int Hg, bool bfloat16,
                                   cudaStream_t stream) {
  if (bfloat16) {
    return LaunchGdnKktFwd_BFloat16(k, beta, g, A, cu_seqlens, chunk_indices,
                                    num_chunks, H, Hg, stream);
  }
  const dim3 grid(num_chunks, H);
  gdn_kkt_fwd_kernel<<<grid, kGdnThreads, kKktSmemBytes, stream>>>(
      static_cast<const __half*>(k), static_cast<const float*>(beta),
      static_cast<const float*>(g), static_cast<float*>(A),
      static_cast<const int*>(cu_seqlens),
      static_cast<const int*>(chunk_indices), H, Hg);
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// GDN recompute_w_u kernel (FP16 WMMA).
//
// u = A @ (v * beta)
// w = A @ (k * beta * exp(g))
// where A is the 64x64 inverse produced by solve_tril, v/u are
// [B, T, H, 128] and k is [B, T, Hg, 128]. The output is produced in four
// 64-column panels. Only 20 KiB of shared memory is used (A 8 KiB, B panel
// 8 KiB, per-warp 16x16 FP32 scratch 4 KiB), allowing two blocks per SM on
// devices with limited shared memory. Rows past the sequence tail are
// zero-padded and not stored.
// ---------------------------------------------------------------------------

constexpr int kRecomputeThreads = 128;
constexpr int kRecomputeSmemBytes = 8192 + 8192 + 4096;  // 20480

template <typename T>
__device__ __forceinline__ void gdn_recompute_wu_wmma_body(
    const T* __restrict__ k, const T* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g,
    const T* __restrict__ A, T* __restrict__ w, T* __restrict__ u,
    const int* __restrict__ cu_seqlens, const int* __restrict__ chunk_indices,
    int H, int Hg, unsigned char* smem_raw) {
  T* sA = reinterpret_cast<T*>(smem_raw);
  T* sB = reinterpret_cast<T*>(smem_raw + 8192);
  float* sScratch = reinterpret_cast<float*>(smem_raw + 16384);

  const int i_tg = blockIdx.x;
  const int i_h = blockIdx.y;
  const int i_n = chunk_indices[i_tg * 2];
  const int i_t = chunk_indices[i_tg * 2 + 1];
  const int bos = cu_seqlens[i_n];
  const int eos = cu_seqlens[i_n + 1];
  const int seq_T = eos - bos;
  const int chunk_tok = i_t * kGdnBT;
  int rem = seq_T - chunk_tok;
  if (rem < 0) rem = 0;
  if (rem > kGdnBT) rem = kGdnBT;
  if (rem <= 0) return;

  const int hg = i_h / (H / Hg);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp;

  // Stage A rows (zero-padded past the sequence tail).
  for (int idx = tid; idx < kGdnBT * 8; idx += kRecomputeThreads) {
    const int r = idx >> 3;
    const int c = idx & 7;
    uint4 va = make_uint4(0u, 0u, 0u, 0u);
    if (r < rem) {
      const size_t off =
          ((size_t)(bos + chunk_tok + r) * H + i_h) * kGdnBT + c * 8;
      va = *reinterpret_cast<const uint4*>(A + off);
    }
    *reinterpret_cast<uint4*>(sA + r * kGdnBT + c * 8) = va;
  }
  __syncthreads();

  const T* k_head = k + ((size_t)(bos + chunk_tok) * Hg + hg) * kGdnK;

  // Four 64-column panels: u panels 0-1, then w panels 2-3.
  for (int panel = 0; panel < 4; ++panel) {
    const int c0 = (panel & 1) * 64;
    const bool is_w = panel >= 2;
    for (int idx = tid; idx < kGdnBT * 8; idx += kRecomputeThreads) {
      const int r = idx >> 3;
      const int c = idx & 7;
      uint4 out = make_uint4(0u, 0u, 0u, 0u);
      if (r < rem) {
        uint4 raw;
        if (is_w) {
          raw = *reinterpret_cast<const uint4*>(
              k_head + (size_t)r * Hg * kGdnK + c0 + c * 8);
        } else {
          const size_t off =
              ((size_t)(bos + chunk_tok + r) * H + i_h) * kGdnV + c0 + c * 8;
          raw = *reinterpret_cast<const uint4*>(v + off);
        }
        const size_t boff = (size_t)(bos + chunk_tok + r) * H + i_h;
        const float bf = beta[boff];
        const float gf = is_w ? fast_exp_f32(g[boff]) : 1.0f;
        float vals[8];
        ElemTraits<T>::unpack8(raw, vals);
#pragma unroll
        for (int j = 0; j < 8; ++j) vals[j] *= bf * gf;
        out = ElemTraits<T>::pack8(vals);
      }
      *reinterpret_cast<uint4*>(sB + r * 64 + c * 8) = out;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc[j], 0.0f);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a;
      wmma::load_matrix_sync(a, sA + (wm * 16) * kGdnBT + kk * 16, kGdnBT);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int tn = j;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> b;
        wmma::load_matrix_sync(b, sB + (kk * 16) * 64 + tn * 16, 64);
        wmma::mma_sync(acc[j], a, b, acc[j]);
      }
    }
    T* out_ptr = is_w ? w : u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int tn = j;
      float* scratch = sScratch + warp * 256;
      wmma::store_matrix_sync(scratch, acc[j], 16, wmma::mem_row_major);
      __syncwarp();
      const int e0 = lane * 8;
      const int rlocal = e0 >> 4;
      const int clocal = e0 & 15;
      const int r = wm * 16 + rlocal;
      if (r < rem) {
        const size_t off = ((size_t)(bos + chunk_tok + r) * H + i_h) * kGdnK +
                           c0 + tn * 16 + clocal;
        *reinterpret_cast<uint4*>(out_ptr + off) =
            ElemTraits<T>::pack8(scratch + e0);
      }
      __syncwarp();
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(kRecomputeThreads) gdn_recompute_wu_kernel(
    const __half* __restrict__ k, const __half* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g,
    const __half* __restrict__ A, __half* __restrict__ w,
    __half* __restrict__ u, const int* __restrict__ cu_seqlens,
    const int* __restrict__ chunk_indices, int H, int Hg) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  gdn_recompute_wu_wmma_body<__half>(k, v, beta, g, A, w, u, cu_seqlens,
                                     chunk_indices, H, Hg, smem_raw);
}

__global__ void __launch_bounds__(kRecomputeThreads)
    gdn_recompute_wu_bfloat16_wmma_kernel(
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ v, const float* __restrict__ beta,
        const float* __restrict__ g, const __nv_bfloat16* __restrict__ A,
        __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ u,
        const int* __restrict__ cu_seqlens,
        const int* __restrict__ chunk_indices, int H, int Hg) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char smem_raw[];
  gdn_recompute_wu_wmma_body<__nv_bfloat16>(k, v, beta, g, A, w, u, cu_seqlens,
                                            chunk_indices, H, Hg, smem_raw);
#else
  asm("trap;");
#endif
}

inline cudaError_t LaunchGdnRecomputeWu(const void* k, const void* v,
                                        const void* beta, const void* g,
                                        const void* A, void* w, void* u,
                                        const void* cu_seqlens,
                                        const void* chunk_indices,
                                        int num_chunks, int H, int Hg,
                                        bool bfloat16, cudaStream_t stream) {
  if (bfloat16) {
    return LaunchGdnRecomputeWu_BFloat16(k, v, beta, g, A, w, u, cu_seqlens,
                                         chunk_indices, num_chunks, H, Hg,
                                         stream);
  }
  const dim3 grid(num_chunks, H);
  gdn_recompute_wu_kernel<<<grid, kRecomputeThreads, kRecomputeSmemBytes,
                            stream>>>(
      static_cast<const __half*>(k), static_cast<const __half*>(v),
      static_cast<const float*>(beta), static_cast<const float*>(g),
      static_cast<const __half*>(A), static_cast<__half*>(w),
      static_cast<__half*>(u), static_cast<const int*>(cu_seqlens),
      static_cast<const int*>(chunk_indices), H, Hg);
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// GDN chunk state recurrence kernel (FP16 WMMA).
//
// One block owns a (BV=32 rows of V, sequence, value-head) tile and walks the
// sequence's chunks in order, keeping the FP32 state [BV, 128] in shared
// memory. For each chunk it:
//   - stores the entering state (FP16) to h[slot, head, value, key]
//   - computes v_raw = u - w @ h^T and stores v_raw (FP16) to v_new
//   - gates v = v_raw * exp(g_last - g_t), scales h by exp(g_last)
//   - updates h += v^T @ k
// matching the Triton recurrence order. Initial/final states are [N,H,V,K].
// ---------------------------------------------------------------------------

constexpr int kDeltaHBV = 32;
constexpr int kDeltaHSmemBytes = 16384 + 16384 + 8192 + 8192 + 256;  // 49408

template <typename T>
__device__ __forceinline__ void gdn_chunk_delta_h_wmma_body(
    const T* __restrict__ k, const T* __restrict__ w, const T* __restrict__ u,
    const float* __restrict__ g, T* __restrict__ h, T* __restrict__ v_new,
    const void* __restrict__ initial_state, float* __restrict__ final_state,
    void* __restrict__ checkpoint_state,
    const void* __restrict__ checkpoint_offsets, int checkpoint_offsets_int64,
    int checkpoint_format, const int* __restrict__ cu_seqlens,
    const void* __restrict__ chunk_offsets, int H, int Hg, int initial_format,
    int store_final, int offsets_int64, int h_chunks, unsigned char* smem_raw) {
  float* sState = reinterpret_cast<float*>(smem_raw);
  T* sW = reinterpret_cast<T*>(smem_raw + 16384);
  T* sHh = reinterpret_cast<T*>(smem_raw + 32768);
  T* sVg = sHh;
  float* sOut = reinterpret_cast<float*>(smem_raw + 40960);
  float* sGate = reinterpret_cast<float*>(smem_raw + 49152);

  constexpr int kDeltaHVTiles = kGdnV / kDeltaHBV;
  const int i_v = blockIdx.x % kDeltaHVTiles;
  const int i_nh = blockIdx.x / kDeltaHVTiles;
  const int i_h = i_nh % H;
  const int i_n = i_nh / H;
  const int v0 = i_v * kDeltaHBV;
  const int bos = cu_seqlens[i_n];
  const int eos = cu_seqlens[i_n + 1];
  const int seq_T = eos - bos;
  const int NT = (seq_T + kGdnBT - 1) / kGdnBT;
  const long long boh = offsets_int64
                            ? static_cast<const long long*>(chunk_offsets)[i_n]
                            : static_cast<const int*>(chunk_offsets)[i_n];
  const long long cp_off =
      (checkpoint_state != nullptr && checkpoint_offsets != nullptr)
          ? (checkpoint_offsets_int64
                 ? static_cast<const long long*>(checkpoint_offsets)[i_n]
                 : static_cast<const int*>(checkpoint_offsets)[i_n])
          : 0;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int hg = i_h / (H / Hg);

  for (int idx = tid; idx < kDeltaHBV * kGdnK; idx += kGdnThreads) {
    const int r = idx >> 7;
    const int c = idx & 127;
    float val = 0.0f;
    if (initial_state != nullptr) {
      const size_t off =
          ((size_t)(i_n * H + i_h) * kGdnV + (v0 + r)) * kGdnK + c;
      val = load_state_value(initial_state, initial_format, off);
    }
    sState[idx] = val;
  }
  __syncthreads();

  for (int i_t = 0; i_t < NT; ++i_t) {
    const int chunk_tok = i_t * kGdnBT;
    int rem = seq_T - chunk_tok;
    if (rem > kGdnBT) rem = kGdnBT;
    if (rem <= 0) break;
    const long long slot = boh + i_t;

    // Emit the entering state both to local FP16 staging and to global h.
    for (int idx = tid; idx < kDeltaHBV * 16; idx += kGdnThreads) {
      const int r = idx >> 4;
      const int c = idx & 15;
      const float* sp = sState + r * kGdnK + c * 8;
      const uint4 packed = ElemTraits<T>::pack8(sp);
      *reinterpret_cast<uint4*>(sHh + r * kGdnK + c * 8) = packed;
      if (slot >= 0 && slot < h_chunks) {
        const size_t hoff =
            (((size_t)(slot * H + i_h) * kGdnV + (v0 + r)) * kGdnK) + c * 8;
        *reinterpret_cast<uint4*>(h + hoff) = packed;
      }
    }
    if (cp_off > 0 && cp_off < seq_T && chunk_tok == cp_off) {
      const size_t cp_base =
          ((size_t)i_n * H + i_h) * kGdnV * kGdnK + (size_t)v0 * kGdnK;
      for (int idx = tid; idx < kDeltaHBV * kGdnK; idx += kGdnThreads) {
        const int r = idx >> 7;
        const int c = idx & 127;
        store_state_value(checkpoint_state, checkpoint_format,
                          cp_base + (size_t)r * kGdnK + c, sState[idx]);
      }
    }

    // Stage w chunk.
    const T* w_head = w + ((size_t)(bos + chunk_tok) * H + i_h) * kGdnK;
    for (int idx = tid; idx < kGdnBT * 16; idx += kGdnThreads) {
      const int r = idx >> 4;
      const int c = idx & 15;
      uint4 vv = make_uint4(0u, 0u, 0u, 0u);
      if (r < rem) {
        vv = *reinterpret_cast<const uint4*>(w_head + (size_t)r * H * kGdnK +
                                             c * 8);
      }
      *reinterpret_cast<uint4*>(sW + r * kGdnK + c * 8) = vv;
    }

    if (tid < kGdnBT) {
      sGate[tid] =
          (tid < rem) ? g[(size_t)(bos + chunk_tok + tid) * H + i_h] : 0.0f;
    }
    const float g_last = g[(size_t)(bos + chunk_tok + rem - 1) * H + i_h];
    __syncthreads();

    // b_v = u - w @ h^T : [64, 32].
    {
      const int wm = warp >> 1;
      const int wn = warp & 1;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.0f);
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a;
        wmma::load_matrix_sync(a, sW + (wm * 16) * kGdnK + kk * 16, kGdnK);
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b;
        wmma::load_matrix_sync(b, sHh + (wn * 16) * kGdnK + kk * 16, kGdnK);
        wmma::mma_sync(acc, a, b, acc);
      }
      wmma::store_matrix_sync(sOut + (wm * 16) * kDeltaHBV + wn * 16, acc,
                              kDeltaHBV, wmma::mem_row_major);
    }
    __syncthreads();

    // Store v_new (raw), build gated FP16 v for the state update, scale
    // the FP32 state by exp(g_last), and stage k.
    for (int idx = tid; idx < kGdnBT * kDeltaHBV; idx += kGdnThreads) {
      const int r = idx >> 5;
      const int c = idx & 31;
      if (r < rem) {
        const size_t uoff =
            ((size_t)(bos + chunk_tok + r) * H + i_h) * kGdnV + v0 + c;
        const float raw = ElemTraits<T>::to_float(u[uoff]) - sOut[idx];
        v_new[uoff] = ElemTraits<T>::from_float(raw);
        const float gate = fast_exp_f32(g_last - sGate[r]);
        sVg[r * kDeltaHBV + c] = ElemTraits<T>::from_float(raw * gate);
      } else {
        sVg[r * kDeltaHBV + c] = ElemTraits<T>::from_float(0.0f);
      }
    }
    const float g_last_exp = fast_exp_f32(g_last);
    for (int idx = tid; idx < kDeltaHBV * kGdnK; idx += kGdnThreads) {
      sState[idx] *= g_last_exp;
    }
    const T* k_head = k + ((size_t)(bos + chunk_tok) * Hg + hg) * kGdnK;
    for (int idx = tid; idx < kGdnBT * 16; idx += kGdnThreads) {
      const int r = idx >> 4;
      const int c = idx & 15;
      uint4 vv = make_uint4(0u, 0u, 0u, 0u);
      if (r < rem) {
        vv = *reinterpret_cast<const uint4*>(k_head + (size_t)r * Hg * kGdnK +
                                             c * 8);
      }
      *reinterpret_cast<uint4*>(sW + r * kGdnK + c * 8) = vv;
    }
    __syncthreads();

    // h += v^T @ k : [32, 128], accumulating into the scaled state.
    {
      const int wm = warp >> 2;
      const int wn0 = (warp & 3) * 2;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        wmma::load_matrix_sync(acc[j],
                               sState + (wm * 16) * kGdnK + (wn0 + j) * 16,
                               kGdnK, wmma::mem_row_major);
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::col_major> a;
        wmma::load_matrix_sync(a, sVg + wm * 16 + kk * 16 * kDeltaHBV,
                               kDeltaHBV);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int tn = wn0 + j;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> b;
          wmma::load_matrix_sync(b, sW + (kk * 16) * kGdnK + tn * 16, kGdnK);
          wmma::mma_sync(acc[j], a, b, acc[j]);
        }
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        wmma::store_matrix_sync(sState + (wm * 16) * kGdnK + (wn0 + j) * 16,
                                acc[j], kGdnK, wmma::mem_row_major);
      }
    }
    __syncthreads();
  }

  if (store_final && final_state != nullptr) {
    for (int idx = tid; idx < kDeltaHBV * kGdnK; idx += kGdnThreads) {
      const int r = idx >> 7;
      const int c = idx & 127;
      const size_t off =
          ((size_t)(i_n * H + i_h) * kGdnV + (v0 + r)) * kGdnK + c;
      final_state[off] = sState[idx];
    }
  }
}

__global__ void __launch_bounds__(kGdnThreads) gdn_chunk_delta_h_kernel(
    const __half* __restrict__ k, const __half* __restrict__ w,
    const __half* __restrict__ u, const float* __restrict__ g,
    __half* __restrict__ h, __half* __restrict__ v_new,
    const void* __restrict__ initial_state, float* __restrict__ final_state,
    void* __restrict__ checkpoint_state,
    const void* __restrict__ checkpoint_offsets, int checkpoint_offsets_int64,
    int checkpoint_format, const int* __restrict__ cu_seqlens,
    const void* __restrict__ chunk_offsets, int H, int Hg, int initial_format,
    int store_final, int offsets_int64, int h_chunks) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  gdn_chunk_delta_h_wmma_body<__half>(
      k, w, u, g, h, v_new, initial_state, final_state, checkpoint_state,
      checkpoint_offsets, checkpoint_offsets_int64, checkpoint_format,
      cu_seqlens, chunk_offsets, H, Hg, initial_format, store_final,
      offsets_int64, h_chunks, smem_raw);
}

__global__ void __launch_bounds__(kGdnThreads)
    gdn_chunk_delta_h_bfloat16_wmma_kernel(
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ w,
        const __nv_bfloat16* __restrict__ u, const float* __restrict__ g,
        __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ v_new,
        const void* __restrict__ initial_state, float* __restrict__ final_state,
        void* __restrict__ checkpoint_state,
        const void* __restrict__ checkpoint_offsets,
        int checkpoint_offsets_int64, int checkpoint_format,
        const int* __restrict__ cu_seqlens,
        const void* __restrict__ chunk_offsets, int H, int Hg,
        int initial_format, int store_final, int offsets_int64, int h_chunks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char smem_raw[];
  gdn_chunk_delta_h_wmma_body<__nv_bfloat16>(
      k, w, u, g, h, v_new, initial_state, final_state, checkpoint_state,
      checkpoint_offsets, checkpoint_offsets_int64, checkpoint_format,
      cu_seqlens, chunk_offsets, H, Hg, initial_format, store_final,
      offsets_int64, h_chunks, smem_raw);
#else
  asm("trap;");
#endif
}

inline cudaError_t LaunchGdnDeltaH(
    const void* k, const void* w, const void* u, const void* g, void* h,
    void* v_new, const void* initial_state, void* final_state,
    void* checkpoint_state, const void* checkpoint_offsets,
    int checkpoint_offsets_int64, int checkpoint_format, const void* cu_seqlens,
    const void* chunk_offsets, int offsets_int64, int h_chunks, int N, int H,
    int Hg, int initial_format, int store_final, bool bfloat16,
    cudaStream_t stream) {
  if (bfloat16) {
    return LaunchGdnDeltaH_BFloat16(
        k, w, u, g, h, v_new, initial_state, final_state, checkpoint_state,
        checkpoint_offsets, checkpoint_offsets_int64, checkpoint_format,
        cu_seqlens, chunk_offsets, offsets_int64, h_chunks, N, H, Hg,
        initial_format, store_final, stream);
  }
  const cudaError_t status =
      configure_max_dynamic_smem(gdn_chunk_delta_h_kernel, kDeltaHSmemBytes);
  if (status != cudaSuccess) return status;
  const dim3 grid(kGdnV / kDeltaHBV * N * H);
  gdn_chunk_delta_h_kernel<<<grid, kGdnThreads, kDeltaHSmemBytes, stream>>>(
      static_cast<const __half*>(k), static_cast<const __half*>(w),
      static_cast<const __half*>(u), static_cast<const float*>(g),
      static_cast<__half*>(h), static_cast<__half*>(v_new), initial_state,
      static_cast<float*>(final_state), checkpoint_state, checkpoint_offsets,
      checkpoint_offsets_int64, checkpoint_format,
      static_cast<const int*>(cu_seqlens), chunk_offsets, H, Hg, initial_format,
      store_final, offsets_int64, h_chunks);
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Bfloat16 scalar kernels. They mirror the float16 WMMA kernels' tiling,
// FP32 accumulation order and element-dtype rounding points.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float bf16_to_float(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 float_to_bf16(float v) {
  return __float2bfloat16_rn(v);
}

__global__ void __launch_bounds__(kGdnThreads) gdn_chunk_fwd_o_bfloat16_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const __nv_bfloat16* __restrict__ h,
    const float* __restrict__ g, __nv_bfloat16* __restrict__ o,
    const int* __restrict__ cu_seqlens, const int* __restrict__ chunk_indices,
    float scale, int H, int Hg) {
  // sQ [64, 128] (16 KiB), sA [64, 64] (8 KiB), sKV [64, 128] (16 KiB,
  // reused for k then 64-row h tiles), sG [64] (256 B).
  __shared__ __align__(16) unsigned char smem_raw[16384 + 8192 + 16384 + 256];
  __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
  __nv_bfloat16* sKV = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
  float* sG = reinterpret_cast<float*>(smem_raw + 40960);

  const int i_tg = blockIdx.x;
  const int i_h = blockIdx.y;
  const int i_n = chunk_indices[i_tg * 2];
  const int i_t = chunk_indices[i_tg * 2 + 1];
  const int bos = cu_seqlens[i_n];
  const int eos = cu_seqlens[i_n + 1];
  const int seq_T = eos - bos;
  const int chunk_tok = i_t * kGdnBT;
  int rem = seq_T - chunk_tok;
  if (rem < 0) rem = 0;
  if (rem > kGdnBT) rem = kGdnBT;
  if (rem <= 0) return;

  const int hg = i_h / (H / Hg);
  const int tid = threadIdx.x;

  if (tid < kGdnBT) {
    sG[tid] = (tid < rem) ? g[(size_t)(bos + chunk_tok + tid) * H + i_h] : 0.0f;
  }

  const __nv_bfloat16* q_head =
      q + ((size_t)(bos + chunk_tok) * Hg + hg) * kGdnK;
  const __nv_bfloat16* k_head =
      k + ((size_t)(bos + chunk_tok) * Hg + hg) * kGdnK;
  for (int idx = tid; idx < kGdnBT * kGdnK; idx += kGdnThreads) {
    const int r = idx >> 7;
    const int c = idx & 127;
    if (r < rem) {
      sQ[idx] = q_head[(size_t)r * Hg * kGdnK + c];
      sKV[idx] = k_head[(size_t)r * Hg * kGdnK + c];
    } else {
      sQ[idx] = float_to_bf16(0.0f);
      sKV[idx] = float_to_bf16(0.0f);
    }
  }
  __syncthreads();

  for (int idx = tid; idx < kGdnBT * kGdnBT; idx += kGdnThreads) {
    const int i = idx >> 6;
    const int j = idx & 63;
    __nv_bfloat16 out = float_to_bf16(0.0f);
    if (i < rem && j < rem && j <= i) {
      float dot = 0.0f;
#pragma unroll
      for (int kk = 0; kk < kGdnK; ++kk) {
        dot += bf16_to_float(sQ[i * kGdnK + kk]) *
               bf16_to_float(sKV[j * kGdnK + kk]);
      }
      out = float_to_bf16(dot * fast_exp_f32(sG[i] - sG[j]));
    }
    sA[idx] = out;
  }
  __syncthreads();

  const __nv_bfloat16* h_base = h + ((size_t)i_tg * H + i_h) * (kGdnV * kGdnK);
  const int vd_local = tid & 63;
  const int i_start = tid >> 6;
  constexpr int kRowsPerThread = kGdnBT / 4;
  for (int v_tile = 0; v_tile < kGdnV; v_tile += 64) {
    for (int idx = tid; idx < 64 * kGdnK; idx += kGdnThreads) {
      const int r = idx >> 7;
      const int c = idx & 127;
      sKV[idx] = h_base[(size_t)(v_tile + r) * kGdnK + c];
    }
    __syncthreads();
    float state_vals[kRowsPerThread];
    for (int q = 0, i = i_start; q < kRowsPerThread; ++q, i += 4) {
      float state = 0.0f;
      if (i < rem) {
#pragma unroll
        for (int kk = 0; kk < kGdnK; ++kk) {
          state += bf16_to_float(sQ[i * kGdnK + kk]) *
                   bf16_to_float(sKV[vd_local * kGdnK + kk]);
        }
        state *= fast_exp_f32(sG[i]);
      }
      state_vals[q] = state;
    }
    __syncthreads();
    // Reuse the sKV buffer for the 64x64 v tile so the A @ v loop reads
    // shared memory instead of reloading v from global per row.
    __nv_bfloat16* sV = sKV;
    for (int idx = tid; idx < kGdnBT * 64; idx += kGdnThreads) {
      const int r = idx >> 6;
      const int c = idx & 63;
      sV[idx] = (r < rem)
                    ? v[((size_t)(bos + chunk_tok + r) * H + i_h) * kGdnV +
                        v_tile + c]
                    : float_to_bf16(0.0f);
    }
    __syncthreads();
    for (int q = 0, i = i_start; q < kRowsPerThread; ++q, i += 4) {
      if (i >= rem) continue;
      float av = 0.0f;
      for (int j = 0; j <= i; ++j) {
        av += bf16_to_float(sA[i * kGdnBT + j]) *
              bf16_to_float(sV[j * 64 + vd_local]);
      }
      const size_t ooff =
          ((size_t)(bos + chunk_tok + i) * H + i_h) * kGdnV + v_tile + vd_local;
      o[ooff] = float_to_bf16((state_vals[q] + av) * scale);
    }
    __syncthreads();
  }
}

inline cudaError_t LaunchGdnChunkFwdO_BFloat16(
    const void* q, const void* k, const void* v, const void* h, const void* g,
    void* o, const void* cu_seqlens, const void* chunk_indices, float scale,
    int num_chunks, int H, int Hg, cudaStream_t stream) {
  const dim3 grid(num_chunks, H);
  if (UseBfloat16Mma()) {
    const cudaError_t status = configure_max_dynamic_smem(
        gdn_chunk_fwd_o_bfloat16_wmma_kernel, kGdnSmemBytes);
    if (status != cudaSuccess) return status;
    gdn_chunk_fwd_o_bfloat16_wmma_kernel<<<grid, kGdnThreads, kGdnSmemBytes,
                                           stream>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v),
        static_cast<const __nv_bfloat16*>(h), static_cast<const float*>(g),
        static_cast<__nv_bfloat16*>(o), static_cast<const int*>(cu_seqlens),
        static_cast<const int*>(chunk_indices), scale, H, Hg);
    return cudaGetLastError();
  }
  gdn_chunk_fwd_o_bfloat16_kernel<<<grid, kGdnThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(q),
      static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(v),
      static_cast<const __nv_bfloat16*>(h), static_cast<const float*>(g),
      static_cast<__nv_bfloat16*>(o), static_cast<const int*>(cu_seqlens),
      static_cast<const int*>(chunk_indices), scale, H, Hg);
  return cudaGetLastError();
}

__global__ void __launch_bounds__(kGdnThreads) gdn_kkt_fwd_bfloat16_kernel(
    const __nv_bfloat16* __restrict__ k, const float* __restrict__ beta,
    const float* __restrict__ g, float* __restrict__ A,
    const int* __restrict__ cu_seqlens, const int* __restrict__ chunk_indices,
    int H, int Hg) {
  __shared__ __align__(16) __nv_bfloat16 sK[kGdnBT * kGdnK];
  __shared__ __align__(16) float sG[kGdnBT];
  __shared__ __align__(16) float sBeta[kGdnBT];

  const int i_tg = blockIdx.x;
  const int i_h = blockIdx.y;
  const int i_n = chunk_indices[i_tg * 2];
  const int i_t = chunk_indices[i_tg * 2 + 1];
  const int bos = cu_seqlens[i_n];
  const int eos = cu_seqlens[i_n + 1];
  const int seq_T = eos - bos;
  const int chunk_tok = i_t * kGdnBT;
  int rem = seq_T - chunk_tok;
  if (rem < 0) rem = 0;
  if (rem > kGdnBT) rem = kGdnBT;
  if (rem <= 0) return;

  const int hg = i_h / (H / Hg);
  const int tid = threadIdx.x;
  if (tid < kGdnBT) {
    if (tid < rem) {
      const size_t off = (size_t)(bos + chunk_tok + tid) * H + i_h;
      sG[tid] = g[off];
      sBeta[tid] = beta[off];
    } else {
      sG[tid] = 0.0f;
      sBeta[tid] = 0.0f;
    }
  }
  const __nv_bfloat16* k_head =
      k + ((size_t)(bos + chunk_tok) * Hg + hg) * kGdnK;
  for (int idx = tid; idx < kGdnBT * kGdnK; idx += kGdnThreads) {
    const int r = idx >> 7;
    const int c = idx & 127;
    sK[idx] =
        (r < rem) ? k_head[(size_t)r * Hg * kGdnK + c] : float_to_bf16(0.0f);
  }
  __syncthreads();

  for (int idx = tid; idx < kGdnBT * kGdnBT; idx += kGdnThreads) {
    const int i = idx >> 6;
    const int j = idx & 63;
    if (i < rem) {
      float val = 0.0f;
      if (j < rem && j < i) {
        float dot = 0.0f;
#pragma unroll
        for (int kk = 0; kk < kGdnK; ++kk) {
          dot += bf16_to_float(sK[i * kGdnK + kk]) *
                 bf16_to_float(sK[j * kGdnK + kk]);
        }
        val = dot * fast_exp_f32(sG[i] - sG[j]) * sBeta[i];
      }
      const size_t off = ((size_t)(bos + chunk_tok + i) * H + i_h) * kGdnBT + j;
      A[off] = val;
    }
  }
}

inline cudaError_t LaunchGdnKktFwd_BFloat16(const void* k, const void* beta,
                                            const void* g, void* A,
                                            const void* cu_seqlens,
                                            const void* chunk_indices,
                                            int num_chunks, int H, int Hg,
                                            cudaStream_t stream) {
  const dim3 grid(num_chunks, H);
  if (UseBfloat16Mma()) {
    gdn_kkt_fwd_bfloat16_wmma_kernel<<<grid, kGdnThreads, kKktSmemBytes,
                                       stream>>>(
        static_cast<const __nv_bfloat16*>(k), static_cast<const float*>(beta),
        static_cast<const float*>(g), static_cast<float*>(A),
        static_cast<const int*>(cu_seqlens),
        static_cast<const int*>(chunk_indices), H, Hg);
    return cudaGetLastError();
  }
  gdn_kkt_fwd_bfloat16_kernel<<<grid, kGdnThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(k), static_cast<const float*>(beta),
      static_cast<const float*>(g), static_cast<float*>(A),
      static_cast<const int*>(cu_seqlens),
      static_cast<const int*>(chunk_indices), H, Hg);
  return cudaGetLastError();
}

__global__ void __launch_bounds__(kGdnThreads) gdn_recompute_wu_bfloat16_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g,
    const __nv_bfloat16* __restrict__ A, __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ u, const int* __restrict__ cu_seqlens,
    const int* __restrict__ chunk_indices, int H, int Hg) {
  __shared__ __align__(16) __nv_bfloat16 sA[kGdnBT * kGdnBT];
  __shared__ __align__(16) __nv_bfloat16 sB[kGdnBT * 64];

  const int i_tg = blockIdx.x;
  const int i_h = blockIdx.y;
  const int i_n = chunk_indices[i_tg * 2];
  const int i_t = chunk_indices[i_tg * 2 + 1];
  const int bos = cu_seqlens[i_n];
  const int eos = cu_seqlens[i_n + 1];
  const int seq_T = eos - bos;
  const int chunk_tok = i_t * kGdnBT;
  int rem = seq_T - chunk_tok;
  if (rem < 0) rem = 0;
  if (rem > kGdnBT) rem = kGdnBT;
  if (rem <= 0) return;

  const int hg = i_h / (H / Hg);
  const int tid = threadIdx.x;

  for (int idx = tid; idx < kGdnBT * kGdnBT; idx += kGdnThreads) {
    const int r = idx >> 6;
    const int c = idx & 63;
    if (r < rem) {
      const size_t off = ((size_t)(bos + chunk_tok + r) * H + i_h) * kGdnBT + c;
      sA[idx] = A[off];
    } else {
      sA[idx] = float_to_bf16(0.0f);
    }
  }
  __syncthreads();

  const __nv_bfloat16* k_head =
      k + ((size_t)(bos + chunk_tok) * Hg + hg) * kGdnK;
  for (int panel = 0; panel < 4; ++panel) {
    const int c0 = (panel & 1) * 64;
    const bool is_w = panel >= 2;
    for (int idx = tid; idx < kGdnBT * 64; idx += kGdnThreads) {
      const int r = idx >> 6;
      const int c = idx & 63;
      __nv_bfloat16 val = float_to_bf16(0.0f);
      if (r < rem) {
        __nv_bfloat16 raw;
        if (is_w) {
          raw = k_head[(size_t)r * Hg * kGdnK + c0 + c];
        } else {
          const size_t off =
              ((size_t)(bos + chunk_tok + r) * H + i_h) * kGdnV + c0 + c;
          raw = v[off];
        }
        const size_t boff = (size_t)(bos + chunk_tok + r) * H + i_h;
        const float bf = beta[boff];
        const float gf = is_w ? fast_exp_f32(g[boff]) : 1.0f;
        val = float_to_bf16(bf16_to_float(raw) * bf * gf);
      }
      sB[idx] = val;
    }
    __syncthreads();

    __nv_bfloat16* out_ptr = is_w ? w : u;
    for (int idx = tid; idx < kGdnBT * 64; idx += kGdnThreads) {
      const int r = idx >> 6;
      const int c = idx & 63;
      if (r >= rem) continue;
      float dot = 0.0f;
#pragma unroll
      for (int kk = 0; kk < kGdnBT; ++kk) {
        dot +=
            bf16_to_float(sA[r * kGdnBT + kk]) * bf16_to_float(sB[kk * 64 + c]);
      }
      const size_t off =
          ((size_t)(bos + chunk_tok + r) * H + i_h) * kGdnK + c0 + c;
      out_ptr[off] = float_to_bf16(dot);
    }
    __syncthreads();
  }
}

inline cudaError_t LaunchGdnRecomputeWu_BFloat16(
    const void* k, const void* v, const void* beta, const void* g,
    const void* A, void* w, void* u, const void* cu_seqlens,
    const void* chunk_indices, int num_chunks, int H, int Hg,
    cudaStream_t stream) {
  const dim3 grid(num_chunks, H);
  if (UseBfloat16Mma()) {
    gdn_recompute_wu_bfloat16_wmma_kernel<<<grid, kRecomputeThreads,
                                            kRecomputeSmemBytes, stream>>>(
        static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v), static_cast<const float*>(beta),
        static_cast<const float*>(g), static_cast<const __nv_bfloat16*>(A),
        static_cast<__nv_bfloat16*>(w), static_cast<__nv_bfloat16*>(u),
        static_cast<const int*>(cu_seqlens),
        static_cast<const int*>(chunk_indices), H, Hg);
    return cudaGetLastError();
  }
  gdn_recompute_wu_bfloat16_kernel<<<grid, kGdnThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(v), static_cast<const float*>(beta),
      static_cast<const float*>(g), static_cast<const __nv_bfloat16*>(A),
      static_cast<__nv_bfloat16*>(w), static_cast<__nv_bfloat16*>(u),
      static_cast<const int*>(cu_seqlens),
      static_cast<const int*>(chunk_indices), H, Hg);
  return cudaGetLastError();
}

__global__ void __launch_bounds__(kGdnThreads)
    gdn_chunk_delta_h_bfloat16_kernel(
        const __nv_bfloat16* __restrict__ k,
        const __nv_bfloat16* __restrict__ w,
        const __nv_bfloat16* __restrict__ u, const float* __restrict__ g,
        __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ v_new,
        const void* __restrict__ initial_state, float* __restrict__ final_state,
        void* __restrict__ checkpoint_state,
        const void* __restrict__ checkpoint_offsets,
        int checkpoint_offsets_int64, int checkpoint_format,
        const int* __restrict__ cu_seqlens,
        const void* __restrict__ chunk_offsets, int H, int Hg,
        int initial_format, int store_final, int offsets_int64, int h_chunks) {
  __shared__ __align__(16) float sState[kDeltaHBV][kGdnK];
  __shared__ __align__(16) __nv_bfloat16 sW[kGdnBT][kGdnK];
  __shared__ __align__(16) __nv_bfloat16 sHh[kDeltaHBV][kGdnK];
  __shared__ __align__(16) __nv_bfloat16 sVg[kGdnBT][kDeltaHBV];
  __shared__ __align__(16) float sGate[kGdnBT];

  constexpr int kDeltaHVTiles = kGdnV / kDeltaHBV;
  const int i_v = blockIdx.x % kDeltaHVTiles;
  const int i_nh = blockIdx.x / kDeltaHVTiles;
  const int i_h = i_nh % H;
  const int i_n = i_nh / H;
  const int v0 = i_v * kDeltaHBV;
  const int bos = cu_seqlens[i_n];
  const int eos = cu_seqlens[i_n + 1];
  const int seq_T = eos - bos;
  const int NT = (seq_T + kGdnBT - 1) / kGdnBT;
  const long long boh = offsets_int64
                            ? static_cast<const long long*>(chunk_offsets)[i_n]
                            : static_cast<const int*>(chunk_offsets)[i_n];
  const long long cp_off =
      (checkpoint_state != nullptr && checkpoint_offsets != nullptr)
          ? (checkpoint_offsets_int64
                 ? static_cast<const long long*>(checkpoint_offsets)[i_n]
                 : static_cast<const int*>(checkpoint_offsets)[i_n])
          : 0;
  const int tid = threadIdx.x;
  const int hg = i_h / (H / Hg);

  for (int idx = tid; idx < kDeltaHBV * kGdnK; idx += kGdnThreads) {
    const int r = idx >> 7;
    const int c = idx & 127;
    float val = 0.0f;
    if (initial_state != nullptr) {
      const size_t off =
          ((size_t)(i_n * H + i_h) * kGdnV + (v0 + r)) * kGdnK + c;
      if (initial_format == 0) {
        val = static_cast<const float*>(initial_state)[off];
      } else if (initial_format == 1) {
        val = __half2float(static_cast<const __half*>(initial_state)[off]);
      } else {
        val = bf16_to_float(
            static_cast<const __nv_bfloat16*>(initial_state)[off]);
      }
    }
    sState[r][c] = val;
  }
  __syncthreads();

  for (int i_t = 0; i_t < NT; ++i_t) {
    const int chunk_tok = i_t * kGdnBT;
    int rem = seq_T - chunk_tok;
    if (rem > kGdnBT) rem = kGdnBT;
    if (rem <= 0) break;
    const long long slot = boh + i_t;

    for (int idx = tid; idx < kDeltaHBV * kGdnK; idx += kGdnThreads) {
      const int r = idx >> 7;
      const int c = idx & 127;
      const __nv_bfloat16 bf = float_to_bf16(sState[r][c]);
      sHh[r][c] = bf;
      if (slot >= 0 && slot < h_chunks) {
        const size_t hoff =
            (((size_t)(slot * H + i_h) * kGdnV + (v0 + r)) * kGdnK) + c;
        h[hoff] = bf;
      }
    }
    if (cp_off > 0 && cp_off < seq_T && chunk_tok == cp_off) {
      const size_t cp_base =
          ((size_t)i_n * H + i_h) * kGdnV * kGdnK + (size_t)v0 * kGdnK;
      for (int idx = tid; idx < kDeltaHBV * kGdnK; idx += kGdnThreads) {
        const int r = idx >> 7;
        const int c = idx & 127;
        store_state_value(checkpoint_state, checkpoint_format,
                          cp_base + (size_t)r * kGdnK + c, sState[r][c]);
      }
    }

    const __nv_bfloat16* w_head =
        w + ((size_t)(bos + chunk_tok) * H + i_h) * kGdnK;
    for (int idx = tid; idx < kGdnBT * kGdnK; idx += kGdnThreads) {
      const int r = idx >> 7;
      const int c = idx & 127;
      sW[r][c] =
          (r < rem) ? w_head[(size_t)r * H * kGdnK + c] : float_to_bf16(0.0f);
    }
    if (tid < kGdnBT) {
      sGate[tid] =
          (tid < rem) ? g[(size_t)(bos + chunk_tok + tid) * H + i_h] : 0.0f;
    }
    const float g_last = g[(size_t)(bos + chunk_tok + rem - 1) * H + i_h];
    __syncthreads();

    for (int idx = tid; idx < kGdnBT * kDeltaHBV; idx += kGdnThreads) {
      const int r = idx >> 5;
      const int c = idx & 31;
      if (r < rem) {
        float dot = 0.0f;
#pragma unroll
        for (int kk = 0; kk < kGdnK; ++kk) {
          dot += bf16_to_float(sW[r][kk]) * bf16_to_float(sHh[c][kk]);
        }
        const size_t uoff =
            ((size_t)(bos + chunk_tok + r) * H + i_h) * kGdnV + v0 + c;
        const float raw = bf16_to_float(u[uoff]) - dot;
        v_new[uoff] = float_to_bf16(raw);
        const float gate = fast_exp_f32(g_last - sGate[r]);
        sVg[r][c] = float_to_bf16(raw * gate);
      } else {
        sVg[r][c] = float_to_bf16(0.0f);
      }
    }
    __syncthreads();

    const float g_last_exp = fast_exp_f32(g_last);
    for (int idx = tid; idx < kDeltaHBV * kGdnK; idx += kGdnThreads) {
      const int r = idx >> 7;
      const int c = idx & 127;
      sState[r][c] *= g_last_exp;
    }
    const __nv_bfloat16* k_head =
        k + ((size_t)(bos + chunk_tok) * Hg + hg) * kGdnK;
    for (int idx = tid; idx < kGdnBT * kGdnK; idx += kGdnThreads) {
      const int r = idx >> 7;
      const int c = idx & 127;
      sW[r][c] =
          (r < rem) ? k_head[(size_t)r * Hg * kGdnK + c] : float_to_bf16(0.0f);
    }
    __syncthreads();

    for (int idx = tid; idx < kDeltaHBV * kGdnK; idx += kGdnThreads) {
      const int c = idx >> 7;
      const int kd = idx & 127;
      float acc = sState[c][kd];
      for (int r = 0; r < rem; ++r) {
        acc += bf16_to_float(sVg[r][c]) * bf16_to_float(sW[r][kd]);
      }
      sState[c][kd] = acc;
    }
    __syncthreads();
  }

  if (store_final && final_state != nullptr) {
    for (int idx = tid; idx < kDeltaHBV * kGdnK; idx += kGdnThreads) {
      const int r = idx >> 7;
      const int c = idx & 127;
      const size_t off =
          ((size_t)(i_n * H + i_h) * kGdnV + (v0 + r)) * kGdnK + c;
      final_state[off] = sState[r][c];
    }
  }
}

inline cudaError_t LaunchGdnDeltaH_BFloat16(
    const void* k, const void* w, const void* u, const void* g, void* h,
    void* v_new, const void* initial_state, void* final_state,
    void* checkpoint_state, const void* checkpoint_offsets,
    int checkpoint_offsets_int64, int checkpoint_format, const void* cu_seqlens,
    const void* chunk_offsets, int offsets_int64, int h_chunks, int N, int H,
    int Hg, int initial_format, int store_final, cudaStream_t stream) {
  const dim3 grid(kGdnV / kDeltaHBV * N * H);
  if (UseBfloat16Mma()) {
    const cudaError_t status = configure_max_dynamic_smem(
        gdn_chunk_delta_h_bfloat16_wmma_kernel, kDeltaHSmemBytes);
    if (status != cudaSuccess) return status;
    gdn_chunk_delta_h_bfloat16_wmma_kernel<<<grid, kGdnThreads,
                                             kDeltaHSmemBytes, stream>>>(
        static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(w),
        static_cast<const __nv_bfloat16*>(u), static_cast<const float*>(g),
        static_cast<__nv_bfloat16*>(h), static_cast<__nv_bfloat16*>(v_new),
        initial_state, static_cast<float*>(final_state), checkpoint_state,
        checkpoint_offsets, checkpoint_offsets_int64, checkpoint_format,
        static_cast<const int*>(cu_seqlens), chunk_offsets, H, Hg,
        initial_format, store_final, offsets_int64, h_chunks);
    return cudaGetLastError();
  }
  gdn_chunk_delta_h_bfloat16_kernel<<<grid, kGdnThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(k),
      static_cast<const __nv_bfloat16*>(w),
      static_cast<const __nv_bfloat16*>(u), static_cast<const float*>(g),
      static_cast<__nv_bfloat16*>(h), static_cast<__nv_bfloat16*>(v_new),
      initial_state, static_cast<float*>(final_state), checkpoint_state,
      checkpoint_offsets, checkpoint_offsets_int64, checkpoint_format,
      static_cast<const int*>(cu_seqlens), chunk_offsets, H, Hg, initial_format,
      store_final, offsets_int64, h_chunks);
  return cudaGetLastError();
}

}  // namespace gdn_chunk

namespace {

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

constexpr int64_t kGdnHeadDim = 128;
constexpr int64_t kGdnBT = 64;

bool is_aligned(const Tensor& t, uintptr_t alignment) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment == 0;
}

void check_cuda_tensor(const Tensor& t, ScalarType dtype, int64_t dim,
                       const char* name, const char* op) {
  STD_TORCH_CHECK(t.is_cuda(), op, ": ", name, " must be a CUDA tensor");
  STD_TORCH_CHECK(t.scalar_type() == dtype, op, ": ", name,
                  " has an unsupported dtype");
  STD_TORCH_CHECK(t.dim() == dim, op, ": ", name, " must be ", dim,
                  "-dimensional");
}

bool is_lowp_dtype(ScalarType dtype) {
  return dtype == ScalarType::Half || dtype == ScalarType::BFloat16;
}

void check_lowp_dtype(const Tensor& t, const char* name, const char* op) {
  STD_TORCH_CHECK(t.is_cuda(), op, ": ", name, " must be a CUDA tensor");
  STD_TORCH_CHECK(is_lowp_dtype(t.scalar_type()), op, ": ", name,
                  " has an unsupported dtype");
}

void check_contiguous(const Tensor& t, const char* name, const char* op) {
  STD_TORCH_CHECK(t.is_contiguous(), op, ": ", name, " must be contiguous");
}

void check_device(const Tensor& t, int32_t dev, const char* name,
                  const char* op) {
  STD_TORCH_CHECK(t.get_device_index() == dev, op, ": ", name,
                  " must be on the same device");
}

void check_aligned(const Tensor& t, const char* name, const char* op) {
  STD_TORCH_CHECK(is_aligned(t, 16), op, ": ", name,
                  " must be 16-byte aligned");
}

void check_supported_device(const char* op) {
  const cudaDeviceProp* prop = get_device_prop();
  STD_TORCH_CHECK(prop->major * 10 + prop->minor >= 75, op,
                  " requires compute capability 7.5 or newer (got ",
                  prop->major, ".", prop->minor, ")");
}

void check_int_limit(int64_t value, const char* name, const char* op) {
  STD_TORCH_CHECK(value >= 0 && value <= std::numeric_limits<int>::max(), op,
                  ": ", name, " is out of range");
}

void check_heads(int64_t H, int64_t Hg, const char* op) {
  STD_TORCH_CHECK(H > 0 && Hg > 0 && H % Hg == 0, op,
                  ": expected positive H divisible by Hg");
  check_int_limit(H, "H", op);
  check_int_limit(Hg, "Hg", op);
}

void gdn_kkt_fwd(Tensor& A, Tensor const& k, Tensor const& beta,
                 Tensor const& g, Tensor const& cu_seqlens,
                 Tensor const& chunk_indices) {
  constexpr const char* op = "gdn_kkt_fwd";
  check_lowp_dtype(k, "k", op);
  const ScalarType elem = k.scalar_type();
  check_cuda_tensor(k, elem, 4, "k", op);
  check_cuda_tensor(beta, ScalarType::Float, 3, "beta", op);
  check_cuda_tensor(g, ScalarType::Float, 3, "g", op);
  check_cuda_tensor(A, ScalarType::Float, 4, "A", op);
  check_cuda_tensor(cu_seqlens, ScalarType::Int, 1, "cu_seqlens", op);
  check_cuda_tensor(chunk_indices, ScalarType::Int, 2, "chunk_indices", op);

  const int64_t B = k.size(0);
  const int64_t T = k.size(1);
  const int64_t Hg = k.size(2);
  const int64_t K = k.size(3);
  const int64_t H = beta.size(2);
  const int64_t BT = A.size(3);
  const int64_t num_chunks = chunk_indices.size(0);
  check_heads(H, Hg, op);
  STD_TORCH_CHECK(B == 1, op, ": expected B == 1 for packed varlen");
  STD_TORCH_CHECK(T > 0 && num_chunks > 0, op,
                  ": expected non-empty token and chunk counts");
  STD_TORCH_CHECK(K == kGdnHeadDim, op, ": expected K == 128");
  STD_TORCH_CHECK(BT == kGdnBT, op, ": expected BT == 64");
  STD_TORCH_CHECK(chunk_indices.size(1) == 2, op,
                  ": chunk_indices must be [NT, 2]");
  STD_TORCH_CHECK(cu_seqlens.size(0) >= 2, op,
                  ": cu_seqlens must contain at least one sequence");
  STD_TORCH_CHECK(beta.size(0) == B && beta.size(1) == T && beta.size(2) == H,
                  op, ": beta must be [B, T, H]");
  STD_TORCH_CHECK(g.size(0) == B && g.size(1) == T && g.size(2) == H, op,
                  ": g must be [B, T, H]");
  STD_TORCH_CHECK(A.size(0) == B && A.size(1) == T && A.size(2) == H, op,
                  ": A must be [B, T, H, 64]");
  check_int_limit(num_chunks, "num_chunks", op);
  check_int_limit(cu_seqlens.size(0) - 1, "num_sequences", op);

  check_contiguous(k, "k", op);
  check_contiguous(beta, "beta", op);
  check_contiguous(g, "g", op);
  check_contiguous(A, "A", op);
  check_contiguous(cu_seqlens, "cu_seqlens", op);
  check_contiguous(chunk_indices, "chunk_indices", op);
  check_aligned(k, "k", op);

  const int32_t dev = k.get_device_index();
  check_device(beta, dev, "beta", op);
  check_device(g, dev, "g", op);
  check_device(A, dev, "A", op);
  check_device(cu_seqlens, dev, "cu_seqlens", op);
  check_device(chunk_indices, dev, "chunk_indices", op);

  const torch::stable::accelerator::DeviceGuard device_guard(dev);
  check_supported_device(op);
  const cudaError_t status = gdn_chunk::LaunchGdnKktFwd(
      k.data_ptr(), beta.data_ptr(), g.data_ptr(), A.data_ptr(),
      cu_seqlens.data_ptr(), chunk_indices.data_ptr(),
      static_cast<int>(num_chunks), static_cast<int>(H), static_cast<int>(Hg),
      elem == ScalarType::BFloat16, get_current_cuda_stream(dev));
  STD_TORCH_CHECK(status == cudaSuccess, op,
                  " launch failed: ", cudaGetErrorString(status));
}

void gdn_recompute_wu(Tensor& w, Tensor& u, Tensor const& k, Tensor const& v,
                      Tensor const& beta, Tensor const& g, Tensor const& A,
                      Tensor const& cu_seqlens, Tensor const& chunk_indices) {
  constexpr const char* op = "gdn_recompute_wu";
  check_lowp_dtype(k, "k", op);
  const ScalarType elem = k.scalar_type();
  check_cuda_tensor(k, elem, 4, "k", op);
  check_cuda_tensor(v, elem, 4, "v", op);
  check_cuda_tensor(beta, ScalarType::Float, 3, "beta", op);
  check_cuda_tensor(g, ScalarType::Float, 3, "g", op);
  check_cuda_tensor(A, elem, 4, "A", op);
  check_cuda_tensor(w, elem, 4, "w", op);
  check_cuda_tensor(u, elem, 4, "u", op);
  check_cuda_tensor(cu_seqlens, ScalarType::Int, 1, "cu_seqlens", op);
  check_cuda_tensor(chunk_indices, ScalarType::Int, 2, "chunk_indices", op);

  const int64_t B = k.size(0);
  const int64_t T = k.size(1);
  const int64_t Hg = k.size(2);
  const int64_t K = k.size(3);
  const int64_t H = v.size(2);
  const int64_t V = v.size(3);
  const int64_t BT = A.size(3);
  const int64_t num_chunks = chunk_indices.size(0);
  check_heads(H, Hg, op);
  STD_TORCH_CHECK(B == 1, op, ": expected B == 1 for packed varlen");
  STD_TORCH_CHECK(T > 0 && num_chunks > 0, op,
                  ": expected non-empty token and chunk counts");
  STD_TORCH_CHECK(K == kGdnHeadDim && V == kGdnHeadDim, op,
                  ": expected K == V == 128");
  STD_TORCH_CHECK(BT == kGdnBT, op, ": expected BT == 64");
  STD_TORCH_CHECK(chunk_indices.size(1) == 2, op,
                  ": chunk_indices must be [NT, 2]");
  STD_TORCH_CHECK(cu_seqlens.size(0) >= 2, op,
                  ": cu_seqlens must contain at least one sequence");
  STD_TORCH_CHECK(v.size(0) == B && v.size(1) == T, op,
                  ": v must be [B, T, H, 128]");
  STD_TORCH_CHECK(beta.size(0) == B && beta.size(1) == T && beta.size(2) == H,
                  op, ": beta must be [B, T, H]");
  STD_TORCH_CHECK(g.size(0) == B && g.size(1) == T && g.size(2) == H, op,
                  ": g must be [B, T, H]");
  STD_TORCH_CHECK(A.size(0) == B && A.size(1) == T && A.size(2) == H, op,
                  ": A must be [B, T, H, 64]");
  STD_TORCH_CHECK(
      w.size(0) == B && w.size(1) == T && w.size(2) == H && w.size(3) == K, op,
      ": w must be [B, T, H, K]");
  STD_TORCH_CHECK(
      u.size(0) == B && u.size(1) == T && u.size(2) == H && u.size(3) == V, op,
      ": u must be [B, T, H, V]");
  check_int_limit(num_chunks, "num_chunks", op);
  check_int_limit(cu_seqlens.size(0) - 1, "num_sequences", op);

  check_contiguous(k, "k", op);
  check_contiguous(v, "v", op);
  check_contiguous(beta, "beta", op);
  check_contiguous(g, "g", op);
  check_contiguous(A, "A", op);
  check_contiguous(w, "w", op);
  check_contiguous(u, "u", op);
  check_contiguous(cu_seqlens, "cu_seqlens", op);
  check_contiguous(chunk_indices, "chunk_indices", op);
  check_aligned(k, "k", op);
  check_aligned(v, "v", op);
  check_aligned(A, "A", op);
  check_aligned(w, "w", op);
  check_aligned(u, "u", op);

  const int32_t dev = k.get_device_index();
  check_device(v, dev, "v", op);
  check_device(beta, dev, "beta", op);
  check_device(g, dev, "g", op);
  check_device(A, dev, "A", op);
  check_device(w, dev, "w", op);
  check_device(u, dev, "u", op);
  check_device(cu_seqlens, dev, "cu_seqlens", op);
  check_device(chunk_indices, dev, "chunk_indices", op);

  const torch::stable::accelerator::DeviceGuard device_guard(dev);
  check_supported_device(op);
  const cudaError_t status = gdn_chunk::LaunchGdnRecomputeWu(
      k.data_ptr(), v.data_ptr(), beta.data_ptr(), g.data_ptr(), A.data_ptr(),
      w.data_ptr(), u.data_ptr(), cu_seqlens.data_ptr(),
      chunk_indices.data_ptr(), static_cast<int>(num_chunks),
      static_cast<int>(H), static_cast<int>(Hg), elem == ScalarType::BFloat16,
      get_current_cuda_stream(dev));
  STD_TORCH_CHECK(status == cudaSuccess, op,
                  " launch failed: ", cudaGetErrorString(status));
}

void gdn_chunk_o(Tensor& o, Tensor const& q, Tensor const& k, Tensor const& v,
                 Tensor const& h, Tensor const& g, Tensor const& cu_seqlens,
                 Tensor const& chunk_indices, double scale) {
  constexpr const char* op = "gdn_chunk_o";
  check_lowp_dtype(q, "q", op);
  const ScalarType elem = q.scalar_type();
  check_cuda_tensor(q, elem, 4, "q", op);
  check_cuda_tensor(k, elem, 4, "k", op);
  check_cuda_tensor(v, elem, 4, "v", op);
  check_cuda_tensor(h, elem, 5, "h", op);
  check_cuda_tensor(g, ScalarType::Float, 3, "g", op);
  check_cuda_tensor(o, elem, 4, "o", op);
  check_cuda_tensor(cu_seqlens, ScalarType::Int, 1, "cu_seqlens", op);
  check_cuda_tensor(chunk_indices, ScalarType::Int, 2, "chunk_indices", op);

  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t Hg = q.size(2);
  const int64_t K = q.size(3);
  const int64_t H = v.size(2);
  const int64_t V = v.size(3);
  const int64_t num_chunks = chunk_indices.size(0);
  check_heads(H, Hg, op);
  STD_TORCH_CHECK(B == 1, op, ": expected B == 1 for packed varlen");
  STD_TORCH_CHECK(T > 0 && num_chunks > 0, op,
                  ": expected non-empty token and chunk counts");
  STD_TORCH_CHECK(K == kGdnHeadDim && V == kGdnHeadDim, op,
                  ": expected K == V == 128");
  STD_TORCH_CHECK(chunk_indices.size(1) == 2, op,
                  ": chunk_indices must be [NT, 2]");
  STD_TORCH_CHECK(cu_seqlens.size(0) >= 2, op,
                  ": cu_seqlens must contain at least one sequence");
  STD_TORCH_CHECK(
      k.size(0) == B && k.size(1) == T && k.size(2) == Hg && k.size(3) == K, op,
      ": k must have the shape of q");
  STD_TORCH_CHECK(v.size(0) == B && v.size(1) == T, op,
                  ": v must be [B, T, H, 128]");
  STD_TORCH_CHECK(
      o.size(0) == B && o.size(1) == T && o.size(2) == H && o.size(3) == V, op,
      ": o must have the shape of v");
  STD_TORCH_CHECK(g.size(0) == B && g.size(1) == T && g.size(2) == H, op,
                  ": g must be [B, T, H]");
  STD_TORCH_CHECK(h.size(0) == B && h.size(1) == num_chunks && h.size(2) == H &&
                      h.size(3) == V && h.size(4) == K,
                  op, ": h must be [B, NT, H, V, K]");
  check_int_limit(num_chunks, "num_chunks", op);
  check_int_limit(cu_seqlens.size(0) - 1, "num_sequences", op);

  check_contiguous(q, "q", op);
  check_contiguous(k, "k", op);
  check_contiguous(v, "v", op);
  check_contiguous(h, "h", op);
  check_contiguous(g, "g", op);
  check_contiguous(o, "o", op);
  check_contiguous(cu_seqlens, "cu_seqlens", op);
  check_contiguous(chunk_indices, "chunk_indices", op);
  check_aligned(q, "q", op);
  check_aligned(k, "k", op);
  check_aligned(v, "v", op);
  check_aligned(h, "h", op);
  check_aligned(o, "o", op);

  const int32_t dev = q.get_device_index();
  check_device(k, dev, "k", op);
  check_device(v, dev, "v", op);
  check_device(h, dev, "h", op);
  check_device(g, dev, "g", op);
  check_device(o, dev, "o", op);
  check_device(cu_seqlens, dev, "cu_seqlens", op);
  check_device(chunk_indices, dev, "chunk_indices", op);

  const torch::stable::accelerator::DeviceGuard device_guard(dev);
  check_supported_device(op);
  const cudaError_t status = gdn_chunk::LaunchGdnChunkFwdO(
      q.data_ptr(), k.data_ptr(), v.data_ptr(), h.data_ptr(), g.data_ptr(),
      o.data_ptr(), cu_seqlens.data_ptr(), chunk_indices.data_ptr(),
      static_cast<float>(scale), static_cast<int>(num_chunks),
      static_cast<int>(H), static_cast<int>(Hg), elem == ScalarType::BFloat16,
      get_current_cuda_stream(dev));
  STD_TORCH_CHECK(status == cudaSuccess, op,
                  " launch failed: ", cudaGetErrorString(status));
}

void gdn_delta_h(Tensor& h, Tensor& v_new, std::optional<Tensor> initial_state,
                 std::optional<Tensor> final_state, Tensor const& k,
                 Tensor const& w, Tensor const& u, Tensor const& g,
                 Tensor const& cu_seqlens, Tensor const& chunk_offsets,
                 Tensor const& chunk_indices,
                 std::optional<Tensor> checkpoint_state,
                 std::optional<Tensor> checkpoint_offsets) {
  constexpr const char* op = "gdn_delta_h";
  check_lowp_dtype(k, "k", op);
  const ScalarType elem = k.scalar_type();
  check_cuda_tensor(k, elem, 4, "k", op);
  check_cuda_tensor(w, elem, 4, "w", op);
  check_cuda_tensor(u, elem, 4, "u", op);
  check_cuda_tensor(g, ScalarType::Float, 3, "g", op);
  check_cuda_tensor(h, elem, 5, "h", op);
  check_cuda_tensor(v_new, elem, 4, "v_new", op);
  check_cuda_tensor(cu_seqlens, ScalarType::Int, 1, "cu_seqlens", op);
  check_cuda_tensor(chunk_indices, ScalarType::Int, 2, "chunk_indices", op);
  STD_TORCH_CHECK(chunk_offsets.is_cuda(), op,
                  ": chunk_offsets must be a CUDA tensor");
  STD_TORCH_CHECK(chunk_offsets.scalar_type() == ScalarType::Int ||
                      chunk_offsets.scalar_type() == ScalarType::Long,
                  op, ": chunk_offsets must be int32 or int64");
  STD_TORCH_CHECK(chunk_offsets.dim() == 1, op,
                  ": chunk_offsets must be 1-dimensional");

  const int64_t B = k.size(0);
  const int64_t T = k.size(1);
  const int64_t Hg = k.size(2);
  const int64_t K = k.size(3);
  const int64_t H = u.size(2);
  const int64_t V = u.size(3);
  const int64_t num_seqs = cu_seqlens.size(0) - 1;
  check_heads(H, Hg, op);
  STD_TORCH_CHECK(B == 1, op, ": expected B == 1 for packed varlen");
  STD_TORCH_CHECK(T > 0, op, ": expected non-empty token count");
  STD_TORCH_CHECK(K == kGdnHeadDim && V == kGdnHeadDim, op,
                  ": expected K == V == 128");
  STD_TORCH_CHECK(cu_seqlens.size(0) >= 2 && num_seqs > 0, op,
                  ": cu_seqlens must contain at least one sequence");
  STD_TORCH_CHECK(chunk_offsets.size(0) == num_seqs + 1, op,
                  ": chunk_offsets must have N + 1 entries");
  STD_TORCH_CHECK(chunk_indices.size(0) > 0 && chunk_indices.size(1) == 2, op,
                  ": chunk_indices must be [NT, 2] with NT > 0");
  STD_TORCH_CHECK(
      w.size(0) == B && w.size(1) == T && w.size(2) == H && w.size(3) == K, op,
      ": w must be [B, T, H, K]");
  STD_TORCH_CHECK(u.size(0) == B && u.size(1) == T, op,
                  ": u must be [B, T, H, V]");
  STD_TORCH_CHECK(g.size(0) == B && g.size(1) == T && g.size(2) == H, op,
                  ": g must be [B, T, H]");
  STD_TORCH_CHECK(v_new.size(0) == B && v_new.size(1) == T &&
                      v_new.size(2) == H && v_new.size(3) == V,
                  op, ": v_new must have the shape of u");
  STD_TORCH_CHECK(h.size(0) == B && h.size(1) > 0 && h.size(2) == H &&
                      h.size(3) == V && h.size(4) == K,
                  op, ": h must be [B, NT, H, V, K]");
  STD_TORCH_CHECK(h.size(1) == chunk_indices.size(0), op,
                  ": h must have one slot per chunk_indices row");
  check_int_limit(num_seqs, "num_sequences", op);
  check_int_limit(cu_seqlens.size(0) - 1, "num_sequences", op);
  check_int_limit(chunk_indices.size(0), "num_chunks", op);
  check_int_limit(h.size(1), "NT", op);

  check_contiguous(k, "k", op);
  check_contiguous(w, "w", op);
  check_contiguous(u, "u", op);
  check_contiguous(g, "g", op);
  check_contiguous(h, "h", op);
  check_contiguous(v_new, "v_new", op);
  check_contiguous(cu_seqlens, "cu_seqlens", op);
  check_contiguous(chunk_offsets, "chunk_offsets", op);
  check_contiguous(chunk_indices, "chunk_indices", op);
  check_aligned(k, "k", op);
  check_aligned(w, "w", op);
  check_aligned(u, "u", op);
  check_aligned(h, "h", op);
  check_aligned(v_new, "v_new", op);

  const int32_t dev = k.get_device_index();
  check_device(w, dev, "w", op);
  check_device(u, dev, "u", op);
  check_device(g, dev, "g", op);
  check_device(h, dev, "h", op);
  check_device(v_new, dev, "v_new", op);
  check_device(cu_seqlens, dev, "cu_seqlens", op);
  check_device(chunk_offsets, dev, "chunk_offsets", op);
  check_device(chunk_indices, dev, "chunk_indices", op);

  int initial_format = 0;
  if (initial_state.has_value()) {
    const Tensor& init = *initial_state;
    STD_TORCH_CHECK(init.is_cuda(), op,
                    ": initial_state must be a CUDA tensor");
    const ScalarType init_type = init.scalar_type();
    STD_TORCH_CHECK(init_type == ScalarType::Float ||
                        init_type == ScalarType::Half ||
                        init_type == ScalarType::BFloat16,
                    op, ": initial_state must be float32, float16 or bfloat16");
    STD_TORCH_CHECK(init.dim() == 4, op,
                    ": initial_state must be [N, H, V, K]");
    STD_TORCH_CHECK(init.size(0) == num_seqs && init.size(1) == H &&
                        init.size(2) == V && init.size(3) == K,
                    op, ": initial_state must be [N, H, V, K]");
    check_contiguous(init, "initial_state", op);
    check_device(init, dev, "initial_state", op);
    initial_format = init.scalar_type() == ScalarType::Float
                         ? 0
                         : (init.scalar_type() == ScalarType::Half ? 1 : 2);
  }
  if (final_state.has_value()) {
    const Tensor& final_t = *final_state;
    STD_TORCH_CHECK(final_t.is_cuda(), op,
                    ": final_state must be a CUDA tensor");
    STD_TORCH_CHECK(final_t.scalar_type() == ScalarType::Float, op,
                    ": final_state must be float32");
    STD_TORCH_CHECK(final_t.dim() == 4, op,
                    ": final_state must be [N, H, V, K]");
    STD_TORCH_CHECK(final_t.size(0) == num_seqs && final_t.size(1) == H &&
                        final_t.size(2) == V && final_t.size(3) == K,
                    op, ": final_state must be [N, H, V, K]");
    check_contiguous(final_t, "final_state", op);
    check_device(final_t, dev, "final_state", op);
  }

  STD_TORCH_CHECK(
      checkpoint_state.has_value() == checkpoint_offsets.has_value(), op,
      ": checkpoint_state and checkpoint_offsets must be "
      "provided together");
  int checkpoint_format = 0;
  int checkpoint_offsets_int64 = 0;
  const void* checkpoint_state_ptr = nullptr;
  const void* checkpoint_offsets_ptr = nullptr;
  if (checkpoint_state.has_value()) {
    const Tensor& cp = *checkpoint_state;
    STD_TORCH_CHECK(cp.is_cuda(), op,
                    ": checkpoint_state must be a CUDA tensor");
    STD_TORCH_CHECK(cp.scalar_type() == ScalarType::Float ||
                        cp.scalar_type() == ScalarType::Half ||
                        cp.scalar_type() == ScalarType::BFloat16,
                    op,
                    ": checkpoint_state must be float32, float16 or "
                    "bfloat16");
    STD_TORCH_CHECK(cp.dim() == 4, op,
                    ": checkpoint_state must be [N, H, V, K]");
    STD_TORCH_CHECK(cp.size(0) == num_seqs && cp.size(1) == H &&
                        cp.size(2) == V && cp.size(3) == K,
                    op, ": checkpoint_state must be [N, H, V, K]");
    check_contiguous(cp, "checkpoint_state", op);
    check_device(cp, dev, "checkpoint_state", op);
    checkpoint_format = cp.scalar_type() == ScalarType::Float
                            ? 0
                            : (cp.scalar_type() == ScalarType::Half ? 1 : 2);
    checkpoint_state_ptr = cp.data_ptr();
    const Tensor& cp_off = *checkpoint_offsets;
    STD_TORCH_CHECK(cp_off.is_cuda(), op,
                    ": checkpoint_offsets must be a CUDA tensor");
    STD_TORCH_CHECK(cp_off.scalar_type() == ScalarType::Int ||
                        cp_off.scalar_type() == ScalarType::Long,
                    op, ": checkpoint_offsets must be int32 or int64");
    STD_TORCH_CHECK(cp_off.dim() == 1 && cp_off.size(0) == num_seqs, op,
                    ": checkpoint_offsets must be [N]");
    check_contiguous(cp_off, "checkpoint_offsets", op);
    check_device(cp_off, dev, "checkpoint_offsets", op);
    checkpoint_offsets_int64 = cp_off.scalar_type() == ScalarType::Long ? 1 : 0;
    checkpoint_offsets_ptr = cp_off.data_ptr();
  }

  const torch::stable::accelerator::DeviceGuard device_guard(dev);
  check_supported_device(op);
  const int64_t offsets_int64 =
      chunk_offsets.scalar_type() == ScalarType::Long ? 1 : 0;
  const cudaError_t status = gdn_chunk::LaunchGdnDeltaH(
      k.data_ptr(), w.data_ptr(), u.data_ptr(), g.data_ptr(), h.data_ptr(),
      v_new.data_ptr(),
      initial_state.has_value() ? initial_state->data_ptr() : nullptr,
      final_state.has_value() ? final_state->data_ptr() : nullptr,
      const_cast<void*>(checkpoint_state_ptr), checkpoint_offsets_ptr,
      checkpoint_offsets_int64, checkpoint_format, cu_seqlens.data_ptr(),
      chunk_offsets.data_ptr(), static_cast<int>(offsets_int64),
      static_cast<int>(h.size(1)), static_cast<int>(num_seqs),
      static_cast<int>(H), static_cast<int>(Hg), initial_format,
      final_state.has_value() ? 1 : 0, elem == ScalarType::BFloat16,
      get_current_cuda_stream(dev));
  STD_TORCH_CHECK(status == cudaSuccess, op,
                  " launch failed: ", cudaGetErrorString(status));
}

template <typename Kernel>
bool kernel_has_device_image(Kernel kernel) {
  cudaFuncAttributes attr{};
  return cudaFuncGetAttributes(&attr, kernel) == cudaSuccess;
}

bool gdn_chunk_kernel_supported(int64_t device_id) {
  if (device_id < 0) return false;
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (device_id >= device_count) return false;
  const torch::stable::accelerator::DeviceGuard device_guard(
      static_cast<int32_t>(device_id));
  const bool has_image =
      kernel_has_device_image(gdn_chunk::gdn_chunk_fwd_o_kernel) &&
      kernel_has_device_image(gdn_chunk::gdn_kkt_fwd_kernel) &&
      kernel_has_device_image(gdn_chunk::gdn_recompute_wu_kernel) &&
      kernel_has_device_image(gdn_chunk::gdn_chunk_delta_h_kernel) &&
      kernel_has_device_image(
          gdn_chunk::gdn_chunk_fwd_o_bfloat16_wmma_kernel) &&
      kernel_has_device_image(gdn_chunk::gdn_kkt_fwd_bfloat16_wmma_kernel) &&
      kernel_has_device_image(
          gdn_chunk::gdn_recompute_wu_bfloat16_wmma_kernel) &&
      kernel_has_device_image(
          gdn_chunk::gdn_chunk_delta_h_bfloat16_wmma_kernel) &&
      kernel_has_device_image(gdn_chunk::gdn_chunk_fwd_o_bfloat16_kernel) &&
      kernel_has_device_image(gdn_chunk::gdn_kkt_fwd_bfloat16_kernel) &&
      kernel_has_device_image(gdn_chunk::gdn_recompute_wu_bfloat16_kernel) &&
      kernel_has_device_image(gdn_chunk::gdn_chunk_delta_h_bfloat16_kernel);
  if (!has_image) (void)cudaGetLastError();
  return has_image;
}

STABLE_TORCH_LIBRARY_FRAGMENT(_C, m) {
  m.def("gdn_chunk_kernel_supported(int device_id) -> bool");
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("gdn_kkt_fwd", TORCH_BOX(&gdn_kkt_fwd));
  m.impl("gdn_recompute_wu", TORCH_BOX(&gdn_recompute_wu));
  m.impl("gdn_chunk_o", TORCH_BOX(&gdn_chunk_o));
  m.impl("gdn_delta_h", TORCH_BOX(&gdn_delta_h));
}

STABLE_TORCH_LIBRARY_IMPL(_C, CompositeExplicitAutograd, m) {
  m.impl("gdn_chunk_kernel_supported", TORCH_BOX(&gdn_chunk_kernel_supported));
}

}  // namespace
