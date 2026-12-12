// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Post-expert finalize of FP32 route rows (as vLLM's fused_post_expert_finalize
// with per-expert gains and BF16 route rounding):
//   y = bf16(x * rsqrt(mean(x^2) + eps) * w[slot]),  out = sum_k tw_k y_k.
// Two launches, one float4 per thread per route:
//   (1) sumsq: grid (H / 1024, T * K) -> partial sum of squares per (route,
//       1024-column chunk) in sq8;
//   (2) apply: grid (H / 1024, T); route lookups and x / gain loads are issued
//       before griddepcontrol.wait, after which only sq8 is read.
#include <cuda_bf16.h>
#include <cstdint>
#include <cuda_runtime.h>

namespace {
constexpr int kThreads = 256, kCols = 1024;

__device__ __forceinline__ void ld4(const float* p, float* v) {
  const float4 f = *reinterpret_cast<const float4*>(p);
  v[0] = f.x, v[1] = f.y, v[2] = f.z, v[3] = f.w;
}
__device__ __forceinline__ void ld4(const __nv_bfloat16* p, float* v) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const uint32_t h[4] = {u.x & 0xffff, u.x >> 16, u.y & 0xffff, u.y >> 16};
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] = __uint_as_float(h[j] << 16);  // bf16 = top 16 bits of fp32
}
__device__ __forceinline__ int route_row(const int32_t* ids,
                                         const int32_t* emap,
                                         const int32_t* pidx, int i,
                                         int* slot) {
  const int e = ids[i];
  const int s = e >= 0 ? emap[e] : -1;
  *slot = s;
  return s >= 0 ? pidx[i] : -1;
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    post_expert_finalize_sumsq_kernel(const T* __restrict__ x,
                                      const int32_t* __restrict__ ids,
                                      const int32_t* __restrict__ emap,
                                      const int32_t* __restrict__ pidx,
                                      float* __restrict__ sq8, int H) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int i = blockIdx.y;
  int slot;
  const int row = route_row(ids, emap, pidx, i, &slot);
  if (row < 0) return;
  float v[4];
  ld4(x + int64_t(row) * H + blockIdx.x * kCols + threadIdx.x * 4, v);
  float s = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float ws[kThreads / 32];
  if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) t += ws[w];
    sq8[i * 8 + blockIdx.x] = t;
  }
}

template <typename T>
__global__ void __launch_bounds__(kThreads) post_expert_finalize_apply_kernel(
    const T* __restrict__ x, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ emap, const int32_t* __restrict__ pidx,
    const float* __restrict__ sq8, const float* __restrict__ tw,
    const float* __restrict__ w, __nv_bfloat16* __restrict__ out, int K, int H,
    float eps) {
  const int t = blockIdx.y, col = blockIdx.x * kCols + threadIdx.x * 4;
  int row[8];
  float g[8], xv[8][4], wv[8][4];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    row[k] = -1;
    if (k < K) {
      int slot;
      row[k] = route_row(ids, emap, pidx, t * K + k, &slot);
      if (row[k] >= 0) {
        g[k] = tw[t * K + k];
        ld4(x + int64_t(row[k]) * H + col, xv[k]);
        ld4(w + int64_t(slot) * H + col, wv[k]);
      }
    }
  }
  asm volatile("griddepcontrol.wait;" ::
                   : "memory");  // only sq8 comes from the sumsq launch
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < 8; ++k)
    if (row[k] >= 0) {
      const float4 a = *reinterpret_cast<const float4*>(sq8 + (t * K + k) * 8),
                   b = *reinterpret_cast<const float4*>(sq8 + (t * K + k) * 8 +
                                                        4);
      const float r =
          rsqrtf((((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w))) /
                     float(H) +
                 eps);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc[j] = fmaf(
            g[k], __bfloat162float(__float2bfloat16(xv[k][j] * r * wv[k][j])),
            acc[j]);
    }
  __nv_bfloat16* o = out + int64_t(t) * H + col;
#pragma unroll
  for (int j = 0; j < 4; ++j) o[j] = __float2bfloat16(acc[j]);
}

}  // namespace

// x: FP32 rows [permuted rows, H]; emap[global expert id] -> local slot or -1;
// sq8: float[T * K * 8] scratch
cudaError_t post_expert_finalize_launch(const float* x, const int32_t* ids,
                                        const int32_t* emap,
                                        const int32_t* pidx, const float* tw,
                                        const float* w, float* sq8, void* out,
                                        int T_, int K, int H, float eps,
                                        cudaStream_t stream) {
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t c1 = {};
  c1.gridDim = dim3(H / kCols, T_ * K), c1.blockDim = dim3(kThreads),
  c1.stream = stream, c1.attrs = &attr, c1.numAttrs = 1;
  cudaError_t e =
      cudaLaunchKernelEx(&c1, post_expert_finalize_sumsq_kernel<float>, x, ids,
                         emap, pidx, sq8, H);
  if (e != cudaSuccess) return e;
  cudaLaunchConfig_t c2 = c1;
  c2.gridDim = dim3(H / kCols, T_);
  return cudaLaunchKernelEx(&c2, post_expert_finalize_apply_kernel<float>, x,
                            ids, emap, pidx, (const float*)sq8, tw, w,
                            reinterpret_cast<__nv_bfloat16*>(out), K, H, eps);
}
