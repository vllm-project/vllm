// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int K = 2560, N = 12800, tile_k = 16, ahead = 8;
constexpr int k_steps = K / tile_k;
using BFloat = __nv_bfloat16;

__device__ __forceinline__ void prefetch(uint4 (&fragments)[ahead],
                                         const uint4* tile, int step,
                                         unsigned long long policy) {
  if (step >= k_steps) return;
  #pragma unroll
  for (int i = 0; i != ahead; ++i) {
    auto& f = fragments[i];
    const uint4* addr = tile + (step + i) * 32;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 "
                 "{%0,%1,%2,%3},[%4],%5;"
                 : "=r"(f.x), "=r"(f.y), "=r"(f.z), "=r"(f.w)
                 : "l"(addr), "l"(policy));
  }
}

__device__ __forceinline__ void consume(const uint4 (&fragments)[ahead],
                                        const BFloat* act, int step,
                                        float (&out)[4]) {
  #pragma unroll
  for (int i = 0; i != ahead; ++i) {
    unsigned b0, b1;
    const unsigned addr = __cvta_generic_to_shared(act + (step + i) * tile_k);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                 : "=r"(b0), "=r"(b1) : "r"(addr));
    const uint4 a = fragments[i];
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(out[0]), "+f"(out[1]), "+f"(out[2]), "+f"(out[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
  }
}
}  // namespace

// 188 CTAs cover all 800 weight tiles with eight independent warps per CTA.
// A warp performs an ordered sequence of 160 MMA instructions for one 16x8 result.
extern "C" __global__ __launch_bounds__(256, 2)
void q38_ple_kv_v8(const BFloat* input, const uint4* weights, BFloat* output) {
  extern __shared__ __align__(16) BFloat shared[];
  constexpr int pitch = K + 8;
  const int lane = threadIdx.x & 31;
  const int tile = (threadIdx.x / 32) * gridDim.x + blockIdx.x;
  const bool active = tile < N / 16;
  const uint4* tile_weights = active ? weights + tile * k_steps * 32 + lane : weights;
  unsigned long long policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  uint4 first[ahead], second[ahead];
  if (active) {
    prefetch(first, tile_weights, 0, policy);
    prefetch(second, tile_weights, ahead, policy);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // 16-byte copies. Padding separates successive rows' shared-memory banks.
  for (int i = threadIdx.x; i < 8 * (K / 8); i += blockDim.x) {
    const int row = i / (K / 8), col = (i % (K / 8)) * 8;
    const unsigned sm = __cvta_generic_to_shared(shared + row * pitch + col);
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"(sm), "l"(input + i*8) : "memory");
  }
  asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  if (!active) return;
  const BFloat* b = shared + (lane % 8) * pitch + ((lane / 8) % 2) * 8;
  float accum[4] = {};
  #pragma unroll 1
  for (int step = 0; step < k_steps; step += 2 * ahead) {
    consume(first, b, step, accum);
    prefetch(first, tile_weights, step + 2 * ahead, policy);
    if (step + 2 * ahead == k_steps) asm volatile("griddepcontrol.launch_dependents;");
    consume(second, b, step + ahead, accum);
    prefetch(second, tile_weights, step + 3 * ahead, policy);
  }
  #pragma unroll
  for (int r = 0; r != 2; ++r) {
    #pragma unroll
    for (int t = 0; t != 2; ++t) {
      const int token = (lane % 4) * 2 + t;
      const int feature = tile * 16 + lane / 4 + r * 8;
      output[token * N + feature] = __float2bfloat16_rn(accum[r * 2 + t]);
    }
  }
}
