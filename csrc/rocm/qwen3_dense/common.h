// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

#define AGENT __HIP_MEMORY_SCOPE_AGENT

// The few instructions written as inline asm, in each ISA's syntax. On gfx11 a
// device-scope scalar load is s_load ... glc, and other blocks' stores become
// visible only after invalidating both the CU's L0 and the shader array's GL1
// (gfx12 has no GL1: SCOPE_SE invalidates the L0).
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__)
  #define MK_SLOAD_DEV(op) op " %0, %1, 0x0 glc dlc\n\ts_waitcnt lgkmcnt(0)"
  #define MK_WAIT_STORES_LDS "s_waitcnt_vscnt null, 0x0\n\ts_waitcnt lgkmcnt(0)"
  #define MK_INV_BARRIER "buffer_gl1_inv\n\tbuffer_gl0_inv"
#else
  #define MK_SLOAD_DEV(op) op " %0, %1, 0x0 scope:SCOPE_DEV\n\ts_wait_kmcnt 0x0"
  #define MK_WAIT_STORES_LDS "s_wait_storecnt 0x0\n\ts_wait_dscnt 0x0"
  #define MK_INV_BARRIER "global_inv scope:SCOPE_SE"
#endif

typedef unsigned u4v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
  return __builtin_bit_cast(float, (unsigned)u << 16);
}
__device__ __forceinline__ float bf16_lo(unsigned bits) {
  return __builtin_bit_cast(float, bits << 16);
}
__device__ __forceinline__ float bf16_hi(unsigned bits) {
  return __builtin_bit_cast(float, bits & 0xFFFF0000u);
}

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  return v;
}
__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
  return v;
}

// Workgroup barrier that only orders LDS. __syncthreads also waits for every
// outstanding global load and invalidates L0 (global_inv scope:SCOPE_SE).
__device__ __forceinline__ void lds_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ unsigned load_dev_scalar(const unsigned* p) {
  unsigned v;
  asm volatile(MK_SLOAD_DEV("s_load_b32") : "=s"(v) : "s"(p) : "memory");
  return v;
}

// Grid barrier on a per-launch arrival counter count[0]. The host resets
// count[0] to zero on the ordered execution stream before every launch, while
// count[1] stays sticky for the handle lifetime as the native failure flag.
// Each block drains its stores, then thread 0 adds one and spins with a scalar
// device-scope load (kmcnt, not loadcnt), so vector loads still in flight do
// not hold the barrier. Afterwards every wave invalidates L0 so it sees the
// other blocks' stores.
//
// Watchdog: a block that waits longer than kBarrierTimeout (only possible if
// the grid is not all resident, or if the barrier protocol breaks) sets
// count[1], and from then on every barrier of every block falls through; the
// step's output is garbage and the host, which reads count[1] through
// mk_status, reports an error instead of hanging.
constexpr unsigned long long kBarrierTimeout =
    100000000ull;  // 1 s of wall clock (100 MHz)

__device__ __forceinline__ void grid_barrier(unsigned* count,
                                             unsigned& my_gen) {
  asm volatile(MK_WAIT_STORES_LDS ::: "memory");
  __builtin_amdgcn_s_barrier();
  my_gen++;
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, AGENT);
    const unsigned target = my_gen * gridDim.x;
    unsigned long long t0 = 0;
    for (unsigned spin = 1; (int)(load_dev_scalar(count) - target) < 0;
         spin++) {
      if ((spin & 63) == 0) {
        if (load_dev_scalar(count + 1)) break;
        const unsigned long long now = wall_clock64();
        if (!t0) {
          t0 = now;
        } else if (now - t0 > kBarrierTimeout) {
          __hip_atomic_store(count + 1, 1u, __ATOMIC_RELAXED, AGENT);
          break;
        }
      }
    }
  }
  __builtin_amdgcn_s_barrier();
  asm volatile(MK_INV_BARRIER ::: "memory");
}

// Copies the watchdog flag to host memory (one thread, after the step's last
// barrier).
__device__ __forceinline__ void mk_status(unsigned* status, unsigned* count) {
  if (status && blockIdx.x == 0 && threadIdx.x == 0 &&
      load_dev_scalar(count + 1))
    __hip_atomic_store(status, load_dev_scalar(count + 1), __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_SYSTEM);
}

// Sets the sticky native failure flag on both the device-side barrier state and
// the host-visible status mirror.
__device__ __forceinline__ void mk_fail(unsigned* status, unsigned* count) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    if (count) __hip_atomic_store(count + 1, 1u, __ATOMIC_RELAXED, AGENT);
    if (status)
      __hip_atomic_store(status, 1u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

// --------------------------------------------------------------- PCIe
// keepalive The GPU's PCIe link enters ASPM L1 after about a millisecond
// without traffic, and the first host access after that (a kernel's completion
// signal, a mailbox poll, logits written to host memory) waits about 280 us for
// it to wake. A decode step reads only device memory for over a millisecond, so
// it pays that once per token. One posted write to host memory per layer keeps
// the link awake.
__device__ __forceinline__ void mk_keepalive(unsigned* p, int v) {
  if (p && blockIdx.x == 0 && threadIdx.x == 0)
    __hip_atomic_store(p, (unsigned)v, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_SYSTEM);
}

// Cooperative launch: the runtime starts the grid only if every block can be
// resident at once and returns an error otherwise, instead of a grid barrier
// that waits forever. About 10 us more than a plain launch.
template <typename... P, typename... A>
inline hipError_t mk_launch(void (*kernel)(P...), int grid, int block,
                            hipStream_t stream, A&... args) {
  void* params[] = {(void*)&args...};
  return hipLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel),
                                    dim3(grid), dim3(block), params, 0, stream);
}

// Context split for decode attention: work items (pairs of query heads x
// chunks) spread over `items_target` blocks, chunks a multiple of 16 tokens.
__host__ __device__ inline void attn_split(int ntok, int groups,
                                           int items_target, int max_chunk,
                                           int& nchunk, int& chunk) {
  int per = items_target / groups;
  if (per < 1) per = 1;
  chunk = (ntok + per - 1) / per;
  chunk = (chunk + 15) / 16 * 16;
  if (chunk > max_chunk) chunk = max_chunk;
  nchunk = (ntok + chunk - 1) / chunk;
}
