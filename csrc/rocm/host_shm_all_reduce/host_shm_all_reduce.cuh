// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>
#include <string>

namespace vllm::rocm_host_shm_ar {

constexpr int kMaxRanks = 8;
constexpr int kNumSlots = 4;
constexpr int kSmallMaxBytes = 16384;   // <= 16 KB: grid=1 (min latency)
constexpr int kLargeMaxBytes = 262144;  // <= 256 KB: grid=8 (PCIe throughput)
constexpr int kLargeGrid = 8;
constexpr int kThreadsPerBlock = 256;

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

struct alignas(64) CacheAlignedFlag {
  uint32_t val;
  char pad[60];
};

// Control header with 64-byte cache-line isolation to prevent false sharing.
struct alignas(64) ShmControlHeader {
  CacheAlignedFlag small_flags[kNumSlots][kMaxRanks];
  CacheAlignedFlag large_flags[kNumSlots][kLargeGrid][kMaxRanks];
};

__device__ __forceinline__ u32x4 sys_load_u32x4(const u32x4* ptr) {
  return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ void sys_store_u32x4(u32x4 v, u32x4* ptr) {
  __builtin_nontemporal_store(v, ptr);
}

__device__ __forceinline__ uint16_t sys_load_u16(const uint16_t* ptr) {
  return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ void sys_store_u16(uint16_t v, uint16_t* ptr) {
  __builtin_nontemporal_store(v, ptr);
}

__device__ __forceinline__ uint32_t sys_load_u32(const uint32_t* ptr) {
  return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ void sys_store_u32(uint32_t v, uint32_t* ptr) {
  __builtin_nontemporal_store(v, ptr);
}

__device__ __forceinline__ void sys_atomic_store_release(uint32_t* ptr,
                                                         uint32_t val) {
  __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint32_t sys_atomic_load_acquire(uint32_t* ptr) {
  return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// DTYPE_TAG: 0 = FP32, 1 = BF16, 2 = FP16
template <int DTYPE_TAG>
__device__ __forceinline__ void unpack_u32x4_to_f32(u32x4 v, float out[8]) {
  if constexpr (DTYPE_TAG == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[i] = __uint_as_float(v[i]);
    }
  } else if constexpr (DTYPE_TAG == 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t u = v[i];
      out[2 * i + 0] = __uint_as_float(u << 16);
      out[2 * i + 1] = __uint_as_float(u & 0xFFFF0000u);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t u = v[i];
      float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
      out[2 * i + 0] = f.x;
      out[2 * i + 1] = f.y;
    }
  }
}

template <int DTYPE_TAG>
__device__ __forceinline__ u32x4 pack_f32_to_u32x4(const float in[8]) {
  u32x4 out;
  if constexpr (DTYPE_TAG == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[i] = __float_as_uint(in[i]);
    }
  } else if constexpr (DTYPE_TAG == 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t u0 = __float_as_uint(in[2 * i + 0]);
      uint32_t u1 = __float_as_uint(in[2 * i + 1]);
      uint16_t h0 =
          static_cast<uint16_t>((u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16);
      uint16_t h1 =
          static_cast<uint16_t>((u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16);
      out[i] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __half h0 = __float2half(in[2 * i + 0]);
      __half h1 = __float2half(in[2 * i + 1]);
      uint16_t u0 = *reinterpret_cast<const uint16_t*>(&h0);
      uint16_t u1 = *reinterpret_cast<const uint16_t*>(&h1);
      out[i] = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
    }
  }
  return out;
}

template <int DTYPE_TAG>
__device__ __forceinline__ float load_elem_f32(const void* base, int idx,
                                               bool is_sys) {
  if constexpr (DTYPE_TAG == 0) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(base) + idx;
    return __uint_as_float(is_sys ? sys_load_u32(p) : *p);
  } else if constexpr (DTYPE_TAG == 1) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + idx;
    uint16_t u = is_sys ? sys_load_u16(p) : *p;
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
  } else {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(base) + idx;
    uint16_t u = is_sys ? sys_load_u16(p) : *p;
    return __half2float(*reinterpret_cast<const __half*>(&u));
  }
}

template <int DTYPE_TAG>
__device__ __forceinline__ void store_elem_f32(void* base, int idx, float val) {
  if constexpr (DTYPE_TAG == 0) {
    reinterpret_cast<float*>(base)[idx] = val;
  } else if constexpr (DTYPE_TAG == 1) {
    uint32_t u = __float_as_uint(val);
    reinterpret_cast<uint16_t*>(base)[idx] =
        static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
  } else {
    __half h = __float2half(val);
    reinterpret_cast<uint16_t*>(base)[idx] =
        *reinterpret_cast<const uint16_t*>(&h);
  }
}

// 4-slot ring buffer with canonical rank-order FP32 accumulation (bitwise
// identical across all ranks) and GPU-side self-incrementing step counters
// (native HIP Graph replay without register_graph_buffers).
template <int DTYPE_TAG, int WORLD_SIZE, bool IS_LARGE>
__global__ void host_shm_allreduce_kernel(const void* __restrict__ in_ptr,
                                          void* __restrict__ out_ptr,
                                          ShmControlHeader* __restrict__ ctrl,
                                          char* __restrict__ bank_data_base,
                                          uint32_t* __restrict__ dev_steps,
                                          int n_elems, int bank_stride_bytes,
                                          int my_rank) {
  constexpr int ELEMS_PER_VEC = (DTYPE_TAG == 0) ? 4 : 8;
  const int bid = IS_LARGE ? blockIdx.x : 0;
  const int nblks = IS_LARGE ? kLargeGrid : 1;
  const int tid = threadIdx.x;

  __shared__ uint32_t s_step;
  if (tid == 0) {
    uint32_t nxt = dev_steps[bid] + 1u;
    dev_steps[bid] = nxt;
    s_step = nxt;
  }
  __syncthreads();

  const uint32_t step = s_step;
  const int slot = static_cast<int>(step & (kNumSlots - 1));

  const size_t slot_stride =
      static_cast<size_t>(WORLD_SIZE) * bank_stride_bytes;
  char* slot_base = bank_data_base + static_cast<size_t>(slot) * slot_stride;
  char* my_slot = slot_base + static_cast<size_t>(my_rank) * bank_stride_bytes;

  const int n_vec = n_elems / ELEMS_PER_VEC;
  const int tail_start = n_vec * ELEMS_PER_VEC;

  const int vec_per_blk = (n_vec + nblks - 1) / nblks;
  const int v_start = bid * vec_per_blk;
  const int v_end =
      (v_start + vec_per_blk < n_vec) ? (v_start + vec_per_blk) : n_vec;

  const auto* in_vec = reinterpret_cast<const u32x4*>(in_ptr);
  auto* out_vec = reinterpret_cast<u32x4*>(out_ptr);
  auto* my_vec = reinterpret_cast<u32x4*>(my_slot);

  for (int i = v_start + tid; i < v_end; i += kThreadsPerBlock) {
    sys_store_u32x4(in_vec[i], my_vec + i);
  }
  if (bid == 0 && tail_start + tid < n_elems) {
    int idx = tail_start + tid;
    if constexpr (DTYPE_TAG == 0) {
      sys_store_u32(reinterpret_cast<const uint32_t*>(in_ptr)[idx],
                    reinterpret_cast<uint32_t*>(my_slot) + idx);
    } else {
      sys_store_u16(reinterpret_cast<const uint16_t*>(in_ptr)[idx],
                    reinterpret_cast<uint16_t*>(my_slot) + idx);
    }
  }
  __syncthreads();

  if (tid == 0) {
    __threadfence_system();
    CacheAlignedFlag* flag_row =
        IS_LARGE ? ctrl->large_flags[slot][bid] : ctrl->small_flags[slot];
    sys_atomic_store_release(&flag_row[my_rank].val, step);

#pragma unroll
    for (int r = 0; r < WORLD_SIZE; ++r) {
      if (r == my_rank) continue;
      uint64_t spins = 0;
      while (sys_atomic_load_acquire(&flag_row[r].val) < step) {
        if (++spins > 20000000ULL) break;
      }
    }
  }
  __syncthreads();

  // Canonical rank-order reduction (0 -> 1 -> ... -> WORLD_SIZE-1) in FP32.
  for (int i = v_start + tid; i < v_end; i += kThreadsPerBlock) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int r = 0; r < WORLD_SIZE; ++r) {
      u32x4 rv = (r == my_rank)
                     ? in_vec[i]
                     : sys_load_u32x4(
                           reinterpret_cast<const u32x4*>(
                               slot_base +
                               static_cast<size_t>(r) * bank_stride_bytes) +
                           i);
      float tmp[8];
      unpack_u32x4_to_f32<DTYPE_TAG>(rv, tmp);
#pragma unroll
      for (int j = 0; j < ELEMS_PER_VEC; ++j) {
        acc[j] += tmp[j];
      }
    }
    out_vec[i] = pack_f32_to_u32x4<DTYPE_TAG>(acc);
  }

  if (bid == 0 && tail_start + tid < n_elems) {
    int idx = tail_start + tid;
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < WORLD_SIZE; ++r) {
      if (r == my_rank) {
        acc += load_elem_f32<DTYPE_TAG>(in_ptr, idx, false);
      } else {
        acc += load_elem_f32<DTYPE_TAG>(
            slot_base + static_cast<size_t>(r) * bank_stride_bytes, idx, true);
      }
    }
    store_elem_f32<DTYPE_TAG>(out_ptr, idx, acc);
  }
}

struct HostShmARState {
  void* host_ptr = nullptr;
  void* dev_ptr = nullptr;
  uint32_t* dev_steps_small = nullptr;
  uint32_t* dev_steps_large = nullptr;
  size_t total_bytes = 0;
  size_t small_offset = 0;
  size_t large_offset = 0;
  int world_size = 0;
  int rank = 0;
  int device_index = 0;
};

static inline size_t compute_shm_total_bytes(int world_size, size_t& small_off,
                                             size_t& large_off) {
  small_off = ((sizeof(ShmControlHeader) + 63) / 64) * 64;
  size_t small_sz =
      static_cast<size_t>(kNumSlots) * world_size * kSmallMaxBytes;
  large_off = ((small_off + small_sz + 63) / 64) * 64;
  size_t large_sz =
      static_cast<size_t>(kNumSlots) * world_size * kLargeMaxBytes;
  return ((large_off + large_sz + 4095) / 4096) * 4096;
}

}  // namespace vllm::rocm_host_shm_ar
