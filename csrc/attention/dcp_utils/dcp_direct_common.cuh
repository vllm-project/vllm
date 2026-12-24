// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <cuda/ptx>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

#include "../../torch_utils.h"

namespace vllm::direct_dcp {

// Advance the invocation ID; its low bit selects one of two staging slots.
static __global__ void increment_epoch_kernel(int64_t* epoch) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    epoch[0] += 1;
  }
}

template <typename T>
__device__ __forceinline__ T* get_peer_ptr(const int64_t* peer_ptrs,
                                           int64_t peer) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(peer_ptrs[peer]));
}

// Replicate one 16-byte payload to every symmetric-buffer replica.
__device__ __forceinline__ void multimem_store_16(uint4* mc_ptr, uint4 value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(mc_ptr), "r"(value.x), "r"(value.y), "r"(value.z),
                 "r"(value.w)
               : "memory");
#else
  asm volatile("trap;");
#endif
}

// Publish prior system-scope writes and signal every replica.
__device__ __forceinline__ void multimem_store_release_system(uint32_t* mc_ptr,
                                                              uint32_t value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("multimem.st.release.sys.global.u32 [%0], %1;"
               :
               : "l"(mc_ptr), "r"(value)
               : "memory");
#else
  asm volatile("trap;");
#endif
}

__device__ __forceinline__ void store_release_system(uint32_t* ptr,
                                                     uint32_t value) {
  uint64_t address = reinterpret_cast<uint64_t>(ptr);
  asm volatile("st.global.release.sys.u32 [%0], %1;"
               :
               : "l"(address), "r"(value)
               : "memory");
}

__device__ __forceinline__ uint32_t load_acquire_system(const uint32_t* ptr) {
  uint32_t value;
  uint64_t address = reinterpret_cast<uint64_t>(ptr);
  asm volatile("ld.global.acquire.sys.u32 %0, [%1];"
               : "=r"(value)
               : "l"(address)
               : "memory");
  return value;
}

struct PeerWait {
  uint64_t timeout_ns;
  unsigned long long* error;

  PeerWait(int64_t ns, torch::stable::Tensor& status, int64_t device)
      : timeout_ns(ns) {
    STD_TORCH_CHECK(ns > 0 && status.is_cuda() && status.numel() == 1 &&
                        status.get_device_index() == device,
                    "invalid direct DCP timeout or error buffer");
    error = reinterpret_cast<unsigned long long*>(
        status.mutable_data_ptr<int64_t>());
  }

  __device__ void wait_all(const uint32_t* signals, uint32_t epoch,
                           int64_t world_size) const {
    using cuda::ptx::get_sreg_globaltimer;
    const uint64_t start = get_sreg_globaltimer();
    signals += (epoch & 1u) * world_size;
    for (int64_t source = 0; source < world_size; ++source) {
      bool reported = false;
      while (load_acquire_system(signals + source) != epoch) {
        if (!reported && get_sreg_globaltimer() - start >= timeout_ns) {
          // Latch the first failure. Keep waiting so consumers cannot read
          // unpublished data before the host terminates the worker.
          atomicCAS_system(error, 0ULL, ((source + 1ULL) << 32) | epoch);
          reported = true;
        }
      }
    }
  }
};

inline void check_cuda_launch(const char* operation) {
  cudaError_t error = cudaGetLastError();
  STD_TORCH_CHECK(error == cudaSuccess,
                  std::string(operation) +
                      " kernel launch failed: " + cudaGetErrorString(error));
}

}  // namespace vllm::direct_dcp
