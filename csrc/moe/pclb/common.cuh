// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// PCLB (Predict-and-Correct MoE expert load balancing): constants and device
// helpers used by more than one of planner.cuh, router_tp.cuh and
// router_dp.cuh, and the host helpers of their ops. A helper that only one
// of them uses stays in that header.

#pragma once

#include <cuda_runtime.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <cstdint>
#include <initializer_list>
#include <string>

namespace vllm {
namespace pclb {

constexpr int kHdr = 16;

// Indices of the int32 [8] counters of the planners; the other slots stay 0.
enum : int {
  kStPlans = 0,
  kStKept = 1,
  kStCopies = 2,
  kStStamps = 3,
  kStSkipped = 4
};

constexpr int kThrBits = 17;
constexpr int kThrOne = 1 << kThrBits;
constexpr int kAltBits = 10;

// CTA size of every PCLB kernel.
constexpr uint32_t kBlock = 256;
constexpr uint32_t kWarps = kBlock / 32;

__device__ __forceinline__ int4 ld_b4(const int4* p) { return __ldcv(p); }

__device__ __forceinline__ int32_t ld_acq_sys(const int32_t* p) {
  int32_t v;
  asm volatile("ld.acquire.sys.global.s32 %0, [%1];"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_rel_sys(int32_t* p, int32_t v) {
  asm volatile("st.release.sys.global.s32 [%0], %1;" ::"l"(p), "r"(v)
               : "memory");
}

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ int64_t wsum_i64(int64_t v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float wsum_f(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

template <int kE>
__device__ __forceinline__ void wload_row(const int32_t* src, int32_t* dst,
                                          int lane) {
  static_assert(kE % 4 == 0, "kE must be divisible by 4");
  constexpr int kVec4 = kE / 4;
  const auto* s4 = reinterpret_cast<const int4*>(src);
  auto* d4 = reinterpret_cast<int4*>(dst);
#pragma unroll
  for (int idx = lane; idx < kVec4; idx += 32) {
    d4[idx] = ld_b4(s4 + idx);
  }
}

// Rounds a down to a multiple of block_m; 0 for a <= 0.
__device__ __forceinline__ int32_t floor_to_tile(int32_t a, int32_t block_m) {
  if (a <= 0) return 0;
  const uint32_t bm = static_cast<uint32_t>(block_m);
  if (bm <= 1u) return a;
  if ((bm & (bm - 1u)) == 0u) return a & ~static_cast<int32_t>(bm - 1u);
  return (a / block_m) * block_m;
}

// PDL helpers adapted from SGLang (sgl_kernel/utils.cuh).
namespace device {

// Waits until the preceding grid on the stream has completed and its memory
// operations are visible. It acts per thread: every thread that reads that
// grid's output must call it before the first such load.
template <bool kUsePDL>
__forceinline__ __device__ void PDLWaitPrimary() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (kUsePDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
#endif
}

// Lets the next grid on the stream launch before this one exits. It carries no
// memory ordering: the next grid's PDLWaitPrimary waits for this whole grid,
// stores after the trigger included. The "memory" clobber only keeps the
// compiler from moving memory operations across the trigger.
template <bool kUsePDL>
__forceinline__ __device__ void PDLTriggerSecondary() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (kUsePDL) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#endif
}

}  // namespace device

namespace host {

using ScalarType = torch::headeronly::ScalarType;

// Whether the planner and the data-parallel router are built for ep_size ranks
// and num_experts routed experts. Keep in sync with dispatch_topology.
inline bool is_supported_topology(int64_t ep_size, int64_t num_experts) {
  return ep_size == 8 && (num_experts == 256 || num_experts == 384);
}

// Whether slots_per_rank replica slots per rank is built into the kernels.
inline bool is_supported_slots_per_rank(int64_t slots_per_rank) {
  return slots_per_rank == 1 || slots_per_rank == 2;
}

// Calls fn.template operator()<kR, kE>() with kR = ep_size and
// kE = num_experts.
template <class Fn>
void dispatch_topology(int64_t ep_size, int64_t num_experts, const char* op,
                       Fn&& fn) {
  if (ep_size == 8 && num_experts == 256) {
    fn.template operator()<8, 256>();
  } else if (ep_size == 8 && num_experts == 384) {
    fn.template operator()<8, 384>();
  } else {
    STD_TORCH_CHECK(false, op, ": PCLB is not built for ", ep_size,
                    " EP ranks with ", num_experts, " routed experts");
  }
}

// Calls fn.template operator()<kR, kE, kK>() with kR = ep_size,
// kE = num_experts and kK = slots_per_rank (1 or 2).
template <class Fn>
void dispatch_topology_k(int64_t ep_size, int64_t num_experts,
                         int64_t slots_per_rank, const char* op, Fn&& fn) {
  if (slots_per_rank == 2) {
    dispatch_topology(ep_size, num_experts, op, [&]<int kR, int kE>() {
      fn.template operator()<kR, kE, 2>();
    });
  } else if (slots_per_rank == 1) {
    dispatch_topology(ep_size, num_experts, op, [&]<int kR, int kE>() {
      fn.template operator()<kR, kE, 1>();
    });
  } else {
    STD_TORCH_CHECK(false, op, ": PCLB is not built for ", slots_per_rank,
                    " replica slots per EP rank (supported: 1 or 2)");
  }
}

// int32 words of the router workspace: split_exact [E], whose first K * R
// words also hold the TP router's replica table, hist_scratch [E], the barrier
// [4], blk_hist [32 * E] and blk_quota [32 * K * R], sized for K = 2.
inline int64_t router_workspace_numel(int64_t num_experts, int64_t ep_size) {
  return 34 * num_experts + 4 + 64 * ep_size;
}

// Checks that topk_ids is a contiguous int32 or int64 [num_tokens, top_k]
// CUDA tensor and returns its device index.
inline int32_t check_topk_ids(const torch::stable::Tensor& topk_ids,
                              const char* op) {
  const ScalarType dtype = topk_ids.scalar_type();
  STD_TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dim() == 2 &&
                      topk_ids.is_contiguous() &&
                      (dtype == ScalarType::Int || dtype == ScalarType::Long),
                  op,
                  ": topk_ids must be a contiguous int32 or int64 "
                  "[num_tokens, top_k] CUDA tensor");
  return topk_ids.get_device_index();
}

// Checks that t is a contiguous tensor of numel dtype elements on cuda:device.
inline void check_buffer(const torch::stable::Tensor& t, const char* name,
                         ScalarType dtype, int64_t numel, int32_t device) {
  STD_TORCH_CHECK(t.scalar_type() == dtype && t.numel() == numel &&
                      t.get_device_index() == device && t.is_contiguous(),
                  name, " must be a contiguous ", dtype, " tensor of ", numel,
                  " elements on cuda:", device);
}

// Checks that t is a contiguous dtype tensor of the given shape on
// cuda:device.
inline void check_tensor(const torch::stable::Tensor& t, const char* name,
                         ScalarType dtype, std::initializer_list<int64_t> shape,
                         int32_t device) {
  bool ok = t.scalar_type() == dtype && t.get_device_index() == device &&
            t.is_contiguous() && t.dim() == static_cast<int64_t>(shape.size());
  int64_t dim = 0;
  for (const int64_t size : shape) {
    ok = ok && t.size(dim++) == size;
  }
  if (!ok) {
    std::string expected;
    for (const int64_t size : shape) {
      expected += (expected.empty() ? "" : ", ") + std::to_string(size);
    }
    STD_TORCH_CHECK(false, name, " must be a contiguous ", dtype,
                    " tensor of shape [", expected, "] on cuda:", device);
  }
}

// Raises if stream is being captured. The balancing ops take per-launch host
// values (a barrier generation or step epochs) that a replayed graph would
// repeat.
inline void check_not_capturing(cudaStream_t stream, const char* op) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  const cudaError_t err = cudaStreamIsCapturing(stream, &status);
  STD_TORCH_CHECK(err == cudaSuccess, op, ": ", cudaGetErrorString(err));
  STD_TORCH_CHECK(status == cudaStreamCaptureStatusNone, op,
                  " cannot be captured in a CUDA graph");
}

// Launches kernel on stream. With pdl, the launch may start before the
// preceding kernel on the stream completes; kernels launched this way call
// device::PDLWaitPrimary before reading memory that kernel writes.
template <class Kernel, class... Args>
void launch(Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream, bool pdl,
            Args... args) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.stream = stream;
  config.attrs = &attr;
  config.numAttrs = pdl ? 1 : 0;
  const cudaError_t err = cudaLaunchKernelEx(&config, kernel, args...);
  STD_TORCH_CHECK(err == cudaSuccess,
                  "PCLB kernel launch failed: ", cudaGetErrorString(err));
}

}  // namespace host

}  // namespace pclb
}  // namespace vllm
