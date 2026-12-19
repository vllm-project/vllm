// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
/**
 * Two-rank all-reduce for GPUs without peer access, staged through host
 * memory that both processes register as pinned, device-mapped memory.
 *
 * One block per rank writes its input to its slot, makes it visible with a
 * system fence, raises its flag to the call's sequence number, waits for the
 * peer's flag and adds the peer's slot to its own input. There is no host
 * synchronization, so calls can be captured in CUDA graphs.
 *
 * `seq` (device memory, zero-initialised) holds the number of the last
 * finished call. It is 64-bit and never wraps. Slots alternate by its parity:
 * a rank reaches call s + 2 only after the peer published s + 1, which the
 * peer does only after every read of the parity-s slot.
 *
 * Both ranks compute float(mine) + float(peer) rounded once, which is NCCL's
 * two-rank sum, so results match NCCL bit for bit.
 *
 * Buffer layout: the flags of rank 0 and 1, 128 bytes apart, then at
 * kDataOffset the slots [parity][rank] of (buffer bytes - kDataOffset) / 4
 * bytes each.
 */
#include "torch_utils.h"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "custom_collective_common.cuh"

namespace vllm::pinned_host_ar {

using Seq = unsigned long long;
constexpr int kThreads = 512;
constexpr int kFlagStride = 128 / sizeof(Seq);
// Must match PinnedHostAllReduce._DATA_OFFSET.
constexpr int64_t kDataOffset = 4096;

DINLINE uint4 ld_volatile(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

DINLINE void st_release(Seq* p, Seq v) {
  asm volatile("st.release.sys.global.u64 [%1], %0;" ::"l"(v), "l"(p)
               : "memory");
}

DINLINE Seq ld_acquire(const Seq* p) {
  Seq v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
               : "=l"(v)
               : "l"(p)
               : "memory");
  return v;
}

// Elementwise sum of 16 bytes of packed T in fp32, rounded once.
template <typename T>
DINLINE uint4 packed_sum(uint4 a, uint4 b) {
  using P = typename packed_t<T>::P;
  auto x = upcast(*reinterpret_cast<P*>(&a));
  packed_assign_add(x, upcast(*reinterpret_cast<P*>(&b)));
  P r = downcast<P>(x);
  return *reinterpret_cast<uint4*>(&r);
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    all_reduce_kernel(const uint4* __restrict__ input,
                      uint4* __restrict__ output, Seq* flags, uint4* data,
                      size_t slot_vecs, int rank, size_t nvec, Seq* last_seq) {
  __shared__ Seq seq_shared;
  if (threadIdx.x == 0) seq_shared = *last_seq + 1;
  __syncthreads();
  const Seq seq = seq_shared;
  uint4* mine = data + ((seq & 1) * 2 + rank) * slot_vecs;
  const uint4* peer = data + ((seq & 1) * 2 + (rank ^ 1)) * slot_vecs;

  for (size_t i = threadIdx.x; i < nvec; i += blockDim.x) mine[i] = input[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    st_release(flags + rank * kFlagStride, seq);
    // The peer may already be one call ahead, so wait for >= seq.
    while (ld_acquire(flags + (rank ^ 1) * kFlagStride) < seq);
  }
  __syncthreads();
  for (size_t i = threadIdx.x; i < nvec; i += blockDim.x)
    output[i] = packed_sum<T>(input[i], ld_volatile(peer + i));
  if (threadIdx.x == 0) *last_seq = seq;
}

}  // namespace vllm::pinned_host_ar

/**
 * out = inp (this rank) + inp (peer). `buffer` is the device view of the
 * shared host buffer. All calls on one `seq` must be ordered on one stream.
 */
void pinned_host_all_reduce(torch::stable::Tensor& inp,
                            torch::stable::Tensor& out,
                            torch::stable::Tensor& buffer,
                            torch::stable::Tensor& seq, int64_t rank) {
  using namespace vllm::pinned_host_ar;
  const torch::stable::accelerator::DeviceGuard device_guard(
      inp.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(inp.get_device_index());

  const int64_t bytes = inp.numel() * inp.element_size();
  const int64_t slot =
      (buffer.numel() * buffer.element_size() - kDataOffset) / 4;
  STD_TORCH_CHECK(rank == 0 || rank == 1);
  STD_TORCH_CHECK(inp.scalar_type() == out.scalar_type() &&
                  inp.numel() == out.numel());
  STD_TORCH_CHECK(inp.is_contiguous() && out.is_contiguous());
  STD_TORCH_CHECK(bytes > 0 && bytes % 16 == 0 && bytes <= slot,
                  "pinned-host allreduce needs a multiple of 16 bytes up to ",
                  slot);
  STD_TORCH_CHECK(
      reinterpret_cast<uintptr_t>(inp.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(out.const_data_ptr()) % 16 == 0,
      "pinned-host allreduce needs 16-byte aligned tensors");
  char* base = static_cast<char*>(buffer.mutable_data_ptr());
  auto launch = [&](auto* kernel) {
    kernel<<<1, kThreads, 0, stream>>>(
        static_cast<const uint4*>(inp.const_data_ptr()),
        static_cast<uint4*>(out.mutable_data_ptr()),
        reinterpret_cast<Seq*>(base),
        reinterpret_cast<uint4*>(base + kDataOffset), slot / 16,
        static_cast<int>(rank), bytes / 16,
        static_cast<Seq*>(seq.mutable_data_ptr()));
  };
  switch (inp.scalar_type()) {
    case torch::headeronly::ScalarType::Float:
      launch(all_reduce_kernel<float>);
      break;
    case torch::headeronly::ScalarType::Half:
      launch(all_reduce_kernel<half>);
      break;
#if (__CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__))
    case torch::headeronly::ScalarType::BFloat16:
      launch(all_reduce_kernel<nv_bfloat16>);
      break;
#endif
    default:
      throw std::runtime_error(
          "pinned-host allreduce only supports float32, float16 and bfloat16");
  }
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

STABLE_TORCH_LIBRARY_FRAGMENT(_C_custom_ar, pinned_host_ar) {
  pinned_host_ar.def(
      "pinned_host_all_reduce(Tensor inp, Tensor! out, Tensor! buffer, "
      "Tensor! seq, int rank) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_C_custom_ar, CUDA, pinned_host_ar) {
  pinned_host_ar.impl("pinned_host_all_reduce",
                      TORCH_BOX(&pinned_host_all_reduce));
}
