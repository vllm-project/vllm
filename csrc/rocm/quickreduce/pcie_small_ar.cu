// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Tiny-message TP2 all-reduce over PCIe peer memory (gfx1201/RDNA).
//
// One 256-thread workgroup pushes the whole bf16 payload (<= 8 KiB) into the
// peer's double-buffered IPC workspace, exchanges one plain-store epoch flag
// in each direction, and writes bf16(f32(local) + f32(peer)). The epoch lives
// in device memory so kernel replay in a HIP graph advances it without host
// help. The first launch after hipIpcOpenMemHandle can read zero on one rank;
// RocmPcieSmallAllReduce runs one warmup launch during construction.

#include "torch_utils.h"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef USE_ROCM
  #include <hip/hip_runtime.h>

namespace {

constexpr int kPcieSmallArMaxElems = 4096;
constexpr int kPcieSmallArThreads = 256;

struct alignas(64) PcieSmallArShared {
  alignas(64) volatile unsigned int seq;
  char pad0[60];
  alignas(64) volatile unsigned int flag;
  char pad1[60];
  alignas(64) unsigned short data[2][kPcieSmallArMaxElems];
};

__device__ __forceinline__ float bf16_to_f(unsigned short h) {
  union {
    unsigned int u;
    float f;
  } v;
  v.u = static_cast<unsigned int>(h) << 16;
  return v.f;
}

__device__ __forceinline__ unsigned short f_to_bf16(float f) {
  union {
    unsigned int u;
    float f;
  } v;
  v.f = f;
  unsigned int r = v.u + 0x7fffu + ((v.u >> 16) & 1u);
  return static_cast<unsigned short>(r >> 16);
}

__global__ void pcie_small_ar_bf16(PcieSmallArShared* my,
                                   PcieSmallArShared* peer,
                                   const unsigned short* __restrict__ in,
                                   unsigned short* __restrict__ out, int elems) {
  __shared__ unsigned int s_it;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  if (tid == 0) {
    const unsigned int it = my->seq + 1u;
    my->seq = it;
    s_it = it;
  }
  __syncthreads();
  const unsigned int it = s_it;
  const int slot = static_cast<int>(it & 1u);
  const int nvec = elems / 8;

  // Push the local partial into the peer's buffer for this epoch.
  for (int i = tid; i < nvec; i += nt) {
    reinterpret_cast<uint4*>(peer->data[slot])[i] =
        reinterpret_cast<const uint4*>(in)[i];
  }
  __threadfence_system();
  __syncthreads();

  // One plain-store flag each way.
  if (tid == 0) {
    peer->flag = it;
    while (my->flag < it) {
      __builtin_amdgcn_s_sleep(32);
    }
    __threadfence_system();
  }
  __syncthreads();

  // out = bf16(f32(local) + f32(peer)).
  for (int i = tid; i < nvec; i += nt) {
    const uint4 a = reinterpret_cast<const uint4*>(in)[i];
    const uint4 b = reinterpret_cast<const uint4*>(my->data[slot])[i];
    const unsigned short* pa = reinterpret_cast<const unsigned short*>(&a);
    const unsigned short* pb = reinterpret_cast<const unsigned short*>(&b);
    uint4 o;
    unsigned short* po = reinterpret_cast<unsigned short*>(&o);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      po[j] = f_to_bf16(bf16_to_f(pa[j]) + bf16_to_f(pb[j]));
    }
    reinterpret_cast<uint4*>(out)[i] = o;
  }
}

struct PcieSmallArComms {
  int rank = -1;
  int world_size = 0;
  PcieSmallArShared* self = nullptr;
  PcieSmallArShared* peer = nullptr;

  void init(int r, int ws) {
    rank = r;
    world_size = ws;
    hipError_t err = hipMalloc(reinterpret_cast<void**>(&self),
                               sizeof(PcieSmallArShared));
    STD_TORCH_CHECK(err == hipSuccess, "hipMalloc failed: ",
                    hipGetErrorString(err));
    err = hipMemset(self, 0, sizeof(PcieSmallArShared));
    STD_TORCH_CHECK(err == hipSuccess, "hipMemset failed: ",
                    hipGetErrorString(err));
  }

  hipIpcMemHandle_t get_handle() const {
    hipIpcMemHandle_t handle{};
    hipError_t err = hipIpcGetMemHandle(&handle, self);
    STD_TORCH_CHECK(err == hipSuccess, "hipIpcGetMemHandle failed: ",
                    hipGetErrorString(err));
    return handle;
  }

  void open_peer(const hipIpcMemHandle_t& handle) {
    hipError_t err = hipIpcOpenMemHandle(reinterpret_cast<void**>(&peer), handle,
                                         hipIpcMemLazyEnablePeerAccess);
    if (err != hipSuccess) {
      err = hipIpcOpenMemHandle(reinterpret_cast<void**>(&peer), handle, 0);
    }
    STD_TORCH_CHECK(err == hipSuccess, "hipIpcOpenMemHandle failed: ",
                    hipGetErrorString(err));
  }

  void all_reduce(const void* in, void* out, int64_t elems,
                  hipStream_t stream) const {
    STD_TORCH_CHECK(self != nullptr && peer != nullptr,
                    "pcie_small_ar handles are not open");
    STD_TORCH_CHECK(elems > 0 && elems <= kPcieSmallArMaxElems,
                    "pcie_small_ar supports 1..", kPcieSmallArMaxElems,
                    " elements, got ", elems);
    STD_TORCH_CHECK(elems % 8 == 0,
                    "pcie_small_ar requires a multiple of 8 elements, got ",
                    elems);
    hipLaunchKernelGGL(
        pcie_small_ar_bf16, dim3(1), dim3(kPcieSmallArThreads), 0, stream, self,
        peer, reinterpret_cast<const unsigned short*>(in),
        reinterpret_cast<unsigned short*>(out), static_cast<int>(elems));
    hipError_t err = hipGetLastError();
    STD_TORCH_CHECK(err == hipSuccess, "pcie_small_ar kernel launch failed: ",
                    hipGetErrorString(err));
  }

  void destroy() {
    if (peer != nullptr) {
      hipIpcCloseMemHandle(reinterpret_cast<void*>(peer));
      peer = nullptr;
    }
    if (self != nullptr) {
      hipFree(self);
      self = nullptr;
    }
  }
};

}  // namespace

int64_t init_pcie_small_ar(int64_t rank, int64_t world_size) {
  if (world_size != 2) {
    throw std::invalid_argument("pcie_small_ar supports world_size == 2 only");
  }
  if (rank < 0 || rank >= world_size) {
    throw std::invalid_argument("invalid rank passed in");
  }
  auto* comm = new PcieSmallArComms();
  try {
    comm->init(static_cast<int>(rank), static_cast<int>(world_size));
  } catch (...) {
    delete comm;
    throw;
  }
  return reinterpret_cast<int64_t>(comm);
}

void pcie_small_ar_destroy(int64_t ptr) {
  if (ptr) {
    auto* comm = reinterpret_cast<PcieSmallArComms*>(ptr);
    comm->destroy();
    delete comm;
  }
}

torch::stable::Tensor pcie_small_ar_get_handle(int64_t ptr) {
  auto* comm = reinterpret_cast<PcieSmallArComms*>(ptr);
  hipIpcMemHandle_t handle = comm->get_handle();
  auto data_handle = torch::stable::empty(
      {static_cast<int64_t>(sizeof(hipIpcMemHandle_t))},
      torch::headeronly::ScalarType::Byte, std::nullopt,
      torch::stable::Device(torch::stable::DeviceType::CPU));
  std::memcpy(data_handle.mutable_data_ptr(), &handle,
              sizeof(hipIpcMemHandle_t));
  return data_handle;
}

void pcie_small_ar_open_handles(
    int64_t ptr, const std::vector<torch::stable::Tensor>& handles) {
  auto* comm = reinterpret_cast<PcieSmallArComms*>(ptr);
  STD_TORCH_CHECK(handles.size() == 2,
                  "pcie_small_ar expects 2 IPC handles, got ", handles.size());
  const int peer_rank = 1 - comm->rank;
  hipIpcMemHandle_t peer_handle{};
  STD_TORCH_CHECK(handles[peer_rank].numel() ==
                      static_cast<int64_t>(sizeof(hipIpcMemHandle_t)),
                  "pcie_small_ar handle has wrong size");
  std::memcpy(&peer_handle, handles[peer_rank].const_data_ptr(),
              sizeof(hipIpcMemHandle_t));
  comm->open_peer(peer_handle);
}

void pcie_small_ar_all_reduce(int64_t ptr, torch::stable::Tensor& inp,
                              torch::stable::Tensor& out) {
  auto* comm = reinterpret_cast<PcieSmallArComms*>(ptr);
  STD_TORCH_CHECK(inp.is_cuda() && out.is_cuda(),
                  "pcie_small_ar needs CUDA tensors");
  STD_TORCH_CHECK(inp.get_device_index() == out.get_device_index(),
                  "pcie_small_ar input and output must be on the same device");
  const torch::stable::accelerator::DeviceGuard device_guard(
      inp.get_device_index());
  auto stream = get_current_cuda_stream(inp.get_device_index());
  STD_TORCH_CHECK(inp.scalar_type() == torch::headeronly::ScalarType::BFloat16,
                  "pcie_small_ar supports bfloat16 only");
  STD_TORCH_CHECK(out.scalar_type() == inp.scalar_type(),
                  "pcie_small_ar input and output must have the same dtype");
  STD_TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(),
                  "pcie_small_ar requires contiguous tensors");
  STD_TORCH_CHECK(inp.numel() == out.numel(),
                  "pcie_small_ar input and output must have the same numel");
  comm->all_reduce(inp.const_data_ptr(), out.mutable_data_ptr(), inp.numel(),
                   stream);
}

int64_t pcie_small_ar_max_elems() { return kPcieSmallArMaxElems; }

#endif  // USE_ROCM
