// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/headeronly/util/shim_utils.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

#ifdef USE_ROCM

#include "rocm/host_shm_all_reduce/host_shm_all_reduce.cuh"

namespace {

using namespace vllm::rocm_host_shm_ar;

template <int DTYPE_TAG, int WORLD_SIZE>
void dispatch_bank(HostShmARState* st, const void* in_p, void* out_p,
                   int n_elems, size_t nbytes, hipStream_t stream) {
  auto* ctrl = reinterpret_cast<ShmControlHeader*>(st->dev_ptr);
  if (nbytes <= kSmallMaxBytes) {
    char* data_base = reinterpret_cast<char*>(st->dev_ptr) + st->small_offset;
    host_shm_allreduce_kernel<DTYPE_TAG, WORLD_SIZE, false>
        <<<1, kThreadsPerBlock, 0, stream>>>(in_p, out_p, ctrl, data_base,
                                             st->dev_steps_small, n_elems,
                                             kSmallMaxBytes, st->rank);
  } else {
    char* data_base = reinterpret_cast<char*>(st->dev_ptr) + st->large_offset;
    host_shm_allreduce_kernel<DTYPE_TAG, WORLD_SIZE, true>
        <<<kLargeGrid, kThreadsPerBlock, 0, stream>>>(
            in_p, out_p, ctrl, data_base, st->dev_steps_large, n_elems,
            kLargeMaxBytes, st->rank);
  }
}

}  // namespace

int64_t host_shm_ar_init(const std::string& shm_name, int64_t rank,
                         int64_t world_size, bool create) {
  STD_TORCH_CHECK(world_size == 2 || world_size == 4 || world_size == 8,
                  "host_shm_ar supports world_size in {2, 4, 8}, got ",
                  world_size);
  STD_TORCH_CHECK(rank >= 0 && rank < world_size, "invalid rank ", rank);

  size_t small_off = 0, large_off = 0;
  size_t total_bytes = compute_shm_total_bytes(static_cast<int>(world_size),
                                               small_off, large_off);

  int flags = O_RDWR | (create ? O_CREAT : 0);
  int fd = shm_open(shm_name.c_str(), flags, 0666);
  STD_TORCH_CHECK(fd >= 0, "shm_open failed for ", shm_name, ": ",
                  std::strerror(errno));
  if (create) {
    int rc = ftruncate(fd, static_cast<off_t>(total_bytes));
    if (rc != 0) {
      int saved = errno;
      close(fd);
      shm_unlink(shm_name.c_str());
      STD_TORCH_CHECK(false, "ftruncate failed: ", std::strerror(saved));
    }
  }
  void* ptr =
      mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  STD_TORCH_CHECK(ptr != MAP_FAILED, "mmap failed: ", std::strerror(errno));

  // Pre-fault all 4KB pages so KFD userptr pins resident physical pages.
  if (create) {
    std::memset(ptr, 0, total_bytes);
  } else {
    volatile char* p = reinterpret_cast<volatile char*>(ptr);
    char sink = 0;
    for (size_t off = 0; off < total_bytes; off += 4096) {
      sink ^= p[off];
    }
    (void)sink;
  }

  hipError_t err = hipHostRegister(
      ptr, total_bytes, hipHostRegisterMapped | hipHostRegisterPortable);
  if (err != hipSuccess) {
    err = hipHostRegister(ptr, total_bytes, hipHostRegisterMapped);
  }
  if (err != hipSuccess) {
    munmap(ptr, total_bytes);
    STD_TORCH_CHECK(false, "hipHostRegister failed: ", hipGetErrorString(err));
  }

  void* dev_ptr = nullptr;
  err = hipHostGetDevicePointer(&dev_ptr, ptr, 0);
  if (err != hipSuccess) {
    hipHostUnregister(ptr);
    munmap(ptr, total_bytes);
    STD_TORCH_CHECK(false,
                    "hipHostGetDevicePointer failed: ", hipGetErrorString(err));
  }

  int cur_dev = 0;
  hipGetDevice(&cur_dev);
  uint32_t *ds_s = nullptr, *ds_l = nullptr;
  err = hipMalloc(&ds_s, sizeof(uint32_t));
  if (err == hipSuccess) {
    err = hipMalloc(&ds_l, kLargeGrid * sizeof(uint32_t));
  }
  if (err != hipSuccess) {
    if (ds_s) hipFree(ds_s);
    if (ds_l) hipFree(ds_l);
    hipHostUnregister(ptr);
    munmap(ptr, total_bytes);
    STD_TORCH_CHECK(false,
                    "hipMalloc dev_steps failed: ", hipGetErrorString(err));
  }
  hipMemset(ds_s, 0, sizeof(uint32_t));
  hipMemset(ds_l, 0, kLargeGrid * sizeof(uint32_t));

  auto* st = new HostShmARState();
  st->host_ptr = ptr;
  st->dev_ptr = dev_ptr;
  st->dev_steps_small = ds_s;
  st->dev_steps_large = ds_l;
  st->total_bytes = total_bytes;
  st->small_offset = small_off;
  st->large_offset = large_off;
  st->world_size = static_cast<int>(world_size);
  st->rank = static_cast<int>(rank);
  st->device_index = cur_dev;
  return reinterpret_cast<int64_t>(st);
}

void host_shm_ar_unlink(const std::string& shm_name) {
  shm_unlink(shm_name.c_str());
}

void host_shm_ar_destroy(int64_t handle) {
  auto* st = reinterpret_cast<HostShmARState*>(handle);
  if (!st) return;
  int prev_dev = 0;
  hipGetDevice(&prev_dev);
  hipSetDevice(st->device_index);
  if (st->dev_steps_small) hipFree(st->dev_steps_small);
  if (st->dev_steps_large) hipFree(st->dev_steps_large);
  if (st->host_ptr) {
    hipHostUnregister(st->host_ptr);
    munmap(st->host_ptr, st->total_bytes);
  }
  hipSetDevice(prev_dev);
  delete st;
}

void host_shm_ar_all_reduce(int64_t handle, torch::stable::Tensor& inp,
                            torch::stable::Tensor& out) {
  auto* st = reinterpret_cast<HostShmARState*>(handle);
  STD_TORCH_CHECK(st != nullptr, "null host_shm_ar handle");
  STD_TORCH_CHECK(inp.scalar_type() == out.scalar_type(),
                  "inp and out must have the same dtype");
  STD_TORCH_CHECK(inp.numel() == out.numel(),
                  "inp and out must have the same numel");
  STD_TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(),
                  "inp and out must be contiguous");

  int dtag = -1;
  size_t elem_bytes = 0;
  auto dt = inp.scalar_type();
  if (dt == torch::headeronly::ScalarType::Float) {
    dtag = 0;
    elem_bytes = 4;
  } else if (dt == torch::headeronly::ScalarType::BFloat16) {
    dtag = 1;
    elem_bytes = 2;
  } else if (dt == torch::headeronly::ScalarType::Half) {
    dtag = 2;
    elem_bytes = 2;
  } else {
    throw std::runtime_error(
        "host_shm_ar only supports float32, bfloat16, and float16");
  }

  const size_t nbytes = static_cast<size_t>(inp.numel()) * elem_bytes;
  STD_TORCH_CHECK(nbytes <= kLargeMaxBytes, "tensor size ", nbytes,
                  " exceeds host_shm_ar max bytes ", kLargeMaxBytes);
  if (nbytes == 0) return;

  const torch::stable::accelerator::DeviceGuard device_guard(
      inp.get_device_index());
  void* stream_ptr = nullptr;
  TORCH_ERROR_CODE_CHECK(
      aoti_torch_get_current_cuda_stream(inp.get_device_index(), &stream_ptr));
  hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
  const int n_elems = static_cast<int>(inp.numel());
  const void* in_p = inp.const_data_ptr();
  void* out_p = out.mutable_data_ptr();

#define VLLM_HOST_SHM_DISP(DT, WS)                                     \
  if (dtag == DT && st->world_size == WS) {                            \
    dispatch_bank<DT, WS>(st, in_p, out_p, n_elems, nbytes, stream);   \
    return;                                                            \
  }
  VLLM_HOST_SHM_DISP(0, 2)
  VLLM_HOST_SHM_DISP(1, 2)
  VLLM_HOST_SHM_DISP(2, 2)
  VLLM_HOST_SHM_DISP(0, 4)
  VLLM_HOST_SHM_DISP(1, 4)
  VLLM_HOST_SHM_DISP(2, 4)
  VLLM_HOST_SHM_DISP(0, 8)
  VLLM_HOST_SHM_DISP(1, 8)
  VLLM_HOST_SHM_DISP(2, 8)
#undef VLLM_HOST_SHM_DISP
  STD_TORCH_CHECK(false, "unsupported world_size ", st->world_size);
}

int64_t host_shm_ar_max_size() {
  return static_cast<int64_t>(kLargeMaxBytes);
}

#endif  // USE_ROCM
