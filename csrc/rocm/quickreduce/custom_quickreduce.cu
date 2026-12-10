#include "torch_utils.h"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <cstring>

#ifdef USE_ROCM

  #include "rocm/quickreduce/quick_reduce.h"

quickreduce::fptr_t init_custom_qr(int64_t rank, int64_t world_size,
                                   std::optional<int64_t> qr_max_size) {
  if (world_size > 8)
    throw std::invalid_argument("world size > 8 is not supported");
  if (world_size == 6)
    throw std::invalid_argument("world size == 6 is not supported");
  if (world_size % 2 != 0)
    throw std::invalid_argument("Odd num gpus is not supported for now");
  if (rank < 0 || rank >= world_size)
    throw std::invalid_argument("invalid rank passed in");
  quickreduce::DeviceComms* fptr = new quickreduce::DeviceComms();
  fptr->init(world_size, rank, qr_max_size);
  return (quickreduce::fptr_t)fptr;
}

void qr_destroy(quickreduce::fptr_t _fa) {
  if (_fa) {
    auto fa = reinterpret_cast<quickreduce::DeviceComms*>(_fa);
    fa->destroy();
    delete fa;
  }
}

torch::stable::Tensor qr_get_handle(quickreduce::fptr_t _fa) {
  auto fa = reinterpret_cast<quickreduce::DeviceComms*>(_fa);
  hipIpcMemHandle_t handle = fa->get_handle();
  auto data_handle = torch::stable::empty(
      {static_cast<int64_t>(sizeof(hipIpcMemHandle_t))},
      torch::headeronly::ScalarType::Byte, std::nullopt,
      torch::stable::Device(torch::stable::DeviceType::CPU));
  std::memcpy(data_handle.mutable_data_ptr(), &handle,
              sizeof(hipIpcMemHandle_t));
  return data_handle;
}

void qr_open_handles(quickreduce::fptr_t _fa,
                     const std::vector<torch::stable::Tensor>& handles) {
  auto fa = reinterpret_cast<quickreduce::DeviceComms*>(_fa);
  std::vector<hipIpcMemHandle_t> ipc_handles;
  ipc_handles.reserve(handles.size());
  for (auto& handle : handles) {
    // Ensure the tensor is on the same device as the current device.
    hipIpcMemHandle_t ipc_handle;
    std::memcpy(&ipc_handle, handle.const_data_ptr(),
                sizeof(hipIpcMemHandle_t));
    ipc_handles.push_back(ipc_handle);
  }
  fa->open_ipc_handles(ipc_handles);
}

void qr_all_reduce(quickreduce::fptr_t _fa, torch::stable::Tensor& inp,
                   torch::stable::Tensor& out, int64_t quant_level,
                   bool cast_bf2half) {
  auto fa = reinterpret_cast<quickreduce::DeviceComms*>(_fa);
  const torch::stable::accelerator::DeviceGuard device_guard(
      inp.get_device_index());
  auto stream = get_current_cuda_stream(inp.get_device_index());

  STD_TORCH_CHECK(inp.scalar_type() == out.scalar_type(),
                  "inp and out must have the same dtype, got ",
                  inp.scalar_type(), " and ", out.scalar_type());
  STD_TORCH_CHECK(inp.numel() == out.numel(),
                  "inp and out must have the same number of elements, got ",
                  inp.numel(), " and ", out.numel());
  STD_TORCH_CHECK(out.numel() <= fa->kMaxProblemSize, "out has ", out.numel(),
                  " elements, more than the maximum of ", fa->kMaxProblemSize);
  if (out.scalar_type() == torch::headeronly::ScalarType::Half) {
    fa->allreduce<half, false>(
        reinterpret_cast<const half*>(inp.const_data_ptr()),
        reinterpret_cast<half*>(out.mutable_data_ptr()), out.numel(),
        quant_level, stream);
  } else if (out.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
    // cast_bf2half selects the fast BF16 kernels. They no longer cast to
    // FP16: the range-safe codecs run as fast without the FP16 range limit.
    if (cast_bf2half) {
      fa->allreduce<quickreduce::nv_bfloat16, true>(
          reinterpret_cast<const quickreduce::nv_bfloat16*>(
              inp.const_data_ptr()),
          reinterpret_cast<quickreduce::nv_bfloat16*>(out.mutable_data_ptr()),
          out.numel(), quant_level, stream);
    } else {
      fa->allreduce<quickreduce::nv_bfloat16, false>(
          reinterpret_cast<const quickreduce::nv_bfloat16*>(
              inp.const_data_ptr()),
          reinterpret_cast<quickreduce::nv_bfloat16*>(out.mutable_data_ptr()),
          out.numel(), quant_level, stream);
    }
  } else {
    throw std::runtime_error(
        "quick allreduce only supports float16 and bfloat16");
  }
}

int64_t qr_max_size() {
  // The default is 2GB (2,147,483,648 bytes)
  return static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
}

  #define INSTANTIATE_FOR_WORLDSIZE(Kernel, T, Codec)    \
    template struct quickreduce::Kernel<T, Codec<T, 2>>; \
    template struct quickreduce::Kernel<T, Codec<T, 4>>; \
    template struct quickreduce::Kernel<T, Codec<T, 8>>;

  // INT3 (CodecQ3) is restricted to TP2 only, so we only instantiate the
  // world_size == 2 kernel for it.
  #define INSTANTIATE_FOR_WORLDSIZE_TP2_ONLY(Kernel, T, Codec) \
    template struct quickreduce::Kernel<T, Codec<T, 2>>;

INSTANTIATE_FOR_WORLDSIZE(AllReduceTwoshot, quickreduce::nv_bfloat16,
                          quickreduce::CodecFP)
INSTANTIATE_FOR_WORLDSIZE(AllReduceTwoshot, quickreduce::nv_bfloat16,
                          quickreduce::CodecQ4)
INSTANTIATE_FOR_WORLDSIZE(AllReduceTwoshot, quickreduce::nv_bfloat16,
                          quickreduce::CodecQ6)
INSTANTIATE_FOR_WORLDSIZE(AllReduceTwoshot, quickreduce::nv_bfloat16,
                          quickreduce::CodecQ8)
INSTANTIATE_FOR_WORLDSIZE_TP2_ONLY(AllReduceTwoshot, quickreduce::nv_bfloat16,
                                   quickreduce::CodecQ3)
INSTANTIATE_FOR_WORLDSIZE(AllReduceTwoshotRangeSafe, quickreduce::nv_bfloat16,
                          quickreduce::CodecRangeSafeFP)
INSTANTIATE_FOR_WORLDSIZE(AllReduceTwoshotRangeSafe, quickreduce::nv_bfloat16,
                          quickreduce::CodecRangeSafeQ4)
INSTANTIATE_FOR_WORLDSIZE(AllReduceTwoshotRangeSafe, quickreduce::nv_bfloat16,
                          quickreduce::CodecRangeSafeQ6)
INSTANTIATE_FOR_WORLDSIZE(AllReduceTwoshotRangeSafe, quickreduce::nv_bfloat16,
                          quickreduce::CodecRangeSafeQ8)
INSTANTIATE_FOR_WORLDSIZE_TP2_ONLY(AllReduceTwoshotRangeSafe,
                                   quickreduce::nv_bfloat16,
                                   quickreduce::CodecRangeSafeQ3)

INSTANTIATE_FOR_WORLDSIZE(AllReduceTwoshot, half, quickreduce::CodecFP)
INSTANTIATE_FOR_WORLDSIZE(AllReduceTwoshot, half, quickreduce::CodecQ4)
INSTANTIATE_FOR_WORLDSIZE(AllReduceTwoshot, half, quickreduce::CodecQ6)
INSTANTIATE_FOR_WORLDSIZE(AllReduceTwoshot, half, quickreduce::CodecQ8)
INSTANTIATE_FOR_WORLDSIZE_TP2_ONLY(AllReduceTwoshot, half, quickreduce::CodecQ3)

#endif  // USE_ROCM