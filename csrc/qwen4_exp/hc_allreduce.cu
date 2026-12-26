// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <torch/csrc/stable/library.h>

#include "../mnnvl_lamport.cuh"
#include "../torch_utils.h"

namespace {

namespace ar = vllm::mnnvl::utils;
using T = __nv_bfloat16;
using Vec = ar::PackedVec<float4, T>;
constexpr int kHidden = 2048;
constexpr int kStreams = 4;
constexpr int kVec = 8;
constexpr int kMaxTokens = 32;
constexpr int kFlagCount = 9;
constexpr int kBytesPerBuffer = kMaxTokens * kHidden * sizeof(T);

struct Params {
  const T* partial;
  const T* residual;
  const T* injection;
  const T* weight;
  T* combined;
  T* normalized;
  T* mailbox;
  T* peer;
  uint32_t* flags;
  int injection_stride;
  bool shared_weight;
  float eps;
};

__device__ float injectionScale(float injection) {
  // Match the sigmoid used by the Triton combine, including its approximation.
  const float x = -(injection / kStreams) * 0x1.715476p0f;
  float exp2, sigmoid;
  asm("ex2.approx.f32 %0, %1;" : "=f"(exp2) : "f"(x));
  asm("div.full.f32 %0, %1, %2;" : "=f"(sigmoid) : "f"(1.f), "f"(1.f + exp2));
  return sigmoid + sigmoid;
}

__global__ void hc_allreduce(Params p) {
  const int token = blockIdx.x;
  const int stream = blockIdx.y;
  const int col = threadIdx.x * kVec;
  const int offset = (token * kStreams + stream) * kHidden + col;
  cudaGridDependencySynchronize();
  ar::LamportFlags<float4> state(p.flags);
  Vec partial;
  partial.packed = ar::loadPacked<float4>(p.partial + token * kHidden + col);
  ar::sanitizeLamportPayload<float4, T>(partial);
  if (stream == 0) {
    auto* peer = static_cast<T*>(state.getCurLamportBuf(p.peer));
    *reinterpret_cast<float4*>(peer + token * kHidden + col) = partial.packed;
  }
  cudaTriggerProgrammaticLaunchCompletion();
  Vec residual, weight;
  residual.packed = ar::loadPacked<float4>(p.residual + offset);
  weight.packed = ar::loadPacked<float4>(
      p.weight + (p.shared_weight ? 0 : stream * kHidden) + col);
  const float injection =
      p.injection
          ? ar::toFloat(p.injection[token * p.injection_stride + stream])
          : 0.f;
  const float scale = injectionScale(injection);

  state.clearDirtyLamportBuf(p.mailbox, 0);
  auto* local = static_cast<T*>(state.getCurLamportBuf(p.mailbox));
  ar::VolatilePackedLoad<float4> incoming;
  do {
    incoming = ar::loadPackedVolatile<float4>(local + token * kHidden + col);
  } while (ar::isLamportDirty(incoming));
  Vec value;
  value.packed = incoming.packed;
  state.ctaArrive();

  float sq[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    const T sum = __hadd(partial.elements[i], value.elements[i]);
    value.elements[i] = ar::fromFloat<T>(
        __fmaf_rn(ar::toFloat(sum), scale, ar::toFloat(residual.elements[i])));
    const float combined = ar::toFloat(value.elements[i]);
    sq[i] = combined * combined;
  }
  *reinterpret_cast<float4*>(p.combined + offset) = value.packed;
  // Match the pairwise sum in the eight-warp Triton reduction.
  const float squares =
      ((sq[0] + sq[2]) + (sq[4] + sq[6])) + ((sq[1] + sq[3]) + (sq[5] + sq[7]));
  const float inv_rms =
      rsqrtf(ar::blockReduceSum<float>(squares) / kHidden + p.eps);
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    const float y = ar::toFloat(value.elements[i]) * inv_rms;
    value.elements[i] =
        ar::fromFloat<T>(__fmaf_rn(y, ar::toFloat(weight.elements[i]), y));
  }
  *reinterpret_cast<float4*>(p.normalized + offset) = value.packed;
  state.waitAndUpdate(
      {static_cast<uint32_t>(gridDim.x * kHidden * sizeof(T)), 0, 0, 0});
}

void qwen4_exp_hc_allreduce(
    const torch::stable::Tensor& partial, const torch::stable::Tensor& residual,
    std::optional<torch::stable::Tensor> injection,
    const torch::stable::Tensor& weight, torch::stable::Tensor& combined,
    torch::stable::Tensor& normalized, torch::stable::Tensor& mailbox,
    torch::stable::Tensor& flags, torch::stable::Tensor& peer, double eps) {
  using torch::headeronly::ScalarType;
  const auto device = partial.get_device_index();
  const auto tokens = partial.size(0);
  STD_TORCH_CHECK(device >= 0 && tokens > 0 && tokens <= kMaxTokens);

  auto bf16_aligned = [device](const torch::stable::Tensor& t) {
    return t.get_device_index() == device &&
           t.scalar_type() == ScalarType::BFloat16 && t.is_contiguous() &&
           reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
  };
  STD_TORCH_CHECK(bf16_aligned(partial) && partial.dim() == 2 &&
                  partial.size(1) == kHidden);
  const torch::stable::Tensor* outputs[] = {&residual, &combined, &normalized};
  for (const auto* t : outputs) {
    STD_TORCH_CHECK(bf16_aligned(*t) && t->dim() == 2 && t->size(0) == tokens &&
                    t->size(1) == kHidden * kStreams);
  }
  STD_TORCH_CHECK(
      bf16_aligned(weight) &&
      (weight.numel() == kHidden || weight.numel() == kHidden * kStreams));
  STD_TORCH_CHECK(bf16_aligned(mailbox) &&
                  mailbox.numel() * sizeof(T) == kBytesPerBuffer * 3);
  STD_TORCH_CHECK(bf16_aligned(peer) && peer.numel() == mailbox.numel());
  STD_TORCH_CHECK(flags.get_device_index() == device && flags.is_contiguous() &&
                  flags.scalar_type() == ScalarType::UInt32 &&
                  flags.numel() == kFlagCount &&
                  reinterpret_cast<uintptr_t>(flags.data_ptr()) % 16 == 0);
  if (injection) {
    STD_TORCH_CHECK(injection->get_device_index() == device &&
                    injection->scalar_type() == ScalarType::BFloat16 &&
                    injection->dim() == 2 && injection->size(0) == tokens &&
                    injection->size(1) == kStreams &&
                    injection->stride(1) == 1);
  }

  const torch::stable::accelerator::DeviceGuard guard(device);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(tokens, kStreams);
  config.blockDim = dim3(kHidden / kVec);
  config.stream = get_current_cuda_stream(device);
  config.attrs = &attr;
  config.numAttrs = 1;
  Params params{
      static_cast<const T*>(partial.data_ptr()),
      static_cast<const T*>(residual.data_ptr()),
      injection ? static_cast<const T*>(injection->data_ptr()) : nullptr,
      static_cast<const T*>(weight.data_ptr()),
      static_cast<T*>(combined.data_ptr()),
      static_cast<T*>(normalized.data_ptr()),
      static_cast<T*>(mailbox.data_ptr()),
      static_cast<T*>(peer.data_ptr()),
      static_cast<uint32_t*>(flags.data_ptr()),
      injection ? static_cast<int>(injection->stride(0)) : 0,
      weight.numel() == kHidden,
      static_cast<float>(eps)};
  const auto status = cudaLaunchKernelEx(&config, &hc_allreduce, params);
  STD_TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("qwen4_exp_hc_allreduce", TORCH_BOX(&qwen4_exp_hc_allreduce));
}

}  // namespace
