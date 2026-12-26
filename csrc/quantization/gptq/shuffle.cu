/*
Adapted from https://github.com/turboderp/exllamav2
*/

#include <cstdint>

#include "../../torch_utils.h"
#include <torch/csrc/stable/ops.h>
#include <cuda_runtime.h>

namespace vllm {
namespace gptq {

// Reorders the 8 nibbles of each word: 77775555 33331111  66664444 22220000
__global__ void shuffle_4bit_kernel(uint32_t* __restrict__ b_q_weight,
                                    const int rows, const int size_n) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= size_n) return;
  for (int row = 0; row < rows; row++) {
    uint32_t* q = b_q_weight + row * size_n + n;
    uint32_t qa = *q;
    uint32_t qb = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      qb |= ((qa & 0xf0) >> 4) << (i * 4 + 16);
      qb |= (qa & 0x0f) << (i * 4);
      qa >>= 8;
    }
    *q = qb;
  }
}

}  // namespace gptq
}  // namespace vllm

void gptq_shuffle(torch::stable::Tensor q_weight, int64_t bit) {
  STD_TORCH_CHECK(bit == 4, "gptq_shuffle only supports 4-bit weights");
  const torch::stable::accelerator::DeviceGuard device_guard(
      q_weight.get_device_index());
  const int rows = q_weight.size(0);
  const int size_n = q_weight.size(1);
  constexpr int threads = 32;
  vllm::gptq::shuffle_4bit_kernel<<<(size_n + threads - 1) / threads, threads,
                                    0, get_current_cuda_stream()>>>(
      (uint32_t*)q_weight.data_ptr(), rows, size_n);
}
