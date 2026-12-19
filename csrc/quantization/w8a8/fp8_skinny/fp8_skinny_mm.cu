#include <torch/csrc/stable/tensor.h>

#include <optional>

#include "../../../torch_utils.h"
#include "fp8_skinny_mm.cuh"

namespace vllm::fp8_skinny_mm {
namespace {

struct Config {
  int ks, nt, ncw;
};

// Tile per shape class, measured on RTX PRO 6000 Blackwell (SM120) with 32
// layers' weights run back to back. A shape the tile does not divide runs one
// n8 tile and one chunk per warp step.
Config pick_config(int M, int N, int K) {
  Config c;
  if (K <= 512)
    c = {8, 2, 1};
  else if (N <= 1024)
    c = M <= 8 || K >= 4096 ? Config{16, 1, 2} : Config{16, 2, 1};
  else if (N <= 2048)
    c = M <= 8      ? Config{16, 1, 2}
        : K >= 4096 ? Config{8, 1, 4}
                    : Config{16, 2, 1};
  else if (M <= 8)
    c = K >= 4096 && N >= 12288  ? Config{16, 1, 1}
        : K <= 2048 && N >= 9216 ? Config{4, 1, 4}
                                 : Config{8, 1, 4};
  else if (K >= 8192 || (N <= 4096 && K >= 4096) || (N > 4096 && K <= 2048))
    c = {8, 2, 4};
  else
    c = {8, 1, 4};
  if (N % (8 * c.nt) || K % (kChunk * c.ks * c.ncw)) {
    c = {8, 1, 1};
    while (K % (kChunk * c.ks)) c.ks /= 2;
  }
  return c;
}

template <bool TWO>
cudaError_t dispatch(Config c, const uint8_t* a, const uint8_t* b,
                     const float* a_scale, const float* b_scale,
                     const __nv_bfloat16* bias, __nv_bfloat16* out, int M,
                     int N, int K, int a_stride, cudaStream_t stream) {
#define FP8_SKINNY_CASE(KS, NT, NCW)                                         \
  if (c.ks == KS && c.nt == NT && c.ncw == NCW)                              \
    return launch<KS, NT, NCW, TWO>(a, b, a_scale, b_scale, bias, out, M, N, \
                                    K, a_stride, stream);
  FP8_SKINNY_CASE(16, 2, 1)
  FP8_SKINNY_CASE(16, 1, 2)
  FP8_SKINNY_CASE(16, 1, 1)
  FP8_SKINNY_CASE(8, 2, 4)
  FP8_SKINNY_CASE(8, 2, 1)
  FP8_SKINNY_CASE(8, 1, 4)
  FP8_SKINNY_CASE(8, 1, 1)
  FP8_SKINNY_CASE(4, 1, 4)
  FP8_SKINNY_CASE(4, 1, 1)
  FP8_SKINNY_CASE(2, 1, 1)
  FP8_SKINNY_CASE(1, 1, 1)
#undef FP8_SKINNY_CASE
  return cudaErrorInvalidConfiguration;
}

}  // namespace
}  // namespace vllm::fp8_skinny_mm

void fp8_skinny_mm(torch::stable::Tensor& out, torch::stable::Tensor const& a,
                   torch::stable::Tensor const& b,
                   torch::stable::Tensor const& a_scale,
                   torch::stable::Tensor const& b_scale,
                   std::optional<torch::stable::Tensor> const& bias) {
  using torch::headeronly::ScalarType;
  using namespace vllm::fp8_skinny_mm;
  STD_TORCH_CHECK(a.scalar_type() == ScalarType::Float8_e4m3fn &&
                      b.scalar_type() == ScalarType::Float8_e4m3fn,
                  "a and b must be float8_e4m3fn");
  STD_TORCH_CHECK(out.scalar_type() == ScalarType::BFloat16,
                  "out must be bfloat16");
  STD_TORCH_CHECK(
      a_scale.scalar_type() == ScalarType::Float && a_scale.numel() == 1 &&
          b_scale.scalar_type() == ScalarType::Float && b_scale.numel() == 1,
      "a_scale and b_scale must be one float32 value each");
  STD_TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2,
                  "a, b and out must be 2D");
  const int M = a.size(0), K = a.size(1), N = b.size(0);
  STD_TORCH_CHECK(M >= 1 && M <= 16, "fp8_skinny_mm supports 1..16 rows");
  STD_TORCH_CHECK(b.size(1) == K && b.is_contiguous(),
                  "b must be a contiguous [N, K] tensor");
  STD_TORCH_CHECK(N % 8 == 0 && K % kChunk == 0,
                  "N must be a multiple of 8 and K a multiple of 64");
  STD_TORCH_CHECK(a.stride(1) == 1 && a.stride(0) % 16 == 0 &&
                      reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0,
                  "a rows must be contiguous and 16-byte aligned");
  STD_TORCH_CHECK(out.size(0) == M && out.size(1) == N && out.is_contiguous(),
                  "out must be a contiguous [M, N] tensor");
  if (bias.has_value())
    STD_TORCH_CHECK(bias->scalar_type() == ScalarType::BFloat16 &&
                        bias->numel() == N && bias->is_contiguous(),
                    "bias must be a contiguous bfloat16 [N] tensor");

  const Config c = pick_config(M, N, K);
  const auto* ap = reinterpret_cast<const uint8_t*>(a.data_ptr());
  const auto* bp = reinterpret_cast<const uint8_t*>(b.data_ptr());
  const auto* asp = reinterpret_cast<const float*>(a_scale.data_ptr());
  const auto* bsp = reinterpret_cast<const float*>(b_scale.data_ptr());
  const auto* biasp =
      bias.has_value()
          ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr())
          : nullptr;
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const cudaStream_t stream = get_current_cuda_stream(a.get_device_index());
  const int a_stride = a.stride(0);
  cudaError_t err;
  if (M <= 8)
    err = dispatch<false>(c, ap, bp, asp, bsp, biasp, op, M, N, K, a_stride,
                          stream);
  else
    err = dispatch<true>(c, ap, bp, asp, bsp, biasp, op, M, N, K, a_stride,
                         stream);
  STD_TORCH_CHECK(err == cudaSuccess,
                  "fp8_skinny_mm: ", cudaGetErrorString(err));
}
