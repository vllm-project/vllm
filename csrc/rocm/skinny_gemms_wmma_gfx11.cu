// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the GFX11 WMMA skinny GEMM; kernels in
// skinny_gemms.cuh.
#include "skinny_gemms.cuh"

torch::stable::Tensor wmmaSkinnyGEMM(
    const torch::stable::Tensor& in_a, const torch::stable::Tensor& in_b,
    const std::optional<torch::stable::Tensor>& in_bias,
    const int64_t CuCount) {
  STD_TORCH_CHECK(on_gfx11(), "wmmaSkinnyGEMM is only supported on GFX11");
  STD_TORCH_CHECK(in_a.is_cuda() && in_b.is_cuda(),
                  "wmmaSkinnyGEMM inputs must be CUDA tensors");
  STD_TORCH_CHECK(
      in_b.scalar_type() == torch::headeronly::ScalarType::Half ||
          in_b.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "B must be FP16 or BF16");
  STD_TORCH_CHECK(in_a.scalar_type() == in_b.scalar_type(),
                  "A and B must use the same dtype");
  STD_TORCH_CHECK(in_a.dim() == 2 && in_b.dim() == 2,
                  "A and B must be 2D tensors");
  STD_TORCH_CHECK(in_a.device() == in_b.device(),
                  "A and B must be on the same device");
  STD_TORCH_CHECK(in_a.is_contiguous(), "A must be contiguous");
  STD_TORCH_CHECK(in_b.stride(1) == 1 && in_b.stride(0) % 8 == 0,
                  "B must be row-contiguous with stride(0) divisible by 8");

  const int M = static_cast<int>(in_b.size(0));
  const int K = static_cast<int>(in_b.size(1));
  const int N = static_cast<int>(in_a.size(0));
  const int K_w = static_cast<int>(in_b.stride(0));

  STD_TORCH_CHECK(N >= 1 && N <= 16, "wmmaSkinnyGEMM supports N in [1, 16]");
  STD_TORCH_CHECK(in_a.size(1) == K, "A and B inner dimensions (K) must match");
  STD_TORCH_CHECK(K % 16 == 0, "K must be divisible by 16");
  STD_TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(in_a.const_data_ptr()) & 15) == 0 &&
          (reinterpret_cast<uintptr_t>(in_b.const_data_ptr()) & 15) == 0,
      "A and B data pointers must be 16-byte aligned");

  const bool has_bias = in_bias.has_value() && in_bias->numel() > 0;
  if (has_bias) {
    STD_TORCH_CHECK(in_bias->is_cuda(), "bias must be a CUDA tensor");
    STD_TORCH_CHECK(in_bias->device() == in_a.device(),
                    "bias and A must be on the same device");
    STD_TORCH_CHECK(in_bias->scalar_type() == in_a.scalar_type(),
                    "bias and A must use the same dtype");
    STD_TORCH_CHECK(in_bias->is_contiguous(), "bias must be contiguous");
    STD_TORCH_CHECK(in_bias->dim() == 1 || in_bias->dim() == 2,
                    "bias must be a 1D or 2D tensor");
  }

  const int Bx = !has_bias
                     ? 1
                     : static_cast<int>(in_bias->dim() == 2 ? in_bias->size(1)
                                                            : in_bias->size(0));
  const int By =
      !has_bias || in_bias->dim() == 1 ? 1 : static_cast<int>(in_bias->size(0));
  STD_TORCH_CHECK((Bx == 1 || Bx == M) && (By == 1 || By == N),
                  "bias must be broadcastable to the [N, M] output");

  auto out_c = torch::stable::empty({N, M}, in_a.scalar_type(), std::nullopt,
                                    in_a.device());
  if (M == 0 || K == 0) {
    return out_c;
  }

  const torch::stable::accelerator::DeviceGuard device_guard(
      in_a.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(in_a.get_device_index());

  const int mt = (M + 15) / 16;
  const int cu_count = static_cast<int>(CuCount);
  const bool use_k256 =
      (K & 255) == 0 && (K >= 2048 || (mt <= cu_count && K >= 1024));
  const bool use_nwaves8 = mt <= cu_count || (K >= 4096 && M <= 8192);

  VLLM_STABLE_DISPATCH_HALF_TYPES(in_a.scalar_type(), "wmmaSkinnyGEMM", [&] {
    using fptype = typename scalar<scalar_t>::type;
    const auto* W = reinterpret_cast<const fptype*>(in_b.const_data_ptr());
    const auto* X = reinterpret_cast<const fptype*>(in_a.const_data_ptr());
    const auto* BIAS =
        has_bias ? reinterpret_cast<const fptype*>(in_bias->const_data_ptr())
                 : nullptr;
    auto* C = reinterpret_cast<fptype*>(out_c.mutable_data_ptr());

    if (use_k256) {
      if (use_nwaves8) {
        if (has_bias) {
          wmmaSkinnyK256Coop<fptype, 8, true>
              <<<mt, 256, 0, stream>>>(W, X, BIAS, C, M, K, N, K_w, Bx, By);
        } else {
          wmmaSkinnyK256Coop<fptype, 8, false>
              <<<mt, 256, 0, stream>>>(W, X, nullptr, C, M, K, N, K_w, Bx, By);
        }
      } else {
        if (has_bias) {
          wmmaSkinnyK256Coop<fptype, 4, true>
              <<<mt, 128, 0, stream>>>(W, X, BIAS, C, M, K, N, K_w, Bx, By);
        } else {
          wmmaSkinnyK256Coop<fptype, 4, false>
              <<<mt, 128, 0, stream>>>(W, X, nullptr, C, M, K, N, K_w, Bx, By);
        }
      }
    } else {
      constexpr int m_waves = 4;
      const int grid_x = (mt + m_waves - 1) / m_waves;
      if (has_bias) {
        wmmaSkinnyK64Indep<fptype, m_waves, true>
            <<<grid_x, 32 * m_waves, 0, stream>>>(W, X, BIAS, C, M, K, N, K_w,
                                                  Bx, By);
      } else {
        wmmaSkinnyK64Indep<fptype, m_waves, false>
            <<<grid_x, 32 * m_waves, 0, stream>>>(W, X, nullptr, C, M, K, N,
                                                  K_w, Bx, By);
      }
    }
  });

  return out_c;
}
