// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Torch entry point of the skinny FP8 GEMM (skinny_fp8_gemm_rocm.cuh): argument
// checks and the dispatch on the tile configuration.

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <hip/hip_runtime.h>

#include <vector>

#include "skinny_fp8_gemm_rocm.cuh"
#include "../rocm/ops.h"
#include "../torch_utils.h"

using torch::headeronly::ScalarType;

using vllm::muse_skinny::MAX_TILES;

// The instantiated configurations, (NT, KT, MB, SX, SW, SK, WM, WN); the
// Python table (vllm/models/muse_spark/amd/ops/skinny_gemm.py) picks among
// them.
#define MUSE_SKINNY_CONFIGS(X)   \
  X(64, 2048, 6, 4, 6, 4, 2, 2)  \
  X(64, 2048, 8, 4, 5, 4, 4, 2)  \
  X(64, 2048, 12, 4, 5, 4, 4, 2) \
  X(64, 2048, 6, 4, 6, 2, 2, 2)  \
  X(64, 2048, 8, 4, 5, 2, 4, 2)  \
  X(32, 4096, 12, 5, 6, 1, 4, 1)

void muse_skinny_gemm(torch::stable::Tensor& out,
                      const torch::stable::Tensor& x,
                      const torch::stable::Tensor& x_scale,
                      const torch::stable::Tensor& w,
                      const torch::stable::Tensor& w_scale,
                      torch::stable::Tensor& workspace,
                      const std::vector<int64_t>& config) {
  STD_TORCH_CHECK(config.size() == 7,
                  "config is (NT, KT, MB, SX, SW, WM, WN), got ", config.size(),
                  " values");
  STD_TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1),
                  "x [M, K] and w [N, K] expected");
  STD_TORCH_CHECK(x.scalar_type() == ScalarType::Float8_e4m3fn &&
                      w.scalar_type() == ScalarType::Float8_e4m3fn,
                  "x and w must be float8_e4m3fn");
  STD_TORCH_CHECK(x.is_contiguous() && w.is_contiguous(),
                  "x and w must be contiguous");
  const int64_t m = x.size(0), n = w.size(0), k = w.size(1);
  const int64_t nt = config[0], kt = config[1], mb = config[2];
  STD_TORCH_CHECK(0 < m && m <= mb * 16, "M=", m, " exceeds the tile's ",
                  mb * 16, " rows");
  STD_TORCH_CHECK(n % nt == 0 && k % kt == 0, "[", n, ", ", k,
                  "] does not split into ", nt, " x ", kt, " tiles");
  const int64_t splits = k / kt, tiles = n / nt;
  STD_TORCH_CHECK(splits == 1 || (tiles % 8 == 0 && tiles <= MAX_TILES),
                  "split-K needs a multiple of 8 N tiles, at most ", MAX_TILES);
  STD_TORCH_CHECK(n * k < (int64_t{1} << 31), "w exceeds 2 GiB");
  STD_TORCH_CHECK(x_scale.scalar_type() == ScalarType::Float &&
                      x_scale.is_contiguous() && x_scale.numel() == m,
                  "x_scale must be ", m, " contiguous float32");
  STD_TORCH_CHECK(w_scale.scalar_type() == ScalarType::Float &&
                      w_scale.is_contiguous() && w_scale.numel() == n,
                  "w_scale must be ", n, " contiguous float32");
  STD_TORCH_CHECK(out.scalar_type() == ScalarType::BFloat16 &&
                      out.is_contiguous() && out.size(0) == m &&
                      out.size(1) == n,
                  "out must be a contiguous [M, N] bfloat16 tensor");
  const int64_t ws_bytes =
      splits > 1 ? MAX_TILES * 128 + tiles * splits * mb * nt * 32 : 0;
  STD_TORCH_CHECK(
      workspace.scalar_type() == ScalarType::Int && workspace.is_contiguous() &&
          workspace.numel() * 4 >= ws_bytes,
      "workspace must be at least ", ws_bytes / 4, " contiguous int32");
  for (const torch::stable::Tensor& t : {x, x_scale, w, w_scale, workspace})
    STD_TORCH_CHECK(t.device() == out.device(), "tensors on different devices");

  vllm::muse_skinny::Args a{};
  a.x = reinterpret_cast<const uint8_t*>(x.const_data_ptr());
  a.xs = x_scale.const_data_ptr<float>();
  a.w = reinterpret_cast<const uint8_t*>(w.const_data_ptr());
  a.ws = w_scale.const_data_ptr<float>();
  a.y = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.tickets = reinterpret_cast<uint32_t*>(workspace.data_ptr());
  a.part = a.tickets + MAX_TILES * 32;
  a.m = static_cast<int>(m);
  a.n = static_cast<int>(n);
  a.k = static_cast<int>(k);

  const torch::stable::accelerator::DeviceGuard guard(out.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream();
#define MUSE_SKINNY_LAUNCH(NT, KT, MB, SX, SW, SK, WM, WN)                     \
  if (nt == NT && kt == KT && mb == MB && config[3] == SX &&                   \
      config[4] == SW && splits == SK && config[5] == WM && config[6] == WN) { \
    vllm::muse_skinny::gemm_kernel<NT, KT, MB, SX, SW, SK, WM, WN>             \
        <<<tiles * SK, 64 * WM * WN, 0, stream>>>(a);                          \
    STD_CUDA_KERNEL_LAUNCH_CHECK();                                            \
    return;                                                                    \
  }
  MUSE_SKINNY_CONFIGS(MUSE_SKINNY_LAUNCH)
#undef MUSE_SKINNY_LAUNCH
  STD_TORCH_CHECK(false, "no muse_skinny_gemm kernel for [", n, ", ", k,
                  "] with config (", nt, ", ", kt, ", ", mb, ", ", config[3],
                  ", ", config[4], ", ", config[5], ", ", config[6], ")");
}
