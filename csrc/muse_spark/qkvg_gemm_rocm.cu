// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Torch entry point of the qkv(+o-gate) GEMM with the QK-norm / RoPE / KV
// insert epilogue (qkvg_gemm_rocm.cuh): argument checks and the dispatch on
// the tile configuration.

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <optional>
#include <vector>

#include "qkvg_gemm_rocm.cuh"
#include "../rocm/ops.h"

// The instantiated configurations, (MB, SX, SW, WM, WN, LMAX, SKMAX); the
// Python table (vllm/models/muse_spark/amd/ops/qkvg_gemm.py) picks among
// them. LMAX and SKMAX follow from the weight shape (`split_plan`).
#define MUSE_QKVG_CONFIGS(X) \
  X(1, 6, 8, 1, 2, 22, 4)    \
  X(2, 6, 8, 2, 2, 22, 4)    \
  X(4, 6, 8, 2, 2, 22, 4)    \
  X(6, 6, 8, 2, 2, 22, 4)    \
  X(8, 4, 5, 4, 2, 22, 4)    \
  X(12, 4, 5, 4, 2, 22, 4)   \
  X(1, 6, 8, 1, 2, 11, 8)    \
  X(2, 6, 8, 2, 2, 11, 8)    \
  X(4, 6, 8, 4, 2, 11, 8)

namespace {

constexpr int WORKGROUPS = 256;

// (LMAX, SKMAX) for `heads` heads and `stages` K stages over 256 workgroups:
// XCD x has ceil((heads - x) / 8) heads, split 32 ways.
std::pair<int64_t, int64_t> split_plan(int64_t heads, int64_t stages) {
  const int64_t most = (heads + 7) / 8, fewest = heads / 8;
  const int64_t min_splits = 32 / most;
  return {(stages + min_splits - 1) / min_splits, (32 + fewest - 1) / fewest};
}

// Workgroup g (on XCD x = g % 8) works on split `split` of `splits` of head
// h == x (mod 8): the heads of XCD x share its 32 workgroups, the first
// 32 % hx heads in 32 / hx + 1 splits and the others in 32 / hx.
void fill_plan(uint32_t (&plan)[WORKGROUPS], int64_t heads, int64_t stages) {
  for (int g = 0; g < WORKGROUPS; ++g) {
    const int64_t x = g % 8, i = g / 8, hx = (heads - x + 7) / 8;
    const int64_t base = 32 / hx, big = (32 - base * hx) * (base + 1);
    const int64_t splits = i < big ? base + 1 : base;
    const int64_t head =
        x + 8 * (i < big ? i / (base + 1) : 32 - base * hx + (i - big) / base);
    const int64_t split = i < big ? i % (base + 1) : (i - big) % base;
    const int64_t lo = split * stages / splits;
    const int64_t len = (split + 1) * stages / splits - lo;
    TORCH_CHECK(head < 256 && splits < 16 && lo < 256 && len < 256,
                "the K split plan does not fit its encoding");
    plan[g] = static_cast<uint32_t>(head | split << 8 | splits << 12 |
                                    lo << 16 | len << 24);
  }
}

}  // namespace

void muse_qkvg_gemm(torch::Tensor& out, const torch::Tensor& x,
                    const torch::Tensor& x_scale, const torch::Tensor& w,
                    const torch::Tensor& w_scale, torch::Tensor& workspace,
                    const torch::Tensor& positions,
                    const std::optional<torch::Tensor>& cos_sin_cache,
                    const torch::Tensor& slot_mapping, torch::Tensor& kv_cache,
                    const torch::Tensor& k_scale, const torch::Tensor& v_scale,
                    int64_t num_heads, int64_t num_kv_heads, double eps,
                    const std::vector<int64_t>& config) {
  using vllm::muse_qkvg::HEAD_DIM;
  TORCH_CHECK(config.size() == 5, "config is (MB, SX, SW, WM, WN), got ",
              config.size(), " values");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1),
              "x [M, K] and w [N, K] expected");
  TORCH_CHECK(x.scalar_type() == at::kFloat8_e4m3fn &&
                  w.scalar_type() == at::kFloat8_e4m3fn,
              "x and w must be float8_e4m3fn");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(),
              "x and w must be contiguous");
  const int64_t m = x.size(0), n = w.size(0), k = w.size(1), mb = config[0];
  TORCH_CHECK(0 < m && m <= mb * 16, "M=", m, " exceeds the tile's ", mb * 16,
              " rows");
  TORCH_CHECK(n % HEAD_DIM == 0 && k % 128 == 0 && n * k < (int64_t{1} << 31),
              "unsupported weight shape [", n, ", ", k, "]");
  const int64_t heads = n / HEAD_DIM;
  TORCH_CHECK(8 <= heads && heads <= vllm::muse_qkvg::MAX_TILES &&
                  num_heads > 0 && num_kv_heads > 0 &&
                  num_heads + 2 * num_kv_heads <= heads,
              "unsupported head counts");
  const auto [lmax, skmax] = split_plan(heads, k / 128);
  TORCH_CHECK(x_scale.scalar_type() == at::kFloat && x_scale.is_contiguous() &&
                  x_scale.numel() == m,
              "x_scale must be ", m, " contiguous float32");
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat && w_scale.is_contiguous() &&
                  w_scale.numel() == n,
              "w_scale must be ", n, " contiguous float32");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                  out.size(0) == m && out.size(1) == n,
              "out must be a contiguous [M, N] bfloat16 tensor");
  const int64_t ws_bytes = vllm::muse_qkvg::MAX_TILES * 128 +
                           heads * skmax * mb * (HEAD_DIM / 16) * 1024;
  TORCH_CHECK(workspace.scalar_type() == at::kInt &&
                  workspace.is_contiguous() &&
                  workspace.numel() * 4 >= ws_bytes,
              "workspace must be at least ", ws_bytes / 4, " contiguous int32");
  TORCH_CHECK(positions.scalar_type() == at::kLong &&
                  slot_mapping.scalar_type() == at::kLong &&
                  positions.is_contiguous() && slot_mapping.is_contiguous() &&
                  positions.numel() >= m && slot_mapping.numel() >= m,
              "positions and slot_mapping must be contiguous int64 of M rows");
  if (cos_sin_cache.has_value())
    TORCH_CHECK(cos_sin_cache->scalar_type() == at::kFloat &&
                    cos_sin_cache->is_contiguous() &&
                    cos_sin_cache->dim() == 2 &&
                    cos_sin_cache->size(1) == HEAD_DIM,
                "cos_sin_cache must be a contiguous float32 [P, 64] tensor");
  TORCH_CHECK(kv_cache.dim() == 4 && kv_cache.element_size() == 1 &&
                  kv_cache.size(1) == num_kv_heads &&
                  kv_cache.size(3) == 2 * HEAD_DIM && kv_cache.stride(3) == 1,
              "kv_cache must be an FP8 [blocks, num_kv_heads, block_size, ",
              2 * HEAD_DIM, "] tensor");
  TORCH_CHECK(k_scale.scalar_type() == at::kFloat &&
                  v_scale.scalar_type() == at::kFloat && k_scale.numel() == 1 &&
                  v_scale.numel() == 1,
              "k_scale and v_scale must be single float32 values");

  vllm::muse_qkvg::Args a{};
  a.x = reinterpret_cast<const uint8_t*>(x.data_ptr());
  a.xs = x_scale.data_ptr<float>();
  a.w = reinterpret_cast<const uint8_t*>(w.data_ptr());
  a.ws = w_scale.data_ptr<float>();
  a.y = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.tickets = reinterpret_cast<uint32_t*>(workspace.data_ptr());
  a.part =
      reinterpret_cast<float*>(a.tickets + vllm::muse_qkvg::MAX_TILES * 32);
  a.pos = positions.data_ptr<int64_t>();
  a.cos_sin =
      cos_sin_cache.has_value() ? cos_sin_cache->data_ptr<float>() : nullptr;
  a.slot = slot_mapping.data_ptr<int64_t>();
  a.kv = reinterpret_cast<uint8_t*>(kv_cache.data_ptr());
  a.k_scale = k_scale.data_ptr<float>();
  a.v_scale = v_scale.data_ptr<float>();
  a.kv_block_stride = kv_cache.stride(0);
  a.kv_head_stride = kv_cache.stride(1);
  a.kv_token_stride = kv_cache.stride(2);
  a.block_size = static_cast<int>(kv_cache.size(2));
  a.eps = static_cast<float>(eps);
  a.m = static_cast<int>(m);
  a.n = static_cast<int>(n);
  a.k = static_cast<int>(k);
  a.nq = static_cast<int>(num_heads);
  a.nkv = static_cast<int>(num_kv_heads);
  fill_plan(a.plan, heads, k / 128);

  const at::cuda::OptionalCUDAGuard guard(out.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
#define MUSE_QKVG_LAUNCH(MB, SX, SW, WM, WN, LMAX, SKMAX)                  \
  if (mb == MB && config[1] == SX && config[2] == SW && config[3] == WM && \
      config[4] == WN && lmax == LMAX && skmax == SKMAX) {                 \
    vllm::muse_qkvg::gemm_kernel<MB, SX, SW, WM, WN, LMAX, SKMAX>          \
        <<<WORKGROUPS, 64 * WM * WN, 0, stream>>>(a);                      \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                        \
    return;                                                                \
  }
  MUSE_QKVG_CONFIGS(MUSE_QKVG_LAUNCH)
#undef MUSE_QKVG_LAUNCH
  TORCH_CHECK(false, "no muse_qkvg_gemm kernel for [", n, ", ", k,
              "] with config (", mb, ", ", config[1], ", ", config[2], ", ",
              config[3], ", ", config[4], ")");
}

namespace {

// Workgroup g writes the id of the XCD it runs on to xcc[g] (-1 off gfx950):
// the split-K hand-offs rely on workgroups g and g + 8 sharing an XCD.
__global__ void xcc_ids_kernel(int32_t* xcc) {
  if (threadIdx.x != 0) return;
#if defined(__gfx950__)
  uint32_t id;
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(id));
  xcc[blockIdx.x] = static_cast<int32_t>(id & 0xf);
#else
  xcc[blockIdx.x] = -1;
#endif
}

}  // namespace

void muse_xcc_ids(torch::Tensor& out) {
  TORCH_CHECK(out.scalar_type() == at::kInt && out.is_contiguous() &&
                  out.dim() == 1 && out.numel() > 0,
              "out must be a contiguous 1-D int32 tensor");
  const at::cuda::OptionalCUDAGuard guard(out.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  xcc_ids_kernel<<<out.numel(), 64, 0, stream>>>(out.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
