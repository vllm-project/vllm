// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Ergo's activation-sparse GEMM2 for FlashInfer's TRT-LLM routed MoE (SM100).
//
// FlashInfer's runner, patched with tools/ergo/flashinfer_gemm2_hook.py, reads
// FI_ERGO_GEMM2_HOOK (the hex address of `ergo_gemm2_hook`) on each call. After
// TRT-LLM's GEMM1 it hands the hook GEMM1's MXFP8 output and the routing
// tensors, and the hook runs instead of TRT-LLM's GEMM2 and finalize:
//   tokens <= tmax: sparse_down_fused.cu, GEMM2 and the finalize in one kernel;
//   else:           sparse_down_rows.cu (GEMM2 into FP32 route rows) +
//                   finalize_rows.cu.
// Both write the final BF16 [T, H] routed output to the tensor set by
// `ergo_sparse_down_set_out`. The per-layer constants are registered before
// every call, so the host-side registration is captured into CUDA graphs with
// the launches.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <string>

struct SparseDownFusedArgs {
  const uint8_t *g1, *g1sf;
  const int *ids, *pidx;
  const float* tw;
  int T, topk, local_offset, experts;
  const uint8_t *w8, *wsf;
  const float* nw;
  float eps;
  void* out;
  float* sqp;
  unsigned long long* zc;
  int ctas;
};
cudaError_t sparse_down_fused_launch(const SparseDownFusedArgs& a,
                                     cudaStream_t stream, bool pdl);
int sparse_down_fused_capacity_tokens(int ctas, int topk);

struct SparseDownRowsArgs {
  const uint8_t *g1, *g1sf;
  const int *ids, *pidx;
  int routes, local_offset, experts;
  const uint8_t *w8, *wsf;
  float* rows;
  unsigned long long* zc;
  int ctas;
};
cudaError_t sparse_down_rows_launch(const SparseDownRowsArgs& a,
                                    cudaStream_t stream, bool pdl);

cudaError_t post_expert_finalize_launch(const float* x, const int32_t* ids,
                                        const int32_t* emap,
                                        const int32_t* pidx, const float* tw,
                                        const float* w, float* sq8, void* out,
                                        int T_, int K, int H, float eps,
                                        cudaStream_t stream);

// Must match the struct in the FlashInfer runner patch.
struct ErgoGemm2HookArgs {
  const void* g1;    // GEMM1 output: E4M3 [rows, intermediate]
  const void* g1sf;  // its E8M0 scales (R8c4)
  const int32_t* routing_expert_indexes;
  const int32_t* expanded_idx_to_permuted_idx;
  const void* expert_weights;
  int32_t expert_weights_fp32, num_tokens, top_k, local_expert_offset,
      local_num_experts, intermediate_size, hidden_size, rows;
  void* gemm2_output;
  void* output;
  int32_t do_finalize, enable_pdl;
  cudaStream_t stream;
};

namespace {
constexpr int kK = 4096;  // Ergo's expert intermediate size
constexpr int kN = 8192;  // Ergo's hidden size

struct HookCtx {
  const uint8_t *w8 = nullptr, *wsf = nullptr;
  const float* nw = nullptr;
  float eps = 0.f;
  float* sqp = nullptr;
  int64_t sqp_elems = 0;
  unsigned long long* zc = nullptr;
  int ctas = 0, experts = 0;
  float* rows = nullptr;
  int64_t rows_cap = 0;
  unsigned long long* zc24 = nullptr;
  const int* emap = nullptr;
  int tmax = 1;
  void* out = nullptr;
} g_ctx;
}  // namespace

// Return codes: 0 ok, 1 unsupported call, 2-5 launch failures.
extern "C" int ergo_gemm2_hook(const ErgoGemm2HookArgs* h) {
  const HookCtx& c = g_ctx;
  if (!c.w8 || !c.out || h->intermediate_size != kK || h->hidden_size != kN ||
      h->top_k > 8 || !h->expert_weights_fp32 ||
      h->local_num_experts != c.experts || h->num_tokens > 512 ||
      h->num_tokens > sparse_down_fused_capacity_tokens(c.ctas, h->top_k) ||
      int64_t(h->num_tokens) * h->top_k * (kN / 128) > c.sqp_elems)
    return 1;
  const auto* g1 = static_cast<const uint8_t*>(h->g1);
  const auto* g1sf = static_cast<const uint8_t*>(h->g1sf);
  const int* ids = h->routing_expert_indexes;
  const auto* tw = static_cast<const float*>(h->expert_weights);
  if (h->num_tokens > c.tmax) {
    if (!c.rows || h->rows > c.rows_cap || !c.emap) return 3;
    SparseDownRowsArgs b;
    b.g1 = g1, b.g1sf = g1sf, b.ids = ids,
    b.pidx = h->expanded_idx_to_permuted_idx;
    b.routes = h->num_tokens * h->top_k,
    b.local_offset = h->local_expert_offset;
    b.experts = h->local_num_experts, b.w8 = c.w8, b.wsf = c.wsf,
    b.rows = c.rows;
    b.zc = c.zc24, b.ctas = c.ctas;
    if (sparse_down_rows_launch(b, h->stream, h->enable_pdl != 0) !=
        cudaSuccess)
      return 4;
    return post_expert_finalize_launch(
               c.rows, ids, c.emap, h->expanded_idx_to_permuted_idx, tw, c.nw,
               c.sqp, c.out, h->num_tokens, h->top_k, kN, c.eps,
               h->stream) == cudaSuccess
               ? 0
               : 5;
  }
  SparseDownFusedArgs a;
  a.g1 = g1, a.g1sf = g1sf, a.ids = ids,
  a.pidx = h->expanded_idx_to_permuted_idx;
  a.tw = tw, a.T = h->num_tokens, a.topk = h->top_k;
  a.local_offset = h->local_expert_offset, a.experts = h->local_num_experts;
  a.w8 = c.w8, a.wsf = c.wsf, a.nw = c.nw, a.eps = c.eps, a.out = c.out;
  a.sqp = c.sqp, a.zc = c.zc, a.ctas = c.ctas;
  return sparse_down_fused_launch(a, h->stream, h->enable_pdl != 0) ==
                 cudaSuccess
             ? 0
             : 2;
}

namespace {
unsigned long long* counters(const torch::Tensor& zc) {
  TORCH_CHECK(zc.scalar_type() == at::kLong && zc.numel() == 8 && zc.is_cuda(),
              "counters: int64[8], zeroed once, one per kernel");
  return reinterpret_cast<unsigned long long*>(zc.data_ptr<int64_t>());
}
}  // namespace

// Registers one layer's constants and the shared scratch; returns the hook's
// address in hex for FI_ERGO_GEMM2_HOOK. The tensors must outlive every call.
//   w8   E4M3 W2 [E, K, N] as uint8;  wsf  E8M0 [E * N] (one per column)
//   nw   FP32 post-expert gains [E, N];  sqp FP32 partial sums of squares
//   rows FP32 [cap, N] route rows (cap >= TRT's total_max_padded_tokens)
//   emap int32 [num_experts]: global expert id -> local slot or -1
std::string ergo_sparse_down_register(torch::Tensor w8, torch::Tensor wsf,
                                      torch::Tensor nw, double eps,
                                      torch::Tensor sqp, torch::Tensor zc,
                                      torch::Tensor rows, torch::Tensor zc24,
                                      torch::Tensor emap, int64_t tmax) {
  TORCH_CHECK(w8.scalar_type() == at::kByte && w8.dim() == 3 &&
              w8.size(1) == kK && w8.size(2) == kN && w8.is_contiguous());
  TORCH_CHECK(wsf.scalar_type() == at::kByte &&
              wsf.numel() == w8.size(0) * kN && wsf.is_contiguous());
  TORCH_CHECK(nw.scalar_type() == at::kFloat && nw.dim() == 2 &&
              nw.size(0) >= w8.size(0) && nw.size(1) == kN &&
              nw.is_contiguous());
  TORCH_CHECK(sqp.scalar_type() == at::kFloat && sqp.is_contiguous());
  TORCH_CHECK(rows.scalar_type() == at::kFloat && rows.dim() == 2 &&
              rows.size(1) == kN && rows.is_contiguous());
  TORCH_CHECK(emap.scalar_type() == at::kInt && emap.is_contiguous());
  HookCtx& c = g_ctx;
  c.w8 = w8.data_ptr<uint8_t>(), c.wsf = wsf.data_ptr<uint8_t>();
  c.nw = nw.data_ptr<float>(), c.eps = float(eps);
  c.sqp = sqp.data_ptr<float>(), c.sqp_elems = sqp.numel(), c.zc = counters(zc);
  c.ctas = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  c.experts = int(w8.size(0));
  c.rows = rows.data_ptr<float>(), c.rows_cap = rows.size(0),
  c.zc24 = counters(zc24);
  c.emap = emap.data_ptr<int>(), c.tmax = int(tmax);
  char buf[32];
  snprintf(buf, sizeof(buf), "%llx",
           static_cast<unsigned long long>(
               reinterpret_cast<uintptr_t>(&ergo_gemm2_hook)));
  return buf;
}

// The hook writes the routed output here; an empty tensor disarms it.
void ergo_sparse_down_set_out(torch::Tensor out) {
  TORCH_CHECK(!out.numel() || (out.scalar_type() == at::kBFloat16 &&
                               out.size(-1) == kN && out.is_contiguous()));
  g_ctx.out = out.numel() ? out.data_ptr() : nullptr;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("register", &ergo_sparse_down_register);
  m.def("set_out", &ergo_sparse_down_set_out);
}
