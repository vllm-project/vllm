// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Split merge and host entry points of the CUDA Octave decode
// (counterpart of reduce_kernel / octave_decode in
// csrc/attention/octave_attn.cu). Stage 1 is the tensor-core kernel in
// decode_mma.cu: one block per (query group, KV head, split) writes the
// unnormalised partial output of its split plus its softmax max and sum to
// mid_o. Stage 2 here: grid (num_q, num_q_heads), block 256 = one thread per
// dim; merges the splits with a stable max/sum, applies the inverse V rotation
// and, for Qwen4Exp QSA, the output gate. Scalar loads in the merge (the mid_o
// row of D + 2 floats is not 16-byte aligned); rows without any token are
// written as exact 0.

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "../../torch_utils.h"
#include "format.cuh"
#include "warp.cuh"

namespace octave {

constexpr int MAX_SPLITS = 1024;

template <typename T>
__device__ __forceinline__ T from_f(float x);
template <>
__device__ __forceinline__ float from_f<float>(float x) {
  return x;
}
template <>
__device__ __forceinline__ half from_f<half>(float x) {
  return __float2half_rn(x);
}
template <>
__device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float x) {
  return __float2bfloat16_rn(x);
}

// Stage 2: merge splits (weights exp2(m_s - max m)), divide by the merged
// sum, rotate V back (WHT over 256 dims, then signs). Rows without any token
// (all splits empty) are written as exact 0. gate != nullptr: the
// output is multiplied by sigmoid(gate) in fp32 before the one rounding (the
// Qwen4 QSA output gate, fused here instead of four elementwise launches).
template <typename OutT>
__global__ void __launch_bounds__(256)
    reduce_kernel(const float* __restrict__ mid_o, OutT* __restrict__ out,
                  const int* __restrict__ v_signs, int num_splits, int64_t smo,
                  int64_t smh, int64_t sms, int64_t so0, int64_t so1,
                  int64_t so2, const OutT* __restrict__ gate, int64_t sg0,
                  int64_t sg1, int64_t sg2) {
  __shared__ float sw[MAX_SPLITS], swm[8], swl[8];
  __shared__ float x[D];
  const int qi = blockIdx.x, hi = blockIdx.y;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const float* base = mid_o + qi * smo + hi * smh;

  float ms[MAX_SPLITS / 256], ls[MAX_SPLITS / 256];
  float m = -INFINITY;
#pragma unroll
  for (int k = 0; k < MAX_SPLITS / 256; ++k) {
    const int s = tid + 256 * k;
    ms[k] = s < num_splits ? base[s * sms + D] : -INFINITY;
    ls[k] = s < num_splits ? base[s * sms + D + 1] : 0.f;
    m = fmaxf(m, ms[k]);
  }
  m = xor_max<16>(m);
  if (lane == 0) swm[w] = m;
  __syncthreads();
  float mg = swm[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) mg = fmaxf(mg, swm[i]);
  float l = 0.f;
#pragma unroll
  for (int k = 0; k < MAX_SPLITS / 256; ++k) {
    const float a = ms[k] == -INFINITY ? 0.f : exp2f(ms[k] - mg);
    sw[tid + 256 * k] = a;
    l += ls[k] * a;
  }
  l = xor_sum<16>(l);
  if (lane == 0) swl[w] = l;
  __syncthreads();
  float lg = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) lg += swl[i];

  float acc = 0.f;
  for (int s = 0; s < num_splits; ++s) {
    const float a = sw[s];
    if (a != 0.f) acc += base[s * sms + tid] * a;
  }
  x[tid] = acc;
  __syncthreads();
  for (int hh = 1; hh < D; hh <<= 1) {
    float a = 0.f, b = 0.f;
    const bool lo = (tid & hh) == 0;
    if (lo) {
      a = x[tid];
      b = x[tid + hh];
    }
    __syncthreads();
    if (lo) {
      x[tid] = a + b;
      x[tid + hh] = a - b;
    }
    __syncthreads();
  }
  float r =
      lg > 0.f ? x[tid] * 0.0625f * sign_of(v_signs, tid) * (1.0f / lg) : 0.f;
  if (gate != nullptr && lg > 0.f) {
    const float gv = to_f<OutT>(gate[qi * sg0 + hi * sg1 + tid * sg2]);
    r *= 1.0f / (1.0f + __expf(-gv));
  }
  out[qi * so0 + hi * so1 + tid * so2] = from_f<OutT>(r);
}

}  // namespace octave

using namespace octave;

int64_t octave_slot_bytes(int64_t fmt);
bool octave_decode_mma(const void* q, int qdtype, const uint8_t* cache,
                       const int* bt, const int* q_to_req, const int* q_to_klen,
                       float* mid_o, const int* k_signs, float sl2,
                       int block_size, int max_blocks, int64_t sbt,
                       int num_reqs, int nphys, int ns, int num_q, int qg,
                       int aligned4, int hkv, int g, int fmt, const int64_t* st,
                       const int* sel_ids, int64_t sel_stride,
                       const int* sel_pos, int sel_pstr, int sel_topk,
                       int sel_cr, int tq, int* ws_b, uint32_t* ws_m, int* ws_s,
                       cudaStream_t stream);
int octave_qsa_tile(int g, int qg, int num_q, int hkv, int ns, int topk);

// Shared body of octave_decode and octave_decode_sparse. sel_ids == nullptr:
// dense (columns = the request's first q_to_klen tokens); else the sparse QSA
// selection of decode_mma.cu.
static void decode_body(
    torch::stable::Tensor& out, const torch::stable::Tensor& query,
    const torch::stable::Tensor& cache,
    const torch::stable::Tensor& block_table,
    const torch::stable::Tensor& q_to_req,
    const torch::stable::Tensor& q_to_klen, torch::stable::Tensor& mid_o,
    const torch::stable::Tensor& k_signs, const torch::stable::Tensor& v_signs,
    double sm_scale, int64_t num_kv_splits, int64_t fmt, int64_t query_group,
    const int* sel_ids, int64_t sel_stride, const int* sel_pos, int sel_pstr,
    int sel_topk, int sel_cr, const torch::stable::Tensor* gate = nullptr) {
  const int64_t slot = octave_slot_bytes(fmt);
  STD_TORCH_CHECK(cache.scalar_type() == torch::headeronly::ScalarType::Byte &&
                      cache.dim() == 4 && cache.size(3) == slot &&
                      cache.stride(3) == 1,
                  "octave_decode: cache must be uint8 [blocks, kv_heads, "
                  "block_size, ",
                  slot, "] with contiguous slots");
  STD_TORCH_CHECK(query.dim() == 3 && query.size(2) == D,
                  "octave_decode: query must be [num_q, q_heads, ", D, "]");
  STD_TORCH_CHECK(
      query.scalar_type() == torch::headeronly::ScalarType::Half ||
          query.scalar_type() == torch::headeronly::ScalarType::BFloat16 ||
          query.scalar_type() == torch::headeronly::ScalarType::Float,
      "octave_decode: query dtype must be fp16, bf16 or fp32");
  STD_TORCH_CHECK(
      out.sizes() == query.sizes() && out.scalar_type() == query.scalar_type(),
      "octave_decode: out must match query in shape and dtype");
  const int64_t num_q = query.size(0), hq = query.size(1), hkv = cache.size(1);
  STD_TORCH_CHECK(hkv > 0 && hkv <= 65535 && hq % hkv == 0,
                  "octave_decode: q_heads must be a multiple of kv_heads");
  STD_TORCH_CHECK(
      block_table.scalar_type() == torch::headeronly::ScalarType::Int &&
          block_table.dim() == 2 && block_table.stride(1) == 1,
      "octave_decode: block_table must be int32 [reqs, max_blocks]");
  for (const auto* t : {&q_to_req, &q_to_klen})
    STD_TORCH_CHECK(
        t->scalar_type() == torch::headeronly::ScalarType::Int &&
            t->dim() == 1 && t->is_contiguous() && t->size(0) == num_q,
        "octave_decode: q_to_req/q_to_klen must be contiguous int32 "
        "[num_q]");
  STD_TORCH_CHECK(query_group >= 1 && query_group <= 64,
                  "octave_decode: query_group must be in [1, 64]");
  STD_TORCH_CHECK(num_kv_splits >= 1 && num_kv_splits <= MAX_SPLITS,
                  "octave_decode: num_kv_splits must be in [1, ", MAX_SPLITS,
                  "]");
  STD_TORCH_CHECK(mid_o.scalar_type() == torch::headeronly::ScalarType::Float &&
                      mid_o.dim() == 4 && mid_o.size(0) >= num_q &&
                      mid_o.size(1) >= hq && mid_o.size(2) >= num_kv_splits &&
                      mid_o.size(3) >= D + 2 && mid_o.stride(3) == 1,
                  "octave_decode: mid_o must be fp32 [>=num_q, >=q_heads, "
                  ">=splits, >=",
                  D + 2, "] with contiguous last dim");
  STD_TORCH_CHECK(
      k_signs.scalar_type() == torch::headeronly::ScalarType::Int &&
          v_signs.scalar_type() == torch::headeronly::ScalarType::Int &&
          k_signs.numel() == D / 32 && v_signs.numel() == D / 32 &&
          k_signs.is_contiguous() && v_signs.is_contiguous(),
      "octave_decode: signs must be contiguous int32 [", D / 32, "]");
  for (const torch::stable::Tensor* t :
       std::initializer_list<const torch::stable::Tensor*>{
           &out, &query, &cache, &block_table, &q_to_req, &q_to_klen, &mid_o,
           &k_signs, &v_signs})
    STD_TORCH_CHECK(
        t->is_cuda() && t->device() == query.device(),
        "octave_decode: all tensors must be on the same CUDA device");
  STD_TORCH_CHECK(
      cache.size(2) > 0 && block_table.size(1) > 0 &&
          (int64_t)block_table.size(1) * cache.size(2) < (1LL << 31),
      "octave_decode: block_size * max_blocks out of range");
  if (num_q == 0) return;
  const int g = (int)(hq / hkv);
  const int ns = (int)num_kv_splits;
  const float sl2 = (float)(sm_scale * 1.4426950408889634);
  const torch::stable::accelerator::DeviceGuard guard(query.get_device_index());
  auto stream = get_current_cuda_stream();
  const int64_t st[9] = {query.stride(0), query.stride(1), query.stride(2),
                         cache.stride(0), cache.stride(1), cache.stride(2),
                         mid_o.stride(0), mid_o.stride(1), mid_o.stride(2)};
  const int aligned4 =
      (reinterpret_cast<uintptr_t>(cache.data_ptr()) % 4 == 0) &&
      cache.stride(0) % 4 == 0 && cache.stride(1) % 4 == 0 &&
      cache.stride(2) % 4 == 0;
  const int qdt =
      query.scalar_type() == torch::headeronly::ScalarType::Half       ? 0
      : query.scalar_type() == torch::headeronly::ScalarType::BFloat16 ? 1
                                                                       : 2;
  // prefill-sized sparse launches take the tile kernel (two
  // query tokens per block over the union of their selections); workspace
  // for the union entries from the caching allocator.
  const int tq = sel_ids != nullptr
                     ? octave_qsa_tile(g, (int)query_group, (int)num_q,
                                       (int)hkv, ns, sel_topk)
                     : 0;
  torch::stable::Tensor ws;
  int *ws_b = nullptr, *ws_s = nullptr;
  uint32_t* ws_m = nullptr;
  if (tq > 0) {
    const int64_t tiles = (num_q + tq - 1) / tq, ecap = tq * (sel_topk + 1);
    ws = torch::stable::new_empty(query, {tiles * (2 * ecap + 2 * tq)},
                                  torch::headeronly::ScalarType::Int);
    ws_b = ws.mutable_data_ptr<int>();
    ws_m = reinterpret_cast<uint32_t*>(ws_b + tiles * ecap);
    ws_s = ws_b + 2 * tiles * ecap;
  }
  const bool ok = octave_decode_mma(
      query.data_ptr(), qdt, (const uint8_t*)cache.data_ptr(),
      block_table.const_data_ptr<int>(), q_to_req.const_data_ptr<int>(),
      q_to_klen.const_data_ptr<int>(), mid_o.mutable_data_ptr<float>(),
      k_signs.const_data_ptr<int>(), sl2, cache.size(2), block_table.size(1),
      block_table.stride(0), block_table.size(0), cache.size(0), ns, (int)num_q,
      (int)query_group, aligned4, (int)hkv, g, (int)fmt, st, sel_ids,
      sel_stride, sel_pos, sel_pstr, sel_topk, sel_cr, tq, ws_b, ws_m, ws_s,
      stream);
  STD_TORCH_CHECK(ok, "octave_decode: unsupported GQA group ", g);
  STD_CUDA_KERNEL_LAUNCH_CHECK();

  dim3 grid(num_q, hq);
  if (gate != nullptr)
    STD_TORCH_CHECK(
        gate->dim() == 3 && gate->size(0) == num_q && gate->size(1) == hq &&
            gate->size(2) == D && gate->scalar_type() == out.scalar_type() &&
            gate->is_cuda() && gate->device() == query.device(),
        "octave_decode_sparse: output_gate must match out in shape, "
        "dtype and device");
#define OCT_RED(T)                                                         \
  reduce_kernel<T><<<grid, 256, 0, stream>>>(                              \
      mid_o.mutable_data_ptr<float>(), (T*)out.data_ptr(),                 \
      v_signs.const_data_ptr<int>(), ns, mid_o.stride(0), mid_o.stride(1), \
      mid_o.stride(2), out.stride(0), out.stride(1), out.stride(2),        \
      gate != nullptr ? (const T*)gate->data_ptr() : nullptr,              \
      gate != nullptr ? gate->stride(0) : 0,                               \
      gate != nullptr ? gate->stride(1) : 0,                               \
      gate != nullptr ? gate->stride(2) : 0)
  if (out.scalar_type() == torch::headeronly::ScalarType::BFloat16)
    OCT_RED(__nv_bfloat16);
  else if (out.scalar_type() == torch::headeronly::ScalarType::Half)
    OCT_RED(half);
  else
    OCT_RED(float);
#undef OCT_RED
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

void octave_decode(torch::stable::Tensor out, torch::stable::Tensor query,
                   torch::stable::Tensor cache,
                   torch::stable::Tensor block_table,
                   torch::stable::Tensor q_to_req,
                   torch::stable::Tensor q_to_klen, torch::stable::Tensor mid_o,
                   torch::stable::Tensor k_signs, torch::stable::Tensor v_signs,
                   double sm_scale, int64_t num_kv_splits, int64_t fmt,
                   int64_t query_group) {
  decode_body(out, query, cache, block_table, q_to_req, q_to_klen, mid_o,
              k_signs, v_signs, sm_scale, num_kv_splits, fmt, query_group,
              nullptr, 0, nullptr, 1, 0, 1);
}

// Sparse QSA decode/verify: query token i attends to the columns of
// vLLM's qsa_selected_tokens for (block_ids[i], positions[i]) in the block
// table row token_to_req[i]; gathered inside the kernel.
void octave_decode_sparse(
    torch::stable::Tensor out, torch::stable::Tensor query,
    torch::stable::Tensor cache, torch::stable::Tensor block_ids,
    torch::stable::Tensor positions, torch::stable::Tensor token_to_req,
    torch::stable::Tensor block_table, torch::stable::Tensor mid_o,
    torch::stable::Tensor k_signs, torch::stable::Tensor v_signs,
    double sm_scale, int64_t num_kv_splits, int64_t fmt, int64_t compress_ratio,
    int64_t query_group,
    const std::optional<torch::stable::Tensor>& output_gate) {
  const int64_t num_q = query.dim() == 3 ? query.size(0) : -1;
  STD_TORCH_CHECK(
      block_ids.scalar_type() == torch::headeronly::ScalarType::Int &&
          block_ids.dim() == 2 && block_ids.size(0) == num_q &&
          block_ids.size(1) >= 1 && block_ids.stride(1) == 1 &&
          block_ids.is_cuda() && block_ids.device() == query.device(),
      "octave_decode_sparse: block_ids must be int32 [num_q, topk] "
      "with contiguous rows on the query device");
  STD_TORCH_CHECK(
      (positions.scalar_type() == torch::headeronly::ScalarType::Int ||
       positions.scalar_type() == torch::headeronly::ScalarType::Long) &&
          positions.dim() == 1 && positions.is_contiguous() &&
          positions.size(0) == num_q && positions.is_cuda() &&
          positions.device() == query.device(),
      "octave_decode_sparse: positions must be contiguous int32/int64 "
      "[num_q] on the query device");
  STD_TORCH_CHECK(compress_ratio >= 1 && compress_ratio <= 64,
                  "octave_decode_sparse: compress_ratio must be in [1, 64]");
  STD_TORCH_CHECK(
      block_ids.size(1) * compress_ratio + compress_ratio < (1LL << 30),
      "octave_decode_sparse: selection width out of range");
  STD_TORCH_CHECK(query_group >= 1,
                  "octave_decode_sparse: query_group must be >= 1");
  decode_body(
      out, query, cache, block_table, token_to_req, token_to_req, mid_o,
      k_signs, v_signs, sm_scale, num_kv_splits, fmt, query_group,
      block_ids.const_data_ptr<int>(), block_ids.stride(0),
      static_cast<const int*>(positions.data_ptr()),
      positions.scalar_type() == torch::headeronly::ScalarType::Long ? 2 : 1,
      (int)block_ids.size(1), (int)compress_ratio,
      output_gate.has_value() ? &output_gate.value() : nullptr);
}
