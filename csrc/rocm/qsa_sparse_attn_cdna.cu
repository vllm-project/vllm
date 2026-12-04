// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Qwen4Exp QSA sparse paged GQA attention on CDNA3 (gfx942) MFMA, for
// prefill-sized row counts. Same contract as
// _qsa_sparse_paged_gqa_splitk_kernel: out[r, h] is the softmax(q k^T /
// sqrt(D)) v over the tokens indices[r, :] of row r's request (negative or
// out-of-table indices are skipped; a row with none gets zeros). Indices must
// be unique within a row, as top-k selections are.
//
// A block takes a pair of consecutive rows and one KV head (group of 8 query
// heads): the pair's 16 heads fill the MFMA N dimension, and neighbouring
// query rows select mostly the same tokens, so the block walks the union of
// the two selections once, masking each token to the rows that chose it. The
// selections are the indexer's output, compress-ratio blocks plus the
// causal tail of the open block, so membership is a hash lookup of the block
// in LDS. A pair whose lists do not have that shape, or whose rows belong to
// different requests, walks the two lists back to back instead.
//
// The four waves split the union into contiguous quarters, merged through
// LDS at the end. Per 16-token tile a wave computes S^T = K Q^T with 16x16x16
// MFMAs (M = token, N = head, K = head dim), which leaves every lane holding
// the four tokens 4 g .. 4 g + 3 (g = lane / 16) of one head: exactly the A
// operand of O = P V. V is loaded straight into B operands: lane (n, g) reads
// 16 bytes of each of its four tokens at dims 8 (n + 16 c) .. + 7, so output
// n-tile (c, e) holds dim 8 (n + 16 c) + e and no LDS transpose is needed.

#include <cstdint>

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#if defined(__HIPCC__) && defined(__gfx942__)
  #define __HIP__CDNA3__
#endif

namespace vllm {
namespace qsa_sparse_cdna {

constexpr int kHeadDim = 256;
constexpr int kGroup = 8;  // query heads per KV head; a pair fills N = 16
constexpr int kWaves = 4;
constexpr int kThreads = kWaves * 64;
constexpr int kTile = 16;        // tokens per wave iteration
constexpr int kMaxTopk = 2304;   // per row
constexpr int kTable = 1024;     // hash slots per row
constexpr int kMaxGroups = 640;  // compress-ratio groups per row
constexpr int kOffsetBits = 29;  // union entry: cache token | row flags
constexpr int kOffsetMask = (1 << kOffsetBits) - 1;

#if defined(__HIP__CDNA3__) || !defined(__HIP_DEVICE_COMPILE__)

using v4f16 = _Float16 __attribute__((ext_vector_type(4)));
using v4f32 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v4f16 as_v4f16(uint32_t lo, uint32_t hi) {
  union {
    uint2 u;
    v4f16 v;
  } x;
  x.u = make_uint2(lo, hi);
  return x.v;
}

// Halves e of four packed rows, as one v4f16.
__device__ __forceinline__ v4f16 gather_half(const uint4 (&r)[4], int e) {
  auto word = [&](int i) {
    const uint4 v = r[i];
    const uint32_t w = (e >> 1) == 0   ? v.x
                       : (e >> 1) == 1 ? v.y
                       : (e >> 1) == 2 ? v.z
                                       : v.w;
    return (e & 1) ? (w >> 16) : (w & 0xFFFF);
  };
  return as_v4f16(word(0) | (word(1) << 16), word(2) | (word(3) << 16));
}

__device__ __forceinline__ uint32_t block_hash(int key) {
  return ((uint32_t)key * 2654435761u) >> 22;  // 10 bits = kTable
}

__global__ void __launch_bounds__(kThreads, 2)
    sparse_attn_kernel(const half* __restrict__ q,
                       const half* __restrict__ k_cache,
                       const half* __restrict__ v_cache,
                       const int32_t* __restrict__ indices,
                       const int32_t* __restrict__ block_table,
                       const int32_t* __restrict__ token_to_req,
                       half* __restrict__ out, int64_t stride_q_row,
                       int64_t stride_q_head, int64_t stride_token,
                       int64_t stride_head, int64_t stride_indices_row,
                       int64_t stride_table_req, int64_t stride_out_row,
                       int64_t stride_out_head, int num_rows,
                       int tokens_per_block, int topk, int compress_ratio,
                       int page_size, int table_width, int num_pages,
                       int num_requests, float scale_log2) {
  constexpr int QP = kHeadDim + 4;  // padded LDS row of Q
  static_assert(kTable == 1 << 10);
  const int t = threadIdx.x;
  const int wave = t >> 6;
  const int lane = t & 63;
  const int n = lane & 15;
  const int g = lane >> 4;
  const int kv_head = blockIdx.y;
  const int row_a = 2 * blockIdx.x;
  const bool has_b = row_a + 1 < num_rows;

  // Hash tables, then Q.
  __shared__ __attribute__((aligned(16))) char s_raw1[
      sizeof(int32_t) * 2 * kTable > sizeof(half) * 2 * kGroup * QP
          ? sizeof(int32_t) * 2 * kTable
          : sizeof(half) * 2 * kGroup * QP];
  // Union entries, then the merge partial.
  __shared__ __attribute__((aligned(16))) char s_raw2[
      sizeof(int32_t) * 2 * kMaxTopk > sizeof(float) * 2 * kGroup * kHeadDim
          ? sizeof(int32_t) * 2 * kMaxTopk
          : sizeof(float) * 2 * kGroup * kHeadDim];
  int32_t* s_tab = reinterpret_cast<int32_t*>(s_raw1);
  half* s_q = reinterpret_cast<half*>(s_raw1);
  int32_t* s_ent = reinterpret_cast<int32_t*>(s_raw2);
  auto s_o = reinterpret_cast<float(*)[kHeadDim]>(s_raw2);
  __shared__ float s_m[kWaves][2 * kGroup], s_l[kWaves][2 * kGroup];
  __shared__ int s_scan[kWaves];
  __shared__ int s_bad;

  const int req_a = token_to_req[row_a];
  const int req_b = has_b ? token_to_req[row_a + 1] : -1;
  const bool ok_a = req_a >= 0 && req_a < num_requests;
  const bool ok_b = has_b && req_b >= 0 && req_b < num_requests;
  const int32_t* idx_a = indices + (int64_t)row_a * stride_indices_row;
  const int32_t* idx_b = idx_a + stride_indices_row;

  for (int i = t; i < 2 * kTable; i += kThreads) s_tab[i] = -1;
  if (t == 0) s_bad = 0;
  __syncthreads();

  // Each row's selection as hashed compress-ratio blocks, valued by how many
  // leading tokens of the block it holds (all of them, or the causal tail).
  bool share = ok_a && ok_b && req_a == req_b;
  const int num_groups = (topk + compress_ratio - 1) / compress_ratio;
  if (share) {
    for (int x = t; x < 2 * num_groups; x += kThreads) {
      const int which = x >= num_groups;
      const int grp = x - which * num_groups;
      const int32_t* list = which ? idx_b : idx_a;
      int first = -1, held = 0;
      bool ok = true, ended = false;
      for (int j = 0; j < compress_ratio; ++j) {
        const int slot = grp * compress_ratio + j;
        const int tok = slot < topk ? list[slot] : -1;
        if (j == 0) {
          first = tok;
          ok = tok < 0 || tok % compress_ratio == 0;
          held = tok >= 0;
          ended = tok < 0;
        } else if (tok < 0) {
          ended = true;
        } else if (ended || tok != first + j) {
          ok = false;
        } else {
          ++held;
        }
      }
      if (ok && held) {
        const int key = first / compress_ratio;
        int32_t* tab = s_tab + which * kTable;
        for (uint32_t h = block_hash(key);; h = (h + 1) & (kTable - 1)) {
          const int prev = atomicCAS(&tab[h], -1, (key << 3) | held);
          if (prev == -1) break;
          if ((prev >> 3) == key) {  // a block listed twice
            ok = false;
            break;
          }
        }
      }
      if (!ok) s_bad = 1;
    }
    __syncthreads();
    share = !s_bad;
  }

  auto holds = [&](int which, int tok) {
    const int key = tok / compress_ratio;
    const int32_t* tab = s_tab + which * kTable;
    for (uint32_t h = block_hash(key);; h = (h + 1) & (kTable - 1)) {
      const int v = tab[h];
      if (v == -1) return false;
      if ((v >> 3) == key) return tok - key * compress_ratio < (v & 7);
    }
  };
  // Candidate c < topk is slot c of row A, then slot c - topk of row B. A
  // kept candidate becomes the entry cache_token | in_a << 29 | in_b << 30.
  auto entry = [&](int c) {
    const int which = c >= topk;
    const int slot = c - which * topk;
    const bool ok = which ? ok_b : ok_a;
    const int req = which ? req_b : req_a;
    const int tok = ok ? (which ? idx_b : idx_a)[slot] : -1;
    if (tok < 0) return -1;
    const int lp = tok / page_size;
    const int pp = lp < table_width
                       ? block_table[(int64_t)req * stride_table_req + lp]
                       : -1;
    if (pp < 0 || pp >= num_pages) return -1;
    const int off = pp * tokens_per_block + (tok - lp * page_size);
    if (!which)
      return off | (1 << kOffsetBits) |
             ((share && holds(1, tok)) ? 1 << (kOffsetBits + 1) : 0);
    if (share && holds(0, tok)) return -1;
    return off | (1 << (kOffsetBits + 1));
  };

  // Deterministic compaction: each thread owns a contiguous candidate run.
  const int candidates = (has_b ? 2 : 1) * topk;
  const int per_thread = (candidates + kThreads - 1) / kThreads;
  const int c_begin = min(t * per_thread, candidates);
  const int c_end = min(c_begin + per_thread, candidates);
  int kept = 0;
  for (int c = c_begin; c < c_end; ++c) kept += entry(c) >= 0;
  int incl = kept;
  #pragma unroll
  for (int d = 1; d < 64; d <<= 1) {
    const int v = __shfl_up(incl, d);
    if (lane >= d) incl += v;
  }
  if (lane == 63) s_scan[wave] = incl;
  __syncthreads();
  int base = incl - kept;
  for (int w = 0; w < wave; ++w) base += s_scan[w];
  const int union_size = s_scan[0] + s_scan[1] + s_scan[2] + s_scan[3];
  for (int c = c_begin; c < c_end; ++c) {
    const int e = entry(c);
    if (e >= 0) s_ent[base++] = e;
  }
  __syncthreads();  // the tables are dead: stage Q over them

  // N = 16: heads 0..7 are row A's group, 8..15 row B's.
  for (int x = t; x < 2 * kGroup * kHeadDim / 8; x += kThreads) {
    const int h = x / (kHeadDim / 8);
    const int d = 8 * (x % (kHeadDim / 8));
    const int r = row_a + (h >= kGroup);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (r < num_rows)
      v = *reinterpret_cast<const uint4*>(
          q + (int64_t)r * stride_q_row +
          (int64_t)(kv_head * kGroup + (h & (kGroup - 1))) * stride_q_head + d);
    uint2* p = reinterpret_cast<uint2*>(&s_q[h * QP + d]);
    p[0] = make_uint2(v.x, v.y);
    p[1] = make_uint2(v.z, v.w);
  }
  __syncthreads();

  // K and V share strides (checked on the host).
  const half* k_base = k_cache + (int64_t)kv_head * stride_head;
  const half* v_base = v_cache + (int64_t)kv_head * stride_head;
  const int num_tiles = (union_size + kTile - 1) / kTile;
  const int tile_begin = wave * num_tiles / kWaves;
  const int tile_end = (wave + 1) * num_tiles / kWaves;
  const int my_flag = 1 << (kOffsetBits + (n >= kGroup));

  v4f32 acc_o[16];
  #pragma unroll
  for (int j = 0; j < 16; ++j) acc_o[j] = v4f32{0, 0, 0, 0};
  float m_run = -1.0e20f;
  float l_run = 0.0f;

  // K: lane (token n, g) reads the 16-byte chunks 4 i + g, i < 8, so one
  // load instruction covers 64 contiguous bytes of each token. It is
  // prefetched a tile ahead; V, needed later in the tile, is not.
  auto load_k = [&](int slot0, uint4 (&kr)[8]) {
    const bool ok = slot0 + n < union_size;
    const int off = ok ? s_ent[slot0 + n] & kOffsetMask : 0;
    const uint4* kp =
        reinterpret_cast<const uint4*>(k_base + (int64_t)off * stride_token) +
        g;
  #pragma unroll
    for (int i = 0; i < 8; ++i)
      kr[i] = ok ? kp[4 * i] : make_uint4(0, 0, 0, 0);
  };
  uint4 kr[8];
  load_k(tile_begin * kTile, kr);
  for (int tile = tile_begin; tile < tile_end; ++tile) {
    const int slot0 = tile * kTile;
    // V: lane (n, g) reads tokens 4 g + i at dims 8 (n + 16 c) .. + 7.
    uint4 vr[2][4];
    bool valid[4];
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const bool ok = slot0 + 4 * g + i < union_size;
      const int e = ok ? s_ent[slot0 + 4 * g + i] : 0;
      valid[i] = e & my_flag;
      const half* vp =
          v_base + (int64_t)(e & kOffsetMask) * stride_token + 8 * n;
  #pragma unroll
      for (int c = 0; c < 2; ++c)
        vr[c][i] = ok ? *reinterpret_cast<const uint4*>(vp + 128 * c)
                      : make_uint4(0, 0, 0, 0);
    }

    uint4 kn[8];
    if (tile + 1 < tile_end) load_k(slot0 + kTile, kn);

    // Q as the B operand, matching the K chunks: lane (head n, g), step s
    // holds dims 8 (4 (s / 2) + g) + 4 (s % 2) .. + 3.
    v4f32 acc_s = v4f32{0, 0, 0, 0};
  #pragma unroll
    for (int s = 0; s < 16; ++s) {
      const uint4 w = kr[s >> 1];
      const v4f16 kf = (s & 1) ? as_v4f16(w.z, w.w) : as_v4f16(w.x, w.y);
      const v4f16 qf = *reinterpret_cast<const v4f16*>(
          &s_q[n * QP + 8 * (4 * (s >> 1) + g) + 4 * (s & 1)]);
      acc_s = __builtin_amdgcn_mfma_f32_16x16x16f16(kf, qf, acc_s, 0, 0, 0);
    }

    // Lane (g, n) holds tokens 4 g + i of head n, masked to n's row.
    float sc[4];
    float mx = -1.0e20f;
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      sc[i] = valid[i] ? acc_s[i] * scale_log2 : -1.0e20f;
      mx = fmaxf(mx, sc[i]);
    }
    mx = fmaxf(mx, __shfl_xor(mx, 16));
    mx = fmaxf(mx, __shfl_xor(mx, 32));
    const float m_new = fmaxf(m_run, mx);
    const float alpha = exp2f(m_run - m_new);
    float p[4];
    float psum = 0.0f;
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      p[i] = valid[i] ? exp2f(sc[i] - m_new) : 0.0f;
      psum += p[i];
    }
    l_run = l_run * alpha + psum;
    m_run = m_new;
    const v4f16 pf = v4f16{(_Float16)p[0], (_Float16)p[1], (_Float16)p[2],
                           (_Float16)p[3]};

    // acc_o lane (g, n) holds heads 4 g + i; their alphas live in lanes
    // 4 g + i.
    float a_o[4];
  #pragma unroll
    for (int i = 0; i < 4; ++i) a_o[i] = __shfl(alpha, 4 * g + i);
  #pragma unroll
    for (int c = 0; c < 2; ++c)
  #pragma unroll
      for (int e = 0; e < 8; ++e) {
        v4f32 o = acc_o[8 * c + e];
  #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= a_o[i];
        acc_o[8 * c + e] = __builtin_amdgcn_mfma_f32_16x16x16f16(
            pf, gather_half(vr[c], e), o, 0, 0, 0);
      }
  #pragma unroll
    for (int i = 0; i < 8; ++i) kr[i] = kn[i];
  }

  // Merge the four waves into wave 0 through one LDS partial: 3 into 1,
  // 2 into 0, then 1 into 0. Partials are unnormalized, so a merge only
  // rescales both sides by exp2(m - max).
  l_run += __shfl_xor(l_run, 16);
  l_run += __shfl_xor(l_run, 32);
  if (g == 0) {
    s_m[wave][n] = m_run;
    s_l[wave][n] = l_run;
  }
  __syncthreads();  // s_ent is reused for the partial
  auto store_partial = [&]() {
  #pragma unroll
    for (int i = 0; i < 4; ++i)
  #pragma unroll
      for (int c = 0; c < 2; ++c)
  #pragma unroll
        for (int e = 0; e < 8; ++e)
          s_o[4 * g + i][8 * (n + 16 * c) + e] = acc_o[8 * c + e][i];
  };
  auto merge_partial = [&](int self, int other) {
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int h = 4 * g + i;
      const float m = fmaxf(s_m[self][h], s_m[other][h]);
      const float ws = exp2f(s_m[self][h] - m);
      const float wo = exp2f(s_m[other][h] - m);
  #pragma unroll
      for (int c = 0; c < 2; ++c)
  #pragma unroll
        for (int e = 0; e < 8; ++e)
          acc_o[8 * c + e][i] = acc_o[8 * c + e][i] * ws +
                                s_o[h][8 * (n + 16 * c) + e] * wo;
    }
    if (g == 0) {  // after every lane read s_m[self]
      const float m = fmaxf(s_m[self][n], s_m[other][n]);
      s_l[self][n] = s_l[self][n] * exp2f(s_m[self][n] - m) +
                     s_l[other][n] * exp2f(s_m[other][n] - m);
      s_m[self][n] = m;
    }
  };
  if (wave == 3) store_partial();
  __syncthreads();
  if (wave == 1) merge_partial(1, 3);
  __syncthreads();
  if (wave == 2) store_partial();
  __syncthreads();
  if (wave == 0) merge_partial(0, 2);
  __syncthreads();
  if (wave == 1) store_partial();
  __syncthreads();
  if (wave == 0) {
    merge_partial(0, 1);
  #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float l = s_l[0][4 * g + i];
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  #pragma unroll
      for (int j = 0; j < 16; ++j) acc_o[j][i] *= inv;
    }
  }
  __syncthreads();  // wave 1's partial is consumed
  if (wave == 0) store_partial();
  __syncthreads();
  for (int x = t; x < 2 * kGroup * kHeadDim / 2; x += kThreads) {
    const int h = x / (kHeadDim / 2);
    const int d = 2 * (x % (kHeadDim / 2));
    const int r = row_a + (h >= kGroup);
    if (r < num_rows)
      *reinterpret_cast<__half2*>(
          out + (int64_t)r * stride_out_row +
          (int64_t)(kv_head * kGroup + (h & (kGroup - 1))) * stride_out_head +
          d) = __floats2half2_rn(s_o[h][d], s_o[h][d + 1]);
  }
}

#else  // non-CDNA3: empty stub for symbol parity

__global__ void sparse_attn_kernel(const half*, const half*, const half*,
                                   const int32_t*, const int32_t*,
                                   const int32_t*, half*, int64_t, int64_t,
                                   int64_t, int64_t, int64_t, int64_t, int64_t,
                                   int64_t, int, int, int, int, int, int, int,
                                   int, float) {}

#endif  // __HIP__CDNA3__ || !__HIP_DEVICE_COMPILE__

}  // namespace qsa_sparse_cdna
}  // namespace vllm

// q / out [rows, 8 * kv_heads, 256] half; k_cache / v_cache [pages,
// page_size, kv_heads, 256] half with equal strides; indices [rows, topk],
// block_table [requests, width] and token_to_req [rows] int32.
void qsa_sparse_attention_cdna(torch::Tensor q, torch::Tensor k_cache,
                               torch::Tensor v_cache, torch::Tensor indices,
                               torch::Tensor block_table,
                               torch::Tensor token_to_req, torch::Tensor out,
                               int64_t compress_ratio) {
  using namespace vllm::qsa_sparse_cdna;
  TORCH_CHECK(q.scalar_type() == torch::kHalf &&
                  k_cache.scalar_type() == torch::kHalf &&
                  v_cache.scalar_type() == torch::kHalf &&
                  out.scalar_type() == torch::kHalf,
              "QSA sparse attention runs in float16");
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kHeadDim && k_cache.dim() == 4 &&
                  k_cache.size(3) == kHeadDim &&
                  v_cache.sizes() == k_cache.sizes() &&
                  out.sizes() == q.sizes() &&
                  q.size(1) == kGroup * k_cache.size(2),
              "QSA sparse attention needs head dim 256 and 8 heads per KV "
              "head");
  TORCH_CHECK(q.stride(2) == 1 && k_cache.stride(3) == 1 &&
                  out.stride(2) == 1 && q.stride(1) % 8 == 0 &&
                  q.stride(0) % 8 == 0 && k_cache.stride(1) % 8 == 0 &&
                  k_cache.stride(2) % 8 == 0 && out.stride(1) % 2 == 0 &&
                  v_cache.strides() == k_cache.strides(),
              "QSA sparse attention needs 16-byte aligned rows");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 &&
                  block_table.scalar_type() == torch::kInt32 &&
                  token_to_req.scalar_type() == torch::kInt32 &&
                  indices.stride(1) == 1 && block_table.stride(1) == 1 &&
                  token_to_req.is_contiguous(),
              "unexpected QSA index metadata");
  TORCH_CHECK(indices.size(1) <= kMaxTopk && compress_ratio >= 1 &&
                  compress_ratio <= 7 &&
                  (indices.size(1) + compress_ratio - 1) / compress_ratio <=
                      kMaxGroups,
              "unsupported QSA selection width");
  // Union entries hold the cache token in 29 bits.
  TORCH_CHECK(k_cache.stride(0) % k_cache.stride(1) == 0 &&
                  k_cache.size(0) * (k_cache.stride(0) / k_cache.stride(1)) <=
                      kOffsetMask,
              "QSA sparse attention needs token-aligned pages");
  const int tokens_per_block = k_cache.stride(0) / k_cache.stride(1);
  const int rows = q.size(0);
  if (rows == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
  auto stream = at::cuda::getCurrentCUDAStream();
  const float scale_log2 = 1.4426950408889634f / sqrtf((float)kHeadDim);
  sparse_attn_kernel<<<dim3((rows + 1) / 2, k_cache.size(2)), kThreads, 0,
                       stream>>>(
      (const half*)q.data_ptr(), (const half*)k_cache.data_ptr(),
      (const half*)v_cache.data_ptr(), indices.data_ptr<int32_t>(),
      block_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
      (half*)out.data_ptr(), q.stride(0), q.stride(1), k_cache.stride(1),
      k_cache.stride(2), indices.stride(0), block_table.stride(0),
      out.stride(0), out.stride(1), rows, tokens_per_block,
      (int)indices.size(1), (int)compress_ratio, (int)k_cache.size(1),
      (int)block_table.size(1), (int)k_cache.size(0), (int)block_table.size(0),
      scale_log2);
}
