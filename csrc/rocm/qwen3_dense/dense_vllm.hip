// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Cooperative Qwen3-1.7B decode kernel for vLLM's paged KV cache.
// One launch fuses embedding, the transformer layers, and final RMSNorm.
// vLLM consumes the resulting hidden state for its LM head and sampler.
// Derived from llama.cpp's src/megakernel/llama-bf16.hip.

#include "common.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace mk_dense_impl {

constexpr int kHidden = 2048;
constexpr int kFF = 6144;
constexpr int kHeads = 16;
constexpr float kEps = 1e-6f;
constexpr bool kQKNorm = true;
constexpr int kKV = 8;
constexpr int kDim = 128;
constexpr int kRot = kDim / 2;
constexpr int kQPK = kHeads / kKV;  // query heads per KV head; one attention item handles all of them
constexpr int kG = kHidden / 2048;  // groups of 256 x 8 values per block for a hidden-size vector
static_assert(kHeads * kDim == kHidden, "attention output feeds O as a hidden-size vector");
static_assert(kQPK == 2 || kQPK == 4, "attention maps 2 or 4 query heads per KV head onto 256 threads");
static_assert(kHidden % 2048 == 0 && kFF % 2048 == 0, "GEMV splits K into 8 waves x multiples of 32 chunks");
constexpr int kBlock = 256;
constexpr int kWaves = kBlock / 32;
#if defined(__gfx1151__)
constexpr int kGrid = 40;
#else
// The host queries the actual value from the device kernel.
constexpr int kGrid = 64;
#endif
// On gfx1151, 32 workgroups evenly divide the projection row blocks.
// Attention and grid synchronization use all 40 resident workgroups.
constexpr int kProjectionGrid = kGrid == 40 ? 32 : kGrid;
constexpr int kMaxChunk = 1024;
constexpr int kMaxSplits = 64;
// Row blocks of 32 rows per stage, and how many each block takes (row block b0 + kProjectionGrid * k).
constexpr int kRbQ = kHeads * kDim / 32, kRbK = kKV * kDim / 32;
constexpr int kRbQKV = kRbQ + 2 * kRbK, kRbH = kHidden / 32, kRbF = kFF / 32;
constexpr int per_block(int n) { return (n + kProjectionGrid - 1) / kProjectionGrid; }
constexpr int kKQKV = per_block(kRbQKV), kKO = per_block(kRbH), kKGU = per_block(kRbF), kKD = per_block(kRbH);
constexpr int cmax(int a, int b) { return a > b ? a : b; }
// Row block rb of a stage with n row blocks exists (always, when kProjectionGrid divides n).
__device__ __forceinline__ constexpr bool has_rb(int rb, int n) { return n % kProjectionGrid == 0 || rb < n; }

using PackedInt8 = signed char __attribute__((ext_vector_type(8)));

struct Layer {
  struct MatrixView {
    const void* data;
    uint32_t row_stride_vec;
    const float* scale;
  };
  MatrixView q;
  MatrixView k;
  MatrixView v;
  MatrixView o;
  MatrixView gate;
  MatrixView up;
  MatrixView down;
  const float* attn_norm;
  const float* ffn_norm;
  const float* q_norm;  // [kDim], when kQKNorm
  const float* k_norm;
};

// Every field is fixed for the lifetime of the engine (device pointers into vLLM's persistent
// buffers), so the launch can be captured in a HIP graph and replayed each step.
struct Args {
  int n_layers;
  int max_pos;               // rows of cos_sin
  int block_shift;           // log2 of vLLM's KV block size
  int block_table_cols;      // entries in block_table[0]
  int num_blocks;            // allocated KV blocks per layer
  const Layer* layers;
  const uint16_t* emb;       // BF16 [vocab][hidden], row-major (vLLM's embed_tokens)
  const float* out_norm;     // fp32 copy of the final RMSNorm weight
  const uint16_t* cos_sin;   // BF16 [max_pos][kDim]: cos for dims 0..63, sin for 64..127
  const int* input_ids;      // vLLM's input_ids[0]
  const long long* positions;  // vLLM's positions[0]
  const int* block_table;    // vLLM's block_table[0][:]
  const long long* slot_mapping;  // vLLM's slot_mapping[0]
  const int* seq_lens;       // vLLM's seq_lens[0]
  uint16_t* out_hidden;      // BF16 [hidden]: the final RMSNorm of x
  const bool* is_padding;
  float* x;
  float* q;
  float* k;
  float* v;
  float* ffn;
  float* part_acc;  // [kHeads][kMaxSplits][kDim]
  float* part_m;
  float* part_l;
  bool rdna_kv;
  uint16_t* const* kcache;  // [layer] -> BF16 [cell][kv][dim]: vLLM's kv_cache[0]
  uint16_t* const* vcache;  // [layer] -> vLLM's kv_cache[1]
  unsigned* bar_count;
  unsigned* keepalive;  // host memory written once per layer (mk_keepalive), null to skip
  unsigned* status;     // host memory: the watchdog flag after each step (mk_status), null to skip
};

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {  // round to nearest even, as torch does
  const unsigned u = __builtin_bit_cast(unsigned, f);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct AttnSmem {
  float q[kQPK][kDim];
  float tmp[kQPK][kDim];
  float cs[kRot];
  float sn[kRot];
  union {
    struct {
      float p[kQPK][kMaxChunk];
      float vred[2][kQPK][kDim];
      int blk[kMaxChunk / 16];
    } softmax;
    float value_partials[16][kQPK][kDim];
  };
};

struct Smem {
  union {
    struct {
      float x[kHidden];
      float part[kWaves * cmax(2 * kKGU, cmax(kKQKV, kKO))][32];
    } h;  // stages with hidden-size input
    struct {
      float x[kFF];
      float part[kWaves * kKD][32];
    } f;  // down
    AttnSmem at;
  } u;
  float red[32 * kWaves];
  int best_i[kWaves];
};

// ------------------------------------------------------------- block helpers
// Wave w owns groups w, w + 8, ... of 256 values; lane l holds 256 * group + 8 * l + 0..7.
template <int G>
__device__ __forceinline__ void load_groups(const float* __restrict__ src, float (&v)[G][8]) {
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
#pragma unroll
  for (int g = 0; g < G; g++) {
    const float4* p = (const float4*)(src + (wv + kWaves * g) * 256 + 8 * lane);
    const float4 a = p[0], b = p[1];
    v[g][0] = a.x, v[g][1] = a.y, v[g][2] = a.z, v[g][3] = a.w;
    v[g][4] = b.x, v[g][5] = b.y, v[g][6] = b.z, v[g][7] = b.w;
  }
}

template <int G>
__device__ __forceinline__ void store_groups(float* dst, const float (&v)[G][8]) {
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
#pragma unroll
  for (int g = 0; g < G; g++) {
    float4* p = (float4*)(dst + (wv + kWaves * g) * 256 + 8 * lane);
    p[0] = make_float4(v[g][0], v[g][1], v[g][2], v[g][3]);
    p[1] = make_float4(v[g][4], v[g][5], v[g][6], v[g][7]);
  }
}

template <int G>
__device__ void groups_rmsnorm(Smem& sm, float (&v)[G][8], const float (&wg)[G][8]) {
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
  float ss = 0.f;
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int e = 0; e < 8; e++) ss = __builtin_fmaf(v[g][e], v[g][e], ss);
  ss = wave_sum(ss);
  lds_sync();
  if (lane == 0) sm.red[wv] = ss;
  lds_sync();
  float tot = 0.f;
#pragma unroll
  for (int k = 0; k < kWaves; k++) tot += sm.red[k];
  const float inv = 1.f / sqrtf(tot / (float)(G * kBlock * 8) + kEps);
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int e = 0; e < 8; e++) v[g][e] = v[g][e] * inv * wg[g][e];
}

// Each projection streams weights that this workgroup uses once. Keep the
// global address space explicit so LDS waits do not wait for weight loads.
template <typename T>
__device__ __forceinline__ T load_projection_weight(const T* p) {
  return __builtin_nontemporal_load((const T __attribute__((address_space(1)))*)p);
}

// ------------------------------------------------------------------- GEMV
// Each wave streams 8 INT8 weights per lane and accumulates against FP32
// activations. It reduces two rows at a time, then applies the row scale.
__device__ __forceinline__ float projection_dot(const Layer::MatrixView& W, int rb, int c0, int c1,
                                                const float* x) {
  constexpr int RG = 2, LPR = 32 / RG;
  const int lane = threadIdx.x & 31;
  float res = 0.f;
#pragma unroll 1
  for (int g = 0; g < 32 / RG; g++) {
    float acc[RG];
#pragma unroll
    for (int r = 0; r < RG; r++) acc[r] = 0.f;
#pragma unroll 4
    for (int c = c0 + lane; c < c1; c += 32) {
      const float4 xa = *(const float4*)(x + 8 * c), xb = *(const float4*)(x + 8 * c + 4);
#pragma unroll
      for (int r = 0; r < RG; r++) {
        const auto row = (unsigned)(rb * 32 + RG * g + r);
        const PackedInt8 w = load_projection_weight(static_cast<const PackedInt8*>(W.data) + row * W.row_stride_vec + c);
        float s = float(w[0]) * xa.x;
        s = __builtin_fmaf(float(w[1]), xa.y, s);
        s = __builtin_fmaf(float(w[2]), xa.z, s);
        s = __builtin_fmaf(float(w[3]), xa.w, s);
        s = __builtin_fmaf(float(w[4]), xb.x, s);
        s = __builtin_fmaf(float(w[5]), xb.y, s);
        s = __builtin_fmaf(float(w[6]), xb.z, s);
        s = __builtin_fmaf(float(w[7]), xb.w, s);
        acc[r] += s;
      }
    }
#pragma unroll
    for (int n = RG / 2, off = 16; n >= 1; n >>= 1, off >>= 1) {
      const bool hi = lane & off;
#pragma unroll
      for (int i = 0; i < n; i++) {
        const float send = hi ? acc[i] : acc[i + n];
        const float keep = hi ? acc[i + n] : acc[i];
        acc[i] = keep + __shfl_xor(send, off);
      }
    }
#pragma unroll
    for (int off = LPR / 2; off >= 1; off >>= 1) acc[0] += __shfl_xor(acc[0], off);
    const float mine = __shfl(acc[0], LPR * (lane % RG));
    if (lane / RG == g) res = mine;
  }
  return res * W.scale[rb * 32 + lane];
}

// W is row-major [M][K] BF16 (GGUF / ggml layout, K / 8 16-byte chunks per row), x = fp32
// activations in LDS. Returns row 32 * rb + lane over chunks [c0, c1), a multiple of 32 chunks.
// Rows go 4 at a time: the wave reads 512 contiguous bytes of each (lane l: chunk c0 + l + 32 j),
// then a transpose-reduce leaves row r's sum in lanes 8 (r % 4) .. + 7 and lane l picks row l.
__device__ __forceinline__ float bf16_dot(const Layer::MatrixView& W, int rb, int c0, int c1,
                                          const float* x) {
  constexpr int RG = 4, LPR = 32 / RG;
  const int lane = threadIdx.x & 31;
  float res = 0.f;
#pragma unroll 1
  for (int g = 0; g < 32 / RG; g++) {
    const u4v* p = static_cast<const u4v*>(W.data) + (unsigned)(rb * 32 + RG * g) * W.row_stride_vec;
    float acc[RG];
#pragma unroll
    for (int r = 0; r < RG; r++) acc[r] = 0.f;
#pragma unroll 4
    for (int c = c0 + lane; c < c1; c += 32) {
      const float4 xa = *(const float4*)(x + 8 * c), xb = *(const float4*)(x + 8 * c + 4);
#pragma unroll
      for (int r = 0; r < RG; r++) {
        const u4v w = load_projection_weight(p + (unsigned)r * W.row_stride_vec + c);
        float s = bf16_lo(w.x) * xa.x;
        s = __builtin_fmaf(bf16_hi(w.x), xa.y, s);
        s = __builtin_fmaf(bf16_lo(w.y), xa.z, s);
        s = __builtin_fmaf(bf16_hi(w.y), xa.w, s);
        s = __builtin_fmaf(bf16_lo(w.z), xb.x, s);
        s = __builtin_fmaf(bf16_hi(w.z), xb.y, s);
        s = __builtin_fmaf(bf16_lo(w.w), xb.z, s);
        s = __builtin_fmaf(bf16_hi(w.w), xb.w, s);
        acc[r] += s;
      }
    }
#pragma unroll
    for (int n = RG / 2, off = 16; n >= 1; n >>= 1, off >>= 1) {
      const bool hi = lane & off;
#pragma unroll
      for (int i = 0; i < n; i++) {
        const float send = hi ? acc[i] : acc[i + n];
        const float keep = hi ? acc[i + n] : acc[i];
        acc[i] = keep + __shfl_xor(send, off);
      }
    }
#pragma unroll
    for (int off = LPR / 2; off >= 1; off >>= 1) acc[0] += __shfl_xor(acc[0], off);
    const float mine = __shfl(acc[0], LPR * (lane % RG));
    if (lane / RG == g) res = mine;
  }
  return res;
}

template <bool Int8>
__device__ __forceinline__ float project(const Layer::MatrixView& weights, int row,
                                         int first, int last, const float* input) {
  if constexpr (Int8) return projection_dot(weights, row, first, last, input);
  return bf16_dot(weights, row, first, last, input);
}

// Row block r of a stage is blockIdx.x + kGrid * r. Partials from the 8 waves are
// summed in wave order; threads t < NR * 32 get row block t / 32, lane t % 32.
template <int NR, int NM>
__device__ __forceinline__ bool reduce_partials(float (*part)[32], const float (&p)[NR][NM], float (&tot)[NM],
                                                int& r) {
  const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
  lds_sync();
#pragma unroll
  for (int i = 0; i < NR; i++)
#pragma unroll
    for (int m = 0; m < NM; m++) part[(wv * NR + i) * NM + m][lane] = p[i][m];
  lds_sync();
  if (t >= NR * 32) return false;
  r = t >> 5;
#pragma unroll
  for (int m = 0; m < NM; m++) {
    tot[m] = 0.f;
#pragma unroll
    for (int w = 0; w < kWaves; w++) tot[m] += part[(w * NR + r) * NM + m][lane];
  }
  return true;
}

// reduce_partials for partials the waves already wrote to part[(wv * NR + i) * NM + m][lane].
template <int NR, int NM>
__device__ __forceinline__ bool reduce_stored(float (*part)[32], float (&tot)[NM], int& r) {
  const int t = threadIdx.x, lane = t & 31;
  lds_sync();
  if (t >= NR * 32) return false;
  r = t >> 5;
#pragma unroll
  for (int m = 0; m < NM; m++) {
    tot[m] = 0.f;
#pragma unroll
    for (int w = 0; w < kWaves; w++) tot[m] += part[(w * NR + r) * NM + m][lane];
  }
  return true;
}

// reduce_stored for more row blocks than waves: threads take row blocks first + t / 32.
template <int NR, int NM>
__device__ __forceinline__ bool reduce_stored_from(float (*part)[32], float (&tot)[NM], int& r, int first) {
  const int t = threadIdx.x, lane = t & 31;
  if (first == 0) lds_sync();
  if (t >= (NR - first) * 32) return false;
  r = first + (t >> 5);
#pragma unroll
  for (int m = 0; m < NM; m++) {
    tot[m] = 0.f;
#pragma unroll
    for (int w = 0; w < kWaves; w++) tot[m] += part[(w * NR + r) * NM + m][lane];
  }
  return true;
}

// --------------------------------------------------------------- attention
// vLLM's ROCm paged layout (PagedAttention.split_kv_cache), per block of bs = 2^block_shift positions:
// K [kv head][dim / 8][slot][8], V [kv head][dim][slot]. A cell is block * bs + slot.
// RDNA uses [block, KV head, token, K|V]. The V base is already displaced
// by one head dimension, so K and V use the same offset within their base.
__device__ __forceinline__ size_t rdna_off(int cell, int head, int dim) {
  constexpr int page = 16;
  return ((size_t(cell / page) * kKV + head) * page + cell % page) *
             (2 * kDim) +
         dim;
}

__device__ __forceinline__ size_t k_off(const Args& a, int cell, int kv, int d) {
  if (a.rdna_kv) return rdna_off(cell, kv, d);
  const int sh = a.block_shift, slot = cell & ((1 << sh) - 1);
  return (size_t(cell >> sh) << (sh + 10)) + ((unsigned)kv << (sh + 7)) + ((unsigned)(d >> 3) << (sh + 3)) +
         (slot << 3) + (d & 7);
}
__device__ __forceinline__ size_t v_off(const Args& a, int cell, int kv, int d) {
  if (a.rdna_kv) return rdna_off(cell, kv, d);
  const int sh = a.block_shift, slot = cell & ((1 << sh) - 1);
  return (size_t(cell >> sh) << (sh + 10)) + ((unsigned)kv << (sh + 7)) + ((unsigned)d << sh) + slot;
}

// The cache cell vLLM gave position p of this request: its block table maps blocks of
// 2^block_shift positions to physical blocks.
__device__ __forceinline__ int kv_cell(const Args& a, int p) {
  const int mask = (1 << a.block_shift) - 1;
  return (a.block_table[p >> a.block_shift] << a.block_shift) | (p & mask);
}


// NeoX RoPE on one element (Qwen3, HF head order): elements i and i + 64 rotate by angle
// i % 64. row[] is the head this element belongs to, staged in LDS by the caller.
__device__ __forceinline__ float rope_neox(const AttnSmem& s, const float* row, float v, int i) {
  const float other = row[i ^ kRot];
  const float c = s.cs[i & (kRot - 1)], sn = s.sn[i & (kRot - 1)];
  return (i & kRot) ? __builtin_fmaf(other, sn, v * c) : __builtin_fmaf(v, c, -(other * sn));
}

// One work item = KV head g and a chunk of the context, for its 4 query heads.
// Thread t holds query elements (head t / 128, dim t % 128) and (head t / 128 + 2, same dim).
// Scores: 16 lanes x 8 dims per token, 16 tokens per pass. P.V: one dim per thread, 8 tokens
// per thread, the two halves of the block take the 16 tokens of a pass.
__device__ void attention(const Args& a, Smem& sm, int layer, int pos, int context_len, int current_slot,
                          int nchunk, int chunk) {
  AttnSmem& s = sm.u.at;
  const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
  const int h0 = t >> 7, i = t & 127;
  const int sub = t >> 4, part = t & 15;
  constexpr int kTPH = kBlock / kQPK, kWPH = kWaves / kQPK;  // softmax: threads and waves per head
  const int hs = t / kTPH, j0 = t % kTPH;
  const int ntok = context_len;
  const float scale = 1.f / sqrtf((float)kDim);

  if (t < kRot) {  // vLLM's RoPE cache, so rotations match its prefill exactly
    const uint16_t* row = a.cos_sin + (size_t)pos * kDim;
    s.cs[t] = bf16_to_f32(row[t]);
    s.sn[t] = bf16_to_f32(row[kRot + t]);
  }

  uint16_t* const kc = a.kcache[layer];
  uint16_t* const vc = a.vcache[layer];

  for (int item = blockIdx.x; item < kKV * nchunk; item += gridDim.x) {
    const int g = item / nchunk, c = item % nchunk;
    const int t0 = c * chunk, t1 = min(t0 + chunk, ntok);

    // RoPE for the query heads (and the new K, V when this chunk holds pos).
    float qa = a.q[(kQPK * g + h0) * kDim + i], qb = kQPK == 4 ? a.q[(kQPK * g + h0 + 2) * kDim + i] : 0.f;
    const bool last = t1 == ntok;
    float kr = last && h0 == 0 ? a.k[g * kDim + i] : 0.f;
    if constexpr (kQKNorm) {  // RMSNorm over each head's 128 dims (4 waves) before RoPE
      const float sa = wave_sum(qa * qa), sb = wave_sum(qb * qb), sk = wave_sum(kr * kr);
      lds_sync();
      if (lane == 0) sm.red[wv] = sa, sm.red[kWaves + wv] = sb, sm.red[2 * kWaves + wv] = sk;
      lds_sync();
      float ta = 0.f, tb = 0.f, tk = 0.f;
#pragma unroll
      for (int w = 0; w < 4; w++)
        ta += sm.red[4 * h0 + w], tb += sm.red[kWaves + 4 * h0 + w], tk += sm.red[2 * kWaves + w];
      const float qn = a.layers[layer].q_norm[i], kn = a.layers[layer].k_norm[i];
      qa *= qn / sqrtf(ta / kDim + kEps);
      qb *= qn / sqrtf(tb / kDim + kEps);
      kr *= kn / sqrtf(tk / kDim + kEps);
    }
    lds_sync();
    s.tmp[h0][i] = qa;
    if constexpr (kQPK == 4) s.tmp[h0 + 2][i] = qb;
    // The loops below step 16 positions at a time from a multiple of 16, and a block holds at
    // least 16 (mk_vllm_dense_bind), so each pass stays in one block.
    if (t < (t1 - t0 + 15) / 16) s.softmax.blk[t] = kv_cell(a, t0 + 16 * t);
    lds_sync();
    s.q[h0][i] = rope_neox(s, s.tmp[h0], qa, i);
    if constexpr (kQPK == 4) s.q[h0 + 2][i] = rope_neox(s, s.tmp[h0 + 2], qb, i);
    if (last) {
      lds_sync();
      if (h0 == 0) s.tmp[0][i] = kr;
      lds_sync();
      const int cell = current_slot;
      if (h0 == 0) kc[k_off(a, cell, g, i)] = f32_to_bf16(rope_neox(s, s.tmp[0], kr, i));
      else vc[v_off(a, cell, g, i)] = f32_to_bf16(a.v[g * kDim + i]);
    }
    __syncthreads();

    float q[kQPK][8];
#pragma unroll
    for (int h = 0; h < kQPK; h++)
#pragma unroll
      for (int e = 0; e < 8; e++) q[h][e] = s.q[h][8 * part + e];
#pragma unroll 2
    for (int base = t0; base < t1; base += 16) {
      const int tok = base + sub;
      const int cell = s.softmax.blk[(base - t0) >> 4] + sub;
      float sc[kQPK] = {};
      if (tok < t1) {
        const u4v kk = *(const u4v*)(kc + k_off(a, cell, g, 8 * part));
        const unsigned kw[4] = {kk.x, kk.y, kk.z, kk.w};
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const float kf = (e & 1) ? bf16_hi(kw[e >> 1]) : bf16_lo(kw[e >> 1]);
#pragma unroll
          for (int h = 0; h < kQPK; h++) sc[h] = __builtin_fmaf(q[h][e], kf, sc[h]);
        }
      }
#pragma unroll
      for (int off = 8; off > 0; off >>= 1)
#pragma unroll
        for (int h = 0; h < kQPK; h++) sc[h] += __shfl_xor(sc[h], off);
      if (part < kQPK && tok < t1) {
        float mine = sc[0];
#pragma unroll
        for (int h = 1; h < kQPK; h++)
          if (part == h) mine = sc[h];
        s.softmax.p[part][tok - t0] = mine * scale;
      }
    }
    lds_sync();

    const int n = t1 - t0;
    float mx = -INFINITY;
    for (int j = j0; j < n; j += kTPH) mx = fmaxf(mx, s.softmax.p[hs][j]);
    mx = wave_max(mx);
    if (lane == 0) sm.red[wv] = mx;
    lds_sync();
    {
      float m = sm.red[kWPH * hs];
#pragma unroll
      for (int w = 1; w < kWPH; w++) m = fmaxf(m, sm.red[kWPH * hs + w]);
      mx = m;
    }
    float ls = 0.f;
    for (int j = j0; j < n; j += kTPH) {
      const float e = expf(s.softmax.p[hs][j] - mx);
      s.softmax.p[hs][j] = e;
      ls += e;
    }
    ls = wave_sum(ls);
    lds_sync();
    if (lane == 0) sm.red[wv] = ls;
    lds_sync();
    {
      float l = 0.f;
#pragma unroll
      for (int w = 0; w < kWPH; w++) l += sm.red[kWPH * hs + w];
      ls = l;
    }
    if (j0 == 0) {
      a.part_m[(kQPK * g + hs) * kMaxSplits + c] = mx;
      a.part_l[(kQPK * g + hs) * kMaxSplits + c] = ls;
    }

    if (a.rdna_kv) {
      // A lane owns one token stripe and eight contiguous dimensions. Reuse
      // the score scratch for the 16 token-stripe partials after all reads.
      float partial[kQPK][8] = {};
      for (int base = t0; base < t1; base += 16) {
        const int tok = base + sub;
        if (tok >= t1) continue;
        const int cell = s.softmax.blk[(base - t0) >> 4] + sub;
        const u4v vec = *(const u4v*)(vc + rdna_off(cell, g, 8 * part));
        const unsigned words[4] = {vec.x, vec.y, vec.z, vec.w};
#pragma unroll
        for (int h = 0; h < kQPK; ++h) {
          const float probability = s.softmax.p[h][tok - t0];
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float value = (e & 1) ? bf16_hi(words[e / 2]) : bf16_lo(words[e / 2]);
            partial[h][e] = __builtin_fmaf(probability, value, partial[h][e]);
          }
        }
      }
      lds_sync();
#pragma unroll
      for (int h = 0; h < kQPK; ++h)
        for (int e = 0; e < 8; ++e)
          s.value_partials[sub][h][8 * part + e] = partial[h][e];
      lds_sync();
#pragma unroll
      for (int qh = 0; qh < kQPK / 2; ++qh) {
        const int h = h0 + 2 * qh;
        float sum = 0.f;
#pragma unroll
        for (int row = 0; row < 16; ++row) sum += s.value_partials[row][h][i];
        a.part_acc[((kQPK * g + h) * kMaxSplits + c) * kDim + i] = sum;
      }
      lds_sync();
      continue;
    }
    float acc[kQPK] = {};
    const int hd = t & 127;
#pragma unroll 2
    for (int base = t0; base < t1; base += 16) {
      const int tok0 = base + 8 * (t >> 7);
      if (tok0 < t1) {
        const int cell = s.softmax.blk[(base - t0) >> 4] + 8 * (t >> 7);
        const u4v vv = *(const u4v*)(vc + v_off(a, cell, g, hd));
        const unsigned vw[4] = {vv.x, vv.y, vv.z, vv.w};
        float pr[kQPK][8];
#pragma unroll
        for (int h = 0; h < kQPK; h++) {
          const float4 p0 = *(const float4*)&s.softmax.p[h][tok0 - t0], p1 = *(const float4*)&s.softmax.p[h][tok0 - t0 + 4];
          pr[h][0] = p0.x, pr[h][1] = p0.y, pr[h][2] = p0.z, pr[h][3] = p0.w;
          pr[h][4] = p1.x, pr[h][5] = p1.y, pr[h][6] = p1.z, pr[h][7] = p1.w;
        }
#pragma unroll
        for (int e = 0; e < 8; e++) {
          // cells past the context hold whatever the block had (maybe NaN): never multiply them
          const bool in = tok0 + e < t1;
          const float vf = in ? ((e & 1) ? bf16_hi(vw[e >> 1]) : bf16_lo(vw[e >> 1])) : 0.f;
#pragma unroll
          for (int h = 0; h < kQPK; h++) acc[h] = __builtin_fmaf(in ? pr[h][e] : 0.f, vf, acc[h]);
        }
      }
    }
#pragma unroll
    for (int h = 0; h < kQPK; h++) s.softmax.vred[t >> 7][h][hd] = acc[h];
    lds_sync();
#pragma unroll
    for (int k = 0; k < kQPK / 2; k++) {
      const int h = h0 + 2 * k;
      const float out = s.softmax.vred[0][h][i] + s.softmax.vred[1][h][i];
      a.part_acc[((unsigned)(kQPK * g + h) * kMaxSplits + c) * kDim + i] = out;
    }
  }
}

// Group w = heads 2w, 2w + 1: lane l holds head 2w + l / 16, dims 8 * (l % 16) + 0..7.
template <int G>
__device__ void attention_merge(const Args& a, float (&v)[G][8], int nchunk) {
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
#pragma unroll
  for (int gi = 0; gi < G; gi++) {
    const int grp = wv + kWaves * gi;
    const int head = 2 * grp + (lane >> 4), d0 = 8 * (lane & 15);
    const float* pm = a.part_m + head * kMaxSplits;
    const float* pl = a.part_l + head * kMaxSplits;
    float M = -INFINITY;
    for (int c = 0; c < nchunk; c++) M = fmaxf(M, pm[c]);
    float l = 0.f, o[8];
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = 0.f;
    for (int c = 0; c < nchunk; c++) {
      const float sc = expf(pm[c] - M);
      l = __builtin_fmaf(pl[c], sc, l);
      const float4* p = (const float4*)(a.part_acc + (((unsigned)head * kMaxSplits + c) * kDim + d0));
      const float4 x0 = p[0], x1 = p[1];
      const float acc[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int e = 0; e < 8; e++) o[e] = __builtin_fmaf(acc[e], sc, o[e]);
    }
#pragma unroll
    for (int e = 0; e < 8; e++) v[gi][e] = o[e] / l;
  }
}

__host__ __device__ inline void attn_chunks(int ntok, int& nchunk, int& chunk) {
  attn_split(ntok, kKV, kGrid, kMaxChunk, nchunk, chunk);
}

// ------------------------------------------------------------------ kernel
template <bool Int8>
__device__ __forceinline__ void decode_step(const Args& a, Smem& sm, int pos, int context_len, int current_slot,
                                            int token, unsigned& my_gen) {
  const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
  const int b0 = blockIdx.x;
  constexpr int KCH = kHidden / 8 / kWaves;  // chunks per wave for K = hidden
  constexpr int KCF = kFF / 8 / kWaves;

  for (int e = blockIdx.x * kBlock + t; e < kHidden; e += gridDim.x * kBlock)
    a.x[e] = bf16_to_f32(a.emb[(unsigned)token * kHidden + e]);
  grid_barrier(a.bar_count, my_gen);

  int nchunk, chunk;
  attn_chunks(context_len, nchunk, chunk);

  for (int layer = 0; layer < a.n_layers; layer++) {
    mk_keepalive(a.keepalive, layer);
    const Layer L = a.layers[layer];

    if (b0 < kProjectionGrid) {  // qkv: Q kRbQ row blocks, K and V kRbK each -> kKQKV per block
      float v[kG][8], w[kG][8];
      load_groups(a.x, v);
      load_groups(L.attn_norm, w);
      groups_rmsnorm(sm, v, w);
      store_groups(sm.u.h.x, v);
      lds_sync();
      float p[kKQKV][1];
#pragma unroll
      for (int r = 0; r < kKQKV; r++) {
        const int rb = b0 + kProjectionGrid * r;
        const Layer::MatrixView& W = rb < kRbQ ? L.q : rb < kRbQ + kRbK ? L.k : L.v;
        const int lr = rb < kRbQ ? rb : rb < kRbQ + kRbK ? rb - kRbQ : rb - kRbQ - kRbK;
        p[r][0] = has_rb(rb, kRbQKV) ? project<Int8>(W, lr, wv * KCH, wv * KCH + KCH, sm.u.h.x) : 0.f;
      }
      float tot[1];
      int r;
      if (reduce_partials(sm.u.h.part, p, tot, r) && has_rb(b0 + kProjectionGrid * r, kRbQKV)) {
        const int rb = b0 + kProjectionGrid * r;
        if (rb < kRbQ) a.q[rb * 32 + lane] = tot[0];
        else if (rb < kRbQ + kRbK) a.k[(rb - kRbQ) * 32 + lane] = tot[0];
        else a.v[(rb - kRbQ - kRbK) * 32 + lane] = tot[0];
      }
    }
    grid_barrier(a.bar_count, my_gen);

    attention(a, sm, layer, pos, context_len, current_slot, nchunk, chunk);
    grid_barrier(a.bar_count, my_gen);

    if (b0 < kProjectionGrid) {  // o: kRbH row blocks -> kKO per block; x += o
      float v[kG][8];
      attention_merge(a, v, nchunk);
      store_groups(sm.u.h.x, v);
      lds_sync();
      float p[kKO][1];
#pragma unroll
      for (int r = 0; r < kKO; r++)
        p[r][0] = has_rb(b0 + kProjectionGrid * r, kRbH)
                      ? project<Int8>(L.o, b0 + kProjectionGrid * r, wv * KCH, wv * KCH + KCH, sm.u.h.x) : 0.f;
      float tot[1];
      int r;
      if (reduce_partials(sm.u.h.part, p, tot, r) && has_rb(b0 + kProjectionGrid * r, kRbH))
        a.x[(b0 + kProjectionGrid * r) * 32 + lane] += tot[0];
    }
    grid_barrier(a.bar_count, my_gen);

    if (b0 < kProjectionGrid) {  // gate, up: kRbF row blocks each -> kKGU per block
      float v[kG][8], w[kG][8];
      load_groups(a.x, v);
      load_groups(L.ffn_norm, w);
      groups_rmsnorm(sm, v, w);
      store_groups(sm.u.h.x, v);
      lds_sync();
      // The loop stays rolled and its partials go straight to LDS: a register array
      // indexed by the rolled loop would live in scratch.
#pragma unroll 1
      for (int r = 0; r < kKGU; r++) {
        if constexpr (kRbF % kProjectionGrid != 0)
          if (b0 + kProjectionGrid * r >= kRbF) break;
        // separate streams for gate and up stream faster than one interleaved loop
        sm.u.h.part[(wv * kKGU + r) * 2][lane] =
            project<Int8>(L.gate, b0 + kProjectionGrid * r, wv * KCH, wv * KCH + KCH, sm.u.h.x);
        sm.u.h.part[(wv * kKGU + r) * 2 + 1][lane] =
            project<Int8>(L.up, b0 + kProjectionGrid * r, wv * KCH, wv * KCH + KCH, sm.u.h.x);
      }
      if constexpr (kKGU <= kWaves) {
        float tot[2];
        int r;
        if (reduce_stored<kKGU, 2>(sm.u.h.part, tot, r) && has_rb(b0 + kProjectionGrid * r, kRbF)) {
          const float g = tot[0], u = tot[1];
          a.ffn[(b0 + kProjectionGrid * r) * 32 + lane] = (g / (1.f + expf(-g))) * u;
        }
      } else {
#pragma unroll
        for (int first = 0; first < kKGU; first += kWaves) {
          float tot[2];
          int r;
          if (reduce_stored_from<kKGU, 2>(sm.u.h.part, tot, r, first) && has_rb(b0 + kProjectionGrid * r, kRbF)) {
            const float g = tot[0], u = tot[1];
            a.ffn[(b0 + kProjectionGrid * r) * 32 + lane] = (g / (1.f + expf(-g))) * u;
          }
        }
      }
    }
    grid_barrier(a.bar_count, my_gen);

    if (b0 < kProjectionGrid) {  // down: kRbH row blocks over K = kFF -> kKD per block; x += down
      const float4* src = (const float4*)a.ffn;
      float4* dst = (float4*)sm.u.f.x;
      for (int e = t; e < kFF / 4; e += kBlock) dst[e] = src[e];
      lds_sync();
      float p[kKD][1];
#pragma unroll
      for (int r = 0; r < kKD; r++)
        p[r][0] = has_rb(b0 + kProjectionGrid * r, kRbH)
                      ? project<Int8>(L.down, b0 + kProjectionGrid * r, wv * KCF, wv * KCF + KCF, sm.u.f.x) : 0.f;
      float tot[1];
      int r;
      if (reduce_partials(sm.u.f.part, p, tot, r) && has_rb(b0 + kProjectionGrid * r, kRbH))
        a.x[(b0 + kProjectionGrid * r) * 32 + lane] += tot[0];
    }
    grid_barrier(a.bar_count, my_gen);
  }


  {  // final RMSNorm: every block has x after the last barrier; block 0 writes it for vLLM's LM head
    float v[kG][8], w[kG][8];
    load_groups(a.x, v);
    load_groups(a.out_norm, w);
    groups_rmsnorm(sm, v, w);
    store_groups(sm.u.h.x, v);
    lds_sync();
    if (blockIdx.x == 0)
      for (int e = t; e < kHidden; e += kBlock) a.out_hidden[e] = f32_to_bf16(sm.u.h.x[e]);
  }
}

__device__ __forceinline__ bool load_step_metadata(const Args& a, int& pos, int& context_len, int& current_slot) {
  __shared__ int s_pos;
  __shared__ int s_context_len;
  __shared__ int s_current_slot;
  __shared__ int s_ok;
  if (threadIdx.x == 0) {
    const long long pos64 = a.positions[0];
    const long long slot64 = a.slot_mapping[0];
    const int seq_len = a.seq_lens[0];
    const int pos_i = (int)pos64;
    const int slot_i = (int)slot64;
    const int block_size = 1 << a.block_shift;
    const int block_count = (seq_len + block_size - 1) >> a.block_shift;
    bool ok = seq_len > 0 && pos64 >= 0 && pos64 < a.max_pos &&
              pos64 + 1 == seq_len && slot64 == slot_i &&
              seq_len <= kMaxChunk * kMaxSplits && a.block_table_cols >= block_count && slot_i >= 0 &&
              slot_i < a.num_blocks * block_size;
    int expected_slot = -1;
    if (ok) {
      for (int block = 0; block < block_count; ++block) {
        const int phys = a.block_table[block];
        if (phys < 0 || phys >= a.num_blocks) {
          ok = false;
          break;
        }
        if (block == (pos_i >> a.block_shift))
          expected_slot = (phys << a.block_shift) | (pos_i & (block_size - 1));
      }
    }
    if (ok && slot_i != expected_slot) ok = false;
    s_pos = pos_i;
    s_context_len = seq_len;
    s_current_slot = slot_i;
    s_ok = ok ? 1 : 0;
    if (!ok) mk_fail(a.status, a.bar_count);
  }
  __syncthreads();
  pos = s_pos;
  context_len = s_context_len;
  current_slot = s_current_slot;
  return s_ok != 0;
}

template <bool Int8>
__global__ void __launch_bounds__(kBlock) decode(Args a) {
  if (a.is_padding && a.is_padding[0]) {
    if (blockIdx.x == 0)
      for (int i = threadIdx.x; i < kHidden; i += kBlock) a.out_hidden[i] = 0;
    return;
  }
  __shared__ Smem sm;
  int pos = 0;
  int context_len = 0;
  int current_slot = 0;
  if (!load_step_metadata(a, pos, context_len, current_slot)) return;
  unsigned my_gen = 0;
  decode_step<Int8>(a, sm, pos, context_len, current_slot, a.input_ids[0], my_gen);
  mk_status(a.status, a.bar_count);
}

__global__ void check_decode_health(const unsigned* error) {
  if (__hip_atomic_load(error, __ATOMIC_RELAXED, AGENT)) __builtin_trap();
}

}  // namespace mk_dense_impl

// ------------------------------------------------------------------ vLLM entry
// Plain C ABI, wrapped by vLLM's ROCm extension. create() and bind() run once
// (outside any graph capture). The projection copy is prepared on the caller's
// stream. launch() only enqueues the kernel on the
// caller's stream, so vLLM can capture it in its batch-1 decode graph.

using namespace mk_dense_impl;

extern "C" {

struct mk_vllm_dense_matrix_view {
  const void* data;
  uint32_t row_stride_vec;
};

struct mk_vllm_dense_layer {
  mk_vllm_dense_matrix_view q;  // rows of qkv_proj: Q [heads * 128], K [1024], V [1024], each [hidden] BF16
  mk_vllm_dense_matrix_view k;
  mk_vllm_dense_matrix_view v;
  mk_vllm_dense_matrix_view o;
  mk_vllm_dense_matrix_view gate;  // rows of gate_up_proj: gate [ffn], up [ffn]
  mk_vllm_dense_matrix_view up;
  mk_vllm_dense_matrix_view down;
  const float* attn_norm;  // fp32 copies of the BF16 norm weights
  const float* ffn_norm;
  const float* q_norm;  // [128] per-head Q/K norms (Qwen3), else null
  const float* k_norm;
};

// The model this library was built for, for the caller to check against its config.
void mk_vllm_dense_shape(int* hidden, int* ffn, int* heads, int* kv_heads, int* head_dim, int* qk_norm) {
  *hidden = kHidden, *ffn = kFF, *heads = kHeads, *kv_heads = kKV, *head_dim = kDim, *qk_norm = kQKNorm;
}

struct mk_vllm_dense {
  int grid = 0, n_layers = 0, device = -1;
  bool int8_weights = false;
  bool bound = false;
  Args a{};
  Layer* d_layers = nullptr;
  signed char* projection_bytes = nullptr;
  float* projection_scales = nullptr;
  float *x = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *ffn = nullptr;
  float *part_acc = nullptr, *part_m = nullptr, *part_l = nullptr;
  uint16_t **kcache = nullptr, **vcache = nullptr;
  unsigned* bar_count = nullptr;
  unsigned* keepalive = nullptr;  // pinned host memory, see mk_keepalive
  unsigned* status = nullptr;     // pinned host memory, see mk_status
};

void mk_vllm_dense_free(mk_vllm_dense* mk);

// Quantize one complete output row per workgroup at context creation.
__global__ void mk_vllm_quantize_rows(const uint16_t* source, uint32_t stride,
                                      signed char* output, float* scales, int width) {
  const int row = blockIdx.x;
  const int thread = threadIdx.x;
  const uint16_t* input = source + (size_t)row * stride;
  float maximum = 0.f;
  for (int i = thread; i < width; i += kBlock)
    maximum = fmaxf(maximum, fabsf(bf16_to_f32(input[i])));
  maximum = wave_max(maximum);
  __shared__ float maxima[kWaves];
  if ((thread & 31) == 0) maxima[thread / 32] = maximum;
  lds_sync();
  maximum = 0.f;
  for (int wave = 0; wave < kWaves; ++wave) maximum = fmaxf(maximum, maxima[wave]);
  const float scale = maximum > 0.f ? maximum / 127.f : 1.f;
  const float inverse = 1.f / scale;
  if (thread == 0) scales[row] = scale;
  for (int i = thread; i < width; i += kBlock) {
    const int q = __float2int_rn(bf16_to_f32(input[i]) * inverse);
    output[(size_t)row * width + i] = static_cast<signed char>(max(-127, min(127, q)));
  }
}

__global__ void mk_vllm_layout_grid(int* out) { *out = kGrid; }

#define MK_TRY(x, what)                                              \
  do {                                                               \
    hipError_t e_ = (x);                                             \
    if (e_ != hipSuccess) {                                          \
      snprintf(err, err_len, "%s: %s", what, hipGetErrorString(e_)); \
      mk_vllm_dense_free(mk);                                        \
      return nullptr;                                                \
    }                                                                \
  } while (0)

// NULL, with the reason in err, when this GPU cannot run the kernel.
mk_vllm_dense* mk_vllm_dense_create(int n_layers, const mk_vllm_dense_layer* layers, const void* tok_embd,
                                    const float* out_norm, const void* cos_sin, int max_pos, char* err,
                                    int err_len, hipStream_t weight_stream, bool int8_weights) {
  mk_vllm_dense* mk = new mk_vllm_dense();
  int* d_grid = nullptr;
  MK_TRY(hipMalloc(&d_grid, 4), "alloc");
  hipLaunchKernelGGL(mk_vllm_layout_grid, 1, 1, 0, 0, d_grid);
  {
    hipError_t e = hipGetLastError();
    if (e == hipSuccess) e = hipMemcpy(&mk->grid, d_grid, 4, hipMemcpyDeviceToHost);
    (void)hipFree(d_grid);
    MK_TRY(e, "layout query (is the library built for this GPU?)");
  }
  // The cooperative launch needs every block resident at once.
  int device = 0, per_mp = 0, mps = 0, cooperative = 0, wave_size = 0;
  MK_TRY(hipGetDevice(&device), "current device");
  MK_TRY(hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_mp, int8_weights ? decode<true> : decode<false>, kBlock, 0), "occupancy");
  MK_TRY(hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount, device), "multiprocessor count");
  MK_TRY(hipDeviceGetAttribute(&cooperative, hipDeviceAttributeCooperativeLaunch, device), "cooperative launch");
  MK_TRY(hipDeviceGetAttribute(&wave_size, hipDeviceAttributeWarpSize, device), "wave size");
  if (!cooperative || wave_size != 32) {
    snprintf(err, err_len, "device %d requires cooperative launch with wave32", device);
    mk_vllm_dense_free(mk);
    return nullptr;
  }
  if (per_mp * mps < mk->grid) {
    snprintf(err, err_len, "%d blocks must be resident, the GPU admits %d per multiprocessor x %d", mk->grid,
             per_mp, mps);
    mk_vllm_dense_free(mk);
    return nullptr;
  }
  mk->device = device;
  mk->n_layers = n_layers;
  mk->int8_weights = int8_weights;
  constexpr size_t kHiddenInputRows = 2 * kHidden + 2 * kKV * kDim + 2 * kFF;
  const size_t weight_count =
      (size_t)n_layers * (kHiddenInputRows * kHidden + (size_t)kHidden * kFF);
  const size_t scale_count = (size_t)n_layers * (kHiddenInputRows + kHidden);
  if (int8_weights) {
    MK_TRY(hipMalloc(&mk->projection_bytes, weight_count), "allocate INT8 weights");
    MK_TRY(hipMalloc(&mk->projection_scales, scale_count * sizeof(float)), "allocate INT8 scales");
  }
  signed char* weights_out = mk->projection_bytes;
  float* scales_out = mk->projection_scales;
  std::vector<Layer> hl(n_layers);
  for (int l = 0; l < n_layers; l++) {
    const mk_vllm_dense_layer& s = layers[l];
    Layer layer{};
    layer.attn_norm = s.attn_norm;
    layer.ffn_norm = s.ffn_norm;
    layer.q_norm = s.q_norm;
    layer.k_norm = s.k_norm;
    auto bind_projection = [&](const mk_vllm_dense_matrix_view& source,
                        Layer::MatrixView& packed, int rows, int width) {
      if (!int8_weights) {
        packed = {source.data, source.row_stride_vec, nullptr};
        return hipSuccess;
      }
      hipLaunchKernelGGL(mk_vllm_quantize_rows, rows, kBlock, 0, weight_stream,
                         static_cast<const uint16_t*>(source.data),
                         source.row_stride_vec * 8, weights_out, scales_out, width);
      packed = {reinterpret_cast<const PackedInt8*>(weights_out),
                static_cast<uint32_t>(width / 8), scales_out};
      weights_out += (size_t)rows * width;
      scales_out += rows;
      return hipGetLastError();
    };
    MK_TRY(bind_projection(s.q, layer.q, kHidden, kHidden), "bind q weights");
    MK_TRY(bind_projection(s.k, layer.k, kKV * kDim, kHidden), "bind k weights");
    MK_TRY(bind_projection(s.v, layer.v, kKV * kDim, kHidden), "bind v weights");
    MK_TRY(bind_projection(s.o, layer.o, kHidden, kHidden), "bind o weights");
    MK_TRY(bind_projection(s.gate, layer.gate, kFF, kHidden), "bind gate weights");
    MK_TRY(bind_projection(s.up, layer.up, kFF, kHidden), "bind up weights");
    MK_TRY(bind_projection(s.down, layer.down, kHidden, kFF), "bind down weights");
    hl[l] = layer;
    if (kQKNorm && (!s.q_norm || !s.k_norm)) {
      snprintf(err, err_len, "layer %d: this model needs the per-head Q/K norm weights", l);
      mk_vllm_dense_free(mk);
      return nullptr;
    }
  }
  if (int8_weights) MK_TRY(hipStreamSynchronize(weight_stream), "prepare INT8 projections");
  MK_TRY(hipMalloc(&mk->d_layers, hl.size() * sizeof(Layer)), "alloc");
  MK_TRY(hipMemcpy(mk->d_layers, hl.data(), hl.size() * sizeof(Layer), hipMemcpyHostToDevice), "upload");
  MK_TRY(hipMalloc(&mk->x, kHidden * 4), "alloc");
  MK_TRY(hipMalloc(&mk->q, kHidden * 4), "alloc");
  MK_TRY(hipMalloc(&mk->k, kKV * kDim * 4), "alloc");
  MK_TRY(hipMalloc(&mk->v, kKV * kDim * 4), "alloc");
  MK_TRY(hipMalloc(&mk->ffn, kFF * 4), "alloc");
  MK_TRY(hipMalloc(&mk->part_acc, (size_t)kHeads * kMaxSplits * kDim * 4), "alloc");
  MK_TRY(hipMalloc(&mk->part_m, kHeads * kMaxSplits * 4), "alloc");
  MK_TRY(hipMalloc(&mk->part_l, kHeads * kMaxSplits * 4), "alloc");
  MK_TRY(hipMalloc(&mk->kcache, n_layers * sizeof(uint16_t*)), "alloc");
  MK_TRY(hipMalloc(&mk->vcache, n_layers * sizeof(uint16_t*)), "alloc");
  MK_TRY(hipMalloc(&mk->bar_count, 8), "alloc");
  MK_TRY(hipMemset(mk->bar_count, 0, 8), "memset");
  MK_TRY(hipHostMalloc((void**)&mk->keepalive, 64, hipHostMallocCoherent), "pinned alloc");
  MK_TRY(hipHostMalloc((void**)&mk->status, 64, hipHostMallocCoherent), "pinned alloc");
  *mk->status = 0;

  Args& a = mk->a;
  a.n_layers = n_layers;
  a.max_pos = max_pos;
  a.layers = mk->d_layers;
  a.emb = (const uint16_t*)tok_embd;
  a.out_norm = out_norm;
  a.cos_sin = (const uint16_t*)cos_sin;
  a.x = mk->x;
  a.q = mk->q;
  a.k = mk->k;
  a.v = mk->v;
  a.ffn = mk->ffn;
  a.part_acc = mk->part_acc;
  a.part_m = mk->part_m;
  a.part_l = mk->part_l;
  a.kcache = mk->kcache;
  a.vcache = mk->vcache;
  a.bar_count = mk->bar_count;
  a.keepalive = mk->keepalive;
  a.status = mk->status;
  return mk;
}

// Bind validated per-layer K/V bases outside graph capture. A failed bind
// leaves the native handle unusable until a complete bind succeeds.
int mk_vllm_dense_bind(mk_vllm_dense* mk, void* const* k_cache, void* const* v_cache,
                       int block_size, int num_blocks, bool rdna_kv) {
  mk->bound = false;
  if (block_size < 16 || (block_size & (block_size - 1)) || num_blocks <= 0 ||
      (rdna_kv && block_size != 16)) return 1;
  int shift = 0;
  while ((1u << shift) < unsigned(block_size)) shift++;
  if (hipMemcpy(mk->kcache, k_cache, mk->n_layers * sizeof(void*), hipMemcpyHostToDevice) != hipSuccess) return 2;
  if (hipMemcpy(mk->vcache, v_cache, mk->n_layers * sizeof(void*), hipMemcpyHostToDevice) != hipSuccess) return 2;
  mk->a.block_shift = shift;
  mk->a.num_blocks = num_blocks;
  mk->a.rdna_kv = rdna_kv;
  mk->bound = true;
  return 0;
}

// Enqueues one decode step on `stream`: reads input_ids[0], positions[0], block_table[0][:],
// slot_mapping[0] and seq_lens[0] on the device and writes the final hidden state (BF16 [hidden])
// to out_hidden.
int mk_vllm_dense_launch(mk_vllm_dense* mk, const int* input_ids, const long long* positions, const int* block_table,
                         int block_table_cols, const long long* slot_mapping, const int* seq_lens, void* out_hidden,
                         hipStream_t stream, const bool* is_padding = nullptr) {
  if (!mk->bound || (mk->status && *mk->status)) return 1;
  if (hipMemsetAsync(mk->bar_count, 0, sizeof(*mk->bar_count), stream) != hipSuccess) return 1;
  Args a = mk->a;
  a.input_ids = input_ids;
  a.positions = positions;
  a.block_table = block_table;
  a.block_table_cols = block_table_cols;
  a.slot_mapping = slot_mapping;
  a.seq_lens = seq_lens;
  a.out_hidden = (uint16_t*)out_hidden;
  a.is_padding = is_padding;
  const auto kernel = mk->int8_weights ? decode<true> : decode<false>;
  if (mk_launch(kernel, mk->grid, kBlock, stream, a) != hipSuccess) return 1;
  if (is_padding) {
    hipLaunchKernelGGL(check_decode_health, 1, 1, 0, stream, mk->bar_count + 1);
    return hipGetLastError() == hipSuccess ? 0 : 1;
  }
  return 0;
}

// The sticky native failure flag (nonzero: a step failed and its output is garbage).
int mk_vllm_dense_status(mk_vllm_dense* mk) { return mk->status ? (int)*mk->status : 0; }

int mk_vllm_dense_max_ctx() { return kMaxChunk * kMaxSplits; }

void mk_vllm_dense_free(mk_vllm_dense* mk) {
  if (!mk) return;
  for (void* p : {(void*)mk->projection_bytes, (void*)mk->projection_scales,
                  (void*)mk->d_layers, (void*)mk->x, (void*)mk->q, (void*)mk->k, (void*)mk->v, (void*)mk->ffn,
                  (void*)mk->part_acc, (void*)mk->part_m, (void*)mk->part_l, (void*)mk->kcache, (void*)mk->vcache,
                  (void*)mk->bar_count})
    if (p) (void)hipFree(p);
  for (void* p : {(void*)mk->keepalive, (void*)mk->status})
    if (p) (void)hipHostFree(p);
  delete mk;
}

}  // extern "C"
