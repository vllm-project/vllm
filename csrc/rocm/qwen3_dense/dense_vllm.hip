// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Cooperative Qwen3-1.7B decode kernel for vLLM's paged KV cache.
// One launch fuses embedding, the transformer layers, and final RMSNorm.
// vLLM consumes the resulting hidden state for its LM head and sampler.
// Derived from llama.cpp's src/megakernel/llama-bf16.hip.

#include "common.h"
#include <hipcub/hipcub.hpp>
#include "rocm/rdna_attn_common.cuh"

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
constexpr int kQPK =
    kHeads /
    kKV;  // query heads per KV head; one attention item handles all of them
constexpr int kG =
    kHidden /
    2048;  // groups of 256 x 8 values per block for a hidden-size vector
static_assert(kHeads * kDim == kHidden,
              "attention output feeds O as a hidden-size vector");
static_assert(kQPK == 2 || kQPK == 4,
              "attention maps 2 or 4 query heads per KV head onto 256 threads");
static_assert(kHidden % 2048 == 0 && kFF % 2048 == 0,
              "GEMV splits K into 8 waves x multiples of 32 chunks");
constexpr int kBlock = 256;
constexpr int kWaves = kBlock / 32;
#if defined(__gfx1151__)
constexpr int kGrid = 32;
#else
// The host queries the actual value from the device kernel.
constexpr int kGrid = 64;
#endif
// On gfx1151, 32 workgroups evenly divide the projection row blocks.
// Attention and grid synchronization use all 40 resident workgroups.
constexpr int kProjectionGrid = kGrid == 40 ? 32 : kGrid;
constexpr int kMaxChunk = 1024;
constexpr int kMaxSplits = 64;
// Row blocks of 32 rows per stage, and how many each block takes (row block b0
// + kProjectionGrid * k).
constexpr int kRbQ = kHeads * kDim / 32, kRbK = kKV * kDim / 32;
constexpr int kRbQKV = kRbQ + 2 * kRbK, kRbH = kHidden / 32, kRbF = kFF / 32;
constexpr int per_block(int n) {
  return (n + kProjectionGrid - 1) / kProjectionGrid;
}
constexpr int kKQKV = per_block(kRbQKV), kKO = per_block(kRbH),
              kKGU = per_block(kRbF), kKD = per_block(kRbH);
constexpr int cmax(int a, int b) { return a > b ? a : b; }
// Row block rb of a stage with n row blocks exists (always, when
// kProjectionGrid divides n).
__device__ __forceinline__ constexpr bool has_rb(int rb, int n) {
  return n % kProjectionGrid == 0 || rb < n;
}

using PackedInt8 = signed char __attribute__((ext_vector_type(8)));

struct Layer {
  struct MatrixView {
    const void* data;
    uint32_t row_stride_vec;
    const float* scale;
    const uint32_t* packed_tiles = nullptr;
    const uint8_t* packed_tile_valid = nullptr;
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

// Every field is fixed for the lifetime of the engine (device pointers into
// vLLM's persistent buffers), so the launch can be captured in a HIP graph and
// replayed each step.
struct Args {
  int n_layers;
  int max_pos;           // rows of cos_sin
  int block_shift;       // log2 of vLLM's KV block size
  int block_table_cols;  // entries in block_table[0]
  int num_blocks;        // allocated KV blocks per layer
  const Layer* layers;
  const uint16_t* emb;  // BF16 [vocab][hidden], row-major (vLLM's embed_tokens)
  const float* out_norm;  // fp32 copy of the final RMSNorm weight
  const uint16_t*
      cos_sin;  // BF16 [max_pos][kDim]: cos for dims 0..63, sin for 64..127
  const int* input_ids;           // vLLM's input_ids[0]
  const long long* positions;     // vLLM's positions[0]
  const int* block_table;         // vLLM's block_table[0][:]
  const long long* slot_mapping;  // vLLM's slot_mapping[0]
  const int* seq_lens;            // vLLM's seq_lens[0]
  uint16_t* out_hidden;           // BF16 [hidden]: the final RMSNorm of x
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
  uint16_t* const*
      kcache;  // [layer] -> BF16 [cell][kv][dim]: vLLM's kv_cache[0]
  uint16_t* const* vcache;  // [layer] -> vLLM's kv_cache[1]
  unsigned* bar_count;
  unsigned* keepalive;  // host memory written once per layer (mk_keepalive),
                        // null to skip
  unsigned* status;     // host memory: the watchdog flag after each step
                        // (mk_status), null to skip
};

__device__ __forceinline__ uint16_t
f32_to_bf16(float f) {  // round to nearest even, as torch does
  const unsigned u = __builtin_bit_cast(unsigned, f);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct AttnSmem {
  float q[kQPK][kDim];
  alignas(16) uint16_t q_wmma[kQPK][kDim];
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
    union {
      alignas(16) uint16_t value_tile[kWaves][16][16];
      float wave_values[kWaves][kQPK][kDim];
      alignas(16) uint16_t kv_tile[2][2][16][kDim + 8];
    } packed;
  };
  float wave_max[kWaves][kQPK];
  float wave_sum[kWaves][kQPK];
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
// Wave w owns groups w, w + 8, ... of 256 values; lane l holds 256 * group + 8
// * l + 0..7.
template <int G>
__device__ __forceinline__ void load_groups(const float* __restrict__ src,
                                            float (&v)[G][8]) {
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
__device__ __forceinline__ void store_groups(float* dst,
                                             const float (&v)[G][8]) {
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
#pragma unroll
  for (int g = 0; g < G; g++) {
    float4* p = (float4*)(dst + (wv + kWaves * g) * 256 + 8 * lane);
    p[0] = make_float4(v[g][0], v[g][1], v[g][2], v[g][3]);
    p[1] = make_float4(v[g][4], v[g][5], v[g][6], v[g][7]);
  }
}

__device__ __forceinline__ float round_bf16(float value) {
  return bf16_to_f32(f32_to_bf16(value));
}

template <int G, bool Bf16 = false>
__device__ void groups_rmsnorm(Smem& sm, float (&v)[G][8],
                               const float (&wg)[G][8], bool fused = false) {
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
  float ss = 0.f;
  if (Bf16 && fused) {
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int e = 0; e < 8; e += 2)
        ss += v[g][e] * v[g][e] + v[g][e + 1] * v[g][e + 1];
  } else {
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int e = 0; e < 8; ++e) ss = __builtin_fmaf(v[g][e], v[g][e], ss);
  }
  float tot;
  if constexpr (Bf16) {
    using Reduce = hipcub::BlockReduce<float, kBlock>;
    __shared__ typename Reduce::TempStorage reduction;
    const float sum = Reduce(reduction).Sum(ss);
    if (threadIdx.x == 0) sm.red[0] = sum;
    lds_sync();
    tot = sm.red[0];
  } else {
    ss = wave_sum(ss);
    lds_sync();
    if (lane == 0) sm.red[wv] = ss;
    lds_sync();
    tot = 0.f;
#pragma unroll
    for (int k = 0; k < kWaves; ++k) tot += sm.red[k];
  }
  const float variance = tot / float(G * kBlock * 8) + kEps;
  const float inv = Bf16 ? rsqrtf(variance) : 1.f / sqrtf(variance);
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float normalized = v[g][e] * inv;
      if constexpr (Bf16)
        v[g][e] = round_bf16(normalized * wg[g][e]);
      else
        v[g][e] = normalized * wg[g][e];
    }
}

// Each projection streams weights that this workgroup uses once. Keep the
// global address space explicit so LDS waits do not wait for weight loads.
template <typename T>
__device__ __forceinline__ T load_projection_weight(const T* p) {
  return __builtin_nontemporal_load(
      (const T __attribute__((address_space(1)))*)p);
}

// ------------------------------------------------------------------- GEMV
// Each wave streams 8 INT8 weights per lane and accumulates against FP32
// activations. It reduces two rows at a time, then applies the row scale.
__device__ __forceinline__ float projection_dot(const Layer::MatrixView& W,
                                                int rb, int c0, int c1,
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
      const float4 xa = *(const float4*)(x + 8 * c),
                   xb = *(const float4*)(x + 8 * c + 4);
#pragma unroll
      for (int r = 0; r < RG; r++) {
        const auto row = (unsigned)(rb * 32 + RG * g + r);
        const PackedInt8 w =
            load_projection_weight(static_cast<const PackedInt8*>(W.data) +
                                   row * W.row_stride_vec + c);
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
    for (int off = LPR / 2; off >= 1; off >>= 1)
      acc[0] += __shfl_xor(acc[0], off);
    const float mine = __shfl(acc[0], LPR * (lane % RG));
    if (lane / RG == g) res = mine;
  }
  return res * W.scale[rb * 32 + lane];
}

// W is row-major [M][K] BF16 (GGUF / ggml layout, K / 8 16-byte chunks per
// row), x = fp32 activations in LDS. Returns row 32 * rb + lane over chunks
// [c0, c1), a multiple of 32 chunks. Rows go 4 at a time: the wave reads 512
// contiguous bytes of each (lane l: chunk c0 + l + 32 j), then a
// transpose-reduce leaves row r's sum in lanes 8 (r % 4) .. + 7 and lane l
// picks row l.
__device__ __forceinline__ float bf16_dot(const Layer::MatrixView& W, int rb,
                                          int c0, int c1, const float* x) {
  constexpr int RG = 2, LPR = 32 / RG;
  const int lane = threadIdx.x & 31;
  float res = 0.f;
#pragma unroll 1
  for (int g = 0; g < 32 / RG; g++) {
    const u4v* p = static_cast<const u4v*>(W.data) +
                   (unsigned)(rb * 32 + RG * g) * W.row_stride_vec;
    float acc[RG];
#pragma unroll
    for (int r = 0; r < RG; r++) acc[r] = 0.f;
#pragma unroll 4
    for (int c = c0 + lane; c < c1; c += 32) {
      const float4 xa = *(const float4*)(x + 8 * c),
                   xb = *(const float4*)(x + 8 * c + 4);
#pragma unroll
      for (int r = 0; r < RG; r++) {
        const u4v w =
            load_projection_weight(p + (unsigned)r * W.row_stride_vec + c);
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
    for (int off = LPR / 2; off >= 1; off >>= 1)
      acc[0] += __shfl_xor(acc[0], off);
    const float mine = __shfl(acc[0], LPR * (lane % RG));
    if (lane / RG == g) res = mine;
  }
  return res;
}

template <bool Int8>
__device__ __forceinline__ float project(const Layer::MatrixView& weights,
                                         int row, int first, int last,
                                         const float* input) {
  if constexpr (Int8) return projection_dot(weights, row, first, last, input);
  return bf16_dot(weights, row, first, last, input);
}

// Row block r of a stage is blockIdx.x + kGrid * r. Partials from the 8 waves
// are summed in wave order; threads t < NR * 32 get row block t / 32, lane t
// % 32.
template <int NR, int NM>
__device__ __forceinline__ bool reduce_partials(float (*part)[32],
                                                const float (&p)[NR][NM],
                                                float (&tot)[NM], int& r) {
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
    for (int w = 0; w < kWaves; w++)
      tot[m] += part[(w * NR + r) * NM + m][lane];
  }
  return true;
}

// reduce_partials for partials the waves already wrote to part[(wv * NR + i) *
// NM + m][lane].
template <int NR, int NM>
__device__ __forceinline__ bool reduce_stored(float (*part)[32],
                                              float (&tot)[NM], int& r) {
  const int t = threadIdx.x, lane = t & 31;
  lds_sync();
  if (t >= NR * 32) return false;
  r = t >> 5;
#pragma unroll
  for (int m = 0; m < NM; m++) {
    tot[m] = 0.f;
#pragma unroll
    for (int w = 0; w < kWaves; w++)
      tot[m] += part[(w * NR + r) * NM + m][lane];
  }
  return true;
}

// reduce_stored for more row blocks than waves: threads take row blocks first +
// t / 32.
template <int NR, int NM>
__device__ __forceinline__ bool reduce_stored_from(float (*part)[32],
                                                   float (&tot)[NM], int& r,
                                                   int first) {
  const int t = threadIdx.x, lane = t & 31;
  if (first == 0) lds_sync();
  if (t >= (NR - first) * 32) return false;
  r = first + (t >> 5);
#pragma unroll
  for (int m = 0; m < NM; m++) {
    tot[m] = 0.f;
#pragma unroll
    for (int w = 0; w < kWaves; w++)
      tot[m] += part[(w * NR + r) * NM + m][lane];
  }
  return true;
}

// --------------------------------------------------------------- attention
// vLLM's ROCm paged layout (PagedAttention.split_kv_cache), per block of bs =
// 2^block_shift positions: K [kv head][dim / 8][slot][8], V [kv
// head][dim][slot]. A cell is block * bs + slot. RDNA uses [block, KV head,
// token, K|V]. The V base is already displaced by one head dimension, so K and
// V use the same offset within their base.
__device__ __forceinline__ size_t rdna_off(int cell, int head, int dim) {
  constexpr int page = 16;
  return ((size_t(cell / page) * kKV + head) * page + cell % page) *
             (2 * kDim) +
         dim;
}

__device__ __forceinline__ size_t k_off(const Args& a, int cell, int kv,
                                        int d) {
  if (a.rdna_kv) return rdna_off(cell, kv, d);
  const int sh = a.block_shift, slot = cell & ((1 << sh) - 1);
  return (size_t(cell >> sh) << (sh + 10)) + ((unsigned)kv << (sh + 7)) +
         ((unsigned)(d >> 3) << (sh + 3)) + (slot << 3) + (d & 7);
}
__device__ __forceinline__ size_t v_off(const Args& a, int cell, int kv,
                                        int d) {
  if (a.rdna_kv) return rdna_off(cell, kv, d);
  const int sh = a.block_shift, slot = cell & ((1 << sh) - 1);
  return (size_t(cell >> sh) << (sh + 10)) + ((unsigned)kv << (sh + 7)) +
         ((unsigned)d << sh) + slot;
}

// The cache cell vLLM gave position p of this request: its block table maps
// blocks of 2^block_shift positions to physical blocks.
__device__ __forceinline__ int kv_cell(const Args& a, int p) {
  const int mask = (1 << a.block_shift) - 1;
  return (a.block_table[p >> a.block_shift] << a.block_shift) | (p & mask);
}

// NeoX RoPE on one element (Qwen3, HF head order): elements i and i + 64 rotate
// by angle i % 64. row[] is the head this element belongs to, staged in LDS by
// the caller.
template <bool Bf16 = false>
__device__ __forceinline__ float rope_neox(const AttnSmem& s, const float* row,
                                           float v, int i) {
  const float other = row[i ^ kRot];
  const float c = s.cs[i & (kRot - 1)], sn = s.sn[i & (kRot - 1)];
  if constexpr (Bf16) {
    const float cross = other * sn;
    return round_bf16(__builtin_fmaf(v, c, (i & kRot) ? cross : -cross));
  }
  return (i & kRot) ? __builtin_fmaf(other, sn, v * c)
                    : __builtin_fmaf(v, c, -(other * sn));
}

// One wave owns a 16-key tile and keeps FP32 online softmax state for two Q
// heads.
__device__ __forceinline__ void packed_wmma_attention(
    const Args& a, AttnSmem& s, const uint16_t* kc, const uint16_t* vc,
    int head, int split, int token_begin, int token_end) {
  using Element = rdna::Elem<true>;
  using Operand = Element::op;
  const int thread = threadIdx.x, wave = thread / 32, lane = thread % 32;
  const int row = lane & 15, half = lane >> 4;
  static_assert(kQPK == 2 && kDim == 128);
  constexpr float scale_log2 = 1.4426950408889634f / 11.31370849898476f;
  float maximum = -INFINITY, normalizer = 0.0f;
  rdna::f8 accum[kDim / 16]{};

  constexpr int kAttentionWaves = 4;
  auto prefetch = [&](int start, int buffer) {
    constexpr int kVectorDims = 8;
    constexpr int kVectorsPerPlane = 16 * kDim / kVectorDims;
    constexpr int kLoaderThreads = kBlock - 32;
    const int cell = kv_cell(a, start);
    const int valid = min(16, token_end - start);
    for (int pack = thread - 32; pack < kVectorsPerPlane;
         pack += kLoaderThreads) {
      const int key = pack / (kDim / kVectorDims);
      const int dim = kVectorDims * (pack % (kDim / kVectorDims));
      u4v key_pack{}, value_pack{};
      if (key < valid) {
        const size_t offset = rdna_off(cell + key, head, dim);
        key_pack = *reinterpret_cast<const u4v*>(kc + offset);
        value_pack = *reinterpret_cast<const u4v*>(vc + offset);
      }
      *reinterpret_cast<u4v*>(&s.packed.kv_tile[buffer][0][key][dim]) =
          key_pack;
      *reinterpret_cast<u4v*>(&s.packed.kv_tile[buffer][1][key][dim]) =
          value_pack;
    }
  };
  if (wave != 0) prefetch(token_begin, 0);
  __syncthreads();
  int buffer = 0;
  for (int token = token_begin; token < token_end;
       token += kAttentionWaves * 16, buffer ^= 1) {
    if (wave == 0) {
      const int valid = min(16, token_end - token);
      rdna::f8 scores{};
#pragma unroll
      for (int dim = 0; dim < kDim; dim += 16) {
        Operand query{};
        if (row < kQPK) {
          const auto* data =
              reinterpret_cast<const Element::type*>(s.q_wmma[row] + dim);
          query = Element::load_op(data, half);
        }
        const auto* data = reinterpret_cast<const Element::type*>(
            &s.packed.kv_tile[buffer][0][row][dim]);
        const Operand key = Element::load_op(data, half);
        scores = Element::wmma(key, query, scores);
      }
      float tile_maximum = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int key = 2 * i + half;
        scores[i] = key < valid ? scores[i] : -INFINITY;
        tile_maximum = fmaxf(tile_maximum, scores[i]);
      }
      tile_maximum =
          fmaxf(tile_maximum, rdna::xhalf(tile_maximum)) * scale_log2;
      const float next_maximum = fmaxf(maximum, tile_maximum);
      const float rescale = __builtin_amdgcn_exp2f(maximum - next_maximum);
      maximum = next_maximum;

      float probabilities[8], sum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        probabilities[i] = __builtin_amdgcn_exp2f(
            __builtin_fmaf(scores[i], scale_log2, -maximum));
        sum += probabilities[i];
      }
      normalizer = normalizer * rescale + sum + rdna::xhalf(sum);
      // The unused upper eight query rows carry the low part of P. This
      // follows ROCM_RDNA_ATTN and keeps one WMMA per output fragment.
      float low_probabilities[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const unsigned hi =
            __builtin_bit_cast(unsigned, probabilities[i]) & 0xffff0000u;
        low_probabilities[i] = probabilities[i] - __builtin_bit_cast(float, hi);
      }
      const unsigned mask = 0u - unsigned(row >> 3);
      // The upper-row selection commutes with the half-wave exchange.
      // Select each word once before exchanging the four packed words.
      const auto p_high = Element::own_first_op(
          [&](int i) {
            const auto pack = [&](const float* values) {
              return __builtin_amdgcn_perm(
                  __builtin_bit_cast(unsigned, values[2 * i + 1]),
                  __builtin_bit_cast(unsigned, values[2 * i]), 0x07060302u);
            };
            return (pack(probabilities) & ~mask) |
                   (rdna::lower8(pack(low_probabilities)) & mask);
          },
          rdna::xhalf_u);
      const unsigned scale_bits = __builtin_bit_cast(unsigned, rescale);
      const float accumulator_scale = __builtin_bit_cast(
          float, (scale_bits & ~mask) | (rdna::lower8(scale_bits) & mask));

      // Each half-wave owns alternating tokens. A lane reads eight contiguous
      // values, and perm packs two same-dimension values for the WMMA operand.
      u4v values[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int key = 2 * k + half;
        values[k] = *reinterpret_cast<const u4v*>(
            &s.packed.kv_tile[buffer][1][key][row * 8]);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const unsigned selector = (j & 1) ? 0x07060302u : 0x05040100u;
        const auto v = Element::own_first_op(
            [&](int i) {
              return __builtin_amdgcn_perm(values[2 * i + 1][j >> 1],
                                           values[2 * i][j >> 1], selector);
            },
            rdna::xhalf_u);
        accum[j] *= accumulator_scale;
        accum[j] = Element::wmma(v, p_high, accum[j]);
      }
    } else if (token + kAttentionWaves * 16 < token_end) {
      prefetch(token + kAttentionWaves * 16, buffer ^ 1);
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i) accum[j][i] += rdna::upper8f(accum[j][i]);

  if (wave == 0 && row < kQPK) {
    const int partial = (kQPK * head + row) * kMaxSplits + split;
    if (half == 0) {
      a.part_m[partial] = maximum;
      a.part_l[partial] = normalizer;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        a.part_acc[partial * kDim + (2 * i + half) * 8 + j] = accum[j][i];
  }
  __syncthreads();
}

// One work item = KV head g and a chunk of the context, for its 4 query heads.
// Thread t holds query elements (head t / 128, dim t % 128) and (head t / 128 +
// 2, same dim). Scores: 16 lanes x 8 dims per token, 16 tokens per pass. P.V:
// one dim per thread, 8 tokens per thread, the two halves of the block take the
// 16 tokens of a pass.
template <bool UseWmma>
__device__ void attention(const Args& a, Smem& sm, int layer, int pos,
                          int context_len, int current_slot, int nchunk,
                          int chunk) {
  AttnSmem& s = sm.u.at;
  const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
  const int h0 = t >> 7, i = t & 127;
  const int sub = t >> 4, part = t & 15;
  constexpr int kTPH = kBlock / kQPK,
                kWPH = kWaves / kQPK;  // softmax: threads and waves per head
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
    const bool spread = UseWmma && a.rdna_kv;
    const int t0 = spread ? c * 16 : c * chunk;
    const int t1 = spread ? ntok : min(t0 + chunk, ntok);

    // RoPE for the query heads (and the new K, V when this chunk holds pos).
    float qa = a.q[(kQPK * g + h0) * kDim + i],
          qb = kQPK == 4 ? a.q[(kQPK * g + h0 + 2) * kDim + i] : 0.f;
    const bool last = spread ? c == ((ntok - 1) / 16) % 4 : t1 == ntok;
    float kr = last && h0 == 0 ? a.k[g * kDim + i] : 0.f;
    if constexpr (kQKNorm && UseWmma) {
      static_assert(kDim == 128 && kQPK == 2);
      using HeadReduce = hipcub::WarpReduce<float, 16>;
      __shared__ typename HeadReduce::TempStorage head_reduction[kBlock / 16];
      float sq = 0.f, sk = 0.f;
      const int pack = (i & 15) * 8;
      if (i < 16) {
        const auto* q = a.q + (kQPK * g + h0) * kDim + pack;
        const auto* k = a.k + g * kDim + pack;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float x = q[j];
          sq += x * x;
          if (last && h0 == 0) {
            const float y = k[j];
            sk += y * y;
          }
        }
      }
      const auto sumq = HeadReduce(head_reduction[t / 16]).Sum(sq);
      const auto sumk = HeadReduce(head_reduction[t / 16]).Sum(sk);
      lds_sync();
      if (i == 0) sm.red[h0] = sumq;
      if (t == 0) sm.red[kQPK] = sumk;
      lds_sync();
      qa = round_bf16(qa * rsqrtf(sm.red[h0] / kDim + kEps) *
                      a.layers[layer].q_norm[i]);
      kr = round_bf16(kr * rsqrtf(sm.red[kQPK] / kDim + kEps) *
                      a.layers[layer].k_norm[i]);
    } else if constexpr (kQKNorm) {
      const float sa = wave_sum(qa * qa), sb = wave_sum(qb * qb),
                  sk = wave_sum(kr * kr);
      lds_sync();
      if (lane == 0)
        sm.red[wv] = sa, sm.red[kWaves + wv] = sb, sm.red[2 * kWaves + wv] = sk;
      lds_sync();
      float ta = 0.f, tb = 0.f, tk = 0.f;
#pragma unroll
      for (int w = 0; w < 4; w++)
        ta += sm.red[4 * h0 + w], tb += sm.red[kWaves + 4 * h0 + w],
            tk += sm.red[2 * kWaves + w];
      const float qn = a.layers[layer].q_norm[i],
                  kn = a.layers[layer].k_norm[i];
      if constexpr (UseWmma) {
        qa = round_bf16(qa * rsqrtf(ta / kDim + kEps) * qn);
        kr = round_bf16(kr * rsqrtf(tk / kDim + kEps) * kn);
      } else {
        qa *= qn / sqrtf(ta / kDim + kEps);
        qb *= qn / sqrtf(tb / kDim + kEps);
        kr *= kn / sqrtf(tk / kDim + kEps);
      }
    }
    lds_sync();
    s.tmp[h0][i] = qa;
    if constexpr (kQPK == 4) s.tmp[h0 + 2][i] = qb;
    // The loops below step 16 positions at a time from a multiple of 16, and a
    // block holds at least 16 (mk_vllm_dense_bind), so each pass stays in one
    // block.
    if (!(UseWmma && a.rdna_kv) && t < (t1 - t0 + 15) / 16)
      s.softmax.blk[t] = kv_cell(a, t0 + 16 * t);
    lds_sync();
    s.q[h0][i] = rope_neox<UseWmma>(s, s.tmp[h0], qa, i);
    if constexpr (UseWmma)
      if (a.rdna_kv) s.q_wmma[h0][i] = f32_to_bf16(s.q[h0][i]);
    if constexpr (kQPK == 4)
      s.q[h0 + 2][i] = rope_neox(s, s.tmp[h0 + 2], qb, i);
    if (last) {
      lds_sync();
      if (h0 == 0) s.tmp[0][i] = kr;
      lds_sync();
      const int cell = current_slot;
      if (h0 == 0)
        kc[k_off(a, cell, g, i)] =
            f32_to_bf16(rope_neox<UseWmma>(s, s.tmp[0], kr, i));
      else
        vc[v_off(a, cell, g, i)] = f32_to_bf16(a.v[g * kDim + i]);
    }
    __syncthreads();
    if constexpr (UseWmma) {
      if (a.rdna_kv) {
        packed_wmma_attention(a, s, kc, vc, g, c, t0, t1);
        continue;
      }
    }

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
          for (int h = 0; h < kQPK; h++)
            sc[h] = __builtin_fmaf(q[h][e], kf, sc[h]);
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
            const float value =
                (e & 1) ? bf16_hi(words[e / 2]) : bf16_lo(words[e / 2]);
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
          const float4 p0 = *(const float4*)&s.softmax.p[h][tok0 - t0],
                       p1 = *(const float4*)&s.softmax.p[h][tok0 - t0 + 4];
          pr[h][0] = p0.x, pr[h][1] = p0.y, pr[h][2] = p0.z, pr[h][3] = p0.w;
          pr[h][4] = p1.x, pr[h][5] = p1.y, pr[h][6] = p1.z, pr[h][7] = p1.w;
        }
#pragma unroll
        for (int e = 0; e < 8; e++) {
          // cells past the context hold whatever the block had (maybe NaN):
          // never multiply them
          const bool in = tok0 + e < t1;
          const float vf =
              in ? ((e & 1) ? bf16_hi(vw[e >> 1]) : bf16_lo(vw[e >> 1])) : 0.f;
#pragma unroll
          for (int h = 0; h < kQPK; h++)
            acc[h] = __builtin_fmaf(in ? pr[h][e] : 0.f, vf, acc[h]);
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

// Group w = heads 2w, 2w + 1: lane l holds head 2w + l / 16, dims 8 * (l % 16)
// + 0..7.
template <bool UseWmma = false, int G>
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
      const float sc = a.rdna_kv && UseWmma ? __builtin_amdgcn_exp2f(pm[c] - M)
                                            : expf(pm[c] - M);
      if (a.rdna_kv && UseWmma)
        l += sc * pl[c];
      else
        l = __builtin_fmaf(pl[c], sc, l);
      const float4* p =
          (const float4*)(a.part_acc +
                          (((unsigned)head * kMaxSplits + c) * kDim + d0));
      const float4 x0 = p[0], x1 = p[1];
      const float acc[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int e = 0; e < 8; e++) {
        if (a.rdna_kv && UseWmma)
          o[e] += sc * acc[e];
        else
          o[e] = __builtin_fmaf(acc[e], sc, o[e]);
      }
    }
#pragma unroll
    for (int e = 0; e < 8; e++)
      v[gi][e] =
          a.rdna_kv && UseWmma ? o[e] * __builtin_amdgcn_rcpf(l) : o[e] / l;
  }
}

__host__ __device__ inline void attn_chunks(int ntok, int& nchunk, int& chunk) {
  attn_split(ntok, kKV, kGrid, kMaxChunk, nchunk, chunk);
}

constexpr unsigned kPackedTileValues = 512;
constexpr unsigned kTilesPerHiddenRow = kHidden / kPackedTileValues;
constexpr unsigned kPackedTileWords = 192;
static_assert(kHidden % kPackedTileValues == 0);
using u2v = uint32_t __attribute__((ext_vector_type(2)));

// A low byte holds the fraction and exponent low bit. The nibble
// supplies the sign and an offset within high exponents 55–62.
__device__ __forceinline__ u4v expand_bf16_words(unsigned lo0, unsigned lo1,
                                                 unsigned prefix) {
  const unsigned even =
      ((prefix & 0x07070707u) + 0x37373737u) | ((prefix & 0x08080808u) << 4);
  const unsigned odd =
      (((prefix >> 4) & 0x07070707u) + 0x37373737u) | (prefix & 0x80808080u);
  const unsigned hi0 = __builtin_amdgcn_perm(odd, even, 0x05010400u);
  const unsigned hi1 = __builtin_amdgcn_perm(odd, even, 0x07030602u);
  return {__builtin_amdgcn_perm(hi0, lo0, 0x05010400u),
          __builtin_amdgcn_perm(hi0, lo0, 0x07030602u),
          __builtin_amdgcn_perm(hi1, lo1, 0x05010400u),
          __builtin_amdgcn_perm(hi1, lo1, 0x07030602u)};
}

__device__ __forceinline__ void load_bf16_tile(const Layer::MatrixView& matrix,
                                               int row, int group, int lane,
                                               unsigned tiles_per_row,
                                               bool use_packed,
                                               u4v (&result)[2]) {
  const unsigned tile =
      __builtin_amdgcn_readfirstlane(row * tiles_per_row + group);
  if (use_packed) {
    const auto* payload = matrix.packed_tiles + size_t(tile) * kPackedTileWords;
    const u4v low =
        load_projection_weight(reinterpret_cast<const u4v*>(payload) + lane);
    const u2v prefix = load_projection_weight(
        reinterpret_cast<const u2v*>(payload + 128) + lane);
    result[0] = expand_bf16_words(low.x, low.y, prefix.x);
    result[1] = expand_bf16_words(low.z, low.w, prefix.y);
  } else {
    const auto* raw = static_cast<const u4v*>(matrix.data) +
                      size_t(row) * matrix.row_stride_vec + group * 64 +
                      2 * lane;
    result[0] = load_projection_weight(raw);
    result[1] = load_projection_weight(raw + 1);
  }
}

// gfx1151's singleton BF16 skinny GEMV assigns one output row per
// wave, streams chunks of 16 values in groups of four, then reduces in
// DPP row order. Keep that operation order inside the cooperative grid.
template <int Width, bool Packed = false>
__device__ __forceinline__ float stock_bf16_row(const Layer::MatrixView& matrix,
                                                int row,
                                                const uint16_t* activation) {
  static_assert(Width % 2048 == 0);
  const int lane = threadIdx.x & 31;
  const auto* weights = static_cast<const u4v*>(matrix.data) +
                        size_t(row) * matrix.row_stride_vec;
  const auto* x = reinterpret_cast<const u4v*>(activation);
  float sum = 0.0f;
  if constexpr (Packed) {
    constexpr unsigned kRowTiles = Width / kPackedTileValues;
    static_assert(Width % 2048 == 0 && kTilesPerHiddenRow == 4);
    const unsigned wave_row = __builtin_amdgcn_readfirstlane(row);
#pragma unroll 1
    for (int chunk = 0; chunk < Width / 2048; ++chunk) {
      const unsigned flags =
          __builtin_amdgcn_readfirstlane(reinterpret_cast<const uint32_t*>(
              matrix.packed_tile_valid)[wave_row * (Width / 2048) + chunk]);
#pragma unroll 1
      for (int tile = 0; tile < 4; ++tile) {
        const int group = chunk * 4 + tile;
        u4v packed[2];
        load_bf16_tile(matrix, row, group, lane, kRowTiles,
                       (flags >> (8 * tile)) & 1u, packed);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const auto values = x[group * 64 + 2 * lane + i];
#pragma unroll
          for (int j = 0; j < 4; ++j)
            asm("v_dot2_f32_bf16 %0, %1, %2, %0"
                : "+v"(sum)
                : "v"(values[j]), "v"(packed[i][j]));
        }
      }
    }
  } else {
    for (int group = 0; group < Width / 2048; ++group) {
      u4v w[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int offset = group * 256 + 2 * (32 * i + lane);
        w[2 * i] = load_projection_weight(weights + offset);
        w[2 * i + 1] = load_projection_weight(weights + offset + 1);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const auto v = x[group * 256 + 2 * lane + (i / 2) * 64 + i % 2];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          asm("v_dot2_f32_bf16 %0, %1, %2, %0"
              : "+v"(sum)
              : "v"(v[j]), "v"(w[i][j]));
      }
    }
  }
  __builtin_amdgcn_sched_barrier(0);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x118, 0xf, 0xf, true);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x114, 0xf, 0xf, true);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x112, 0xf, 0xf, true);
  sum += __builtin_amdgcn_mov_dpp(sum, 0x111, 0xf, 0xf, true);
  sum += __shfl_xor(sum, 16);
  return round_bf16(sum);
}

template <int G>
__device__ __forceinline__ void stage_bf16(uint16_t* dst,
                                           const float (&v)[G][8]) {
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 8; ++i)
      dst[(g * kBlock + threadIdx.x) * 8 + i] = f32_to_bf16(v[g][i]);
}

// ------------------------------------------------------------------ kernel
template <bool Int8>
__device__ __forceinline__ void decode_step(const Args& a, Smem& sm, int pos,
                                            int context_len, int current_slot,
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
  if constexpr (!Int8) {
    if (a.rdna_kv) {
      nchunk = min(4, (context_len + 15) / 16);
    }
  }

  for (int layer = 0; layer < a.n_layers; layer++) {
    mk_keepalive(a.keepalive, layer);
    const Layer L = a.layers[layer];

    if constexpr (!Int8) {
      float v[kG][8], w[kG][8];
      auto* x = reinterpret_cast<uint16_t*>(sm.u.h.x);
      load_groups(a.x, v);
      load_groups(L.attn_norm, w);
      groups_rmsnorm<kG, true>(sm, v, w, layer != 0);
      stage_bf16(x, v);
      lds_sync();
      const auto project_plane = [&](const Layer::MatrixView& weights,
                                     float* output, int rows) {
#pragma unroll 1
        for (int row = b0 * kWaves + wv; row < rows; row += kGrid * kWaves) {
          const float value = stock_bf16_row<kHidden, true>(weights, row, x);
          if (lane == 31) output[row] = value;
        }
      };
      project_plane(L.q, a.q, kHidden);
      project_plane(L.k, a.k, kKV * kDim);
      project_plane(L.v, a.v, kKV * kDim);
    } else if (b0 < kProjectionGrid) {  // qkv: Q kRbQ row blocks, K and V kRbK
                                        // each -> kKQKV per block
      float v[kG][8], w[kG][8];
      load_groups(a.x, v);
      load_groups(L.attn_norm, w);
      groups_rmsnorm<kG, !Int8>(sm, v, w);
      store_groups(sm.u.h.x, v);
      lds_sync();
      float p[kKQKV][1];
#pragma unroll
      for (int r = 0; r < kKQKV; r++) {
        const int rb = b0 + kProjectionGrid * r;
        const Layer::MatrixView& W = rb < kRbQ          ? L.q
                                     : rb < kRbQ + kRbK ? L.k
                                                        : L.v;
        const int lr = rb < kRbQ          ? rb
                       : rb < kRbQ + kRbK ? rb - kRbQ
                                          : rb - kRbQ - kRbK;
        p[r][0] = has_rb(rb, kRbQKV)
                      ? project<Int8>(W, lr, wv * KCH, wv * KCH + KCH, sm.u.h.x)
                      : 0.f;
      }
      float tot[1];
      int r;
      if (reduce_partials(sm.u.h.part, p, tot, r) &&
          has_rb(b0 + kProjectionGrid * r, kRbQKV)) {
        const int rb = b0 + kProjectionGrid * r;
        if constexpr (!Int8) tot[0] = round_bf16(tot[0]);
        if (rb < kRbQ)
          a.q[rb * 32 + lane] = tot[0];
        else if (rb < kRbQ + kRbK)
          a.k[(rb - kRbQ) * 32 + lane] = tot[0];
        else
          a.v[(rb - kRbQ - kRbK) * 32 + lane] = tot[0];
      }
    }
    grid_barrier(a.bar_count, my_gen);

    attention<!Int8>(a, sm, layer, pos, context_len, current_slot, nchunk,
                     chunk);
    grid_barrier(a.bar_count, my_gen);

    if constexpr (!Int8) {
      float v[kG][8];
      auto* x = reinterpret_cast<uint16_t*>(sm.u.h.x);
      attention_merge<!Int8>(a, v, nchunk);
      stage_bf16(x, v);
      lds_sync();
      for (int row = b0 * kWaves + wv; row < kHidden; row += kGrid * kWaves) {
        const float value = stock_bf16_row<kHidden>(L.o, row, x);
        if (lane == 31) a.x[row] = round_bf16(a.x[row] + value);
      }
    } else if (b0 < kProjectionGrid) {  // o: kRbH row blocks -> kKO per block;
                                        // x += o
      float v[kG][8];
      attention_merge<!Int8>(a, v, nchunk);
      if constexpr (!Int8) {
        for (auto& group : v)
          for (float& element : group) element = round_bf16(element);
      }
      store_groups(sm.u.h.x, v);
      lds_sync();
      float p[kKO][1];
#pragma unroll
      for (int r = 0; r < kKO; r++)
        p[r][0] = has_rb(b0 + kProjectionGrid * r, kRbH)
                      ? project<Int8>(L.o, b0 + kProjectionGrid * r, wv * KCH,
                                      wv * KCH + KCH, sm.u.h.x)
                      : 0.f;
      float tot[1];
      int r;
      if (reduce_partials(sm.u.h.part, p, tot, r) &&
          has_rb(b0 + kProjectionGrid * r, kRbH)) {
        if constexpr (Int8) {
          a.x[(b0 + kProjectionGrid * r) * 32 + lane] += tot[0];
        } else {
          auto& x = a.x[(b0 + kProjectionGrid * r) * 32 + lane];
          x = round_bf16(x) + round_bf16(tot[0]);
        }
      }
    }
    grid_barrier(a.bar_count, my_gen);

    if constexpr (!Int8) {
      float v[kG][8], w[kG][8];
      auto* x = reinterpret_cast<uint16_t*>(sm.u.h.x);
      load_groups(a.x, v);
      load_groups(L.ffn_norm, w);
      groups_rmsnorm<kG, true>(sm, v, w, true);
      stage_bf16(x, v);
      lds_sync();
      for (int row = b0 * kWaves + wv; row < kFF; row += kGrid * kWaves) {
        const float gate = stock_bf16_row<kHidden, true>(L.gate, row, x);
        const float up = stock_bf16_row<kHidden, true>(L.up, row, x);
        if (lane == 31)
          a.ffn[row] = round_bf16(round_bf16(gate / (1.f + expf(-gate))) * up);
      }
    } else if (b0 < kProjectionGrid) {  // gate, up: kRbF row blocks each ->
                                        // kKGU per block
      float v[kG][8], w[kG][8];
      load_groups(a.x, v);
      load_groups(L.ffn_norm, w);
      groups_rmsnorm<kG, !Int8>(sm, v, w);
      store_groups(sm.u.h.x, v);
      lds_sync();
      // The loop stays rolled and its partials go straight to LDS: a register
      // array indexed by the rolled loop would live in scratch.
#pragma unroll 1
      for (int r = 0; r < kKGU; r++) {
        if constexpr (kRbF % kProjectionGrid != 0)
          if (b0 + kProjectionGrid * r >= kRbF) break;
        // separate streams for gate and up stream faster than one interleaved
        // loop
        sm.u.h.part[(wv * kKGU + r) * 2][lane] =
            project<Int8>(L.gate, b0 + kProjectionGrid * r, wv * KCH,
                          wv * KCH + KCH, sm.u.h.x);
        sm.u.h.part[(wv * kKGU + r) * 2 + 1][lane] = project<Int8>(
            L.up, b0 + kProjectionGrid * r, wv * KCH, wv * KCH + KCH, sm.u.h.x);
      }
      if constexpr (kKGU <= kWaves) {
        float tot[2];
        int r;
        if (reduce_stored<kKGU, 2>(sm.u.h.part, tot, r) &&
            has_rb(b0 + kProjectionGrid * r, kRbF)) {
          const float g = Int8 ? tot[0] : round_bf16(tot[0]);
          const float u = Int8 ? tot[1] : round_bf16(tot[1]);
          a.ffn[(b0 + kProjectionGrid * r) * 32 + lane] =
              Int8 ? (g / (1.f + expf(-g))) * u
                   : round_bf16((g / (1.f + expf(-g))) * u);
        }
      } else {
#pragma unroll
        for (int first = 0; first < kKGU; first += kWaves) {
          float tot[2];
          int r;
          if (reduce_stored_from<kKGU, 2>(sm.u.h.part, tot, r, first) &&
              has_rb(b0 + kProjectionGrid * r, kRbF)) {
            const float g = Int8 ? tot[0] : round_bf16(tot[0]);
            const float u = Int8 ? tot[1] : round_bf16(tot[1]);
            a.ffn[(b0 + kProjectionGrid * r) * 32 + lane] =
                Int8 ? (g / (1.f + expf(-g))) * u
                     : round_bf16((g / (1.f + expf(-g))) * u);
          }
        }
      }
    }
    grid_barrier(a.bar_count, my_gen);

    if constexpr (!Int8) {
      auto* x = reinterpret_cast<uint16_t*>(sm.u.f.x);
      for (int i = t; i < kFF; i += kBlock) x[i] = f32_to_bf16(a.ffn[i]);
      lds_sync();
      for (int row = b0 * kWaves + wv; row < kHidden; row += kGrid * kWaves) {
        const float value = stock_bf16_row<kFF, true>(L.down, row, x);
        if (lane == 31) a.x[row] = round_bf16(a.x[row] + value);
      }
    } else if (b0 < kProjectionGrid) {  // down: kRbH row blocks over K = kFF ->
                                        // kKD per block; x += down
      const float4* src = (const float4*)a.ffn;
      float4* dst = (float4*)sm.u.f.x;
      for (int e = t; e < kFF / 4; e += kBlock) dst[e] = src[e];
      lds_sync();
      float p[kKD][1];
#pragma unroll
      for (int r = 0; r < kKD; r++)
        p[r][0] = has_rb(b0 + kProjectionGrid * r, kRbH)
                      ? project<Int8>(L.down, b0 + kProjectionGrid * r,
                                      wv * KCF, wv * KCF + KCF, sm.u.f.x)
                      : 0.f;
      float tot[1];
      int r;
      if (reduce_partials(sm.u.f.part, p, tot, r) &&
          has_rb(b0 + kProjectionGrid * r, kRbH)) {
        if constexpr (Int8) {
          a.x[(b0 + kProjectionGrid * r) * 32 + lane] += tot[0];
        } else {
          auto& x = a.x[(b0 + kProjectionGrid * r) * 32 + lane];
          x = round_bf16(x) + round_bf16(tot[0]);
        }
      }
    }
    grid_barrier(a.bar_count, my_gen);
  }

  {  // final RMSNorm: every block has x after the last barrier; block 0 writes
     // it for vLLM's LM head
    float v[kG][8], w[kG][8];
    load_groups(a.x, v);
    load_groups(a.out_norm, w);
    groups_rmsnorm<kG, !Int8>(sm, v, w, true);
    store_groups(sm.u.h.x, v);
    lds_sync();
    if (blockIdx.x == 0)
      for (int e = t; e < kHidden; e += kBlock)
        a.out_hidden[e] = f32_to_bf16(sm.u.h.x[e]);
  }
}

__device__ __forceinline__ bool load_step_metadata(const Args& a, int& pos,
                                                   int& context_len,
                                                   int& current_slot) {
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
              seq_len <= kMaxChunk * kMaxSplits &&
              a.block_table_cols >= block_count && slot_i >= 0 &&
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
  decode_step<Int8>(a, sm, pos, context_len, current_slot, a.input_ids[0],
                    my_gen);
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
  mk_vllm_dense_matrix_view q;  // rows of qkv_proj: Q [heads * 128], K [1024],
                                // V [1024], each [hidden] BF16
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

// The model this library was built for, for the caller to check against its
// config.
void mk_vllm_dense_shape(int* hidden, int* ffn, int* heads, int* kv_heads,
                         int* head_dim, int* qk_norm) {
  *hidden = kHidden, *ffn = kFF, *heads = kHeads, *kv_heads = kKV,
  *head_dim = kDim, *qk_norm = kQKNorm;
}

struct mk_vllm_dense {
  int grid = 0, n_layers = 0, device = -1;
  bool int8_weights = false;
  bool bound = false;
  Args a{};
  Layer* d_layers = nullptr;
  signed char* projection_bytes = nullptr;
  float* projection_scales = nullptr;
  uint32_t* packed_tiles = nullptr;
  uint8_t* packed_tile_valid = nullptr;
  unsigned* packed_verify_error = nullptr;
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
                                      signed char* output, float* scales,
                                      int width) {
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
  for (int wave = 0; wave < kWaves; ++wave)
    maximum = fmaxf(maximum, maxima[wave]);
  const float scale = maximum > 0.f ? maximum / 127.f : 1.f;
  const float inverse = 1.f / scale;
  if (thread == 0) scales[row] = scale;
  for (int i = thread; i < width; i += kBlock) {
    const int q = __float2int_rn(bf16_to_f32(input[i]) * inverse);
    output[(size_t)row * width + i] =
        static_cast<signed char>(max(-127, min(127, q)));
  }
}

__device__ __forceinline__ unsigned packed_tile_index() {
  return blockIdx.x * kWaves + threadIdx.x / 32;
}

__global__ void pack_bf16_tiles(const uint16_t* src, unsigned pitch,
                                uint32_t* packed, uint8_t* flags,
                                unsigned tiles, unsigned tiles_per_row) {
  const unsigned tile = packed_tile_index();
  if (tile >= tiles) return;
  const unsigned lane = threadIdx.x % 32;
  const unsigned row = tile / tiles_per_row;
  const unsigned group = tile % tiles_per_row;
  const auto* weights =
      src + size_t(row) * pitch + group * kPackedTileValues + lane * 16;
  u4v low{};
  u2v prefix{};
  bool fits = true;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const unsigned word = weights[i];
    const unsigned high_exponent = (word >> 8) & 127u;
    fits &= high_exponent >= 55u && high_exponent <= 62u;
    const unsigned code = ((high_exponent - 55u) & 7u) | ((word >> 12) & 8u);
    low[i / 4] |= (word & 255u) << (8 * (i % 4));
    prefix[i / 8] |= code << (4 * (i % 8));
  }
  const bool wave_fits = __all(fits);
  if (lane == 0) flags[tile] = wave_fits;
  if (!wave_fits) return;
  auto* payload = packed + size_t(tile) * kPackedTileWords;
  reinterpret_cast<u4v*>(payload)[lane] = low;
  reinterpret_cast<u2v*>(payload + 128)[lane] = prefix;
}

__global__ void verify_bf16_tiles(Layer::MatrixView matrix, unsigned tiles,
                                  unsigned tiles_per_row, unsigned* error) {
  const unsigned tile = packed_tile_index();
  if (tile >= tiles) return;
  const unsigned lane = threadIdx.x % 32;
  const unsigned row = tile / tiles_per_row;
  const unsigned group = tile % tiles_per_row;
  u4v decoded[2];
  load_bf16_tile(matrix, row, group, lane, tiles_per_row,
                 matrix.packed_tile_valid[tile], decoded);
  const auto* raw = static_cast<const u4v*>(matrix.data) +
                    size_t(row) * matrix.row_stride_vec + group * 64 + lane * 2;
  for (int i = 0; i < 2; ++i) {
    const u4v expected = raw[i];
    for (int j = 0; j < 4; ++j)
      if (decoded[i][j] != expected[j]) atomicOr(error, 1u);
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
mk_vllm_dense* mk_vllm_dense_create(int n_layers,
                                    const mk_vllm_dense_layer* layers,
                                    const void* tok_embd, const float* out_norm,
                                    const void* cos_sin, int max_pos, char* err,
                                    int err_len, hipStream_t weight_stream,
                                    bool int8_weights) {
  mk_vllm_dense* mk = new mk_vllm_dense();
  int* d_grid = nullptr;
  MK_TRY(hipMalloc(&d_grid, 4), "alloc");
  hipLaunchKernelGGL(mk_vllm_layout_grid, 1, 1, 0, 0, d_grid);
  {
    hipError_t e = hipGetLastError();
    if (e == hipSuccess)
      e = hipMemcpy(&mk->grid, d_grid, 4, hipMemcpyDeviceToHost);
    (void)hipFree(d_grid);
    MK_TRY(e, "layout query (is the library built for this GPU?)");
  }
  // The cooperative launch needs every block resident at once.
  int device = 0, per_mp = 0, mps = 0, cooperative = 0, wave_size = 0;
  MK_TRY(hipGetDevice(&device), "current device");
  MK_TRY(hipOccupancyMaxActiveBlocksPerMultiprocessor(
             &per_mp, int8_weights ? decode<true> : decode<false>, kBlock, 0),
         "occupancy");
  MK_TRY(hipDeviceGetAttribute(&mps, hipDeviceAttributeMultiprocessorCount,
                               device),
         "multiprocessor count");
  MK_TRY(hipDeviceGetAttribute(&cooperative,
                               hipDeviceAttributeCooperativeLaunch, device),
         "cooperative launch");
  MK_TRY(hipDeviceGetAttribute(&wave_size, hipDeviceAttributeWarpSize, device),
         "wave size");
  if (!cooperative || wave_size != 32) {
    snprintf(err, err_len, "device %d requires cooperative launch with wave32",
             device);
    mk_vllm_dense_free(mk);
    return nullptr;
  }
  if (per_mp * mps < mk->grid) {
    snprintf(
        err, err_len,
        "%d blocks must be resident, the GPU admits %d per multiprocessor x %d",
        mk->grid, per_mp, mps);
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
    MK_TRY(hipMalloc(&mk->projection_bytes, weight_count),
           "allocate INT8 weights");
    MK_TRY(hipMalloc(&mk->projection_scales, scale_count * sizeof(float)),
           "allocate INT8 scales");
  }
  constexpr unsigned kTilesPerMatrix = kFF * kTilesPerHiddenRow;
  constexpr unsigned kDownTilesPerRow = kFF / kPackedTileValues;
  static_assert(kHidden * kDownTilesPerRow == kTilesPerMatrix);
  constexpr unsigned kPackedTilesPerLayer =
      3 * kTilesPerMatrix + (kHidden + 2 * kKV * kDim) * kTilesPerHiddenRow;
  const size_t packed_tile_count = size_t(n_layers) * kPackedTilesPerLayer;
  if (!int8_weights) {
    MK_TRY(hipMalloc(&mk->packed_tiles,
                     packed_tile_count * kPackedTileWords * sizeof(uint32_t)),
           "allocate lossless BF16 projection tiles");
    MK_TRY(hipMalloc(&mk->packed_tile_valid, packed_tile_count),
           "allocate packed tile flags");
    MK_TRY(hipMalloc(&mk->packed_verify_error, sizeof(unsigned)),
           "allocate verification flag");
    MK_TRY(hipMemsetAsync(mk->packed_verify_error, 0, sizeof(unsigned),
                          weight_stream),
           "initialize verification flag");
  }
  auto* packed_tiles = mk->packed_tiles;
  auto* packed_flags = mk->packed_tile_valid;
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
        // Python retains the checkpoint weight tensors for the handle's
        // lifetime.
        if (reinterpret_cast<uintptr_t>(source.data) % alignof(u4v) ||
            source.row_stride_vec < static_cast<unsigned>(width / 8))
          return hipErrorInvalidValue;
        packed = {source.data, source.row_stride_vec, nullptr};
        return hipSuccess;
      }
      hipLaunchKernelGGL(mk_vllm_quantize_rows, rows, kBlock, 0, weight_stream,
                         static_cast<const uint16_t*>(source.data),
                         source.row_stride_vec * 8, weights_out, scales_out,
                         width);
      packed = {reinterpret_cast<const PackedInt8*>(weights_out),
                static_cast<uint32_t>(width / 8), scales_out};
      weights_out += (size_t)rows * width;
      scales_out += rows;
      return hipGetLastError();
    };
    MK_TRY(bind_projection(s.q, layer.q, kHidden, kHidden), "bind q weights");
    MK_TRY(bind_projection(s.k, layer.k, kKV * kDim, kHidden),
           "bind k weights");
    MK_TRY(bind_projection(s.v, layer.v, kKV * kDim, kHidden),
           "bind v weights");
    MK_TRY(bind_projection(s.o, layer.o, kHidden, kHidden), "bind o weights");
    MK_TRY(bind_projection(s.gate, layer.gate, kFF, kHidden),
           "bind gate weights");
    MK_TRY(bind_projection(s.up, layer.up, kFF, kHidden), "bind up weights");
    MK_TRY(bind_projection(s.down, layer.down, kHidden, kFF),
           "bind down weights");
    if (!int8_weights) {
      struct Projection {
        Layer::MatrixView* matrix;
        unsigned rows;
        unsigned tiles_per_row;
      };
      const Projection projections[] = {
          {&layer.q, kHidden, kTilesPerHiddenRow},
          {&layer.k, kKV * kDim, kTilesPerHiddenRow},
          {&layer.v, kKV * kDim, kTilesPerHiddenRow},
          {&layer.gate, kFF, kTilesPerHiddenRow},
          {&layer.up, kFF, kTilesPerHiddenRow},
          {&layer.down, kHidden, kDownTilesPerRow},
      };
      for (const auto& [matrix, rows, tiles_per_row] : projections) {
        const unsigned tiles = rows * tiles_per_row;
        const unsigned pack_blocks = (tiles + kWaves - 1) / kWaves;
        matrix->packed_tiles = packed_tiles;
        matrix->packed_tile_valid = packed_flags;
        hipLaunchKernelGGL(pack_bf16_tiles, pack_blocks, kBlock, 0,
                           weight_stream,
                           static_cast<const uint16_t*>(matrix->data),
                           matrix->row_stride_vec * 8, packed_tiles,
                           packed_flags, tiles, tiles_per_row);
        MK_TRY(hipGetLastError(), "pack BF16 projection");
        hipLaunchKernelGGL(verify_bf16_tiles, pack_blocks, kBlock, 0,
                           weight_stream, *matrix, tiles, tiles_per_row,
                           mk->packed_verify_error);
        MK_TRY(hipGetLastError(), "verify BF16 projection");
        packed_tiles += size_t(tiles) * kPackedTileWords;
        packed_flags += tiles;
      }
    }
    hl[l] = layer;
    if (kQKNorm && (!s.q_norm || !s.k_norm)) {
      snprintf(err, err_len,
               "layer %d: this model needs the per-head Q/K norm weights", l);
      mk_vllm_dense_free(mk);
      return nullptr;
    }
  }
  MK_TRY(hipStreamSynchronize(weight_stream), "prepare projection rows");
  if (!int8_weights) {
    unsigned mismatch = 0;
    MK_TRY(hipMemcpy(&mismatch, mk->packed_verify_error, sizeof(mismatch),
                     hipMemcpyDeviceToHost),
           "read BF16 verification flag");
    if (mismatch) {
      snprintf(err, err_len, "lossless BF16 projection verification failed");
      mk_vllm_dense_free(mk);
      return nullptr;
    }
  }
  MK_TRY(hipMalloc(&mk->d_layers, hl.size() * sizeof(Layer)), "alloc");
  MK_TRY(hipMemcpy(mk->d_layers, hl.data(), hl.size() * sizeof(Layer),
                   hipMemcpyHostToDevice),
         "upload");
  MK_TRY(hipMalloc(&mk->x, kHidden * 4), "alloc");
  MK_TRY(hipMalloc(&mk->q, kHidden * 4), "alloc");
  MK_TRY(hipMalloc(&mk->k, kKV * kDim * 4), "alloc");
  MK_TRY(hipMalloc(&mk->v, kKV * kDim * 4), "alloc");
  MK_TRY(hipMalloc(&mk->ffn, kFF * 4), "alloc");
  MK_TRY(hipMalloc(&mk->part_acc, (size_t)kHeads * kMaxSplits * kDim * 4),
         "alloc");
  MK_TRY(hipMalloc(&mk->part_m, kHeads * kMaxSplits * 4), "alloc");
  MK_TRY(hipMalloc(&mk->part_l, kHeads * kMaxSplits * 4), "alloc");
  MK_TRY(hipMalloc(&mk->kcache, n_layers * sizeof(uint16_t*)), "alloc");
  MK_TRY(hipMalloc(&mk->vcache, n_layers * sizeof(uint16_t*)), "alloc");
  MK_TRY(hipMalloc(&mk->bar_count, 8), "alloc");
  MK_TRY(hipMemset(mk->bar_count, 0, 8), "memset");
  MK_TRY(hipHostMalloc((void**)&mk->keepalive, 64, hipHostMallocCoherent),
         "pinned alloc");
  MK_TRY(hipHostMalloc((void**)&mk->status, 64, hipHostMallocCoherent),
         "pinned alloc");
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
int mk_vllm_dense_bind(mk_vllm_dense* mk, void* const* k_cache,
                       void* const* v_cache, int block_size, int num_blocks,
                       bool rdna_kv) {
  mk->bound = false;
  if (block_size < 16 || (block_size & (block_size - 1)) || num_blocks <= 0 ||
      (rdna_kv && block_size != 16))
    return 1;
  int shift = 0;
  while ((1u << shift) < unsigned(block_size)) shift++;
  if (hipMemcpy(mk->kcache, k_cache, mk->n_layers * sizeof(void*),
                hipMemcpyHostToDevice) != hipSuccess)
    return 2;
  if (hipMemcpy(mk->vcache, v_cache, mk->n_layers * sizeof(void*),
                hipMemcpyHostToDevice) != hipSuccess)
    return 2;
  mk->a.block_shift = shift;
  mk->a.num_blocks = num_blocks;
  mk->a.rdna_kv = rdna_kv;
  mk->bound = true;
  return 0;
}

// Enqueues one decode step on `stream`: reads input_ids[0], positions[0],
// block_table[0][:], slot_mapping[0] and seq_lens[0] on the device and writes
// the final hidden state (BF16 [hidden]) to out_hidden.
int mk_vllm_dense_launch(mk_vllm_dense* mk, const int* input_ids,
                         const long long* positions, const int* block_table,
                         int block_table_cols, const long long* slot_mapping,
                         const int* seq_lens, void* out_hidden,
                         hipStream_t stream, const bool* is_padding = nullptr) {
  if (!mk->bound || (mk->status && *mk->status)) return 1;
  if (hipMemsetAsync(mk->bar_count, 0, sizeof(*mk->bar_count), stream) !=
      hipSuccess)
    return 1;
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

// The sticky native failure flag (nonzero: a step failed and its output is
// garbage).
int mk_vllm_dense_status(mk_vllm_dense* mk) {
  return mk->status ? (int)*mk->status : 0;
}

int mk_vllm_dense_max_ctx() { return kMaxChunk * kMaxSplits; }

void mk_vllm_dense_free(mk_vllm_dense* mk) {
  if (!mk) return;
  for (void* p :
       {(void*)mk->packed_tiles, (void*)mk->packed_tile_valid,
        (void*)mk->packed_verify_error, (void*)mk->projection_bytes,
        (void*)mk->projection_scales, (void*)mk->d_layers, (void*)mk->x,
        (void*)mk->q, (void*)mk->k, (void*)mk->v, (void*)mk->ffn,
        (void*)mk->part_acc, (void*)mk->part_m, (void*)mk->part_l,
        (void*)mk->kcache, (void*)mk->vcache, (void*)mk->bar_count})
    if (p) (void)hipFree(p);
  for (void* p : {(void*)mk->keepalive, (void*)mk->status})
    if (p) (void)hipHostFree(p);
  delete mk;
}

}  // extern "C"

namespace mk_dense_impl {

constexpr int kVocabularySize = 151936;

__global__ __launch_bounds__(kBlock) void vocab_projection(
    Layer::MatrixView weights, const uint16_t* input, uint16_t* output) {
  __shared__ uint16_t activation[kHidden] __attribute__((aligned(16)));
  for (int i = threadIdx.x; i < kHidden; i += kBlock) activation[i] = input[i];
  __syncthreads();
  const int row = blockIdx.x * kWaves + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (row >= kVocabularySize) return;
  const float result = stock_bf16_row<kHidden, true>(weights, row, activation);
  if (lane == 31) output[row] = f32_to_bf16(result);
}

inline hipError_t pack_vocab(const void* weights, void* payload, void* flags,
                             void* mismatch, hipStream_t stream) {
  constexpr unsigned tiles = kVocabularySize * kTilesPerHiddenRow;
  constexpr unsigned blocks = (tiles + kWaves - 1) / kWaves;
  auto* packed = static_cast<uint32_t*>(payload);
  auto* tile_flags = static_cast<uint8_t*>(flags);
  auto* error = static_cast<unsigned*>(mismatch);
  hipLaunchKernelGGL(pack_bf16_tiles, blocks, kBlock, 0, stream,
                     static_cast<const uint16_t*>(weights), kHidden, packed,
                     tile_flags, tiles, kTilesPerHiddenRow);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  const Layer::MatrixView view{weights, kHidden / 8, nullptr, packed,
                               tile_flags};
  hipLaunchKernelGGL(verify_bf16_tiles, blocks, kBlock, 0, stream, view, tiles,
                     kTilesPerHiddenRow, error);
  return hipGetLastError();
}

inline hipError_t project_vocab(const void* weights, const void* payload,
                                const void* flags, const void* input,
                                void* output, hipStream_t stream) {
  const Layer::MatrixView view{weights, kHidden / 8, nullptr,
                               static_cast<const uint32_t*>(payload),
                               static_cast<const uint8_t*>(flags)};
  constexpr unsigned blocks = (kVocabularySize + kWaves - 1) / kWaves;
  hipLaunchKernelGGL(vocab_projection, blocks, kBlock, 0, stream, view,
                     static_cast<const uint16_t*>(input),
                     static_cast<uint16_t*>(output));
  return hipGetLastError();
}

}  // namespace mk_dense_impl
