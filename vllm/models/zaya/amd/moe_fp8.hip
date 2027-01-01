// ZAYA top-1 MoE (16 experts, K = I = 2048, SiLU gate|up) for gfx950: FP8 weights
// streamed HBM -> VGPR, MXFP8 activations, one 32-row block of an expert's rows per
// workgroup.
//
// Weights: E4M3 with one FP32 scale per (expert, output column), applied in the
// FP32 epilogue, in a fragment layout: for expert e, [n / 32][k / 64][half][piece]
// [n % 32][16 bytes]. Lane l (column n0 + l % 32, k half l / 32) reads its 32-byte
// MFMA fragment as two 16-byte pieces. Stage 1's w1 rows are gate/up interleaved
// per 64 columns, so a workgroup's 64 gate and 64 up columns are one 128-row tile.
// Activations: E4M3 with one E8M0 scale per (row, 64 k), gathered per 128-k chunk
// into a double-buffered LDS tile. The prologue quantizes the hidden rows; stage 1's
// epilogue quantizes its output. An expert's only block reads its weights with
// non-temporal loads; experts with more blocks keep them cached for the next one.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace zaya_moe {

typedef __bf16 bf16;
typedef float v16f __attribute__((ext_vector_type(16)));
typedef int v8i32 __attribute__((ext_vector_type(8)));
typedef unsigned u4v __attribute__((ext_vector_type(4)));

constexpr int E = 16;
constexpr int BLOCK_ROWS = 32;       // rows per block: one 32-row MFMA tile
constexpr int MAX_ROWS = 16384;      // rows per call (sizes the block table and workspaces)
constexpr int MAXB = MAX_ROWS / BLOCK_ROWS + E + 8;
constexpr int ROUND_BLOCKS = 8;      // block count rounded up to whole workgroups per CU
constexpr int NWAVES = 4, THREADS = 64 * NWAVES;
constexpr int KSTEP = 64;            // k per FP8 MFMA
constexpr int KC = 128, SPC = KC / KSTEP;   // k per LDS chunk, MFMA steps per chunk
constexpr int AROW = KC + 16;        // A tile row stride: conflict-free 16-byte column reads
constexpr int ABUFS = 2;
constexpr int SBLK = 64;             // activation scale block (k)
constexpr int NSB = KC / SBLK;       // scale blocks per chunk row
constexpr int DEPTH = 3;             // weight steps in flight per wave (2 KB each)
constexpr float FP8_MAX = 448.f;

struct Block { int e, row_off, nrows, single; };   // single: the expert's only block

__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

// ------------------------------------------------------------------ routing
// Block list from the per-expert counts: experts by count, descending (LPT), with
// ceil(c / BLOCK_ROWS) blocks each, then the count rounded up to a multiple of
// ROUND_BLOCKS by halving the largest block. Whole-workgroup call.
__device__ __forceinline__ void build_blocks(const int* s_cnt, const int* s_order, int* s_off,
                                             Block* s_blk, int* s_nb) {
  if (threadIdx.x == 0) {
    int nb = 0;
    for (int r = 0; r < E; ++r) {
      s_off[r] = nb;
      nb += (s_cnt[s_order[r]] + BLOCK_ROWS - 1) / BLOCK_ROWS;
    }
    s_off[E] = nb;
  }
  __syncthreads();
  if (threadIdx.x < E) {
    const int r = threadIdx.x, e = s_order[r], c = s_cnt[e];
    int nb = s_off[r];
    for (int off = 0; off < c; off += BLOCK_ROWS, ++nb)
      s_blk[nb] = Block{e, off, min(BLOCK_ROWS, c - off), c <= BLOCK_ROWS};
  }
  __syncthreads();
  if (threadIdx.x < 64) {
    const int lane = threadIdx.x;
    int nb = s_off[E];
    const int target = min((nb + ROUND_BLOCKS - 1) / ROUND_BLOCKS * ROUND_BLOCKS, MAXB);
    while (nb < target) {
      const int v = (lane < nb) ? s_blk[lane].nrows : 0;
      int m = v;
      for (int d = 32; d > 0; d >>= 1) m = max(m, __shfl_xor(m, d, 64));
      if (m <= 32) break;
      const int j = __builtin_ctzll(__ballot(v == m));
      if (lane == j) {
        const int first = ((m / 2 + 31) / 32) * 32;
        s_blk[nb] = s_blk[j];
        s_blk[nb].row_off += first;
        s_blk[nb].nrows = m - first;
        s_blk[j].nrows = first;
      }
      ++nb;
      __builtin_amdgcn_wave_barrier();
    }
    if (lane == 0) *s_nb = nb;
  }
  __syncthreads();
}

// counts[e], rows[e * M + slot] and the block table. Routing workgroup g of G takes
// rows [g * THREADS, (g + 1) * THREADS) and reserves its slots with one atomic add per
// expert on acc; the last to finish builds the block table and clears acc and done for
// the next call. Row order within an expert follows that timing; the outputs do not.
__device__ __forceinline__ void route(const int32_t* ids, int M, int g, int G, int* acc,
                                      unsigned* done, int* counts, int* rows, Block* blocks,
                                      int* num_blocks) {
  constexpr int NW = THREADS / 64;
  __shared__ int s_cnt[E], s_order[E], s_off[E + 1], s_nb;
  __shared__ int s_wcnt[NW][E];
  __shared__ bool s_last;
  __shared__ Block s_blk[MAXB];
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  const unsigned long long lt = (lane == 63) ? ~0ull >> 1 : ((1ull << lane) - 1ull);
  const int t = g * THREADS + threadIdx.x;
  const int e = (t < M) ? ids[t] : -1;
  int slot_in_wave = 0;
#pragma unroll
  for (int x = 0; x < E; ++x) {
    const unsigned long long b = __ballot(e == x);
    if (lane == 0) s_wcnt[wave][x] = __popcll(b);
    if (e == x) slot_in_wave = __popcll(b & lt);
  }
  __syncthreads();
  if (threadIdx.x < E) {   // exclusive prefix over waves on top of this workgroup's base
    const int x = threadIdx.x;
    int n = 0;
    for (int w = 0; w < NW; ++w) n += s_wcnt[w][x];
    int run = G > 1 ? __hip_atomic_fetch_add(acc + x, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0;
    for (int w = 0; w < NW; ++w) {
      const int c = s_wcnt[w][x];
      s_wcnt[w][x] = run;
      run += c;
    }
    s_cnt[x] = n;
  }
  __syncthreads();
  if (e >= 0 && e < E) rows[e * M + s_wcnt[wave][e] + slot_in_wave] = t;
  if (G > 1) {
    if (threadIdx.x == 0)
      s_last = __hip_atomic_fetch_add(done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == (unsigned)G - 1;
    __syncthreads();
    if (!s_last) return;
    if (threadIdx.x < E)
      s_cnt[threadIdx.x] = __hip_atomic_exchange(acc + threadIdx.x, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (threadIdx.x == 0) __hip_atomic_store(done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
  }
  if (threadIdx.x < E) {
    const int e = threadIdx.x, c = s_cnt[e];
    int rank = 0;
    for (int j = 0; j < E; ++j) rank += (s_cnt[j] > c) || (s_cnt[j] == c && j < e);
    s_order[rank] = e;
    counts[e] = c;
  }
  __syncthreads();
  build_blocks(s_cnt, s_order, s_off, s_blk, &s_nb);
  if (threadIdx.x == 0) *num_blocks = s_nb;
  for (int i = threadIdx.x; i < s_nb; i += blockDim.x) blocks[i] = s_blk[i];
}

// ------------------------------------------------------------------ MXFP8 quantization
// MX shared exponent for a block max: floor(log2 amax) - 8, so the block max lands
// in [256, 512) and saturates at 448
__device__ __forceinline__ int e8m0_of(float amax) {
  const int e = (int)((__float_as_uint(amax) >> 23) & 0xffu) - 127 - 8;
  return (amax > 0.f) ? max(e, -127) : -127;
}
__device__ __forceinline__ float inv_of(int e) { return __uint_as_float((unsigned)(127 - e) << 23); }

__device__ __forceinline__ uint2 pack8_fp8(const float* v, float inv) {
  float x[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] = fminf(fmaxf(v[i] * inv, -FP8_MAX), FP8_MAX);
  unsigned q0 = __builtin_amdgcn_cvt_pk_fp8_f32(x[0], x[1], 0, false);
  q0 = __builtin_amdgcn_cvt_pk_fp8_f32(x[2], x[3], q0, true);
  unsigned q1 = __builtin_amdgcn_cvt_pk_fp8_f32(x[4], x[5], 0, false);
  q1 = __builtin_amdgcn_cvt_pk_fp8_f32(x[6], x[7], q1, true);
  return make_uint2(q0, q1);
}

// Eight values per thread; the 8 consecutive lanes of a 64-value block share one
// E8M0 (three xor-shuffles). Returns the packed bytes, *e the block exponent.
__device__ __forceinline__ uint2 quant8(const float* v, int* e) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(amax, __shfl_xor(amax, 1, 64));
  amax = fmaxf(amax, __shfl_xor(amax, 2, 64));
  amax = fmaxf(amax, __shfl_xor(amax, 4, 64));
  *e = e8m0_of(amax);
  return pack8_fp8(v, inv_of(*e));
}

// Thread t quantizes k 8t..8t+7 (w4, BF16) of hidden row r into x8 / xs.
template <int K>
__device__ __forceinline__ void quant_piece(uint4 w4, long r, unsigned char* x8, unsigned char* xs) {
  static_assert(K == 8 * THREADS);
  const int t = threadIdx.x;
  const unsigned w[4] = {w4.x, w4.y, w4.z, w4.w};
  float v[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[2 * i] = __uint_as_float(w[i] << 16);
    v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
  int e;
  *(uint2*)(x8 + r * K + t * 8) = quant8(v, &e);
  if ((t & 7) == 0) xs[r * (K / SBLK) + t / 8] = (unsigned char)(e + 127);
}

// Blocks 0..G-1 route THREADS rows each (G = ceil(M / THREADS)); blocks G..G+M-1
// quantize one hidden row each.
template <int K>
__global__ void __launch_bounds__(THREADS) route_quant(const bf16* x, long x_stride,
                                                       unsigned char* x8, unsigned char* xs,
                                                       const int32_t* ids, int M, int* acc,
                                                       unsigned* done, int* counts, int* rows,
                                                       Block* blocks, int* num_blocks) {
  const int G = (M + THREADS - 1) / THREADS;
  if (blockIdx.x < (unsigned)G) {
    route(ids, M, blockIdx.x, G, acc, done, counts, rows, blocks, num_blocks);
    return;
  }
  const int r = blockIdx.x - G;
  quant_piece<K>(*(const uint4*)(x + (long)r * x_stride + threadIdx.x * 8), r, x8, xs);
}

// The stage workgroup's block and its rows in s_rows (-1 past them; read after a barrier). From the route kernel's
// table, or for calls of at most BLOCK_ROWS rows (ids given, no route kernel) expert blockIdx.y's rows straight from
// the routing, by one ballot: each expert's rows fit one block. No rows: nothing to do.
__device__ __forceinline__ Block stage_block(const int32_t* ids, const int* rows, int M, const Block* blocks,
                                             const int* num_blocks, int* s_rows) {
  const int bi = blockIdx.y, tid = threadIdx.x;
  if (ids == nullptr) {
    if (bi >= *num_blocks) return Block{0, 0, 0, 0};
    const Block b = blocks[bi];
    if (tid < BLOCK_ROWS) s_rows[tid] = (tid < b.nrows) ? rows[(long)b.e * M + b.row_off + tid] : -1;
    return b;
  }
  const int lane = tid & 63;
  const bool mine = lane < M && ids[lane] == bi;
  const unsigned long long hit = __ballot(mine);
  const int n = __popcll(hit);
  if (tid < 64) {
    if (mine) s_rows[__popcll(hit & ((1ull << lane) - 1ull))] = lane;
    if (lane >= n && lane < BLOCK_ROWS) s_rows[lane] = -1;
  }
  return Block{bi, 0, n, 1};
}

// ------------------------------------------------------------------ streaming GEMM core
__device__ __forceinline__ unsigned vgpr_const(unsigned c) {
  unsigned r;
  asm volatile("v_mov_b32 %0, %1" : "=v"(r) : "s"(c));
  return r;
}

// One workgroup, one block of rows, NW waves each owning 32 output columns over the
// full K. The A tile for chunk kc + 1 is gathered while chunk kc multiplies; the B
// ring holds DEPTH MFMA steps, slot (SLOT0 + st) % DEPTH for step kc * SPC + st.
template <int K, int NW>
struct Core {
  static constexpr int NSTEPS = K / KSTEP, NCHUNK = K / KC, NT = 64 * NW;
  static constexpr int NSBT = K / SBLK;                  // scale bytes per row
  static constexpr int PP = KC / 16, AJ = BLOCK_ROWS * PP / NT;   // 16-byte pieces
  static_assert(BLOCK_ROWS * PP % NT == 0 && BLOCK_ROWS * NSB <= NT);
  static_assert(NCHUNK % 6 == 0 || NCHUNK % 6 == 2 || NCHUNK % 6 == 4);
  static_assert(NSBT % 16 == 0);

  const unsigned char* act8; const unsigned char* acts;  // [rows][K], [rows][NSBT]
  const unsigned char* W;                                // the expert's fragments
  const int* s_rows;
  unsigned char (*s_A)[BLOCK_ROWS][AROW];
  unsigned char (*s_S)[BLOCK_ROWS][NSB];
  unsigned char (*s_ST)[NSBT];
  int n0, tid, half, l32;
  bool prioritize;

  template <bool NT>
  __device__ __forceinline__ v8i32 ldB(int s) const {
    const int n = n0 + l32;
    const u4v* p = (const u4v*)(W + ((long)(n >> 5) * NSTEPS + s) * 2048 + half * 1024 + (n & 31) * 16);
    u4v p0, p1;
    if constexpr (NT) {
      p0 = __builtin_nontemporal_load(p);
      p1 = __builtin_nontemporal_load(p + 32);
    } else {
      p0 = p[0];
      p1 = p[32];
    }
    return v8i32{(int)p0.x, (int)p0.y, (int)p0.z, (int)p0.w, (int)p1.x, (int)p1.y, (int)p1.z, (int)p1.w};
  }
  __device__ __forceinline__ void loadScaleTable() const {
    constexpr int PER_ROW = NSBT / 16;
    for (int q = tid; q < BLOCK_ROWS * PER_ROW; q += NT) {
      const int row = q / PER_ROW, piece = q % PER_ROW, r = s_rows[row];
      *(uint4*)&s_ST[row][piece * 16] =
          (r >= 0) ? *(const uint4*)(acts + (long)r * NSBT + piece * 16) : make_uint4(0, 0, 0, 0);
    }
  }
  __device__ __forceinline__ void loadA(int kc, uint4* st, unsigned* sbyte) const {
#pragma unroll
    for (int j = 0; j < AJ; ++j) {
      const int c = tid + NT * j, row = c / PP, p = c % PP, r = s_rows[row];
      st[j] = (r >= 0) ? *(const uint4*)(act8 + (long)r * K + kc * KC + p * 16) : make_uint4(0, 0, 0, 0);
    }
    if (tid < BLOCK_ROWS * NSB) *sbyte = s_ST[tid / NSB][kc * NSB + tid % NSB];
  }
  __device__ __forceinline__ void storeA(int buf, const uint4* st, unsigned sbyte) const {
#pragma unroll
    for (int j = 0; j < AJ; ++j) {
      const int c = tid + NT * j;
      *(uint4*)&s_A[buf][c / PP][(c % PP) * 16] = st[j];
    }
    if (tid < BLOCK_ROWS * NSB) s_S[buf][tid / NSB][tid % NSB] = (unsigned char)sbyte;
  }
  __device__ __forceinline__ v8i32 fragA(int buf, int st) const {
    const unsigned char* p = &s_A[buf][l32][st * KSTEP + half * 32];
    const uint4 p0 = *(const uint4*)p, p1 = *(const uint4*)(p + 16);
    return v8i32{(int)p0.x, (int)p0.y, (int)p0.z, (int)p0.w, (int)p1.x, (int)p1.y, (int)p1.z, (int)p1.w};
  }
  // A wave that falls behind out-arbitrates the waves ahead of it
  __device__ __forceinline__ void prio(int kc) const {
    if (!prioritize) return;
    if (kc < NCHUNK / 4) __builtin_amdgcn_s_setprio(3);
    else if (kc < NCHUNK / 2) __builtin_amdgcn_s_setprio(2);
    else if (kc < 3 * NCHUNK / 4) __builtin_amdgcn_s_setprio(1);
    else __builtin_amdgcn_s_setprio(0);
  }
  template <bool NT, int BUF, int SLOT0>
  __device__ __forceinline__ void chunk(int kc, v8i32* ring, uint4* st, unsigned* sbyte, v16f& acc,
                                        unsigned sb) const {
    if (kc + 1 < NCHUNK) loadA(kc + 1, st, sbyte);
#pragma unroll
    for (int s4 = 0; s4 < SPC; ++s4) {
      const int slot = (SLOT0 + s4) % DEPTH, s = kc * SPC + s4;
      const v8i32 fb = ring[slot];
      if (s + DEPTH < NSTEPS) ring[slot] = ldB<NT>(s + DEPTH);
      const unsigned sa = (unsigned)s_S[BUF][l32][(s4 * KSTEP) / SBLK] * 0x01010101u;
      acc = __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(fragA(BUF, s4), fb, acc, 0, 0, 0, sa, 0, sb);
    }
    if (kc + 1 < NCHUNK) storeA(BUF ^ 1, st, *sbyte);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }
  template <bool NT, int I>   // chunk kc = 6 m + I: tile parity I & 1, first ring slot (SPC * I) % DEPTH
  __device__ __forceinline__ void chunk_i(int kc, v8i32* ring, uint4* st, unsigned* sbyte, v16f& acc,
                                          unsigned sb) const {
    chunk<NT, (I & 1), (SPC * I) % DEPTH>(kc, ring, st, sbyte, acc, sb);
  }
  template <bool NT>
  __device__ __forceinline__ void run(v16f& acc) const {
    v8i32 ring[DEPTH];
    uint4 st[AJ];
    unsigned sbyte = 0;
    const unsigned sb = vgpr_const(0x7f7f7f7fu);   // unit B scale: weight scales go in the epilogue
#pragma unroll
    for (int d = 0; d < DEPTH; ++d) ring[d] = ldB<NT>(d);
    loadScaleTable();
    __syncthreads();
    loadA(0, st, &sbyte);
    storeA(0, st, sbyte);
    __syncthreads();
    int kc = 0;
    for (; kc + 6 <= NCHUNK; kc += 6) {
      prio(kc);
      chunk_i<NT, 0>(kc, ring, st, &sbyte, acc, sb);
      chunk_i<NT, 1>(kc + 1, ring, st, &sbyte, acc, sb);
      chunk_i<NT, 2>(kc + 2, ring, st, &sbyte, acc, sb);
      prio(kc + 3);
      chunk_i<NT, 3>(kc + 3, ring, st, &sbyte, acc, sb);
      chunk_i<NT, 4>(kc + 4, ring, st, &sbyte, acc, sb);
      chunk_i<NT, 5>(kc + 5, ring, st, &sbyte, acc, sb);
    }
    if (kc < NCHUNK) {
      chunk_i<NT, 0>(kc, ring, st, &sbyte, acc, sb);
      chunk_i<NT, 1>(kc + 1, ring, st, &sbyte, acc, sb);
      kc += 2;
    }
    if (kc < NCHUNK) {
      chunk_i<NT, 2>(kc, ring, st, &sbyte, acc, sb);
      chunk_i<NT, 3>(kc + 1, ring, st, &sbyte, acc, sb);
    }
  }
};

// Row of accumulator element i of a lane in the 32x32 MFMA output tile
__device__ __forceinline__ int acc_row(int i, int half) { return 8 * (i >> 2) + 4 * half + (i & 3); }

// ------------------------------------------------------------------ stage 1: a2 = silu(x Wg^T) * (x Wu^T)
struct Stage1Args {
  const bf16* x; long x_stride; const int32_t* ids;   // hidden rows and expert ids: set when stage 1 quantizes
  unsigned char* x8; unsigned char* xs;               // [M][K], [M][K/64]
  unsigned char* a2_8; unsigned char* a2s;            // [M][I], [M][I/64]
  const unsigned char* w1; const float* w1_scale;     // [E][2I*K], [E][2I] (interleaved)
  const int* rows; int M;
  const Block* blocks; const int* num_blocks;
  int I;
};
constexpr int S1_COLS = 64;   // gate (and up) columns per workgroup

// Grid (I / 64, max blocks, or E without the route kernel). Waves 0-1 own the gate columns, 2-3 the up columns.
template <int K>
__global__ void __launch_bounds__(THREADS) moe_stage1(Stage1Args a) {
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, half = lane >> 5, l32 = lane & 31;
  __shared__ int s_rows[BLOCK_ROWS];
  const Block b = stage_block(a.ids, a.rows, a.M, a.blocks, a.num_blocks, s_rows);
  if (b.nrows == 0) return;
  const int c0 = blockIdx.x * S1_COLS;
  const bool is_up = wave >= 2;
  // Core's final barrier retires every input read before the epilogue reuses LDS
  __shared__ __align__(16) union {
    struct {
      unsigned char A[ABUFS][BLOCK_ROWS][AROW];
      unsigned char S[ABUFS][BLOCK_ROWS][NSB];
      unsigned char ST[BLOCK_ROWS][K / SBLK];
    } core;
    struct { float up[2][16][64]; float h[32][S1_COLS + 4]; } epi;
  } lds;
  __syncthreads();
  if (a.ids != nullptr) {  // quantize the block's rows (the expert's other column workgroups store the same bytes)
    for (int i0 = 0; i0 < b.nrows; i0 += 8) {
      uint4 w4[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (i0 + i < b.nrows) w4[i] = *(const uint4*)(a.x + (long)s_rows[i0 + i] * a.x_stride + tid * 8);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (i0 + i < b.nrows) quant_piece<K>(w4[i], s_rows[i0 + i], a.x8, a.xs);
    }
    __syncthreads();
  }
  Core<K, NWAVES> c;
  c.act8 = a.x8; c.acts = a.xs;
  c.W = a.w1 + (long)b.e * (2L * a.I) * K;
  c.s_rows = s_rows; c.s_A = lds.core.A; c.s_S = lds.core.S; c.s_ST = lds.core.ST;
  c.n0 = 2 * c0 + (is_up ? 64 : 0) + 32 * (wave & 1);
  c.tid = tid; c.half = half; c.l32 = l32;
  c.prioritize = true;
  const float sw = a.w1_scale[(long)b.e * (2L * a.I) + c.n0 + l32];
  v16f acc = {};
  b.single ? c.template run<true>(acc) : c.template run<false>(acc);

  __syncthreads();
  if (is_up) {
#pragma unroll
    for (int i = 0; i < 16; ++i) lds.epi.up[wave - 2][i][lane] = acc[i] * sw;
  }
  __syncthreads();
  if (!is_up) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float g = acc[i] * sw, u = lds.epi.up[wave][i][lane];
      lds.epi.h[acc_row(i, half)][32 * wave + l32] = g / (1.0f + __expf(-g)) * u;
    }
  }
  __syncthreads();
  // Thread (row, seg) quantizes 8 of the row's 64 values
  const int row = tid >> 3, seg = tid & 7;
  const int r = (row < b.nrows) ? s_rows[row] : -1;
  int e;
  const uint2 q = quant8(&lds.epi.h[row][seg * 8], &e);
  if (r >= 0) {
    *(uint2*)(a.a2_8 + (long)r * a.I + c0 + seg * 8) = q;
    if (seg == 0) a.a2s[(long)r * (a.I / SBLK) + c0 / SBLK] = (unsigned char)(e + 127);
  }
}

// ------------------------------------------------------------------ stage 2: out = (a2 W2^T) * weight
struct Stage2Args {
  const unsigned char* a2_8; const unsigned char* a2s;   // [M][I], [M][I/64]
  const unsigned char* w2; const float* w2_scale;        // [E][Kout*I], [E][Kout]
  const int32_t* ids;                                    // set when the route kernel did not run
  const int* rows; int M;
  const Block* blocks; const int* num_blocks;
  const float* topk_w;
  bf16* out; long out_stride;
  int Kout;
};
constexpr int S2_WAVES = 4, S2_COLS = 32 * S2_WAVES;

// Grid (Kout / 128, max blocks, or E without the route kernel); K = I, the reduction dimension
template <int K>
__global__ void __launch_bounds__(64 * S2_WAVES) moe_stage2(Stage2Args a) {
  const int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, half = lane >> 5, l32 = lane & 31;
  __shared__ int s_rows[BLOCK_ROWS];
  __shared__ float s_w[BLOCK_ROWS];
  const Block b = stage_block(a.ids, a.rows, a.M, a.blocks, a.num_blocks, s_rows);
  if (b.nrows == 0) return;
  const int c0 = blockIdx.x * S2_COLS;
  __shared__ __align__(16) unsigned char s_A[ABUFS][BLOCK_ROWS][AROW];
  __shared__ unsigned char s_S[ABUFS][BLOCK_ROWS][NSB];
  __shared__ __align__(16) unsigned char s_ST[BLOCK_ROWS][K / SBLK];
  __shared__ __align__(16) float s_P[32][S2_COLS + 4];
  __syncthreads();
  if (tid < BLOCK_ROWS) s_w[tid] = s_rows[tid] >= 0 ? a.topk_w[s_rows[tid]] : 0.f;  // read after Core's barriers
  Core<K, S2_WAVES> c;
  c.act8 = a.a2_8; c.acts = a.a2s;
  c.W = a.w2 + (long)b.e * a.Kout * K;
  c.s_rows = s_rows; c.s_A = s_A; c.s_S = s_S; c.s_ST = s_ST;
  c.n0 = c0 + 32 * wave;
  c.tid = tid; c.half = half; c.l32 = l32;
  c.prioritize = false;
  const float sw = a.w2_scale[(long)b.e * a.Kout + c.n0 + l32];
  v16f acc = {};
  b.single ? c.template run<true>(acc) : c.template run<false>(acc);

  __syncthreads();
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int row = acc_row(i, half);
    s_P[row][32 * wave + l32] = acc[i] * sw * s_w[row];
  }
  __syncthreads();
  for (int q = tid; q < 32 * (S2_COLS / 4); q += 64 * S2_WAVES) {
    const int row = q / (S2_COLS / 4), seg = q % (S2_COLS / 4);
    if (row < b.nrows) {
      const float4 v = *(const float4*)&s_P[row][seg * 4];
      const uint2 packed = make_uint2((unsigned)f2bf(v.x) | ((unsigned)f2bf(v.y) << 16),
                                      (unsigned)f2bf(v.z) | ((unsigned)f2bf(v.w) << 16));
      *(uint2*)((uint16_t*)a.out + (long)s_rows[row] * a.out_stride + c0 + seg * 4) = packed;
    }
  }
}

}  // namespace zaya_moe
