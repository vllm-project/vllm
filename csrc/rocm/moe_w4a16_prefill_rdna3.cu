// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Grouped GEMM for 4-bit group-quantized MoE experts with fp16/bf16
// activations (W4A16) on RDNA3.5 (gfx1151), for prefill-sized batches. It is
// tuned and tested on gfx1151 only, so device code is only generated there.
//
// It computes what the Triton fused_moe_kernel_gptq_awq (int4_w4a16) computes,
// on the same tensors and the same moe_align_block_size routing (BLOCK_M = 64):
//   out[t, :] = x[t / top_k, :] @ W_e^T
// for every pair row t = sorted_token_ids[i], with e = expert_ids[i / BLOCK_M].
// With mul_routed_weight the row is also multiplied by topk_weights[t].
//
// Layouts (the TritonWNA16Experts tensors, no repack):
//   x         [*, K]          fp16 / bf16, rows contiguous and 16-byte aligned
//   w         [E, N, K/2]     uint8, k = 2j in the low nibble of byte j,
//                             16-byte aligned
//   w_scale   [E, N, K/G]     same dtype as x, G a power-of-two multiple of 32
//   w_zp      [E, N/2, K/G]   uint8, n = 2i in the low nibble; absent = 8
//   out       [num_valid, N]  same dtype as x; only listed rows are written
//
// Design (tuned on gfx1151):
//   - One 64-row sorted block x BN columns per workgroup, 4 waves (wave32),
//     each a 32 x BN/2 sub-tile of 16x16x16 WMMAs with fp32 accumulators. A
//     1-D grid runs the N tiles of one block back to back, so the gathered
//     rows of x and the expert's weights are reused from L2.
//   - K steps of 64: x rows and the dequantized weight tile go to one
//     XOR-swizzled LDS buffer; the next step is prefetched into registers.
//   - Dequant is bit-exact with ((float)q - zp) * s rounded once: half2
//     "magic number" arithmetic for fp16; for bf16 an fp32 FMA, or (group a
//     multiple of 64) the exact integer q - zp with the scale applied to an
//     fp32 per-group partial.
//   - Experts with several sorted blocks (large batches) are processed MB = 2
//     or 3 blocks per workgroup with BN = 128, dequantizing each weight tile
//     once per workgroup.
//   - Rows that are all padding skip their WMMAs; blocks of experts owned by
//     other ranks (expert_ids < 0) zero their rows.
//
// gfx11 WMMA fragments (wave32): lane l holds row (A) / column (B) l % 16,
// K = 0..15; accumulator element i of lane l is row 2i + l / 16, column l % 16.

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/Half.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <type_traits>

#include "torch_utils.h"

#if defined(__gfx1151__)
  #define __HIP__MOE_W4A16_GFX1151__
#endif

#if defined(NDEBUG)
  #undef NDEBUG
  #include <assert.h>
  #define UNREACHABLE_CODE assert(false);
  #define NDEBUG
#else
  #define UNREACHABLE_CODE assert(false);
#endif

namespace {

constexpr int BLOCK_M = 64;    // rows per sorted block (moe_align_block_size)
constexpr int BLOCK_N = 64;    // N granularity of the unfused tile
constexpr int BLOCK_K = 32;    // K granularity the host requires
constexpr int MAIN_BK = 64;    // K per main-loop step
constexpr int FUSED_BN = 128;  // N per tile when MB > 1
constexpr int NUM_THREADS = 128;

typedef _Float16 half16_t __attribute__((ext_vector_type(16)));
typedef short short16_t __attribute__((ext_vector_type(16)));
typedef float float8_t __attribute__((ext_vector_type(8)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));  // 16 B native vector

template <typename T>
struct Traits;
template <>
struct Traits<c10::Half> {
  __device__ static inline uint16_t from_float(float f) {
    _Float16 h = (_Float16)f;
    return *reinterpret_cast<uint16_t*>(&h);
  }
  __device__ static inline float to_float(uint16_t u) {
    return (float)*reinterpret_cast<const _Float16*>(&u);
  }
};
template <>
struct Traits<c10::BFloat16> {
  __device__ static inline uint16_t from_float(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFF + ((u >> 16) & 1);  // round to nearest even (inputs are finite)
    return (uint16_t)(u >> 16);
  }
  __device__ static inline float to_float(uint16_t u) {
    return __uint_as_float(((uint32_t)u) << 16);
  }
};

#if defined(__HIP__MOE_W4A16_GFX1151__) || !defined(__HIP_DEVICE_COMPILE__)

// ---------------------------------------------------------------------------
// Int4 dequant (bit-exact vs ((float)q - zp) * s rounded once to T).
//
// Per-group constants are built once per (group, column) by make(); dequant8()
// turns one packed word (8 codes, k = 0..7 in nibbles 0..7) into 4 packed T
// pairs in K order.
//
// fp16: byte j of w holds (n_{2j}, n_{2j+1}). v_perm copies byte j into bytes
//   0 and 2, so n_{2j} sits at bits 0-3 and n_{2j+1} at bits 20-23; one
//   v_and_or with 0x54006400 gives half2(1024 + n_{2j}, 64 + n_{2j+1})
//   exactly. pk_add(-(1024+zp), -(64+zp)) gives the exact integer (q - zp)
//   and pk_mul(s, s) rounds the exact product once.
// bf16 (no packed bf16 VALU on gfx11): a nibble at bit p (p in {8,12,16}) OR
//   0x3F800000 is 1 + q*2^(p-23); fma(a, s*2^(23-p), -(2^(23-p)+zp)*s) =
//   (q-zp)*s exactly in fp32 (the addend has <= 24 significant bits), then
//   one RNE to bf16. No int->float converts.
// ---------------------------------------------------------------------------
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));

template <typename T>
struct Dequant;

template <>
struct Dequant<c10::Half> {
  half2_t neg_off;  // (-(1024 + zp), -(64 + zp))
  half2_t scale;    // (s, s)
  __device__ static inline Dequant make(uint16_t s_bits, int zp) {
    Dequant d;
    _Float16 s = *reinterpret_cast<const _Float16*>(&s_bits);
    d.neg_off = (half2_t){(_Float16)(-(1024 + zp)), (_Float16)(-(64 + zp))};
    d.scale = (half2_t){s, s};
    return d;
  }
  // Unscaled exact (q - zp).
  __device__ static inline Dequant make_int(int zp) {
    Dequant d;
    d.neg_off = (half2_t){(_Float16)(-(1024 + zp)), (_Float16)(-(64 + zp))};
    d.scale = (half2_t){(_Float16)1.0f, (_Float16)1.0f};
    return d;
  }
  template <bool INT = false>
  __device__ inline void dequant8(uint32_t w, uint32_t out[4]) const {
  #pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t t = __builtin_amdgcn_perm(w, w, 0x01010101u * j);
      t = (t & 0x00F0000Fu) | 0x54006400u;
      half2_t h = __builtin_bit_cast(half2_t, t);
      h = h + neg_off;
      if (!INT) h = h * scale;
      out[j] = __builtin_bit_cast(uint32_t, h);
    }
  }
};

template <>
struct Dequant<c10::BFloat16> {
  // Nibble at bit p = 8 + 4i: mul = s*2^(15-4i), add = -(2^(15-4i)+zp)*s.
  float mul[3], add[3];
  __device__ static inline Dequant make(uint16_t s_bits, int zp) {
    Dequant d;
    const float s = __uint_as_float(((uint32_t)s_bits) << 16);
  #pragma unroll
    for (int i = 0; i < 3; i++) {
      const int m = 1 << (15 - 4 * i);
      d.mul[i] = s * (float)m;
      d.add[i] = -((float)(m + zp) * s);
    }
    return d;
  }
  // Unscaled exact (q - zp): small integers, exact after fp32 -> bf16.
  __device__ static inline Dequant make_int(int zp) {
    Dequant d;
  #pragma unroll
    for (int i = 0; i < 3; i++) {
      const int m = 1 << (15 - 4 * i);
      d.mul[i] = (float)m;
      d.add[i] = -(float)(m + zp);
    }
    return d;
  }
  __device__ static inline uint32_t rne_hi(float f) {
    uint32_t u = __float_as_uint(f);
    return u + 0x7FFFu + ((u >> 16) & 1u);
  }
  template <int I>
  __device__ inline float one(uint32_t src) const {
    const uint32_t a = (src & (0xFu << (8 + 4 * I))) | 0x3F800000u;
    return __builtin_fmaf(__uint_as_float(a), mul[I], add[I]);
  }
  template <bool INT = false>
  __device__ inline void dequant8(uint32_t w, uint32_t out[4]) const {
    const uint32_t wl = w << 8;   // k0 @ 8, k1 @ 12
    const uint32_t wr = w >> 12;  // k5 @ 8, k6 @ 12, k7 @ 16
    float f[8];
    f[0] = one<0>(wl);
    f[1] = one<1>(wl);
    f[2] = one<0>(w);
    f[3] = one<1>(w);
    f[4] = one<2>(w);
    f[5] = one<0>(wr);
    f[6] = one<1>(wr);
    f[7] = one<2>(wr);
  #pragma unroll
    for (int j = 0; j < 4; j++) {
      if (INT)
        out[j] = __builtin_amdgcn_perm(__float_as_uint(f[2 * j + 1]),
                                       __float_as_uint(f[2 * j]), 0x07060302u);
      else
        out[j] = __builtin_amdgcn_perm(rne_hi(f[2 * j + 1]), rne_hi(f[2 * j]),
                                       0x07060302u);
    }
  }
};

// Workgroup barrier for LDS hand-off only. __syncthreads() is a
// release/acquire fence at workgroup scope, which on gfx11 also drains vmcnt
// (all outstanding global loads), so register-prefetched loads could never
// stay in flight across it.
__device__ inline void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

typedef uint32_t v8u __attribute__((ext_vector_type(8)));
template <typename T>
__device__ inline float8_t wmma_v(v4u a0, v4u a1, v4u b0, v4u b1, float8_t c) {
  const v8u a = __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7);
  const v8u b = __builtin_shufflevector(b0, b1, 0, 1, 2, 3, 4, 5, 6, 7);
  if constexpr (std::is_same<T, c10::Half>::value)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
        __builtin_bit_cast(half16_t, a), __builtin_bit_cast(half16_t, b), c);
  else
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
        __builtin_bit_cast(short16_t, a), __builtin_bit_cast(short16_t, b), c);
}
#endif  // __HIP__MOE_W4A16_GFX1151__ || !__HIP_DEVICE_COMPILE__

// One workgroup per (sorted 64-row block, BN-column tile). MB > 1: the leader
// of MB consecutive blocks of the same expert takes all of them and
// dequantizes each weight tile once; followers exit. SACC: the weight is
// dequantized to the exact integer q - zp and the group scale is applied to an
// fp32 per-group partial (bf16, group a multiple of BK). PIPE: fully unrolled
// K step with the next fragments issued before the current WMMAs.
template <typename T, bool HAS_ZP, bool MUL_W, int BK, bool SACC, int MB,
          int BN, int PIPE>
__global__ void __launch_bounds__(NUM_THREADS* MB) moe_w4a16_gemm_kernel(
    const uint16_t* __restrict__ A,      // [*, K]
    const uint8_t* __restrict__ B,       // [E, N, K/2]
    const uint16_t* __restrict__ Bs,     // [E, N, K/G]
    const uint8_t* __restrict__ Bz,      // [E, N/2, K/G]
    const float* __restrict__ topk_w,    // [num_valid] (fp32)
    const int* __restrict__ sorted_ids,  // [EM]
    const int* __restrict__ expert_ids,  // [EM / BLOCK_M]
    const int* __restrict__ ntpp,        // [1]
    uint16_t* __restrict__ C,            // [num_valid, N]
    int N, int K, int group_size, int num_valid, int top_k, long stride_am) {
#if defined(__HIP__MOE_W4A16_GFX1151__) || !defined(__HIP_DEVICE_COMPILE__)
  constexpr int NT = NUM_THREADS * MB;  // MB * 4 waves
  constexpr int TM = BLOCK_M * MB;      // rows per workgroup tile
  // K values per loader thread per step (2 threads per row / column).
  constexpr int CH = BK / 2;
  constexpr int NA = CH / 8;  // v4u of A per thread
  static_assert(BK == 64,
                "loader mapping assumes one 32-wide sub-chunk per thread");
  // B-loader threads (the first NTB threads; wave-uniform).
  constexpr int NTB = BN * 2;
  static_assert(NTB <= NT, "BN too wide for this MB");
  constexpr int CPR = BK / 8;  // 16-byte chunks per LDS row
  // 16-wide B fragments per wave (wave tile 32 x BN/2).
  constexpr int NJ = BN / 32;

  const int num_n_blocks = N / BN;
  const int block_m = blockIdx.x / num_n_blocks;
  const int block_n = blockIdx.x - block_m * num_n_blocks;
  const int ntp = ntpp[0];
  if (block_m * BLOCK_M >= ntp) return;

  __shared__ v4u As[TM][CPR];
  __shared__ v4u Bt[BN][CPR];  // dequantized W, [n][k]
  // Fused tiles keep LDS at exactly (TM + BN) * BK * 2 bytes (MB = 2,
  // BN = 128: 32 KB -> 4 WG per WGP): the token ids are re-read from
  // sorted_ids and the run scan borrows As.
  int& s_run = *reinterpret_cast<int*>(&As[0][0]);
  int nmb = 1;  // valid 64-row blocks in this tile
  auto tok = [&](int r) __attribute__((always_inline)) -> int {
    if constexpr (MB == 1)
      return sorted_ids[block_m * BLOCK_M + r];
    else
      return (r >> 6) < nmb ? sorted_ids[block_m * BLOCK_M + r] : num_valid;
  };

  const int tid = threadIdx.x;
  const int expert = expert_ids[block_m];
  if constexpr (MB > 1) {
    // Position of block_m inside its run of equal expert ids (parallel
    // backward scan).
    if (tid == 0) s_run = 0x7fffffff;
    __syncthreads();
    for (int base = 0;; base += NT) {
      const int q = block_m - 1 - base - tid;
      if (q < 0 || expert_ids[q] != expert) atomicMin(&s_run, base + tid);
      __syncthreads();
      const int v = s_run;
      __syncthreads();
      if (v != 0x7fffffff) break;
    }
    const int pos = s_run;
    // A follower block is handled by its leader (uniform exit).
    if (pos % MB) return;
  #pragma unroll
    for (int m = 1; m < MB; m++) {
      const int b = block_m + m;
      if (nmb == m && b * BLOCK_M < ntp && expert_ids[b] == expert) nmb++;
    }
    nmb = __builtin_amdgcn_readfirstlane(nmb);
    __syncthreads();  // s_run (aliases As) is dead before the first tile store
  }

  const int n0 = block_n * BN;
  if (expert < 0) {  // expert not on this rank: zero the valid rows
    for (int idx = tid; idx < TM * BN; idx += NT) {
      int r = idx / BN, c = idx % BN;
      int t = tok(r);
      if (t < num_valid) C[(long)t * N + n0 + c] = 0;
    }
    return;
  }

  const int num_groups = K / group_size;
  const int log2g = __ffs(group_size) - 1;  // group_size is a power of two
  const uint8_t* Be = B + (long)expert * N * (K / 2);
  const uint16_t* Bs_e = Bs + (long)expert * N * num_groups;
  const uint8_t* Bze =
      HAS_ZP ? Bz + (long)expert * (N / 2) * num_groups : nullptr;

  // Loader mapping: 2 threads per A row; the first NTB threads also load B,
  // 2 per column.
  const int ld_row = tid >> 1;
  const int ld_off = (tid & 1) * CH;
  const int c0 = ld_off / 8;
  const int a_tok = tok(ld_row);
  const bool a_valid = a_tok < num_valid;
  const uint16_t* a_src = A + (a_valid ? (long)(a_tok / top_k) * stride_am : 0);
  const bool b_active = NTB == NT || tid < NTB;
  const int lb_col = b_active ? ld_row : 0;
  const int b_n = n0 + lb_col;
  const uint8_t* b_src = Be + (long)b_n * (K / 2);
  const uint16_t* s_src = Bs_e + (long)b_n * num_groups;
  const uint8_t* z_src = HAS_ZP ? Bze + (long)(b_n >> 1) * num_groups : nullptr;
  const int z_shift = (b_n & 1) * 4;

  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int wm = (wave >> 1) * 32;  // wave sub-tile origin in the tile
  const int wn = (wave & 1) * (BN / 2);
  // Wave-uniform skip of all-padding row quadrants.
  const bool w_active = __builtin_amdgcn_readfirstlane(
      (int)(__builtin_amdgcn_ballot_w32(tok(wm + lane) < num_valid) != 0u));
  // ...and of its upper 16-row sub-tile (rows wm+16..wm+31).
  const bool w_full = __builtin_amdgcn_readfirstlane(
      (int)((__builtin_amdgcn_ballot_w32(tok(wm + lane) < num_valid) >> 16) !=
            0u));

  // XOR swizzle of the 16-byte chunk index by (row & 7), so ds_load_b128 is
  // conflict-free.
  auto swz = [](int row, int ch)
                 __attribute__((always_inline)) { return ch ^ (row & 7); };

  constexpr int WB = MB == 3 ? 2 : MB == 2 ? 1 : 4;  // W steps per batch
  v4u ra[NA];
  v4u wb[WB];
  uint16_t rs = 0;
  uint8_t rz = 0;
  // SACC: B is dequantized to the exact unscaled integer (q - zp); the
  // per-column group scale is applied once per group on the fp32 WMMA partial
  // (needs group_size % BK == 0).
  uint16_t rsa[NJ];
  const uint16_t* sa_src[NJ];
  #pragma unroll
  for (int j = 0; j < NJ; j++) {
    rsa[j] = 0;
    sa_src[j] = Bs_e + (long)(n0 + wn + j * 16 + (lane & 15)) * num_groups;
  }

  auto aload = [&](int k0) __attribute__((always_inline)) {
    const int kc = min(k0 + ld_off, K - 32);  // in-bounds; tail masked by B = 0
    const v4u* pa = reinterpret_cast<const v4u*>(a_src + kc);
  #pragma unroll
    for (int i = 0; i < 4; i++) ra[i] = pa[i];
  };
  auto wload =
      [&](int k0) __attribute__((always_inline)) {  // W of steps k0/BK .. +WB-1
        if (b_active) {
  #pragma unroll
          for (int j = 0; j < WB; j++) {
            const int kc = min(k0 + j * BK + ld_off, K - 32);
            wb[j] = *reinterpret_cast<const v4u*>(b_src + kc / 2);
          }
        }
      };
  auto sload = [&](int k0) __attribute__((always_inline)) {
    if (SACC) {
      const int g = min(k0, K - 1) >> log2g;
  #pragma unroll
      for (int j = 0; j < NJ; j++) rsa[j] = sa_src[j][g];
    }
    if (b_active && (!SACC || HAS_ZP)) {
      const int kc = min(k0 + ld_off, K - 32);
      const int g = kc >> log2g;
      if (!SACC) rs = s_src[g];
      if (HAS_ZP) rz = z_src[g];
    }
  };

  auto lstore = [&](int k0) __attribute__((always_inline)) {
  #pragma unroll
    for (int i = 0; i < 4; i++) As[ld_row][swz(ld_row, c0 + i)] = ra[i];
    if (b_active) {
      // K % 32 == 0: sub-chunk all-in or all-out. SACC implies K % BK == 0
      // (no tail).
      const bool kv = k0 + ld_off < K;
      int zp = 8;
      if (HAS_ZP) zp = (rz >> z_shift) & 0xF;
      const Dequant<T> dq = SACC ? Dequant<T>::make_int(zp)
                                 : Dequant<T>::make(kv ? rs : (uint16_t)0, zp);
      uint32_t out[16];
      dq.template dequant8<SACC>(wb[0].x, &out[0]);
      dq.template dequant8<SACC>(wb[0].y, &out[4]);
      dq.template dequant8<SACC>(wb[0].z, &out[8]);
      dq.template dequant8<SACC>(wb[0].w, &out[12]);
  #pragma unroll
      for (int i = 0; i < 4; i++)
        Bt[lb_col][swz(lb_col, c0 + i)] =
            (v4u){out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3]};
  #pragma unroll
      for (int j = 0; j + 1 < WB; j++) wb[j] = wb[j + 1];  // shift the W batch
    }
  };

  float8_t acc[2][NJ];
  float8_t part[SACC ? 2 : 1][SACC ? NJ : 1];
  #pragma unroll
  for (int i = 0; i < 2; i++)
  #pragma unroll
    for (int j = 0; j < NJ; j++) acc[i][j] = (float8_t){};
  #pragma unroll
  for (int i = 0; i < (SACC ? 2 : 1); i++)
  #pragma unroll
    for (int j = 0; j < (SACC ? NJ : 1); j++) part[i][j] = (float8_t){};

  const int fr = lane & 15;
  const v4u* a_lane = &As[wm + fr][0];
  const v4u* b_lane = &Bt[wn + fr][0];
  // NI = number of active 16-row A sub-tiles of this wave (2, or 1 when rows
  // wm+16..wm+31 are all padding: sorted blocks are padded at the tail, so
  // sub-tile 0 is the live one).
  auto ldfrag = [&](auto ni, int u, v4u(&fa)[2][2], v4u(&fb)[NJ][2])
                    __attribute__((always_inline)) {
                      constexpr int NI = decltype(ni)::value;
  #pragma unroll
                      for (int h = 0; h < 2; h++) {
                        const int q = 2 * u + h;
                        const int off = (q & 8) + ((q & 7) ^ (fr & 7));
  #pragma unroll
                        for (int i = 0; i < NI; i++)
                          fa[i][h] = a_lane[i * 16 * CPR + off];
  #pragma unroll
                        for (int j = 0; j < NJ; j++)
                          fb[j][h] = b_lane[j * 16 * CPR + off];
                      }
                    };
  auto mmafrag = [&](auto ni, const v4u(&fa)[2][2],
                     const v4u(&fb)[NJ][2]) __attribute__((always_inline)) {
    constexpr int NI = decltype(ni)::value;
  #pragma unroll
    for (int i = 0; i < NI; i++)
  #pragma unroll
      for (int j = 0; j < NJ; j++) {
        if constexpr (SACC)
          part[i][j] =
              wmma_v<T>(fa[i][0], fa[i][1], fb[j][0], fb[j][1], part[i][j]);
        else
          acc[i][j] =
              wmma_v<T>(fa[i][0], fa[i][1], fb[j][0], fb[j][1], acc[i][j]);
      }
  };
  auto compute = [&](auto ni) __attribute__((always_inline)) {
    constexpr int KSUB = BK / 16;
    if constexpr (PIPE == 0) {  // rolled kk loop, one fragment set (low VGPR)
  #pragma unroll 1
      for (int u = 0; u < KSUB; u++) {
        v4u fa[2][2], fb[NJ][2];
        ldfrag(ni, u, fa, fb);
        mmafrag(ni, fa, fb);
      }
    } else {  // fully unrolled, kk+1 fragments issued before the kk WMMAs
      v4u fa0[2][2], fb0[NJ][2], fa1[2][2], fb1[NJ][2];
      ldfrag(ni, 0, fa0, fb0);
  #pragma unroll
      for (int u = 0; u < KSUB; u += 2) {
        ldfrag(ni, u + 1, fa1, fb1);
        __builtin_amdgcn_sched_barrier(0);
        mmafrag(ni, fa0, fb0);
        __builtin_amdgcn_sched_barrier(0);
        if (u + 2 < KSUB) ldfrag(ni, u + 2, fa0, fb0);
        __builtin_amdgcn_sched_barrier(0);
        mmafrag(ni, fa1, fb1);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  };

  const int nsteps = (K + BK - 1) / BK;
  wload(0);
  sload(0);
  aload(0);
  #pragma unroll 1
  for (int s = 0; s < nsteps; s++) {
    float sc[NJ];
    if (SACC) {
  #pragma unroll
      for (int j = 0; j < NJ; j++) sc[j] = Traits<T>::to_float(rsa[j]);
    }
    if (s > 0) lds_barrier();  // everyone done reading the previous tile
    __builtin_amdgcn_s_setprio(2);
    lstore(s * BK);
    lds_barrier();
    if ((s + 1) % WB == 0) wload((s + 1) * BK);
    sload((s + 1) * BK);
    aload((s + 1) * BK);
    __builtin_amdgcn_s_setprio(0);
    if (w_active) {
      // Skip the all-padding upper 16-row sub-tile. Not with MB = 3: the extra
      // code path would take it past 168 VGPRs, which costs it a wave per SIMD
      // (9 to 8). The register limit is 256.
      if (MB <= 2 && !w_full) {
        compute(std::integral_constant<int, 1>{});
      } else {
        compute(std::integral_constant<int, 2>{});
      }
      if constexpr (SACC) {
        const bool g_last =
            (((s + 1) * BK) & (group_size - 1)) == 0 || s + 1 == nsteps;
        if (g_last) {
  #pragma unroll
          for (int i = 0; i < 2; i++)
  #pragma unroll
            for (int j = 0; j < NJ; j++) {
  #pragma unroll
              for (int e = 0; e < 8; e++)
                acc[i][j][e] =
                    __builtin_fmaf(sc[j], part[i][j][e], acc[i][j][e]);
              part[i][j] = (float8_t){};
            }
        }
      }
    }
  }

  // Epilogue: apply the routing weight and store.
  #pragma unroll
  for (int i = 0; i < 2; i++) {
  #pragma unroll
    for (int e = 0; e < 8; e++) {
      const int r = wm + i * 16 + 2 * e + (lane >> 4);
      const int t = tok(r);
      if (t >= num_valid) continue;
      const float wscale = MUL_W ? topk_w[t] : 1.0f;
  #pragma unroll
      for (int j = 0; j < NJ; j++) {
        const int c = n0 + wn + j * 16 + (lane & 15);
        C[(long)t * N + c] = Traits<T>::from_float(acc[i][j][e] * wscale);
      }
    }
  }
#else
  UNREACHABLE_CODE
#endif
}

template <typename T, bool HAS_ZP, bool MUL_W, bool SACC, int MB, int BN>
void launch_cfg(int num_m_blocks, hipStream_t stream, const uint16_t* A,
                const uint8_t* B, const uint16_t* Bs, const uint8_t* Bz,
                const float* tw, const int* sids, const int* eids,
                const int* ntpp, uint16_t* C, int N, int K, int G, int nv,
                int top_k, long sam) {
  // MB == 1: fully unrolled K step with pipelined fragments; MB > 1: rolled.
  constexpr int PIPE = MB == 1 ? 1 : 0;
  const dim3 grid(num_m_blocks * (N / BN));
  hipLaunchKernelGGL(
      (moe_w4a16_gemm_kernel<T, HAS_ZP, MUL_W, MAIN_BK, SACC, MB, BN, PIPE>),
      grid, dim3(NUM_THREADS * MB), 0, stream, A, B, Bs, Bz, tw, sids, eids,
      ntpp, C, N, K, G, nv, top_k, sam);
}

// Only the configurations the host heuristic selects are instantiated.
template <typename T, bool HAS_ZP, bool MUL_W>
void launch_moe(int fuse, bool sacc, int num_m_blocks, hipStream_t stream,
                const uint16_t* A, const uint8_t* B, const uint16_t* Bs,
                const uint8_t* Bz, const float* tw, const int* sids,
                const int* eids, const int* ntpp, uint16_t* C, int N, int K,
                int G, int nv, int top_k, long sam) {
#define LCFG(SA, MB, BN)                                                       \
  launch_cfg<T, HAS_ZP, MUL_W, SA, MB, BN>(num_m_blocks, stream, A, B, Bs, Bz, \
                                           tw, sids, eids, ntpp, C, N, K, G,   \
                                           nv, top_k, sam)
  constexpr bool kBf16 = std::is_same<T, c10::BFloat16>::value;
  if (fuse > 1) {
    if constexpr (kBf16) {
      if (fuse == 3) {
        LCFG(false, 3, FUSED_BN);
      } else {
        LCFG(false, 2, FUSED_BN);
      }
    } else {
      LCFG(false, 2, FUSED_BN);
    }
  } else if constexpr (kBf16) {
    if (sacc) {
      LCFG(true, 1, BLOCK_N);
    } else {
      LCFG(false, 1, BLOCK_N);
    }
  } else {
    LCFG(false, 1, BLOCK_N);
  }
#undef LCFG
}

bool aligned16(const torch::stable::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.const_data_ptr()) % 16 == 0;
}

}  // namespace

void moe_w4a16_prefill_rdna3(
    torch::stable::Tensor& out, const torch::stable::Tensor& x,
    const torch::stable::Tensor& w, const torch::stable::Tensor& w_scale,
    const std::optional<torch::stable::Tensor>& w_zp,
    const std::optional<torch::stable::Tensor>& topk_weights,
    const torch::stable::Tensor& sorted_token_ids,
    const torch::stable::Tensor& expert_ids,
    const torch::stable::Tensor& num_tokens_post_padded,
    int64_t num_valid_tokens, int64_t top_k, bool mul_routed_weight) {
  using torch::headeronly::ScalarType;
  for (const torch::stable::Tensor* t :
       std::initializer_list<const torch::stable::Tensor*>{
           &out, &x, &w, &w_scale, &sorted_token_ids, &expert_ids,
           &num_tokens_post_padded}) {
    STD_TORCH_CHECK(t->is_cuda(),
                    "moe_w4a16_prefill_rdna3: all tensors must be "
                    "on the GPU");
  }
  STD_TORCH_CHECK(x.scalar_type() == ScalarType::Half ||
                      x.scalar_type() == ScalarType::BFloat16,
                  "moe_w4a16_prefill_rdna3: x must be float16 or bfloat16");
  STD_TORCH_CHECK(
      out.scalar_type() == x.scalar_type() &&
          w_scale.scalar_type() == x.scalar_type(),
      "moe_w4a16_prefill_rdna3: out and w_scale must have the dtype "
      "of x");
  STD_TORCH_CHECK(
      w.scalar_type() == ScalarType::Byte,
      "moe_w4a16_prefill_rdna3: w must be uint8 (two codes per byte)");
  STD_TORCH_CHECK(
      x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 8 == 0,
      "moe_w4a16_prefill_rdna3: x rows must be contiguous and 16-byte "
      "aligned");
  STD_TORCH_CHECK(w.dim() == 3 && w.is_contiguous() && w_scale.dim() == 3 &&
                      w_scale.is_contiguous() && out.is_contiguous(),
                  "moe_w4a16_prefill_rdna3: w, w_scale and out must be "
                  "contiguous");
  // x and w are read as 16-byte vectors; out is written per element.
  STD_TORCH_CHECK(aligned16(x) && aligned16(w),
                  "moe_w4a16_prefill_rdna3: x and w must be 16-byte aligned");
  const int E = w.size(0), N = w.size(1), K = w.size(2) * 2;
  STD_TORCH_CHECK(x.size(1) == K, "moe_w4a16_prefill_rdna3: x must be [*, K]");
  STD_TORCH_CHECK(
      N % BLOCK_N == 0 && K % BLOCK_K == 0,
      "moe_w4a16_prefill_rdna3: N must be a multiple of 64 and K of "
      "32, got N=",
      N, ", K=", K);
  STD_TORCH_CHECK(
      w_scale.size(0) == E && w_scale.size(1) == N && K % w_scale.size(2) == 0,
      "moe_w4a16_prefill_rdna3: w_scale must be [E, N, K/group]");
  const int group_size = K / w_scale.size(2);
  STD_TORCH_CHECK(
      group_size % BLOCK_K == 0 && (group_size & (group_size - 1)) == 0,
      "moe_w4a16_prefill_rdna3: the group size must be a power-of-two "
      "multiple of 32, got ",
      group_size);
  STD_TORCH_CHECK(
      out.dim() >= 1 && out.numel() >= num_valid_tokens * N &&
          out.size(out.dim() - 1) == N,
      "moe_w4a16_prefill_rdna3: out must hold num_valid_tokens rows "
      "of N");
  STD_TORCH_CHECK(sorted_token_ids.scalar_type() == ScalarType::Int &&
                      expert_ids.scalar_type() == ScalarType::Int &&
                      num_tokens_post_padded.scalar_type() == ScalarType::Int,
                  "moe_w4a16_prefill_rdna3: routing tensors must be int32");
  STD_TORCH_CHECK(
      sorted_token_ids.is_contiguous() && expert_ids.is_contiguous() &&
          num_tokens_post_padded.is_contiguous() &&
          num_tokens_post_padded.numel() >= 1,
      "moe_w4a16_prefill_rdna3: routing tensors must be contiguous");
  // Blocks at or past num_tokens_post_padded exit early, so the worst-case
  // sized moe_align_block_size buffers need not be a multiple of 64.
  STD_TORCH_CHECK(sorted_token_ids.numel() >= BLOCK_M,
                  "moe_w4a16_prefill_rdna3: sorted_token_ids is too short");
  const int num_m_blocks = sorted_token_ids.numel() / BLOCK_M;
  // expert_ids holds local expert ids in [0, E), or -1 for experts of other
  // ranks, as moe_align_block_size writes them. The values are not checked
  // here: that would read the tensor back and synchronize with the GPU.
  STD_TORCH_CHECK(expert_ids.numel() >= num_m_blocks,
                  "moe_w4a16_prefill_rdna3: expert_ids must have one entry per "
                  "64-row block of sorted_token_ids");
  STD_TORCH_CHECK(top_k >= 1 && num_valid_tokens >= 1 &&
                      x.size(0) * top_k >= num_valid_tokens,
                  "moe_w4a16_prefill_rdna3: x must have a row for every "
                  "num_valid_tokens / top_k");
  const bool has_zp = w_zp.has_value() && w_zp->numel() > 0;
  if (has_zp) {
    STD_TORCH_CHECK(w_zp->is_cuda() && w_zp->scalar_type() == ScalarType::Byte,
                    "moe_w4a16_prefill_rdna3: w_zp must be a uint8 GPU tensor");
    STD_TORCH_CHECK(w_zp->is_contiguous() && w_zp->dim() == 3 &&
                        w_zp->size(0) == E && w_zp->size(1) == N / 2 &&
                        w_zp->size(2) == w_scale.size(2),
                    "moe_w4a16_prefill_rdna3: w_zp must be [E, N/2, K/group]");
  }
  const float* w_route = nullptr;
  if (mul_routed_weight) {
    STD_TORCH_CHECK(topk_weights.has_value(),
                    "moe_w4a16_prefill_rdna3: mul_routed_weight needs "
                    "topk_weights");
    // Read in place, one weight per (token, expert) pair.
    STD_TORCH_CHECK(
        topk_weights->is_cuda() &&
            topk_weights->scalar_type() == ScalarType::Float &&
            topk_weights->is_contiguous() &&
            topk_weights->numel() >= num_valid_tokens,
        "moe_w4a16_prefill_rdna3: topk_weights must be a contiguous "
        "float32 GPU tensor with num_valid_tokens elements");
    w_route = topk_weights->const_data_ptr<float>();
  }

  // moe_align_block_size sizes sorted_token_ids for the worst case
  // (E * (BLOCK_M - 1) padding rows), about E / 2 blocks more than a typical
  // routing fills; estimate the real block count for the heuristic below.
  const int est_m_blocks = std::min<int>(
      num_m_blocks, (num_valid_tokens + BLOCK_M - 1) / BLOCK_M + E / 2);
  // Multi-block tiles pay off from ~1.5 sorted blocks per expert on average
  // (smaller batches want every workgroup). Three blocks only pay off where
  // dequant is expensive: bf16 with the unscaled-weight path, >= 2.75 blocks.
  const bool sacc =
      x.scalar_type() == ScalarType::BFloat16 && group_size % MAIN_BK == 0;
  int fuse = 1;
  if (N % FUSED_BN == 0 && 2 * est_m_blocks >= 3 * E) {
    fuse = sacc && 4 * est_m_blocks >= 11 * E ? 3 : 2;
  }

  const torch::stable::accelerator::DeviceGuard device_guard(
      x.get_device_index());
  const hipStream_t stream = get_current_cuda_stream(x.get_device_index());
#define LAUNCH(T, ZP, MW)                                                    \
  launch_moe<T, ZP, MW>(                                                     \
      fuse, sacc, num_m_blocks, stream,                                      \
      reinterpret_cast<const uint16_t*>(x.const_data_ptr()),                 \
      w.const_data_ptr<uint8_t>(),                                           \
      reinterpret_cast<const uint16_t*>(w_scale.const_data_ptr()),           \
      has_zp ? w_zp->const_data_ptr<uint8_t>() : nullptr,                    \
      MW ? w_route : nullptr, sorted_token_ids.const_data_ptr<int>(),        \
      expert_ids.const_data_ptr<int>(),                                      \
      num_tokens_post_padded.const_data_ptr<int>(),                          \
      reinterpret_cast<uint16_t*>(out.mutable_data_ptr()), N, K, group_size, \
      static_cast<int>(num_valid_tokens), static_cast<int>(top_k),           \
      x.stride(0))
#define DISPATCH_MW(T, ZP) \
  if (mul_routed_weight) { \
    LAUNCH(T, ZP, true);   \
  } else {                 \
    LAUNCH(T, ZP, false);  \
  }
#define DISPATCH(T)       \
  if (has_zp) {           \
    DISPATCH_MW(T, true)  \
  } else {                \
    DISPATCH_MW(T, false) \
  }
  if (x.scalar_type() == ScalarType::Half) {
    DISPATCH(c10::Half)
  } else {
    DISPATCH(c10::BFloat16)
  }
#undef DISPATCH
#undef DISPATCH_MW
#undef LAUNCH
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}
