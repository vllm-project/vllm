// DEC-K2 (opt-in K31_DECK2_R2DX): k31_attnres_q.cu (PF-K2) + two R2d node-exchange modes (XMODE template):
//   1 PUB: the MXFP8 epilogue's E4M3 words + UE8M0 scale bytes are peer-stored into every node member's shard-GEMM
//     operand at row (member * T + token) (no local output), then one release.sys arrival per token on every
//     member's counter (replaces node_x PublishRows + GatherQuantRows: half the NVLink bytes). BF16 -0.0 -> +0.0
//     before the quantizer, as PublishRows' no_neg_zero (bitwise to today's R2d codes).
//   2 MBX delta: the delta is the FP32 member-order sum (add.rn, one cvt.rn BF16 rounding) of the P partial rows in
//     the R2d reduce mailbox (Lamport poll + re-arm, node_x GatherSum's arithmetic), not a TMA-loaded tensor.
//   3 MBX prefix: block-write layer: the prefix source IS that sum (stored to `prefix` = layer_res).
//   4 PUBL: as 1, but into every member's Lamport codes mailbox [members * cap, 7392 B] (row member * cap + token:
//     7168 E4M3 bytes + 224 UE8M0 bytes, sentinel 0xFFFFFFFF; an all-0xFF E4M3 word = four -NaN codes is stored
//     as 0x7FFFFFFF, scale bytes <= 254) with no fence / arrival; node_x-style readers poll the data itself.
// Base: K31_PF_ATTNRES (PF-K2, opt-in): vLLM csrc/kimi_k3/attn_res_kernel.cu (int-30 .. int-32, unchanged since the
// PF-fusion prototype cluster/pff/attnres_q/attnres_q.cu) with an MXFP8 epilogue in the output-RMSNorm store loop:
// per 32-value block the FlashInfer quantizer arithmetic (UE8M0 scale, inverse, clamp, cvt.rn.satfinite E4M3) on the
// rounded BF16 outputs, E4M3 bytes + one 128x4-swizzled scale byte; optional BF16 store. Built with load_inline and
// vLLM's flags for this file (--use_fast_math: without it the BF16 output is not bitwise).
/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
 */

// Production AttnRes forward for Blackwell (SM100).
//
// Warp-specialized online softmax + residual + RMSNorm:
//   - 1 producer warp issues cp.async.bulk row loads into shared memory.
//   - 8 consumer warps compute reductions and output.
//   - Q=res_weight*rms_weight remains in registers across persistent tokens.
//   - V rows are converted once and cached as FP32 in TMEM between passes.
//
// Integration contract: Kimi K3 H=7168, 0<=num_blocks<=8, and token-major
// block residual storage.


#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <type_traits>

using bf16_t = __nv_bfloat16;


// ---- MXFP8 epilogue helpers (FlashInfer quantization_cute_dsl_utils arithmetic, as k31_situ_mxfp8) ----
__device__ __forceinline__ uint32_t pff_float_to_ue8m0(float value) {
    uint32_t r;
    asm("{\n"
        ".reg .pred p_zero, p_has_mant, p_exp_zero, p_tiny_sub, p_ovf;\n"
        ".reg .u32 bits, exp_biased, mantissa, bump, result;\n"
        "setp.le.f32 p_zero, %1, 0f00000000;\n"
        "mov.b32 bits, %1;\n"
        "shr.b32 exp_biased, bits, 23;\n"
        "and.b32 exp_biased, exp_biased, 255;\n"
        "and.b32 mantissa, bits, 0x7FFFFF;\n"
        "setp.ne.u32 p_has_mant, mantissa, 0;\n"
        "selp.u32 bump, 1, 0, p_has_mant;\n"
        "setp.eq.u32 p_exp_zero, exp_biased, 0;\n"
        "setp.le.u32 p_tiny_sub, mantissa, 0x400000;\n"
        "and.pred p_tiny_sub, p_exp_zero, p_tiny_sub;\n"
        "@p_tiny_sub mov.u32 bump, 0;\n"
        "add.u32 result, exp_biased, bump;\n"
        "setp.gt.u32 p_ovf, result, 254;\n"
        "selp.u32 result, 254, result, p_ovf;\n"
        "selp.u32 %0, 0, result, p_zero;\n"
        "}\n" : "=r"(r) : "f"(value));
    return r;
}
__device__ __forceinline__ float pff_ue8m0_to_inv_scale(uint32_t e) {
    float r;
    asm("{\n"
        ".reg .s32 new_exp;\n"
        ".reg .b32 float_bits;\n"
        ".reg .pred p_zero;\n"
        "setp.eq.u32 p_zero, %1, 0;\n"
        "sub.s32 new_exp, 254, %1;\n"
        "max.s32 new_exp, new_exp, 0;\n"
        "shl.b32 float_bits, new_exp, 23;\n"
        "mov.b32 %0, float_bits;\n"
        "@p_zero mov.b32 %0, 0;\n"
        "}\n" : "=f"(r) : "r"(e));
    return r;
}
__device__ __forceinline__ uint32_t pff_bf16x2_to_fp8x2(uint32_t bf2, float inv_scale) {
    uint32_t r;
    asm("{\n"
        ".reg .b32 lo, hi;\n"
        ".reg .f32 f0, f1;\n"
        ".reg .b16 fp8_pair;\n"
        "and.b32 lo, %1, 0xFFFF;\n"
        "shr.b32 hi, %1, 16;\n"
        "shl.b32 lo, lo, 16;\n"
        "shl.b32 hi, hi, 16;\n"
        "mov.b32 f0, lo;\n"
        "mov.b32 f1, hi;\n"
        "mul.f32 f0, f0, %2;\n"
        "mul.f32 f1, f1, %2;\n"
        "min.f32 f0, f0, 0f43E00000;\n"
        "max.f32 f0, f0, 0fC3E00000;\n"
        "min.f32 f1, f1, 0f43E00000;\n"
        "max.f32 f1, f1, 0fC3E00000;\n"
        "cvt.rn.satfinite.e4m3x2.f32 fp8_pair, f1, f0;\n"
        "cvt.u32.u16 %0, fp8_pair;\n"
        "}\n" : "=r"(r) : "r"(bf2), "f"(inv_scale));
    return r;
}
__device__ __forceinline__ int pff_sf_index_128x4(int row, int col, int padded_cols) {
    return (col % 4) + (col / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + (row / 128) * (128 * padded_cols);
}

// ---- DEC-K2 helpers ----
constexpr int X_MEMBERS = 4;
constexpr uint32_t X_SENT = 0x80000000u;
__device__ __forceinline__ float x_add_rn(float a, float b) {
  float r;
  asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ uint32_t x_pack_rn(float lo, float hi) {
  uint32_t r;
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t x_no_neg_zero(uint32_t w) {
  if ((w & 0xFFFFu) == 0x8000u) w &= 0xFFFF0000u;
  if ((w >> 16) == 0x8000u) w &= 0xFFFFu;
  return w;
}
template <int NW>
__device__ __forceinline__ void x_ld_volatile(const uint32_t* p, uint32_t (&w)[NW]) {
  if constexpr (NW == 4) {
    asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "l"(p) : "memory");
  } else {
    asm volatile("ld.volatile.global.v2.b32 {%0,%1}, [%2];" : "=r"(w[0]), "=r"(w[1]) : "l"(p) : "memory");
  }
}
template <int NW>
__device__ __forceinline__ void x_rearm(uint32_t* p) {
  if constexpr (NW == 4) {
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%1,%1,%1};" :: "l"(p), "r"(X_SENT) : "memory");
  } else {
    asm volatile("st.relaxed.sys.global.v2.u32 [%0], {%1,%1};" :: "l"(p), "r"(X_SENT) : "memory");
  }
}
// NW words (2 BF16 each) at column h of row `row` of the reduce mailbox [members * cap, H]: poll every member's
// fragment until no word is the sentinel, sum in member order (FP32 add.rn), one BF16 rounding; re-arm.
template <int NW>
__device__ __forceinline__ void x_mbx_sum(const bf16_t* box, int cap, int row, int h, uint32_t (&out)[NW]) {
  uint32_t w[X_MEMBERS][NW];
  const uint32_t* base[X_MEMBERS];
  #pragma unroll
  for (int p = 0; p < X_MEMBERS; p++) {
    base[p] = reinterpret_cast<const uint32_t*>(box + ((long long)(p * cap + row)) * 7168 + h);
    x_ld_volatile<NW>(base[p], w[p]);
  }
  uint32_t pending = 0;
  #pragma unroll
  for (int p = 0; p < X_MEMBERS; p++) {
    #pragma unroll
    for (int k = 0; k < NW; k++) pending |= (w[p][k] == X_SENT ? 1u : 0u) << p;
  }
  while (pending) {
    uint32_t again = 0;
    #pragma unroll
    for (int p = 0; p < X_MEMBERS; p++) {
      if ((pending >> p) & 1u) {
        x_ld_volatile<NW>(base[p], w[p]);
        #pragma unroll
        for (int k = 0; k < NW; k++) again |= (w[p][k] == X_SENT ? 1u : 0u) << p;
      }
    }
    pending = again;
  }
  #pragma unroll
  for (int k = 0; k < NW; k++) {
    float lo = __uint_as_float(w[0][k] << 16), hi = __uint_as_float(w[0][k] & 0xFFFF0000u);
    #pragma unroll
    for (int p = 1; p < X_MEMBERS; p++) {
      lo = x_add_rn(lo, __uint_as_float(w[p][k] << 16));
      hi = x_add_rn(hi, __uint_as_float(w[p][k] & 0xFFFF0000u));
    }
    out[k] = x_pack_rn(lo, hi);
  }
  #pragma unroll
  for (int p = 0; p < X_MEMBERS; p++) x_rearm<NW>(const_cast<uint32_t*>(base[p]));
}
#if defined(K31_MBX_ONEROUND) || defined(K31_MBX_TWOROUND)
// GD-MBX form (ii): two fragments (NWA, NWB words) x 4 members loaded before one poll round; same sum / re-arm as x_mbx_sum.
template <int NWA, int NWB>
__device__ __forceinline__ void x_mbx_sum_two(const bf16_t* box, int cap, int row, int ha, int hb, uint32_t (&oa)[NWA],
                                              uint32_t (&ob)[NWB]) {
  uint32_t wa[X_MEMBERS][NWA], wb[X_MEMBERS][NWB];
  const uint32_t* ba[X_MEMBERS];
  const uint32_t* bb[X_MEMBERS];
  #pragma unroll
  for (int p = 0; p < X_MEMBERS; p++) {
    ba[p] = reinterpret_cast<const uint32_t*>(box + ((long long)(p * cap + row)) * 7168 + ha);
    bb[p] = reinterpret_cast<const uint32_t*>(box + ((long long)(p * cap + row)) * 7168 + hb);
    x_ld_volatile<NWA>(ba[p], wa[p]);
    x_ld_volatile<NWB>(bb[p], wb[p]);
  }
  uint32_t pending = 0;
  #pragma unroll
  for (int p = 0; p < X_MEMBERS; p++) {
  #pragma unroll
    for (int k = 0; k < NWA; k++) pending |= (wa[p][k] == X_SENT ? 1u : 0u) << p;
  #pragma unroll
    for (int k = 0; k < NWB; k++) pending |= (wb[p][k] == X_SENT ? 1u : 0u) << (4 + p);
  }
  while (pending) {
    uint32_t again = 0;
  #pragma unroll
    for (int p = 0; p < X_MEMBERS; p++) {
      if ((pending >> p) & 1u) {
        x_ld_volatile<NWA>(ba[p], wa[p]);
  #pragma unroll
        for (int k = 0; k < NWA; k++) again |= (wa[p][k] == X_SENT ? 1u : 0u) << p;
      }
      if ((pending >> (4 + p)) & 1u) {
        x_ld_volatile<NWB>(bb[p], wb[p]);
  #pragma unroll
        for (int k = 0; k < NWB; k++) again |= (wb[p][k] == X_SENT ? 1u : 0u) << (4 + p);
      }
    }
    pending = again;
  }
  #pragma unroll
  for (int k = 0; k < NWA; k++) {
    float lo = __uint_as_float(wa[0][k] << 16), hi = __uint_as_float(wa[0][k] & 0xFFFF0000u);
  #pragma unroll
    for (int p = 1; p < X_MEMBERS; p++) {
      lo = x_add_rn(lo, __uint_as_float(wa[p][k] << 16));
      hi = x_add_rn(hi, __uint_as_float(wa[p][k] & 0xFFFF0000u));
    }
    oa[k] = x_pack_rn(lo, hi);
  }
  #pragma unroll
  for (int k = 0; k < NWB; k++) {
    float lo = __uint_as_float(wb[0][k] << 16), hi = __uint_as_float(wb[0][k] & 0xFFFF0000u);
  #pragma unroll
    for (int p = 1; p < X_MEMBERS; p++) {
      lo = x_add_rn(lo, __uint_as_float(wb[p][k] << 16));
      hi = x_add_rn(hi, __uint_as_float(wb[p][k] & 0xFFFF0000u));
    }
    ob[k] = x_pack_rn(lo, hi);
  }
  #pragma unroll
  for (int p = 0; p < X_MEMBERS; p++) {
    x_rearm<NWA>(const_cast<uint32_t*>(ba[p]));
    x_rearm<NWB>(const_cast<uint32_t*>(bb[p]));
  }
}
#endif
#ifdef K31_MBX_ONEROUND
// GD-MBX form (i) (glue_design, 1-GPU rung GD-MBX-K1): all 3 full slices (NW 4) + the half slice (NW 2) of this
// thread's row fragment, 4 members each, are loaded before any spin: one L2 poll round instead of one per slice.
// Same loads, same FP32 member-order add.rn sum, one BF16 rounding, same re-arm -> bitwise to x_mbx_sum.
__device__ __forceinline__ void x_mbx_sum_all(const bf16_t* box, int cap, int row, const int (&h4)[3], int h2,
                                              uint32_t (&o4)[3][4], uint32_t (&o2)[2]) {
  uint32_t w4[3][X_MEMBERS][4];
  uint32_t w2[X_MEMBERS][2];
  const uint32_t* b4[3][X_MEMBERS];
  const uint32_t* b2[X_MEMBERS];
  #pragma unroll
  for (int s = 0; s < 3; s++) {
  #pragma unroll
    for (int p = 0; p < X_MEMBERS; p++) {
      b4[s][p] = reinterpret_cast<const uint32_t*>(box + ((long long)(p * cap + row)) * 7168 + h4[s]);
      x_ld_volatile<4>(b4[s][p], w4[s][p]);
    }
  }
  #pragma unroll
  for (int p = 0; p < X_MEMBERS; p++) {
    b2[p] = reinterpret_cast<const uint32_t*>(box + ((long long)(p * cap + row)) * 7168 + h2);
    x_ld_volatile<2>(b2[p], w2[p]);
  }
  uint32_t pending = 0;
  #pragma unroll
  for (int s = 0; s < 3; s++) {
  #pragma unroll
    for (int p = 0; p < X_MEMBERS; p++) {
  #pragma unroll
      for (int k = 0; k < 4; k++) pending |= (w4[s][p][k] == X_SENT ? 1u : 0u) << (s * 4 + p);
    }
  }
  #pragma unroll
  for (int p = 0; p < X_MEMBERS; p++) {
  #pragma unroll
    for (int k = 0; k < 2; k++) pending |= (w2[p][k] == X_SENT ? 1u : 0u) << (12 + p);
  }
  while (pending) {
    uint32_t again = 0;
  #pragma unroll
    for (int s = 0; s < 3; s++) {
  #pragma unroll
      for (int p = 0; p < X_MEMBERS; p++) {
        if ((pending >> (s * 4 + p)) & 1u) {
          x_ld_volatile<4>(b4[s][p], w4[s][p]);
  #pragma unroll
          for (int k = 0; k < 4; k++) again |= (w4[s][p][k] == X_SENT ? 1u : 0u) << (s * 4 + p);
        }
      }
    }
  #pragma unroll
    for (int p = 0; p < X_MEMBERS; p++) {
      if ((pending >> (12 + p)) & 1u) {
        x_ld_volatile<2>(b2[p], w2[p]);
  #pragma unroll
        for (int k = 0; k < 2; k++) again |= (w2[p][k] == X_SENT ? 1u : 0u) << (12 + p);
      }
    }
    pending = again;
  }
  #pragma unroll
  for (int s = 0; s < 3; s++) {
  #pragma unroll
    for (int k = 0; k < 4; k++) {
      float lo = __uint_as_float(w4[s][0][k] << 16), hi = __uint_as_float(w4[s][0][k] & 0xFFFF0000u);
  #pragma unroll
      for (int p = 1; p < X_MEMBERS; p++) {
        lo = x_add_rn(lo, __uint_as_float(w4[s][p][k] << 16));
        hi = x_add_rn(hi, __uint_as_float(w4[s][p][k] & 0xFFFF0000u));
      }
      o4[s][k] = x_pack_rn(lo, hi);
    }
  }
  #pragma unroll
  for (int k = 0; k < 2; k++) {
    float lo = __uint_as_float(w2[0][k] << 16), hi = __uint_as_float(w2[0][k] & 0xFFFF0000u);
  #pragma unroll
    for (int p = 1; p < X_MEMBERS; p++) {
      lo = x_add_rn(lo, __uint_as_float(w2[p][k] << 16));
      hi = x_add_rn(hi, __uint_as_float(w2[p][k] & 0xFFFF0000u));
    }
    o2[k] = x_pack_rn(lo, hi);
  }
  #pragma unroll
  for (int s = 0; s < 3; s++) {
  #pragma unroll
    for (int p = 0; p < X_MEMBERS; p++) x_rearm<4>(const_cast<uint32_t*>(b4[s][p]));
  }
  #pragma unroll
  for (int p = 0; p < X_MEMBERS; p++) x_rearm<2>(const_cast<uint32_t*>(b2[p]));
}
#endif
constexpr int XL_ROW = 7392;  // PUBL mailbox row bytes: 7168 codes + 224 scale bytes
__device__ __forceinline__ uint32_t xl_fix(uint32_t w) { return w == 0xFFFFFFFFu ? 0x7FFFFFFFu : w; }
__device__ __forceinline__ void xl_st1(long long a, uint32_t w) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(a), "r"(w) : "memory");
}
__device__ __forceinline__ void xl_st2(long long a, uint32_t w0, uint32_t w1) {
  asm volatile("st.relaxed.sys.global.v2.u32 [%0], {%1,%2};" :: "l"(a), "r"(w0), "r"(w1) : "memory");
}
__device__ __forceinline__ void x_arrive_sys(long long address) {
  asm volatile("{ fence.acq_rel.sys; red.release.sys.global.add.u32 [%0], 1; }" :: "l"(address) : "memory");
}

namespace sm100 {
namespace fwd_prod_v2 {

constexpr int K_TILE = 1024;
constexpr int N_CHUNK_DEFAULT = 4;
constexpr int CHUNK_DEPTH = 2;
constexpr int BLK = 288;  // 1 producer warp + 8 consumer warps
constexpr int CONSUMER_THREADS = BLK - 32;  // 256
constexpr int CONSUMER_WARPS = CONSUMER_THREADS / 32;
constexpr int CONSUMER_GROUPS = 2;  // two 128-thread consumer groups
constexpr int CONSUMER_THREADS_PER_GROUP = CONSUMER_THREADS / CONSUMER_GROUPS;
constexpr int FIRST_USER_NAMED_BARRIER = 8;

__device__ __forceinline__ const bf16_t* residual_addr(
    const bf16_t* block_res, const bf16_t* layer_res, int source, int N,
    int token, int block_stride_m, int block_stride_r, int H) {
  if (source < N - 1) {
    return block_res + static_cast<long long>(token) * block_stride_m +
           source * block_stride_r;
  }
  return layer_res + static_cast<long long>(token) * H;
}

__device__ __forceinline__ uint32_t elect_one_sync() {
  uint32_t pred = 0;
  uint32_t laneid = 0;
  asm volatile(
      "{\n"
      ".reg .b32 %%rx;\n"
      ".reg .pred %%px;\n"
      "     elect.sync %%rx|%%px, %2;\n"
      "@%%px mov.s32 %1, 1;\n"
      "     mov.s32 %0, %%rx;\n"
      "}\n"
      : "+r"(laneid), "+r"(pred)
      : "r"(0xffffffff));
  return pred;
}

__device__ __forceinline__ void mbarrier_init(uint64_t& barrier,
                                              int thread_count) {
  uint32_t const barrier_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(&barrier));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(barrier_addr),
               "r"(thread_count));
}

__device__ __forceinline__ void mbarrier_expect_tx(uint64_t& barrier,
                                                   uint32_t bytes) {
  uint32_t const barrier_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(&barrier));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(
                   barrier_addr),
               "r"(bytes));
}

__device__ __forceinline__ void mbarrier_wait(uint64_t& barrier, int phase) {
  uint32_t const barrier_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(&barrier));
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@p bra DONE;\n"
      "bra WAIT;\n"
      "DONE:\n"
      "}\n" ::"r"(barrier_addr),
      "r"(phase)
      : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t& barrier) {
  uint32_t const barrier_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(&barrier));
  asm volatile(
      "{\n"
      ".reg .b64 state;\n"
      "mbarrier.arrive.shared::cta.b64 state, [%0];\n"
      "}\n" ::"r"(barrier_addr)
      : "memory");
}

__device__ __forceinline__ void fence_mbarrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void named_barrier_sync(uint32_t num_threads,
                                                   uint32_t user_barrier_id) {
  asm volatile(
      "bar.sync %0, %1;" ::"r"(user_barrier_id + FIRST_USER_NAMED_BARRIER),
      "r"(num_threads)
      : "memory");
}

__device__ __forceinline__ void tmem_allocate(int num_columns, uint32_t* dst) {
  uint32_t const dst_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile(
      "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(
          dst_addr),
      "r"(num_columns));
}

__device__ __forceinline__ void tmem_free(uint32_t tmem_ptr, int num_columns) {
  asm volatile(
      "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem_ptr),
      "r"(num_columns));
}

__device__ __forceinline__ void tmem_release_allocation_lock() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
}

__device__ __forceinline__ void tmem_store_wait() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

template <int N, typename T>
__device__ __forceinline__ void tmem_load(uint32_t src_addr, T* dst) {
  uint32_t* values = reinterpret_cast<uint32_t*>(dst);
  if constexpr (N == 8) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32"
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3]),
          "=r"(values[4]), "=r"(values[5]), "=r"(values[6]), "=r"(values[7])
        : "r"(src_addr));
  } else {
    static_assert(N == 4, "AttnRes TMEM helpers support x4 and x8");
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x4.b32"
        "{%0, %1, %2, %3}, [%4];\n"
        : "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3])
        : "r"(src_addr));
  }
}

template <int N, typename T>
__device__ __forceinline__ void tmem_store(uint32_t dst_addr, T* src) {
  uint32_t* values = reinterpret_cast<uint32_t*>(src);
  if constexpr (N == 8) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x8.b32"
        "[%8], {%0, %1, %2, %3, %4, %5, %6, %7};\n" ::"r"(values[0]),
        "r"(values[1]), "r"(values[2]), "r"(values[3]), "r"(values[4]),
        "r"(values[5]), "r"(values[6]), "r"(values[7]), "r"(dst_addr));
  } else {
    static_assert(N == 4, "AttnRes TMEM helpers support x4 and x8");
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32"
        "[%4], {%0, %1, %2, %3};\n" ::"r"(values[0]),
        "r"(values[1]), "r"(values[2]), "r"(values[3]), "r"(dst_addr));
  }
}

__device__ __forceinline__ float2 float2_add(const float2& a, const float2& b) {
  float2 result;
  asm volatile("add.rn.f32x2 %0, %1, %2;\n"
               : "=l"(reinterpret_cast<uint64_t&>(result))
               : "l"(reinterpret_cast<uint64_t const&>(a)),
                 "l"(reinterpret_cast<uint64_t const&>(b)));
  return result;
}

__device__ __forceinline__ float2 float2_mul(const float2& a, const float2& b) {
  float2 result;
  asm volatile("mul.f32x2 %0, %1, %2;\n"
               : "=l"(reinterpret_cast<uint64_t&>(result))
               : "l"(reinterpret_cast<uint64_t const&>(a)),
                 "l"(reinterpret_cast<uint64_t const&>(b)));
  return result;
}

__device__ __forceinline__ float2 float2_fma(const float2& a, const float2& b,
                                             const float2& c) {
  float2 result;
  asm volatile("fma.rn.f32x2 %0, %1, %2, %3;\n"
               : "=l"(reinterpret_cast<uint64_t&>(result))
               : "l"(reinterpret_cast<uint64_t const&>(a)),
                 "l"(reinterpret_cast<uint64_t const&>(b)),
                 "l"(reinterpret_cast<uint64_t const&>(c)));
  return result;
}

template <int NC>
struct FwdSmemPlan {
  alignas(16) uint64_t bar_ready[CHUNK_DEPTH];
  alignas(16) uint64_t bar_consumed[CHUNK_DEPTH];
  alignas(16) uint64_t bar_output_norm_ready;
  alignas(16) float2 ws_stats[CONSUMER_WARPS][NC];
  uint32_t tmem_base;
};

__device__ __forceinline__ void cp_async_bulk(void* smem_dst,
                                              const void* gmem_src, int bytes,
                                              uint64_t& mbar) {
  uint32_t const s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  uint32_t const m = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], "
      "[%1], %2, [%3];\n" ::"r"(s),
      "l"(gmem_src), "r"(bytes), "r"(m)
      : "memory");
}

template <int H, int N, int NC = N_CHUNK_DEFAULT, int B = 1,
          bool RELEASE_TMEM = false, bool STATIC_COMMON_PATH = false,
          bool HAS_OUTPUT_NORM = false, int XMODE = 0>
__global__ void __launch_bounds__(BLK, 1) attn_res_fwd_online_v2_kernel(
    bf16_t* __restrict__ block_res, bf16_t* __restrict__ layer_res,
    const bf16_t* __restrict__ delta, const bf16_t* __restrict__ res_w,
    const bf16_t* __restrict__ rms_w, bf16_t* __restrict__ output, int T,
    int block_stride_m, int block_stride_r, float rms_eps,
    const bf16_t* __restrict__ output_norm_weight, float output_norm_eps,
    int block_write_idx, uint8_t* __restrict__ q_out, uint8_t* __restrict__ q_sf,
    int q_padded_cols, int write_bf16,
    const bf16_t* __restrict__ x_box, int x_cap, const long long* __restrict__ x_pub, int x_row_base) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  constexpr float LOG2_E = 1.4426950408889634f;
  constexpr int N_CHUNK = NC;
  // The two-source specialization only consumes half of the TMEM columns.
  constexpr int TMEM_COLS_ALLOC = NC == 2 ? 128 : 256;
  constexpr int NUM_BUFS = CHUNK_DEPTH * NC;
  constexpr int NHT = H / K_TILE;
  constexpr int SLICES_PER_GROUP =
      (NHT + CONSUMER_GROUPS - 1) / CONSUMER_GROUPS;
  constexpr int VEC = 8;
  constexpr int ACC_PER_THREAD = H == 7168 ? 28 : SLICES_PER_GROUP * VEC;
  constexpr int TMEM_V_COLS_PER_GROUP = SLICES_PER_GROUP * N_CHUNK * VEC;
  constexpr int TMEM_V_COLS_TOTAL = CONSUMER_GROUPS * TMEM_V_COLS_PER_GROUP;
  static_assert(TMEM_V_COLS_TOTAL <= TMEM_COLS_ALLOC);
  static_assert(H >= 4096 && H <= 8192);
  static_assert(H % K_TILE == 0);
  static_assert(!STATIC_COMMON_PATH || HAS_OUTPUT_NORM);
  static_assert(XMODE == 0 || HAS_OUTPUT_NORM);
  static_assert(XMODE != 2 || STATIC_COMMON_PATH);
  static_assert(XMODE != 3 || !STATIC_COMMON_PATH);

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int TB = T * B;
  const int num_ctas = gridDim.x;
  const bool has_delta = STATIC_COMMON_PATH || delta != nullptr;
  const int write_idx = STATIC_COMMON_PATH ? -1 : block_write_idx;
  constexpr int num_chunks = (N + N_CHUNK - 1) / N_CHUNK;

  const int comp_wid = wid - 1;
  const int comp_tid = tid - 32;
  const int group = (comp_wid >= 4) ? 1 : 0;
  const int ct_in_group =
      (comp_tid >= 0) ? (comp_tid & (CONSUMER_THREADS_PER_GROUP - 1)) : -1;
  const int k_local = ct_in_group * VEC;

  constexpr size_t V_BYTES = (size_t)NUM_BUFS * H * sizeof(bf16_t);
  constexpr size_t DELTA_BYTES = (size_t)CHUNK_DEPTH * H * sizeof(bf16_t);
  constexpr size_t OUTPUT_NORM_BYTES =
      HAS_OUTPUT_NORM ? (size_t)H * sizeof(bf16_t) : 0;
  extern __shared__ __align__(16) char smem_raw[];
  bf16_t* v_bufs = reinterpret_cast<bf16_t*>(smem_raw);  // [NUM_BUFS][H]
  bf16_t* delta_bufs = reinterpret_cast<bf16_t*>(smem_raw + V_BYTES);
  bf16_t* output_norm_buf =
      reinterpret_cast<bf16_t*>(smem_raw + V_BYTES + DELTA_BYTES);
  FwdSmemPlan<NC>& plan = *reinterpret_cast<FwdSmemPlan<NC>*>(
      smem_raw + V_BYTES + DELTA_BYTES + OUTPUT_NORM_BYTES);

  auto slot_of = [](long long gci, int n) {
    return (int)(gci % CHUNK_DEPTH) * N_CHUNK + n;
  };
  auto phase_of = [](long long gci) { return (int)((gci / CHUNK_DEPTH) & 1); };
  auto buf_ptr = [&](int slot) -> bf16_t* { return v_bufs + slot * H; };
  auto delta_buf_ptr = [&](int chunk_slot) -> bf16_t* {
    return delta_bufs + chunk_slot * H;
  };

  if (wid == 0 && elect_one_sync()) {
  #pragma unroll
    for (int i = 0; i < CHUNK_DEPTH; i++) {
      mbarrier_init(plan.bar_ready[i], 1);
      mbarrier_init(plan.bar_consumed[i], CONSUMER_WARPS);
    }
    if constexpr (HAS_OUTPUT_NORM) {
      mbarrier_init(plan.bar_output_norm_ready, 1);
    }
    fence_mbarrier_init();
  }

  if (wid == 1) {
    tmem_allocate(TMEM_COLS_ALLOC, &plan.tmem_base);
    if constexpr (RELEASE_TMEM) {
      tmem_release_allocation_lock();
    }
  }
  __syncthreads();

  if constexpr (HAS_OUTPUT_NORM) {
    if (wid == 0 && elect_one_sync()) {
      mbarrier_expect_tx(plan.bar_output_norm_ready, H * (int)sizeof(bf16_t));
      cp_async_bulk(output_norm_buf, output_norm_weight, H * sizeof(bf16_t),
                    plan.bar_output_norm_ready);
    }
  }

  const uint32_t my_v_tmem =
      comp_tid >= 0 ? plan.tmem_base + group * TMEM_V_COLS_PER_GROUP : 0;
  float q_cache[ACC_PER_THREAD];
  if (comp_tid >= 0) {
  #pragma unroll
    for (int si = 0; si < SLICES_PER_GROUP; si++) {
      if constexpr (H == 7168) {
        if (si == SLICES_PER_GROUP - 1) {
          int h_base = 6 * K_TILE + group * (K_TILE / 2) + ct_in_group * 4;
          int2 rms_v = *reinterpret_cast<const int2*>(rms_w + h_base);
          int2 res_v = *reinterpret_cast<const int2*>(res_w + h_base);
          auto* rms2 = reinterpret_cast<__nv_bfloat162*>(&rms_v);
          auto* res2 = reinterpret_cast<__nv_bfloat162*>(&res_v);
  #pragma unroll
          for (int k = 0; k < 2; k++) {
            float2 rf = __bfloat1622float2(rms2[k]);
            float2 sf = __bfloat1622float2(res2[k]);
            q_cache[si * VEC + 2 * k] = rf.x * sf.x;
            q_cache[si * VEC + 2 * k + 1] = rf.y * sf.y;
          }
          continue;
        }
      }
      int dt = si * CONSUMER_GROUPS + group;
      if (dt >= NHT) continue;
      int h_base = dt * K_TILE + k_local;
      int4 rms_v = *reinterpret_cast<const int4*>(rms_w + h_base);
      int4 res_v = *reinterpret_cast<const int4*>(res_w + h_base);
      auto* rms2 = reinterpret_cast<__nv_bfloat162*>(&rms_v);
      auto* res2 = reinterpret_cast<__nv_bfloat162*>(&res_v);
  #pragma unroll
      for (int k = 0; k < 4; k++) {
        float2 rf = __bfloat1622float2(rms2[k]);
        float2 sf = __bfloat1622float2(res2[k]);
        q_cache[si * VEC + 2 * k] = rf.x * sf.x;
        q_cache[si * VEC + 2 * k + 1] = rf.y * sf.y;
      }
    }
  }

  if (wid == 0) {
    if (elect_one_sync()) {
      long long gci = 0;
      bool pdl_waited = false;
      for (int tb = blockIdx.x; tb < TB; tb += num_ctas) {
        const int t = tb / B;
        for (int ci = 0; ci < num_chunks; ci++, gci++) {
          int ns = ci * N_CHUNK;
          int an = min(N_CHUNK, N - ns);
          int chunk_slot = (int)(gci % CHUNK_DEPTH);
          int pc = phase_of(gci);
          mbarrier_wait(plan.bar_consumed[chunk_slot], pc ^ 1);
          int transaction_bytes = an * H * (int)sizeof(bf16_t);
          if (has_delta && XMODE != 2) {
            int prefix_n = N - 1 - ns;
            if (prefix_n >= 0 && prefix_n < an) {
              transaction_bytes += H * (int)sizeof(bf16_t);
            }
          }
          if constexpr (XMODE == 3) {  // the prefix source comes from the reduce mailbox, not memory
            int prefix_n = N - 1 - ns;
            if (prefix_n >= 0 && prefix_n < an) {
              transaction_bytes -= H * (int)sizeof(bf16_t);
            }
          }
          mbarrier_expect_tx(plan.bar_ready[chunk_slot], transaction_bytes);
  #pragma unroll
          for (int n = 0; n < N_CHUNK; n++) {
            if (n >= an) continue;
            int slot = slot_of(gci, n);
            const bf16_t* src =
                residual_addr(block_res, layer_res, ns + n, N, t,
                              block_stride_m, block_stride_r, H);
            if (!has_delta && ns + n == N - 1 && !pdl_waited) {
              cudaGridDependencySynchronize();
              pdl_waited = true;
            }
            if (XMODE == 3 && ns + n == N - 1) continue;
            cp_async_bulk(buf_ptr(slot), src, H * sizeof(bf16_t),
                          plan.bar_ready[chunk_slot]);
          }
          if (has_delta) {
            int prefix_n = N - 1 - ns;
            if (prefix_n >= 0 && prefix_n < an) {
              if (!pdl_waited) {
                cudaGridDependencySynchronize();
                pdl_waited = true;
              }
              if (XMODE != 2)
              cp_async_bulk(delta_buf_ptr(chunk_slot),
                            delta + (long long)tb * H, H * sizeof(bf16_t),
                            plan.bar_ready[chunk_slot]);
            }
          }
        }
      }
      cudaTriggerProgrammaticLaunchCompletion();
    }
  } else {
    float acc32[ACC_PER_THREAD] = {};
    float eps_cache;
    asm volatile("mov.b32 %0, %1;" : "=f"(eps_cache) : "f"(rms_eps));

    long long gci = 0;
    for (int tb = blockIdx.x; tb < TB; tb += num_ctas) {
      float m_running = -FLT_MAX;
      float s_running = 0.f;
  #pragma unroll
      for (int i = 0; i < ACC_PER_THREAD; i++) {
        acc32[i] = 0.f;
      }

  #pragma unroll
      for (int ci = 0; ci < num_chunks; ci++, gci++) {
        int ns = ci * N_CHUNK;
        int an = min(N_CHUNK, N - ns);
        int chunk_slot = (int)(gci % CHUNK_DEPTH);
        int pr = phase_of(gci);
        mbarrier_wait(plan.bar_ready[chunk_slot], pr);

        float2 sq_local[N_CHUNK] = {};
        float2 dot_local[N_CHUNK] = {};
#if defined(K31_MBX_ONEROUND) || defined(K31_MBX_TWOROUND)
        uint32_t mpre4[3][4];
        uint32_t mpre2[2];
        if constexpr (XMODE == 2 && H == 7168) {
          static_assert(SLICES_PER_GROUP == 4 && CONSUMER_GROUPS == 2, "GD-MBX form (i) layout");
          const int pn0 = N - 1 - ns;
          if (pn0 >= 0 && pn0 < an) {
            int h4[3];
  #pragma unroll
            for (int si = 0; si < 3; si++) h4[si] = (si * CONSUMER_GROUPS + group) * K_TILE + k_local;
#ifdef K31_MBX_TWOROUND
            x_mbx_sum_two<4, 4>(x_box, x_cap, tb, h4[0], h4[1], mpre4[0], mpre4[1]);
            x_mbx_sum_two<4, 2>(x_box, x_cap, tb, h4[2], 6 * K_TILE + group * (K_TILE / 2) + ct_in_group * 4, mpre4[2], mpre2);
#else
            x_mbx_sum_all(x_box, x_cap, tb, h4, 6 * K_TILE + group * (K_TILE / 2) + ct_in_group * 4, mpre4, mpre2);
#endif
          }
        }
#endif

        auto pass_A_body = [&](auto AN_TOK) {
          constexpr int AN = decltype(AN_TOK)::value;
  #pragma unroll
          for (int si = 0; si < SLICES_PER_GROUP; si++) {
            if constexpr (H == 7168) {
              if (si == SLICES_PER_GROUP - 1) {
                int h_base =
                    6 * K_TILE + group * (K_TILE / 2) + ct_in_group * 4;
                const float* qv = &q_cache[si * VEC];
  #pragma unroll
                for (int n = 0; n < AN; n++) {
                  int slot = slot_of(gci, n);
                  int2 vp =
                      *reinterpret_cast<const int2*>(buf_ptr(slot) + h_base);
                  auto* v2 = reinterpret_cast<__nv_bfloat162*>(&vp);
                  int prefix_n = N - 1 - ns;
                  if constexpr (XMODE == 3) {
                    if (n == prefix_n) {
                      uint32_t mw[2];
                      x_mbx_sum<2>(x_box, x_cap, tb, h_base, mw);
                      vp = make_int2((int)mw[0], (int)mw[1]);
                      *reinterpret_cast<int2*>(layer_res + (long long)tb * H + h_base) = vp;
                    }
                  }
                  if (n == prefix_n && (has_delta || write_idx >= 0)) {
                    if (has_delta) {
                      const bf16_t* delta_ptr =
                          delta_buf_ptr(chunk_slot) + h_base;
                      uint32_t mw[2];
                      if constexpr (XMODE == 2) {
#if defined(K31_MBX_ONEROUND) || defined(K31_MBX_TWOROUND)
                        mw[0] = mpre2[0]; mw[1] = mpre2[1];
#else
                        x_mbx_sum<2>(x_box, x_cap, tb, h_base, mw);
#endif
                      }
  #pragma unroll
                      for (int j = 0; j < 2; j++) {
                        auto delta2 = *reinterpret_cast<const __nv_bfloat162*>(
                            delta_ptr + 2 * j);
                        if constexpr (XMODE == 2) delta2 = *reinterpret_cast<const __nv_bfloat162*>(&mw[j]);
                        v2[j] = __hadd2(v2[j], delta2);
                      }
                      *reinterpret_cast<int2*>(layer_res + (long long)tb * H +
                                               h_base) = vp;
                    }
                    if (write_idx >= 0) {
                      *reinterpret_cast<int2*>(
                          block_res + (long long)(tb / B) * block_stride_m +
                          write_idx * block_stride_r + h_base) = vp;
                    }
                  }
                  float2 f[2] = {__bfloat1622float2(v2[0]),
                                 __bfloat1622float2(v2[1])};
                  tmem_store<4>(my_v_tmem + (si * N_CHUNK + n) * VEC, f);
                  sq_local[n] = float2_fma(f[0], f[0], sq_local[n]);
                  sq_local[n] = float2_fma(f[1], f[1], sq_local[n]);
                  dot_local[n] =
                      float2_fma(f[0], make_float2(qv[0], qv[1]), dot_local[n]);
                  dot_local[n] =
                      float2_fma(f[1], make_float2(qv[2], qv[3]), dot_local[n]);
                }
                continue;
              }
            }
            int dt = si * CONSUMER_GROUPS + group;
            if (dt >= NHT) continue;
            int h_base = dt * K_TILE + k_local;
            const float* qv = &q_cache[si * VEC];

  #pragma unroll
            for (int n = 0; n < AN; n++) {
              int slot = slot_of(gci, n);
              int4 vp = *reinterpret_cast<const int4*>(buf_ptr(slot) + h_base);
              auto* v2 = reinterpret_cast<__nv_bfloat162*>(&vp);
              int prefix_n = N - 1 - ns;
              if constexpr (XMODE == 3) {
                if (n == prefix_n) {
                  uint32_t mw[4];
                  x_mbx_sum<4>(x_box, x_cap, tb, h_base, mw);
                  vp = make_int4((int)mw[0], (int)mw[1], (int)mw[2], (int)mw[3]);
                  *reinterpret_cast<int4*>(layer_res + (long long)tb * H + h_base) = vp;
                }
              }
              if (n == prefix_n && (has_delta || write_idx >= 0)) {
                if (has_delta) {
                  const bf16_t* delta_ptr = delta_buf_ptr(chunk_slot) + h_base;
                  uint32_t mw[4];
                  if constexpr (XMODE == 2) {
#if defined(K31_MBX_ONEROUND) || defined(K31_MBX_TWOROUND)
#pragma unroll
                    for (int k = 0; k < 4; k++) mw[k] = mpre4[si][k];
#else
                    x_mbx_sum<4>(x_box, x_cap, tb, h_base, mw);
#endif
                  }
  #pragma unroll
                  for (int j = 0; j < VEC / 2; j++) {
                    auto delta2 = *reinterpret_cast<const __nv_bfloat162*>(
                        delta_ptr + 2 * j);
                    if constexpr (XMODE == 2) delta2 = *reinterpret_cast<const __nv_bfloat162*>(&mw[j]);
                    v2[j] = __hadd2(v2[j], delta2);
                  }
                  *reinterpret_cast<int4*>(layer_res + (long long)tb * H +
                                           h_base) = vp;
                }
                if (write_idx >= 0) {
                  *reinterpret_cast<int4*>(
                      block_res + (long long)(tb / B) * block_stride_m +
                      write_idx * block_stride_r + h_base) = vp;
                }
              }
              float2 f[4] = {
                  __bfloat1622float2(v2[0]), __bfloat1622float2(v2[1]),
                  __bfloat1622float2(v2[2]), __bfloat1622float2(v2[3])};
              tmem_store<VEC>(my_v_tmem + (si * N_CHUNK + n) * VEC, f);
  #pragma unroll
              for (int j = 0; j < VEC / 2; j++) {
                sq_local[n] = float2_fma(f[j], f[j], sq_local[n]);
                dot_local[n] = float2_fma(
                    f[j], make_float2(qv[2 * j], qv[2 * j + 1]), dot_local[n]);
              }
            }
          }
        };
        if constexpr (NC == 4) {
          switch (an) {
            case 4:
              pass_A_body(std::integral_constant<int, 4>{});
              break;
            case 3:
              pass_A_body(std::integral_constant<int, 3>{});
              break;
            case 2:
              pass_A_body(std::integral_constant<int, 2>{});
              break;
            case 1:
              pass_A_body(std::integral_constant<int, 1>{});
              break;
            default:
              __builtin_unreachable();
          }
        } else if constexpr (NC == 3) {
          switch (an) {
            case 3:
              pass_A_body(std::integral_constant<int, 3>{});
              break;
            case 2:
              pass_A_body(std::integral_constant<int, 2>{});
              break;
            case 1:
              pass_A_body(std::integral_constant<int, 1>{});
              break;
            default:
              __builtin_unreachable();
          }
        } else {
          static_assert(NC == 2);
          switch (an) {
            case 2:
              pass_A_body(std::integral_constant<int, 2>{});
              break;
            case 1:
              pass_A_body(std::integral_constant<int, 1>{});
              break;
            default:
              __builtin_unreachable();
          }
        }
        if (lane == 0) {
          mbarrier_arrive(plan.bar_consumed[chunk_slot]);
        }
        tmem_store_wait();

        float2 reduce_pair[N_CHUNK];
  #pragma unroll
        for (int n = 0; n < N_CHUNK; n++) {
          reduce_pair[n] = make_float2(sq_local[n].x + sq_local[n].y,
                                       dot_local[n].x + dot_local[n].y);
        }
  #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
  #pragma unroll
          for (int n = 0; n < N_CHUNK; n++) {
            uint64_t packed = reinterpret_cast<uint64_t&>(reduce_pair[n]);
            packed = __shfl_xor_sync(0xffffffff, packed, offset);
            float2 other = reinterpret_cast<float2&>(packed);
            reduce_pair[n] = float2_add(reduce_pair[n], other);
          }
        }
        if (lane == 0) {
  #pragma unroll
          for (int n = 0; n < N_CHUNK; n++) {
            plan.ws_stats[comp_wid][n] = reduce_pair[n];
          }
        }
        named_barrier_sync(CONSUMER_THREADS, 0);

        float local_rsig = 0.f;
        float local_logit = 0.f;
        int stat_n = lane / CONSUMER_WARPS;
        int stat_w = lane % CONSUMER_WARPS;
        float2 totals = {};
        if (stat_n < N_CHUNK) {
          totals = plan.ws_stats[stat_w][stat_n];
        }
        // Every warp must finish reading ws_stats before any warp overwrites
        // it with the next chunk's partial sums.
        named_barrier_sync(CONSUMER_THREADS, 1);
  #pragma unroll
        for (int offset = CONSUMER_WARPS / 2; offset > 0; offset >>= 1) {
          totals.x +=
              __shfl_down_sync(0xffffffff, totals.x, offset, CONSUMER_WARPS);
          totals.y +=
              __shfl_down_sync(0xffffffff, totals.y, offset, CONSUMER_WARPS);
        }
        if (stat_n < N_CHUNK && stat_w == 0) {
          local_rsig = rsqrtf(totals.x / H + eps_cache);
          local_logit = totals.y * local_rsig;
        }
        float logit_n[N_CHUNK];
  #pragma unroll
        for (int n = 0; n < N_CHUNK; n++) {
          logit_n[n] = __shfl_sync(0xffffffff, local_logit, n * CONSUMER_WARPS);
        }

        float m_chunk = -FLT_MAX;
  #pragma unroll
        for (int n = 0; n < N_CHUNK; n++) {
          if (n < an) m_chunk = fmaxf(m_chunk, logit_n[n]);
        }
        float m_new = fmaxf(m_running, m_chunk);
        float corr = exp2f((m_running - m_new) * LOG2_E);
        float w_n[N_CHUNK] = {};
        float w_sum = 0.f;
  #pragma unroll
        for (int n = 0; n < N_CHUNK; n++) {
          if (n < an) {
            w_n[n] = exp2f((logit_n[n] - m_new) * LOG2_E);
            w_sum += w_n[n];
          }
        }

        auto pass_B_body = [&](auto AN_TOK) {
          constexpr int AN = decltype(AN_TOK)::value;
  #pragma unroll
          for (int si = 0; si < SLICES_PER_GROUP; si++) {
            if constexpr (H == 7168) {
              if (si == SLICES_PER_GROUP - 1) {
                float2 corr2 = make_float2(corr, corr);
                float2 a[2];
  #pragma unroll
                for (int j = 0; j < 2; j++) {
                  float2 old = make_float2(acc32[si * VEC + 2 * j],
                                           acc32[si * VEC + 2 * j + 1]);
                  a[j] = float2_mul(old, corr2);
                }
                float2 f_cache[AN][2];
  #pragma unroll
                for (int n = 0; n < AN; n++) {
                  tmem_load<4>(my_v_tmem + (si * N_CHUNK + n) * VEC,
                               f_cache[n]);
                }
  #pragma unroll
                for (int n = 0; n < AN; n++) {
                  float2 wn = make_float2(w_n[n], w_n[n]);
  #pragma unroll
                  for (int j = 0; j < 2; j++) {
                    a[j] = float2_fma(wn, f_cache[n][j], a[j]);
                  }
                }
  #pragma unroll
                for (int j = 0; j < 2; j++) {
                  acc32[si * VEC + 2 * j] = a[j].x;
                  acc32[si * VEC + 2 * j + 1] = a[j].y;
                }
                continue;
              }
            }
            int dt = si * CONSUMER_GROUPS + group;
            if (dt >= NHT) continue;
            float2 corr2 = make_float2(corr, corr);
            float2 a[VEC / 2];
  #pragma unroll
            for (int j = 0; j < VEC / 2; j++) {
              float2 old = make_float2(acc32[si * VEC + 2 * j],
                                       acc32[si * VEC + 2 * j + 1]);
              a[j] = float2_mul(old, corr2);
            }
            float2 f_cache[AN][VEC / 2];
  #pragma unroll
            for (int n = 0; n < AN; n++) {
              tmem_load<VEC>(my_v_tmem + (si * N_CHUNK + n) * VEC, f_cache[n]);
            }
  #pragma unroll
            for (int n = 0; n < AN; n++) {
              float2 wn = make_float2(w_n[n], w_n[n]);
  #pragma unroll
              for (int j = 0; j < VEC / 2; j++) {
                a[j] = float2_fma(wn, f_cache[n][j], a[j]);
              }
            }
  #pragma unroll
            for (int j = 0; j < VEC / 2; j++) {
              acc32[si * VEC + 2 * j] = a[j].x;
              acc32[si * VEC + 2 * j + 1] = a[j].y;
            }
          }
        };
        if constexpr (NC == 4) {
          switch (an) {
            case 4:
              pass_B_body(std::integral_constant<int, 4>{});
              break;
            case 3:
              pass_B_body(std::integral_constant<int, 3>{});
              break;
            case 2:
              pass_B_body(std::integral_constant<int, 2>{});
              break;
            case 1:
              pass_B_body(std::integral_constant<int, 1>{});
              break;
            default:
              __builtin_unreachable();
          }
        } else if constexpr (NC == 3) {
          switch (an) {
            case 3:
              pass_B_body(std::integral_constant<int, 3>{});
              break;
            case 2:
              pass_B_body(std::integral_constant<int, 2>{});
              break;
            case 1:
              pass_B_body(std::integral_constant<int, 1>{});
              break;
            default:
              __builtin_unreachable();
          }
        } else {
          static_assert(NC == 2);
          switch (an) {
            case 2:
              pass_B_body(std::integral_constant<int, 2>{});
              break;
            case 1:
              pass_B_body(std::integral_constant<int, 1>{});
              break;
            default:
              __builtin_unreachable();
          }
        }

        s_running = s_running * corr + w_sum;
        m_running = m_new;
      }

      float inv_s = 1.f / s_running;
      bf16_t* out_ptr = output + (long long)tb * H;
      float2 output_sq_pair = {};
      // When output RMSNorm is fused, the softmax denominator cancels:
      // (acc / s) * rsqrt(mean((acc / s)^2) + eps)
      //   = acc * rsqrt(mean(acc^2) + eps * s^2).
  #pragma unroll
      for (int si = 0; si < SLICES_PER_GROUP; si++) {
        if constexpr (H == 7168) {
          if (si == SLICES_PER_GROUP - 1) {
            int h_base = 6 * K_TILE + group * (K_TILE / 2) + ct_in_group * 4;
            uint2 packed;
            auto* ov2 = reinterpret_cast<__nv_bfloat162*>(&packed);
            float2 inv2 = make_float2(inv_s, inv_s);
  #pragma unroll
            for (int j = 0; j < 2; j++) {
              float2 old = make_float2(acc32[si * VEC + 2 * j],
                                       acc32[si * VEC + 2 * j + 1]);
              if constexpr (HAS_OUTPUT_NORM) {
                output_sq_pair = float2_fma(old, old, output_sq_pair);
              } else {
                float2 mixed = float2_mul(old, inv2);
                ov2[j] = __float22bfloat162_rn(mixed);
              }
            }
            if constexpr (!HAS_OUTPUT_NORM) {
              *reinterpret_cast<uint2*>(out_ptr + h_base) = packed;
            }
            continue;
          }
        }
        int dt = si * CONSUMER_GROUPS + group;
        if (dt >= NHT) continue;
        int h_base = dt * K_TILE + k_local;
        uint4 packed;
        auto* ov2 = reinterpret_cast<__nv_bfloat162*>(&packed);
        float2 inv2 = make_float2(inv_s, inv_s);
  #pragma unroll
        for (int j = 0; j < VEC / 2; j++) {
          float2 old =
              make_float2(acc32[si * VEC + 2 * j], acc32[si * VEC + 2 * j + 1]);
          if constexpr (HAS_OUTPUT_NORM) {
            output_sq_pair = float2_fma(old, old, output_sq_pair);
          } else {
            float2 mixed = float2_mul(old, inv2);
            ov2[j] = __float22bfloat162_rn(mixed);
          }
        }
        if constexpr (!HAS_OUTPUT_NORM) {
          *reinterpret_cast<uint4*>(out_ptr + h_base) = packed;
        }
      }

      if constexpr (HAS_OUTPUT_NORM) {
        // The immutable weight copy is acquired once, at its first use.
        if (tb == blockIdx.x) {
          mbarrier_wait(plan.bar_output_norm_ready, 0);
        }
        float output_sq = output_sq_pair.x + output_sq_pair.y;
  #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          output_sq += __shfl_xor_sync(0xffffffff, output_sq, offset);
        }
        if (lane == 0) {
          plan.ws_stats[comp_wid][0] = make_float2(output_sq, 0.f);
        }
        named_barrier_sync(CONSUMER_THREADS, 0);
        float total_sq = lane < CONSUMER_WARPS ? plan.ws_stats[lane][0].x : 0.f;
        named_barrier_sync(CONSUMER_THREADS, 1);
  #pragma unroll
        for (int offset = CONSUMER_WARPS / 2; offset > 0; offset >>= 1) {
          total_sq +=
              __shfl_down_sync(0xffffffff, total_sq, offset, CONSUMER_WARPS);
        }
        if (lane == 0) {
          total_sq =
              rsqrtf(total_sq / H + output_norm_eps * s_running * s_running);
        }
        float output_rsigma = __shfl_sync(0xffffffff, total_sq, 0);
  #pragma unroll
        for (int si = 0; si < SLICES_PER_GROUP; si++) {
          if constexpr (H == 7168) {
            if (si == SLICES_PER_GROUP - 1) {
              int h_base = 6 * K_TILE + group * (K_TILE / 2) + ct_in_group * 4;
              uint2 packed;
              auto* values = reinterpret_cast<bf16_t*>(&packed);
  #pragma unroll
              for (int j = 0; j < 4; j++) {
                float weight = __bfloat162float(output_norm_buf[h_base + j]);
                values[j] = __float2bfloat16(acc32[si * VEC + j] *
                                             output_rsigma * weight);
              }
              if constexpr (XMODE == 1 || XMODE == 4) {
                packed.x = x_no_neg_zero(packed.x);
                packed.y = x_no_neg_zero(packed.y);
              }
              if (write_bf16 && XMODE != 1 && XMODE != 4) {
                *reinterpret_cast<uint2*>(out_ptr + h_base) = packed;
              }
              if (q_out != nullptr || XMODE == 1 || XMODE == 4) {
                // 4 values per thread: 8 lanes per 32-value scale block
                float amax = 0.f;
  #pragma unroll
                for (int j = 0; j < 4; j++) amax = fmaxf(amax, fabsf(__bfloat162float(values[j])));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                const uint32_t e = pff_float_to_ue8m0(amax * __uint_as_float(0x3b124925u));
                const float inv = pff_ue8m0_to_inv_scale(e);
                const uint32_t* a2 = reinterpret_cast<const uint32_t*>(&packed);
                const uint32_t w = (pff_bf16x2_to_fp8x2(a2[0], inv) & 0xFFFFu) |
                                   (pff_bf16x2_to_fp8x2(a2[1], inv) << 16);
                if constexpr (XMODE == 4) {
                  const long long roff = (long long)(x_row_base + tb) * XL_ROW;
                  const uint32_t e1 = __shfl_sync(0xffffffffu, e, 8), e2 = __shfl_sync(0xffffffffu, e, 16),
                                 e3 = __shfl_sync(0xffffffffu, e, 24);
                  const uint32_t ew = (e & 0xFFu) | ((e1 & 0xFFu) << 8) | ((e2 & 0xFFu) << 16) | ((e3 & 0xFFu) << 24);
                  #pragma unroll
                  for (int p = 0; p < X_MEMBERS; p++) {
                    xl_st1(x_pub[p] + roff + h_base, xl_fix(w));
                    if ((lane & 31) == 0) xl_st1(x_pub[p] + roff + 7168 + (h_base / 128) * 4, ew);
                  }
                } else if constexpr (XMODE == 1) {
                  const int prow = x_row_base + tb;
                  #pragma unroll
                  for (int p = 0; p < X_MEMBERS; p++) {
                    *reinterpret_cast<uint32_t*>(x_pub[p] + (long long)prow * H + h_base) = w;
                    if ((ct_in_group & 7) == 0) {
                      *reinterpret_cast<uint8_t*>(x_pub[X_MEMBERS + p] + pff_sf_index_128x4(prow, h_base / 32, q_padded_cols)) =
                          static_cast<uint8_t>(e);
                    }
                  }
                } else {
                *reinterpret_cast<uint32_t*>(q_out + (long long)tb * H + h_base) = w;
                if ((ct_in_group & 7) == 0) {
                  q_sf[pff_sf_index_128x4(tb, h_base / 32, q_padded_cols)] = static_cast<uint8_t>(e);
                }
                }
              }
              continue;
            }
          }
          int dt = si * CONSUMER_GROUPS + group;
          if (dt >= NHT) continue;
          int h_base = dt * K_TILE + k_local;
          uint4 packed;
          auto* values = reinterpret_cast<bf16_t*>(&packed);
  #pragma unroll
          for (int j = 0; j < VEC; j++) {
            float weight = __bfloat162float(output_norm_buf[h_base + j]);
            values[j] =
                __float2bfloat16(acc32[si * VEC + j] * output_rsigma * weight);
          }
          if constexpr (XMODE == 1 || XMODE == 4) {
            packed.x = x_no_neg_zero(packed.x);
            packed.y = x_no_neg_zero(packed.y);
            packed.z = x_no_neg_zero(packed.z);
            packed.w = x_no_neg_zero(packed.w);
          }
          if (write_bf16 && XMODE != 1 && XMODE != 4) {
            *reinterpret_cast<uint4*>(out_ptr + h_base) = packed;
          }
          if (q_out != nullptr || XMODE == 1 || XMODE == 4) {
            // 8 values per thread: 4 lanes per 32-value scale block
            float amax = 0.f;
  #pragma unroll
            for (int j = 0; j < VEC; j++) amax = fmaxf(amax, fabsf(__bfloat162float(values[j])));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const uint32_t e = pff_float_to_ue8m0(amax * __uint_as_float(0x3b124925u));
            const float inv = pff_ue8m0_to_inv_scale(e);
            const uint32_t* a2 = reinterpret_cast<const uint32_t*>(&packed);
            uint2 w;
            w.x = (pff_bf16x2_to_fp8x2(a2[0], inv) & 0xFFFFu) | (pff_bf16x2_to_fp8x2(a2[1], inv) << 16);
            w.y = (pff_bf16x2_to_fp8x2(a2[2], inv) & 0xFFFFu) | (pff_bf16x2_to_fp8x2(a2[3], inv) << 16);
            if constexpr (XMODE == 4) {
              const long long roff = (long long)(x_row_base + tb) * XL_ROW;
              const uint32_t e1 = __shfl_down_sync(0xffffffffu, e, 4), e2 = __shfl_down_sync(0xffffffffu, e, 8),
                             e3 = __shfl_down_sync(0xffffffffu, e, 12);
              const uint32_t ew = (e & 0xFFu) | ((e1 & 0xFFu) << 8) | ((e2 & 0xFFu) << 16) | ((e3 & 0xFFu) << 24);
              #pragma unroll
              for (int p = 0; p < X_MEMBERS; p++) {
                xl_st2(x_pub[p] + roff + h_base, xl_fix(w.x), xl_fix(w.y));
                if ((lane & 15) == 0) xl_st1(x_pub[p] + roff + 7168 + (h_base / 128) * 4, ew);
              }
            } else if constexpr (XMODE == 1) {
              const int prow = x_row_base + tb;
              #pragma unroll
              for (int p = 0; p < X_MEMBERS; p++) {
                *reinterpret_cast<uint2*>(x_pub[p] + (long long)prow * H + h_base) = w;
                if ((ct_in_group & 3) == 0) {
                  *reinterpret_cast<uint8_t*>(x_pub[X_MEMBERS + p] + pff_sf_index_128x4(prow, h_base / 32, q_padded_cols)) =
                      static_cast<uint8_t>(e);
                }
              }
            } else {
            *reinterpret_cast<uint2*>(q_out + (long long)tb * H + h_base) = w;
            if ((ct_in_group & 3) == 0) {
              q_sf[pff_sf_index_128x4(tb, h_base / 32, q_padded_cols)] = static_cast<uint8_t>(e);
            }
            }
          }
        }
        if constexpr (XMODE == 1) {
          // every consumer thread's peer stores of this token precede the arrivals (CTA barrier, then sys fence)
          named_barrier_sync(CONSUMER_THREADS, 2);
          if (comp_tid < X_MEMBERS) x_arrive_sys(x_pub[2 * X_MEMBERS + comp_tid]);
        }
      }
    }
  }

  __syncthreads();
  if (wid == 1) {
    tmem_free(plan.tmem_base, TMEM_COLS_ALLOC);
  }
  // K31_PF_ATTNRES: scale bytes of the padding rows (T .. padded T - 1) of the last 128-row tile are zero, as the
  // stock quantizer writes them. Disjoint from every valid row's bytes; written only by CTAs that served a token
  // (their producer warp passed the PDL grid-dependency wait, so the buffer is no longer in use upstream).
  if (q_out != nullptr && (TB & 127) != 0 && blockIdx.x < TB) {
    const int padded_t = (TB + 127) & ~127;
    const int words_per_row = q_padded_cols / 4;
    const int n_words = (padded_t - TB) * words_per_row;
    const int active = TB < num_ctas ? TB : num_ctas;
    for (int j = blockIdx.x * BLK + tid; j < n_words; j += active * BLK) {
      const int prow = TB + j / words_per_row;
      const int pcg = j % words_per_row;
      *reinterpret_cast<uint32_t*>(q_sf + pff_sf_index_128x4(prow, pcg * 4, q_padded_cols)) = 0u;
    }
  }
#else
  if (threadIdx.x == 0) {
    printf("attn_res_fwd_online_v2_kernel requires sm_10x\n");
  }
#endif
}

template <int H, int N, int NC = N_CHUNK_DEFAULT, bool RELEASE_TMEM = false,
          bool STATIC_COMMON_PATH = false, bool HAS_OUTPUT_NORM = false, int XMODE = 0>
static void launch_fwd(bf16_t* block_residual, bf16_t* layer_residual,
                       const bf16_t* delta, const bf16_t* res_weight,
                       const bf16_t* rms_weight, bf16_t* output, int T,
                       float rms_eps, int num_sm, cudaStream_t stream,
                       const bf16_t* output_norm_weight = nullptr,
                       float output_norm_eps = 0.f, int block_stride_m = 0,
                       int block_stride_r = 0, int block_write_idx = -1,
                       uint8_t* q_out = nullptr, uint8_t* q_sf = nullptr, int q_padded_cols = 0,
                       int write_bf16 = 1, const bf16_t* x_box = nullptr, int x_cap = 0,
                       const long long* x_pub = nullptr, int x_row_base = 0) {
  constexpr size_t smem_size =
      ((size_t)(CHUNK_DEPTH * (NC + 1) + (HAS_OUTPUT_NORM ? 1 : 0)) * H *
           sizeof(bf16_t) +
       sizeof(FwdSmemPlan<NC>) + 15) &
      ~size_t(15);
  auto kernel =
      &attn_res_fwd_online_v2_kernel<H, N, NC, 1, RELEASE_TMEM,
                                     STATIC_COMMON_PATH, HAS_OUTPUT_NORM, XMODE>;
  static bool attrs_set = false;
  if (!attrs_set) {
    if (smem_size > 48 * 1024) {
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           smem_size);
    }
    attrs_set = true;
  }
  int grid = RELEASE_TMEM ? num_sm * 2 : num_sm;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = BLK;
  config.dynamicSmemBytes = smem_size;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attrs;
  config.numAttrs = 1;
  cudaLaunchKernelEx(&config, kernel, block_residual, layer_residual, delta,
                     res_weight, rms_weight, output, T, block_stride_m,
                     block_stride_r, rms_eps, output_norm_weight,
                     output_norm_eps, block_write_idx, q_out, q_sf, q_padded_cols, write_bf16,
                     x_box, x_cap, x_pub, x_row_base);
}

}  // namespace fwd_prod_v2
}  // namespace sm100


#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

// DEC-K2 entries. pub: int64 [3 * 4] device table = 4 peer bases of the codes operand [P * cap, 7168] (this slot),
// 4 peer bases of the scale operand (this slot, this T's 128x4-swizzled region), 4 peer counter addresses.
// mbx: the reduce mailbox slot [4 * cap, 7168] BF16 of this member. Both need output_norm_weight.
template <int XM>
static void x_launch(torch::Tensor& prefix, c10::optional<torch::Tensor> delta, torch::Tensor& blocks,
                     torch::Tensor& norm_weight, torch::Tensor& qk_weight, torch::Tensor& output_norm_weight,
                     torch::Tensor& output, int64_t num_blocks, int64_t block_write_idx, double eps,
                     double output_norm_eps, const bf16_t* box, int cap, const long long* pub, int row_base) {
  const int num_tokens = static_cast<int>(prefix.size(0));
  TORCH_CHECK(prefix.size(1) == 7168 && num_blocks >= 0 && num_blocks <= 8 && num_blocks <= blocks.size(1));
  TORCH_CHECK(block_write_idx >= -1 && block_write_idx < blocks.size(1));
  TORCH_CHECK(prefix.stride(0) == 7168 && (!delta.has_value() || delta->stride(0) == 7168));
  if (num_tokens == 0) return;
  int dev = prefix.get_device();
  int nsm = 0;
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
  const int padded_cols = (7168 / 32 + 3) / 4 * 4;
  using namespace sm100::fwd_prod_v2;
  auto dispatch_blocks = [&](auto static_common_path) {
    constexpr bool SCP = decltype(static_common_path)::value;
    if constexpr ((XM == 2 && !SCP) || (XM == 3 && SCP)) {
      TORCH_CHECK(false, "DEC-K2 AttnRes: invalid mode / delta combination");
    } else {
      auto dispatch = [&](auto source_count) {
        constexpr int NS = decltype(source_count)::value;
        launch_fwd<7168, NS, 3, false, SCP, true, XM>(
            reinterpret_cast<bf16_t*>(blocks.data_ptr()), reinterpret_cast<bf16_t*>(prefix.data_ptr()),
            delta.has_value() ? reinterpret_cast<bf16_t const*>(delta->data_ptr()) : nullptr,
            reinterpret_cast<bf16_t const*>(qk_weight.data_ptr()), reinterpret_cast<bf16_t const*>(norm_weight.data_ptr()),
            reinterpret_cast<bf16_t*>(output.data_ptr()), num_tokens, static_cast<float>(eps), nsm, stream,
            reinterpret_cast<bf16_t const*>(output_norm_weight.data_ptr()), static_cast<float>(output_norm_eps),
            static_cast<int>(blocks.stride(0)), static_cast<int>(blocks.stride(1)), static_cast<int>(block_write_idx),
            nullptr, nullptr, padded_cols, (XM == 1 || XM == 4) ? 0 : 1, box, cap, pub, row_base);
      };
      switch (num_blocks) {
        case 0: dispatch(std::integral_constant<int, 1>{}); break;
        case 1: dispatch(std::integral_constant<int, 2>{}); break;
        case 2: dispatch(std::integral_constant<int, 3>{}); break;
        case 3: dispatch(std::integral_constant<int, 4>{}); break;
        case 4: dispatch(std::integral_constant<int, 5>{}); break;
        case 5: dispatch(std::integral_constant<int, 6>{}); break;
        case 6: dispatch(std::integral_constant<int, 7>{}); break;
        case 7: dispatch(std::integral_constant<int, 8>{}); break;
        case 8: dispatch(std::integral_constant<int, 9>{}); break;
      }
    }
  };
  const bool scp = (delta.has_value() || XM == 2) && block_write_idx < 0;
  if (scp) dispatch_blocks(std::true_type{});
  else dispatch_blocks(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// PUB (pre-attention AttnRes of an R2d KDA layer): no local output; codes + scales land in every member's operand.
void k31_attn_res_pub(torch::Tensor prefix, c10::optional<torch::Tensor> delta, torch::Tensor blocks,
                      torch::Tensor norm_weight, torch::Tensor qk_weight, torch::Tensor output_norm_weight,
                      torch::Tensor pub, int64_t num_blocks, int64_t block_write_idx, double eps,
                      double output_norm_eps, int64_t row_base) {
  TORCH_CHECK(pub.scalar_type() == at::kLong && pub.numel() == 12 && pub.is_cuda());
#ifndef K2_PUBC
  TORCH_CHECK(false, "DEC-K2: the counter PUB variant is compiled only with K31_DECK2_R2DX=1c / pubc");
#else
  x_launch<1>(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, prefix, num_blocks,
              block_write_idx, eps, output_norm_eps, nullptr, 0,
              reinterpret_cast<const long long*>(pub.data_ptr<int64_t>()), static_cast<int>(row_base));
#endif
}

// PUBL: pub = int64 [4] device table of the members' Lamport mailbox slot bases; row_base = member * cap.
void k31_attn_res_publ(torch::Tensor prefix, c10::optional<torch::Tensor> delta, torch::Tensor blocks,
                       torch::Tensor norm_weight, torch::Tensor qk_weight, torch::Tensor output_norm_weight,
                       torch::Tensor pub, int64_t num_blocks, int64_t block_write_idx, double eps,
                       double output_norm_eps, int64_t row_base) {
  TORCH_CHECK(pub.scalar_type() == at::kLong && pub.numel() >= 4 && pub.is_cuda());
  x_launch<4>(prefix, delta, blocks, norm_weight, qk_weight, output_norm_weight, prefix, num_blocks,
              block_write_idx, eps, output_norm_eps, nullptr, 0,
              reinterpret_cast<const long long*>(pub.data_ptr<int64_t>()), static_cast<int>(row_base));
}

// MBX (post-attention AttnRes of an R2d KDA layer): the attention output is the reduce mailbox's member-order sum.
// block_write = 0: prefix += sum in place (the stock delta path); 1: prefix is the attention-output buffer, filled
// with the sum (the stock block-write layer's prefix_sum = hidden).
void k31_attn_res_mbx(torch::Tensor prefix, torch::Tensor blocks, torch::Tensor norm_weight, torch::Tensor qk_weight,
                      torch::Tensor output_norm_weight, torch::Tensor output, torch::Tensor box, int64_t cap,
                      int64_t num_blocks, double eps, double output_norm_eps, int64_t block_write) {
  TORCH_CHECK(box.scalar_type() == at::kBFloat16 && box.size(-1) == 7168 && box.size(0) >= 4 * cap);
  TORCH_CHECK(output.stride(0) == 7168 && output.size(0) >= prefix.size(0));
  const bf16_t* b = reinterpret_cast<const bf16_t*>(box.data_ptr());
  if (block_write) {
    x_launch<3>(prefix, c10::nullopt, blocks, norm_weight, qk_weight, output_norm_weight, output, num_blocks, -1,
                eps, output_norm_eps, b, static_cast<int>(cap), nullptr, 0);
  } else {
    x_launch<2>(prefix, c10::nullopt, blocks, norm_weight, qk_weight, output_norm_weight, output, num_blocks, -1,
                eps, output_norm_eps, b, static_cast<int>(cap), nullptr, 0);
  }
}
