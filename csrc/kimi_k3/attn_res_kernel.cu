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

#include "../torch_utils.h"
#include "../mnnvl_lamport.cuh"

#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <type_traits>

using bf16_t = __nv_bfloat16;
template<class V> __device__ __forceinline__ V ax_gather(const bf16_t* p) {
    constexpr unsigned negzero = vllm::mnnvl::utils::kNEGZERO_FP32;
    V v;
    bool dirty;
    do {
        if constexpr (sizeof(V) == 8) {
            asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];"
                         : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
            dirty = v.x == negzero || v.y == negzero;
        } else {
            static_assert(sizeof(V) == 16);
            asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(p) : "memory");
            dirty = v.x == negzero || v.y == negzero ||
                    v.z == negzero || v.w == negzero;
        }
    } while (dirty);
    return v;
}


// [Kimi K3] K31_PF_ATTNRES (PF-K2):
// optional MXFP8 epilogue (QOUT instantiations only) in the output-RMSNorm
// store loop. Per 32-value block: FlashInfer's MXFP8 quantizer arithmetic
// (mxfp8_e4m3_quantize: UE8M0 scale of amax / 448, inverse, clamp,
// cvt.rn.satfinite E4M3) applied to the rounded BF16 outputs; E4M3 bytes plus
// one 128x4-swizzled scale byte; the BF16 store is optional. In the stock
// (QOUT = false) instantiations every added branch folds away; they only take
// four extra, unused kernel parameters. The epilogue is built on this file's
// race-fixed consumer barriers.
__device__ __forceinline__ uint32_t k31_float_to_ue8m0(float value) {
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
__device__ __forceinline__ float k31_ue8m0_to_inv_scale(uint32_t e) {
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
__device__ __forceinline__ uint32_t k31_bf16x2_to_fp8x2(uint32_t bf2, float inv_scale) {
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
__device__ __forceinline__ int k31_sf_index_128x4(int row, int col, int padded_cols) {
    return (col % 4) + (col / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + (row / 128) * (128 * padded_cols);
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
          bool HAS_OUTPUT_NORM = false, bool QOUT = false, bool Direct = false, bool SavePrefix = false>
__global__ void __launch_bounds__(BLK, 1) attn_res_fwd_online_v2_kernel(
    bf16_t* __restrict__ block_res, bf16_t* __restrict__ layer_res,
    const bf16_t* __restrict__ delta, const bf16_t* __restrict__ res_w,
    const bf16_t* __restrict__ rms_w, bf16_t* __restrict__ output, int T,
    int block_stride_m, int block_stride_r, float rms_eps,
    const bf16_t* __restrict__ output_norm_weight, float output_norm_eps,
    int block_write_idx, uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ q_sf, int q_padded_cols, int write_bf16,
    void* __restrict__ flags_or_saved) {
  // The final pointer is either the direct-post multicast flags or the
  // non-writing pre-attention BF16 snapshot, never both. Other paths pass null.
  static_assert(!SavePrefix || (STATIC_COMMON_PATH && HAS_OUTPUT_NORM &&
                               !Direct && B == 1 && (N == 8 || N == 9)));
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
  static_assert(!QOUT || HAS_OUTPUT_NORM);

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
          if (has_delta && !Direct) {
            int prefix_n = N - 1 - ns;
            if (prefix_n >= 0 && prefix_n < an) {
              transaction_bytes += H * (int)sizeof(bf16_t);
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
            cp_async_bulk(buf_ptr(slot), src, H * sizeof(bf16_t),
                          plan.bar_ready[chunk_slot]);
          }
          if (has_delta && !Direct) {
            int prefix_n = N - 1 - ns;
            if (prefix_n >= 0 && prefix_n < an) {
              if (!pdl_waited) {
                cudaGridDependencySynchronize();
                pdl_waited = true;
              }
              cp_async_bulk(delta_buf_ptr(chunk_slot),
                            delta + (long long)tb * H, H * sizeof(bf16_t),
                            plan.bar_ready[chunk_slot]);
            }
          }
        }
      }
      if constexpr (Direct) {
        // The next GEMM may consume weight tiles early, but its input
        // must still observe the residual's full grid dependency.
        cudaGridDependencySynchronize();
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

        const bf16_t* broadcast = nullptr;
        if constexpr (Direct) {
          static_assert(STATIC_COMMON_PATH && HAS_OUTPUT_NORM && QOUT && H == 7168);
          if (ci == num_chunks - 1) {
            // The local scatter, owner reduction and multicast must be complete
            // before reading the ring index. Other ranks can still be late.
            cudaGridDependencySynchronize();
            // The producer already rotated. The dirty slot is its just-published
            // slot until our stream's next producer passes the dependency.
            // Volatile: a plain load can be hoisted above the dependency.
            const auto* flags = static_cast<const volatile uint32_t*>(flags_or_saved);
            const uint32_t published = flags[1];
            const size_t stage_bytes = flags[2] / 2;
            broadcast = delta + ((published * 2 + 1) * stage_bytes) /
                        sizeof(bf16_t) + static_cast<long long>(tb) * H;
          }
        }

        float2 sq_local[N_CHUNK] = {};
        float2 dot_local[N_CHUNK] = {};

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
                  if (n == prefix_n && (has_delta || write_idx >= 0)) {
                    if (has_delta) {
                      [[maybe_unused]] uint2 ready;
                      const bf16_t* delta_ptr = delta_buf_ptr(chunk_slot) + h_base;
                      if constexpr (Direct) {
                        ready = ax_gather<uint2>(broadcast + h_base);
                        delta_ptr = reinterpret_cast<const bf16_t*>(&ready);
                      }
  #pragma unroll
                      for (int j = 0; j < 2; j++) {
                        auto delta2 = *reinterpret_cast<const __nv_bfloat162*>(
                            delta_ptr + 2 * j);
                        v2[j] = __hadd2(v2[j], delta2);
                      }
                      *reinterpret_cast<int2*>(layer_res + (long long)tb * H +
                                               h_base) = vp;
                      if constexpr (SavePrefix) {
                        auto* saved = static_cast<bf16_t*>(flags_or_saved);
                        *reinterpret_cast<int2*>(
                            saved + (long long)tb * H + h_base) = vp;
                      }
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
              if (n == prefix_n && (has_delta || write_idx >= 0)) {
                if (has_delta) {
                  [[maybe_unused]] uint4 ready;
                  const bf16_t* delta_ptr = delta_buf_ptr(chunk_slot) + h_base;
                  if constexpr (Direct) {
                    ready = ax_gather<uint4>(broadcast + h_base);
                    delta_ptr = reinterpret_cast<const bf16_t*>(&ready);
                  }
  #pragma unroll
                  for (int j = 0; j < VEC / 2; j++) {
                    auto delta2 = *reinterpret_cast<const __nv_bfloat162*>(
                        delta_ptr + 2 * j);
                    v2[j] = __hadd2(v2[j], delta2);
                  }
                  *reinterpret_cast<int4*>(layer_res + (long long)tb * H +
                                           h_base) = vp;
                  if constexpr (SavePrefix) {
                    auto* saved = static_cast<bf16_t*>(flags_or_saved);
                    *reinterpret_cast<int4*>(
                        saved + (long long)tb * H + h_base) = vp;
                  }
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
        // Every warp must finish reading the previous ws_stats values before
        // any warp overwrites them.
        named_barrier_sync(CONSUMER_THREADS, 0);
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
        named_barrier_sync(CONSUMER_THREADS, 0);
        if (lane == 0) {
          plan.ws_stats[comp_wid][0] = make_float2(output_sq, 0.f);
        }
        named_barrier_sync(CONSUMER_THREADS, 0);
        float total_sq = lane < CONSUMER_WARPS ? plan.ws_stats[lane][0].x : 0.f;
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
              if (!QOUT || write_bf16) {
                *reinterpret_cast<uint2*>(out_ptr + h_base) = packed;
              }
              if constexpr (QOUT) {
                // 4 values per thread: 8 lanes per 32-value scale block.
                float amax = 0.f;
  #pragma unroll
                for (int j = 0; j < 4; j++) {
                  amax = fmaxf(amax, fabsf(__bfloat162float(values[j])));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                // 0x3b124925 = 1 / 448 (E4M3 max), as the quantizer.
                uint32_t const e =
                    k31_float_to_ue8m0(amax * __uint_as_float(0x3b124925u));
                float const inv = k31_ue8m0_to_inv_scale(e);
                auto const* a2 = reinterpret_cast<uint32_t const*>(&packed);
                uint32_t const w =
                    (k31_bf16x2_to_fp8x2(a2[0], inv) & 0xFFFFu) |
                    (k31_bf16x2_to_fp8x2(a2[1], inv) << 16);
                *reinterpret_cast<uint32_t*>(q_out + (long long)tb * H +
                                             h_base) = w;
                if ((ct_in_group & 7) == 0) {
                  q_sf[k31_sf_index_128x4(tb, h_base / 32, q_padded_cols)] =
                      static_cast<uint8_t>(e);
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
          if (!QOUT || write_bf16) {
            *reinterpret_cast<uint4*>(out_ptr + h_base) = packed;
          }
          if constexpr (QOUT) {
            // 8 values per thread: 4 lanes per 32-value scale block.
            float amax = 0.f;
  #pragma unroll
            for (int j = 0; j < VEC; j++) {
              amax = fmaxf(amax, fabsf(__bfloat162float(values[j])));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint32_t const e =
                k31_float_to_ue8m0(amax * __uint_as_float(0x3b124925u));
            float const inv = k31_ue8m0_to_inv_scale(e);
            auto const* a2 = reinterpret_cast<uint32_t const*>(&packed);
            uint2 w;
            w.x = (k31_bf16x2_to_fp8x2(a2[0], inv) & 0xFFFFu) |
                  (k31_bf16x2_to_fp8x2(a2[1], inv) << 16);
            w.y = (k31_bf16x2_to_fp8x2(a2[2], inv) & 0xFFFFu) |
                  (k31_bf16x2_to_fp8x2(a2[3], inv) << 16);
            *reinterpret_cast<uint2*>(q_out + (long long)tb * H + h_base) = w;
            if ((ct_in_group & 3) == 0) {
              q_sf[k31_sf_index_128x4(tb, h_base / 32, q_padded_cols)] =
                  static_cast<uint8_t>(e);
            }
          }
        }
      }
    }
  }

  __syncthreads();
  if (wid == 1) {
    tmem_free(plan.tmem_base, TMEM_COLS_ALLOC);
  }
  if constexpr (QOUT) {
    // Scale bytes of the padding rows (T .. padded T - 1) of the last 128-row
    // tile are zero, as the stock quantizer writes them, so the buffer needs
    // no memset. They are disjoint from every valid row's bytes and written
    // only by CTAs that served a token (their producer warp passed the PDL
    // grid-dependency wait, so upstream no longer uses the buffer).
    if ((TB & 127) != 0 && blockIdx.x < TB) {
      int const padded_t = (TB + 127) & ~127;
      int const words_per_row = q_padded_cols / 4;
      int const n_words = (padded_t - TB) * words_per_row;
      int const active = TB < num_ctas ? TB : num_ctas;
      for (int j = blockIdx.x * BLK + tid; j < n_words; j += active * BLK) {
        int const prow = TB + j / words_per_row;
        int const pcg = j % words_per_row;
        *reinterpret_cast<uint32_t*>(
            q_sf + k31_sf_index_128x4(prow, pcg * 4, q_padded_cols)) = 0u;
      }
    }
  }
#else
  if (threadIdx.x == 0) {
    printf("attn_res_fwd_online_v2_kernel requires sm_10x\n");
  }
#endif
}

template <int H, int N, int NC = N_CHUNK_DEFAULT, bool RELEASE_TMEM = false,
          bool STATIC_COMMON_PATH = false, bool HAS_OUTPUT_NORM = false,
          bool QOUT = false, bool Direct = false, bool SavePrefix = false>
static cudaError_t launch_fwd(bf16_t* block_residual, bf16_t* layer_residual,
                       const bf16_t* delta, const bf16_t* res_weight,
                       const bf16_t* rms_weight, bf16_t* output, int T,
                       float rms_eps, int num_sm, cudaStream_t stream,
                       const bf16_t* output_norm_weight = nullptr,
                       float output_norm_eps = 0.f, int block_stride_m = 0,
                       int block_stride_r = 0, int block_write_idx = -1,
                       uint8_t* q_out = nullptr, uint8_t* q_sf = nullptr,
                       int q_padded_cols = 0, int write_bf16 = 1,
                       void* flags_or_saved = nullptr) {
  constexpr size_t smem_size =
      ((size_t)(CHUNK_DEPTH * (NC + 1) + (HAS_OUTPUT_NORM ? 1 : 0)) * H *
           sizeof(bf16_t) +
       sizeof(FwdSmemPlan<NC>) + 15) &
      ~size_t(15);
  auto kernel =
      &attn_res_fwd_online_v2_kernel<H, N, NC, 1, RELEASE_TMEM,
                                     STATIC_COMMON_PATH, HAS_OUTPUT_NORM, QOUT, Direct,
                                     SavePrefix>;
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
  return cudaLaunchKernelEx(&config, kernel, block_residual, layer_residual, delta,
                     res_weight, rms_weight, output, T, block_stride_m,
                     block_stride_r, rms_eps, output_norm_weight,
                     output_norm_eps, block_write_idx, q_out, q_sf,
                     q_padded_cols, write_bf16, flags_or_saved);
}

}  // namespace fwd_prod_v2
}  // namespace sm100

void kimi_k3_attn_res(torch::stable::Tensor& prefix,
                      std::optional<torch::stable::Tensor> delta,
                      torch::stable::Tensor& blocks,
                      torch::stable::Tensor const& norm_weight,
                      torch::stable::Tensor const& qk_weight,
                      std::optional<torch::stable::Tensor> output_norm_weight,
                      torch::stable::Tensor& output, int64_t num_blocks,
                      int64_t block_write_idx, double eps,
                      double output_norm_eps) {
  int const num_tokens = static_cast<int>(prefix.size(0));
  int const device = prefix.get_device_index();
  torch::stable::accelerator::DeviceGuard const device_guard(device);
  cudaDeviceProp const* properties = get_device_prop();
  STD_TORCH_CHECK(properties->major == 10,
                  "Kimi K3 AttnRes requires the SM100 family");
  int64_t const hidden_size = prefix.size(1);
  STD_TORCH_CHECK(hidden_size == 7168,
                  "Kimi K3 AttnRes requires hidden_size=7168, got ",
                  hidden_size);
  STD_TORCH_CHECK(prefix.stride(0) == hidden_size &&
                      (!delta.has_value() || delta->stride(0) == hidden_size) &&
                      output.stride(0) == hidden_size,
                  "Kimi K3 AttnRes requires densely packed rows; got strides ",
                  prefix.stride(0), ", ",
                  delta.has_value() ? delta->stride(0) : 0, ", ",
                  output.stride(0), " for hidden_size ", hidden_size);
  STD_TORCH_CHECK(
      num_blocks >= 0 && num_blocks <= 8 && num_blocks <= blocks.size(1),
      "Kimi K3 AttnRes: num_blocks must be 0..min(8, blocks.size(1))");
  STD_TORCH_CHECK(block_write_idx >= -1 && block_write_idx < blocks.size(1),
                  "Kimi K3 AttnRes: block_write_idx must be -1 or a valid "
                  "block row, got ",
                  block_write_idx);

  if (num_tokens == 0) {
    return;
  }

  using namespace sm100::fwd_prod_v2;
  cudaStream_t stream = get_current_cuda_stream(device);
  auto dispatch_blocks = [&](auto static_common_path, auto has_output_norm) {
    constexpr bool STATIC_COMMON_PATH = decltype(static_common_path)::value;
    constexpr bool HAS_OUTPUT_NORM = decltype(has_output_norm)::value;
    auto dispatch = [&](auto source_count) {
      constexpr int NUM_SOURCES = decltype(source_count)::value;
      launch_fwd<7168, NUM_SOURCES, 3, false, STATIC_COMMON_PATH,
                 HAS_OUTPUT_NORM>(
          static_cast<bf16_t*>(blocks.data_ptr()),
          static_cast<bf16_t*>(prefix.data_ptr()),
          delta.has_value() ? static_cast<bf16_t const*>(delta->data_ptr())
                            : nullptr,
          static_cast<bf16_t const*>(qk_weight.data_ptr()),
          static_cast<bf16_t const*>(norm_weight.data_ptr()),
          static_cast<bf16_t*>(output.data_ptr()), num_tokens,
          static_cast<float>(eps), properties->multiProcessorCount, stream,
          output_norm_weight.has_value()
              ? static_cast<bf16_t const*>(output_norm_weight->data_ptr())
              : nullptr,
          static_cast<float>(output_norm_eps),
          static_cast<int>(blocks.stride(0)),
          static_cast<int>(blocks.stride(1)),
          static_cast<int>(block_write_idx));
    };
    switch (num_blocks) {
      case 0:
        dispatch(std::integral_constant<int, 1>{});
        break;
      case 1:
        dispatch(std::integral_constant<int, 2>{});
        break;
      case 2:
        dispatch(std::integral_constant<int, 3>{});
        break;
      case 3:
        dispatch(std::integral_constant<int, 4>{});
        break;
      case 4:
        dispatch(std::integral_constant<int, 5>{});
        break;
      case 5:
        dispatch(std::integral_constant<int, 6>{});
        break;
      case 6:
        dispatch(std::integral_constant<int, 7>{});
        break;
      case 7:
        dispatch(std::integral_constant<int, 8>{});
        break;
      case 8:
        dispatch(std::integral_constant<int, 9>{});
        break;
    }
  };
  if (delta.has_value() && output_norm_weight.has_value() &&
      block_write_idx < 0) {
    dispatch_blocks(std::true_type{}, std::true_type{});
  } else if (output_norm_weight.has_value()) {
    dispatch_blocks(std::false_type{}, std::true_type{});
  } else {
    dispatch_blocks(std::false_type{}, std::false_type{});
  }
  cudaError_t const error = cudaGetLastError();
  STD_TORCH_CHECK(
      error == cudaSuccess,
      "Kimi K3 AttnRes kernel launch failed: ", cudaGetErrorString(error));
}

// [Kimi K3] K31_PF_ATTNRES (PF-K2):
// kimi_k3_attn_res (with the output RMSNorm) followed by
// mxfp8_e4m3_quantize(output, is_sf_swizzled_layout=True), in one kernel.
// q_out: [T, 7168] uint8 (E4M3 bytes); q_sf: >= ceil(T / 128) * 128 * 224
// uint8 (128x4-swizzled UE8M0; the kernel writes every byte, padding rows
// zero). With write_bf16 false the BF16 output is not written and `output`
// may be absent. Same side effects as kimi_k3_attn_res (prefix += delta in
// place, the block write).
void kimi_k3_attn_res_mxfp8(torch::stable::Tensor& prefix,
                            std::optional<torch::stable::Tensor> delta,
                            torch::stable::Tensor& blocks,
                            torch::stable::Tensor const& norm_weight,
                            torch::stable::Tensor const& qk_weight,
                            torch::stable::Tensor const& output_norm_weight,
                            std::optional<torch::stable::Tensor> output,
                            torch::stable::Tensor& q_out,
                            torch::stable::Tensor& q_sf, int64_t num_blocks,
                            int64_t block_write_idx, double eps,
                            double output_norm_eps) {
  constexpr int kHidden = 7168;
  constexpr int kSfCols = (kHidden / 32 + 3) / 4 * 4;  // 224
  int const num_tokens = static_cast<int>(prefix.size(0));
  int const device = prefix.get_device_index();
  torch::stable::accelerator::DeviceGuard const device_guard(device);
  cudaDeviceProp const* properties = get_device_prop();
  STD_TORCH_CHECK(properties->major == 10,
                  "Kimi K3 AttnRes requires the SM100 family");
  STD_TORCH_CHECK(prefix.size(1) == kHidden,
                  "Kimi K3 AttnRes MXFP8 requires hidden_size=7168, got ",
                  prefix.size(1));
  bool const write_bf16 = output.has_value();
  STD_TORCH_CHECK(
      prefix.stride(0) == kHidden &&
          (!delta.has_value() || delta->stride(0) == kHidden) &&
          (!write_bf16 || output->stride(0) == kHidden) &&
          q_out.stride(0) == kHidden && q_out.size(0) >= num_tokens &&
          q_out.element_size() == 1,
      "Kimi K3 AttnRes MXFP8 requires densely packed rows");
  STD_TORCH_CHECK(q_sf.element_size() == 1 &&
                      q_sf.numel() >= static_cast<int64_t>(
                                          (num_tokens + 127) / 128 * 128) *
                                          kSfCols,
                  "Kimi K3 AttnRes MXFP8: scale buffer too small");
  STD_TORCH_CHECK(
      num_blocks >= 0 && num_blocks <= 8 && num_blocks <= blocks.size(1),
      "Kimi K3 AttnRes: num_blocks must be 0..min(8, blocks.size(1))");
  STD_TORCH_CHECK(block_write_idx >= -1 && block_write_idx < blocks.size(1),
                  "Kimi K3 AttnRes: block_write_idx must be -1 or a valid "
                  "block row, got ",
                  block_write_idx);

  if (num_tokens == 0) {
    return;
  }

  using namespace sm100::fwd_prod_v2;
  cudaStream_t stream = get_current_cuda_stream(device);
  // Never dereferenced when write_bf16 is false.
  bf16_t* out_ptr = write_bf16 ? static_cast<bf16_t*>(output->data_ptr())
                               : static_cast<bf16_t*>(q_out.data_ptr());
  auto dispatch_blocks = [&](auto static_common_path) {
    constexpr bool STATIC_COMMON_PATH = decltype(static_common_path)::value;
    auto dispatch = [&](auto source_count) {
      constexpr int NUM_SOURCES = decltype(source_count)::value;
      launch_fwd<kHidden, NUM_SOURCES, 3, false, STATIC_COMMON_PATH, true,
                 true>(
          static_cast<bf16_t*>(blocks.data_ptr()),
          static_cast<bf16_t*>(prefix.data_ptr()),
          delta.has_value() ? static_cast<bf16_t const*>(delta->data_ptr())
                            : nullptr,
          static_cast<bf16_t const*>(qk_weight.data_ptr()),
          static_cast<bf16_t const*>(norm_weight.data_ptr()), out_ptr,
          num_tokens, static_cast<float>(eps), properties->multiProcessorCount,
          stream, static_cast<bf16_t const*>(output_norm_weight.data_ptr()),
          static_cast<float>(output_norm_eps),
          static_cast<int>(blocks.stride(0)),
          static_cast<int>(blocks.stride(1)),
          static_cast<int>(block_write_idx),
          static_cast<uint8_t*>(q_out.data_ptr()),
          static_cast<uint8_t*>(q_sf.data_ptr()), kSfCols,
          write_bf16 ? 1 : 0);
    };
    switch (num_blocks) {
      case 0:
        dispatch(std::integral_constant<int, 1>{});
        break;
      case 1:
        dispatch(std::integral_constant<int, 2>{});
        break;
      case 2:
        dispatch(std::integral_constant<int, 3>{});
        break;
      case 3:
        dispatch(std::integral_constant<int, 4>{});
        break;
      case 4:
        dispatch(std::integral_constant<int, 5>{});
        break;
      case 5:
        dispatch(std::integral_constant<int, 6>{});
        break;
      case 6:
        dispatch(std::integral_constant<int, 7>{});
        break;
      case 7:
        dispatch(std::integral_constant<int, 8>{});
        break;
      case 8:
        dispatch(std::integral_constant<int, 9>{});
        break;
    }
  };
  // Same path choice as kimi_k3_attn_res with an output norm.
  if (delta.has_value() && block_write_idx < 0) {
    dispatch_blocks(std::true_type{});
  } else {
    dispatch_blocks(std::false_type{});
  }
  cudaError_t const error = cudaGetLastError();
  STD_TORCH_CHECK(error == cudaSuccess,
                  "Kimi K3 AttnRes MXFP8 kernel launch failed: ",
                  cudaGetErrorString(error));
}

constexpr int64_t kTp8PostMinRows = 48;
constexpr int64_t kTp8PostMaxRows = 288;

// TP8 post-attention residual for the dense 7168-wide hybrid layout.
// Workspace pointers are owned by the hybrid runtime, as in Beam.
template <bool Columns>
static void tp8_post_impl(
    torch::stable::Tensor& prefix, const torch::stable::Tensor& shard,
    const torch::stable::Tensor& blocks, const torch::stable::Tensor& rms,
    const torch::stable::Tensor& qk, const torch::stable::Tensor& norm,
    torch::stable::Tensor& output, torch::stable::Tensor& codes,
    torch::stable::Tensor& scales, torch::stable::Tensor& flags,
    int64_t peers, int64_t multicast, int64_t local, int64_t rank,
    int64_t num_blocks, double eps, double out_eps) {
  using namespace sm100::fwd_prod_v2;
  namespace ar = vllm::mnnvl;
  constexpr int H = 7168;
  int const device = prefix.get_device_index();
  torch::stable::accelerator::DeviceGuard const device_guard(device);
  auto const* props = get_device_prop();
  STD_TORCH_CHECK(props->major == 10 && props->minor == 3 &&
                      props->multiProcessorCount == 152,
                  "TP8 direct post requires GB300");
  STD_TORCH_CHECK(prefix.dim() == 2 && prefix.size(1) == H &&
                      prefix.size(0) >= kTp8PostMinRows &&
                      prefix.size(0) <= kTp8PostMaxRows &&
                      prefix.size(0) % 8 == 0 && rank >= 0 && rank < 8 &&
                      num_blocks >= 1 && num_blocks <= 8 && peers &&
                      multicast && local,
                  "Invalid TP8 direct post shape or workspace");
  int const rows = static_cast<int>(prefix.size(0));
  auto check = [&](const torch::stable::Tensor& x, int64_t count, int bytes) {
    STD_TORCH_CHECK(x.get_device_index() == device && x.is_contiguous() &&
                        x.numel() == count && x.element_size() == bytes &&
                        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                        (bytes != 2 ||
                         x.scalar_type() ==
                             torch::headeronly::ScalarType::BFloat16),
                    "Invalid TP8 direct post tensor");
  };
  check(prefix, rows * H, 2);
  check(shard, rows * H, 2);
  check(blocks, rows * 8 * H, 2);
  check(rms, H, 2);
  check(qk, H, 2);
  check(norm, H, 2);
  check(output, rows * H, 2);
  check(codes, rows * H, 1);
  check(scales, (rows + 127) / 128 * 128 * (H / 32), 1);
  check(flags, 9, 4);

  ar::AllReduceKernelParams<bf16_t> p{};
  p.inputPtrs = reinterpret_cast<bf16_t**>(peers);
  p.mcastPtr = reinterpret_cast<bf16_t*>(multicast);
  p.localBufferPtr = reinterpret_cast<bf16_t*>(local);
  p.bufferFlags = static_cast<uint32_t*>(flags.data_ptr());
  p.nRanks = 8;
  p.rank = static_cast<int>(rank);
  p.numTokens = rows;
  p.tokenDim = H;
  p.shardPtr = static_cast<const bf16_t*>(shard.data_ptr());
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(rows, 7);
  cfg.blockDim = dim3(128);
  cfg.stream = get_current_cuda_stream(device);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  // Publish and rotate now. Only the post consumer reads the result.
  cudaError_t status;
  if constexpr (Columns) {
    status = cudaLaunchKernelEx(
        &cfg, &ar::columnPrescattered8<8, bf16_t, false, float4, true>, p);
  } else {
    status = cudaLaunchKernelEx(
        &cfg, &ar::twoshotAllreduceKernel<8, bf16_t, false, float4, true>, p);
  }
  STD_TORCH_CHECK(status == cudaSuccess,
                  "TP8 publish failed: ", cudaGetErrorString(status));

  auto launch = [&](auto n) {
    return launch_fwd<H, decltype(n)::value, 3, false, true, true, true, true>(
        static_cast<bf16_t*>(blocks.data_ptr()),
        static_cast<bf16_t*>(prefix.data_ptr()), p.localBufferPtr,
        static_cast<const bf16_t*>(qk.data_ptr()),
        static_cast<const bf16_t*>(rms.data_ptr()),
        static_cast<bf16_t*>(output.data_ptr()), rows, static_cast<float>(eps),
        props->multiProcessorCount, cfg.stream,
        static_cast<const bf16_t*>(norm.data_ptr()), static_cast<float>(out_eps),
        8 * H, H, -1, static_cast<uint8_t*>(codes.data_ptr()),
        static_cast<uint8_t*>(scales.data_ptr()), H / 32, 1, p.bufferFlags);
  };
  switch (num_blocks) {
    case 1: status = launch(std::integral_constant<int, 2>{}); break;
    case 2: status = launch(std::integral_constant<int, 3>{}); break;
    case 3: status = launch(std::integral_constant<int, 4>{}); break;
    case 4: status = launch(std::integral_constant<int, 5>{}); break;
    case 5: status = launch(std::integral_constant<int, 6>{}); break;
    case 6: status = launch(std::integral_constant<int, 7>{}); break;
    case 7: status = launch(std::integral_constant<int, 8>{}); break;
    case 8: status = launch(std::integral_constant<int, 9>{}); break;
  }
  STD_TORCH_CHECK(status == cudaSuccess,
                  "TP8 direct post failed: ", cudaGetErrorString(status));
}

int64_t kimi_k3_tp8_min_rows() { return kTp8PostMinRows; }

int64_t kimi_k3_tp8_max_rows() { return kTp8PostMaxRows; }

void kimi_k3_tp8_post(
    torch::stable::Tensor& prefix, const torch::stable::Tensor& shard,
    const torch::stable::Tensor& blocks, const torch::stable::Tensor& rms,
    const torch::stable::Tensor& qk, const torch::stable::Tensor& norm,
    torch::stable::Tensor& output, torch::stable::Tensor& codes,
    torch::stable::Tensor& scales, torch::stable::Tensor& flags,
    int64_t peers, int64_t multicast, int64_t local, int64_t rank,
    int64_t num_blocks, double eps, double out_eps) {
  tp8_post_impl<false>(prefix, shard, blocks, rms, qk, norm, output, codes,
                      scales, flags, peers, multicast, local, rank, num_blocks,
                      eps, out_eps);
}

void kimi_k3_tp8_columns(
    torch::stable::Tensor& prefix, const torch::stable::Tensor& shard,
    const torch::stable::Tensor& blocks, const torch::stable::Tensor& rms,
    const torch::stable::Tensor& qk, const torch::stable::Tensor& norm,
    torch::stable::Tensor& output, torch::stable::Tensor& codes,
    torch::stable::Tensor& scales, torch::stable::Tensor& flags,
    int64_t peers, int64_t multicast, int64_t local, int64_t rank,
    int64_t num_blocks, double eps, double out_eps) {
  tp8_post_impl<true>(prefix, shard, blocks, rms, qk, norm, output, codes,
                      scales, flags, peers, multicast, local, rank, num_blocks,
                      eps, out_eps);
}

void kimi_k3_attn_res_snapshot(
    torch::stable::Tensor& prefix, const torch::stable::Tensor& delta,
    const torch::stable::Tensor& blocks, const torch::stable::Tensor& rms,
    const torch::stable::Tensor& qk, const torch::stable::Tensor& norm,
    torch::stable::Tensor& output, torch::stable::Tensor& scales,
    torch::stable::Tensor& saved, int64_t site, int64_t count, bool mx,
    double eps, double out_eps) {
  using namespace sm100::fwd_prod_v2;
  constexpr int H = 7168;
  auto dev = prefix.get_device_index();
  torch::stable::accelerator::DeviceGuard guard(dev);
  const auto* p = get_device_prop();
  STD_TORCH_CHECK(
      p->major == 10 && p->minor == 3 && p->multiProcessorCount == 152,
      "Kimi K3 AttnRes snapshot requires GB300");
  STD_TORCH_CHECK((site == 76 || site == 80 || site == 88 || site == 92) &&
                      count == (site + 11) / 12 && prefix.dim() == 2 &&
                      prefix.size(1) == H && prefix.size(0) > 0 &&
                      ((prefix.size(0) <= 96 && prefix.size(0) % 6 == 0) ||
                       (prefix.size(0) <= 128 && prefix.size(0) % 8 == 0)),
                  "Kimi K3 AttnRes snapshot site or geometry");
  const int m = prefix.size(0);
  using S = torch::headeronly::ScalarType;
  auto valid = [&](const torch::stable::Tensor& x, int64_t n, S type) {
    STD_TORCH_CHECK(x.get_device_index() == dev && x.is_contiguous() &&
                        x.numel() == n && x.scalar_type() == type &&
                        (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0,
                    "Kimi K3 AttnRes snapshot operand");
  };
  valid(prefix, m * H, S::BFloat16);
  valid(delta, m * H, S::BFloat16);
  valid(blocks, m * 8 * H, S::BFloat16);
  valid(saved, m * H, S::BFloat16);
  valid(rms, H, S::BFloat16);
  valid(qk, H, S::BFloat16);
  valid(norm, H, S::BFloat16);
  valid(output, m * H, mx ? S::Byte : S::BFloat16);
  if (mx) valid(scales, 128 * 224, S::Byte);
  const torch::stable::Tensor* xs[] = {
      &prefix, &output, &saved, &delta, &blocks, &rms, &qk, &norm, &scales};
  for (int i = 0; i < (mx ? 9 : 8); ++i) {
    for (int j = 0; j < i; ++j) {
      if (j >= 3 && i != 8) continue;  // Read-only weights may share storage.
      auto a = reinterpret_cast<uintptr_t>(xs[i]->data_ptr());
      auto b = reinterpret_cast<uintptr_t>(xs[j]->data_ptr());
      STD_TORCH_CHECK(a + xs[i]->numel() * xs[i]->element_size() <= b ||
                          b + xs[j]->numel() * xs[j]->element_size() <= a,
                      "Kimi K3 AttnRes snapshot aliased storage");
    }
  }
  auto launch = [&](auto n, auto q) {
    constexpr int N = decltype(n)::value;
    constexpr bool Q = decltype(q)::value;
    static_assert(N == 8 || N == 9);
    auto err = launch_fwd<H, N, 3, false, true, true, Q, false, true>(
        static_cast<bf16_t*>(blocks.data_ptr()),
        static_cast<bf16_t*>(prefix.data_ptr()),
        static_cast<const bf16_t*>(delta.data_ptr()),
        static_cast<const bf16_t*>(qk.data_ptr()),
        static_cast<const bf16_t*>(rms.data_ptr()),
        static_cast<bf16_t*>(output.data_ptr()), m, static_cast<float>(eps),
        p->multiProcessorCount, get_current_cuda_stream(dev),
        static_cast<const bf16_t*>(norm.data_ptr()),
        static_cast<float>(out_eps), 8 * H, H, -1,
        Q ? static_cast<uint8_t*>(output.data_ptr()) : nullptr,
        Q ? static_cast<uint8_t*>(scales.data_ptr()) : nullptr, 224, Q ? 0 : 1,
        static_cast<bf16_t*>(saved.data_ptr()));
    STD_TORCH_CHECK(err == cudaSuccess,
                    "Kimi K3 AttnRes snapshot launch error ",
                    cudaGetErrorString(err));
  };
  auto dispatch = [&](auto n) {
    if (mx)
      launch(n, std::true_type{});
    else
      launch(n, std::false_type{});
  };
  if (count == 7)
    dispatch(std::integral_constant<int, 8>{});
  else
    dispatch(std::integral_constant<int, 9>{});
}
