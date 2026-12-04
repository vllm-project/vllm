// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// PCLB (Predict-and-Correct MoE expert load balancing): device code of the
// tensor-parallel router and the home route.
//
// - pclb_route_tp_kernel<kR, kE, kK, IndexT>, block = kBlock, at most
//   kTpRouteMaxGrid CTAs, each owning a chunk_elems slice of the flattened
//   topk ids. Pass 1 counts the layer's ids; the last CTA to arrive adds the
//   counts to cnt_out at the home slots, water-fills the replicas' (tile)
//   loads in warp 0 and publishes the replica table under a release flag
//   tagged with sync_gen. Pass 2 rewrites the ids in place into physical
//   slots: an id goes to its replica iff its Weyl hash is below the replica's
//   threshold, otherwise to its home slot.
// - pclb_route_home_kernel<kE, IndexT>: rewrites the ids in place through a
//   kE-entry table of home slots; graph-safe.
// - pclb_route_tp_decode_kernel<kR, kE, kK, IndexT>, one CTA: tensor-parallel
//   decode router that moves whole experts to their resident replicas;
//   graph-safe.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common.cuh"

namespace vllm {
namespace pclb {

__device__ __forceinline__ int32_t wsum_i(int32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xffffffffu, v);
#else
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
#endif
}

// At most this many CTAs, all co-resident: they spin on an in-kernel barrier.
constexpr uint32_t kTpRouteMaxGrid = 64;

struct TpRouteParams {
  void* __restrict__ ids;  // [n_ids] int32_t or int64_t, rewritten in place
  const int32_t* __restrict__ local_cur_all;  // [kNRep] replica residents of
                                              // all ranks (this layer's
                                              // cur_all row)
  int32_t* __restrict__ replica_table;  // [kNRep] (threshold << 10) | slot per
                                        // replica slot; 0 = no move
  int32_t* __restrict__ hist_scratch;   // [kE] zero on entry; reset by the last
                                        // CTA
  int32_t* __restrict__ bar_dev;  // [0] arrival counter, reset by the last
                                  // CTA; [1] (sync_gen << 2) | any_move
  int32_t* __restrict__ cnt_out;  // [kP]: += the layer's counts at the home
                                  // slots
  int64_t n_ids;
  int64_t chunk_elems;  // multiple of 4
  int32_t block_m;
  int32_t local_min_quota;
  int32_t iters;
  int32_t mtile_mode;
  int32_t sync_gen;  // launch tag in [1, 0x1FFFFFFF]
};

__device__ __forceinline__ int32_t ceil_tiles(int32_t h, int32_t bm,
                                              int32_t bm_shift, bool bm_pow2) {
  if (h <= 0) return 0;
  if (bm_pow2) return (h + bm - 1) >> bm_shift;
  return (h + bm - 1) / bm;
}

__device__ __forceinline__ void st_rel_gpu_s32(int32_t* ptr, int32_t val) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;" ::"l"(ptr), "r"(val)
               : "memory");
}

__device__ __forceinline__ int32_t ld_acq_gpu_s32(const int32_t* ptr) {
  int32_t val;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];"
               : "=r"(val)
               : "l"(ptr)
               : "memory");
  return val;
}

__device__ __forceinline__ int32_t atom_add_acq_rel_gpu_s32(int32_t* ptr,
                                                            int32_t val) {
  int32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(ptr), "r"(val)
               : "memory");
  return old;
}

// Routes one layer for tensor-parallel EP. Pass 1 counts the layer's ids; the
// last CTA water-fills the replica loads in warp 0 and publishes the replica
// table; pass 2 sends an id to its replica iff its Weyl hash
// ((pos * 0x9E3779B1 + e * 0x85EBCA6B) >> 15) is below the replica's
// threshold, else to its home slot. At most kTpRouteMaxGrid CTAs run, one
// per SM, so the launch bounds ask for no more occupancy than that.
template <int kR, int kE, int kK, typename IndexT>
__global__ void __launch_bounds__(kBlock, 1)
    pclb_route_tp_kernel(const TpRouteParams __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kNRep = kR * kK;
  static_assert(kNRep <= 32, "pclb_route_tp_kernel: kNRep <= 32");

  __shared__ int32_t sH2[4][kE];
  __shared__ int32_t sLocalCur[kNRep];
  __shared__ int32_t sLoad[kR];
  __shared__ int32_t sHasRep;
  __shared__ int32_t sLast;
  __shared__ int32_t sAnyMove;

  const int tid = static_cast<int>(threadIdx.x);
  const int bid = static_cast<int>(blockIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bank = warp & 3;

  if (warp == 0) {
    const int32_t e = (lane < kNRep) ? __ldg(p.local_cur_all + lane) : -1;
    if (lane < kNRep) sLocalCur[lane] = e;
    const bool ok =
        (lane < kNRep) && (e >= 0) && (e < kE) && ((e / kEH) != (lane / kK));
    const uint32_t m = __ballot_sync(0xffffffffu, ok);
    if (lane == 0) sHasRep = (m != 0u) ? 1 : 0;
  }
  __syncthreads();

  const int64_t lo = static_cast<int64_t>(bid) * p.chunk_elems;
  const int64_t hi_raw = lo + p.chunk_elems;
  const int64_t hi = hi_raw < p.n_ids ? hi_raw : p.n_ids;

  auto to_home_pid = [](int32_t raw) __attribute__((always_inline)) -> int32_t {
    const uint32_t eu = static_cast<uint32_t>(raw);
    if (eu >= static_cast<uint32_t>(kE)) return raw;
    return static_cast<int32_t>((eu / static_cast<uint32_t>(kEH)) *
                                    static_cast<uint32_t>(kLP) +
                                (eu % static_cast<uint32_t>(kEH)));
  };

  for (int e = tid; e < kE; e += kBlock) {
    sH2[0][e] = 0;
    sH2[1][e] = 0;
    sH2[2][e] = 0;
    sH2[3][e] = 0;
  }
  __syncthreads();

  // No replica: count and rewrite ids to home slots in one pass.
  if (sHasRep == 0) {
    if constexpr (sizeof(IndexT) == 4) {
      auto* ids = static_cast<int32_t*>(p.ids);
      const bool aligned4 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) &&
                            ((lo & 3LL) == 0LL);
      if (aligned4 && lo < hi) {
        const int64_t lo4 = lo >> 2;
        const int64_t hi4 = hi >> 2;
        auto* ids4 = reinterpret_cast<int4*>(ids);
        for (int64_t i = lo4 + tid; i < hi4; i += kBlock) {
          int4 v = ids4[i];
          if (static_cast<uint32_t>(v.x) < static_cast<uint32_t>(kE))
            atomicAdd(&sH2[bank][v.x], 1);
          if (static_cast<uint32_t>(v.y) < static_cast<uint32_t>(kE))
            atomicAdd(&sH2[bank][v.y], 1);
          if (static_cast<uint32_t>(v.z) < static_cast<uint32_t>(kE))
            atomicAdd(&sH2[bank][v.z], 1);
          if (static_cast<uint32_t>(v.w) < static_cast<uint32_t>(kE))
            atomicAdd(&sH2[bank][v.w], 1);
          v.x = to_home_pid(v.x);
          v.y = to_home_pid(v.y);
          v.z = to_home_pid(v.z);
          v.w = to_home_pid(v.w);
          ids4[i] = v;
        }
        const int64_t tail0 = hi4 << 2;
        for (int64_t i = tail0 + tid; i < hi; i += kBlock) {
          const int32_t e = ids[i];
          if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kE))
            atomicAdd(&sH2[bank][e], 1);
          ids[i] = to_home_pid(e);
        }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kBlock) {
          const int32_t e = ids[i];
          if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kE))
            atomicAdd(&sH2[bank][e], 1);
          ids[i] = to_home_pid(e);
        }
      }
    } else {
      auto* ids = static_cast<int64_t*>(p.ids);
      for (int64_t i = lo + tid; i < hi; i += kBlock) {
        const int64_t e = ids[i];
        if (static_cast<uint64_t>(e) < static_cast<uint64_t>(kE))
          atomicAdd(&sH2[bank][static_cast<uint32_t>(e)], 1);
        ids[i] = static_cast<int64_t>(to_home_pid(static_cast<int32_t>(e)));
      }
    }
    __syncthreads();
    for (int e = tid; e < kE; e += kBlock) {
      const int32_t v = sH2[0][e] + sH2[1][e] + sH2[2][e] + sH2[3][e];
      if (v != 0) atomicAdd(p.hist_scratch + e, v);
    }
    __syncthreads();
    if (tid == 0) {
      sLast = (atom_add_acq_rel_gpu_s32(p.bar_dev, 1) + 1 ==
               static_cast<int32_t>(gridDim.x))
                  ? 1
                  : 0;
    }
    __syncthreads();
    if (!sLast) return;
    if (tid == 0) p.bar_dev[0] = 0;
    for (int e = tid; e < kE; e += kBlock) {
      const int32_t h = p.hist_scratch[e];
      p.hist_scratch[e] = 0;
      if (h != 0) {
        const int home_slot = (e / kEH) * kLP + (e % kEH);
        p.cnt_out[home_slot] += h;
      }
    }
    return;
  }

  // Pass 1: count the ids, keeping up to 3 int4 (int32) or 4 longlong2 (int64)
  // vectors per thread in registers.
  int4 r4_0{0, 0, 0, 0}, r4_1{0, 0, 0, 0}, r4_2{0, 0, 0, 0};
  longlong2 r8_0{0, 0}, r8_1{0, 0}, r8_2{0, 0}, r8_3{0, 0};
  bool reg_cached = false;
  int64_t r_idx0 = 0, r_idx1 = 0, r_idx2 = 0, r_idx3 = 0;
  bool has0 = false, has1 = false, has2 = false, has3 = false;

  if constexpr (sizeof(IndexT) == 4) {
    const auto* ids = static_cast<const int32_t*>(p.ids);
    const bool aligned4 =
        ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) && ((lo & 3LL) == 0LL);
    const int64_t cnt_cta = hi - lo;
    if (aligned4 && cnt_cta > 0 && ((cnt_cta & 3LL) == 0LL) &&
        cnt_cta <= static_cast<int64_t>(kBlock * 12)) {
      reg_cached = true;
      const int64_t lo4 = lo >> 2;
      const int64_t hi4 = hi >> 2;
      const int4* __restrict__ ids4 = reinterpret_cast<const int4*>(ids);
      r_idx0 = lo4 + tid;
      if (r_idx0 < hi4) {
        has0 = true;
        r4_0 = __ldg(ids4 + r_idx0);
        if (static_cast<uint32_t>(r4_0.x) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][r4_0.x], 1);
        if (static_cast<uint32_t>(r4_0.y) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][r4_0.y], 1);
        if (static_cast<uint32_t>(r4_0.z) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][r4_0.z], 1);
        if (static_cast<uint32_t>(r4_0.w) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][r4_0.w], 1);
      }
      r_idx1 = r_idx0 + kBlock;
      if (r_idx1 < hi4) {
        has1 = true;
        r4_1 = __ldg(ids4 + r_idx1);
        if (static_cast<uint32_t>(r4_1.x) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][r4_1.x], 1);
        if (static_cast<uint32_t>(r4_1.y) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][r4_1.y], 1);
        if (static_cast<uint32_t>(r4_1.z) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][r4_1.z], 1);
        if (static_cast<uint32_t>(r4_1.w) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][r4_1.w], 1);
      }
      r_idx2 = r_idx1 + kBlock;
      if (r_idx2 < hi4) {
        has2 = true;
        r4_2 = __ldg(ids4 + r_idx2);
        if (static_cast<uint32_t>(r4_2.x) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][r4_2.x], 1);
        if (static_cast<uint32_t>(r4_2.y) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][r4_2.y], 1);
        if (static_cast<uint32_t>(r4_2.z) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][r4_2.z], 1);
        if (static_cast<uint32_t>(r4_2.w) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][r4_2.w], 1);
      }
    } else if (aligned4 && lo < hi) {
      const int64_t lo4 = lo >> 2;
      const int64_t hi4 = hi >> 2;
      const int4* __restrict__ ids4 = reinterpret_cast<const int4*>(ids);
      for (int64_t i = lo4 + tid; i < hi4; i += kBlock) {
        const int4 v = __ldg(ids4 + i);
        if (static_cast<uint32_t>(v.x) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][v.x], 1);
        if (static_cast<uint32_t>(v.y) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][v.y], 1);
        if (static_cast<uint32_t>(v.z) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][v.z], 1);
        if (static_cast<uint32_t>(v.w) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][v.w], 1);
      }
      const int64_t tail0 = hi4 << 2;
      for (int64_t i = tail0 + tid; i < hi; i += kBlock) {
        const int32_t e = __ldg(ids + i);
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][e], 1);
      }
    } else {
      for (int64_t i = lo + tid; i < hi; i += kBlock) {
        const int32_t e = __ldg(ids + i);
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kE))
          atomicAdd(&sH2[bank][e], 1);
      }
    }
  } else {
    const auto* ids = static_cast<const int64_t*>(p.ids);
    const bool aligned2 =
        ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) && ((lo & 1LL) == 0LL);
    const int64_t cnt_cta = hi - lo;
    if (aligned2 && cnt_cta > 0 && ((cnt_cta & 1LL) == 0LL) &&
        cnt_cta <= static_cast<int64_t>(kBlock * 8)) {
      reg_cached = true;
      const int64_t lo2 = lo >> 1;
      const int64_t hi2 = hi >> 1;
      const longlong2* __restrict__ ids2 =
          reinterpret_cast<const longlong2*>(ids);
      r_idx0 = lo2 + tid;
      if (r_idx0 < hi2) {
        has0 = true;
        r8_0 = __ldg(ids2 + r_idx0);
        if (static_cast<uint64_t>(r8_0.x) < static_cast<uint64_t>(kE))
          atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_0.x)], 1);
        if (static_cast<uint64_t>(r8_0.y) < static_cast<uint64_t>(kE))
          atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_0.y)], 1);
      }
      r_idx1 = r_idx0 + kBlock;
      if (r_idx1 < hi2) {
        has1 = true;
        r8_1 = __ldg(ids2 + r_idx1);
        if (static_cast<uint64_t>(r8_1.x) < static_cast<uint64_t>(kE))
          atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_1.x)], 1);
        if (static_cast<uint64_t>(r8_1.y) < static_cast<uint64_t>(kE))
          atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_1.y)], 1);
      }
      r_idx2 = r_idx1 + kBlock;
      if (r_idx2 < hi2) {
        has2 = true;
        r8_2 = __ldg(ids2 + r_idx2);
        if (static_cast<uint64_t>(r8_2.x) < static_cast<uint64_t>(kE))
          atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_2.x)], 1);
        if (static_cast<uint64_t>(r8_2.y) < static_cast<uint64_t>(kE))
          atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_2.y)], 1);
      }
      r_idx3 = r_idx2 + kBlock;
      if (r_idx3 < hi2) {
        has3 = true;
        r8_3 = __ldg(ids2 + r_idx3);
        if (static_cast<uint64_t>(r8_3.x) < static_cast<uint64_t>(kE))
          atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_3.x)], 1);
        if (static_cast<uint64_t>(r8_3.y) < static_cast<uint64_t>(kE))
          atomicAdd(&sH2[bank][static_cast<uint32_t>(r8_3.y)], 1);
      }
    } else {
      for (int64_t i = lo + tid; i < hi; i += kBlock) {
        const int64_t e = __ldg(ids + i);
        if (static_cast<uint64_t>(e) < static_cast<uint64_t>(kE))
          atomicAdd(&sH2[bank][static_cast<uint32_t>(e)], 1);
      }
    }
  }
  __syncthreads();

  // Flush the CTA histogram to hist_scratch; clear sH2[1] for pass 2.
  for (int e = tid; e < kE; e += kBlock) {
    const int32_t v = sH2[0][e] + sH2[1][e] + sH2[2][e] + sH2[3][e];
    if (v != 0) atomicAdd(p.hist_scratch + e, v);
    sH2[1][e] = 0;
  }
  __syncthreads();
  if (tid == 0) {
    sLast = (atom_add_acq_rel_gpu_s32(p.bar_dev, 1) + 1 ==
             static_cast<int32_t>(gridDim.x))
                ? 1
                : 0;
  }
  __syncthreads();

  // Last CTA: water-fill in warp 0 and publish the replica table.
  if (sLast) {
    if (tid == 0) p.bar_dev[0] = 0;
    for (int e = tid; e < kE; e += kBlock) {
      const int32_t h = p.hist_scratch[e];
      sH2[0][e] = h;
      p.hist_scratch[e] = 0;
      if (h != 0) {
        const int home_slot = (e / kEH) * kLP + (e % kEH);
        p.cnt_out[home_slot] += h;
      }
    }
    __syncthreads();

    const int32_t bm = p.block_m > 1 ? p.block_m : 1;
    const bool bm_pow2 = (bm & (bm - 1)) == 0;
    const int32_t bm_shift = bm_pow2 ? (__ffs(bm) - 1) : 0;
    const bool mtile = ((p.mtile_mode & 1) != 0) && (bm > 1);

    if (warp < kR) {
      const int base = warp * kEH;
      int32_t part = 0;
#pragma unroll
      for (int o = lane; o < kEH; o += 32) {
        const int32_t h = sH2[0][base + o];
        part += mtile ? ceil_tiles(h, bm, bm_shift, bm_pow2) : h;
      }
      const int32_t rsum = wsum_i(part);
      if (lane == 0) sLoad[warp] = rsum;
    }
    __syncthreads();

    if (warp == 0) {
      const int32_t my_e = (lane < kNRep) ? sLocalCur[lane] : -1;
      const int my_di = lane / kK;
      const int my_hi = (my_e >= 0 && my_e < kE) ? (my_e / kEH) : -1;
      bool my_ok = (lane < kNRep) && (my_hi >= 0) && (my_hi != my_di);
      // Keep only the lowest slot of an expert held by several replicas.
      const uint32_t same_m =
          __match_any_sync(0xffffffffu, my_ok ? my_e : -(lane + 2));
      if (my_ok && (__ffs(static_cast<int>(same_m)) - 1) != lane) my_ok = false;

      const int32_t my_h = my_ok ? sH2[0][my_e] : 0;
      const int32_t my_g =
          (my_ok && my_h > 0)
              ? (mtile ? ceil_tiles(my_h, bm, bm_shift, bm_pow2) : my_h)
              : 0;
      int32_t my_x = 0;
      int32_t my_load = (lane < kR) ? sLoad[lane] : 0;

      const uint32_t act_m = __ballot_sync(0xffffffffu, my_ok && my_g > 0);
      if (act_m != 0u) {
        const bool can_pack =
            (__ballot_sync(0xffffffffu, my_g >= 4096) == 0u) && (kR <= 16);
        const int max_it = p.iters < 8 ? p.iters : 8;
        if (can_pack) {
          // Packed water-fill: (home:4, dest:4, g:12, x:12) per lane in one
          // uint32.
          uint32_t my_pack = (my_ok && my_g > 0)
                                 ? (static_cast<uint32_t>(my_hi & 15) |
                                    (static_cast<uint32_t>(my_di & 15) << 4) |
                                    (static_cast<uint32_t>(my_g & 4095) << 8))
                                 : 0u;
          for (int it = 0; it < max_it; ++it) {
            int32_t changed = 0;
            uint32_t m = act_m;
            while (m != 0u) {
              const int i = __ffs(static_cast<int>(m)) - 1;
              m &= (m - 1u);
              const uint32_t pk = __shfl_sync(0xffffffffu, my_pack, i);
              const int hi_i = static_cast<int>(pk & 15u);
              const int di_i = static_cast<int>((pk >> 4) & 15u);
              const int32_t gi = static_cast<int32_t>((pk >> 8) & 4095u);
              const int32_t xi = static_cast<int32_t>(pk >> 20);
              const int32_t lhi = __shfl_sync(0xffffffffu, my_load, hi_i);
              const int32_t ldi = __shfl_sync(0xffffffffu, my_load, di_i);
              int32_t nx = xi + ((lhi - ldi) >> 1);
              nx = nx > 0 ? nx : 0;
              nx = nx < gi ? nx : gi;
              const int32_t dl = nx - xi;
              if (dl != 0) {
                if (lane == hi_i) my_load -= dl;
                if (lane == di_i) my_load += dl;
                if (lane == i)
                  my_pack = (my_pack & 0x000FFFFFu) |
                            (static_cast<uint32_t>(nx) << 20);
                changed = 1;
              }
            }
            if (!changed) break;
          }
          my_x = static_cast<int32_t>(my_pack >> 20);
        } else {
          const uint32_t my_meta =
              (my_ok && my_g > 0) ? (static_cast<uint32_t>(my_hi & 15) |
                                     (static_cast<uint32_t>(my_di & 15) << 4) |
                                     (static_cast<uint32_t>(my_g) << 8))
                                  : 0u;
          for (int it = 0; it < max_it; ++it) {
            int32_t changed = 0;
            uint32_t m = act_m;
            while (m != 0u) {
              const int i = __ffs(static_cast<int>(m)) - 1;
              m &= (m - 1u);
              const uint32_t mt = __shfl_sync(0xffffffffu, my_meta, i);
              const int32_t xi = __shfl_sync(0xffffffffu, my_x, i);
              const int hi_i = static_cast<int>(mt & 15u);
              const int di_i = static_cast<int>((mt >> 4) & 15u);
              const int32_t gi = static_cast<int32_t>(mt >> 8);
              const int32_t lhi = __shfl_sync(0xffffffffu, my_load, hi_i);
              const int32_t ldi = __shfl_sync(0xffffffffu, my_load, di_i);
              int32_t nx = xi + ((lhi - ldi) >> 1);
              nx = nx > 0 ? nx : 0;
              nx = nx < gi ? nx : gi;
              const int32_t dl = nx - xi;
              if (dl != 0) {
                if (lane == hi_i) my_load -= dl;
                if (lane == di_i) my_load += dl;
                if (lane == i) my_x = nx;
                changed = 1;
              }
            }
            if (!changed) break;
          }
        }
      }

      int32_t slot_val = 0;
      bool did_move = false;
      if (lane < kNRep) {
        if (my_ok && my_x > 0 && my_h > 0) {
          int32_t mv = mtile ? ((my_x >= my_g) ? my_h : (my_x * bm))
                             : floor_to_tile(my_x, bm);
          if (mv > my_h) mv = my_h;
          if (mv >= p.local_min_quota) {
            uint32_t tc;
            if (mv >= my_h) {
              tc = static_cast<uint32_t>(kThrOne);
            } else {
              int32_t mv_eff = mv;
              if (mtile) {
                const int32_t slack = my_g * bm - my_h;
                mv_eff = mv - (slack >> 1);
                if (mv_eff < 1) mv_eff = 1;
              }
              tc = static_cast<uint32_t>(__fdividef(
                  static_cast<float>(mv_eff) * static_cast<float>(kThrOne),
                  static_cast<float>(my_h)));
              if (tc >= static_cast<uint32_t>(kThrOne))
                tc = static_cast<uint32_t>(kThrOne) - 1u;
            }
            const int alt = my_di * kLP + kEH + (lane % kK);
            slot_val = static_cast<int32_t>((tc << kAltBits) |
                                            static_cast<uint32_t>(alt));
            did_move = true;
          }
        }
        p.replica_table[lane] = slot_val;
      }
      const uint32_t mm = __ballot_sync(0xffffffffu, did_move);
      if (lane == 0) sAnyMove = (mm != 0u) ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0) {
      const int32_t pub = (p.sync_gen << 2) | (sAnyMove & 3);
      st_rel_gpu_s32(p.bar_dev + 1, pub);
    }
  } else {
    if (tid == 0) {
      int32_t v = ld_acq_gpu_s32(p.bar_dev + 1);
      while ((v >> 2) != p.sync_gen) {
        __nanosleep(32);
        v = ld_acq_gpu_s32(p.bar_dev + 1);
      }
      sAnyMove = v & 3;
    }
  }
  __syncthreads();

  if (lo >= hi) return;

  // Pass 2, nothing moved: rewrite ids to home slots.
  if (sAnyMove == 0) {
    if constexpr (sizeof(IndexT) == 4) {
      auto* ids = static_cast<int32_t*>(p.ids);
      if (reg_cached) {
        auto* ids4 = reinterpret_cast<int4*>(ids);
        if (has0) {
          r4_0.x = to_home_pid(r4_0.x);
          r4_0.y = to_home_pid(r4_0.y);
          r4_0.z = to_home_pid(r4_0.z);
          r4_0.w = to_home_pid(r4_0.w);
          ids4[r_idx0] = r4_0;
        }
        if (has1) {
          r4_1.x = to_home_pid(r4_1.x);
          r4_1.y = to_home_pid(r4_1.y);
          r4_1.z = to_home_pid(r4_1.z);
          r4_1.w = to_home_pid(r4_1.w);
          ids4[r_idx1] = r4_1;
        }
        if (has2) {
          r4_2.x = to_home_pid(r4_2.x);
          r4_2.y = to_home_pid(r4_2.y);
          r4_2.z = to_home_pid(r4_2.z);
          r4_2.w = to_home_pid(r4_2.w);
          ids4[r_idx2] = r4_2;
        }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kBlock)
          ids[i] = to_home_pid(ids[i]);
      }
    } else {
      auto* ids = static_cast<int64_t*>(p.ids);
      if (reg_cached) {
        auto* ids2 = reinterpret_cast<longlong2*>(ids);
        if (has0) {
          r8_0.x = to_home_pid(static_cast<int32_t>(r8_0.x));
          r8_0.y = to_home_pid(static_cast<int32_t>(r8_0.y));
          ids2[r_idx0] = r8_0;
        }
        if (has1) {
          r8_1.x = to_home_pid(static_cast<int32_t>(r8_1.x));
          r8_1.y = to_home_pid(static_cast<int32_t>(r8_1.y));
          ids2[r_idx1] = r8_1;
        }
        if (has2) {
          r8_2.x = to_home_pid(static_cast<int32_t>(r8_2.x));
          r8_2.y = to_home_pid(static_cast<int32_t>(r8_2.y));
          ids2[r_idx2] = r8_2;
        }
        if (has3) {
          r8_3.x = to_home_pid(static_cast<int32_t>(r8_3.x));
          r8_3.y = to_home_pid(static_cast<int32_t>(r8_3.y));
          ids2[r_idx3] = r8_3;
        }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kBlock)
          ids[i] =
              static_cast<int64_t>(to_home_pid(static_cast<int32_t>(ids[i])));
      }
    }
    return;
  }

  // Pass 2: load the replica table and route by Weyl hash.
  if (tid < kNRep) {
    const int32_t sp = p.replica_table[tid];
    if (sp != 0) sH2[1][sLocalCur[tid]] = sp;
  }
  __syncthreads();

  auto map_weyl = [&](int32_t raw, uint32_t pos)
                      __attribute__((always_inline)) -> int32_t {
    const uint32_t eu = static_cast<uint32_t>(raw);
    if (eu >= static_cast<uint32_t>(kE)) return raw;
    const uint32_t sp = static_cast<uint32_t>(sH2[1][eu]);
    if (sp == 0u) {
      return static_cast<int32_t>((eu / static_cast<uint32_t>(kEH)) *
                                      static_cast<uint32_t>(kLP) +
                                  (eu % static_cast<uint32_t>(kEH)));
    }
    const uint32_t thr = sp >> kAltBits;
    if (thr >= static_cast<uint32_t>(kThrOne))
      return static_cast<int32_t>(sp & 1023u);
    const uint32_t h = (pos * 0x9E3779B1u + eu * 0x85EBCA6Bu) >> 15;
    if (h < thr) return static_cast<int32_t>(sp & 1023u);
    return static_cast<int32_t>((eu / static_cast<uint32_t>(kEH)) *
                                    static_cast<uint32_t>(kLP) +
                                (eu % static_cast<uint32_t>(kEH)));
  };

  if constexpr (sizeof(IndexT) == 4) {
    auto* ids = static_cast<int32_t*>(p.ids);
    if (reg_cached) {
      auto* ids4 = reinterpret_cast<int4*>(ids);
      if (has0) {
        const uint32_t p0 = static_cast<uint32_t>(r_idx0 << 2);
        r4_0.x = map_weyl(r4_0.x, p0);
        r4_0.y = map_weyl(r4_0.y, p0 + 1u);
        r4_0.z = map_weyl(r4_0.z, p0 + 2u);
        r4_0.w = map_weyl(r4_0.w, p0 + 3u);
        ids4[r_idx0] = r4_0;
      }
      if (has1) {
        const uint32_t p1 = static_cast<uint32_t>(r_idx1 << 2);
        r4_1.x = map_weyl(r4_1.x, p1);
        r4_1.y = map_weyl(r4_1.y, p1 + 1u);
        r4_1.z = map_weyl(r4_1.z, p1 + 2u);
        r4_1.w = map_weyl(r4_1.w, p1 + 3u);
        ids4[r_idx1] = r4_1;
      }
      if (has2) {
        const uint32_t p2 = static_cast<uint32_t>(r_idx2 << 2);
        r4_2.x = map_weyl(r4_2.x, p2);
        r4_2.y = map_weyl(r4_2.y, p2 + 1u);
        r4_2.z = map_weyl(r4_2.z, p2 + 2u);
        r4_2.w = map_weyl(r4_2.w, p2 + 3u);
        ids4[r_idx2] = r4_2;
      }
    } else {
      for (int64_t i = lo + tid; i < hi; i += kBlock)
        ids[i] = map_weyl(ids[i], static_cast<uint32_t>(i));
    }
  } else {
    auto* ids = static_cast<int64_t*>(p.ids);
    if (reg_cached) {
      auto* ids2 = reinterpret_cast<longlong2*>(ids);
      if (has0) {
        const uint32_t p0 = static_cast<uint32_t>(r_idx0 << 1);
        r8_0.x = map_weyl(static_cast<int32_t>(r8_0.x), p0);
        r8_0.y = map_weyl(static_cast<int32_t>(r8_0.y), p0 + 1u);
        ids2[r_idx0] = r8_0;
      }
      if (has1) {
        const uint32_t p1 = static_cast<uint32_t>(r_idx1 << 1);
        r8_1.x = map_weyl(static_cast<int32_t>(r8_1.x), p1);
        r8_1.y = map_weyl(static_cast<int32_t>(r8_1.y), p1 + 1u);
        ids2[r_idx1] = r8_1;
      }
      if (has2) {
        const uint32_t p2 = static_cast<uint32_t>(r_idx2 << 1);
        r8_2.x = map_weyl(static_cast<int32_t>(r8_2.x), p2);
        r8_2.y = map_weyl(static_cast<int32_t>(r8_2.y), p2 + 1u);
        ids2[r_idx2] = r8_2;
      }
      if (has3) {
        const uint32_t p3 = static_cast<uint32_t>(r_idx3 << 1);
        r8_3.x = map_weyl(static_cast<int32_t>(r8_3.x), p3);
        r8_3.y = map_weyl(static_cast<int32_t>(r8_3.y), p3 + 1u);
        ids2[r_idx3] = r8_3;
      }
    } else {
      for (int64_t i = lo + tid; i < hi; i += kBlock)
        ids[i] = static_cast<int64_t>(
            map_weyl(static_cast<int32_t>(ids[i]), static_cast<uint32_t>(i)));
    }
  }
}

// Rewrites ids in place through phys_map, a kE-entry table of home slots;
// graph-safe.
template <int kE, typename IndexT>
__global__ void __launch_bounds__(kBlock)
    pclb_route_home_kernel(void* __restrict__ ids_void,
                           const int32_t* __restrict__ phys_map,
                           int64_t n_ids) {
  __shared__ int32_t sMap[kE];
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < kE; e += kBlock) {
    sMap[e] = __ldg(phys_map + e);
  }
  __syncthreads();

  auto map_id = [&](int32_t raw) __attribute__((always_inline)) -> int32_t {
    const uint32_t eu = static_cast<uint32_t>(raw);
    return (eu < static_cast<uint32_t>(kE)) ? sMap[eu] : raw;
  };

  const int64_t gtid = static_cast<int64_t>(blockIdx.x) * kBlock + tid;
  const int64_t gstride = static_cast<int64_t>(gridDim.x) * kBlock;

  if constexpr (sizeof(IndexT) == 4) {
    auto* ids = static_cast<int32_t*>(ids_void);
    if ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) {
      const int64_t n4 = n_ids >> 2;
      auto* ids4 = reinterpret_cast<int4*>(ids);
      for (int64_t i = gtid; i < n4; i += gstride) {
        int4 v = ids4[i];
        v.x = map_id(v.x);
        v.y = map_id(v.y);
        v.z = map_id(v.z);
        v.w = map_id(v.w);
        ids4[i] = v;
      }
      const int64_t tail0 = n4 << 2;
      for (int64_t i = tail0 + gtid; i < n_ids; i += gstride) {
        ids[i] = map_id(ids[i]);
      }
    } else {
      for (int64_t i = gtid; i < n_ids; i += gstride) {
        ids[i] = map_id(ids[i]);
      }
    }
  } else {
    auto* ids = static_cast<int64_t*>(ids_void);
    if ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) {
      const int64_t n2 = n_ids >> 1;
      auto* ids2 = reinterpret_cast<longlong2*>(ids);
      for (int64_t i = gtid; i < n2; i += gstride) {
        longlong2 v = ids2[i];
        v.x = static_cast<int64_t>(map_id(static_cast<int32_t>(v.x)));
        v.y = static_cast<int64_t>(map_id(static_cast<int32_t>(v.y)));
        ids2[i] = v;
      }
      const int64_t tail0 = n2 << 1;
      for (int64_t i = tail0 + gtid; i < n_ids; i += gstride) {
        ids[i] = static_cast<int64_t>(map_id(static_cast<int32_t>(ids[i])));
      }
    } else {
      for (int64_t i = gtid; i < n_ids; i += gstride) {
        ids[i] = static_cast<int64_t>(map_id(static_cast<int32_t>(ids[i])));
      }
    }
  }
}

// Single-CTA, graph-safe decode router for tensor-parallel EP. Every rank sees
// the same batch, so each one counts it, moves whole experts to their resident
// replicas while that relieves the more loaded of the two ranks (an active
// expert costs its tokens plus active_weight), and remaps the ids, with no
// cross-rank traffic. Also adds the counts to cnt_row at the home slots.
template <int kR, int kE, int kK, typename IndexT>
__global__ void __launch_bounds__(kBlock)
    pclb_route_tp_decode_kernel(void* __restrict__ ids_void,
                                const int32_t* __restrict__ cur_all_row,
                                int32_t* __restrict__ cnt_row, int64_t n_ids,
                                int32_t active_weight) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kNRep = kR * kK;
  __shared__ int32_t sH[kE];
  __shared__ int32_t sMap[kE];
  __shared__ int32_t sCur[kNRep];
  __shared__ int64_t sLoad[kR];
  __shared__ int32_t sEdgeE[kNRep];
  __shared__ int32_t sEdgeHi[kNRep];
  __shared__ int32_t sEdgeDi[kNRep];
  __shared__ int32_t sEdgeAlt[kNRep];
  __shared__ int64_t sEdgeC[kNRep];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int e = tid; e < kE; e += kBlock) {
    sH[e] = 0;
    sMap[e] = (e / kEH) * kLP + (e % kEH);
  }
  if (tid < kNRep) {
    sCur[tid] = __ldg(cur_all_row + tid);
  }
  __syncthreads();

  auto* ids = static_cast<IndexT*>(ids_void);
  for (int64_t i = tid; i < n_ids; i += kBlock) {
    const int32_t raw = static_cast<int32_t>(ids[i]);
    const uint32_t eu = static_cast<uint32_t>(raw);
    if (eu < static_cast<uint32_t>(kE)) {
      atomicAdd(&sH[eu], 1);
    }
  }
  __syncthreads();

  for (int e = tid; e < kE; e += kBlock) {
    const int32_t c = sH[e];
    if (c != 0) {
      const int hs = (e / kEH) * kLP + (e % kEH);
      atomicAdd(cnt_row + hs, c);
    }
  }

  const int64_t w_act =
      static_cast<int64_t>(active_weight > 0 ? active_weight : 0);
  if (warp < kR) {
    const int base = warp * kEH;
    int64_t part = 0;
#pragma unroll
    for (int o = lane; o < kEH; o += 32) {
      const int32_t h = sH[base + o];
      if (h > 0) part += static_cast<int64_t>(h) + w_act;
    }
    const int64_t rsum = wsum_i64(part);
    if (lane == 0) sLoad[warp] = rsum;
  }
  __syncthreads();

  if (tid == 0) {
    int nv = 0;
    for (int q = 0; q < kNRep; ++q) {
      const int32_t e = sCur[q];
      const int di = q / kK;
      if (e < 0 || e >= kE) continue;
      const int hi = e / kEH;
      if (hi == di) continue;
      const int32_t h = sH[e];
      if (h <= 0) continue;
      bool dup = false;
      for (int j = 0; j < nv; ++j) {
        if (sEdgeE[j] == e) {
          dup = true;
          break;
        }
      }
      if (dup) continue;
      sEdgeE[nv] = e;
      sEdgeHi[nv] = hi;
      sEdgeDi[nv] = di;
      sEdgeAlt[nv] = di * kLP + kEH + (q % kK);
      sEdgeC[nv] = static_cast<int64_t>(h) + w_act;
      ++nv;
    }
    uint32_t mv_mask = 0u;
    const int max_it = nv < 16 ? nv : 16;
    for (int it = 0; it < max_it; ++it) {
      int best_i = -1;
      int64_t best_gain = 0;
      for (int i = 0; i < nv; ++i) {
        const int64_t ce = sEdgeC[i];
        const bool is_mv = ((mv_mask >> i) & 1u) != 0u;
        const int src = is_mv ? sEdgeDi[i] : sEdgeHi[i];
        const int dst = is_mv ? sEdgeHi[i] : sEdgeDi[i];
        const int64_t diff = sLoad[src] - sLoad[dst];
        if (diff > ce) {
          const int64_t rem = diff - ce;
          const int64_t gain = ce < rem ? ce : rem;
          if (gain > best_gain) {
            best_gain = gain;
            best_i = i;
          }
        }
      }
      if (best_i < 0) break;
      const int64_t ce = sEdgeC[best_i];
      const bool is_mv = ((mv_mask >> best_i) & 1u) != 0u;
      if (!is_mv) {
        sLoad[sEdgeHi[best_i]] -= ce;
        sLoad[sEdgeDi[best_i]] += ce;
        mv_mask |= (1u << best_i);
      } else {
        sLoad[sEdgeDi[best_i]] -= ce;
        sLoad[sEdgeHi[best_i]] += ce;
        mv_mask &= ~(1u << best_i);
      }
    }
    for (int i = 0; i < nv; ++i) {
      if ((mv_mask >> i) & 1u) {
        sMap[sEdgeE[i]] = sEdgeAlt[i];
      }
    }
  }
  __syncthreads();

  for (int64_t i = tid; i < n_ids; i += kBlock) {
    const int32_t raw = static_cast<int32_t>(ids[i]);
    const uint32_t eu = static_cast<uint32_t>(raw);
    if (eu < static_cast<uint32_t>(kE)) {
      ids[i] = static_cast<IndexT>(sMap[eu]);
    }
  }
}

}  // namespace pclb
}  // namespace vllm
