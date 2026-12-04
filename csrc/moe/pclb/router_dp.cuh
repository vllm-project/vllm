// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// PCLB (Predict-and-Correct MoE expert load balancing): device code of the
// data-parallel (DP) router.
//
// - pclb_assign_dp_quotas_kernel<kR, kE, kK, IndexT, kUsePDL>, block = kBlock,
//   grid = min(kDpRouteMaxGrid, ceil(n_ids / 1024)) and at least one CTA even
//   for an empty batch (peers wait for its stamp). It counts this rank's
//   expert histogram, publishes it on the rank's board, gathers every peer's
//   histogram and epoch-tagged replica directory, water-fills the global
//   loads, assigns each rank its prefix-conserved share of every replica's
//   move quota and writes the per-CTA quotas for pclb_route_exact_kernel and
//   the (threshold << 10) | slot split row.
// - pclb_route_exact_kernel<IndexT, kUsePDL>, same grid, launched right after
//   the kernel above: rewrites topk_ids in place to physical slots, moving
//   exactly the per-CTA quota of tokens.
//
// make_fast_div (router_dp.cu) builds the FastDivU32 parameters.

#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common.cuh"

namespace vllm {
namespace pclb {

__device__ __forceinline__ int64_t ld_acq_sys64(const int64_t* p) {
  int64_t v;
  asm volatile("ld.acquire.sys.global.s64 %0, [%1];"
               : "=l"(v)
               : "l"(p)
               : "memory");
  return v;
}

// At most this many CTAs; also the row count of blk_hist and blk_quota.
constexpr uint32_t kDpRouteMaxGrid = 32;
// Quota of an expert whose tokens in the CTA all move.
constexpr int32_t kQuotaAll = 0x7FFFFFFF;

constexpr int kMaxExactE = 512;
constexpr int kMaxExactNRep = 32;  // K * R replica slots, K * R <= 32

// Unsigned division by a precomputed divisor (exact for x <= 2^28).
struct FastDivU32 {
  uint32_t d;
  uint32_t mul;
  uint32_t shift;
  uint32_t mask;  // != 0xFFFFFFFFu when d is power of 2
};

__device__ __forceinline__ uint32_t fast_divmod_u32(uint32_t x,
                                                    const FastDivU32& fd,
                                                    uint32_t& rem) {
  if (fd.mask != 0xFFFFFFFFu) {
    rem = x & fd.mask;
    return x >> fd.shift;
  }
  const uint32_t q = __umulhi(x << 1, fd.mul) >> fd.shift;
  rem = x - q * fd.d;
  return q;
}

struct ExactRouteParams {
  void* __restrict__ ids;  // [n_ids] int32_t or int64_t rewritten in place
  const int32_t* __restrict__ split_exact;  // [num_logical] ((q + 1) << 10) |
                                            // replica slot, or 0
  const int32_t* __restrict__ blk_quota;    // [grid * n_rep] per-CTA quotas
  int64_t n_ids;
  int64_t chunk_elems;
  uint32_t num_logical;
  uint32_t num_local;
  uint32_t n_rep;
  FastDivU32 home_div;
  // Optional [1], null in every caller: 0 = route by quota, 1 = already
  // routed, 2 = route home.
  const int32_t* __restrict__ route_mode = nullptr;
};

template <typename IndexT, bool kUsePDL>
__global__ void __launch_bounds__(kBlock)
    pclb_route_exact_kernel(const ExactRouteParams __grid_constant__ p) {
  __shared__ int32_t sSplit[kMaxExactE];
  __shared__ int32_t sQuota[kMaxExactNRep];
  __shared__ int32_t sRem[2][kMaxExactNRep];
  __shared__ int32_t sWarpCnt[2][8];
  __shared__ uint32_t sBndMask;

  const int tid = static_cast<int>(threadIdx.x);
  const int bid = static_cast<int>(blockIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  device::PDLWaitPrimary<kUsePDL>();

  const int32_t rmode = (p.route_mode != nullptr) ? __ldg(p.route_mode) : 0;
  if (rmode == 1)
    return;  // Zero-replica layer: the ids are already routed home.

  if (rmode == 2) {
    // Replicas exist but no token moves: route home.
    const int64_t lo = static_cast<int64_t>(bid) * p.chunk_elems;
    const int64_t hi_raw = lo + p.chunk_elems;
    const int64_t hi = hi_raw < p.n_ids ? hi_raw : p.n_ids;
    if (lo >= hi) return;
    const uint32_t n_log = p.num_logical;
    const uint32_t n_loc = p.num_local;
    const FastDivU32 hd = p.home_div;
    auto map_home = [&](int32_t raw) __attribute__((always_inline)) -> int32_t {
      const uint32_t eu = static_cast<uint32_t>(raw);
      if (eu >= n_log) return raw;
      uint32_t rem;
      const uint32_t r = fast_divmod_u32(eu, hd, rem);
      return static_cast<int32_t>(r * n_loc + rem);
    };
    if constexpr (sizeof(IndexT) == 4) {
      auto* ids = static_cast<int32_t*>(p.ids);
      const bool aligned4 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) &&
                            ((lo & 3LL) == 0LL);
      if (aligned4) {
        const int64_t lo4 = lo >> 2;
        const int64_t hi4 = hi >> 2;
        auto* ids4 = reinterpret_cast<int4*>(ids);
        for (int64_t i = lo4 + tid; i < hi4; i += kBlock) {
          int4 v = ids4[i];
          v.x = map_home(v.x);
          v.y = map_home(v.y);
          v.z = map_home(v.z);
          v.w = map_home(v.w);
          ids4[i] = v;
        }
        const int64_t tail0 = hi4 << 2;
        for (int64_t i = tail0 + tid; i < hi; i += kBlock)
          ids[i] = map_home(ids[i]);
      } else {
        for (int64_t i = lo + tid; i < hi; i += kBlock)
          ids[i] = map_home(ids[i]);
      }
    } else {
      auto* ids = static_cast<int64_t*>(p.ids);
      const bool aligned2 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) &&
                            ((lo & 1LL) == 0LL);
      if (aligned2) {
        const int64_t lo2 = lo >> 1;
        const int64_t hi2 = hi >> 1;
        auto* ids2 = reinterpret_cast<longlong2*>(ids);
        for (int64_t i = lo2 + tid; i < hi2; i += kBlock) {
          longlong2 v = ids2[i];
          v.x = static_cast<int64_t>(map_home(static_cast<int32_t>(v.x)));
          v.y = static_cast<int64_t>(map_home(static_cast<int32_t>(v.y)));
          ids2[i] = v;
        }
        const int64_t tail0 = hi2 << 1;
        for (int64_t i = tail0 + tid; i < hi; i += kBlock) {
          ids[i] = static_cast<int64_t>(map_home(static_cast<int32_t>(ids[i])));
        }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kBlock) {
          ids[i] = static_cast<int64_t>(map_home(static_cast<int32_t>(ids[i])));
        }
      }
    }
    return;
  }

  for (uint32_t e = static_cast<uint32_t>(tid); e < p.num_logical;
       e += kBlock) {
    sSplit[e] = __ldg(p.split_exact + e);
  }
  if (tid < static_cast<int>(p.n_rep)) {
    const int32_t qv =
        __ldg(p.blk_quota + bid * static_cast<int>(p.n_rep) + tid);
    sQuota[tid] = qv;
    sRem[0][tid] = qv;
    sRem[1][tid] = qv;
  }
  if (tid == 0) sBndMask = 0u;
  __syncthreads();

  if (warp == 0) {
    const bool is_bnd = (lane < static_cast<int>(p.n_rep)) &&
                        (sQuota[lane] > 0) && (sQuota[lane] < kQuotaAll);
    const uint32_t bm = __ballot_sync(0xffffffffu, is_bnd);
    if (lane == 0) sBndMask = bm;
  }
  __syncthreads();

  const int64_t lo = static_cast<int64_t>(bid) * p.chunk_elems;
  const int64_t hi_raw = lo + p.chunk_elems;
  const int64_t hi = hi_raw < p.n_ids ? hi_raw : p.n_ids;
  if (lo >= hi) return;

  const uint32_t bnd_mask = sBndMask;
  const uint32_t n_log = p.num_logical;
  const uint32_t n_loc = p.num_local;
  const FastDivU32 hd = p.home_div;

  auto map_fast = [&](int32_t raw) __attribute__((always_inline)) -> int32_t {
    const uint32_t eu = static_cast<uint32_t>(raw);
    if (eu >= n_log) return raw;
    uint32_t rem;
    const uint32_t r = fast_divmod_u32(eu, hd, rem);
    const int32_t hp = static_cast<int32_t>(r * n_loc + rem);
    const int32_t sp = sSplit[eu];
    if (sp == 0) return hp;
    const int q = (sp >> 10) - 1;
    return (sQuota[q] != 0) ? (sp & 1023) : hp;
  };

  if (bnd_mask == 0u) {
    // No quota boundary in this CTA: vectorized rewrite without barriers or
    // atomics.
    if constexpr (sizeof(IndexT) == 4) {
      auto* ids = static_cast<int32_t*>(p.ids);
      const bool aligned4 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) &&
                            ((lo & 3LL) == 0LL);
      if (aligned4) {
        const int64_t lo4 = lo >> 2;
        const int64_t hi4 = hi >> 2;
        auto* ids4 = reinterpret_cast<int4*>(ids);
        for (int64_t i = lo4 + tid; i < hi4; i += kBlock) {
          int4 v = ids4[i];
          v.x = map_fast(v.x);
          v.y = map_fast(v.y);
          v.z = map_fast(v.z);
          v.w = map_fast(v.w);
          ids4[i] = v;
        }
        const int64_t tail0 = hi4 << 2;
        for (int64_t i = tail0 + tid; i < hi; i += kBlock) {
          ids[i] = map_fast(ids[i]);
        }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kBlock) {
          ids[i] = map_fast(ids[i]);
        }
      }
    } else {
      auto* ids = static_cast<int64_t*>(p.ids);
      const bool aligned2 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) &&
                            ((lo & 1LL) == 0LL);
      if (aligned2) {
        const int64_t lo2 = lo >> 1;
        const int64_t hi2 = hi >> 1;
        auto* ids2 = reinterpret_cast<longlong2*>(ids);
        for (int64_t i = lo2 + tid; i < hi2; i += kBlock) {
          longlong2 v = ids2[i];
          v.x = static_cast<int64_t>(map_fast(static_cast<int32_t>(v.x)));
          v.y = static_cast<int64_t>(map_fast(static_cast<int32_t>(v.y)));
          ids2[i] = v;
        }
        const int64_t tail0 = hi2 << 1;
        for (int64_t i = tail0 + tid; i < hi; i += kBlock) {
          ids[i] = static_cast<int64_t>(map_fast(static_cast<int32_t>(ids[i])));
        }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kBlock) {
          ids[i] = static_cast<int64_t>(map_fast(static_cast<int32_t>(ids[i])));
        }
      }
    }
    return;
  }

  // A quota boundary falls in this CTA: scan tiles in thread order so that
  // exactly the quota moves, identically on every rank; double-buffered
  // counters need one barrier per live boundary expert and tile.
  auto* ids = static_cast<IndexT*>(p.ids);
  uint32_t live_bnd = bnd_mask;
  int tile_p = 0;
  int wbuf = 0;
  for (int64_t base = lo; base < hi; base += kBlock) {
    const int64_t idx = base + tid;
    const bool valid = idx < hi;
    int32_t final_pid = -1;
    int32_t alt_pid = -1;
    int my_bnd_q = -1;
    if (valid) {
      const int32_t raw = static_cast<int32_t>(ids[idx]);
      const uint32_t eu = static_cast<uint32_t>(raw);
      if (eu < n_log) {
        uint32_t rem;
        const uint32_t r = fast_divmod_u32(eu, hd, rem);
        const int32_t hp = static_cast<int32_t>(r * n_loc + rem);
        final_pid = hp;
        const int32_t sp = sSplit[eu];
        if (sp != 0) {
          const int q = (sp >> 10) - 1;
          const int32_t bq = sQuota[q];
          if (bq == kQuotaAll) {
            final_pid = sp & 1023;
          } else if (bq > 0 && ((live_bnd >> q) & 1u)) {
            my_bnd_q = q;
            alt_pid = sp & 1023;
          }
        }
      } else {
        final_pid = raw;
      }
    }

    const int next_p = tile_p ^ 1;
    uint32_t bm_iter = live_bnd;
    uint32_t next_live = live_bnd;
    while (bm_iter != 0u) {
      const int bq_idx = __ffs(static_cast<int>(bm_iter)) - 1;
      bm_iter &= (bm_iter - 1u);
      const bool hit = (my_bnd_q == bq_idx);
      const uint32_t wmask = __ballot_sync(0xffffffffu, hit);
      if (lane == 0) sWarpCnt[wbuf][warp] = __popc(wmask);
      __syncthreads();
      const int rem_before = sRem[tile_p][bq_idx];
      int pre_warps = 0;
      int tot = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int wc = sWarpCnt[wbuf][w];
        if (w < warp) pre_warps += wc;
        tot += wc;
      }
      if (hit && rem_before > 0) {
        const int rank_in_tile =
            pre_warps + __popc(wmask & ((1u << lane) - 1u));
        if (rank_in_tile < rem_before) final_pid = alt_pid;
      }
      const int rem_after = (rem_before > tot) ? (rem_before - tot) : 0;
      if (tid == 0) sRem[next_p][bq_idx] = rem_after;
      if (rem_after == 0) next_live &= ~(1u << bq_idx);
      wbuf ^= 1;
    }
    live_bnd = next_live;
    tile_p = next_p;

    if (valid) ids[idx] = static_cast<IndexT>(final_pid);
  }
}

struct DpQuotaParams {
  const void* __restrict__ ids;        // [n_ids] int32_t or int64_t ([N, topk])
  const int64_t* __restrict__ boards;  // [kR] peer board addresses
  int32_t* __restrict__ split;         // [kP] split row
  int32_t* __restrict__ split_exact;   // [kE] ((q + 1) << 10) | replica slot,
                                       // or 0
  int32_t* __restrict__ blk_hist;      // [kDpRouteMaxGrid * kE]
  int32_t* __restrict__ blk_quota;     // [kDpRouteMaxGrid * kNRep]
  int32_t* __restrict__ hist_scratch;  // [kE] zero on entry; reset by the last
                                       // CTA
  int32_t* __restrict__ bar_dev;  // [1] zero on entry; reset by the last CTA
  int32_t* __restrict__ cnt_out;  // [kP] global counts per home slot
  int64_t n_ids;
  int64_t chunk_elems;
  int32_t me;
  int32_t layer;
  int32_t num_layers;
  int32_t board_epoch;
  int32_t dir_epoch;
  int32_t block_m;
  int32_t min_quota;  // smallest global move, in tokens
  int32_t iters;
  int32_t dp_spin_us;
};

template <int kR, int kE, int kK, typename IndexT, bool kUsePDL>
__global__ void __launch_bounds__(kBlock)
    pclb_assign_dp_quotas_kernel(const DpQuotaParams __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;
  constexpr int kNRep = kR * kK;
  constexpr int kSeenWords = (kE + 63) / 64;

  __shared__ int32_t sH2[2][kE];
  __shared__ int32_t sLast;

  const int tid = static_cast<int>(threadIdx.x);
  const int bid = static_cast<int>(blockIdx.x);
  const int bank = (tid >> 5) & 1;

  for (int e = tid; e < kE; e += kBlock) {
    sH2[0][e] = 0;
    sH2[1][e] = 0;
  }
  __syncthreads();

  const int64_t lo = static_cast<int64_t>(bid) * p.chunk_elems;
  const int64_t hi_raw = lo + p.chunk_elems;
  const int64_t hi = hi_raw < p.n_ids ? hi_raw : p.n_ids;

  if (lo < hi) {
    if constexpr (sizeof(IndexT) == 4) {
      const auto* ids = static_cast<const int32_t*>(p.ids);
      const bool aligned4 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) &&
                            ((lo & 3LL) == 0LL);
      if (aligned4) {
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
      const bool aligned2 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u) &&
                            ((lo & 1LL) == 0LL);
      if (aligned2) {
        const int64_t lo2 = lo >> 1;
        const int64_t hi2 = hi >> 1;
        const longlong2* __restrict__ ids2 =
            reinterpret_cast<const longlong2*>(ids);
        for (int64_t i = lo2 + tid; i < hi2; i += kBlock) {
          const longlong2 v = __ldg(ids2 + i);
          if (static_cast<uint64_t>(v.x) < static_cast<uint64_t>(kE))
            atomicAdd(&sH2[bank][static_cast<uint32_t>(v.x)], 1);
          if (static_cast<uint64_t>(v.y) < static_cast<uint64_t>(kE))
            atomicAdd(&sH2[bank][static_cast<uint32_t>(v.y)], 1);
        }
        const int64_t tail0 = hi2 << 1;
        for (int64_t i = tail0 + tid; i < hi; i += kBlock) {
          const int64_t e = __ldg(ids + i);
          if (static_cast<uint64_t>(e) < static_cast<uint64_t>(kE)) {
            atomicAdd(&sH2[bank][static_cast<uint32_t>(e)], 1);
          }
        }
      } else {
        for (int64_t i = lo + tid; i < hi; i += kBlock) {
          const int64_t e = __ldg(ids + i);
          if (static_cast<uint64_t>(e) < static_cast<uint64_t>(kE)) {
            atomicAdd(&sH2[bank][static_cast<uint32_t>(e)], 1);
          }
        }
      }
    }
  }

  __syncthreads();

  int32_t* my_bh = p.blk_hist + static_cast<int64_t>(bid) * kE;
  for (int e = tid; e < kE; e += kBlock) {
    const int32_t v = sH2[0][e] + sH2[1][e];
    my_bh[e] = v;
    if (v != 0) atomicAdd(p.hist_scratch + e, v);
  }
  __syncthreads();
  __threadfence();
  if (tid == 0) {
    sLast = (atomicAdd(p.bar_dev, 1) + 1 == static_cast<int32_t>(gridDim.x))
                ? 1
                : 0;
  }
  __syncthreads();
  if (!sLast) return;

  // Last CTA: publish this rank's histogram on its board, gather the peers'
  // and water-fill the global loads.
  alignas(16) __shared__ int32_t sPeerH[kR][kE];
  __shared__ int32_t sGlobH[kE];
  __shared__ int32_t sPrefBefore[kE];
  __shared__ int64_t sDir[kR][kK];
  __shared__ int32_t sArrived[kR];
  __shared__ int32_t sAllOk;
  __shared__ int64_t sLoad[kR];
  __shared__ int32_t sQE[kNRep], sQH[kNRep], sQD[kNRep], sQAlt[kNRep];
  __shared__ int64_t sX[kNRep], sGE[kNRep];
  __shared__ int32_t sMVLoc[kNRep];
  __shared__ uint64_t sSeen[kSeenWords];
  __shared__ int32_t sNV;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t nle = static_cast<int64_t>(p.num_layers) * kE;
  const int64_t off_dn = kHdr + 4 * nle;
  const int64_t off_dir = (off_dn + p.num_layers + 1) & ~int64_t{1};
  const int64_t off_dp_h =
      (off_dir + 2 * static_cast<int64_t>(p.num_layers) * kK * 2 + 3) &
      ~int64_t{3};
  const int64_t off_dp_ep = off_dp_h + 2 * nle;
  const int dp_buf = p.board_epoch & 1;
  const int64_t layer_dp_h_off = off_dp_h + static_cast<int64_t>(dp_buf) * nle +
                                 static_cast<int64_t>(p.layer) * kE;

  auto* own_b = reinterpret_cast<int32_t*>(p.boards[p.me]);
  if (tid == 0) *p.bar_dev = 0;
  for (int e = tid; e < kE; e += kBlock) {
    const int32_t h = p.hist_scratch[e];
    p.hist_scratch[e] = 0;
    p.split_exact[e] = 0;
    own_b[layer_dp_h_off + e] = h;
  }
  for (int s = tid; s < kP; s += kBlock) p.split[s] = 0;
  __syncthreads();
  __threadfence_system();
  if (tid == 0) {
    st_rel_sys(own_b + off_dp_ep + p.layer, p.board_epoch);
  }

  // Wait for every peer's histogram. A peer stamps its epoch only after its
  // main stream waited for its plan_and_pull, so a matching epoch also makes
  // its directory entries visible.
  if (warp < kR) {
    const auto* pb = reinterpret_cast<const int32_t*>(p.boards[warp]);
    if (lane == 0) {
      int32_t ep = ld_acq_sys(pb + off_dp_ep + p.layer);
      if (ep != p.board_epoch && p.dp_spin_us > 0) {
        const uint64_t t0 = read_globaltimer_ns();
        const uint64_t lim = static_cast<uint64_t>(p.dp_spin_us) * 1000ULL;
        while (ep != p.board_epoch && (read_globaltimer_ns() - t0) < lim) {
          __nanosleep(200);
          ep = ld_acq_sys(pb + off_dp_ep + p.layer);
        }
      }
      sArrived[warp] = (ep == p.board_epoch) ? 1 : 0;
    }
  }
  __syncthreads();
  if (tid == 0) {
    int ok = 1;
#pragma unroll
    for (int r = 0; r < kR; ++r) ok &= sArrived[r];
    sAllOk = ok;
  }
  __syncthreads();

  if (!sAllOk) {
    // Peer timeout: route home (split_exact is already zero). Zero the
    // per-CTA quotas too, so that pclb_route_exact_kernel keeps its fast path.
    for (int e = tid; e < kE; e += kBlock) {
      const int home_slot = (e / kEH) * kLP + (e % kEH);
      p.cnt_out[home_slot] = 0;
    }
    for (int i = tid; i < static_cast<int>(gridDim.x) * kNRep; i += kBlock) {
      p.blk_quota[i] = 0;
    }
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Gather every peer's histogram and directory entries.
  if (warp < kR) {
    const auto* pb = reinterpret_cast<const int32_t*>(p.boards[warp]);
    wload_row<kE>(pb + layer_dp_h_off, sPeerH[warp], lane);
    if (lane < kK) {
      const int buf_idx = p.dir_epoch & 1;
      const auto* dptr = reinterpret_cast<const int64_t*>(pb + off_dir) +
                         (buf_idx * p.num_layers + p.layer) * kK;
      sDir[warp][lane] = ld_acq_sys64(dptr + lane);
    }
  }
  __syncthreads();

  for (int e = tid; e < kE; e += kBlock) {
    int32_t tot = 0;
    int32_t pb = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
      const int32_t v = sPeerH[r][e];
      if (r < p.me) pb += v;
      tot += v;
    }
    sGlobH[e] = tot;
    sPrefBefore[e] = pb;
    const int home_slot = (e / kEH) * kLP + (e % kEH);
    p.cnt_out[home_slot] = tot;
  }
  __syncthreads();

  if (warp < kR) {
    const int base = warp * kEH;
    int64_t part = 0;
#pragma unroll
    for (int o = lane; o < kEH; o += 32)
      part += static_cast<int64_t>(sGlobH[base + o]);
    const int64_t rsum = wsum_i64(part);
    if (lane == 0) sLoad[warp] = rsum;
  }
  __syncthreads();

  if (tid == 0) {
#pragma unroll
    for (int w = 0; w < kSeenWords; ++w) sSeen[w] = 0ULL;
    const int32_t want_ep = p.dir_epoch & 0x7FFFFFFF;
    int nv = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) {
#pragma unroll
      for (int k = 0; k < kK; ++k) {
        const int64_t entry = sDir[r][k];
        const int32_t ep = static_cast<int32_t>((entry >> 32) & 0x7FFFFFFF);
        const uint32_t eu = static_cast<uint32_t>(entry & 0xFFFFFFFFu);
        const int hi = static_cast<int>(eu) / kEH;
        bool ok =
            (ep == want_ep) && (eu < static_cast<uint32_t>(kE)) && (hi != r);
        if (ok) {
          const int word = eu >> 6;
          const uint64_t bit = uint64_t{1} << (eu & 63u);
          if (sSeen[word] & bit)
            ok = false;
          else
            sSeen[word] |= bit;
        }
        if (ok) {
          sQE[nv] = static_cast<int32_t>(eu);
          sQH[nv] = hi;
          sQD[nv] = r;
          sQAlt[nv] = r * kLP + kEH + k;
          sX[nv] = 0;
          sGE[nv] = static_cast<int64_t>(sGlobH[eu]);
          ++nv;
        }
      }
    }
    // Sweep until no quota moves by half a block or more: the quotas are
    // floored to blocks below, so smaller moves rarely change the split.
    const int64_t stop_tol = (p.block_m > 1) ? (p.block_m >> 1) : 1;
    for (int it = 0; it < p.iters && nv > 0; ++it) {
      int64_t max_abs_dl = 0;
      for (int i = 0; i < nv; ++i) {
        const int hi = sQH[i], di = sQD[i];
        int64_t nx = sX[i] + ((sLoad[hi] - sLoad[di]) >> 1);
        nx = nx > 0 ? nx : 0;
        nx = nx < sGE[i] ? nx : sGE[i];
        const int64_t dl = nx - sX[i];
        sLoad[hi] -= dl;
        sLoad[di] += dl;
        sX[i] = nx;
        const int64_t adl = dl >= 0 ? dl : -dl;
        if (adl > max_abs_dl) max_abs_dl = adl;
      }
      if (max_abs_dl < stop_tol) break;
    }
    sNV = nv;
  }
  __syncthreads();

  const int32_t bm = p.block_m > 1 ? p.block_m : 1;
  if (tid < sNV) {
    const int e = sQE[tid];
    const int64_t h_tot = sGE[tid];
    int64_t mv_glob = floor_to_tile(static_cast<int32_t>(sX[tid]), bm);
    if (mv_glob > h_tot) mv_glob = h_tot;
    if (mv_glob < static_cast<int64_t>(p.min_quota)) mv_glob = 0;

    int32_t mv_loc = 0;
    if (mv_glob > 0 && h_tot > 0) {
      const int64_t pb = static_cast<int64_t>(sPrefBefore[e]);
      const int64_t pa = pb + static_cast<int64_t>(sPeerH[p.me][e]);
      mv_loc =
          static_cast<int32_t>((pa * mv_glob) / h_tot - (pb * mv_glob) / h_tot);
      const int32_t alt = sQAlt[tid];
      if (mv_loc > 0) {
        p.split_exact[e] = ((tid + 1) << kAltBits) | alt;
      }
      uint32_t tc =
          (mv_glob >= h_tot)
              ? static_cast<uint32_t>(kThrOne)
              : static_cast<uint32_t>(__fdividef(
                    static_cast<float>(mv_glob) * static_cast<float>(kThrOne),
                    static_cast<float>(h_tot)));
      if (tc > static_cast<uint32_t>(kThrOne))
        tc = static_cast<uint32_t>(kThrOne);
      const int home_slot = sQH[tid] * kLP + (e - sQH[tid] * kEH);
      p.split[home_slot] =
          static_cast<int32_t>((tc << kAltBits) | static_cast<uint32_t>(alt));
    }
    sMVLoc[tid] = mv_loc;
  }
  __syncthreads();

  // Per-CTA prefix quotas over blk_hist, consumed by pclb_route_exact_kernel.
  // Every row is written, zero past the nv_total valid replicas: all layers
  // share the workspace, and pclb_route_exact_kernel reads all kNRep quotas,
  // so a stale partial quota would send a CTA down its slow path.
  const int ngrid = static_cast<int>(gridDim.x);
  const int nv_total = sNV;
  for (int q = warp; q < kNRep; q += 8) {
    const int32_t mv = q < nv_total ? sMVLoc[q] : 0;
    int32_t bq = 0;
    if (mv > 0) {
      const int e = sQE[q];
      const int32_t c =
          (lane < ngrid)
              ? __ldg(p.blk_hist + static_cast<int64_t>(lane) * kE + e)
              : 0;
      int32_t pref = c;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, pref, off);
        if (lane >= off) pref += up;
      }
      const int32_t excl = pref - c;
      if (excl < mv && c > 0) {
        const int32_t need = mv - excl;
        bq = (need >= c) ? kQuotaAll : need;
      }
    }
    if (lane < ngrid) {
      p.blk_quota[lane * kNRep + q] = bq;
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace pclb
}  // namespace vllm
