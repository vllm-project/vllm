// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// PCLB (Predict-and-Correct MoE expert load balancing): device code of the
// end-of-step replica planner and the replica weight pull.
//
// - pclb_plan_replicas_kernel<kR, kE, kK>, grid = balanced layers,
//   block = kBlock: one CTA per layer. Reads and zeroes the layer's counts,
//   updates its forecast, makes at most max_swaps replica swaps that relieve
//   the most loaded rank and commits cur_all, own_cur, the plan and
//   (optionally) this rank's directory entries.
// - pclb_pull_replica_weights_kernel<kR, kK>, block = kBlock: copies the
//   weights of the replicas the plan marks need_copy from the owners' home rows
//   (peer addresses in mirror_ptrs) into this rank's replica slots (dst_ptrs).
//
// kR is the EP size, kE the number of routed experts and kK the number of
// replica slots per rank (1 or 2).
//
// Some runtime branches are not taken by the supported configurations.

#pragma once

#include <cstdint>

#include "common.cuh"

namespace vllm {
namespace pclb {

// Copy tasks the pull kernel can queue, kK per balanced layer.
constexpr int kPullMaxTasks = 256;

struct PlanParams {
  int32_t* __restrict__ cnt;  // [NL, kP] counts per home slot; read and zeroed
  int32_t* __restrict__ split;    // [NL, kP] split rows; written unless
                                  // skip_split
  float* __restrict__ ema;        // [NL, kE] forecast
  int32_t* __restrict__ own_cur;  // [NL, kK] this rank's replica residents
  int32_t* __restrict__ cur_all;  // [NL, kNRep] replica residents of all ranks
  int32_t* __restrict__ plan;     // [NL, 8] want, need_copy, owner, row per
                                  // replica slot
  int32_t* __restrict__ scratch;  // [NL] zeroed per planned layer; not read
  int32_t* __restrict__ stats;    // [8] counters indexed by kSt*
  int64_t* __restrict__ own_dir;  // optional [2, NL, kK] this rank's directory
                                  // on its board
  int32_t me;
  int32_t layer;
  int32_t num_layers;
  int32_t next_dir_epoch;  // epoch stamped on this rank's directory entries
  int32_t allow_copy;  // 1 = may swap replicas, 0 = only rewrite the split row
  int32_t mtile_mode;  // bit 0 loads in block_m tiles, bit 1 skip the split
                       // row, bit 2 whole-expert model, bits 8-15
                       // margin_tiles, bits 16-22 min_tiles
  int32_t block_m;
  int32_t min_quota;  // smallest move, in forecast tokens
  int32_t iters;
  int32_t max_swaps;
  int32_t max_fanout;
  int32_t swap_cost;  // swap cost at cosine similarity 1, in forecast tokens
  int32_t swap_cost_floor;      // lower bound of the swap cost
  int32_t decode_window_steps;  // decode steps per re-plan (decode planner)
  float ema_decay;
  float decode_active_weight;  // token cost per active expert, 0 = off
};

struct PullParams {
  const int32_t* __restrict__ plan;
  const int64_t* __restrict__ mirror_ptrs;
  const int64_t* __restrict__ dst_ptrs;
  const int64_t* __restrict__ slot_nbytes;
  int32_t active_layers;
  int32_t num_tensors;
};

__device__ __forceinline__ int32_t resident_expert(int32_t raw) {
  return static_cast<int32_t>(static_cast<uint32_t>(raw) & 0x7FFFFFFFu);
}

// No clamp; a must fit in uint32 when bm is not a power of 2.
__device__ __forceinline__ int64_t floor_to_tile_i64(int64_t a, int32_t bm) {
  if (bm <= 1) return a;
  if ((bm & (bm - 1)) == 0) return a & ~static_cast<int64_t>(bm - 1);
  return static_cast<int64_t>(
      (static_cast<uint32_t>(a) / static_cast<uint32_t>(bm)) *
      static_cast<uint32_t>(bm));
}

__device__ __forceinline__ int64_t ceil_to_tile_i64(int64_t a, int32_t bm) {
  if (a <= 0 || bm <= 1) return a;
  if ((bm & (bm - 1)) == 0) return (a + bm - 1) & ~static_cast<int64_t>(bm - 1);
  return static_cast<int64_t>(
      ((static_cast<uint32_t>(a) + static_cast<uint32_t>(bm - 1)) /
       static_cast<uint32_t>(bm)) *
      static_cast<uint32_t>(bm));
}

// 0 for an empty load, else whole bm tiles, at least min_tiles of them.
__device__ __forceinline__ int64_t tiled_load(int64_t a, int32_t bm,
                                              int32_t min_tiles) {
  if (a <= 0) return 0;
  const int64_t c = ceil_to_tile_i64(a, bm);
  const int64_t fl = static_cast<int64_t>(min_tiles) * bm;
  return (min_tiles > 0 && c < fl) ? fl : c;
}

// Peak rank load of the residents in slots when replicas take fractional
// shares (water-fill).
template <int kR, int kE, int kK>
__device__ __forceinline__ int64_t water_fill_max_load(
    const int32_t* __restrict__ sG, const int64_t* __restrict__ sHL,
    const int32_t* __restrict__ slots, int iters, bool mtile, int32_t bm,
    int32_t min_tiles, int64_t* __restrict__ sLoad,
    int32_t* __restrict__ sWF_HH, int32_t* __restrict__ sWF_DD,
    int64_t* __restrict__ sWF_GE, int64_t* __restrict__ sWF_X,
    uint8_t* __restrict__ sWF_OK) {
  constexpr uint32_t kEH = static_cast<uint32_t>(kE / kR);
  constexpr int kNRep = kR * kK;
  for (int q = 0; q < kNRep; ++q) {
    const int32_t e = slots[q];
    sWF_OK[q] = (e >= 0 && e < kE &&
                 (static_cast<int>(static_cast<uint32_t>(e) / kEH) != (q / kK)))
                    ? 1u
                    : 0u;
  }
  int nv = 0;
#pragma unroll
  for (int r = 0; r < kR; ++r) sLoad[r] = sHL[r];
  for (int q = 0; q < kNRep; ++q) {
    if (!sWF_OK[q]) continue;
    const int32_t e = slots[q];
    bool dup = false;
    for (int q2 = 0; q2 < q; ++q2)
      dup |= (sWF_OK[q2] != 0u) && (slots[q2] == e);
    if (!dup) {
      const int64_t ge = static_cast<int64_t>(sG[e]);
      sWF_HH[nv] = static_cast<int32_t>(static_cast<uint32_t>(e) / kEH);
      sWF_DD[nv] = q / kK;
      sWF_GE[nv] = mtile ? ceil_to_tile_i64(ge, bm) : ge;
      sWF_X[nv] = 0;
      ++nv;
    }
  }
  if (nv > 0) {
    const int max_it = iters < 16 ? iters : 16;
    if (!mtile || min_tiles <= 0) {
      for (int it = 0; it < max_it; ++it) {
        int64_t changed = 0;
        for (int i = 0; i < nv; ++i) {
          const int hi = sWF_HH[i], di = sWF_DD[i];
          const int64_t xi = sWF_X[i], gei = sWF_GE[i];
          int64_t nx = xi + ((sLoad[hi] - sLoad[di]) >> 1);
          if (mtile) nx = floor_to_tile_i64(nx, bm);
          nx = nx > 0 ? nx : 0;
          nx = nx < gei ? nx : gei;
          const int64_t dl = nx - xi;
          sLoad[hi] -= dl;
          sLoad[di] += dl;
          sWF_X[i] = nx;
          changed |= dl;
        }
        if (!changed) break;
      }
    } else {
      const int64_t fl = static_cast<int64_t>(min_tiles) * bm;
      auto rf_t = [&](int64_t v) __attribute__((always_inline)) -> int64_t {
        return (v <= 0) ? 0 : (v < fl ? fl : v);
      };
      for (int it = 0; it < max_it; ++it) {
        int64_t changed = 0;
        for (int i = 0; i < nv; ++i) {
          const int64_t gei = sWF_GE[i];
          if (gei <= 0) continue;
          const int hi = sWF_HH[i], di = sWF_DD[i];
          const int64_t cx = sWF_X[i];
          const int64_t old_hi = sLoad[hi] - rf_t(gei - cx);
          const int64_t old_di = sLoad[di] - rf_t(cx);
          const int64_t rg = rf_t(gei);

          int64_t bx = 0;
          int64_t lhi = old_hi + rg, ldi = old_di;
          int64_t bmx = lhi > ldi ? lhi : ldi;
          int64_t bdf = lhi > ldi ? (lhi - ldi) : (ldi - lhi);

          lhi = old_hi;
          ldi = old_di + rg;
          int64_t cmx = lhi > ldi ? lhi : ldi;
          int64_t cdf = lhi > ldi ? (lhi - ldi) : (ldi - lhi);
          if (cmx < bmx || (cmx == bmx && cdf < bdf)) {
            bx = gei;
            bmx = cmx;
            bdf = cdf;
          }

          if (gei >= 2 * fl) {
            int64_t nx = floor_to_tile_i64((old_hi + gei - old_di) >> 1, bm);
            if (nx < fl) nx = fl;
            if (nx > gei - fl) nx = gei - fl;
            lhi = old_hi + (gei - nx);
            ldi = old_di + nx;
            cmx = lhi > ldi ? lhi : ldi;
            cdf = lhi > ldi ? (lhi - ldi) : (ldi - lhi);
            if (cmx < bmx || (cmx == bmx && cdf < bdf)) {
              bx = nx;
              bmx = cmx;
              bdf = cdf;
            }
          }

          if (bx != cx) {
            sLoad[hi] = old_hi + rf_t(gei - bx);
            sLoad[di] = old_di + rf_t(bx);
            sWF_X[i] = bx;
            changed = 1;
          }
        }
        if (!changed) break;
      }
    }
  }
  int64_t mx = sLoad[0];
#pragma unroll
  for (int r = 1; r < kR; ++r) mx = sLoad[r] > mx ? sLoad[r] : mx;
  return mx;
}

// Peak rank load of the residents in slots when replicas take whole experts
// (greedy); also returns the moved mask and the number of replicated experts.
template <int kR, int kE, int kK>
__device__ __forceinline__ int64_t whole_expert_max_load(
    const int32_t* __restrict__ sG, const int64_t* __restrict__ sHL,
    const int32_t* __restrict__ slots, int iters, bool mtile, int32_t bm,
    int32_t min_tiles, int64_t* __restrict__ sLoad,
    int32_t* __restrict__ sWF_QI, int32_t* __restrict__ sWF_HH,
    int32_t* __restrict__ sWF_DD, int64_t* __restrict__ sWF_GE,
    uint8_t* __restrict__ sWF_OK, uint32_t* moved_mask_out, int32_t* nv_out) {
  constexpr uint32_t kEH = static_cast<uint32_t>(kE / kR);
  constexpr int kNRep = kR * kK;
  for (int q = 0; q < kNRep; ++q) {
    const int32_t e = slots[q];
    sWF_OK[q] = (e >= 0 && e < kE &&
                 (static_cast<int>(static_cast<uint32_t>(e) / kEH) != (q / kK)))
                    ? 1u
                    : 0u;
  }
  int nv = 0;
#pragma unroll
  for (int r = 0; r < kR; ++r) sLoad[r] = sHL[r];
  for (int q = 0; q < kNRep; ++q) {
    if (!sWF_OK[q]) continue;
    const int32_t e = slots[q];
    bool dup = false;
    for (int q2 = 0; q2 < q; ++q2)
      dup |= (sWF_OK[q2] != 0u) && (slots[q2] == e);
    if (!dup) {
      const int64_t ge = static_cast<int64_t>(sG[e]);
      sWF_QI[nv] = q;
      sWF_HH[nv] = static_cast<int32_t>(static_cast<uint32_t>(e) / kEH);
      sWF_DD[nv] = q / kK;
      sWF_GE[nv] = mtile ? tiled_load(ge, bm, min_tiles) : ge;
      ++nv;
    }
  }
  uint32_t mv_mask = 0u;
  if (nv > 0) {
    const int max_it = nv < 16 ? nv : 16;
    for (int it = 0; it < max_it; ++it) {
      int best_i = -1;
      int64_t best_gain = 0;
      for (int i = 0; i < nv; ++i) {
        const int64_t gei = sWF_GE[i];
        if (gei <= 0) continue;
        const bool is_mv = ((mv_mask >> i) & 1u) != 0u;
        const int src = is_mv ? sWF_DD[i] : sWF_HH[i];
        const int dst = is_mv ? sWF_HH[i] : sWF_DD[i];
        const int64_t diff = sLoad[src] - sLoad[dst];
        if (diff > gei) {
          const int64_t rem = diff - gei;
          const int64_t gain = gei < rem ? gei : rem;
          if (gain > best_gain) {
            best_gain = gain;
            best_i = i;
          }
        }
      }
      if (best_i < 0) break;
      const int64_t gei = sWF_GE[best_i];
      const bool is_mv = ((mv_mask >> best_i) & 1u) != 0u;
      if (!is_mv) {
        sLoad[sWF_HH[best_i]] -= gei;
        sLoad[sWF_DD[best_i]] += gei;
        mv_mask |= (1u << best_i);
      } else {
        sLoad[sWF_DD[best_i]] -= gei;
        sLoad[sWF_HH[best_i]] += gei;
        mv_mask &= ~(1u << best_i);
      }
    }
  }
  if (moved_mask_out != nullptr) *moved_mask_out = mv_mask;
  if (nv_out != nullptr) *nv_out = nv;
  int64_t mx = sLoad[0];
#pragma unroll
  for (int r = 1; r < kR; ++r) mx = sLoad[r] > mx ? sLoad[r] : mx;
  return mx;
}

// Plans the replica slots of one layer per CTA: updates the layer's forecast,
// then relieves the most loaded rank with at most max_swaps swaps and keeps the
// prefix of swaps with the largest gain net of the swap cost.
template <int kR, int kE, int kK>
__global__ void __launch_bounds__(kBlock, 1)
    pclb_plan_replicas_kernel(const PlanParams __grid_constant__ p) {
  constexpr int kEH = kE / kR;
  constexpr int kLP = kEH + kK;
  constexpr int kP = kR * kLP;
  constexpr int kNRep = kR * kK;
  constexpr int kAltBits = 10;
  constexpr int kThrOne = 1 << 17;

  const int32_t layer = static_cast<int32_t>(blockIdx.x);
  if (layer >= p.num_layers) return;

  int32_t* const cnt_row = p.cnt + static_cast<int64_t>(layer) * kP;
  int32_t* const split_row = p.split + static_cast<int64_t>(layer) * kP;
  float* const ema = p.ema + static_cast<int64_t>(layer) * kE;

  __shared__ int32_t sCurH[kE];
  __shared__ int32_t sG[kE];
  __shared__ float sRed[5][kWarps];
  __shared__ float sCosMatch;
  __shared__ float sEmaDec;
  __shared__ float sRescale;
  __shared__ int32_t sNonEmpty;

  __shared__ int32_t sCur[kNRep];
  __shared__ int32_t sAcc[kNRep];
  __shared__ int64_t sHL[kR];
  __shared__ int64_t sLoad[kR];
  __shared__ int64_t sLoadP[kR];
  __shared__ int32_t sWF_QI[kNRep];
  __shared__ int32_t sWF_HH[kNRep];
  __shared__ int32_t sWF_DD[kNRep];
  __shared__ int64_t sWF_GE[kNRep];
  __shared__ int64_t sWF_X[kNRep];
  __shared__ uint8_t sWF_OK[kNRep];
  __shared__ int32_t sWF_NV;
  __shared__ int32_t sSlotFlow[kNRep];
  __shared__ int32_t sMoveQ[kNRep];
  __shared__ int32_t sMoveE[kNRep];
  __shared__ int32_t sTxRx[4];      // [0]=tx, [1]=rx, [2]=evict_q, [3]=done
  __shared__ int64_t sCurState[3];  // [0]=cur_eff, [1]=cur_l2, [2]=diff_tr

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Read the layer's counts and zero them for the next step.
  for (int e = tid; e < kE; e += kBlock) {
    const int hs = (e / kEH) * kLP + (e % kEH);
    const int32_t v = cnt_row[hs];
    cnt_row[hs] = 0;
    sCurH[e] = v;
  }
  __syncthreads();

  if (tid < kNRep) {
    const int32_t c = p.cur_all[layer * kNRep + tid];
    sCur[tid] = c;
    sAcc[tid] = c;
  }
  __syncthreads();

  // 2. Cosine-gated forecast update, rescaled to this step's token count -> sG.
  const bool mtile = ((p.mtile_mode & 1) != 0) && (p.block_m > 1);
  const bool skip_split = (p.mtile_mode & 2) != 0;
  const bool whole_expert = (p.mtile_mode & 4) != 0;
  const int32_t bm = p.block_m > 1 ? p.block_m : 1;
  const int32_t margin_tiles = (p.mtile_mode >> 8) & 0xFF;
  const int32_t min_tiles = mtile ? ((p.mtile_mode >> 16) & 0x7F) : 0;
  const int64_t whole_margin =
      (margin_tiles == 255)
          ? (1LL << 40)
          : static_cast<int64_t>(margin_tiles > 0 ? margin_tiles : 1) * bm;

  {
    float p_dot = 0.0f, p_n1 = 0.0f, p_n2 = 0.0f, p_sc = 0.0f, p_se = 0.0f;
    for (int e = tid; e < kE; e += kBlock) {
      const float cur_f = static_cast<float>(sCurH[e]);
      const float ema_f = ema[e];
      p_dot += ema_f * cur_f;
      p_n1 += ema_f * ema_f;
      p_n2 += cur_f * cur_f;
      p_sc += cur_f;
      p_se += ema_f;
    }
    const float wd = wsum_f(p_dot), wn1 = wsum_f(p_n1), wn2 = wsum_f(p_n2);
    const float wsc = wsum_f(p_sc), wse = wsum_f(p_se);
    if (lane == 0) {
      sRed[0][warp] = wd;
      sRed[1][warp] = wn1;
      sRed[2][warp] = wn2;
      sRed[3][warp] = wsc;
      sRed[4][warp] = wse;
    }
    __syncthreads();
    if (tid == 0) {
      float dt = 0.0f, n1t = 0.0f, n2t = 0.0f, sct = 0.0f, set = 0.0f;
#pragma unroll
      for (int w = 0; w < static_cast<int>(kWarps); ++w) {
        dt += sRed[0][w];
        n1t += sRed[1][w];
        n2t += sRed[2][w];
        sct += sRed[3][w];
        set += sRed[4][w];
      }
      float cv = 0.0f;
      float deff = 0.0f;
      if (n1t > 1e-6f && n2t > 1e-6f) {
        cv = fminf(fmaxf(dt * rsqrtf(n1t) * rsqrtf(n2t), 0.0f), 1.0f);
        const float c2 = cv * cv;
        deff = p.ema_decay * c2 * c2 * c2;
      }
      sCosMatch = cv;
      sEmaDec = deff;
      // Counts are integers, so any count makes the float sum at least 1.
      sNonEmpty = (sct >= 0.5f) ? 1 : 0;
      const float new_sum = set * deff + sct;
      sRescale = (new_sum > 1e-6f && sct > 0.0f) ? (sct / new_sum) : 0.0f;
    }
    __syncthreads();
    const float deff = sEmaDec;
    const float rsc = sRescale;
    for (int e = tid; e < kE; e += kBlock) {
      const float cur_f = static_cast<float>(sCurH[e]);
      const float ne = ema[e] * deff + cur_f;
      ema[e] = ne;
      // Saturating: a forecast at the int32 limit must not wrap negative.
      const int64_t gi = lrintf(ne * rsc);
      sG[e] =
          static_cast<int32_t>(gi > 0 ? (gi < INT32_MAX ? gi : INT32_MAX) : 0);
    }
    __syncthreads();
    // Decode re-plans add the weight-read cost of each active expert: an
    // expert with g tokens over K steps is active in 1 - exp(-g / K) of them.
    if (p.decode_active_weight > 0.0f && p.decode_window_steps > 0) {
      const float inv_k = 1.0f / static_cast<float>(p.decode_window_steps);
      const float w_scale =
          p.decode_active_weight * static_cast<float>(p.decode_window_steps);
      for (int e = tid; e < kE; e += kBlock) {
        const int32_t g = sG[e];
        if (g > 0) {
          const float p_act = 1.0f - __expf(-static_cast<float>(g) * inv_k);
          // Saturating: the forecast plus the active cost stays an int32.
          const float w_add = fminf(w_scale * p_act, 2.0e9f);
          const int64_t gw = static_cast<int64_t>(g) + lrintf(w_add);
          sG[e] = static_cast<int32_t>(gw < INT32_MAX ? gw : INT32_MAX);
        }
      }
      __syncthreads();
    }
  }

  // 3. Per-rank home loads
  if (warp < kR) {
    const int base = warp * kEH;
    int64_t part = 0;
#pragma unroll
    for (int o = lane; o < kEH; o += 32) {
      const int64_t g = static_cast<int64_t>(sG[base + o]);
      part += mtile ? tiled_load(g, bm, min_tiles) : g;
    }
    const int64_t rsum = wsum_i64(part);
    if (lane == 0) sHL[warp] = rsum;
  }
  __syncthreads();

  if (warp != 0) return;

  // 4. Straggler relief: at most max_swaps swaps; keep the best prefix.
  const bool is_empty = (sNonEmpty == 0);
  int32_t best_k = 0;
  if (!is_empty && p.allow_copy != 0) {
    int64_t eff_cost = static_cast<int64_t>(p.swap_cost_floor);
    if (p.swap_cost > p.swap_cost_floor) {
      const float cm = fminf(fmaxf(sCosMatch, 0.0f), 1.0f);
      // Scale the swap cost by cos^2: stable traffic rarely swaps, a shift
      // swaps freely.
      const int64_t scaled = static_cast<int64_t>(
          lrintf(static_cast<float>(p.swap_cost) * cm * cm));
      if (scaled > eff_cost) eff_cost = scaled;
    }
    const int64_t min_q = static_cast<int64_t>(p.min_quota);
    const int32_t max_swaps =
        (p.max_swaps > 0 && p.max_swaps <= kNRep) ? p.max_swaps : 4;

    int64_t sum_l = 0;
#pragma unroll
    for (int r = 0; r < kR; ++r) sum_l += sHL[r];

    auto effective_max_load = [&](const int32_t* slots, int64_t& out_l2,
                                  bool fill_flow) -> int64_t {
      const int64_t mx_p = water_fill_max_load<kR, kE, kK>(
          sG, sHL, slots, p.iters, mtile, bm, min_tiles, sLoadP, sWF_HH, sWF_DD,
          sWF_GE, sWF_X, sWF_OK);
      if (fill_flow) {
        for (int q = 0; q < kNRep; ++q) sSlotFlow[q] = 0;
        int iv = 0;
        for (int q = 0; q < kNRep; ++q) {
          if (!sWF_OK[q]) continue;
          const int32_t e = slots[q];
          bool dup = false;
          for (int q2 = 0; q2 < q; ++q2)
            dup |= (sWF_OK[q2] != 0u) && (slots[q2] == e);
          if (!dup) {
            sSlotFlow[q] = static_cast<int32_t>(sWF_X[iv]);
            ++iv;
          }
        }
      }
      if (!whole_expert) {
        int64_t l2_p = 0;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          sLoad[r] = sLoadP[r];
          const int64_t dv = static_cast<int64_t>(kR) * sLoadP[r] - sum_l;
          l2_p += dv * dv;
        }
        out_l2 = l2_p;
        return mx_p;
      }
      uint32_t mv_mask = 0u;
      int32_t nv_w = 0;
      const int64_t mx_w = whole_expert_max_load<kR, kE, kK>(
          sG, sHL, slots, p.iters, mtile, bm, min_tiles, sLoad, sWF_QI, sWF_HH,
          sWF_DD, sWF_GE, sWF_OK, &mv_mask, &nv_w);
      if (mx_w <= mx_p + whole_margin) {
        int64_t l2_w = 0;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          const int64_t dv = static_cast<int64_t>(kR) * sLoad[r] - sum_l;
          l2_w += dv * dv;
        }
        if (fill_flow) {
          for (int q = 0; q < kNRep; ++q) sSlotFlow[q] = 0;
          for (int i = 0; i < nv_w; ++i) {
            if ((mv_mask >> i) & 1u) {
              sSlotFlow[sWF_QI[i]] = static_cast<int32_t>(sWF_GE[i]);
            }
          }
        }
        out_l2 = l2_w;
        return mx_w;
      }
      int64_t l2_p = 0;
#pragma unroll
      for (int r = 0; r < kR; ++r) {
        sLoad[r] = sLoadP[r];
        const int64_t dv = static_cast<int64_t>(kR) * sLoadP[r] - sum_l;
        l2_p += dv * dv;
      }
      out_l2 = l2_p;
      return mx_p + whole_margin;
    };

    int64_t base_eff = 0, cur_eff = 0, cur_l2 = 0, best_net = -1, best_mx = 0;
    uint32_t swapped_mask = 0u;
    uint32_t owner_cnt_bits = 0u;
    int32_t n_moves = 0;

    if (lane == 0) {
      base_eff = effective_max_load(sAcc, cur_l2, true);
      cur_eff = base_eff;
      best_mx = base_eff;
    }

    for (int sw = 0; sw < max_swaps; ++sw) {
      if (lane == 0) {
        int tx = -1;
        int64_t mx_v = -1;
#pragma unroll
        for (int r = 0; r < kR; ++r) {
          if (p.max_fanout > 0 &&
              static_cast<int32_t>((owner_cnt_bits >> (r * 4)) & 15u) >=
                  p.max_fanout)
            continue;
          if (sLoad[r] > mx_v) {
            mx_v = sLoad[r];
            tx = r;
          }
        }
        // Evict slot q on another rank minimizing sLoad[r] + 2 * sSlotFlow[q],
        // which prefers idle slots on cold ranks.
        int rx = -1;
        int evict_q = -1;
        int64_t best_sc = INT64_MAX;
        int64_t mn_v = INT64_MAX;
        if (tx >= 0) {
#pragma unroll
          for (int q = 0; q < kNRep; ++q) {
            if ((swapped_mask >> q) & 1u) continue;
            const int r = q / kK;
            if (r == tx) continue;
            if (mx_v - sLoad[r] < (min_q << 1)) continue;
            const int32_t eq = sAcc[q];
            const bool is_unused = (eq < 0 || eq >= kE || (eq / kEH) == r);
            const int64_t flow_pen =
                is_unused ? 0LL : (static_cast<int64_t>(sSlotFlow[q]) << 1);
            const int64_t sc = sLoad[r] + flow_pen;
            if (sc < best_sc || (sc == best_sc && sLoad[r] < mn_v)) {
              best_sc = sc;
              mn_v = sLoad[r];
              rx = r;
              evict_q = q;
            }
          }
        }
        const int64_t diff_tr = (tx >= 0 && rx >= 0) ? (mx_v - mn_v) : 0;
        if (tx < 0 || rx < 0 || evict_q < 0 || diff_tr < (min_q << 1)) {
          sTxRx[3] = 1;
        } else {
          sTxRx[0] = tx;
          sTxRx[1] = rx;
          sTxRx[2] = evict_q;
          sTxRx[3] = 0;
          sCurState[0] = cur_eff;
          sCurState[1] = cur_l2;
          sCurState[2] = diff_tr;
        }
      }
      __syncwarp();
      if (sTxRx[3] != 0) break;

      const int tx = sTxRx[0];
      const int evict_q = sTxRx[2];
      const int64_t c_eff = sCurState[0];
      const int64_t c_l2 = sCurState[1];
      const int64_t diff_tr = sCurState[2];
      const int64_t gap = diff_tr >> 1;
      const int base = tx * kEH;

      // The lanes scan tx's home experts for the best whole-fit and
      // fractional candidates.
      int64_t best_kw = -1;
      int64_t best_kp = -1;
#pragma unroll
      for (int o = lane; o < kEH; o += 32) {
        const int e = base + o;
        bool already = false;
#pragma unroll
        for (int q = 0; q < kNRep; ++q) {
          if (sAcc[q] == e && (q / kK) != tx) already = true;
        }
        if (already) continue;
        const int64_t g =
            mtile ? tiled_load(static_cast<int64_t>(sG[e]), bm, min_tiles)
                  : static_cast<int64_t>(sG[e]);
        if (g < min_q) continue;
        const int64_t g_cl = (g < 65535LL) ? g : 65535LL;
        if (whole_expert && g < diff_tr) {
          const int64_t rem = diff_tr - g;
          const int64_t nd = (g < rem) ? g : rem;
          if (nd >= min_q) {
            const int64_t kw = (nd << 23) | ((65535LL - g_cl) << 7) |
                               static_cast<int64_t>(127 - o);
            if (kw > best_kw) best_kw = kw;
          }
        }
        const int64_t rel = (g < gap) ? g : gap;
        const int64_t kp = (rel << 23) | ((65535LL - g_cl) << 7) |
                           static_cast<int64_t>(127 - o);
        if (kp > best_kp) best_kp = kp;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const int64_t okw = __shfl_xor_sync(0xffffffffu, best_kw, off);
        if (okw > best_kw) best_kw = okw;
        const int64_t okp = __shfl_xor_sync(0xffffffffu, best_kp, off);
        if (okp > best_kp) best_kp = okp;
      }

      int moved = 0;
      if (lane == 0 && (best_kw >= 0 || best_kp >= 0)) {
        const int e_w = (best_kw >= 0)
                            ? (base + 127 - static_cast<int>(best_kw & 127LL))
                            : -1;
        const int e_p = (best_kp >= 0)
                            ? (base + 127 - static_cast<int>(best_kp & 127LL))
                            : -1;
        const int32_t saved = sAcc[evict_q];
        int64_t best_c = c_eff;
        int64_t best_l2 = c_l2;
        int best_e = -1;
        int cands[2] = {e_w, (e_p != e_w) ? e_p : -1};
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
          const int ce = cands[ci];
          if (ce < 0) continue;
          sAcc[evict_q] = ce;
          int64_t nl2 = 0;
          const int64_t nc = effective_max_load(sAcc, nl2, false);
          if (nc < best_c || (nc == best_c && nl2 < best_l2)) {
            best_c = nc;
            best_l2 = nl2;
            best_e = ce;
          }
        }
        if (best_e >= 0) {
          sAcc[evict_q] = best_e;
          sMoveQ[n_moves] = evict_q;
          sMoveE[n_moves] = best_e;
          ++n_moves;
          swapped_mask |= (1u << evict_q);
          owner_cnt_bits += (1u << (tx * 4));
          cur_eff = best_c;
          cur_l2 = best_l2;
          const int64_t gain = base_eff - cur_eff;
          const int64_t net = gain - static_cast<int64_t>(n_moves) * eff_cost;
          if (gain > 0 && net >= 0) {
            if (net > best_net || (net == best_net && cur_eff < best_mx)) {
              best_k = n_moves;
              best_net = net;
              best_mx = cur_eff;
            }
          }
          if (sw + 1 < max_swaps) {
            int64_t tmp_l2 = 0;
            effective_max_load(sAcc, tmp_l2, true);
          }
          moved = 1;
        } else {
          sAcc[evict_q] = saved;
        }
      }
      moved = __shfl_sync(0xffffffffu, moved, 0);
      __syncwarp();
      if (!moved) break;
    }

    // Apply only the best prefix of swaps (0..best_k-1) to sCur.
    if (lane == 0) {
      for (int q = 0; q < kNRep; ++q) sAcc[q] = sCur[q];
      for (int i = 0; i < best_k; ++i) {
        sAcc[sMoveQ[i]] = sMoveE[i];
      }
    }
    __syncwarp();
  }

  const bool keep_w = (__shfl_sync(0xffffffffu, best_k, 0) == 0);

  // 5. Commit the new residents to cur_all.
  if (lane < kNRep && !keep_w && p.allow_copy != 0) {
    p.cur_all[layer * kNRep + lane] = sAcc[lane];
  }
  __syncwarp();

  // 6. Write split_row unless skip_split is set.
  if (!is_empty && !skip_split) {
    for (int s = lane; s < kP; s += 32) split_row[s] = 0;
    __syncwarp();
    if (whole_expert) {
      uint32_t mv_mask = 0u;
      int32_t nv_w = 0;
      if (lane == 0) {
        const int64_t mx_w = whole_expert_max_load<kR, kE, kK>(
            sG, sHL, sAcc, p.iters, mtile, bm, min_tiles, sLoad, sWF_QI, sWF_HH,
            sWF_DD, sWF_GE, sWF_OK, &mv_mask, &nv_w);
        const int64_t mx_p = water_fill_max_load<kR, kE, kK>(
            sG, sHL, sAcc, p.iters, mtile, bm, min_tiles, sLoad, sWF_HH, sWF_DD,
            sWF_GE, sWF_X, sWF_OK);
        if (mx_w <= mx_p + whole_margin) {
          for (int i = 0; i < nv_w; ++i) {
            if ((mv_mask >> i) & 1u) {
              const int q = sWF_QI[i];
              const int32_t e = sAcc[q];
              if (e >= 0 && e < kE && sG[e] >= p.min_quota) {
                const int home_slot = (e / kEH) * kLP + (e % kEH);
                const int alt = (q / kK) * kLP + kEH + (q % kK);
                split_row[home_slot] = static_cast<int32_t>(
                    (static_cast<uint32_t>(kThrOne) << kAltBits) |
                    static_cast<uint32_t>(alt));
              }
            }
          }
        } else {
          for (int i = 0; i < nv_w; ++i) {
            const int q = sWF_QI[i];
            const int32_t e = sAcc[q];
            const int32_t h = sG[e];
            int64_t mv =
                mtile ? ((sWF_X[i] >= sWF_GE[i]) ? static_cast<int64_t>(h)
                                                 : sWF_X[i])
                      : floor_to_tile_i64(sWF_X[i], bm);
            if (mv > static_cast<int64_t>(h)) mv = static_cast<int64_t>(h);
            if (mv >= static_cast<int64_t>(p.min_quota) && h > 0) {
              uint32_t tc = (mv >= static_cast<int64_t>(h))
                                ? static_cast<uint32_t>(kThrOne)
                                : static_cast<uint32_t>(__fdividef(
                                      static_cast<float>(mv) *
                                          static_cast<float>(kThrOne),
                                      static_cast<float>(h)));
              if (tc > static_cast<uint32_t>(kThrOne))
                tc = static_cast<uint32_t>(kThrOne);
              const int home_slot = (e / kEH) * kLP + (e % kEH);
              const int alt = (q / kK) * kLP + kEH + (q % kK);
              split_row[home_slot] = static_cast<int32_t>(
                  (tc << kAltBits) | static_cast<uint32_t>(alt));
            }
          }
        }
      }
      __syncwarp();
    } else {
      if (lane == 0) {
        water_fill_max_load<kR, kE, kK>(sG, sHL, sAcc, p.iters, mtile, bm,
                                        min_tiles, sLoad, sWF_HH, sWF_DD,
                                        sWF_GE, sWF_X, sWF_OK);
        int nv = 0;
        for (int q = 0; q < kNRep; ++q) {
          if (!sWF_OK[q]) continue;
          const int32_t eq = sAcc[q];
          bool dup = false;
          for (int q2 = 0; q2 < q; ++q2)
            dup |= (sWF_OK[q2] != 0u) && (sAcc[q2] == eq);
          if (!dup) sWF_QI[nv++] = q;
        }
        sWF_NV = nv;
      }
      __syncwarp();
      if (lane < sWF_NV) {
        const int q = sWF_QI[lane];
        const int32_t e = sAcc[q];
        const int32_t h = sG[e];
        int64_t mv =
            mtile ? ((sWF_X[lane] >= sWF_GE[lane]) ? static_cast<int64_t>(h)
                                                   : sWF_X[lane])
                  : floor_to_tile_i64(sWF_X[lane], bm);
        if (mv > static_cast<int64_t>(h)) mv = static_cast<int64_t>(h);
        if (mv >= static_cast<int64_t>(p.min_quota) && h > 0) {
          uint32_t tc =
              (mv >= static_cast<int64_t>(h))
                  ? static_cast<uint32_t>(kThrOne)
                  : static_cast<uint32_t>(__fdividef(
                        static_cast<float>(mv) * static_cast<float>(kThrOne),
                        static_cast<float>(h)));
          if (tc > static_cast<uint32_t>(kThrOne))
            tc = static_cast<uint32_t>(kThrOne);
          const int home_slot = (e / kEH) * kLP + (e % kEH);
          const int alt = (q / kK) * kLP + kEH + (q % kK);
          split_row[home_slot] = static_cast<int32_t>(
              (tc << kAltBits) | static_cast<uint32_t>(alt));
        }
      }
      __syncwarp();
    }
  }

  if (lane != 0) return;

  int64_t* dir_slot =
      (p.own_dir != nullptr)
          ? (p.own_dir + ((p.next_dir_epoch & 1) * p.num_layers + layer) * kK)
          : nullptr;
  if (p.allow_copy == 0) {
    if (dir_slot != nullptr) {
      for (int k = 0; k < kK; ++k) {
        const int32_t cur_k = sCur[p.me * kK + k];
        const uint32_t dir_e = (cur_k >= 0 && cur_k < kE)
                                   ? static_cast<uint32_t>(cur_k)
                                   : 0xFFFFFFFFu;
        const uint64_t entry =
            (static_cast<uint64_t>(p.next_dir_epoch & 0x7FFFFFFF) << 32) |
            dir_e;
        atomicExch(reinterpret_cast<unsigned long long*>(dir_slot + k),
                   static_cast<unsigned long long>(entry));
      }
      __threadfence_system();
    }
    return;
  }

  int32_t* out = p.plan + layer * 8;
  int32_t copied = 0, skipped = 0;
  for (int k = 0; k < kK; ++k) {
    const int32_t have_e = p.own_cur[layer * kK + k];
    const int32_t fin_k = sAcc[p.me * kK + k];
    int32_t want_e = resident_expert(fin_k);
    if (want_e < 0 || want_e >= kE) want_e = have_e;
    const int32_t need_copy = (want_e != have_e) ? 1 : 0;
    out[k * 4 + 0] = want_e;
    out[k * 4 + 1] = need_copy;
    out[k * 4 + 2] = want_e >= 0 ? (want_e / kEH) : 0;
    out[k * 4 + 3] = want_e >= 0 ? (want_e % kEH) : 0;
    p.own_cur[layer * kK + k] = want_e;
    if (dir_slot != nullptr) {
      const uint32_t dir_e = (fin_k >= 0 && fin_k < kE)
                                 ? static_cast<uint32_t>(fin_k)
                                 : 0xFFFFFFFFu;
      const uint64_t entry =
          (static_cast<uint64_t>(p.next_dir_epoch & 0x7FFFFFFF) << 32) | dir_e;
      atomicExch(reinterpret_cast<unsigned long long*>(dir_slot + k),
                 static_cast<unsigned long long>(entry));
    }
    copied += need_copy;
    skipped += (1 - need_copy);
  }
  if (dir_slot != nullptr) __threadfence_system();
  p.scratch[layer] = 0;
  atomicAdd(p.stats + kStPlans, 1);
  if (keep_w) atomicAdd(p.stats + kStKept, 1);
  atomicAdd(p.stats + kStCopies, copied);
  atomicAdd(p.stats + kStStamps, kK);
  atomicAdd(p.stats + kStSkipped, skipped);
}

// Copies the weights of every replica the plan marks need_copy (all balanced
// layers), spreading the CTAs evenly over the copy tasks.
template <int kR, int kK>
__global__ void __launch_bounds__(kBlock)
    pclb_pull_replica_weights_kernel(const PullParams __grid_constant__ p) {
  __shared__ int32_t sTaskL[kPullMaxTasks];
  __shared__ int32_t sTaskK[kPullMaxTasks];
  __shared__ int32_t sTaskO[kPullMaxTasks];
  __shared__ int32_t sTaskR[kPullMaxTasks];
  __shared__ int32_t sNTasks;

  if (threadIdx.x == 0) {
    int nt = 0;
    for (int l = 0; l < p.active_layers; ++l) {
      const int32_t* plan = p.plan + l * 8;
#pragma unroll
      for (int k = 0; k < kK; ++k) {
        if (plan[k * 4 + 1] != 0 && nt < kPullMaxTasks) {
          sTaskL[nt] = l;
          sTaskK[nt] = k;
          sTaskO[nt] = plan[k * 4 + 2];
          sTaskR[nt] = plan[k * 4 + 3];
          ++nt;
        }
      }
    }
    sNTasks = nt;
  }
  __syncthreads();

  const int n_tasks = sNTasks;
  if (n_tasks == 0) return;

  const int G = static_cast<int>(gridDim.x);
  const int b = static_cast<int>(blockIdx.x);
  int task_lo, task_hi, task_step;
  int64_t eff_bid, eff_grid;
  if (n_tasks <= G) {
    const int base = G / n_tasks;
    const int rem = G % n_tasks;
    if (b < rem * (base + 1)) {
      task_lo = b / (base + 1);
      eff_bid = b % (base + 1);
      eff_grid = base + 1;
    } else {
      const int b2 = b - rem * (base + 1);
      task_lo = rem + b2 / base;
      eff_bid = b2 % base;
      eff_grid = base;
    }
    task_hi = task_lo + 1;
    task_step = 1;
  } else {
    task_lo = b;
    task_hi = n_tasks;
    task_step = G;
    eff_bid = 0;
    eff_grid = 1;
  }

  const int64_t gid = eff_bid * kBlock + threadIdx.x;
  const int64_t gstride = eff_grid * kBlock;
  const int64_t stride4 = gstride * 4;

  auto ld_cs4 = [](const uint4* ptr) __attribute__((always_inline)) -> uint4 {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
  };
  auto st_cs4 = [](uint4* ptr, const uint4& v) __attribute__((always_inline)) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(ptr),
                 "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
  };

  for (int ti = task_lo; ti < task_hi; ti += task_step) {
    const int32_t layer = sTaskL[ti];
    const int32_t k = sTaskK[ti];
    const int32_t owner = sTaskO[ti];
    const int32_t row = sTaskR[ti];
    const int64_t m_base =
        (static_cast<int64_t>(layer) * kR + owner) * p.num_tensors;
    const int64_t d_base =
        (static_cast<int64_t>(layer) * kK + k) * p.num_tensors;
    for (int t = 0; t < p.num_tensors; ++t) {
      const int64_t nb = p.slot_nbytes[t];
      const int64_t src_addr = p.mirror_ptrs[m_base + t] + row * nb;
      const int64_t dst_addr = p.dst_ptrs[d_base + t];
      if (((nb | src_addr | dst_addr) & 15LL) == 0LL) {
        const int64_t nvec = nb >> 4;
        const auto* __restrict__ src = reinterpret_cast<const uint4*>(src_addr);
        auto* __restrict__ dst = reinterpret_cast<uint4*>(dst_addr);
        int64_t i = gid;
        for (; i + gstride * 3 < nvec; i += stride4) {
          const uint4 v0 = ld_cs4(src + i);
          const uint4 v1 = ld_cs4(src + i + gstride);
          const uint4 v2 = ld_cs4(src + i + gstride * 2);
          const uint4 v3 = ld_cs4(src + i + gstride * 3);
          st_cs4(dst + i, v0);
          st_cs4(dst + i + gstride, v1);
          st_cs4(dst + i + gstride * 2, v2);
          st_cs4(dst + i + gstride * 3, v3);
        }
        for (; i < nvec; i += gstride) st_cs4(dst + i, ld_cs4(src + i));
      } else {
        const auto* src_b = reinterpret_cast<const uint8_t*>(src_addr);
        auto* dst_b = reinterpret_cast<uint8_t*>(dst_addr);
        for (int64_t off = gid; off < nb; off += gstride)
          dst_b[off] = src_b[off];
      }
    }
  }
}

}  // namespace pclb
}  // namespace vllm
