// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// IDX-PF v2: per-row top-K selection of the persistent kernel's candidates as a
// separate kernel over all rows (one warp per row, 8 rows per CTA), so the
// selection no longer serializes behind each block's scan. Rows whose count is
// negative are final already (short rows, all-short blocks, exactly rescanned
// blocks). The candidate slab of row r is row r of vals / indices (cap
// entries); counts are in [K, cap] for every other row.
#pragma once
#include <cstdint>

#include "constants.h"
#include "select.cuh"

namespace fused_mqa_topk::selection {

constexpr uint32_t kSelectThreads = kBlockRows * 32;

template <uint32_t TopK>
__global__ __launch_bounds__(kSelectThreads, 1) void select_rows_kernel(
    uint32_t rows, const uint32_t* __restrict__ starts_g,
    const int* __restrict__ row_counts, const uint16_t* __restrict__ vals,
    const int32_t* __restrict__ indices, uint32_t cap, int* __restrict__ out,
    uint32_t smem_bytes, uint32_t* ready) {
  constexpr uint32_t topk = TopK;
  extern __shared__ __align__(16) uint8_t smem_buffer[];
  __shared__ uint32_t offs[kBlockRows + 1];
  __shared__ uint32_t per_round_s;
  const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  // With a ready array (programmatic dependent launch), CTA i takes the block
  // the scan kernel claims i-th (heaviest first) and waits for its flag.
  const uint32_t vblock = ready ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
  const uint32_t row_base = vblock * kBlockRows;
  if (ready && threadIdx.x == 0) {
    while (atomicAdd(ready + vblock, 0u) == 0u) __nanosleep(200);
    __threadfence();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    offs[0] = 0;
    for (uint32_t r = 0; r < kBlockRows; ++r) {
      const int c = row_base + r < rows ? __ldcg(row_counts + row_base + r) : -1;
      offs[r + 1] = offs[r] + (c > 0 ? (uint32_t(c) + 3u) & ~3u : 0u);
    }
    constexpr uint32_t kW = sizeof(uint32_t);
    const uint32_t half =
        max(offs[kWgRows], offs[kBlockRows] - offs[kWgRows]);
    uint32_t big = 0;
    for (uint32_t r = 0; r < kBlockRows; ++r)
      big = max(big, offs[r + 1] - offs[r]);
    per_round_s =
        (kBlockRows * kBins + offs[kBlockRows]) * kW <= smem_bytes ? 8u
        : (kWgRows * kBins + half) * kW <= smem_bytes             ? 4u
                                                                  : 1u;
    (void)big;
  }
  __syncthreads();
  const uint32_t per_round = per_round_s;
  for (uint32_t round = 0; round < kBlockRows / per_round; ++round) {
    if (warp < per_round) {
      const uint32_t local = round * per_round + warp,
                     first = round * per_round;
      const uint32_t r = row_base + local;
      const int c = r < rows ? __ldcg(row_counts + r) : -1;
      if (c >= 0) {
        uint32_t* hist = reinterpret_cast<uint32_t*>(smem_buffer) + warp * kBins;
        uint32_t* codes = reinterpret_cast<uint32_t*>(smem_buffer) +
                          per_round * kBins + (offs[local] - offs[first]);
        const uint64_t base = uint64_t(r) * cap;
        int* o = out + uint64_t(r) * topk;
        if (!select_staged_row(codes, uint32_t(c), vals + base, indices + base,
                               o, topk, hist))
          select_row(codes, uint32_t(c), vals + base, indices + base, o, topk,
                     hist);
        __syncwarp();
        const int s = int(starts_g[r]);
        if (s != 0) {
          int4* p = reinterpret_cast<int4*>(o);
          for (uint32_t j = lane; j < topk / 4; j += 32) {
            int4 v = p[j];
            v.x = v.x < 0 ? -1 : v.x - s;
            v.y = v.y < 0 ? -1 : v.y - s;
            v.z = v.z < 0 ? -1 : v.z - s;
            v.w = v.w < 0 ? -1 : v.w - s;
            p[j] = v;
          }
        }
      }
    }
    __syncthreads();
  }
  if (ready) {
    // Leave the flag zeroed for the next call (graph replays reuse it).
    if (threadIdx.x == 0) ready[vblock] = 0u;
    // One CTA waits for the scan kernel's completion (its exact rescans write
    // outputs after their flags), so this grid never completes before it.
    if (blockIdx.x == gridDim.x - 1)
      asm volatile("griddepcontrol.wait;" ::: "memory");
  }
}

}  // namespace fused_mqa_topk::selection
