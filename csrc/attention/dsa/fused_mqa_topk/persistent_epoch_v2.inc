// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// IDX-PF v2 body of one persistent epoch (staged emission, selection in a
// separate kernel; see StageRing). Included twice by persistent_kernel.cuh:
// the first epoch is straight-line code so the hot loops are not nested in an
// outer loop. phase_bytes carries the candidate slab width (cap) in v2.
if (warp_idx == 9 && cute::elect_one_sync()) {
  if (epoch)
    for (uint32_t i = 0; i < BarIdx::total; ++i) mbar_inval(bar_words + i);
  for (uint32_t i = 0; i < BarIdx::total; ++i)
    reinterpret_cast<volatile uint64_t*>(bar_words)[i] = 0;
  full_q.init(1);
  empty_q.init(kMathThreads + 32);  // math threads + the UMMA warp
  for (uint32_t i = 0; i < kKVStages; ++i) {
    full_kv[i].init(kFullKvArrivals);
    empty_kv[i].init(kMathThreads);
  }
  for (uint32_t i = 0; i < BarIdx::kTmemSlots; ++i) {
    full_tmem[i].init(1);
    empty_tmem[i].init(kMmaPerHalf == 1 ? kMathThreads : kMathWgThreads);
  }
  full_lin->init(32);
  // Every reader lane arrives on claim_empty.
  for (uint32_t i = 0; i < 2; ++i) {
    claim_full[i].init(32);
    claim_empty[i].init(kClaimConsumers * 32);
  }
  sel_done.init(kMathWarps);  // one lane per math warp
  for (uint32_t i = 0; i < 2 * kMathWarps; ++i) {
    h_full[i].init(32);
    h_empty[i].init(32);
  }
  for (uint32_t i = 0; i < 2 * kStageDepth; ++i) {
    stage_full[i].init(kMathWgThreads);
    stage_empty[i].init(32);
  }
  cutlass::arch::fence_barrier_init();
  unsafe_rows = 0;
}
__syncwarp();
if (warp_idx == 10) cute::TMEM::Allocator1Sm().allocate(512, &tmem_ptr);
__syncthreads();

if (warp_idx == 8) {
  // -------- claimer + Q/weights producer + drain of WG1 rows --------
  cutlass::arch::warpgroup_reg_dealloc<kSpecRegs>();
  // n_blk: blocks this CTA processed (all-short blocks excluded).
  uint32_t n_blk = 0, emit_it = 0;
  for (uint32_t k = 0;; ++k) {
    if (lane == 0) {
      empty_q.wait((n_blk & 1) ^ 1);
    }
    __syncwarp();
    // Every lane waits: lanes 0-7 write the entry.
    claim_empty[k & 1].wait(((k >> 1) & 1) ^ 1);
    uint32_t b = 0;
    if (lane == 0)
      b = atomicOr(&pause_req, 0u) ? kPause : atomicAdd(counter, 1u);
    b = __shfl_sync(kFullMask, b, 0);
    ClaimEntry& e = entries[k & 1];
    // Units: the nblocks - tail_r heaviest blocks whole, then the tail_r
    // lightest in tail_p key-range parts each (IDXPF_SPLITK).
    const uint32_t tail_r = tail_split & 0xffffu,
                   tail_p = max(1u, tail_split >> 16);
    const uint32_t n_full = nblocks - tail_r;
    uint32_t part = 0, parts = 1;
    if (b < kPause) {
      if (b >= n_full + tail_r * tail_p) {
        b = nblocks;  // past the last unit
      } else if (b >= n_full) {
        const uint32_t u = b - n_full;
        part = u % tail_p;
        parts = tail_p;
        b = nblocks - 1 - (tail_r - 1 - u / tail_p);  // vblock tail_r - 1 - u / P
      }
    }
    if (b >= nblocks) {
      if (lane == 0) {
        const uint32_t kind = b == kPause ? kPause : kTerm;
        e.vblock = kind;
        epoch_kind = kind;
      }
      __syncwarp();
      claim_full[k & 1].arrive();  // every writer lane arrives
      break;
    }
    // Blocks are claimed heaviest (last rows, longest context) first.
    const uint32_t vblock = nblocks - 1 - b, row_base = vblock * kBlockRows;
    uint32_t st = 0, en = 0;
    if (lane < kBlockRows) {
      const uint32_t r = row_base + lane;
      if (r < rows) {
        st = min(starts_g[r], keys);
        en = max(min(ends_g[r], keys), st);
      }
      e.starts[lane] = st;
      e.ends[lane] = en;
    }
    const bool all_short =
        __ballot_sync(kFullMask, lane < kBlockRows && en - st > topk) == 0;
    uint32_t wmax = lane < kBlockRows ? en - st : 0u;
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1)
      wmax = max(wmax, __shfl_xor_sync(kFullMask, wmax, d));
    const bool gated =
        __ballot_sync(kFullMask,
                      lane < kBlockRows &&
                          en - st > row_gate_target(sample_target, gate_boundary,
                                                    en - st)) != 0;
    // KV range: rows past the end are clamped to the last valid row (DeepGEMM
    // scheduler).
    const uint32_t src = min(row_base + (lane & 7), rows - 1) - row_base;
    uint32_t lo = __shfl_sync(kFullMask, st, src),
             hi = __shfl_sync(kFullMask, en, src);
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1) {
      lo = min(lo, __shfl_xor_sync(kFullMask, lo, d));
      hi = max(hi, __shfl_xor_sync(kFullMask, hi, d));
    }
    const uint32_t kv_base = lo / 4 * 4,
                   splits = (hi - kv_base + kTileKeys - 1) / kTileKeys;
    // This unit's tiles of the block (all of them unless the block is split).
    const uint32_t per_part = (splits + parts - 1) / parts;
    const uint32_t p_lo = min(splits, part * per_part),
                   p_hi = min(splits, p_lo + per_part);
    const uint32_t part_base = kv_base + p_lo * kTileKeys,
                   part_splits = p_hi - p_lo;
    // CTA-private slot pair: block n of this CTA uses slot 2 * cta + (n & 1);
    // at most two blocks (one in selection, one claimed ahead) are in flight,
    // so no claim atomics.
    const uint32_t slot = kSlotsPerCta * blockIdx.x + (n_blk & 1);
    if (lane == 0) {
      e.vblock = vblock;
      e.all_short = all_short;
      e.kv_base = part_base;
      e.splits = part_splits;
      e.part = part;
      e.parts = parts;
      // Sample only the tiles of the strided grid inside this block's key
      // range [kv_base, hi): groups g with g * stride + stride / 2 in range.
      const uint32_t center = sample_stride / 2;
      const uint32_t g_lo = kv_base > center
                                ? (kv_base - center + sample_stride - 1) / sample_stride
                                : 0u;
      const uint32_t g_hi = min(sample_groups,
                                hi > center ? (hi - center + sample_stride - 1) /
                                                  sample_stride
                                            : 0u);
      const uint32_t t0 = g_lo / kTileKeys;
      const uint32_t t1 = max(t0 + 1, (g_hi + kTileKeys - 1) / kTileKeys);
#ifdef IDXPF_ROWGATE
      // Densify a window narrower than the chunk's sample grid: tiles for a
      // quantile rank ~kRank at the longest row's target, in passes at
      // several centers of the same grid.
      const uint32_t tw = t1 - t0;
      const uint32_t tgt = row_gate_target(sample_target, gate_boundary, wmax);
      constexpr uint32_t kRank = topk == 512 ? 64 : (topk == 1024 ? 48 : 64);
      uint32_t td = (kRank * uint64_t(wmax) + kTileKeys * tgt - 1) /
                    (uint64_t(kTileKeys) * tgt);
      td = wmax > kGateLongKeys ? min(32u, max(16u, td)) : max(1u, td);
      const uint32_t passes = min(8u, max(1u, (td + tw - 1) / tw));
      e.samples = gated ? tw * passes : 0u;
      e.sample_t0 = t0;
      e.sample_tw = tw;
      e.sample_passes = passes;
#else
      (void)t1;
      e.samples = gated ? sample_tiles : 0u;
      e.sample_t0 = 0;
      e.sample_tw = sample_tiles;
      e.sample_passes = 1;
#endif
      e.slot = slot;
    }
    __syncwarp();
    claim_full[k & 1].arrive();  // every writer lane arrives
    if (all_short) continue;
    if (lane == 0) {
#ifdef IDXPF_QUAD
      // Each warpgroup's 4 rows in quad order: box {128 B, 2 heads, 4 rows,
      // 16 head pairs} -> B row 8 j + 2 r + hp.
      constexpr auto kHint =
          static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
      cute::SM90_TMA_LOAD_4D::copy(&tq4, reinterpret_cast<uint64_t*>(&full_q),
                                   kHint, sm.q, 0, 0, int32_t(row_base), 0);
      cute::SM90_TMA_LOAD_4D::copy(&tq4, reinterpret_cast<uint64_t*>(&full_q),
                                   kHint, sm.q_hi, 0, 0, int32_t(row_base + kWgRows), 0);
#else
      dg::tma_copy<kHeadDim, kBlockRows * kNumHeads, 0>(&tq, &full_q, sm.q, 0,
                                                        row_base * kNumHeads);
#endif
      dg::tma_copy<kNumHeads, kBlockRows, 0>(&tw, &full_q, sm.weights, 0,
                                             row_base);
      full_q.arrive_and_expect_tx(kQBytes + kWBytes);
    }
    __syncwarp();
    ++n_blk;
    emit_block(stage, stage_full, stage_empty, emit_it, 1, part_splits, part_base,
               row_base, e.starts + kWgRows, e.ends + kWgRows,
               sm.lin_scale + kWgRows, phase_bytes, vals, indices,
               emit_counts + kWgRows, parts > 1 ? split_gpos : nullptr);
    cutlass::arch::NamedBarrier(kDrainSyncThreads, kBarDrain).arrive();
  }
} else if (warp_idx == 9) {
  // -------- KV producer: sample tiles then scan tiles, one ring --------
  cutlass::arch::warpgroup_reg_dealloc<kSpecRegs>();
  RingPipeline<kKVStages> kv_pipe;
  uint32_t n_blk = 0;
  for (uint32_t k = 0;; ++k) {
    ClaimHeader claim;
    if (!consume_claim(k, claim_full, claim_empty, entries, claim)) break;
    if (claim.all_short) continue;
    const uint32_t kv_base = claim.kv_base, splits = claim.splits,
                   samples = claim.samples, st0 = claim.sample_t0,
                   stw = max(1u, claim.sample_tw), spass = claim.sample_passes;
    {
      // The whole warp stages the strided sample scales into sf_kv[stage]
      // (prefetched one tile ahead in registers); lane 0 issues the KV TMA.
      __syncwarp();  // v2: no selection scratch aliases kv[]
      // Per-key scales of one sample tile, kScalesPerLane per lane.
      constexpr uint32_t kScalesPerLane = kTileKeys / 32;
      float pf[kScalesPerLane];
      auto prefetch = [&](uint32_t tt) {
        const uint32_t gt = st0 + tt % stw,
                       c = sample_center(sample_stride, tt / stw, spass);
#pragma unroll
        for (uint32_t j = 0; j < kScalesPerLane; ++j) {
          const uint32_t g = gt * kTileKeys + j * 32 + lane;
          pf[j] = g < sample_groups ? __ldg(scales + g * sample_stride + c)
                                    : 0.0f;
        }
      };
      prefetch(0);
#pragma unroll 1
      for (uint32_t t = 0; t < samples; ++t) {
        // Only lane 0's ring state is maintained across blocks (the scan loop
        // runs on lane 0).
        CUTE_TIE_DECL(kv_pipe.advance(), s0, ph);
        const uint32_t s = __shfl_sync(kFullMask, s0, 0);
        // Every writing lane acquires and releases the stage itself.
        empty_kv[s].wait(__shfl_sync(kFullMask, ph, 0) ^ 1);
#pragma unroll
        for (uint32_t j = 0; j < kScalesPerLane; ++j)
          sm.sf_kv[s][j * 32 + lane] = pf[j];
        // Generic writes before later TMA writes of this stage.
        cutlass::arch::fence_view_async_shared();
        if (lane == 0) {
          full_kv[s].expect_transaction(kKVBytes);
          dg::tma_copy<kHeadDim, kTileKeys, 0, cutlass::float_e4m3_t, true>(
              &tks, &full_kv[s], sm.kv[s], 0, (st0 + t % stw) * kTileKeys,
              sample_center(sample_stride, t / stw, spass));
        }
        full_kv[s].arrive();
        prefetch(t + 1);
      }
    }
    if (lane == 0) {
#pragma unroll 1
      for (uint32_t t = 0; t < splits; ++t) {
        CUTE_TIE_DECL(kv_pipe.advance(), s, ph);
        empty_kv[s].wait(ph ^ 1);
        const uint32_t off = kv_base + t * kTileKeys;
        dg::tma_copy<kHeadDim, kTileKeys, 0>(&tk, &full_kv[s], sm.kv[s], 0,
                                             off);
        dg::tma_copy<kTileKeys, 1, 0>(&ts, &full_kv[s], sm.sf_kv[s], off, 0);
        mbar_arrive_expect_tx(&full_kv[s], kKVBytes + kScaleBytes,
                              kFullKvArrivals);
      }
    }
    __syncwarp();
    ++n_blk;
  }
} else if (warp_idx == 10) {
  // -------- UMMA issuer --------
  cutlass::arch::warpgroup_reg_dealloc<kSpecRegs>();
  RingPipeline<1> q_pipe;
  RingPipeline<kKVStages> kv_pipe;
  RingPipeline<BarIdx::kTmemSlots> tmem_pipe;
  auto instr_desc =
      cute::UMMA::make_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t,
                                  float, 128, kUmmaN, cute::UMMA::Major::K,
                                  cute::UMMA::Major::K>();
  auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);
  for (uint32_t k = 0;; ++k) {
    ClaimHeader claim;
    if (!consume_claim(k, claim_full, claim_empty, entries, claim)) break;
    if (claim.all_short) continue;
    const uint32_t splits = claim.splits, samples = claim.samples;
    CUTE_TIE_DECL(q_pipe.advance(), q_stage, q_phase);
    (void)q_stage;
    full_q.wait(q_phase);
    full_lin->wait(q_phase);  // this block's linear-term rows (warp 11)
    ptx::tcgen05_after_thread_sync();
    const uint32_t total = samples + splits;
#pragma unroll 1
    for (uint32_t t = 0; t < total; ++t) {
      CUTE_TIE_DECL(kv_pipe.advance(), s, ph);
      full_kv[s].wait(ph);
      if (cute::elect_one_sync()) {
        // Per KV half, one N=144 MMA per math warpgroup into its own TMEM slot
        // (ring of 3; WG0 takes even, WG1 odd positions of the issue sequence).
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
#pragma unroll
          for (uint32_t g = 0; g < kMmaPerHalf; ++g) {
            CUTE_TIE_DECL(tmem_pipe.advance(), ts_idx, ts_ph);
            const uint32_t tmem_addr = ts_idx * kSlotCols;
            empty_tmem[ts_idx].wait(ts_ph ^ 1);
            ptx::tcgen05_after_thread_sync();
#if defined(IDXPF_N256) || defined(IDXPF_N128)
            cutlass::float_e4m3_t* b_base = sm.q + g * 4 * kNumHeads * kHeadDim;
#elif defined(IDXPF_QUAD)
            cutlass::float_e4m3_t* b_base = reinterpret_cast<cutlass::float_e4m3_t*>(
                g == 0 ? sm.lin_lo : sm.lin_hi);  // [lin | heads] per warpgroup
#else
            cutlass::float_e4m3_t* b_base =
                g == 0 ? reinterpret_cast<cutlass::float_e4m3_t*>(sm.lin_lo)
                       : sm.q + 4 * kNumHeads * kHeadDim;  // WG1's rows
#endif
#pragma unroll
            for (uint32_t kk = 0; kk < 4; ++kk) {
              auto a_desc =
                  mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, 128, 128>(
                      sm.kv[s], i * 128, kk * 32);
              auto b_desc =
                  mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, 128, 128>(
                      b_base, 0, kk * 32);
              ptx::SM100_MMA_F8F6F4_SS::fma(a_desc, b_desc, tmem_addr, kk,
                                            runtime_instr_desc);
            }
            ptx::umma_arrive_no_elect(full_tmem[ts_idx]);
          }
        }
      }
      __syncwarp();
    }
    empty_q.arrive();
  }
} else if (warp_idx == 11) {
  // -------- linear-term rows + drain of WG0 rows --------
  cutlass::arch::warpgroup_reg_dealloc<kSpecRegs>();
  uint32_t emit_it = 0, n_lin = 0;
  for (uint32_t k = 0;; ++k) {
    ClaimHeader claim;
    if (!consume_claim(k, claim_full, claim_empty, entries, claim)) break;
    if (claim.all_short) continue;
    const uint32_t vblock = claim.vblock, kv_base = claim.kv_base,
                   splits = claim.splits, slot = claim.slot;
    // Q of block k lands while the math warps still select block k-1, so this
    // is off the critical path except for a CTA's first block.
    full_q.wait(n_lin & 1);
    ++n_lin;
    compute_lin_rows(sm, lane);
    // Generic smem writes -> UMMA (async proxy).
    cutlass::arch::fence_view_async_shared();
    full_lin->arrive();  // every lane arrives (count 32)
    (void)slot;
    const uint32_t row_base = vblock * kBlockRows;
    const ClaimEntry& ce = entries[k & 1];  // released only after the math warps finish this block
    emit_block(stage, stage_full, stage_empty, emit_it, 0, splits, kv_base,
               row_base, ce.starts, ce.ends, sm.lin_scale, phase_bytes, vals,
               indices, emit_counts, ce.parts > 1 ? split_gpos : nullptr);
    cutlass::arch::NamedBarrier(kDrainSyncThreads, kBarDrain).arrive();
  }
} else {
  // -------- math warps 0-7 --------
  cutlass::arch::warpgroup_reg_alloc<kMathRegs>();
  const uint32_t math_tid = threadIdx.x;
  const uint32_t query_base = (warp_idx / 4) * kWgRows;  // 4 warps per WG
  RingPipeline<1> q_pipe;
  RingPipeline<kKVStages> kv_pipe;
  RingPipeline<BarIdx::kTmemSlots> tmem_pipe;
  // Each warpgroup consumes every second TMEM slot position (WG1 starts at 1).
  constexpr uint32_t kTmemStep = kMmaPerHalf;
  if (kMmaPerHalf == 2 && warp_idx >= 4) tmem_pipe.advance(1);
#ifdef IDXPF_N256
  // One N=256 slot holds all 8 rows: WG0 reads columns 0-127, WG1 128-255.
  const uint32_t heads_col = warp_idx < 4 ? 0u : 128u;
  const uint32_t lin_col = 0u;
  (void)lin_col;
#else
  const uint32_t heads_col = warp_idx < 4 ? 16u : 0u;
  const uint32_t lin_col = warp_idx < 4 ? 0u : 128u;
#endif
  uint32_t stage_it = 0;  // scan tiles staged (both warpgroups agree)
  uint32_t trace_j = 0;
  (void)trace_j;
  for (uint32_t k = 0;; ++k) {
    claim_full[k & 1].wait((k >> 1) & 1);
    const ClaimEntry& e = entries[k & 1];
    const uint32_t vblock = e.vblock;
    if (vblock >= kPause) break;
    const uint32_t row_base = vblock * kBlockRows;
    IDXPF_STAMP(trace_j, 0, vblock);
    IDXPF_STAMP(trace_j, 1, idxpf_now());
    if (e.all_short && e.part != 0) {  // split all-short block: part 0 writes it
      __syncwarp();
      claim_empty[k & 1].arrive();
      continue;
    }
    if (e.all_short) {
      for (uint32_t r = 0; r < kBlockRows && row_base + r < rows; ++r)
        write_all_keys(out + (uint64_t)(row_base + r) * topk, topk,
                       e.ends[r] - e.starts[r], math_tid, kMathThreads);
      if (math_tid < kBlockRows && row_base + math_tid < rows)
        row_counts[row_base + math_tid] = -1;  // final: the select kernel skips it
#ifdef IDXPF_PDL
      math_wg_sync();
      if (math_tid == 0) {
        __threadfence();
        atomicExch(counter + 2 + vblock, 1u);  // block ready for the select kernel
      }
#endif
      __syncwarp();
      claim_empty[k & 1].arrive();
      continue;
    }
    // ---- block setup: Q, weights, sample histogram ----
    {
      CUTE_TIE_DECL(q_pipe.advance(), q_stage, q_phase);
      (void)q_stage;
      full_q.wait(q_phase);
      full_lin->wait(q_phase);
    }
    IDXPF_STAMP(trace_j, 2, idxpf_now());
    static_assert(sizeof(SampleShared) % 16 == 0);
    for (uint32_t j = math_tid; j < sizeof(SampleShared) / 16;
         j += kMathThreads)
      reinterpret_cast<uint4*>(sample_smem.hist)[j] = make_uint4(0, 0, 0, 0);
#ifdef IDXPF_QUAD
    // Quad layout: this thread owns row qr = query_base + lane % 4 of its
    // warpgroup and 4 keys of each slot (quad_key).
    const uint32_t qc = lane & 3u, qr = query_base + qc;
    float2 w2[16];  // the row's weights in units of 1 / s_r, head pairs
    const float row_s1 = sm.lin_scale[qr];
    const uint32_t seq_start1 = e.starts[qr], seq_end1 = e.ends[qr];
    {
      const float inv_s = 1.0f / row_s1;
#pragma unroll
      for (uint32_t j = 0; j < kNumHeads; j += 4) {
        const float4 w4 =
            *reinterpret_cast<const float4*>(sm.weights + qr * kNumHeads + j);
        w2[j / 2] = make_float2(w4.x * 0.5f * inv_s, w4.y * 0.5f * inv_s);
        w2[j / 2 + 1] = make_float2(w4.z * 0.5f * inv_s, w4.w * 0.5f * inv_s);
      }
    }
    {
      // Weights that are subnormal, or become subnormal or infinite once
      // scaled, take the exact recovery path.
      const float w = sm.weights[warp_idx * kNumHeads + lane];  // lane = head
      // 2^-125: the smallest magnitude whose half is still a normal float.
      constexpr float kMinScalable = 0x1p-125f;
      bool bad_w = w != 0.0f && fabsf(w) < kMinScalable;
      const float wr = w * 0.5f * (1.0f / sm.lin_scale[warp_idx]);
      bad_w |= (wr != 0.0f && fabsf(wr) < kMinScalable) || isinf(wr);
      const uint32_t bad = __ballot_sync(kFullMask, bad_w);
      if (lane == 0 && bad) atomicOr(&unsafe_rows, 1u << warp_idx);
    }
    math_wg_sync();
    // ---- sample tiles ----
    // The first tile's per-row max is the histogram reference (see
    // SampleShared): tile 0 keeps its scores until the reference is known.
    float ref1 = 0.0f;
    const uint32_t wq_keys = (warp_idx % 4) * 32u;
#pragma unroll 1
    for (uint32_t t = 0; t < e.samples; ++t) {
      CUTE_TIE_DECL(kv_pipe.advance(), kv_stage, kv_phase);
      full_kv[kv_stage].wait(kv_phase);
      uint32_t first_code = 0;
#pragma unroll
      for (uint32_t kv_half = 0; kv_half < 2; ++kv_half) {
        CUTE_TIE_DECL(tmem_pipe.advance(kTmemStep), tmem_stage, tmem_phase);
        full_tmem[tmem_stage].wait(tmem_phase);
        ptx::tcgen05_after_thread_sync();
        float sc[4];
        quad_slot_scores(tmem_stage * kSlotCols, w2, sc, [&] {
          ptx::tcgen05_before_thread_sync();
          empty_tmem[tmem_stage].arrive();
        });
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
          const uint32_t kv_lane = kv_half * kMathWgThreads + wq_keys + quad_key(k, lane);
          const uint32_t group =
              (e.sample_t0 + t % max(1u, e.sample_tw)) * kTileKeys + kv_lane;
          const uint32_t kv_offset =
              group * sample_stride +
              sample_center(sample_stride, t / max(1u, e.sample_tw), e.sample_passes);
          const bool in_view = group < sample_groups;
          // 0 outside the view (staged by the KV producer).
          const float scale_kv = ptx::ld_shared(sm.sf_kv[kv_stage] + kv_lane);
          const float bq = sc[k] * (row_s1 * scale_kv);
          const bool valid = in_view && kv_offset >= seq_start1 &&
                             kv_offset < seq_end1 && isfinite(bq);
          if (t == 0) {
            sample_smem.first[kv_half][qc][(warp_idx / 4) * kMathWgThreads +
                                           kv_lane % kMathWgThreads] =
                valid ? bq : -CUDART_INF_F;
            if (valid) first_code = max(first_code, ordered_code(bq));
          } else if (valid)
            add_sample(sample_smem.hist[qr], bq - ref1);
        }
        if (kv_half == 1) {
          cutlass::arch::fence_view_async_shared();
          empty_kv[kv_stage].arrive();
        }
      }
      if (t == 0) {
        // max over the 8 lanes of this row (lane bits 2-4)
#pragma unroll
        for (uint32_t o = 4; o < 32; o *= 2)
          first_code = max(first_code, __shfl_xor_sync(kFullMask, first_code, o));
        if (lane < 4) atomicMax(&sample_smem.ref_code[qr], first_code);
        math_wg_sync();
        ref1 = sample_ref(sample_smem.ref_code[qr]);
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h)
#pragma unroll
          for (uint32_t k = 0; k < 4; ++k) {
            const float x = sample_smem.first[h][qc][(warp_idx / 4) * kMathWgThreads +
                                                     wq_keys + quad_key(k, lane)];
            if (isfinite(x)) add_sample(sample_smem.hist[qr], x - ref1);
          }
      }
    }
#else
    float weights[kWgRows][kNumHeads];
    float row_s[kWgRows];  // pow2 row scale of the linear term
    uint32_t seq_k_start[kWgRows], seq_k_end[kWgRows];
#pragma unroll
    for (uint32_t i = 0; i < kWgRows; ++i) {
      seq_k_start[i] = e.starts[query_base + i];
      seq_k_end[i] = e.ends[query_base + i];
      // Weights in units of 1 / s_r (exact: s_r is a power of two).
      row_s[i] = sm.lin_scale[query_base + i];
      const float inv_s = 1.0f / row_s[i];
#pragma unroll
      for (uint32_t j = 0; j < kNumHeads; j += 4) {
        const float4 w4 = *reinterpret_cast<const float4*>(
            sm.weights + (query_base + i) * kNumHeads + j);
#ifdef IDXPF_N256
        constexpr float kWHalf = 1.0f;  // relu form: no linear half
#else
        constexpr float kWHalf = 0.5f;
#endif
        weights[i][j] = w4.x * kWHalf * inv_s;
        weights[i][j + 1] = w4.y * kWHalf * inv_s;
        weights[i][j + 2] = w4.z * kWHalf * inv_s;
        weights[i][j + 3] = w4.w * kWHalf * inv_s;
      }
    }
#ifdef IDXPF_EARLYREL2
    // Scaled weights of every row in shared memory (rows 2, 3 of each
    // warpgroup are read from here in the scan loop).
    wsm[math_tid / kNumHeads][math_tid % kNumHeads] =
        sm.weights[math_tid] * 0.5f *
        (1.0f / sm.lin_scale[math_tid / kNumHeads]);
#endif
    {
      // Weights that are subnormal, or become subnormal or infinite once
      // scaled, take the exact recovery path.
      const float w = sm.weights[warp_idx * kNumHeads + lane];  // lane = head
      // 2^-125: the smallest magnitude whose half is still a normal float.
      constexpr float kMinScalable = 0x1p-125f;
      bool bad_w = w != 0.0f && fabsf(w) < kMinScalable;
      const float wr = w * 0.5f * (1.0f / sm.lin_scale[warp_idx]);
      bad_w |= (wr != 0.0f && fabsf(wr) < kMinScalable) || isinf(wr);
      const uint32_t bad = __ballot_sync(kFullMask, bad_w);
      if (lane == 0 && bad) atomicOr(&unsafe_rows, 1u << warp_idx);
    }
    math_wg_sync();
    // ---- sample tiles ----
    // The first tile's per-row max is the histogram reference (see
    // SampleShared): tile 0 keeps its scores until the reference is known.
    float ref[kWgRows] = {};
#pragma unroll 1
    for (uint32_t t = 0; t < e.samples; ++t) {
      CUTE_TIE_DECL(kv_pipe.advance(), kv_stage, kv_phase);
      full_kv[kv_stage].wait(kv_phase);
      uint32_t first_code[kWgRows] = {};
#pragma unroll
      for (uint32_t kv_half = 0; kv_half < 2; ++kv_half) {
        const uint32_t kv_lane =
            (math_tid % kMathWgThreads) + kv_half * kMathWgThreads;
        const uint32_t group =
            (e.sample_t0 + t % max(1u, e.sample_tw)) * kTileKeys + kv_lane;
        const uint32_t kv_offset =
            group * sample_stride +
            sample_center(sample_stride, t / max(1u, e.sample_tw), e.sample_passes);
        const bool in_view = group < sample_groups;
        // 0 outside the view (staged by the KV producer).
        const float scale_kv = ptx::ld_shared(sm.sf_kv[kv_stage] + kv_lane);
        CUTE_TIE_DECL(tmem_pipe.advance(kTmemStep), tmem_stage, tmem_phase);
        full_tmem[tmem_stage].wait(tmem_phase);
        ptx::tcgen05_after_thread_sync();
        if (kv_half == 1) {
          cutlass::arch::fence_view_async_shared();
          empty_kv[kv_stage].arrive();
        }
#ifdef IDXPF_MMAONLY
        ptx::tcgen05_before_thread_sync();
        empty_tmem[tmem_stage].arrive();
        continue;
#endif
#if defined(IDXPF_SAMPLE_PAIRS) && !defined(IDXPF_N256)
        // Two query rows (64 + 8 TMEM columns) per load round, as the scan
        // loop: the slot is released after 2 load rounds instead of 4.
        float bqs[kWgRows];
#pragma unroll
        for (uint32_t pair = 0; pair < kWgRows; pair += 2) {
          float accp[2][kNumHeads];
          float linp[2][4];
          ptx::tmem_load_32dp32b<2 * kNumHeads>(
              tmem_stage * kSlotCols + heads_col + pair * kNumHeads,
              reinterpret_cast<uint32_t*>(accp));
          ptx::tmem_load_32dp32b<8>(tmem_stage * kSlotCols + lin_col + pair * 4,
                                    reinterpret_cast<uint32_t*>(linp));
          cutlass::arch::fence_view_async_tmem_load();
          if (pair + 2 >= kWgRows) {
            ptx::tcgen05_before_thread_sync();
            empty_tmem[tmem_stage].arrive();
          }
#pragma unroll
          for (uint32_t r = 0; r < 2; ++r)
            bqs[pair + r] = reduce_heads_with_lin(accp[r], weights[pair + r], linp[r]) *
                            (row_s[pair + r] * scale_kv);
        }
#pragma unroll
        for (uint32_t i = 0; i < kWgRows; ++i) {
          const float bq = bqs[i];
#else
        // One query row (32 TMEM columns) at a time keeps the sample loop's
        // live registers low enough to carry the scan weights through it.
#pragma unroll
        for (uint32_t i = 0; i < kWgRows; ++i) {
          float acc[kNumHeads];
          ptx::tmem_load_32dp32b<32>(
              tmem_stage * kSlotCols + heads_col + i * kNumHeads,
              reinterpret_cast<uint32_t*>(acc));
#ifndef IDXPF_N256
          float lin[4];
          ptx::tmem_load_32dp32b<4>(tmem_stage * kSlotCols + lin_col + i * 4,
                                    reinterpret_cast<uint32_t*>(lin));
#endif
          cutlass::arch::fence_view_async_tmem_load();
          if (i == kWgRows - 1) {
            ptx::tcgen05_before_thread_sync();
            empty_tmem[tmem_stage].arrive();
          }
#ifdef IDXPF_N256
          const float bq = reduce_heads_relu(acc, weights[i]) *
                           (row_s[i] * scale_kv);
#else
          const float bq = reduce_heads_with_lin(acc, weights[i], lin) *
                           (row_s[i] * scale_kv);
#endif
#endif  // IDXPF_SAMPLE_PAIRS
          const bool valid = in_view && kv_offset >= seq_k_start[i] &&
                             kv_offset < seq_k_end[i] && isfinite(bq);
          if (t == 0) {
            sample_smem.first[kv_half][i][math_tid] =
                valid ? bq : -CUDART_INF_F;
            if (valid) first_code[i] = max(first_code[i], ordered_code(bq));
          } else if (valid)
            add_sample(sample_smem.hist[query_base + i], bq - ref[i]);
        }
      }
      if (t == 0) {
#pragma unroll
        for (uint32_t i = 0; i < kWgRows; ++i) {
          const uint32_t code = __reduce_max_sync(kFullMask, first_code[i]);
          if (lane == 0) atomicMax(&sample_smem.ref_code[query_base + i], code);
        }
        math_wg_sync();
#pragma unroll
        for (uint32_t i = 0; i < kWgRows; ++i) {
          ref[i] = sample_ref(sample_smem.ref_code[query_base + i]);
#pragma unroll
          for (uint32_t h = 0; h < 2; ++h) {
            const float x = sample_smem.first[h][i][math_tid];
            if (isfinite(x))
              add_sample(sample_smem.hist[query_base + i], x - ref[i]);
          }
        }
      }
    }
#endif  // IDXPF_QUAD
    math_wg_sync();
    finish_sample_histogram(
        sample_smem.hist[warp_idx], sample_ref(sample_smem.ref_code[warp_idx]),
        gate_s + warp_idx, e.ends[warp_idx] - e.starts[warp_idx],
        row_gate_target(sample_target, gate_boundary,
                        e.ends[warp_idx] - e.starts[warp_idx]),
        lane);
    math_wg_sync();
    IDXPF_STAMP(trace_j, 3, idxpf_now());
    IDXPF_STAMP(trace_j, 6, e.splits);
    // The block index is re-read from the claim entry (volatile) instead of
    // kept live across the sample loop.
    const uint32_t scan_row_base = volatile_load(e.vblock) * kBlockRows;

    // ---- scan tiles ----
    const uint32_t kv_base = e.kv_base, splits = e.splits;
#ifdef IDXPF_QUAD
    float gate1 = gate_s[qr];
    if ((volatile_load(unsafe_rows) >> qr) & 1u) gate1 = CUDART_INF_F;
#ifdef IDXPF_NOPASS
    gate1 = CUDART_INF_F;
#endif
    gate1 *= 1.0f / row_s1;
    const uint32_t wg = warp_idx / 4, wq = warp_idx % 4;
#pragma unroll 1
    for (uint32_t kv_split_idx = 0; kv_split_idx < splits;
         ++kv_split_idx, ++stage_it) {
      const uint32_t sslot = stage_it % kStageDepth,
                     sph = (stage_it / kStageDepth) & 1u;
      stage_empty[wg * kStageDepth + sslot].wait(sph ^ 1);
      CUTE_TIE_DECL(kv_pipe.advance(), kv_stage, kv_phase);
      full_kv[kv_stage].wait(kv_phase);
#pragma unroll
      for (uint32_t kv_half = 0; kv_half < 2; ++kv_half) {
        CUTE_TIE_DECL(tmem_pipe.advance(kTmemStep), tmem_stage, tmem_phase);
        full_tmem[tmem_stage].wait(tmem_phase);
        ptx::tcgen05_after_thread_sync();
        float sc[4];
        quad_slot_scores(tmem_stage * kSlotCols, w2, sc, [&] {
          ptx::tcgen05_before_thread_sync();
          empty_tmem[tmem_stage].arrive();
        });
        uint32_t m[4];
        float* vdst = reinterpret_cast<float*>(
                          &stage.vals[sslot][wg][kv_half * kMathWgThreads + wq * 32u]) + qc;
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
          const uint32_t key = quad_key(k, lane);
          const float bp =
              sc[k] * ptx::ld_shared(sm.sf_kv[kv_stage] + kv_half * kMathWgThreads +
                                     wq * 32u + key);
          m[k] = __ballot_sync(kFullMask, bp > gate1 && bp < CUDART_INF_F);
          vdst[key * 4] = bp;
        }
        if (kv_half == 1) {
          cutlass::arch::fence_view_async_shared();
          empty_kv[kv_stage].arrive();
        }
        if (lane == 0)
          stage.masks[sslot][wg][kv_half][wq] = make_uint4(m[0], m[1], m[2], m[3]);
      }
      stage_full[wg * kStageDepth + sslot].arrive();
    }
#else
    float gate_score[kWgRows];
#pragma unroll
    for (uint32_t i = 0; i < kWgRows; ++i) {
      gate_score[i] = gate_s[query_base + i];
      // Unsafe weights: no key passes (+inf gate); the finalize step sends the
      // block to the exact rescan (unsafe_rows).
      if ((volatile_load(unsafe_rows) >> (query_base + i)) & 1u)
        gate_score[i] = CUDART_INF_F;
#ifdef IDXPF_NOPASS  // timing probe: no key passes (core + staging only)
      gate_score[i] = CUDART_INF_F;
#endif
      // Compare S * scale_kv against gate / row_s (row_s is a power of two ->
      // exact).
      gate_score[i] *= 1.0f / row_s[i];
    }
    const uint32_t wg = warp_idx / 4, wq = warp_idx % 4;
#pragma unroll 1
    for (uint32_t kv_split_idx = 0; kv_split_idx < splits;
         ++kv_split_idx, ++stage_it) {
      const uint32_t sslot = stage_it % kStageDepth,
                     sph = (stage_it / kStageDepth) & 1u;
      stage_empty[wg * kStageDepth + sslot].wait(sph ^ 1);
      CUTE_TIE_DECL(kv_pipe.advance(), kv_stage, kv_phase);
      full_kv[kv_stage].wait(kv_phase);
#pragma unroll
      for (uint32_t kv_half = 0; kv_half < 2; ++kv_half) {
        const uint32_t kv_lane =
            (math_tid % kMathWgThreads) + kv_half * kMathWgThreads;
        const float scale_kv = ptx::ld_shared(sm.sf_kv[kv_stage] + kv_lane);
        CUTE_TIE_DECL(tmem_pipe.advance(kTmemStep), tmem_stage, tmem_phase);
        full_tmem[tmem_stage].wait(tmem_phase);
        ptx::tcgen05_after_thread_sync();
        if (kv_half == 1) {
          cutlass::arch::fence_view_async_shared();
          empty_kv[kv_stage].arrive();
        }
        float bp4[kWgRows];  // row scores of the slot, in units of the row scale
#if defined(IDXPF_N256) && defined(IDXPF_PIPE)
        {
          // Row-granular software pipeline: each row's TMEM load overlaps the
          // previous row's reduction (two 32-register buffers).
          const uint32_t slot_base = tmem_stage * kSlotCols + heads_col;
          float a0[kNumHeads], a1[kNumHeads];
          ptx::tmem_load_32dp32b<kNumHeads>(slot_base,
                                            reinterpret_cast<uint32_t*>(a0));
          cutlass::arch::fence_view_async_tmem_load();
          reg_fence(a0);
          ptx::tmem_load_32dp32b<kNumHeads>(slot_base + kNumHeads,
                                            reinterpret_cast<uint32_t*>(a1));
          bp4[0] = reduce_heads_relu(a0, weights[0]) * scale_kv;
          cutlass::arch::fence_view_async_tmem_load();
          reg_fence(a1);
          ptx::tmem_load_32dp32b<kNumHeads>(slot_base + 2 * kNumHeads,
                                            reinterpret_cast<uint32_t*>(a0));
          bp4[1] = reduce_heads_relu(a1, weights[1]) * scale_kv;
          cutlass::arch::fence_view_async_tmem_load();
          reg_fence(a0);
          ptx::tmem_load_32dp32b<kNumHeads>(slot_base + 3 * kNumHeads,
                                            reinterpret_cast<uint32_t*>(a1));
          bp4[2] = reduce_heads_relu(a0, weights[2]) * scale_kv;
          cutlass::arch::fence_view_async_tmem_load();
          reg_fence(a1);
          ptx::tcgen05_before_thread_sync();
          empty_tmem[tmem_stage].arrive();
          bp4[3] = reduce_heads_relu(a1, weights[3]) * scale_kv;
        }
#elif defined(IDXPF_EARLYREL2) && !defined(IDXPF_N256)
        {
          // Early release: load the whole slot (4 rows + linear terms, 144
          // registers), release it, then reduce. Rows 0, 1 take their weights
          // from registers, rows 2, 3 from shared memory (broadcast loads), so
          // the weights hold 64 registers.
          const uint32_t slot_base = tmem_stage * kSlotCols;
          float acc[kWgRows][kNumHeads];
          float lin[kWgRows][4];
          ptx::tmem_load_32dp32b<2 * kNumHeads>(slot_base + heads_col,
                                                reinterpret_cast<uint32_t*>(acc[0]));
          ptx::tmem_load_32dp32b<2 * kNumHeads>(slot_base + heads_col + 2 * kNumHeads,
                                                reinterpret_cast<uint32_t*>(acc[2]));
          ptx::tmem_load_32dp32b<16>(slot_base + lin_col,
                                     reinterpret_cast<uint32_t*>(lin));
          cutlass::arch::fence_view_async_tmem_load();
          ptx::tcgen05_before_thread_sync();
          empty_tmem[tmem_stage].arrive();
          bp4[0] = reduce_heads_with_lin(acc[0], weights[0], lin[0]) * scale_kv;
          bp4[1] = reduce_heads_with_lin(acc[1], weights[1], lin[1]) * scale_kv;
          bp4[2] = reduce_heads_with_lin(acc[2], wsm[query_base + 2], lin[2]) * scale_kv;
          bp4[3] = reduce_heads_with_lin(acc[3], wsm[query_base + 3], lin[3]) * scale_kv;
        }
#elif defined(IDXPF_EARLYREL) && !defined(IDXPF_N256)
        {
          // TIMING PROBE (wrong scores): load the whole slot (4 rows + linear
          // terms, 144 registers), release it, then reduce; rows 2, 3 reuse the
          // weights of rows 0, 1 so the weights take 64 registers.
          const uint32_t slot_base = tmem_stage * kSlotCols;
          float acc[kWgRows][kNumHeads];
          float lin[kWgRows][4];
          ptx::tmem_load_32dp32b<2 * kNumHeads>(slot_base + heads_col,
                                                reinterpret_cast<uint32_t*>(acc[0]));
          ptx::tmem_load_32dp32b<2 * kNumHeads>(slot_base + heads_col + 2 * kNumHeads,
                                                reinterpret_cast<uint32_t*>(acc[2]));
          ptx::tmem_load_32dp32b<16>(slot_base + lin_col,
                                     reinterpret_cast<uint32_t*>(lin));
          cutlass::arch::fence_view_async_tmem_load();
          ptx::tcgen05_before_thread_sync();
          empty_tmem[tmem_stage].arrive();
#pragma unroll
          for (uint32_t r = 0; r < kWgRows; ++r)
            bp4[r] = reduce_heads_with_lin(acc[r], weights[r & 1], lin[r]) * scale_kv;
        }
#else
        float accum_pair[2][kNumHeads];
#pragma unroll
        for (uint32_t pair = 0; pair < kWgRows; pair += 2) {
          const uint32_t slot_base = tmem_stage * kSlotCols;
          ptx::tmem_load_32dp32b<2 * kNumHeads>(
              slot_base + heads_col + pair * kNumHeads,
              reinterpret_cast<uint32_t*>(accum_pair));
#ifndef IDXPF_N256
          float lin_pair[2][4];
          ptx::tmem_load_32dp32b<8>(slot_base + lin_col + pair * 4,
                                    reinterpret_cast<uint32_t*>(lin_pair));
#endif
          cutlass::arch::fence_view_async_tmem_load();
          if (pair + 2 >= kWgRows) {
            ptx::tcgen05_before_thread_sync();
            empty_tmem[tmem_stage].arrive();
          }
#pragma unroll
          for (uint32_t r = 0; r < 2; ++r)
#ifdef IDXPF_N256
            bp4[pair + r] =
                reduce_heads_relu(accum_pair[r], weights[pair + r]) * scale_kv;
#else
            bp4[pair + r] = reduce_heads_with_lin(
                                accum_pair[r], weights[pair + r], lin_pair[r]) *
                            scale_kv;
#endif
        }
#endif  // IDXPF_PIPE
        // Gate test (finite scores only; range checks are the emitter's) and
        // the staged scores + ballot masks of this KV half.
        uint32_t m[kWgRows];
#pragma unroll
        for (uint32_t i = 0; i < kWgRows; ++i)
          m[i] = __ballot_sync(kFullMask, bp4[i] > gate_score[i] &&
                                              bp4[i] < CUDART_INF_F);
        stage.vals[sslot][wg][kv_half * kMathWgThreads +
                              (math_tid % kMathWgThreads)] =
            make_float4(bp4[0], bp4[1], bp4[2], bp4[3]);
        if (lane == 0)
          stage.masks[sslot][wg][kv_half][wq] =
              make_uint4(m[0], m[1], m[2], m[3]);
      }
      stage_full[wg * kStageDepth + sslot].arrive();
    }
#endif  // IDXPF_QUAD
    IDXPF_STAMP(trace_j, 4, idxpf_now());
    cutlass::arch::fence_view_async_shared();
    empty_q.arrive();
    // Emitters of this block done (their counts are in emit_counts).
    cutlass::arch::NamedBarrier(kDrainSyncThreads, kBarDrain).sync();
    // ---- finalize (selection is the separate select kernel) ----
    const uint32_t sel_vblock = volatile_load(e.vblock),
                   sel_row_base = sel_vblock * kBlockRows;
    const ClaimEntry& sel_entry = entries[k & 1];
    if (math_tid == 0) {
      bool last = true;
      if (sel_entry.parts > 1) {
        // Split block: the last part to finish finalizes it from the rows'
        // shared extents (read and zeroed for the next call).
        __threadfence();
        last = atomicAdd(split_done + sel_vblock, 1u) + 1 == sel_entry.parts;
        if (last) {
          __threadfence();
          for (uint32_t r = 0; r < kBlockRows; ++r)
            emit_counts[r] = sel_row_base + r < rows
                                 ? atomicExch(split_gpos + sel_row_base + r, 0u)
                                 : 0u;
          atomicExch(split_done + sel_vblock, 0u);
        }
      }
      sel_skip = !last;
      uint32_t recover = volatile_load(unsafe_rows) != 0, short_rows = 0;
      for (uint32_t r = 0; r < kBlockRows; ++r) {
        const bool is_short = sel_entry.ends[r] - sel_entry.starts[r] <= topk;
        short_rows |= uint32_t(is_short) << r;
        const uint32_t c = volatile_load(emit_counts[r]);
        recover |= !is_short && (c < topk || c > phase_bytes);
      }
      if (!last) recover = 0, short_rows = 0;
#if defined(IDX8_NOEMIT) || defined(IDX8_NOSEL) || defined(IDXPF_MMAONLY) || \
    defined(IDXPF_LDONLY) || defined(IDXPF_NOPASS) || defined(IDXPF_EARLYREL)
      recover = 0;
#endif
      for (uint32_t r = 0; r < kBlockRows && last; ++r)
        if (sel_row_base + r < rows)
          row_counts[sel_row_base + r] =
#ifdef IDXGATE_DIAG  // bench only: a recovered row's raw count as -2 - count
              (recover && !((short_rows >> r) & 1u))
                  ? -2 - int(volatile_load(emit_counts[r]))
                  :
#endif
              (recover || ((short_rows >> r) & 1u))
                  ? -1
                  : int(volatile_load(emit_counts[r]));
      if (recover) {
        defer_next[sel_vblock] = int(defer_head);
        defer_head = sel_vblock;
        atomicExch(&pause_req, 1u);
      }
#ifdef IDXPF_PDL
      // Counts above, the emitters' candidates (ordered before the drain
      // barrier) -> ready flag of this block for the select kernel.
      if (last) {
        __threadfence();
        atomicExch(counter + 2 + sel_vblock, 1u);
      }
#endif
      sel_recover = recover;
      sel_short = short_rows;
      unsafe_rows = 0;
    }
    cutlass::arch::NamedBarrier(kMathThreads, kBarSelect).sync();
    const uint32_t recover = sel_recover, short_rows = sel_short;
    if (!recover && short_rows) {
      for (uint32_t r = 0; r < kBlockRows; ++r)
        if (((short_rows >> r) & 1u) && sel_row_base + r < rows)
          write_all_keys(out + (uint64_t)(sel_row_base + r) * topk, topk,
                         sel_entry.ends[r] - sel_entry.starts[r], math_tid,
                         kMathThreads);
    }
    IDXPF_STAMP(trace_j, 5, idxpf_now());
    ++trace_j;
    cutlass::arch::fence_view_async_shared();
    __syncwarp();
    if (lane == 0) sel_done.arrive();
    claim_empty[k & 1].arrive();
  }
}

// -------- exact rescan of the blocks queued by the selection --------
// The rescan's first TMA loads overwrite the epoch's generic shared memory.
cutlass::arch::fence_view_async_shared();
__syncthreads();
if (warp_idx == 0) cute::TMEM::Allocator1Sm().free(0, 512);
if (defer_head != kTerm) {
  // The rescan expects the 224 / 56 register split of the math warps.
  __syncthreads();
  for (uint32_t cur = defer_head; cur != kTerm;) {
    const uint32_t vblock = cur, row_base = vblock * kBlockRows;
    if (threadIdx.x < kBlockRows) {
      const uint32_t r = row_base + threadIdx.x;
      row_bounds[0][threadIdx.x] = r < rows ? min(starts_g[r], keys) : 0u;
      row_bounds[1][threadIdx.x] =
          r < rows ? max(min(ends_g[r], keys), row_bounds[0][threadIdx.x]) : 0u;
    }
    __syncthreads();
    const uint32_t* const starts = row_bounds[0] - row_base;
    const uint32_t* const ends = row_bounds[1] - row_base;
    // No block is in flight during the rescan: use the CTA's first slot.
    const int64_t row_delta =
        slot_row_delta(kSlotsPerCta * blockIdx.x, row_base);
    const RescanBuffers block_buffers{
        rescan.retained + row_delta * kRetainedPerRow,
        rescan.retained_indices + row_delta * kRetainedPerRow};
    rescan::rescan_block(dense::Scheduler(vblock, rows, keys, starts, ends),
                         block_buffers, out, topk, tq, tk, ts, tw);
    __syncthreads();
    if (threadIdx.x == 0)
      dense::invalidate_barriers(
          *reinterpret_cast<dense::SharedStorage*>(smem_buffer));
    __syncthreads();
    // The rescan writes absolute indices for every row of the block.
    make_relative(out, topk, rows, row_base, starts_g, threadIdx.x, kNumThreads,
                  [](uint32_t) { return false; });
    cur = uint32_t(__ldcg(defer_next + vblock));
    // Order the generic mbarrier.inval above before the TMA writes of the
    // next rescan block or the next epoch.
    cutlass::arch::fence_view_async_shared();
    __syncthreads();
  }
  // The loop ran at least once and ended with a barrier.
  if (threadIdx.x == 0) {
    defer_head = kTerm;
    pause_req = 0;
  }
}  // deferred blocks
more = epoch_kind != kTerm;
__syncthreads();
