# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo BF16-Q FP8-KV global verify-decode attention (SM100/103 tcgen05 kind::f16).

Requests each verifying q_tokens <= 10 tokens, 8 query heads sharing one KV head
of 128, paged FP8 E4M3 K|V. Query rows (token * 8 + head, <= 80) sit on MMA M / TMEM
lanes, so each softmax thread owns one row: row max and sum stay thread-local.

16 warps, setmaxnreg 224 / 120 / 120 / 48 per warpgroup:
  - warps 0..3:   softmax. Q, S and P live in TMEM (P overwrites its S tile).
  - warps 4..7:   K dequant, FP8 SW128 ring -> BF16 SW128 K-major SMEM.
  - warps 8..11:  V dequant, FP8 SW128 ring -> BF16 SW128 MN-major SMEM.
  - warps 12..15: 13 TMA K, 14 TMA V, 15 MMA, 12 idle.
SMEM: 2 x 32 KB FP8 ring + 2 x 32 KB BF16 K + 2 x 32 KB BF16 V (192 KB).

One CTA per SM; each request takes consecutive CTAs in proportion to its
128-key tiles (see _split), which split them (the first tiles % CTAs take one
more); one request compiles without that split. Each CTA stages its rows'
normalized partials (FP16) and LSEs (FP32) in SMEM, and the softmax warps write
them to the workspace; a PDL-chained merge kernel, one CTA per (token, head)
row, merges its request's CTAs' partials.
K/V slots >= seq_len are zeroed before dequant, so FP8 NaN never reaches
0 * NaN.
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import (
    BFloat16,
    Boolean,
    Float8E4M3FN,
    Float16,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    Uint64,
    const_expr,
)
from cutlass._mlir import ir
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import CacheEvictionPriority, CopyG2ROp, CopyUniversalOp
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from vllm.cute_utils import _tcgen05 as tcgen05
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.host import (
    assert_not_capturing,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    e4m3x4_to_bf16x4,
    tma_load_2d,
)

# --- Constants ----------------------------------------------------------------

HEADS = 8
HEAD_DIM = 128
MAX_QT = 10
MAX_REQS = 32  # one per lane (_split)
TILE = 128
FP8_STAGES = 2  # 32 KB each (K | V)
K_STAGES = 2  # 32 KB BF16 each
V_STAGES = 2
# More SMEM (3 FP8 stages) crosses into the 228 KB carveout and was slower;
# one V stage serializes V dequant against PV at long context.
SOFTMAX_WARPS = 4
DEQUANT_WARPS = 4
IDLE_WARP = 12
TMA_K_WARP = 13
TMA_V_WARP = 14
MMA_WARP = 15
WARPS = 16
THREADS = 32 * WARPS
# setmaxnreg registers per thread for each warpgroup (softmax, K dequant, V
# dequant, TMA / MMA): 4 x 32 x (224 + 120 + 120 + 48) = 65,536.
REG_SOFTMAX = 224
REG_DEQUANT = 120
REG_TMA_MMA = 48

RESCALE = 16.0
BAR_TMEM = 1
NEG_BIG = -1e30
NEG_INF = float("-inf")
LOG2E = 1.4426950408889634
SW128_ROW = 128
HALF_BYTES = TILE * SW128_ROW  # 64 BF16 dims of a tile
# One partial row: HEAD_DIM FP16 dims, then the FP32 LSE (padded to 16 B).
# FP16 halves the workspace traffic of FP32 partials, which measured ~2 us per
# layer slower at 32K-100K. It is safe: partials are O / l before v_scale, a
# convex combination of FP8 V, so |x| <= 448 (no overflow), the merge
# accumulates in FP32, and the LSE that sets the weights stays FP32. Measured
# error matches FP32 partials; BF16 partials (3 fewer mantissa bits) had ~20%
# more.
SLOT_BYTES = 2 * HEAD_DIM + 16
SLOT_F = SLOT_BYTES // 4
LSE_F = HEAD_DIM // 2  # LSE offset in FP32 words
MERGE_WARPS = 16
# TMEM: Q as BF16 pairs [0, 64), S/P double buffer [64, 320), O [320, 448).
TMEM_Q = 0
TMEM_S = HEAD_DIM // 2
TMEM_O = TMEM_S + 2 * TILE
# KV pages hold exactly one 128-key tile (serving's page size for the FP8
# global layers): tile t is block-table entry t, loaded as one TMA box. Other
# page sizes only need unsupported() relaxed and the TMA side changed (tensor
# map box, _tma_loop); dequant and MMA are unaffected.
#   - page = n * TILE: tile t starts at row block_table[t // n] * page + (t % n) * TILE.
#   - page = TILE / n: load each tile as n boxes of `page` rows (a multiple of
#     8 for SW128) into consecutive ring rows, all on the stage's mbarrier;
#     clamp boxes past seq_len to the last valid page.


# --- Kernel -------------------------------------------------------------------


class ErgoGlobalAttnKernel:
    def __init__(self, num_ctas: int, q_tokens: int, ld_red: bool):
        assert num_ctas >= 1 and 1 <= q_tokens <= MAX_QT
        self.num_ctas = num_ctas
        self.q_tokens = q_tokens
        self.ld_red = ld_red
        self.q_rows = q_tokens * HEADS
        self.softmax_warps = (self.q_rows + 31) // 32

    @cute.jit
    def __call__(
        self,
        q,
        kv,
        block_table,
        seq_lens,
        out,
        workspace,
        scale_log2: Float32,
        v_scale: Float32,
        stream: cuda.CUstream,
    ):
        assert q.shape[1] == HEADS * HEAD_DIM
        assert kv.shape[2] == TILE and kv.shape[3] == 2 * HEAD_DIM
        kv_tmap = create_tensor_map_tiled(
            kv.iterator.toint(),
            Uint8,
            [2 * HEAD_DIM, kv.shape[0] * TILE],
            [2 * HEAD_DIM // 16],
            [HEAD_DIM, TILE],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.main_kernel(
            kv_tmap, q, block_table, seq_lens, workspace, scale_log2
        ).launch(
            grid=(self.num_ctas, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
        )
        self.merge_kernel(seq_lens, out, workspace, v_scale).launch(
            grid=(self.q_rows, seq_lens.shape[0], 1),
            block=(32 * MERGE_WARPS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def main_kernel(
        self,
        kv_tmap: cutlass.GridConstant[TensorMap],
        q,
        block_table,
        seq_lens,
        workspace,
        scale_log2: Float32,
    ):
        thread_idx, _, _ = cute.arch.thread_idx()
        cta_idx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        MULTI_REQS = seq_lens.shape[0] > 1
        if const_expr(MULTI_REQS):
            req, first_cta, num_ctas, seq_len = self._split(seq_lens, cta_idx)
        else:
            req, first_cta, num_ctas = Int32(0), Int32(0), Int32(self.num_ctas)
            seq_len = seq_lens[0]
        total_tiles = (seq_len + TILE - 1) // TILE
        cta = cta_idx - first_cta
        active = total_tiles
        if const_expr(MULTI_REQS):
            active = cutlass.min(num_ctas, total_tiles)
        # Every active CTA has at least one tile; the rest exit (an exiting CTA
        # counts as a PDL trigger).
        if cta >= active:
            nvvm.exit()

        alloc = cutlass.memory.SmemAllocator()
        # FP8 ring [tile, K | V, stage] and BF16 K / V [tile, stage], all SW128.
        tile_elems = TILE * HEAD_DIM
        ring = alloc.allocate_tensor(
            Float8E4M3FN,
            cute.make_layout((tile_elems, 2, FP8_STAGES)),
            byte_alignment=1024,
        )
        k_smem = alloc.allocate_tensor(
            BFloat16, cute.make_layout((tile_elems, K_STAGES)), byte_alignment=1024
        )
        v_smem = alloc.allocate_tensor(
            BFloat16, cute.make_layout((tile_elems, V_STAGES)), byte_alignment=1024
        )
        s_tmem_base = alloc.allocate_tensor(
            Int32, cute.make_layout(1), byte_alignment=8
        )
        fp8_k_full_mbar = alloc.allocate_array(Int64, FP8_STAGES, byte_alignment=8)
        fp8_k_empty_mbar = alloc.allocate_array(Int64, FP8_STAGES, byte_alignment=8)
        fp8_v_full_mbar = alloc.allocate_array(Int64, FP8_STAGES, byte_alignment=8)
        fp8_v_empty_mbar = alloc.allocate_array(Int64, FP8_STAGES, byte_alignment=8)
        k_full_mbar = alloc.allocate_array(Int64, K_STAGES, byte_alignment=8)
        k_empty_mbar = alloc.allocate_array(Int64, K_STAGES, byte_alignment=8)
        v_full_mbar = alloc.allocate_array(Int64, V_STAGES, byte_alignment=8)
        v_empty_mbar = alloc.allocate_array(Int64, V_STAGES, byte_alignment=8)
        s_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        p_lo_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        p_hi_full_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        o_done_mbar = alloc.allocate_array(Int64, 2, byte_alignment=8)
        q_full_mbar = alloc.allocate_array(Int64, 1, byte_alignment=8)
        o_read_mbar = alloc.allocate_array(Int64, 1, byte_alignment=8)

        softmax_threads = self.softmax_warps * 32
        # The first total_tiles % num_ctas CTAs take one extra tile, so the
        # PDL-gated last tile (on the last CTA) never waits behind an extra one.
        # With fewer tiles than CTAs, CTA i takes tile i.
        base_t = total_tiles // num_ctas
        rem_t = total_tiles % num_ctas
        first_tile = Int32(0)
        num_tiles = Int32(0)
        if cta < rem_t:
            first_tile = cta * (base_t + Int32(1))
            num_tiles = base_t + Int32(1)
        else:
            first_tile = rem_t * (base_t + Int32(1)) + (cta - rem_t) * base_t
            num_tiles = base_t

        if warp == Int32(IDLE_WARP):
            with cute.arch.elect_one():
                nvvm.prefetch(kv_tmap.get_ptr().ir_value(), tensormap=True)
        if warp == Int32(TMA_V_WARP):
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(FP8_STAGES):
                    cute.arch.mbarrier_init(fp8_k_full_mbar + s, 1)
                    cute.arch.mbarrier_init(fp8_k_empty_mbar + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(fp8_v_full_mbar + s, 1)
                    cute.arch.mbarrier_init(fp8_v_empty_mbar + s, DEQUANT_WARPS * 32)
                for s in cutlass.range_constexpr(K_STAGES):
                    cute.arch.mbarrier_init(k_full_mbar + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(k_empty_mbar + s, 1)
                for s in cutlass.range_constexpr(V_STAGES):
                    cute.arch.mbarrier_init(v_full_mbar + s, DEQUANT_WARPS * 32)
                    cute.arch.mbarrier_init(v_empty_mbar + s, 1)
                for b in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(s_full_mbar + b, 1)
                    cute.arch.mbarrier_init(p_lo_full_mbar + b, softmax_threads)
                    cute.arch.mbarrier_init(p_hi_full_mbar + b, softmax_threads)
                    cute.arch.mbarrier_init(o_done_mbar + b, 1)
                cute.arch.mbarrier_init(q_full_mbar, softmax_threads)
                cute.arch.mbarrier_init(o_read_mbar, softmax_threads)
                cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        new_from = seq_len - self.q_tokens
        tmem_bar_threads = 32 * (self.softmax_warps + 1)
        # Partials [dim | lse, row] staged in the FP8 ring: free once the last
        # PV is done, which is after TMA and dequant are finished with it.
        stage = cute.make_tensor(
            cute.recast_ptr(ring.iterator, dtype=Float32),
            cute.make_layout((SLOT_F, self.q_rows)),
        )
        # K and V each: FP8 ring full / empty, then BF16 stage full / empty.
        k_mbars = (fp8_k_full_mbar, fp8_k_empty_mbar, k_full_mbar, k_empty_mbar)
        v_mbars = (fp8_v_full_mbar, fp8_v_empty_mbar, v_full_mbar, v_empty_mbar)
        tma_args = (ring, kv_tmap, block_table, req, num_tiles, first_tile, new_from)
        dequant_args = (ring, lane, num_tiles, first_tile, seq_len)
        if warp == Int32(TMA_K_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            self._tma_loop(*tma_args, k_mbars, 0)
        elif warp == Int32(TMA_V_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            self._tma_loop(*tma_args, v_mbars, 1)
        elif warp == Int32(MMA_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            cute.arch.griddepcontrol_wait()
            tcgen05.alloc(s_tmem_base.iterator, 512)
            cute.arch.relinquish_tmem_alloc_permit()
            tcgen05.fence_before_thread_sync()
            cute.arch.barrier_arrive(
                barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads
            )
            tbase = s_tmem_base[0]
            cute.arch.mbarrier_wait(q_full_mbar, 0)
            tcgen05.fence_after_thread_sync()
            # S is double-buffered: QK of tile i + 1 runs ahead of PV of tile i.
            qk_mbars = (k_full_mbar, k_empty_mbar, s_full_mbar)
            pv_mbars = (v_full_mbar, v_empty_mbar, p_lo_full_mbar, p_hi_full_mbar)
            pv_mbars += (o_done_mbar,)
            self._issue_qk(k_smem, tbase, Int32(0), *qk_mbars)
            for i in range(num_tiles - 1):
                self._issue_qk(k_smem, tbase, i + 1, *qk_mbars)
                self._issue_pv(v_smem, tbase, i, *pv_mbars)
            self._issue_pv(v_smem, tbase, num_tiles - 1, *pv_mbars)
            # The warp that allocated TMEM frees it, once softmax has loaded O.
            cute.arch.mbarrier_wait(o_read_mbar, 0)
            tcgen05.fence_after_thread_sync()
            tcgen05.dealloc(tbase, 512)
        elif warp == Int32(IDLE_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
        elif warp >= Int32(SOFTMAX_WARPS + DEQUANT_WARPS):
            cute.arch.setmaxregister_decrease(REG_DEQUANT)
            dw = warp - Int32(SOFTMAX_WARPS + DEQUANT_WARPS)
            self._dequant_loop(*dequant_args, v_smem, dw, v_mbars, 1)
        elif warp >= Int32(SOFTMAX_WARPS):
            cute.arch.setmaxregister_decrease(REG_DEQUANT)
            dw = warp - Int32(SOFTMAX_WARPS)
            self._dequant_loop(*dequant_args, k_smem, dw, k_mbars, 0)
        elif warp >= Int32(self.softmax_warps):  # idle: q_rows fill fewer warps
            cute.arch.setmaxregister_increase(REG_SOFTMAX)
        else:
            cute.arch.setmaxregister_increase(REG_SOFTMAX)
            cute.arch.griddepcontrol_wait()
            # The merge's table entry, after the wait: the previous launch's
            # merge may still be reading the table.
            if const_expr(MULTI_REQS):  # noqa: SIM102
                if (cta == Int32(0)) & (thread_idx == Int32(0)):
                    meta = self._meta(workspace)
                    meta[0, req] = first_cta
                    meta[1, req] = num_ctas
            cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads)
            tcgen05.fence_after_thread_sync()
            softmax_mbars = (q_full_mbar, s_full_mbar, p_lo_full_mbar, p_hi_full_mbar)
            softmax_mbars += (o_done_mbar,)
            self._softmax(
                stage,
                s_tmem_base[0],
                q,
                req,
                warp,
                lane,
                num_tiles,
                first_tile,
                new_from,
                scale_log2,
                softmax_mbars,
            )
            # O is loaded: the MMA warp may free TMEM.
            tcgen05.fence_before_thread_sync()
            cute.arch.mbarrier_arrive(o_read_mbar)
            cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=softmax_threads)
            # The staged rows to this CTA's workspace block [dim | lse, row]: every
            # softmax thread stores consecutive 16 B chunks.
            words = SLOT_F * self.q_rows
            src = cute.make_tensor(
                cute.recast_ptr(ring.iterator, dtype=Float32), cute.make_layout(words)
            )
            dst = cute.make_tensor(
                cute.recast_ptr(workspace.iterator, dtype=Float32)
                + cute.assume(cta_idx * words, divby=4),
                cute.make_layout(words),
            )
            copy = cute.make_copy_atom(
                CopyUniversalOp(), Float32, num_bits_per_copy=128
            )
            for i in cutlass.range_constexpr(
                (words // 4 + softmax_threads - 1) // softmax_threads
            ):
                idx = thread_idx + i * softmax_threads
                if idx < words // 4:
                    tmp = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                    cute.copy(copy, cute.local_tile(src, (4,), (idx,)), tmp)
                    cute.copy(copy, tmp, cute.local_tile(dst, (4,), (idx,)))

        # The merge kernel waits for this whole grid anyway, but triggering at the
        # kernel start measured 0.4 us slower at 8K.
        cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _split(self, seq_lens, cta):
        """Request r takes min(tiles_r, ceil(tiles_r * slots / tiles))
        consecutive CTAs, with slots = num_ctas - reqs + 1 so that they fit.
        Returns this CTA's (request, its first CTA, its CTAs, seq_len); CTAs is
        0 for an idle CTA. Lane r takes request r, so seq_lens is one load."""
        lane = cute.arch.lane_idx()
        reqs = seq_lens.shape[0]
        seq_len = Int32(0)
        if lane < reqs:
            seq_len = seq_lens[lane]
        tiles = (seq_len + TILE - 1) // TILE
        total = cutlass.max(cute.arch.warp_reduction_sum(tiles), Int32(1))
        slots = Int32(self.num_ctas) - reqs + Int32(1)
        n = cutlass.min(tiles, (tiles * slots + total - 1) // total)
        end = n  # inclusive prefix sum over lanes
        for k in cutlass.range_constexpr(5):
            v = cute.arch.shuffle_sync_up(end, 1 << k)
            end += cutlass.select_(lane >= Int32(1 << k), v, Int32(0))
        first = end - n
        hit = cute.arch.vote_ballot_sync((cta >= first) & (cta < end))
        # The one lane that hit (lane 0 with n = 0 if none did).
        req = cutlass.max(Int32(31) - Int32(cute.arch.clz(hit)), Int32(0))
        n = cutlass.select_(hit != Int32(0), n, Int32(0))
        # Uniform registers: these stay live through every warp role.
        uniform = cute.arch.make_warp_uniform
        n = uniform(cute.arch.shuffle_sync(n, req))
        first = uniform(cute.arch.shuffle_sync(first, req))
        seq_len = uniform(cute.arch.shuffle_sync(seq_len, req))
        return uniform(req), first, n, seq_len

    @cute.jit
    def _meta(self, workspace):
        """(first CTA, CTAs) per request, after the partials."""
        return cute.make_tensor(
            cute.recast_ptr(workspace.iterator, dtype=Int32)
            + HEADS * self.num_ctas * MAX_QT * SLOT_BYTES // 4,
            cute.make_layout((2, MAX_REQS), stride=(MAX_REQS, 1)),
        )

    # --- Merge kernel: one CTA per (token, head) row ----------------------------------

    @cute.kernel
    def merge_kernel(self, seq_lens, out, workspace, v_scale: Float32):
        """Merge the row's partials of all active CTAs: warp w takes CTAs w,
        w + 16, ... (4 dims per lane, every load issued before the reduction,
        through L2 since other SMs wrote them), then warp 0 merges the 16 warp
        results through SMEM."""
        thread_idx, _, _ = cute.arch.thread_idx()
        row, req, _ = cute.arch.block_idx()
        # Not warp_idx(): its make_warp_uniform cost 3 registers and ~0.3 us here.
        warp = thread_idx >> 5
        lane = thread_idx & 31
        # Trigger first: the next kernel's prologue overlaps the whole merge
        # (its griddepcontrol_wait still waits for this grid to finish). Measured
        # 0.4-0.9 us faster per layer than triggering after the wait or at the end.
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        MULTI_REQS = seq_lens.shape[0] > 1
        if const_expr(MULTI_REQS):
            meta = self._meta(workspace)
            first_cta = meta[0, req]
            # An empty request has no CTA to write its entry.
            n = cutlass.select_(seq_lens[req] > Int32(0), meta[1, req], Int32(0))
        else:
            first_cta = Int32(0)
            n = cutlass.min(Int32(self.num_ctas), (seq_lens[0] + TILE - 1) // TILE)
        parts = cute.make_tensor(
            cute.recast_ptr(workspace.iterator, dtype=Float32),
            cute.make_layout((SLOT_F, self.q_rows, self.num_ctas)),
        )
        rows = parts[None, row, None]  # [dim | lse, cta]
        per_warp = (self.num_ctas + MERGE_WARPS - 1) // MERGE_WARPS
        vbuf = cute.make_rmem_tensor(cute.make_layout((4, per_warp)), Float32)
        vbuf.fill(0.0)
        lses = cute.make_rmem_tensor(cute.make_layout(per_warp), Float32)
        lses.fill(NEG_BIG)
        for k in cutlass.range_constexpr(per_warp):
            c = warp + Int32(MERGE_WARPS * k)
            if c < n:
                col = rows[None, first_cta + c].iterator
                lses[k] = Float32(cute.arch.load(col + LSE_F, Float32, cop="cg"))
                ptr = cute.recast_ptr(col, dtype=Float16)
                v = cute.arch.load(
                    ptr + 4 * lane, ir.VectorType.get([4], Float16.mlir_type), cop="cg"
                )
                vbuf[None, k].store(cute.TensorSSA(v, (4,), Float16).to(Float32))
        mx = lses.load().reduce(cute.ReductionOp.MAX, Float32(NEG_BIG), 0)
        acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        acc.fill(0.0)
        weight_sum = Float32(0.0)
        for k in cutlass.range_constexpr(per_warp):
            w = cute.math.exp2(lses[k] - mx, fastmath=True)
            w = cutlass.select_(warp + Int32(MERGE_WARPS * k) < n, w, Float32(0.0))
            weight_sum = weight_sum + w
            acc.store(acc.load() + vbuf[None, k].load() * w)
        # Warp results [dim | max, sum, warp] through SMEM (columns padded to
        # 16 B); warps with no CTA (n < 16) carry max NEG_BIG and weight 0.
        alloc = cutlass.memory.SmemAllocator()
        red = alloc.allocate_tensor(
            Float32, cute.make_layout((HEAD_DIM + 4, MERGE_WARPS)), byte_alignment=16
        )
        cute.local_tile(red[None, warp], (4,), (lane,)).store(acc.load())
        if lane == Int32(0):
            red[HEAD_DIM, warp] = mx
            red[HEAD_DIM + 1, warp] = weight_sum
        cute.arch.barrier()
        if warp == Int32(0):
            m = red[HEAD_DIM, lane % MERGE_WARPS]
            s = red[HEAD_DIM + 1, lane % MERGE_WARPS]
            m_all = cute.arch.warp_reduction_max(m)
            f = cutlass.select_(
                lane < MERGE_WARPS, cute.math.exp2(m - m_all, fastmath=True), Float32(0)
            )
            tot = cute.arch.warp_reduction_sum(f * s)
            res = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            res.fill(0.0)
            for wi in cutlass.range_constexpr(MERGE_WARPS):
                part = cute.local_tile(red[None, wi], (4,), (lane,)).load()
                res.store(res.load() + part * cute.arch.shuffle_sync(f, wi))
            inv = cutlass.select_(
                tot > Float32(0.0), cute.arch.rcp_approx(tot) * v_scale, Float32(0.0)
            )
            token = row // HEADS
            if const_expr(MULTI_REQS):
                token += req * Int32(self.q_tokens)
            head = row % HEADS
            dst = cute.local_tile(
                out[token, None], (4,), (head * (HEAD_DIM // 4) + lane,)
            )
            dst.store((res.load() * inv).to(BFloat16))

    # --- TMA warps (one for K, one for V) -------------------------------------

    @cute.jit
    def _tma_loop(
        self,
        ring,
        kv_tmap,
        block_table,
        req,
        num_tiles,
        first_tile,
        new_from,
        mbars,
        kv,
    ) -> None:
        full_mbar, empty_mbar = mbars[0], mbars[1]  # the FP8 ring's
        tmap_addr = kv_tmap.get_ptr().toint()
        waited = Int32(0)
        for i in range(num_tiles):
            s = i % FP8_STAGES
            tile = first_tile + i
            if waited == Int32(0) and (tile + 1) * TILE > new_from:
                cute.arch.griddepcontrol_wait()
                waited = Int32(1)
            mbar = full_mbar + s
            if i >= FP8_STAGES:
                cute.arch.mbarrier_wait(empty_mbar + s, ((i // FP8_STAGES) - 1) & 1)
            row = block_table[req, tile] * TILE
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(mbar, TILE * HEAD_DIM)
                tma_load_2d(
                    ring[None, kv, s].iterator.toint(),
                    tmap_addr,
                    Int32(kv * HEAD_DIM),
                    row,
                    mbar.toint(),
                )

    # --- Dequant warps: FP8 SW128 ring -> BF16 SW128 SMEM ---------------------

    @cute.jit
    def _dequant_loop(
        self, ring, lane, num_tiles, first_tile, seq_len, dst_smem, dw, mbars, kv
    ) -> None:
        """Warp dw converts keys 32 dw + 4 j + lane // 8 (j < 8). The 8 lanes of
        a key take one 16 B FP8 chunk each (16 dims) and write it to the two
        BF16 chunks of its 64-dim half; with the SW128 XOR (chunk ^ key % 8)
        every 8-lane phase hits 8 distinct bank groups on load and store."""
        fp8_full_mbar, fp8_empty_mbar, full_mbar, empty_mbar = mbars
        stages = K_STAGES if const_expr(kv == 0) else V_STAGES

        # Both as 16 B chunks of SW128 rows: the ring's K or V half
        # [word, chunk, key, stage] and BF16 [word, chunk, key, half, stage].
        def chunks(ptr, n):
            return cute.make_tensor(
                cute.recast_ptr(ptr, dtype=Uint32),
                cute.make_layout(
                    (4, 8, TILE, 2, n), stride=(1, 4, 32, 32 * TILE, 64 * TILE)
                ),
            )

        src = chunks(ring.iterator, FP8_STAGES)[None, None, None, kv, None]
        dst = chunks(dst_smem.iterator, stages)
        cp16 = cute.make_copy_atom(CopyUniversalOp(), Uint32, num_bits_per_copy=128)

        c8 = lane & 7  # FP8 chunk = dims [16 c8, 16 c8 + 16)
        half = c8 >> 2
        rk = (lane >> 3) ^ half  # spreads the two halves over the key % 8 XOR
        c2 = (c8 & 3) << 1  # first BF16 chunk in the half
        key0 = 32 * dw + rk
        fp8 = cute.make_rmem_tensor(cute.make_layout((4, 8)), Uint32)
        bf16 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)

        for i in range(num_tiles):
            fs = i % FP8_STAGES
            s = i % stages
            tile = first_tile + i
            cute.arch.mbarrier_wait(fp8_full_mbar + fs, (i // FP8_STAGES) & 1)
            # Load the whole share first and release the FP8 stage before
            # waiting for a free BF16 stage: TMA refills it meanwhile.
            for j in cutlass.range_constexpr(8):
                key = key0 + 4 * j  # key % 8 == rk ^ (4 if j odd)
                ch = c8 ^ rk ^ (4 * (j & 1))
                cute.copy(cp16, src[None, ch, key, fs], fp8[None, j])
            cute.arch.mbarrier_arrive(fp8_empty_mbar + fs)

            if i >= stages:
                cute.arch.mbarrier_wait(empty_mbar + s, ((i // stages) - 1) & 1)
            store = (cp16, fp8, bf16, dst[None, None, None, half, s], key0, rk, c2)
            if (tile + 1) * TILE <= seq_len:
                self._store_bf16(store, tile, seq_len, False)
            else:
                self._store_bf16(store, tile, seq_len, True)
            cute.arch.fence_view_async_shared()
            cute.arch.mbarrier_arrive(full_mbar + s)

    def _store_bf16(self, store, tile, seq_len, zero_tail: bool) -> None:
        """Widen the loaded FP8 chunks to BF16 and store them, zeroing keys
        >= seq_len on the tail tile."""
        cp16, fp8, bf16, dst, key0, rk, c2 = store
        for j in range(8):
            key = key0 + 4 * j
            rx = rk ^ (4 * (j & 1))
            valid = tile * TILE + key < seq_len
            for h in range(2):
                for k in range(2):
                    w = fp8[2 * h + k, j]
                    if zero_tail:
                        w = Uint32(cutlass.select_(valid, w, Uint32(0)))
                    bf16[2 * k], bf16[2 * k + 1] = e4m3x4_to_bf16x4(w)
                cute.copy(cp16, bf16, dst[None, (c2 + h) ^ rx, key])

    # --- MMA warp -------------------------------------------------------------

    @cute.jit
    def _issue_qk(
        self, k_smem, tbase, i, k_full_mbar, k_empty_mbar, s_full_mbar
    ) -> None:
        ks = i % K_STAGES
        b = i % 2
        cute.arch.mbarrier_wait(k_full_mbar + ks, (i // K_STAGES) & 1)
        tcgen05.fence_after_thread_sync()
        # K and V share one SMEM layout: [key, 64-dim half] SW128 rows. K is
        # read K-major here, V MN-major in PV.
        idesc = tcgen05.make_bf16_idesc(
            TILE, TILE, transpose_A=False, transpose_B=False
        )
        k_stage = Int32(k_smem[None, ks].iterator.toint())
        s_tmem = tbase + TMEM_S + b * TILE
        for h in cutlass.range_constexpr(2):
            k_desc = tcgen05.make_sdesc_128B_swizzle(0) | Uint64(
                ((k_stage + h * HALF_BYTES) >> 4) & 0x3FFF
            )
            for k in cutlass.range_constexpr(4):
                acc = Int32(1) if const_expr(h > 0 or k > 0) else Int32(0)
                tcgen05.mma_ts_f16(
                    s_tmem, tbase + TMEM_Q + 32 * h + 8 * k, k_desc + 2 * k, idesc, acc
                )
        tcgen05.commit(k_empty_mbar + ks)
        tcgen05.commit(s_full_mbar + b)

    @cute.jit
    def _issue_pv(
        self,
        v_smem,
        tbase,
        i,
        v_full_mbar,
        v_empty_mbar,
        p_lo_full_mbar,
        p_hi_full_mbar,
        o_done_mbar,
    ) -> None:
        """PV over keys [0, 64) as soon as softmax has stored them, then [64, 128)."""
        vs = i % V_STAGES
        b = i % 2
        phase_p = (i // 2) & 1
        cute.arch.mbarrier_wait(p_lo_full_mbar + b, phase_p)
        cute.arch.mbarrier_wait(v_full_mbar + vs, (i // V_STAGES) & 1)
        tcgen05.fence_after_thread_sync()
        idesc = tcgen05.make_bf16_idesc(TILE, TILE, transpose_A=False, transpose_B=True)
        v_stage = Int32(v_smem[None, vs].iterator.toint())
        # MN-major: the two 64-dim halves are HALF_BYTES apart.
        v_desc = tcgen05.make_sdesc_128B_swizzle(HALF_BYTES) | Uint64(
            (v_stage >> 4) & 0x3FFF
        )
        p_tmem = tbase + TMEM_S + b * TILE
        for k in cutlass.range_constexpr(4):
            acc = Int32(1) if const_expr(k > 0) else Int32(i > 0)
            tcgen05.mma_ts_f16(
                tbase + TMEM_O, p_tmem + 8 * k, v_desc + 128 * k, idesc, acc
            )
        cute.arch.mbarrier_wait(p_hi_full_mbar + b, phase_p)
        tcgen05.fence_after_thread_sync()
        for k in cutlass.range_constexpr(4, 8):
            tcgen05.mma_ts_f16(
                tbase + TMEM_O, p_tmem + 8 * k, v_desc + 128 * k, idesc, Int32(1)
            )
        tcgen05.commit(v_empty_mbar + vs)
        tcgen05.commit(o_done_mbar + b)

    # --- Softmax warps --------------------------------------------------------

    @cute.jit
    def _update_max(
        self, tmax, tmem_lane0, tbase, i, valid_row, neg_max, row_sum, o_done_mbar
    ):
        """Lazy online softmax: move the running max only when some row of the
        warp grows by more than 2^RESCALE (always on the first tile). Returns
        (shift to add to this tile's scores, neg_max, row_sum)."""
        delta = Float32(0.0)
        need = (tmax > Float32(RESCALE)) if i > 0 else Boolean(True)
        if not valid_row:
            need = Boolean(False)
        if cute.arch.vote_any_sync(need):
            if i == 0:
                m_new = cute.arch.fmax(tmax, Float32(NEG_BIG))
                delta = -m_new
                neg_max = delta
            else:
                m_cur = -neg_max
                m_new = cute.arch.fmax(m_cur + tmax, m_cur)
                delta = m_cur - m_new
                c_scale = cute.math.exp2(delta, fastmath=True)
                neg_max = -m_new
                row_sum = row_sum * c_scale
                # O holds tile i - 1's PV once its commit lands. Waiting only when
                # rescaling is safe: the next commit to this barrier is PV of tile
                # i + 1, which needs this tile's P, so its parity cannot alias.
                cute.arch.mbarrier_wait(o_done_mbar + ((i - 1) % 2), ((i - 1) // 2) & 1)
                tcgen05.fence_after_thread_sync()
                for c in cutlass.range_constexpr(4):
                    o_col = tbase + TMEM_O + 32 * c
                    o_vals = tcgen05.ld(tmem_lane0, o_col, "32x32b", 32)
                    tcgen05.wait_ld()
                    tcgen05.st(tmem_lane0, o_col, "32x32b", 32, o_vals * c_scale)
                tcgen05.wait_st()
        return delta, neg_max, row_sum

    def _exp_store_p(self, scores, tmem_lane0, s_col, row_sum, p_lo_full_mbar):
        """P = exp2(scores) as BF16 over S's first 64 columns; PV of keys
        [0, 64) starts once the first half is stored. `scores(k)` gives keys
        k, k + 1. Each branch inlines its own copy: the unmasked one stays a
        fused FMA -> exp2 stream with no score array."""
        p = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        p_bf16 = cute.make_rmem_tensor(cute.make_layout((32,)), BFloat16)
        sum0 = Float32(0.0)
        sum1 = Float32(0.0)
        for c in range(4):
            for g in range(4):  # 8 keys at a time keeps few FP32 values live
                for e in range(0, 8, 2):
                    x0, x1 = scores(32 * c + 8 * g + e)
                    p[e] = cute.math.exp2(x0, fastmath=True)
                    p[e + 1] = cute.math.exp2(x1, fastmath=True)
                    sum0, sum1 = cute.arch.add_packed_f32x2(
                        (sum0, sum1), (p[e], p[e + 1])
                    )
                cute.local_tile(p_bf16, (8,), (g,)).store(p.load().to(BFloat16))
            tcgen05.st(tmem_lane0, s_col + 16 * c, "32x32b", 16, p_bf16)
            if c == 1:
                tcgen05.wait_st()
                tcgen05.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(p_lo_full_mbar)
        return row_sum + (sum0 + sum1)

    @cute.jit
    def _softmax(
        self,
        parts,
        tbase,
        q,
        req,
        warp,
        lane,
        num_tiles,
        first_tile,
        new_from,
        scale_log2,
        mbars,
    ) -> None:
        q_full_mbar, s_full_mbar, p_lo_full_mbar, p_hi_full_mbar, o_done_mbar = mbars
        r = 32 * warp + lane
        tmem_lane0 = 32 * warp
        valid_row = r < Int32(self.q_rows)
        token = r // HEADS
        lse_dim = LSE_F
        quad = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)

        # This thread's Q row (token * heads + head) as BF16 pairs into
        # TMEM columns [tmem_q, tmem_q + 64) of its lane: QK's A operand.
        q_elems = self.q_rows * HEAD_DIM
        q_by_row = cute.make_tensor(
            q.iterator + cute.assume(req * q_elems, divby=q_elems),
            cute.make_layout((self.q_rows, HEAD_DIM), stride=(HEAD_DIM, 1)),
        )
        # Every Q byte is read once: skip L1.
        g2r = cute.make_copy_atom(
            CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=256,
            l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE,
        )
        frag = cute.make_rmem_tensor(cute.make_layout((HEAD_DIM,)), BFloat16)
        src = q_by_row[cutlass.min(r, Int32(self.q_rows - 1)), None]
        cute.copy(g2r, cute.flat_divide(src, (16,)), cute.flat_divide(frag, (16,)))
        words = cute.recast_tensor(frag, Float32)
        buf = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        for c in cutlass.range_constexpr(4):
            for k in cutlass.range_constexpr(16):
                buf[k] = cutlass.select_(valid_row, words[16 * c + k], Float32(0.0))
            tcgen05.st(tmem_lane0, tbase + TMEM_Q + 16 * c, "32x32b", 16, buf)
        tcgen05.wait_st()
        tcgen05.fence_before_thread_sync()
        cute.arch.mbarrier_arrive(q_full_mbar)

        neg_max = Float32(0.0)  # -(running max), log2 domain
        row_sum = Float32(0.0)
        s = cute.make_rmem_tensor(cute.make_layout((TILE,)), Float32)
        row_lim = new_from + token  # causal: last key this row sees

        for i in range(num_tiles):
            b = i % 2
            s_col = tbase + TMEM_S + b * TILE
            cute.arch.mbarrier_wait(s_full_mbar + b, (i // 2) & 1)
            tcgen05.fence_after_thread_sync()
            tile_start = (first_tile + i) * TILE

            # S row and its max behind one wait_ld: SM103 reduces in the
            # load, SM100 takes the max after the wait.
            # S row as 2 x 64 columns (a 128-column load exceeds the ptxas
            # 128-register cap) and its raw max.
            if const_expr(self.ld_red):  # SM103: the load also reduces
                v0, m0 = tcgen05.ld_red_max(tmem_lane0, s_col, 64)
                v1, m1 = tcgen05.ld_red_max(tmem_lane0, s_col + 64, 64)
                tcgen05.wait_ld()
                raw_max = cute.arch.fmax(m0, m1)
            else:
                v0 = tcgen05.ld(tmem_lane0, s_col, "32x32b", 64)
                v1 = tcgen05.ld(tmem_lane0, s_col + 64, "32x32b", 64)
                tcgen05.wait_ld()
                raw_max = Float32(NEG_INF)
                for v in (v0, v1):
                    for k in cutlass.range_constexpr(64):
                        raw_max = cute.arch.fmax(raw_max, v[k])
            vs = [v0, v1]

            if tile_start + TILE > new_from:
                # Tiles holding the new keys: causal mask, then rescale.
                tmax = Float32(NEG_INF)
                for c in cutlass.range_constexpr(4):
                    for e in cutlass.range_constexpr(0, 32, 2):
                        k = 32 * c + e
                        x0, x1 = cute.arch.fma_packed_f32x2(
                            (vs[k // 64][k % 64], vs[k // 64][k % 64 + 1]),
                            (scale_log2, scale_log2),
                            (neg_max, neg_max),
                        )
                        x0 = cutlass.select_(
                            tile_start + k <= row_lim, x0, Float32(NEG_INF)
                        )
                        x1 = cutlass.select_(
                            tile_start + k + 1 <= row_lim, x1, Float32(NEG_INF)
                        )
                        s[k] = x0
                        s[k + 1] = x1
                        tmax = cute.arch.fmax(tmax, cute.arch.fmax(x0, x1))
                delta, neg_max, row_sum = self._update_max(
                    tmax, tmem_lane0, tbase, i, valid_row, neg_max, row_sum, o_done_mbar
                )
                for k in cutlass.range_constexpr(0, TILE, 2):
                    s[k], s[k + 1] = cute.arch.add_packed_f32x2(
                        (s[k], s[k + 1]), (delta, delta)
                    )
                row_sum = self._exp_store_p(
                    lambda k: (s[k], s[k + 1]),
                    tmem_lane0,
                    s_col,
                    row_sum,
                    p_lo_full_mbar + b,
                )
            else:
                # Unmasked: rescale from the raw max first, then one pass.
                _, neg_max, row_sum = self._update_max(
                    raw_max * scale_log2 + neg_max,
                    tmem_lane0,
                    tbase,
                    i,
                    valid_row,
                    neg_max,
                    row_sum,
                    o_done_mbar,
                )

                def scaled(k, vs=vs, neg_max=neg_max):
                    v = vs[k // 64]
                    return cute.arch.fma_packed_f32x2(
                        (v[k % 64], v[k % 64 + 1]),
                        (scale_log2, scale_log2),
                        (neg_max, neg_max),
                    )

                row_sum = self._exp_store_p(
                    scaled, tmem_lane0, s_col, row_sum, p_lo_full_mbar + b
                )
            tcgen05.wait_st()
            tcgen05.fence_before_thread_sync()
            cute.arch.mbarrier_arrive(p_hi_full_mbar + b)

        # Epilogue: normalized O rows (FP16) and their log2-sum-exp into the
        # staging area; rows past q_rows are not stored.
        slot = parts[None, cutlass.min(r, Int32(self.q_rows - 1))]
        last = num_tiles - 1
        cute.arch.mbarrier_wait(o_done_mbar + last % 2, (last // 2) & 1)
        tcgen05.fence_after_thread_sync()
        inv_sum = cutlass.select_(
            row_sum > Float32(0.0), cute.arch.rcp_approx(row_sum), Float32(0.0)
        )
        # Both halves in flight before one wait: the merge waits on this.
        ovs = [
            tcgen05.ld(tmem_lane0, tbase + TMEM_O + 64 * c, "32x32b", 64)
            for c in range(2)
        ]
        tcgen05.wait_ld()
        for c in cutlass.range_constexpr(2):
            o_vals = ovs[c]
            if valid_row:
                for e in cutlass.range_constexpr(16):
                    quad[0], quad[1] = cute.arch.mul_packed_f32x2(
                        (o_vals[4 * e], o_vals[4 * e + 1]), (inv_sum, inv_sum)
                    )
                    quad[2], quad[3] = cute.arch.mul_packed_f32x2(
                        (o_vals[4 * e + 2], o_vals[4 * e + 3]), (inv_sum, inv_sum)
                    )
                    vals = cute.make_tensor(
                        cute.recast_ptr(slot.iterator, dtype=Float16),
                        cute.make_layout(HEAD_DIM),
                    )
                    cute.local_tile(vals, (4,), (16 * c + e,)).store(
                        quad.load().to(Float16)
                    )
        if valid_row:
            slot[lse_dim] = cutlass.select_(
                row_sum > Float32(0.0),
                cute.math.log2(row_sum, fastmath=True) - neg_max,
                Float32(NEG_BIG),
            )


# --- Public API ---------------------------------------------------------------


@cache
def _sm_count(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@cache
def _workspace(device: int, num_ctas: int) -> torch.Tensor:
    """FP16 partials and FP32 LSEs [row, cta], sized for MAX_QT tokens. Shared
    by all launches on the device, which therefore must not run concurrently
    (the decode graph runs its global layers one after another on one stream)."""
    nbytes = HEADS * num_ctas * MAX_QT * SLOT_BYTES + 2 * MAX_REQS * 4
    return torch.zeros(nbytes, dtype=torch.uint8, device=device)


def unsupported(kv_cache: torch.Tensor, q_tokens: int, heads: int) -> str | None:
    if not 1 <= q_tokens <= MAX_QT:
        return f"q_tokens={q_tokens} outside 1..{MAX_QT}"
    if heads != HEADS:
        return f"{heads} query heads per KV head, kernel needs {HEADS}"
    if kv_cache.dim() != 4 or kv_cache.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return f"kv_cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    pages, hkv, page_slots, row = kv_cache.shape
    stride = kv_cache.stride()
    if not (
        hkv == 1
        and row == 2 * HEAD_DIM
        and page_slots == TILE
        and (pages <= 1 or stride[0] == page_slots * row)
        and stride[2:] == (row, 1)
        and kv_cache.data_ptr() % 32 == 0
    ):
        return f"kv_cache layout {tuple(kv_cache.shape)} {stride}"
    return None


def compile_global_attn(q_tokens: int, reqs: int, num_ctas: int | None = None):
    """num_ctas: one per SM by default (a single wave)."""
    device = torch.accelerator.current_device_index()
    return _compile(q_tokens, reqs, num_ctas or _sm_count(device), device)


@cache
def _compile(q_tokens: int, reqs: int, num_ctas: int, device: int):
    """One variant per request count (static shapes): a CUDA graph's count is
    fixed, and one request then compiles without the cross-request split."""
    assert_not_capturing("Ergo global attention")
    width = HEADS * HEAD_DIM
    rows = make_fake_tensor(
        BFloat16, (reqs * q_tokens, width), (width, 1), assumed_align=32
    )
    row_bytes = 2 * HEAD_DIM
    kv = make_fake_tensor(
        Uint8,
        (cute.sym_int32(), 1, TILE, row_bytes),
        (TILE * row_bytes, TILE * row_bytes, row_bytes, 1),
        assumed_align=32,
    )
    _workspace(device, num_ctas)
    ld_red = torch.cuda.get_device_capability() >= (10, 3)
    return cute.compile(
        ErgoGlobalAttnKernel(num_ctas, q_tokens, ld_red),
        rows,
        kv,
        make_fake_tensor(Int32, (reqs, cute.sym_int32()), (cute.sym_int64(), 1)),
        make_fake_tensor(Int32, (reqs,), (cute.sym_int64(),)),
        rows,
        make_fake_tensor(Uint8, (cute.sym_int32(),), (1,), assumed_align=16),
        Float32(1.0),
        Float32(1.0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --ptxas-options=-O2",
    )


def ergo_global_attn(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    k_scale: float,
    v_scale: float,
    num_ctas: int | None = None,
) -> torch.Tensor:
    """Reqs = seq_lens.shape[0] requests of q_tokens = q.shape[0] / reqs tokens
    each: q and out [reqs * q_tokens, heads * head_dim] BF16 contiguous (q
    32B-aligned), kv_cache [pages, 1, 128, 2 * head_dim] FP8 (tightly packed
    across pages), block_table [reqs, pages] int32, seq_lens [reqs] int32
    (reqs <= MAX_REQS). Launches on one device share a workspace (allocated by
    compile_global_attn) and must not run concurrently. Under PDL, seq_lens,
    block_table, and historical KV (< seq_len - q_tokens) must be stable before
    launch; q and the final q_tokens KV rows are gated by griddepcontrol_wait."""
    num_ctas = num_ctas or _sm_count(q.device.index)
    reqs = seq_lens.shape[0]
    assert 1 <= reqs <= min(MAX_REQS, num_ctas) and q.shape[0] % reqs == 0
    kernel = _compile(q.shape[0] // reqs, reqs, num_ctas, q.device.index)
    kernel(
        q,
        kv_cache.view(torch.uint8),
        block_table,
        seq_lens,
        out,
        _workspace(q.device.index, num_ctas),
        scale * k_scale * LOG2E,
        v_scale,
    )
    return out
