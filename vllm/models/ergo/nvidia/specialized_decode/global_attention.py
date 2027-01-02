# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo BF16-Q FP8-KV global verify-decode attention (SM100/103 tcgen05 kind::f16).

Requests each verifying q_tokens <= 10 tokens, 8 query heads sharing one KV head
of 128, paged FP8 E4M3 K|V. Query rows (token * 8 + head, <= 80) sit on MMA M / TMEM
lanes, so each softmax thread owns one row: row max and sum stay thread-local.

16 warps, setmaxnreg 248 / 104 / 104 / 56 per warpgroup:
  - warps 0..3:   softmax. Q, S and P live in TMEM (P overwrites its S tile).
  - warps 4..7:   K dequant, FP8 SW128 ring -> BF16 SW128 K-major SMEM.
  - warps 8..11:  V dequant, FP8 SW128 ring -> BF16 SW128 MN-major SMEM.
  - warps 12..15: 13 TMA K, 14 TMA V, 15 MMA, 12 idle.
SMEM: 2 x 32 KB FP8 ring + 2 x 32 KB BF16 K + 2 x 32 KB BF16 V (192 KB).
Multi-request CTAs also stage up to 80 partial rows (272 B each).

One CTA per SM, one launch for any number of requests. A plan kernel, run once
per multi-request step for all layers, splits all requests' 128-key tiles in
order over the CTAs, weighing each nonempty request as its tiles plus a fixed
cost, so a CTA runs a sequence of segments, one per request it touches. Each
segment's softmax warps write its rows' normalized partials (FP16) and LSEs
(FP32) to the workspace; a PDL-chained merge kernel merges each request's
partials, with more CTAs for requests spread over more CTAs.
K/V slots >= seq_len are zeroed before dequant, so FP8 NaN never reaches
0 * NaN.
"""

from collections.abc import Callable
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
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.nvgpu import CacheEvictionPriority, CopyG2ROp, CopyUniversalOp
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op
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
from vllm.utils.platform_utils import num_compute_units

# --- Constants ----------------------------------------------------------------

HEADS = 8
HEAD_DIM = 128
MAX_QT = 10
TILE = 128
FP8_STAGES = 2  # 32 KB each (K | V)
K_STAGES = 2  # 32 KB BF16 each
V_STAGES = 2
# More SMEM (3 FP8 stages) crosses into the 228 KB carveout;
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
# dequant, TMA / MMA): 4 x 32 x (248 + 104 + 104 + 56) = 65,536.
REG_SOFTMAX = 248
REG_DEQUANT = 104
REG_TMA_MMA = 56

RESCALE = 16.0
BAR_TMEM = 1
NEG_BIG = -1e30
NEG_INF = float("-inf")
LOG2E = 1.4426950408889634
SW128_ROW = 128
HALF_BYTES = TILE * SW128_ROW  # 64 BF16 dims of a tile
# Each row stores 16-bit partials and an FP32 LSE padded to 16 bytes.
SLOT_BYTES = 2 * HEAD_DIM + 16
SLOT_F = SLOT_BYTES // 4
LSE_F = HEAD_DIM // 2  # LSE offset in FP32 words
MERGE_WARPS = 16
# A request with n partials takes max(n, MERGE_UNITS) merge CTAs, so that a CTA
# merges at most one row per warp.
MERGE_UNITS = MAX_QT * HEADS // MERGE_WARPS
# A segment's fixed cost (Q load, masked tail tile, O drain, partial store) in
# tiles of streaming time: the plan weighs each nonempty request as its tiles +
# SEG_TILES.
SEG_TILES = 3
# Plan row fields: a CTA's (request, tile, tile count, unused), a merge unit's
# (request, unit, partials, first slot).
PLAN_COLS = 4
# TMEM: Q as BF16 pairs [0, 64), S/P double buffer [64, 320), O [320, 448).
TMEM_Q = 0
TMEM_S = HEAD_DIM // 2
TMEM_O = TMEM_S + 2 * TILE
# A 128-key tile is TILE / page_slots KV pages, each loaded as one TMA box into
# consecutive ring rows. Pages longer than a tile aren't supported.


# --- Kernel -------------------------------------------------------------------


@dsl_user_op
def _fence_smem_reads(*, loc=None, ip=None):
    """Finish this thread's shared memory loads before TMA may overwrite them."""
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;",
        "~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


def _first_tile(seq_len, window: int, q_tokens: int):
    """The first tile any of the request's query tokens sees."""
    if window == 0:
        return Int32(0)
    return cutlass.max(Int32(0), seq_len - Int32(q_tokens + window - 1)) // Int32(TILE)


def _req_tiles(seq_len, window: int, q_tokens: int):
    """Tiles of a request's keys, from `_first_tile` on."""
    end = cute.ceil_div(seq_len, TILE)
    if window == 0:
        return end
    return end - _first_tile(seq_len, window, q_tokens)


class _SplitKvAttnBase:
    """Persistent split-KV decode attention on tcgen05, one CTA per SM."""

    tmem_q = TMEM_Q  # `_load_q` also serves the one-pass sliding-window kernel.
    # Before v_scale, FP8 values are bounded by 448.
    partial_dtype = Float16

    def __init__(
        self,
        num_ctas: int,
        q_tokens: int,
        ld_red: bool,
        single_req: bool,
        page_slots: int = TILE,
        *,
        window: int = 0,
        k_stages: int = K_STAGES,
        v_stages: int = V_STAGES,
    ):
        """window: keys each token sees, 0 for all."""
        assert 1 <= q_tokens <= MAX_QT
        assert num_ctas >= MERGE_UNITS  # the single-request merge grid is num_ctas
        assert supported_page_slots(page_slots)
        self.num_ctas = num_ctas
        self.q_tokens = q_tokens
        self.ld_red = ld_red
        self.single_req = single_req
        self.page_slots = page_slots
        self.pages_per_tile = TILE // page_slots
        self.window = window
        self.k_stages = k_stages
        self.v_stages = v_stages
        self.q_rows = q_tokens * HEADS
        # Partial loads per merge warp, all issued at once (see merge_kernel),
        # over partial counts n; unit 0 has the most rows, so the fewest warps
        # per row.
        self.merge_loads = max(
            cute.ceil_div(
                n, MERGE_WARPS // cute.ceil_div(self.q_rows, max(n, MERGE_UNITS))
            )
            for n in range(num_ctas + 1)
        )
        self.softmax_warps = cute.ceil_div(self.q_rows, 32)

    def _mask_key(self, score, key, row_from, row_lim):
        visible = key <= row_lim
        if self.window > 0:
            visible = visible & (key >= row_from)
        return cutlass.select_(visible, score, Float32(NEG_INF))

    @cute.jit
    def _segment_end(self, start, tile, seq_len, num_tiles):
        # Pipeline phases use CTA-local indices across request boundaries.
        if const_expr(self.single_req):
            return num_tiles
        else:
            tiles = _req_tiles(seq_len, self.window, self.q_tokens)
            return cutlass.min(num_tiles, start + tiles - tile)

    @cute.jit
    def _next_request(self, seq_lens, req, end, num_tiles):
        # If work remains, the CTA interval guarantees a nonempty successor.
        if const_expr(not self.single_req):  # noqa: SIM102
            if end < num_tiles:
                req += 1
                while seq_lens[req] == Int32(0):
                    req += 1
        return req

    @cute.jit
    def _issue_qk(
        self, k_smem, tbase, i, k_full_mbar, k_empty_mbar, s_full_mbar
    ) -> None:
        ks = i % self.k_stages
        b = i % 2
        cute.arch.mbarrier_wait(k_full_mbar + ks, (i // self.k_stages) & 1)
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
        starts,
        v_full_mbar,
        v_empty_mbar,
        p_lo_full_mbar,
        p_hi_full_mbar,
        o_done_mbar,
    ) -> None:
        """PV over keys [0, 64) as soon as softmax has stored them, then [64, 128).
        A segment's first PV overwrites O, once softmax has read the last one."""
        vs = i % self.v_stages
        b = i % 2
        phase_p = (i // 2) & 1
        cute.arch.mbarrier_wait(p_lo_full_mbar + b, phase_p)
        cute.arch.mbarrier_wait(v_full_mbar + vs, (i // self.v_stages) & 1)
        tcgen05.fence_after_thread_sync()
        idesc = tcgen05.make_bf16_idesc(TILE, TILE, transpose_A=False, transpose_B=True)
        v_stage = Int32(v_smem[None, vs].iterator.toint())
        # MN-major: the two 64-dim halves are HALF_BYTES apart.
        v_desc = tcgen05.make_sdesc_128B_swizzle(HALF_BYTES) | Uint64(
            (v_stage >> 4) & 0x3FFF
        )
        p_tmem = tbase + TMEM_S + b * TILE
        for k in cutlass.range_constexpr(4):
            acc = Int32(1) if const_expr(k > 0) else Int32(not starts)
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
        # Observe the previous phase even when no row needed rescaling.
        if i >= 2:
            cute.arch.mbarrier_wait(o_done_mbar + b, phase_p ^ 1)
        tcgen05.commit(o_done_mbar + b)

    @cute.jit
    def _softmax(self, stage, workspace, tbase, q, warp, lane, walk, scale_log2, mbars):
        """Per segment: load the request's Q, online softmax over its tiles, then
        the segment's partial to slot request + CTA."""
        seq_lens, num_tiles, req0, tile0, cta_idx = walk
        q_full_mbar, s_full_mbar, p_lo_full_mbar, p_hi_full_mbar = mbars[:4]
        o_done_mbar, o_read_mbar = mbars[4], mbars[5]
        r = 32 * warp + lane
        tmem_lane0 = 32 * warp
        valid_row = r < Int32(self.q_rows)
        token = r // HEADS
        s = cute.make_rmem_tensor(cute.make_layout((TILE,)), Float32)
        req, tile = req0, tile0
        start = Int32(0)
        while start < num_tiles:
            seq_len = seq_lens[req]
            end = self._segment_end(start, tile, seq_len, num_tiles)
            self._load_q(q, req, tbase, tmem_lane0, r, valid_row, q_full_mbar)
            first_tile = _first_tile(seq_len, self.window, self.q_tokens)
            neg_max = Float32(-NEG_BIG)
            row_sum = Float32(0.0)
            new_from = seq_len - Int32(self.q_tokens)
            row_lim = new_from + token
            # The window's first key for the request's last token and for this row.
            all_from = seq_len - Int32(self.window)
            row_from = row_lim - Int32(self.window - 1)
            for i in cutlass.range(start, end, unroll=1):
                starts = i == start
                b = i % 2
                s_col = tbase + TMEM_S + b * TILE
                cute.arch.mbarrier_wait(s_full_mbar + b, (i // 2) & 1)
                tcgen05.fence_after_thread_sync()
                tile_start = (first_tile + tile + i - start) * TILE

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

                needs_mask = tile_start + TILE > new_from
                if const_expr(self.window > 0):
                    needs_mask = needs_mask | (tile_start < all_from)
                if needs_mask:
                    tmax = Float32(NEG_INF)
                    for c in cutlass.range_constexpr(4):
                        for e in cutlass.range_constexpr(0, 32, 2):
                            k = 32 * c + e
                            x0, x1 = cute.arch.mul_packed_f32x2(
                                (vs[k // 64][k % 64], vs[k // 64][k % 64 + 1]),
                                (scale_log2, scale_log2),
                            )
                            k0 = tile_start + k
                            k1 = k0 + Int32(1)
                            x0 = self._mask_key(x0, k0, row_from, row_lim)
                            x1 = self._mask_key(x1, k1, row_from, row_lim)
                            s[k] = x0
                            s[k + 1] = x1
                            tmax = cute.arch.fmax(tmax, cute.arch.fmax(x0, x1))
                    neg_max, row_sum = self._update_max(
                        tmax,
                        tmem_lane0,
                        tbase,
                        i,
                        starts,
                        valid_row,
                        neg_max,
                        row_sum,
                        o_done_mbar,
                    )
                    for k in cutlass.range_constexpr(0, TILE, 2):
                        s[k], s[k + 1] = cute.arch.add_packed_f32x2(
                            (s[k], s[k + 1]), (neg_max, neg_max)
                        )
                    row_sum = self._exp_store_p(
                        lambda k: (s[k], s[k + 1]),
                        tmem_lane0,
                        s_col,
                        row_sum,
                        p_lo_full_mbar + b,
                    )
                else:
                    neg_max, row_sum = self._update_max(
                        raw_max * scale_log2,
                        tmem_lane0,
                        tbase,
                        i,
                        starts,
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
            self._epilogue(
                stage[None, cutlass.min(r, Int32(self.q_rows - 1))],
                tmem_lane0,
                tbase,
                valid_row,
                end - 1,
                row_sum,
                neg_max,
                o_done_mbar,
                o_read_mbar,
            )

            # Slot req + cta_idx increases at every segment boundary.
            self._store_stage(stage, workspace, req + cta_idx, r)
            req = self._next_request(seq_lens, req, end, num_tiles)
            start, tile = end, Int32(0)

    @cute.jit
    def _load_q(self, q, req, tbase, tmem_lane0, r, valid_row, q_full_mbar):
        """This thread's Q row (token * heads + head) of request req as BF16
        pairs into TMEM columns [tmem_q, tmem_q + 64) of its lane: QK's A
        operand."""
        token_stride = cute.assume(q.layout.stride[0], divby=16)
        q_by_head = cute.make_tensor(
            q.iterator
            + cute.assume(req * Int32(self.q_tokens) * token_stride, divby=16),
            cute.make_layout(
                (self.q_tokens, HEADS, HEAD_DIM), stride=(token_stride, HEAD_DIM, 1)
            ),
        )
        g2r = cute.make_copy_atom(
            CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=256,
            l1c_evict_priority=CacheEvictionPriority.NO_ALLOCATE,
        )
        frag = cute.make_rmem_tensor(cute.make_layout((HEAD_DIM,)), BFloat16)
        rc = cutlass.min(r, Int32(self.q_rows - 1))
        src = q_by_head[rc // HEADS, rc % HEADS, None]
        cute.copy(g2r, cute.flat_divide(src, (16,)), cute.flat_divide(frag, (16,)))
        words = cute.recast_tensor(frag, Float32)
        buf = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
        for c in cutlass.range_constexpr(4):
            for k in cutlass.range_constexpr(16):
                buf[k] = cutlass.select_(valid_row, words[16 * c + k], Float32(0.0))
            tcgen05.st(tmem_lane0, tbase + self.tmem_q + 16 * c, "32x32b", 16, buf)
        tcgen05.wait_st()
        tcgen05.fence_before_thread_sync()
        cute.arch.mbarrier_arrive(q_full_mbar)

    @cute.jit
    def _update_max(
        self,
        tmax,
        tmem_lane0,
        tbase,
        i,
        starts,
        valid_row,
        neg_max,
        row_sum,
        o_done_mbar,
    ):
        """Lazy online softmax: move the running max only when some row of the
        warp grows by more than 2^RESCALE (always on the first tile)."""
        m_cur = -neg_max
        need = (tmax > m_cur + Float32(RESCALE)) if not starts else Boolean(True)
        if not valid_row:
            need = Boolean(False)
        if cute.arch.vote_any_sync(need):
            if starts:
                m_new = cute.arch.fmax(tmax, Float32(NEG_BIG))
                neg_max = -m_new
            else:
                m_new = cute.arch.fmax(tmax, m_cur)
                c_scale = cute.math.exp2(m_cur - m_new, fastmath=True)
                neg_max = -m_new
                row_sum = row_sum * c_scale
                cute.arch.mbarrier_wait(o_done_mbar + ((i - 1) % 2), ((i - 1) // 2) & 1)
                tcgen05.fence_after_thread_sync()
                for c in cutlass.range_constexpr(4):
                    o_col = tbase + TMEM_O + 32 * c
                    o_vals = tcgen05.ld(tmem_lane0, o_col, "32x32b", 32)
                    tcgen05.wait_ld()
                    tcgen05.st(tmem_lane0, o_col, "32x32b", 32, o_vals * c_scale)
                tcgen05.wait_st()
        return neg_max, row_sum

    def _exp_store_p(self, scores, tmem_lane0, s_col, row_sum, p_lo_full_mbar):
        p = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        p_bf16 = cute.make_rmem_tensor(cute.make_layout((32,)), BFloat16)
        sum0 = Float32(0.0)
        sum1 = Float32(0.0)
        for c in range(4):
            for g in range(4):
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
    def _epilogue(
        self,
        slot,
        tmem_lane0,
        tbase,
        valid_row,
        last,
        row_sum,
        neg_max,
        o_done_mbar,
        o_read_mbar,
    ):
        quad = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        cute.arch.mbarrier_wait(o_done_mbar + last % 2, (last // 2) & 1)
        tcgen05.fence_after_thread_sync()
        inv_sum = cutlass.select_(
            row_sum > Float32(0.0), cute.arch.rcp_approx(row_sum), Float32(0.0)
        )
        ovs = [
            tcgen05.ld(tmem_lane0, tbase + TMEM_O + 64 * c, "32x32b", 64)
            for c in range(2)
        ]
        tcgen05.wait_ld()
        tcgen05.fence_before_thread_sync()
        cute.arch.mbarrier_arrive(o_read_mbar)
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
                        cute.recast_ptr(slot.iterator, dtype=self.partial_dtype),
                        cute.make_layout(HEAD_DIM),
                    )
                    cute.local_tile(vals, (4,), (16 * c + e,)).store(
                        quad.load().to(self.partial_dtype)
                    )
        if valid_row:
            slot[LSE_F] = cutlass.select_(
                row_sum > Float32(0.0),
                cute.math.log2(row_sum, fastmath=True) - neg_max,
                Float32(NEG_BIG),
            )

    @cute.jit
    def _store_stage(self, stage, workspace, slot, thread):
        softmax_threads = self.softmax_warps * 32
        cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=softmax_threads)
        words = SLOT_F * self.q_rows
        src = cute.make_tensor(
            cute.recast_ptr(stage.iterator, dtype=Float32), cute.make_layout(words)
        )
        dst = cute.make_tensor(
            cute.recast_ptr(workspace.iterator, dtype=Float32)
            + cute.assume(slot * words, divby=4),
            cute.make_layout(words),
        )
        copy = cute.make_copy_atom(CopyUniversalOp(), Float32, num_bits_per_copy=128)
        for i in cutlass.range_constexpr(cute.ceil_div(words // 4, softmax_threads)):
            idx = thread + i * softmax_threads
            if idx < words // 4:
                tmp = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                cute.copy(copy, cute.local_tile(src, (4,), (idx,)), tmp)
                cute.copy(copy, tmp, cute.local_tile(dst, (4,), (idx,)))

    @cute.kernel
    def merge_kernel(self, seq_lens, out, workspace, plan, v_scale: Float32):
        thread_idx, _, _ = cute.arch.thread_idx()
        idx, _, _ = cute.arch.block_idx()
        warp = thread_idx >> 5
        lane = thread_idx & 31
        cute.arch.griddepcontrol_launch_dependents()
        if const_expr(self.single_req):
            req, k, first = Int32(0), idx, Int32(0)
            n = cutlass.min(
                Int32(self.num_ctas),
                _req_tiles(seq_lens[0], self.window, self.q_tokens),
            )
        else:
            req, k, n, first = (plan[self.num_ctas + idx, c] for c in range(4))
        units = cutlass.max(n, Int32(MERGE_UNITS))
        if (req < Int32(0)) | (k >= units) | (k >= Int32(self.q_rows)):
            nvvm.exit()
        rows = cute.ceil_div(Int32(self.q_rows) - k, units)
        groups = Int32(MERGE_WARPS) // rows
        i = warp // groups
        g = warp - i * groups
        row = k + cutlass.min(i, rows - 1) * units
        n = cutlass.select_(i < rows, n, Int32(0))
        reqs = seq_lens.shape[0]
        num_slots = reqs + Int32(self.num_ctas - 1)
        parts = cute.make_tensor(
            cute.recast_ptr(workspace.iterator, dtype=Float32),
            cute.make_layout((SLOT_F, self.q_rows, num_slots)),
        )[None, row, None]
        loads = self.merge_loads
        vbuf = cute.make_rmem_tensor(cute.make_layout((4, loads)), Float32)
        vbuf.fill(0.0)
        lses = cute.make_rmem_tensor(cute.make_layout(loads), Float32)
        lses.fill(NEG_BIG)
        cute.arch.griddepcontrol_wait()
        for t in cutlass.range_constexpr(loads):
            if g + groups * t < n:
                col = parts[None, first + g + groups * t].iterator
                lses[t] = Float32(cute.arch.load(col + LSE_F, Float32, cop="cg"))
                v = cute.arch.load(
                    cute.recast_ptr(col, dtype=self.partial_dtype) + 4 * lane,
                    ir.VectorType.get([4], self.partial_dtype.mlir_type),
                    cop="cg",
                )
                vbuf[None, t].store(
                    cute.TensorSSA(v, (4,), self.partial_dtype).to(Float32)
                )
        mx = lses.load().reduce(cute.ReductionOp.MAX, Float32(NEG_BIG), 0)
        acc = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        acc.fill(0.0)
        weight_sum = Float32(0.0)
        for t in cutlass.range_constexpr(loads):
            w = cute.math.exp2(lses[t] - mx, fastmath=True)
            w = cutlass.select_(g + groups * t < n, w, Float32(0.0))
            weight_sum = weight_sum + w
            acc.store(acc.load() + vbuf[None, t].load() * w)
        alloc = cutlass.memory.SmemAllocator()
        red = alloc.allocate_tensor(
            Float32, cute.make_layout((HEAD_DIM + 4, MERGE_WARPS)), byte_alignment=16
        )
        cute.local_tile(red[None, warp], (4,), (lane,)).store(acc.load())
        if lane == Int32(0):
            red[HEAD_DIM, warp] = mx
            red[HEAD_DIM + 1, warp] = weight_sum
        cute.arch.barrier()
        if (g == Int32(0)) & (i < rows):
            last = warp + groups - 1
            m = red[HEAD_DIM, cutlass.min(warp + lane, last)]
            s = red[HEAD_DIM + 1, cutlass.min(warp + lane, last)]
            m_all = cute.arch.warp_reduction_max(m)
            f = cutlass.select_(
                lane < groups, cute.math.exp2(m - m_all, fastmath=True), Float32(0)
            )
            total = cute.arch.warp_reduction_sum(f * s)
            res = cute.make_rmem_tensor(cute.make_layout(4), Float32)
            res.fill(0.0)
            for gi in cutlass.range(groups, unroll=4):
                part = cute.local_tile(red[None, warp + gi], (4,), (lane,)).load()
                res.store(res.load() + part * cute.arch.shuffle_sync(f, gi))
            inv = cutlass.select_(
                total > Float32(0.0),
                cute.arch.rcp_approx(total) * v_scale,
                Float32(0.0),
            )
            token = req * Int32(self.q_tokens) + row // HEADS
            quad = row % HEADS * (HEAD_DIM // 4) + lane
            cute.local_tile(out[token, None], (4,), (quad,)).store(
                (res.load() * inv).to(BFloat16)
            )


class ErgoGlobalAttnKernel(_SplitKvAttnBase):
    @cute.jit
    def __call__(
        self,
        q,
        kv,
        block_table,
        seq_lens,
        out,
        workspace,
        plan,
        scale_log2: Float32,
        v_scale: Float32,
        stream: cuda.CUstream,
    ):
        assert q.shape[1] == HEADS * HEAD_DIM
        assert (
            kv.shape[1] == 1
            and kv.shape[2] == self.page_slots
            and kv.shape[3] == 2 * HEAD_DIM
        )
        page_rows = Int32(kv.layout.stride[0] // (2 * HEAD_DIM))
        tma_rows = (kv.shape[0] - Int32(1)) * page_rows + Int32(self.page_slots)
        kv_tmap = create_tensor_map_tiled(
            kv.iterator.toint(),
            Uint8,
            [2 * HEAD_DIM, tma_rows],
            [2 * HEAD_DIM // 16],
            [HEAD_DIM, self.page_slots],
            swizzle=TensorMapSwizzle.s128b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.main_kernel(
            kv_tmap,
            page_rows,
            q,
            block_table,
            seq_lens,
            workspace,
            plan,
            scale_log2,
        ).launch(
            grid=(self.num_ctas, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
            min_blocks_per_mp=1,
        )
        grid = self.num_ctas
        if const_expr(not self.single_req):  # see plan_rows
            grid = MERGE_UNITS * seq_lens.shape[0] + self.num_ctas - 1
        self.merge_kernel(seq_lens, out, workspace, plan, v_scale).launch(
            grid=(grid, 1, 1),
            block=(32 * MERGE_WARPS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def main_kernel(
        self,
        kv_tmap: cutlass.GridConstant[TensorMap],
        page_rows: Int32,
        q,
        block_table,
        seq_lens,
        workspace,
        plan,
        scale_log2: Float32,
    ):
        cta_idx, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()

        if const_expr(self.single_req):
            # Even split: base tiles per CTA, the first `extra` CTAs one more.
            total = cute.ceil_div(seq_lens[0], TILE)
            base, extra = total // Int32(self.num_ctas), total % Int32(self.num_ctas)
            req0, tile0 = Int32(0), cta_idx * base + cutlass.min(cta_idx, extra)
            num_tiles = base + Int32(cta_idx < extra)
        else:
            # Read before the PDL wait: the launch after the plan kernel is not
            # PDL, so its writes are visible to everything after.
            req0, tile0, num_tiles = (plan[cta_idx, k] for k in range(3))
        # CTAs without a tile exit (an exiting CTA counts as a PDL trigger).
        if num_tiles == Int32(0):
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

        layout = cute.make_layout((SLOT_F, self.q_rows))
        if const_expr(self.single_req):
            stage = cute.make_tensor(
                cute.recast_ptr(ring.iterator, dtype=Float32), layout
            )
        else:
            # The ring can already hold the next request during the epilogue.
            stage = alloc.allocate_tensor(Float32, layout, byte_alignment=16)
        softmax_threads = self.softmax_warps * 32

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

        tmem_bar_threads = 32 * (self.softmax_warps + 1)
        # K and V each: FP8 ring full / empty, then BF16 stage full / empty.
        k_mbars = (fp8_k_full_mbar, fp8_k_empty_mbar, k_full_mbar, k_empty_mbar)
        v_mbars = (fp8_v_full_mbar, fp8_v_empty_mbar, v_full_mbar, v_empty_mbar)
        walk = (seq_lens, num_tiles, req0, tile0)
        tma_args = (ring, kv_tmap, page_rows, block_table, *walk)
        dequant_args = (ring, lane, *walk)
        if warp == Int32(TMA_K_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            self._tma_loop(*tma_args, k_mbars, 0)
        elif warp == Int32(TMA_V_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            self._tma_loop(*tma_args, v_mbars, 1)
        elif warp == Int32(MMA_WARP):
            cute.arch.setmaxregister_decrease(REG_TMA_MMA)
            cute.arch.griddepcontrol_wait()
            tcgen05.alloc(s_tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
            tcgen05.fence_before_thread_sync()
            cute.arch.barrier_arrive(
                barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads
            )
            tbase = s_tmem_base[0]
            # S is double-buffered: QK of tile i + 1 runs ahead of PV of tile i
            # within a segment. At a boundary the segment's last PV goes first:
            # softmax reads that O before it loads the next request's Q.
            qk_mbars = (k_full_mbar, k_empty_mbar, s_full_mbar)
            pv_mbars = (v_full_mbar, v_empty_mbar, p_lo_full_mbar, p_hi_full_mbar)
            pv_mbars += (o_done_mbar,)
            seg = Int32(0)
            start = Int32(0)
            req, tile = req0, tile0
            while start < num_tiles:
                end = self._segment_end(start, tile, seq_lens[req], num_tiles)
                cute.arch.mbarrier_wait(q_full_mbar, seg & 1)
                tcgen05.fence_after_thread_sync()
                self._issue_qk(k_smem, tbase, start, *qk_mbars)
                for i in cutlass.range(start, end - 1, unroll=1):
                    self._issue_qk(k_smem, tbase, i + 1, *qk_mbars)
                    self._issue_pv(v_smem, tbase, i, i == start, *pv_mbars)
                last = end - 1
                self._issue_pv(v_smem, tbase, last, last == start, *pv_mbars)
                cute.arch.mbarrier_wait(o_read_mbar, seg & 1)
                seg += 1
                req = self._next_request(seq_lens, req, end, num_tiles)
                start, tile = end, Int32(0)
            # The warp that allocated TMEM frees it, once softmax has loaded O.
            tcgen05.fence_after_thread_sync()
            tcgen05.dealloc(tbase)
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
            # Q, the new keys and the partials' buffers are written by earlier
            # kernels.
            cute.arch.griddepcontrol_wait()
            cute.arch.barrier(barrier_id=BAR_TMEM, number_of_threads=tmem_bar_threads)
            tcgen05.fence_after_thread_sync()
            softmax_mbars = (q_full_mbar, s_full_mbar, p_lo_full_mbar, p_hi_full_mbar)
            softmax_mbars += (o_done_mbar, o_read_mbar)
            self._softmax(
                stage,
                workspace,
                s_tmem_base[0],
                q,
                warp,
                lane,
                (*walk, cta_idx),
                scale_log2,
                softmax_mbars,
            )

        # The merge kernel waits for this whole grid anyway.
        cute.arch.griddepcontrol_launch_dependents()

    # --- TMA warps (one for K, one for V) -------------------------------------

    @cute.jit
    def _tma_loop(
        self,
        ring,
        kv_tmap,
        page_rows,
        block_table,
        seq_lens,
        num_tiles,
        req0,
        tile0,
        mbars,
        kv,
    ) -> None:
        full_mbar, empty_mbar = mbars[0], mbars[1]  # the FP8 ring's
        tmap_addr = kv_tmap.get_ptr().toint()
        waited = Int32(0)
        r, tile = req0, tile0
        start = Int32(0)
        while start < num_tiles:
            sl = seq_lens[r]
            end = self._segment_end(start, tile, sl, num_tiles)
            last_page = (
                (sl - Int32(1)) // Int32(self.page_slots)
                if const_expr(self.pages_per_tile > 1)
                else Int32(0)
            )
            for i in cutlass.range(start, end, unroll=1):
                s = i % FP8_STAGES
                # The previous kernel writes each request's new keys.
                if waited == Int32(0) and (tile + 1) * TILE > sl - self.q_tokens:
                    cute.arch.griddepcontrol_wait()
                    waited = Int32(1)
                mbar = full_mbar + s
                if i >= FP8_STAGES:
                    cute.arch.mbarrier_wait(empty_mbar + s, ((i // FP8_STAGES) - 1) & 1)
                dst_base = Int32(ring[None, kv, s].iterator.toint())
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar, TILE * HEAD_DIM)
                    for p in cutlass.range_constexpr(self.pages_per_tile):
                        page_idx = tile * Int32(self.pages_per_tile) + Int32(p)
                        if const_expr(p > 0):
                            page_idx = cutlass.min(page_idx, last_page)
                        page = block_table[r, page_idx]
                        row = page * page_rows
                        tma_load_2d(
                            dst_base + Int32(p * self.page_slots * HEAD_DIM),
                            tmap_addr,
                            Int32(kv * HEAD_DIM),
                            row,
                            mbar.toint(),
                        )
                tile += 1
            r = self._next_request(seq_lens, r, end, num_tiles)
            start, tile = end, Int32(0)

    # --- Dequant warps: FP8 SW128 ring -> BF16 SW128 SMEM ---------------------

    @cute.jit
    def _dequant_loop(
        self, ring, lane, seq_lens, num_tiles, req0, tile0, dst_smem, dw, mbars, kv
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

        r, tile = req0, tile0
        start = Int32(0)
        while start < num_tiles:
            seq_len = seq_lens[r]
            end = self._segment_end(start, tile, seq_len, num_tiles)
            for i in cutlass.range(start, end, unroll=1):
                fs = i % FP8_STAGES
                s = i % stages
                cute.arch.mbarrier_wait(fp8_full_mbar + fs, (i // FP8_STAGES) & 1)
                # Load the whole share first and release the FP8 stage before
                # waiting for a free BF16 stage: TMA refills it meanwhile.
                for j in cutlass.range_constexpr(8):
                    key = key0 + 4 * j  # key % 8 == rk ^ (4 if j odd)
                    ch = c8 ^ rk ^ (4 * (j & 1))
                    cute.copy(cp16, src[None, ch, key, fs], fp8[None, j])
                _fence_smem_reads()  # the arrive alone doesn't wait for these loads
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
                tile += 1
            r = self._next_request(seq_lens, r, end, num_tiles)
            start, tile = end, Int32(0)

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


# --- Plan kernel: one warp per attention CTA ---------------------------------


@cute.kernel
def _plan_kernel(
    seq_lens,
    plan,
    num_ctas: cutlass.Constexpr,
    window: cutlass.Constexpr,
    q_tokens: cutlass.Constexpr,
):
    """The work partition, the same for every layer of a step: rows
    [0, num_ctas) are each CTA's (request, tile within it, tile count), then
    one row per merge CTA, (request, unit, partials, first slot), the
    requests' max(partials, MERGE_UNITS) units in order and request -1 past
    them. A request weighs its tiles plus SEG_TILES (a segment's fixed cost)
    and each CTA takes an even share of the weight; a cut inside a request's
    fixed cost moves to its first tile. One warp per CTA walks the requests 32
    at a time (lane i taking request base + i)."""
    cta_idx, _, _ = cute.arch.block_idx()
    lane = cute.arch.lane_idx()
    reqs = seq_lens.shape[0]

    def tiles_weight(r, seq_lens=seq_lens, reqs=reqs, window=window, q_tokens=q_tokens):
        sl = seq_lens[cutlass.min(r, reqs - 1)]
        req_t = _req_tiles(sl, window, q_tokens)
        tiles = cutlass.select_(r < reqs, req_t, Int32(0))
        seg = cutlass.select_(tiles > Int32(0), Int32(SEG_TILES), Int32(0))
        return tiles, tiles + seg

    total_w, total_t = Int32(0), Int32(0)
    for base in cutlass.range(0, reqs, 32):
        tiles, w = tiles_weight(base + lane)
        total_w += cute.arch.warp_reduction_sum(w)
        total_t += cute.arch.warp_reduction_sum(tiles)
    # Even split of the weight: share_w per CTA, the first `extra` one more.
    share_w, extra = total_w // Int32(num_ctas), total_w % Int32(num_ctas)
    # Weight positions where this CTA's and the next CTA's shares start.
    w_first = cta_idx * share_w + cutlass.min(cta_idx, extra)
    w_next = w_first + share_w + Int32(cta_idx < extra)

    def tile_cta(w, share_w=share_w, extra=extra):
        """The last CTA whose share starts at or before weight position w."""
        long_w = extra * (share_w + Int32(1))
        return cutlass.select_(
            w < long_w,
            w // (share_w + Int32(1)),
            extra + (w - long_w) // cutlass.max(share_w, Int32(1)),
        )

    def inclusive_sum(x, carry, lane=lane):
        """Prefix sum over lanes, plus carry (the previous chunks' total)."""
        for k in range(5):
            v = cute.arch.shuffle_sync_up(x, 1 << k)
            x += cutlass.select_(lane >= Int32(1 << k), v, Int32(0))
        return x + carry

    req, tile, t_first, t_next = Int32(0), Int32(0), total_t, total_t
    w_carry, t_carry, u_carry = Int32(0), Int32(0), Int32(0)
    for base in cutlass.range(0, reqs, 32):
        tiles, w = tiles_weight(base + lane)
        w_end, t_end = inclusive_sum(w, w_carry), inclusive_sum(tiles, t_carry)
        w_start, t_start = w_end - w, t_end - tiles
        # Global tile of weight position x in this lane's request.
        off_first = cutlass.max(w_first - w_start - Int32(SEG_TILES), Int32(0))
        off_next = cutlass.max(w_next - w_start - Int32(SEG_TILES), Int32(0))
        hit = cute.arch.vote_ballot_sync((w_first >= w_start) & (w_first < w_end))
        if hit != Int32(0):
            src = Int32(31) - Int32(cute.arch.clz(hit))
            req = base + src
            tile = cute.arch.shuffle_sync(off_first, src)
            t_first = cute.arch.shuffle_sync(t_start, src) + tile
        hit = cute.arch.vote_ballot_sync((w_next >= w_start) & (w_next < w_end))
        if hit != Int32(0):
            src = Int32(31) - Int32(cute.arch.clz(hit))
            t_next = cute.arch.shuffle_sync(t_start + off_next, src)
        # Merge units: chunk k by warp k % num_ctas. Tile j of a request is in
        # the last CTA whose first weight position is <= its own; the request's
        # partial in CTA c is slot request + c.
        first = tile_cta(w_start + Int32(SEG_TILES))
        n = cutlass.select_(
            tiles > Int32(0),
            tile_cta(w_end - Int32(1)) - first + Int32(1),
            Int32(0),
        )
        units = cutlass.select_(
            base + lane < reqs, cutlass.max(n, Int32(MERGE_UNITS)), Int32(0)
        )
        u_end = inclusive_sum(units, u_carry)
        if (base // 32) % Int32(num_ctas) == cta_idx:
            for k in cutlass.range(units):
                row = num_ctas + u_end - units + k
                plan[row, 0] = base + lane
                plan[row, 1] = k
                plan[row, 2] = n
                plan[row, 3] = base + lane + first
        w_carry = cute.arch.shuffle_sync(w_end, 31)
        t_carry = cute.arch.shuffle_sync(t_end, 31)
        u_carry = cute.arch.shuffle_sync(u_end, 31)
    if cta_idx == Int32(0):
        for u in cutlass.range(u_carry + lane, plan.shape[0] - num_ctas, 32):
            plan[num_ctas + u, 0] = Int32(-1)
    if lane == Int32(0):
        plan[cta_idx, 0] = cute.arch.make_warp_uniform(req)
        plan[cta_idx, 1] = cute.arch.make_warp_uniform(tile)
        plan[cta_idx, 2] = t_next - t_first


@cute.jit
def _plan(
    seq_lens,
    plan,
    num_ctas: cutlass.Constexpr,
    window: cutlass.Constexpr,
    q_tokens: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _plan_kernel(seq_lens, plan, num_ctas, window, q_tokens).launch(
        grid=(num_ctas, 1, 1), block=(32, 1, 1), stream=stream
    )


# --- Public API ---------------------------------------------------------------


def supported_page_slots(page_slots: int) -> bool:
    return 8 <= page_slots <= TILE and TILE % page_slots == 0 and page_slots % 8 == 0


def default_num_ctas(device: int) -> int:
    return max(num_compute_units(device), MERGE_UNITS)


# Query shape is known at model init; the KV cache only once it is allocated.
def unsupported_query(q_tokens: int, heads: int) -> str | None:
    if not 1 <= q_tokens <= MAX_QT:
        return f"q_tokens={q_tokens} outside 1..{MAX_QT}"
    if heads != HEADS:
        return f"{heads} query heads, kernel needs {HEADS}"
    return None


def unsupported_kv_layout(
    kv_cache: torch.Tensor,
    page_slots_ok: Callable[[int], bool] = supported_page_slots,
) -> str | None:
    pages, hkv, page_slots, row = kv_cache.shape
    stride = kv_cache.stride()
    page_rows = stride[0] // row
    total_rows = (pages - 1) * page_rows + page_slots
    if not (
        pages >= 1
        and hkv == 1
        and row == 2 * HEAD_DIM
        and page_slots_ok(page_slots)
        and (
            pages <= 1
            or (stride[0] >= page_slots * row and stride[0] % (page_slots * row) == 0)
        )
        and total_rows < 2**31
        and stride[2:] == (row, 1)
        and kv_cache.data_ptr() % 32 == 0
    ):
        return f"kv_cache layout {tuple(kv_cache.shape)} {stride}"
    return None


def unsupported_cache(kv_cache: torch.Tensor) -> str | None:
    if kv_cache.dim() != 4 or kv_cache.dtype not in (torch.float8_e4m3fn, torch.uint8):
        return f"kv_cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    return unsupported_kv_layout(kv_cache)


def compile_global_attn(
    q_tokens: int,
    single_req: bool,
    page_slots: int = TILE,
    num_ctas: int | None = None,
):
    """num_ctas: one wave across all SMs by default."""
    device = torch.accelerator.current_device_index()
    num_ctas = num_ctas or default_num_ctas(device)
    if not single_req:
        _compile_plan(num_ctas, device, window=0, q_tokens=0)
    return _compile(q_tokens, single_req, page_slots, num_ctas, device)


@cache
def _compile_plan(num_ctas: int, device: int, *, window: int, q_tokens: int):
    assert_not_capturing("Ergo global attention plan")
    return cute.compile(
        _plan,
        make_fake_tensor(Int32, (cute.sym_int32(),), (cute.sym_int64(),)),
        make_fake_tensor(Int32, (cute.sym_int32(), PLAN_COLS), (PLAN_COLS, 1)),
        num_ctas,
        window,
        q_tokens,
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def ergo_global_attn_plan(
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    num_ctas: int | None = None,
    *,
    out: torch.Tensor | None = None,
    window: int = 0,
    q_tokens: int = 0,
) -> torch.Tensor:
    """The work partition of the split-KV attention for these seq_lens, valid
    for every call with the same lengths. Written to out's leading rows if
    given. A windowed kernel's plan also depends on its window and q_tokens."""
    assert seq_lens.shape[0] * (block_table.shape[1] + SEG_TILES) < 2**31
    num_ctas = num_ctas or default_num_ctas(seq_lens.device.index)
    rows = plan_rows(num_ctas, seq_lens.shape[0])
    plan = seq_lens.new_empty((rows, PLAN_COLS)) if out is None else out[:rows]
    assert plan.shape == (rows, PLAN_COLS)
    device = seq_lens.device.index
    _compile_plan(num_ctas, device, window=window, q_tokens=q_tokens)(seq_lens, plan)
    return plan


def plan_rows(num_ctas: int, reqs: int) -> int:
    # Each partial past a request's first takes one of the num_ctas - 1 CTA
    # boundaries, so the merge units, max(partials, MERGE_UNITS) per request,
    # number at most MERGE_UNITS * reqs + num_ctas - 1.
    return num_ctas + MERGE_UNITS * reqs + num_ctas - 1


@cache
def _compile(
    q_tokens: int,
    single_req: bool,
    page_slots: int,
    num_ctas: int,
    device: int,
):
    """One request is specialized (static shapes, no plan). Any other request
    count is a runtime argument, so one kernel serves every captured batch
    size."""
    assert_not_capturing("Ergo global attention")
    width = HEADS * HEAD_DIM
    reqs = 1 if single_req else cute.sym_int32()
    tokens = q_tokens if single_req else cute.sym_int32()  # reqs * q_tokens
    # 256-bit Q loads: every token row starts 32B-aligned.
    token_stride = cute.sym_int64(divisibility=16)
    q = make_fake_tensor(BFloat16, (tokens, width), (token_stride, 1), assumed_align=32)
    rows = make_fake_tensor(BFloat16, (tokens, width), (width, 1), assumed_align=32)
    row_bytes = 2 * HEAD_DIM
    kv = make_fake_tensor(
        Uint8,
        (cute.sym_int32(), 1, page_slots, row_bytes),
        (
            cute.sym_int64(divisibility=page_slots * row_bytes),
            page_slots * row_bytes,
            row_bytes,
            1,
        ),
        assumed_align=32,
    )
    ld_red = torch.cuda.get_device_capability() >= (10, 3)
    return cute.compile(
        ErgoGlobalAttnKernel(num_ctas, q_tokens, ld_red, single_req, page_slots),
        q,
        kv,
        make_fake_tensor(Int32, (reqs, cute.sym_int32()), (cute.sym_int64(), 1)),
        make_fake_tensor(Int32, (reqs,), (cute.sym_int64(),)),
        rows,
        make_fake_tensor(Uint8, (cute.sym_int32(),), (1,), assumed_align=16),
        make_fake_tensor(Int32, (cute.sym_int32(), PLAN_COLS), (PLAN_COLS, 1)),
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
    plan: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reqs = seq_lens.shape[0] requests of q_tokens = q.shape[0] / reqs tokens
    each: q and out [reqs * q_tokens, heads * head_dim] BF16 (out
    contiguous; q rows may be strided, 32B-aligned), kv_cache [pages, 1,
    page_slots, 2 * head_dim] FP8 (tightly packed, page_slots dividing 128),
    block_table [reqs, pages] int32, seq_lens [reqs] int32. Under PDL,
    seq_lens, block_table, and historical KV (< seq_len - q_tokens) must be
    stable before launch; q and the final q_tokens KV rows are gated by
    griddepcontrol_wait. One request takes the static single-request kernel and
    no plan; more require ergo_global_attn_plan of seq_lens,
    complete before the previous kernel starts (see main_kernel)."""
    page_slots = kv_cache.shape[2]
    num_ctas = num_ctas or default_num_ctas(q.device.index)
    reqs = seq_lens.shape[0]
    assert reqs >= 1 and q.shape[0] % reqs == 0
    q_tokens = q.shape[0] // reqs
    assert (plan is None) == (reqs == 1)
    assert plan is None or plan.shape == (plan_rows(num_ctas, reqs), PLAN_COLS)
    kernel = _compile(q_tokens, reqs == 1, page_slots, num_ctas, q.device.index)
    # One partial slot per (request, CTA) segment: at most
    # reqs + CTAs - 1.
    slots = reqs + num_ctas - 1
    assert slots * q_tokens * HEADS * SLOT_BYTES < 2**31  # int32 slot offsets
    workspace = q.new_empty(slots * q_tokens * HEADS * SLOT_BYTES, dtype=torch.uint8)
    kernel(
        q,
        kv_cache.view(torch.uint8),
        block_table,
        seq_lens,
        out,
        workspace,
        # The single-request kernel takes a placeholder it never reads.
        seq_lens.new_empty((1, PLAN_COLS)) if plan is None else plan,
        scale * k_scale * LOG2E,
        v_scale,
    )
    return out
