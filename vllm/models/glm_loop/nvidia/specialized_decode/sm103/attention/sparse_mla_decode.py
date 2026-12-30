# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# ruff: noqa: E501
"""Sparse MLA decode / verify over the indexer's top-2048 tokens (FP8 MQA query and
cache).

For one tensor-parallel rank (8 heads), per query row `r` and head `h`:

    s_t = bmm1_scale * q[r, h] . kv[t]           (576-wide FP8 dot products, FP32
    accumulate) out[r, h] = bmm2_scale * sum_t softmax(s)_t * kv[t][:512]       (BF16)

over the (up to) 2048 cache rows `t` selected for the row (ids < 0 are skipped). The
inputs are the stock decode call's: `q` [M, 8, 576] E4M3, the latent cache as flat
576-byte E4M3 rows, `ids` [M, 2048] int32 (physical cache rows, or logical token
positions mapped here through the request's block table). A shorter list (e.g. a
128-token window) is the same call with `-1` past its end.

Optionally (`lse` non-zero) it also writes `lse[r, h] = ln sum_t exp(s_t)` (FP32
[M, 8], natural log of the bmm1-scaled scores; `-inf` for a row with no selected
token, whose output is 0): TRTLLM-Gen's `return_lse=True` value (base 2) times
`ln 2`, the unit vLLM merges two banks in. The sum is the one that normalizes `out`
(the E4M3 hi + lo terms of P), so merged banks are one softmax over their union.

Two-bank form (`SparseMlaDecodeBanks`, `window` > 0): besides the 2048 ids into
cache A, each row also attends `window` ids into a second cache B (its own base,
row count, block table and scales): one softmax over the union of both banks, the
same as merging the two one-bank outputs by LSE. Each CTA also takes `window / 16`
of the window ids, as a 9th 16-token tile (rows 128-143 of its gathered rows);
the window tile's scores use bank B's `scale_log2` and its `V P` products sum
into their own accumulator, added to bank A's scaled by `bmm2_B / bmm2_A`.

Larger batches (`SparseMlaDecodeStreamed[Banks]`, below): fewer CTAs per row, each
streaming several 64-position tiles through a warp-specialized pipeline; same inputs,
outputs and call arguments.

Structure: one 16-CTA cluster per query row; CTA `c` takes tokens `[128 c, 128 c +
128)` of the row's list. Its first eight warps each gather 16 cache rows (one bulk copy
per row, completing on the warp's mbarrier; unselected rows are zero-filled), compute
`K Q^T` with `mma.sync` m16n8k32 E4M3 (tokens on M, heads on N) and the CTA's
softmax statistics; every warp then computes `V^T P^T` for its slice of the 512 output
dims, with P held as two E4M3 terms (`hi` and the residual `lo`, scaled by 2^8). The
16 partial results of a row are merged in a fixed order: each CTA pushes its partial
outputs and (max, sum) pairs into the owning CTA's shared memory with `st.async`,
completing on the owner's mbarrier, and the owner rescales and sums them. The result is
deterministic and does not depend on the other rows.

Ordering (PTX ISA memory consistency model):
  * The cluster co-start: every CTA initializes its mbarriers and arms its combine
  barrier,
    then arrives (relaxed) on the cluster barrier, and waits on it before its first
    `st.async` into a peer.
  * Everything that reads predecessor data (q, ids, block table, cache rows) follows
    `griddepcontrol.wait` and a `fence.proxy.async.global`.
  * Gathers complete on per-warp mbarriers (`expect_tx` with release, waits with
  acquire);
    the combine's `st.async` complete on the owner's mbarrier at cluster scope.
  * A CTA leaves only after the split exit cluster barrier, so no `st.async` is in
  flight
    toward an exited CTA; every thread runs `fence.proxy.async.global` after its
    stores.
  * With `early_trigger` the dependents are triggered right after the wait (for a
    successor that waits on this grid's completion before reading its output).
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint16, Uint32

from ..primitives import ptx_core as ptx

HEADS = 8
QK_DIM = 576
V_DIM = 512
TOPK = 2048
TOKENS_PER_CTA = 128
CLUSTER = TOPK // TOKENS_PER_CTA  # 16 CTAs per query row
QK_WARPS = 8
TOKENS_PER_WARP = TOKENS_PER_CTA // QK_WARPS  # 16
ROW_BYTES = QK_DIM + 16  # shared-memory row pitch of a gathered cache row
QK_STEPS = QK_DIM // 32
DIMS_PER_CTA = V_DIM // CLUSTER  # 32 output dims merged by each CTA
P_PITCH = TOKENS_PER_CTA + 16  # bytes per head row of P (E4M3)
NEG_INF = float("-inf")
LN2 = 0.6931471805599453

# Shared memory (bytes)
OFF_KV = 0
OFF_Q = OFF_KV + TOKENS_PER_CTA * ROW_BYTES
OFF_P = OFF_Q + HEADS * ROW_BYTES
P_BYTES = 2 * HEADS * P_PITCH
OFF_RED = OFF_P + P_BYTES  # float [2][8 warps][8 heads]: max, then sum
OFF_RECV = OFF_RED + 2 * QK_WARPS * HEADS * 4  # float [16 sources][32 dims][8 heads]
OFF_STATS = (
    OFF_RECV + CLUSTER * DIMS_PER_CTA * HEADS * 4
)  # float [16 sources][2][8 heads]
OFF_BAR = OFF_STATS + CLUSTER * 2 * HEADS * 4  # u64 [8 gathers, q, combine]
SMEM_BYTES = OFF_BAR + (QK_WARPS + 2) * 8
RECV_BYTES = CLUSTER * (DIMS_PER_CTA * HEADS + 2 * HEADS) * 4
BAR_Q = QK_WARPS
BAR_COMBINE = QK_WARPS + 1
BAR_WIN = QK_WARPS + 2  # two-bank form: the window tile's gathers
BAR_EARLY = 4  # streamed NVFP4: named barrier joining the gather warps after set-up


@ptx.ptx_arith(Float32)
def _lg2_approx(a):
    """`lg2.approx.f32` (+0 -> -inf)."""
    return "lg2.approx.f32 $0, $1;", "=f,f", (a,)


class SparseMlaDecode:
    """Sparse MLA decode over `rows` query rows.

    `warps`: 16 (one CTA per SM; for the fewest rows) or 8 (two CTAs per SM; more rows
    per wave). `logical_ids`: `ids` hold token positions, mapped through
    `block_table[request_of_row[r]]` (`-1` when negative or past the table); the
    mapped ids are also written to `phys_out` when it is non-zero. `early_trigger`:
    trigger the dependents right after the PDL wait.

    Call arguments (device addresses, element strides): `q`, `kv`, `ids`, `out`
    ([rows, 8, 512] BF16), `kv_rows` (number of addressable cache rows), `rows`,
    `scale_log2` (bmm1_scale * log2(e)), `bmm2_scale`, then for logical ids
    `request_of_row`, `block_table`, `block_table_stride`, `max_blocks`,
    `block_shift` (log2 of the block size), `block_rows` (cache rows per block),
    `phys_out` (0: none), `lse` ([rows, 8] FP32 LSE of the scaled scores: natural
    log, or base 2 with `lse_base2`; 0: none), then the stream.
    """

    def __init__(
        self,
        warps: int = 16,
        logical_ids: bool = False,
        early_trigger: bool = True,
        lse_base2: bool = False,
        window: int = 0,
    ):
        # lse_base2: write the LSE on base 2 (TRTLLM-Gen's raw convention)
        self.lse_base2 = lse_base2
        if warps not in (8, 16):
            raise ValueError(f"warps must be 8 or 16, got {warps}")
        self.warps = warps
        self.min_blocks = 1 if warps == 16 else 2
        self.logical_ids = logical_ids
        self.early_trigger = early_trigger
        # window: ids per row of the second bank (0: one bank)
        per_cta = window // CLUSTER
        if window and (window % CLUSTER or not 0 < per_cta <= TOKENS_PER_WARP):
            raise ValueError(f"window must be 16 x (1..16), got {window}")
        self.window = window
        self.win_per_cta = per_cta
        self.tiles = QK_WARPS + (1 if window else 0)  # 16-token score tiles per CTA
        # the window tile's warp: an idle one with 16 warps, else the last QK warp
        self.win_warp = QK_WARPS if warps == 16 else QK_WARPS - 1
        # P rows cover a 5th 32-token step (tokens 128-159) in the two-bank form
        self.p_pitch = P_PITCH + (32 if window else 0)
        self.off_q = OFF_KV + self.tiles * TOKENS_PER_WARP * ROW_BYTES
        self.off_p = self.off_q + HEADS * ROW_BYTES
        self.off_red = self.off_p + 2 * HEADS * self.p_pitch
        self.off_recv = self.off_red + 2 * self.tiles * HEADS * 4
        self.off_stats = self.off_recv + CLUSTER * DIMS_PER_CTA * HEADS * 4
        self.off_bar = self.off_stats + CLUSTER * 2 * HEADS * 4
        self.smem_bytes = self.off_bar + (QK_WARPS + 2 + (1 if window else 0)) * 8
        if not window:
            assert (self.off_q, self.off_p, self.off_red, self.off_recv) == (
                OFF_Q,
                OFF_P,
                OFF_RED,
                OFF_RECV,
            )
            assert (self.off_stats, self.off_bar, self.smem_bytes) == (
                OFF_STATS,
                OFF_BAR,
                SMEM_BYTES,
            )

    @cute.jit
    def __call__(
        self,
        q: Int64,
        kv: Int64,
        ids: Int64,
        out: Int64,
        kv_rows: Int64,
        rows: Int32,
        scale_log2: Float32,
        bmm2_scale: Float32,
        request_of_row: Int64,
        block_table: Int64,
        block_table_stride: Int64,
        max_blocks: Int32,
        block_shift: Int32,
        block_rows: Int64,
        phys_out: Int64,
        lse: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q,
            kv,
            ids,
            out,
            kv_rows,
            scale_log2,
            bmm2_scale,
            request_of_row,
            block_table,
            block_table_stride,
            max_blocks,
            block_shift,
            block_rows,
            phys_out,
            lse,
            *self.no_window(),
        ).launch(
            grid=[CLUSTER, rows, 1],
            block=[self.warps * 32, 1, 1],
            cluster=[CLUSTER, 1, 1],
            stream=stream,
            use_pdl=True,
            max_number_threads=[self.warps * 32, 1, 1],
            min_blocks_per_mp=self.min_blocks,
        )

    @staticmethod
    def no_window():
        """The window-bank kernel arguments of the one-bank form (unused)."""
        z = Int64(0)
        return (z, z, z, Float32(0.0), Float32(0.0), z, z, z, Int32(0), Int32(0), z)

    @cute.kernel
    def kernel(
        self,
        q: Int64,
        kv: Int64,
        ids: Int64,
        out: Int64,
        kv_rows: Int64,
        scale_log2: Float32,
        bmm2_scale: Float32,
        request_of_row: Int64,
        block_table: Int64,
        block_table_stride: Int64,
        max_blocks: Int32,
        block_shift: Int32,
        block_rows: Int64,
        phys_out: Int64,
        lse: Int64,
        kv_b: Int64,
        ids_b: Int64,
        kv_rows_b: Int64,
        scale_log2_b: Float32,
        bmm2_ratio_b: Float32,
        request_of_row_b: Int64,
        block_table_b: Int64,
        block_table_stride_b: Int64,
        max_blocks_b: Int32,
        block_shift_b: Int32,
        block_rows_b: Int64,
    ):
        warps = self.warps
        dims_per_warp = V_DIM // warps
        pairs = dims_per_warp // 32
        tid_, _, _ = cute.arch.thread_idx()
        crank_, r_, _ = cute.arch.block_idx()
        tid = Int32(tid_)
        crank = Int32(crank_)
        r = Int32(r_)
        warp = tid // 32
        lane = tid % 32
        g = lane // 4
        t4 = lane % 4

        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout(self.smem_bytes), byte_alignment=128
        )
        base = ptx.shared_address(buf.iterator)
        p_pitch = self.p_pitch
        tiles = self.tiles
        s_kv = base + OFF_KV
        s_q = base + self.off_q
        s_ph = base + self.off_p
        s_pl = base + self.off_p + HEADS * p_pitch
        s_red = base + self.off_red
        s_recv = base + self.off_recv
        s_stats = base + self.off_stats
        s_bar = base + self.off_bar

        if cutlass.const_expr(self.window):  # noqa: SIM102
            # P of tokens 144-159 (the window step's unused half): zero
            if tid < 2 * HEADS:
                zero4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                ptx.st_shared_v4(s_ph + tid * p_pitch + TOKENS_PER_CTA + 16, zero4)
        if tid == 0:
            for i in cutlass.range_constexpr(QK_WARPS + 2 + (1 if self.window else 0)):
                ptx.mbarrier_init(s_bar + i * 8, 1)
            ptx.fence_mbarrier_init_release_cluster()
            # owner side of the combine: expect every peer's partial before the co-start
            ptx.mbarrier_arrive_expect_tx(
                s_bar + BAR_COMBINE * 8, RECV_BYTES, ".release.cluster"
            )
            ptx.fence_proxy_async_shared_cta()
        ptx.sync_threads()
        self.cluster_costart_arrive()

        self.wait_inputs()

        # q rows (8 x 576 B), warp 0
        if warp == 0:
            if lane == 0:
                ptx.mbarrier_arrive_expect_tx(
                    s_bar + BAR_Q * 8, HEADS * QK_DIM, ".release.cta"
                )
            cute.arch.sync_warp()
            if lane < HEADS:
                src = q + (Int64(r) * HEADS + Int64(lane)) * QK_DIM
                ptx.bulk_copy_g2s(
                    s_q + lane * ROW_BYTES, src, QK_DIM, s_bar + BAR_Q * 8
                )

        # gather: warp w < 8 takes list positions j = 128 c + 16 w + lane (lanes < 16)
        vmask = Uint32(0)
        s0 = Float32(0.0)
        s1 = Float32(0.0)
        s2 = Float32(0.0)
        s3 = Float32(0.0)
        vmask_w = Uint32(0)
        w0 = Float32(0.0)
        w1 = Float32(0.0)
        w2 = Float32(0.0)
        w3 = Float32(0.0)
        if warp < QK_WARPS:
            j = crank * TOKENS_PER_CTA + warp * TOKENS_PER_WARP + lane
            if cutlass.const_expr(self.window and warps == QK_WARPS):
                # 8 warps: the window warp's lanes 16+ gather the window tile meanwhile
                vmask, vmask_w = self.gather_split(
                    s_kv,
                    s_bar,
                    r,
                    crank,
                    j,
                    warp,
                    lane,
                    (kv, ids, kv_rows, request_of_row, block_table),
                    (block_table_stride, max_blocks, block_shift, block_rows),
                    (kv_b, ids_b, kv_rows_b, request_of_row_b, block_table_b),
                    (block_table_stride_b, max_blocks_b, block_shift_b, block_rows_b),
                )
            else:
                tok_id = Int32(-1)
                if lane < TOKENS_PER_WARP:
                    tok_id = ptx.ld_global_s32(ids + (Int64(r) * TOPK + Int64(j)) * 4)
                if cutlass.const_expr(self.logical_ids):
                    tok_id = self.map_logical(
                        tok_id,
                        r,
                        j,
                        lane,
                        request_of_row,
                        block_table,
                        block_table_stride,
                        max_blocks,
                        block_shift,
                        block_rows,
                        phys_out,
                    )
                ok = (
                    (lane < TOKENS_PER_WARP) & (tok_id >= 0) & (Int64(tok_id) < kv_rows)
                )
                vmask = Uint32(cute.arch.vote_ballot_sync(ok))
                self.gather(s_kv, s_bar, kv, tok_id, ok, vmask, warp, lane)

            # S^T = K Q^T for this warp's 16 tokens (two accumulator chains: even / odd
            # k-steps)
            self.wait_q(s_bar + BAR_Q * 8)
            qa = s_q + (lane % 8) * ROW_BYTES + ((lane // 8) % 2) * 16
            qf = [ptx.ldmatrix_x2(qa + ks * 32) for ks in range(QK_STEPS)]
            self.wait_gather(s_bar + warp * 8)
            row = warp * TOKENS_PER_WARP + (lane % 8) + ((lane // 8) % 2) * 8
            ka = s_kv + row * ROW_BYTES + (lane // 16) * 16
            zero = Float32(0.0)
            even = (zero, zero, zero, zero)
            odd = (zero, zero, zero, zero)
            for ks in cutlass.range_constexpr(QK_STEPS):
                a = ptx.ldmatrix_x4(ka + ks * 32)
                if cutlass.const_expr(ks % 2 == 1):
                    odd = ptx.mma_m16n8k32_e4m3(a, qf[ks], odd)
                else:
                    even = ptx.mma_m16n8k32_e4m3(a, qf[ks], even)
            s0 = ptx.add_rn(odd[0], even[0])
            s1 = ptx.add_rn(odd[1], even[1])
            s2 = ptx.add_rn(odd[2], even[2])
            s3 = ptx.add_rn(odd[3], even[3])

            # softmax statistics (base 2). s0: (token g, head 2 t4), s1: (g, 2 t4 + 1),
            # s2: (g + 8, 2 t4), s3: (g + 8, 2 t4 + 1)
            v0 = (vmask >> Uint32(g)) & Uint32(1)
            v1 = (vmask >> Uint32(g + 8)) & Uint32(1)
            ninf = Float32(NEG_INF)
            t0 = ptx.mul_rn(scale_log2, s0)
            t1 = ptx.mul_rn(scale_log2, s1)
            t2 = ptx.mul_rn(scale_log2, s2)
            t3 = ptx.mul_rn(scale_log2, s3)
            s0 = ninf
            s1 = ninf
            s2 = ninf
            s3 = ninf
            if v0 != Uint32(0):
                s0 = t0
                s1 = t1
            if v1 != Uint32(0):
                s2 = t2
                s3 = t3
            mx0 = self.nan_max(ninf, self.nan_max(s0, s2))
            mx1 = self.nan_max(ninf, self.nan_max(s1, s3))
            for o in cutlass.range_constexpr(2, 5):
                mx0 = self.nan_max(mx0, cute.arch.shuffle_sync_bfly(mx0, 1 << o))
                mx1 = self.nan_max(mx1, cute.arch.shuffle_sync_bfly(mx1, 1 << o))
            if g == 0:
                ptx.st_shared_v2_f32(s_red + (warp * HEADS + 2 * t4) * 4, mx0, mx1)
        if cutlass.const_expr(self.window):  # noqa: SIM102
            if warp == self.win_warp:
                if cutlass.const_expr(warps != QK_WARPS):
                    vmask_w = self.gather_window(
                        s_kv,
                        s_bar,
                        r,
                        crank,
                        lane,
                        kv_b,
                        ids_b,
                        kv_rows_b,
                        request_of_row_b,
                        block_table_b,
                        block_table_stride_b,
                        max_blocks_b,
                        block_shift_b,
                        block_rows_b,
                    )
                w0, w1, w2, w3 = self.window_scores(
                    s_q, s_kv, s_bar, s_red, lane, vmask_w, scale_log2_b
                )
        ptx.sync_threads()

        if warp < QK_WARPS:
            ninf = Float32(NEG_INF)
            m0 = ninf
            m1 = ninf
            for w in cutlass.range_constexpr(tiles):
                a0, a1 = ptx.ld_shared_v2_f32(s_red + (w * HEADS + 2 * t4) * 4)
                m0 = self.nan_max(m0, a0)
                m1 = self.nan_max(m1, a1)
            # m = -inf: every token of this CTA's slice is masked (p = 0)
            ms0 = m0
            ms1 = m1
            if m0 == ninf:
                ms0 = Float32(0.0)
            if m1 == ninf:
                ms1 = Float32(0.0)
            eight = Float32(8.0)
            p00 = ptx.ex2_approx(ptx.add_rn(ptx.sub_rn(s0, ms0), eight))
            p01 = ptx.ex2_approx(ptx.add_rn(ptx.sub_rn(s1, ms1), eight))
            p10 = ptx.ex2_approx(ptx.add_rn(ptx.sub_rn(s2, ms0), eight))
            p11 = ptx.ex2_approx(ptx.add_rn(ptx.sub_rn(s3, ms1), eight))
            # P scaled by 2^8, split into an E4M3 term and an E4M3 residual; l sums both
            # terms
            h0 = ptx.cvt_rn_satfinite_e4m3x2_f32(p00, p01)
            h1 = ptx.cvt_rn_satfinite_e4m3x2_f32(p10, p11)
            fh0x, fh0y = ptx.e4m3x2_to_f32x2(h0)
            fh1x, fh1y = ptx.e4m3x2_to_f32x2(h1)
            lo0 = ptx.cvt_rn_satfinite_e4m3x2_f32(
                ptx.sub_rn(p00, fh0x), ptx.sub_rn(p01, fh0y)
            )
            lo1 = ptx.cvt_rn_satfinite_e4m3x2_f32(
                ptx.sub_rn(p10, fh1x), ptx.sub_rn(p11, fh1y)
            )
            fl0x, fl0y = ptx.e4m3x2_to_f32x2(lo0)
            fl1x, fl1y = ptx.e4m3x2_to_f32x2(lo1)
            l0 = ptx.add_rn(
                ptx.add_rn(ptx.add_rn(fh0x, fl0x), ptx.add_rn(fh1x, fl1x)), Float32(0.0)
            )
            l1 = ptx.add_rn(
                ptx.add_rn(ptx.add_rn(fh0y, fl0y), ptx.add_rn(fh1y, fl1y)), Float32(0.0)
            )
            tok = warp * TOKENS_PER_WARP + g
            at = (2 * t4) * p_pitch + tok
            ptx.st_shared_u8(s_ph + at, h0 & 0xFF)
            ptx.st_shared_u8(s_ph + at + p_pitch, h0 >> 8)
            ptx.st_shared_u8(s_ph + at + 8, h1 & 0xFF)
            ptx.st_shared_u8(s_ph + at + p_pitch + 8, h1 >> 8)
            ptx.st_shared_u8(s_pl + at, lo0 & 0xFF)
            ptx.st_shared_u8(s_pl + at + p_pitch, lo0 >> 8)
            ptx.st_shared_u8(s_pl + at + 8, lo1 & 0xFF)
            ptx.st_shared_u8(s_pl + at + p_pitch + 8, lo1 >> 8)
            for o in cutlass.range_constexpr(2, 5):
                l0 = ptx.add_rn(l0, cute.arch.shuffle_sync_bfly(l0, 1 << o))
                l1 = ptx.add_rn(l1, cute.arch.shuffle_sync_bfly(l1, 1 << o))
            if g == 0:
                ptx.st_shared_v2_f32(
                    s_red + (tiles * HEADS + warp * HEADS + 2 * t4) * 4, l0, l1
                )
        if cutlass.const_expr(self.window):  # noqa: SIM102
            if warp == self.win_warp:
                self.window_probs(w0, w1, w2, w3, s_red, s_ph, s_pl, g, t4)

        # every warp reads every gathered row below
        self.wait_all_gathers(s_bar)
        ptx.sync_threads()

        # O^T = V^T P^T: warp owns dims [dims_per_warp * warp, +dims_per_warp) as 32-dim
        # tile pairs
        pah = s_ph + (lane % 8) * p_pitch + ((lane // 8) % 2) * 16
        pal = s_pl + (lane % 8) * p_pitch + ((lane // 8) % 2) * 16
        i8 = lane % 8
        vset = (lane // 8) % 2
        doff = (lane // 16) * 16
        trow = (i8 // 2) * 4 + vset * 2 + (i8 % 2)
        zero = Float32(0.0)
        if cutlass.const_expr(self.warps == 16):
            # 16 warps (the fewest rows): accumulators in registers with static indices and
            # the 32-token k-step loop rolled two at a time;
            # the same MMAs in the same order as the unrolled form, so the same result
            acc_t = cute.make_rmem_tensor((pairs, 2, 4), Float32)
            for pr in cutlass.range_constexpr(pairs):
                for eo in cutlass.range_constexpr(2):
                    for k in cutlass.range_constexpr(4):
                        acc_t[pr, eo, k] = zero
            for ks in cutlass.range(TOKENS_PER_CTA // 32, unroll=2):
                bh = ptx.ldmatrix_x2(pah + ks * 32)
                bl = ptx.ldmatrix_x2(pal + ks * 32)
                for pr in cutlass.range_constexpr(pairs):
                    d0 = warp * dims_per_warp + pr * 32
                    ra = ptx.ldmatrix_x4(
                        s_kv + (ks * 32 + trow) * ROW_BYTES + d0 + doff, trans=True
                    )
                    rb = ptx.ldmatrix_x4(
                        s_kv + (ks * 32 + 16 + trow) * ROW_BYTES + d0 + doff,
                        trans=True,
                    )
                    ev = (
                        ptx.prmt(ra[0], ra[1], 0x6420),
                        ptx.prmt(ra[2], ra[3], 0x6420),
                        ptx.prmt(rb[0], rb[1], 0x6420),
                        ptx.prmt(rb[2], rb[3], 0x6420),
                    )
                    od = (
                        ptx.prmt(ra[0], ra[1], 0x7531),
                        ptx.prmt(ra[2], ra[3], 0x7531),
                        ptx.prmt(rb[0], rb[1], 0x7531),
                        ptx.prmt(rb[2], rb[3], 0x7531),
                    )
                    c0 = tuple(acc_t[pr, 0, k] for k in range(4))
                    c1 = tuple(acc_t[pr, 1, k] for k in range(4))
                    c0 = ptx.mma_m16n8k32_e4m3(ev, bh, c0)
                    c1 = ptx.mma_m16n8k32_e4m3(od, bh, c1)
                    c0 = ptx.mma_m16n8k32_e4m3(ev, bl, c0)
                    c1 = ptx.mma_m16n8k32_e4m3(od, bl, c1)
                    for k in cutlass.range_constexpr(4):
                        acc_t[pr, 0, k] = c0[k]
                        acc_t[pr, 1, k] = c1[k]
            acc = [
                [tuple(acc_t[pr, eo, k] for k in range(4)) for eo in range(2)]
                for pr in range(pairs)
            ]
        else:
            acc = [
                [(zero, zero, zero, zero), (zero, zero, zero, zero)]
                for _ in range(pairs)
            ]
            for ks in cutlass.range_constexpr(TOKENS_PER_CTA // 32):
                bh = ptx.ldmatrix_x2(pah + ks * 32)
                bl = ptx.ldmatrix_x2(pal + ks * 32)
                for pr in cutlass.range_constexpr(pairs):
                    d0 = warp * dims_per_warp + pr * 32
                    ra = ptx.ldmatrix_x4(
                        s_kv + (ks * 32 + trow) * ROW_BYTES + d0 + doff, trans=True
                    )
                    rb = ptx.ldmatrix_x4(
                        s_kv + (ks * 32 + 16 + trow) * ROW_BYTES + d0 + doff,
                        trans=True,
                    )
                    ev = (
                        ptx.prmt(ra[0], ra[1], 0x6420),
                        ptx.prmt(ra[2], ra[3], 0x6420),
                        ptx.prmt(rb[0], rb[1], 0x6420),
                        ptx.prmt(rb[2], rb[3], 0x6420),
                    )
                    od = (
                        ptx.prmt(ra[0], ra[1], 0x7531),
                        ptx.prmt(ra[2], ra[3], 0x7531),
                        ptx.prmt(rb[0], rb[1], 0x7531),
                        ptx.prmt(rb[2], rb[3], 0x7531),
                    )
                    acc[pr][0] = ptx.mma_m16n8k32_e4m3(ev, bh, acc[pr][0])
                    acc[pr][1] = ptx.mma_m16n8k32_e4m3(od, bh, acc[pr][1])
                    acc[pr][0] = ptx.mma_m16n8k32_e4m3(ev, bl, acc[pr][0])
                    acc[pr][1] = ptx.mma_m16n8k32_e4m3(od, bl, acc[pr][1])
        if cutlass.const_expr(self.window):
            # the window tile (tokens 128-143; 144-159 are zero in V and P), into its
            # own accumulator, then acc += (bmm2_B / bmm2_A) * window
            kw = TOKENS_PER_CTA // 32
            bhw = ptx.ldmatrix_x2(pah + kw * 32)
            blw = ptx.ldmatrix_x2(pal + kw * 32)
            z32 = Uint32(0)
            for pr in cutlass.range_constexpr(pairs):
                dw0 = warp * dims_per_warp + pr * 32
                rw = ptx.ldmatrix_x4(
                    s_kv + (kw * 32 + trow) * ROW_BYTES + dw0 + doff, trans=True
                )
                evw = (
                    ptx.prmt(rw[0], rw[1], 0x6420),
                    ptx.prmt(rw[2], rw[3], 0x6420),
                    z32,
                    z32,
                )
                odw = (
                    ptx.prmt(rw[0], rw[1], 0x7531),
                    ptx.prmt(rw[2], rw[3], 0x7531),
                    z32,
                    z32,
                )
                cw0 = (zero, zero, zero, zero)
                cw1 = (zero, zero, zero, zero)
                cw0 = ptx.mma_m16n8k32_e4m3(evw, bhw, cw0)
                cw1 = ptx.mma_m16n8k32_e4m3(odw, bhw, cw1)
                cw0 = ptx.mma_m16n8k32_e4m3(evw, blw, cw0)
                cw1 = ptx.mma_m16n8k32_e4m3(odw, blw, cw1)
                aw0 = acc[pr][0]
                aw1 = acc[pr][1]
                acc[pr][0] = tuple(
                    ptx.fma_rn(bmm2_ratio_b, cw0[k], aw0[k]) for k in range(4)
                )
                acc[pr][1] = tuple(
                    ptx.fma_rn(bmm2_ratio_b, cw1[k], aw1[k]) for k in range(4)
                )

        # combine: push this CTA's partials into the owners' shared memory (st.async)
        self.cluster_costart_wait()
        for pr in cutlass.range_constexpr(pairs):
            dbase = warp * dims_per_warp + pr * 32
            dst = dbase // DIMS_PER_CTA
            rrecv = ptx.mapa_shared_cluster(
                s_recv + crank * (DIMS_PER_CTA * HEADS * 4), dst
            )
            rbar = ptx.mapa_shared_cluster(s_bar + BAR_COMBINE * 8, dst)
            for eo in cutlass.range_constexpr(2):
                ld = dbase % DIMS_PER_CTA + 2 * g + eo
                c = acc[pr][eo]
                ptx.st_async_v2_f32(rrecv + (ld * HEADS + 2 * t4) * 4, c[0], c[1], rbar)
                ptx.st_async_v2_f32(
                    rrecv + ((ld + 16) * HEADS + 2 * t4) * 4, c[2], c[3], rbar
                )
        if tid < CLUSTER * 2 * HEADS:
            dst = tid // (2 * HEADS)
            which = (tid // HEADS) % 2
            h = tid % HEADS
            v = Float32(NEG_INF)
            if which == 0:
                for w in cutlass.range_constexpr(tiles):
                    v = self.nan_max(v, ptx.ld_shared_f32(s_red + (w * HEADS + h) * 4))
            else:
                v = ptx.add_rn(
                    ptx.ld_shared_f32(s_red + (tiles * HEADS + h) * 4), Float32(0.0)
                )
                for w in cutlass.range_constexpr(1, tiles):
                    v = ptx.add_rn(
                        v,
                        ptx.ld_shared_f32(s_red + (tiles * HEADS + w * HEADS + h) * 4),
                    )
            remote = ptx.mapa_shared_cluster(
                s_stats + ((crank * 2 + which) * HEADS + h) * 4, dst
            )
            ptx.st_async_f32(
                remote, v, ptx.mapa_shared_cluster(s_bar + BAR_COMBINE * 8, dst)
            )
        self.wait_combine(s_bar + BAR_COMBINE * 8)
        self.exit_arrive()

        # owner: rescale and sum the 16 partials of its 32 dims (one output element per
        # thread)
        if tid < HEADS * DIMS_PER_CTA:
            ld = tid // HEADS
            h = tid % HEADS
            ninf = Float32(NEG_INF)
            mi = [
                ptx.ld_shared_f32(s_stats + (i * 2 * HEADS + h) * 4)
                for i in range(CLUSTER)
            ]
            mx = ninf
            for i in cutlass.range_constexpr(CLUSTER):
                mx = self.nan_max(mx, mi[i])
            lsum = Float32(0.0)
            a = Float32(0.0)
            if mx != ninf:
                for i in cutlass.range_constexpr(CLUSTER):
                    w = ptx.ex2_approx(ptx.sub_rn(mi[i], mx))
                    lsum = ptx.fma_rn(
                        w,
                        ptx.ld_shared_f32(s_stats + ((i * 2 + 1) * HEADS + h) * 4),
                        lsum,
                    )
                    a = ptx.fma_rn(
                        w,
                        ptx.ld_shared_f32(
                            s_recv + ((i * DIMS_PER_CTA + ld) * HEADS + h) * 4
                        ),
                        a,
                    )
            res = Float32(0.0)
            if lsum != Float32(0.0):
                res = ptx.mul_rn(a, ptx.div_rn(bmm2_scale, lsum))
            dst_addr = (
                out
                + (
                    (Int64(r) * HEADS + Int64(h)) * V_DIM
                    + Int64(crank * DIMS_PER_CTA + ld)
                )
                * 2
            )
            ptx.st_global_b16(dst_addr, ptx.cvt_rn_bf16_f32(res))
            # LSE (every CTA holds the same mx / lsum; CTA 0's dim-0 threads store it):
            # ln 2 * (mx - 8 + log2 lsum), P being scaled by 2^8; -inf when nothing is
            # selected (mx = -inf, lsum = 0)
            if lse != Int64(0):  # noqa: SIM102
                if (crank == 0) & (ld == 0):
                    lse_v = ninf
                    if lsum != Float32(0.0):
                        lse_v = ptx.add_rn(
                            ptx.sub_rn(mx, Float32(8.0)), _lg2_approx(lsum)
                        )
                        if cutlass.const_expr(not self.lse_base2):
                            lse_v = ptx.mul_rn(lse_v, Float32(LN2))
                    ptx.st_global_f32(lse + (Int64(r) * HEADS + Int64(h)) * 4, lse_v)
        self.release_outputs()
        self.exit_wait()

    # ------------------------------------------------------------------ steps
    @cute.jit
    def gather_split(
        self,
        s_kv: Int32,
        s_bar: Int32,
        r: Int32,
        crank: Int32,
        j: Int32,
        warp: Int32,
        lane: Int32,
        bank_a,
        map_a,
        bank_b,
        map_b,
    ):
        """Two-bank form with 8 warps: lanes < 16 gather the warp's prefix tile (as
        `gather`); in the window warp, lanes 16 + i gather window id i of this CTA
        (rows 128-143, on `BAR_WIN`) at the same time. Returns both valid masks."""
        kv, ids, kv_rows, request_of_row, block_table = bank_a
        block_table_stride, max_blocks, block_shift, block_rows = map_a
        kv_b, ids_b, kv_rows_b, request_of_row_b, block_table_b = bank_b
        block_table_stride_b, max_blocks_b, block_shift_b, block_rows_b = map_b
        k = lane - TOKENS_PER_WARP
        win = (warp == self.win_warp) & (lane >= TOKENS_PER_WARP)
        win_id = win & (k < self.win_per_cta)
        tok_id = Int32(-1)
        if lane < TOKENS_PER_WARP:
            tok_id = ptx.ld_global_s32(ids + (Int64(r) * TOPK + Int64(j)) * 4)
        if win_id:
            jw = crank * self.win_per_cta + k
            tok_id = ptx.ld_global_s32(ids_b + (Int64(r) * self.window + Int64(jw)) * 4)
        base = kv
        limit = kv_rows
        if win:
            base = kv_b
            limit = kv_rows_b
        if cutlass.const_expr(self.logical_ids):
            rq = request_of_row
            bt = block_table
            bts = block_table_stride
            mb = max_blocks
            bsh = block_shift
            brows = block_rows
            if win:
                rq = request_of_row_b
                bt = block_table_b
                bts = block_table_stride_b
                mb = max_blocks_b
                bsh = block_shift_b
                brows = block_rows_b
            tok_id = self.map_logical(
                tok_id, r, j, lane, rq, bt, bts, mb, bsh, brows, Int64(0)
            )
        ok = ((lane < TOKENS_PER_WARP) | win_id) & (tok_id >= 0)
        ok = ok & (Int64(tok_id) < limit)
        both = Uint32(cute.arch.vote_ballot_sync(ok))
        vmask = both & Uint32(0xFFFF)
        vmask_w = both >> Uint32(TOKENS_PER_WARP)
        if lane == 0:
            ptx.mbarrier_arrive_expect_tx(
                s_bar + warp * 8, Int32(cute.arch.popc(vmask)) * QK_DIM, ".release.cta"
            )
        if win & (k == 0):
            ptx.mbarrier_arrive_expect_tx(
                s_bar + BAR_WIN * 8,
                Int32(cute.arch.popc(vmask_w)) * QK_DIM,
                ".release.cta",
            )
        cute.arch.sync_warp()
        row = warp * TOKENS_PER_WARP + lane
        bar = s_bar + warp * 8
        if win:
            row = QK_WARPS * TOKENS_PER_WARP + k
            bar = s_bar + BAR_WIN * 8
        dst = s_kv + row * ROW_BYTES
        if ok:
            ptx.bulk_copy_g2s(dst, base + Int64(tok_id) * QK_DIM, QK_DIM, bar)
        else:
            if (lane < TOKENS_PER_WARP) | win:
                zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                for c in cutlass.range_constexpr(QK_DIM // 16):
                    ptx.st_shared_v4(dst + c * 16, zero)
        self.zero_fill_visible()
        return vmask, vmask_w

    @cute.jit
    def gather_window(
        self,
        s_kv: Int32,
        s_bar: Int32,
        r: Int32,
        crank: Int32,
        lane: Int32,
        kv_b: Int64,
        ids_b: Int64,
        kv_rows_b: Int64,
        request_of_row_b: Int64,
        block_table_b: Int64,
        block_table_stride_b: Int64,
        max_blocks_b: Int32,
        block_shift_b: Int32,
        block_rows_b: Int64,
    ) -> Uint32:
        """Two-bank form: this CTA's window ids `[window / 16 * c, +window / 16)`
        of cache B into gathered rows 128-143 (on `BAR_WIN`; the rest of the tile
        zero), as `gather` does for a prefix tile. Returns the valid-lane mask."""
        jw = crank * self.win_per_cta + lane
        wid = Int32(-1)
        if lane < self.win_per_cta:
            wid = ptx.ld_global_s32(ids_b + (Int64(r) * self.window + Int64(jw)) * 4)
        if cutlass.const_expr(self.logical_ids):
            wid = self.map_logical(
                wid,
                r,
                jw,
                lane,
                request_of_row_b,
                block_table_b,
                block_table_stride_b,
                max_blocks_b,
                block_shift_b,
                block_rows_b,
                Int64(0),
            )
        ok = (lane < self.win_per_cta) & (wid >= 0) & (Int64(wid) < kv_rows_b)
        vmask = Uint32(cute.arch.vote_ballot_sync(ok))
        bar = s_bar + BAR_WIN * 8
        if lane == 0:
            ptx.mbarrier_arrive_expect_tx(
                bar, Int32(cute.arch.popc(vmask)) * QK_DIM, ".release.cta"
            )
        cute.arch.sync_warp()
        dst = s_kv + (QK_WARPS * TOKENS_PER_WARP + lane) * ROW_BYTES
        if ok:
            ptx.bulk_copy_g2s(dst, kv_b + Int64(wid) * QK_DIM, QK_DIM, bar)
        else:
            if lane < TOKENS_PER_WARP:
                zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                for c in cutlass.range_constexpr(QK_DIM // 16):
                    ptx.st_shared_v4(dst + c * 16, zero)
        self.zero_fill_visible()
        return vmask

    @cute.jit
    def window_scores(
        self,
        s_q: Int32,
        s_kv: Int32,
        s_bar: Int32,
        s_red: Int32,
        lane: Int32,
        vmask: Uint32,
        scale_log2: Float32,
    ):
        """Two-bank form: the window tile's base-2 scores (bank B's scale; -inf where
        not selected) as a QK warp computes its tile's, and their per-head maxima into
        tile slot 8 of the reduction buffer."""
        g = lane // 4
        t4 = lane % 4
        self.wait_q(s_bar + BAR_Q * 8)
        qa = s_q + (lane % 8) * ROW_BYTES + ((lane // 8) % 2) * 16
        qf = [ptx.ldmatrix_x2(qa + ks * 32) for ks in range(QK_STEPS)]
        self.wait_gather(s_bar + BAR_WIN * 8)
        row = QK_WARPS * TOKENS_PER_WARP + (lane % 8) + ((lane // 8) % 2) * 8
        ka = s_kv + row * ROW_BYTES + (lane // 16) * 16
        zero = Float32(0.0)
        even = (zero, zero, zero, zero)
        odd = (zero, zero, zero, zero)
        for ks in cutlass.range_constexpr(QK_STEPS):
            a = ptx.ldmatrix_x4(ka + ks * 32)
            if cutlass.const_expr(ks % 2 == 1):
                odd = ptx.mma_m16n8k32_e4m3(a, qf[ks], odd)
            else:
                even = ptx.mma_m16n8k32_e4m3(a, qf[ks], even)
        v0 = (vmask >> Uint32(g)) & Uint32(1)
        v1 = (vmask >> Uint32(g + 8)) & Uint32(1)
        ninf = Float32(NEG_INF)
        t0 = ptx.mul_rn(scale_log2, ptx.add_rn(odd[0], even[0]))
        t1 = ptx.mul_rn(scale_log2, ptx.add_rn(odd[1], even[1]))
        t2 = ptx.mul_rn(scale_log2, ptx.add_rn(odd[2], even[2]))
        t3 = ptx.mul_rn(scale_log2, ptx.add_rn(odd[3], even[3]))
        s0 = ninf
        s1 = ninf
        s2 = ninf
        s3 = ninf
        if v0 != Uint32(0):
            s0 = t0
            s1 = t1
        if v1 != Uint32(0):
            s2 = t2
            s3 = t3
        mx0 = self.nan_max(ninf, self.nan_max(s0, s2))
        mx1 = self.nan_max(ninf, self.nan_max(s1, s3))
        for o in cutlass.range_constexpr(2, 5):
            mx0 = self.nan_max(mx0, cute.arch.shuffle_sync_bfly(mx0, 1 << o))
            mx1 = self.nan_max(mx1, cute.arch.shuffle_sync_bfly(mx1, 1 << o))
        if g == 0:
            ptx.st_shared_v2_f32(s_red + (QK_WARPS * HEADS + 2 * t4) * 4, mx0, mx1)
        return s0, s1, s2, s3

    @cute.jit
    def window_probs(
        self,
        s0: Float32,
        s1: Float32,
        s2: Float32,
        s3: Float32,
        s_red: Int32,
        s_ph: Int32,
        s_pl: Int32,
        g: Int32,
        t4: Int32,
    ):
        """Two-bank form: the window tile's P terms (tokens 128-143) and their sums,
        as a QK warp writes its tile's."""
        tiles = self.tiles
        p_pitch = self.p_pitch
        ninf = Float32(NEG_INF)
        m0 = ninf
        m1 = ninf
        for w in cutlass.range_constexpr(tiles):
            a0, a1 = ptx.ld_shared_v2_f32(s_red + (w * HEADS + 2 * t4) * 4)
            m0 = self.nan_max(m0, a0)
            m1 = self.nan_max(m1, a1)
        ms0 = m0
        ms1 = m1
        if m0 == ninf:
            ms0 = Float32(0.0)
        if m1 == ninf:
            ms1 = Float32(0.0)
        eight = Float32(8.0)
        p00 = ptx.ex2_approx(ptx.add_rn(ptx.sub_rn(s0, ms0), eight))
        p01 = ptx.ex2_approx(ptx.add_rn(ptx.sub_rn(s1, ms1), eight))
        p10 = ptx.ex2_approx(ptx.add_rn(ptx.sub_rn(s2, ms0), eight))
        p11 = ptx.ex2_approx(ptx.add_rn(ptx.sub_rn(s3, ms1), eight))
        h0 = ptx.cvt_rn_satfinite_e4m3x2_f32(p00, p01)
        h1 = ptx.cvt_rn_satfinite_e4m3x2_f32(p10, p11)
        fh0x, fh0y = ptx.e4m3x2_to_f32x2(h0)
        fh1x, fh1y = ptx.e4m3x2_to_f32x2(h1)
        lo0 = ptx.cvt_rn_satfinite_e4m3x2_f32(
            ptx.sub_rn(p00, fh0x), ptx.sub_rn(p01, fh0y)
        )
        lo1 = ptx.cvt_rn_satfinite_e4m3x2_f32(
            ptx.sub_rn(p10, fh1x), ptx.sub_rn(p11, fh1y)
        )
        fl0x, fl0y = ptx.e4m3x2_to_f32x2(lo0)
        fl1x, fl1y = ptx.e4m3x2_to_f32x2(lo1)
        l0 = ptx.add_rn(
            ptx.add_rn(ptx.add_rn(fh0x, fl0x), ptx.add_rn(fh1x, fl1x)), Float32(0.0)
        )
        l1 = ptx.add_rn(
            ptx.add_rn(ptx.add_rn(fh0y, fl0y), ptx.add_rn(fh1y, fl1y)), Float32(0.0)
        )
        tok = QK_WARPS * TOKENS_PER_WARP + g
        at = (2 * t4) * p_pitch + tok
        ptx.st_shared_u8(s_ph + at, h0 & 0xFF)
        ptx.st_shared_u8(s_ph + at + p_pitch, h0 >> 8)
        ptx.st_shared_u8(s_ph + at + 8, h1 & 0xFF)
        ptx.st_shared_u8(s_ph + at + p_pitch + 8, h1 >> 8)
        ptx.st_shared_u8(s_pl + at, lo0 & 0xFF)
        ptx.st_shared_u8(s_pl + at + p_pitch, lo0 >> 8)
        ptx.st_shared_u8(s_pl + at + 8, lo1 & 0xFF)
        ptx.st_shared_u8(s_pl + at + p_pitch + 8, lo1 >> 8)
        for o in cutlass.range_constexpr(2, 5):
            l0 = ptx.add_rn(l0, cute.arch.shuffle_sync_bfly(l0, 1 << o))
            l1 = ptx.add_rn(l1, cute.arch.shuffle_sync_bfly(l1, 1 << o))
        if g == 0:
            ptx.st_shared_v2_f32(
                s_red + (tiles * HEADS + QK_WARPS * HEADS + 2 * t4) * 4, l0, l1
            )

    @cute.jit
    def map_logical(
        self,
        tok_id: Int32,
        r: Int32,
        j: Int32,
        lane: Int32,
        request_of_row: Int64,
        block_table: Int64,
        block_table_stride: Int64,
        max_blocks: Int32,
        block_shift: Int32,
        block_rows: Int64,
        phys_out: Int64,
    ):
        """Logical token position -> physical cache row (-1: none),
        recorded on request."""
        phys = Int32(-1)
        # the request is loaded before the id is used: both loads in flight at once
        req = ptx.ld_global_s32(request_of_row + Int64(r) * 4)
        if tok_id >= 0:
            blk = Int32(Uint32(tok_id) >> Uint32(block_shift))
            if blk < max_blocks:
                at = (
                    block_table
                    + (Int64(block_table_stride) * Int64(req) + Int64(blk)) * 4
                )
                page = ptx.ld_global_s32(at)
                mask = ~(Int32(-1) << block_shift)
                phys = page * Int32(block_rows) + (tok_id & mask)
        if phys_out != Int64(0):  # noqa: SIM102
            if lane < TOKENS_PER_WARP:
                ptx.st_global_u32(phys_out + (Int64(r) * TOPK + Int64(j)) * 4, phys)
        return phys

    @cute.jit
    def gather(
        self,
        s_kv: Int32,
        s_bar: Int32,
        kv: Int64,
        tok_id: Int32,
        ok,
        vmask: Uint32,
        warp: Int32,
        lane: Int32,
    ):
        """This warp's 16 cache rows into shared memory (bulk copies on its mbarrier;
        zero rows when
        not selected)."""
        bar = s_bar + warp * 8
        if lane == 0:
            ptx.mbarrier_arrive_expect_tx(
                bar, Int32(cute.arch.popc(vmask)) * QK_DIM, ".release.cta"
            )
        cute.arch.sync_warp()
        dst = s_kv + (warp * TOKENS_PER_WARP + lane) * ROW_BYTES
        if ok:
            ptx.bulk_copy_g2s(dst, kv + Int64(tok_id) * QK_DIM, QK_DIM, bar)
        else:
            if lane < TOKENS_PER_WARP:
                zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                for c in cutlass.range_constexpr(QK_DIM // 16):
                    ptx.st_shared_v4(dst + c * 16, zero)
        self.zero_fill_visible()

    @cute.jit
    def nan_max(self, a: Float32, b: Float32) -> Float32:
        """NaN-propagating max (max.NaN.f32): a NaN score keeps its softmax NaN, as an
        fp64 reference does."""
        return ptx.max_nan(a, b)

    @cute.jit
    def wait_inputs(self):
        ptx.pdl_wait()
        if cutlass.const_expr(self.early_trigger):
            ptx.pdl_launch_dependents()
        ptx.fence_proxy_async_global()

    @cute.jit
    def zero_fill_visible(self):
        """One lane's zero-fill stores -> every lane's ldmatrix of that row."""
        cute.arch.sync_warp()

    @cute.jit
    def wait_q(self, bar: Int32):
        ptx.mbarrier_wait_parity(bar, 0, ".acquire.cta")

    @cute.jit
    def wait_gather(self, bar: Int32):
        ptx.mbarrier_wait_parity(bar, 0, ".acquire.cta")

    @cute.jit
    def wait_all_gathers(self, s_bar: Int32):
        for w in cutlass.range_constexpr(QK_WARPS):
            ptx.mbarrier_wait_parity(s_bar + w * 8, 0, ".acquire.cta")
        if cutlass.const_expr(self.window):
            ptx.mbarrier_wait_parity(s_bar + BAR_WIN * 8, 0, ".acquire.cta")

    @cute.jit
    def cluster_costart_arrive(self):
        ptx.cluster_arrive_relaxed()

    @cute.jit
    def cluster_costart_wait(self):
        ptx.cluster_wait_acquire()

    @cute.jit
    def wait_combine(self, bar: Int32):
        ptx.mbarrier_wait_parity(bar, 0, ".acquire.cluster")

    @cute.jit
    def exit_arrive(self):
        ptx.cluster_arrive_relaxed()

    @cute.jit
    def release_outputs(self):
        ptx.fence_proxy_async_global()

    @cute.jit
    def exit_wait(self):
        ptx.cluster_wait_acquire()


class SparseMlaDecodeBanks(SparseMlaDecode):
    """Two-bank sparse MLA decode: per row, the 2048 ids of bank A and the
    `window` ids of bank B, one softmax over their union (see the module doc).

    Call arguments: bank A's as `SparseMlaDecode` (without `phys_out`), then bank
    B's: `kv_b`, `ids_b` ([rows, window] int32), `kv_rows_b`, `scale_log2_b`,
    `bmm2_ratio_b` (bmm2_B / bmm2_A), `request_of_row_b`, `block_table_b`,
    `block_table_stride_b`, `max_blocks_b`, `block_shift_b`, `block_rows_b`,
    then the stream. `logical_ids` applies to both banks.
    """

    def __init__(
        self,
        warps: int = 16,
        logical_ids: bool = True,
        early_trigger: bool = True,
        lse_base2: bool = False,
        window: int = 128,
    ):
        if not window:
            raise ValueError("the two-bank form needs a window")
        super().__init__(warps, logical_ids, early_trigger, lse_base2, window)

    @cute.jit
    def __call__(
        self,
        q: Int64,
        kv: Int64,
        ids: Int64,
        out: Int64,
        kv_rows: Int64,
        rows: Int32,
        scale_log2: Float32,
        bmm2_scale: Float32,
        request_of_row: Int64,
        block_table: Int64,
        block_table_stride: Int64,
        max_blocks: Int32,
        block_shift: Int32,
        block_rows: Int64,
        lse: Int64,
        kv_b: Int64,
        ids_b: Int64,
        kv_rows_b: Int64,
        scale_log2_b: Float32,
        bmm2_ratio_b: Float32,
        request_of_row_b: Int64,
        block_table_b: Int64,
        block_table_stride_b: Int64,
        max_blocks_b: Int32,
        block_shift_b: Int32,
        block_rows_b: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q,
            kv,
            ids,
            out,
            kv_rows,
            scale_log2,
            bmm2_scale,
            request_of_row,
            block_table,
            block_table_stride,
            max_blocks,
            block_shift,
            block_rows,
            Int64(0),
            lse,
            kv_b,
            ids_b,
            kv_rows_b,
            scale_log2_b,
            bmm2_ratio_b,
            request_of_row_b,
            block_table_b,
            block_table_stride_b,
            max_blocks_b,
            block_shift_b,
            block_rows_b,
        ).launch(
            grid=[CLUSTER, rows, 1],
            block=[self.warps * 32, 1, 1],
            cluster=[CLUSTER, 1, 1],
            stream=stream,
            use_pdl=True,
            max_number_threads=[self.warps * 32, 1, 1],
            min_blocks_per_mp=self.min_blocks,
        )


@ptx.ptx_arith((Float32, Float32, Float32, Float32))
def _mma_f16(a, b, c):
    """`mma.sync` m16n8k16, F16 inputs, FP32 accumulate."""
    code = (
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};"
    )
    return code, "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", (*a, *b, *c)


@ptx.ptx_arith((Uint32, Uint32))
def _e4m3x4_to_f16x4(w):
    """Four E4M3 codes of `w` as two F16x2 words (bytes 0-1, bytes 2-3), exact."""
    code = (
        "{ .reg .b16 l, h; mov.b32 {l, h}, $2; cvt.rn.f16x2.e4m3x2 $0, l; "
        "cvt.rn.f16x2.e4m3x2 $1, h; }"
    )
    return code, "=r,=r,r", (w,)


@ptx.ptx_arith(Uint32)
def _f16x2_f32(lo, hi):
    """Two FP32 values rounded to F16 (`lo` in bits 0-15)."""
    return "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f", (lo, hi)


@ptx.ptx_arith((Float32, Float32))
def _f16x2_to_f32x2(w):
    """The two F16 halves of `w` as FP32 (bits 0-15, bits 16-31), exact."""
    code = (
        "{ .reg .b16 l, h; mov.b32 {l, h}, $2; cvt.f32.f16 $0, l; cvt.f32.f16 $1, h; }"
    )
    return code, "=f,=f,r", (w,)


def _mma_e4m3_as_f16(a, bq, c0, c1):
    """`K Q^T` of one 32-wide k step as two F16 MMAs: `a` the E4M3 m16n8k32 A
    fragment, `bq` the four F16x2 B words (k 4 t4 .. +3, then 16 + 4 t4 .. +3 of
    head g); `c0` / `c1` the accumulators of the two halves."""
    a0l, a0h = _e4m3x4_to_f16x4(a[0])
    a1l, a1h = _e4m3x4_to_f16x4(a[1])
    a2l, a2h = _e4m3x4_to_f16x4(a[2])
    a3l, a3h = _e4m3x4_to_f16x4(a[3])
    c0 = _mma_f16((a0l, a1l, a0h, a1h), (bq[0], bq[1]), c0)
    c1 = _mma_f16((a2l, a3l, a2h, a3h), (bq[2], bq[3]), c1)
    return c0, c1


def _mma_e4m3_as_f16_chain(a, b, c):
    """One 32-wide k step of an E4M3 m16n8k32 MMA as two chained F16 MMAs (`b`:
    the four F16x2 B words as in `_mma_e4m3_as_f16`)."""
    a0l, a0h = _e4m3x4_to_f16x4(a[0])
    a1l, a1h = _e4m3x4_to_f16x4(a[1])
    a2l, a2h = _e4m3x4_to_f16x4(a[2])
    a3l, a3h = _e4m3x4_to_f16x4(a[3])
    c = _mma_f16((a0l, a1l, a0h, a1h), (b[0], b[1]), c)
    return _mma_f16((a2l, a3l, a2h, a3h), (b[2], b[3]), c)


@ptx.ptx_op((Uint32, Uint32))
def _ld_shared_v2_u32(addr):
    return "ld.shared.v2.u32 {$0, $1}, [$2];", "=r,=r,r", (addr,)


@ptx.ptx_arith((Uint32, Uint32, Uint32, Uint32))
def _e2m1x8_to_f16x8(w):
    """Eight E2M1 codes of `w` (byte i: elements 2 i in the low nibble, 2 i + 1) as
    four F16x2 words (word i from byte i), exact."""
    code = (
        "{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, $4; "
        "cvt.rn.f16x2.e2m1x2 $0, b0; cvt.rn.f16x2.e2m1x2 $1, b1; "
        "cvt.rn.f16x2.e2m1x2 $2, b2; cvt.rn.f16x2.e2m1x2 $3, b3; }"
    )
    return code, "=r,=r,=r,=r,r", (w,)


@ptx.ptx_arith(Uint32)
def _hmul2(a, b):
    """F16x2 product, round to nearest."""
    return "mul.rn.f16x2 $0, $1, $2;", "=r,r,r", (a, b)


@ptx.ptx_op()
def _st_shared_v2_u32(addr, a, b):
    return "st.shared.v2.b32 [$0], {$1, $2};", "r,r,r", (addr, Uint32(a), Uint32(b))


@ptx.ptx_arith((Uint32, Uint32))
def _e2m1_nibble_pairs(x, y):
    """Two tokens' E2M1 words -> (even, odd): byte i of `even` holds element 2 i of
    `x` (low nibble) and of `y` (high), `odd` element 2 i + 1."""
    code = (
        "{ .reg .b32 t; shl.b32 t, $3, 4; lop3.b32 $0, $2, t, 0x0F0F0F0F, 0xE4; "
        "shr.u32 t, $2, 4; lop3.b32 $1, t, $3, 0x0F0F0F0F, 0xE4; }"
    )
    return code, "=r,=r,r,r", (x, y)


@ptx.ptx_arith(Uint32)
def _e4m3_pair_f16x2(lo8, hi8):
    """E4M3 codes `lo8`, `hi8` (bits 0-7) as F16x2 (`lo8` in bits 0-15)."""
    code = (
        "{ .reg .b32 t; .reg .b16 h; prmt.b32 t, $1, $2, 0x40; cvt.u16.u32 h, t; "
        "cvt.rn.f16x2.e4m3x2 $0, h; }"
    )
    return code, "=r,r,r", (lo8, hi8)


@ptx.ptx_arith(Uint32)
def _bf16x2_to_f16x2(w):
    """Two BF16 values as F16x2 (same halves), saturating to the finite range."""
    code = (
        "{ .reg .b32 l, h; shl.b32 l, $1, 16; and.b32 h, $1, 0xFFFF0000; "
        "cvt.rn.satfinite.f16x2.f32 $0, h, l; }"
    )
    return code, "=r,r", (w,)


@ptx.ptx_arith(Float32)
def _ex2_ftz(a):
    """`ex2.approx.ftz.f32`: a subnormal result is 0 (as it is after the F16
    rounding of P anyway)."""
    return "ex2.approx.ftz.f32 $0, $1;", "=f,f", (a,)


@ptx.ptx_arith(Uint32)
def _hmul2_lo(a, s):
    """`a` times the low F16 of `s` in both halves, round to nearest."""
    code = (
        "{ .reg .b16 l, h; .reg .b32 b; mov.b32 {l, h}, $2; mov.b32 b, {l, l}; "
        "mul.rn.f16x2 $0, $1, b; }"
    )
    return code, "=r,r,r", (a, s)


@ptx.ptx_arith(Uint32)
def _hmul2_hi(a, s):
    """`a` times the high F16 of `s` in both halves, round to nearest."""
    code = (
        "{ .reg .b16 l, h; .reg .b32 b; mov.b32 {l, h}, $2; mov.b32 b, {h, h}; "
        "mul.rn.f16x2 $0, $1, b; }"
    )
    return code, "=r,r,r", (a, s)


@ptx.ptx_op(Uint32)
def _ld_global_u32_if(addr, pred):
    """32-bit global load executed only where `pred` holds (0 otherwise)."""
    code = (
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; "
        "@p ld.global.b32 $0, [$1]; }"
    )
    return code, "=r,l,r", (addr, Int32(pred))


@ptx.ptx_op(Uint32)
def _ld_shared_u8(addr):
    return "ld.shared.u8 $0, [$1];", "=r,r", (addr,)


@ptx.ptx_op()
def _bar_sync_named(bar_id, count):
    """`bar.sync` on named barrier `bar_id` among `count` threads."""
    return "bar.sync $0, $1;", "r,r", (Int32(bar_id), Int32(count))


S_TILE = 64  # list positions a streamed tile
S_QK_WARPS = 4  # a QK group: K Q^T and the softmax of a tile, 16 rows a warp
S_QK_GROUPS = 2  # warps 0-3 take the even tiles, warps 4-7 the odd ones
S_PV0 = S_QK_GROUPS * S_QK_WARPS  # warps 8-15: V P of every tile, 64 dims a warp
S_PV_WARPS = 8
S_PRODUCER = S_PV0 + S_PV_WARPS  # warps 16-19: the gathers, 16 rows a warp
S_GATHER_WARPS = S_TILE // TOKENS_PER_WARP
S_THREADS = (S_PRODUCER + S_GATHER_WARPS) * 32
S_P_PITCH = 2 * S_TILE + 16  # bytes per head row of P (F16)
S_P_SLOTS = 4  # tiles whose P is in flight (two being formed, two being consumed)
# nvfp4_ds_mla rows (352 B): 512 E2M1 NoPE values (element 2 i in the low nibble of
# byte i), 64 E4M3 RoPE values at byte 256, and one E4M3 scale per 16 NoPE values at
# byte 320: block s's at byte 320 + 8 (s % 4) + s // 4
NVFP4_ROW = 352
NVFP4_ROPE = 256
NVFP4_SF = 320
NVFP4_PITCH = NVFP4_ROW + 16  # shared-memory pitch of a gathered row
NVFP4_Q_ROW = 2 * QK_DIM  # a BF16 q row
NVFP4_Q_PITCH = 2 * QK_DIM + 64  # F16 q rows (conflict-free 16-byte loads)
# the PV warps' A rows g / g + 8 of MMA u = 2 pr + eo: dims 8 g + NVFP4_PV_DIM[u] / + 2
# of the warp's 64 (one 4-byte word of a row a lane)
NVFP4_PV_DIM = (0, 1, 4, 5)


class SparseMlaDecodeStreamed:
    """Sparse MLA decode for batches past one 16-CTA cluster per row: the inputs,
    outputs and call arguments of `SparseMlaDecode` (one bank) /
    `SparseMlaDecodeBanks` (`window` > 0), with `splits` CTAs per row that each
    stream `2048 / (64 splits)` tiles of 64 list positions.

    Structure: one cluster of `splits` CTAs per row (`splits = 1`: no cluster);
    CTA `c` takes the row's tiles `j = t * splits + c`, positions `[64 j, 64 j +
    64)`. At the start every thread maps and validates its share of the CTA's ids
    into shared memory (`-1`: not selected). The CTA's warps then work on
    different tiles at once, handing them over on mbarriers:

      * warps 16-19 gather tile `t` into stage `t % stages` once the PV warps
        have released it (one bulk copy per selected row, 16 rows a warp; other rows
        zero-filled);
      * warps 0-3 (even tiles) and 4-7 (odd tiles) compute `K Q^T` of a tile, 16
        rows a warp, its maximum `m_t` (base 2) and `P = 2^(s - m_t + 8)` (F16),
        and each warp's sum of P;
      * warps 8-15 merge the tiles in order into their 64 output dims: with the
        running maximum `M`, `acc = 2^(M_old - M) acc + 2^(m_t - M) V^T P^T` and
        the same for the running sum `L`.

    The E4M3 MMAs run as F16 `mma.sync` (E4M3 -> F16 is exact; SM103 runs E4M3
    `mma.sync` that way anyway): K and V fragments are converted once per use, q
    once per CTA. The sums count the F16-rounded P. The cluster's partials are merged
    as `SparseMlaDecode` merges its 16 (owner CTA per `512 / splits` dims,
    `st.async` into its shared memory, fixed source order).

    Two-bank form: each CTA's `window / splits` window ids of cache B follow its
    prefix tiles as more tiles (padded with `-1`); their scores use bank B's
    `scale_log2` and their P is stored times `bmm2_B / bmm2_A` (the sums take the
    unscaled P; F16 holds it for ratios below 255), so both banks share one
    accumulator.

    NVFP4 form (`nvfp4`, the nvfp4_ds_mla cache): 352-byte rows (`NVFP4_*`), the
    query BF16 with `q_heads` heads a row (the 8 real ones first; converted to F16
    once per CTA, saturating), page-relative physical ids (`page << block_shift |
    offset`, pages `block_rows` rows apart). The QK warps dequantize their K
    fragments in registers (E2M1 -> F16 times the block's E4M3 scale, exact); the PV
    warps build their V^T fragments from the codes directly, pairing two tokens'
    nibbles of a dim into one F16x2 word (`pv_nvfp4`). The gather warps issue the
    first `head_tiles()` tiles straight from the global ids while the other warps
    stage the ids and q. A QK group's P are relative to its running maximum rather
    than the tile's, so the PV warps accumulate each group's tiles straight into an
    accumulator of their own, rescaled only when that maximum grows, and merge the
    two after the loop; with one CTA a row they store the result from registers. LSE
    and outputs as above.

    Ordering: as `SparseMlaDecode`; besides, a gather warp zero-fills before its
    release arrive on the stage, and fences the async proxy after zero-filling a row
    that a later bulk copy rewrites; the QK warps acquire a stage's rows on its
    mbarrier and pass them (with P) to the PV warps through the P mbarriers, which
    release the stage and the P slot after their last read.
    """

    def __init__(
        self,
        splits: int,
        logical_ids: bool = False,
        early_trigger: bool = True,
        lse_base2: bool = False,
        window: int = 0,
        stages: int = 5,
        nvfp4: bool = False,
        q_heads: int = HEADS,
    ):
        if splits not in (1, 2, 4, 8, 16):
            raise ValueError(f"splits must be 1, 2, 4, 8 or 16, got {splits}")
        if window % splits:
            raise ValueError(f"window {window} does not split over {splits} CTAs")
        self.splits = splits
        self.stages = stages
        self.nvfp4 = nvfp4
        # NVFP4 cache: the query is BF16, rows of ``q_heads`` heads (real heads
        # first), and the physical ids are page-relative (page << block_shift |
        # offset, the pages ``block_rows`` rows apart)
        self.q_heads = q_heads
        self.q_row = NVFP4_Q_ROW if nvfp4 else QK_DIM
        # cache rows: 576 E4M3 bytes, or nvfp4_ds_mla's 352 (see NVFP4_*)
        self.row_bytes = NVFP4_ROW if nvfp4 else QK_DIM
        self.row_pitch = NVFP4_PITCH if nvfp4 else ROW_BYTES
        self.threads = S_THREADS
        self.n_tiles = TOPK // (splits * S_TILE)
        self.logical_ids = logical_ids
        self.early_trigger = early_trigger
        self.lse_base2 = lse_base2
        self.window = window
        self.win_per_cta = window // splits
        self.win_tiles = -(-self.win_per_cta // S_TILE)
        self.all_tiles = self.n_tiles + self.win_tiles
        self.dims_per_cta = V_DIM // splits
        # dims a thread of the combine's owner loop takes a step (1, 2 or 4)
        self.owner_vec = min(
            v
            for v in (1, 2, 4)
            if v == 4 or HEADS * self.dims_per_cta // v <= S_THREADS
        )
        self.stage_bytes = S_TILE * self.row_pitch
        # q (E4M3, or BF16) lands in the last stage, read once before any gather
        # into it
        self.off_q = (stages - 1) * self.stage_bytes
        assert HEADS * max(ROW_BYTES, self.q_row) <= self.stage_bytes
        # q in F16: the QK MMAs' B fragments (E4M3 cache), or rows of 576 (NVFP4)
        self.off_qf = stages * self.stage_bytes
        qf_bytes = HEADS * NVFP4_Q_PITCH if nvfp4 else QK_STEPS * 32 * 16
        self.off_p = self.off_qf + qf_bytes
        self.off_mt = self.off_p + S_P_SLOTS * HEADS * S_P_PITCH
        self.off_lt = self.off_mt + S_P_SLOTS * HEADS * 4
        self.off_red = self.off_lt + S_P_SLOTS * S_QK_WARPS * HEADS * 4
        self.off_ids = self.off_red + S_QK_GROUPS * 2 * S_QK_WARPS * HEADS * 4
        self.off_fin = self.off_ids + self.all_tiles * S_TILE * 4
        self.off_stats = self.off_fin + 2 * HEADS * 4
        self.off_bar = self.off_stats + splits * 2 * HEADS * 4
        # mbarriers: full[stages], empty[stages], pfull[slots], pempty[slots], q,
        # combine
        self.bar_full = 0
        self.bar_empty = stages
        self.bar_pfull = 2 * stages
        self.bar_pempty = 2 * stages + S_P_SLOTS
        self.bar_q = 2 * stages + 2 * S_P_SLOTS
        self.bar_combine = self.bar_q + 1
        end = self.off_bar + (self.bar_combine + 1) * 8
        # the partials' landing buffer: its own region with a cluster (peers push
        # while this CTA may still stream), else the stages (free after the loop)
        self.off_recv = -(-end // 16) * 16 if splits > 1 else 0
        self.smem_bytes = max(end, self.off_recv + V_DIM * HEADS * 4)
        self.recv_bytes = splits * (self.dims_per_cta * HEADS + 2 * HEADS) * 4
        assert self.smem_bytes <= 227 * 1024, self.smem_bytes

    @cute.jit
    def __call__(
        self,
        q: Int64,
        kv: Int64,
        ids: Int64,
        out: Int64,
        kv_rows: Int64,
        rows: Int32,
        scale_log2: Float32,
        bmm2_scale: Float32,
        request_of_row: Int64,
        block_table: Int64,
        block_table_stride: Int64,
        max_blocks: Int32,
        block_shift: Int32,
        block_rows: Int64,
        phys_out: Int64,
        lse: Int64,
        stream: cuda.CUstream,
    ):
        self.launch(
            (q, kv, ids, out, kv_rows, scale_log2, bmm2_scale),
            (request_of_row, block_table, block_table_stride, max_blocks),
            (block_shift, block_rows, phys_out, lse),
            SparseMlaDecode.no_window(),
            rows,
            stream,
        )

    @cute.jit
    def launch(self, a, b, c, win, rows: Int32, stream: cuda.CUstream):
        if cutlass.const_expr(self.splits > 1):
            self.kernel(*a, *b, *c, *win).launch(
                grid=[self.splits, rows, 1],
                block=[S_THREADS, 1, 1],
                cluster=[self.splits, 1, 1],
                stream=stream,
                use_pdl=True,
                max_number_threads=[S_THREADS, 1, 1],
                min_blocks_per_mp=1,
            )
        else:
            self.kernel(*a, *b, *c, *win).launch(
                grid=[1, rows, 1],
                block=[S_THREADS, 1, 1],
                stream=stream,
                use_pdl=True,
                max_number_threads=[S_THREADS, 1, 1],
                min_blocks_per_mp=1,
            )

    @cute.kernel
    def kernel(
        self,
        q: Int64,
        kv: Int64,
        ids: Int64,
        out: Int64,
        kv_rows: Int64,
        scale_log2: Float32,
        bmm2_scale: Float32,
        request_of_row: Int64,
        block_table: Int64,
        block_table_stride: Int64,
        max_blocks: Int32,
        block_shift: Int32,
        block_rows: Int64,
        phys_out: Int64,
        lse: Int64,
        kv_b: Int64,
        ids_b: Int64,
        kv_rows_b: Int64,
        scale_log2_b: Float32,
        bmm2_ratio_b: Float32,
        request_of_row_b: Int64,
        block_table_b: Int64,
        block_table_stride_b: Int64,
        max_blocks_b: Int32,
        block_shift_b: Int32,
        block_rows_b: Int64,
    ):
        splits = self.splits
        tid_, _, _ = cute.arch.thread_idx()
        crank_, r_, _ = cute.arch.block_idx()
        tid = Int32(tid_)
        crank = Int32(crank_)
        r = Int32(r_)
        warp = tid // 32
        lane = tid % 32
        g = lane // 4
        t4 = lane % 4

        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout(self.smem_bytes), byte_alignment=128
        )
        base = ptx.shared_address(buf.iterator)
        s_kv = base
        s_q = base + self.off_q
        s_qf = base + self.off_qf
        s_p = base + self.off_p
        s_mt = base + self.off_mt
        s_lt = base + self.off_lt
        s_red = base + self.off_red
        s_ids = base + self.off_ids
        s_fin = base + self.off_fin
        s_stats = base + self.off_stats
        s_bar = base + self.off_bar
        s_recv = base + self.off_recv

        if tid == 0:
            for i in cutlass.range_constexpr(self.stages):
                ptx.mbarrier_init(s_bar + (self.bar_full + i) * 8, S_GATHER_WARPS)
                ptx.mbarrier_init(s_bar + (self.bar_empty + i) * 8, S_PV_WARPS)
            for i in cutlass.range_constexpr(S_P_SLOTS):
                ptx.mbarrier_init(s_bar + (self.bar_pfull + i) * 8, S_QK_WARPS)
                ptx.mbarrier_init(s_bar + (self.bar_pempty + i) * 8, S_PV_WARPS)
            ptx.mbarrier_init(s_bar + self.bar_q * 8, 1)
            ptx.mbarrier_init(s_bar + self.bar_combine * 8, 1)
            ptx.fence_mbarrier_init_release_cluster()
            if cutlass.const_expr(splits > 1):
                # owner side of the combine: expect every peer's partial before the
                # co-start
                ptx.mbarrier_arrive_expect_tx(
                    s_bar + self.bar_combine * 8, self.recv_bytes, ".release.cluster"
                )
            ptx.fence_proxy_async_shared_cta()
        ptx.sync_threads()
        if cutlass.const_expr(splits > 1):
            ptx.cluster_arrive_relaxed()

        ptx.pdl_wait()
        if cutlass.const_expr(self.early_trigger):
            ptx.pdl_launch_dependents()
        ptx.fence_proxy_async_global()

        # q rows (8 x 576 B, or 8 x 1152 B of BF16), warp 0
        if warp == 0:
            if lane == 0:
                ptx.mbarrier_arrive_expect_tx(
                    s_bar + self.bar_q * 8, HEADS * self.q_row, ".release.cta"
                )
            cute.arch.sync_warp()
            if lane < HEADS:
                if cutlass.const_expr(self.nvfp4):
                    src = q + (Int64(r) * self.q_heads + Int64(lane)) * NVFP4_Q_ROW
                    ptx.bulk_copy_g2s(
                        s_q + lane * NVFP4_Q_ROW,
                        src,
                        NVFP4_Q_ROW,
                        s_bar + self.bar_q * 8,
                    )
                else:
                    src = q + (Int64(r) * HEADS + Int64(lane)) * QK_DIM
                    ptx.bulk_copy_g2s(
                        s_q + lane * ROW_BYTES, src, QK_DIM, s_bar + self.bar_q * 8
                    )

        if cutlass.const_expr(self.nvfp4):
            # NVFP4 cache: the gather warps start on the first tiles from the global
            # ids; the other warps map this CTA's ids into shared memory and convert
            # q's BF16 rows to F16 rows (the QK warps take 8 dims a lane)
            if warp >= S_PRODUCER:
                self.produce_head(
                    s_kv,
                    s_bar,
                    warp - S_PRODUCER,
                    lane,
                    r,
                    crank,
                    (kv, ids, kv_rows, request_of_row, block_table),
                    (block_table_stride, max_blocks, block_shift, block_rows),
                )
            else:
                self.load_ids(
                    s_ids,
                    tid,
                    r,
                    crank,
                    (kv, ids, kv_rows, request_of_row, block_table),
                    (block_table_stride, max_blocks, block_shift, block_rows, phys_out),
                    (kv_b, ids_b, kv_rows_b, request_of_row_b, block_table_b),
                    (block_table_stride_b, max_blocks_b, block_shift_b, block_rows_b),
                    S_PRODUCER * 32,
                )
                ptx.mbarrier_wait_parity(s_bar + self.bar_q * 8, 0, ".acquire.cta")
                for e0 in cutlass.range_constexpr(
                    0, HEADS * QK_DIM // 4, S_PRODUCER * 32
                ):
                    e = e0 + tid
                    if e < HEADS * QK_DIM // 4:
                        h = e // (QK_DIM // 4)
                        c = e % (QK_DIM // 4)
                        w0, w1 = _ld_shared_v2_u32(s_q + h * NVFP4_Q_ROW + c * 8)
                        _st_shared_v2_u32(
                            s_qf + h * NVFP4_Q_PITCH + c * 8,
                            _bf16x2_to_f16x2(w0),
                            _bf16x2_to_f16x2(w1),
                        )
            _bar_sync_named(BAR_EARLY, S_THREADS)
        else:
            # this CTA's ids: mapped, validated (-1: none) into shared memory
            self.load_ids(
                s_ids,
                tid,
                r,
                crank,
                (kv, ids, kv_rows, request_of_row, block_table),
                (block_table_stride, max_blocks, block_shift, block_rows, phys_out),
                (kv_b, ids_b, kv_rows_b, request_of_row_b, block_table_b),
                (block_table_stride_b, max_blocks_b, block_shift_b, block_rows_b),
            )
            # q as the F16 B fragments of the QK MMAs: entry (k step ks, lane (g,
            # t4)) = q[g][32 ks + 4 t4 .. +3], q[g][32 ks + 16 + 4 t4 .. +3]
            ptx.mbarrier_wait_parity(s_bar + self.bar_q * 8, 0, ".acquire.cta")
            for e0 in cutlass.range_constexpr(0, QK_STEPS * 32, S_THREADS):
                e = e0 + tid
                if e < QK_STEPS * 32:
                    ks = e // 32
                    eg = (e % 32) // 4
                    et = e % 4
                    qrow = s_q + eg * ROW_BYTES + ks * 32 + et * 4
                    w0, w1 = _e4m3x4_to_f16x4(ptx.ld_shared_u32(qrow))
                    w2, w3 = _e4m3x4_to_f16x4(ptx.ld_shared_u32(qrow + 16))
                    ptx.st_shared_v4(s_qf + e * 16, (w0, w1, w2, w3))
            ptx.sync_threads()

        zero = Float32(0.0)
        ninf = Float32(NEG_INF)
        acc = cute.make_rmem_tensor((2, 2, 4), Float32)
        for pr in cutlass.range_constexpr(2):
            for eo in cutlass.range_constexpr(2):
                for k in cutlass.range_constexpr(4):
                    acc[pr, eo, k] = zero
        m0 = ninf
        m1 = ninf
        l0 = zero
        l1 = zero
        if warp >= S_PRODUCER:
            self.produce(
                s_kv, s_ids, s_bar, kv, kv_b, warp - S_PRODUCER, lane, self.head_tiles()
            )
        elif warp < S_PV0:
            self.scores(
                s_kv,
                s_ids,
                s_qf,
                s_p,
                s_mt,
                s_lt,
                s_red,
                s_bar,
                scale_log2,
                scale_log2_b,
                bmm2_ratio_b,
                warp // S_QK_WARPS,
                warp % S_QK_WARPS,
                lane,
            )
        else:
            m0, m1, l0, l1 = self.values(
                acc, s_kv, s_p, s_mt, s_lt, s_bar, warp - S_PV0, lane
            )
            if (warp == S_PV0) & (g == 0):
                ptx.st_shared_v2_f32(s_fin + (2 * t4) * 4, m0, m1)
                ptx.st_shared_v2_f32(s_fin + (HEADS + 2 * t4) * 4, l0, l1)
        ptx.sync_threads()

        dpc = self.dims_per_cta
        pvw = warp - S_PV0
        is_pv = (warp >= S_PV0) & (warp < S_PRODUCER)
        if cutlass.const_expr(splits > 1):
            # combine: push this CTA's partials into the owners' shared memory
            ptx.cluster_wait_acquire()
            if is_pv:
                for pr in cutlass.range_constexpr(2):
                    for eo in cutlass.range_constexpr(2):
                        # rows g and g + 8 have one owner (an aligned 32 / 8 dims)
                        d, hi = self.acc_dims(pvw, pr, eo, g)
                        dst = d // dpc
                        ld = d % dpc
                        rrecv = ptx.mapa_shared_cluster(
                            s_recv + crank * (dpc * HEADS * 4), dst
                        )
                        rbar = ptx.mapa_shared_cluster(
                            s_bar + self.bar_combine * 8, dst
                        )
                        ptx.st_async_v2_f32(
                            rrecv + (ld * HEADS + 2 * t4) * 4,
                            acc[pr, eo, 0],
                            acc[pr, eo, 1],
                            rbar,
                        )
                        ptx.st_async_v2_f32(
                            rrecv + ((ld + hi) * HEADS + 2 * t4) * 4,
                            acc[pr, eo, 2],
                            acc[pr, eo, 3],
                            rbar,
                        )
            if tid < splits * 2 * HEADS:
                dst = tid // (2 * HEADS)
                v = ptx.ld_shared_f32(s_fin + (tid % (2 * HEADS)) * 4)
                remote = ptx.mapa_shared_cluster(
                    s_stats + (crank * 2 * HEADS + tid % (2 * HEADS)) * 4, dst
                )
                ptx.st_async_f32(
                    remote,
                    v,
                    ptx.mapa_shared_cluster(s_bar + self.bar_combine * 8, dst),
                )
            ptx.mbarrier_wait_parity(
                s_bar + self.bar_combine * 8, 0, ".acquire.cluster"
            )
            ptx.cluster_arrive_relaxed()
        elif cutlass.const_expr(self.nvfp4):
            # one CTA a row (NVFP4): each PV lane stores its dims from registers
            if is_pv:
                self.store_rows(
                    acc, (m0, m1, l0, l1), pvw, lane, r, out, lse, bmm2_scale
                )
        else:
            if is_pv:
                for pr in cutlass.range_constexpr(2):
                    for eo in cutlass.range_constexpr(2):
                        ld, hi = self.acc_dims(pvw, pr, eo, g)
                        ptx.st_shared_v2_f32(
                            s_recv + (ld * HEADS + 2 * t4) * 4,
                            acc[pr, eo, 0],
                            acc[pr, eo, 1],
                        )
                        ptx.st_shared_v2_f32(
                            s_recv + ((ld + hi) * HEADS + 2 * t4) * 4,
                            acc[pr, eo, 2],
                            acc[pr, eo, 3],
                        )
            s_stats = s_fin  # one source: its (m, l) as the owner reads them
            ptx.sync_threads()

        if cutlass.const_expr((splits > 1) or not self.nvfp4):
            # owner: rescale and sum the partials of its dims, ``vec`` consecutive dims
            # of one head a thread and step (S_THREADS is a multiple of HEADS, so a
            # thread's head and its per-source weights are fixed); ``vec`` keeps the
            # elements to one step where they allow
            h = tid % HEADS
            mi = [
                ptx.ld_shared_f32(s_stats + (i * 2 * HEADS + h) * 4)
                for i in range(splits)
            ]
            mx = ninf
            for i in cutlass.range_constexpr(splits):
                mx = ptx.max_nan(mx, mi[i])
            # every source empty: weights 0 (as the skipped sums of an empty head)
            mxs = mx
            if mx == ninf:
                mxs = zero
            wi = [ptx.ex2_approx(ptx.sub_rn(mi[i], mxs)) for i in range(splits)]
            lsum = Float32(0.0)
            for i in cutlass.range_constexpr(splits):
                lsum = ptx.fma_rn(
                    wi[i],
                    ptx.ld_shared_f32(s_stats + ((i * 2 + 1) * HEADS + h) * 4),
                    lsum,
                )
            rs = Float32(0.0)
            if lsum != Float32(0.0):
                rs = ptx.div_rn(bmm2_scale, lsum)
            vec = self.owner_vec
            for e0 in cutlass.range_constexpr(0, HEADS * dpc // vec, S_THREADS):
                e = e0 + tid
                if e < HEADS * dpc // vec:
                    ld = (e // HEADS) * vec
                    res = []
                    for j in cutlass.range_constexpr(vec):
                        a = Float32(0.0)
                        for i in cutlass.range_constexpr(splits):
                            a = ptx.fma_rn(
                                wi[i],
                                ptx.ld_shared_f32(
                                    s_recv + ((i * dpc + ld + j) * HEADS + h) * 4
                                ),
                                a,
                            )
                        v = Float32(0.0)
                        if lsum != Float32(0.0):
                            v = ptx.mul_rn(a, rs)
                        res.append(v)
                    at = (Int64(r) * HEADS + Int64(h)) * V_DIM + Int64(crank * dpc + ld)
                    dst_addr = out + at * 2
                    if cutlass.const_expr(vec == 1):
                        ptx.st_global_b16(dst_addr, ptx.cvt_rn_bf16_f32(res[0]))
                    elif cutlass.const_expr(vec == 2):
                        ptx.st_global_u32(
                            dst_addr, ptx.cvt_rn_bf16x2_f32(res[0], res[1])
                        )
                    else:
                        ptx.st_global_v2(
                            dst_addr,
                            ptx.cvt_rn_bf16x2_f32(res[0], res[1]),
                            ptx.cvt_rn_bf16x2_f32(res[2], res[3]),
                        )
            if lse != Int64(0):  # noqa: SIM102
                if (crank == 0) & (tid < HEADS):
                    lse_v = ninf
                    if lsum != Float32(0.0):
                        lse_v = ptx.add_rn(
                            ptx.sub_rn(mx, Float32(8.0)), _lg2_approx(lsum)
                        )
                        if cutlass.const_expr(not self.lse_base2):
                            lse_v = ptx.mul_rn(lse_v, Float32(LN2))
                    ptx.st_global_f32(lse + (Int64(r) * HEADS + Int64(h)) * 4, lse_v)
        ptx.fence_proxy_async_global()
        if cutlass.const_expr(splits > 1):
            ptx.cluster_wait_acquire()

    # ------------------------------------------------------------------ roles
    @cute.jit
    def produce(self, s_kv, s_ids, s_bar, kv, kv_b, gw, lane, u0=0):
        """Warps 16-19 (`gw` = warp - 16): rows `[16 gw, +16)` of tiles `u0, u0 +
        1, ...` into stage `u % stages` once the PV warps released it
        (`copy_rows`)."""
        stages = self.stages
        for u in cutlass.range(u0, self.all_tiles, unroll=1):
            st = u % stages
            if u >= stages:
                ptx.mbarrier_wait_parity(
                    s_bar + (self.bar_empty + st) * 8,
                    (u // stages + 1) % 2,
                    ".acquire.cta",
                )
            src = kv
            if cutlass.const_expr(self.window):  # noqa: SIM102
                if u >= self.n_tiles:
                    src = kv_b
            k = gw * TOKENS_PER_WARP + lane
            tok = Int32(-1)
            if lane < TOKENS_PER_WARP:
                tok = Int32(ptx.ld_shared_u32(s_ids + (u * S_TILE + k) * 4))
            self.copy_rows(s_kv, s_bar, src, u, k, tok, lane)

    def head_tiles(self):
        """Tiles the NVFP4 gather warps issue during the set-up, from the global ids
        (`produce_head`): stages - 1, the last one holding q until it is
        converted."""
        return min(self.stages - 1, self.n_tiles) if self.nvfp4 else 0

    @cute.jit
    def produce_head(self, s_kv, s_bar, gw, lane, r, crank, bank_a, map_a):
        """NVFP4, during the set-up: rows `[16 gw, +16)` of the first
        `head_tiles()` tiles, their ids read, mapped and validated here (as
        `load_ids` does for shared memory), copied as `produce` does."""
        kv, ids, kv_rows, request_of_row, block_table = bank_a
        block_table_stride, max_blocks, block_shift, block_rows = map_a
        k = gw * TOKENS_PER_WARP + lane
        req = Int32(0)
        if cutlass.const_expr(self.logical_ids):
            req = ptx.ld_global_s32(request_of_row + Int64(r) * 4)
        # every tile's id first (the loads in flight together), then map and copy
        toks = []
        for u in cutlass.range_constexpr(self.head_tiles()):
            tok = Int32(-1)
            if lane < TOKENS_PER_WARP:
                j = (u * self.splits + crank) * S_TILE + k
                tok = ptx.ld_global_s32(ids + (Int64(r) * TOPK + Int64(j)) * 4)
            toks.append(tok)
        if cutlass.const_expr(self.logical_ids):
            toks = self.map_rows(
                toks,
                req,
                block_table,
                block_table_stride,
                max_blocks,
                block_shift,
                block_rows,
            )
        for u in cutlass.range_constexpr(self.head_tiles()):
            tok = toks[u]
            if cutlass.const_expr(not self.logical_ids):
                tok = self.page_row(tok, block_shift, block_rows)
            if (tok < 0) | (Int64(tok) >= kv_rows):
                tok = Int32(-1)
            toks[u] = tok
        for u in cutlass.range_constexpr(self.head_tiles()):
            self.copy_rows(s_kv, s_bar, kv, u, k, toks[u], lane)

    @cute.jit
    def copy_rows(self, s_kv, s_bar, src, u, k, tok, lane):
        """Row `k` of tile `u` into its stage (lane `i < 16`: one bulk copy of
        cache row `tok`, zeros for -1), then a release arrive with the warp's
        bytes."""
        st = u % self.stages
        full = s_bar + (self.bar_full + st) * 8
        ok = tok >= 0
        nbytes = (
            Int32(cute.arch.popc(Uint32(cute.arch.vote_ballot_sync(ok))))
            * self.row_bytes
        )
        dst = s_kv + st * self.stage_bytes + k * self.row_pitch
        if ok:
            ptx.bulk_copy_g2s(
                dst, src + Int64(tok) * self.row_bytes, self.row_bytes, full
            )
        else:
            if lane < TOKENS_PER_WARP:
                zero4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                for c in cutlass.range_constexpr(self.row_bytes // 16):
                    ptx.st_shared_v4(dst + c * 16, zero4)
                # a later bulk copy into this row (async proxy) after these stores
                ptx.fence_proxy_async_shared_cta()
        cute.arch.sync_warp()
        if lane == 0:
            ptx.mbarrier_arrive_expect_tx(full, nbytes, ".release.cta")

    @cute.jit
    def scores(
        self,
        s_kv,
        s_ids,
        s_qf,
        s_p,
        s_mt,
        s_lt,
        s_red,
        s_bar,
        scale_log2,
        scale_log2_b,
        bmm2_ratio_b,
        gi,
        wq,
        lane,
    ):
        """QK group `gi` (tiles `gi, gi + 2, ...`), warp `wq` of it: `K Q^T` of
        rows `[16 wq, +16)`, the tile maximum (over the group, named barrier `1 +
        gi`), F16 `P = 2^(s - m_t + 8)` and this warp's sum of P, into the tile's
        P slot. NVFP4: `m_t` is the group's running maximum (over its tiles so
        far), which is what the tile publishes."""
        stages = self.stages
        g = lane // 4
        t4 = lane % 4
        ninf = Float32(NEG_INF)
        zero = Float32(0.0)
        # NVFP4: the group's running maximum
        gm0 = ninf
        gm1 = ninf
        for t in cutlass.range(gi, self.all_tiles, S_QK_GROUPS, unroll=1):
            st = t % stages
            slot = t % S_P_SLOTS
            scale = scale_log2
            pmul = Float32(1.0)
            if cutlass.const_expr(self.window):  # noqa: SIM102
                if t >= self.n_tiles:
                    scale = scale_log2_b
                    pmul = bmm2_ratio_b
            tok = Int32(-1)
            if lane < TOKENS_PER_WARP:
                tok = Int32(
                    ptx.ld_shared_u32(
                        s_ids + (t * S_TILE + wq * TOKENS_PER_WARP + lane) * 4
                    )
                )
            vmask = Uint32(cute.arch.vote_ballot_sync(tok >= 0))
            ptx.mbarrier_wait_parity(
                s_bar + (self.bar_full + st) * 8, (t // stages) % 2, ".acquire.cta"
            )
            s_stage = s_kv + st * self.stage_bytes
            ch = [(zero, zero, zero, zero) for _ in range(4)]
            if cutlass.const_expr(self.nvfp4):
                ch = self.qk_nvfp4(s_stage, s_qf, wq, lane, ch)
            else:
                row = wq * TOKENS_PER_WARP + (lane % 8) + ((lane // 8) % 2) * 8
                ka = s_stage + row * ROW_BYTES + (lane // 16) * 16
                for ks in cutlass.range_constexpr(QK_STEPS):
                    a = ptx.ldmatrix_x4(ka + ks * 32)
                    bq = ptx.ld_shared_v4(s_qf + (ks * 32 + lane) * 16)
                    e = (ks % 2) * 2
                    ch[e], ch[e + 1] = _mma_e4m3_as_f16(a, bq, ch[e], ch[e + 1])
            sc = [
                ptx.add_rn(
                    ptx.add_rn(ch[0][k], ch[2][k]), ptx.add_rn(ch[1][k], ch[3][k])
                )
                for k in range(4)
            ]
            v0 = (vmask >> Uint32(g)) & Uint32(1)
            v1 = (vmask >> Uint32(g + 8)) & Uint32(1)
            s0 = ninf
            s1 = ninf
            s2 = ninf
            s3 = ninf
            if v0 != Uint32(0):
                s0 = ptx.mul_rn(scale, sc[0])
                s1 = ptx.mul_rn(scale, sc[1])
            if v1 != Uint32(0):
                s2 = ptx.mul_rn(scale, sc[2])
                s3 = ptx.mul_rn(scale, sc[3])
            mx0 = ptx.max_nan(ninf, ptx.max_nan(s0, s2))
            mx1 = ptx.max_nan(ninf, ptx.max_nan(s1, s3))
            for o in cutlass.range_constexpr(2, 5):
                mx0 = ptx.max_nan(mx0, cute.arch.shuffle_sync_bfly(mx0, 1 << o))
                mx1 = ptx.max_nan(mx1, cute.arch.shuffle_sync_bfly(mx1, 1 << o))
            # the group's warp maxima, double-buffered over its tiles
            red = s_red + (gi * 2 + (t // S_QK_GROUPS) % 2) * (S_QK_WARPS * HEADS * 4)
            if g == 0:
                ptx.st_shared_v2_f32(red + (wq * HEADS + 2 * t4) * 4, mx0, mx1)
            _bar_sync_named(1 + gi, S_QK_WARPS * 32)
            m0 = ninf
            m1 = ninf
            for w in cutlass.range_constexpr(S_QK_WARPS):
                a0, a1 = ptx.ld_shared_v2_f32(red + (w * HEADS + 2 * t4) * 4)
                m0 = ptx.max_nan(m0, a0)
                m1 = ptx.max_nan(m1, a1)
            if cutlass.const_expr(self.nvfp4):
                gm0 = ptx.max_nan(gm0, m0)
                gm1 = ptx.max_nan(gm1, m1)
                m0 = gm0
                m1 = gm1
            ms0 = m0
            ms1 = m1
            if m0 == ninf:
                ms0 = zero
            if m1 == ninf:
                ms1 = zero
            eight = Float32(8.0)
            p00 = _ex2_ftz(ptx.add_rn(ptx.sub_rn(s0, ms0), eight))
            p01 = _ex2_ftz(ptx.add_rn(ptx.sub_rn(s1, ms1), eight))
            p10 = _ex2_ftz(ptx.add_rn(ptx.sub_rn(s2, ms0), eight))
            p11 = _ex2_ftz(ptx.add_rn(ptx.sub_rn(s3, ms1), eight))
            # the sums count the F16-rounded P; the stored P carries the bank's ratio
            # (two-bank form)
            h0 = _f16x2_f32(p00, p01)
            h1 = _f16x2_f32(p10, p11)
            f00, f01 = _f16x2_to_f32x2(h0)
            f10, f11 = _f16x2_to_f32x2(h1)
            if cutlass.const_expr(self.window):
                h0 = _f16x2_f32(ptx.mul_rn(p00, pmul), ptx.mul_rn(p01, pmul))
                h1 = _f16x2_f32(ptx.mul_rn(p10, pmul), ptx.mul_rn(p11, pmul))
            ls0 = ptx.add_rn(f00, f10)
            ls1 = ptx.add_rn(f01, f11)
            for o in cutlass.range_constexpr(2, 5):
                ls0 = ptx.add_rn(ls0, cute.arch.shuffle_sync_bfly(ls0, 1 << o))
                ls1 = ptx.add_rn(ls1, cute.arch.shuffle_sync_bfly(ls1, 1 << o))
            # the slot was read by the PV warps for tile t - slots
            if t >= S_P_SLOTS:
                ptx.mbarrier_wait_parity(
                    s_bar + (self.bar_pempty + slot) * 8,
                    (t // S_P_SLOTS + 1) % 2,
                    ".acquire.cta",
                )
            sp = s_p + slot * (HEADS * S_P_PITCH)
            at = (2 * t4) * S_P_PITCH + (wq * TOKENS_PER_WARP + g) * 2
            ptx.st_shared_b16(sp + at, Uint16(h0 & Uint32(0xFFFF)))
            ptx.st_shared_b16(sp + at + S_P_PITCH, Uint16(h0 >> Uint32(16)))
            ptx.st_shared_b16(sp + at + 16, Uint16(h1 & Uint32(0xFFFF)))
            ptx.st_shared_b16(sp + at + S_P_PITCH + 16, Uint16(h1 >> Uint32(16)))
            if g == 0:
                ptx.st_shared_v2_f32(
                    s_lt + ((slot * S_QK_WARPS + wq) * HEADS + 2 * t4) * 4, ls0, ls1
                )
                if wq == 0:
                    ptx.st_shared_v2_f32(s_mt + (slot * HEADS + 2 * t4) * 4, m0, m1)
            cute.arch.sync_warp()
            if lane == 0:
                ptx.mbarrier_arrive(s_bar + (self.bar_pfull + slot) * 8, ".release.cta")

    @cute.jit
    def values(self, acc, s_kv, s_p, s_mt, s_lt, s_bar, pvw, lane):
        """Warps 8-15 (`pvw` = warp - 8); E4M3 cache: `values_e4m3`. NVFP4: a QK
        group's P are relative to its running maximum, so the tiles of group 0
        (even) and of group 1 (odd) accumulate `V^T P^T` for dims `[64 pvw, +64)`
        straight into one accumulator each (`acc`, `acc_b`; `pv_tile`),
        rescaled with their sums only when that maximum grows. After the loop the
        two merge into `acc`. Returns (M0, M1, L0, L1) for heads 2 t4, 2 t4 + 1."""
        if cutlass.const_expr(not self.nvfp4):
            return self.values_e4m3(acc, s_kv, s_p, s_mt, s_lt, s_bar, pvw, lane)
        ninf = Float32(NEG_INF)
        zero = Float32(0.0)
        acc_b = cute.make_rmem_tensor((2, 2, 4), Float32)
        for pr in cutlass.range_constexpr(2):
            for eo in cutlass.range_constexpr(2):
                for k in cutlass.range_constexpr(4):
                    acc_b[pr, eo, k] = zero
        ma0 = ninf
        ma1 = ninf
        la0 = zero
        la1 = zero
        mb0 = ninf
        mb1 = ninf
        lb0 = zero
        lb1 = zero
        smem = (s_kv, s_p, s_mt, s_lt, s_bar)
        for tp in cutlass.range(self.all_tiles // 2, unroll=1):
            ma0, ma1, la0, la1 = self.pv_tile(
                acc, 2 * tp, (ma0, ma1, la0, la1), smem, pvw, lane
            )
            mb0, mb1, lb0, lb1 = self.pv_tile(
                acc_b, 2 * tp + 1, (mb0, mb1, lb0, lb1), smem, pvw, lane
            )
        if cutlass.const_expr(self.all_tiles % 2):
            ma0, ma1, la0, la1 = self.pv_tile(
                acc, self.all_tiles - 1, (ma0, ma1, la0, la1), smem, pvw, lane
            )
        n0 = ptx.max_nan(ma0, mb0)
        n1 = ptx.max_nan(ma1, mb1)
        ms0 = n0
        ms1 = n1
        if n0 == ninf:
            ms0 = zero
        if n1 == ninf:
            ms1 = zero
        a0 = ptx.ex2_approx(ptx.sub_rn(ma0, ms0))
        a1 = ptx.ex2_approx(ptx.sub_rn(ma1, ms1))
        b0 = ptx.ex2_approx(ptx.sub_rn(mb0, ms0))
        b1 = ptx.ex2_approx(ptx.sub_rn(mb1, ms1))
        for pr in cutlass.range_constexpr(2):
            for eo in cutlass.range_constexpr(2):
                for k in cutlass.range_constexpr(4):
                    wa = a1 if k % 2 else a0
                    wb = b1 if k % 2 else b0
                    acc[pr, eo, k] = ptx.fma_rn(
                        acc_b[pr, eo, k], wb, ptx.mul_rn(acc[pr, eo, k], wa)
                    )
        l0 = ptx.fma_rn(lb0, b0, ptx.mul_rn(la0, a0))
        l1 = ptx.fma_rn(lb1, b1, ptx.mul_rn(la1, a1))
        return n0, n1, l0, l1

    @cute.jit
    def pv_tile(self, acc, t, ml, smem, pvw, lane):
        """Tile `t` into `acc` (whose P reference and sum are `ml`): rescale if
        the group's maximum grew, `acc += V^T P^T`, add the tile's sums; release
        the stage and the P slot. Returns the new (M0, M1, L0, L1)."""
        s_kv, s_p, s_mt, s_lt, s_bar = smem
        m0, m1, l0, l1 = ml
        t4 = lane % 4
        ninf = Float32(NEG_INF)
        zero = Float32(0.0)
        st = t % self.stages
        slot = t % S_P_SLOTS
        ptx.mbarrier_wait_parity(
            s_bar + (self.bar_pfull + slot) * 8,
            (t // S_P_SLOTS) % 2,
            ".acquire.cta",
        )
        n0, n1 = ptx.ld_shared_v2_f32(s_mt + (slot * HEADS + 2 * t4) * 4)
        grow = Uint32(cute.arch.vote_ballot_sync((n0 != m0) | (n1 != m1)))
        if grow != Uint32(0):
            ms0 = n0
            ms1 = n1
            if n0 == ninf:
                ms0 = zero
            if n1 == ninf:
                ms1 = zero
            a0 = ptx.ex2_approx(ptx.sub_rn(m0, ms0))
            a1 = ptx.ex2_approx(ptx.sub_rn(m1, ms1))
            for pr in cutlass.range_constexpr(2):
                for eo in cutlass.range_constexpr(2):
                    for k in cutlass.range_constexpr(4):
                        acc[pr, eo, k] = ptx.mul_rn(acc[pr, eo, k], a1 if k % 2 else a0)
            l0 = ptx.mul_rn(l0, a0)
            l1 = ptx.mul_rn(l1, a1)
        s_stage = s_kv + st * self.stage_bytes
        self.pv_nvfp4(acc, s_stage, s_p + slot * (HEADS * S_P_PITCH), pvw, lane)
        for w in cutlass.range_constexpr(S_QK_WARPS):
            b0, b1 = ptx.ld_shared_v2_f32(
                s_lt + ((slot * S_QK_WARPS + w) * HEADS + 2 * t4) * 4
            )
            l0 = ptx.add_rn(l0, b0)
            l1 = ptx.add_rn(l1, b1)
        cute.arch.sync_warp()
        if lane == 0:
            ptx.mbarrier_arrive(s_bar + (self.bar_empty + st) * 8, ".release.cta")
            ptx.mbarrier_arrive(s_bar + (self.bar_pempty + slot) * 8, ".release.cta")
        return n0, n1, l0, l1

    @cute.jit
    def values_e4m3(self, acc, s_kv, s_p, s_mt, s_lt, s_bar, pvw, lane):
        """Warps 8-15 (`pvw` = warp - 8), tiles in order: `tmp = V^T P^T` for dims
        `[64 pvw, +64)`, then `acc = 2^(M_old - M) acc + 2^(m_t - M) tmp` (and the
        same for `L`) with `M = max(M_old, m_t)`; then release the stage and the
        P slot. Returns (M0, M1, L0, L1) for heads 2 t4, 2 t4 + 1."""
        stages = self.stages
        g = lane // 4
        t4 = lane % 4
        i8 = lane % 8
        vset = (lane // 8) % 2
        doff = (lane // 16) * 16
        trow = (i8 // 2) * 4 + vset * 2 + (i8 % 2)
        ninf = Float32(NEG_INF)
        zero = Float32(0.0)
        mm0 = ninf
        mm1 = ninf
        ll0 = zero
        ll1 = zero
        tmp = cute.make_rmem_tensor((2, 2, 4), Float32)
        for t in cutlass.range(self.all_tiles, unroll=1):
            st = t % stages
            slot = t % S_P_SLOTS
            ptx.mbarrier_wait_parity(
                s_bar + (self.bar_pfull + slot) * 8,
                (t // S_P_SLOTS) % 2,
                ".acquire.cta",
            )
            for pr in cutlass.range_constexpr(2):
                for eo in cutlass.range_constexpr(2):
                    for k in cutlass.range_constexpr(4):
                        tmp[pr, eo, k] = zero
            s_stage = s_kv + st * self.stage_bytes
            s_pslot = s_p + slot * (HEADS * S_P_PITCH)
            if cutlass.const_expr(self.nvfp4):
                self.pv_nvfp4(tmp, s_stage, s_pslot, pvw, lane)
            else:
                pb = s_pslot + g * S_P_PITCH + t4 * 8
                for ks in cutlass.range_constexpr(S_TILE // 32):
                    p0a, p0b = _ld_shared_v2_u32(pb + ks * 64)
                    p1a, p1b = _ld_shared_v2_u32(pb + ks * 64 + 32)
                    for pr in cutlass.range_constexpr(2):
                        d0 = pvw * 64 + pr * 32
                        ra = ptx.ldmatrix_x4(
                            s_stage + (ks * 32 + trow) * ROW_BYTES + d0 + doff,
                            trans=True,
                        )
                        rb = ptx.ldmatrix_x4(
                            s_stage + (ks * 32 + 16 + trow) * ROW_BYTES + d0 + doff,
                            trans=True,
                        )
                        ev = (
                            ptx.prmt(ra[0], ra[1], 0x6420),
                            ptx.prmt(ra[2], ra[3], 0x6420),
                            ptx.prmt(rb[0], rb[1], 0x6420),
                            ptx.prmt(rb[2], rb[3], 0x6420),
                        )
                        od = (
                            ptx.prmt(ra[0], ra[1], 0x7531),
                            ptx.prmt(ra[2], ra[3], 0x7531),
                            ptx.prmt(rb[0], rb[1], 0x7531),
                            ptx.prmt(rb[2], rb[3], 0x7531),
                        )
                        c0 = tuple(tmp[pr, 0, k] for k in range(4))
                        c1 = tuple(tmp[pr, 1, k] for k in range(4))
                        c0 = _mma_e4m3_as_f16_chain(ev, (p0a, p0b, p1a, p1b), c0)
                        c1 = _mma_e4m3_as_f16_chain(od, (p0a, p0b, p1a, p1b), c1)
                        for k in cutlass.range_constexpr(4):
                            tmp[pr, 0, k] = c0[k]
                            tmp[pr, 1, k] = c1[k]
            mt0, mt1 = ptx.ld_shared_v2_f32(s_mt + (slot * HEADS + 2 * t4) * 4)
            lt0 = zero
            lt1 = zero
            for w in cutlass.range_constexpr(S_QK_WARPS):
                b0, b1 = ptx.ld_shared_v2_f32(
                    s_lt + ((slot * S_QK_WARPS + w) * HEADS + 2 * t4) * 4
                )
                lt0 = ptx.add_rn(lt0, b0)
                lt1 = ptx.add_rn(lt1, b1)
            cute.arch.sync_warp()
            if lane == 0:
                ptx.mbarrier_arrive(s_bar + (self.bar_empty + st) * 8, ".release.cta")
                ptx.mbarrier_arrive(
                    s_bar + (self.bar_pempty + slot) * 8, ".release.cta"
                )
            n0 = ptx.max_nan(mm0, mt0)
            n1 = ptx.max_nan(mm1, mt1)
            ms0 = n0
            ms1 = n1
            if n0 == ninf:
                ms0 = zero
            if n1 == ninf:
                ms1 = zero
            a0 = ptx.ex2_approx(ptx.sub_rn(mm0, ms0))
            a1 = ptx.ex2_approx(ptx.sub_rn(mm1, ms1))
            w0 = ptx.ex2_approx(ptx.sub_rn(mt0, ms0))
            w1 = ptx.ex2_approx(ptx.sub_rn(mt1, ms1))
            for pr in cutlass.range_constexpr(2):
                for eo in cutlass.range_constexpr(2):
                    acc[pr, eo, 0] = ptx.fma_rn(
                        tmp[pr, eo, 0], w0, ptx.mul_rn(acc[pr, eo, 0], a0)
                    )
                    acc[pr, eo, 1] = ptx.fma_rn(
                        tmp[pr, eo, 1], w1, ptx.mul_rn(acc[pr, eo, 1], a1)
                    )
                    acc[pr, eo, 2] = ptx.fma_rn(
                        tmp[pr, eo, 2], w0, ptx.mul_rn(acc[pr, eo, 2], a0)
                    )
                    acc[pr, eo, 3] = ptx.fma_rn(
                        tmp[pr, eo, 3], w1, ptx.mul_rn(acc[pr, eo, 3], a1)
                    )
            ll0 = ptx.fma_rn(lt0, w0, ptx.mul_rn(ll0, a0))
            ll1 = ptx.fma_rn(lt1, w1, ptx.mul_rn(ll1, a1))
            mm0 = n0
            mm1 = n1
        return mm0, mm1, ll0, ll1

    @cute.jit
    def store_rows(self, acc, ml, pvw, lane, r, out, lse, bmm2_scale):
        """One CTA a row (NVFP4): PV lane (g, t4) normalizes its `acc` (heads 2 t4,
        2 t4 + 1) as the owner loop does with one source and stores it straight to
        `out`, the adjacent dims of `acc[pr, 0]` / `acc[pr, 1]` as one BF16x2
        word; warp 8 writes the LSE."""
        m0, m1, l0, l1 = ml
        g = lane // 4
        t4 = lane % 4
        ninf = Float32(NEG_INF)
        zero = Float32(0.0)
        ws = []
        rs = []
        ls = []
        for m, lv in ((m0, l0), (m1, l1)):
            ms = m
            if m == ninf:
                ms = zero
            w = ptx.ex2_approx(ptx.sub_rn(m, ms))
            lsum = ptx.fma_rn(w, lv, zero)
            rr = zero
            if lsum != zero:
                rr = ptx.div_rn(bmm2_scale, lsum)
            ws.append(w)
            rs.append(rr)
            ls.append(lsum)
        for pr in cutlass.range_constexpr(2):
            d, hi = self.acc_dims(pvw, pr, 0, g)
            for k in cutlass.range_constexpr(4):
                hh = k % 2
                v = []
                for eo in cutlass.range_constexpr(2):
                    a = ptx.fma_rn(ws[hh], acc[pr, eo, k], zero)
                    x = zero
                    if ls[hh] != zero:
                        x = ptx.mul_rn(a, rs[hh])
                    v.append(x)
                dd = d + (hi if k >= 2 else 0)
                at = (Int64(r) * HEADS + Int64(2 * t4 + hh)) * V_DIM + Int64(dd)
                ptx.st_global_u32(out + at * 2, ptx.cvt_rn_bf16x2_f32(v[0], v[1]))
        if lse != Int64(0):  # noqa: SIM102
            if (pvw == 0) & (g == 0):
                for hh in cutlass.range_constexpr(2):
                    mm = m1 if hh else m0
                    lse_v = ninf
                    if ls[hh] != zero:
                        lse_v = ptx.add_rn(
                            ptx.sub_rn(mm, Float32(8.0)), _lg2_approx(ls[hh])
                        )
                        if cutlass.const_expr(not self.lse_base2):
                            lse_v = ptx.mul_rn(lse_v, Float32(LN2))
                    at = Int64(r) * HEADS + Int64(2 * t4 + hh)
                    ptx.st_global_f32(lse + at * 4, lse_v)

    # ------------------------------------------------------------------ NVFP4
    def acc_dims(self, pvw, pr, eo, g):
        """(dim of accumulator rows g, offset of rows g + 8) of PV warp `pvw`'s
        `acc[pr, eo]`."""
        if self.nvfp4:
            return pvw * 64 + 8 * g + NVFP4_PV_DIM[2 * pr + eo], 2
        return pvw * 64 + pr * 32 + 2 * g + eo, 16

    @cute.jit
    def qk_nvfp4(self, s_stage, s_qf, wq, lane, ch):
        """`K Q^T` of the 16 NVFP4 rows `[16 wq, +16)` as F16 MMAs: lane (g, t4)
        takes dims `[32 ks + 8 t4, +8)` of rows g and g + 8 (E2M1 x their block's
        E4M3 scale, exact in F16), q's matching F16 dims as the B fragments."""
        pitch = self.row_pitch
        g = lane // 4
        t4 = lane % 4
        t4h = t4 // 2
        rg = s_stage + (wq * TOKENS_PER_WARP + g) * pitch
        rg8 = rg + 8 * pitch
        qrow = s_qf + g * NVFP4_Q_PITCH + t4 * 16
        # the scales of blocks 2 ks + t4 // 2 (dims [32 ks + 8 t4, +8)): byte ks // 2
        # of the 8-byte run at 8 (t4 // 2) (even ks) or 16 + 8 (t4 // 2) (odd ks), as
        # F16x2 pairs of consecutive bytes
        runs = []
        for row in (rg, rg8):
            pairs = []
            for off in (0, 16):
                w0, w1 = _ld_shared_v2_u32(row + NVFP4_SF + off + 8 * t4h)
                pairs.append([*_e4m3x4_to_f16x4(w0), *_e4m3x4_to_f16x4(w1)])
            runs.append(pairs)
        for ks in cutlass.range_constexpr(V_DIM // 32):
            wa = ptx.ld_shared_u32(rg + ks * 16 + t4 * 4)
            wb = ptx.ld_shared_u32(rg8 + ks * 16 + t4 * 4)
            m = ks // 2
            hm = _hmul2_hi if m % 2 else _hmul2_lo
            pa = runs[0][ks % 2][m // 2]
            pb = runs[1][ks % 2][m // 2]
            xa = [hm(v, pa) for v in _e2m1x8_to_f16x8(wa)]
            xb = [hm(v, pb) for v in _e2m1x8_to_f16x8(wb)]
            bq = ptx.ld_shared_v4(qrow + ks * 64)
            e = (ks % 2) * 2
            ch[e] = _mma_f16((xa[0], xb[0], xa[1], xb[1]), (bq[0], bq[1]), ch[e])
            ch[e + 1] = _mma_f16(
                (xa[2], xb[2], xa[3], xb[3]), (bq[2], bq[3]), ch[e + 1]
            )
        for ks in cutlass.range_constexpr((QK_DIM - V_DIM) // 32):
            a0, a1 = _ld_shared_v2_u32(rg + NVFP4_ROPE + ks * 32 + t4 * 8)
            b0, b1 = _ld_shared_v2_u32(rg8 + NVFP4_ROPE + ks * 32 + t4 * 8)
            xa = [*_e4m3x4_to_f16x4(a0), *_e4m3x4_to_f16x4(a1)]
            xb = [*_e4m3x4_to_f16x4(b0), *_e4m3x4_to_f16x4(b1)]
            bq = ptx.ld_shared_v4(qrow + (V_DIM // 32 + ks) * 64)
            e = (ks % 2) * 2
            ch[e] = _mma_f16((xa[0], xb[0], xa[1], xb[1]), (bq[0], bq[1]), ch[e])
            ch[e + 1] = _mma_f16(
                (xa[2], xb[2], xa[3], xb[3]), (bq[2], bq[3]), ch[e + 1]
            )
        return ch

    @cute.jit
    def pv_nvfp4(self, tmp, s_stage, s_pslot, pvw, lane):
        """`tmp += V^T P^T` of a tile for the PV warp's dims `[64 pvw, +64)`, the A
        fragments straight from the E2M1 codes: lane (g, t4) reads the word of dims
        `64 pvw + 8 g + [0, 8)` (one scale block) of its tokens 2 t4, 2 t4 + 1 and
        2 t4 + 8, 2 t4 + 9 of each 16; pairing the two tokens' nibbles gives F16x2
        words (token 2 t4 low) of one dim, times the tokens' scale pair. MMA `u`
        takes byte `2 (u // 2)` / `+ 1` (A rows g / g + 8), low nibbles for even
        `u`, high for odd (`NVFP4_PV_DIM`)."""
        pitch = self.row_pitch
        g = lane // 4
        t4 = lane % 4
        # scale block 4 pvw + g // 2 of a row
        sfo = NVFP4_SF + 8 * (g // 2) + pvw
        col = pvw * 32 + g * 4
        for c in cutlass.range_constexpr(S_TILE // TOKENS_PER_WARP):
            r0 = s_stage + (c * TOKENS_PER_WARP + 2 * t4) * pitch
            x = [ptx.ld_shared_u32(r0 + o * pitch + col) for o in (0, 1, 8, 9)]
            sf = [_ld_shared_u8(r0 + o * pitch + sfo) for o in (0, 1, 8, 9)]
            s_lo = _e4m3_pair_f16x2(sf[0], sf[1])
            s_hi = _e4m3_pair_f16x2(sf[2], sf[3])
            ev_lo, od_lo = _e2m1_nibble_pairs(x[0], x[1])
            ev_hi, od_hi = _e2m1_nibble_pairs(x[2], x[3])
            el = [_hmul2(v, s_lo) for v in _e2m1x8_to_f16x8(ev_lo)]
            ol = [_hmul2(v, s_lo) for v in _e2m1x8_to_f16x8(od_lo)]
            eh = [_hmul2(v, s_hi) for v in _e2m1x8_to_f16x8(ev_hi)]
            oh = [_hmul2(v, s_hi) for v in _e2m1x8_to_f16x8(od_hi)]
            pb = ptx.ldmatrix_x2(
                s_pslot + (lane % 8) * S_P_PITCH + (c * 16 + 8 * ((lane // 8) % 2)) * 2
            )
            for pr in cutlass.range_constexpr(2):
                for eo in cutlass.range_constexpr(2):
                    lo = ol if eo else el
                    hi = oh if eo else eh
                    a = (lo[2 * pr], lo[2 * pr + 1], hi[2 * pr], hi[2 * pr + 1])
                    cc = tuple(tmp[pr, eo, k] for k in range(4))
                    cc = _mma_f16(a, pb, cc)
                    for k in cutlass.range_constexpr(4):
                        tmp[pr, eo, k] = cc[k]

    # ------------------------------------------------------------------ ids
    @cute.jit
    def load_ids(
        self, s_ids, tid, r, crank, bank_a, map_a, bank_b, map_b, nthr=S_THREADS
    ):
        """The CTA's list positions (its prefix tiles, then its window ids padded
        to whole tiles) as physical cache rows, -1 where not selected or out of
        range, into `s_ids`."""
        kv, ids, kv_rows, request_of_row, block_table = bank_a
        block_table_stride, max_blocks, block_shift, block_rows, phys_out = map_a
        kv_b, ids_b, kv_rows_b, request_of_row_b, block_table_b = bank_b
        block_table_stride_b, max_blocks_b, block_shift_b, block_rows_b = map_b
        req = Int32(0)
        req_b = Int32(0)
        if cutlass.const_expr(self.logical_ids):
            req = ptx.ld_global_s32(request_of_row + Int64(r) * 4)
            if cutlass.const_expr(self.window):
                req_b = ptx.ld_global_s32(request_of_row_b + Int64(r) * 4)
        n_ids = self.n_tiles * S_TILE
        # this thread's ids first (their loads in flight together), then each mapped,
        # validated and stored
        steps = -(-n_ids // nthr)
        toks = []
        for n in cutlass.range_constexpr(steps):
            i = n * nthr + tid
            tok = Int32(-1)
            if i < n_ids:
                t = i // S_TILE
                k = i % S_TILE
                j = (t * self.splits + crank) * S_TILE + k
                tok = ptx.ld_global_s32(ids + (Int64(r) * TOPK + Int64(j)) * 4)
            toks.append(tok)
        if cutlass.const_expr(self.logical_ids):
            toks = self.map_rows(
                toks,
                req,
                block_table,
                block_table_stride,
                max_blocks,
                block_shift,
                block_rows,
            )
        for n in cutlass.range_constexpr(steps):
            i = n * nthr + tid
            if i < n_ids:
                t = i // S_TILE
                k = i % S_TILE
                j = (t * self.splits + crank) * S_TILE + k
                tok = toks[n]
                if cutlass.const_expr(self.logical_ids):
                    if phys_out != Int64(0):
                        ptx.st_global_u32(
                            phys_out + (Int64(r) * TOPK + Int64(j)) * 4, tok
                        )
                elif cutlass.const_expr(self.nvfp4):
                    tok = self.page_row(tok, block_shift, block_rows)
                if (tok < 0) | (Int64(tok) >= kv_rows):
                    tok = Int32(-1)
                ptx.st_shared_u32(s_ids + i * 4, tok)
        if cutlass.const_expr(self.window):
            n_win = self.win_tiles * S_TILE
            for i0 in cutlass.range_constexpr(0, n_win, nthr):
                k = i0 + tid
                if k < n_win:
                    tok = Int32(-1)
                    if k < self.win_per_cta:
                        jw = crank * self.win_per_cta + k
                        tok = ptx.ld_global_s32(
                            ids_b + (Int64(r) * self.window + Int64(jw)) * 4
                        )
                        if cutlass.const_expr(self.logical_ids):
                            tok = self.map_row(
                                tok,
                                req_b,
                                block_table_b,
                                block_table_stride_b,
                                max_blocks_b,
                                block_shift_b,
                                block_rows_b,
                            )
                        elif cutlass.const_expr(self.nvfp4):
                            tok = self.page_row(tok, block_shift_b, block_rows_b)
                        if (tok < 0) | (Int64(tok) >= kv_rows_b):
                            tok = Int32(-1)
                    ptx.st_shared_u32(s_ids + (n_ids + k) * 4, tok)
        if cutlass.const_expr(nthr == S_THREADS):
            ptx.sync_threads()

    @cute.jit
    def page_row(self, tok, block_shift, block_rows):
        """Page-relative id (page << block_shift | offset) -> cache row (-1: none)."""
        row = Int32(-1)
        if tok >= 0:
            mask = ~(Int32(-1) << block_shift)
            row = Int32(Uint32(tok) >> Uint32(block_shift)) * Int32(block_rows) + (
                tok & mask
            )
        return row

    @cute.jit
    def map_rows(
        self,
        toks,
        req,
        block_table,
        block_table_stride,
        max_blocks,
        block_shift,
        block_rows,
    ):
        """`map_row` of each of `toks` (a list), the block-table loads issued
        together."""
        mask = ~(Int32(-1) << block_shift)
        oks = []
        pages = []
        for tok in toks:
            blk = Int32(Uint32(tok) >> Uint32(block_shift))
            ok = (tok >= 0) & (blk < max_blocks)
            at = block_table + (Int64(block_table_stride) * Int64(req) + Int64(blk)) * 4
            pages.append(Int32(_ld_global_u32_if(at, ok)))
            oks.append(ok)
        out = []
        for n in cutlass.range_constexpr(len(toks)):
            phys = Int32(-1)
            if oks[n]:
                phys = pages[n] * Int32(block_rows) + (toks[n] & mask)
            out.append(phys)
        return out

    @cute.jit
    def map_row(
        self,
        tok,
        req,
        block_table,
        block_table_stride,
        max_blocks,
        block_shift,
        block_rows,
    ):
        """Logical token position -> physical cache row (-1: none)."""
        phys = Int32(-1)
        if tok >= 0:
            blk = Int32(Uint32(tok) >> Uint32(block_shift))
            if blk < max_blocks:
                at = (
                    block_table
                    + (Int64(block_table_stride) * Int64(req) + Int64(blk)) * 4
                )
                page = ptx.ld_global_s32(at)
                mask = ~(Int32(-1) << block_shift)
                phys = page * Int32(block_rows) + (tok & mask)
        return phys


class SparseMlaDecodeStreamedBanks(SparseMlaDecodeStreamed):
    """Two-bank form of `SparseMlaDecodeStreamed`; call arguments as
    `SparseMlaDecodeBanks`."""

    def __init__(
        self,
        splits: int,
        logical_ids: bool = True,
        early_trigger: bool = True,
        lse_base2: bool = False,
        window: int = 128,
        stages: int = 4,
        nvfp4: bool = False,
        q_heads: int = HEADS,
    ):
        if not window:
            raise ValueError("the two-bank form needs a window")
        super().__init__(
            splits,
            logical_ids,
            early_trigger,
            lse_base2,
            window,
            stages,
            nvfp4,
            q_heads,
        )

    @cute.jit
    def __call__(
        self,
        q: Int64,
        kv: Int64,
        ids: Int64,
        out: Int64,
        kv_rows: Int64,
        rows: Int32,
        scale_log2: Float32,
        bmm2_scale: Float32,
        request_of_row: Int64,
        block_table: Int64,
        block_table_stride: Int64,
        max_blocks: Int32,
        block_shift: Int32,
        block_rows: Int64,
        lse: Int64,
        kv_b: Int64,
        ids_b: Int64,
        kv_rows_b: Int64,
        scale_log2_b: Float32,
        bmm2_ratio_b: Float32,
        request_of_row_b: Int64,
        block_table_b: Int64,
        block_table_stride_b: Int64,
        max_blocks_b: Int32,
        block_shift_b: Int32,
        block_rows_b: Int64,
        stream: cuda.CUstream,
    ):
        self.launch(
            (q, kv, ids, out, kv_rows, scale_log2, bmm2_scale),
            (request_of_row, block_table, block_table_stride, max_blocks),
            (block_shift, block_rows, Int64(0), lse),
            (
                kv_b,
                ids_b,
                kv_rows_b,
                scale_log2_b,
                bmm2_ratio_b,
                request_of_row_b,
                block_table_b,
                block_table_stride_b,
                max_blocks_b,
                block_shift_b,
                block_rows_b,
            ),
            rows,
            stream,
        )
