# SPDX-License-Identifier: Apache-2.0
"""FSS M1 (SOL build B3): fused DSA indexer score + exact local top-K select, 1 GPU, no round.

FssScore  = IndexerScoreFp4 (in-tree MXFP4 DCP scorer, bit for bit DeepGEMM's BF16 logits) + an
            in-epilogue per-row 2048-bin histogram of the order-preserving 16-bit key (top 11 bits) in
            SMEM, flushed once per (CTA, request) to a global row histogram with red.global.add.
            Logits are still written (BF16, DeepGEMM layout): they stay L2-resident for the select.
FssSelect = one CTA per row (PDL-chained): the K-th key's 11-bit bin comes from the global histogram
            (no histogram pass over the logits), then one pass for the bin's low 5-bit digit and per-warp
            counts, and one ordered emit pass (IndexerSelect.exact without its first pass). It re-zeros
            the global histogram row for the next call.
Selection = every key above the K-th key plus the ties at it with the lowest positions (= ascending
            global id at DCP interleave 1, the stock merge's rule); output in key-position order
            (above-threshold and taken ties merged), as IndexerSelect. NaN logits are not handled
            (topk_v2 maps NaN to key 0): none occur in the scorer's output.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    asm,
    load_words,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.indexer import (
    BINS,
    DIM,
    HEADS,
    LOW,
    MAX_REQUESTS,
    PAGE,
    SELECT_THREADS,
    SELECT_WARPS,
    TILE,
    IndexerSelect,
    _first_request,
    _next_item,
    add_bf16x2,
    bulk_g2s,
    fma_bf16x2,
    half,
    relu_bf16x2,
    request_tiles,
    shared_add,
    store_b16,
    table_entry,
    topdown,
    vector_keys,
    warp_inclusive,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.dsa.indexer_fp4 import (
    BQ,
    N,
    SF_B_BYTES,
    STAGES,
    TMEM_COLS,
    IndexerScoreFp4,
    fence_async_shared,
    ld_global_u32,
    ld_shared_u32,
    st_shared_v4,
    tmem_ld32,
    tmem_wait_n,
)

HIST_WORDS = BQ * BINS


@asm()
def red_global_add(address, value):
    return "red.global.add.u32 [$0], $1;", "l,r,~{memory}", (Int64(address), Uint32(value))


@asm()
def st_global_u32(address, value):
    return "st.global.b32 [$0], $1;", "l,r,~{memory}", (Int64(address), Uint32(value))


@asm(Uint32)
def match_any(value):
    return "match.any.sync.b32 $0, $1, 0xffffffff;", "=r,r", (Uint32(value),)


@asm(Int64)
def globaltimer():
    return "mov.u64 $0, %globaltimer;", "=l,~{memory}", ()


@asm(Int32)
def smid():
    return "mov.u32 $0, %smid;", "=r", ()


@asm(Uint32, pure=True)
def popc(value):
    return "popc.b32 $0, $1;", "=r,r", (Uint32(value),)


@cute.jit
def key16(total: Uint32) -> Uint32:
    """Order-preserving 16-bit key of the BF16 bits in the low half of ``total``."""
    bits = total & Uint32(0xFFFF)
    return bits ^ (Uint32(0x8000) | ((bits >> Uint32(15)) * Uint32(0x7FFF)))


class FssScore(IndexerScoreFp4):
    """IndexerScoreFp4 + per-row 11-bit key histogram (``hist`` Uint32 [rows * BINS], zero on entry).
    ``tpw``: tokens per epilogue warp (4: 8 epilogue warps as IndexerScoreFp4; 2: 16 warps). Each warp
    loads all its tokens' accumulator columns, frees the accumulator, then runs the (unchanged, bitwise)
    head reduction, so the next tile's MMA overlaps the whole reduction."""

    def __init__(self, rows, q, ctas, pitch, hist_on=True, tpw=4, nomma=False, noepi=False, agg=False,
                 early_sf=False):
        super().__init__(rows, q, ctas, pitch)
        assert tpw in (1, 2, 4)
        self.hist_on, self.tpw = hist_on, tpw
        # nomma (ablation, wrong logits): no MMA and no accumulator handshake; the epilogue runs at its own
        # rate on stale TMEM while the producer still streams the keys.
        self.nomma = nomma
        # noepi (ablation, no logits): the epilogue only drains the accumulator (TMEM loads + free).
        self.noepi = noepi
        # agg: warp-aggregated histogram counts (match.any on the bin; one red.shared per distinct bin).
        # early_sf: the MMA warp stages the tile's key scales (permute + SMEM->TMEM copy) before it waits for
        # the accumulator (tcgen05 ops run in order), taking that step off the MMA <-> epilogue chain.
        self.agg, self.early_sf = agg, early_sf
        self.epi_warps = 4 * (BQ // tpw)
        self.producer = self.epi_warps
        self.mma_warp = self.epi_warps + 1
        self.threads = 32 * (self.epi_warps + 2)
        self.epi_threads = 32 * self.epi_warps
        assert HIST_WORDS % (self.epi_threads * 4) == 0

    @cute.jit
    def __call__(
        self,
        query: cute.Tensor,
        q_sf: cute.Tensor,
        weights: cute.Tensor,
        keys: cute.Tensor,
        scales: cute.Tensor,
        table_address: Int64,
        table_pitch: Int32,
        table_width: Int32,
        row_ends: cute.Tensor,
        logits: cute.Tensor,
        hist: cute.Tensor,
        s,
    ):
        fp4 = cutlass.Float4E2M1FN
        sf_t = cutlass.Float8E8M0FNU
        nq = query.shape[0]
        mQ = cute.make_tensor(
            cute.recast_ptr(query.iterator, dtype=fp4),
            cute.make_layout((nq, DIM, 1), stride=(DIM, 1, nq * DIM)),
        )
        mK = cute.make_tensor(
            cute.recast_ptr(keys.iterator, dtype=fp4),
            cute.make_layout((PAGE, DIM, keys.shape[2]), stride=(DIM, 1, keys.stride[2] * 2)),
        )
        mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            fp4, fp4, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K, sf_t, 32,
            tcgen05.CtaGroup.ONE, self.tiler[:2],
        )  # fmt: skip
        vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id.shape,))
        a_layout = sm100_utils.make_smem_layout_a(mma, self.tiler, fp4, STAGES)
        b_layout = sm100_utils.make_smem_layout_b(mma, self.tiler, fp4, 2)
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(mma, self.tiler, 32, STAGES)
        sfb_layout = blockscaled_utils.make_smem_layout_sfb(mma, self.tiler, 32, 2)
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        sfb_one = cute.slice_(sfb_layout, (None, None, None, 0))
        tsfa_layout = blockscaled_utils.make_tmem_layout_sfa(mma, self.tiler, 32, sfa_one)
        tsfb_layout = blockscaled_utils.make_tmem_layout_sfb(mma, self.tiler, 32, sfb_one)
        self.sfa_cols = cute.cosize(cute.recast_layout(32, sf_t.width, tsfa_layout)) & 0xFFFF
        self.sfb_cols = cute.cosize(cute.recast_layout(32, sf_t.width, tsfb_layout)) & 0xFFFF
        assert N + self.sfa_cols + self.sfb_cols <= TMEM_COLS
        atom = sm100_utils.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW64, fp4)
        page_layout = cute.tile_to_shape(atom, (PAGE, DIM, 2 * STAGES), (0, 1, 2))
        tma_k, tma_k_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mK, cute.slice_(page_layout, (None, None, 0)), (PAGE, DIM),
        )  # fmt: skip
        b_one = cute.slice_(b_layout, (None, None, None, 0))
        tma_q, tma_q_tensor = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B((1, 1), mma.thr_id), mQ, b_one, self.tiler, mma, vmnk.shape,
        )  # fmt: skip
        self.q_bytes = cute.size_in_bytes(fp4, b_one)
        self.kernel(
            mma, tma_k, tma_k_tensor, tma_q, tma_q_tensor, a_layout, b_layout, page_layout,
            sfa_layout, sfb_layout, tsfa_layout, tsfb_layout, q_sf, scales, weights,
            (table_address, table_pitch, table_width), row_ends, logits, hist,
        ).launch(grid=[self.ctas, 1, 1], block=[self.threads, 1, 1], stream=s, use_pdl=True)  # fmt: skip

    @cute.jit
    def tile_out_h(self, taddr, tok0, key, qs, w_a, sEnd, row0, out_base, acc_empty, lane, hist_a):
        """IndexerScoreFp4.tile_out for this warp's ``tpw`` tokens (all loaded before the accumulator is
        freed) + the key's histogram count per valid (token, key)."""
        Q = self.q
        TPW = self.tpw
        pitch = Int64(self.pitch)
        loads = []
        for i in cutlass.range_constexpr(TPW):
            loads.extend(tmem_ld32(taddr + (tok0 + i) * HEADS))
        vals = []
        for c in cutlass.range_constexpr(TPW // 2 if TPW >= 2 else 1):
            vals.extend(tmem_wait_n(*loads[64 * c : 64 * c + 64]))
        cute.arch.fence_view_async_tmem_load()
        cute.arch.sync_warp()
        if cutlass.const_expr(not self.nomma):
            if lane == 0:
                cute.arch.mbarrier_arrive(acc_empty)
        for i in cutlass.range_constexpr(0 if self.noepi else TPW):
            tok = tok0 + i
            f = vals[32 * i : 32 * i + 32]
            s0 = Uint32(0)
            s1 = Uint32(0)
            wrow = w_a + (qs * N + tok * HEADS) * 2
            for h in cutlass.range_constexpr(0, HEADS, 8):
                w = load_words(wrow + h * 2, count=4, shared=True)
                s0 = fma_bf16x2(relu_bf16x2(f[h], f[h + 1]), w[0], s0)
                s1 = fma_bf16x2(relu_bf16x2(f[h + 2], f[h + 3]), w[1], s1)
                s0 = fma_bf16x2(relu_bf16x2(f[h + 4], f[h + 5]), w[2], s0)
                s1 = fma_bf16x2(relu_bf16x2(f[h + 6], f[h + 7]), w[3], s1)
            pair_sum = add_bf16x2(s0, s1)
            total = add_bf16x2(pair_sum, pair_sum >> Uint32(16))
            if cutlass.const_expr(self.agg and self.hist_on):
                if tok < Q:  # warp-uniform
                    b = Uint32(0xFFFFFFFF)
                    if key < sEnd[tok, qs]:
                        b = key16(total) >> Uint32(5)
                        element = row0 + Int64(tok) * pitch + Int64(key)
                        store_b16(out_base + element * 2, total)
                    peers = match_any(b)
                    if b != Uint32(0xFFFFFFFF):  # noqa: SIM102
                        if (peers & ((Uint32(1) << Uint32(lane)) - Uint32(1))) == Uint32(0):
                            shared_add(Int32(hist_a + Int32(tok * BINS * 4) + Int32(b * Uint32(4))), popc(peers))
            else:
                if tok < Q:  # noqa: SIM102
                    if key < sEnd[tok, qs]:
                        element = row0 + Int64(tok) * pitch + Int64(key)
                        store_b16(out_base + element * 2, total)
                        if cutlass.const_expr(self.hist_on):
                            b = key16(total) >> Uint32(5)
                            shared_add(Int32(hist_a + Int32(tok * BINS * 4) + Int32(b * Uint32(4))), 1)

    @cute.jit
    def flush(self, hist_a, ghist_a, req, etid):
        """The SMEM histogram of request ``req``'s rows -> red.global.add into the row histograms
        (non-zero bins only); re-zeros SMEM. Called by the EPI_THREADS epilogue threads."""
        Q = self.q
        ET = self.epi_threads
        cute.arch.barrier(barrier_id=2, number_of_threads=ET)
        for i in cutlass.range_constexpr(HIST_WORDS // (ET * 4)):
            w0 = i * ET * 4
            tok = w0 // BINS
            if cutlass.const_expr(tok < Q):
                word = Int32(w0) + etid * 4
                v = load_words(hist_a + word * 4, count=4, shared=True)
                st_shared_v4(hist_a + word * 4, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                g = Int64(req * Q) * Int64(BINS) + Int64(word)
                for e in cutlass.range_constexpr(4):
                    if v[e] != Uint32(0):
                        red_global_add(ghist_a + (g + Int64(e)) * 4, v[e])
        cute.arch.barrier(barrier_id=2, number_of_threads=ET)

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        tma_k: cute.CopyAtom,
        mK: cute.Tensor,
        tma_q: cute.CopyAtom,
        mQ: cute.Tensor,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        page_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        tsfa_layout: cute.Layout,
        tsfb_layout: cute.Layout,
        q_sf: cute.Tensor,
        scales: cute.Tensor,
        weights: cute.Tensor,
        table,
        row_ends: cute.Tensor,
        logits: cute.Tensor,
        hist: cute.Tensor,
    ):
        Q = self.q
        PRODUCER = self.producer
        MMA_WARP = self.mma_warp
        THREADS = self.threads
        EPI_WARPS = self.epi_warps
        sf_t = cutlass.Float8E8M0FNU
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()

        # served form (hist_on False): no SMEM histogram (keeps the CTA footprint of IndexerScoreFp4)
        HW = HIST_WORDS if self.hist_on else 4

        @cute.struct
        class Storage:
            kv_full: cute.struct.MemRange[cutlass.Int64, STAGES]
            kv_empty: cute.struct.MemRange[cutlass.Int64, STAGES]
            q_full: cute.struct.MemRange[cutlass.Int64, 2]
            q_empty: cute.struct.MemRange[cutlass.Int64, 2]
            acc_full: cutlass.Int64
            acc_empty: cutlass.Int64
            tmem_hold: Int32
            row_end: cute.struct.MemRange[Int32, BQ * 2]
            start: cute.struct.MemRange[Int32, MAX_REQUESTS + 1]
            w: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, 2 * N], 16]
            scale: cute.struct.Align[cute.struct.MemRange[Int32, STAGES * TILE], 16]
            hist: cute.struct.Align[cute.struct.MemRange[Uint32, HW], 16]

        smem = utils.SmemAllocator()
        st = smem.allocate(Storage)
        sA = smem.allocate_tensor(cutlass.Float4E2M1FN, a_layout.outer, 1024, swizzle=a_layout.inner)
        sB = smem.allocate_tensor(cutlass.Float4E2M1FN, b_layout.outer, 1024, swizzle=b_layout.inner)
        sSFA = smem.allocate_tensor(sf_t, sfa_layout, 128)
        sSFB = smem.allocate_tensor(sf_t, sfb_layout, 128)
        sPage = cute.make_tensor(sA.iterator, page_layout.outer)
        sEnd = st.row_end.get_tensor(cute.make_layout((BQ, 2)))
        sStart = st.start.get_tensor(cute.make_layout((MAX_REQUESTS + 1,)))
        sSc = st.scale.get_tensor(cute.make_layout((TILE, STAGES)))

        kv_full = st.kv_full.data_ptr()
        kv_empty = st.kv_empty.data_ptr()
        q_full = st.q_full.data_ptr()
        q_empty = st.q_empty.data_ptr()
        acc_full = st.acc_full.ptr
        acc_empty = st.acc_empty.ptr
        w_a = st.w.data_ptr().toint()
        sc_a = st.scale.data_ptr().toint()
        hist_a = Int32(st.hist.data_ptr().toint())
        sfa_a = sSFA.iterator.toint()
        sfb_a = sSFB.iterator.toint()
        if tidx == 0:
            for i in cutlass.range_constexpr(STAGES):
                cute.arch.mbarrier_init(kv_full + i, 1)
                cute.arch.mbarrier_init(kv_empty + i, 1)
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(q_full + i, 1)
                cute.arch.mbarrier_init(q_empty + i, 1 + EPI_WARPS)
            cute.arch.mbarrier_init(acc_full, 1)
            cute.arch.mbarrier_init(acc_empty, EPI_WARPS)
            cute.arch.mbarrier_init_fence()
        if warp == PRODUCER:
            cpasync.prefetch_descriptor(tma_k)
            cpasync.prefetch_descriptor(tma_q)
        if cutlass.const_expr(self.hist_on):
            for i in cutlass.range(tidx, HIST_WORDS // 4, THREADS, unroll=1):
                st_shared_v4(hist_a + i * 16, Uint32(0), Uint32(0), Uint32(0), Uint32(0))

        tmem = utils.TmemAllocator(
            st.tmem_hold.ptr,
            barrier_for_retrieve=cutlass.pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
            allocator_warp_id=MMA_WARP,
        )
        tmem.allocate(TMEM_COLS)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        acc_shape = mma.partition_shape_C(self.tiler[:2])
        tAcc = cute.make_tensor(tmem_ptr, mma.make_fragment_C(acc_shape).layout)

        requests = row_ends.shape[0] // Q
        for r in cutlass.range(tidx, requests, THREADS, unroll=1):
            sStart[r + 1] = request_tiles(row_ends, r, Q, Int32(0))
        cute.arch.sync_threads()
        if warp == 0:
            carry = Int32(0)
            for base in cutlass.range(0, requests, 32, unroll=1):
                r = base + lane
                tiles = Int32(0)
                if r < requests:
                    tiles = sStart[r + 1]
                tiles = Int32(warp_inclusive(Uint32(tiles), lane))
                if r < requests:
                    sStart[r + 1] = carry + tiles
                carry += cute.arch.shuffle_sync(tiles, 31)
            if lane == 0:
                sStart[0] = Int32(0)
        cute.arch.sync_threads()
        total = sStart[requests]
        lo = Int32((Int64(total) * Int64(bid)) // Int64(self.ctas))
        hi = Int32((Int64(total) * Int64(bid + 1)) // Int64(self.ctas))
        r_lo = _first_request(sStart, requests, lo)
        gK = cute.local_tile(mK, (PAGE, DIM), (None, None, None))
        tKsK, tKgK = cpasync.tma_partition(
            tma_k, 0, cute.make_layout(1), cute.group_modes(sPage, 0, 2), cute.group_modes(gK, 0, 2),
        )  # fmt: skip
        max_page = table[2] - 1
        blocks = scales.shape[0]
        pre = Int32(0)
        if warp == PRODUCER:  # noqa: SIM102
            if lo < hi:
                req0, k00, nt0, _g, _r = _next_item(sStart, requests, lo, r_lo, hi)
                page0 = table_entry(table, req0, cutlass.min(k00 // PAGE + lane, max_page))
                stable = row_ends[req0 * Q + Q - 1] - Q - k00
                pre = cutlass.min(
                    cutlass.min(nt0, Int32(STAGES)), cutlass.max(stable, Int32(0)) // Int32(TILE)
                )
                for t in cutlass.range(pre, unroll=1):
                    self.issue_tile(
                        t, t, page0, blocks, kv_full, kv_empty, sSc, scales, tma_k, tKgK, tKsK,
                    )  # fmt: skip
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        it = Int32(0)
        j = Int32(0)
        g = lo
        r = r_lo
        if warp == PRODUCER:
            thr_mma = mma.get_slice(0)
            it = pre
            skip = pre
            n_req = Int32(0)
            n_k0 = Int32(0)
            n_nt = Int32(0)
            n_page = Int32(0)
            n_end = Int32(0)
            if g < hi:
                n_req, n_k0, n_nt, g, r = _next_item(sStart, requests, g, r, hi)
                n_page = table_entry(table, n_req, cutlass.min(n_k0 // PAGE + lane, max_page))
                n_end = row_ends[n_req * Q + cutlass.min(lane, Q - 1)]
            has_item = n_nt > 0
            while has_item:
                req = n_req
                ntile = n_nt
                my_page = n_page
                my_end = n_end
                n_nt = Int32(0)
                if g < hi:
                    n_req, n_k0, n_nt, g, r = _next_item(sStart, requests, g, r, hi)
                    n_page = table_entry(table, n_req, cutlass.min(n_k0 // PAGE + lane, max_page))
                    n_end = row_ends[n_req * Q + cutlass.min(lane, Q - 1)]
                qs = j % 2
                row_q = req * (Q * HEADS)
                sfw = []
                for c in cutlass.range_constexpr(N // 128):
                    for i in cutlass.range_constexpr(4):
                        n_row = c * 128 + 32 * i + lane
                        v = Uint32(0)
                        if n_row < Q * HEADS:
                            v = ld_global_u32(q_sf.iterator.toint() + Int64(row_q + n_row) * 4)
                        sfw.append(v)
                cute.arch.mbarrier_wait(q_empty + qs, ((j // 2) & 1) ^ 1)
                if lane < BQ:
                    sEnd[lane, qs] = my_end
                for c in cutlass.range_constexpr(N // 128):
                    st_shared_v4(sfb_a + qs * SF_B_BYTES + (c * 128 + 4 * lane) * 4, *sfw[4 * c : 4 * c + 4])
                fence_async_shared()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(q_full + qs, self.q_bytes + Q * HEADS * 2)
                    bulk_g2s(st.w.data_ptr() + qs * N, weights.iterator + row_q, q_full + qs, Q * HEADS * 2)
                gQ = cute.local_tile(
                    cute.domain_offset((row_q, 0, 0), mQ),
                    cute.slice_(self.tiler, (0, None, None)),
                    (None, None, None),
                )
                tQsQ, tQgQ = cpasync.tma_partition(
                    tma_q, 0, cute.make_layout(1), cute.group_modes(sB, 0, 3),
                    cute.group_modes(thr_mma.partition_B(gQ), 0, 3),
                )  # fmt: skip
                cute.copy(tma_q, tQgQ[(None, 0, 0, 0)], tQsQ[(None, qs)], tma_bar_ptr=q_full + qs)
                j += 1
                for t in cutlass.range(skip, ntile, unroll=1):
                    self.issue_tile(
                        t, it, my_page, blocks, kv_full, kv_empty, sSc, scales, tma_k, tKgK, tKsK,
                    )  # fmt: skip
                    it += 1
                skip = Int32(0)
                has_item = n_nt > 0
        elif warp == MMA_WARP:
            tCrA = mma.make_fragment_A(sA)
            tCrB = mma.make_fragment_B(sB)
            sfa_ptr = cute.recast_ptr(tmem_ptr + N, dtype=sf_t)
            sfb_ptr = cute.recast_ptr(tmem_ptr + N + self.sfa_cols, dtype=sf_t)
            tCtSFA = cute.make_tensor(sfa_ptr, tsfa_layout)
            tCtSFB = cute.make_tensor(sfb_ptr, tsfb_layout)
            s2t_a = self.s2t(sSFA, tCtSFA)
            s2t_b = self.s2t(sSFB, tCtSFB)
            while g < hi:
                _req, _k0, ntile, g, r = _next_item(sStart, requests, g, r, hi)
                qs = j % 2
                cute.arch.mbarrier_wait(q_full + qs, (j // 2) & 1)
                cute.copy(s2t_b[0], s2t_b[1][(None, None, None, None, qs)], s2t_b[2])
                for _t in cutlass.range(ntile, unroll=1):
                    stage = it % STAGES
                    if cutlass.const_expr(self.nomma):
                        cute.arch.mbarrier_wait(kv_full + stage, (it // STAGES) & 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(kv_empty + stage)
                    else:
                        if cutlass.const_expr(not self.early_sf):
                            cute.arch.mbarrier_wait(acc_empty, (it & 1) ^ 1)
                        cute.arch.mbarrier_wait(kv_full + stage, (it // STAGES) & 1)
                        src = sc_a + (stage * TILE + lane) * 4
                        st_shared_v4(
                            sfa_a + stage * 512 + lane * 16,
                            ld_shared_u32(src), ld_shared_u32(src + 128),
                            ld_shared_u32(src + 256), ld_shared_u32(src + 384),
                        )  # fmt: skip
                        fence_async_shared()
                        cute.arch.sync_warp()
                        cute.copy(s2t_a[0], s2t_a[1][(None, None, None, None, stage)], s2t_a[2])
                        if cutlass.const_expr(self.early_sf):
                            cute.arch.mbarrier_wait(acc_empty, (it & 1) ^ 1)
                        mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                            mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kb)].iterator)
                            mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kb)].iterator)
                            cute.gemm(mma, tAcc, tCrA[(None, None, kb, stage)], tCrB[(None, None, kb, qs)], tAcc)
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(kv_empty + stage)
                            tcgen05.commit(acc_full)
                    it += 1
                with cute.arch.elect_one():
                    tcgen05.commit(q_empty + qs)
                j += 1
        else:
            wq = warp % 4
            tok0 = (warp // 4) * self.tpw
            lt = wq * 32 + lane
            taddr = Int32(tAcc.iterator.toint()) + ((wq * 32) << 16)
            out_base = logits.iterator.toint()
            ghist_a = hist.iterator.toint()
            pitch = Int64(self.pitch)
            cur = Int32(-1)
            while g < hi:
                req, k0, ntile, g, r = _next_item(sStart, requests, g, r, hi)
                if cutlass.const_expr(self.hist_on):
                    if req != cur:  # noqa: SIM102
                        if cur >= 0:
                            self.flush(hist_a, ghist_a, cur, tidx)
                    cur = req
                row0 = Int64(req * Q) * pitch
                qs = j % 2
                cute.arch.mbarrier_wait(q_full + qs, (j // 2) & 1)
                for t in cutlass.range(ntile, unroll=1):
                    key = k0 + t * TILE + lt
                    if cutlass.const_expr(not self.nomma):
                        cute.arch.mbarrier_wait(acc_full, it & 1)
                    self.tile_out_h(
                        taddr, tok0, key, qs, w_a, sEnd, row0, out_base, acc_empty, lane, hist_a
                    )
                    it += 1
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(q_empty + qs)
                j += 1
            if cutlass.const_expr(self.hist_on):
                if cur >= 0:
                    self.flush(hist_a, ghist_a, cur, tidx)

        cute.arch.sync_threads()
        if warp == MMA_WARP:
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


class FssSelect(IndexerSelect):
    """One CTA per row: the exact local top-``topk`` from the scorer's logits [rows, pitch] and its
    global row histograms ``hist`` [rows * BINS] (re-zeroed here) -> ``out`` [rows, topk] key positions
    (key order, -1 past the count), ``valid`` [rows]."""

    def __init__(self, rows, q, topk, pitch, release=True, stamps=False):
        super().__init__(rows, q, topk, logical=False, release=release)
        self.pitch = pitch
        self.stamps = stamps  # dbg [rows, 8] int64: phase globaltimer stamps + SM id

    @cute.jit
    def __call__(self, logits: cute.Tensor, hist: cute.Tensor, row_ends: cute.Tensor,
                 out: cute.Tensor, valid: cute.Tensor, dbg: cute.Tensor, s):  # fmt: skip
        self.kernel_f(logits, hist, row_ends, out, valid, dbg).launch(
            grid=(self.rows, 1, 1), block=(SELECT_THREADS, 1, 1), stream=s, use_pdl=True
        )

    @cute.jit
    def emit(self, out, ids, table, request, row, pos, key, block_rows):
        out[row, pos] = key

    @cute.jit
    def stamp(self, dbg, row, i, tid):
        if cutlass.const_expr(self.stamps):
            if tid == 0:
                dbg[row, i] = globaltimer()

    @cute.kernel
    def kernel_f(self, logits: cute.Tensor, hist_g: cute.Tensor, row_ends: cute.Tensor,
                 out: cute.Tensor, valid: cute.Tensor, dbg: cute.Tensor):  # fmt: skip
        K = self.topk
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32

        smem = utils.SmemAllocator()
        hist = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        whist = smem.allocate_tensor(Uint32, cute.make_layout((LOW, SELECT_WARPS)), 16)
        wabove = smem.allocate_tensor(Uint32, cute.make_layout(SELECT_WARPS), 16)
        wpre = smem.allocate_tensor(Uint32, cute.make_layout((2, SELECT_WARPS)), 16)
        pub = smem.allocate_tensor(Uint32, cute.make_layout(LOW + 1), 16)
        scan = smem.allocate_tensor(Uint32, cute.make_layout(SELECT_WARPS), 16)
        info = smem.allocate_tensor(Int32, cute.make_layout(8), 16)
        whist[lane, warp] = Uint32(0)
        length = row_ends[row]
        emit_args = out, out, (Int64(0), Int32(0), Int32(0)), Int32(0), row, Int32(0)
        hrow = hist_g.iterator.toint() + Int64(row) * Int64(BINS * 4)
        self.stamp(dbg, row, 0, tid)
        self.pdl()
        self.stamp(dbg, row, 1, tid)
        if cutlass.const_expr(self.stamps):
            if tid == 0:
                dbg[row, 7] = Int64(smid())
        # The row histogram -> SMEM; re-zero it for the next call.
        for b in cutlass.range(tid, BINS, SELECT_THREADS, unroll=1):
            hist[b] = load_words(hrow + Int64(b) * 4, count=1, cache_policy="cg")[0]
            st_global_u32(hrow + Int64(b) * 4, Uint32(0))
        cute.arch.sync_threads()
        if length <= K:
            n = cutlass.max(length, Int32(0))
            for e in cutlass.range(tid, K, SELECT_THREADS, unroll=1):
                if e < n:
                    out[row, e] = e
                else:
                    out[row, e] = Int32(-1)
            if tid == 0:
                valid[row] = n
        else:
            address = logits.iterator.toint() + Int64(row) * Int64(self.pitch * 2)
            vectors = (length + 7) // 8
            per_warp = (vectors + SELECT_WARPS - 1) // SELECT_WARPS
            w0 = cutlass.min(warp * per_warp, vectors)
            w1 = cutlass.min(w0 + per_warp, vectors)
            self.stamp(dbg, row, 2, tid)
            topdown(hist, BINS, Uint32(K), info, 2, scan, tid, warp, lane)
            high = Uint32(info[2])
            self.stamp(dbg, row, 3, tid)
            # Pass A: per warp, keys above the K-th key's bin and the bin's low-digit histogram.
            above = Uint32(0)
            for v in cutlass.range(w0 + lane, w1, 32, unroll=1):
                keys = vector_keys(self.vector(address, v), v, length)
                for e in cutlass.range_constexpr(8):
                    if v * 8 + e < length:
                        key = half(keys, e)
                        if (key >> Uint32(5)) > high:
                            above += Uint32(1)
                        elif (key >> Uint32(5)) == high:
                            shared_add(whist.iterator + warp * LOW + (key & Uint32(31)), 1)
            for i in cutlass.range_constexpr(5):
                above += cute.arch.shuffle_sync_bfly(above, 1 << i)
            if lane == 0:
                wabove[warp] = above
            cute.arch.sync_threads()
            self.publish(whist, wabove, pub, tid)
            self.resolve(pub, info, whist, wabove, wpre, Uint32(info[3]), warp, lane)
            self.stamp(dbg, row, 4, tid)
            threshold = (high << Uint32(5)) | Uint32(info[4])
            take = Uint32(info[5])
            carry_a = wpre[0, warp]
            carry_t = wpre[1, warp]
            # Pass B: the ordered emit (IndexerSelect.exact).
            for base in cutlass.range(w0, w1, 32, unroll=1):
                v = base + lane
                keys = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
                if v < w1:
                    keys = vector_keys(self.vector(address, v), v, length)
                n_a = Uint32(0)
                n_t = Uint32(0)
                for e in cutlass.range_constexpr(8):
                    if v < w1 and v * 8 + e < length:
                        if half(keys, e) > threshold:
                            n_a += Uint32(1)
                        elif half(keys, e) == threshold:
                            n_t += Uint32(1)
                packed = (n_a << Uint32(16)) | n_t
                inclusive = warp_inclusive(packed, lane)
                exclusive = inclusive - packed
                total = cute.arch.shuffle_sync(inclusive, 31)
                pos_a = carry_a + (exclusive >> Uint32(16))
                pos_t = carry_t + (exclusive & Uint32(0xFFFF))
                if packed != Uint32(0):
                    for e in cutlass.range_constexpr(8):
                        key = half(keys, e)
                        if v * 8 + e < length:
                            if key > threshold:
                                out[row, Int32(pos_a + cutlass.min(pos_t, take))] = v * 8 + e
                                pos_a += Uint32(1)
                            elif key == threshold:
                                if pos_t < take:
                                    out[row, Int32(pos_a + pos_t)] = v * 8 + e
                                pos_t += Uint32(1)
                carry_a += total >> Uint32(16)
                carry_t += total & Uint32(0xFFFF)
            if tid == 0:
                valid[row] = Int32(K)
            if cutlass.const_expr(self.stamps):
                cute.arch.sync_threads()
                self.stamp(dbg, row, 5, tid)
