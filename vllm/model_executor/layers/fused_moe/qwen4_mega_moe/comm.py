# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch (+ local expert sort) and combine kernels of the Qwen4 MoE megakernel.

Dispatch quantizes every local token to NVFP4 once and bulk-copies it to each
rank that owns at least one of its top-k experts, into the receiver's
``[src_rank][token]`` slab; routing rows go to every rank. After all sources
have signalled, each rank sorts its local (token, expert) pairs into
128-row expert tiles for the grouped GEMMs.

Combine pushes the expert rank's pre-summed row of every received token back
to the token's home rank, then each rank sums at most ``NUM_RANKS`` partial
rows per token in fp32.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx
from .layout import (
    GEMM_EXPERTS,
    LOCAL_EXPERTS,
    MAX_CHUNKS,
    MAX_GROUPS,
    MAX_SEGS,
    NUM_RANKS,
    ROW_BYTES,
    SF_BYTES,
    SLOTS,
    SORT_EXPERTS,
    TILE_M,
    TOPK,
    X_BYTES,
    LocalLayout,
    SymmLayout,
)

SLOT_BYTES = X_BYTES + SF_BYTES  # 1440
BLOCKS_PER_LANE = SF_BYTES // 32  # 5 blocks of 16 elements per lane
NO_EXPERT = -1
EPL = SORT_EXPERTS // 32  # experts per lane in the warp-0 offset scan


def _rank_of(expert_id):
    return expert_id // LOCAL_EXPERTS


class DispatchSort:
    """One launch: quantize + push tokens, signal, wait, sort local pairs."""

    def __init__(
        self,
        cap: int,
        num_ctas: int,
        warps: int = 8,
        slots: int = 4,
        trace: bool = False,
        pdl: bool = False,
        single_sort: bool = False,
        dyn: bool = False,
        direct_write_home_rank: bool = False,
        order_blocks: int = 0,
        stream_group: int = 0,
        early_groups: int = 0,
    ):
        self.cap = cap
        self.num_ctas = num_ctas
        self.warps = warps
        self.slots = slots
        self.trace = trace
        self.pdl = pdl
        self.single_sort = single_sort
        # > 0: each expert's rows are placed in CTA (= received row) order and
        # tile_order lists the tiles by row block (tile j of n -> block
        # j * order_blocks // n), then by expert, so FC2's reduce target rows
        # stay in L2 for a block.
        self.order_blocks = order_blocks
        assert order_blocks <= 4 and not (order_blocks and single_sort)
        # the token cursor is reset after the grid barrier
        assert not (dyn and single_sort)
        # Rows/tokens are claimed in chunks from an atomic cursor instead of a
        # fixed stride, so CTAs that push faster take more of them.
        self.dyn = dyn
        self.chunk = 4 if dyn else 1
        # Rows with a single local expert: DispatchSort counts each row's local
        # pairs in rlocal, FC2 copies such rows straight to the home rank,
        # Combine skips them and clears rlocal.
        self.direct_write_home_rank = direct_write_home_rank
        # > 0: streaming dispatch with groups of this many local experts. Only
        # routing is exchanged here; every token row goes to this rank's own
        # slab and into the push list of each remote destination, ordered by
        # the group of its lowest local expert there (DispatchPush sends them
        # while FC1 runs and flags each group).
        self.stream_group = stream_group
        # Rows whose group is below this go out here as when not streaming:
        # FC1's first tiles need them at once.
        self.early_groups = early_groups
        self.num_segs = (
            (LOCAL_EXPERTS // stream_group) * (NUM_RANKS - 1) if stream_group else 0
        )
        assert not stream_group or (
            LOCAL_EXPERTS // stream_group <= MAX_GROUPS and not single_sort
        )
        self.sl = SymmLayout(cap)
        self.ll = LocalLayout(cap)
        self.threads = warps * 32

    @cute.jit
    def _stamp(self, lws, kernel_id: int, slot: int):
        if cutlass.const_expr(self.trace):
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            if tidx == 0:
                addr = (
                    lws + self.ll.trace + Int64((kernel_id * 256 + bidx) * 8 + slot) * 8
                )
                ptx.st_b64(addr, ptx.globaltimer())

    @cute.jit
    def _first(self, cursor, lane, bidx, warp):
        res = bidx * self.warps + warp
        if cutlass.const_expr(self.dyn):
            res = _claim(cursor, self.chunk, lane)
        return res

    @cute.jit
    def _next(self, cursor, lane, cur):
        res = cur + self.num_ctas * self.warps
        if cutlass.const_expr(self.dyn):
            res = _claim(cursor, self.chunk, lane)
        return res

    @cute.jit
    def __call__(
        self,
        hs: Int64,
        ids: Int64,
        w: Int64,
        m: Int32,
        gs_ptr: Int64,
        peers: Int64,
        rank: Int32,
        lws: Int64,
        stream: cuda.CUstream,
    ):
        smem = self.warps * self.slots * SLOT_BYTES + 8 * SORT_EXPERTS * 4 + 256
        smem += 2 * MAX_SEGS * 4 + 16
        if cutlass.const_expr(self.order_blocks > 0):
            smem += (self.num_ctas * GEMM_EXPERTS + 4 * SORT_EXPERTS + 64) * 4
        self.kernel(hs, ids, w, m, gs_ptr, peers, rank, lws).launch(
            grid=[self.num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            smem=smem,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        hs: Int64,
        ids: Int64,
        w: Int64,
        m: Int32,
        gs_ptr: Int64,
        peers: Int64,
        rank: Int32,
        lws: Int64,
    ):
        sl, ll = self.sl, self.ll
        cap = self.cap
        G = self.num_ctas
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32

        alloc = cutlass.utils.SmemAllocator()
        slots_ptr = alloc.allocate_array(
            cutlass.Uint8, self.warps * self.slots * SLOT_BYTES, byte_alignment=128
        )
        sort_ptr = alloc.allocate_array(Int32, 8 * SORT_EXPERTS + 64, byte_alignment=16)
        s_slots = slots_ptr.toint()
        s_sort = sort_ptr.toint()
        s_hist = s_sort
        s_base = s_sort + SORT_EXPERTS * 4
        s_cur = s_sort + 2 * SORT_EXPERTS * 4
        s_start = s_sort + 3 * SORT_EXPERTS * 4
        s_cnt = s_sort + 4 * SORT_EXPERTS * 4
        s_tstart = s_sort + 5 * SORT_EXPERTS * 4
        s_misc = s_sort + 8 * SORT_EXPERTS * 4
        s_seg = alloc.allocate_array(Int32, 2 * MAX_SEGS, byte_alignment=16).toint()
        s_sstart = s_seg + MAX_SEGS * 4
        s_mat = Int32(0)
        s_bpre = Int32(0)
        if cutlass.const_expr(self.order_blocks > 0):
            s_bpre = alloc.allocate_array(
                Int32, 4 * SORT_EXPERTS + 64, byte_alignment=16
            ).toint()
            s_mat = alloc.allocate_array(
                Int32, self.num_ctas * GEMM_EXPERTS, byte_alignment=16
            ).toint()

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        ep = ptx.ld_volatile_b32(lws + ll.epoch)
        self._stamp(lws, 0, 0)
        par = ep & 1
        local = ptx.ld_b64(peers + Int64(rank) * 8)

        # zero sort scratch
        i = tidx
        while i < 3 * SORT_EXPERTS:
            ptx.sts_b32(s_sort + i * 4, 0)
            i += self.threads
        i = tidx
        while i < MAX_SEGS:
            ptx.sts_b32(s_seg + i * 4, 0)
            i += self.threads

        # ------------------------------------------------------------------
        # Phase 0: quantize and push local tokens
        # ------------------------------------------------------------------
        gs = ptx.as_f32(ptx.ld_b32(gs_ptr))
        inv_gs = ptx.rcp(gs)
        pb = [ptx.ld_b64(peers + d * 8) for d in range(NUM_RANKS)]
        slot = Int32(0)
        base = self._first(lws + ll.disp_head, lane, bidx, warp)
        while base < m:
            t_end = base + self.chunk
            if t_end > m:
                t_end = m
            t = base
            while t < t_end:
                my_id = Int32(-1)
                my_w = Int32(0)
                if lane < TOPK:
                    my_id = ptx.ld_b32(ids + Int64(t * TOPK + lane) * 4)
                    my_w = ptx.ld_b32(w + Int64(t * TOPK + lane) * 4)
                src = hs + Int64(t) * ROW_BYTES
                raw = []
                for j in cutlass.range_constexpr(BLOCKS_PER_LANE):
                    b = lane + 32 * j
                    raw.append(ptx.ld_v4(src + b * 32))
                    raw.append(ptx.ld_v4(src + b * 32 + 16))
                dst_rank = Int32(NUM_RANKS)
                if lane < TOPK:
                    dst_rank = _rank_of(my_id)
                mask = Int32(0)
                for d in cutlass.range_constexpr(NUM_RANKS):
                    if cute.arch.vote_any_sync(dst_rank == d):
                        mask = mask | (1 << d)

                if lane == 0:
                    ptx.bulk_wait_read(self.slots - 1)
                cute.arch.sync_warp()
                s_row = s_slots + (warp * self.slots + slot) * SLOT_BYTES
                for j in cutlass.range_constexpr(BLOCKS_PER_LANE):
                    b = lane + 32 * j
                    q = raw[2 * j]
                    r = raw[2 * j + 1]
                    v = []
                    for x in (q[0], q[1], q[2], q[3], r[0], r[1], r[2], r[3]):
                        v.append(ptx.bf16x2_lo(x))
                        v.append(ptx.bf16x2_hi(x))
                    amax = Float32(0.0)
                    for e in v:
                        amax = ptx.absmax(e, amax)
                    sf = ptx.f32_to_e4m3(gs * (amax * Float32(1.0 / 6.0)))
                    sff = ptx.e4m3_to_f32(sf)
                    scale = Float32(0.0)
                    if sff != Float32(0.0):
                        scale = ptx.rcp(sff * inv_gs)
                    p0 = ptx.f32x8_to_e2m1x8(*[e * scale for e in v[:8]])
                    p1 = ptx.f32x8_to_e2m1x8(*[e * scale for e in v[8:]])
                    ptx.sts_v2(s_row + b * 8, p0, p1)
                    ptx.sts_u8(s_row + X_BYTES + b, sf)
                pgs = [Int32(255)] * (NUM_RANKS - 1)
                if cutlass.const_expr(self.stream_group > 0):
                    pgs = self._push_keys(lws, t, rank, dst_rank, my_id, lane, s_seg)
                if lane < SLOTS:
                    row = Int64(rank * cap + t) * SLOTS + lane
                    for d in cutlass.range_constexpr(NUM_RANKS):
                        ptx.st_b32(pb[d] + sl.ids + row * 4, my_id)
                        ptx.st_b32(pb[d] + sl.w + row * 4, my_w)
                ptx.fence_proxy_async_shared()
                cute.arch.sync_warp()
                if lane == 0:
                    tok = Int64(rank * cap + t)
                    if cutlass.const_expr(self.stream_group > 0):
                        _push_token(local, sl, tok, s_row)
                        ptx.bulk_s2g(
                            lws + ll.stage + Int64(t) * SLOT_BYTES, s_row, SLOT_BYTES
                        )
                        if cutlass.const_expr(self.early_groups > 0):
                            for di in cutlass.range_constexpr(NUM_RANKS - 1):
                                if pgs[di] < self.early_groups:
                                    dd = (rank + 1 + di) % NUM_RANKS
                                    pdst = pb[0]
                                    for rq in cutlass.range_constexpr(1, NUM_RANKS):
                                        if dd == rq:
                                            pdst = pb[rq]
                                    _push_token(pdst, sl, tok, s_row)
                    else:
                        for d in cutlass.range_constexpr(NUM_RANKS):
                            if ((mask >> d) & 1) != 0:
                                _push_token(pb[d], sl, tok, s_row)
                    ptx.bulk_commit()
                slot = (slot + 1) % self.slots
                t += 1
            base = self._next(lws + ll.disp_head, lane, base)

        self._stamp(lws, 0, 1)
        if lane == 0:
            ptx.bulk_wait(0)
            ptx.fence_proxy_async()
        if bidx == 0:
            if tidx == 0:
                for d in cutlass.range_constexpr(NUM_RANKS):
                    ptx.st_b32(pb[d] + sl.recv_m + rank * 4, m)
        cute.arch.barrier()
        self._stamp(lws, 0, 2)
        if cutlass.const_expr(self.stream_group > 0):
            i = tidx
            while i < self.num_segs:
                h = ptx.lds_b32(s_seg + i * 4)
                if h > 0:
                    ptx.atom_add_gpu(lws + ll.seg_cnt + (par * MAX_SEGS + i) * 4, h)
                i += self.threads
            if bidx == 0:
                if tidx == 0:
                    ptx.st_b32(lws + ll.fc1_ctr, 0)
            _signal_flag_once(lws + ll.arrive0, G, pb, sl.rout_flag, rank, ep + 1)
        else:
            _signal_peers_once(lws + ll.arrive0, G, pb, sl.disp_cnt, rank)

        # ------------------------------------------------------------------
        # Phase 1: wait for every source
        # ------------------------------------------------------------------
        if cutlass.const_expr(self.stream_group > 0):
            _wait_flags_or(local + sl.rout_flag, local + sl.disp_cnt, ep + 1)
        else:
            _wait_flags(local + sl.disp_cnt, ep + 1)
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        self._stamp(lws, 0, 3)

        # ------------------------------------------------------------------
        # Phase 2: sort local pairs by expert
        # ------------------------------------------------------------------
        m0 = ptx.ld_volatile_b32(local + sl.recv_m)
        m1 = ptx.ld_volatile_b32(local + sl.recv_m + 4)
        m2 = ptx.ld_volatile_b32(local + sl.recv_m + 8)
        m3 = ptx.ld_volatile_b32(local + sl.recv_m + 12)
        e1 = m0 * SLOTS
        e2 = e1 + m1 * SLOTS
        e3 = e2 + m2 * SLOTS
        total = e3 + m3 * SLOTS
        if cutlass.const_expr(self.single_sort):
            # Tiny batches: CTA 0 sorts everything in smem, no grid barrier.
            lo = Int32(0)
            hi = total * Int32(bidx == 0)
        else:
            chunk = (total + G - 1) // G
            lo = bidx * chunk
            hi = lo + chunk
            if hi > total:
                hi = total
        lo_e = rank * LOCAL_EXPERTS

        T = self.threads
        i = lo + tidx
        while i < hi:
            raw = [self._raw_id(i + u * T, hi, e1, e2, e3, local) for u in range(4)]
            les = [_local_of(x, lo_e) for x in raw]
            for u in cutlass.range_constexpr(4):
                if les[u] >= 0:
                    ptx.atom_add_shared(s_hist + les[u] * 4, 1)
            i += 4 * T
        cute.arch.barrier()
        self._stamp(lws, 0, 4)
        counts = lws + ll.counts + par * SORT_EXPERTS * 4
        if cutlass.const_expr(not self.single_sort):
            if tidx < SORT_EXPERTS:
                h = ptx.lds_b32(s_hist + tidx * 4)
                b0 = Int32(0)
                if h > 0:
                    b0 = ptx.atom_add_gpu(counts + tidx * 4, h)
                ptx.sts_b32(s_base + tidx * 4, b0)
                if cutlass.const_expr(self.order_blocks > 0):
                    if tidx < GEMM_EXPERTS:
                        ptx.st_b32(
                            lws + ll.hist_all + (bidx * GEMM_EXPERTS + tidx) * 4, h
                        )
            cute.arch.barrier()
            _grid_barrier(lws + ll.gbar_cnt, lws + ll.gbar, G)
            if cutlass.const_expr(self.order_blocks > 0):
                # base of this CTA in each expert = rows of lower CTAs
                n4 = bidx * (GEMM_EXPERTS // 4)
                q = tidx
                while q < n4:
                    v = ptx.ld_cg_v4(lws + ll.hist_all + Int64(q) * 16)
                    ptx.sts_v4(s_mat + q * 16, v[0], v[1], v[2], v[3])
                    q += self.threads
                cute.arch.barrier()
                if tidx < GEMM_EXPERTS:
                    run = Int32(0)
                    cc = Int32(0)
                    while cc < bidx:
                        run += ptx.lds_b32(s_mat + (cc * GEMM_EXPERTS + tidx) * 4)
                        cc += 1
                    ptx.sts_b32(s_base + tidx * 4, run)
                cute.arch.barrier()
            if cutlass.const_expr(self.dyn):
                if bidx == 0:
                    if tidx == 0:
                        ptx.st_b32(lws + ll.disp_head, 0)
        self._stamp(lws, 0, 5)

        # per-expert padded starts (warp 0, 4 experts per lane)
        if warp == 0:
            c = []
            nt = []
            for k in cutlass.range_constexpr(EPL):
                if cutlass.const_expr(self.single_sort):
                    ck = ptx.lds_b32(s_hist + (lane * EPL + k) * 4)
                else:
                    ck = ptx.ld_volatile_b32(counts + (lane * EPL + k) * 4)
                c.append(ck)
                nt.append((ck + TILE_M - 1) // TILE_M)
            s = nt[0]
            for k in cutlass.range_constexpr(1, EPL):
                s = s + nt[k]
            incl = s
            for off in cutlass.range_constexpr(5):
                o = 1 << off
                v = cute.arch.shuffle_sync(incl, lane - o)
                if lane >= o:
                    incl = incl + v
            run = incl - s
            for k in cutlass.range_constexpr(EPL):
                e = lane * EPL + k
                ptx.sts_b32(s_cnt + e * 4, c[k])
                ptx.sts_b32(s_tstart + e * 4, run)
                ptx.sts_b32(s_start + e * 4, run * TILE_M)
                run = run + nt[k]
            if lane == 31:
                ptx.sts_b32(s_misc, incl)
            if cutlass.const_expr(self.order_blocks > 0):
                # start of (block b, expert e) in tile_order
                nb = self.order_blocks
                blk_base = Int32(0)
                for b in cutlass.range_constexpr(nb):
                    cb = [
                        (nt[k] * (b + 1) + nb - 1) // nb - (nt[k] * b + nb - 1) // nb
                        for k in range(EPL)
                    ]
                    sb = cb[0]
                    for k in cutlass.range_constexpr(1, EPL):
                        sb = sb + cb[k]
                    ib = sb
                    for off in cutlass.range_constexpr(5):
                        o = 1 << off
                        v = cute.arch.shuffle_sync(ib, lane - o)
                        if lane >= o:
                            ib = ib + v
                    rb = blk_base + ib - sb
                    for k in cutlass.range_constexpr(EPL):
                        ptx.sts_b32(
                            s_bpre + (b * SORT_EXPERTS + lane * EPL + k) * 4, rb
                        )
                        rb = rb + cb[k]
                    blk_base = blk_base + cute.arch.shuffle_sync(ib, 31)
        cute.arch.barrier()

        if bidx == 0:
            if tidx == 0:
                ptx.st_b32(lws + ll.ntiles, ptx.lds_b32(s_misc))
            if tidx < GEMM_EXPERTS:
                ce = ptx.lds_b32(s_cnt + tidx * 4)
                ts = ptx.lds_b32(s_tstart + tidx * 4)
                st0 = ptx.lds_b32(s_start + tidx * 4)
                lim = st0 + ce
                k = Int32(0)
                while k * TILE_M < ce:
                    ptx.st_b32(lws + ll.tile_expert + (ts + k) * 4, tidx)
                    ptx.st_b32(lws + ll.tile_limit + (ts + k) * 4, lim)
                    k += 1
                if cutlass.const_expr(self.order_blocks > 0):
                    nb = self.order_blocks
                    n_e = (ce + TILE_M - 1) // TILE_M
                    k = Int32(0)
                    while k < n_e:
                        b = k * nb // n_e
                        first = (b * n_e + nb - 1) // nb
                        pos = (
                            ptx.lds_b32(s_bpre + (b * SORT_EXPERTS + tidx) * 4)
                            + k
                            - first
                        )
                        ptx.st_b32(lws + ll.tile_order + pos * 4, ts + k)
                        k += 1
            if tidx < SORT_EXPERTS:
                # counts of the other parity are free: clear for the next call
                ptx.st_b32(lws + ll.counts + (1 - par) * SORT_EXPERTS * 4 + tidx * 4, 0)
            i = tidx
            while i < MAX_SEGS:
                ptx.st_b32(lws + ll.seg_cnt + ((1 - par) * MAX_SEGS + i) * 4, 0)
                ptx.st_b32(lws + ll.seg_cur + ((1 - par) * MAX_SEGS + i) * 4, 0)
                i += self.threads
        if cutlass.const_expr(self.stream_group > 0):
            # FC1 still issues (predicated-off) scale loads for a tile's padding
            # rows from their perm entries; point them at a row that is already
            # in place (own token 0) so no line of a row still in flight is
            # cached early.
            pe = bidx
            while pe < GEMM_EXPERTS:
                pc = ptx.lds_b32(s_cnt + pe * 4)
                ps = ptx.lds_b32(s_start + pe * 4)
                pad_end = ps + (pc + TILE_M - 1) // TILE_M * TILE_M
                pq = ps + pc + tidx
                while pq < pad_end:
                    ptx.st_b32(lws + ll.perm + Int64(pq) * 4, rank * cap * SLOTS)
                    pq += self.threads
                pe += G

        i = lo + tidx
        while i < hi:
            raw = [self._raw_id(i + u * T, hi, e1, e2, e3, local) for u in range(4)]
            les = [_local_of(x, lo_e) for x in raw]
            for u in cutlass.range_constexpr(4):
                le = les[u]
                if le >= 0:
                    pos = (
                        ptx.lds_b32(s_start + le * 4)
                        + ptx.lds_b32(s_base + le * 4)
                        + ptx.atom_add_shared(s_cur + le * 4, 1)
                    )
                    ex = self._expanded(i + u * T, e1, e2, e3)
                    ptx.st_b32(lws + ll.perm + Int64(pos) * 4, ex)
                    if cutlass.const_expr(self.direct_write_home_rank):
                        row = Int64(ex // SLOTS)
                        ptx.red_relaxed_gpu_add(lws + ll.rlocal + row * 4, 1)
            i += 4 * T
        if cutlass.const_expr(self.stream_group > 0):
            self._scatter_push_list(lws, m, par, s_sstart)
        self._stamp(lws, 0, 6)

    @cute.jit
    def _push_keys(self, lws, t, rank, dst_rank, my_id, lane, s_seg):
        """Group of t's lowest local expert per remote destination (255 =
        none); tkey[t] keeps only the groups left for DispatchPush."""
        key = Int32(0)
        gs = []
        for di in cutlass.range_constexpr(NUM_RANKS - 1):
            d = (rank + 1 + di) % NUM_RANKS
            cand = Int32(LOCAL_EXPERTS)
            if dst_rank == d:
                cand = my_id - d * LOCAL_EXPERTS
            lo = cute.arch.warp_redux_sync(cand, "min")
            g = Int32(255)
            if lo < LOCAL_EXPERTS:
                g = lo // self.stream_group
            gs.append(g)
            gk = g
            if g < self.early_groups:
                gk = Int32(255)
            key = key | (gk << (8 * di))
        if lane == 0:
            ptx.st_b32(lws + self.ll.tkey + Int64(t) * 4, key)
            for di in cutlass.range_constexpr(NUM_RANKS - 1):
                g = gs[di]
                if g != 255:
                    if g >= self.early_groups:
                        ptx.atom_add_shared(s_seg + (g * (NUM_RANKS - 1) + di) * 4, 1)
        return gs

    @cute.jit
    def _scatter_push_list(self, lws, m, par, s_sstart):
        """After the grid barrier: segment starts, then each token's entries."""
        ll = self.ll
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        spl = (self.num_segs + 31) // 32
        if warp == 0:
            u = []
            for k in cutlass.range_constexpr(spl):
                sg = lane * spl + k
                c = Int32(0)
                if sg < self.num_segs:
                    c = ptx.ld_volatile_b32(
                        lws + ll.seg_cnt + (par * MAX_SEGS + sg) * 4
                    )
                u.append((c + 3) // 4)
            tot = u[0]
            for k in cutlass.range_constexpr(1, spl):
                tot = tot + u[k]
            incl = tot
            for off in cutlass.range_constexpr(5):
                o = 1 << off
                v = cute.arch.shuffle_sync(incl, lane - o)
                if lane >= o:
                    incl = incl + v
            run = incl - tot
            for k in cutlass.range_constexpr(spl):
                sg = lane * spl + k
                if sg < self.num_segs:
                    ptx.sts_b32(s_sstart + sg * 4, run * 4)
                run = run + u[k]
        cute.arch.barrier()
        t = bidx * self.threads + tidx
        while t < m:
            key = ptx.ld_volatile_b32(lws + ll.tkey + Int64(t) * 4)
            for di in cutlass.range_constexpr(NUM_RANKS - 1):
                g = (key >> (8 * di)) & 255
                if g != 255:
                    sg = g * (NUM_RANKS - 1) + di
                    pos = ptx.lds_b32(s_sstart + sg * 4) + ptx.atom_add_gpu(
                        lws + ll.seg_cur + (par * MAX_SEGS + sg) * 4, 1
                    )
                    ptx.st_b32(lws + ll.push_list + Int64(pos) * 4, (t << 9) | sg)
            t += self.num_ctas * self.threads

    @cute.jit
    def _raw_id(self, i, hi, e1, e2, e3, local):
        res = Int32(NO_EXPERT)
        if i < hi:
            s, rem = _src_of(i, e1, e2, e3)
            row = Int64(s * self.cap) * SLOTS + rem
            res = ptx.ld_b32(local + self.sl.ids + row * 4)
        return res

    @cute.jit
    def _expanded(self, i, e1, e2, e3):
        s, rem = _src_of(i, e1, e2, e3)
        return s * self.cap * SLOTS + rem


class DispatchPush:
    """Streaming dispatch, second part, run by FC1's first ``num_ctas`` CTAs
    before they take GEMM tiles.

    Sends the rows of DispatchSort's push list (segments of (expert group,
    remote destination) in group order, 4-row units) from this rank's staged
    rows to the destinations' slabs. Once all units of a segment have landed,
    the destination's group flag of this rank gets ``epoch + 1``. This rank's
    own rows are already in place, so its own group flags are set up front; at
    the end ``disp_cnt`` is bumped on every rank as by a non-streaming
    dispatch.
    """

    LAG = 2  # units accounted once this many newer ones were committed

    def __init__(
        self,
        cap: int,
        num_ctas: int,
        stream_group: int,
        warps: int = 8,
        ring: int = 2,
    ):
        self.cap = cap
        self.num_ctas = num_ctas
        # pushing warps (the CTA may have more; they only join the barriers)
        self.warps = warps
        # 4-row units per warp being loaded / sent (>= 2)
        self.ring = ring
        self.num_groups = LOCAL_EXPERTS // stream_group
        self.num_segs = self.num_groups * (NUM_RANKS - 1)
        assert self.num_groups <= MAX_GROUPS
        assert (2 * MAX_SEGS + 32 + warps * self.LAG) * 4 <= self.TABLE_BYTES
        self.sl = SymmLayout(cap)
        self.ll = LocalLayout(cap)

    TABLE_BYTES = 2048  # segment unit starts, counts, per-warp lag queues

    def key(self):
        return (self.cap, self.num_ctas, self.num_groups, self.warps, self.ring)

    def smem_bytes(self) -> int:
        """Shared memory of ``run`` besides its mbarriers (128 B aligned)."""
        return self.TABLE_BYTES + self.warps * self.ring * 4 * SLOT_BYTES

    @cute.jit
    def _dest_base(self, pb, rank, sg):
        di = sg % (NUM_RANKS - 1)
        d = (rank + 1 + di) % NUM_RANKS
        base = pb[0]
        for q in cutlass.range_constexpr(1, NUM_RANKS):
            if d == q:
                base = pb[q]
        return base

    @cute.jit
    def _unit_rows(self, lws, u, s_ustart, s_cnt):
        """Segment of unit u and its number of valid rows."""
        sg = ptx.ld_b32(lws + self.ll.push_list + Int64(4 * u) * 4) & 511
        end = ptx.lds_b32(s_ustart + sg * 4) * 4 + ptx.lds_b32(s_cnt + sg * 4)
        return sg, cutlass.min(end - 4 * u, 4)

    @cute.jit
    def _seg_done(self, lws, pb, rank, ep, sg, s_ustart):
        """Count one landed unit of segment sg; flag the segment when complete."""
        ptx.fence_proxy_async()
        ctr = lws + self.ll.seg_done + sg * 128
        units = ptx.lds_b32(s_ustart + (sg + 1) * 4) - ptx.lds_b32(s_ustart + sg * 4)
        old = ptx.atom_add_acq_rel_gpu(ctr, 1)
        if old + 1 == units:
            ptx.st_b32(ctr, 0)
            ptx.fence_acq_rel_sys()
            g = sg // (NUM_RANKS - 1)
            ptx.st_relaxed_sys(
                self._dest_base(pb, rank, sg)
                + self.sl.grp_flag
                + (g * NUM_RANKS + rank) * 4,
                ep + 1,
            )

    @cute.jit
    def run(self, peers, rank, lws, pidx, s_base, s_mbar):
        """Push on CTA ``pidx`` of ``num_ctas``; every thread of the CTA calls
        this (warps from ``warps`` on only join its barriers). ``s_base``:
        ``smem_bytes()`` of 128 B aligned smem, ``s_mbar``: ``warps * ring``
        mbarriers."""
        sl, ll = self.sl, self.ll
        cap = self.cap
        G = self.num_ctas
        R = self.ring
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        s_ustart = s_base
        s_cnt = s_base + (MAX_SEGS + 32) * 4
        s_lag = s_cnt + MAX_SEGS * 4
        s_rows = s_base + self.TABLE_BYTES

        ep = ptx.ld_volatile_b32(lws + ll.epoch)
        par = ep & 1
        local = ptx.ld_b64(peers + Int64(rank) * 8)
        pb = [ptx.ld_b64(peers + d * 8) for d in range(NUM_RANKS)]

        if tidx < self.warps * R:
            ptx.mbar_init(s_mbar + tidx * 8, 1)
        ptx.mbar_fence_init()
        spl = (self.num_segs + 31) // 32
        if warp == 0:
            u = []
            for k in cutlass.range_constexpr(spl):
                sg = lane * spl + k
                c = Int32(0)
                if sg < self.num_segs:
                    c = ptx.ld_volatile_b32(
                        lws + ll.seg_cnt + (par * MAX_SEGS + sg) * 4
                    )
                    ptx.sts_b32(s_cnt + sg * 4, c)
                u.append((c + 3) // 4)
            tot = u[0]
            for k in cutlass.range_constexpr(1, spl):
                tot = tot + u[k]
            incl = tot
            for off in cutlass.range_constexpr(5):
                o = 1 << off
                v = cute.arch.shuffle_sync(incl, lane - o)
                if lane >= o:
                    incl = incl + v
            run = incl - tot
            for k in cutlass.range_constexpr(spl):
                sg = lane * spl + k
                if sg < self.num_segs:
                    ptx.sts_b32(s_ustart + sg * 4, run)
                run = run + u[k]
            if lane == 31:
                ptx.sts_b32(s_ustart + self.num_segs * 4, incl)
        cute.arch.barrier()
        total = ptx.lds_b32(s_ustart + self.num_segs * 4)

        if pidx == 0:
            if warp == 1:
                # empty segments and this rank's own rows: nothing to wait for
                i = lane
                while i < self.num_segs:
                    if ptx.lds_b32(s_cnt + i * 4) == 0:
                        g = i // (NUM_RANKS - 1)
                        ptx.st_relaxed_sys(
                            self._dest_base(pb, rank, i)
                            + sl.grp_flag
                            + (g * NUM_RANKS + rank) * 4,
                            ep + 1,
                        )
                    i += 32
                i = lane
                while i < self.num_groups:
                    ptx.st_relaxed_sys(
                        local + sl.grp_flag + (i * NUM_RANKS + rank) * 4, ep + 1
                    )
                    i += 32

        if warp < self.warps:
            if lane == 0:
                rows = s_rows + warp * R * 4 * SLOT_BYTES
                mbars = s_mbar + warp * R * 8
                lagq = s_lag + warp * self.LAG * 4
                it = Int32(0)
                prev = Int32(-1)
                psg = Int32(0)
                pnv = Int32(0)
                pe = [Int32(0)] * 4
                sent = Int32(0)
                u = ptx.atom_add_gpu(lws + ll.push_ctl, 1)
                while u < total or prev >= 0:
                    nxt = total
                    cur = [Int32(0)] * 4
                    sgl = Int32(0)
                    nvl = Int32(0)
                    if u < total:
                        bl = it % R
                        ptx.bulk_wait_read(R - 2)
                        sgl, nvl = self._unit_rows(lws, u, s_ustart, s_cnt)
                        mb = mbars + bl * 8
                        ptx.mbar_expect_tx(mb, nvl * SLOT_BYTES)
                        for k in cutlass.range_constexpr(4):
                            if k < nvl:
                                cur[k] = ptx.ld_b32(
                                    lws + ll.push_list + Int64(4 * u + k) * 4
                                )
                                ptx.bulk_g2s(
                                    rows + (bl * 4 + k) * SLOT_BYTES,
                                    lws + ll.stage + Int64(cur[k] >> 9) * SLOT_BYTES,
                                    SLOT_BYTES,
                                    mb,
                                )
                        nxt = ptx.atom_add_gpu(lws + ll.push_ctl, 1)
                    if prev >= 0:
                        bs = (it - 1) % R
                        phase = ((it - 1) // R) & 1
                        while ptx.mbar_try_wait(mbars + bs * 8, phase) == 0:
                            pass
                        dst = self._dest_base(pb, rank, psg)
                        for k in cutlass.range_constexpr(4):
                            if k < pnv:
                                _push_token(
                                    dst,
                                    sl,
                                    Int64(rank * cap + (pe[k] >> 9)),
                                    rows + (bs * 4 + k) * SLOT_BYTES,
                                )
                        ptx.bulk_commit()
                        slot_q = lagq + (sent % self.LAG) * 4
                        if sent >= self.LAG:
                            ptx.bulk_wait(self.LAG)
                            self._seg_done(
                                lws, pb, rank, ep, ptx.lds_b32(slot_q), s_ustart
                            )
                        ptx.sts_b32(slot_q, psg)
                        sent += 1
                    prev = Int32(-1)
                    if u < total:
                        prev = u
                        psg = sgl
                        pnv = nvl
                        for k in cutlass.range_constexpr(4):
                            pe[k] = cur[k]
                    u = nxt
                    it += 1
                ptx.bulk_wait(0)
                k = cutlass.max(sent - self.LAG, Int32(0))
                while k < sent:
                    self._seg_done(
                        lws,
                        pb,
                        rank,
                        ep,
                        ptx.lds_b32(lagq + (k % self.LAG) * 4),
                        s_ustart,
                    )
                    k += 1
        cute.arch.barrier()
        if tidx == 0:
            arrive = lws + ll.push_ctl + 128
            old = ptx.atom_add_acq_rel_gpu(arrive, 1)
            if old == G - 1:
                ptx.st_b32(arrive, 0)
                ptx.st_b32(lws + ll.push_ctl, 0)
                ptx.fence_acq_rel_sys()
                for d in cutlass.range_constexpr(NUM_RANKS):
                    ptx.red_relaxed_sys_add(pb[d] + sl.disp_cnt + rank * 4, 1)


class Combine:
    """One launch: push pre-summed rows home, signal, wait, reduce, bump epoch.

    ``acc`` is the expert rank's ``[NUM_RANKS * cap, HIDDEN]`` bf16 buffer that
    the FC2 epilogue accumulates the routed outputs into; pushed rows are
    cleared for the next call.
    """

    CHUNKS = ROW_BYTES // 16  # 320 x 16 B per row

    def __init__(
        self,
        cap: int,
        num_ctas: int,
        warps: int = 8,
        slots: int = 4,
        trace: bool = False,
        pdl: bool = False,
        single_sort: bool = False,
        dyn: bool = False,
        direct_write_home_rank: bool = False,
        chunked: bool = False,
        num_chunks: int = 8,
        red_warps: int = 3,
        red_unit: int = 2,
    ):
        self.cap = cap
        self.num_ctas = num_ctas
        self.warps = warps
        self.slots = slots
        self.trace = trace
        self.pdl = pdl
        self.single_sort = single_sort
        # Rows/tokens are claimed in chunks from an atomic cursor instead of a
        # fixed stride, so CTAs that push faster take more of them.
        self.dyn = dyn
        self.chunk = 4 if dyn else 1
        # Rows with a single local expert: DispatchSort counts each row's local
        # pairs in rlocal, FC2 copies such rows straight to the home rank,
        # Combine skips them and clears rlocal.
        self.direct_write_home_rank = direct_write_home_rank
        # Push and reduce overlap per token chunk: rows go out chunk by chunk,
        # each chunk is signalled to its home rank once all its rows landed,
        # and ``red_warps`` warps per CTA (all warps after the push) reduce
        # chunks as they complete, ``red_unit`` tokens per claim.
        self.chunked = chunked
        self.num_chunks = num_chunks
        self.red_warps = red_warps
        self.red_unit = red_unit
        assert not chunked or (dyn and num_chunks <= MAX_CHUNKS)
        self.sl = SymmLayout(cap)
        self.ll = LocalLayout(cap)
        self.threads = warps * 32

    @cute.jit
    def _stamp(self, lws, kernel_id: int, slot: int):
        if cutlass.const_expr(self.trace):
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            if tidx == 0:
                addr = (
                    lws + self.ll.trace + Int64((kernel_id * 256 + bidx) * 8 + slot) * 8
                )
                ptx.st_b64(addr, ptx.globaltimer())

    @cute.jit
    def _first(self, cursor, lane, bidx, warp):
        res = bidx * self.warps + warp
        if cutlass.const_expr(self.dyn):
            res = _claim(cursor, self.chunk, lane)
        return res

    @cute.jit
    def _next(self, cursor, lane, cur, G):
        res = cur + G * self.warps
        if cutlass.const_expr(self.dyn):
            res = _claim(cursor, self.chunk, lane)
        return res

    @cute.jit
    def _push_row(self, vals, src, s, t, slot, s_slots, warp, lane, rank, pb):
        """Stage one acc row in smem, clear it, bulk-copy it to its home rank."""
        nchunk = self.CHUNKS // 32
        if lane == 0:
            ptx.bulk_wait_read(self.slots - 1)
        cute.arch.sync_warp()
        s_row = s_slots + (warp * self.slots + slot) * ROW_BYTES
        for c in cutlass.range_constexpr(nchunk):
            v = vals[c]
            ptx.sts_v4(s_row + (lane + 32 * c) * 16, v[0], v[1], v[2], v[3])
        for c in cutlass.range_constexpr(nchunk):
            ptx.st_v4(src + (lane + 32 * c) * 16, 0, 0, 0, 0)
        ptx.fence_proxy_async_shared()
        cute.arch.sync_warp()
        if lane == 0:
            dst = Int64(rank * self.cap + t) * ROW_BYTES + self.sl.comb
            base = pb[0]
            for d in cutlass.range_constexpr(1, NUM_RANKS):
                if s == d:
                    base = pb[d]
            ptx.bulk_s2g(base + dst, s_row, ROW_BYTES)
            ptx.bulk_commit()
        return (slot + 1) % self.slots

    @cute.jit
    def __call__(
        self,
        out: Int64,
        ids: Int64,
        m: Int32,
        acc: Int64,
        peers: Int64,
        rank: Int32,
        lws: Int64,
        stream: cuda.CUstream,
    ):
        smem = self.warps * self.slots * ROW_BYTES + 128
        self.kernel(out, ids, m, acc, peers, rank, lws).launch(
            grid=[self.num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            smem=smem,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        out: Int64,
        ids: Int64,
        m: Int32,
        acc: Int64,
        peers: Int64,
        rank: Int32,
        lws: Int64,
    ):
        alloc = cutlass.utils.SmemAllocator()
        slots_ptr = alloc.allocate_array(
            cutlass.Uint8, self.warps * self.slots * ROW_BYTES, byte_alignment=128
        )
        self.body(out, ids, m, acc, peers, rank, lws, slots_ptr.toint(), self.num_ctas)

    @cute.jit
    def body(
        self,
        out: Int64,
        ids: Int64,
        m: Int32,
        acc: Int64,
        peers: Int64,
        rank: Int32,
        lws: Int64,
        s_slots: Int32,
        G: Int32,
    ):
        """Combine on G co-resident CTAs; ``s_slots`` holds the push slots."""
        sl, ll = self.sl, self.ll
        tidx, _, _ = cute.arch.thread_idx()

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        ep = ptx.ld_volatile_b32(lws + ll.epoch)
        self._stamp(lws, 1, 0)
        local = ptx.ld_b64(peers + Int64(rank) * 8)
        lo_e = rank * LOCAL_EXPERTS

        # ------------------------------------------------------------------
        # Phase 0: push received tokens' partial sums home
        # ------------------------------------------------------------------
        m0 = ptx.ld_volatile_b32(local + sl.recv_m)
        m1 = ptx.ld_volatile_b32(local + sl.recv_m + 4)
        m2 = ptx.ld_volatile_b32(local + sl.recv_m + 8)
        m3 = ptx.ld_volatile_b32(local + sl.recv_m + 12)
        # Visit sources in the order rank+1, rank+2, rank+3, rank so that the
        # ranks push to distinct destinations at any time (no incast).
        mr = [m0, m1, m2, m3]
        sel = [(rank + 1 + i) % NUM_RANKS for i in range(NUM_RANKS)]
        rot = [
            mr[0] * Int32(sel[i] == 0)
            + mr[1] * Int32(sel[i] == 1)
            + mr[2] * Int32(sel[i] == 2)
            + mr[3] * Int32(sel[i] == 3)
            for i in range(NUM_RANKS)
        ]
        e1 = rot[0]
        e2 = e1 + rot[1]
        e3 = e2 + rot[2]
        total = e3 + rot[3]
        pb = [ptx.ld_b64(peers + d * 8) for d in range(NUM_RANKS)]
        if cutlass.const_expr(self.chunked):
            self._combine_chunked(
                out, ids, m, acc, rank, lws, s_slots, local, ep, pb, mr, lo_e
            )
        else:
            self._combine_flat(
                out,
                ids,
                m,
                acc,
                rank,
                lws,
                s_slots,
                G,
                local,
                ep,
                pb,
                e1,
                e2,
                e3,
                total,
                lo_e,
            )

        # ------------------------------------------------------------------
        # Phase 2: the last CTA advances the epoch
        # ------------------------------------------------------------------
        cute.arch.barrier()
        self._stamp(lws, 1, 4)
        if tidx == 0:
            ptx.fence_acq_rel_gpu()
            old = ptx.atom_add_gpu(lws + ll.done, 1)
            if old == G - 1:
                ptx.st_b32(lws + ll.done, 0)
                if cutlass.const_expr(self.dyn):
                    ptx.st_b32(lws + ll.push_head, 0)
                if cutlass.const_expr(self.chunked):
                    ptx.st_b32(lws + ll.red_head, 0)
                ptx.fence_acq_rel_gpu()
                ptx.st_b32(lws + ll.epoch, ep + 1)

    @cute.jit
    def _combine_flat(
        self,
        out,
        ids,
        m,
        acc,
        rank,
        lws,
        s_slots,
        G,
        local,
        ep,
        pb,
        e1,
        e2,
        e3,
        total,
        lo_e,
    ):
        """Push all rows, one signal per peer, then reduce all tokens."""
        sl, ll = self.sl, self.ll
        cap = self.cap
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        nchunk = self.CHUNKS // 32
        slot = Int32(0)
        base = self._first(lws + ll.push_head, lane, bidx, warp)
        while base < total:
            j_end = base + self.chunk
            if j_end > total:
                j_end = total
            j = base
            while j < j_end:
                si, t = _src_of(j, e1, e2, e3)
                s = (rank + 1 + si) % NUM_RANKS
                tok = Int64(s * cap + t)
                raw = Int32(NO_EXPERT)
                if lane < SLOTS:
                    raw = ptx.ld_b32(local + sl.ids + (tok * SLOTS + lane) * 4)
                src = acc + tok * ROW_BYTES
                vals = [ptx.ld_v4(src + (lane + 32 * c) * 16) for c in range(nchunk)]
                hit = _local_of(raw, lo_e) >= 0
                push = cute.arch.vote_any_sync(hit)
                if cutlass.const_expr(self.direct_write_home_rank):
                    nloc = cute.arch.popc(Int32(cute.arch.vote_ballot_sync(hit)))
                    if nloc > 0:
                        if lane == 0:
                            ptx.st_b32(lws + ll.rlocal + tok * 4, 0)
                    push = nloc > 1
                if push:
                    slot = self._push_row(
                        vals, src, s, t, slot, s_slots, warp, lane, rank, pb
                    )
                j += 1
            base = self._next(lws + ll.push_head, lane, base, G)

        self._stamp(lws, 1, 1)
        if lane == 0:
            ptx.bulk_wait(0)
            ptx.fence_proxy_async()
        cute.arch.barrier()
        self._stamp(lws, 1, 2)
        _signal_peers_once(lws + ll.arrive1, G, pb, sl.comb_cnt, rank)
        _wait_flags(local + sl.comb_cnt, ep + 1)
        self._stamp(lws, 1, 3)

        # ------------------------------------------------------------------
        # Phase 1: out[t] = sum of the partial rows of t's expert ranks
        # ------------------------------------------------------------------
        t = bidx * self.warps + warp
        while t < m:
            self._reduce_token(out, ids, local, t, lane)
            t += G * self.warps

    @cute.jit
    def _reduce_token(self, out, ids, local, t, lane):
        """out[t] = fp32 sum of the comb slots of t's expert ranks (one warp)."""
        sl, cap = self.sl, self.cap
        nchunk = self.CHUNKS // 32
        passes = 2
        per_pass = nchunk // passes
        r_of = Int32(NUM_RANKS)
        if lane < TOPK:
            r_of = _rank_of(ptx.ld_b32(ids + Int64(t * TOPK + lane) * 4))
        mask = Int32(0)
        for q in cutlass.range_constexpr(NUM_RANKS):
            if cute.arch.vote_any_sync(r_of == q):
                mask = mask | (1 << q)
        for hh in cutlass.range_constexpr(passes):
            cs = range(hh * per_pass, (hh + 1) * per_pass)
            loaded = []
            for q in cutlass.range_constexpr(NUM_RANKS):
                row = local + sl.comb + Int64(q * cap + t) * ROW_BYTES
                loaded.append([ptx.ld_v4(row + (lane + 32 * c) * 16) for c in cs])
            keep = [Int32(0) - ((mask >> q) & 1) for q in range(NUM_RANKS)]
            for ci, c in enumerate(cs):
                acc8 = [Float32(0.0)] * 8
                for q in cutlass.range_constexpr(NUM_RANKS):
                    v = [x & keep[q] for x in loaded[q][ci]]
                    for h in cutlass.range_constexpr(4):
                        acc8[2 * h] = acc8[2 * h] + ptx.bf16x2_lo(v[h])
                        acc8[2 * h + 1] = acc8[2 * h + 1] + ptx.bf16x2_hi(v[h])
                ptx.st_v4(
                    out + Int64(t) * ROW_BYTES + (lane + 32 * c) * 16,
                    ptx.pack_bf16x2(acc8[0], acc8[1]),
                    ptx.pack_bf16x2(acc8[2], acc8[3]),
                    ptx.pack_bf16x2(acc8[4], acc8[5]),
                    ptx.pack_bf16x2(acc8[6], acc8[7]),
                )

    @cute.jit
    def _push_one(
        self, acc, local, s, t, lo_e, slot, s_slots, warp, lane, rank, pb, lws
    ):
        """Push row (s, t) home if this rank pre-summed it; returns the slot."""
        sl, ll = self.sl, self.ll
        nchunk = self.CHUNKS // 32
        tok = Int64(s * self.cap + t)
        raw = Int32(NO_EXPERT)
        if lane < SLOTS:
            raw = ptx.ld_b32(local + sl.ids + (tok * SLOTS + lane) * 4)
        hit = _local_of(raw, lo_e) >= 0
        push = cute.arch.vote_any_sync(hit)
        if cutlass.const_expr(self.direct_write_home_rank):
            nloc = cute.arch.popc(Int32(cute.arch.vote_ballot_sync(hit)))
            if nloc > 0:
                if lane == 0:
                    ptx.st_b32(lws + ll.rlocal + tok * 4, 0)
            push = nloc > 1
        res = slot
        if push:
            src = acc + tok * ROW_BYTES
            vals = [ptx.ld_v4(src + (lane + 32 * c) * 16) for c in range(nchunk)]
            res = self._push_row(vals, src, s, t, slot, s_slots, warp, lane, rank, pb)
        return res

    @cute.jit
    def _chunk_done(self, lws, pb, rank, ep, cw, nu, units, lane, lag: int):
        """Count this warp's completed units of chunk cw.

        The warp completing a chunk stores ``ep + 1`` into the chunk's flag on
        every home rank; the one completing the last chunk also bumps the flat
        ``comb_cnt`` counter, so flat-combine receivers work too.
        """
        sl, ll = self.sl, self.ll
        if lane == 0:
            ptx.bulk_wait(lag)
            ptx.fence_proxy_async()
            ctr = lws + ll.chunk_cnt + cw * 128
            old = ptx.atom_add_acq_rel_gpu(ctr, nu)
            if old + nu == units:
                ptx.st_b32(ctr, 0)
                ptx.fence_acq_rel_sys()
                for d in cutlass.range_constexpr(NUM_RANKS):
                    ptx.st_relaxed_sys(
                        pb[d] + sl.chunk_flag + (cw * NUM_RANKS + rank) * 4, ep + 1
                    )
                old = ptx.atom_add_acq_rel_gpu(lws + ll.chunks_done, 1)
                if old == self.num_chunks - 1:
                    ptx.st_b32(lws + ll.chunks_done, 0)
                    ptx.fence_acq_rel_sys()
                    for d in cutlass.range_constexpr(NUM_RANKS):
                        ptx.red_relaxed_sys_add(pb[d] + sl.comb_cnt + rank * 4, 1)
        cute.arch.sync_warp()

    @cute.jit
    def _wait_chunk(self, local, c, target, lane):
        """Lanes 0..NUM_RANKS-1 wait for chunk c from one source each.

        A source running the flat combine only bumps ``comb_cnt`` after all
        its rows, which also releases every chunk.
        """
        if lane < NUM_RANKS:
            flag = local + self.sl.chunk_flag + (c * NUM_RANKS + lane) * 4
            cnt = local + self.sl.comb_cnt + lane * 4
            pend = Int32(1)
            while pend != 0:
                pend = Int32(ptx.ld_relaxed_sys(flag) - target < 0) * Int32(
                    ptx.ld_relaxed_sys(cnt) - target < 0
                )
            ptx.ld_acquire_sys(flag)
            ptx.ld_acquire_sys(cnt)
        cute.arch.sync_warp()

    @cute.jit
    def _combine_chunked(
        self, out, ids, m, acc, rank, lws, s_slots, local, ep, pb, mr, lo_e
    ):
        ll = self.ll
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        nch = self.num_chunks
        mx = mr[0]
        for q in cutlass.range_constexpr(1, NUM_RANKS):
            if mr[q] > mx:
                mx = mr[q]
        # Tokens per chunk (same on every rank: all see the same m per source),
        # in quads; push unit = 4 rows of one (chunk, source).
        csz = ((mx + nch - 1) // nch + 3) // 4 * 4
        if csz < 4:
            csz = Int32(4)
        quads = csz // 4
        units = csz
        slot = Int32(0)
        lag = 2
        if warp < self.warps - self.red_warps:
            # A chunk's units are accounted once `lag` newer bulk groups were
            # committed (wait_group lag), so warps do not all drain NVLink at
            # the chunk boundary.
            cw = Int32(-1)
            nu = Int32(0)
            pc = Int32(-1)
            pn = Int32(0)
            g = Int32(0)
            u = _claim(lws + ll.push_head, 1, lane)
            while u < nch * units:
                c = u // units
                if c != cw:
                    if pc >= 0:
                        self._chunk_done(lws, pb, rank, ep, pc, pn, units, lane, 0)
                        pc = Int32(-1)
                    if nu > 0:
                        pc = cw
                        pn = nu
                        g = Int32(0)
                    cw = c
                    nu = Int32(0)
                r = u - c * units
                si = r // quads
                s = (rank + 1 + si) % NUM_RANKS
                ms = (
                    mr[0] * Int32(s == 0)
                    + mr[1] * Int32(s == 1)
                    + mr[2] * Int32(s == 2)
                    + mr[3] * Int32(s == 3)
                )
                t0 = c * csz + (r - si * quads) * 4
                t_end = cutlass.min(t0 + 4, ms)
                t = t0
                while t < t_end:
                    nslot = self._push_one(
                        acc,
                        local,
                        s,
                        t,
                        lo_e,
                        slot,
                        s_slots,
                        warp,
                        lane,
                        rank,
                        pb,
                        lws,
                    )
                    g += Int32(nslot != slot)
                    slot = nslot
                    t += 1
                if pc >= 0:
                    if g >= lag:
                        self._chunk_done(lws, pb, rank, ep, pc, pn, units, lane, lag)
                        pc = Int32(-1)
                nu += 1
                u = _claim(lws + ll.push_head, 1, lane)
            if pc >= 0:
                self._chunk_done(lws, pb, rank, ep, pc, pn, units, lane, 0)
            if nu > 0:
                self._chunk_done(lws, pb, rank, ep, cw, nu, units, lane, 0)
        self._stamp(lws, 1, 1)

        ru = self.red_unit
        waited = Int32(-1)
        t0 = _claim(lws + ll.red_head, ru, lane)
        while t0 < nch * csz:
            c = t0 // csz
            if c != waited:
                self._wait_chunk(local, c, ep + 1, lane)
                waited = c
            t_end = cutlass.min(t0 + ru, m)
            t = t0
            while t < t_end:
                self._reduce_token(out, ids, local, t, lane)
                t += 1
            t0 = _claim(lws + ll.red_head, ru, lane)


@cute.jit
def _push_token(base, sl, tok, s_row):
    """Bulk-copy one staged token row (x, then scales) into a rank's slabs."""
    ptx.bulk_s2g(base + sl.x + tok * X_BYTES, s_row, X_BYTES)
    ptx.bulk_s2g(base + sl.sf + tok * SF_BYTES, s_row + X_BYTES, SF_BYTES)


@cute.jit
def _claim(cursor, n, lane):
    """Lane 0 takes ``n`` items from an atomic cursor; broadcast the start."""
    v = Int32(0)
    if lane == 0:
        v = ptx.atom_add_gpu(cursor, n)
    return cute.arch.shuffle_sync(v, 0)


@cute.jit
def _signal_peers_once(ctr, G, pb, flag_off, rank):
    """The last CTA to arrive bumps every peer's flag for this rank once.

    Call after a CTA barrier that follows the CTA's (completed) remote writes.
    """
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        old = ptx.atom_add_acq_rel_gpu(ctr, 1)
        if old == G - 1:
            ptx.st_b32(ctr, 0)
            # One release fence, then independent relaxed signals: chained
            # red.release ops would each wait for the previous one's ack.
            ptx.fence_acq_rel_sys()
            for d in cutlass.range_constexpr(NUM_RANKS):
                ptx.red_relaxed_sys_add(pb[d] + flag_off + rank * 4, 1)


@cute.jit
def _signal_flag_once(ctr, G, pb, flag_off, rank, val):
    """Like ``_signal_peers_once``, but stores ``val`` into every peer's flag."""
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        old = ptx.atom_add_acq_rel_gpu(ctr, 1)
        if old == G - 1:
            ptx.st_b32(ctr, 0)
            ptx.fence_acq_rel_sys()
            for d in cutlass.range_constexpr(NUM_RANKS):
                ptx.st_relaxed_sys(pb[d] + flag_off + rank * 4, val)


@cute.jit
def _wait_flags_or(flags, cnts, target):
    """Like ``_wait_flags``; a source counts as arrived once either its flag
    or its counter reaches ``target`` (the counter is bumped by sources that
    send everything before signalling)."""
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < NUM_RANKS:
        flag = flags + tidx * 4
        cnt = cnts + tidx * 4
        pend = Int32(1)
        while pend != 0:
            pend = Int32(ptx.ld_relaxed_sys(flag) - target < 0) * Int32(
                ptx.ld_relaxed_sys(cnt) - target < 0
            )
        ptx.ld_acquire_sys(flag)
        ptx.ld_acquire_sys(cnt)
    cute.arch.barrier()


@cute.jit
def _wait_flags(flags, target):
    """Threads 0..NUM_RANKS-1 wait for one source each, then the CTA syncs."""
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < NUM_RANKS:
        addr = flags + tidx * 4
        while ptx.ld_relaxed_sys(addr) - target < 0:
            pass
        ptx.ld_acquire_sys(addr)
    cute.arch.barrier()


@cute.jit
def _grid_barrier(cnt, gen, G):
    """Generation barrier over the G co-resident CTAs of one launch."""
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        g0 = ptx.ld_volatile_b32(gen)
        old = ptx.atom_add_acq_rel_gpu(cnt, 1)
        if old == G - 1:
            ptx.st_b32(cnt, 0)
            ptx.red_release_gpu_add(gen, 1)
        else:
            while ptx.ld_acquire_gpu(gen) == g0:
                pass
    cute.arch.barrier()


@cute.jit
def _local_of(expert_id, lo_e):
    """Local GEMM expert index of a routing slot, or -1."""
    res = Int32(-1)
    le = expert_id - lo_e
    if expert_id >= 0:
        if le >= 0:
            if le < LOCAL_EXPERTS:
                res = le
    return res


@cute.jit
def _src_of(i, e1, e2, e3):
    """Split a flat index over the four source slabs into (src, rem)."""
    s = Int32(0)
    base = Int32(0)
    if i >= e1:
        s = Int32(1)
        base = e1
    if i >= e2:
        s = Int32(2)
        base = e2
    if i >= e3:
        s = Int32(3)
        base = e3
    return s, i - base
