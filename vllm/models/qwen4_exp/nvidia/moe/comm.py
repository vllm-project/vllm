# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch (+ local expert sort) and combine kernels of the Qwen4 MoE megakernel.

Dispatch quantizes every local token to NVFP4 once and bulk-copies it to each
rank that owns at least one of its top-k experts, into the receiver's
`[src_rank][token]` slab; routing rows go to every rank. After all sources
have signalled, each rank sorts its local (token, expert) pairs into
128-row expert tiles for the grouped GEMMs.

Combine pushes the expert rank's pre-summed row of every received token back
to the token's home rank, then each rank sums at most one partial row per EP
rank for each token in fp32.
"""

import copy

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64

from . import ptx
from .layout import (
    LINE,
    MAX_CHUNKS,
    MAX_GROUPS,
    NUM_EXPERTS,
    RECV_M_SET,
    RHIST_SET,
    ROW_BYTES,
    SF_BYTES,
    SLOTS,
    TILE_M,
    TOPK,
    TRACE_CTAS,
    X_BYTES,
    EpGeometry,
    LocalLayout,
    SymmLayout,
)

SLOT_BYTES = X_BYTES + SF_BYTES  # 1440
BLOCKS_PER_LANE = SF_BYTES // 32  # 5 blocks of 16 elements per lane
NO_EXPERT = -1
# -1 + this = 0x7FC07FC0 (two bf16 NaNs other than the landing-row sentinel)
_NOT_SENTINEL = 0x7FC07FC1


class DispatchSort:
    """One launch: quantize + push tokens, signal, wait, sort local pairs."""

    def __init__(
        self,
        cap: int,
        geo: EpGeometry,
        num_ctas: int,
        warps: int = 8,
        slots: int = 4,
        trace: bool = False,
        pdl: bool = False,
        direct_write_home_rank: bool = False,
        stream_group: int = 0,
        early_groups: int = 0,
        early_trigger: bool = False,
        pair_order: bool = False,
        sort: bool = True,
    ):
        self.cap = cap
        self.geo = geo
        self.num_ctas = num_ctas
        self.warps = warps
        self.slots = slots
        self.trace = trace
        assert not trace or num_ctas <= TRACE_CTAS
        self.pdl = pdl
        # To sort, an extra warp per CTA counts its share of this rank's pairs
        # per expert while the others push (into send_hist); the last one
        # forwards each rank its slice (rhist) before the signal. The tile
        # tables are then written right after the exchange, before the routing
        # is scanned, the expert segments need no grid barrier, and
        # tables_ready tells FC1 when its first tiles' experts are known. Every
        # rank must run the same variant (the hint is EP-wide). Without sort
        # the tile tables stay empty: TcGemm builds its own from the received
        # routing.
        self.sort = sort
        # The local experts with an even tile count come first in the tile
        # list, so FC1's tile pairs (2i, 2i + 1) span two experts only at
        # odd-expert seams.
        self.pair_order = pair_order
        # With PDL: launch FC1 right after this kernel's own grid dependency
        # wait instead of after the exchange, so FC1's weight prefetch
        # overlaps the exchange too.
        self.early_trigger = early_trigger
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
        num_groups = geo.local_experts // stream_group if stream_group else 0
        self.num_segs = num_groups * (geo.num_ranks - 1)
        assert not stream_group or (num_groups <= MAX_GROUPS and sort)
        # experts per lane in the warp-0 offset scan
        self.epl = geo.sort_experts // 32
        self.sl = SymmLayout(cap, geo)
        self.ll = LocalLayout(cap, geo)
        self.threads = (warps + int(sort)) * 32
        assert self.threads >= geo.sort_experts

    @cute.jit
    def _stamp(self, lws, kernel_id: int, slot: int):
        if cutlass.const_expr(self.trace):
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            if tidx == 0:
                addr = (
                    lws
                    + self.ll.trace
                    + Int64((kernel_id * TRACE_CTAS + bidx) * 8 + slot) * 8
                )
                ptx.st_b64(addr, ptx.globaltimer())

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
        # dynamic smem: the DSL sums the kernel's SmemAllocator allocations
        self.kernel(hs, ids, w, m, gs_ptr, peers, rank, lws).launch(
            grid=[self.num_ctas, 1, 1],
            block=[self.threads, 1, 1],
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
        sort_ptr = alloc.allocate_array(
            Int32, 8 * self.geo.sort_experts + 64, byte_alignment=16
        )
        s_slots = slots_ptr.toint()
        s_sort = sort_ptr.toint()
        s_hist = s_sort
        s_base = s_sort + self.geo.sort_experts * 4
        s_cur = s_sort + 2 * self.geo.sort_experts * 4
        s_start = s_sort + 3 * self.geo.sort_experts * 4
        s_cnt = s_sort + 4 * self.geo.sort_experts * 4
        s_tstart = s_sort + 5 * self.geo.sort_experts * 4
        s_misc = s_sort + 8 * self.geo.sort_experts * 4
        s_seg = alloc.allocate_array(
            Int32, 2 * self.geo.max_segs, byte_alignment=16
        ).toint()
        s_sstart = s_seg + self.geo.max_segs * 4
        s_send = s_seg
        if cutlass.const_expr(self.sort):
            s_send = alloc.allocate_array(Int32, NUM_EXPERTS, byte_alignment=16).toint()

        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.early_trigger):
                cute.arch.griddepcontrol_launch_dependents()
        ep = ptx.ld_volatile_b32(lws + ll.epoch)
        self._stamp(lws, 0, 0)
        par = ep & 1
        local = ptx.ld_b64(peers + Int64(rank) * 8)
        ids_o = sl.ids + Int64(par) * sl.ids_set
        rm_o = sl.recv_m + par * RECV_M_SET
        rh_o = sl.rhist + par * RHIST_SET

        # zero sort scratch
        i = tidx
        while i < 3 * self.geo.sort_experts:
            ptx.sts_b32(s_sort + i * 4, 0)
            i += self.threads
        i = tidx
        while i < self.geo.max_segs:
            ptx.sts_b32(s_seg + i * 4, 0)
            i += self.threads
        if cutlass.const_expr(self.stream_group > 0):
            # every warp counts its tokens into s_seg from its first token on
            cute.arch.barrier()

        # ------------------------------------------------------------------
        # Phase 0: quantize and push local tokens
        # ------------------------------------------------------------------
        gs = ptx.as_f32(ptx.ld_b32(gs_ptr))
        inv_gs = ptx.rcp(gs)
        pb = [ptx.ld_b64(peers + d * 8) for d in range(self.geo.num_ranks)]
        slot = Int32(0)
        t = bidx * self.warps + warp
        if cutlass.const_expr(self.sort):
            if warp == self.warps:
                self._send_counts(ids, m, lws, pb, rank, s_send, rh_o)
                t = m
        while t < m:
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
            dst_rank = Int32(self.geo.num_ranks)
            if lane < TOPK:
                dst_rank = my_id // self.geo.local_experts
            mask = Int32(0)
            for d in cutlass.range_constexpr(self.geo.num_ranks):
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
            pgs = [Int32(255)] * (self.geo.num_ranks - 1)
            if cutlass.const_expr(self.stream_group > 0):
                pgs = self._push_keys(lws, t, rank, dst_rank, my_id, lane, s_seg)
            if lane < SLOTS:
                row = Int64(rank * cap + t) * SLOTS + lane
                for d in cutlass.range_constexpr(self.geo.num_ranks):
                    ptx.st_b32(pb[d] + ids_o + row * 4, my_id)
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
                        for di in cutlass.range_constexpr(self.geo.num_ranks - 1):
                            if pgs[di] < self.early_groups:
                                dd = (rank + 1 + di) % self.geo.num_ranks
                                pdst = pb[0]
                                for rq in cutlass.range_constexpr(
                                    1, self.geo.num_ranks
                                ):
                                    if dd == rq:
                                        pdst = pb[rq]
                                _push_token(pdst, sl, tok, s_row)
                else:
                    for d in cutlass.range_constexpr(self.geo.num_ranks):
                        if ((mask >> d) & 1) != 0:
                            _push_token(pb[d], sl, tok, s_row)
                ptx.bulk_commit()
            slot = (slot + 1) % self.slots
            t += self.num_ctas * self.warps

        self._stamp(lws, 0, 1)
        if lane == 0:
            ptx.bulk_wait(0)
            ptx.fence_proxy_async()
        if bidx == 0:
            if tidx == 0:
                for d in cutlass.range_constexpr(self.geo.num_ranks):
                    ptx.st_b32(pb[d] + rm_o + rank * 4, m)
        cute.arch.barrier()
        self._stamp(lws, 0, 2)
        if cutlass.const_expr(self.stream_group > 0):
            i = tidx
            while i < self.num_segs:
                h = ptx.lds_b32(s_seg + i * 4)
                if h > 0:
                    ptx.atom_add_gpu(
                        lws + ll.seg_cnt + (par * self.geo.max_segs + i) * 4, h
                    )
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
            _wait_flags_or(
                local + sl.rout_flag, local + sl.disp_cnt, ep + 1, self.geo.num_ranks
            )
        else:
            _wait_flags(local + sl.disp_cnt, ep + 1, self.geo.num_ranks)
        if cutlass.const_expr(self.pdl and not self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()
        self._stamp(lws, 0, 3)

        # ------------------------------------------------------------------
        # Phase 2: sort local pairs by expert
        # ------------------------------------------------------------------
        ms = [
            ptx.ld_volatile_b32(local + rm_o + q * 4) for q in range(self.geo.num_ranks)
        ]
        es = [ms[0] * SLOTS]
        for q in cutlass.range_constexpr(1, self.geo.num_ranks):
            es.append(es[-1] + ms[q] * SLOTS)
        total = es.pop()
        chunk = (total + G - 1) // G * Int32(self.sort)
        lo = bidx * chunk
        hi = lo + chunk
        if hi > total:
            hi = total
        lo_e = rank * self.geo.local_experts

        T = self.threads
        counts = lws + ll.counts + par * self.geo.sort_experts * 4
        self._stamp(lws, 0, 5)

        # per-expert padded starts (warp 0, epl experts per lane)
        if warp == 0:
            c = []
            nt = []
            for k in cutlass.range_constexpr(self.epl):
                ck = Int32(0)
                if cutlass.const_expr(self.sort):
                    if lane * self.epl + k < self.geo.local_experts:
                        for q in cutlass.range_constexpr(self.geo.num_ranks):
                            ck = ck + ptx.ld_volatile_b32(
                                local
                                + rh_o
                                + (q * self.geo.local_experts + lane * self.epl + k) * 4
                            )
                c.append(ck)
                nt.append((ck + TILE_M - 1) // TILE_M)
            if cutlass.const_expr(self.pair_order):
                tot_e = Int32(0)
                tot_o = Int32(0)
                for k in cutlass.range_constexpr(self.epl):
                    odd = nt[k] % 2
                    tot_o = tot_o + nt[k] * odd
                    tot_e = tot_e + nt[k] * (1 - odd)
                incl_e = _warp_incl_scan(lane, tot_e)
                incl_o = _warp_incl_scan(lane, tot_o)
                run_e = incl_e - tot_e
                run_o = cute.arch.shuffle_sync(incl_e, 31) + incl_o - tot_o
                for k in cutlass.range_constexpr(self.epl):
                    e = lane * self.epl + k
                    odd = nt[k] % 2
                    run = run_e + odd * (run_o - run_e)
                    ptx.sts_b32(s_cnt + e * 4, c[k])
                    ptx.sts_b32(s_tstart + e * 4, run)
                    ptx.sts_b32(s_start + e * 4, run * TILE_M)
                    run_o = run_o + nt[k] * odd
                    run_e = run_e + nt[k] * (1 - odd)
                if lane == 31:
                    ptx.sts_b32(s_misc, incl_e + incl_o)
            else:
                s = nt[0]
                for k in cutlass.range_constexpr(1, self.epl):
                    s = s + nt[k]
                incl = _warp_incl_scan(lane, s)
                run = incl - s
                for k in cutlass.range_constexpr(self.epl):
                    e = lane * self.epl + k
                    ptx.sts_b32(s_cnt + e * 4, c[k])
                    ptx.sts_b32(s_tstart + e * 4, run)
                    ptx.sts_b32(s_start + e * 4, run * TILE_M)
                    run = run + nt[k]
                if lane == 31:
                    ptx.sts_b32(s_misc, incl)
        cute.arch.barrier()

        if bidx == 0:
            if tidx == 0:
                ptx.st_b32(lws + ll.ntiles, ptx.lds_b32(s_misc))
                for q in cutlass.range_constexpr(self.geo.num_ranks):
                    ptx.st_b32(local + sl.call_m + q * 4, ms[q])
                ptx.st_b32(local + sl.call_m + self.geo.num_ranks * 4, par)
            if tidx < self.geo.local_experts:
                ce = ptx.lds_b32(s_cnt + tidx * 4)
                ts = ptx.lds_b32(s_tstart + tidx * 4)
                st0 = ptx.lds_b32(s_start + tidx * 4)
                lim = st0 + ce
                k = Int32(0)
                while k * TILE_M < ce:
                    ptx.st_b32(lws + ll.tile_expert + (ts + k) * 4, tidx)
                    ptx.st_b32(lws + ll.tile_limit + (ts + k) * 4, lim)
                    k += 1
            if tidx < self.geo.sort_experts:
                # counts of the other parity are free: clear for the next call
                ptx.st_b32(
                    lws + ll.counts + (1 - par) * self.geo.sort_experts * 4 + tidx * 4,
                    0,
                )
            i = tidx
            while i < self.geo.max_segs:
                ptx.st_b32(
                    lws + ll.seg_cnt + ((1 - par) * self.geo.max_segs + i) * 4, 0
                )
                ptx.st_b32(
                    lws + ll.seg_cur + ((1 - par) * self.geo.max_segs + i) * 4, 0
                )
                i += self.threads
            if cutlass.const_expr(self.sort):
                cute.arch.barrier()
                if tidx == 0:
                    ptx.fence_acq_rel_gpu()
                    ptx.st_relaxed_sys(lws + ll.tables_ready, ep + 1)
        if cutlass.const_expr(self.sort):
            self._count_local(
                lws, lo, hi, es, local + ids_o, lo_e, s_hist, s_base, counts
            )
        if cutlass.const_expr(self.stream_group > 0):
            # FC1 still issues (predicated-off) scale loads for a tile's padding
            # rows from their perm entries; point them at a row that is already
            # in place (own token 0) so no line of a row still in flight is
            # cached early.
            pe = bidx
            while pe < self.geo.local_experts:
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
            raw = [self._raw_id(i + u * T, hi, es, local + ids_o) for u in range(4)]
            les = [_local_of(x, lo_e, self.geo.local_experts) for x in raw]
            for u in cutlass.range_constexpr(4):
                le = les[u]
                if le >= 0:
                    pos = (
                        ptx.lds_b32(s_start + le * 4)
                        + ptx.lds_b32(s_base + le * 4)
                        + ptx.atom_add_shared(s_cur + le * 4, 1)
                    )
                    ex = self._expanded(i + u * T, es)
                    ptx.st_b32(lws + ll.perm + Int64(pos) * 4, ex)
                    if cutlass.const_expr(self.direct_write_home_rank):
                        row = Int64(ex // SLOTS)
                        ptx.red_relaxed_gpu_add(lws + ll.rlocal + row * 4, 1)
            i += 4 * T
        if cutlass.const_expr(self.stream_group > 0):
            self._scatter_push_list(lws, m, par, s_sstart)
        self._stamp(lws, 0, 6)

    @cute.jit
    def _send_counts(self, ids, m, lws, pb, rank, s_send, rh_o):
        """Counting warp: this CTA's chunk of this rank's pairs per expert into
        send_hist; the last CTA's counting warp forwards each rank its slice
        into rhist[rank] there (set `rh_o`) and clears send_hist."""
        ll = self.ll
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        G = self.num_ctas
        i = lane
        while i < NUM_EXPERTS:
            ptx.sts_b32(s_send + i * 4, 0)
            i += 32
        cute.arch.sync_warp()
        pairs = m * TOPK
        chunk = (pairs + G - 1) // G
        lo = bidx * chunk
        hi = cutlass.min(lo + chunk, pairs)
        i = lo + lane
        while i < hi:
            e = [self._id_at(ids, i + u * 32, hi) for u in range(4)]
            for u in cutlass.range_constexpr(4):
                if e[u] >= 0:
                    ptx.atom_add_shared(s_send + e[u] * 4, 1)
            i += 4 * 32
        cute.arch.sync_warp()
        i = lane
        while i < NUM_EXPERTS:
            h = ptx.lds_b32(s_send + i * 4)
            if h > 0:
                ptx.red_relaxed_gpu_add(lws + ll.send_hist + i * 4, h)
            i += 32
        cute.arch.sync_warp()
        last = Int32(0)
        if lane == 0:
            old = ptx.atom_add_acq_rel_gpu(lws + ll.hist_arrive, 1)
            last = Int32(old == G - 1)
        last = cute.arch.shuffle_sync(last, 0)
        cute.arch.sync_warp()
        if last != 0:
            vals = [
                ptx.ld_volatile_b32(lws + ll.send_hist + (j * 32 + lane) * 4)
                for j in range(NUM_EXPERTS // 32)
            ]
            for j in cutlass.range_constexpr(NUM_EXPERTS // 32):
                d = j * 32 // self.geo.local_experts
                e = j * 32 - d * self.geo.local_experts + lane
                ptx.st_b32(lws + ll.send_hist + (j * 32 + lane) * 4, 0)
                ptx.st_b32(
                    pb[d] + rh_o + (rank * self.geo.local_experts + e) * 4, vals[j]
                )
            cute.arch.sync_warp()
            if lane == 0:
                ptx.st_b32(lws + ll.hist_arrive, 0)

    @cute.jit
    def _id_at(self, ids, i, hi):
        res = Int32(NO_EXPERT)
        if i < hi:
            res = ptx.ld_b32(ids + Int64(i) * 4)
        return res

    @cute.jit
    def _count_local(self, lws, lo, hi, es, lids, lo_e, s_hist, s_base, counts):
        """This CTA's local pairs per expert in s_hist, and its base in each
        expert segment from the counts cursor in s_base."""
        tidx, _, _ = cute.arch.thread_idx()
        T = self.threads
        i = lo + tidx
        while i < hi:
            raw = [self._raw_id(i + u * T, hi, es, lids) for u in range(4)]
            les = [_local_of(x, lo_e, self.geo.local_experts) for x in raw]
            for u in cutlass.range_constexpr(4):
                if les[u] >= 0:
                    ptx.atom_add_shared(s_hist + les[u] * 4, 1)
            i += 4 * T
        cute.arch.barrier()
        self._stamp(lws, 0, 4)
        if tidx < self.geo.sort_experts:
            h = ptx.lds_b32(s_hist + tidx * 4)
            b0 = Int32(0)
            if h > 0:
                b0 = ptx.atom_add_gpu(counts + tidx * 4, h)
            ptx.sts_b32(s_base + tidx * 4, b0)
        cute.arch.barrier()

    @cute.jit
    def _push_keys(self, lws, t, rank, dst_rank, my_id, lane, s_seg):
        """Group of t's lowest local expert per remote destination (255 =
        none); tkey[t] keeps only the groups left for DispatchPush."""
        key = Int64(0)
        gs = []
        for di in cutlass.range_constexpr(self.geo.num_ranks - 1):
            d = (rank + 1 + di) % self.geo.num_ranks
            cand = Int32(self.geo.local_experts)
            if dst_rank == d:
                cand = my_id - d * self.geo.local_experts
            lo = cute.arch.warp_redux_sync(cand, "min")
            g = Int32(255)
            if lo < self.geo.local_experts:
                g = lo // self.stream_group
            gs.append(g)
            gk = g
            if g < self.early_groups:
                gk = Int32(255)
            key = key | (Int64(gk) << (8 * di))
        if lane == 0:
            ptx.st_b64(lws + self.ll.tkey + Int64(t) * 8, key)
            for di in cutlass.range_constexpr(self.geo.num_ranks - 1):
                g = gs[di]
                if g != 255:
                    if g >= self.early_groups:
                        ptx.atom_add_shared(
                            s_seg + (g * (self.geo.num_ranks - 1) + di) * 4, 1
                        )
        return gs

    @cute.jit
    def _scatter_push_list(self, lws, m, par, s_sstart):
        """After the exchange (every CTA's segment counts and keys are in
        before the routing signal): segment starts, then each token's entries."""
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
                        lws + ll.seg_cnt + (par * self.geo.max_segs + sg) * 4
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
            key = ptx.ld_volatile_b64(lws + ll.tkey + Int64(t) * 8)
            for di in cutlass.range_constexpr(self.geo.num_ranks - 1):
                g = Int32((key >> (8 * di)) & 255)
                if g != 255:
                    sg = g * (self.geo.num_ranks - 1) + di
                    pos = ptx.lds_b32(s_sstart + sg * 4) + ptx.atom_add_gpu(
                        lws + ll.seg_cur + (par * self.geo.max_segs + sg) * 4, 1
                    )
                    ptx.st_b32(lws + ll.push_list + Int64(pos) * 4, (t << 9) | sg)
            t += self.num_ctas * self.threads

    @cute.jit
    def _raw_id(self, i, hi, es, lids):
        res = Int32(NO_EXPERT)
        if i < hi:
            s, rem = _src_of(i, es)
            row = Int64(s * self.cap) * SLOTS + rem
            res = ptx.ld_b32(lids + row * 4)
        return res

    @cute.jit
    def _expanded(self, i, es):
        s, rem = _src_of(i, es)
        return s * self.cap * SLOTS + rem


class DispatchPush:
    """Streaming dispatch, second part, run by FC1's first `num_ctas` CTAs
    before they take GEMM tiles.

    Sends the rows of DispatchSort's push list (segments of (expert group,
    remote destination) in group order, 4-row units) from this rank's staged
    rows to the destinations' slabs. Once all units of a segment have landed,
    the destination's group flag of this rank gets `epoch + 1`. This rank's
    own rows are already in place, so its own group flags are set up front; at
    the end `disp_cnt` is bumped on every rank as by a non-streaming
    dispatch.
    """

    LAG = 2  # units accounted once this many newer ones were committed
    MAX_WARPS = 16

    def __init__(
        self,
        cap: int,
        geo: EpGeometry,
        num_ctas: int,
        stream_group: int,
        ring: int = 2,
    ):
        self.cap = cap
        self.geo = geo
        self.num_ctas = num_ctas
        # pushing warps, set by `fit` from the host kernel's smem (the CTA may
        # have more; they only join the barriers)
        self.warps = 0
        # 4-row units per warp being loaded / sent (>= 2)
        self.ring = ring
        self.num_groups = geo.local_experts // stream_group
        self.num_segs = self.num_groups * (geo.num_ranks - 1)
        assert self.num_groups <= MAX_GROUPS
        self.sl = SymmLayout(cap, geo)
        self.ll = LocalLayout(cap, geo)
        # segment unit starts, counts, per-warp lag queues
        self.table_bytes = (
            max(2048, (2 * geo.max_segs + 32 + self.MAX_WARPS * self.LAG) * 4 + 127)
            // 128
            * 128
        )

    def key(self):
        return (self.cap, self.geo, self.num_ctas, self.num_groups, self.ring)

    def fit(self, smem_bytes: int, cta_warps: int) -> "DispatchPush":
        """Copy pushing on as many of the CTA's `cta_warps` warps as
        `smem_bytes` of staging hold."""
        unit = self.ring * 4 * SLOT_BYTES
        warps = min(cta_warps, self.MAX_WARPS, (smem_bytes - self.table_bytes) // unit)
        assert warps > 0, (smem_bytes, unit)
        p = copy.copy(self)
        p.warps = warps
        return p

    def smem_bytes(self) -> int:
        """Shared memory of `run` besides its mbarriers (128 B aligned)."""
        return self.table_bytes + self.warps * self.ring * 4 * SLOT_BYTES

    @cute.jit
    def _dest_base(self, pb, rank, sg):
        di = sg % (self.geo.num_ranks - 1)
        d = (rank + 1 + di) % self.geo.num_ranks
        base = pb[0]
        for q in cutlass.range_constexpr(1, self.geo.num_ranks):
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
        ctr = lws + self.ll.seg_done + sg * LINE
        units = ptx.lds_b32(s_ustart + (sg + 1) * 4) - ptx.lds_b32(s_ustart + sg * 4)
        old = ptx.atom_add_acq_rel_gpu(ctr, 1)
        if old + 1 == units:
            ptx.st_b32(ctr, 0)
            ptx.fence_acq_rel_sys()
            g = sg // (self.geo.num_ranks - 1)
            ptx.st_relaxed_sys(
                self._dest_base(pb, rank, sg)
                + self.sl.grp_flag
                + (g * self.geo.num_ranks + rank) * 4,
                ep + 1,
            )

    @cute.jit
    def run(self, peers, rank, lws, pidx, s_base, s_mbar):
        """Push on CTA `pidx` of `num_ctas`; every thread of the CTA calls
        this (warps from `warps` on only join its barriers). `s_base`:
        `smem_bytes()` of 128 B aligned smem, `s_mbar`: `warps * ring`
        mbarriers."""
        sl, ll = self.sl, self.ll
        cap = self.cap
        G = self.num_ctas
        R = self.ring
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        s_ustart = s_base
        s_cnt = s_base + (self.geo.max_segs + 32) * 4
        s_lag = s_cnt + self.geo.max_segs * 4
        s_rows = s_base + self.table_bytes

        ep = ptx.ld_volatile_b32(lws + ll.epoch)
        par = ep & 1
        local = ptx.ld_b64(peers + Int64(rank) * 8)
        pb = [ptx.ld_b64(peers + d * 8) for d in range(self.geo.num_ranks)]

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
                        lws + ll.seg_cnt + (par * self.geo.max_segs + sg) * 4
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
                        g = i // (self.geo.num_ranks - 1)
                        ptx.st_relaxed_sys(
                            self._dest_base(pb, rank, i)
                            + sl.grp_flag
                            + (g * self.geo.num_ranks + rank) * 4,
                            ep + 1,
                        )
                    i += 32
                i = lane
                while i < self.num_groups:
                    ptx.st_relaxed_sys(
                        local + sl.grp_flag + (i * self.geo.num_ranks + rank) * 4,
                        ep + 1,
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
            arrive = lws + ll.push_arrive
            old = ptx.atom_add_acq_rel_gpu(arrive, 1)
            if old == G - 1:
                ptx.st_b32(arrive, 0)
                ptx.st_b32(lws + ll.push_ctl, 0)
                ptx.fence_acq_rel_sys()
                for d in cutlass.range_constexpr(self.geo.num_ranks):
                    ptx.red_relaxed_sys_add(pb[d] + sl.disp_cnt + rank * 4, 1)


class Combine:
    """One launch: push pre-summed rows home, signal, wait, reduce, bump epoch.

    `acc` is the expert rank's `[num_ranks * cap, HIDDEN]` bf16 buffer that
    the FC2 epilogue accumulates the routed outputs into; pushed rows are
    cleared for the next call.
    """

    CHUNKS = ROW_BYTES // 16  # 320 x 16 B per row

    def __init__(
        self,
        cap: int,
        geo: EpGeometry,
        num_ctas: int,
        warps: int = 8,
        slots: int = 4,
        trace: bool = False,
        dyn: bool = False,
        direct_write_home_rank: bool = False,
        chunked: bool = False,
        num_chunks: int = 8,
        reduce_warps: int = 3,
        reduce_unit: int = 2,
        reduce_split: bool = False,
        lamport: bool = False,
    ):
        self.cap = cap
        self.geo = geo
        self.num_ctas = num_ctas
        self.warps = warps
        self.slots = slots
        self.trace = trace
        assert not trace or num_ctas <= TRACE_CTAS
        # Flat combine without completion signals: rows are stored straight
        # into the home rank's armed landing rows (`lcomb`), which the home
        # rank polls, reads and re-arms. A row is rewritten only in the next
        # call, after the home rank's DispatchSort (which follows this
        # kernel) signalled its peers.
        self.lamport = lamport
        assert not lamport or not (chunked or direct_write_home_rank or dyn)
        # The flat combine reduces each token's two column halves on two
        # warps (one round of loads instead of two).
        self.reduce_split = reduce_split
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
        # and ``reduce_warps`` warps per CTA (all warps after the push) reduce
        # chunks as they complete, ``reduce_unit`` tokens per claim.
        self.chunked = chunked
        self.num_chunks = num_chunks
        self.reduce_warps = reduce_warps
        self.reduce_unit = reduce_unit
        assert not chunked or (dyn and num_chunks <= MAX_CHUNKS)
        self.sl = SymmLayout(cap, geo)
        self.ll = LocalLayout(cap, geo)
        self.threads = warps * 32

    @cute.jit
    def _stamp(self, lws, kernel_id: int, slot: int):
        if cutlass.const_expr(self.trace):
            bidx, _, _ = cute.arch.block_idx()
            tidx, _, _ = cute.arch.thread_idx()
            if tidx == 0:
                addr = (
                    lws
                    + self.ll.trace
                    + Int64((kernel_id * TRACE_CTAS + bidx) * 8 + slot) * 8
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
            for d in cutlass.range_constexpr(1, self.geo.num_ranks):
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
        # dynamic smem: the DSL sums the kernel's SmemAllocator allocations
        self.kernel(out, ids, m, acc, peers, rank, lws).launch(
            grid=[self.num_ctas, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=True,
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
        nslot = 16 if self.lamport else self.warps * self.slots * ROW_BYTES
        slots_ptr = alloc.allocate_array(cutlass.Uint8, nslot, byte_alignment=128)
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
        """Combine on G co-resident CTAs; `s_slots` holds the push slots."""
        sl, ll = self.sl, self.ll
        tidx, _, _ = cute.arch.thread_idx()

        cute.arch.griddepcontrol_wait()
        ep = ptx.ld_volatile_b32(lws + ll.epoch)
        if cutlass.const_expr(self.lamport):
            # nothing in this kernel reads the epoch: advance it at once
            bidx, _, _ = cute.arch.block_idx()
            if bidx == 0:  # noqa: SIM102
                if tidx == 0:
                    ptx.st_b32(lws + ll.epoch, ep + 1)
        self._stamp(lws, 1, 0)
        local = ptx.ld_b64(peers + Int64(rank) * 8)
        lo_e = rank * self.geo.local_experts
        cm = local + sl.call_m
        cpar = ptx.ld_volatile_b32(cm + self.geo.num_ranks * 4)
        lids = local + sl.ids + Int64(cpar) * sl.ids_set

        # ------------------------------------------------------------------
        # Phase 0: push received tokens' partial sums home
        # ------------------------------------------------------------------
        mr = [ptx.ld_volatile_b32(cm + q * 4) for q in range(self.geo.num_ranks)]
        # Visit sources in the order rank+1, rank+2, ..., rank so that the
        # ranks push to distinct destinations at any time (no incast).
        sel = [(rank + 1 + i) % self.geo.num_ranks for i in range(self.geo.num_ranks)]
        rot = [_pick(mr, sel[i]) for i in range(self.geo.num_ranks)]
        es = [rot[0]]
        for q in cutlass.range_constexpr(1, self.geo.num_ranks):
            es.append(es[-1] + rot[q])
        total = es.pop()
        pb = [ptx.ld_b64(peers + d * 8) for d in range(self.geo.num_ranks)]
        if cutlass.const_expr(self.chunked):
            self._combine_chunked(
                out, ids, m, acc, rank, lws, s_slots, local, lids, ep, pb, mr, lo_e
            )
        elif cutlass.const_expr(self.lamport):
            self._combine_lamport(
                out, ids, m, acc, rank, G, local, lids, pb, es, total, lo_e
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
                lids,
                ep,
                pb,
                es,
                total,
                lo_e,
            )

        # ------------------------------------------------------------------
        # Phase 2: the last CTA advances the epoch
        # ------------------------------------------------------------------
        if cutlass.const_expr(not self.lamport):
            self._advance_epoch(lws, ep, G)

    @cute.jit
    def _advance_epoch(self, lws, ep, G):
        ll = self.ll
        tidx, _, _ = cute.arch.thread_idx()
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
                    ptx.st_b32(lws + ll.reduce_head, 0)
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
        lids,
        ep,
        pb,
        es,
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
                si, t = _src_of(j, es)
                s = (rank + 1 + si) % self.geo.num_ranks
                tok = Int64(s * cap + t)
                raw = Int32(NO_EXPERT)
                if lane < SLOTS:
                    raw = ptx.ld_b32(lids + (tok * SLOTS + lane) * 4)
                src = acc + tok * ROW_BYTES
                vals = [ptx.ld_v4(src + (lane + 32 * c) * 16) for c in range(nchunk)]
                hit = _local_of(raw, lo_e, self.geo.local_experts) >= 0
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
        _wait_flags(local + sl.comb_cnt, ep + 1, self.geo.num_ranks)
        self._stamp(lws, 1, 3)

        # ------------------------------------------------------------------
        # Phase 1: out[t] = sum of the partial rows of t's expert ranks
        # ------------------------------------------------------------------
        t = bidx * self.warps + warp
        if cutlass.const_expr(self.reduce_split):
            while t < 2 * m:
                self._reduce_token(out, ids, local, t // 2, lane, t % 2, 1)
                t += G * self.warps
        else:
            while t < m:
                self._reduce_token(out, ids, local, t, lane)
                t += G * self.warps

    @cute.jit
    def _combine_lamport(
        self, out, ids, m, acc, rank, G, local, lids, pb, es, total, lo_e
    ):
        """Store every row with a local expert into its home rank's landing
        row, then reduce this rank's tokens as their rows land."""
        sl, cap = self.sl, self.cap
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        nchunk = self.CHUNKS // 32
        j = bidx * self.warps + warp
        while j < total:
            si, t = _src_of(j, es)
            s = (rank + 1 + si) % self.geo.num_ranks
            tok = Int64(s * cap + t)
            raw = Int32(NO_EXPERT)
            if lane < SLOTS:
                raw = ptx.ld_b32(lids + (tok * SLOTS + lane) * 4)
            if cute.arch.vote_any_sync(
                _local_of(raw, lo_e, self.geo.local_experts) >= 0
            ):
                src = acc + tok * ROW_BYTES
                vals = [ptx.ld_v4(src + (lane + 32 * c) * 16) for c in range(nchunk)]
                for c in cutlass.range_constexpr(nchunk):
                    ptx.st_v4(src + (lane + 32 * c) * 16, 0, 0, 0, 0)
                base = pb[0]
                for d in cutlass.range_constexpr(1, self.geo.num_ranks):
                    if s == d:
                        base = pb[d]
                dst = base + sl.lcomb + Int64(rank * sl.lrows + t) * ROW_BYTES
                for c in cutlass.range_constexpr(nchunk):
                    # a word equal to the sentinel -1 (two NaNs) goes as two
                    # other NaNs
                    v = [x + Int32(x == -1) * _NOT_SENTINEL for x in vals[c]]
                    ptx.st_volatile_v4(
                        dst + (lane + 32 * c) * 16, v[0], v[1], v[2], v[3]
                    )
            j += G * self.warps
        # keep the signalled combines' monotonic counters in step
        if bidx == 0:
            for d in cutlass.range_constexpr(self.geo.num_ranks):
                if tidx == d:
                    ptx.red_relaxed_sys_add(pb[d] + sl.comb_cnt + rank * 4, 1)
        t = bidx * self.warps + warp
        if cutlass.const_expr(self.reduce_split):
            while t < 2 * m:
                self._reduce_lamport(out, ids, local, t // 2, lane, t % 2, 1)
                t += G * self.warps
        else:
            while t < m:
                self._reduce_lamport(out, ids, local, t, lane)
                t += G * self.warps

    @cute.jit
    def _reduce_lamport(self, out, ids, local, t, lane, hh0=0, npass: int = 2):
        """Like `_reduce_token`, from the landing rows of t's expert ranks
        (each polled until it lands, then re-armed)."""
        sl = self.sl
        nchunk = self.CHUNKS // 32
        per_pass = nchunk // 2
        r_of = Int32(self.geo.num_ranks)
        if lane < TOPK:
            e = ptx.ld_b32(ids + Int64(t * TOPK + lane) * 4)
            if e >= 0:
                r_of = e // self.geo.local_experts
        mask = Int32(0)
        for q in cutlass.range_constexpr(self.geo.num_ranks):
            if cute.arch.vote_any_sync(r_of == q):
                mask = mask | (1 << q)
        qstride = sl.lrows * ROW_BYTES
        for hh in cutlass.range_constexpr(npass):
            c0 = (hh0 + hh) * per_pass
            cs = [c0 + ci for ci in range(per_pass)]
            row0 = local + sl.lcomb + Int64(t) * ROW_BYTES + (lane + 32 * c0) * 16
            ptx.wait_landed(row0, mask, self.geo.num_ranks, qstride, per_pass, 512)
            loaded = []
            for q in cutlass.range_constexpr(self.geo.num_ranks):
                on = (mask >> q) & 1
                loaded.append(
                    [
                        ptx.ld_volatile_v4_pred(row0 + q * qstride + ci * 512, on)
                        for ci in range(per_pass)
                    ]
                )
            for q in cutlass.range_constexpr(self.geo.num_ranks):
                for ci in cutlass.range_constexpr(per_pass):
                    ptx.st_volatile_v4_pred(
                        row0 + q * qstride + ci * 512, (mask >> q) & 1, -1
                    )
            for ci, c in enumerate(cs):
                acc8 = [Float32(0.0)] * 8
                for q in cutlass.range_constexpr(self.geo.num_ranks):
                    v = loaded[q][ci]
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
    def _reduce_token(self, out, ids, local, t, lane, hh0=0, npass: int = 2):
        """out[t] = fp32 sum of the comb slots of t's expert ranks (one warp;
        column halves `hh0 .. hh0 + npass - 1`)."""
        sl, cap = self.sl, self.cap
        nchunk = self.CHUNKS // 32
        passes = npass
        per_pass = nchunk // 2
        r_of = Int32(self.geo.num_ranks)
        if lane < TOPK:
            r_of = (
                ptx.ld_b32(ids + Int64(t * TOPK + lane) * 4) // self.geo.local_experts
            )
        mask = Int32(0)
        for q in cutlass.range_constexpr(self.geo.num_ranks):
            if cute.arch.vote_any_sync(r_of == q):
                mask = mask | (1 << q)
        for hh in cutlass.range_constexpr(passes):
            c0 = (hh0 + hh) * per_pass
            cs = [c0 + ci for ci in range(per_pass)]
            loaded = []
            for q in cutlass.range_constexpr(self.geo.num_ranks):
                row = local + sl.comb + Int64(q * cap + t) * ROW_BYTES
                loaded.append([ptx.ld_v4(row + (lane + 32 * c) * 16) for c in cs])
            keep = [Int32(0) - ((mask >> q) & 1) for q in range(self.geo.num_ranks)]
            for ci, c in enumerate(cs):
                acc8 = [Float32(0.0)] * 8
                for q in cutlass.range_constexpr(self.geo.num_ranks):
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
        self, acc, lids, s, t, lo_e, slot, s_slots, warp, lane, rank, pb, lws
    ):
        """Push row (s, t) home if this rank pre-summed it; returns the slot."""
        ll = self.ll
        nchunk = self.CHUNKS // 32
        tok = Int64(s * self.cap + t)
        raw = Int32(NO_EXPERT)
        if lane < SLOTS:
            raw = ptx.ld_b32(lids + (tok * SLOTS + lane) * 4)
        hit = _local_of(raw, lo_e, self.geo.local_experts) >= 0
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

        The warp completing a chunk stores `ep + 1` into the chunk's flag on
        every home rank; the one completing the last chunk also bumps the flat
        `comb_cnt` counter, so flat-combine receivers work too.
        """
        sl, ll = self.sl, self.ll
        if lane == 0:
            ptx.bulk_wait(lag)
            ptx.fence_proxy_async()
            ctr = lws + ll.chunk_cnt + cw * LINE
            old = ptx.atom_add_acq_rel_gpu(ctr, nu)
            if old + nu == units:
                ptx.st_b32(ctr, 0)
                ptx.fence_acq_rel_sys()
                for d in cutlass.range_constexpr(self.geo.num_ranks):
                    ptx.st_relaxed_sys(
                        pb[d] + sl.chunk_flag + (cw * self.geo.num_ranks + rank) * 4,
                        ep + 1,
                    )
                old = ptx.atom_add_acq_rel_gpu(lws + ll.chunks_done, 1)
                if old == self.num_chunks - 1:
                    ptx.st_b32(lws + ll.chunks_done, 0)
                    ptx.fence_acq_rel_sys()
                    for d in cutlass.range_constexpr(self.geo.num_ranks):
                        ptx.red_relaxed_sys_add(pb[d] + sl.comb_cnt + rank * 4, 1)
        cute.arch.sync_warp()

    @cute.jit
    def _wait_chunk(self, local, c, target, lane):
        """Lane q < num_ranks waits for chunk c from source q.

        A source running the flat combine only bumps `comb_cnt` after all
        its rows, which also releases every chunk.
        """
        if lane < self.geo.num_ranks:
            flag = local + self.sl.chunk_flag + (c * self.geo.num_ranks + lane) * 4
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
        self, out, ids, m, acc, rank, lws, s_slots, local, lids, ep, pb, mr, lo_e
    ):
        ll = self.ll
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        nch = self.num_chunks
        mx = mr[0]
        for q in cutlass.range_constexpr(1, self.geo.num_ranks):
            if mr[q] > mx:
                mx = mr[q]
        # Tokens per chunk (same on every rank: all see the same m per source),
        # in quads; push unit = 4 rows of one (chunk, source).
        csz = ((mx + nch - 1) // nch + 3) // 4 * 4
        if csz < 4:
            csz = Int32(4)
        quads = csz // 4
        units = self.geo.num_ranks * quads
        slot = Int32(0)
        lag = 2
        if warp < self.warps - self.reduce_warps:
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
                s = (rank + 1 + si) % self.geo.num_ranks
                ms = _pick(mr, s)
                t0 = c * csz + (r - si * quads) * 4
                t_end = cutlass.min(t0 + 4, ms)
                t = t0
                while t < t_end:
                    nslot = self._push_one(
                        acc,
                        lids,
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

        ru = self.reduce_unit
        waited = Int32(-1)
        t0 = _claim(lws + ll.reduce_head, ru, lane)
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
            t0 = _claim(lws + ll.reduce_head, ru, lane)


@cute.jit
def _push_token(base, sl, tok, s_row):
    """Bulk-copy one staged token row (x, then scales) into a rank's slabs."""
    ptx.bulk_s2g(base + sl.x + tok * X_BYTES, s_row, X_BYTES)
    ptx.bulk_s2g(base + sl.sf + tok * SF_BYTES, s_row + X_BYTES, SF_BYTES)


@cute.jit
def _claim(cursor, n, lane):
    """Lane 0 takes `n` items from an atomic cursor; broadcast the start."""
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
            for d in cutlass.range_constexpr(len(pb)):
                ptx.red_relaxed_sys_add(pb[d] + flag_off + rank * 4, 1)


@cute.jit
def _signal_flag_once(ctr, G, pb, flag_off, rank, val):
    """Like `_signal_peers_once`, but stores `val` into every peer's flag."""
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        old = ptx.atom_add_acq_rel_gpu(ctr, 1)
        if old == G - 1:
            ptx.st_b32(ctr, 0)
            ptx.fence_acq_rel_sys()
            for d in cutlass.range_constexpr(len(pb)):
                ptx.st_relaxed_sys(pb[d] + flag_off + rank * 4, val)


@cute.jit
def _wait_flags_or(flags, cnts, target, num_ranks: int):
    """Like `_wait_flags`; a source counts as arrived once either its flag
    or its counter reaches `target` (the counter is bumped by sources that
    send everything before signalling)."""
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < num_ranks:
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
def _wait_flags(flags, target, num_ranks: int):
    """Thread q < num_ranks waits for source q, then the CTA syncs."""
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < num_ranks:
        addr = flags + tidx * 4
        while ptx.ld_relaxed_sys(addr) - target < 0:
            pass
        ptx.ld_acquire_sys(addr)
    cute.arch.barrier()


@cute.jit
def _warp_incl_scan(lane, v):
    incl = v
    for off in cutlass.range_constexpr(5):
        o = 1 << off
        sh = cute.arch.shuffle_sync(incl, lane - o)
        if lane >= o:
            incl = incl + sh
    return incl


@cute.jit
def _local_of(expert_id, lo_e, local_experts: int):
    """Local GEMM expert index of a routing slot, or -1."""
    res = Int32(-1)
    le = expert_id - lo_e
    if expert_id >= 0:
        if le >= 0:
            if le < local_experts:
                res = le
    return res


@cute.jit
def _pick(vals, q):
    """`vals[q]` for a dynamic index `q` into a short list."""
    res = vals[0] * Int32(q == 0)
    for k in cutlass.range_constexpr(1, len(vals)):
        res = res + vals[k] * Int32(q == k)
    return res


@cute.jit
def _src_of(i, es):
    """Split a flat index over the source slabs (starts `es` of sources
    1, 2, ...) into (src, rem)."""
    s = Int32(0)
    base = Int32(0)
    for q in cutlass.range_constexpr(len(es)):
        if i >= es[q]:
            s = Int32(q + 1)
            base = es[q]
    return s, i - base
