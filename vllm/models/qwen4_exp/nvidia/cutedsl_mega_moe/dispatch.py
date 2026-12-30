# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch (+ local expert sort) kernels of the Qwen4 MoE megakernel.

`DispatchSort` quantizes every local token to NVFP4 once and bulk-copies it to
each rank that owns at least one of its top-k experts, into the receiver's
`[src_rank][token]` slab, together with the token's routing weights; its
expert ids go to every rank. After all sources have signalled, each rank sorts
its local (token, expert) pairs into 128-row expert tiles for the grouped
GEMMs (TcGemm with its own tables skips the sort) and, for FC2's direct
writes, counts each row's local pairs. With the streaming dispatch it
exchanges only the routing and `DispatchPush`, run by FC1's first CTAs, sends
the rows. The Lamport dispatch stores the rows into the receivers' armed
landing rows and does not wait: TcGemm polls them. Every variant takes the
top-k ids and weights or routes each token from its router logits itself.
"""

import copy
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from vllm.cute_utils import cvt, ptx_mem, recast_val

from . import ptx
from .comm import (
    NO_EXPERT,
    local_of,
    signal_peers_once,
    src_of,
    wait_flags,
    warp_incl_scan,
)
from .layout import (
    DISPATCH_SENTINEL,
    LAMPORT_DISPATCH_ROWS,
    LINE,
    MAX_GROUPS,
    NUM_EXPERTS,
    RECV_M_SET,
    RHIST_SET,
    ROW_BYTES,
    SF_BYTES,
    SLOTS,
    TILE_M,
    TOPK,
    X_BYTES,
    EpGeometry,
    LocalLayout,
    SymmLayout,
)

SLOT_BYTES = X_BYTES + SF_BYTES  # 1440
BLOCKS_PER_LANE = SF_BYTES // 32  # 5 blocks of 16 elements per lane
X_VECS = X_BYTES // 16
SLOT_VECS = SLOT_BYTES // 16
# bf16 router logits of a lane's experts, in 32-bit words
LOGITS_PER_LANE = NUM_EXPERTS // 32
LOGIT_WORDS = LOGITS_PER_LANE // 2
LOG2E = math.log2(math.e)
_HI16 = -0x10000
# a bf16 -0.0, and the exponent bits of a bf16 NaN or infinity, in the high half
_NEG_ZERO = -0x80000000
_EXP_BITS = 0x7F800000


def _sort_desc(xs):
    """`xs` (a power-of-two count of distinct ints) in descending order:
    Batcher's odd-even merge sort, unrolled at trace time."""
    xs = list(xs)
    n = len(xs)
    p = 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    a, b = xs[i + j], xs[i + j + k]
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        xs[i + j], xs[i + j + k] = cutlass.max(a, b), cutlass.min(a, b)
            k //= 2
        p *= 2
    return xs


class DispatchSort:
    """One launch: quantize + push tokens, signal, wait, sort local pairs."""

    WARPS = 8  # pushing warps per CTA
    STAGES = 4  # rows a warp has in flight to their destinations

    def __init__(
        self,
        cap: int,
        geo: EpGeometry,
        num_ctas: int,
        pdl: bool = False,
        direct_write_home_rank: bool = False,
        stream_group: int = 0,
        early_groups: int = 0,
        early_trigger: bool = False,
        pair_order: bool = False,
        sort: bool = True,
        lamport_rows: int = 0,
        routes: bool = False,
    ):
        self.cap = cap
        self.geo = geo
        self.num_ctas = num_ctas
        self.pdl = pdl
        # Each token's warp routes it from its bf16 router logits at `ids`
        # (softmax top-k, renormalized; no experts for the rows flagged in the
        # DP padding mask at `w`, if any) instead of reading its top-k ids and
        # weights, and writes the ids to `topk_ids` for Combine.
        self.routes = routes
        # > 0: the Lamport dispatch of this many token slots per source
        # (TcGemm's own-table rows), see `_lamport`.
        self.lamport_rows = lamport_rows
        assert not lamport_rows or (
            pdl
            and not (sort or stream_group)
            and geo.num_ranks * lamport_rows <= LAMPORT_DISPATCH_ROWS
        )
        # To sort, an extra warp per CTA counts its share of this rank's pairs
        # per expert while the others push (into send_hist); the last one
        # forwards each rank its slice (rhist) before the signal. The tile
        # tables are then written right after the exchange, before the routing
        # is scanned, the expert segments need no grid barrier, and
        # tables_ready tells FC1 when its first tiles' experts are known. Every
        # rank must run the same variant (the hint is EP-wide). Without sort
        # the tile tables stay empty (TcGemm builds its own).
        self.sort = sort
        # The local experts with an even tile count come first in the tile
        # list, so FC1's tile pairs (2i, 2i + 1) span two experts only at
        # odd-expert seams.
        self.pair_order = pair_order
        # With PDL: launch the next kernel right after this kernel's own grid
        # dependency wait instead of after the exchange (the Lamport dispatch:
        # after its tokens).
        self.early_trigger = early_trigger
        # Count each row's local pairs in rlocal: FC2 writes the rows with one
        # local expert straight home, Combine skips them and clears rlocal.
        self.direct_write_home_rank = direct_write_home_rank
        # > 0: streaming dispatch with groups of this many local experts. Only
        # routing is exchanged here; every token row goes to this rank's own
        # slab and into the push list of each remote destination, ordered by
        # the group of its lowest local expert there (DispatchPush sends them
        # while FC1 runs and flags each group).
        self.stream_group = stream_group
        # Rows whose group is below this go out here as when not streaming.
        self.early_groups = early_groups
        num_groups = geo.local_experts // stream_group if stream_group else 0
        self.num_segs = num_groups * (geo.num_ranks - 1)
        assert not stream_group or (num_groups <= MAX_GROUPS and sort)
        # experts per lane in the warp-0 offset scan
        self.epl = geo.sort_experts // 32
        self.sl = SymmLayout(cap, geo)
        self.ll = LocalLayout(cap, geo)
        self.threads = (self.WARPS + int(sort)) * 32
        assert self.threads >= geo.sort_experts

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
        if cutlass.const_expr(self.lamport_rows > 0):
            self._lamport(hs, ids, w, m, gs_ptr, peers, rank, lws)
        else:
            self._exchange(hs, ids, w, m, gs_ptr, peers, rank, lws)

    @cute.jit
    def _exchange(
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
            cutlass.Uint8, self.WARPS * self.STAGES * SLOT_BYTES, byte_alignment=128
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
        ep = ptx.ld_volatile_b64(lws + ll.epoch)
        par = Int32(ep & 1)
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
        # routed pairs are counted per expert in the token loop
        count = self.routes and self.sort
        if cutlass.const_expr(count):
            i = tidx
            while i < NUM_EXPERTS:
                ptx.sts_b32(s_send + i * 4, 0)
                i += self.threads
        if cutlass.const_expr(self.stream_group > 0 or count):
            # every warp counts its tokens into s_seg / s_send from its first
            # token on
            cute.arch.barrier()

        # ------------------------------------------------------------------
        # Phase 0: quantize and push local tokens
        # ------------------------------------------------------------------
        gs = recast_val(ptx.ld_b32(gs_ptr), Float32)
        inv_gs = cute.arch.rcp_approx(gs)
        pb = [ptx.ld_b64(peers + d * 8) for d in range(self.geo.num_ranks)]
        slot = Int32(0)
        t = bidx * self.WARPS + warp
        if cutlass.const_expr(self.sort):
            if warp == self.WARPS:
                if cutlass.const_expr(not self.routes):
                    self._send_counts(ids, m, lws, pb, rank, s_send, rh_o)
                t = m
        if cutlass.const_expr(self.routes):
            # the next token's logits load during this token
            ahead = cute.make_rmem_tensor(LOGIT_WORDS, Int32)
            if t < m:
                _fill(ahead, self._logits(ids, t, lane))
        while t < m:
            my_id = Int32(-1)
            my_w = Int32(0)
            if cutlass.const_expr(not self.routes):
                if lane < TOPK:
                    my_id = ptx.ld_b32(ids + Int64(t * TOPK + lane) * 4)
                    my_w = ptx.ld_b32(w + Int64(t * TOPK + lane) * 4)
            src = hs + Int64(t) * ROW_BYTES
            raw = []
            for j in cutlass.range_constexpr(BLOCKS_PER_LANE):
                b = lane + 32 * j
                raw.append(ptx_mem.ld_global_v4(src + b * 32))
                raw.append(ptx_mem.ld_global_v4(src + b * 32 + 16))
            if cutlass.const_expr(self.routes):
                words = [ahead[j] for j in range(LOGIT_WORDS)]
                nxt = t + self.num_ctas * self.WARPS
                if nxt < m:
                    _fill(ahead, self._logits(ids, nxt, lane))
                my_id, my_w = self._route(words, w, t, lane, lws)
                if cutlass.const_expr(count):
                    if my_id >= 0:
                        ptx.atom_add_shared(s_send + my_id * 4, 1)
            dst_rank = Int32(self.geo.num_ranks)
            if lane < TOPK:
                dst_rank = my_id // self.geo.local_experts
            mask = Int32(0)
            for d in cutlass.range_constexpr(self.geo.num_ranks):
                if cute.arch.vote_any_sync(dst_rank == d):
                    mask = mask | (1 << d)

            if lane == 0:
                cute.arch.cp_async_bulk_wait_group(self.STAGES - 1, read=True)
            cute.arch.sync_warp()
            s_row = s_slots + (warp * self.STAGES + slot) * SLOT_BYTES
            _quantize(raw, gs, inv_gs, s_row, lane, False)
            pgs = [Int32(255)] * (self.geo.num_ranks - 1)
            if cutlass.const_expr(self.stream_group > 0):
                pgs = self._push_keys(lws, t, rank, dst_rank, my_id, lane, s_seg)
            if lane < SLOTS:
                row = Int64(rank * cap + t) * SLOTS + lane
                for d in cutlass.range_constexpr(self.geo.num_ranks):
                    ptx.st_b32(pb[d] + ids_o + row * 4, my_id)
                    # only the ranks of the token's experts read its weights
                    if ((mask >> d) & 1) != 0:
                        ptx.st_b32(pb[d] + sl.w + row * 4, my_w)
            cute.arch.fence_proxy("async.shared", space="cta")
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
                cute.arch.cp_async_bulk_commit_group()
            slot = (slot + 1) % self.STAGES
            t += self.num_ctas * self.WARPS

        if lane == 0:
            cute.arch.cp_async_bulk_wait_group(0)
            cute.arch.fence_proxy("async")
        if bidx == 0:
            if tidx == 0:
                for d in cutlass.range_constexpr(self.geo.num_ranks):
                    ptx.st_b32(pb[d] + rm_o + rank * 4, m)
        cute.arch.barrier()
        if cutlass.const_expr(count):
            if warp == self.WARPS:
                self._forward_counts(lws, pb, rank, s_send, rh_o)
            cute.arch.barrier()
        if cutlass.const_expr(self.stream_group > 0):
            i = tidx
            while i < self.num_segs:
                h = ptx.lds_b32(s_seg + i * 4)
                if h > 0:
                    cute.arch.atomic_add(
                        ptx.gptr(lws + ll.seg_cnt + (par * self.geo.max_segs + i) * 4),
                        h,
                        sem="relaxed",
                        scope="gpu",
                    )
                i += self.threads
            if bidx == 0:
                if tidx == 0:
                    ptx.st_b32(lws + ll.fc1_ctr, 0)
            cute.arch.barrier()
            signal_peers_once(lws + ll.arrive0, G, pb, sl.rout_flag, rank, ep + 1)
        else:
            signal_peers_once(lws + ll.arrive0, G, pb, sl.disp_cnt, rank)

        # ------------------------------------------------------------------
        # Phase 1: wait for every source
        # ------------------------------------------------------------------
        if cutlass.const_expr(self.stream_group > 0):
            wait_flags(
                local + sl.rout_flag, ep + 1, self.geo.num_ranks, local + sl.disp_cnt
            )
        else:
            wait_flags(local + sl.disp_cnt, ep + 1, self.geo.num_ranks)
        if cutlass.const_expr(self.pdl and not self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()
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
                incl_e = warp_incl_scan(lane, tot_e)
                incl_o = warp_incl_scan(lane, tot_o)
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
                incl = warp_incl_scan(lane, s)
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
            self._clear_other_parity(lws, par)
            if cutlass.const_expr(self.sort):
                cute.arch.barrier()
                if tidx == 0:
                    cute.arch.fence_acq_rel_gpu()
                    ptx.st_relaxed_sys_b64(lws + ll.tables_ready, ep + 1)
        if cutlass.const_expr(self.sort):
            self._count_local(lo, hi, es, local + ids_o, lo_e, s_hist, s_base, counts)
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
            les = [local_of(x, lo_e, self.geo.local_experts) for x in raw]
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
                        cute.arch.red(
                            ptx.gptr(lws + ll.rlocal + row * 4),
                            1,
                            op="add",
                            dtype="u32",
                            sem="relaxed",
                            scope="gpu",
                        )
            i += 4 * T
        if cutlass.const_expr(self.stream_group > 0):
            self._scatter_push_list(lws, m, par, s_sstart)

    @cute.jit
    def _clear_other_parity(self, lws, par):
        """CTA 0: the counts and push segments of the other parity are free:
        clear them for the next call."""
        ll = self.ll
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < self.geo.sort_experts:
            ptx.st_b32(
                lws + ll.counts + (1 - par) * self.geo.sort_experts * 4 + tidx * 4,
                0,
            )
        i = tidx
        while i < self.geo.max_segs:
            ptx.st_b32(lws + ll.seg_cnt + ((1 - par) * self.geo.max_segs + i) * 4, 0)
            ptx.st_b32(lws + ll.seg_cur + ((1 - par) * self.geo.max_segs + i) * 4, 0)
            i += self.threads

    @cute.jit
    def _lamport(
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
        """Token slot t < lamport_rows goes into landing row (rank, t) of the
        parity set on every rank: its routing ids (-1 from m on) to all ranks,
        its NVFP4 row and the router weights of their experts to the ranks of
        its experts. Nothing waits: TcGemm polls the words, the combine
        re-arms them. The epoch-paced counters still advance."""
        sl, ll = self.sl, self.ll
        nr = self.geo.num_ranks
        L = self.lamport_rows
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        alloc = cutlass.utils.SmemAllocator()
        s_rows = alloc.allocate_array(
            cutlass.Uint8, self.WARPS * SLOT_BYTES, byte_alignment=128
        )
        s_row = s_rows.toint() + warp * SLOT_BYTES

        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()
        par = Int32(ptx.ld_volatile_b64(lws + ll.epoch) & 1)
        lset = Int64(par) * sl.lset
        local = ptx.ld_b64(peers + Int64(rank) * 8)
        gs = recast_val(ptx.ld_b32(gs_ptr), Float32)
        inv_gs = cute.arch.rcp_approx(gs)
        pb = [ptx.ld_b64(peers + d * 8) for d in range(nr)]
        t = bidx * self.WARPS + warp
        while t < L:
            on = Int32(t < m)
            my_id = Int32(NO_EXPERT)
            my_w = Int32(0)
            if cutlass.const_expr(not self.routes):
                if on != 0:
                    if lane < TOPK:
                        my_id = ptx.ld_b32(ids + Int64(t * TOPK + lane) * 4)
                        my_w = ptx.ld_b32(w + Int64(t * TOPK + lane) * 4)
            src = hs + Int64(t) * ROW_BYTES
            raw = []
            for j in cutlass.range_constexpr(BLOCKS_PER_LANE):
                b = lane + 32 * j
                raw.append(ptx.ld_v4_pred(src + b * 32, on))
                raw.append(ptx.ld_v4_pred(src + b * 32 + 16, on))
            if cutlass.const_expr(self.routes):
                if on != 0:
                    words = self._logits(ids, t, lane)
                    my_id, my_w = self._route(words, w, t, lane, lws)
            if my_id == DISPATCH_SENTINEL:
                my_id = Int32(NO_EXPERT)
            row = Int64(rank * L + t)
            if lane < SLOTS:
                for d in cutlass.range_constexpr(nr):
                    ptx.st_relaxed_sys(
                        pb[d] + sl.lids + lset + (row * SLOTS + lane) * 4, my_id
                    )
            if on != 0:
                dst_rank = Int32(nr)
                if my_id >= 0:
                    dst_rank = my_id // self.geo.local_experts
                mask = Int32(0)
                for d in cutlass.range_constexpr(nr):
                    if cute.arch.vote_any_sync(dst_rank == d):
                        mask = mask | (1 << d)
                _quantize(raw, gs, inv_gs, s_row, lane, True)
                cute.arch.sync_warp()
                vs = [
                    ptx.lds_v4(s_row + cutlass.min(lane + 32 * c, SLOT_VECS - 1) * 16)
                    for c in range((SLOT_VECS + 31) // 32)
                ]
                for d in cutlass.range_constexpr(nr):
                    if ((mask >> d) & 1) != 0:
                        self._push_landing(pb[d] + lset, row, lane, vs)
                if lane < SLOTS:
                    wv = my_w + Int32(my_w == DISPATCH_SENTINEL)
                    for d in cutlass.range_constexpr(nr):
                        if dst_rank == d:
                            ptx.st_relaxed_sys(
                                pb[d] + sl.lw + lset + (row * SLOTS + lane) * 4, wv
                            )
                cute.arch.sync_warp()
            t += self.num_ctas * self.WARPS
        if cutlass.const_expr(not self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()

        if bidx == 0:
            for d in cutlass.range_constexpr(nr):
                if tidx == d:
                    cute.arch.red(
                        ptx.gptr(pb[d] + sl.disp_cnt + rank * 8, Int64, 8),
                        1,
                        op="add",
                        dtype="u64",
                        sem="relaxed",
                        scope="sys",
                    )
            if tidx == 0:
                for q in cutlass.range_constexpr(nr):
                    ptx.st_b32(local + sl.call_m + q * 4, L)
                ptx.st_b32(local + sl.call_m + nr * 4, par)
            self._clear_other_parity(lws, par)

    @cute.jit
    def _push_landing(self, base, row, lane, vs):
        """Store a staged row (`vs`: this lane's 16 B vectors `lane + 32 c` of
        x, then scales) into landing row `row` of a rank's parity set at
        `base`."""
        sl = self.sl
        for c in cutlass.range_constexpr(len(vs)):
            k = lane + 32 * c
            v = vs[c]
            if k < X_VECS:
                xdst = base + sl.lx + row * X_BYTES + k * 16
                ptx.st_volatile_v4(xdst, v[0], v[1], v[2], v[3])
            elif k < SLOT_VECS:
                sdst = base + sl.lsf + row * SF_BYTES + (k - X_VECS) * 16
                ptx.st_volatile_v4(sdst, v[0], v[1], v[2], v[3])

    @cute.jit
    def _send_counts(self, ids, m, lws, pb, rank, s_send, rh_o):
        """Counting warp: this CTA's chunk of this rank's pairs per expert
        into s_send, then `_forward_counts`."""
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
        self._forward_counts(lws, pb, rank, s_send, rh_o)

    @cute.jit
    def _forward_counts(self, lws, pb, rank, s_send, rh_o):
        """Counting warp: the CTA's pairs per expert in s_send into
        send_hist; the last CTA's counting warp forwards each rank its slice
        into rhist[rank] there (set `rh_o`) and clears send_hist."""
        ll = self.ll
        lane = cute.arch.lane_idx()
        G = self.num_ctas
        i = lane
        while i < NUM_EXPERTS:
            h = ptx.lds_b32(s_send + i * 4)
            if h > 0:
                cute.arch.red(
                    ptx.gptr(lws + ll.send_hist + i * 4),
                    h,
                    op="add",
                    dtype="u32",
                    sem="relaxed",
                    scope="gpu",
                )
            i += 32
        cute.arch.sync_warp()
        last = Int32(0)
        if lane == 0:
            old = cute.arch.atomic_add(
                ptx.gptr(lws + ll.hist_arrive), 1, sem="acq_rel", scope="gpu"
            )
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
    def _logits(self, logits, t, lane):
        """Token t's bf16 router logits of experts lane * LOGITS_PER_LANE on,
        as LOGIT_WORDS 32-bit words."""
        src = logits + Int64(t) * (NUM_EXPERTS * 2) + lane * LOGIT_WORDS * 4
        words = []
        for c in cutlass.range_constexpr(LOGIT_WORDS // 4):
            words += [recast_val(x, Int32) for x in ptx_mem.ld_global_v4(src + c * 16)]
        return words

    @cute.jit
    def _route(self, words, pad, t, lane, lws):
        """Token t's routing from the lane's logit `words` (one warp): lane
        k < TOPK gets slot k's expert and router weight (fp32 bits), the
        softmax top-k renormalized, i.e. the softmax over the chosen logits.
        Ties go to the lower expert. A row flagged in the padding mask at
        `pad` (if not 0) gets no experts and no weights. The ids also go to
        `topk_ids`."""
        e0 = lane * LOGITS_PER_LANE
        # One key per expert: its logit's order-preserving bf16 bits (-0.0 as
        # +0.0) above 0xFFFF - expert, so keys are unique and the largest is
        # the largest logit, the lower expert on ties. The lane's TOPK largest
        # in descending order: each round takes the largest head.
        keys = []
        for j in cutlass.range_constexpr(LOGITS_PER_LANE):
            f = words[j // 2] << 16 if j % 2 == 0 else words[j // 2] & _HI16
            f = f & (Int32(0) - Int32(f != _NEG_ZERO))
            o = f ^ ((Int32(0) - Int32(f < 0)) & 0x7FFFFFFF)
            keys.append((o & _HI16) | (0xFFFF - (e0 + j)))
        keys = _sort_desc(keys)[:TOPK]
        my_id = Int32(NO_EXPERT)
        my_p = Float32(0.0)
        top = Float32(0.0)
        top_bits = Int32(0)
        total = Float32(0.0)
        for k in cutlass.range_constexpr(TOPK):
            key = cute.arch.warp_redux_sync(keys[0], "max")
            e = 0xFFFF - (key & 0xFFFF)
            o = key & _HI16
            bits = o ^ ((Int32(0) - Int32(o < 0)) & 0x7FFF0000)
            xk = recast_val(bits, Float32)
            # the winning lane drops its head; a lane can win at most
            # TOPK - 1 - k more rounds
            hit = Int32(0) - Int32(keys[0] == key)
            keys = [
                (keys[i + 1] & hit) | (keys[i] & (hit ^ -1))
                for i in range(TOPK - 1 - k)
            ]
            if cutlass.const_expr(k == 0):
                top = xk
                top_bits = bits
            p = cute.math.exp2((xk - top) * LOG2E, fastmath=True)
            total = total + p
            if lane == k:
                my_id = e
                my_p = p
        # fused_topk zeroes non-finite scores: with a NaN or +Inf largest
        # logit, or only -Inf ones, the token gets experts 0.. and no weight
        if (top_bits & _EXP_BITS) == _EXP_BITS:
            if lane < TOPK:
                my_id = Int32(lane)
            my_p = Float32(0.0)
            total = Float32(1.0)
        if pad != 0:
            if ptx.ld_u8(pad + t) != 0:
                my_id = Int32(NO_EXPERT)
                my_p = Float32(0.0)
        if lane < TOPK:
            ptx.st_b32(lws + self.ll.topk_ids + Int64(t * TOPK + lane) * 4, my_id)
        return my_id, recast_val(my_p / total, Int32)

    @cute.jit
    def _count_local(self, lo, hi, es, lids, lo_e, s_hist, s_base, counts):
        """This CTA's local pairs per expert in s_hist, and its base in each
        expert segment from the counts cursor in s_base."""
        tidx, _, _ = cute.arch.thread_idx()
        T = self.threads
        i = lo + tidx
        while i < hi:
            raw = [self._raw_id(i + u * T, hi, es, lids) for u in range(4)]
            les = [local_of(x, lo_e, self.geo.local_experts) for x in raw]
            for u in cutlass.range_constexpr(4):
                if les[u] >= 0:
                    ptx.atom_add_shared(s_hist + les[u] * 4, 1)
            i += 4 * T
        cute.arch.barrier()
        if tidx < self.geo.sort_experts:
            h = ptx.lds_b32(s_hist + tidx * 4)
            b0 = Int32(0)
            if h > 0:
                b0 = cute.arch.atomic_add(
                    ptx.gptr(counts + tidx * 4), h, sem="relaxed", scope="gpu"
                )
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
            incl = warp_incl_scan(lane, tot)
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
                    pos = ptx.lds_b32(s_sstart + sg * 4) + cute.arch.atomic_add(
                        ptx.gptr(lws + ll.seg_cur + (par * self.geo.max_segs + sg) * 4),
                        1,
                        sem="relaxed",
                        scope="gpu",
                    )
                    ptx.st_b32(lws + ll.push_list + Int64(pos) * 4, (t << 9) | sg)
            t += self.num_ctas * self.threads

    @cute.jit
    def _raw_id(self, i, hi, es, lids):
        res = Int32(NO_EXPERT)
        if i < hi:
            s, rem = src_of(i, es)
            row = Int64(s * self.cap) * SLOTS + rem
            res = ptx.ld_b32(lids + row * 4)
        return res

    @cute.jit
    def _expanded(self, i, es):
        s, rem = src_of(i, es)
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
    RING = 2  # 4-row units per warp being loaded / sent (>= 2)

    def __init__(
        self,
        cap: int,
        geo: EpGeometry,
        num_ctas: int,
        stream_group: int,
    ):
        self.cap = cap
        self.geo = geo
        self.num_ctas = num_ctas
        # pushing warps, set by `fit` from the host kernel's smem (the CTA may
        # have more; they only join the barriers)
        self.warps = 0
        self.num_groups = geo.local_experts // stream_group
        self.num_segs = self.num_groups * (geo.num_ranks - 1)
        assert self.num_groups <= MAX_GROUPS
        self.sl = SymmLayout(cap, geo)
        self.ll = LocalLayout(cap, geo)
        # FC1 passes its stream-wait epoch address as `run`'s `lws`
        assert self.ll.epoch == 0
        # segment unit starts, counts, per-warp lag queues
        self.table_bytes = (
            max(2048, (2 * geo.max_segs + 32 + self.MAX_WARPS * self.LAG) * 4 + 127)
            // 128
            * 128
        )

    def key(self):
        return (self.cap, self.geo, self.num_ctas, self.num_groups)

    def fit(self, smem_bytes: int, cta_warps: int) -> "DispatchPush":
        """Copy pushing on as many of the CTA's `cta_warps` warps as
        `smem_bytes` of staging hold."""
        unit = self.RING * 4 * SLOT_BYTES
        warps = min(cta_warps, self.MAX_WARPS, (smem_bytes - self.table_bytes) // unit)
        assert warps > 0, (smem_bytes, unit)
        p = copy.copy(self)
        p.warps = warps
        return p

    def smem_bytes(self) -> int:
        """Shared memory of `run` besides its mbarriers (128 B aligned)."""
        return self.table_bytes + self.warps * self.RING * 4 * SLOT_BYTES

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
        cute.arch.fence_proxy("async")
        ctr = lws + self.ll.seg_done + sg * LINE
        units = ptx.lds_b32(s_ustart + (sg + 1) * 4) - ptx.lds_b32(s_ustart + sg * 4)
        old = cute.arch.atomic_add(ptx.gptr(ctr), 1, sem="acq_rel", scope="gpu")
        if old + 1 == units:
            ptx.st_b32(ctr, 0)
            cute.arch.fence_acq_rel_sys()
            g = sg // (self.geo.num_ranks - 1)
            ptx.st_relaxed_sys_b64(
                self._dest_base(pb, rank, sg)
                + self.sl.grp_flag
                + (g * self.geo.num_ranks + rank) * 8,
                ep + 1,
            )

    @cute.jit
    def run(self, peers, rank, lws, pidx, s_base, mbar):
        """Push on CTA `pidx` of `num_ctas`; every thread of the CTA calls
        this (warps from `warps` on only join its barriers). `s_base`:
        `smem_bytes()` of 128 B aligned smem, `mbar`: pointer to `warps *
        RING` mbarriers."""
        sl, ll = self.sl, self.ll
        cap = self.cap
        G = self.num_ctas
        R = self.RING
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // 32
        lane = tidx % 32
        s_ustart = s_base
        s_cnt = s_base + (self.geo.max_segs + 32) * 4
        s_lag = s_cnt + self.geo.max_segs * 4
        s_rows = s_base + self.table_bytes

        ep = ptx.ld_volatile_b64(lws + ll.epoch)
        par = Int32(ep & 1)
        local = ptx.ld_b64(peers + Int64(rank) * 8)
        pb = [ptx.ld_b64(peers + d * 8) for d in range(self.geo.num_ranks)]

        if tidx < self.warps * R:
            cute.arch.mbarrier_init(mbar + tidx, 1)
        cute.arch.mbarrier_init_fence()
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
            incl = warp_incl_scan(lane, tot)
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
                        ptx.st_relaxed_sys_b64(
                            self._dest_base(pb, rank, i)
                            + sl.grp_flag
                            + (g * self.geo.num_ranks + rank) * 8,
                            ep + 1,
                        )
                    i += 32
                i = lane
                while i < self.num_groups:
                    ptx.st_relaxed_sys_b64(
                        local + sl.grp_flag + (i * self.geo.num_ranks + rank) * 8,
                        ep + 1,
                    )
                    i += 32

        if warp < self.warps:
            if lane == 0:
                rows = s_rows + warp * R * 4 * SLOT_BYTES
                mbars = mbar + warp * R
                lagq = s_lag + warp * self.LAG * 4
                it = Int32(0)
                prev = Int32(-1)
                psg = Int32(0)
                pnv = Int32(0)
                pe = [Int32(0)] * 4
                sent = Int32(0)
                ctl = ptx.gptr(lws + ll.push_ctl)
                u = cute.arch.atomic_add(ctl, 1, sem="relaxed", scope="gpu")
                while u < total or prev >= 0:
                    nxt = total
                    cur = [Int32(0)] * 4
                    sgl = Int32(0)
                    nvl = Int32(0)
                    if u < total:
                        bl = it % R
                        cute.arch.cp_async_bulk_wait_group(R - 2, read=True)
                        sgl, nvl = self._unit_rows(lws, u, s_ustart, s_cnt)
                        mb = mbars + bl
                        cute.arch.mbarrier_arrive_and_expect_tx(mb, nvl * SLOT_BYTES)
                        for k in cutlass.range_constexpr(4):
                            if k < nvl:
                                cur[k] = ptx.ld_b32(
                                    lws + ll.push_list + Int64(4 * u + k) * 4
                                )
                                ptx.bulk_g2s(
                                    rows + (bl * 4 + k) * SLOT_BYTES,
                                    lws + ll.stage + Int64(cur[k] >> 9) * SLOT_BYTES,
                                    SLOT_BYTES,
                                    mb.toint(),
                                )
                        nxt = cute.arch.atomic_add(ctl, 1, sem="relaxed", scope="gpu")
                    if prev >= 0:
                        bs = (it - 1) % R
                        phase = ((it - 1) // R) & 1
                        while not cute.arch.mbarrier_try_wait(mbars + bs, phase):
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
                        cute.arch.cp_async_bulk_commit_group()
                        slot_q = lagq + (sent % self.LAG) * 4
                        if sent >= self.LAG:
                            cute.arch.cp_async_bulk_wait_group(self.LAG)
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
                cute.arch.cp_async_bulk_wait_group(0)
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
        # FC1's TMA loads reuse this smem after the barrier: order the generic
        # table stores of every thread before them
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier()
        if tidx == 0:
            arrive = lws + ll.push_arrive
            old = cute.arch.atomic_add(ptx.gptr(arrive), 1, sem="acq_rel", scope="gpu")
            if old == G - 1:
                ptx.st_b32(arrive, 0)
                ptx.st_b32(lws + ll.push_ctl, 0)
                cute.arch.fence_acq_rel_sys()
                for d in cutlass.range_constexpr(self.geo.num_ranks):
                    cute.arch.red(
                        ptx.gptr(pb[d] + sl.disp_cnt + rank * 8, Int64, 8),
                        1,
                        op="add",
                        dtype="u64",
                        sem="relaxed",
                        scope="sys",
                    )


@cute.jit
def _quantize(raw, gs, inv_gs, s_row, lane, canonical: bool):
    """NVFP4 of a bf16 row (one warp; `raw`: the two 16 B halves of each of
    this lane's blocks `lane + 32 j`) into the staged slot `s_row`: x, then
    the block scales. `canonical`: -0 elements as +0, so no x word is
    DISPATCH_SENTINEL."""
    for j in cutlass.range_constexpr(BLOCKS_PER_LANE):
        b = lane + 32 * j
        q = raw[2 * j]
        r = raw[2 * j + 1]
        v = []
        for x in (q[0], q[1], q[2], q[3], r[0], r[1], r[2], r[3]):
            v.extend(cvt.bf16x2_to_fp32x2(Uint32(x)))
        amax = Float32(0.0)
        for e in v:
            amax = ptx.absmax(e, amax)
        sf = ptx.f32_to_e4m3(gs * (amax * Float32(1.0 / 6.0)))
        sff = ptx.e4m3_to_f32(sf)
        scale = Float32(0.0)
        if sff != Float32(0.0):
            scale = cute.arch.rcp_approx(sff * inv_gs)
        scaled = cute.make_rmem_tensor(16, Float32)
        for i in cutlass.range_constexpr(16):
            scaled[i] = v[i] * scale
        p0 = Int32(cvt.fp32x8_to_fp4x8(scaled, 0))
        p1 = Int32(cvt.fp32x8_to_fp4x8(scaled, 8))
        if cutlass.const_expr(canonical):
            p0 = _plus_zero(p0)
            p1 = _plus_zero(p1)
        ptx.sts_v2(s_row + b * 8, p0, p1)
        ptx.sts_u8(s_row + X_BYTES + b, sf)


@cute.jit
def _fill(buf, xs):
    """Store the values `xs` into the register tensor `buf`."""
    for i, x in enumerate(xs):
        buf[i] = x


@cute.jit
def _plus_zero(x):
    """An E2M1x8 word with its -0 elements as +0."""
    mag = x & Int32(0x77777777)
    nonzero = (mag | (mag >> 1) | (mag >> 2)) & Int32(0x11111111)
    return x & (Int32(0x77777777) | (nonzero << 3))


@cute.jit
def _push_token(base, sl, tok, s_row):
    """Bulk-copy one staged token row (x, then scales) into a rank's slabs."""
    ptx.bulk_s2g(base + sl.x + tok * X_BYTES, s_row, X_BYTES)
    ptx.bulk_s2g(base + sl.sf + tok * SF_BYTES, s_row + X_BYTES, SF_BYTES)
