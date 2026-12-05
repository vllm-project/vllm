# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Combine kernel of the Qwen4 MoE megakernel.

`Combine` pushes the expert rank's pre-summed row of every received token back
to the token's home rank, then each rank sums at most one partial row per EP
rank for each token in fp32. Variants claim rows dynamically, overlap pushes
and reductions per token chunk (chunked), skip the rows FC2 already wrote home
(direct writes), or, for small batches, store the rows into the home rank's
armed landing rows without completion signals (Lamport); after the Lamport
dispatch the Lamport combine also re-arms that dispatch's landing rows.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32

from vllm.cute_utils import cvt, ptx_mem

from . import ptx
from .comm import (
    NO_EXPERT,
    local_of,
    pick,
    signal_peers_once,
    src_of,
    wait_flag,
    wait_flags,
)
from .layout import (
    DISPATCH_SENTINEL,
    LINE,
    MAX_CHUNKS,
    ROW_BYTES,
    SF_BYTES,
    SLOTS,
    TOPK,
    X_BYTES,
    EpGeometry,
    LocalLayout,
    SymmLayout,
)

# -1 + this = 0x7FC07FC0 (two bf16 NaNs other than the landing-row sentinel)
_NOT_SENTINEL = 0x7FC07FC1


class Combine:
    """One launch: push pre-summed rows home, signal, wait, reduce, bump epoch.

    `acc` is the expert rank's `[num_ranks * cap, HIDDEN]` bf16 buffer that
    the FC2 epilogue accumulates the routed outputs into; pushed rows are
    cleared for the next call.
    """

    CHUNKS = ROW_BYTES // 16  # 320 x 16 B per row
    REDUCE_UNIT = 2  # tokens per reduce claim of the chunked combine
    WARPS = 8
    STAGES = 4  # rows a warp has in flight to their home ranks

    def __init__(
        self,
        cap: int,
        geo: EpGeometry,
        num_ctas: int,
        dyn: bool = False,
        direct_write_home_rank: bool = False,
        chunked: bool = False,
        num_chunks: int = 8,
        reduce_warps: int = 3,
        reduce_split: bool = False,
        lamport: bool = False,
        lamport_rows: int = 0,
    ):
        self.cap = cap
        self.geo = geo
        self.num_ctas = num_ctas
        # Flat combine without completion signals: rows are stored straight
        # into the home rank's armed landing rows (`lcomb`), which the home
        # rank polls, reads and re-arms. A row is rewritten only in the next
        # call, after the home rank's DispatchSort (which follows this
        # kernel) signalled its peers or sent them its routing rows.
        self.lamport = lamport
        assert not lamport or not (chunked or direct_write_home_rank or dyn)
        # > 0: the call's rows came by the Lamport dispatch, this many slots
        # per source; their routing is read from the landing rows and every
        # word the dispatch wrote there is re-armed (TcGemm polled them all).
        self.lamport_rows = lamport_rows
        assert not lamport_rows or lamport
        # The flat combine reduces each token's two column halves on two
        # warps (one round of loads instead of two).
        self.reduce_split = reduce_split
        # Rows/tokens are claimed in chunks from an atomic cursor instead of a
        # fixed stride.
        self.dyn = dyn
        self.chunk = 4 if dyn else 1
        # Rows with a single local expert: DispatchSort counts each row's local
        # pairs in rlocal, FC2 copies such rows straight to the home rank,
        # Combine skips them and clears rlocal.
        self.direct_write_home_rank = direct_write_home_rank
        # Push and reduce overlap per token chunk: rows go out chunk by chunk,
        # each chunk is signalled to its home rank once all its rows landed,
        # and `reduce_warps` warps per CTA (all warps after the push) reduce
        # chunks as they complete, REDUCE_UNIT tokens per claim.
        self.chunked = chunked
        self.num_chunks = num_chunks
        self.reduce_warps = reduce_warps
        assert not chunked or (dyn and num_chunks <= MAX_CHUNKS)
        self.sl = SymmLayout(cap, geo)
        self.ll = LocalLayout(cap, geo)
        self.threads = self.WARPS * 32

    @cute.jit
    def _first(self, cursor, lane, bidx, warp):
        res = bidx * self.WARPS + warp
        if cutlass.const_expr(self.dyn):
            res = _claim(cursor, self.chunk, lane)
        return res

    @cute.jit
    def _next(self, cursor, lane, cur, G):
        res = cur + G * self.WARPS
        if cutlass.const_expr(self.dyn):
            res = _claim(cursor, self.chunk, lane)
        return res

    @cute.jit
    def _push_row(self, vals, src, s, t, slot, s_slots, warp, lane, rank, pb):
        """Stage one acc row in smem, clear it, bulk-copy it to its home rank."""
        nchunk = self.CHUNKS // 32
        if lane == 0:
            cute.arch.cp_async_bulk_wait_group(self.STAGES - 1, read=True)
        cute.arch.sync_warp()
        s_row = s_slots + (warp * self.STAGES + slot) * ROW_BYTES
        for c in cutlass.range_constexpr(nchunk):
            v = vals[c]
            ptx.sts_v4(s_row + (lane + 32 * c) * 16, v[0], v[1], v[2], v[3])
        z = Int32(0)
        for c in cutlass.range_constexpr(nchunk):
            ptx_mem.st_global_v4(src + (lane + 32 * c) * 16, z, z, z, z)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        if lane == 0:
            dst = Int64(rank * self.cap + t) * ROW_BYTES + self.sl.comb
            base = pb[0]
            for d in cutlass.range_constexpr(1, self.geo.num_ranks):
                if s == d:
                    base = pb[d]
            ptx.bulk_s2g(base + dst, s_row, ROW_BYTES)
            cute.arch.cp_async_bulk_commit_group()
        return (slot + 1) % self.STAGES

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
        sl, ll = self.sl, self.ll
        G = self.num_ctas
        tidx, _, _ = cute.arch.thread_idx()
        # push slots (the Lamport combine stores rows straight from registers)
        s_slots = None
        if cutlass.const_expr(not self.lamport):
            s_slots = (
                cutlass.utils.SmemAllocator()
                .allocate_array(
                    cutlass.Uint8,
                    self.WARPS * self.STAGES * ROW_BYTES,
                    byte_alignment=128,
                )
                .toint()
            )

        cute.arch.griddepcontrol_wait()
        ep = ptx.ld_volatile_b32(lws + ll.epoch)
        if cutlass.const_expr(self.lamport):
            # nothing in this kernel reads the epoch: advance it at once
            bidx, _, _ = cute.arch.block_idx()
            if bidx == 0:  # noqa: SIM102
                if tidx == 0:
                    ptx.st_b32(lws + ll.epoch, ep + 1)
        local = ptx.ld_b64(peers + Int64(rank) * 8)
        lo_e = rank * self.geo.local_experts
        cm = local + sl.call_m
        cpar = ptx.ld_volatile_b32(cm + self.geo.num_ranks * 4)
        lids = local + sl.ids + Int64(cpar) * sl.ids_set
        if cutlass.const_expr(self.lamport_rows):
            lids = local + Int64(cpar) * sl.lset

        # ------------------------------------------------------------------
        # Phase 0: push received tokens' partial sums home
        # ------------------------------------------------------------------
        mr = [ptx.ld_volatile_b32(cm + q * 4) for q in range(self.geo.num_ranks)]
        # Visit sources in the order rank+1, rank+2, ..., rank so that the
        # ranks push to distinct destinations at any time (no incast).
        sel = [(rank + 1 + i) % self.geo.num_ranks for i in range(self.geo.num_ranks)]
        rot = [pick(mr, sel[i]) for i in range(self.geo.num_ranks)]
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
        if tidx == 0:
            cute.arch.fence_acq_rel_gpu()
            old = cute.arch.atomic_add(
                ptx.gptr(lws + ll.done), 1, sem="relaxed", scope="gpu"
            )
            if old == G - 1:
                ptx.st_b32(lws + ll.done, 0)
                if cutlass.const_expr(self.dyn):
                    ptx.st_b32(lws + ll.push_head, 0)
                if cutlass.const_expr(self.chunked):
                    ptx.st_b32(lws + ll.reduce_head, 0)
                cute.arch.fence_acq_rel_gpu()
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
                si, t = src_of(j, es)
                s = (rank + 1 + si) % self.geo.num_ranks
                tok = Int64(s * cap + t)
                raw = Int32(NO_EXPERT)
                if lane < SLOTS:
                    raw = ptx.ld_b32(lids + (tok * SLOTS + lane) * 4)
                src = acc + tok * ROW_BYTES
                vals = [
                    ptx_mem.ld_global_v4(src + (lane + 32 * c) * 16)
                    for c in range(nchunk)
                ]
                hit = local_of(raw, lo_e, self.geo.local_experts) >= 0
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

        if lane == 0:
            cute.arch.cp_async_bulk_wait_group(0)
            cute.arch.fence_proxy("async")
        cute.arch.barrier()
        signal_peers_once(lws + ll.arrive1, G, pb, sl.comb_cnt, rank)
        wait_flags(local + sl.comb_cnt, ep + 1, self.geo.num_ranks)
        # ------------------------------------------------------------------
        # Phase 1: out[t] = sum of the partial rows of t's expert ranks
        # ------------------------------------------------------------------
        t = bidx * self.WARPS + warp
        if cutlass.const_expr(self.reduce_split):
            while t < 2 * m:
                self._reduce_token(out, ids, local, t // 2, lane, t % 2, 1)
                t += G * self.WARPS
        else:
            while t < m:
                self._reduce_token(out, ids, local, t, lane)
                t += G * self.WARPS

    @cute.jit
    def _combine_lamport(
        self, out, ids, m, acc, rank, G, local, lids, pb, es, total, lo_e
    ):
        """Store every row with a local expert into its home rank's landing
        row, then reduce this rank's tokens as their rows land. With
        `lamport_rows`, `lids` is the Lamport dispatch's landing set."""
        sl, cap = self.sl, self.cap
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        nchunk = self.CHUNKS // 32
        j = bidx * self.WARPS + warp
        while j < total:
            si, t = src_of(j, es)
            s = (rank + 1 + si) % self.geo.num_ranks
            tok = Int64(s * cap + t)
            row = tok
            ids_row = lids
            if cutlass.const_expr(self.lamport_rows):
                row = Int64(s * self.lamport_rows + t)
                ids_row = lids + sl.lids
            raw = Int32(NO_EXPERT)
            if lane < SLOTS:
                raw = ptx.ld_b32(ids_row + (row * SLOTS + lane) * 4)
            hit = local_of(raw, lo_e, self.geo.local_experts) >= 0
            if cute.arch.vote_any_sync(hit):
                src = acc + tok * ROW_BYTES
                vals = [
                    ptx_mem.ld_global_v4(src + (lane + 32 * c) * 16)
                    for c in range(nchunk)
                ]
                z = Int32(0)
                for c in cutlass.range_constexpr(nchunk):
                    ptx_mem.st_global_v4(src + (lane + 32 * c) * 16, z, z, z, z)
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
                if cutlass.const_expr(self.lamport_rows):
                    self._rearm_landing(lids, row, lane, hit)
            if cutlass.const_expr(self.lamport_rows):
                if lane < SLOTS:
                    ptx.st_relaxed_sys(
                        ids_row + (row * SLOTS + lane) * 4, DISPATCH_SENTINEL
                    )
            j += G * self.WARPS
        # keep the signalled combines' monotonic counters in step
        if bidx == 0:
            for d in cutlass.range_constexpr(self.geo.num_ranks):
                if tidx == d:
                    cute.arch.red(
                        ptx.gptr(pb[d] + sl.comb_cnt + rank * 4),
                        1,
                        op="add",
                        dtype="u32",
                        sem="relaxed",
                        scope="sys",
                    )
        t = bidx * self.WARPS + warp
        if cutlass.const_expr(self.reduce_split):
            while t < 2 * m:
                self._reduce_lamport(out, ids, local, t // 2, lane, t % 2, 1)
                t += G * self.WARPS
        else:
            while t < m:
                self._reduce_lamport(out, ids, local, t, lane)
                t += G * self.WARPS

    @cute.jit
    def _rearm_landing(self, base, row, lane, hit):
        """Re-arm what the Lamport dispatch stored for this rank's experts
        into landing row `row` of the set at `base`: the NVFP4 row, its scales
        and the router weights of the slots that `hit` them."""
        sl = self.sl
        x = base + sl.lx + row * X_BYTES
        for c in cutlass.range_constexpr((X_BYTES // 16 + 31) // 32):
            k = lane + 32 * c
            ptx.st_volatile_v4_pred(
                x + k * 16, Int32(k < X_BYTES // 16), DISPATCH_SENTINEL
            )
        ptx.st_volatile_v4_pred(
            base + sl.lsf + row * SF_BYTES + lane * 16,
            Int32(lane < SF_BYTES // 16),
            DISPATCH_SENTINEL,
        )
        if hit:
            ptx.st_relaxed_sys(
                base + sl.lw + (row * SLOTS + lane) * 4, DISPATCH_SENTINEL
            )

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
                        lo, hi = cvt.bf16x2_to_fp32x2(Uint32(v[h]))
                        acc8[2 * h] = acc8[2 * h] + lo
                        acc8[2 * h + 1] = acc8[2 * h + 1] + hi
                _store_bf16x8(out + Int64(t) * ROW_BYTES + (lane + 32 * c) * 16, acc8)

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
                loaded.append(
                    [ptx_mem.ld_global_v4(row + (lane + 32 * c) * 16) for c in cs]
                )
            keep = [Int32(0) - ((mask >> q) & 1) for q in range(self.geo.num_ranks)]
            for ci, c in enumerate(cs):
                acc8 = [Float32(0.0)] * 8
                for q in cutlass.range_constexpr(self.geo.num_ranks):
                    v = [x & keep[q] for x in loaded[q][ci]]
                    for h in cutlass.range_constexpr(4):
                        lo, hi = cvt.bf16x2_to_fp32x2(Uint32(v[h]))
                        acc8[2 * h] = acc8[2 * h] + lo
                        acc8[2 * h + 1] = acc8[2 * h + 1] + hi
                _store_bf16x8(out + Int64(t) * ROW_BYTES + (lane + 32 * c) * 16, acc8)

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
        hit = local_of(raw, lo_e, self.geo.local_experts) >= 0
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
            vals = [
                ptx_mem.ld_global_v4(src + (lane + 32 * c) * 16) for c in range(nchunk)
            ]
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
            cute.arch.cp_async_bulk_wait_group(lag)
            cute.arch.fence_proxy("async")
            ctr = lws + ll.chunk_cnt + cw * LINE
            old = cute.arch.atomic_add(ptx.gptr(ctr), nu, sem="acq_rel", scope="gpu")
            if old + nu == units:
                ptx.st_b32(ctr, 0)
                cute.arch.fence_acq_rel_sys()
                for d in cutlass.range_constexpr(self.geo.num_ranks):
                    ptx.st_relaxed_sys(
                        pb[d] + sl.chunk_flag + (cw * self.geo.num_ranks + rank) * 4,
                        ep + 1,
                    )
                old = cute.arch.atomic_add(
                    ptx.gptr(lws + ll.chunks_done), 1, sem="acq_rel", scope="gpu"
                )
                if old == self.num_chunks - 1:
                    ptx.st_b32(lws + ll.chunks_done, 0)
                    cute.arch.fence_acq_rel_sys()
                    for d in cutlass.range_constexpr(self.geo.num_ranks):
                        cute.arch.red(
                            ptx.gptr(pb[d] + sl.comb_cnt + rank * 4),
                            1,
                            op="add",
                            dtype="u32",
                            sem="relaxed",
                            scope="sys",
                        )
        cute.arch.sync_warp()

    @cute.jit
    def _wait_chunk(self, local, c, target, lane):
        """Lane q < num_ranks waits for chunk c from source q.

        A source running the flat combine only bumps `comb_cnt` after all
        its rows, which also releases every chunk.
        """
        if lane < self.geo.num_ranks:
            wait_flag(
                local + self.sl.chunk_flag + (c * self.geo.num_ranks + lane) * 4,
                target,
                local + self.sl.comb_cnt + lane * 4,
            )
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
        if warp < self.WARPS - self.reduce_warps:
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
                ms = pick(mr, s)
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
        ru = self.REDUCE_UNIT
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
def _claim(cursor, n, lane):
    """Lane 0 takes `n` items from an atomic cursor; broadcast the start."""
    v = Int32(0)
    if lane == 0:
        v = cute.arch.atomic_add(ptx.gptr(cursor), n, sem="relaxed", scope="gpu")
    return cute.arch.shuffle_sync(v, 0)


@cute.jit
def _store_bf16x8(addr, vals):
    """The eight floats `vals` as bf16 into the 16 B at `addr`."""
    ptx_mem.st_global_v4(
        addr, *[cvt.fp32x2_to_bf16x2(vals[2 * i], vals[2 * i + 1]) for i in range(4)]
    )
