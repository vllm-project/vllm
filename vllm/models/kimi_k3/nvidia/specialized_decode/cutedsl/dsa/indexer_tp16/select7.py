# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""IndexerLocalTopk with the exchange (DCP), one 512-thread CTA per row guided by the
scorer's group maxima: the
same B' rows (the same keys in the same slots, bit for bit) pushed to every rank's
TopkExchange slot as
IndexerLocalTopk.push does.

The row's logits are copied into shared memory right after the PDL wait (bulk copies
issued by one thread) while
the lower bound `low` is computed from the group maxima; the qualifying groups and the
listed candidates are then
read from shared memory."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from vllm.cute_utils import recast_val
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    asm,
    shared_address,
    smem_words,
)

from .indexer import (
    bulk_g2s,
    ldg_v4_if,
    load_u16,
    low_digit,
    order16,
    shared_add,
    warp_inclusive,
)
from .select2 import pair_keys, shared_max, window_bin
from .topk_exchange import ll_push, mbar_try_wait, redux_u32

T = 512  # threads
W = T // 32  # warps
WINDOW = 256
BINS = 2048
GROUP = 32  # keys per group maximum (the scorer's)
GPT = 4  # group maxima per thread: up to T * GPT = 2048 groups (65536 keys)
LIST = 4096  # candidates listed (more: the whole row from the logits)
STAGED = 200  # staged words: n = 192 keys, n / 32 = 6 bit planes, padded
# info words (topdown writes slot and slot + 1)
GMAX, F1, LOW = 0, 2, 6
SC_G, SC_C, SC_S, SC_SLOW, SC_T1, SC_T2, SC_T3 = range(7)
SCANS = 7


@asm(Uint32)
def ldg_u32_if(pointer, when):
    """4 bytes at `pointer` when `when` != 0, else 0 (.cg: written by the previous
    kernel)."""
    code = "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; @p ld.global.cg.u32 $0, [$1]; }"
    return code, "=r,l,r", (pointer, Int32(when))


CHUNK = 16384  # bytes per bulk copy of the row


@cute.jit
def wait_row(bar):
    while mbar_try_wait(bar, 0) == Uint32(0):
        pass


@asm(Uint32, pure=True)
def find_low_bit(x):
    """The index of the lowest set bit of `x` (!= 0)."""
    return (
        "{ .reg .b32 r; brev.b32 r, $1; bfind.shiftamt.u32 $0, r; }",
        "=r,r",
        (Uint32(x),),
    )


@cute.jit
def warp_window(counts, need, lane):
    """One warp over 256 top-down bins (bin 0 the highest): lane l sums bins 8 l .. 8 l
    + 7; (found, the bin
    where the counts summed from bin 0 reach `need`, the count before it).
    (select2.LocalSelect.warp_window)"""
    first = Int32(8) * lane
    ca = smem_words(counts.iterator + first)
    cb = smem_words(counts.iterator + (first + Int32(4)))
    c8 = (ca[0], ca[1], ca[2], ca[3], cb[0], cb[1], cb[2], cb[3])
    s8 = (ca[0] + ca[1]) + (ca[2] + ca[3]) + ((cb[0] + cb[1]) + (cb[2] + cb[3]))
    incl = warp_inclusive(s8, lane)
    run = incl - s8
    hits = recast_val(
        cute.arch.vote_ballot_sync(run < need and run + s8 >= need), Uint32
    )
    found = Int32(0)
    fb = Int32(0)
    fa = Uint32(0)
    if hits != Uint32(0):
        hl = recast_val(cute.arch.popc((hits & (Uint32(0) - hits)) - Uint32(1)), Int32)
        got = Int32(0)
        for qq in cutlass.range_constexpr(8):
            if got == Int32(0) and run + c8[qq] >= need:
                fb = first + Int32(qq)
                fa = run
                got = Int32(1)
            run += c8[qq]
        fb = cute.arch.shuffle_sync(fb, hl)
        fa = cute.arch.shuffle_sync(fa, hl)
        found = Int32(1)
    return found, fb, fa


@cute.jit
def block_excl(value: Uint32, scan, which: cutlass.Constexpr[int], warp, lane):
    """(exclusive prefix over the CTA's threads in order, total); one barrier (each
    `which` used once)."""
    inclusive = warp_inclusive(value, lane)
    if lane == 31:
        scan[which * W + warp] = inclusive
    cute.arch.sync_threads()
    x = Uint32(0)
    if lane < W:
        x = scan[which * W + lane]
    before = Uint32(0)
    if lane < warp:
        before = x
    return (
        cute.arch.warp_redux_sync(before, "add") + inclusive - value,
        cute.arch.warp_redux_sync(x, "add"),
    )


@cute.jit
def topdown(
    counts,
    need,
    info,
    slot: cutlass.Constexpr[int],
    scan,
    which: cutlass.Constexpr[int],
    tid,
    warp,
    lane,
):
    """Over BINS bins: info[slot] = the bin where the counts summed from the top bin
    down reach `need`,
    info[slot + 1] = the count above it (unchanged when they never do); synchronized
    after."""
    per = BINS // T
    top = Int32(BINS - 1) - Int32(per) * tid
    mine = Uint32(0)
    for i in cutlass.range_constexpr(per):
        mine += counts[top - i]
    prior, _total = block_excl(mine, scan, which, warp, lane)
    if prior < need and prior + mine >= need:
        running = prior
        found = Int32(0)
        for i in cutlass.range_constexpr(per):
            count = counts[top - i]
            if found == 0 and running + count >= need:
                info[slot] = top - i
                info[slot + 1] = Int32(running)
                found = Int32(1)
            running += count
    cute.arch.sync_threads()


class LocalSelect7:
    """`rows` rows of `pitch` BF16 logits (the scorer's DeepGEMM layout) and their group
    maxima (`gmax`, uint16
    [rows, pitch / 32]), their local top-`n` -> every rank's exchange slot
    (`exchange` ranks)."""

    def __init__(self, rows: int, n: int, pitch: int, exchange: int):
        assert pitch <= GPT * T * GROUP and pitch % GROUP == 0 and pitch <= 65536
        assert n % 32 == 0 and n <= T and n + n // 32 <= STAGED
        self.rows, self.n, self.pitch, self.exchange = rows, n, pitch, exchange
        self.words = n + n // 32
        self.pairs = (self.words + 1) // 2

    @cute.jit
    def __call__(self, logits, gmax, row_ends, peers, epoch, xrank, xrows, s):
        self.kernel(logits, gmax, row_ends, peers, epoch, xrank, xrows).launch(
            grid=(self.rows, 1, 1),
            block=(T, 1, 1),
            stream=s,
            use_pdl=True,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(self, logits, gmax, row_ends, peers, epoch, xrank, xrows):
        N = self.n
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        smem = cutlass.utils.SmemAllocator()
        # the row's logits (BF16 pairs)
        stg = smem.allocate_tensor(Uint32, cute.make_layout(self.pitch // 2), 128)
        lst = smem.allocate_tensor(Uint32, cute.make_layout(LIST), 16)
        # the qualifying groups, in order
        gl = smem.allocate_tensor(Uint32, cute.make_layout(T), 16)
        hist = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        tmh = smem.allocate_tensor(Uint32, cute.make_layout(WINDOW), 16)
        win = smem.allocate_tensor(Uint32, cute.make_layout(WINDOW), 16)
        low32 = smem.allocate_tensor(Uint32, cute.make_layout(32), 16)
        scan = smem.allocate_tensor(Uint32, cute.make_layout(SCANS * W), 16)
        info = smem.allocate_tensor(Int32, cute.make_layout(16), 16)
        staged = smem.allocate_tensor(Uint32, cute.make_layout(STAGED), 16)
        # the row's bulk copies
        mbar = smem.allocate_tensor(Int64, cute.make_layout(1), 8)
        if tid == 0:
            cute.arch.mbarrier_init(mbar.iterator, 1)
            cute.arch.mbarrier_init_fence()
        for b in cutlass.range_constexpr(BINS // T):
            hist[b * T + tid] = Uint32(0)
        if tid < WINDOW:
            tmh[tid] = Uint32(0)
            win[tid] = Uint32(0)
        if tid < 32:
            low32[tid] = Uint32(0)
        if tid < 16:
            info[tid] = Int32(0)
        if tid < STAGED:
            staged[tid] = Uint32(0)
        length = row_ends[row]
        address = logits.iterator.toint() + Int64(row) * Int64(self.pitch * 2)
        gaddress = gmax.iterator.toint() + Int64(row) * Int64(self.pitch // GROUP * 2)
        # The push's destinations and the call's epoch (static during the step): loaded
        # before the PDL wait.
        pairs = self.pairs
        pushes = (self.exchange * pairs + T - 1) // T
        dsts = []
        for it in cutlass.range_constexpr(pushes):
            i = tid + Int32(it * T)
            dst_p = Int64(0)
            if i < Int32(self.exchange * pairs):
                dst_p = peers[i // pairs]
            dsts.append(dst_p)
        ep = epoch[row] + Int32(1)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if length <= N:
            # Every key, in key order (zero words past the count).
            if tid < length:
                key = order16(load_u16(address + Int64(tid) * 2))
                staged[tid] = (key << Uint32(16)) | (
                    Uint32(0xFFFF) - Uint32(tid & 0xFFFF)
                )
        else:
            sm = stg, lst, gl, hist, tmh, win, low32, scan, info, staged
            self.select(address, gaddress, length, tid, warp, lane, sm, mbar)
        cute.arch.sync_threads()
        # The push (IndexerLocalTopk.push): pair c of destination p, i = p * pairs + c.
        tag = Uint32(ep)
        part = Int64(ep & Int32(1))
        slot_x = (part * Int64(self.exchange) + Int64(xrank)) * Int64(xrows)
        for it in cutlass.range_constexpr(pushes):
            i = tid + Int32(it * T)
            if i < Int32(self.exchange * pairs):
                p = i // pairs
                c = i - p * pairs
                w0 = staged[2 * c]
                w1 = staged[2 * c + 1]
                dst = dsts[it] + ((slot_x + Int64(row)) * Int64(pairs) + Int64(c)) * 16
                ll_push(dst, w0, w1, tag)

    @cute.jit
    def select(self, address, gaddress, length, tid, warp, lane, sm, mbar):
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        groups = (length + Int32(GROUP - 1)) // Int32(GROUP)
        # 1: thread t's group maxima (groups 4 t .. 4 t + 3), the largest, the distance
        # histogram, the bound.
        g0 = tid * Int32(GPT)
        wa = ldg_u32_if(gaddress + Int64(g0) * 2, Int32(g0 < groups))
        wb = ldg_u32_if(gaddress + Int64(g0 + 2) * 2, Int32(g0 + 2 < groups))
        # The row's logits into shared memory: one thread's bulk copies (CHUNK bytes
        # each) on one mbarrier, after
        # the maxima's loads; waited for before the groups' reads.
        bar = shared_address(mbar.iterator)
        if tid == 0:
            nbytes = ((length + Int32(7)) // Int32(8)) * Int32(16)
            cute.arch.mbarrier_arrive_and_expect_tx(mbar.iterator, nbytes)
            sbase = shared_address(stg.iterator)
            for off in cutlass.range(0, nbytes, CHUNK, unroll=1):
                bulk_g2s(
                    sbase + Uint32(off),
                    address + Int64(off),
                    bar,
                    cutlass.min(Int32(CHUNK), nbytes - off),
                )
        gv = []
        for j in cutlass.range_constexpr(GPT):
            w = wa if j < 2 else wb
            g = (w >> Uint32(16 * (j % 2))) & Uint32(0xFFFF)
            gk = Uint32(0)
            if g0 + Int32(j) < groups:
                gk = g
            gv.append(gk)
        tmax = cutlass.max(cutlass.max(gv[0], gv[1]), cutlass.max(gv[2], gv[3]))
        wmax = redux_u32(tmax, "max")
        if lane == 0:
            shared_max(info.iterator + GMAX, wmax)
        cute.arch.sync_threads()
        gm = Uint32(info[GMAX])
        for j in cutlass.range_constexpr(GPT):
            if gv[j] != Uint32(0) and gm - gv[j] < Uint32(WINDOW - 1):
                shared_add(tmh.iterator + (gm - gv[j]), 1)
        cute.arch.sync_threads()
        found, b, _a = warp_window(tmh, Uint32(N), lane)  # every warp (no barrier)
        low = Uint32(1)  # fewer than n groups: every key
        if groups >= Int32(N):
            low = Uint32(0)
            if found != Int32(0) and b < Int32(WINDOW - 1):
                low = gm - Uint32(b)
        if low == Uint32(0):
            # The n-th group maximum lies past the window: the 11-bit digits of the
            # maxima (a coarser bound).
            for j in cutlass.range_constexpr(GPT):
                if gv[j] != Uint32(0):
                    shared_add(hist.iterator + (gv[j] >> Uint32(5)), 1)
            cute.arch.sync_threads()
            topdown(hist, Uint32(N), info, LOW, scan, SC_T1, tid, warp, lane)
            low = cutlass.max(Uint32(info[LOW]) << Uint32(5), Uint32(1))
            for bb in cutlass.range_constexpr(BINS // T):
                hist[bb * T + tid] = Uint32(0)
            cute.arch.sync_threads()
        # 2: the qualifying groups (maxima >= low), compacted in order.
        qc = Uint32(0)
        for j in cutlass.range_constexpr(GPT):
            if gv[j] >= low:
                qc += Uint32(1)
        gfirst, qn = block_excl(qc, scan, SC_G, warp, lane)
        if qn > Uint32(T):
            wait_row(bar)  # (no bulk copy outstanding at exit)
            self.slow(address, length, tid, warp, lane, sm)
        else:
            gs = gfirst
            for j in cutlass.range_constexpr(GPT):
                if gv[j] >= low:
                    gl[Int32(gs)] = Uint32(g0 + Int32(j))
                    gs += Uint32(1)
            cute.arch.sync_threads()
            # (every thread: the mbarrier's completion makes the copies visible)
            wait_row(bar)
            # Thread i < qn: qualifying group gl[i]: its 64 bytes (from the row in
            # shared memory), its keys >= low.
            mine = Uint32(tid) < qn
            gi = Int32(0)
            if mine:
                gi = Int32(gl[tid])
            mask = Uint32(0)
            if mine:  # (threads < qn: whole warps but the last skip)
                for i in cutlass.range_constexpr(4):
                    vw = smem_words(stg.iterator + (gi * Int32(16) + Int32(4 * i)))
                    for q in cutlass.range_constexpr(4):
                        kw = pair_keys(
                            vw[q], gi * Int32(GROUP) + Int32(8 * i + 2 * q), length
                        )
                        lo = kw & Uint32(0xFFFF)
                        hi = kw >> Uint32(16)
                        # (branch-free: 1 when the key >= low; keys < 65536, low >= 1)
                        mask = mask | (
                            ((lo + Uint32(0x10000) - low) >> Uint32(16))
                            << Uint32(8 * i + 2 * q)
                        )
                        mask = mask | (
                            ((hi + Uint32(0x10000) - low) >> Uint32(16))
                            << Uint32(8 * i + 2 * q + 1)
                        )
            c = Uint32(cute.arch.popc(mask))
            first, total = block_excl(c, scan, SC_C, warp, lane)
            if total > Uint32(LIST):
                self.slow(address, length, tid, warp, lane, sm)
            else:
                # Each candidate in key order (its bit, its key from the stash) + its
                # window count.
                slot = first
                m = mask
                while m != Uint32(0):
                    bit = find_low_bit(m)
                    m = m & (m - Uint32(1))
                    raw = stg[gi * Int32(16) + Int32(bit >> Uint32(1))]
                    k = order16(
                        (raw >> ((bit & Uint32(1)) * Uint32(16))) & Uint32(0xFFFF)
                    )
                    index = gi * Int32(GROUP) + Int32(bit)
                    lst[Int32(slot)] = (Uint32(index) << Uint32(16)) | k
                    shared_add(win.iterator + window_bin(k, low), 1)
                    slot += Uint32(1)
                cute.arch.sync_threads()
                self.final(total, low, tid, warp, lane, sm)

    @cute.jit
    def final(self, total, low, tid, warp, lane, sm):
        """The threshold and the slots from the `total` listed candidates (key order)."""
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        found, b, fa = warp_window(win, Uint32(N), lane)  # every warp
        v = Uint32(0)
        above = Uint32(0)
        if found != Int32(0) and b > Int32(0):
            v = low + Uint32(WINDOW - 1 - b)
            above = fa
        else:
            # The threshold among the open bin's candidates: the 11-bit + 5-bit digits
            # of every candidate.
            for e in cutlass.range(tid, Int32(total), T, unroll=1):
                k = lst[e] & Uint32(0xFFFF)
                shared_add(hist.iterator + (k >> Uint32(5)), 1)
            cute.arch.sync_threads()
            topdown(hist, Uint32(N), info, F1, scan, SC_T2, tid, warp, lane)
            b1 = Uint32(info[F1])
            above1 = Uint32(info[F1 + 1])
            for e in cutlass.range(tid, Int32(total), T, unroll=1):
                k = lst[e] & Uint32(0xFFFF)
                if (k >> Uint32(5)) == b1:
                    shared_add(low32.iterator + (k & Uint32(31)), 1)
            cute.arch.sync_threads()
            # every warp
            digit, above2 = low_digit(low32[lane], Uint32(N) - above1, lane)
            v = (b1 << Uint32(5)) | digit
            above = above1 + above2
        need_t = Uint32(N) - above
        # The slots: the candidates above v in key order, then the ties at v (the lowest
        # indices first). Thread t:
        # the contiguous entries [t per, (t + 1) per).
        per = (total + Uint32(T - 1)) // Uint32(T)
        e0 = cutlass.min(Uint32(tid) * per, total)
        e1 = cutlass.min(e0 + per, total)
        a = Uint32(0)
        t = Uint32(0)
        for e in cutlass.range(Int32(e0), Int32(e1), unroll=1):
            k = lst[e] & Uint32(0xFFFF)
            if k > v:
                a += Uint32(1)
            if k == v:
                t += Uint32(1)
        prior, _t = block_excl((a << Uint32(16)) | t, scan, SC_S, warp, lane)
        pa = prior >> Uint32(16)
        pt = prior & Uint32(0xFFFF)
        for e in cutlass.range(Int32(e0), Int32(e1), unroll=1):
            entry = lst[e]
            k = entry & Uint32(0xFFFF)
            word = (k << Uint32(16)) | (Uint32(0xFFFF) - (entry >> Uint32(16)))
            if k > v:
                staged[Int32(pa)] = word
                pa += Uint32(1)
            if k == v:
                if pt < need_t:
                    staged[Int32(above + pt)] = word
                pt += Uint32(1)

    @cute.jit
    def slow(self, address, length, tid, warp, lane, sm):
        """The whole row from the logits: the 11-bit + 5-bit digits of the n-th key,
        then the slots in key order
        (thread t: a contiguous range of vectors)."""
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        vectors = (length + 7) // 8
        for bb in cutlass.range_constexpr(BINS // T):
            hist[bb * T + tid] = Uint32(0)
        if tid < 32:
            low32[tid] = Uint32(0)
        cute.arch.sync_threads()
        for vi in cutlass.range(tid, vectors, T, unroll=1):
            words = ldg_v4_if(address + Int64(vi) * 16, Int32(1))
            for q in cutlass.range_constexpr(4):
                kw = pair_keys(words[q], vi * Int32(8) + Int32(2 * q), length)
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    if k != Uint32(0):
                        shared_add(hist.iterator + (k >> Uint32(5)), 1)
        cute.arch.sync_threads()
        topdown(hist, Uint32(N), info, F1, scan, SC_T3, tid, warp, lane)
        b1 = Uint32(info[F1])
        above1 = Uint32(info[F1 + 1])
        for vi in cutlass.range(tid, vectors, T, unroll=1):
            words = ldg_v4_if(address + Int64(vi) * 16, Int32(1))
            for q in cutlass.range_constexpr(4):
                kw = pair_keys(words[q], vi * Int32(8) + Int32(2 * q), length)
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    if k != Uint32(0) and (k >> Uint32(5)) == b1:
                        shared_add(low32.iterator + (k & Uint32(31)), 1)
        cute.arch.sync_threads()
        digit, above2 = low_digit(low32[lane], Uint32(N) - above1, lane)  # every warp
        v = (b1 << Uint32(5)) | digit
        above = above1 + above2
        need_t = Uint32(N) - above
        per = (vectors + Int32(T - 1)) // Int32(T)
        u0 = cutlass.min(tid * per, vectors)
        u1 = cutlass.min(u0 + per, vectors)
        a = Uint32(0)
        t = Uint32(0)
        for vi in cutlass.range(u0, u1, unroll=1):
            words = ldg_v4_if(address + Int64(vi) * 16, Int32(1))
            for q in cutlass.range_constexpr(4):
                kw = pair_keys(words[q], vi * Int32(8) + Int32(2 * q), length)
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    if k > v:
                        a += Uint32(1)
                    if k == v:
                        t += Uint32(1)
        prior, _total = block_excl((a << Uint32(20)) | t, scan, SC_SLOW, warp, lane)
        pa = prior >> Uint32(20)
        pt = prior & Uint32(0xFFFFF)
        for vi in cutlass.range(u0, u1, unroll=1):
            words = ldg_v4_if(address + Int64(vi) * 16, Int32(1))
            for q in cutlass.range_constexpr(4):
                kw = pair_keys(words[q], vi * Int32(8) + Int32(2 * q), length)
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    index = vi * Int32(8) + Int32(2 * q + h)
                    word = (k << Uint32(16)) | (Uint32(0xFFFF) - Uint32(index))
                    if k > v:
                        staged[Int32(pa)] = word
                        pa += Uint32(1)
                    if k == v:
                        if pt < need_t:
                            staged[Int32(above + pt)] = word
                        pt += Uint32(1)
