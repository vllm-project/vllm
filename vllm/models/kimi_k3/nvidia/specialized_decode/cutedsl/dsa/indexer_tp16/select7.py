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

import os

import cutlass
import cutlass.cute as cute
import vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.watchdog as wd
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
GMAX, F1, LOW, GMIN = 0, 2, 6, 8
SC_G, SC_C, SC_S, SC_SLOW, SC_T1, SC_T2, SC_T3 = range(7)
SCANS = 7
# Rows with fewer than n group maxima (< n * 32 keys, e.g. ~6K local keys: ~98K context at DCP16) give no bound:
# every key is a candidate, and the stock path walks them in the list (<= LIST) or re-reads the row from global
# four times (the slow path). With S7_SHORT the row in shared memory (bulk-copied anyway) feeds the same slow
# algorithm: the same keys in the same slots, bit for bit (k31-gb300 DSA-2). Read at import.
S7_SHORT = os.environ.get("K31DSA_S7_SHORT", "1") == "1"
# DSA-IDXL-1 (12-12): warp-aggregated shared histograms (match.any.sync: one red.shared.add of popc per distinct bin per warp)
# for the candidate window counts and the open-bin digit counts, out of the serial per-group listing loop. Real rows pile up to
# 700 candidates on one window bin (bin 0 = low + 255 and above), which serialized the per-candidate atomics. Same counts -> same threshold and slots: bitwise the same B' rows. Default for LocalSelect7(agg=None).
S7_AGG = os.environ.get("K31DSA_S7AGG", "0") == "1"
# DSA-IDXL-2 (12-12): SEL-R (form 2), the exact select rewrite: the bound is the n-th largest
# group maximum by a 2-pass 8-bit radix (no window, no coarse fallback); the candidates are listed by a store-only per-group
# index scatter, then keyed and histogrammed with all threads (balanced); the threshold v (the n-th largest key) is a 2-pass
# 8-bit radix over the candidates; rows with < n groups (78K) run the same radix over the row in shared memory. Every
# histogram is warp-aggregated (match.any). Same v and the same slots: bitwise the same B' rows as form 0. Default off.
# DSA-IDXL-3 12-12: form 2 (SEL-R, exact) is the default on dev (in-step dev A-B-A cap2 -0.024 ms/step, 0 at 78K/d74);
# K31DSA_S7FORM=0 restores the previous served form.
S7_FORM = int(os.environ.get("K31DSA_S7FORM", "2"))
# SEL-R histogram adds: 0 = plain red.shared.add per key, 1 = match.any-aggregated (agg_add). (agg_add measured
# slower in A/B on real rows.)
S7_RAGG = int(os.environ.get("K31DSA_S7RAGG", "0"))
# SEL-R bound: 0 = 2-pass 8-bit radix over the maxima (exact n-th maximum), 1 = form 0's distance window (one pass; coarse
# 11-bit fallback when the n-th maximum lies past the window). Either bound is <= the n-th largest key: same v, same slots.
S7_RBOUND = int(os.environ.get("K31DSA_S7RBOUND", "2"))
# SEL-R v2 (12-12 14:0x): the 8-bit high digit of a BF16 order key is ~the exponent, so real candidates pile into 1-2 bins and
# the shared atomics serialize. rbound 2 / rthr 1 / rshort 1 bin by distance from the largest value with an adaptive shift
# s = max(0, bitlen(range) - 8) (256 bins spanning the actual range; a second pass over the s low bits only when s > 0).
# rlist 1: balanced listing (each candidate slot finds its owner group by a 9-step binary search over the prefix, its bit by
# fns), fused with the keying and the threshold's first pass.
# Debug only: which stamp group fires (0 = the phase stamps, 1 = the threshold/stage split). Ordering diagnostics, never priced.
S7_DSTAMP = int(os.environ.get("K31DSA_S7DSTAMP", "0"))
# SEL-R window search by warp 0 only (1) or by every warp (0). One warp + one
# barrier measured faster in A/B.
S7_RWIN = int(os.environ.get("K31DSA_S7RWIN", "1"))
S7_RHALF = int(os.environ.get("K31DSA_S7RHALF", "1"))  # SEL-R: 2 listing units per qualifying group when qn <= T / 2
# SEL-R own-group layout (1): when the row has <= T groups (pitch / 32 <= T), thread t loads group t's maximum and lists group t
# itself: no qualifying-group compaction (one block scan + one barrier fewer); units are in group order.
S7_ROWN = int(os.environ.get("K31DSA_S7ROWN", "1"))
S7_RTHR = int(os.environ.get("K31DSA_S7RTHR", "2"))
S7_RLIST = int(os.environ.get("K31DSA_S7RLIST", "1"))
S7_RSHORT = int(os.environ.get("K31DSA_S7RSHORT", "2"))


def knob_key():
    """Every compile-time knob of LocalSelect7 (the adapter's compile-memo key)."""
    return (S7_AGG, S7_FORM, S7_RAGG, S7_RBOUND, S7_RTHR, S7_RLIST, S7_RSHORT, S7_RWIN, S7_RHALF, S7_ROWN, S7_DSTAMP, S7_SHORT)


# Debug only (0 = off): device address of int64 [rows, 8] %clock64 stamps by thread 0 (k31-gb300 DSA harness).
S7_STAMP = int(os.environ.get("K31DSA_S7STAMP", "0"))


@asm(Uint32)
def ldg_u32_if(pointer, when):
    """4 bytes at `pointer` when `when` != 0, else 0 (.cg: written by the previous
    kernel)."""
    code = "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; @p ld.global.cg.u32 $0, [$1]; }"
    return code, "=r,l,r", (pointer, Int32(when))


CHUNK = 16384  # bytes per bulk copy of the row
QCOARSE = 256  # SEL-R rbound 3: the most qualifying groups the one-pass (coarse) bound may leave


@asm(Int64)
def clock64():
    return "mov.u64 $0, %clock64;", "=l", ()


@asm()
def st_u64(pointer, value):
    return "st.global.u64 [$0], $1;", "l,l,~{memory}", (Int64(pointer), Int64(value))


@cute.jit
def s7_stamp(row, tid, k: cutlass.Constexpr[int]):
    if cutlass.const_expr(S7_STAMP != 0):
        if tid == Int32(0):
            st_u64(Int64(S7_STAMP) + (Int64(row) * Int64(8) + Int64(k)) * Int64(8), clock64())


@cute.jit
def wait_row(bar):
    wd_t90 = wd.start()
    while mbar_try_wait(bar, 0) == Uint32(0):
        pass
        wd.check(wd_t90, "dsa.select7.wait_row", address=wd.addr(bar))
    wd.passed("dsa.select7.wait_row")


@asm(Uint32, pure=True)
def find_low_bit(x):
    """The index of the lowest set bit of `x` (!= 0)."""
    return (
        "{ .reg .b32 r; brev.b32 r, $1; bfind.shiftamt.u32 $0, r; }",
        "=r,r",
        (Uint32(x),),
    )


@asm(Uint32, pure=True)
def fns(mask, n):
    """The position of the n-th (1-based) set bit of `mask` from bit 0."""
    return "fns.b32 $0, $1, 0, $2;", "=r,r,r", (Uint32(mask), Int32(n))


@asm()
def shared_min(pointer, value):
    return "red.shared.min.u32 [$0], $1;", "r,r,~{memory}", (pointer, Uint32(value))


@asm(Uint32, pure=True)
def bitlen(x):
    """Bits needed for `x` (0 for 0)."""
    return "{ .reg .b32 r; bfind.u32 r, $1; add.u32 $0, r, 1; }", "=r,r", (Uint32(x),)


@asm(Uint32)
def match_any(x):
    """The lanes of the (converged, full) warp holding the same `x`."""
    return "match.any.sync.b32 $0, $1, 0xffffffff;", "=r,r", (Uint32(x),)


@cute.jit
def agg_add(base, b, valid, lane):
    """+1 to shared bin `b` of `base` for every lane with `valid`, aggregated per distinct bin (whole warp, converged)."""
    cute.arch.sync_warp()
    key = Uint32(0xFFFFFFFF)
    if valid:
        key = b
    peers = match_any(key)
    lower = peers & ((Uint32(1) << Uint32(lane)) - Uint32(1))
    if valid:
        if lower == Uint32(0):
            shared_add(base + b, Uint32(cute.arch.popc(peers)))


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

    def __init__(self, rows: int, n: int, pitch: int, exchange: int, agg=None, form=None, ragg=None, rbound=None, rthr=None,
                 rlist=None, rshort=None):
        # (kernel-object fields, not trace-time globals: the compile memo keys on them)
        self.agg = S7_AGG if agg is None else bool(agg)
        self.form = S7_FORM if form is None else int(form)
        assert self.form in (0, 2)
        self.ragg = S7_RAGG if ragg is None else int(ragg)
        self.rbound = S7_RBOUND if rbound is None else int(rbound)
        self.rthr = S7_RTHR if rthr is None else int(rthr)
        self.rlist = S7_RLIST if rlist is None else int(rlist)
        self.rshort = S7_RSHORT if rshort is None else int(rshort)
        self.dstamp = S7_DSTAMP
        self.rwin = S7_RWIN
        self.rhalf = S7_RHALF
        self.rown = S7_ROWN if pitch // GROUP <= T else 0
        assert self.rlist == 0 or self.rbound != 0, "balanced listing bins from gm (rbound 1 or 2)"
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
        rx = None
        if cutlass.const_expr(self.form == 2):
            # SEL-R: each listing thread's exclusive candidate prefix and its mask
            rx = (smem.allocate_tensor(Uint32, cute.make_layout(T), 16), smem.allocate_tensor(Uint32, cute.make_layout(T), 16),
                  smem.allocate_tensor(Uint32, cute.make_layout(T), 16))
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
            if cutlass.const_expr(self.form == 2):
                if tid == GMIN:
                    info[tid] = Int32(-1)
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
        s7_stamp(row, tid, 0)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        s7_stamp(row, tid, 1)
        if length <= N:
            # Every key, in key order (zero words past the count).
            if tid < length:
                key = order16(load_u16(address + Int64(tid) * 2))
                staged[tid] = (key << Uint32(16)) | (
                    Uint32(0xFFFF) - Uint32(tid & 0xFFFF)
                )
        else:
            sm = stg, lst, gl, hist, tmh, win, low32, scan, info, staged
            self.select(address, gaddress, length, tid, warp, lane, sm, mbar, row, rx)
        cute.arch.sync_threads()
        s7_stamp(row, tid, 6)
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
        s7_stamp(row, tid, 7)

    @cute.jit
    def select(self, address, gaddress, length, tid, warp, lane, sm, mbar, row, rx):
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
        if cutlass.const_expr(self.form == 2 and self.rown == 1):
            if groups < Int32(N):
                wait_row(bar)
                s7_stamp(row, tid, 3)
                self.short_r(address, length, tid, warp, lane, sm, row)
            else:
                self.owned_r(address, gaddress, length, groups, bar, tid, warp, lane, sm, row, rx)
        elif cutlass.const_expr(self.form == 2):
            if groups < Int32(N):
                wait_row(bar)
                s7_stamp(row, tid, 3)
                self.short_r(address, length, tid, warp, lane, sm, row)
            else:
                self.bounded_r(address, length, groups, g0, wa, wb, bar, tid, warp, lane, sm, row, rx)
        elif cutlass.const_expr(S7_SHORT):
            if groups < Int32(N):
                # no bound from the maxima: the whole row, from shared memory
                wait_row(bar)
                s7_stamp(row, tid, 3)
                self.slow(address, length, tid, warp, lane, sm, True)
            else:
                self.bounded(address, length, groups, g0, wa, wb, bar, tid, warp, lane, sm, row)
        else:
            self.bounded(address, length, groups, g0, wa, wb, bar, tid, warp, lane, sm, row)

    @cute.jit
    def bounded(self, address, length, groups, g0, wa, wb, bar, tid, warp, lane, sm, row):
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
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
        s7_stamp(row, tid, 2)
        # 2: the qualifying groups (maxima >= low), compacted in order.
        qc = Uint32(0)
        for j in cutlass.range_constexpr(GPT):
            if gv[j] >= low:
                qc += Uint32(1)
        gfirst, qn = block_excl(qc, scan, SC_G, warp, lane)
        if qn > Uint32(T):
            wait_row(bar)  # (no bulk copy outstanding at exit)
            self.slow(address, length, tid, warp, lane, sm, S7_SHORT)
        else:
            gs = gfirst
            for j in cutlass.range_constexpr(GPT):
                if gv[j] >= low:
                    gl[Int32(gs)] = Uint32(g0 + Int32(j))
                    gs += Uint32(1)
            cute.arch.sync_threads()
            # (every thread: the mbarrier's completion makes the copies visible)
            wait_row(bar)
            s7_stamp(row, tid, 3)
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
                self.slow(address, length, tid, warp, lane, sm, S7_SHORT)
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
                    if cutlass.const_expr(not self.agg):
                        shared_add(win.iterator + window_bin(k, low), 1)
                    slot += Uint32(1)
                cute.arch.sync_threads()
                if cutlass.const_expr(self.agg):
                    for base in cutlass.range(0, Int32(total), T, unroll=1):
                        e = base + tid
                        ok = e < Int32(total)
                        kc = Uint32(0)
                        if ok:
                            kc = lst[e] & Uint32(0xFFFF)
                        agg_add(win.iterator, window_bin(kc, low), ok, lane)
                    cute.arch.sync_threads()
                s7_stamp(row, tid, 4)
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
            if cutlass.const_expr(self.agg):
                for base in cutlass.range(0, Int32(total), T, unroll=1):
                    e = base + tid
                    ok = e < Int32(total)
                    kc = Uint32(0)
                    if ok:
                        kc = lst[e] & Uint32(0xFFFF)
                    agg_add(hist.iterator, kc >> Uint32(5), ok, lane)
            else:
                for e in cutlass.range(tid, Int32(total), T, unroll=1):
                    k = lst[e] & Uint32(0xFFFF)
                    shared_add(hist.iterator + (k >> Uint32(5)), 1)
            cute.arch.sync_threads()
            topdown(hist, Uint32(N), info, F1, scan, SC_T2, tid, warp, lane)
            b1 = Uint32(info[F1])
            above1 = Uint32(info[F1 + 1])
            if cutlass.const_expr(self.agg):
                for base in cutlass.range(0, Int32(total), T, unroll=1):
                    e = base + tid
                    ok = e < Int32(total)
                    kc = Uint32(0)
                    if ok:
                        kc = lst[e] & Uint32(0xFFFF)
                    hit = Int32(0)
                    if ok:
                        if (kc >> Uint32(5)) == b1:
                            hit = Int32(1)
                    agg_add(low32.iterator, kc & Uint32(31), hit != Int32(0), lane)
            else:
                for e in cutlass.range(tid, Int32(total), T, unroll=1):
                    k = lst[e] & Uint32(0xFFFF)
                    if (k >> Uint32(5)) == b1:
                        shared_add(low32.iterator + (k & Uint32(31)), 1)
            cute.arch.sync_threads()
            # every warp
            digit, above2 = low_digit(low32[lane], Uint32(N) - above1, lane)
            v = (b1 << Uint32(5)) | digit
            above = above1 + above2
        self.stage(total, v, above, tid, warp, lane, sm)

    @cute.jit
    def stage(self, total, v, above, tid, warp, lane, sm, row=0):
        """The slots from the `total` listed candidates (key order) and the threshold v (`above` keys > v)."""
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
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
        self.st(row, tid, 5, 1)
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
    def vector(self, address, vi, sm, from_smem: cutlass.Constexpr[bool]):
        """8 keys' BF16 words (vector vi of the row): from the shared copy or the logits."""
        if cutlass.const_expr(from_smem):
            return smem_words(sm[0].iterator + vi * Int32(4))
        else:
            return ldg_v4_if(address + Int64(vi) * 16, Int32(1))

    @cute.jit
    def slow(self, address, length, tid, warp, lane, sm, from_smem: cutlass.Constexpr[bool]):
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
            words = self.vector(address, vi, sm, from_smem)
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
            words = self.vector(address, vi, sm, from_smem)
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
        self.slow_stage(address, length, v, above, tid, warp, lane, sm, from_smem)

    @cute.jit
    def slow_stage(self, address, length, v, above, tid, warp, lane, sm, from_smem: cutlass.Constexpr[bool], row=0):
        """The slots in key order from the whole row and the threshold v (thread t: a contiguous range of vectors)."""
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        vectors = (length + 7) // 8
        need_t = Uint32(N) - above
        per = (vectors + Int32(T - 1)) // Int32(T)
        u0 = cutlass.min(tid * per, vectors)
        u1 = cutlass.min(u0 + per, vectors)
        a = Uint32(0)
        t = Uint32(0)
        for vi in cutlass.range(u0, u1, unroll=1):
            words = self.vector(address, vi, sm, from_smem)
            for q in cutlass.range_constexpr(4):
                kw = pair_keys(words[q], vi * Int32(8) + Int32(2 * q), length)
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    if k > v:
                        a += Uint32(1)
                    if k == v:
                        t += Uint32(1)
        prior, _total = block_excl((a << Uint32(20)) | t, scan, SC_SLOW, warp, lane)
        self.st(row, tid, 5, 1)
        pa = prior >> Uint32(20)
        pt = prior & Uint32(0xFFFFF)
        for vi in cutlass.range(u0, u1, unroll=1):
            words = self.vector(address, vi, sm, from_smem)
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

    # ---- SEL-R (form 2) ----

    @cute.jit
    def win(self, counts, need, info, slot: cutlass.Constexpr[int], warp, lane):
        """warp_window's (found, bin, count above), by warp 0 alone and broadcast through info[slot..slot+2] (one barrier),
        or by every warp (rwin 0). Callers alternate slots 10 / 13 so a slot is rewritten only after a later barrier."""
        found = Int32(0)
        b = Int32(0)
        a = Uint32(0)
        if cutlass.const_expr(self.rwin == 1):
            if warp == Int32(0):
                f0, b0, a0 = warp_window(counts, need, lane)
                if lane == Int32(0):
                    info[slot] = f0
                    info[slot + 1] = b0
                    info[slot + 2] = Int32(a0)
            cute.arch.sync_threads()
            found = info[slot]
            b = info[slot + 1]
            a = Uint32(info[slot + 2])
        else:
            found, b, a = warp_window(counts, need, lane)
        return found, b, a

    @cute.jit
    def st(self, row, tid, k: cutlass.Constexpr[int], grp: cutlass.Constexpr[int]):
        if cutlass.const_expr(self.dstamp == grp):
            s7_stamp(row, tid, k)

    @cute.jit
    def hadd(self, base, b, valid, lane):
        """+1 to shared bin `b` for every lane with `valid` (whole warp converged when ragg)."""
        if cutlass.const_expr(self.ragg == 1):
            agg_add(base, b, valid, lane)
        else:
            if valid:
                shared_add(base + b, 1)

    @cute.jit
    def bounded_r(self, address, length, groups, g0, wa, wb, bar, tid, warp, lane, sm, row, rx):
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        gv = []
        for j in cutlass.range_constexpr(GPT):
            w = wa if j < 2 else wb
            g = (w >> Uint32(16 * (j % 2))) & Uint32(0xFFFF)
            gk = Uint32(0)
            if g0 + Int32(j) < groups:
                gk = g
            gv.append(gk)
        low = Uint32(0)
        if cutlass.const_expr(self.rbound == 1):
            low = self.window_bound(gv, groups, tid, warp, lane, sm)
        elif cutlass.const_expr(self.rbound >= 2):
            low = self.range_bound(gv, groups, tid, warp, lane, sm)
        else:
            low = self.radix_bound(gv, groups, tid, warp, lane, sm)
        self.st(row, tid, 2, 0)
        self.listed_r(address, length, g0, gv, low, bar, tid, warp, lane, sm, row, rx)

    @cute.jit
    def range_bound(self, gv, groups, tid, warp, lane, sm):
        """low = the n-th largest group maximum, exactly: bins of the distance from the largest maximum gm, shifted by
        s = max(0, bitlen(gm - smallest) - 8) so 256 bins span the maxima; then the s low bits within the n-th bin."""
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        tmax = gv[0]
        for j in cutlass.range_constexpr(1, len(gv)):
            tmax = cutlass.max(tmax, gv[j])
        big = Uint32(0xFFFF)
        tmin = big
        for j in cutlass.range_constexpr(len(gv)):
            if gv[j] != Uint32(0):
                tmin = cutlass.min(tmin, gv[j])
        wmax = redux_u32(tmax, "max")
        wmin = redux_u32(tmin, "min")
        if lane == 0:
            shared_max(info.iterator + GMAX, wmax)
            shared_min(info.iterator + GMIN, wmin)
        cute.arch.sync_threads()
        gm = Uint32(info[GMAX])
        sh = bitlen(gm - Uint32(info[GMIN]))
        if sh > Uint32(8):
            sh = sh - Uint32(8)
        else:
            sh = Uint32(0)
        for j in cutlass.range_constexpr(len(gv)):
            if gv[j] != Uint32(0):
                shared_add(tmh.iterator + ((gm - gv[j]) >> sh), 1)
        cute.arch.sync_threads()
        _f, b, a = self.win(tmh, Uint32(N), info, 10, warp, lane)
        d = Uint32(b)
        coarse = Int32(0)
        if cutlass.const_expr(self.rbound == 3):
            # one pass when it stays tight: the bottom of the n-th bin (<= the n-th largest maximum: a valid bound) if the
            # maxima at or above it (a + that bin's count) are <= QCOARSE; else the exact second pass. CTA-uniform.
            if a + tmh[b] <= Uint32(QCOARSE):
                coarse = Int32(1)
                d = (Uint32(b) << sh) | ((Uint32(1) << sh) - Uint32(1))
                if d > gm - Uint32(1):
                    d = gm - Uint32(1)
        if coarse == Int32(0) and sh != Uint32(0):
            fine = (Uint32(1) << sh) - Uint32(1)
            for j in cutlass.range_constexpr(len(gv)):
                if gv[j] != Uint32(0):
                    if ((gm - gv[j]) >> sh) == Uint32(b):
                        shared_add(win.iterator + ((gm - gv[j]) & fine), 1)
            cute.arch.sync_threads()
            _f2, b2, _a2 = self.win(win, Uint32(N) - a, info, 13, warp, lane)
            d = (Uint32(b) << sh) | Uint32(b2)
        return gm - d

    @cute.jit
    def window_bound(self, gv, groups, tid, warp, lane, sm):
        """form 0's bound (bounded()): the distance window from the largest maximum, the coarse 11-bit digits past it."""
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        tmax = gv[0]
        for j in cutlass.range_constexpr(1, len(gv)):
            tmax = cutlass.max(tmax, gv[j])
        wmax = redux_u32(tmax, "max")
        if lane == 0:
            shared_max(info.iterator + GMAX, wmax)
        cute.arch.sync_threads()
        gm = Uint32(info[GMAX])
        for j in cutlass.range_constexpr(len(gv)):
            if gv[j] != Uint32(0) and gm - gv[j] < Uint32(WINDOW - 1):
                shared_add(tmh.iterator + (gm - gv[j]), 1)
        cute.arch.sync_threads()
        found, b, _a = warp_window(tmh, Uint32(N), lane)
        low = Uint32(0)
        if found != Int32(0) and b < Int32(WINDOW - 1):
            low = gm - Uint32(b)
        if low == Uint32(0):
            for j in cutlass.range_constexpr(len(gv)):
                if gv[j] != Uint32(0):
                    shared_add(hist.iterator + (gv[j] >> Uint32(5)), 1)
            cute.arch.sync_threads()
            topdown(hist, Uint32(N), info, LOW, scan, SC_T1, tid, warp, lane)
            low = cutlass.max(Uint32(info[LOW]) << Uint32(5), Uint32(1))
            for bb in cutlass.range_constexpr(BINS // T):
                hist[bb * T + tid] = Uint32(0)
            cute.arch.sync_threads()
        return low

    @cute.jit
    def radix_bound(self, gv, groups, tid, warp, lane, sm):
        """low = the n-th largest group maximum, exactly: the high bytes' histogram (bin 0 = byte 255), its n-th bin hb,
        then the low bytes of the maxima in hb. Warps without maxima skip the adds."""
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        holds = warp * Int32(32 * GPT) < groups
        if holds:
            for j in cutlass.range_constexpr(len(gv)):
                self.hadd(tmh.iterator, Uint32(255) - (gv[j] >> Uint32(8)), gv[j] != Uint32(0), lane)
        cute.arch.sync_threads()
        _f1, b1, a1 = warp_window(tmh, Uint32(N), lane)  # every warp (no barrier)
        hb = Uint32(255) - Uint32(b1)
        if holds:
            for j in cutlass.range_constexpr(len(gv)):
                hit = Int32(0)
                if gv[j] != Uint32(0):
                    if (gv[j] >> Uint32(8)) == hb:
                        hit = Int32(1)
                self.hadd(win.iterator, Uint32(255) - (gv[j] & Uint32(0xFF)), hit != Int32(0), lane)
        cute.arch.sync_threads()
        _f2, b2, _a2 = warp_window(win, Uint32(N) - a1, lane)
        low = (hb << Uint32(8)) | (Uint32(255) - Uint32(b2))
        return low

    @cute.jit
    def listed_r(self, address, length, g0, gv, low, bar, tid, warp, lane, sm, row, rx):
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        # 2: the qualifying groups (maxima >= low), compacted in order.
        qc = Uint32(0)
        for j in cutlass.range_constexpr(GPT):
            if gv[j] >= low:
                qc += Uint32(1)
        gfirst, qn = block_excl(qc, scan, SC_G, warp, lane)
        if qn > Uint32(T):
            wait_row(bar)  # (no bulk copy outstanding at exit)
            self.slow(address, length, tid, warp, lane, sm, S7_SHORT)
        else:
            gs = gfirst
            for j in cutlass.range_constexpr(GPT):
                if gv[j] >= low:
                    gl[Int32(gs)] = Uint32(g0 + Int32(j))
                    gs += Uint32(1)
            cute.arch.sync_threads()
            wait_row(bar)
            s7_stamp(row, tid, 3)
            mask = Uint32(0)
            gi = Int32(0)
            un = qn
            ub = Uint32(0)
            if cutlass.const_expr(self.rhalf == 1):
                # two listing units per qualifying group (16 keys each) when they fit: half the serial mask work per thread;
                # units stay in key order (group, then half).
                if qn <= Uint32(T // 2):
                    un = qn + qn
                if un == qn:
                    if Uint32(tid) < qn:
                        gi = Int32(gl[tid])
                        ub = Uint32(gi * Int32(GROUP))
                        for i in cutlass.range_constexpr(4):
                            vw = smem_words(stg.iterator + (gi * Int32(16) + Int32(4 * i)))
                            for q in cutlass.range_constexpr(4):
                                kw = pair_keys(vw[q], gi * Int32(GROUP) + Int32(8 * i + 2 * q), length)
                                mask = mask | ((((kw & Uint32(0xFFFF)) + Uint32(0x10000) - low) >> Uint32(16)) << Uint32(8 * i + 2 * q))
                                mask = mask | ((((kw >> Uint32(16)) + Uint32(0x10000) - low) >> Uint32(16)) << Uint32(8 * i + 2 * q + 1))
                else:
                    if Uint32(tid) < un:
                        gi = Int32(gl[tid >> 1])
                        hh = tid & Int32(1)
                        ub = Uint32(gi * Int32(GROUP) + Int32(16) * hh)
                        for i in cutlass.range_constexpr(2):
                            vw = smem_words(stg.iterator + (gi * Int32(16) + Int32(8) * hh + Int32(4 * i)))
                            for q in cutlass.range_constexpr(4):
                                kw = pair_keys(vw[q], Int32(ub) + Int32(8 * i + 2 * q), length)
                                mask = mask | ((((kw & Uint32(0xFFFF)) + Uint32(0x10000) - low) >> Uint32(16)) << Uint32(8 * i + 2 * q))
                                mask = mask | ((((kw >> Uint32(16)) + Uint32(0x10000) - low) >> Uint32(16)) << Uint32(8 * i + 2 * q + 1))
            else:
                mine = Uint32(tid) < qn
                if mine:
                    gi = Int32(gl[tid])
                    ub = Uint32(gi * Int32(GROUP))
                if mine:
                    for i in cutlass.range_constexpr(4):
                        vw = smem_words(stg.iterator + (gi * Int32(16) + Int32(4 * i)))
                        for q in cutlass.range_constexpr(4):
                            kw = pair_keys(vw[q], gi * Int32(GROUP) + Int32(8 * i + 2 * q), length)
                            lo = kw & Uint32(0xFFFF)
                            hi = kw >> Uint32(16)
                            mask = mask | (((lo + Uint32(0x10000) - low) >> Uint32(16)) << Uint32(8 * i + 2 * q))
                            mask = mask | (((hi + Uint32(0x10000) - low) >> Uint32(16)) << Uint32(8 * i + 2 * q + 1))
            c = Uint32(cute.arch.popc(mask))
            first, total = block_excl(c, scan, SC_C, warp, lane)
            if total > Uint32(LIST):
                self.slow(address, length, tid, warp, lane, sm, S7_SHORT)
            else:
                if cutlass.const_expr(self.rlist == 1):
                    self.balanced_r(total, first, mask, ub, un, low, tid, warp, lane, sm, row, rx)
                else:
                    # 3: the candidates' indices in key order: a store-only scatter per group (no loads, no atomics).
                    slot = first
                    m = mask
                    gbase = ub
                    while m != Uint32(0):
                        bit = find_low_bit(m)
                        m = m & (m - Uint32(1))
                        lst[Int32(slot)] = gbase + bit
                        slot += Uint32(1)
                    cute.arch.sync_threads()
                    s7_stamp(row, tid, 4)
                    # 4: balanced over the candidates: each key from the row, the entry (index << 16 | key), the high bytes.
                    c2 = cute.make_tensor(hist.iterator + Int32(256), cute.make_layout(256))
                    for base in cutlass.range(0, Int32(total), T, unroll=1):
                        e = base + tid
                        ok = e < Int32(total)
                        kc = Uint32(0)
                        if ok:
                            idx = lst[e]
                            raw = stg[Int32(idx >> Uint32(1))]
                            kc = order16((raw >> ((idx & Uint32(1)) * Uint32(16))) & Uint32(0xFFFF))
                            lst[e] = (idx << Uint32(16)) | kc
                        self.hadd(hist.iterator, Uint32(255) - (kc >> Uint32(8)), ok, lane)
                    cute.arch.sync_threads()
                    s7_stamp(row, tid, 5)
                    _g1, b3, a3 = warp_window(hist, Uint32(N), lane)
                    kb = Uint32(255) - Uint32(b3)
                    for base in cutlass.range(0, Int32(total), T, unroll=1):
                        e = base + tid
                        ok = e < Int32(total)
                        kc = Uint32(0)
                        hit = Int32(0)
                        if ok:
                            kc = lst[e] & Uint32(0xFFFF)
                            if (kc >> Uint32(8)) == kb:
                                hit = Int32(1)
                        self.hadd(c2.iterator, Uint32(255) - (kc & Uint32(0xFF)), hit != Int32(0), lane)
                    cute.arch.sync_threads()
                    _g2, b4, a4 = warp_window(c2, Uint32(N) - a3, lane)
                    v = (kb << Uint32(8)) | (Uint32(255) - Uint32(b4))
                    self.stage(total, v, a3 + a4, tid, warp, lane, sm)

    @cute.jit
    def short_r(self, address, length, tid, warp, lane, sm, row):
        """Rows with < n groups: the n-th largest key over the row in shared memory, then the slots as slow() stages them."""
        if cutlass.const_expr(self.rshort == 1):
            self.short_range(address, length, tid, warp, lane, sm, row)
        elif cutlass.const_expr(self.rshort == 2):
            self.slow(address, length, tid, warp, lane, sm, True)  # form 0's S7_SHORT path (served)
        else:
            self.short_radix(address, length, tid, warp, lane, sm)

    @cute.jit
    def short_range(self, address, length, tid, warp, lane, sm, row):
        """Bins of kmax - key shifted by s = max(0, bitlen(kmax - kmin) - 8); the bottom bin (the row's smallest keys, e.g.
        relu zeros) is not counted: when the n-th key lies there, form 0's slow path (exact) runs instead."""
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        words = (length + Int32(1)) // Int32(2)
        tmax = Uint32(0)
        tmin = Uint32(0xFFFF)
        for w in cutlass.range(tid, words, T, unroll=1):
            kw = pair_keys(stg[w], w * Int32(2), length)
            for h in cutlass.range_constexpr(2):
                k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                if k != Uint32(0):
                    tmax = cutlass.max(tmax, k)
                    tmin = cutlass.min(tmin, k)
        wmax = redux_u32(tmax, "max")
        wmin = redux_u32(tmin, "min")
        if lane == 0:
            shared_max(info.iterator + GMAX, wmax)
            shared_min(info.iterator + GMIN, wmin)
        cute.arch.sync_threads()
        self.st(row, tid, 4, 0)
        km = Uint32(info[GMAX])
        sh = bitlen(km - Uint32(info[GMIN]))
        if sh > Uint32(8):
            sh = sh - Uint32(8)
        else:
            sh = Uint32(0)
        for w in cutlass.range(tid, words, T, unroll=1):
            kw = pair_keys(stg[w], w * Int32(2), length)
            for h in cutlass.range_constexpr(2):
                k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                if k != Uint32(0):
                    bb = (km - k) >> sh
                    if bb < Uint32(255):
                        shared_add(hist.iterator + bb, 1)
        cute.arch.sync_threads()
        self.st(row, tid, 5, 0)
        self.st(row, tid, 2, 1)
        found, b1, a1 = self.win(hist, Uint32(N), info, 10, warp, lane)
        self.st(row, tid, 3, 1)
        miss = Int32(1)
        if found != Int32(0):
            if b1 < Int32(255):
                miss = Int32(0)
        if miss != Int32(0):
            self.slow(address, length, tid, warp, lane, sm, True)
        else:
            d = Uint32(b1)
            above = a1
            if sh != Uint32(0):
                fine = (Uint32(1) << sh) - Uint32(1)
                c2 = cute.make_tensor(hist.iterator + Int32(256), cute.make_layout(256))
                for w in cutlass.range(tid, words, T, unroll=1):
                    kw = pair_keys(stg[w], w * Int32(2), length)
                    for h in cutlass.range_constexpr(2):
                        k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                        if k != Uint32(0):
                            if ((km - k) >> sh) == Uint32(b1):
                                shared_add(c2.iterator + ((km - k) & fine), 1)
                cute.arch.sync_threads()
                _g2, b2, a2 = self.win(c2, Uint32(N) - a1, info, 13, warp, lane)
                d = (Uint32(b1) << sh) | Uint32(b2)
                above = a1 + a2
            self.st(row, tid, 4, 1)
            self.slow_stage(address, length, km - d, above, tid, warp, lane, sm, True, row)

    @cute.jit
    def short_radix(self, address, length, tid, warp, lane, sm):
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        words = (length + Int32(1)) // Int32(2)
        c2 = cute.make_tensor(hist.iterator + Int32(256), cute.make_layout(256))
        for base in cutlass.range(0, words, T, unroll=1):
            w = base + tid
            kw = Uint32(0)
            if w < words:
                kw = pair_keys(stg[w], w * Int32(2), length)
            for h in cutlass.range_constexpr(2):
                k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                self.hadd(hist.iterator, Uint32(255) - (k >> Uint32(8)), k != Uint32(0), lane)
        cute.arch.sync_threads()
        _g1, b1, a1 = warp_window(hist, Uint32(N), lane)
        kb = Uint32(255) - Uint32(b1)
        for base in cutlass.range(0, words, T, unroll=1):
            w = base + tid
            kw = Uint32(0)
            if w < words:
                kw = pair_keys(stg[w], w * Int32(2), length)
            for h in cutlass.range_constexpr(2):
                k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                hit = Int32(0)
                if k != Uint32(0):
                    if (k >> Uint32(8)) == kb:
                        hit = Int32(1)
                self.hadd(c2.iterator, Uint32(255) - (k & Uint32(0xFF)), hit != Int32(0), lane)
        cute.arch.sync_threads()
        _g2, b2, a2 = warp_window(c2, Uint32(N) - a1, lane)
        v = (kb << Uint32(8)) | (Uint32(255) - Uint32(b2))
        self.slow_stage(address, length, v, a1 + a2, tid, warp, lane, sm, True)

    @cute.jit
    def balanced_r(self, total, first, mask, ub, qn, low, tid, warp, lane, sm, row, rx):
        """Balanced listing: candidate slot j finds its owner (the largest listing thread t with prefix[t] <= j; threads past qn
        hold 0xFFFFFFFF) by a 9-step binary search, its bit by fns, its key from the row; with the threshold's first pass
        (bins of gm - key >> s over [low, gm]); then the s low bits; then the slots."""
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        pre, msk, ubs = rx
        pv = Uint32(0xFFFFFFFF)
        if Uint32(tid) < qn:
            pv = first
        pre[tid] = pv
        msk[tid] = mask
        ubs[tid] = ub
        gm = Uint32(info[GMAX])
        sh = bitlen(gm - low)
        if sh > Uint32(8):
            sh = sh - Uint32(8)
        else:
            sh = Uint32(0)
        cute.arch.sync_threads()
        self.st(row, tid, 4, 0)
        for base in cutlass.range(0, Int32(total), T, unroll=1):
            jj = Uint32(base + tid)
            if jj < total:
                t = Int32(0)
                for step in cutlass.range_constexpr(9):
                    c = t + Int32(256 >> step)
                    if pre[c] <= jj:
                        t = c
                bit = fns(msk[t], Int32(jj - pre[t]) + Int32(1))
                idx = ubs[t] + bit
                raw = stg[Int32(idx >> Uint32(1))]
                kc = order16((raw >> ((idx & Uint32(1)) * Uint32(16))) & Uint32(0xFFFF))
                lst[Int32(jj)] = (idx << Uint32(16)) | kc
                if cutlass.const_expr(self.rthr == 2):
                    if gm - kc < Uint32(255):
                        shared_add(hist.iterator + (gm - kc), 1)
                else:
                    shared_add(hist.iterator + ((gm - kc) >> sh), 1)
        cute.arch.sync_threads()
        self.st(row, tid, 5, 0)
        self.st(row, tid, 2, 1)
        self.threshold_stage(total, gm, sh, low, tid, warp, lane, sm, row)

    @cute.jit
    def owned_r(self, address, gaddress, length, groups, bar, tid, warp, lane, sm, row, rx):
        """SEL-R, rows of n..T groups: thread t owns group t (its maximum, its 32 keys' mask); units in group order."""
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        gk = Uint32(0)
        if tid < groups:
            gk = load_u16(gaddress + Int64(tid) * 2)
        gv = [gk]
        low = self.range_bound(gv, groups, tid, warp, lane, sm)
        self.st(row, tid, 2, 0)
        wait_row(bar)
        s7_stamp(row, tid, 3)
        mask = Uint32(0)
        if gk >= low:
            if gk != Uint32(0):
                for i in cutlass.range_constexpr(4):
                    vw = smem_words(stg.iterator + (tid * Int32(16) + Int32(4 * i)))
                    for q in cutlass.range_constexpr(4):
                        kw = pair_keys(vw[q], tid * Int32(GROUP) + Int32(8 * i + 2 * q), length)
                        mask = mask | ((((kw & Uint32(0xFFFF)) + Uint32(0x10000) - low) >> Uint32(16)) << Uint32(8 * i + 2 * q))
                        mask = mask | ((((kw >> Uint32(16)) + Uint32(0x10000) - low) >> Uint32(16)) << Uint32(8 * i + 2 * q + 1))
        c = Uint32(cute.arch.popc(mask))
        if cutlass.const_expr(self.rlist == 2):
            # one round: warp-local exclusive prefixes + masks stored before the scan's barrier; owners found warp then lane.
            pre, msk, ubs = rx
            incl = warp_inclusive(c, lane)
            pre[tid] = incl - c
            msk[tid] = mask
            if lane == 31:
                scan[SC_C * W + warp] = incl
            cute.arch.sync_threads()
            self.st(row, tid, 4, 0)
            wt = []
            for w_ in cutlass.range_constexpr(W):
                wt.append(scan[SC_C * W + w_])
            total = Uint32(0)
            for w_ in cutlass.range_constexpr(W):
                total = total + wt[w_]
            if total > Uint32(LIST):
                self.slow(address, length, tid, warp, lane, sm, S7_SHORT)
            else:
                self.balanced_w(total, wt, low, tid, warp, lane, sm, row, rx)
        else:
            first, total = block_excl(c, scan, SC_C, warp, lane)
            if total > Uint32(LIST):
                self.slow(address, length, tid, warp, lane, sm, S7_SHORT)
            else:
                self.balanced_r(total, first, mask, Uint32(tid * Int32(GROUP)), Uint32(groups), low, tid, warp, lane, sm, row, rx)

    @cute.jit
    def balanced_w(self, total, wt, low, tid, warp, lane, sm, row, rx):
        """balanced_r for the own-group layout with warp-local prefixes: slot j's warp is the last with prefix <= j (16 register
        compares), its lane the last with local prefix <= j - warp prefix (5 smem steps); unit = group = 32 * thread."""
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        pre, msk, ubs = rx
        gm = Uint32(info[GMAX])
        sh = bitlen(gm - low)
        if sh > Uint32(8):
            sh = sh - Uint32(8)
        else:
            sh = Uint32(0)
        for base in cutlass.range(0, Int32(total), T, unroll=1):
            jj = Uint32(base + tid)
            if jj < total:
                wsel = Int32(0)
                wbase = Uint32(0)
                run = Uint32(0)
                for w_ in cutlass.range_constexpr(W):
                    if run <= jj:
                        wsel = Int32(w_)
                        wbase = run
                    run = run + wt[w_]
                r = jj - wbase
                t = wsel * Int32(32)
                for step in cutlass.range_constexpr(5):
                    c = t + Int32(16 >> step)
                    if pre[c] <= r:
                        t = c
                bit = fns(msk[t], Int32(r - pre[t]) + Int32(1))
                idx = Uint32(t * Int32(GROUP)) + bit
                raw = stg[Int32(idx >> Uint32(1))]
                kc = order16((raw >> ((idx & Uint32(1)) * Uint32(16))) & Uint32(0xFFFF))
                lst[Int32(jj)] = (idx << Uint32(16)) | kc
                if cutlass.const_expr(self.rthr == 2):
                    if gm - kc < Uint32(255):
                        shared_add(hist.iterator + (gm - kc), 1)
                else:
                    shared_add(hist.iterator + ((gm - kc) >> sh), 1)
        cute.arch.sync_threads()
        self.st(row, tid, 5, 0)
        self.threshold_stage(total, gm, sh, low, tid, warp, lane, sm, row)

    @cute.jit
    def threshold_stage(self, total, gm, sh, low, tid, warp, lane, sm, row):
        """The threshold v from the first-pass histogram of the listed candidates (and, when needed, the s low bits), then the slots."""
        N = self.n
        stg, lst, gl, hist, tmh, win, low32, scan, info, staged = sm
        _g1, b3, a3 = self.win(hist, Uint32(N), info, 10, warp, lane)
        self.st(row, tid, 3, 1)
        d = Uint32(b3)
        above = a3
        if cutlass.const_expr(self.rthr == 2):
            # top-anchored 1-unit bins (distance from gm < 255 counted, the rest skipped): exact when found below bin 255;
            # else the range passes (both, from the listed entries).
            miss = Int32(1)
            if _g1 != Int32(0):
                if b3 < Int32(255):
                    miss = Int32(0)
            sh2 = sh
            if miss == Int32(0):
                sh2 = Uint32(0)
            else:
                for bb in cutlass.range_constexpr(BINS // T):
                    hist[bb * T + tid] = Uint32(0)
                cute.arch.sync_threads()
                for base in cutlass.range(0, Int32(total), T, unroll=1):
                    e = base + tid
                    if e < Int32(total):
                        kc = lst[e] & Uint32(0xFFFF)
                        shared_add(hist.iterator + ((gm - kc) >> sh), 1)
                cute.arch.sync_threads()
                _g5, b5, a5 = self.win(hist, Uint32(N), info, 13, warp, lane)
                b3 = b5
                a3 = a5
                d = Uint32(b5)
                above = a5
            sh = sh2
        if sh != Uint32(0):
            fine = (Uint32(1) << sh) - Uint32(1)
            c2 = cute.make_tensor(hist.iterator + Int32(256), cute.make_layout(256))
            for base in cutlass.range(0, Int32(total), T, unroll=1):
                e = base + tid
                if e < Int32(total):
                    kc = lst[e] & Uint32(0xFFFF)
                    if ((gm - kc) >> sh) == Uint32(b3):
                        shared_add(c2.iterator + ((gm - kc) & fine), 1)
            cute.arch.sync_threads()
            _g2, b4, a4 = self.win(c2, Uint32(N) - a3, info, 13, warp, lane)
            d = (Uint32(b3) << sh) | Uint32(b4)
            above = a3 + a4
        self.st(row, tid, 4, 1)
        self.stage(total, gm - d, above, tid, warp, lane, sm, row)
