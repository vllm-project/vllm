# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, SIM102
"""IndexerLocalTopk with the exchange (DCP), one CTA of 1024 threads per row: the same
B' rows (the same keys in the
same slots, bit for bit), pushed to every rank's TopkExchange slot as
IndexerLocalTopk.push does.

The row's keys are the order-preserving 16-bit keys of its BF16 logits
(indexer.vector_keys); the local top-n are
the n largest under (key desc, index asc), in slot order: the keys above the threshold
in key order, then the ties
at it (the lowest indices). A row of at most n keys takes all of them.

Thread t owns the contiguous 8-key vectors [t per, (t + 1) per) of the row (per =
ceil(vectors / 1024) <= 8), so
thread order is key order. Its keys are converted once into shared memory (packed pairs,
word w of thread t at
w * 1024 + t: conflict-free), and every later pass is a rolled loop over them (registers
and code stay small):

  1  each thread's largest key; the block's largest (redux + one shared max per warp);
  2  the thread maxima by their distance below the block's largest (256 exact bins, the
  last open-ended): no hot
     atomics, the maxima are spread over values;
  3  one warp: the bound low = the n-th largest thread maximum (n threads hold a key at
  least that large; when it
     lies in the open bin, the 11-bit digits of the maxima give a coarser bound; fewer
     than n holders: 1);
  4  the candidates (keys >= low): counted (branch-free), block-scanned, written into a
  list in key order with
     their values counted in a 256-value window [low, low + 255] (the top bin
     open-ended);
  5  one warp: the threshold v, the value where the window's counts summed from the top
  reach n (in the open bin:
     the 11-bit + 5-bit digits of every key >= low);
  6  per listed candidate (one per thread), above v / a tie: one block scan -> its slot.

More candidates than the list holds: step 6 key by key over the shared keys. Every path
is exact: the selected
keys and slots do not depend on the bound or the window."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from vllm.cute_utils import recast_val
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    asm,
    smem_words,
)

from .indexer import (
    SELECT_THREADS,
    block_exclusive,
    load_u16,
    low_digit,
    max_u16x2,
    order16,
    shared_add,
    topdown,
    warp_inclusive,
)
from .topk_exchange import ll_push, redux_u32

T = 1024
PER_MAX = 8  # vectors per thread: rows up to 1024 x 8 x 8 = 65536 keys
BINS = 2048
WINDOW = 256
LIST_CAP = 4096  # candidates listed (more: key by key)
# The candidates' bitmask from the counting pass (branch-free), then a bit loop over the
# candidates only, instead of
# a second divergent pass over every key word.
MASKED = "1" == "1"
# info words
GMAX, BOUND, V, ABOVE, OK, F1, LOW = 0, 1, 3, 4, 5, 6, 8


@asm()
def load_vector_if(pointer, when):
    """16 bytes at `pointer` when `when` != 0, else zeros (predicated: no branch). Pure:
    the logits are not
    written during the kernel."""
    code = (
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
        "@p ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4]; }"
    )
    return code, "=r,=r,=r,=r,l,r", (pointer, Int32(when)), (Uint32,) * 4, True


@asm(Uint32, pure=True)
def find_low_bit(x):
    """The index of the lowest set bit of `x` (!= 0)."""
    return (
        "{ .reg .b32 r; brev.b32 r, $1; bfind.shiftamt.u32 $0, r; }",
        "=r,r",
        (Uint32(x),),
    )


@asm()
def shared_max(pointer, value):
    return "red.shared.max.u32 [$0], $1;", "r,r,~{memory}", (pointer, Uint32(value))


@cute.jit
def pair_keys(w: Uint32, first: Int32, limit: Int32) -> Uint32:
    """The order-preserving keys of two BF16 logits (indices first, first + 1) packed in
    `w`; a key at or past
    `limit` is 0."""
    flip = Uint32(0x80008000) | (
        ((w >> Uint32(15)) & Uint32(0x00010001)) * Uint32(0x7FFF)
    )
    keep = Uint32(0)
    if first < limit:
        keep = Uint32(0xFFFF)
    if first + Int32(1) < limit:
        keep = keep | Uint32(0xFFFF0000)
    return (w ^ flip) & keep


@cute.jit
def window_bin(k: Uint32, low: Uint32) -> Uint32:
    """Bin of value k >= low in the window (bin i: low + 255 - i; bin 0: low + 255 and
    above)."""
    return Uint32(WINDOW - 1) - cutlass.min(k - low, Uint32(WINDOW - 1))


class LocalSelect:
    """`rows` rows of `pitch` BF16 logits (the scorer's DeepGEMM layout), their local
    top-`n` -> every rank's
    exchange slot (`exchange` ranks). `max_keys` bounds all row ends and sizes the
    staging buffer independently
    of the logits pitch. `out` / `valid` are not written (the merge never reads
    them)."""

    def __init__(
        self, rows: int, n: int, pitch: int, exchange: int, max_keys: int = 65536
    ):
        # (list: 16-bit indices)
        assert SELECT_THREADS == T and pitch <= T * PER_MAX * 8 and pitch <= 65536
        assert n % 32 == 0 and n <= T and exchange > 0
        self.rows, self.n, self.pitch, self.exchange = rows, n, pitch, exchange
        assert 0 < max_keys <= 65536
        # The caller proves this bound from the block-table width. The logits
        # row pitch stays unchanged; only per-thread staging capacity shrinks.
        self.per_max = (max_keys + T * 8 - 1) // (T * 8)
        # (the mask: 2 bits per word, 4 words per vector)
        self.masked = MASKED and self.per_max <= 4

    @cute.jit
    def __call__(
        self, logits, row_ends, out, valid, peers, epoch, xrank, xrows, flags, s
    ):
        self.kernel(logits, row_ends, peers, epoch, xrank, xrows, flags).launch(
            grid=(self.rows, 1, 1),
            block=(T, 1, 1),
            stream=s,
            use_pdl=True,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(self, logits, row_ends, peers, epoch, xrank, xrows, flags):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        self.run(logits, row_ends, peers, epoch, xrank, xrows, row, tid, warp, tid % 32)

    @cute.jit
    def run(self, logits, row_ends, peers, epoch, xrank, xrows, row, tid, warp, lane):
        """Row `row` on this CTA (T threads): its own shared memory, the PDL wait /
        trigger, the select, the push."""
        N = self.n
        smem = cutlass.utils.SmemAllocator()
        keys_s = smem.allocate_tensor(
            Uint32, cute.make_layout(self.per_max * 4 * T), 16
        )
        hist = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        win = smem.allocate_tensor(Uint32, cute.make_layout(WINDOW), 16)
        tmh = smem.allocate_tensor(Uint32, cute.make_layout(WINDOW), 16)
        low32 = smem.allocate_tensor(Uint32, cute.make_layout(32), 16)
        scan = smem.allocate_tensor(Uint32, cute.make_layout(32), 16)
        info = smem.allocate_tensor(Int32, cute.make_layout(16), 16)
        staged = smem.allocate_tensor(Uint32, cute.make_layout(N), 16)
        plane = smem.allocate_tensor(Uint32, cute.make_layout(N // 32), 16)
        lst = smem.allocate_tensor(Uint32, cute.make_layout(LIST_CAP), 16)
        for b in cutlass.range_constexpr(BINS // T):
            hist[b * T + tid] = Uint32(0)
        if tid < WINDOW:
            win[tid] = Uint32(0)
            tmh[tid] = Uint32(0)
        if tid < 32:
            low32[tid] = Uint32(0)
        if tid < 16:
            info[tid] = Int32(0)
        if tid < N:
            staged[tid] = Uint32(0)
        if tid < N // 32:
            plane[tid] = Uint32(0)
        length = row_ends[row]
        address = logits.iterator.toint() + Int64(row) * Int64(self.pitch * 2)
        # The push's destinations and the call's epoch (static during the step): loaded
        # before the PDL wait.
        words = N + N // 32
        pairs = (words + 1) // 2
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
            sm = keys_s, hist, win, tmh, low32, scan, info, staged, lst
            self.select(address, length, sm, tid, warp, lane)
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
                j = 2 * c
                w0 = Uint32(0)
                w1 = Uint32(0)
                if j < N:
                    w0 = staged[j]
                    w1 = staged[j + 1]
                else:
                    w0 = plane[j - N]
                    if j + 1 < words:
                        w1 = plane[j + 1 - N]
                dst = dsts[it] + ((slot_x + Int64(row)) * Int64(pairs) + Int64(c)) * 16
                ll_push(dst, w0, w1, tag)

    @cute.jit
    def warp_window(self, counts, need, lane):
        """One warp over 256 top-down bins (bin 0 the highest): lane l sums bins 8 l ..
        8 l + 7; (found, the bin
        where the counts summed from bin 0 reach `need`, the count before it)."""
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
            hl = recast_val(
                cute.arch.popc((hits & (Uint32(0) - hits)) - Uint32(1)), Int32
            )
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
    def select(self, address, length, sm, tid, warp, lane):
        N = self.n
        keys_s, hist, win, tmh, low32, scan, info, staged, lst = sm
        vectors = (length + 7) // 8
        per = (vectors + T - 1) // T
        v0 = cutlass.min(tid * per, vectors)
        v1 = cutlass.min(v0 + per, vectors)
        # this thread's key pairs (word w: indices 8 v0 + 2 w, + 1)
        nw = (v1 - v0) * Int32(4)
        # 1: the keys into shared memory (every load issued first), the thread maxima,
        # the block's largest.
        loaded = [
            load_vector_if(address + Int64(v0 + i) * 16, Int32(v0 + i < v1))
            for i in range(self.per_max)
        ]
        m2 = Uint32(0)
        for i in cutlass.range_constexpr(self.per_max):
            if v0 + i < v1:  # (warp-uniform but for the last threads)
                for q in cutlass.range_constexpr(4):
                    kw = pair_keys(
                        loaded[i][q], (v0 + i) * Int32(8) + Int32(2 * q), length
                    )
                    keys_s[(4 * i + q) * T + tid] = kw
                    m2 = max_u16x2(m2, kw)
        tmax = cutlass.max(m2 & Uint32(0xFFFF), m2 >> Uint32(16))
        wmax = redux_u32(tmax, "max")
        if lane == 0:
            shared_max(info.iterator + GMAX, wmax)
        cute.arch.sync_threads()
        gmax = Uint32(info[GMAX])
        # 2: the thread maxima by their distance below the largest.
        if tmax != Uint32(0):
            shared_add(tmh.iterator + cutlass.min(gmax - tmax, Uint32(WINDOW - 1)), 1)
        cute.arch.sync_threads()
        # 3: the bound.
        holders = (vectors + per - 1) // per
        bound = Int32(1)  # under n holders: every key
        if warp == 0:
            fw0, bw0, _aw0 = self.warp_window(tmh, Uint32(N), lane)
            if lane == 0:
                if holders >= N:
                    bound = Int32(0)  # the 11-bit digits below
                    if fw0 != Int32(0) and bw0 < Int32(WINDOW - 1):
                        bound = Int32(gmax) - bw0
                info[LOW] = bound
        cute.arch.sync_threads()
        bound = info[LOW]
        low = Uint32(bound)
        if bound == Int32(0):
            # The thread maxima spread past the window: their 11-bit digits (every
            # warp).
            if tmax != Uint32(0):
                shared_add(hist.iterator + (tmax >> Uint32(5)), 1)
            cute.arch.sync_threads()
            topdown(hist, BINS, Uint32(N), info, BOUND, scan, tid, warp, lane)
            if tid == 0:
                info[LOW] = cutlass.max(info[BOUND] << 5, Int32(1))
            for bb in cutlass.range_constexpr(BINS // T):
                hist[bb * T + tid] = Uint32(0)
            cute.arch.sync_threads()
            low = Uint32(info[LOW])
        # 4: the candidates: counted, block-scanned, listed (key order) with their
        # window counts.
        low1 = (low - Uint32(1)) * Uint32(0x00010001)
        c = Uint32(0)
        # MASKED: bit 2 w + h: key h of word w is a candidate (nw <= 16 words)
        cmask = Uint32(0)
        if cutlass.const_expr(self.masked):
            if tmax >= low:  # (a thread below the bound has no candidate)
                for w in cutlass.range(nw, unroll=4):
                    kw = keys_s[w * Int32(T) + tid]
                    # (branch-free: 1 when the key >= low; keys < 65536, low >= 1)
                    lo_ok = ((kw & Uint32(0xFFFF)) + Uint32(0x10000) - low) >> Uint32(
                        16
                    )
                    hi_ok = ((kw >> Uint32(16)) + Uint32(0x10000) - low) >> Uint32(16)
                    cmask = cmask | (
                        (lo_ok | (hi_ok << Uint32(1))) << (Uint32(2) * Uint32(w))
                    )
            c = Uint32(cute.arch.popc(cmask))
        else:
            for w in cutlass.range(nw, unroll=4):
                kw = keys_s[w * Int32(T) + tid]
                if (kw & Uint32(0xFFFF)) >= low:
                    c += Uint32(1)
                if (kw >> Uint32(16)) >= low:
                    c += Uint32(1)
        first_c, total_c = block_exclusive(c, scan, warp, lane)
        listed = total_c <= Uint32(LIST_CAP)
        slot_c = first_c
        if cutlass.const_expr(self.masked):
            # Only the candidates (the mask's bits, in key order).
            m = cmask
            while m != Uint32(0):
                bit = find_low_bit(m)
                m = m & (m - Uint32(1))
                kw = keys_s[Int32(bit >> Uint32(1)) * Int32(T) + tid]
                k = (kw >> ((bit & Uint32(1)) * Uint32(16))) & Uint32(0xFFFF)
                if listed:
                    index = v0 * Int32(8) + Int32(bit)
                    lst[Int32(slot_c)] = (Uint32(index) << Uint32(16)) | k
                shared_add(win.iterator + window_bin(k, low), 1)
                slot_c += Uint32(1)
        else:
            for w in cutlass.range(nw, unroll=2):
                kw = keys_s[w * Int32(T) + tid]
                if max_u16x2(kw, low1) != low1:
                    for h in cutlass.range_constexpr(2):
                        k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                        if k >= low:
                            if listed:
                                index = v0 * Int32(8) + Int32(2) * w + Int32(h)
                                lst[Int32(slot_c)] = (Uint32(index) << Uint32(16)) | k
                            shared_add(win.iterator + window_bin(k, low), 1)
                            slot_c += Uint32(1)
        cute.arch.sync_threads()
        # 5: the threshold.
        ok = Int32(0)
        v = Uint32(0)
        above_all = Uint32(0)
        if warp == 0:
            fw1, bw1, aw1 = self.warp_window(win, Uint32(N), lane)
            if lane == 0:
                if fw1 != Int32(0) and bw1 > Int32(0):
                    info[V] = Int32(low) + Int32(WINDOW - 1) - bw1
                    info[ABOVE] = Int32(aw1)
                    info[OK] = Int32(1)
        cute.arch.sync_threads()
        ok = info[OK]
        v = Uint32(info[V])
        above_all = Uint32(info[ABOVE])
        if ok == Int32(0):
            # The threshold among the open bin's keys: the 11-bit + 5-bit digits of
            # every key >= low.
            if tid == 0:
                info[F1] = Int32(0)
                info[F1 + 1] = Int32(0)
            for w in cutlass.range(nw, unroll=1):
                kw = keys_s[w * Int32(T) + tid]
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    if k >= low:
                        shared_add(hist.iterator + (k >> Uint32(5)), 1)
            cute.arch.sync_threads()
            topdown(hist, BINS, Uint32(N), info, F1, scan, tid, warp, lane)
            b1 = Uint32(info[F1])
            above1 = Uint32(info[F1 + 1])
            for w in cutlass.range(nw, unroll=1):
                kw = keys_s[w * Int32(T) + tid]
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    if k >= low and (k >> Uint32(5)) == b1:
                        shared_add(low32.iterator + (k & Uint32(31)), 1)
            cute.arch.sync_threads()
            # every warp
            digit, above2 = low_digit(low32[lane], Uint32(N) - above1, lane)
            v = (b1 << Uint32(5)) | digit
            above_all = above1 + above2
        need_t = Uint32(N) - above_all
        # 6: the slots (keys above v in key order, then the ties at v, the lowest
        # first).
        if listed:
            carry_a = Uint32(0)
            carry_t = Uint32(0)
            for base in cutlass.range(0, Int32(total_c), T, unroll=1):
                e = base + tid
                entry = Uint32(0)
                if e < Int32(total_c):
                    entry = lst[e]
                k = entry & Uint32(0xFFFF)
                flags = Uint32(0)
                if k > v:
                    flags = Uint32(1 << 16)
                if k == v:
                    flags = Uint32(1)
                prior, total = block_exclusive(flags, scan, warp, lane)
                slot = Int32(-1)
                if k > v:
                    slot = Int32(carry_a + (prior >> Uint32(16)))
                if k == v:
                    r = carry_t + (prior & Uint32(0xFFFF))
                    if r < need_t:
                        slot = Int32(above_all + r)
                if slot >= Int32(0):
                    staged[slot] = (k << Uint32(16)) | (
                        Uint32(0xFFFF) - (entry >> Uint32(16))
                    )
                carry_a += total >> Uint32(16)
                carry_t += total & Uint32(0xFFFF)
        else:
            a = Uint32(0)
            t = Uint32(0)
            for w in cutlass.range(nw, unroll=1):
                kw = keys_s[w * Int32(T) + tid]
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    if k > v:
                        a += Uint32(1)
                    if k == v:
                        t += Uint32(1)
            prior, _total = block_exclusive((a << Uint32(20)) | t, scan, warp, lane)
            pa = prior >> Uint32(20)
            pt = prior & Uint32(0xFFFFF)
            for w in cutlass.range(nw, unroll=1):
                kw = keys_s[w * Int32(T) + tid]
                for h in cutlass.range_constexpr(2):
                    k = (kw >> Uint32(16 * h)) & Uint32(0xFFFF)
                    index = v0 * Int32(8) + Int32(2) * w + Int32(h)
                    slot = Int32(-1)
                    if k > v:
                        slot = Int32(pa)
                        pa += Uint32(1)
                    if k == v:
                        if pt < need_t:
                            slot = Int32(above_all + pt)
                        pt += Uint32(1)
                    if slot >= Int32(0):
                        staged[slot] = (k << Uint32(16)) | (
                            Uint32(0xFFFF) - Uint32(index)
                        )
