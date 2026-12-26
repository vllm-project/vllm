# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""IndexerSelect2: the fused decode indexer's select over FP32 logits (IndexerScore
`f32`). Inputs: the FP32 scratch logits and the scorer's 8-key maxima (the high 16
bits of each vector's largest order32 key); output: the exact top-K by (order32 key
desc, key index asc), emitted in key order as physical MLA rows, and the counts.

One CTA of THREADS threads per row (<= 64 registers, about 210 KB of shared memory:
one row an SM). Nothing long-lived sits in registers: every pass reads shared memory.

  P1  the row's maxima: rows of <= VS vectors stage them (cp.async) in shared memory
      and histogram their top 13 bits; longer rows stream them (13-bit histogram +
      each 8-chunk's largest maximum, cmax, in shared memory).
  P2  the bound: the K-th largest maximum (bin, then its low bits; long rows re-read
      only the chunks whose cmax reaches the bound's bin, about K of them).
  P3  the hot vectors (maximum >= bound, about K) listed in key order (a block scan).
  P4  their 8 FP32 logits staged (cp.async, 32 B a vector) + their block-table entry.
  P5  one pass over the staged keys: order32 in place, a candidate mask a vector
      (key >= the bound), and a histogram of the candidates' 16-bit keys relative to
      the bound (the last bin open: two more levels, rare). Then only candidate bits
      are visited: the keys at the threshold's 16-bit code are ranked exactly by
      (order32 key, index): the K-th pair (T, iT).
  P6  selected = key > T or (key == T and index <= iT); positions by one block scan
      over contiguous staged vectors (key order); rows from the staged table entries.

Rows of at most K keys take the bypass (every key). Resident rows whose bound's
13-bit bin holds more maxima than the stage takes refine the bound to the exact K-th
largest maximum; more than LIST_CAP keys at the threshold's 16-bit code are ranked
by their low 16 bits (listed in `hist` up to LIST_BIG of them, else two passes over
the staged keys). Rows whose hot vectors still overflow the stage (maxima tied at
the bound), or with more than LIST_CAP exact FP32 ties at the threshold, take an
exact full-row radix (11 / 11 / 10-bit digits, then the ordered emission): slower,
same result.

`clusters` C > 1: rows of at least `split_from` vectors run P1 - P6 over a cluster of
C CTAs, each on its contiguous share of the vectors (rank order = key order). The
shares meet three times, reading each other's shared memory: the summed histogram of
the maxima (one bound, refined if it may keep too many), the summed histogram of the
candidates by their distance from the bound (the threshold's bin) and the lists of the
keys in that bin, which every CTA ranks. A row whose shares do not fit (hot vectors,
keys in the bin) starts over on CTA 0 alone, as the shorter rows run: the same
selection."""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Int32, Int64, Uint32

from ..common.primitives import (
    _vector,
    asm,
    load_words,
    store_shared_words,
    store_words,
)
from .indexer import (
    PAGE,
    TILE,
    half,
    load_16b,
    low_digit,
    order32,
    request_tiles,
    shared_add,
    table_entry,
    warp_inclusive,
)
from .topk_exchange import shared_fetch_add

THREADS = 1024
BINS = 2048  # 11-bit digits
OPEN = BINS - 1
LIST_CAP = 256  # keys at the threshold's 16-bit code ranked in shared memory
# Up to this many keys at the threshold's 16-bit code are listed in `hist` and ranked
# by two 8-bit digits; more take two passes over the staged keys.
LIST_BIG = BINS // 2
HOT_BYTES = 204800  # shared bytes for the hot vectors (40 B each)
NCMAX = 16384  # 8-maxima chunks a long row may have: 1M keys
# Long rows' first digit of the maxima (a bin of 8 codes: about K chunks re-read).
LBITS = 13
LBINS = 1 << LBITS
LSHIFT = 16 - LBITS
SPLIT_FROM = 4096
RSTREAM = 8  # long rows' 16 B chunks of maxima in flight a thread
FB_UNROLL = 8  # the exact fallback's 16 B loads in flight a thread


@asm()
def cp_async16(dst, src):
    return (
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l,~{memory}",
        (Uint32(dst), Int64(src)),
    )


@asm()
def cp_async4(dst, src):
    return (
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l,~{memory}",
        (Uint32(dst), Int64(src)),
    )


@asm()
def cp_async_wait():
    return "cp.async.commit_group; cp.async.wait_group 0;", "~{memory}", ()


@asm()
def red_add_if(pointer, pred):
    """red.shared.add.u32 [pointer], 1 when `pred` != 0 (predicated, no branch)."""
    code = "{ .reg .pred p; setp.ne.u32 p, $1, 0; @p red.shared.add.u32 [$0], 1; }"
    return code, "r,r,~{memory}", (Uint32(pointer), Uint32(pred))


@asm()
def sts_u16(address, value):
    code = "{ .reg .b16 t; cvt.u16.u32 t, $1; st.shared.b16 [$0], t; }"
    return code, "r,r,~{memory}", (Uint32(address), Uint32(value))


@asm(Uint32)
def lds_u16(address):
    return "ld.shared.u16 $0, [$1];", "=r,r,~{memory}", (Uint32(address),)


@asm()
def sts_u8(address, value):
    code = "{ .reg .b16 t; cvt.u16.u32 t, $1; st.shared.b8 [$0], t; }"
    return code, "r,r,~{memory}", (Uint32(address), Uint32(value))


@asm(Uint32)
def lds_u8(address):
    return "ld.shared.u8 $0, [$1];", "=r,r,~{memory}", (Uint32(address),)


@asm(Uint32)
def lds_u32(address):
    return "ld.shared.u32 $0, [$1];", "=r,r,~{memory}", (Uint32(address),)


@asm()
def lds_peer(address, rank, count=1):
    """`count` words at `address` of cluster CTA `rank`'s shared memory."""
    vector, registers = _vector(count)
    code = f"{{ .reg .b32 a; mapa.shared::cluster.u32 a, ${count}, ${count + 1}; "
    code += f"ld.shared::cluster{vector}.b32 {registers}, [a]; }}"
    constraints = "=r," * count + "r,r,~{memory}"
    return code, constraints, (address, Int32(rank)), (Uint32,) * count


@asm(Uint32, pure=True)
def distance_bin(key, bound):
    """The bin of a key (order32) at or above the key `bound`: 64 for each power of two
    of the distance between their values, from 2^-20 on, the last one open."""
    code = "{ .reg .b32 m; .reg .f32 x, y; "
    for source, value in (1, "x"), (2, "y"):
        code += f"shr.s32 m, ${source}, 31; not.b32 m, m; or.b32 m, m, 0x80000000; "
        code += f"xor.b32 m, ${source}, m; mov.b32 {value}, m; "
    code += "sub.rn.f32 x, x, y; mov.b32 m, x; shr.u32 m, m, 17; "
    code += f"sub.s32 m, m, 6848; max.s32 m, m, 0; min.s32 $0, m, {OPEN}; }}"
    return code, "=r,r,r", (Uint32(key), Uint32(bound))


def cluster_sums(address, count, clusters):
    """The cluster's sums of the `count` words at `address`."""
    width = min(count, 4)
    sums = [Uint32(0)] * count
    for r in range(clusters):
        for g in range(0, count, width):
            for i, word in enumerate(lds_peer(address + g, r, count=width)):
                sums[g + i] = sums[g + i] + word
    return sums


def lds4(address):
    return load_words(address, count=4, shared=True, mutable=True)


@asm()
def sts_if(address, value, pred):
    """st.shared.u32 [address], value when `pred` != 0 (predicated, no branch)."""
    code = "{ .reg .pred p; setp.ne.u32 p, $2, 0; @p st.shared.u32 [$0], $1; }"
    return code, "r,r,r,~{memory}", (Uint32(address), Uint32(value), Uint32(pred))


@asm()
def red_or_if(pointer, value, pred):
    """red.shared.or.b32 [pointer], value when `pred` != 0."""
    code = "{ .reg .pred p; setp.ne.u32 p, $2, 0; @p red.shared.or.b32 [$0], $1; }"
    return code, "r,r,r,~{memory}", (Uint32(pointer), Uint32(value), Uint32(pred))


@asm(Uint32, pure=True)
def lowest_bit_index(m):
    """The index of `m`'s lowest set bit (m != 0)."""
    code = "{ .reg .b32 r; brev.b32 r, $1; bfind.shiftamt.u32 $0, r; }"
    return code, "=r,r", (Uint32(m),)


def split_clusters(rows, sms):
    """CTAs per row under VLLM_K31_DSA_SPLIT_SELECT: every row's cluster has to run at
    once. More than two a row use up to 4 / 5 of `sms` only (tunable)."""
    wide = min(4, sms * 4 // 5 // rows)
    return wide if wide > 2 else 1 + (2 * rows <= sms)


class IndexerSelect2:
    """The select of `rows` rows (`q` per request) of the TP / DEP fused indexer over
    FP32 logits (see the module doc). `logical`: also write the selected key indices
    into `ids` (tests); `release`: launch the next kernel early (PDL); `page`: the MLA
    cache's tokens per block; `clusters`: CTAs a row of at least `split_from` 8-key
    vectors (module doc)."""

    def __init__(
        self,
        rows,
        q,
        topk,
        logical=False,
        release=True,
        page=PAGE,
        clusters=1,
        split_from=SPLIT_FROM,
    ):
        assert topk % 32 == 0 and topk <= 4096 and rows % q == 0, (rows, q, topk)
        self.rows, self.q, self.topk, self.logical = rows, q, topk, logical
        self.release, self.page = release, page
        self.t = THREADS
        self.w = THREADS // 32
        assert self.w <= 32 and BINS % THREADS == 0 and LBINS % THREADS == 0
        # Staged hot vectors (about K, plus slack for ties at the bound): 40 B each (32
        # B of logits, the vector index + candidate mask, its block-table entry).
        self.hot_cap = HOT_BYTES // 40 // 32 * 32
        assert self.hot_cap >= topk + topk // 8 and page % 8 == 0, (self.hot_cap, page)
        assert topk <= BINS, "the row's output words are staged in hist"
        # Long rows' cmax + the re-read chunks + their masks below the 13-bit histogram
        # at the stage's end.
        assert self.hot_cap * 8 - LBINS >= max(
            NCMAX // 2, self.hot_cap * 4 + self.hot_cap // 4
        )
        self.vs = self.hot_cap * 16  # maxima the stage holds (rows of <= vs vectors)
        self.clusters, self.split_from = clusters, max(split_from, topk)
        self.cluster = (clusters, 1, 1) if clusters > 1 else None
        # A share's hot vectors stay below the maxima histogram, which its peers read.
        self.share_cap = self.hot_cap - LBINS // 8

    @cute.jit
    def pdl(self):
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.release):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        tops: cute.Tensor,
        row_ends: cute.Tensor,
        table_address: Int64,
        table_pitch: Int32,
        block_rows: Int32,
        out: cute.Tensor,
        valid: cute.Tensor,
        ids: cute.Tensor,
        s,
    ):
        """IndexerSelect's arguments: the scratch logits and maxima, the per-row
        ends, the MLA block table (address, row pitch), its rows per block, the
        physical rows and counts out, and the key indices (`logical`)."""
        table = (table_address, table_pitch, Int32(0))
        args = (logits, tops, row_ends, table, block_rows, out, valid, ids)
        self.kernel(args).launch(
            grid=(self.rows * self.clusters, 1, 1),
            block=(self.t, 1, 1),
            cluster=self.cluster,
            stream=s,
            use_pdl=True,
            min_blocks_per_mp=max(1, 1024 // self.t),  # <= 64 registers
        )

    # ------------------------------------------------------------------ helpers
    @cute.jit
    def emit(self, out, ids, table, request, row, pos, key, block_rows):
        """Selected key `key` at position `pos` of the row."""
        size: cutlass.Constexpr = self.page
        block = key // size
        page = table_entry(table, request, block)
        out[row, pos] = page * block_rows + (key - block * size)
        if cutlass.const_expr(self.logical):
            ids[row, pos] = key

    @cute.jit
    def block_exclusive(self, value, wsum, warp, lane):
        """(exclusive prefix over the CTA's threads in order, total)."""
        inclusive = warp_inclusive(value, lane)
        if lane == 31:
            wsum[warp] = inclusive
        cute.arch.sync_threads()
        x = Uint32(0)
        if lane < self.w:
            x = wsum[lane]
        winc = warp_inclusive(x, lane)
        prior = cute.arch.shuffle_sync(winc - x, warp)
        total = cute.arch.shuffle_sync(winc, 31)
        cute.arch.sync_threads()
        return prior + inclusive - value, total

    @cute.jit
    def topdown(
        self,
        counts,
        need,
        info,
        slot: cutlass.Constexpr[int],
        wsum,
        tid,
        warp,
        lane,
        bins: cutlass.Constexpr[int] = BINS,
    ):
        """info[slot] = the bin (of `bins`) where the counts summed from the top reach
        `need`, info[slot + 1] = the count above it; unchanged when they never do."""
        per: cutlass.Constexpr = bins // self.t
        top = bins - 1 - per * tid
        mine = Uint32(0)
        for i in cutlass.range_constexpr(per):
            mine += counts[top - i]
        inclusive = warp_inclusive(mine, lane)
        if lane == 31:
            wsum[warp] = inclusive
        cute.arch.sync_threads()
        x = Uint32(0)
        if lane < self.w:
            x = wsum[lane]
        winc = warp_inclusive(x, lane)
        prior = cute.arch.shuffle_sync(winc - x, warp)
        above = prior + inclusive - mine
        if above < need and above + mine >= need:
            running = above
            found = Int32(0)
            for i in cutlass.range_constexpr(per):
                c = counts[top - i]
                if found == 0 and running + c >= need:
                    info[slot] = top - i
                    info[slot + 1] = Int32(running)
                    found = Int32(1)
                running += c
        cute.arch.sync_threads()

    @cute.jit
    def rank_list(self, tlist, n, need, info, tid, warp, lane):
        """info[8], info[9] = the (key, position) of rank need - 1 (key desc, position
        asc) among the n <= LIST_CAP listed pairs (tlist[2 i] key, tlist[2 i + 1] entry
        x 8 + bit: monotone in the key index, so ties resolve to the lowest index)."""
        imask = Uint32(0xFFFFFFFF)
        if n <= Uint32(32):
            if warp == 0:
                k = Uint32(0)
                x = Uint32(0)
                if Uint32(lane) < n:
                    k = tlist[2 * lane]
                    x = tlist[2 * lane + 1] & imask
                rank = Uint32(0)
                for j in cutlass.range_constexpr(32):
                    kj = cute.arch.shuffle_sync(k, j)
                    xj = cute.arch.shuffle_sync(x, j)
                    if Uint32(j) < n:  # noqa: SIM102
                        if (kj > k) | ((kj == k) & (xj < x)):
                            rank += Uint32(1)
                if (Uint32(lane) < n) & (rank == need - Uint32(1)):
                    info[8] = Int32(k)
                    info[9] = Int32(x)
        else:
            tb = Uint32(tlist.iterator.toint())
            for i in cutlass.range(tid, Int32(n), self.t, unroll=1):
                k = tlist[2 * i]
                x = tlist[2 * i + 1] & imask
                rank = Uint32(0)
                for j in cutlass.range(0, Int32(n), 1, unroll=8):
                    kx = load_words(
                        tb + Uint32(j) * Uint32(8), count=2, shared=True, mutable=True
                    )
                    xj = kx[1] & imask
                    rank += Uint32((kx[0] > k) | ((kx[0] == k) & (xj < x)))
                if rank == need - Uint32(1):
                    info[8] = Int32(k)
                    info[9] = Int32(x)
        cute.arch.sync_threads()

    @cute.jit
    def top256(self, base, need, lane):
        """Warp-wide over 256 u32 bins at shared address `base`: (the bin where the
        counts summed from bin 255 down reach `need`, the count above it). Every lane
        returns the same pair (lane l sums bins 255 - 8 l - 7 .. 255 - 8 l, then the
        hit lane's bins are re-walked from shared memory)."""
        s = Uint32(0)
        for j in cutlass.range_constexpr(8):
            s += lds_u32(
                base + (Uint32(255 - j) - Uint32(8) * Uint32(lane)) * Uint32(4)
            )
        inc = warp_inclusive(s, lane)
        hit = Int32(0)
        if (inc - s < need) & (inc >= need):
            hit = Int32(lane) + Int32(1)
        for i in cutlass.range_constexpr(5):
            hit += cute.arch.shuffle_sync_bfly(hit, 1 << i)
        hl = cutlass.max(hit - Int32(1), Int32(0))
        run = cute.arch.shuffle_sync(inc - s, hl)
        b = Uint32(0)
        above = Uint32(0)
        found = Int32(0)
        for j in cutlass.range_constexpr(8):
            bj = Uint32(255 - j) - Uint32(8) * Uint32(hl)
            c = lds_u32(base + bj * Uint32(4))
            if (found == Int32(0)) & (run + c >= need):
                b = bj
                above = run
                found = Int32(1)
            run += c
        return b, above

    @cute.jit
    def hot_bits(self, w4, low, nv):
        """The chunk's maxima >= `low` as a mask (bit e: vector 8 j + e; the first
        `nv` only)."""
        bits = Uint32(0)
        for e in cutlass.range_constexpr(8):
            bits = bits | (Uint32(half(w4, e) >= low) << Uint32(e))
        if nv < 8:
            bits = bits & ((Uint32(1) << Uint32(cutlass.max(nv, Int32(0)))) - Uint32(1))
        return bits

    @cute.jit
    def list_hot(self, f0, f1, rounds, p0, masks, hlb, lane, clist):
        """The ordered write pass of the hot vectors of the warp's items [f0, f1)
        (starting at output p0): item j's mask byte at masks + j, its chunk j (clist
        None) or clist[j]. Lanes take contiguous runs of `rounds` items (key order
        lane-major: one warp scan)."""
        a0 = f0 + lane * rounds
        n = Uint32(0)
        for i in cutlass.range(0, rounds, 1, unroll=1):
            j = a0 + i
            if j < f1:
                n += Uint32(cute.arch.popc(lds_u8(masks + Uint32(j))))
        inc = warp_inclusive(n, lane)
        p = p0 + inc - n
        for i in cutlass.range(0, rounds, 1, unroll=1):
            j = a0 + i
            if j < f1:
                bits = lds_u8(masks + Uint32(j))
                c = j
                if cutlass.const_expr(clist is not None):
                    c = clist[j]
                while bits != Uint32(0):
                    e = lowest_bit_index(bits)
                    bits = bits & (bits - Uint32(1))
                    store_shared_words(hlb + p * Uint32(4), (Uint32(c * 8) + e,))
                    p += Uint32(1)

    # ------------------------------------------------------------------ ordered passes
    @cute.jit
    def warp_seg(self, n, warp):
        """This warp's segment of `n` items in key order: (first, end, rounds); item
        i of lane l is first + 32 i + l (lanes interleaved: conflict-free shared
        reads)."""
        rounds = (n + 32 * self.w - 1) // (32 * self.w)
        first = warp * 32 * rounds
        end = cutlass.min(first + 32 * rounds, n)
        return first, end, rounds

    @cute.jit
    def warp_offsets(self, cnt, wcnt, warp, lane):
        """(this warp's first output position, the total) of the lanes' counts `cnt`
        (warp segments in key order). Ends with a barrier (wcnt is free again after
        it)."""
        tot = cnt
        for i in cutlass.range_constexpr(5):
            tot += cute.arch.shuffle_sync_bfly(tot, 1 << i)
        if lane == 0:
            wcnt[warp] = tot
        cute.arch.sync_threads()
        x = Uint32(0)
        if lane < self.w:
            x = wcnt[lane]
        winc = warp_inclusive(x, lane)
        pre = cute.arch.shuffle_sync(winc - x, warp)
        total = cute.arch.shuffle_sync(winc, 31)
        cute.arch.sync_threads()
        return pre, total

    # ------------------------------------------------------------------ kernel
    @cute.kernel
    def kernel(self, args):
        C, HC = self.clusters, self.hot_cap
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        row, rank = bid // C, bid % C
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        request = row // self.q

        smem = utils.SmemAllocator()
        hist = smem.allocate_tensor(
            Uint32, cute.make_layout(BINS), 16
        )  # also the row's output words
        stage = smem.allocate_tensor(Uint32, cute.make_layout(HC * 8), 16)
        hlist = smem.allocate_tensor(
            Uint32, cute.make_layout(HC), 16
        )  # vector | mask << 24
        tstage = smem.allocate_tensor(
            Int32, cute.make_layout(HC), 16
        )  # long rows' chunk list, then table
        tlist = smem.allocate_tensor(Uint32, cute.make_layout(2 * LIST_CAP), 16)
        wsum = smem.allocate_tensor(Uint32, cute.make_layout(32), 16)
        wcnt = smem.allocate_tensor(Uint32, cute.make_layout(32), 16)
        low5 = smem.allocate_tensor(Uint32, cute.make_layout(32), 16)
        info = smem.allocate_tensor(Int32, cute.make_layout(16), 16)
        sb = Uint32(stage.iterator.toint())  # stage base (shared address)
        hb = Uint32(hist.iterator.toint())
        l5 = Uint32(low5.iterator.toint())
        hlb = Uint32(hlist.iterator.toint())
        tsb = Uint32(tstage.iterator.toint())
        # The 13-bit maxima histogram at the stage's end (resident rows' maxima and the
        # long rows' cmax u16 [NCMAX] / re-read chunks stay below it until P4).
        lhist = cute.make_tensor(
            stage.iterator + (HC * 8 - LBINS), cute.make_layout(LBINS)
        )
        lb = sb + Uint32((HC * 8 - LBINS) * 4)
        mem = hist, stage, hlist, tstage, tlist, wsum, wcnt, low5, info, lhist
        at = sb, hb, l5, hlb, tsb, lb
        thread = tid, warp, lane
        size = self.reset(args, mem, row, request, thread)
        if cutlass.const_expr(C > 1):
            alone = Int32(1)
            if size[1] >= self.split_from:
                alone = self.split(args, mem, at, row, request, size[0], rank, thread)
                if (alone != Int32(0)) & (rank == 0):
                    self.reset(args, mem, row, request, thread)
            if (alone != Int32(0)) & (rank == 0):
                self.solo(args, mem, at, row, request, size, thread)
        else:
            self.solo(args, mem, at, row, request, size, thread)

    @cute.jit
    def reset(self, args, mem, row, request, thread):
        """The row's place in the scratch and zeroed counters; returns its keys, their
        8-key vectors and 64-key chunks."""
        row_ends = args[2]
        hist, _, _, _, _, _, _, low5, info, lhist = mem
        tid, warp, lane = thread
        Q, K, T = self.q, self.topk, self.t
        # This row's logits: request ``request``'s row ``row % Q`` (IndexerSelect's
        # layout).
        if warp == 0:
            before = Int32(0)
            for base in cutlass.range(0, request + 1, 32, unroll=1):
                r = base + lane
                tiles = Int32(0)
                if r < request:
                    tiles = request_tiles(row_ends, r, Q, K)
                for i in cutlass.range_constexpr(5):
                    tiles += cute.arch.shuffle_sync_bfly(tiles, 1 << i)
                before += tiles
            if lane == 0:
                info[0] = before
                info[1] = request_tiles(row_ends, request, Q, K)
        for b in cutlass.range_constexpr(BINS // self.t):
            hist[tid + b * T] = Uint32(0)
        if tid < 32:
            low5[tid] = Uint32(0)
        if (tid < 16) & (tid >= 2):
            info[tid] = Int32(0)
        length = row_ends[row]
        V = (length + 7) // 8
        NC = (V + 7) // 8
        if (V >= K) & (length > K):  # the 13-bit maxima histogram
            for b in cutlass.range_constexpr(LBINS // self.t):
                lhist[tid + b * T] = Uint32(0)
        cute.arch.sync_threads()
        return length, V, NC

    @cute.jit
    def places(self, logits, tops, info, row):
        """The row's logits and maxima."""
        element = Int64(info[0]) * Int64(TILE * self.q) + (
            Int64(row % self.q) * Int64(info[1]) * Int64(TILE)
        )
        address = logits.iterator.toint() + element * 4
        return address, tops.iterator.toint() + (element >> 3) * 2

    @cute.jit
    def solo(self, args, mem, at, row, request, size, thread):
        """The row on this CTA."""
        logits, tops, _, table, block_rows, out, valid, ids = args
        hist, stage, hlist, tstage, tlist, wsum, wcnt, low5, info, lhist = mem
        sb, hb, l5, hlb, tsb, lb = at
        length, V, NC = size
        tid, warp, lane = thread
        K, T = self.topk, self.t
        HC = self.hot_cap
        VSE = self.vs - 2 * LBINS  # rows of <= VSE vectors stage their maxima
        if length <= K:
            self.pdl()
            n = cutlass.max(length, Int32(0))
            for e in cutlass.range(tid, K, T, unroll=1):
                if e < n:
                    self.emit(out, ids, table, request, row, e, e, block_rows)
                else:
                    out[row, e] = Int32(-1)
                    if cutlass.const_expr(self.logical):
                        ids[row, e] = Int32(-1)
            if tid == 0:
                valid[row] = n
        else:
            address, tops_address = self.places(logits, tops, info, row)
            self.pdl()
            low = Uint32(0)
            H = Uint32(0)
            overflow = Int32(0)
            if V < K:
                # Fewer than K vectors: no maxima bound; every vector is hot.
                H = Uint32(V)
                for h in cutlass.range(tid, V, T, unroll=1):
                    hlist[h] = Uint32(h)
            elif V <= VSE:
                # P1: stage the maxima (cp.async), histogram their top 13 bits (the end
                # of the stage).
                for j in cutlass.range(tid, NC, T, unroll=1):
                    cp_async16(
                        sb + Uint32(j) * Uint32(16), tops_address + Int64(j) * 16
                    )
                cp_async_wait()
                cute.arch.sync_threads()
                for j in cutlass.range(tid, NC, T, unroll=2):
                    w4 = lds4(sb + Uint32(j) * Uint32(16))
                    nv = V - j * 8
                    if nv >= 8:
                        for e in cutlass.range_constexpr(8):
                            red_add_if(
                                lb + (half(w4, e) >> Uint32(LSHIFT)) * Uint32(4),
                                Uint32(1),
                            )
                    else:
                        for e in cutlass.range_constexpr(8):
                            red_add_if(
                                lb + (half(w4, e) >> Uint32(LSHIFT)) * Uint32(4),
                                Int32(e) < nv,
                            )
                cute.arch.sync_threads()
                # P2: the bound = the low edge of the K-th largest maximum's 13-bit bin.
                self.topdown(
                    lhist, Uint32(K), info, 2, wsum, tid, warp, lane, bins=LBINS
                )
                low = Uint32(info[2]) << Uint32(LSHIFT)
                for b in cutlass.range_constexpr(BINS // self.t):
                    hist[tid + b * T] = Uint32(0)  # (P5's histogram)
                # P3: each chunk's hot mask (byte, in tstage) and count; then the
                # ordered list.
                f0, f1, rounds = self.warp_seg(NC, warp)
                cnt = Uint32(0)
                for i in cutlass.range(0, rounds, 1, unroll=1):
                    j = f0 + 32 * i + lane
                    if j < f1:
                        bits = self.hot_bits(
                            lds4(sb + Uint32(j) * Uint32(16)), low, V - j * 8
                        )
                        sts_u8(tsb + Uint32(j), bits)
                        cnt += Uint32(cute.arch.popc(bits))
                p0, H = self.warp_offsets(cnt, wcnt, warp, lane)
                if H > Uint32(HC):  # noqa: SIM300
                    # The bound's 13-bit bin holds more maxima than the stage's slack
                    # (dense maxima near the K-th): refine the bound to the exact K-th
                    # largest maximum (the bin's low 3 bits over the staged maxima, as
                    # long rows do) instead of the exact full-row fallback.
                    b0 = Uint32(info[2])
                    above0 = Uint32(info[3])
                    for j in cutlass.range(tid, NC, T, unroll=1):
                        w4 = lds4(sb + Uint32(j) * Uint32(16))
                        nv = V - j * 8
                        for e in cutlass.range_constexpr(8):
                            x = half(w4, e)
                            ok = (Int32(e) < nv) & ((x >> Uint32(LSHIFT)) == b0)
                            red_add_if(
                                l5 + (x & Uint32((1 << LSHIFT) - 1)) * Uint32(4), ok
                            )
                    cute.arch.sync_threads()
                    if warp == 0:
                        digit, _ = low_digit(low5[lane], Uint32(K) - above0, lane)
                        if lane == 0:
                            info[4] = Int32(low | digit)
                    cute.arch.sync_threads()
                    low = Uint32(info[4])
                    cnt = Uint32(0)
                    for i in cutlass.range(0, rounds, 1, unroll=1):
                        j = f0 + 32 * i + lane
                        if j < f1:
                            bits = self.hot_bits(
                                lds4(sb + Uint32(j) * Uint32(16)), low, V - j * 8
                            )
                            sts_u8(tsb + Uint32(j), bits)
                            cnt += Uint32(cute.arch.popc(bits))
                    p0, H = self.warp_offsets(cnt, wcnt, warp, lane)
                if H <= Uint32(HC):  # noqa: SIM300
                    self.list_hot(f0, f1, rounds, p0, tsb, hlb, lane, None)
                if H > Uint32(HC):  # noqa: SIM300
                    overflow = Int32(1)
            else:
                # P1 (long rows): stream the maxima; 13-bit histogram + cmax per chunk.
                for j0 in cutlass.range(0, NC, T * RSTREAM, unroll=1):
                    batch = []
                    for u in cutlass.range_constexpr(RSTREAM):
                        j = j0 + u * T + tid
                        w4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                        if j < NC:
                            w4 = load_16b(tops_address + Int64(j) * 16)
                        batch.append(w4)
                    for u in cutlass.range_constexpr(RSTREAM):
                        j = j0 + u * T + tid
                        if j < NC:
                            nv = V - j * 8
                            m = Uint32(0)
                            for e in cutlass.range_constexpr(8):
                                x = half(batch[u], e)
                                ok = Int32(e) < nv
                                m = cutlass.max(m, x * Uint32(ok))
                                red_add_if(lb + (x >> Uint32(LSHIFT)) * Uint32(4), ok)
                            sts_u16(sb + Uint32(j) * Uint32(2), m)
                cute.arch.sync_threads()
                self.topdown(
                    lhist, Uint32(K), info, 2, wsum, tid, warp, lane, bins=LBINS
                )
                b0 = Uint32(info[2])
                above0 = Uint32(info[3])
                low = b0 << Uint32(LSHIFT)
                for b in cutlass.range_constexpr(BINS // self.t):
                    hist[tid + b * T] = Uint32(0)  # (P5's histogram)
                # The chunks whose cmax reaches the bound's bin, in key order -> tstage.
                f0, f1, rounds = self.warp_seg(NC, warp)
                cnt = Uint32(0)
                for i in cutlass.range(0, rounds, 1, unroll=2):
                    j = f0 + 32 * i + lane
                    if j < f1:
                        cnt += Uint32(lds_u16(sb + Uint32(j) * Uint32(2)) >= low)
                p0, NR = self.warp_offsets(cnt, wcnt, warp, lane)
                if NR <= Uint32(HC):  # noqa: SIM300
                    run = p0
                    for i in cutlass.range(0, rounds, 1, unroll=1):
                        j = f0 + 32 * i + lane
                        f = Uint32(0)
                        if j < f1:
                            f = Uint32(lds_u16(sb + Uint32(j) * Uint32(2)) >= low)
                        inc = warp_inclusive(f, lane)
                        sts_if(tsb + (run + inc - f) * Uint32(4), Uint32(j), f)
                        run += cute.arch.shuffle_sync(inc, 31)
                else:
                    overflow = Int32(1)
                cute.arch.sync_threads()
                if overflow == Int32(0):
                    # Re-read the listed chunks into the stage (cmax is dead; the
                    # histogram's region at the stage's end is untouched).
                    for r in cutlass.range(tid, Int32(NR), T, unroll=1):
                        cp_async16(
                            sb + Uint32(r) * Uint32(16),
                            tops_address + Int64(tstage[r]) * 16,
                        )
                    cp_async_wait()
                    cute.arch.sync_threads()
                    # The exact bound (the bin's low 3 bits) from the re-read chunks:
                    # long rows' bins hold more maxima than the stage's slack allows.
                    for r in cutlass.range(tid, Int32(NR), T, unroll=1):
                        w4 = lds4(sb + Uint32(r) * Uint32(16))
                        nv = V - tstage[r] * 8
                        for e in cutlass.range_constexpr(8):
                            x = half(w4, e)
                            ok = (Int32(e) < nv) & ((x >> Uint32(LSHIFT)) == b0)
                            red_add_if(
                                l5 + (x & Uint32((1 << LSHIFT) - 1)) * Uint32(4), ok
                            )
                    cute.arch.sync_threads()
                    if warp == 0:
                        digit, _ = low_digit(low5[lane], Uint32(K) - above0, lane)
                        if lane == 0:
                            info[4] = Int32(low | digit)
                    cute.arch.sync_threads()
                    low = Uint32(info[4])
                    mb = sb + Uint32(HC * 16)  # the listed chunks' hot masks (bytes)
                    g0, g1, grounds = self.warp_seg(Int32(NR), warp)
                    cnt2 = Uint32(0)
                    for i in cutlass.range(0, grounds, 1, unroll=1):
                        r = g0 + 32 * i + lane
                        if r < g1:
                            bits = self.hot_bits(
                                lds4(sb + Uint32(r) * Uint32(16)),
                                low,
                                V - tstage[r] * 8,
                            )
                            sts_u8(mb + Uint32(r), bits)
                            cnt2 += Uint32(cute.arch.popc(bits))
                    q0, H = self.warp_offsets(cnt2, wcnt, warp, lane)
                    if H <= Uint32(HC):  # noqa: SIM300
                        self.list_hot(g0, g1, grounds, q0, mb, hlb, lane, tstage)
                    if H > Uint32(HC):  # noqa: SIM300
                        overflow = Int32(1)
            cute.arch.sync_threads()
            if overflow == Int32(0):
                # P4: stage the hot vectors + their block-table entries (warp segments
                # of entries).
                h0, h1, hrounds = self.warp_seg(Int32(H), warp)
                tbase = table[0] + Int64(request) * Int64(table[1]) * 4
                for i in cutlass.range(0, hrounds, 1, unroll=1):
                    h = h0 + 32 * i + lane
                    if h < h1:
                        v = Int32(hlist[h])
                        src = address + Int64(v) * 32
                        dst = sb + Uint32(h) * Uint32(32)
                        cp_async16(dst, src)
                        cp_async16(dst + Uint32(16), src + 16)
                        cp_async4(
                            tsb + Uint32(h) * Uint32(4),
                            tbase + Int64((v * 8) // self.page) * 4,
                        )
                cp_async_wait()
                cute.arch.sync_threads()
                # P5 pass A: order32 in place, the candidate mask, the 16-bit histogram:
                # relative to the bound (the last bin open); rows of < K vectors (every
                # key a candidate): the absolute 11-bit bins.
                sh = Uint32(0)
                lowx = low
                if V < K:
                    sh = Uint32(5)
                    lowx = Uint32(0)
                low32 = low << Uint32(16)
                for i in cutlass.range(0, hrounds, 1, unroll=1):
                    h = h0 + 32 * i + lane
                    if h < h1:
                        a = sb + Uint32(h) * Uint32(32)
                        v = Int32(hlist[h])
                        lo4 = lds4(a)
                        hi4 = lds4(a + Uint32(16))
                        ks = [order32(w) for w in (*lo4, *hi4)]
                        mask = Uint32(0)
                        for e in cutlass.range_constexpr(8):
                            mask = mask | (Uint32(ks[e] >= low32) << Uint32(e))
                        nv = length - v * 8
                        if nv < 8:  # (the row's last vector)
                            mask = mask & ((Uint32(1) << Uint32(nv)) - Uint32(1))
                        store_shared_words(a, ks[:4])
                        store_shared_words(a + Uint32(16), ks[4:])
                        hlist[h] = Uint32(v) | (mask << Uint32(24))
                        m = mask
                        while m != Uint32(0):
                            e = lowest_bit_index(m)
                            m = m & (m - Uint32(1))
                            k16 = lds_u32(a + e * Uint32(4)) >> Uint32(16)
                            red_add_if(
                                hb
                                + cutlass.min((k16 >> sh) - lowx, Uint32(OPEN))
                                * Uint32(4),
                                Uint32(1),
                            )
                cute.arch.sync_threads()
                self.topdown(hist, Uint32(K), info, 2, wsum, tid, warp, lane)
                ta = Uint32(info[2])
                t16 = low + ta
                above16 = Uint32(info[3])
                tb = ta
                edge = Uint32(0)
                fine = Int32(
                    0
                )  # the threshold bin is 11-bit (32 codes): its low 5 bits next
                if V < K:
                    fine = Int32(1)
                elif ta == Uint32(OPEN):
                    # Rare: the candidates span >= 2047 codes. The open bin's keys by
                    # their absolute 11-bit bins, then that bin's low 5 bits.
                    fine = Int32(1)
                    for b in cutlass.range_constexpr(BINS // self.t):
                        hist[tid + b * T] = Uint32(0)
                    if tid < 32:
                        low5[tid] = Uint32(0)
                    cute.arch.sync_threads()
                    edge = low + Uint32(OPEN)
                    for i in cutlass.range(0, hrounds, 1, unroll=1):
                        h = h0 + 32 * i + lane
                        if h < h1:
                            m = hlist[h] >> Uint32(24)
                            a = sb + Uint32(h) * Uint32(32)
                            while m != Uint32(0):
                                e = lowest_bit_index(m)
                                m = m & (m - Uint32(1))
                                k16 = lds_u32(a + e * Uint32(4)) >> Uint32(16)
                                red_add_if(
                                    hb + (k16 >> Uint32(5)) * Uint32(4), k16 >= edge
                                )
                    if tid == 0:
                        info[2] = Int32(0)
                        info[3] = Int32(0)
                    cute.arch.sync_threads()
                    self.topdown(
                        hist, Uint32(K) - above16, info, 2, wsum, tid, warp, lane
                    )
                    tb = Uint32(info[2])
                    above16 = above16 + Uint32(info[3])
                if fine != Int32(0):
                    for i in cutlass.range(0, hrounds, 1, unroll=1):
                        h = h0 + 32 * i + lane
                        if h < h1:
                            m = hlist[h] >> Uint32(24)
                            a = sb + Uint32(h) * Uint32(32)
                            while m != Uint32(0):
                                e = lowest_bit_index(m)
                                m = m & (m - Uint32(1))
                                k16 = lds_u32(a + e * Uint32(4)) >> Uint32(16)
                                red_add_if(
                                    l5 + (k16 & Uint32(31)) * Uint32(4),
                                    (k16 >= edge) & ((k16 >> Uint32(5)) == tb),
                                )
                    cute.arch.sync_threads()
                    if warp == 0:
                        digit, a5 = low_digit(low5[lane], Uint32(K) - above16, lane)
                        if lane == 0:
                            info[4] = Int32((tb << Uint32(5)) | digit)
                            info[5] = Int32(a5)
                    cute.arch.sync_threads()
                    t16 = Uint32(info[4])
                    above16 = above16 + Uint32(info[5])
                # The candidate keys at the threshold's 16-bit code, known from the
                # histograms before pass B. More than LIST_CAP of them: rank them by
                # their low 16 bits to the exact 32-bit threshold t32, and list only
                # the keys equal to it (exact FP32 ties) instead of the exact full-row
                # fallback. Same selection (key desc, index asc).
                need = Uint32(K) - above16
                n16 = Uint32(hist[ta])
                if fine != Int32(0):
                    n16 = Uint32(low5[t16 & Uint32(31)])
                # Refine 1, LIST_CAP < n16 <= LIST_BIG: pass B lists them in `hist`
                # (free until P6), then two 8-bit digits over the list give t32;
                # refine 2, more: an 11-bit then a 5-bit digit over the staged keys.
                refine = Int32(0)
                if n16 > Uint32(LIST_CAP):
                    refine = Int32(1)
                    if n16 > Uint32(LIST_BIG):
                        refine = Int32(2)
                t32 = Uint32(0)
                lst = Uint32(tlist.iterator.toint())
                lcap = Int32(LIST_CAP)
                if refine == Int32(1):
                    lst = hb
                    lcap = Int32(LIST_BIG)
                if refine == Int32(2):
                    cute.arch.sync_threads()  # (every thread has read hist / low5)
                    for b in cutlass.range_constexpr(BINS // self.t):
                        hist[tid + b * T] = Uint32(0)
                    if tid < 32:
                        low5[tid] = Uint32(0)
                    if tid == 0:
                        info[10] = Int32(0)
                        info[11] = Int32(0)
                    cute.arch.sync_threads()
                    for i in cutlass.range(0, hrounds, 1, unroll=1):
                        h = h0 + 32 * i + lane
                        if h < h1:
                            a = sb + Uint32(h) * Uint32(32)
                            nv = length - Int32(hlist[h] & Uint32(0xFFFFFF)) * 8
                            ks8 = (*lds4(a), *lds4(a + Uint32(16)))
                            for e in cutlass.range_constexpr(8):
                                k = ks8[e]
                                ok = (Int32(e) < nv) & ((k >> Uint32(16)) == t16)
                                red_add_if(
                                    hb
                                    + ((k >> Uint32(5)) & Uint32(BINS - 1)) * Uint32(4),
                                    ok,
                                )
                    cute.arch.sync_threads()
                    self.topdown(hist, need, info, 10, wsum, tid, warp, lane)
                    d1 = Uint32(info[10])
                    need1 = need - Uint32(info[11])
                    for i in cutlass.range(0, hrounds, 1, unroll=1):
                        h = h0 + 32 * i + lane
                        if h < h1:
                            a = sb + Uint32(h) * Uint32(32)
                            nv = length - Int32(hlist[h] & Uint32(0xFFFFFF)) * 8
                            ks8 = (*lds4(a), *lds4(a + Uint32(16)))
                            for e in cutlass.range_constexpr(8):
                                k = ks8[e]
                                ok = (
                                    (Int32(e) < nv)
                                    & ((k >> Uint32(16)) == t16)
                                    & (((k >> Uint32(5)) & Uint32(BINS - 1)) == d1)
                                )
                                red_add_if(l5 + (k & Uint32(31)) * Uint32(4), ok)
                    cute.arch.sync_threads()
                    if warp == 0:
                        digit, a5 = low_digit(low5[lane], need1, lane)
                        if lane == 0:
                            info[4] = Int32(
                                (t16 << Uint32(16)) | (d1 << Uint32(5)) | digit
                            )
                            info[5] = Int32(a5)
                    cute.arch.sync_threads()
                    t32 = Uint32(info[4])
                    need = need1 - Uint32(info[5])
                # Pass B: each entry's candidates above code t16 -> its mask (selected);
                # the ones at it -> tlist (key, entry << 3 | bit).
                if tid == 0:
                    info[6] = Int32(0)
                    info[8] = Int32(0)
                    info[9] = Int32(0)
                cute.arch.sync_threads()
                if refine == Int32(2):
                    # Pass B'' (refined): every valid key above code t16, or at it and
                    # above t32 -> its entry's mask; the keys equal to t32 -> tlist
                    # (key, entry << 3 | bit).
                    for i in cutlass.range(0, hrounds, 1, unroll=1):
                        h = h0 + 32 * i + lane
                        if h < h1:
                            x = hlist[h]
                            v = x & Uint32(0xFFFFFF)
                            a = sb + Uint32(h) * Uint32(32)
                            nv = length - Int32(v) * 8
                            ks8 = (*lds4(a), *lds4(a + Uint32(16)))
                            above = Uint32(0)
                            for e in cutlass.range_constexpr(8):
                                k = ks8[e]
                                k16 = k >> Uint32(16)
                                ok = Int32(e) < nv
                                above = above | (
                                    Uint32(
                                        ok & ((k16 > t16) | ((k16 == t16) & (k > t32)))
                                    )
                                    << Uint32(e)
                                )
                                if ok & (k == t32):
                                    slot = Int32(shared_fetch_add(info.iterator + 6, 1))
                                    if slot < LIST_CAP:
                                        tlist[2 * slot] = k
                                        tlist[2 * slot + 1] = Uint32(h) * Uint32(
                                            8
                                        ) + Uint32(e)
                            hlist[h] = v | (above << Uint32(24))
                else:
                    for i in cutlass.range(0, hrounds, 1, unroll=1):
                        h = h0 + 32 * i + lane
                        if h < h1:
                            x = hlist[h]
                            m = x >> Uint32(24)
                            v = x & Uint32(0xFFFFFF)
                            a = sb + Uint32(h) * Uint32(32)
                            above = Uint32(0)
                            while m != Uint32(0):
                                e = lowest_bit_index(m)
                                m = m & (m - Uint32(1))
                                k = lds_u32(a + e * Uint32(4))
                                k16 = k >> Uint32(16)
                                above = above | (Uint32(k16 > t16) << e)
                                if k16 == t16:
                                    slot = Int32(shared_fetch_add(info.iterator + 6, 1))
                                    if slot < lcap:  # (monotone in the key index)
                                        store_shared_words(
                                            lst + Uint32(slot) * Uint32(8),
                                            (k, Uint32(h) * Uint32(8) + e),
                                        )
                            hlist[h] = v | (above << Uint32(24))
                cute.arch.sync_threads()
                n = Uint32(info[6])
                if refine == Int32(1):
                    # The n listed keys at code t16 (hist pairs): digit 1 = bits 15..8,
                    # digit 2 = bits 7..0 (256-bin histograms in tlist) -> t32; the
                    # listed keys above it -> their entries' masks, the ones equal to it
                    # (exact FP32 ties) -> tlist for rank_list.
                    tlb = Uint32(tlist.iterator.toint())
                    for b in cutlass.range(tid, 2 * LIST_CAP, T, unroll=1):
                        tlist[b] = Uint32(0)
                    cute.arch.sync_threads()
                    for i in cutlass.range(tid, Int32(n), T, unroll=1):
                        k = lds_u32(hb + Uint32(i) * Uint32(8))
                        red_add_if(
                            tlb + ((k >> Uint32(8)) & Uint32(255)) * Uint32(4),
                            Uint32(1),
                        )
                    cute.arch.sync_threads()
                    if warp == 0:
                        d1, a1 = self.top256(tlb, need, lane)
                        if lane == 0:
                            info[10] = Int32(d1)
                            info[11] = Int32(a1)
                    cute.arch.sync_threads()
                    d1 = Uint32(info[10])
                    need1 = need - Uint32(info[11])
                    for i in cutlass.range(tid, Int32(n), T, unroll=1):
                        k = lds_u32(hb + Uint32(i) * Uint32(8))
                        red_add_if(
                            tlb + (Uint32(256) + (k & Uint32(255))) * Uint32(4),
                            ((k >> Uint32(8)) & Uint32(255)) == d1,
                        )
                    cute.arch.sync_threads()
                    if warp == 0:
                        d2, a2 = self.top256(tlb + Uint32(1024), need1, lane)
                        if lane == 0:
                            info[4] = Int32(
                                (t16 << Uint32(16)) | (d1 << Uint32(8)) | d2
                            )
                            info[5] = Int32(a2)
                            info[6] = Int32(0)
                    cute.arch.sync_threads()
                    t32 = Uint32(info[4])
                    need = need1 - Uint32(info[5])
                    for i in cutlass.range(tid, Int32(n), T, unroll=1):
                        kx = load_words(
                            hb + Uint32(i) * Uint32(8),
                            count=2,
                            shared=True,
                            mutable=True,
                        )
                        k = kx[0]
                        he = kx[1]
                        red_or_if(
                            hlb + (he >> Uint32(3)) * Uint32(4),
                            Uint32(1) << (Uint32(24) + (he & Uint32(7))),
                            Uint32(k > t32),
                        )
                        if k == t32:
                            slot = Int32(shared_fetch_add(info.iterator + 6, 1))
                            if slot < LIST_CAP:
                                tlist[2 * slot] = k
                                tlist[2 * slot + 1] = he
                    cute.arch.sync_threads()
                    n = Uint32(info[6])
                if n > Uint32(LIST_CAP):
                    overflow = Int32(1)
                else:
                    self.rank_list(tlist, n, need, info, tid, warp, lane)
                    tk = Uint32(info[8])
                    tx = Uint32(info[9])
                    # The listed keys selected -> their entries' masks.
                    for i in cutlass.range(tid, Int32(n), T, unroll=1):
                        k = tlist[2 * i]
                        he = tlist[2 * i + 1]
                        sel = Uint32((k > tk) | ((k == tk) & (he <= tx)))
                        red_or_if(
                            hlb + (he >> Uint32(3)) * Uint32(4),
                            Uint32(1) << (Uint32(24) + (he & Uint32(7))),
                            sel,
                        )
                    cute.arch.sync_threads()
                    # P6: the selected keys in key order into the row's words in shared
                    # memory (hist: K words, B'32: 2 N), then one coalesced copy out.
                    cnt3 = Uint32(0)
                    for i in cutlass.range(0, hrounds, 1, unroll=1):
                        h = h0 + 32 * i + lane
                        if h < h1:
                            cnt3 += Uint32(cute.arch.popc(hlist[h] >> Uint32(24)))
                    pfx, _ = self.warp_offsets(cnt3, wcnt, warp, lane)
                    # (lanes take contiguous runs of the warp's entries: one warp scan)
                    e0 = h0 + lane * hrounds
                    n6 = Uint32(0)
                    for i in cutlass.range(0, hrounds, 1, unroll=1):
                        h = e0 + i
                        if h < h1:
                            n6 += Uint32(cute.arch.popc(hlist[h] >> Uint32(24)))
                    inc6 = warp_inclusive(n6, lane)
                    pos = pfx + inc6 - n6
                    for i in cutlass.range(0, hrounds, 1, unroll=1):
                        h = e0 + i
                        if h < h1:
                            x = hlist[h]
                            m = x >> Uint32(24)
                            v = Int32(x & Uint32(0xFFFFFF))
                            a = sb + Uint32(h) * Uint32(32)
                            rbase = (
                                tstage[h] * block_rows
                                - (v * 8) // self.page * self.page
                                + v * 8
                            )
                            while m != Uint32(0):
                                e = lowest_bit_index(m)
                                m = m & (m - Uint32(1))
                                store_shared_words(
                                    hb + pos * Uint32(4), (Uint32(rbase) + e,)
                                )
                                if cutlass.const_expr(self.logical):
                                    ids[row, Int32(pos)] = Int32(Uint32(v * 8) + e)
                                pos += Uint32(1)
                    cute.arch.sync_threads()
                    ob = out.iterator.toint() + Int64(row) * Int64(K * 4)
                    for i in cutlass.range(tid * 4, K, T * 4, unroll=1):
                        store_words(ob + Int64(i) * 4, lds4(hb + Uint32(i) * Uint32(4)))
            if overflow != Int32(0):
                self.exact_full(
                    address,
                    length,
                    (out, ids, table, request, row, block_rows),
                    hist,
                    info,
                    wsum,
                    tid,
                    warp,
                    lane,
                )
            if tid == 0:
                valid[row] = Int32(K)

    # ------------------------------------------------------------------ split rows
    @cute.jit
    def cluster_cut(
        self,
        counts,
        need,
        info,
        slot: cutlass.Constexpr[int],
        totals,
        tid,
        warp,
        lane,
        bins: cutlass.Constexpr[int] = BINS,
    ):
        """`topdown` over the sum of the cluster's `counts`, alike on every CTA, and
        info[slot + 2] = the count down to the bin. The peers read `counts` and `totals`
        until the next cluster barrier."""
        per: cutlass.Constexpr = bins // self.t
        top = bins - 1 - per * tid
        mine = Uint32(0)
        for i in cutlass.range_constexpr(per):
            mine += counts[top - i]
        for i in cutlass.range_constexpr(5):
            mine += cute.arch.shuffle_sync_bfly(mine, 1 << i)
        if lane == 0:
            totals[warp] = mine
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == 0:
            x = cluster_sums(totals.iterator + lane, 1, self.clusters)[0]
            above = warp_inclusive(x, lane) - x
            hit = Int32(0)
            if (above < need) & (above + x >= need):
                hit = lane
            for i in cutlass.range_constexpr(5):  # one lane hits
                hit += cute.arch.shuffle_sync_bfly(hit, 1 << i)
            above = cute.arch.shuffle_sync(above, hit)
            first = bins - per * (32 * hit + lane + 1)
            sums = cluster_sums(counts.iterator + first, per, self.clusters)
            x = Uint32(0)
            for i in cutlass.range_constexpr(per):
                x += sums[i]
            above += warp_inclusive(x, lane) - x
            for i in cutlass.range_constexpr(per):
                c = sums[per - 1 - i]
                if (above < need) & (above + c >= need):
                    info[slot] = first + per - 1 - i
                    info[slot + 1] = Int32(above)
                    info[slot + 2] = Int32(above + c)
                above += c
        cute.arch.sync_threads()

    @cute.jit
    def split(self, args, mem, at, row, request, length, rank, thread):
        """The row over its cluster, on CTA `rank`; nonzero (on every CTA): a share did
        not fit, nothing is written."""
        logits, tops, _, table, block_rows, out, valid, ids = args
        hist, stage, hlist, tstage, tlist, wsum, wcnt, low5, info, lhist = mem
        sb, hb, _, hlb, tsb, lb = at
        tid, warp, lane = thread
        C, K, T = self.clusters, self.topk, self.t
        address, tops_address = self.places(logits, tops, info, row)
        self.pdl()
        ib = Uint32(info.iterator.toint())
        # This CTA's chunks of 8 maxima (64 keys): c0 on.
        chunks = (length + 63) // 64
        share = (chunks + C - 1) // C
        c0 = cutlass.min(rank * share, chunks)
        NC = cutlass.min(share, chunks - c0)
        first = c0 * 8  # vector
        V = (length + 7) // 8 - first
        # P1, P2: the bound, from the cluster's maxima.
        fits = Int32(share * 16 <= (self.hot_cap * 8 - LBINS) * 4)
        if fits != Int32(0):
            for j in cutlass.range(tid, NC, T, unroll=1):
                cp_async16(
                    sb + Uint32(j) * Uint32(16), tops_address + Int64(c0 + j) * 16
                )
            cp_async_wait()
            cute.arch.sync_threads()
            for j in cutlass.range(tid, NC, T, unroll=1):
                w4 = lds4(sb + Uint32(j) * Uint32(16))
                for e in cutlass.range_constexpr(8):
                    red_add_if(
                        lb + (half(w4, e) >> Uint32(LSHIFT)) * Uint32(4),
                        Int32(e) < V - j * 8,
                    )
            cute.arch.sync_threads()
            self.cluster_cut(
                lhist, Uint32(K), info, 2, wsum, tid, warp, lane, bins=LBINS
            )
            low = Uint32(info[2]) << Uint32(LSHIFT)
            if info[4] > self.share_cap:  # the bin's 16-bit codes, some columns each
                width: cutlass.Constexpr = BINS >> LSHIFT
                for j in cutlass.range(tid, NC, T, unroll=1):
                    w4 = lds4(sb + Uint32(j) * Uint32(16))
                    for e in cutlass.range_constexpr(8):
                        d = half(w4, e) - low
                        red_add_if(
                            hb + (d * Uint32(width) + tid % width) * Uint32(4),
                            (Int32(e) < V - j * 8) & (d < Uint32(1 << LSHIFT)),
                        )
                cute.arch.sync_threads()
                self.cluster_cut(
                    hist, Uint32(K - info[3]), info, 5, low5, tid, warp, lane
                )
                low += Uint32(info[5]) // Uint32(width)
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                for b in cutlass.range_constexpr(BINS // T):
                    hist[tid + b * T] = Uint32(0)
                cute.arch.sync_threads()
            low32 = low << Uint32(16)
            # P3: the share's hot vectors.
            f0, f1, rounds = self.warp_seg(NC, warp)
            cnt = Uint32(0)
            for i in cutlass.range(0, rounds, 1, unroll=1):
                j = f0 + 32 * i + lane
                if j < f1:
                    bits = self.hot_bits(
                        lds4(sb + Uint32(j) * Uint32(16)), low, V - j * 8
                    )
                    sts_u8(tsb + Uint32(j), bits)
                    cnt += Uint32(cute.arch.popc(bits))
            p0, H = self.warp_offsets(cnt, wcnt, warp, lane)
            if H > Uint32(self.share_cap):  # noqa: SIM300
                H = Uint32(0)
                if tid == 0:
                    info[10] = Int32(1)
            else:
                self.list_hot(f0, f1, rounds, p0, tsb, hlb, lane, None)
            cute.arch.sync_threads()
            # P4: their logits and block-table entries.
            h0, h1, hrounds = self.warp_seg(Int32(H), warp)
            tbase = table[0] + Int64(request) * Int64(table[1]) * 4
            for i in cutlass.range(0, hrounds, 1, unroll=1):
                h = h0 + 32 * i + lane
                if h < h1:
                    v = first + Int32(hlist[h])
                    src = address + Int64(v) * 32
                    dst = sb + Uint32(h) * Uint32(32)
                    cp_async16(dst, src)
                    cp_async16(dst + Uint32(16), src + 16)
                    cp_async4(
                        tsb + Uint32(h) * Uint32(4),
                        tbase + Int64((v * 8) // self.page) * 4,
                    )
            cp_async_wait()
            cute.arch.sync_threads()
            # P5: the candidates' histogram -> the threshold's bin over the cluster.
            for i in cutlass.range(0, hrounds, 1, unroll=1):
                h = h0 + 32 * i + lane
                if h < h1:
                    a = sb + Uint32(h) * Uint32(32)
                    v = first + Int32(hlist[h])
                    ks = [order32(w) for w in (*lds4(a), *lds4(a + Uint32(16)))]
                    m = Uint32(0)
                    for e in cutlass.range_constexpr(8):
                        ok = (ks[e] >= low32) & (v * 8 + e < length)
                        m = m | (Uint32(ok) << Uint32(e))
                    store_shared_words(a, ks[:4])
                    store_shared_words(a + Uint32(16), ks[4:])
                    hlist[h] = Uint32(v) | (m << Uint32(24))
                    while m != Uint32(0):
                        e = lowest_bit_index(m)
                        m = m & (m - Uint32(1))
                        b = distance_bin(lds_u32(a + e * Uint32(4)), low32)
                        red_add_if(hb + b * Uint32(4), Uint32(1))
            cute.arch.sync_threads()
            self.cluster_cut(hist, Uint32(K), info, 4, low5, tid, warp, lane)
            tb = Uint32(info[4])
            need = Uint32(K) - Uint32(info[5])
            # Its keys -> tlist (key, entry << 3 | bit); the masks keep those above it.
            cnt = Uint32(0)
            for i in cutlass.range(0, hrounds, 1, unroll=1):
                h = h0 + 32 * i + lane
                if h < h1:
                    x = hlist[h]
                    m = x >> Uint32(24)
                    a = sb + Uint32(h) * Uint32(32)
                    above = Uint32(0)
                    while m != Uint32(0):
                        e = lowest_bit_index(m)
                        m = m & (m - Uint32(1))
                        k = lds_u32(a + e * Uint32(4))
                        b = distance_bin(k, low32)
                        above = above | (Uint32(b > tb) << e)
                        if b == tb:
                            slot = Int32(shared_fetch_add(info.iterator + 8, 1))
                            if slot < LIST_CAP:
                                tlist[2 * slot] = k
                                tlist[2 * slot + 1] = Uint32(h) * Uint32(8) + e
                    cnt += Uint32(cute.arch.popc(above))
                    hlist[h] = (x & Uint32(0xFFFFFF)) | (above << Uint32(24))
            for i in cutlass.range_constexpr(5):
                cnt += cute.arch.shuffle_sync_bfly(cnt, 1 << i)
            if lane == 0:
                shared_add(info.iterator + 9, cnt)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            # Every CTA ranks the bin's keys of all shares (thread i: the i-th).
            n = Uint32(0)
            pos = Uint32(0)  # keys selected in the shares before this one
            nth = Uint32(0)
            source = Int32(0)
            fits = Int32(tb != Uint32(OPEN))
            for r in cutlass.range_constexpr(C):
                listed, above, full, _ = lds_peer(ib + Uint32(32), r, count=4)
                if Uint32(tid) >= n:
                    nth = Uint32(tid) - n
                    source = Int32(r)
                n += listed
                pos += above * Uint32(Int32(r) < rank)
                fits = fits & Int32(full == Uint32(0))
            fits = fits & Int32(n <= Uint32(LIST_CAP))
            if fits != Int32(0):
                k = Uint32(0)
                x = Uint32(0)
                mine = Uint32(tid) < n
                if mine:
                    k, x = lds_peer(tlist.iterator + 2 * Int32(nth), source, count=2)
                    x = x | (Uint32(source) << Uint32(16))
                    store_shared_words(hb + Uint32(tid) * Uint32(8), (k, x))
                cute.arch.sync_threads()
                before = Uint32(0)
                if mine:
                    place = Uint32(0)
                    for j in cutlass.range(0, Int32(n), 1, unroll=1):
                        kj, xj = load_words(
                            hb + Uint32(j) * Uint32(8),
                            count=2,
                            shared=True,
                            mutable=True,
                        )
                        place += Uint32((kj > k) | ((kj == k) & (xj < x)))
                    if place < need:
                        before = Uint32(source < rank)
                        entry = (x & Uint32(0xFFFF)) >> Uint32(3)
                        red_or_if(
                            hlb + entry * Uint32(4),
                            Uint32(1) << (Uint32(24) + (x & Uint32(7))),
                            Uint32(source == rank),
                        )
                for i in cutlass.range_constexpr(5):
                    before += cute.arch.shuffle_sync_bfly(before, 1 << i)
                if lane == 0:
                    shared_add(info.iterator + 11, before)
                cute.arch.sync_threads()
                pos += Uint32(info[11])
            cute.arch.cluster_arrive()  # done with the peers' shared memory
            if fits != Int32(0):
                # P6: the share's selected keys in key order.
                cnt = Uint32(0)
                for i in cutlass.range(0, hrounds, 1, unroll=1):
                    h = h0 + 32 * i + lane
                    if h < h1:
                        cnt += Uint32(cute.arch.popc(hlist[h] >> Uint32(24)))
                p0, _ = self.warp_offsets(cnt, wcnt, warp, lane)
                e0 = h0 + lane * hrounds
                cnt = Uint32(0)
                for i in cutlass.range(0, hrounds, 1, unroll=1):
                    if e0 + i < h1:
                        cnt += Uint32(cute.arch.popc(hlist[e0 + i] >> Uint32(24)))
                pos += p0 + warp_inclusive(cnt, lane) - cnt
                for i in cutlass.range(0, hrounds, 1, unroll=1):
                    h = e0 + i
                    if h < h1:
                        m = hlist[h] >> Uint32(24)
                        key = Int32(hlist[h] & Uint32(0xFFFFFF)) * 8
                        base = tstage[h] * block_rows + key % self.page
                        while m != Uint32(0):
                            e = lowest_bit_index(m)
                            m = m & (m - Uint32(1))
                            out[row, Int32(pos)] = base + Int32(e)
                            if cutlass.const_expr(self.logical):
                                ids[row, Int32(pos)] = key + Int32(e)
                            pos += Uint32(1)
                if (tid == 0) & (rank == 0):
                    valid[row] = Int32(K)
            cute.arch.cluster_wait()
        return Int32(fits == Int32(0))

    # ------------------------------------------------------------------ exact fallback
    @cute.jit
    def digit_pass(
        self,
        address,
        length,
        shift: cutlass.Constexpr[int],
        bits: cutlass.Constexpr[int],
        prefix,
        pmask,
        hist,
        tid,
    ):
        """hist[(key >> shift) & (2^bits - 1)] over the keys whose (key & pmask) ==
        prefix."""
        nq = (length + 3) // 4
        hb = Uint32(hist.iterator.toint())
        for j0 in cutlass.range(0, nq, self.t * FB_UNROLL, unroll=1):
            batch = []
            for u in cutlass.range_constexpr(FB_UNROLL):
                j = j0 + u * self.t + tid
                w4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                if j < nq:
                    w4 = load_words(address + Int64(j) * 16, count=4)
                batch.append(w4)
            for u in cutlass.range_constexpr(FB_UNROLL):
                j = j0 + u * self.t + tid
                for e in cutlass.range_constexpr(4):
                    k = order32(batch[u][e])
                    ok = (j * 4 + e < length) & ((k & pmask) == prefix)
                    red_add_if(
                        hb
                        + ((k >> Uint32(shift)) & Uint32((1 << bits) - 1)) * Uint32(4),
                        ok,
                    )

    @cute.jit
    def exact_full(self, address, length, emit_args, hist, info, wsum, tid, warp, lane):
        """The exact top-K over every key of the row (three digits of 11 / 11 / 10
        bits), then the ordered emission (ties at the threshold to the lowest
        indices)."""
        K = self.topk
        out, ids, table, request, row, block_rows = emit_args
        prefix = Uint32(0)
        pmask = Uint32(0)
        need = Uint32(K)
        for level in cutlass.range_constexpr(3):
            shift: cutlass.Constexpr = (21, 10, 0)[level]
            bits: cutlass.Constexpr = (11, 11, 10)[level]
            cute.arch.sync_threads()
            for b in cutlass.range_constexpr(BINS // self.t):
                hist[tid + b * self.t] = Uint32(0)
            if tid == 0:
                info[12] = Int32(0)
                info[13] = Int32(0)
            cute.arch.sync_threads()
            self.digit_pass(address, length, shift, bits, prefix, pmask, hist, tid)
            cute.arch.sync_threads()
            self.topdown(hist, need, info, 12, wsum, tid, warp, lane)
            d = Uint32(info[12])
            need = need - Uint32(info[13])
            prefix = prefix | (d << Uint32(shift))
            pmask = pmask | (Uint32((1 << bits) - 1) << Uint32(shift))
        threshold = prefix
        take = need  # ties at the threshold to take (the lowest indices)
        # Thread t: keys [t S, t S + S) (S a multiple of 4).
        S = ((length + self.t - 1) // self.t + 3) // 4 * 4
        k0 = cutlass.min(tid * S, length)
        k1 = cutlass.min(k0 + S, length)
        n_a = Uint32(0)
        n_t = Uint32(0)
        for j0 in cutlass.range(k0, k1, 4 * FB_UNROLL, unroll=1):
            batch = []
            for u in cutlass.range_constexpr(FB_UNROLL):
                j = j0 + 4 * u
                w4 = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                if j < k1:
                    w4 = load_words(address + Int64(j) * 4, count=4)
                batch.append(w4)
            for u in cutlass.range_constexpr(FB_UNROLL):
                j = j0 + 4 * u
                for e in cutlass.range_constexpr(4):
                    if j + e < k1:
                        k = order32(batch[u][e])
                        if k > threshold:
                            n_a += Uint32(1)
                        elif k == threshold:
                            n_t += Uint32(1)
        pa, _ = self.block_exclusive(n_a, wsum, warp, lane)
        pt, _ = self.block_exclusive(n_t, wsum, warp, lane)
        for j in cutlass.range(k0, k1, 4, unroll=1):
            w4 = load_words(address + Int64(j) * 4, count=4)
            for e in cutlass.range_constexpr(4):
                if j + e < k1:
                    k = order32(w4[e])
                    if k > threshold:
                        self.emit(
                            out,
                            ids,
                            table,
                            request,
                            row,
                            Int32(pa + cutlass.min(pt, take)),
                            j + e,
                            block_rows,
                        )
                        pa += Uint32(1)
                    elif k == threshold:
                        if pt < take:
                            self.emit(
                                out,
                                ids,
                                table,
                                request,
                                row,
                                Int32(pa + pt),
                                j + e,
                                block_rows,
                            )
                        pt += Uint32(1)
