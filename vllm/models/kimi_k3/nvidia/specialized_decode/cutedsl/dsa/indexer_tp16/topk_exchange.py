# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: SIM102
"""DCP top-k candidate exchange over NVLink and its exact merge (K3.1 DSA decode).

The default one-round merge (`nvidia/ops/dcp_topk_merge`) all-gathers every
rank's local top-N B' rows with NCCL, then selects (one kernel) and rescues
saturated rows (a second kernel). Here, instead:

  push   `IndexerLocalTopk`'s epilogue (indexer.py, `exchange`) stores its
         row's B' words into every rank's symmetric `TopkExchange` slot
         [parity, source rank, row] as NCCL-LL pairs: each 16-byte store
         carries two words and the call's epoch twice, `(w0, e, w1, e)`, so
         a reader checks each 8-byte half's epoch instead of a flag behind a
         system fence. With `LL64` each half is one 64-bit element (the word
         in the low 32 bits, the epoch in the high) of a `v2.b64` store, read
         with one 64-bit load, both relaxed at system scope: the PTX memory
         model treats a vector access as one access per element, and two
         morally strong accesses to the same 8 bytes are single-copy atomic,
         so a half whose epoch matches holds that call's word. (The 32-bit
         form stores and loads the word and the epoch as separate elements.)
         Both forms write the same bytes.
  merge  `ExchangeMerge` (one 512-thread CTA per row, launched early by PDL)
         polls the W ranks' LL words of its row, then runs the default merge's
         own select (`_make_radix_select`: the same keys, threshold and tie
         rule, so the same ids and rows in the same order), its saturation
         word and saturated-rank push (the rescue workspace of
         `init_dcp_topk_merge`, the same seq2 / flag protocol), and the
         rescue's second round in the same CTA.

`MERGE_SELECT` picks, per DCP world size and rows, the "digits" form of the
merge's first round instead (the same rows, counts, saturation word and rescue,
bit for bit; laid out for latency): warp w of the CTA owns source rank w. It
issues every LL load of that rank before it checks a tag, so each rank's words
are decoded as they land, and adds the keys to an 11-bit histogram of the
score; two digit scans (11 bits over all warps, then the low 5 bits) give the
K-th score. Ties at it are ranked by global id: by ballots against the listed
ties when there are few, else by a block-wide two-digit select of the tie ids.
Only the warp of this rank's own source then writes the rows: the default select
writes a thread's keys in thread order and this rank's N keys sit on N
consecutive flat slots (thread = slot mod 512, N <= 512), so their order is a
rotation of the slot order. A row with saturated ranks moves the round-1 keys
into the default select's thread order and runs the same rescue code.

The epoch of row t is `epoch[t] + 1` (`epoch`: per rank, bumped by the
merge after it read the row); every rank runs the same calls over the same
rows, so the epochs agree. The slot parity is the epoch's low bit: a rank can
store call n + 1's words while a peer still reads call n's.
"""

import functools
import os

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint16, Uint32, Uint64
from cutlass.cute.runtime import make_fake_stream

from vllm.cute_utils import recast_val
import vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.watchdog as wd
from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import (
    LOCAL_INDEX_BITS,
    packed_row_words,
    rescue_slots,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
    dynamic_fake,
    dynamic_view,
    stream,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import (
    batch_table,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    asm,
    at,
    load_words,
    smem_words,
    store_words,
)

TB = 512  # the merge's threads (the default select's, kernels._TB_SIZE)
_WARP = 32
# Each LL half one 64-bit access (see the module docstring); "0": the 32-bit
# form. The same bytes either way.
LL64 = True
# The merge's first round per DCP world size and rows: "digits" (see the module
# docstring) or "radix" (the default select, every other shape).
MERGE_SELECT = {32: "1-8:digits", 16: "1-8:digits", 8: "1-15:digits"}
# K31_TP32_TOPK16=1 (opt-in, default off): the DCP32 fast merge also at 9-32 rows
# (TP32 wide verify steps, 2-4 requests x q 8). Same kernel,
# grid = rows; the 1-GPU rows 0-7 of a 16/32-row merge equal the 8-row merge bit for bit.
# tk16c: provisioned when any K31_AB variant sets it (only the wide handles, rows 9-32 at
# DCP32, compile this entry; the 8-row form is "digits" either way).
from vllm.v1.worker.gpu import k31_ab as _k31_ab

if "1" in _k31_ab.values("K31_TP32_TOPK16", "0"):
    MERGE_SELECT[32] = "1-32:digits"
DIGIT_BINS = 2048  # "digits": the score's top 11 bits
DIGIT_LOW = 32  # then its low 5 bits
TIE_LOW_BITS = 10  # tie ids: a (gid bits - 10)-bit digit, then a 10-bit one
TIE_REGS = 8  # ties ranked by ballots: up to 32 per register
TABLE_CAP = 1024  # block-table columns staged in shared memory
# "digits" round 1, batch tables per DCP size (1: on): a lane's bit-plane pair and B'
# pairs are re-polled together (every pass reloads all of them) instead of one pair
# after another, so pairs landing late cost one reload round, not one each. The same
# words (bit for bit).
MERGE_SETTLE_ALL = {32: "1-8:1", 16: "1-8:1"}
# The "digits" round 1 with a warm-up pass before the real one (see
# exchange_merge_digits); 1: none.
WARM_PASSES = int("1")
EARLY_TRIGGER = "1" == "1"  # launch_dependents at the merge's start
WARM_DIAG = "0" == "1"  # diagnostic: the warm-up pass on the real words
# The "fast" form of the "digits" merge (exchange_merge_fast; one warp per source rank,
# DCP16): an exact
# value histogram (score mod FINE_BINS) and per-source (min, max, count) built as each
# source lands, one
# barrier, then every warp finds the K-th score itself (a warp-level scan of 8 values
# per lane) and counts
# its source's ties above each of this rank's ties; only this rank's warp writes the
# rows. "0": the
# "digits" form.
MERGE_FAST = "1" == "1"
# Cheap exact rescue (k31-gb300 DSA, port of k31ll2 DSA-2 R1/R1b): a saturated rank
# pushes its local keys with ord16 >= tau16 (the round-1 K-th score) by one ordered
# compaction pass when at most K qualify (else its stock local top-K); keys below
# tau16 can never be selected (the final K-th key is >= tau16), so the rescue selects
# the same set. The second round compacts its non-zero keys (at most COMPACT_CAP) in
# thread order into COMPACT_PT keys/thread and runs the same radix select: the rows
# come out in the same order as the full select over the same keys. Read at import.
CHEAP_RESCUE = os.environ.get("K31DSA_CHEAP_RESCUE", "1") == "1"
COMPACT_PT = 8
# Debug only (0 = off, kernels unchanged): device address of int64 [rows, 8] globaltimer
# stamps of the rescue path (k31-gb300 DSA harness).
RESCUE_STAMP = int(os.environ.get("K31DSA_STAMP", "0"))
# The fast merge (no rescue): its PDL wait and the next call's epoch by another warp
# than this rank's (the rows').
MERGE_EPOCH_HELPER = "1" == "1"
FINE_BINS = 1024
# the fast path's widest candidate score span (max - min); wider: block-wide digits
FINE_SPAN = FINE_BINS - 8
# DCP32 (TP32-E): the most source ranks of one merge. Above TB / 32 (16) only the "fast"
# form runs: warp w owns sources w and w + 16 (SPW = 2 sources per warp; the same keys,
# rows, order and rescue as the radix form over the 32 ranks).
MAX_WORLD = 2 * (TB // _WARP)


def bit_i32(r: int) -> int:
    """Bit r of an Int32 mask as a Python int that fits Int32 (bit 31: INT_MIN)."""
    return (1 << r) if r < 31 else -(1 << 31)


@asm()
def bar_sync(barrier, threads):
    """Named barrier `barrier` (1..15) over `threads` threads (a multiple of 32):
    wait."""
    return "bar.sync $0, $1;", "r,r,~{memory}", (Int32(barrier), Int32(threads))


@asm()
def bar_arrive(barrier, threads):
    """Named barrier `barrier`: arrive without waiting."""
    return "bar.arrive $0, $1;", "r,r,~{memory}", (Int32(barrier), Int32(threads))


@asm()
def st_u64(pointer, value):
    """st.global.u64 (debug stamps)."""
    return "st.global.u64 [$0], $1;", "l,l,~{memory}", (Int64(pointer), Int64(value))


@cute.jit
def stamp(row, tid, k: cutlass.Constexpr[int]):
    """Debug: thread 0 writes %globaltimer to stamp slot k of `row` (RESCUE_STAMP)."""
    if cutlass.const_expr(RESCUE_STAMP != 0):
        if tid == Int32(0):
            st_u64(Int64(RESCUE_STAMP) + (Int64(row) * Int64(8) + Int64(k)) * Int64(8),
                   stock_globaltimer())


@asm(Int64)
def stock_globaltimer():
    return "mov.u64 $0, %globaltimer;", "=l", ()


@asm()
def store_if(pointer, value, when):
    """st.global.b32 of `value` when `when` != 0 (predicated: no branch)."""
    code = "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.global.b32 [$0], $1; }"
    return code, "l,r,r,~{memory}", (pointer, Int32(value), Uint32(when))


@asm(Uint32)
def mbar_try_wait(pointer, phase):
    """1 once the mbarrier at `pointer` completed phase `phase` (non-blocking
    mbarrier.test_wait.parity, no
    suspend-time hint)."""
    code = (
        "{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [$1], $2; "
        "selp.u32 $0, 1, 0, p; }"
    )
    return code, "=r,r,r,~{memory}", (pointer, Int32(phase))


@asm(Uint32)
def redux_u32(value, op):
    return f"redux.sync.{op}.u32 $0, $1, 0xffffffff;", "=r,r", (Uint32(value),)


def merge_settle_all(rows, world, digits) -> bool:
    """Whether the "digits" merge of `rows` rows over `world` ranks re-polls its
    pairs together (MERGE_SETTLE_ALL)."""
    if not digits:
        return False
    return batch_table(MERGE_SETTLE_ALL.get(world, "")).get(rows, 0) == 1


def merge_select(rows, topk, local_topk, world, emit_ids) -> str:
    """The first round of the merge of `rows` rows: "digits" where
    `MERGE_SELECT` names it and the shape fits it (one warp per source rank,
    an even number of 32-pair groups per rank, a rank's keys within one 512-key
    stride, the rows only), else "radix"."""
    kind = batch_table(MERGE_SELECT.get(world, "")).get(rows, "radix")
    fits = (
        (world == TB // _WARP or (world == MAX_WORLD and MERGE_FAST))
        and local_topk % 64 == 0
        and local_topk <= TB
        and local_topk < topk < world * local_topk
        and packed_row_words(topk) >= TABLE_CAP + (1 << TIE_LOW_BITS)
    )
    return "digits" if kind == "digits" and fits and not emit_ids else "radix"


def ll_pairs(local_topk: int) -> int:
    """16-byte LL stores per B' row (two words each)."""
    return -(-packed_row_words(local_topk) // 2)


@asm()
def store_ll_pairs(pointer, w0, w1, epoch):
    """Halves (w0, epoch), (w1, epoch) as the two 64-bit elements of one 16-byte
    relaxed system-scope store (the word in each element's low 32 bits)."""
    code = (
        "{ .reg .b64 ll0, ll1; mov.b64 ll0, {$1, $3}; mov.b64 ll1, {$2, $3}; "
        "st.relaxed.sys.global.v2.b64 [$0], {ll0, ll1}; }"
    )
    operands = (pointer, Uint32(w0), Uint32(w1), Uint32(epoch))
    return code, "l,r,r,r,~{memory}", operands


@asm()
def load_ll_half(pointer):
    """(word, epoch) of one LL half: one 64-bit relaxed system-scope load."""
    code = "{ .reg .b64 ll; ld.relaxed.sys.global.b64 ll, [$2]; mov.b64 {$0, $1}, ll; }"
    return code, "=r,=r,l,~{memory}", (pointer,), (Uint32, Uint32)


def ll_load(address):
    """(word, epoch) of the LL half at `address`."""
    if LL64:
        return load_ll_half(address)
    return load_words(address, count=2, volatile=True)


@asm()
def load_ll_pair(pointer):
    """(w0, epoch, w1, epoch) of one LL store: one 16-byte relaxed system-scope
    load of its two 64-bit elements."""
    code = (
        "{ .reg .b64 ll0, ll1; ld.relaxed.sys.global.v2.b64 {ll0, ll1}, [$4]; "
        "mov.b64 {$0, $1}, ll0; mov.b64 {$2, $3}, ll1; }"
    )
    return code, "=r,=r,=r,=r,l,~{memory}", (pointer,), (Uint32,) * 4


def ll_load_pair(address):
    """(w0, epoch, w1, epoch) of the LL store at `address`."""
    if LL64:
        return load_ll_pair(address)
    return load_words(address, count=4, volatile=True)


@cute.jit
def low_digit_ballot(count: Uint32, need: Uint32, lane: Int32):
    """indexer.low_digit with the hit lane found by a ballot: over 32 bins (lane b holds
    bin b's `count`), the bin
    where the counts summed from bin 31 down reach `need`, and the count above it."""
    from .indexer import warp_inclusive

    rev = cute.arch.shuffle_sync(count, 31 - lane)
    above = warp_inclusive(rev, lane) - rev  # the bins above bin 31 - lane
    hits = ballot(above < need and above + rev >= need)
    # (no hit: lane 0, as the sum form; one lane hits when the bin holds the need)
    hit = recast_val(popc((hits & (Uint32(0) - hits)) - Uint32(1)) & Uint32(31), Int32)
    return Uint32(31) - Uint32(hit), cute.arch.shuffle_sync(above, hit)


@asm(Uint32)
def shared_fetch_add(pointer, value):
    code = "atom.shared.add.u32 $0, [$1], $2;"
    return code, "=r,r,r,~{memory}", (pointer, Uint32(value))


@asm(Uint32, pure=True)
def lanemask_lt():
    return "mov.u32 $0, %lanemask_lt;", "=r", ()


@cute.jit
def popc(x: Uint32) -> Uint32:
    return Uint32(cute.arch.popc(x))


@cute.jit
def ballot(pred) -> Uint32:
    return recast_val(cute.arch.vote_ballot_sync(pred), Uint32)


@cute.jit
def lanes_below(x: Int32) -> Uint32:
    """The lanes l with 2 l < `x`."""
    c = (x + Int32(1)) >> Int32(1)
    c = cutlass.min(cutlass.max(c, Int32(0)), Int32(32))
    m = Uint32(0xFFFFFFFF)
    if c < Int32(32):
        m = (Uint32(1) << Uint32(c)) - Uint32(1)
    return m


@cute.jit
def ll_push(dst: Int64, w0, w1, epoch: Uint32):
    """One LL store: words `w0`, `w1` tagged with `epoch`."""
    if cutlass.const_expr(LL64):
        store_ll_pairs(dst, w0, w1, epoch)
    else:
        store_words(dst, (Uint32(w0), epoch, Uint32(w1), epoch), scope="sys")


def ll_offset(j):
    """Byte offset of B' word `j` in a row's LL pairs."""
    return Int64(j >> 1) * 16 + Int64(j & 1) * 8


class TopkExchange:
    """The symmetric LL slots of the exchange over the DCP `group`: int32
    [2, W, rows, 4 * ll_pairs(N)] (parity, source rank, row, (word, epoch)
    pairs), every rank's address in `peers`, and this rank's per-row
    `epoch`. One per device, shared by every DSA layer."""

    def __init__(self, group, device, world, rank, rows, local_topk):
        import torch.distributed._symmetric_memory as symm_mem

        from vllm.models.kimi_k3.nvidia.specialized_decode.symm import peer_rendezvous

        self.world, self.rank, self.rows, self.local_topk = (
            world,
            rank,
            rows,
            local_topk,
        )
        self.pairs = ll_pairs(local_topk)
        shape = (2, world, rows, 4 * self.pairs)
        self.recv = symm_mem.empty(shape, dtype=torch.int32, device=device)
        # Peer stores only: no multicast object.
        handle = peer_rendezvous(self.recv, group)
        i64 = dict(dtype=torch.int64, device=device)
        self.peers = torch.tensor(handle.buffer_ptrs, **i64)
        self.recv.zero_()  # epoch 0 never matches (the first call's is 1)
        self.epoch = torch.zeros(rows, dtype=torch.int32, device=device)
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=group)


_EXCHANGES: dict = {}


def reserve(group, device, world, rank, rows, local_topk):
    """The device's `TopkExchange` of at least `rows` rows (collective on
    first use: every DCP rank builds its DSA layers in the same order)."""
    key = (torch.device(device), local_topk)
    ex = _EXCHANGES.get(key)
    if ex is None or ex.rows < rows:
        ex = TopkExchange(group, device, world, rank, rows, local_topk)
        _EXCHANGES[key] = ex
    return ex


@functools.cache
def build_merge(
    rows,
    topk,
    local_topk,
    world,
    block_size,
    emit_ids,
    digits=False,
    settle_all=False,
    *,
    ordered_rescue=False,
):
    """`ExchangeMerge` of `rows` rows (see the module docstring); `digits`:
    its "digits" first round (`merge_select`); `settle_all`: that round re-polls a
    lane's pairs together (`merge_settle_all`)."""
    from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import kernels as stock

    from .indexer import shared_add, shared_or, warp_inclusive

    assert world <= MAX_WORLD and local_topk < topk and block_size > 0
    assert stock._TB_SIZE == TB
    assert not digits or (
        (world == TB // _WARP or 2 * world == TB // _WARP or world == MAX_WORLD)
        and local_topk % 64 == 0
        and local_topk <= TB
        and topk < world * local_topk
        and packed_row_words(topk) >= TABLE_CAP + (1 << TIE_LOW_BITS)
        and not emit_ids
    )
    n, tb = local_topk, TB
    settle_all_pairs = bool(digits and settle_all)
    num_bins, num_warps = stock._NUM_BINS, TB // _WARP
    pairs = ll_pairs(n)
    num_r1 = world * n
    kpt = -(-num_r1 // tb)
    num_slots = rescue_slots(topk, n)
    recv_words = packed_row_words(topk)
    num_keys2 = num_r1 + num_slots * topk
    kpt2 = -(-num_keys2 // tb)
    gid_bits = stock._gid_bits(world)
    select_args = dict(topk=topk, world_size=world, emit_ids=emit_ids)
    select_args["block_size"] = block_size
    select = stock._make_radix_select(keys_per_thread=kpt, **select_args)
    rescue = stock._make_radix_select(keys_per_thread=kpt2, **select_args)
    # Two requests keep the default multi-request push and full second round.
    # The existing one-request cheap push can reorder rescued rows.
    # Preserve the native multi-request release boundary. FlashInfer
    # consumers can read physical rows before their first PDL wait.
    release_next = EARLY_TRIGGER and not ordered_rescue
    cheap = CHEAP_RESCUE and not ordered_rescue
    compact_cap = tb * COMPACT_PT
    compact = (
        stock._make_radix_select(keys_per_thread=COMPACT_PT, **select_args)
        if cheap
        else None
    )
    cheap_e = tb // (tb // _WARP)  # keys per thread per compaction chunk
    ck_words = compact_cap if cheap else 2

    @cute.jit
    def ll_word(address: Int64, epoch: Uint32) -> Uint32:
        """The word of the LL half at `address` once its tag is `epoch`."""
        word, tag = ll_load(address)
        if tag != epoch:
            start = stock._globaltimer()
            while tag != epoch:  # no back-off
                word, tag = ll_load(address)
                wd.check(start, "dsa.xchg16.ll_word", want=epoch, address=wd.addr(address))
                if stock._globaltimer() - start > Int64(stock._SPIN_TIMEOUT_NS):
                    cute.printf("DCP top-k exchange timeout epoch=%d\n", epoch)
                    stock._trap()
        return word

    @cute.jit
    def settle(address: Int64, w0, e0, w1, e1, epoch: Uint32):
        """The two words of the LL store at `address` once both halves carry
        `epoch` (`w0, e0, w1, e1`: a first load of it)."""
        bad = (e0 ^ epoch) | (e1 ^ epoch)
        if bad != Uint32(0):
            start = stock._globaltimer()
            while bad != Uint32(0):
                w0, e0, w1, e1 = ll_load_pair(address)
                bad = (e0 ^ epoch) | (e1 ^ epoch)
                wd.check(start, "dsa.xchg16.settle", want=epoch, address=wd.addr(address))
                if stock._globaltimer() - start > Int64(stock._SPIN_TIMEOUT_NS):
                    cute.printf("DCP top-k exchange timeout epoch=%d\n", epoch)
                    stock._trap()
        return w0, w1

    @cute.jit  # type: ignore[no-redef]
    def settle_all(base: Int64, plane_address: Int64, lane, pv, epoch: Uint32):
        """`settle` of a lane's B' pairs (rows 0 .. groups - 1 of `pv`, at base +
        (lane + 32 m) * 16) and its bit-plane pair (row groups, at plane_address),
        every pass reloading all of them."""
        bad = Uint32(0)
        for m in cutlass.range_constexpr(groups + 1):
            bad = bad | (pv[m, 1] ^ epoch) | (pv[m, 3] ^ epoch)
        if bad != Uint32(0):
            start = stock._globaltimer()
            while bad != Uint32(0):
                bad = Uint32(0)
                for m in cutlass.range_constexpr(groups + 1):
                    address = plane_address
                    if cutlass.const_expr(m < groups):
                        address = base + Int64(lane + Int32(32 * m)) * 16
                    w0, e0, w1, e1 = ll_load_pair(address)
                    pv[m, 0] = w0
                    pv[m, 1] = e0
                    pv[m, 2] = w1
                    pv[m, 3] = e1
                    bad = bad | (e0 ^ epoch) | (e1 ^ epoch)
                wd.check(start, "dsa.xchg16.settle_all", want=epoch)
                if stock._globaltimer() - start > Int64(stock._SPIN_TIMEOUT_NS):
                    cute.printf("DCP top-k exchange timeout epoch=%d\n", epoch)
                    stock._trap()

    @cute.jit
    def top_digit(
        counts, per_lane: cutlass.Constexpr[int], need: Uint32, warp, lane, wtot,
        info, at: cutlass.Constexpr[int],
    ):  # fmt: skip
        """The CTA over `counts` [TB * per_lane] (warp w its 32 * per_lane bins
        from 32 * per_lane * w, lane l its `per_lane` from there): the bin
        where the counts summed from the top bin down reach `need` ->
        `info[at]`, the count above it -> `info[at + 1]` (when they do).
        Returns the total count."""
        first = (warp * Int32(_WARP) + lane) * Int32(per_lane)
        if cutlass.const_expr(per_lane == 4):
            c = smem_words(counts.iterator + first)
        else:
            c = load_words(
                counts.iterator + first, count=per_lane, shared=True, mutable=True
            )
        mine = Uint32(0)
        for q in cutlass.range_constexpr(per_lane):
            mine += c[q]
        incl = warp_inclusive(mine, lane)
        total_w = cute.arch.shuffle_sync(incl, 31)
        if lane == Int32(31):
            wtot[warp] = total_w
        cute.arch.sync_threads()
        above_w = Uint32(0)
        total = Uint32(0)
        for w in cutlass.range_constexpr(num_warps):
            t = wtot[w]
            total += t
            if Int32(w) > warp:
                above_w += t
        run = above_w + (total_w - incl)  # the counts above this lane's bins
        if total >= need and run < need and run + mine >= need:
            found = Int32(-1)
            above = Uint32(0)
            for q in cutlass.range_constexpr(per_lane - 1, -1, -1):
                if found < Int32(0):
                    if run + c[q] >= need:
                        found = first + Int32(q)
                        above = run
                    run += c[q]
            info[at] = found
            info[at + 1] = Int32(above)
        cute.arch.sync_threads()
        return total

    @cute.struct
    class SharedStorage:
        hist: cute.struct.MemRange[Int32, num_bins]
        warp_totals: cute.struct.MemRange[Int32, num_warps]
        scalars: cute.struct.MemRange[Int32, 8]
        notsat: cute.struct.MemRange[Int32, MAX_WORLD]
        owner: cute.struct.MemRange[Int32, MAX_WORLD]
        prefix: cute.struct.Align[cute.struct.MemRange[Uint64, 1], 8]
        push: cute.struct.Align[cute.struct.MemRange[Int32, recv_words], 16]
        ck: cute.struct.Align[cute.struct.MemRange[Uint64, ck_words], 16]
        ctot: cute.struct.MemRange[Int32, 4]

    @cute.jit
    def cheap_compact(
        row, tid, lane, warp, hist, warp_totals, scalars, buf, logits, end, tau,
    ) -> Int32:  # fmt: skip
        """Ordered compaction of the row's local keys with ord16 >= tau into `buf`
        (B' words, ascending local id, zero-padded). Returns 1 (run the stock push
        body instead) when tau is 0 or more than K keys qualify."""
        for i in cutlass.range(tid, recv_words, tb, unroll=1):
            buf[i] = Int32(0)
        cute.arch.sync_threads()
        lt_mask = recast_val((Int32(1) << lane) - Int32(1), Uint32)
        utau = recast_val(tau, Uint32)
        running = Int32(0)
        if tau > Int32(0):
            chunk = tb * cheap_e
            for cbase in cutlass.range(0, end, chunk, unroll=1):
                if running <= Int32(topk):
                    # key cbase + e * tb + tid: its id order is (e, warp, lane),
                    # the order of the (e, warp) count entries.
                    ords = cute.make_rmem_tensor((cheap_e,), Uint32)
                    for e in cutlass.range_constexpr(cheap_e):
                        loc_idx = cbase + Int32(e * tb) + tid
                        o = Uint32(0)
                        if loc_idx < end:
                            bits = Uint32(recast_val(logits[row, loc_idx], Uint16))
                            if (bits & Uint32(0x7FFF)) <= Uint32(0x7F80):
                                o = stock._ord16(bits)
                        ords[e] = o
                    ballots = cute.make_rmem_tensor((cheap_e,), Uint32)
                    for e in cutlass.range_constexpr(cheap_e):
                        sel = ords[e] >= utau
                        ballots[e] = recast_val(cute.arch.vote_ballot_sync(sel), Uint32)
                        if lane == Int32(0):
                            hist[Int32(e * num_warps) + warp] = recast_val(
                                cute.arch.popc(ballots[e]), Int32
                            )
                    cute.arch.sync_threads()
                    cnt = hist[tid]
                    incl = stock._block_scan_inclusive(
                        cnt, lane, warp, warp_totals, num_warps
                    )
                    hist[tid] = running + incl - cnt
                    if tid == Int32(tb - 1):
                        scalars[5] = running + incl
                    cute.arch.sync_threads()
                    for e in cutlass.range_constexpr(cheap_e):
                        if ballots[e] != Uint32(0) and ords[e] >= utau:
                            pos = hist[Int32(e * num_warps) + warp] + recast_val(
                                cute.arch.popc(ballots[e] & lt_mask), Int32
                            )
                            if pos < Int32(topk):
                                l_u = recast_val(cbase + Int32(e * tb) + tid, Uint32)
                                buf[pos] = recast_val(
                                    (ords[e] << Uint32(16))
                                    | (Uint32(0xFFFF) - (l_u & Uint32(0xFFFF))),
                                    Int32,
                                )
                                if (l_u >> Uint32(16)) != Uint32(0):
                                    cute.arch.atomic_or(
                                        buf.iterator + (Int32(topk) + (pos >> Int32(5))),
                                        Int32(1) << (pos & Int32(31)),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                    running = scalars[5]
                    cute.arch.sync_threads()
        use_stock = Int32(0)
        if tau <= Int32(0) or running > Int32(topk):
            use_stock = Int32(1)
        return use_stock

    @cute.jit
    def push_local_topk(
        row, tid, lane, warp, hist, warp_totals, scalars, buf, logits, row_ends,
        slot, dcp_rank, seq2, peer_recv, peer_flags, max_rows, tau, ptab,
    ):  # fmt: skip
        """The default select's push of a saturated rank (DCPTopkSelectKernel,
        `push_local_topk`, verbatim): this rank's local top-min(K, valid)
        of `logits[row]` in the B' layout -> every rank's
        `recv[row, slot]`; then the flag."""
        end = Int32(logits.shape[1])
        if end > Int32(1 << LOCAL_INDEX_BITS):
            end = Int32(1 << LOCAL_INDEX_BITS)
        if row_ends[row] < end:
            end = row_ends[row]
        use_stock = Int32(1)
        if cutlass.const_expr(cheap):
            use_stock = cheap_compact(
                row, tid, lane, warp, hist, warp_totals, scalars, buf, logits, end, tau,
            )  # fmt: skip
        if use_stock != Int32(0):
            hist[tid] = Int32(0)
            if tid == Int32(0):
                scalars[4] = Int32(-1)
                scalars[5] = Int32(0)
            cute.arch.sync_threads()
            for loc_idx in cutlass.range(tid, end, tb, unroll=1):
                bits = Uint32(recast_val(logits[row, loc_idx], Uint16))
                if (bits & Uint32(0x7FFF)) <= Uint32(0x7F80):
                    b = Int32(stock._ord16(bits) >> Uint32(7))
                    cute.arch.atomic_add(
                        hist.iterator + b, Int32(1), sem="relaxed", scope="cta"
                    )
            cute.arch.sync_threads()
            count = hist[Int32(num_bins - 1) - tid]
            incl = stock._block_scan_inclusive(count, lane, warp, warp_totals, num_warps)
            if count > Int32(0) and incl >= Int32(topk) and incl - count < Int32(topk):
                scalars[4] = Int32(num_bins - 1) - tid
                scalars[5] = incl - count
            cute.arch.sync_threads()
            b1 = scalars[4]
            above = scalars[5]
            v = Uint32(0)
            c_gt = Int32(0)
            if b1 >= Int32(0):
                hist[tid] = Int32(0)
                cute.arch.sync_threads()
                for loc_idx in cutlass.range(tid, end, tb, unroll=1):
                    bits = Uint32(recast_val(logits[row, loc_idx], Uint16))
                    if (bits & Uint32(0x7FFF)) <= Uint32(0x7F80):
                        o = stock._ord16(bits)
                        if Int32(o >> Uint32(7)) == b1:
                            cute.arch.atomic_add(
                                hist.iterator + Int32(o & Uint32(127)),
                                Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                cute.arch.sync_threads()
                count2 = hist[Int32(num_bins - 1) - tid]
                incl2 = stock._block_scan_inclusive(
                    count2, lane, warp, warp_totals, num_warps
                )
                need2 = Int32(topk) - above
                if count2 > Int32(0) and incl2 >= need2 and incl2 - count2 < need2:
                    scalars[6] = Int32(num_bins - 1) - tid
                    scalars[7] = above + incl2 - count2
                cute.arch.sync_threads()
                v = (Uint32(b1) << Uint32(7)) | Uint32(scalars[6])
                c_gt = scalars[7]
            for i in cutlass.range(tid, recv_words, tb, unroll=1):
                buf[i] = Int32(0)
            if tid == Int32(0):
                scalars[5] = Int32(0)
            cute.arch.sync_threads()
            eq_run = Int32(0)
            gt_run = Int32(0)
            for base in cutlass.range(0, end, tb, unroll=1):
                loc_idx = base + tid
                o = Uint32(0)
                if loc_idx < end:
                    bits = Uint32(recast_val(logits[row, loc_idx], Uint16))
                    if (bits & Uint32(0x7FFF)) <= Uint32(0x7F80):
                        o = stock._ord16(bits)
                is_eq = o == v and o != Uint32(0)
                flag = Int32(0)
                if is_eq:
                    flag = Int32(1)
                if o > v:
                    flag = Int32(1 << 16)
                incl = stock._block_scan_inclusive(flag, lane, warp, warp_totals, num_warps)
                if tid == Int32(tb - 1):
                    scalars[6] = incl
                cute.arch.sync_threads()
                eq_incl = incl & Int32(0xFFFF)
                pos = Int32(-1)
                if o > v:
                    pos = gt_run + (incl >> Int32(16)) - Int32(1)
                if is_eq:
                    idx = eq_run + eq_incl - Int32(1)
                    if idx < Int32(topk) - c_gt:
                        pos = c_gt + idx
                if pos >= Int32(0):
                    l_u = recast_val(loc_idx, Uint32)
                    buf[pos] = recast_val(
                        (o << Uint32(16)) | (Uint32(0xFFFF) - (l_u & Uint32(0xFFFF))),
                        Int32,
                    )
                    if (l_u >> Uint32(16)) != Uint32(0):
                        cute.arch.atomic_or(
                            buf.iterator + (Int32(topk) + (pos >> Int32(5))),
                            Int32(1) << (pos & Int32(31)),
                            sem="relaxed",
                            scope="cta",
                        )
                eq_run += scalars[6] & Int32(0xFFFF)
                gt_run += scalars[6] >> Int32(16)
                cute.arch.sync_threads()
        row_offset = (Int64(row) * Int64(num_slots) + Int64(slot)) * Int64(
            recv_words * 4
        )
        if cutlass.const_expr(cheap):
            # The same bytes and flags, issued in parallel: thread p loads peer p's
            # slot address once into shared memory (ptab), the (peer, 16-byte
            # chunk) stores spread over the CTA, and thread p releases peer p's
            # flag (one system-scope fence + release per thread, not 16 serial
            # ones behind 16 dependent address loads).
            if tid < Int32(world):
                ptab[tid] = recast_val(
                    stock._ld_i64(peer_recv + Int64(tid) * Int64(8)) + row_offset, Uint64
                )
            cute.arch.sync_threads()
            nch = recv_words // 4
            for i in cutlass.range(tid, world * nch, tb, unroll=1):
                pr = i // Int32(nch)
                vi = i - pr * Int32(nch)
                stock._st_v4(
                    recast_val(ptab[pr], Int64) + Int64(vi) * Int64(16),
                    buf[vi * 4],
                    buf[vi * 4 + 1],
                    buf[vi * 4 + 2],
                    buf[vi * 4 + 3],
                )
            cute.arch.sync_threads()
            if tid < Int32(world):
                cute.arch.fence_acq_rel_sys()
                flag = seq2[row] + Int32(1)
                flag_offset = (Int64(dcp_rank) * Int64(max_rows) + Int64(row)) * Int64(4)
                stock._st_release_sys(
                    stock._ld_i64(peer_flags + Int64(tid) * Int64(8)) + flag_offset, flag
                )
        else:
            for p in cutlass.range_constexpr(world):
                dst = stock._ld_i64(peer_recv + Int64(p * 8)) + row_offset
                for vi in cutlass.range(tid, recv_words // 4, tb, unroll=1):
                    stock._st_v4(
                        dst + Int64(vi) * Int64(16),
                        buf[vi * 4],
                        buf[vi * 4 + 1],
                        buf[vi * 4 + 2],
                        buf[vi * 4 + 3],
                    )
            cute.arch.sync_threads()
            if tid == Int32(0):
                cute.arch.fence_acq_rel_sys()
                flag = seq2[row] + Int32(1)
                flag_offset = (Int64(dcp_rank) * Int64(max_rows) + Int64(row)) * Int64(4)
                for p in cutlass.range_constexpr(world):
                    stock._st_release_sys(
                        stock._ld_i64(peer_flags + Int64(p * 8)) + flag_offset, flag
                    )

    @cute.jit
    def rescue_rounds(
        keys, mask, num_sat, tau, row, tid, lane, warp, hist, warp_totals,
        scalars, owner, prefix_ptr, push_buf, out, req_id, block_table, rows_out,
        valid_out, dcp_rank, stride_rows, seq2, logits, row_ends, peer_recv,
        peer_flags, max_rows, rescue_recv, flags, ck, ctot,
    ):  # fmt: skip
        """The default rescue of a row whose saturated ranks are `mask` (`num_sat`
        of them; `tau`: the round-1 K-th score, `keys`: the round-1 keys in
        the default select's thread order): this rank's push when it saturated,
        then the second round over the pushed lists (both merge forms)."""
        stamp(row, tid, 0)
        if ((mask >> dcp_rank) & Int32(1)) != Int32(0):
            # The logits (IndexerScore, before IndexerLocalTopk): wait for them.
            cute.arch.griddepcontrol_wait()
            slot = recast_val(
                cute.arch.popc(
                    recast_val(mask & ((Int32(1) << dcp_rank) - Int32(1)), Uint32)
                ),
                Int32,
            )
            push_local_topk(
                row, tid, lane, warp, hist, warp_totals, scalars, push_buf, logits,
                row_ends, slot, dcp_rank, seq2, peer_recv, peer_flags, max_rows, tau,
                ck,
            )  # fmt: skip
        stamp(row, tid, 1)

        # Round 2 (the default rescue, DCPTopkRescueKernel, for this row): the
        # other ranks' round-1 keys at or above tau16 plus the saturated
        # ranks' pushed local top-K lists.
        if mask != Int32(0):
            expected = seq2[row] + Int32(1)
            if tid == Int32(0):
                k = Int32(0)
                for r in cutlass.range_constexpr(world):
                    if ((mask >> Int32(r)) & Int32(1)) != Int32(0):
                        owner[k] = Int32(r)
                        k += Int32(1)
            if (
                warp == Int32(0)
                and lane < Int32(world)
                and ((mask >> lane) & Int32(1)) != Int32(0)
            ):
                flag_addr = flags + (
                    Int64(lane) * Int64(max_rows) + Int64(row)
                ) * Int64(4)
                start = stock._globaltimer()
                while stock._ld_acquire_sys(flag_addr) != expected:
                    stock._nanosleep()
                    wd.check(start, "dsa.xchg16.rescue", src=lane, want=expected, address=wd.addr(flag_addr))
                    if stock._globaltimer() - start > Int64(stock._SPIN_TIMEOUT_NS):
                        cute.printf(
                            "DCP top-k exchange rescue timeout row=%d rank=%d\n",
                            row,
                            lane,
                        )
                        stock._trap()
            cute.arch.sync_threads()
            stamp(row, tid, 2)
            keys2 = cute.make_rmem_tensor((kpt2,), Uint64)
            row_base = rescue_recv + Int64(row) * Int64(num_slots * recv_words * 4)
            for i in cutlass.range_constexpr(kpt2):
                flat = tid + Int32(i * tb)
                key = Uint64(0)
                if flat < Int32(num_r1):
                    rank = flat // Int32(n)
                    if cutlass.const_expr(i < kpt):  # noqa: SIM102 (traced below)
                        if ((mask >> rank) & Int32(1)) == Int32(0):
                            key = keys[i]
                            if Int32(key >> Uint64(gid_bits)) < tau:
                                key = Uint64(0)
                elif flat < Int32(num_keys2):
                    s = (flat - Int32(num_r1)) // Int32(topk)
                    if s < num_sat:
                        j = flat - Int32(num_r1) - s * Int32(topk)
                        base = row_base + Int64(s) * Int64(recv_words * 4)
                        key = stock._decode_key(
                            stock._ld_u32(base + Int64(j) * Int64(4)),
                            stock._ld_u32(
                                base + Int64(Int32(topk) + (j >> Int32(5))) * Int64(4)
                            ),
                            j,
                            recast_val(owner[s], Uint32),
                            world,
                            gid_bits,
                        )
                keys2[i] = key
            stamp(row, tid, 3)
            full = Int32(1)
            if cutlass.const_expr(cheap):
                # Compact the non-zero keys in (thread, key) order: thread t' takes
                # compacted keys 8 t' .. 8 t' + 7, so the select's emission order
                # (thread, then key) is the full select's over the same keys.
                count = Int32(0)
                for i in cutlass.range_constexpr(kpt2):
                    if keys2[i] != Uint64(0):
                        count += Int32(1)
                incl = stock._block_scan_inclusive(
                    count, lane, warp, warp_totals, num_warps
                )
                if tid == Int32(tb - 1):
                    ctot[0] = incl
                cute.arch.sync_threads()
                total = ctot[0]
                if total <= Int32(compact_cap):
                    full = Int32(0)
                    pos = incl - count
                    for i in cutlass.range_constexpr(kpt2):
                        if keys2[i] != Uint64(0):
                            ck[pos] = keys2[i]
                            pos += Int32(1)
                    cute.arch.sync_threads()
                    small = cute.make_rmem_tensor((COMPACT_PT,), Uint64)
                    for i in cutlass.range_constexpr(COMPACT_PT):
                        at_ = tid * Int32(COMPACT_PT) + Int32(i)
                        v = Uint64(0)
                        if at_ < total:
                            v = ck[at_]
                        small[i] = v
                    stamp(row, tid, 6)
                    compact(
                        small, row, tid, lane, warp, hist, warp_totals, scalars,
                        prefix_ptr, out, req_id, block_table, rows_out, valid_out,
                        dcp_rank, stride_rows,
                    )  # fmt: skip
                cute.arch.sync_threads()
            stamp(row, tid, 4)
            if full != Int32(0):
                rescue(
                    keys2, row, tid, lane, warp, hist, warp_totals, scalars, prefix_ptr,
                    out, req_id, block_table, rows_out, valid_out, dcp_rank, stride_rows,
                )  # fmt: skip
            stamp(row, tid, 5)
            cute.arch.sync_threads()
            if tid == Int32(0):
                seq2[row] = expected

    @cute.kernel
    def device_kernel(
        recv: Int64,
        epoch: cute.Tensor,
        xrows: Int32,
        out: cute.Tensor,
        req_id: cute.Tensor,
        block_table: cute.Tensor,
        rows_out: cute.Tensor,
        valid_out: cute.Tensor,
        dcp_rank: Int32,
        stride_rows: Int32,
        sat_word: cute.Tensor,
        seq2: cute.Tensor,
        logits: cute.Tensor,
        row_ends: cute.Tensor,
        peer_recv: Int64,
        peer_flags: Int64,
        max_rows: Int32,
        rescue_recv: Int64,
        flags: Int64,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorage, 16)
        hist = storage.hist.get_tensor(cute.make_layout((num_bins,)))
        warp_totals = storage.warp_totals.get_tensor(cute.make_layout((num_warps,)))
        scalars = storage.scalars.get_tensor(cute.make_layout((8,)))
        notsat = storage.notsat.get_tensor(cute.make_layout((MAX_WORLD,)))
        owner = storage.owner.get_tensor(cute.make_layout((MAX_WORLD,)))
        prefix_ptr = storage.prefix.data_ptr()
        ck = storage.ck.get_tensor(cute.make_layout((ck_words,)))
        ctot = storage.ctot.get_tensor(cute.make_layout((4,)))

        # Round 1: the W ranks' B' words of this row, once their epoch landed.
        ep = epoch[row] + Int32(1)
        tag = recast_val(ep, Uint32)
        part = Int64(ep & Int32(1))
        keys = cute.make_rmem_tensor((kpt,), Uint64)
        for i in cutlass.range_constexpr(kpt):
            flat = tid + Int32(i * tb)
            key = Uint64(0)
            if flat < Int32(num_r1):
                rank = flat // Int32(n)
                j = flat - rank * Int32(n)
                slot = (part * Int64(world) + Int64(rank)) * Int64(xrows) + Int64(row)
                base = recv + slot * Int64(pairs * 16)
                word = ll_word(base + ll_offset(j), tag)
                high = ll_word(base + ll_offset(Int32(n) + (j >> Int32(5))), tag)
                key = stock._decode_key(
                    word, high, j, recast_val(rank, Uint32), world, gid_bits
                )
            keys[i] = key
        if tid < Int32(MAX_WORLD):
            notsat[tid] = Int32(0)

        sel_min = select(
            keys, row, tid, lane, warp, hist, warp_totals, scalars, prefix_ptr,
            out, req_id, block_table, rows_out, valid_out, dcp_rank, stride_rows,
        )  # fmt: skip

        # The default select's saturation word (verbatim).
        wmin = cute.arch.warp_redux_sync(sel_min, "min")
        hist[tid] = Int32(0x10000)
        cute.arch.sync_threads()
        if lane == Int32(0):
            hist[warp] = wmin
        cute.arch.sync_threads()
        tau = Int32(0x10000)
        for w in cutlass.range_constexpr(num_warps):
            if hist[w] < tau:
                tau = hist[w]
        if scalars[0] < Int32(topk):
            tau = Int32(0)
        for i in cutlass.range_constexpr(kpt):
            flat = tid + Int32(i * tb)
            if flat < Int32(num_r1):
                key = keys[i]
                above = key != Uint64(0) and Int32(key >> Uint64(gid_bits)) > tau
                ballot = recast_val(cute.arch.vote_ballot_sync(above), Uint32)
                if lane == Int32(0) and ballot != Uint32(0xFFFFFFFF):
                    notsat[flat // Int32(n)] = Int32(1)
        cute.arch.sync_threads()
        mask = Int32(0)
        for r in cutlass.range_constexpr(world):
            if notsat[r] == Int32(0):
                mask = mask | Int32(bit_i32(r))
        num_sat = recast_val(cute.arch.popc(recast_val(mask, Uint32)), Int32)
        if num_sat > Int32(num_slots):
            mask = Int32(0)
        if tid == Int32(0):
            sat_word[row] = (mask << Int32(16)) | tau
        push_buf = storage.push.get_tensor(cute.make_layout((recv_words,)))
        rescue_rounds(
            keys, mask, num_sat, tau, row, tid, lane, warp, hist, warp_totals,
            scalars, owner, prefix_ptr, push_buf, out, req_id, block_table,
            rows_out, valid_out, dcp_rank, stride_rows, seq2, logits, row_ends,
            peer_recv, peer_flags, max_rows, rescue_recv, flags, ck, ctot,
        )  # fmt: skip
        # Every thread has read this row's words: the next call's epoch.
        # Complete only after IndexerLocalTopk (PDL wait): its CTAs may still be
        # pushing to the other ranks (reading their B' rows) when this rank's
        # words have all landed, and the kernels after this one wait for this
        # grid alone; without the wait, the next layer's local select could
        # rewrite those B' rows under the tail of this one's push.
        cute.arch.griddepcontrol_wait()
        cute.arch.sync_threads()
        if tid == Int32(0):
            epoch[row] = ep

    # "digits" (merge_select): warp w owns source rank w.
    groups = n // 64  # 32-lane groups of a source rank's candidate LL pairs
    kpl = 2 * groups  # a lane's keys
    gid_mask = (1 << gid_bits) - 1
    bin_shift = gid_bits + 5  # a key's 11-bit score digit
    tie_bins = 1 << TIE_LOW_BITS
    # The "fast" form (exchange_merge_fast); at 32 ranks the only digits form (its ties
    # are ranked by lists, not the digits form's 11-bit tie digit).
    fast = bool(digits and MERGE_FAST and world in (num_warps, 2 * num_warps))
    spw = world // num_warps if fast else 1  # source ranks per warp
    assert not digits or world <= num_warps or fast
    if digits:
        # Four score bins and two tie bins per thread; an 11-bit tie digit.
        assert 4 * tb == DIGIT_BINS and 2 * tb == tie_bins
        assert fast or gid_bits - TIE_LOW_BITS <= 11

    @cute.kernel
    def exchange_merge_digits(
        recv: Int64,
        epoch: cute.Tensor,
        xrows: Int32,
        out: cute.Tensor,
        req_id: cute.Tensor,
        block_table: cute.Tensor,
        rows_out: cute.Tensor,
        valid_out: cute.Tensor,
        dcp_rank: Int32,
        stride_rows: Int32,
        sat_word: cute.Tensor,
        seq2: cute.Tensor,
        logits: cute.Tensor,
        row_ends: cute.Tensor,
        peer_recv: Int64,
        peer_flags: Int64,
        max_rows: Int32,
        rescue_recv: Int64,
        flags: Int64,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorage, 16)
        hist = storage.hist.get_tensor(cute.make_layout((num_bins,)))
        warp_totals = storage.warp_totals.get_tensor(cute.make_layout((num_warps,)))
        scalars = storage.scalars.get_tensor(cute.make_layout((8,)))
        owner = storage.owner.get_tensor(cute.make_layout((MAX_WORLD,)))
        prefix_ptr = storage.prefix.data_ptr()
        ck = storage.ck.get_tensor(cute.make_layout((ck_words,)))
        ctot = storage.ctot.get_tensor(cute.make_layout((4,)))
        push_buf = storage.push.get_tensor(cute.make_layout((recv_words,)))
        counts = smem.allocate_tensor(Uint32, cute.make_layout(DIGIT_BINS), 16)
        low = smem.allocate_tensor(Uint32, cute.make_layout(DIGIT_LOW), 16)
        # 0-1: the score's bin, 3-5: v, take, ties at v, 6: own ties, 7: listed
        # ties, 8-11: the tie select's two digits, 12: the saturated ranks.
        info = smem.allocate_tensor(Int32, cute.make_layout(16), 16)
        wtot = smem.allocate_tensor(Uint32, cute.make_layout(num_warps), 16)
        ties = smem.allocate_tensor(Uint32, cute.make_layout(num_r1), 16)
        # This rank's ties at v (compacted) and, per own tie, the listed ties above it.
        own_ties = smem.allocate_tensor(Uint32, cute.make_layout(kpl * _WARP), 16)
        wcount = smem.allocate_tensor(Uint32, cute.make_layout(num_warps), 16)
        tie_rank = smem.allocate_tensor(Uint32, cute.make_layout(kpl * _WARP), 16)
        # The rescue's push buffer (used after both) holds the block-table row
        # and the tie select's low-digit counts.
        table = cute.make_tensor(push_buf.iterator, cute.make_layout(TABLE_CAP))
        tie_low = cute.make_tensor(  # noqa: F841 (kept: same traced IR)
            cute.recast_ptr(push_buf.iterator + TABLE_CAP, dtype=Uint32),
            cute.make_layout(tie_bins),
        )

        if cutlass.const_expr(release_next):
            # The successor (the sparse core) may launch now: its prologue (q rows,
            # mailbox addresses, barriers)
            # overlaps this merge; it reads rows_out / valid_out only after its own
            # griddepcontrol.wait, i.e. after
            # this grid completes.
            cute.arch.griddepcontrol_launch_dependents()
        # Round 1: source rank ``warp``'s LL pairs, every load issued before
        # any tag check.
        ep = epoch[row] + Int32(1)
        tag = recast_val(ep, Uint32)
        part = Int64(ep & Int32(1))
        srank = warp
        if cutlass.const_expr(world < num_warps):
            if warp >= Int32(world):  # a spare warp: this rank's own source
                srank = dcp_rank
        slot = (part * Int64(world) + Int64(srank)) * Int64(xrows) + Int64(row)
        base = recv + slot * Int64(pairs * 16)
        raw = []
        for m in cutlass.range_constexpr(groups):
            raw.append(ll_load_pair(base + Int64(lane + Int32(32 * m)) * 16))
        # The bit-plane pairs (lane m < groups holds pair m; the others reload
        # the last one).
        plane_pair = Int32(n // 2) + cutlass.min(lane, Int32(groups - 1))
        plane_address = base + Int64(plane_pair) * 16
        praw = ll_load_pair(plane_address)
        # The request's block-table row, in registers until the keys are in.
        rq = req_id[row]
        cols = Int32(block_table.shape[1])
        staged = cols <= Int32(TABLE_CAP)
        tv = []
        for c in cutlass.range_constexpr(TABLE_CAP // tb):
            e = Int32(c * tb) + tid
            value = Int32(0)
            if staged and e < cols:
                value = block_table[rq, e]
            tv.append(value)
        for b in cutlass.range(tid, DIGIT_BINS, tb, unroll=1):
            counts[b] = Uint32(0)
        if tid < Int32(DIGIT_LOW):
            low[tid] = Uint32(0)
        if tid == Int32(0):
            info[7] = Int32(0)
            info[12] = Int32(0)
        if tid < Int32(kpl * _WARP):
            tie_rank[tid] = Uint32(0)
        for i in cutlass.range(Int32(n) + tid, rows_out.shape[1], tb, unroll=1):
            rows_out[row, i] = Int32(-1)
        cute.arch.sync_threads()

        keys = cute.make_rmem_tensor((kpl,), Uint64)
        mask = Int32(0)
        num_sat = Int32(0)
        tau = Int32(0)
        if cutlass.const_expr(settle_all_pairs):
            pv = cute.make_rmem_tensor((groups + 1, 4), Uint32)
            for m in cutlass.range_constexpr(groups):
                for k in cutlass.range_constexpr(4):
                    pv[m, k] = raw[m][k]
            for k in cutlass.range_constexpr(4):
                pv[groups, k] = praw[k]
        # WARM_PASSES 2: the round-1 code below first runs once on the slot's stale
        # words while the ranks' words
        # are in flight (no global store, no rescue). One code copy: a dynamic loop.
        passes = WARM_PASSES if settle_all_pairs else 1
        for pss in cutlass.range(passes, unroll=1):
            real = pss == Int32(passes - 1)
            if cutlass.const_expr(settle_all_pairs):
                if real or WARM_DIAG:
                    settle_all(base, plane_address, lane, pv, tag)
                pw0, pw1 = pv[groups, 0], pv[groups, 2]
            else:
                pw0, pw1 = settle(
                    plane_address, praw[0], praw[1], praw[2], praw[3], tag
                )
            lt = lanemask_lt()
            me = recast_val(lane, Uint32)
            source = recast_val(srank, Uint32)
            for m in cutlass.range_constexpr(groups):
                if cutlass.const_expr(settle_all_pairs):
                    w0, w1 = pv[m, 0], pv[m, 2]
                else:
                    w0, w1 = settle(
                        base + Int64(lane + Int32(32 * m)) * 16, raw[m][0], raw[m][1],
                        raw[m][2], raw[m][3], tag,
                    )  # fmt: skip
                p0 = cute.arch.shuffle_sync(pw0, m)
                p1 = cute.arch.shuffle_sync(pw1, m)
                high = p0
                if lane >= Int32(16):
                    high = p1
                j = Int32(64 * m) + Int32(2) * lane  # w0's B' slot (w1's: j + 1)
                keys[2 * m] = stock._decode_key(w0, high, j, source, world, gid_bits)
                keys[2 * m + 1] = stock._decode_key(
                    w1, high, j + Int32(1), source, world, gid_bits
                )
            if cutlass.const_expr(world < num_warps):
                if warp >= Int32(world):  # spare warps hold no candidate
                    for k in cutlass.range_constexpr(kpl):
                        keys[k] = Uint64(0)
            for k in cutlass.range_constexpr(kpl):
                key = keys[k]
                if key != Uint64(0):
                    shared_add(counts.iterator + Uint32(key >> Uint64(bin_shift)), 1)
            for c in cutlass.range_constexpr(TABLE_CAP // tb):
                table[Int32(c * tb) + tid] = tv[c]
            cute.arch.sync_threads()

            # The K-th key's 11-bit score digit (when there are K keys).
            total = top_digit(counts, 4, Uint32(topk), warp, lane, wtot, info, 0)
            full = total >= Uint32(topk)
            # Its low 5 bits: the K-th score v, the ties at v to take, all of them.
            v = Uint32(0)
            take = Uint32(0)
            ties_at = Uint32(0)
            if full:
                b1 = Uint32(info[0])
                need1 = Uint32(topk) - Uint32(info[1])
                for k in cutlass.range_constexpr(kpl):
                    key = keys[k]
                    if key != Uint64(0) and Uint32(key >> Uint64(bin_shift)) == b1:
                        d = Uint32(key >> Uint64(gid_bits)) & Uint32(DIGIT_LOW - 1)
                        shared_add(low.iterator + d, 1)
                cute.arch.sync_threads()
                if warp == Int32(0):
                    digit, above2 = low_digit_ballot(low[lane], need1, lane)
                    if lane == Int32(0):
                        info[3] = Int32((b1 << Uint32(5)) | digit)
                        info[4] = Int32(need1 - above2)
                        info[5] = Int32(low[digit])
                cute.arch.sync_threads()
                v = Uint32(info[3])
                take = Uint32(info[4])
                ties_at = Uint32(info[5])

            # Rank ``warp``'s saturation (every key present and above v), and the
            # ties at v by inverted global id (when only some are taken).
            all_above = Uint32(1)
            for k in cutlass.range_constexpr(kpl):
                key = keys[k]
                if key == Uint64(0) or Uint32(key >> Uint64(gid_bits)) <= v:
                    all_above = Uint32(0)
            sat = ballot(all_above != Uint32(0)) == Uint32(0xFFFFFFFF)
            if lane == Int32(0) and sat:
                shared_or(info.iterator + 12, Uint32(1) << recast_val(warp, Uint32))
            partial = full and take < ties_at
            # Each own tie's index in own_ties (own warp).
            slots = cute.make_rmem_tensor((kpl,), Uint32)
            if partial:
                # The warp's ties at v, in its own region of `ties` (kpl x 32 words: no
                # atomics), their count in wcount[warp].
                off = Uint32(0)
                for k in cutlass.range_constexpr(kpl):
                    key = keys[k]
                    m_tie = ballot(
                        key != Uint64(0) and Uint32(key >> Uint64(gid_bits)) == v
                    )
                    pos = off + popc(m_tie & lt)
                    slots[k] = pos
                    if ((m_tie >> me) & Uint32(1)) != Uint32(0):
                        inv = Uint32(key & Uint64(gid_mask))
                        ties[warp * Int32(kpl * _WARP) + Int32(pos)] = inv
                        if warp == dcp_rank:
                            own_ties[Int32(pos)] = inv
                    off += popc(m_tie)
                if lane == Int32(0):
                    wcount[warp] = off
                    if warp == dcp_rank:
                        info[6] = Int32(off)
            cute.arch.sync_threads()

            # The saturated ranks and the K-th score: the default select's word.
            mask = info[12]
            num_sat = recast_val(cute.arch.popc(recast_val(mask, Uint32)), Int32)
            if num_sat > Int32(num_slots):
                mask = Int32(0)
            tau = recast_val(v, Int32)
            if not real:  # the warm-up pass: never the rescue
                mask = Int32(0)

            if tid == Int32(0) and real:
                sat_word[row] = (mask << Int32(16)) | tau
            if mask == Int32(0):  # (else the rescue below writes the row)
                # Ties partly taken: each own tie's count of listed ties with a larger
                # inverted id (a smaller global id); taken when it is under `take`. Warp
                # w counts its slice of the list, lane o own tie o (32 per pass).
                if partial:
                    ko = info[6]
                    i0 = warp * Int32(kpl * _WARP)  # this warp's region of ties
                    i1 = i0 + Int32(wcount[warp])
                    for o0 in cutlass.range(0, ko, _WARP, unroll=1):
                        o = o0 + lane
                        mine = Uint32(0xFFFFFFFF)
                        if o < ko:
                            mine = own_ties[o]
                        above_c = Uint32(0)
                        for i in cutlass.range(i0, i1, unroll=1):
                            if ties[i] > mine:
                                above_c += Uint32(1)
                        if o < ko and above_c != Uint32(0):
                            shared_add(tie_rank.iterator + o, above_c)
                    cute.arch.sync_threads()

                # This rank's selected keys -> its KV rows, in the default select's
                # order:
                # its own source's warp alone.
                if warp == dcp_rank:
                    taken = cute.make_rmem_tensor((kpl,), Uint32)
                    for k in cutlass.range_constexpr(kpl):
                        taken[k] = Uint32(1)
                    if partial:
                        for k in cutlass.range_constexpr(kpl):
                            key = keys[k]
                            if (
                                key != Uint64(0)
                                and Uint32(key >> Uint64(gid_bits)) == v
                            ):
                                taken[k] = Uint32(0)
                                if tie_rank[Int32(slots[k])] < take:
                                    taken[k] = Uint32(1)
                    bits = cute.make_rmem_tensor((kpl,), Uint32)
                    locs = cute.make_rmem_tensor((kpl,), Int32)
                    for k in cutlass.range_constexpr(kpl):
                        key = keys[k]
                        chosen = key != Uint64(0)
                        if full:
                            chosen = (
                                chosen
                                and Uint32(key >> Uint64(gid_bits)) >= v
                                and taken[k] != Uint32(0)
                            )
                        gid = Uint32(gid_mask) - Uint32(key & Uint64(gid_mask))
                        local = recast_val(gid // Uint32(world), Int32)
                        locs[k] = local
                        bits[k] = ballot(chosen and local // Int32(block_size) < cols)
                    total_own = Uint32(0)
                    for k in cutlass.range_constexpr(kpl):
                        total_own += popc(bits[k])
                    # The default select's order is thread order (thread = flat slot mod
                    # TB): when
                    # this rank's slots wrap a multiple of TB, slots j >= jw come first.
                    jw = Int32(tb) - (dcp_rank * Int32(n)) % Int32(tb)
                    wrap = jw < Int32(n)
                    before_jw = Uint32(0)
                    for m in cutlass.range_constexpr(groups):
                        for e in cutlass.range_constexpr(2):
                            below = lanes_below(jw - Int32(64 * m + e))
                            before_jw += popc(bits[2 * m + e] & below)
                    run = Uint32(0)
                    for m in cutlass.range_constexpr(groups):
                        for e in cutlass.range_constexpr(2):
                            k = 2 * m + e
                            rank = (
                                run
                                + popc(bits[2 * m] & lt)
                                + popc(bits[2 * m + 1] & lt)
                            )
                            if cutlass.const_expr(e == 1):
                                rank += (bits[2 * m] >> me) & Uint32(1)
                            if ((bits[k] >> me) & Uint32(1)) != Uint32(0):
                                j = Int32(64 * m + e) + Int32(2) * lane
                                pos = rank
                                if wrap:
                                    if j >= jw:
                                        pos = rank - before_jw
                                    else:
                                        pos = rank + total_own - before_jw
                                local = locs[k]
                                block = local // Int32(block_size)
                                page = Int32(0)
                                if staged:  # noqa: SIM108 (a conditional global load)
                                    page = table[block]
                                else:
                                    page = block_table[rq, block]
                                if real:
                                    rows_out[row, Int32(pos)] = page * stride_rows + (
                                        local - block * Int32(block_size)
                                    )
                        for e in cutlass.range_constexpr(2):
                            run += popc(bits[2 * m + e])
                    if real:
                        for i in cutlass.range(
                            Int32(total_own) + lane, Int32(n), _WARP, unroll=1
                        ):
                            rows_out[row, i] = Int32(-1)
                    if lane == Int32(0) and real:
                        valid_out[row] = Int32(total_own)
            if not real:  # back to the state the real pass starts from
                for b in cutlass.range(tid, DIGIT_BINS, tb, unroll=1):
                    counts[b] = Uint32(0)
                if tid < Int32(DIGIT_LOW):
                    low[tid] = Uint32(0)
                if tid == Int32(0):
                    info[6] = Int32(0)
                    info[7] = Int32(0)
                    info[12] = Int32(0)
                if tid < Int32(kpl * _WARP):
                    tie_rank[tid] = Uint32(0)
                cute.arch.sync_threads()

        # The next call's epoch, as in the radix form (the rescue below reads no
        # exchange slot).
        cute.arch.griddepcontrol_wait()
        cute.arch.sync_threads()
        if tid == Int32(0):
            epoch[row] = ep
        if mask != Int32(0):
            # Saturated ranks: the radix form's rescue writes the row (round 1
            # wrote none), after the rest so that the common path's code runs
            # straight through. It takes the round-1 keys in the default select's
            # thread order (thread t's i-th: flat slot t + TB i), moved through
            # ``ties`` (its tie list unread here) 32 bits at a time.
            skeys = cute.make_rmem_tensor((kpt,), Uint64)
            for h in cutlass.range_constexpr(2):
                for m in cutlass.range_constexpr(groups):
                    for e in cutlass.range_constexpr(2):
                        flat = warp * Int32(n) + Int32(64 * m + e) + Int32(2) * lane
                        if warp < Int32(world):
                            ties[flat] = Uint32(keys[2 * m + e] >> Uint64(32 * h))
                cute.arch.sync_threads()
                for u in cutlass.range_constexpr(kpt):
                    flat = tid + Int32(u * tb)
                    word = Uint64(0)
                    if flat < Int32(num_r1):
                        word = Uint64(ties[flat])
                    if cutlass.const_expr(h == 0):
                        skeys[u] = word
                    else:
                        skeys[u] = skeys[u] | (word << Uint64(32))
                if cutlass.const_expr(h == 0):
                    cute.arch.sync_threads()
            rescue_rounds(
                skeys, mask, num_sat, tau, row, tid, lane, warp, hist, warp_totals,
                scalars, owner, prefix_ptr, push_buf, out, req_id, block_table,
                rows_out, valid_out, dcp_rank, stride_rows, seq2, logits, row_ends,
                peer_recv, peer_flags, max_rows, rescue_recv, flags, ck, ctot,
            )  # fmt: skip

    if fast:
        assert FINE_BINS % 256 == 0 and n % 64 == 0 and FINE_SPAN + 8 <= 4 * 256

    @cute.jit
    def move_to_thread_order(keys, ties, tid, lane, warp):
        """The round-1 keys (warp w: source w's, slot 64 m + 2 lane + e in keys[2 m +
        e]) in the default select's
        thread order (thread t's i-th: flat slot t + TB i), moved through `ties` 32
        bits at a time."""
        skeys = cute.make_rmem_tensor((kpt,), Uint64)
        for h in cutlass.range_constexpr(2):
            for q in cutlass.range_constexpr(spw):  # warp w's sources w + 16 q
                for m in cutlass.range_constexpr(groups):
                    for e in cutlass.range_constexpr(2):
                        flat = (
                            (warp + Int32(q * num_warps)) * Int32(n)
                            + Int32(64 * m + e)
                            + Int32(2) * lane
                        )
                        ties[flat] = Uint32(
                            keys[q * kpl + 2 * m + e] >> Uint64(32 * h)
                        )
            cute.arch.sync_threads()
            for u in cutlass.range_constexpr(kpt):
                flat = tid + Int32(u * tb)
                word = Uint64(0)
                if flat < Int32(num_r1):
                    word = Uint64(ties[flat])
                if cutlass.const_expr(h == 0):
                    skeys[u] = word
                else:
                    skeys[u] = skeys[u] | (word << Uint64(32))
            if cutlass.const_expr(h == 0):
                cute.arch.sync_threads()
        return skeys

    @cute.jit
    def decode_keys(keys, pv, lane, warp, off: cutlass.Constexpr[int] = 0):
        """keys[off + 2 m + e]: the select key of source rank `warp`'s B' slot 64 m +
        2 lane + e (pv: its landed
        LL pairs, the bit-plane pair last; `warp`: the source rank)."""
        pw0, pw1 = pv[groups, 0], pv[groups, 2]
        source = recast_val(warp, Uint32)
        for m in cutlass.range_constexpr(groups):
            p0 = cute.arch.shuffle_sync(pw0, m)
            p1 = cute.arch.shuffle_sync(pw1, m)
            high = p0
            if lane >= Int32(16):
                high = p1
            j = Int32(64 * m) + Int32(2) * lane
            keys[off + 2 * m] = stock._decode_key(
                pv[m, 0], high, j, source, world, gid_bits
            )
            keys[off + 2 * m + 1] = stock._decode_key(
                pv[m, 2], high, j + Int32(1), source, world, gid_bits
            )

    @cute.jit
    def list_own_ties(keys, v, own_tie, otm, oti, info, lane, partial):
        """This rank's warp: otm[k] the lanes whose key k has score v, oti[k] its index
        among them (key
        order); when `partial`, their inverted ids -> own_tie and how many ->
        info[4]."""
        lt = lanemask_lt()
        base_o = Uint32(0)
        for k in cutlass.range_constexpr(kpl):
            key = keys[k]
            otm[k] = ballot(key != Uint64(0) and Uint32(key >> Uint64(gid_bits)) == v)
            oti[k] = base_o + popc(otm[k] & lt)
            if partial != Int32(0):
                if ((otm[k] >> recast_val(lane, Uint32)) & Uint32(1)) != Uint32(0):
                    own_tie[Int32(oti[k])] = Uint32(key & Uint64(gid_mask))
            base_o += popc(otm[k])
        if lane == Int32(0):
            info[4] = Int32(base_o)

    @cute.kernel
    def exchange_merge_fast(
        recv: Int64,
        epoch: cute.Tensor,
        xrows: Int32,
        out: cute.Tensor,
        req_id: cute.Tensor,
        block_table: cute.Tensor,
        rows_out: cute.Tensor,
        valid_out: cute.Tensor,
        dcp_rank: Int32,
        stride_rows: Int32,
        sat_word: cute.Tensor,
        seq2: cute.Tensor,
        logits: cute.Tensor,
        row_ends: cute.Tensor,
        peer_recv: Int64,
        peer_flags: Int64,
        max_rows: Int32,
        rescue_recv: Int64,
        flags: Int64,
    ):
        """The "digits" merge (warp w owns source rank w; the same rows, counts,
        saturation word, rescue and
        epochs, bit for bit) with little left after the last source lands:

        - as its source lands, each warp adds its keys to `fine` (an exact count per
        score value, the value
          mod FINE_BINS) and its (min, max, count) to `stats`; this rank's warp also
          looks up its KV rows;
        - after the last source, this rank's warp alone finds the K-th score v (lane l
        sums the 8 values
          [top - 8 l - 7, top - 8 l], top the largest score rounded up to 7 mod 8, and a
          warp scan finds the
          lane where the counts from the top reach K; rounds of 256 values, exact while
          max - min <=
          FINE_SPAN) and the saturated ranks (from the stats), and tells the other
          warps: done, the ties at
          v (partly taken: every warp lists its ties' inverted ids), the rescue, or the
          block-wide digits (a
          wider span);
        - this rank's warp writes its rows in the "digits" form's order: a tie of its
        own at v is taken iff
          fewer than `take` listed ties have a larger inverted id (a smaller global
          id)."""
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorage, 16)
        hist = storage.hist.get_tensor(cute.make_layout((num_bins,)))
        warp_totals = storage.warp_totals.get_tensor(cute.make_layout((num_warps,)))
        scalars = storage.scalars.get_tensor(cute.make_layout((8,)))
        owner = storage.owner.get_tensor(cute.make_layout((MAX_WORLD,)))
        prefix_ptr = storage.prefix.data_ptr()
        ck = storage.ck.get_tensor(cute.make_layout((ck_words,)))
        ctot = storage.ctot.get_tensor(cute.make_layout((4,)))
        push_buf = storage.push.get_tensor(cute.make_layout((recv_words,)))
        counts = smem.allocate_tensor(Uint32, cute.make_layout(DIGIT_BINS), 16)
        low = smem.allocate_tensor(Uint32, cute.make_layout(DIGIT_LOW), 16)
        info = smem.allocate_tensor(Int32, cute.make_layout(16), 16)
        wtot = smem.allocate_tensor(Uint32, cute.make_layout(num_warps), 16)
        ties = smem.allocate_tensor(Uint32, cute.make_layout(num_r1), 16)
        fine = smem.allocate_tensor(Uint32, cute.make_layout(FINE_BINS), 16)
        stats = smem.allocate_tensor(Uint32, cute.make_layout(4 * world), 16)
        # this rank's ties at v (inverted ids)
        own_tie = smem.allocate_tensor(Uint32, cute.make_layout(n), 16)
        # per own tie: listed ties above it
        tie_rank = smem.allocate_tensor(Uint32, cute.make_layout(n), 16)
        # The rescue's push buffer (used after the rows) holds the block-table row.
        table = cute.make_tensor(push_buf.iterator, cute.make_layout(TABLE_CAP))

        if cutlass.const_expr(release_next):
            cute.arch.griddepcontrol_launch_dependents()
        ep = epoch[row] + Int32(1)
        tag = recast_val(ep, Uint32)
        part = Int64(ep & Int32(1))
        # Warp w's sources w + 16 q (q < spw): every LL load of both issued first.
        bases = []
        planes = []
        pvs = []
        plane_pair = Int32(n // 2) + cutlass.min(lane, Int32(groups - 1))
        for q in cutlass.range_constexpr(spw):
            src_q = warp + Int32(q * num_warps)
            slot = (part * Int64(world) + Int64(src_q)) * Int64(xrows) + Int64(row)
            base_q = recv + slot * Int64(pairs * 16)
            pv_q = cute.make_rmem_tensor((groups + 1, 4), Uint32)
            for m in cutlass.range_constexpr(groups):
                w0, e0, w1, e1 = ll_load_pair(
                    base_q + Int64(lane + Int32(32 * m)) * 16
                )
                pv_q[m, 0] = w0
                pv_q[m, 1] = e0
                pv_q[m, 2] = w1
                pv_q[m, 3] = e1
            plane_q = base_q + Int64(plane_pair) * 16
            w0, e0, w1, e1 = ll_load_pair(plane_q)
            pv_q[groups, 0] = w0
            pv_q[groups, 1] = e0
            pv_q[groups, 2] = w1
            pv_q[groups, 3] = e1
            bases.append(base_q)
            planes.append(plane_q)
            pvs.append(pv_q)
        rq = req_id[row]
        cols = Int32(block_table.shape[1])
        staged = cols <= Int32(TABLE_CAP)
        for c in cutlass.range_constexpr(TABLE_CAP // tb):
            e = Int32(c * tb) + tid
            value = Int32(0)
            if staged and e < cols:
                value = block_table[rq, e]
            table[e] = value
        for b in cutlass.range(tid, DIGIT_BINS, tb, unroll=1):
            counts[b] = Uint32(0)
        for b in cutlass.range(tid, FINE_BINS, tb, unroll=1):
            fine[b] = Uint32(0)
        if tid < Int32(DIGIT_LOW):
            low[tid] = Uint32(0)
        if tid < Int32(n):
            tie_rank[tid] = Uint32(0)
        for i in cutlass.range(tid, rows_out.shape[1], tb, unroll=1):
            rows_out[row, i] = Int32(-1)
        cute.arch.sync_threads()

        for q in cutlass.range_constexpr(spw):
            # Source rank ``warp + 16 q``'s keys, once landed.
            pv = pvs[q]
            settle_all(bases[q], planes[q], lane, pv, tag)
            # The value histogram and the stats, from the raw B' words (score: the
            # high half; 0: no key).
            lo = Uint32(0xFFFFFFFF)
            hi = Uint32(0)
            cnt = Uint32(0)
            for m in cutlass.range_constexpr(groups):
                for e in cutlass.range_constexpr(2):
                    w_ = pv[m, 2 * e]
                    if w_ != Uint32(0):
                        sc = w_ >> Uint32(16)
                        shared_add(fine.iterator + (sc & Uint32(FINE_BINS - 1)), 1)
                        if sc < lo:
                            lo = sc
                        if sc > hi:
                            hi = sc
                        cnt += Uint32(1)
            lo = redux_u32(lo, "min")
            hi = redux_u32(hi, "max")
            cnt = redux_u32(cnt, "add")
            if lane == Int32(0):
                store_words(
                    stats.iterator + Int32(4) * (warp + Int32(q * num_warps)),
                    (lo, hi, cnt, cnt),
                    shared=True,
                )
        # This rank's source is warp own_warp's source own_q (spw 1: warp dcp_rank).
        own_warp = dcp_rank
        own_q = Int32(0)
        if cutlass.const_expr(spw > 1):
            own_q = dcp_rank // Int32(num_warps)
            own_warp = dcp_rank - own_q * Int32(num_warps)
        own = warp == own_warp
        keys = cute.make_rmem_tensor((spw * kpl,), Uint64)
        # This rank's keys (spw 1: keys itself).
        okeys = keys
        if cutlass.const_expr(spw > 1):
            okeys = cute.make_rmem_tensor((kpl,), Uint64)
        # This rank's warp: its keys and their KV rows (before the last source lands).
        rowv = cute.make_rmem_tensor((kpl,), Int32)
        # ballot: the key is there and its block in the table
        inbm = cute.make_rmem_tensor((kpl,), Uint32)
        if own:
            for q in cutlass.range_constexpr(spw):
                decode_keys(
                    keys, pvs[q], lane, warp + Int32(q * num_warps), q * kpl
                )
            if cutlass.const_expr(spw > 1):
                for k in cutlass.range_constexpr(kpl):
                    okeys[k] = keys[k]
                    if own_q != Int32(0):
                        okeys[k] = keys[kpl + k]
            for k in cutlass.range_constexpr(kpl):
                key = okeys[k]
                gid = Uint32(gid_mask) - Uint32(key & Uint64(gid_mask))
                local = recast_val(gid // Uint32(world), Int32)
                block = local // Int32(block_size)
                ok = key != Uint64(0) and block < cols
                page = Int32(0)
                if ok:
                    if staged:  # noqa: SIM108 (a conditional global load)
                        page = table[block]
                    else:
                        page = block_table[rq, block]
                rowv[k] = page * stride_rows + (local - block * Int32(block_size))
                inbm[k] = ballot(ok)
        if own:
            bar_sync(1, tb)
        else:
            bar_arrive(1, tb)
            # (while this rank's warp finds v: the keys for the ties, the rescue or the
            # digits)
            for q in cutlass.range_constexpr(spw):
                decode_keys(
                    keys, pvs[q], lane, warp + Int32(q * num_warps), q * kpl
                )

        # This rank's warp: the K-th score v, the keys above it, the ties at it; the
        # saturated ranks.
        v = Uint32(0)
        above = Uint32(0)
        ties_at = Uint32(0)
        mask = Int32(0)
        full = Int32(0)
        partial = Int32(0)
        mode = Int32(0)  # 0: the rows, 1: the rescue, 2: the block-wide digits
        # this rank's warp: its keys at v (ballot per key)
        otm = cute.make_rmem_tensor((kpl,), Uint32)
        oti = cute.make_rmem_tensor((kpl,), Uint32)  # and their index in own_tie
        x_lo = Uint32(0xFFFFFFFF)
        x_cnt = Uint32(0)
        if own:
            x_hi = Uint32(0)
            if lane < Int32(world):
                s4 = smem_words(stats.iterator + Int32(4) * lane)
                x_lo, x_hi, x_cnt = s4[0], s4[1], s4[2]
            gmin = redux_u32(x_lo, "min")
            gmax = redux_u32(x_hi, "max")
            total = redux_u32(x_cnt, "add")
            if total >= Uint32(topk):
                full = Int32(1)
            if full != Int32(0):
                if gmax - gmin <= Uint32(FINE_SPAN):
                    # Lane l: the 8 values [top - 256 r - 8 l - 7, top - 256 r - 8 l].
                    # Every key is within
                    # [gmin, gmax], gmax - gmin <= FINE_SPAN: the bins (value mod
                    # FINE_BINS) of these values
                    # hold exactly their keys (the values past gmax or below gmin:
                    # none), and four rounds
                    # reach gmin.
                    top = recast_val(gmax | Uint32(7), Int32)
                    carried = Uint32(0)
                    found = Int32(0)
                    for r in cutlass.range(0, FINE_BINS // 256, unroll=1):
                        if found == Int32(0):
                            first = top - r * Int32(256) - Int32(8) * lane - Int32(7)
                            at8 = recast_val(first, Uint32) & Uint32(FINE_BINS - 1)
                            ca = smem_words(fine.iterator + at8)
                            cb = smem_words(fine.iterator + (at8 + Uint32(4)))
                            s8 = (
                                (ca[0] + ca[1])
                                + (ca[2] + ca[3])
                                + ((cb[0] + cb[1]) + (cb[2] + cb[3]))
                            )
                            incl = warp_inclusive(s8, lane)
                            # the keys above this lane's values
                            run = carried + incl - s8
                            hits = ballot(
                                run < Uint32(topk) and run + s8 >= Uint32(topk)
                            )
                            if hits != Uint32(0):
                                hl = recast_val(
                                    popc((hits & (Uint32(0) - hits)) - Uint32(1)), Int32
                                )
                                c8 = (
                                    ca[0],
                                    ca[1],
                                    ca[2],
                                    ca[3],
                                    cb[0],
                                    cb[1],
                                    cb[2],
                                    cb[3],
                                )
                                fv = Int32(0)
                                fa = Uint32(0)
                                ft = Uint32(0)
                                got = Int32(0)
                                for qq in cutlass.range_constexpr(7, -1, -1):
                                    if got == Int32(0) and run + c8[qq] >= Uint32(topk):
                                        fv = first + Int32(qq)
                                        fa = run
                                        ft = c8[qq]
                                        got = Int32(1)
                                    run += c8[qq]
                                v = recast_val(cute.arch.shuffle_sync(fv, hl), Uint32)
                                above = cute.arch.shuffle_sync(fa, hl)
                                ties_at = cute.arch.shuffle_sync(ft, hl)
                                found = Int32(1)
                            else:
                                carried += cute.arch.shuffle_sync(incl, 31)
                else:
                    mode = Int32(2)
            if mode == Int32(0):
                satmin = Uint32(0)
                if x_cnt == Uint32(n):
                    satmin = x_lo
                mask = recast_val(ballot(lane < Int32(world) and satmin > v), Int32)
                num_sat0 = recast_val(cute.arch.popc(recast_val(mask, Uint32)), Int32)
                if num_sat0 > Int32(num_slots):
                    mask = Int32(0)
                if mask != Int32(0):
                    mode = Int32(1)
                if lane == Int32(0):
                    sat_word[row] = (mask << Int32(16)) | recast_val(v, Int32)
            if full != Int32(0) and Uint32(topk) - above < ties_at:
                partial = Int32(1)
            if mode == Int32(0) and full != Int32(0):
                list_own_ties(okeys, v, own_tie, otm, oti, info, lane, partial)
            if lane == Int32(0):
                info[0] = mode
                info[1] = mask
                info[2] = recast_val(v, Int32)
                info[3] = partial
            bar_arrive(2, tb)
        else:
            bar_sync(2, tb)
            mode = info[0]
            mask = info[1]
            v = Uint32(info[2])
            partial = info[3]

        if mode == Int32(2):
            # A wider span: the block-wide 11-bit + 5-bit digits (every warp), then the
            # saturated ranks.
            for k in cutlass.range_constexpr(spw * kpl):
                key = keys[k]
                if key != Uint64(0):
                    shared_add(counts.iterator + Uint32(key >> Uint64(bin_shift)), 1)
            cute.arch.sync_threads()
            top_digit(counts, 4, Uint32(topk), warp, lane, wtot, info, 4)
            b1 = Uint32(info[4])
            need1 = Uint32(topk) - Uint32(info[5])
            for k in cutlass.range_constexpr(spw * kpl):
                key = keys[k]
                if key != Uint64(0) and Uint32(key >> Uint64(bin_shift)) == b1:
                    d = Uint32(key >> Uint64(gid_bits)) & Uint32(DIGIT_LOW - 1)
                    shared_add(low.iterator + d, 1)
            cute.arch.sync_threads()
            if warp == Int32(0):
                digit, above2 = low_digit_ballot(low[lane], need1, lane)
                if lane == Int32(0):
                    info[6] = Int32((b1 << Uint32(5)) | digit)
                    info[7] = Int32(need1 - above2)
                    info[8] = Int32(low[digit])
            cute.arch.sync_threads()
            v = Uint32(info[6])
            above = Uint32(topk) - Uint32(info[7])
            ties_at = Uint32(info[8])
            full = Int32(1)
            y_lo = Uint32(0xFFFFFFFF)
            y_cnt = Uint32(0)
            if lane < Int32(world):
                s4 = smem_words(stats.iterator + Int32(4) * lane)
                y_lo, y_cnt = s4[0], s4[2]
            satmin = Uint32(0)
            if y_cnt == Uint32(n):
                satmin = y_lo
            mask = recast_val(ballot(lane < Int32(world) and satmin > v), Int32)
            num_sat1 = recast_val(cute.arch.popc(recast_val(mask, Uint32)), Int32)
            if num_sat1 > Int32(num_slots):
                mask = Int32(0)
            if tid == Int32(0):
                sat_word[row] = (mask << Int32(16)) | recast_val(v, Int32)
            if Uint32(topk) - above < ties_at:
                partial = Int32(1)
            if mask == Int32(0):
                if own:
                    list_own_ties(okeys, v, own_tie, otm, oti, info, lane, partial)
                cute.arch.sync_threads()
        num_sat = recast_val(cute.arch.popc(recast_val(mask, Uint32)), Int32)
        tau = recast_val(v, Int32)
        if mask == Int32(0):
            lt = lanemask_lt()
            me = recast_val(lane, Uint32)
            if partial != Int32(0):
                # Every warp: its source's ties at v (inverted ids) compacted into its
                # region of `ties`; per
                # tie of this rank (lane o: own tie o), how many of them have a larger
                # inverted id (a smaller
                # global id), into tie_rank.
                region = warp * Int32(spw * n)
                n_w = Uint32(0)
                for k in cutlass.range_constexpr(spw * kpl):
                    key = keys[k]
                    tmk = ballot(
                        key != Uint64(0) and Uint32(key >> Uint64(gid_bits)) == v
                    )
                    if ((tmk >> me) & Uint32(1)) != Uint32(0):
                        ties[region + Int32(n_w + popc(tmk & lt))] = Uint32(
                            key & Uint64(gid_mask)
                        )
                    n_w += popc(tmk)
                cute.arch.sync_warp()
                n_ot = info[4]
                for o0 in cutlass.range(0, n_ot, _WARP, unroll=1):
                    o = o0 + lane
                    x_o = Uint32(0xFFFFFFFF)
                    if o < n_ot:
                        x_o = own_tie[o]
                    cnt_o = Uint32(0)
                    for t0 in cutlass.range(0, Int32(n_w), 4, unroll=2):
                        y4 = smem_words(ties.iterator + (region + t0))
                        for q in cutlass.range_constexpr(4):
                            if t0 + Int32(q) < Int32(n_w) and y4[q] > x_o:
                                cnt_o += Uint32(1)
                    if o < n_ot and cnt_o != Uint32(0):
                        shared_add(tie_rank.iterator + o, cnt_o)
                if own:
                    bar_sync(3, tb)
                else:
                    bar_arrive(3, tb)
            # This rank's selected keys -> its KV rows, in the default select's order:
            # its own warp alone.
            if own:
                bits = cute.make_rmem_tensor((kpl,), Uint32)
                if full != Int32(0):
                    take = Uint32(topk) - above
                    for k in cutlass.range_constexpr(kpl):
                        bits[k] = otm[k]
                    if partial != Int32(0):
                        rk = cute.make_rmem_tensor((kpl,), Uint32)
                        for k in cutlass.range_constexpr(kpl):
                            rk[k] = tie_rank[Int32(oti[k]) % Int32(n)]
                        for k in cutlass.range_constexpr(kpl):
                            bits[k] = otm[k] & ballot(rk[k] < take)
                    for k in cutlass.range_constexpr(kpl):
                        gt = ballot(Uint32(okeys[k] >> Uint64(gid_bits)) > v)
                        bits[k] = (gt | bits[k]) & inbm[k]
                else:
                    for k in cutlass.range_constexpr(kpl):
                        bits[k] = inbm[k]
                total_own = Uint32(0)
                for k in cutlass.range_constexpr(kpl):
                    total_own += popc(bits[k])
                # The default select's order is thread order (thread = flat slot mod
                # TB): slot order, or, when this
                # rank's slots wrap a multiple of TB, slots j >= jw first.
                jw = Int32(tb) - (dcp_rank * Int32(n)) % Int32(tb)
                run2 = Uint32(0)
                if jw >= Int32(n):
                    row_ptr = at(rows_out, row, 0)
                    for m in cutlass.range_constexpr(groups):
                        b0, b1_ = bits[2 * m], bits[2 * m + 1]
                        mine0 = (b0 >> me) & Uint32(1)
                        pos0 = run2 + popc(b0 & lt) + popc(b1_ & lt)
                        store_if(row_ptr + Int32(pos0), rowv[2 * m], mine0)
                        store_if(
                            row_ptr + Int32(pos0 + mine0),
                            rowv[2 * m + 1],
                            (b1_ >> me) & Uint32(1),
                        )
                        run2 += popc(b0) + popc(b1_)
                else:
                    before_jw = Uint32(0)
                    for m in cutlass.range_constexpr(groups):
                        for e in cutlass.range_constexpr(2):
                            below = lanes_below(jw - Int32(64 * m + e))
                            before_jw += popc(bits[2 * m + e] & below)
                    for m in cutlass.range_constexpr(groups):
                        for e in cutlass.range_constexpr(2):
                            k = 2 * m + e
                            rank = (
                                run2
                                + popc(bits[2 * m] & lt)
                                + popc(bits[2 * m + 1] & lt)
                            )
                            if cutlass.const_expr(e == 1):
                                rank += (bits[2 * m] >> me) & Uint32(1)
                            if ((bits[k] >> me) & Uint32(1)) != Uint32(0):
                                j = Int32(64 * m + e) + Int32(2) * lane
                                pos = rank + total_own - before_jw
                                if j >= jw:
                                    pos = rank - before_jw
                                rows_out[row, Int32(pos)] = rowv[k]
                        for e in cutlass.range_constexpr(2):
                            run2 += popc(bits[2 * m + e])
                if lane == Int32(0):
                    valid_out[row] = Int32(total_own)
                # The next call's epoch, after IndexerLocalTopk (see the radix form):
                # every warp read its
                # source's words before the first barrier.
                if cutlass.const_expr(not MERGE_EPOCH_HELPER):
                    cute.arch.griddepcontrol_wait()
                    if lane == Int32(0):
                        epoch[row] = ep
            if cutlass.const_expr(MERGE_EPOCH_HELPER):
                # The same wait and epoch, by the next rank's warp instead (off this
                # rank's warp's path to its
                # rows): it is past barrier 2 (or the digits' barriers), so every warp
                # has read its source's words.
                if warp == (own_warp + Int32(1)) % Int32(num_warps):
                    cute.arch.griddepcontrol_wait()
                    if lane == Int32(0):
                        epoch[row] = ep
        else:
            # Saturated ranks: the radix form's rescue writes the row.
            cute.arch.griddepcontrol_wait()
            cute.arch.sync_threads()
            if tid == Int32(0):
                epoch[row] = ep
            skeys = move_to_thread_order(keys, ties, tid, lane, warp)
            rescue_rounds(
                skeys, mask, num_sat, tau, row, tid, lane, warp, hist, warp_totals,
                scalars, owner, prefix_ptr, push_buf, out, req_id, block_table,
                rows_out, valid_out, dcp_rank, stride_rows, seq2, logits, row_ends,
                peer_recv, peer_flags, max_rows, rescue_recv, flags, ck, ctot,
            )  # fmt: skip

    merge_kernel = exchange_merge_digits if digits else device_kernel
    if fast:
        merge_kernel = exchange_merge_fast

    @cute.jit
    def host_entrypoint(
        recv: Int64,
        epoch: cute.Tensor,
        xrows: Int32,
        out: cute.Tensor,
        req_id: cute.Tensor,
        block_table: cute.Tensor,
        rows_out: cute.Tensor,
        valid_out: cute.Tensor,
        dcp_rank: Int32,
        stride_rows: Int32,
        sat_word: cute.Tensor,
        seq2: cute.Tensor,
        logits: cute.Tensor,
        row_ends: cute.Tensor,
        peer_recv: Int64,
        peer_flags: Int64,
        max_rows: Int32,
        rescue_recv: Int64,
        flags: Int64,
        s,
    ):
        merge_kernel(
            recv, epoch, xrows, out, req_id, block_table, rows_out, valid_out,
            dcp_rank, stride_rows, sat_word, seq2, logits, row_ends, peer_recv,
            peer_flags, max_rows, rescue_recv, flags,
        ).launch(
            grid=(rows, 1, 1), block=(tb, 1, 1), stream=s, use_pdl=True
        )  # fmt: skip

    return host_entrypoint


@functools.cache
def compile_merge(
    rows, topk, local_topk, world, block_size, emit_ids, device, digits=False,
    settle_all=False, *, ordered_rescue=False,
):  # fmt: skip
    """The compiled `ExchangeMerge` of `rows` rows (shared by every layer)."""
    args = rows, topk, local_topk, world, block_size, emit_ids
    entry = build_merge(*args, digits, settle_all, ordered_rescue=ordered_rescue)
    i32 = torch.int32
    vec, mat = dynamic_fake(1, i32), dynamic_fake(2, i32)
    with torch.accelerator.device_index(device):
        return cute.compile(
            entry,
            Int64(0),
            vec,
            Int32(1),
            mat,
            vec,
            mat,
            mat,
            vec,
            Int32(0),
            Int32(1),
            vec,
            vec,
            dynamic_fake(2, torch.bfloat16),
            vec,
            Int64(0),
            Int64(0),
            Int32(1),
            Int64(0),
            Int64(0),
            make_fake_stream(),
        )


class ExchangeMerge:
    """Host side of the exchange merge of one (rows, block size)."""

    def __init__(
        self,
        exchange,
        workspace,
        rows,
        topk,
        block_size,
        emit_ids=False,
        *,
        ordered_rescue=False,
    ):
        assert rows <= exchange.rows and rows <= workspace.max_rows
        assert (workspace.topk, workspace.local_topk) == (topk, exchange.local_topk)
        assert (workspace.world_size, workspace.rank) == (exchange.world, exchange.rank)
        self.exchange, self.ws, self.rows = exchange, workspace, rows
        args = rows, topk, exchange.local_topk, exchange.world, block_size, emit_ids
        self.select = merge_select(*args[:4], emit_ids)
        digits = self.select == "digits"
        settle_all = merge_settle_all(rows, exchange.world, digits)
        if ordered_rescue:
            from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import index_planes

            if not (
                rows in (16, 24, 32)
                and exchange.world == 16
                and exchange.local_topk == 192
                and topk == 2048
                and index_planes() == 1
                and not emit_ids
                and LL64
                and MERGE_FAST
                and CHEAP_RESCUE
                and not RESCUE_STAMP
            ):
                raise RuntimeError("Expected a two- to four-request DCP16 exchange")
            self.select = "digits"
            digits, settle_all = True, True
        self.kernel = compile_merge(
            *args,
            exchange.recv.device.index,
            digits,
            settle_all,
            ordered_rescue=ordered_rescue,
        )
        self.emit_ids = emit_ids

    def __call__(
        self, logits, row_ends, req_id, block_table, stride_rows, rows_out,
        valid_out, ids_out=None,
    ):  # fmt: skip
        """Every rank's pushed B' rows of the `rows` rows -> this rank's
        compacted KV rows `rows_out` [rows, >= K], counts `valid_out`
        and, compiled with `emit_ids`, the global ids `ids_out` [rows, K].
        `logits` / `row_ends`: this rank's (a saturated rank re-reads
        its row), bounded as the default merge's (`_bound_logits`)."""
        ex, ws, rows = self.exchange, self.ws, self.rows
        assert rows_out.shape[0] >= rows and valid_out.shape[0] >= rows
        assert (ids_out is not None) == self.emit_ids
        out = ids_out if ids_out is not None else rows_out
        self.kernel(
            Int64(ex.recv.data_ptr()),
            dynamic_view(ex.epoch),
            Int32(ex.rows),
            dynamic_view(out),
            dynamic_view(req_id),
            dynamic_view(block_table),
            dynamic_view(rows_out),
            dynamic_view(valid_out),
            Int32(ex.rank),
            Int32(stride_rows),
            dynamic_view(ws.sat_word),
            dynamic_view(ws.seq2),
            dynamic_view(logits),
            dynamic_view(row_ends),
            Int64(ws.peer_recv.data_ptr()),
            Int64(ws.peer_flags.data_ptr()),
            Int32(ws.max_rows),
            Int64(ws.recv.data_ptr()),
            Int64(ws.flags.data_ptr()),
            stream(row_ends.device),
        )
