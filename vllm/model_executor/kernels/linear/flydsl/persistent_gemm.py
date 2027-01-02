# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 GEMM for long prefill chunks on gfx950: ``out[M, N] = x[M, K] @ weight[N, K].T``, FP32 accumulation, no bias.

At the board's power cap the time of a GEMM is its energy, so the tile is as large as the registers of a CU allow: a larger
tile moves fewer bytes from the L2 and beyond per FLOP.

- One workgroup per CU stays for the whole call and claims tiles. A tile is ``2 * 16 * mf`` rows of x by
  ``n_waves * 16 * nf`` rows of the weight; a wave owns ``mf * nf`` MFMAs of 16x16x32 per K step of 32. Its accumulators
  are pinned: the first ``agpr`` to AGPRs, the rest to VGPRs, which run at the same rate.
- The operands stream through LDS by buffer loads into it, a 128-byte line of K 64 per row, so that no request to the L2
  is half a line. A block is 16 rows of K 64 (2 KiB) and has two slots, for the even and the odd stage of K 64.
- A step is K 32: ``mf`` groups of ``nf`` MFMAs, one group per x fragment. The barrier of a step is ``ahead`` groups before
  its end. Every read of a slot is before one barrier, its refill is issued in the next step, and has landed by the
  barrier of the step after that:
      x of stage k+1       issued in step 2k,    first read at the end of step 2k+1, after that step's barrier
      weight of stage k+2  issued in step 2k+1,  first read in step 2k+3, after the barrier of step 2k+2
- The loop body is two stages, four steps, so slots and register roles are fixed at compile time.
- The result leaves through the LDS: a wave writes 16 rows of 64 columns as one block and reads it back with eight
  consecutive lanes on one 128-byte line of the output. Stored straight from the MFMA's layout, 16 consecutive lanes hold
  16 rows, and every store splits into 64 requests. The stores are non-temporal: the L2 is for the operands.
- Meanwhile the next tile's first loads run. They fill every slot but x's odd one, which the result passes through.
- Tiles that share operands run on one XCD: each XCD owns whole tile rows and walks them about ``group_m`` at a time. The
  XCDs sweep the weight in the same order, so that they also share it beyond their L2s. A counter per XCD hands out its
  tiles; an XCD that has finished its own takes from the others, since under a power cap the XCDs differ in clock.
- No workgroup waits for another: with fewer CUs than workgroups the late ones find the counters used up.
- A long call is several launches, two sweeps of the weight each: the XCDs drift apart in a sweep, since they differ in
  clock, and a launch lines them up again. Where a launch would hold few tiles per CU, the call stays one.
- The XCD count is read from the device and the counters are allocated per call; no count is fixed here.
- Every tile is full: one that would hang over the last row or column moves back into the operand, and computes some rows
  or columns that its neighbour computes as well, to the same bits. So no access needs a mask or a bound.
- Descriptors are based at the tile, so 32-bit offsets never span an operand or an output, whatever their size.
"""

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as rocdl_ods
from flydsl.expr import arith, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

FRAG = 16  # rows of an operand fragment, 16 x 32 elements: one operand of an MFMA
STAGE_K = 64  # K elements per 128-byte line
BLOCK = 2048  # bytes of 16 rows x K 64
M_WAVES = 2
LDS_BYTES = 160 * 1024
K_MULTIPLE = 2 * STAGE_K  # the loop body
COUNTER_BYTES = 64  # a counter per cache line
NON_TEMPORAL = 2
SLICE_SWEEPS = 2  # sweeps of the weight per launch
SLICE_TILES_PER_CU = 32  # the least that a launch of so many sweeps must hold


@dataclass(frozen=True)
class Tile:
    mf: int = 12  # x fragments per wave
    nf: int = 8  # weight fragments per wave
    n_waves: int = 2  # 2: one wave per SIMD, 4: two
    group_m: int = 4  # tile rows an XCD walks together
    agpr: int = 64  # accumulators in AGPRs; two waves per SIMD leave 256 registers a wave, used as VGPRs
    ahead: int = 3  # x fragments read ahead of their MFMAs, and the groups after a step's barrier
    load_groups: int = 9  # groups over which a step issues its loads

    @property
    def waves(self):
        return M_WAVES * self.n_waves

    @property
    def m(self):
        return M_WAVES * self.mf * FRAG

    @property
    def n(self):
        return self.n_waves * self.nf * FRAG

    @property
    def lds(self):
        return 2 * (M_WAVES * self.mf + self.n_waves * self.nf) * BLOCK

    def check(self):
        per_load = self.waves // 2
        if self.n_waves not in (2, 4) or self.nf % 4 or self.mf % self.n_waves or self.mf % per_load or self.lds > LDS_BYTES:
            raise ValueError(f"unsupported tile {self}")
        # A step closes its load batch before its barrier, which counts the batches in flight.
        if not 1 <= self.ahead <= self.mf - 4 or not 1 <= self.load_groups <= self.mf - self.ahead:
            raise ValueError(f"unsupported schedule {self}")
        return self


def _i32(value):
    return fx.Int32(value).ir_value()


def _lds_ptr(byte_addr):
    return fx.to_llvm_ptr(fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Shared), fx.Int64(byte_addr)))


def _read_frag(byte_addr):
    return llvm.load(T.vec(4, T.i32), _lds_ptr(byte_addr), alignment=16)


def _rsrc(addr):
    """Descriptor at ``addr`` that bounds nothing: no tile leaves its operand."""
    ptr = fx.inttoptr(fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global, 1), addr)
    return fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(ptr, num_records_bytes=fx.Int64(0xFFFFFFFF)))


def _asm(text):
    llvm.InlineAsmOp(None, [], text, "~{memory}", has_side_effects=True)


def _barrier():
    _asm("s_barrier")


def _mfma(cls, b, a, c):
    # Operands swapped (weight first), so that a lane holds four consecutive N of one M row. Inline assembly pins the
    # accumulator's register file and keeps the emission order.
    return llvm.InlineAsmOp(
        T.vec(4, T.f32), [b, a, c], "v_mfma_f32_16x16x32_bf16 $0, $1, $2, $0", f"={cls},v,v,0", has_side_effects=True
    ).result


def _hwreg(reg, bits):
    text = f"s_getreg_b32 $0, hwreg({reg}, 0, {bits})"
    return fx.Int32(llvm.InlineAsmOp(T.i32, [], text, "=s", has_side_effects=True).result)


def _lane():
    """This lane, computed where it stands: what derives from it is not kept in registers across the loop before."""
    text = "v_mbcnt_lo_u32_b32 $0, -1, 0\n\tv_mbcnt_hi_u32_b32 $0, -1, $0"
    return fx.Int32(llvm.InlineAsmOp(T.i32, [], text, "=v", has_side_effects=True).result)


# A word in the LDS from one wave to the others. The barrier intrinsic orders no memory access for the compiler, so the
# accesses are volatile, and the writer waits for its write before it goes on.
def _post(byte_addr, value):
    llvm.store(_i32(value), _lds_ptr(byte_addr), alignment=4, volatile_=True)
    _asm("s_waitcnt lgkmcnt(0)")


def _collect(byte_addr):
    word = llvm.load(T.i32, _lds_ptr(byte_addr), alignment=4, volatile_=True)
    return fx.Int32(rocdl.readfirstlane(T.i32, word))


def _next_turn(counters, xcd):
    # LLVM merges the atomics of a wave's lanes when they share an address, and then waits for the answer at once. An
    # address from a vector register, which it cannot know to be shared, leaves the wait to the first use.
    addr = counters + fx.Int64(xcd) * COUNTER_BYTES
    addr = llvm.InlineAsmOp(T.i64, [fx.as_ir_value(addr)], "", "=v,0", has_side_effects=True).result
    ptr = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4)
    return fx.atomic_add(fx.inttoptr(ptr, fx.Int64(addr)), fx.Int32(1), syncscope="agent")


def _tile_id(turn, xcd, xcds, tiles):
    """The tile of an XCD's turn, or -1 when it has no such turn."""
    owned = tiles // xcds + (xcd < tiles % xcds).select(fx.Int32(1), fx.Int32(0))
    return ((turn >= 0) & (turn < owned)).select(turn * xcds + xcd, fx.Int32(-1))


@flyc.jit
def _claim(counters, xcd, xcds, tiles, tries_left):
    """A tile of this XCD, else of the next XCD that has one, else -1."""
    found, owner = fx.Int32(-1), fx.Int32(xcd)
    while (found < 0) & (tries_left > 0):
        found = _tile_id(_next_turn(counters, owner), owner, xcds, tiles)
        owner = (owner + 1) % xcds
        tries_left = tries_left - 1
    return found


def _place(pid, tm, tn, xcds, group):
    """Tile (row, column) of tile `pid`, which is turn ``pid // xcds`` of XCD ``pid % xcds``: every XCD owns
    ``tm // xcds`` whole tile rows, in groups of at most `group` that differ by one row at most, and sweeps the columns
    group by group, so the XCDs read the same columns at a time. The remaining rows go to the XCDs by columns, a
    contiguous run each."""

    def positive(value):
        return (value < 1).select(fx.Int32(1), value)

    per = tm // xcds
    main = per * xcds * tn
    owned = positive(per)
    groups = (owned + (group - 1)) // group
    low, extra = owned // groups, owned % groups
    split = extra * (low + 1) * tn
    turn = pid // xcds
    tall = turn < split
    size = tall.select(low + 1, low)
    rest = tall.select(turn, turn - split)
    before = tall.select(fx.Int32(0), extra * (low + 1)) + rest // (size * tn) * size
    inside = rest % (size * tn)
    row, col = pid % xcds * per + before + inside % size, inside // size

    left = positive(tm - per * xcds)
    tail = pid - main
    share = left * tn // xcds
    run = (tail < share * xcds).select(tail % xcds * share + tail // xcds, tail)
    owns = pid < main
    return owns.select(row, per * xcds + run % left), owns.select(col, run // left)


@dataclass
class _Operand:
    """One operand of a tile, and what all tiles share of it."""

    addr: object  # of the tile
    soff: list  # row offset of each load of this wave
    voff: list  # row and column of each lane, for the four stages of a body

    def rsrc(self, ahead=0):
        return _rsrc(self.addr + ahead)


class _Steps:
    """Emits steps of K 32. Plain Python over IR values: nothing here branches on a runtime value.

    FlyDSL takes an object from before a branch or a loop that is called in it for a result of it, so each region makes
    its own."""

    def __init__(self, tile, lds, wave, x, weight, rd):
        self.t = tile
        self.lds_wave = lds + wave * (BLOCK // 2)
        self.op, self.rd = {"a": x, "b": weight}, rd
        self.frags = {"a": tile.mf, "b": tile.nf}
        self.region = {"a": 0, "b": 2 * M_WAVES * tile.mf * BLOCK}
        self.aux = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)

    def read(self, op, step, i):
        """Fragment i of this wave for a step: LDS is laid out [part of the tile][slot][block]."""
        slot, half_k = step // 2 % 2, step % 2
        return _read_frag(self.rd[op][half_k] + (slot * self.frags[op] + i) * BLOCK)

    def load(self, rsrc, op, stage, t):
        """Load t of this wave, 8 rows of K 64 into 1 KiB: rows 8 (waves t + wave) of the tile, for `stage` of the body.

        The stage's K offset is in the vector offset. The load's immediate would move the LDS address as well."""
        f, per = self.frags[op], self.t.waves // 2
        at = (t // (f // per) * 2 + stage % 2) * f + per * (t % (f // per))
        rocdl_ods.raw_ptr_buffer_load_async_lds(
            rsrc,
            _lds_ptr(self.lds_wave + (self.region[op] + at * BLOCK)),
            _i32(16),
            self.op[op].voff[stage],
            self.op[op].soff[t],
            _i32(0),
            aux=self.aux,
        )

    def begin(self):
        """The loads before a tile's first step: both operands of stage 0, and the weight of stage 1."""
        x, weight = self.op["a"], self.op["b"]
        a_rsrc, b_rsrc = x.rsrc(), weight.rsrc()
        for t in range(len(weight.soff)):
            self.load(b_rsrc, "b", 0, t)
        for t in range(len(x.soff)):
            self.load(a_rsrc, "a", 0, t)
        for t in range(len(weight.soff)):
            self.load(b_rsrc, "b", 1, t)
        rocdl.asyncmark()

    def step(self, u, state, rsrcs, loads, outstanding, has_next=True):
        """Step u of the body. `loads` is (operand, stage) or None; `outstanding` the load batches that the barrier may
        leave in flight."""
        t = self.t
        acc, b_cur, a_cur = list(state[0]), state[1], list(state[2]) + [None] * (t.mf - t.ahead)
        a_next, b_next = [None] * t.ahead, [None] * t.nf
        todo = [[] for _ in range(t.mf)]
        for i in range(t.mf):
            if i + t.ahead < t.mf:
                todo[i].append(("a", i + t.ahead))
            elif has_next:
                todo[i].append(("a_next", i + t.ahead - t.mf))
        if has_next:
            room = t.mf - t.ahead - 1
            for j in range(t.nf):
                todo[1 + j * room // t.nf].append(("b_next", j))
        if loads is not None:
            count = len(self.op[loads[0]].soff)
            for i in range(count):
                todo[i * t.load_groups // count].append(("load", i))
            todo[(count - 1) * t.load_groups // count].append(("mark", 0))
        for i in range(t.mf):
            if i == t.mf - t.ahead:
                if not has_next:
                    # The last reads of the operands: past this barrier any wave may overwrite the LDS.
                    _asm("s_waitcnt lgkmcnt(0)")
                rocdl.wait_asyncmark(outstanding)
                _barrier()
            gaps = [[] for _ in range(t.nf)]
            for at, item in enumerate(todo[i]):
                gaps[min(t.nf - 1, 1 + at * max(1, (t.nf - 1) // len(todo[i])))].append(item)
            for j in range(t.nf):
                for what, index in gaps[j]:
                    if what == "a":
                        a_cur[index] = self.read("a", u, index)
                    elif what == "a_next":
                        a_next[index] = self.read("a", u + 1, index)
                    elif what == "b_next":
                        b_next[index] = self.read("b", u + 1, index)
                    elif what == "load":
                        self.load(rsrcs[loads[0]], loads[0], loads[1], index)
                    else:
                        rocdl.asyncmark()
                c = i * t.nf + j
                acc[c] = _mfma("a" if c < t.agpr else "v", b_cur[j], a_cur[i], acc[c])
        return acc, b_next, a_next

    def split(self, flat):
        n_acc = self.t.mf * self.t.nf
        return flat[:n_acc], flat[n_acc : n_acc + self.t.nf], flat[n_acc + self.t.nf :]

    def body(self, flat, rsrcs):
        """Two stages."""
        state = self.step(0, self.split(flat), rsrcs, ("a", 1), 1)
        state = self.step(1, state, rsrcs, ("b", 2), 1)
        state = self.step(2, state, rsrcs, ("a", 2), 1)
        state = self.step(3, state, rsrcs, ("b", 3), 1)
        return state[0] + state[1] + state[2]


@functools.cache
def _build(tile: Tile):
    tile.check()
    MF, NF, G, WAVES, N_WAVES = tile.mf, tile.nf, tile.group_m, tile.waves, tile.n_waves
    TILE_M, TILE_N = tile.m, tile.n
    NACC = MF * NF
    LINES = NF // 4  # output lines of a wave's row
    ROOM = MF // N_WAVES  # blocks of x's odd slot that a wave has for its result
    A_LOADS, B_LOADS = TILE_M // (8 * WAVES), TILE_N // (8 * WAVES)

    @flyc.kernel(
        name=f"bf16_prefill_gemm_t{TILE_M}x{TILE_N}_w{WAVES}_g{G}_h{tile.ahead}_l{tile.load_groups}",
        known_block_size=[64 * WAVES, 1, 1],
    )
    def kernel(
        a_addr: fx.Int64,
        b_addr: fx.Int64,
        c_addr: fx.Int64,
        counters: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
        k: fx.Int32,
        a_stride: fx.Int32,
        b_stride: fx.Int32,
        c_stride: fx.Int32,
        xcds: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % 64
        wave = fx.Int32(rocdl.readfirstlane(T.i32, _i32(tid // 64)))
        wm, wn = wave // N_WAVES, wave % N_WAVES
        tm, tn = (m + (TILE_M - 1)) // TILE_M, (n + (TILE_N - 1)) // TILE_N
        tiles = tm * tn
        xcd = _hwreg(20, 4) % xcds

        # Chunk c (16 bytes) of row r of a block sits at 8 r + (c ^ (r >> 1)): eight consecutive lanes of a load fetch one
        # 128-byte line, and the 16 lanes that read in one cycle, 16 rows of one chunk, hit 16 different banks.
        load_row = lane // 8
        load_col = ((lane % 8) ^ (wave % 2 * 4 + load_row // 2)) * 8
        a_voff = [_i32((load_row * a_stride + load_col) * 2 + s * STAGE_K * 2) for s in range_constexpr(4)]
        b_voff = [_i32((load_row * b_stride + load_col) * 2 + s * STAGE_K * 2) for s in range_constexpr(4)]
        row, kvec = lane % 16, lane // 16
        rd = [(row * 8 + ((kvec + 4 * h) ^ (row // 2))) * 16 for h in range_constexpr(2)]
        lds = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(fx.Array[fx.Uint8, tile.lds, 16]).peek().ptr))
        reads = {
            "a": [lds + wm * (2 * MF * BLOCK) + rd[h] for h in range_constexpr(2)],
            "b": [lds + 2 * M_WAVES * MF * BLOCK + wn * (2 * NF * BLOCK) + rd[h] for h in range_constexpr(2)],
        }

        a_soff = [_i32((t * WAVES + wave) * 8 * a_stride * 2) for t in range_constexpr(A_LOADS)]
        b_soff = [_i32((t * WAVES + wave) * 8 * b_stride * 2) for t in range_constexpr(B_LOADS)]

        def corner(pid):
            tile_m, tile_n = _place(pid, tm, tn, xcds, G)
            at_m, at_n = tile_m * TILE_M, tile_n * TILE_N
            return (
                (at_m < m - TILE_M).select(at_m, m - TILE_M),
                (at_n < n - TILE_N).select(at_n, n - TILE_N),
            )

        def operands(m0, n0):
            return (
                _Operand(a_addr + fx.Int64(m0) * fx.Int64(a_stride) * 2, a_soff, a_voff),
                _Operand(b_addr + fx.Int64(n0) * fx.Int64(b_stride) * 2, b_soff, b_voff),
            )

        def begin(m0, n0):
            _Steps(tile, lds, wave, *operands(m0, n0), reads).begin()

        even_slot, odd_slot = lds, lds + MF * BLOCK

        pid, live = fx.Int32(-1), fx.Int32(1)
        m0, n0 = fx.Int32(0), fx.Int32(0)  # the tile's corner
        while live > 0:
            if pid < 0:
                # The first tile, and the tiles of other XCDs: nothing to do meanwhile. The word sits in x's odd slot,
                # which no load fills before the tile's first barrier.
                _asm("s_waitcnt lgkmcnt(0)")
                _barrier()
                if tid == 0:
                    _post(odd_slot, _claim(counters, xcd, xcds, tiles, xcds))
                _barrier()
                pid = _collect(odd_slot)
                if pid >= 0:
                    m0, n0 = corner(pid)
                    begin(m0, n0)
            if pid < 0:
                live = fx.Int32(0)
            else:
                x, weight = operands(m0, n0)
                steps = _Steps(tile, lds, wave, x, weight, reads)
                rocdl.wait_asyncmark(0)
                _barrier()
                zero = arith.unwrap(arith.constant_vector(0.0, T.vec(4, T.f32)))
                state = [zero] * NACC
                for j in range_constexpr(NF):
                    state.append(steps.read("b", 0, j))
                for i in range_constexpr(tile.ahead):
                    state.append(steps.read("a", 0, i))

                bodies = k // K_MULTIPLE - 1
                for it, st in range(fx.Int32(0), bodies, fx.Int32(1), init=state):
                    ahead = fx.Int64(fx.Int32(it)) * (K_MULTIPLE * 2)
                    rsrcs = {"a": x.rsrc(ahead), "b": weight.rsrc(ahead)}
                    res = yield steps.body([arith.unwrap(v) for v in st], rsrcs)

                # The last body: only the x of its second stage is still to load. The next turn is asked for at its start,
                # passes between the waves through x's even slot, free after the second step, and is read by all of them
                # before the last barrier, after which the next tile's loads may fill that slot.
                turn = fx.Int32(-1)
                if tid == 0:
                    turn = _next_turn(counters, xcd)
                ahead = fx.Int64(bodies) * (K_MULTIPLE * 2)
                rsrcs = {"a": x.rsrc(ahead), "b": weight.rsrc(ahead)}
                flat = [arith.unwrap(res[v]) for v in range_constexpr(NACC + NF + tile.ahead)]
                last = steps.step(0, steps.split(flat), rsrcs, ("a", 1), 1)
                last = steps.step(1, last, rsrcs, None, 0)
                if tid == 0:
                    _post(even_slot, turn)
                last = steps.step(2, last, rsrcs, None, 0)
                following = _tile_id(_collect(even_slot), xcd, xcds, tiles)
                acc = steps.step(3, last, rsrcs, None, 0, has_next=False)[0]
                next_m, next_n = fx.Int32(0), fx.Int32(0)
                if following >= 0:
                    next_m, next_n = corner(following)
                    begin(next_m, next_n)

                # The hazard recognizer does not see the MFMAs in the inline assembly: let the last ones write back.
                _asm("s_nop 15\n\ts_nop 15")
                # The result's way through x's odd slot. Block (i, q): rows 16 i + 0..15 of this wave, columns 64 q +
                # 0..63. In a block, the 16 bytes at pair p of row r sit at 128 r + 16 (p ^ (r >> 1)), so that the 16 rows
                # a cycle writes meet at most in twos on a bank.
                at_lane = _lane()
                out_row, out_vec, pair, half = at_lane % 16, at_lane // 16, at_lane % 8, at_lane // 8
                own = lds + (wm * 2 + 1) * (MF * BLOCK) + wn * (ROOM * BLOCK)
                put = [
                    own + out_row * 128 + ((2 * g + out_vec // 2) ^ (out_row // 2)) * 16 + out_vec % 2 * 8
                    for g in range_constexpr(4)
                ]
                get = [own + (half + 8 * h) * 128 + (pair ^ ((half + 8 * h) // 2)) * 16 for h in range_constexpr(2)]
                c_voff = [_i32(((half + 8 * h) * c_stride + pair * 8) * 2) for h in range_constexpr(2)]
                corner_c = fx.Int64(m0 + wm * (MF * FRAG)) * fx.Int64(c_stride) + fx.Int64(n0 + wn * (NF * FRAG))
                c_rsrc = _rsrc(c_addr + corner_c * 2)
                c_aux = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), NON_TEMPORAL)
                for first in range_constexpr(0, MF * LINES, ROOM):
                    for at in range_constexpr(ROOM):
                        i, q = (first + at) // LINES, (first + at) % LINES
                        for g in range_constexpr(4):
                            packed = Vec(acc[i * NF + 4 * q + g]).to(fx.BFloat16).bitcast(fx.Int32)
                            llvm.store(arith.unwrap(packed), _lds_ptr(put[g] + at * BLOCK), alignment=8)
                    out = [[_read_frag(get[h] + at * BLOCK) for h in range_constexpr(2)] for at in range_constexpr(ROOM)]
                    for at in range_constexpr(ROOM):
                        i, q = (first + at) // LINES, (first + at) % LINES
                        soff = _i32((i * FRAG * c_stride + q * STAGE_K) * 2)
                        for h in range_constexpr(2):
                            rocdl_ods.raw_ptr_buffer_store(out[at][h], c_rsrc, c_voff[h], soff, aux=c_aux)
                m0, n0, pid = next_m, next_n, following

    @flyc.jit
    def launch(
        a_addr: fx.Int64,
        b_addr: fx.Int64,
        c_addr: fx.Int64,
        counters: fx.Int64,
        m: fx.Int32,
        n: fx.Int32,
        k: fx.Int32,
        a_stride: fx.Int32,
        b_stride: fx.Int32,
        c_stride: fx.Int32,
        xcds: fx.Int32,
        workers: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(a_addr, b_addr, c_addr, counters, m, n, k, a_stride, b_stride, c_stride, xcds).launch(
            grid=(workers, 1, 1),
            block=(64 * WAVES, 1, 1),
            stream=stream,
            value_attrs={
                "rocdl.flat_work_group_size": f"{64 * WAVES},{64 * WAVES}",
                "rocdl.waves_per_eu": WAVES // 4,
            },
        )

    return launch


_COMPILED = {}


def _run(tile, device, *args):
    key = (tile, device.index)
    compiled = _COMPILED.get(key)
    if compiled is None:
        # flyc.compile launches the kernel as well.
        _COMPILED[key] = flyc.compile(_build(tile), *args)
    else:
        compiled(*args)


@functools.cache
def _device_shape(device_index):
    """XCDs and CUs of the device."""
    from aiter.jit.utils.chip_info import get_num_xcds

    with torch.cuda.device(device_index):
        return get_num_xcds(default=None), torch.cuda.get_device_properties(device_index).multi_processor_count


_INT32_MAX = (1 << 31) - 1


def _storage_span(tensor: torch.Tensor) -> tuple[int, int]:
    """Byte interval [start, end) touched by a 2D row-major tensor."""
    m, n = tensor.shape
    start = tensor.data_ptr()
    if m == 0 or n == 0:
        return start, start
    elem = tensor.element_size()
    last = ((m - 1) * tensor.stride(0) + (n - 1) * tensor.stride(1) + 1) * elem
    return start, start + last


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device:
        return False
    a0, a1 = _storage_span(a)
    b0, b1 = _storage_span(b)
    return a0 < b1 and b0 < a1


def _stride_fits_i32(stride: int, tile_rows: int, tile_cols: int) -> bool:
    return (
        stride <= _INT32_MAX
        and ((tile_rows - 1) * stride + tile_cols) * 2 <= _INT32_MAX
    )


def supports(x, weight, bias=None, tile=Tile()):
    """Whether ``bf16_prefill_gemm`` takes these operands; the caller keeps its stock path otherwise. They hold at least
    one full tile."""
    return (
        bias is None
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.dim() == 2
        and weight.dim() == 2
        and x.dtype == weight.dtype == torch.bfloat16
        and x.shape[1] == weight.shape[1]
        and x.shape[0] >= tile.m
        and weight.shape[0] >= tile.n
        and x.shape[1] > 0
        and x.shape[1] % K_MULTIPLE == 0
        and weight.shape[0] % FRAG == 0
        and x.stride(1) == weight.stride(1) == 1
        and x.stride(0) >= x.shape[1]
        and weight.stride(0) >= weight.shape[1]
        and x.stride(0) % 8 == weight.stride(0) % 8 == 0
        and _stride_fits_i32(x.stride(0), tile.m, STAGE_K)
        and _stride_fits_i32(weight.stride(0), tile.n, STAGE_K)
        and x.data_ptr() % 16 == weight.data_ptr() % 16 == 0
        and torch.cuda.get_device_properties(x.device).gcnArchName.startswith("gfx950")
    )


def _slices(m, n, tile, xcds, cus):
    """Row ranges of a call's launches. A rest shorter than a sweep goes with the slice before it."""
    sweep = tile.group_m * xcds * tile.m
    rows = SLICE_SWEEPS * sweep
    if rows // tile.m * -(-n // tile.n) < SLICE_TILES_PER_CU * cus:
        return [(0, m)]
    count = max(1, (m + rows - sweep) // rows)
    return [(i * rows, m if i == count - 1 else (i + 1) * rows) for i in range(count)]


def _launch(x, weight, out, tile, xcds, cus):
    (m, k), n = x.shape, weight.shape[0]
    # Zeroed on the current stream before the launch, and free for reuse by later work of the stream after it.
    counters = torch.zeros(xcds * COUNTER_BYTES // 4, dtype=torch.int32, device=x.device)
    _run(
        tile,
        x.device,
        x.data_ptr(),
        weight.data_ptr(),
        out.data_ptr(),
        counters.data_ptr(),
        m,
        n,
        k,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        xcds,
        min(cus, -(-m // tile.m) * -(-n // tile.n)),
        fx.Stream(torch.cuda.current_stream(x.device).cuda_stream),
    )


def bf16_prefill_gemm(x, weight, out=None, tile=Tile()):
    """``x[M, K] @ weight[N, K].T`` in BF16. ``out`` may be a view with a larger row stride."""
    if not supports(x, weight, tile=tile):
        raise ValueError(f"unsupported operands: {tuple(x.shape)} {tuple(weight.shape)} {x.dtype} {weight.dtype}")
    m, n = x.shape[0], weight.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    else:
        if (
            out.device != x.device
            or out.shape != (m, n)
            or out.dtype != torch.bfloat16
            or out.stride(1) != 1
            or out.stride(0) < n
            or out.stride(0) % 8 != 0
            or not _stride_fits_i32(out.stride(0), tile.m, tile.n)
            or out.data_ptr() % 16 != 0
        ):
            raise ValueError(
                "out must be a BF16 [M, N] tensor on x.device with consecutive N, "
                "non-overlapping 8-element-aligned row stride fitting in int32, "
                "and 16-byte aligned storage"
            )
        if _overlaps(out, x) or _overlaps(out, weight):
            raise ValueError("out must not overlap x or weight")
    xcds, cus = _device_shape(x.device.index)
    for start, stop in _slices(m, n, tile, xcds, cus):
        _launch(x[start:stop], weight, out[start:stop], tile, xcds, cus)
    return out
