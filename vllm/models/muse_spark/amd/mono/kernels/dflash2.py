# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: B008, E501, SIM102
"""DFlash2 draft layers (hidden 8192, 8-row blocks) and the final norm as one persistent launch.

One rank of a TP8 group, 256 CTAs x 512 threads, S = 8 / 16 rows (1 / 2 requests). A half layer
is phase p (2 l: attention, 2 l + 1: MLP) and has this chain; r(p) is the bf16 residual:

    rows    r(p) on every rank, pushed column-wise by its owners (`rx`)
    coef    W_c (w r(p)) for this rank's 64 groups, both sides and taps, without the 1 / rms factor;
            16 rows x half of K a task; the sums of squares travel with it (`cf`; side 1: `sc`)
    conv0   the reader of a K eighth: h = r w / rms, side 0 of the convolution -> its LDS
    product QKV / gate, up over K eighths -> partials -> heads or SwiGLU -> attention / down
    push    O / down partials (32 rows a CTA, all of K) to the owner of the columns (`pp`)
    own     the owner sums the ranks in order, side 1 of the convolution, r(p + 1) = r(p) + it

CTAs 224 .. 255 (chain): owner of 32 columns of this rank's 1024 and one coefficient task; the
residual of its columns stays in its LDS. CTAs 0 .. 223 (stream): 28 groups x 8 K eighths. Both run
O and down. K eighth k reads rank k's columns and coefficients only.

Tags are epoch * 64 + p + 1; peer regions are double buffered by the parity of p. Every rank gets
each residual column from its one owner, so all ranks hold the same bits.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from aiter.ops.flydsl.kernels.kernels_common import LOG2E
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from . import compiled_once
from .dev import (
    BLOCKS,
    CM_DEV,
    CM_NT,
    CM_SYS,
    OOB_BOUND,
    OOB_DW,
    THREADS,
    TIMEOUT_TICKS,
    WAVES,
    ballot,
    bf16_pair,
    bf16_round,
    bf_hi,
    bf_lo,
    butterfly,
    e4m3_dword,
    fresh,
    hw_exp2,
    hw_rsq,
    ld_i32,
    ld_i32_if,
    ld_vec,
    ld_vec_if,
    mb_put,
    memrealtime,
    mfma_bf16,
    rsrc,
    st_if,
    store_timeout,
    traced,
    uniform,
    xred,
    xshfl,
)  # fmt: skip
from .draft import sfresh
from .k3 import _lay

HID, W, FF, LAYERS, EPS = 8192, 8, 3584, 5, 1e-5
HQ, HD, QROWS, QKV_ROWS = (
    8,
    128,
    1024,
    1280,
)  # q heads a rank, head dim; one K and one V head
BLK = 8  # rows a request
NSTREAM, NG = 224, 28  # stream CTAs and their groups; the other 32 are the chain
XQ = HID // 8  # K eighth
KCH = 128
OWN = HID // W  # columns a rank owns
GRP = OWN // 16  # convolution groups a rank owns
NQT = 3  # QKV tiles a stream CTA (80 tiles over 28 groups)
NSEG = 17  # attention split CTAs a request, 128 keys each
WIN = 2048
NEG = float("-inf")
PHASES = 2 * LAYERS
AHEAD = 2  # coefficient stage: K chunks of the residual in flight (of 4)
HEALTH_WORDS = 8 + 8 * BLOCKS
# weight table, int64 [LAYERS + 1][16]: a half is (norm weight, W_c, base kernel); row LAYERS: final norm
TAB_WORDS = 16
T_HALF = (0, 3)
T_QKV, T_QN, T_KN, T_O, T_GU, T_DN = 6, 7, 8, 9, 10, 11
# step table, int64 [LAYERS][8]: KV cache, its block stride (elements), block table, its row stride,
# seq_lens, k_scale, v_scale, slot_mapping
D_WORDS = 8
RID = {
    k: 60 + i
    for i, k in enumerate(
        ("rx", "xs", "cf", "sc", "pp", "qx", "qf", "at", "ao", "gx", "hf", "cs")
    )
}


@dataclass(frozen=True)
class Build:
    S: int = 8
    kv_fp8: bool = True
    # Peer-buffer slots: 2 (phase parity); PHASES + 1 for a one-GPU test with the
    # peers' data laid out before the launch.
    slots: int = 2


def scratch_layout(S):
    NR = S // BLK
    return _lay([
        ("sc", 2 * S * 2 * GRP * 8),  # side-1 coefficient partials [K half][t][tap, group]
        ("qx", 10 * S * 8 * HD * 8),  # QKV partials [head][t][K eighth][row]
        ("qf", 10 * S * 8),
        ("q", S * QROWS * 2),
        ("at", 2 * NR * NSEG * 64 * 32 * 16),  # attention partials, 2 planes [seg][row][d quad]
        ("ao", S * (QROWS // 2) * 8),
        ("gx", NG * 8 * S * 256 * 8),  # gate / up partials [group][K eighth][t][row]
        ("h", S * FF * 2),
        ("hf", NSTREAM * 8),
    ])  # fmt: skip


def peer_layout(S, slots=2):
    return _lay([
        ("rx", slots * S * (HID // 2) * 8),  # residual times the next norm weight [par][t][pair]
        ("xs", slots * BLOCKS * S * 8),  # sums of squares of the residual [par][column block][t]
        ("cf", slots * W * 2 * S * 2 * GRP * 8),  # side-0 partials [par][src][K half][t][tap, group]
        ("cs", slots * W * 2 * S * 8),  # sums of squares [par][src][K half][t]
        ("pp", slots * W * S * (OWN // 2) * 8),  # O / down partials [par][src][t][pair]
    ])  # fmt: skip


def smem(addr, ty=None):
    """A scalar load of a launch constant (tables, positions): outside the vector-memory queue, so it neither
    waits for the weights in flight nor drains them. The address must be the same for the whole wave."""
    ty = T.i64 if ty is None else ty
    p = llvm.inttoptr(ir.Type.parse("!llvm.ptr<4>"), fx.Int64(addr).ir_value())
    v = llvm.load(ty, p)
    return fx.Int64(v) if ty == T.i64 else fx.Int32(v)


def smem32(addr, i):
    return smem(addr + fx.Int64(i) * fx.Int64(4), T.i32)


def uniform64(v):
    lo, hi = (
        uniform(fx.Int32(v & fx.Int64(0xFFFFFFFF))),
        uniform(fx.Int32(v >> fx.Int64(32))),
    )
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def drain():
    rocdl.s_waitcnt(vmcnt=0, expcnt=0, lgkmcnt=0)


def f32(w):
    return w.bitcast(fx.Float32)


def bfv(w):
    return w.bitcast(fx.BFloat16)


def put2(tag, base, i, v0, v1, cm=CM_DEV):
    """Pairs i, i + 1 (i even): two fp32 values with their tags, one 16 B store."""
    bo.buffer_store(
        fx.Vector.from_elements(
            [v0.bitcast(fx.Int32), tag, v1.bitcast(fx.Int32), tag], fx.Int32
        ),
        rsrc(base),
        i * 2,
        cache_modifier=cm,
    )


@traced
def spin(load, pending, health, region_id, index, tag, sleep=1, tag_at=1, v0=None):
    """Re-load until `pending` clears. After TIMEOUT_TICKS the CTA's record and the sticky FAILED
    word go to `health`; later waits of the launch then exit at once and the host raises."""
    t0 = memrealtime()
    v = load() if v0 is None else v0
    late = fx.Int32(0)
    failed = ld_i32(health, 0, CM_DEV)
    # one decision a wave: lanes that are done reload in place, so no second set of registers
    while (ballot(pending(v)) != fx.Int64(0)) & (late == 0) & (failed == 0):
        rocdl.s_sleep(sleep)
        v = load()
        late = (memrealtime() - t0 > fx.Int64(TIMEOUT_TICKS)).select(
            fx.Int32(1), fx.Int32(0)
        )
    if late != 0:
        store_timeout(health, region_id, index, tag, v[0][tag_at])
    return v


def poll_load(specs, oks, cm):
    def load():
        words = []
        for si, (b, i, n) in enumerate(specs):
            idx = fx.Int32(i) * 2
            if oks is not None:
                idx = oks[si].select(idx, fx.Int32(OOB_DW))
            words.append(ld_vec(b, idx, 2 * n, cm, OOB_BOUND))
        return words  # one vector a load: a single wide one would need as many registers in a row

    return load


def mb_poll(
    tag, health, specs, region_id, oks=None, cm=CM_DEV, sleep=1, v0=None, sel=True
):
    """[(base, pair index, pairs in {1, 2})] -> value words, re-loaded together until every tag matches;
    a spec whose `oks` is false is neither loaded nor waited for. `v0`: a first load issued before.
    sel=False: the indices of false specs are out of range already."""
    load = poll_load(specs, oks if sel else None, cm)

    def pending(v):
        bad = None
        for si, (_, _, n) in enumerate(specs):
            for q in range(n):
                b1 = v[si][2 * q + 1] != tag
                if oks is not None:
                    b1 = b1 & oks[si]
                bad = b1 if bad is None else (bad | b1)
        return bad

    v = spin(load, pending, health, region_id, specs[0][1], tag, sleep, v0=v0)
    return [[v[si][2 * q] for q in range(n)] for si, (_, _, n) in enumerate(specs)]


_BUILDS = {}


def build(key: Build):
    if key in _BUILDS:
        return _BUILDS[key]
    S, KV8 = key.S, key.kv_fp8
    _KEYSTR = repr(key)
    assert S in (8, 16), S
    NR = S // BLK
    lay, _ = scratch_layout(S)
    play, _ = peer_layout(S, key.slots)
    NITEM = 10 * S  # head items (CTA i: head i // S, token i % S)
    SPLIT0 = NITEM  # first attention split CTA
    MERGE0 = NITEM + NSEG if S == 8 else 0  # first merge CTA (one of 64 NR rows a CTA)
    XP = 8  # LDS row pads (elements)
    KPW = (HD + 8) // 2
    name = f"dflash2_layers_s{S}" + ("_kv8" if KV8 else "")

    # ---------------------------------------------------------------- LDS
    CK0, CKN = 52 * 1024, 64 * 1024
    assert S * (QROWS + XP) * 2 + WAVES * 2 * 64 * 16 <= CK0

    @fx.struct
    class LConv:  # conv0 and the product behind it
        cf: fx.Array[fx.Float32, S * 2 * 64, 16]
        rs: fx.Array[fx.Float32, 16, 16]
        x: fx.Array[fx.Int32, S * (XQ + XP) // 2, 16]
        red: fx.Array[fx.Float32, WAVES * 8 * 64 * 4, 16]

    @fx.struct
    class LSum:  # partial sums over the K eighths
        s: fx.Array[fx.Float32, 8 * 256, 16]

    @fx.struct
    class LAttn:
        kv: fx.Array[fx.Int32, 2 * 2 * 64 * KPW, 16]
        mrg: fx.Array[fx.Float32, 4 * 64 * 34, 16]

    @fx.struct
    class LMerge:
        g: fx.Array[fx.Float32, 8 * 32 * 6, 16]

    @fx.struct
    class LRow:  # O / down
        y: fx.Array[fx.Int32, S * (QROWS + XP) // 2, 16]
        red: fx.Array[fx.Float32, WAVES * 2 * 64 * 4, 16]

    @fx.struct
    class LCoef:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        ss: fx.Array[fx.Float32, WAVES * 16, 16]

    @fx.struct
    class LOwn:
        y: fx.Array[fx.Int32, 16 * 16, 16]
        cf: fx.Array[fx.Float32, 16 * 4, 16]
        rs: fx.Array[fx.Float32, 16, 16]

    @fx.union
    class LUnion:
        conv: LConv
        sm: LSum
        at: LAttn
        mg: LMerge
        rw: LRow
        cc: LCoef
        ow: LOwn
        ck: fx.Array[
            fx.Int32, (CK0 + CKN) // 4, 16
        ]  # chain: from CK0 on, half of the next coefficient weights

    @fx.struct
    class LKeep:
        r: fx.Array[
            fx.Int32, 16 * 16, 16
        ]  # chain: the residual of the CTA's 32 columns

    reg = lambda base, r: base + fx.Int64(lay[r][0])
    preg = lambda base, r: base + fx.Int64(play[r][0])

    def tab(base, row, words, i, n):
        """N int64 words i .. of a table row (wave uniform)."""
        return [
            smem(base + fx.Int64(fx.Int32(row) * words + i + j) * fx.Int64(8))
            for j in range(n)
        ]

    def ids(A):
        tid = fresh(A["tid"])
        return tid, tid % 64, tid // 64

    def peers(A):
        return tab(A["ptab"], 0, W, 0, W)

    def me(A):
        return tab(A["ptab"], A["rank"], 1, 0, 1)[0]

    def wp(A, layer, i):
        """Pointer i of the weight table's row."""
        return tab(A["wtab"], layer, TAB_WORDS, i, 1)[0]

    # ---------------------------------------------------------------- shared pieces
    def tile(w, row, ld, k, lane, ok=None):
        """16 rows x 128 K of a bf16 weight in 4 loads. Whole lines: lane (g, r) of the pair p reads rows r % 8
        and 8 + r % 8 at K 64 p + 32 (r / 8) + 8 g, so a load is 8 rows x 128 B; `operand` swaps 8 lanes apart."""
        g, r = lane // 16, lane % 16
        ix = [
            ((row + 8 * h + r % 8) * ld + k + 64 * p + 32 * (r // 8) + 8 * g) // 2
            for p in range(2)
            for h in range(2)
        ]
        return [
            ld_vec(w, i, 4, CM_NT)
            if ok is None
            else ld_vec_if(ok, w, i, 4, OOB_BOUND, CM_NT)
            for i in ix
        ]

    def operand(t, qq):
        """The MFMA A operand of step qq (row r, K 32 qq + 8 g ..) of a loaded tile."""
        a, b = t[2 * (qq // 2)], t[2 * (qq // 2) + 1]
        if qq % 2 == 0:
            v = [update_dpp_i32(a[e], b[e], 0x118, 0xF, 0xC, False) for e in range(4)]
        else:
            v = [update_dpp_i32(b[e], a[e], 0x108, 0xF, 0x3, False) for e in range(4)]
        return fx.Vector.from_elements([fx.Int32(x) for x in v], fx.Int32)

    def tiles(w, rows, ld, ks, lane):
        """The loads [tile][chunk][4] of 16-row tiles at `rows` over the K chunks `ks`."""
        return [[tile(w, r, ld, k, lane) for k in ks] for r in rows]

    def mul(ops, xb, acc=None):
        """One tile: its chunks times the lane's activations xb[chunk][4]."""
        acc = fx.Vector.filled(4, 0.0, fx.Float32) if acc is None else acc
        for a, b in zip(ops, xb):
            for qq in range(4):
                acc = mfma_bf16(bfv(operand(a, qq)), bfv(b[qq]), acc)
        return acc

    def lds4(ptr, i):
        return fx.Vector(
            fx.ptr_load(ptr + i, result_type=fx.Vector.make_type(4, fx.Int32))
        )

    def rowsum(red, nt, n, rr, t):
        """Row rr (0 .. 15) of tile n, token t, summed over the waves in order."""
        s = fx.Float32(0.0)
        for w in range_constexpr(WAVES):
            s = s + fx.ptr_load(
                red + (((w * nt + n) * 64 + 16 * (rr // 4) + t) * 4 + rr % 4)
            )
        return s

    def rs_of(s0, s1):
        return hw_rsq((s0 + s1) * fx.Float32(1.0 / HID) + fx.Float32(EPS))

    @traced
    def push_rows(A, tag, par, red):
        """This CTA's 32 output rows (2 tiles in `red`) as bf16 pairs to the owner of the columns."""
        tid, lane, wave = ids(A)
        d = A["bid"] // 32
        peer = tab(A["ptab"], d, 1, 0, 1)[0]
        if tid < 16 * S:
            pp, t = tid % 16, tid // 16
            v = [
                rowsum(red, 2, (2 * pp + e) // 16, (2 * pp + e) % 16, t)
                for e in range(2)
            ]
            i = ((par * W + A["rank"]) * S + t) * (OWN // 2) + (A["bid"] % 32) * 16 + pp
            mb_put(tag, preg(peer, "pp"), i, bf16_pair(v[0], v[1]), CM_SYS)

    # ---------------------------------------------------------------- O (both programs)
    def o_loads(A, layer):
        tid, lane, wave = ids(A)
        return tiles(
            wp(A, layer, T_O),
            [A["bid"] * 32, A["bid"] * 32 + 16],
            QROWS,
            [wave * KCH],
            lane,
        )

    @traced
    def stage_o(A, L, layer, tag, par, ops=None):
        tid, lane, wave = ids(A)
        ops = o_loads(A, layer) if ops is None else ops
        y, red = L.rw.peek().y.ptr, L.rw.peek().red.ptr
        YS = (QROWS + XP) // 2
        for it in range_constexpr(S * (QROWS // 4) // THREADS):
            e = tid + THREADS * it
            t, u = e // (QROWS // 4), (e % (QROWS // 4)) * 2
            got = mb_poll(
                tag,
                A["health"],
                [(reg(A["scratch"], "ao"), t * (QROWS // 2) + u, 2)],
                RID["ao"],
                sleep=2,
            )
            fx.ptr_store(fx.Vector.from_elements(got[0], fx.Int32), y + t * YS + u)
        gpu.barrier()
        t, g = fx.min(lane % 16, S - 1), lane // 16
        xb = [
            [lds4(y, t * YS + (wave * KCH + 8 * g + 32 * qq) // 2) for qq in range(4)]
        ]
        for i in range_constexpr(2):
            fx.ptr_store(mul(ops[i], xb), red + ((wave * 2 + i) * 64 + lane) * 4)
        gpu.barrier()
        push_rows(A, tag, par, red)

    # ---------------------------------------------------------------- down (both programs)
    def dn_loads(A, layer, lane, wave):
        """4 / 3 chunks of K a wave (28 in all); waves 4 .. 7 load no fourth."""
        out = []
        wd = wp(A, layer, T_DN)
        for i in range(2):
            out.append(
                [
                    tile(
                        wd,
                        A["bid"] * 32 + 16 * i,
                        FF,
                        (wave + 8 * ci) * KCH,
                        lane,
                        wave + 8 * ci < FF // KCH,
                    )
                    for ci in range(4)
                ]
            )
        return out

    @traced
    def stage_dn(A, L, ops, tag, par):
        tid, lane, wave = ids(A)
        red = L.rw.peek().red.ptr
        if tid < NSTREAM:
            mb_poll(
                tag,
                A["health"],
                [(reg(A["scratch"], "hf"), tid, 1)],
                RID["hf"],
                sleep=2,
            )
        gpu.barrier()
        t, g = lane % 16, lane // 16
        hb = reg(A["scratch"], "h")

        def h_load(ci):
            c = wave + 8 * ci
            return [
                ld_vec_if(
                    (t < S) & (c < FF // KCH),
                    hb,
                    (t * FF + c * KCH + 8 * g + 32 * qq) // 2,
                    4,
                    S * FF * 2,
                    CM_DEV,
                )
                for qq in range(4)
            ]

        # the fourth chunk's rows are loaded once the first has freed its registers
        xb = [h_load(ci) for ci in range(3)]
        acc = [mul(ops[i][:1], xb[:1]) for i in range(2)]
        rocdl.sched_barrier(0)
        xb.append(h_load(3))
        rocdl.sched_barrier(0)
        for i in range_constexpr(2):
            acc[i] = mul(ops[i][1:], xb[1:], acc[i])
            fx.ptr_store(acc[i], red + ((wave * 2 + i) * 64 + lane) * 4)
        gpu.barrier()
        push_rows(A, tag, par, red)

    # ---------------------------------------------------------------- chain: coefficients
    @traced
    def coef_loads(A, L, layer, half):
        """The task's 16 rows x 4096 K (in registers) and its half of the norm weight (LDS)."""
        tid, lane, wave = ids(A)
        c = A["bid"] - NSTREAM
        u, kh = c // 2, c % 2
        row = (u // 4) * 512 + A["rank"] * GRP + (u % 4) * 16
        ops = tiles(
            wp(A, layer, T_HALF[half] + 1),
            [row],
            HID,
            [kh * 4096 + wave * 512 + KCH * j for j in range(4)],
            lane,
        )[0]
        # chunks 0 and 1 wait in the LDS: the down weights need the registers
        ck = L.un.ck.peek().ptr + (CK0 // 4 + 4 * tid)
        for i in range_constexpr(8):
            fx.ptr_store(ops[i // 4][i % 4], ck + i * 4 * THREADS)
        ops = ops[2:]
        return ops

    @traced
    def stage_coef(A, L, ops, tag, par):
        tid, lane, wave = ids(A)
        c = A["bid"] - NSTREAM
        u, kh = c // 2, c % 2
        red, ssl = L.un.cc.peek().red.ptr, L.un.cc.peek().ss.ptr
        own = me(A)
        ck = L.un.ck.peek().ptr + (CK0 // 4 + 4 * tid)
        t, g = lane % 16, lane // 16
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        allspecs, pre = [], []
        # A step's 32 columns of a row are one 128 B line of pairs: lanes r < 8 read its first half for row r % 8,
        # the others the second half, S / 8 loads a step; `half` swaps them 8 lanes apart (as `operand`).
        r8, NL = t % 8, S // 8
        i0 = (
            (par * S + r8) * (HID // 2)
            + (kh * 4096 + wave * 512 + 8 * g) // 2
            + 2 * (t // 8)
        )
        rxb = preg(own, "rx")
        swp = lambda old, src, up: [
            fx.Int32(
                update_dpp_i32(
                    old[e],
                    src[e],
                    0x118 if up else 0x108,
                    0xF,
                    0xC if up else 0x3,
                    False,
                )
            )
            for e in range(2)
        ]
        sqs = []
        for it in range_constexpr(NL):
            e = tid + THREADS * it
            sqs.append(
                [
                    (
                        preg(own, "xs"),
                        (par * BLOCKS + kh * 128 + e // (S // 2)) * S
                        + 2 * (e % (S // 2)),
                        2,
                    )
                ]
            )
        sqv = [poll_load(x, None, CM_SYS)() for x in sqs]
        for j in range_constexpr(4):
            specs = []
            for qq in range_constexpr(4):
                for h in range_constexpr(NL):
                    specs.append(
                        (rxb, i0 + (KCH * j + 32 * qq) // 2 + h * 8 * (HID // 2), 2)
                    )
            allspecs.append(specs)
            pre.append(
                poll_load(specs, None, CM_SYS)() if const_expr(j < AHEAD) else None
            )
        for j in range_constexpr(4):
            got = mb_poll(
                tag, A["health"], allspecs[j], RID["rx"], cm=CM_SYS, sleep=2, v0=pre[j]
            )
            if const_expr(j + AHEAD < 4):
                pre[j + AHEAD] = poll_load(allspecs[j + AHEAD], None, CM_SYS)()
            opj = (
                [lds4(ck, (4 * j + i) * 4 * THREADS) for i in range(4)]
                if const_expr(j < 2)
                else ops[j - 2]
            )
            for qq in range_constexpr(4):
                lo_, hi_ = (
                    got[NL * qq],
                    got[NL * qq + NL - 1],
                )  # rows r8 and (16 rows) 8 + r8
                first = lo_ if const_expr(NL == 1) else swp(lo_, hi_, True)
                xw = fx.Vector.from_elements(
                    list(first) + swp(hi_, lo_, False), fx.Int32
                )
                acc = mfma_bf16(bfv(operand(opj, qq)), bfv(xw), acc)
        fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
        # the squares of this half's 128 column blocks: lane bits below S / 2 = token pair, the others blocks
        q0, q1 = fx.Float32(0.0), fx.Float32(0.0)
        for it in range_constexpr(NL):
            got = mb_poll(tag, A["health"], sqs[it], RID["xs"], cm=CM_SYS, v0=sqv[it])
            q0, q1 = q0 + f32(got[0][0]), q1 + f32(got[0][1])
        offs = [o for o in (4, 8, 16, 32) if o >= S // 2]
        q0, q1 = butterfly(q0, offs), butterfly(q1, offs)
        if lane < S // 2:
            fx.ptr_store(q0, ssl + wave * 16 + 2 * lane)
            fx.ptr_store(q1, ssl + wave * 16 + 2 * lane + 1)
        gpu.barrier()
        # wave w serves rank w
        if lane < 64:
            for it in range_constexpr(S // 8):
                rp, tt = lane % 8, lane // 8 + 8 * it
                i = (kh * S + tt) * (2 * GRP) + (u % 8) * 16 + 2 * rp
                if (u < 8) | (wave == 0):
                    v = [rowsum(red, 1, 0, 2 * rp + e, tt) for e in range(2)]
                    peer = tab(A["ptab"], uniform(wave), 1, 0, 1)[0]
                    dst = uniform64(
                        (u < 8).select(
                            preg(peer, "cf")
                            + fx.Int64((par * W + A["rank"]) * (2 * S * 2 * GRP))
                            * fx.Int64(8),
                            reg(A["scratch"], "sc"),
                        )
                    )
                    put2(tag, dst, i, v[0], v[1], CM_SYS)
        if (u == 0) & (lane < S):
            q = fx.Float32(0.0)
            for w in range_constexpr(WAVES):
                q = q + fx.ptr_load(ssl + w * 16 + lane)
            peer = tab(A["ptab"], uniform(wave), 1, 0, 1)[0]
            mb_put(
                tag,
                preg(peer, "cs"),
                ((par * W + A["rank"]) * 2 + kh) * S + lane,
                q,
                CM_SYS,
            )

    # ---------------------------------------------------------------- chain: owner
    def push_x(A, tag, par, t, pp, r, ww):
        """The columns' residual times the next norm weight, and its sum of squares, to every rank."""
        c = A["bid"] - NSTREAM
        r0, r1 = bf_lo(r), bf_hi(r)
        x = bf16_pair(r0 * bf_lo(ww), r1 * bf_hi(ww))
        ss = butterfly(r0 * r0 + r1 * r1, (1, 2, 4, 8))
        i = (par * S + t) * (HID // 2) + (A["rank"] * OWN + c * 32) // 2 + pp
        j = (par * BLOCKS + A["rank"] * 32 + c) * S + t
        for p in peers(A):
            mb_put(tag, preg(p, "rx"), i, x, CM_SYS)
            st_if(
                pp == 0,
                fx.Vector.from_elements([ss.bitcast(fx.Int32), tag], fx.Int32),
                preg(p, "xs"),
                j * 2,
                CM_SYS,
            )

    def next_norm(A, layer, half):
        """The norm weight behind a half: the layer's second norm, the next layer's first or the final one."""
        return wp(A, layer, T_HALF[1]) if half == 0 else wp(A, layer + 1, 0)

    @traced
    def stage_in(A, L, x_in):
        """Launch entry: r = the embeddings, already on every rank: rows into the own `rx`."""
        tid, lane, wave = ids(A)
        c = A["bid"] - NSTREAM
        rk = L.keep.r.ptr
        tag = A["tag0"]
        own = me(A)
        for it in range_constexpr(S * 64 // THREADS):
            e = tid + THREADS * it
            t, u = e // 64, (e % 64) * 2
            v = ld_vec(x_in, (t * HID + c * 256) // 2 + u, 2)
            nw = ld_vec(wp(A, fx.Int32(0), 0), (c * 256) // 2 + u, 2)
            q = [bf_lo(v[0]), bf_hi(v[0]), bf_lo(v[1]), bf_hi(v[1])]
            ss = butterfly(
                q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3], (1, 2, 4)
            )
            st_if(
                u % 16 == 0,
                fx.Vector.from_elements([ss.bitcast(fx.Int32), tag], fx.Int32),
                preg(own, "xs"),
                ((c * 8 + u // 16) * S + t) * 2,
                CM_SYS,
            )
            v = [
                bf16_pair(q[2 * j] * bf_lo(nw[j]), q[2 * j + 1] * bf_hi(nw[j]))
                for j in range(2)
            ]
            bo.buffer_store(
                fx.Vector.from_elements([v[0], tag, v[1], tag], fx.Int32),
                rsrc(preg(own, "rx")),
                (t * (HID // 2) + c * 128 + u) * 2,
                cache_modifier=CM_SYS,
            )
        if tid < 16 * S:
            t, pp = tid // 16, tid % 16
            r = ld_i32(x_in, (t * HID + A["rank"] * OWN + c * 32) // 2 + pp)
            fx.ptr_store(r, rk + tid)
        gpu.barrier()

    @traced
    def stage_own(A, L, layer, half, tag, par):
        """r(p + 1) of this CTA's columns from the partials of phase p (tag, par), pushed with tag + 1."""
        tid, lane, wave = ids(A)
        c = A["bid"] - NSTREAM
        rk, y, cl, rl = (
            L.keep.r.ptr,
            L.un.ow.peek().y.ptr,
            L.un.ow.peek().cf.ptr,
            L.un.ow.peek().rs.ptr,
        )
        own = me(A)
        # side-1 coefficients of the 2 groups and the token factors: written long before
        if tid < 2 * S:
            t, tap = tid // 2, tid % 2
            b = reg(A["scratch"], "sc")
            i = t * (2 * GRP) + tap * GRP + 2 * c
            got = mb_poll(
                tag, A["health"], [(b, i, 2), (b, S * 2 * GRP + i, 2)], RID["sc"]
            )
            for g in range_constexpr(2):
                fx.ptr_store(
                    f32(got[0][g]) + f32(got[1][g]), cl + (t * 4 + tap * 2 + g)
                )
        if tid < S:
            i = (par * W + A["rank"]) * (2 * S) + tid
            got = mb_poll(
                tag,
                A["health"],
                [(preg(own, "cs"), i, 1), (preg(own, "cs"), i + S, 1)],
                RID["cs"],
                cm=CM_SYS,
            )
            fx.ptr_store(rs_of(f32(got[0][0]), f32(got[1][0])), rl + tid)
        live = tid < 16 * S
        t, pp = fx.min(tid // 16, S - 1), tid % 16
        col = A["rank"] * OWN + c * 32 + 2 * pp
        wb = wp(A, layer, T_HALF[half] + 2)
        b0 = ld_i32(wb, (2 * HID + col) // 2)
        b1 = ld_i32(wb, (3 * HID + col) // 2)
        ww = ld_i32(next_norm(A, layer, half), col // 2)
        if live:
            specs = [
                (preg(own, "pp"), ((par * W + s) * S + t) * (OWN // 2) + c * 16 + pp, 1)
                for s in range(W)
            ]
            got = mb_poll(tag, A["health"], specs, RID["pp"], cm=CM_SYS)
            y0, y1 = bf_lo(got[0][0]), bf_hi(got[0][0])
            for s in range_constexpr(1, W):
                y0, y1 = y0 + bf_lo(got[s][0]), y1 + bf_hi(got[s][0])
            fx.ptr_store(bf16_pair(y0, y1), y + tid)
        gpu.barrier()
        if live:
            g = pp // 8
            rs = fx.ptr_load(rl + t)
            d0 = bf16_round(fx.ptr_load(cl + (t * 4 + g)) * rs)
            d1 = bf16_round(fx.ptr_load(cl + (t * 4 + 2 + g)) * rs)
            yc = fx.ptr_load(y + tid)
            yp = (t % BLK == 0).select(
                fx.Int32(0), fx.ptr_load(y + fx.max(tid - 16, 0))
            )
            o0 = bf16_round((bf_lo(b0) + d0) * bf_lo(yc) + (bf_lo(b1) + d1) * bf_lo(yp))
            o1 = bf16_round((bf_hi(b0) + d0) * bf_hi(yc) + (bf_hi(b1) + d1) * bf_hi(yp))
            r = fx.ptr_load(rk + tid)
            r = bf16_pair(bf_lo(r) + o0, bf_hi(r) + o1)
            push_x(A, tag + 1, (1 - par) if key.slots == 2 else par + 1, t, pp, r, ww)
            fx.ptr_store(r, rk + tid)
        gpu.barrier()

    @traced
    def stage_final(A, L, out, tag, par):
        """The final norm: CTA c < S writes row c on this rank."""
        tid, lane, wave = ids(A)
        c = A["bid"] - NSTREAM
        own = me(A)
        ssl = L.un.cc.peek().ss.ptr
        if c < S:
            specs = [
                (preg(own, "rx"), (par * S + c) * (HID // 2) + 8 * tid + 2 * j, 2)
                for j in range(4)
            ]
            got = mb_poll(tag, A["health"], specs, RID["rx"], cm=CM_SYS, sleep=2)
            rw = [x for v in got for x in v]
            sq = mb_poll(
                tag,
                A["health"],
                [(preg(own, "xs"), (par * BLOCKS + tid % BLOCKS) * S + c, 1)],
                RID["xs"],
                cm=CM_SYS,
            )
            ss = butterfly(
                (tid < BLOCKS).select(f32(sq[0][0]), fx.Float32(0.0)),
                (1, 2, 4, 8, 16, 32),
            )
            if lane == 0:
                fx.ptr_store(ss, ssl + wave)
            gpu.barrier()
            s = fx.Float32(0.0)
            for w in range_constexpr(WAVES):
                s = s + fx.ptr_load(ssl + w)
            rs = rs_of(s, fx.Float32(0.0))
            for j in range_constexpr(2):
                o = [
                    bf16_pair(bf_lo(rw[4 * j + e]) * rs, bf_hi(rw[4 * j + e]) * rs)
                    for e in range(4)
                ]
                bo.buffer_store(
                    fx.Vector.from_elements(o, fx.Int32),
                    rsrc(out),
                    c * (HID // 2) + 8 * tid + 4 * j,
                )

    # ---------------------------------------------------------------- stream: conv0
    @traced
    def stage_conv0(A, L, layer, half, tag, par):
        """H of this CTA's K eighth and side 0 of the convolution -> LDS x[t][K]."""
        tid, lane, wave = ids(A)
        k8 = A["bid"] % 8
        cl, rl, x = (
            L.un.conv.peek().cf.ptr,
            L.un.conv.peek().rs.ptr,
            L.un.conv.peek().x.ptr,
        )
        own = me(A)
        col = k8 * XQ + 2 * tid
        wb = wp(A, layer, T_HALF[half] + 2)
        b0 = ld_i32(wb, col // 2)
        b1 = ld_i32(wb, (HID + col) // 2)
        cfs = []
        for it in range_constexpr(S // 8):
            e = tid + THREADS * it
            i = ((par * W + k8) * (2 * S) + e // 64) * (2 * GRP) + (e % 64) * 2
            cfs.append([(preg(own, "cf"), i, 2), (preg(own, "cf"), i + S * 2 * GRP, 2)])
        i = (par * W + k8) * (2 * S) + tid % S
        css = [(preg(own, "cs"), i, 1), (preg(own, "cs"), i + S, 1)]
        specs = [
            (preg(own, "rx"), (par * S + t) * (HID // 2) + col // 2, 1)
            for t in range(S)
        ]
        # all first loads together: in the usual case one round trip after the coefficients land
        cfv = [poll_load(x, None, CM_SYS)() for x in cfs]
        csv, rxv = poll_load(css, None, CM_SYS)(), poll_load(specs, None, CM_SYS)()
        for it in range_constexpr(S // 8):
            e = tid + THREADS * it
            t, rp = e // 64, (e % 64) * 2
            got = mb_poll(
                tag, A["health"], cfs[it], RID["cf"], cm=CM_SYS, sleep=2, v0=cfv[it]
            )
            for q in range_constexpr(2):
                fx.ptr_store(f32(got[0][q]) + f32(got[1][q]), cl + (t * 128 + rp + q))
        got = mb_poll(tag, A["health"], css, RID["cs"], cm=CM_SYS, v0=csv)
        rs_ = rs_of(f32(got[0][0]), f32(got[1][0]))
        if tid < S:
            fx.ptr_store(rs_, rl + tid)
        got = mb_poll(tag, A["health"], specs, RID["rx"], cm=CM_SYS, v0=rxv)
        gpu.barrier()
        g = tid // 8
        p0, p1 = fx.Float32(0.0), fx.Float32(0.0)
        for t in range_constexpr(S):
            rs = fx.ptr_load(rl + t)
            d0 = bf16_round(fx.ptr_load(cl + (t * 128 + g)) * rs)
            d1 = bf16_round(fx.ptr_load(cl + (t * 128 + 64 + g)) * rs)
            h0 = bf16_round(bf_lo(got[t][0]) * rs)
            h1 = bf16_round(bf_hi(got[t][0]) * rs)
            o0, o1 = (bf_lo(b0) + d0) * h0, (bf_hi(b0) + d0) * h1
            if const_expr(t % BLK > 0):
                o0, o1 = o0 + (bf_lo(b1) + d1) * p0, o1 + (bf_hi(b1) + d1) * p1
            fx.ptr_store(bf16_pair(o0, o1), x + t * ((XQ + XP) // 2) + tid)
            p0, p1 = h0, h1
        gpu.barrier()

    def x_ops(x, lane, wave):
        t, g = fx.min(lane % 16, S - 1), lane // 16
        return [
            [
                lds4(x, t * ((XQ + XP) // 2) + (wave * KCH + 8 * g + 32 * qq) // 2)
                for qq in range(4)
            ]
        ]

    # ---------------------------------------------------------------- stream: QKV
    def qkv_loads(A, layer, lane, wave):
        gq, k8 = A["bid"] // 8, A["bid"] % 8
        rows = [fx.min(gq + NG * n, QKV_ROWS // 16 - 1) * 16 for n in range(NQT)]
        return tiles(wp(A, layer, T_QKV), rows, HID, [k8 * XQ + wave * KCH], lane)

    @traced
    def stage_qkv(A, L, ops, tag):
        tid, lane, wave = ids(A)
        gq, k8 = A["bid"] // 8, A["bid"] % 8
        red, x = L.un.conv.peek().red.ptr, L.un.conv.peek().x.ptr
        xb = x_ops(x, lane, wave)
        for n in range_constexpr(NQT):
            fx.ptr_store(mul(ops[n], xb), red + ((wave * NQT + n) * 64 + lane) * 4)
        gpu.barrier()
        if tid < NQT * 8 * S:
            n, t, rp = tid // (8 * S), (tid // 8) % S, tid % 8
            tl = gq + NG * n
            v = [rowsum(red, NQT, n, 2 * rp + e, t) for e in range(2)]
            i = (((tl // 8) * S + t) * 8 + k8) * HD + (tl % 8) * 16 + 2 * rp
            if tl < QKV_ROWS // 16:
                put2(tag, reg(A["scratch"], "qx"), i, v[0], v[1])
        gpu.barrier()

    @traced
    def stage_heads(A, L, layer, tag):
        """CTA i < 10 S: head i // S (8 q, k, v) of token i % S: sum, norm, RoPE, store, flag."""
        tid, lane, wave = ids(A)
        sl = L.un.sm.peek().s.ptr
        item = A["bid"]
        if item < NITEM:
            hh, t = item // S, item % S
            got = mb_poll(
                tag,
                A["health"],
                [(reg(A["scratch"], "qx"), (item * 8 + wave) * HD + 2 * lane, 2)],
                RID["qx"],
            )
            for e in range_constexpr(2):
                fx.ptr_store(f32(got[0][e]), sl + (wave * HD + 2 * lane + e))
            gpu.barrier()
            if wave == 0:
                p = lane
                x = []
                for e in range_constexpr(2):
                    s = fx.Float32(0.0)
                    for w in range_constexpr(8):
                        s = s + fx.ptr_load(sl + (w * HD + 2 * p + e))
                    x.append(bf16_round(s))
                isv, isq = hh == HQ + 1, hh < HQ
                wn = isq.select(
                    ld_i32(wp(A, layer, T_QN), p), ld_i32(wp(A, layer, T_KN), p)
                )
                ss = butterfly(x[0] * x[0] + x[1] * x[1], (1, 2, 4, 8, 16, 32))
                rs = hw_rsq(ss * fx.Float32(1.0 / HD) + fx.Float32(EPS))
                n0, n1 = (
                    bf16_round(x[0] * rs * bf_lo(wn)),
                    bf16_round(x[1] * rs * bf_hi(wn)),
                )
                # NeoX RoPE: channel i < 64 pairs with i + 64 (lane p with p + 32)
                pos = smem32(A["pos"], t * 2)
                cs = ld_i32(A["cos_sin"], pos * (HD // 2) + p % 32)
                sn = ld_i32(A["cos_sin"], pos * (HD // 2) + HD // 4 + p % 32)
                m0, m1 = xshfl(n0, 32), xshfl(n1, 32)
                sg = (p < 32).select(fx.Float32(-1.0), fx.Float32(1.0))
                r0 = n0 * bf_lo(cs) + sg * m0 * bf_lo(sn)
                r1 = n1 * bf_hi(cs) + sg * m1 * bf_hi(sn)
                o0, o1 = isv.select(x[0], r0), isv.select(x[1], r1)
                if isq:
                    bo.buffer_store(
                        bf16_pair(o0, o1),
                        rsrc(reg(A["scratch"], "q")),
                        (t * QROWS + hh * HD) // 2 + p,
                        cache_modifier=CM_DEV,
                    )
                else:
                    kv, kvs = tab(A["dtab"], layer, D_WORDS, 0, 2)
                    ks, vs = tab(A["dtab"], layer, D_WORDS, 5, 2)
                    slot = smem32(tab(A["dtab"], layer, D_WORDS, 7, 1)[0], t * 2)
                    vo = isv.select(fx.Int32(HD), fx.Int32(0))
                    if const_expr(KV8):
                        w8 = e4m3_dword(
                            o0, o1, fx.Float32(1.0) / f32(smem32(isv.select(vs, ks), 0))
                        )
                    if slot >= 0:
                        eoff = fx.Int64(slot >> 4) * kvs + fx.Int64(
                            (slot & 15) * 2 * HD + vo
                        )
                        if const_expr(KV8):
                            st_if(p % 2 == 0, w8, kv + eoff, p // 2, CM_DEV)
                        else:
                            bo.buffer_store(
                                bf16_pair(o0, o1),
                                rsrc(kv + eoff * fx.Int64(2)),
                                p,
                                cache_modifier=CM_DEV,
                            )
            drain()
            gpu.barrier()
            if tid == 0:
                mb_put(tag, reg(A["scratch"], "qf"), item, fx.Int32(1))

    # ---------------------------------------------------------------- stream: attention
    def tr16(ptr, byte):
        p = fx.to_llvm_ptr(fx.inttoptr(ptr.type, fx.Int64(byte)))
        return fx.Vector(
            rocdl.ds_read_tr16_b64(T.vec(4, T.bf16), p).result, (4,), fx.BFloat16
        )

    def widen(w):
        out = []
        for hi in (False, True):
            v = fx.Vector(
                rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.vec(2, T.bf16),
                    fx.Int32(w).ir_value(),
                    fx.Float32(1.0).ir_value(),
                    hi,
                ),
                (2,),
                fx.BFloat16,
            )
            out.append(v.bitcast(fx.Int32)[0])
        return out

    def seg_unit(seg, row, dq):
        return ((seg * 64 + row) * 32 + dq) * 4

    PLANE = NR * NSEG * 64 * 32 * 4  # dwords

    @traced
    def stage_split(A, L, layer, tag):
        """CTA (request, j): keys [t0, t0 + 128) x the request's 64 q rows. 8 waves = 4 row quarters x 2
        tiles of 64 keys. Keys written by this launch are loaded after the heads' flags, the others before."""
        tid, lane, wave = ids(A)
        j0 = A["bid"] - SPLIT0
        kvl, mrg = L.un.at.peek().kv.ptr, L.un.at.peek().mrg.ptr
        if (j0 >= 0) & (j0 < NR * NSEG):
            req, jseg = j0 // NSEG, j0 % NSEG
            kvb = fx.Int32(fx.ptrtoint(kvl))
            kvc, kvs, bt, bts, sq = tab(A["dtab"], layer, D_WORDS, 0, 5)
            seq = smem32(sq, req)
            ctx = seq - BLK
            lo = fx.max(ctx - WIN + 1, 0)
            t0 = (lo // 64) * 64 + jseg * 128
            ltl, lkey, lch = tid // 256, (tid % 256) // 4, tid % 4
            key_ = t0 + ltl * 64 + lkey
            ok = (key_ >= lo) & (key_ < seq)
            page = uniform(
                ld_i32_if(
                    (key_ // 16 * 16 < seq) & ((key_ // 16 + 1) * 16 > lo),
                    bt,
                    req * fx.Int32(bts) + key_ // 16,
                    OOB_BOUND,
                )
            )
            scale = fx.Float32(LOG2E * HD**-0.5)
            if const_expr(KV8):
                base = kvc + fx.Int64(page) * kvs
                off = (key_ % 16) * (2 * HD // 4) + 8 * lch
                step_ = [0, 4, HD // 4, HD // 4 + 4]
                scale = scale * f32(smem32(tab(A["dtab"], layer, D_WORDS, 5, 1)[0], 0))
            else:
                base = kvc + fx.Int64(page) * kvs * fx.Int64(2)
                off = (key_ % 16) * HD + 16 * lch
                step_ = [0, 4, 8, 12, HD // 2, HD // 2 + 4, HD // 2 + 8, HD // 2 + 12]
            old = uniform((t0 + 128 <= ctx).select(fx.Int32(1), fx.Int32(0))) != 0
            e0 = [ld_vec_if(ok & old, base, off + o, 4, OOB_BOUND) for o in step_]
            if tid < 80:
                hh, t = tid // 8, req * BLK + tid % 8
                mb_poll(
                    tag,
                    A["health"],
                    [(reg(A["scratch"], "qf"), hh * S + t, 1)],
                    RID["qf"],
                )
            gpu.barrier()
            e1 = [
                ld_vec_if(ok & ~old, base, off + o, 4, OOB_BOUND, CM_DEV) for o in step_
            ]
            qr, wtl, r16, g = wave % 4, wave // 4, lane % 16, lane // 16
            row = 16 * qr + r16
            tok, head = row // HQ, row % HQ
            qb = [
                ld_vec(
                    reg(A["scratch"], "q"),
                    ((req * BLK + tok) * QROWS + head * HD + 32 * c + 8 * g) // 2,
                    4,
                    CM_DEV,
                )
                for c in range(4)
            ]
            kv = [a[i] | b[i] for a, b in zip(e0, e1) for i in range(4)]
            if const_expr(KV8):
                kv = [w for v in kv for w in widen(v)]
            for kind in range_constexpr(2):
                b0 = ((ltl * 2 + kind) * 64 + lkey) * KPW + 16 * lch
                for q in range_constexpr(4):
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            kv[16 * kind + 4 * q : 16 * kind + 4 * q + 4], fx.Int32
                        ),
                        kvl + b0 + 4 * q,
                    )
            gpu.barrier()
            raw = []
            for n in range_constexpr(4):
                sv = fx.Vector.filled(4, 0.0, fx.Float32)
                for c in range_constexpr(4):
                    a = lds4(
                        kvl, (wtl * 2 * 64 + 16 * n + r16) * KPW + (32 * c + 8 * g) // 2
                    )
                    sv = mfma_bf16(bfv(a), bfv(qb[c]), sv)
                raw += [sv[i] for i in range(4)]
            xs = []
            qpos = ctx + tok
            for n in range_constexpr(4):
                for i in range_constexpr(4):
                    k = t0 + wtl * 64 + 16 * n + 4 * g + i
                    xs.append(
                        ((k < seq) & (k >= 0) & (qpos - k < WIN)).select(
                            raw[4 * n + i] * scale, fx.Float32(NEG)
                        )
                    )
            fmx = lambda a, b: (a > b).select(a, b)
            m = xs[0]
            for i in range_constexpr(1, 16):
                m = fmx(m, xs[i])
            m = xred(xred(m, 16, fmx), 32, fmx)
            mz = (m > fx.Float32(NEG)).select(m, fx.Float32(0.0))
            ps = [hw_exp2(x - mz) for x in xs]
            exps = ps[0]
            for i in range_constexpr(1, 16):
                exps = exps + ps[i]
            exps = xred(xred(exps, 16, lambda a, b: a + b), 32, lambda a, b: a + b)
            pb = [
                fx.Vector.from_elements(
                    [
                        bf16_pair(ps[8 * c + 2 * i], ps[8 * c + 2 * i + 1])
                        for i in range(4)
                    ],
                    fx.Int32,
                )
                for c in range(2)
            ]
            acc = []
            for j in range_constexpr(8):
                a_ = fx.Vector.filled(4, 0.0, fx.Float32)
                for c in range_constexpr(2):
                    vb = (
                        kvb
                        + (
                            ((wtl * 2 + 1) * 64 + 32 * c + 4 * g + r16 // 4) * (HD + 8)
                            + 16 * j
                            + 4 * (r16 % 4)
                        )
                        * 2
                    )
                    a = tr16(kvl, vb).shuffle(
                        tr16(kvl, vb + 16 * (HD + 8) * 2), [0, 1, 2, 3, 4, 5, 6, 7]
                    )
                    a_ = mfma_bf16(a, bfv(pb[c]), a_)
                acc.append(a_)
            mb = (qr * 64 + lane) * 34
            if wtl == 1:
                fx.ptr_store(m, mrg + mb)
                fx.ptr_store(exps, mrg + mb + 1)
                for j in range_constexpr(8):
                    for i in range_constexpr(4):
                        fx.ptr_store(acc[j][i], mrg + mb + 2 + 4 * j + i)
            gpu.barrier()
            if wtl == 0:
                m1, l1 = fx.ptr_load(mrg + mb), fx.ptr_load(mrg + mb + 1)
                mm = fmx(m, m1)
                mq = (mm > fx.Float32(NEG)).select(mm, fx.Float32(0.0))
                a0, a1 = hw_exp2(m - mq), hw_exp2(m1 - mq)
                lf = exps * a0 + l1 * a1
                res = rsrc(reg(A["scratch"], "at"))
                for j in range_constexpr(8):
                    o = [
                        acc[j][i] * a0 + fx.ptr_load(mrg + mb + 2 + 4 * j + i) * a1
                        for i in range(4)
                    ]
                    i_ = seg_unit(req * NSEG + jseg, row, 4 * j + g)
                    for pl_, un in enumerate((o[:3], [o[3], mm, lf])):
                        bo.buffer_store(
                            fx.Vector.from_elements(
                                [v.bitcast(fx.Int32) for v in un] + [tag], fx.Int32
                            ),
                            res,
                            i_ + pl_ * PLANE,
                            cache_modifier=CM_DEV,
                        )
            gpu.barrier()

    @traced
    def stage_merge(A, L, layer, tag):
        """CTA MERGE0 + i: output row i (token i // 8, head i % 8), 512 threads = 16 segments x 32 d quads."""
        tid, lane, wave = ids(A)
        i = A["bid"] - MERGE0
        gl = L.un.mg.peek().g.ptr
        if (i >= 0) & (i < 8 * S):
            sl, dq = tid // 32, tid % 32
            req, row = i // 64, i % 64
            b = reg(A["scratch"], "at")
            segs = [
                (sl < 16, sl),
                (sl == 0, fx.Int32(16)),
            ]
            at = []
            for ok, s in segs:
                j = seg_unit(req * NSEG + s, row, dq)
                at += [
                    ok.select(j, fx.Int32(OOB_DW)),
                    ok.select(j + PLANE, fx.Int32(OOB_DW)),
                ]

            def load():
                return [ld_vec(b, x, 4, CM_DEV, OOB_BOUND) for x in at]

            def pending(v):
                return (
                    (v[0][3] != tag)
                    | (v[1][3] != tag)
                    | ((sl == 0) & ((v[2][3] != tag) | (v[3][3] != tag)))
                )

            v = spin(load, pending, A["health"], RID["at"], i, tag, tag_at=3)
            v = [u[e] for u in v for e in range(4)]
            has1 = sl == 0
            m0, l0 = f32(v[5]), f32(v[6])
            m1 = has1.select(f32(v[13]), fx.Float32(NEG))
            l1 = f32(v[14])
            o0 = [f32(v[0]), f32(v[1]), f32(v[2]), f32(v[4])]
            o1 = [f32(v[8]), f32(v[9]), f32(v[10]), f32(v[12])]

            def comb(ma, la, aa, mb, lb, ab):
                mm = (ma > mb).select(ma, mb)
                mq = (mm > fx.Float32(NEG)).select(mm, fx.Float32(0.0))
                wa, wb = hw_exp2(ma - mq), hw_exp2(mb - mq)
                return mm, la * wa + lb * wb, [x * wa + y * wb for x, y in zip(aa, ab)]

            M, Ls, Os = comb(m0, l0, o0, m1, l1, o1)
            lowf = lane < 32
            sw = lambda x: (lowf.select(x, xshfl(x, 32)), lowf.select(xshfl(x, 32), x))
            (ma, mb_), (la, lb) = sw(M), sw(Ls)
            os_ = [sw(x) for x in Os]
            M, Ls, Os = comb(ma, la, [x[0] for x in os_], mb_, lb, [x[1] for x in os_])
            if lane < 32:
                k = gl + (wave * 32 + dq) * 6
                fx.ptr_store(M, k)
                fx.ptr_store(Ls, k + 1)
                for e in range_constexpr(4):
                    fx.ptr_store(Os[e], k + 2 + e)
            gpu.barrier()
            if tid < 32:
                M, Ls, Os = (
                    fx.ptr_load(gl + dq * 6),
                    fx.ptr_load(gl + dq * 6 + 1),
                    [fx.ptr_load(gl + dq * 6 + 2 + e) for e in range(4)],
                )
                for w in range_constexpr(1, WAVES):
                    k = gl + (w * 32 + dq) * 6
                    M, Ls, Os = comb(
                        M,
                        Ls,
                        Os,
                        fx.ptr_load(k),
                        fx.ptr_load(k + 1),
                        [fx.ptr_load(k + 2 + e) for e in range(4)],
                    )
                f = fx.Float32(1.0) / (Ls > fx.Float32(0.0)).select(Ls, fx.Float32(1.0))
                if const_expr(KV8):
                    f = f * f32(smem32(tab(A["dtab"], layer, D_WORDS, 6, 1)[0], 0))
                w0, w1 = (
                    bf16_pair(Os[0] * f, Os[1] * f),
                    bf16_pair(Os[2] * f, Os[3] * f),
                )
                j = (i // HQ) * (QROWS // 2) + ((i % HQ) * HD + 4 * dq) // 2
                bo.buffer_store(
                    fx.Vector.from_elements([w0, tag, w1, tag], fx.Int32),
                    rsrc(reg(A["scratch"], "ao")),
                    j * 2,
                    cache_modifier=CM_DEV,
                )
            gpu.barrier()

    # ---------------------------------------------------------------- stream: gate / up
    def gu_loads(A, layer, up, lane, wave):
        gq, k8 = A["bid"] // 8, A["bid"] % 8
        return tiles(
            wp(A, layer, T_GU),
            [up * FF + gq * 128 + 16 * n for n in range(8)],
            HID,
            [k8 * XQ + wave * KCH],
            lane,
        )

    @traced
    def gu_mul(A, L, ops):
        """8 tiles (gate or up) over this CTA's K eighth -> partials."""
        tid, lane, wave = ids(A)
        red, x = L.un.conv.peek().red.ptr, L.un.conv.peek().x.ptr
        xb = x_ops(x, lane, wave)
        for n in range_constexpr(8):
            fx.ptr_store(mul(ops[n], xb), red + ((wave * 8 + n) * 64 + lane) * 4)

    @traced
    def gu_put(A, L, up, tag):
        tid, lane, wave = ids(A)
        gq, k8 = A["bid"] // 8, A["bid"] % 8
        red = L.un.conv.peek().red.ptr
        gpu.barrier()
        for it in range_constexpr(S * 64 // THREADS):
            e = tid + THREADS * it
            t, rp = e // 64, e % 64
            v = [rowsum(red, 8, rp // 8, 2 * (rp % 8) + q, t) for q in range(2)]
            put2(
                tag,
                reg(A["scratch"], "gx"),
                ((gq * 8 + k8) * S + t) * 256 + up * 128 + 2 * rp,
                v[0],
                v[1],
            )
        gpu.barrier()

    @traced
    def stage_act(A, L, tag):
        """CTA (gq, k8): tokens k8 + 8 j of the group's 128 channels: sums over K, SwiGLU -> h, flag."""
        tid, lane, wave = ids(A)
        gq, k8 = A["bid"] // 8, A["bid"] % 8
        sl = L.un.sm.peek().s.ptr
        for j in range_constexpr(NR):
            t = k8 + 8 * j
            b = reg(A["scratch"], "gx")
            i = ((gq * 8 + wave) * S + t) * 256 + 2 * lane
            got = mb_poll(tag, A["health"], [(b, i, 2), (b, i + 128, 2)], RID["gx"])
            for u in range_constexpr(2):
                for e in range_constexpr(2):
                    fx.ptr_store(
                        f32(got[u][e]), sl + (wave * 256 + u * 128 + 2 * lane + e)
                    )
            gpu.barrier()
            if wave == 0:
                h = []
                for e in range_constexpr(2):
                    s = []
                    for u in range_constexpr(2):
                        a = fx.Float32(0.0)
                        for w in range_constexpr(8):
                            a = a + fx.ptr_load(sl + (w * 256 + u * 128 + 2 * lane + e))
                        s.append(bf16_round(a))
                    h.append(
                        bf16_round(
                            s[0]
                            / (fx.Float32(1.0) + hw_exp2(s[0] * fx.Float32(-LOG2E)))
                        )
                        * s[1]
                    )
                bo.buffer_store(
                    bf16_pair(h[0], h[1]),
                    rsrc(reg(A["scratch"], "h")),
                    (t * FF + gq * 128) // 2 + lane,
                    cache_modifier=CM_DEV,
                )
            gpu.barrier()
        drain()
        gpu.barrier()
        if tid == 0:
            mb_put(tag, reg(A["scratch"], "hf"), A["bid"], fx.Int32(1))

    # ---------------------------------------------------------------- programs
    def slot_of(layer, half):
        return fx.Int32(half) if key.slots == 2 else layer * 2 + half

    @traced
    def chain_prog(A, L, x_in, out, layers):
        stage_in(A, L, x_in)
        layer = fx.Int32(0)
        ops = coef_loads(A, L, layer, 0)
        while layer < layers:
            ta = sfresh(A["tag0"] + 2 * layer)
            gpu.barrier()
            stage_coef(A, L, ops, ta, slot_of(layer, 0))
            opm = coef_loads(A, L, layer, 1)
            stage_o(A, L.un, layer, ta, slot_of(layer, 0))
            stage_own(A, L, layer, 0, ta, slot_of(layer, 0))
            stage_coef(A, L, opm, ta + 1, slot_of(layer, 1))
            opn = coef_loads(A, L, fx.min(layer + 1, LAYERS - 1), 0)
            tid, lane, wave = ids(A)
            od = dn_loads(A, layer, lane, wave)
            stage_dn(A, L.un, od, ta + 1, slot_of(layer, 1))
            stage_own(A, L, layer, 1, ta + 1, slot_of(layer, 1))
            ops = opn
            layer = layer + 1
        if layers == LAYERS:
            stage_final(A, L, out, A["tag0"] + PHASES, fx.Int32(PHASES % key.slots))

    @traced
    def stream_prog(A, L, layers):
        layer = fx.Int32(0)
        tid, lane, wave = ids(A)
        ops = qkv_loads(A, layer, lane, wave)
        while layer < layers:
            ta = sfresh(A["tag0"] + 2 * layer)
            stage_conv0(A, L, layer, 0, ta, slot_of(layer, 0))
            stage_qkv(A, L, ops, ta)
            stage_heads(A, L, layer, ta)
            stage_split(A, L, layer, ta)
            oo = o_loads(A, layer)
            stage_merge(A, L, layer, ta)
            stage_o(A, L.un, layer, ta, slot_of(layer, 0), oo)
            tid, lane, wave = ids(A)
            og = gu_loads(A, layer, 0, lane, wave)
            stage_conv0(A, L, layer, 1, ta + 1, slot_of(layer, 1))
            gu_mul(A, L, og)
            tid, lane, wave = ids(A)
            ou = gu_loads(A, layer, 1, lane, wave)
            gu_put(A, L, 0, ta + 1)
            gu_mul(A, L, ou)
            tid, lane, wave = ids(A)
            od = dn_loads(A, layer, lane, wave)
            gu_put(A, L, 1, ta + 1)
            stage_act(A, L, ta + 1)
            stage_dn(A, L.un, od, ta + 1, slot_of(layer, 1))
            layer = layer + 1
            tid, lane, wave = ids(A)
            ops = qkv_loads(A, fx.min(layer, LAYERS - 1), lane, wave)

    class Lds:
        def __init__(self, un, keep):
            self.un, self.keep = un, keep

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kern(x_in: Int64, out: Int64, wtab: Int64, dtab: Int64, ptab: Int64, pos: Int64, cos_sin: Int64, scratch: Int64,
             epoch: Int64, health: Int64, rank: Int32, layers: Int32):  # fmt: skip
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        alloc = fx.SharedAllocator()
        un = alloc.allocate(LUnion)
        keep = alloc.allocate(LKeep).peek()
        L = Lds(un, keep)
        ep = uniform(ld_i32(epoch, 0, CM_DEV))
        A = {"tid": tid, "bid": bid, "scratch": scratch, "health": health, "rank": rank, "tag0": (ep & 0x1FFFFFF) * 64 + 1,
             "ptab": ptab, "wtab": wtab, "dtab": dtab, "pos": pos, "cos_sin": cos_sin}  # fmt: skip
        if bid >= NSTREAM:
            chain_prog(A, L, x_in, out, layers)
        else:
            stream_prog(A, L, layers)
        # every CTA read the epoch at its entry, and CTA 224 leaves behind the final rows, which need every
        # other CTA
        if (bid == NSTREAM) & (tid == 0) & (layers == LAYERS):
            bo.buffer_store(ep + 1, rsrc(epoch), 0, cache_modifier=CM_DEV)

    @flyc.jit
    def launch(x_in: Int64, out: Int64, wtab: Int64, dtab: Int64, ptab: Int64, pos: Int64, cos_sin: Int64, scratch: Int64,
               epoch: Int64, health: Int64, rank: Int32, layers: Int32, stream: fx.Stream = fx.Stream(None)):  # fmt: skip
        _ = _KEYSTR
        kern(
            x_in,
            out,
            wtab,
            dtab,
            ptab,
            pos,
            cos_sin,
            scratch,
            epoch,
            health,
            rank,
            layers,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    _BUILDS[key] = compiled_once(launch)
    return _BUILDS[key]
