# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: B023, D403, E402, E501, F811, F841, SIM102, SIM108, SIM300
"""The fused decoder-layer launch of the Muse Spark TP8 decode (gfx950, FlyDSL).

One persistent launch a rank on 256 CTAs of 12 waves, 8 rows of one request:
`run_full(L)` runs layer L's MoE half (phase A + MoE, `moe_half`), the
all-reduce of the route rows with the post-expert finalize (phase F), the
unpooler (D), then layer L+1's input norm, QKV + o-gate GEMV, QK-norm, RoPE and
KV insert (B), attention over the FP8 e4m3 KV cache, merge, o-norm / gate and
o_proj (C) and the o_proj all-reduce (AR#1). `run_layer` is the same launch
without phase A + MoE (its route rows come from the caller).

Wave roles: waves 0..8 B tile waves (one 16-row weight tile each; wave 8 the
stream wave), wave 9 the B poll thread, wave 10 the C index chain (block table
-> page ids in LDS); in C, waves 0..7 attention / merge and waves 8..11
o_proj. C roles come from a host table (attention CTA = kv head x key
segment, merge CTA = q head x token).

Ordering: every launch reads its epoch LC[bid] and stores LC + 1 at exit;
counters wait for 16 (LC + 1) arrivals, tagged 8-B words carry LC + 1 in their
high half, parity regions alternate with LC & 1. All-reduces push 16-B atoms
with system-scope stores into the peers' IPC-mapped inboxes (payload = flag,
sentinel 0xFFFFFFFF), see `comm`.

Health: every spin is bounded by 2 s. Local waits leave a sticky word and a
record (1, cur, target, bid, time, which) in HLT; peer waits set the global
word of the peer buffer (code << 8 | rank + 1) and broadcast it, so the peers
fail-stop instead of hanging; a launch that finds the global word set skips
its pushes and its waits exit at once.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.communication_ops_utils import (
    _to_ptr_global,
    atomic_add_agent,
)
from aiter.ops.flydsl.kernels.kernels_common import LOG2E, create_llvm_ptr
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.muse_spark.amd.mono.kernels.dev import (
    CM_DEV,
    CM_NT,
    ballot,  # Flag poll
    bf16_pair,
    butterfly,
    hw_exp2,
    hw_rsq,
    memrealtime,
    readlane,
    traced,
    wave_sum,
    xred,
    xshfl,
)
from vllm.models.muse_spark.amd.mono.kernels.dev import readlane as _readlane

from .ordering import (
    av_load_b128_f32,
    av_store_b128_f32,
    fence_acquire_agent_avnone,
    poll_agent,
    rmw_add_acqrel_avnone,
    wg_sync,
)
from .phase_b import _addr, _dma, _rs, _wait_ctr, _waitvm

_addr_raw = _addr


class _DSlot:
    """Lazy scalar descriptor slot: emits s_buffer_load_dwordx2 at point of use instead of holding live SGPRs."""

    __slots__ = ("rs", "idx")

    def __init__(self, rs, idx):
        self.rs = rs
        self.idx = idx

    def addr(self):
        lo = fx.Int32(
            bo.buffer_load(self.rs, fx.Int32(self.idx * 2), vec_width=1, is_scalar=True)
        )
        hi = fx.Int32(
            bo.buffer_load(
                self.rs, fx.Int32(self.idx * 2 + 1), vec_width=1, is_scalar=True
            )
        )
        return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def _addr(p):
    return p.addr() if hasattr(p, "addr") else _addr_raw(p)


def _dmam(lds_p, vofs, rs, soff, mod=""):
    """16 B a lane, global -> LDS, with a cache-policy modifier (" nt", " sc1")."""
    llvm.InlineAsmOp(
        None,
        [lds_p, vofs.ir_value(), rs, soff.ir_value()],
        "s_mov_b32 m0, $0\n\tbuffer_load_dwordx4 $1, $2, $3 offen" + mod + " lds",
        "s,v,s,s",
        has_side_effects=True,
    )


from . import comm as CD  # fusedComm device API (read-only import)
from . import moe_half as AMP
from .ar1 import (
    region_dwords as ar_region_dwords,
)
from .ar1 import (
    regions as ar_regions,
)  # AR#1 regions (RS 8 x 1024, AG 256 x 32)
from .phase_b_slabs import _record
from .phase_c import fma, hw_max, hw_rcp, ld_tagged, st_i64, st_tagged, w_tag, w_val

GRID, WAVE, NW = 256, 64, 12
THR = NW * WAVE  # 768
# ---- step B shapes
N, K, MMAX = 2304, 8192, 8
TILE, TG, TPG, KR = 16, 16, 9, 16
KS = K // KR  # 512
KC, ST = 128, 2
DMA_VEC = 8
HD = 64
NQH, NKH = 16, 2
QKG = 9
VT0 = 72
NTASKG = 9
SW_WAVE = 8
ARR = 16
LINE = 32
C_ACT, C_STATS = TG, 2 * TG
NCNT = 2 * TG + 1 + 32 + 48  # + DK[0..15] (D -> B hop, one a K range) + 80 unused
C_DK = 2 * TG + 1
C_DO = NCNT  # Out-ready counter
NCNT = NCNT + 1
C_FLG = NCNT  # Out-ready flag words FLG[64] = LC + 1 of each F CTA, one 128-B line each
NCNT = NCNT + 64
POLL_WAVE = 9
POLL_TID = POLL_WAVE * WAVE
IDX_WAVE = 10
OOB = 0x3FFFFFFF
OOB_BOUND = 0x80000000
HLT_WORDS = 8 + 8 * GRID
TIMEOUT_TICKS = 2 * 100_000_000  # 2 s at 100 MHz
# ---- step C shapes
AW, OW = 8, 4
HKV, QPK, CT = 2, 8, 64  # kv heads, q heads a kv head, key tile
QS, NQKV, OG0, HID = 1024, 2304, 1280, 8192
ROWS = HID // GRID  # 32 o_proj rows a CTA
CPG = 128  # MAXIMUM key segments a kv head (device split)
CPG0, TPS_T = 16, 16  # split up to 16 x 16 tiles; then 16 tiles a segment
KP, KPW = 72, 36
NEG = float("-inf")
LLW = HD + 2
LLP_BYTES = HKV * CPG * 64 * LLW * 8
SENT = -1
QLLW = NQKV // 2  # 1152 tagged words a token row of QLL
PGMAX = 512  # page ids staged a CTA (8 rounds of 64 lanes of the index wave)
AO_WAVE = AW - 1  # the A wave that polls the new K / V words
DBG_PTS = 72  # i32 slots a wave of the debug record
# ---- step D (unpooler GEMV) shapes
KD, NWD, KWD, CKD = 4096, 8, 512, 64
CWBD = 4096  # weight bytes a chunk a wave
CHBD = CWBD + 1024  # + out part
NDN = 8192  # branch columns
DEP_WAVE = 11  # D epilogue wave
# ---- LDS (bytes). B region [0, B_END): ring 9 x 8 KB, then the operand tiles / activation staging (aliased).
# The page ids are written during B: outside the B region. The other C areas are used only after B's release
# barrier: aliased onto the B region.
O_RING = 0
O_TILE = TPG * ST * TILE * KC * 2  # 73 728
TROW = KS + 8
TILE_E = 16 * TROW
SB = max(1024, KS * 4)
HB = max(1024, KS * 2)
O_S = O_TILE
O_B = O_S + MMAX * SB
O_AL = O_B + MMAX * HB
O_BE = O_AL + SB
O_PW = O_BE + SB
O_GW = O_PW + HB
B_END = O_TILE + max(2 * TILE_E * 2, MMAX * SB + MMAX * HB + 2 * SB + 2 * HB)
O_PG = B_END
LDS_BYTES = O_PG + PGMAX * 4
O_KV = 0  # [tile lane][K | V][64 keys][72 bf16]
O_MRG = O_KV + 2 * 2 * 64 * KPW * 4
O_RED = O_MRG + 4 * 64 * 18 * 4
O_NKV = O_RED + OW * 2 * 64 * 4 * 4  # new keys [8 tokens][K 32 | V 32 words]
O_QX = O_NKV + MMAX * 64 * 4  # q chunk swap [row quarter][tile lane][64 lanes][4 words]
assert (
    O_QX + 4 * 2 * 64 * 16 <= B_END and LDS_BYTES <= 160 * 1024 and LDS_BYTES % 16 == 0
)
O_DRED = (
    3 * NWD * CHBD
)  # D partials [8 waves][2 tiles][64 lanes][4 f32], above the D ring
LDS_BYTES = max(LDS_BYTES, O_DRED + NWD * 2 * 64 * 16)
assert LDS_BYTES <= 160 * 1024
O_KV2 = 110592  # 2nd K / V tile buffer (36 KB, dead space in C)
assert (
    O_KV2 >= O_PG + PGMAX * 4
    and O_KV2 + (O_MRG - O_KV) <= 160 * 1024
    and O_KV2 % 16 == 0
)
O_SRC = (
    O_MRG  # AR#1 owner: 8 sources x 32 atoms x 16 B (the merge area is free after O2)
)
assert O_SRC + 8 * 32 * 16 <= O_RED
AR_RS, AR_AG, AR_LOC = (
    9,
    10,
    11,
)  # global health codes of the AR part (peer-buffer word, code << 8 | rank + 1)
# Phase F (ar2fin S 8): 64 CTAs (t, s); LDS above D's region: red [8 src][64 atoms] i32x4, sqs [64] f32,
# stl [64 sources][8 routes] f32, ys [64 atoms][8] f32
FG, FNPC, FAS = 64, 64, 8
FEPS = 1e-8
FO_RED, FO_SQS, FO_STL, FO_YS = (
    0,
    8 * FNPC * 16,
    8 * FNPC * 16 + FNPC * 4,
    8 * FNPC * 16 + FNPC * 4 + 64 * 8 * 4,
)
F_BYTES = FO_YS + FNPC * 8 * 4  # 12.25 KB
O_F_HIGH = LDS_BYTES
LDS_BYTES = O_F_HIGH + F_BYTES
assert LDS_BYTES <= 160 * 1024 and LDS_BYTES % 16 == 0
NFBAR = 5  # barriers of phase F (mirrored by waves 8..11 of the F CTAs)
D_BASE1 = F_BYTES  # D region base (F's LDS at 0)
LDS_BYTES = max(O_F_HIGH, D_BASE1 + O_DRED + NWD * 2 * 64 * 16)
assert LDS_BYTES <= 160 * 1024 and D_BASE1 % 16 == 0
LDS_BYTES = max(LDS_BYTES, 162944)  # run_layer's LDS size
assert LDS_BYTES <= 160 * 1024
C_MF = NCNT  # MoE-done flags MF[256] (one 128-B line each)
NCNT = NCNT + 256
C_PT = NCNT  # Peer-base table (8 x i64) for the MoE pushes
NCNT = NCNT + 1
C_TC = NCNT  # Tile counters TC[0..63] (4 arrivals a launch)
NCNT = NCNT + 64


def f_region_dwords():
    """AR#2 inbox regions (dwords): RS 8 keys x 4096 atoms, stats 4096 keys x 2, AG 8 keys x 512."""
    return (
        CD.Region.dwords(8, FG * FNPC),
        CD.Region.dwords(FG * 64, 2),
        CD.Region.dwords(8, FG * FAS),
    )


BAG_KEYS, BAG_NA = (
    8 * 64,
    2 * MMAX,
)  # Branch all-gather region: (src rank, tile) x (row, half) atoms


def _al(n):  # comm_host.PeerWS.alloc_dwords alignment (4 KB)
    return -(-4 * n // 4096) * 1024


def bag_delta():
    """Off_bag - off_ag (dwords) when BAG is allocated right after the AR#1 AG and the 3 F regions."""
    return _al(ar_region_dwords()[1]) + sum(_al(n) for n in f_region_dwords())


P1_DWORDS = (
    2 * 256 * 80
)  # Table [parity][entry][8 x (sum p^2, logit) + 64 dwords of bf16 p]


def _f32(x):  # Python float -> its fp32 value
    import struct

    return struct.unpack("f", struct.pack("f", float(x)))[0]


def _q8pair(w2, inv):
    """Bf16 pair (i32) -> 2 e4m3 bytes in the low 16 bits, the stock insert's rounding (section 15)."""
    ys = []
    for x in (
        (w2 << 16).bitcast(fx.Float32),
        (w2 & fx.Int32(-65536)).bitcast(fx.Float32),
    ):
        y = (
            x
            if (isinstance(inv, float) and inv == 1.0)
            else x * (fx.Float32(inv) if isinstance(inv, float) else inv)
        )
        fin = (y.bitcast(fx.Int32) & fx.Int32(0x7F800000)) != fx.Int32(0x7F800000)
        yc = fx.Float32(
            rocdl.fmed3(
                T.f32,
                y.ir_value(),
                fx.Float32(448.0).ir_value(),
                fx.Float32(-448.0).ir_value(),
            )
        )
        ys.append(fin.select(yc, y))
    return fx.Int32(
        rocdl.cvt_pk_fp8_f32(
            T.i32, ys[0].ir_value(), ys[1].ir_value(), fx.Int32(0).ir_value(), False
        )
    ) & fx.Int32(0xFFFF)


def _dq8(dw, hi):
    """2 e4m3 bytes (low / high half of dw) -> bf16 pair (i32), exact (scale 1.0)."""
    return fx.Vector(
        rocdl.cvt_scalef32_pk_bf16_fp8(
            T.vec(2, T.bf16), fx.Int32(dw).ir_value(), fx.Float32(1.0).ir_value(), hi
        )
    ).bitcast(fx.Int32)[0]


ATT_BIT, MRG_BIT = 1 << 24, 1 << 25


def role_table():
    """ROLE[bid] = (attention: ATT_BIT | (kvh << 7 | seg) << 16) | (merge: MRG_BIT | head << 3 | token);
    bid % 8 = XCD, K range kr = (bid // 8) % 16, a CTA with kr < 9 runs a B epilogue task. Segments 0..15 of kv
    head h on XCDs 2h, 2h + 1 (kr >= 12); the 64 merge CTAs (items (head, t), (head, t + 1)) of kv head h on the
    other CTAs without a B task of XCDs 2h, 2h + 1, then 4 + 2h, 5 + 2h; segments 16..127 on the free CTAs (the
    same XCD order, then the rest), then on the merge CTAs."""
    tab = [0] * GRID
    for bid in range(GRID):
        x, j = bid % 8, bid // 8
        if x < 4 and j % 16 >= 12:
            seg = (x % 2) * 8 + (j // 16) * 4 + j % 16 - 12
            tab[bid] = ATT_BIT | (((x // 2) << 7 | seg) << 16)
    for h in range(HKV):
        slots = [
            b
            for x in (2 * h, 2 * h + 1, 4 + 2 * h, 5 + 2 * h)
            for b in range(x, GRID, 8)
            if (b // 8) % 16 >= NTASKG and tab[b] == 0
        ]
        for i in range(32):
            tab[slots[i]] = MRG_BIT | ((8 * h + i // 4) << 3) | 2 * (i % 4)
    free = [b for b in range(GRID) if tab[b] == 0]
    mrg = [b for b in range(GRID) if tab[b] & MRG_BIT]
    pools = {
        h: [
            b
            for x in (2 * h, 2 * h + 1, 4 + 2 * h, 5 + 2 * h, 6 - 2 * h, 7 - 2 * h)
            for b in free
            if b % 8 == x
        ]
        + [
            b
            for x in (2 * h, 2 * h + 1, 4 + 2 * h, 5 + 2 * h, 6 - 2 * h, 7 - 2 * h)
            for b in mrg
            if b % 8 == x
        ]
        for h in range(HKV)
    }
    used = set()
    for s in range(CPG0, CPG):
        for h in range(HKV):
            b = next(b for b in pools[h] if b not in used)
            used.add(b)
            tab[b] |= ATT_BIT | (((h << 7) | s) << 16)
    atts = sorted((v >> 16) & 255 for v in tab if v & ATT_BIT)
    assert atts == sorted((h << 7) | s for h in range(HKV) for s in range(CPG)), (
        "attention roles"
    )
    mrgs = sorted(
        ((v >> 3) & 15) * 256 + (v & 7) + w
        for v in tab
        if v & MRG_BIT
        for w in range(2)
    )
    assert mrgs == sorted((h << 8) | t for h in range(NQH) for t in range(MMAX)), (
        "merge roles"
    )
    return tab


def p1_delta():
    """Off_p1 - off_frs (dwords) when the P1 table is allocated right after the 3 F regions and the BAG."""
    return sum(_al(n) for n in f_region_dwords()) + _al(
        CD.Region.dwords(BAG_KEYS, BAG_NA)
    )


def _gw(x, me):  # x | the rank's global failure word (dword 0 of the peer buffer)
    return x | CD.ld1(me, 0, CD.CM_SYS)


P5_LD = 6  # Load steps (64 KB of .text an XCD each)
# The function symbol of the compiled module (FlyDSL names it kernel_0)
P5_SYM = "kernel_0"


def _p5_issue(bid_i, wid_i, lane_i):  # Issue this wave's .text loads (no wait here)
    pc = fx.Int64(
        llvm.inline_asm(
            T.i64, [], "s_getpc_b64 $0\n.Lp5pc_t11:", "=s", has_side_effects=True
        )
    )
    off = fx.Int32(
        llvm.inline_asm(
            T.i32, [], "s_mov_b32 $0, .Lp5pc_t11-" + P5_SYM, "=s", has_side_effects=True
        )
    )
    size = fx.Int32(
        llvm.inline_asm(
            T.i32,
            [],
            "s_mov_b32 $0, .Lfunc_end0-" + P5_SYM,
            "=s",
            has_side_effects=True,
        )
    )
    rs = bo.create_buffer_resource_from_addr(
        (pc - fx.Int64(off)).ir_value(), num_records_bytes=fx.Int64(size)
    )
    slot = (bid_i // 8) * 2 + (wid_i - 10)  # 0 .. 63 on one XCD
    return [
        fx.Vector(
            bo.buffer_load(
                rs, ((k * 64 + slot) * 64 + lane_i) * 4, vec_width=4, dtype=T.i32
            )
        )
        for k in range(P5_LD)
    ]


def _p5_xor(vs):  # One word from the loaded words (forces the loads to exist)
    acc = fx.Int32(0)
    for v in vs:
        for q in range(4):
            acc = acc ^ fx.Int32(v[q])
    return acc


@functools.lru_cache(maxsize=64)
def compile_layer(
    bs=32,
    swa=True,
    rope=True,
    scale=0.125,
    post_eps=1e-8,
    pre_eps=1e-5,
    drank=0,
    kscale=1.0,
    vscale=1.0,
    route_scale=1.0,
    full=False,
):
    dst = 2
    NCHD_ = 2
    TPD = 1  # tiles a D CTA
    CWBD_ = 2048 * TPD
    CHBD_ = CWBD_ + 1024
    ARRD = 32  # D arrivals a K range a launch
    ARRL = ARRD  # arrivals a counter line a launch

    if not full:
        FLS = LINE  # Flag stride (dwords)
    dpre = 2
    dpre_f = 1
    DB = D_BASE1  # D region base
    O_DRED_ = DB + O_DRED
    if full:
        amoe_phase, NB_AM = AMP.make_amoe_phase(route_scale)
        FCM = CM_DEV  # F's loads of data produced in this launch
    else:
        FCM = 0  # F's loads of data produced in this launch
    BS = bs
    IPC = 2
    mrg8 = not swa  # full attention: 4 A waves a merge item
    LBS = {16: 4, 32: 5}[BS]
    WIN = 2048 if swa else 0
    QKS = float(scale) * LOG2E
    NKVW = 8  # VGPRs a step in flight
    KBO = (O_KV2 - O_KV) // 4  # 2nd buffer offset (words)
    OT = (0, 1)  # The tiles the O waves produce
    QKS = _f32(_f32(QKS) * _f32(kscale))
    KINV, VINV = (
        _f32(1.0 / _f32(kscale)),
        _f32(1.0 / _f32(vscale)),
    )  # stock: 1.0f / scale (fp32, RN)
    CHUNKS = KS // KC
    STEPS_C = KC // 32
    CPR = KC // DMA_VEC
    ROWS_PER_INST = WAVE // CPR
    IPC_B = TILE // ROWS_PER_INST
    ROW_GROUP = max(1, 16 // CPR)
    STAGE = TILE * KC
    RING = ST * STAGE
    CPL = KS // WAVE
    WROW = KS
    PGT = CT // BS  # pages a key tile

    def swz(r, c):
        return c ^ ((r // ROW_GROUP) % CPR)

    @fx.struct
    class Lds:
        buf: fx.Array[fx.BFloat16, (AMP.LDS_TOT if full else LDS_BYTES) // 2, 16]

    @traced
    def _kernel_body(
        W,
        S,
        BR,
        AL,
        BE,
        PW,
        GW,
        PQ,
        STT,
        SOUT,
        KVC,
        SLOT,
        POS,
        CSC,
        CNT,
        HLT,
        DBG,
        BT,
        SEQ,
        WO,
        Y,
        LC,
        LLP,
        AO2,
        ROLE,
        QLL,
        QKVD,
        WU,
        OD,
        STD,
        m,
        kv_bstride,
        P0,
        P1,
        P2,
        P3,
        P4,
        P5,
        P6,
        P7,
        rank,
        off_rs,
        off_ag,
        INP,
        WPN,
        TWF,
        off_frs,
        off_fst,
        off_fag,
        A_Y,
        A_S,
        A_AL,
        A_BE,
        A_PW,
        A_WP,
        A_WR,
        A_EW,
        A_EB,
        A_SOUT,
        A_P64,
        A_IDS,
        A_TW,
        A_STW,
        A_PWB,
        A_TB,
        A_HLT,
        A_DBG,
        A_W13,
        A_S13,
        A_W2,
        A_S2,
        A_OUT,
        A_H,
        A_IDT,
        A_AMX,
        A_XQ,
        A_XS,
        A_OVR,
        buf,
    ):
        tid = fx.Index(fx.thread_idx.x)
        wid = tid // WAVE
        lane = tid % WAVE
        ln = lane % 16
        lg = lane // 16
        bid = fx.Index(fx.block_idx.x)
        jx = bid // 8  # group per XCD
        kr_ = jx % KR
        tg = (bid % 8) * 2 + jx // KR
        k0 = kr_ * KS
        t = wid % MMAX
        tid_i = fx.Int32(tid)
        lane_i = fx.Int32(lane)
        wid_i = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(wid).ir_value()))
        bid_i = fx.Int32(bid)
        tg_i = fx.Int32(tg)
        kr_i = fx.Int32(kr_)
        m_i = fx.Int32(m)
        is_poll = tid == POLL_TID
        cnt_a = _addr(CNT)
        a_grp = cnt_a + fx.Int64(tg_i * (LINE * 4))
        a_act = cnt_a + fx.Int64((C_ACT + kr_i) * (LINE * 4))
        a_sta = cnt_a + C_STATS * LINE * 4
        H = _addr(HLT)
        fbuf = fx.recast_iter(fx.Float32, buf)
        ibuf = fx.recast_iter(fx.Int32, buf)
        buf_i64 = fx.Int64(fx.ptrtoint(buf))
        lds_base = create_llvm_ptr(buf_i64, fx.AddressSpace.Shared)

        def lds_at(byte_off_uniform, static=0):
            p = bo.get_element_ptr(
                lds_base,
                rocdl.readfirstlane(T.i64, fx.Int64(byte_off_uniform).ir_value()),
            )
            return bo.get_element_ptr(p, static_byte_offset=static) if static else p

        zero = fx.Int32(0)
        if const_expr(not full):
            pl = [
                fx.Int64(P0),
                fx.Int64(P1),
                fx.Int64(P2),
                fx.Int64(P3),
                fx.Int64(P4),
                fx.Int64(P5),
                fx.Int64(P6),
                fx.Int64(P7),
            ]
        rk = fx.Int32(rank)
        if const_expr(not full):
            me = CD.sel(pl, rk)

        def raw_bar():
            llvm.InlineAsmOp(
                None, [], "s_waitcnt lgkmcnt(0)\n\ts_barrier", "", has_side_effects=True
            )
            rocdl.sched_barrier(0)

        def c_sync():
            fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="workgroup")
            raw_bar()
            fx.memory_fence(ordering=fx.AtomicOrdering.Acquire, syncscope="workgroup")

        def lgkm0():
            llvm.InlineAsmOp(
                None, [], "s_waitcnt lgkmcnt(0)", "", has_side_effects=True
            )

        t_am = fx.Int64(0)
        if const_expr(full):
            if wid_i < 10:
                amoe_phase(
                    A_Y,
                    A_S,
                    A_AL,
                    A_BE,
                    A_PW,
                    A_WP,
                    A_WR,
                    A_EW,
                    A_EB,
                    A_SOUT,
                    A_P64,
                    A_IDS,
                    A_TW,
                    A_STW,
                    A_PWB,
                    A_TB,
                    LC,
                    A_HLT,
                    A_DBG,
                    A_W13,
                    A_S13,
                    A_W2,
                    A_S2,
                    A_OUT,
                    A_H,
                    A_IDT,
                    A_AMX,
                    A_XQ,
                    A_XS,
                    A_OVR,
                    m,
                    buf,
                    (
                        (AMP.A_LDS // 4, rk, fx.Int32(off_frs))
                        + ((fx.Int32(off_frs) + p1_delta(),))
                    ),
                )  # + the P1 table offset
            else:
                if (wid_i == 10) & (lane_i < 16):
                    ptv = fx.Int32(
                        bo.buffer_load(
                            _rs(cnt_a + fx.Int64(C_PT * (LINE * 4)), 64),
                            lane_i,
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                    fx.ptr_store(ptv, ibuf + AMP.A_LDS // 4 + lane_i)
                p5w = _p5_issue(bid_i, wid_i, lane_i)
                for _b in range_constexpr(NB_AM):
                    raw_bar()
                p5x = _p5_xor(p5w)
                if (p5x == 0x5EC0DE5) & (m_i < 0):
                    _record(H, bid_i, p5x, fx.Int32(0), 19)
            _waitvm(0)  # this CTA's MoE out / tw / stream' stores acknowledged
            raw_bar()
            if tid_i == (0):
                lc_am = fx.Int32(
                    bo.buffer_load(
                        _rs(_addr(LC), GRID * 4), bid_i, vec_width=1, is_scalar=True
                    )
                )
                fx.generic_store(
                    _to_ptr_global(cnt_a + fx.Int64((C_MF + bid_i) * (LINE * 4))),
                    fx.Int32(lc_am + 1),
                    memory_order=fx.AtomicOrdering.Monotonic,
                    syncscope="agent",
                )
            pl = [
                _addr(p) if hasattr(p, "addr") else fx.Int64(p)
                for p in (P0, P1, P2, P3, P4, P5, P6, P7)
            ]
            me = CD.sel(pl, rk)

        def ld(ok, ptr, nbytes, idx_, vw, dt, cm=0):
            return bo.buffer_load(
                _rs(_addr(ptr), nbytes),
                ok.select(idx_, fx.Int32(OOB)),
                vec_width=vw,
                dtype=dt,
                cache_modifier=cm,
            )

        # ---- C role and geometry (uniform), from the scalar loads of the epoch, the
        # role and seq_len
        def c_scalars():
            lc_ = fx.Int32(
                bo.buffer_load(
                    _rs(_addr(LC), GRID * 4), bid_i, vec_width=1, is_scalar=True
                )
            )
            rv_ = fx.Int32(
                bo.buffer_load(
                    _rs(_addr(ROLE), GRID * 4), bid_i, vec_width=1, is_scalar=True
                )
            )
            sl_ = fx.Int32(
                bo.buffer_load(
                    _rs(_addr(SEQ), 4), fx.Int32(0), vec_width=1, is_scalar=True
                )
            )
            return lc_, rv_, sl_

        def c_geom(rv_, sl_):
            att_ = (rv_ & ATT_BIT) != 0  # Role word
            role_ = att_.select(fx.Int32(1), fx.Int32(2))
            ctx_ = sl_ - m_i  # keys before this launch's tokens
            if const_expr(swa):
                lo_ = fx.max(ctx_ - WIN + 1, fx.Int32(0))
            else:
                lo_ = fx.Int32(0)
            lo_t = lo_ // CT
            hi_t = (sl_ + CT - 1) // CT
            n_t = hi_t - lo_t
            tps = fx.max(
                fx.max(
                    (n_t + CPG - 1) // CPG,
                    fx.min((n_t + CPG0 - 1) // CPG0, fx.Int32(TPS_T)),
                ),
                fx.Int32(1),
            )  # Device-side split
            nseg_ = (n_t + tps - 1) // tps
            ct0_ = lo_t + (((rv_ >> 16) & 127) * tps)
            ct1_ = fx.min(ct0_ + tps, hi_t)
            nst_ = (att_ & (ct0_ < ct1_)).select((ct1_ - ct0_ + 1) // 2, fx.Int32(0))
            npg_ = (att_ & (ct0_ < ct1_)).select((ct1_ - ct0_) * PGT, fx.Int32(0))
            return role_, ctx_, lo_, nseg_, ct0_, ct1_, nst_, npg_

        pgl = ibuf + O_PG // 4

        def idx_loads():
            """Wave 10: its own scalar loads (only this wave waits for them), the geometry, the block-table loads."""
            _lc, rv_, sl_ = c_scalars()
            _r, _c, lo_, _n, ct0_, _c1, _s, npg_ = c_geom(rv_, sl_)
            if (npg_ > PGMAX) & (
                lane_i == 0
            ):  # Key segment longer than the page-id stage
                _record(H, bid_i, npg_, fx.Int32(PGMAX), 15)
            out = []
            for r_ in range_constexpr(PGMAX // 64):
                lr = lane_i + 64 * r_
                pk = ct0_ * PGT + lr
                pok = (lr < npg_) & (pk * BS < sl_)
                if const_expr(swa):
                    pok = pok & ((pk + 1) * BS > lo_)
                out.append(
                    fx.Int32(
                        bo.buffer_load(
                            _rs(_addr(BT), OOB_BOUND),
                            pok.select(pk, fx.Int32(OOB)),
                            vec_width=1,
                            dtype=T.i32,
                        )
                    )
                )
            return out + [fx.Int32(0)] * (8 - len(out))  # 8 slots

        pg0 = fx.Int32(0)
        pg1 = fx.Int32(0)
        pg2 = fx.Int32(0)
        pg3 = fx.Int32(0)
        pg4 = fx.Int32(0)
        pg5 = fx.Int32(0)
        pg6 = fx.Int32(0)
        pg7 = fx.Int32(0)
        # =============================================================== step B
        is_qkg = tg_i < QKG
        is_stc = tg == kr_
        is_stcp = is_stc
        is_bt = wid_i < TPG
        t_qk = (wid_i < 8).select(8 * tg_i + wid_i, VT0 + tg_i)
        tile = fx.Int32(
            rocdl.readfirstlane(T.i32, is_qkg.select(t_qk, 9 * tg_i + wid_i).ir_value())
        )
        n0 = tile * TILE
        spos = fx.Int32(
            rocdl.readfirstlane(
                T.i32, fx.Int32((tg_i * KR + kr_i) * TPG + wid_i).ir_value()
            )
        )
        w_base = _addr(W) + fx.Int64(spos) * (TILE * KS * 2)
        w_rs = _rs(w_base, is_bt.select(fx.Int32(TILE * KS * 2), fx.Int32(0)))
        ring_b = O_RING + fx.Index(fx.min(wid_i, fx.Int32(TPG - 1))) * (RING * 2)
        vofs = []
        for i in range_constexpr(IPC_B):
            p = lane + i * WAVE
            r = p // CPR
            c = swz(r, p % CPR)
            vofs.append(fx.Int32((r * WROW + c * DMA_VEC) * 2))

        def issue_chunk(j):
            stg = j % ST
            for i in range_constexpr(IPC_B):
                _dma(
                    lds_at(ring_b, stg * STAGE * 2 + i * 1024),
                    vofs[i],
                    w_rs,
                    fx.Int32(j * KC * 2),
                    nt=True,
                )

        def issue_pro(j):
            if wid_i < TPG:
                issue_chunk(j)

        # =============================================================== step D, unpooler GEMV (waves 0..7)
        kq_d = fx.Int32(0)
        is_dcta = bid_i >= 0
        cb_d = (bid_i % 8) * 8 + (bid_i // 8) % 8
        kq_d = bid_i // 64
        dcol = drank * 1024 + cb_d * 16
        krd = dcol // 512
        dw_rs = _rs(_addr(WU) + fx.Int64(cb_d * 4 + kq_d) * (32 * 1024), 32 * 1024)
        dw_vofs = fx.Int32(wid_i * (NCHD_ * CWBD_) + 16 * lane_i)
        du_rs = _rs(_addr(OD), m_i * (KD * 2))  # tokens >= m: out of bounds, zeros
        du_vofs = fx.Int32(
            ((lane_i // 8) * KD + kq_d * 1024 + wid_i * 128 + 8 * (lane_i % 8)) * 2
        )
        a_dk_own = cnt_a + fx.Int64((C_DK + krd) * (LINE * 4))
        a_dk = cnt_a + fx.Int64((C_DK + kr_i) * (LINE * 4))

        def dring(j):
            return DB + (wid_i * dst + (j % dst)) * CHBD_

        if const_expr(not full):
            # Trace-time model of this wave's D DMA issue order (the prefetch is traced in several branches:
            # it is entered once here, not appended by d_prefetch)
            dq = [j_ for j_ in range(dpre) for _ in range(2 * TPD)]

            def d_issue_o(j):
                _dmam(
                    lds_at(dring(j) + CWBD_),  # ty: ignore[missing-argument]
                    du_vofs,
                    du_rs,
                    fx.Int32(j * CKD * 2),
                    " sc1",
                )
                dq.append(j)

        def d_issue_w(j, rec=True):
            for d in range_constexpr(2 * TPD):
                _dmam(
                    lds_at(dring(j) + d * 1024),  # ty: ignore[missing-argument]
                    dw_vofs,
                    dw_rs,
                    fx.Int32(j * CWBD_ + d * 1024),
                    " nt",
                )

        if const_expr(not full):

            def d_younger(j):  # DMAs issued after the last one of stage j
                return len(dq) - 1 - max(i for i, s_ in enumerate(dq) if s_ == j)

        def d_prefetch(lo=0, hi=None):
            for j in range_constexpr(lo, dpre if hi is None else hi):
                d_issue_w(j, rec=False)

        def issue_acts_nb():
            shared = []
            for off, ptr, eb, nb in (
                (O_AL, AL, 4, SB),
                (O_BE, BE, 4, SB),
                (O_PW, PW, 2, HB),
                (O_GW, GW, 2, HB),
            ):
                for i in range_constexpr(nb // 1024):
                    shared.append((off + 1024 * i, ptr, eb, i))
            if wid < MMAX:
                s_rs = _rs(_addr(S), fx.Int32(m) * (K * 4))
                for i in range_constexpr(SB // 1024):
                    if const_expr(full):
                        _dmam(
                            lds_at(O_S + t * SB, 1024 * i),
                            fx.Int32((t * K + k0) * 4 + 1024 * i + 16 * lane),
                            s_rs,
                            zero,
                            " sc1",
                        )
                    else:
                        _dma(
                            lds_at(O_S + t * SB, 1024 * i),
                            fx.Int32((t * K + k0) * 4 + 1024 * i + 16 * lane),
                            s_rs,
                            zero,
                        )
            for q in range_constexpr(len(shared)):
                off, ptr, eb, i = shared[q]
                if wid == q % TPG:
                    _dma(
                        lds_at(off),  # ty: ignore[missing-argument]
                        fx.Int32(k0 * eb + 1024 * i + 16 * lane),
                        _rs(_addr(ptr), K * eb),
                        zero,
                    )

        # wave 11 (D epilogue) and wave 9 (hop poll): epoch + health early (their own
        # scalar / vector loads)
        lcd = fx.Int32(0)
        hfail = fx.Int32(0)
        dsv = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        dal = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        dbeta = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
        dpw = [fx.Vector.filled(2, 0, fx.Int32) for _ in range(2)]
        if (wid_i == DEP_WAVE) | (wid_i == POLL_WAVE):
            lcd = fx.Int32(
                bo.buffer_load(
                    _rs(_addr(LC), GRID * 4), bid_i, vec_width=1, is_scalar=True
                )
            )
            hfail = fx.Int32(
                bo.buffer_load(
                    _rs(H, HLT_WORDS * 4),
                    fx.Int32(0),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
        tgtd = (lcd + 1) * ARRL
        dq0 = fx.Float32(0.0)  # The CTA's 4 partial sums (wave 11, lanes ln < 8)
        dq1 = fx.Float32(0.0)
        dq2 = fx.Float32(0.0)
        dq3 = fx.Float32(0.0)
        dacc0 = fx.Vector.filled(4, 0.0, fx.Float32)
        dacc1 = fx.Vector.filled(4, 0.0, fx.Float32)
        # =============================================================== phase F (AR#2 + finalize)
        tf1 = fx.Int64(0)
        tf2 = fx.Int64(0)
        tf3 = fx.Int64(0)
        tf4 = fx.Int64(0)
        tf5 = fx.Int64(0)
        tf6 = fx.Int64(0)
        tf7 = fx.Int64(0)
        tf8 = fx.Int64(0)
        tf9 = fx.Int64(0)
        t_do = fx.Int64(0)
        a_do = cnt_a + fx.Int64(C_DO * (LINE * 4))
        a_flg = cnt_a + fx.Int64(C_FLG * (LINE * 4))
        if const_expr(full):

            def mf_wait():
                if wid_i == POLL_WAVE:
                    tgm = lcd + 1
                    t0m = memrealtime()

                    def mf_pend():
                        p_ = fx.Int32(0)
                        for q_ in range_constexpr(4):
                            v_ = poll_agent(
                                cnt_a + fx.Int64((C_MF + lane_i + 64 * q_) * (LINE * 4))
                            )
                            p_ = p_ | ((v_ - tgm) < 0).select(fx.Int32(1), fx.Int32(0))
                        return ballot(p_ != 0) != 0

                    pm = mf_pend()
                    latm = fx.Int32(0)
                    hfx = hfail  # loop-local copy (hfail is a closure variable)
                    while pm & (latm == 0) & (hfx == 0):
                        rocdl.s_sleep(1)
                        hfx = _gw(hfx, me)  # + global failure word
                        pm = mf_pend()
                        latm = (memrealtime() - t0m > TIMEOUT_TICKS).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    if (latm != 0) & (lane_i == 0):
                        _record(H, bid_i, fx.Int32(0), tgm, 14)
                    fence_acquire_agent_avnone()

            def fopt_f():
                # 8-CTA phase F (bid < 8, ft = bid, wave fw = slice fw): in-register
                # reduce-scatter across the 8 source ranks, rank-level stats
                # all-to-all, in-register route sum, then push the finalized atoms
                # to all 8 ranks' R_FAG.
                fsqs8 = fbuf  # 64 f32 = 256 B
                fstl8 = fbuf + 256 // 4  # 64 f32 = 256 B
                if bid_i < 8:
                    if wid_i < 8:
                        fw = wid_i
                        ft = bid_i
                        flc = fx.Int32(
                            bo.buffer_load(
                                _rs(_addr(LC), GRID * 4),
                                bid_i,
                                vec_width=1,
                                is_scalar=True,
                            )
                        )
                        fpar = flc & 1
                        fwp = CD.sel(pl, fw)
                        fnotme = fw != rk
                        R_FRS = CD.Region(fx.Int32(off_frs), 8, FG * FNPC)
                        R_FST = CD.Region(fx.Int32(off_fst), FG * 64, 2)
                        R_FAG = CD.Region(fx.Int32(off_fag), 8, FG * FAS)
                        fkq = lane_i // 8
                        fc = lane_i % 8
                        fca = fw * 8 + fc
                        fA = (ft * 8 + fw) * 64 + lane_i
                        fwv = CD.ld4(_addr(WPN), (rk * 512 + fca * 8) // 2)
                        ftwa = _addr(A_IDT) + fx.Int64((64 + ft * 8 + fkq) * 8)
                        ftww = ld_tagged(ftwa)
                        ffail = CD.ld1(me, 0, CD.CM_SYS)
                        fah = CD.ld1(_addr(A_HLT), 0, CM_DEV) | CD.ld1(H, 0, CM_DEV)
                        fgood = fah == 0
                        if fah != 0:
                            CD.fail_record(
                                fx.Int32(1),
                                pl,
                                me,
                                rk,
                                bid_i,
                                fw,
                                lane_i,
                                14,
                                fx.Int32(0),
                                fx.Int32(0),
                            )
                        ffail = ffail | fah
                        d_prefetch(0, dpre_f)
                        # RS poll of all 8 source ranks in parallel (automatic re-arm)
                        fgot, _ff1 = CD.wait(
                            me,
                            pl,
                            R_FRS,
                            fpar,
                            list(range(8)),
                            [fA] * 8,
                            [fw >= 0] * 8,
                            ffail,
                            rk,
                            bid_i,
                            fw,
                            lane_i,
                            1,
                            1,
                            True,
                        )
                        facc = None
                        for s2 in range_constexpr(8):
                            f_ = CD.bf16x8_to_f32(fgot[s2])
                            facc = (
                                f_
                                if facc is None
                                else [facc[i] + f_[i] for i in range(8)]
                            )
                        fob = CD.bf16x8_to_f32(CD.f32x8_to_bf16(facc))
                        fwf = CD.bf16x8_to_f32(fwv)
                        fxv = [fob[e] * (fwf[e] + 1.0) for e in range(8)]
                        fsq = fxv[0] * fxv[0]
                        for e in range_constexpr(1, 8):
                            fsq = fsq + fxv[e] * fxv[e]
                        fsq = fsq + xshfl(fsq, 1)
                        fsq = fsq + xshfl(fsq, 2)
                        fsq = fsq + xshfl(fsq, 4)
                        if fc == 0:
                            fx.ptr_store(fsq, fsqs8 + fw * 8 + fkq)
                        raw_bar()  # F1 (8 slices' sum x^2 in LDS)
                        # Rank-level stats all-to-all: wave fw handles peer rank fw (2
                        # lanes: fh = 0, 1 -> 8 routes)
                        fh = lane_i & 1
                        fsok = lane_i < 2
                        fP = []
                        for e in range_constexpr(4):
                            kk_ = fh * 4 + e
                            p_ = fx.ptr_load(fsqs8 + kk_)
                            for s_ in range_constexpr(1, 8):
                                p_ = p_ + fx.ptr_load(fsqs8 + s_ * 8 + kk_)
                            fP.append(p_)
                        fp4 = CD.f32_i32x4(fP)
                        CD.push(
                            fwp,
                            R_FST,
                            fpar,
                            ft * 8 + rk,
                            fh,
                            CD.canon(fp4),
                            fsok & fnotme & fgood,
                        )
                        if fsok & (fw == rk):
                            fx.ptr_store(
                                fp4.bitcast(fx.Float32), fstl8 + rk * 8 + fh * 4
                            )
                        fgs, _ff2 = CD.wait(
                            me,
                            pl,
                            R_FST,
                            fpar,
                            [ft * 8 + fw],
                            [fh],
                            [fsok & fnotme],
                            ffail,
                            rk,
                            bid_i,
                            fw,
                            lane_i,
                            3,
                            1,
                            True,
                        )
                        if fsok & fnotme:
                            fx.ptr_store(
                                fgs[0].bitcast(fx.Float32), fstl8 + fw * 8 + fh * 4
                            )
                        raw_bar()  # F2 (all 8 ranks' stats in LDS)
                        fss = fx.ptr_load(fstl8 + fkq)
                        for sr_ in range_constexpr(1, 8):
                            fss = fss + fx.ptr_load(fstl8 + sr_ * 8 + fkq)
                        t0w = memrealtime()
                        latw = fx.Int32(0)
                        while (w_tag(ftww) != flc + 1) & (latw == 0) & (ffail == 0):
                            rocdl.s_sleep(1)
                            ffail = _gw(ffail, me)  # + global failure word
                            ftww = ld_tagged(ftwa)
                            latw = (memrealtime() - t0w > TIMEOUT_TICKS).select(
                                fx.Int32(1), fx.Int32(0)
                            )
                        if latw != 0:
                            CD.fail_record(
                                latw,
                                pl,
                                me,
                                rk,
                                bid_i,
                                fw,
                                lane_i,
                                15,
                                fx.Int32(0),
                                fx.Int32(0),
                            )
                        ftw = w_val(ftww)
                        fsc = hw_rsq(fss * (1.0 / 4096) + FEPS) * ftw
                        fo = []
                        for e in range_constexpr(8):
                            a_ = fxv[e] * fsc
                            for off_ in (8, 16, 32):
                                a_ = a_ + xshfl(a_, off_)
                            fo.append(a_)
                        foat = CD.canon(CD.f32x8_to_bf16(fo))
                        fcok = (lane_i < 8) & fgood
                        for rp in range_constexpr(8):
                            CD.push(
                                pl[rp],
                                R_FAG,
                                fpar,
                                rk,
                                (ft * 8 + fw) * 8 + fc,
                                foat,
                                fcok,
                            )
                        d_prefetch(dpre_f)
                    else:
                        for _b in range_constexpr(2):
                            raw_bar()
                else:
                    if wid_i < NWD:
                        d_prefetch()

            fopt_f()
        else:
            fred = ibuf + FO_RED // 4
            fsqs = fbuf + FO_SQS // 4
            fstl = fbuf + FO_STL // 4
            fys = fbuf + FO_YS // 4
            if bid_i < FG:
                if wid_i < 8:
                    fw = wid_i
                    ft = bid_i // 8
                    fs = bid_i % 8
                    flc = fx.Int32(
                        bo.buffer_load(
                            _rs(_addr(LC), GRID * 4), bid_i, vec_width=1, is_scalar=True
                        )
                    )
                    fpar = flc & 1
                    fwp = CD.sel(pl, fw)
                    fnotme = fw != rk
                    fisme = fw == rk
                    R_FRS = CD.Region(fx.Int32(off_frs), 8, FG * FNPC)
                    R_FST = CD.Region(fx.Int32(off_fst), FG * 64, 2)
                    R_FAG = CD.Region(fx.Int32(off_fag), 8, FG * FAS)
                    fkq = lane_i // 8
                    fca = fs * 8 + lane_i % 8
                    fA = bid_i * FNPC + lane_i
                    # prefetch before the first poll: the own-column norm weight, the routing weight, the own partial
                    fwv = CD.ld4(_addr(WPN), (rk * 512 + fca * 8) // 2)
                    ftw = fx.Int32(CD.ld1(_addr(TWF), ft * 8 + fkq, FCM)).bitcast(
                        fx.Float32
                    )
                    fxs = CD.canon(
                        CD.ld4(
                            _addr(INP),
                            ((ft * 8 + fkq) * 4096 + fw * 512 + fca * 8) // 2,
                            None,
                            FCM,
                        )
                    )
                    ffail = CD.ld1(me, 0, CD.CM_SYS)
                    fgood = fx.Int32(0) == 0
                    # ---- RS: chunk w -> owner w; poll source w
                    CD.push(fwp, R_FRS, fpar, rk, fA, fxs, fnotme & fgood)
                    d_prefetch(0, dpre_f)  # After the push (it needs fxs: a
                    #   compiler vmcnt(0) before it would also wait for DMAs issued earlier)
                    fwm = fnotme  # The own source is pushed too
                    fgot, _ff1 = CD.wait(
                        me,
                        pl,
                        R_FRS,
                        fpar,
                        [fw],
                        [fA],
                        [fwm],
                        ffail,
                        rk,
                        bid_i,
                        fw,
                        lane_i,
                        1,
                        1,
                        True,
                    )
                    fv = fx.Vector.from_elements(
                        [
                            fisme.select(fx.Int32(fxs[e]), fx.Int32(fgot[0][e]))
                            for e in range(4)
                        ],
                        fx.Int32,
                    )
                    fx.ptr_store(fv, fred + (fw * FNPC + lane_i) * 4)
                    raw_bar()  # F1
                    # ---- AR value (rank order, fp32, one bf16 rounding), x = o (w + 1), sum x^2 of the atom
                    facc = None
                    for s2 in range_constexpr(8):
                        f_ = CD.bf16x8_to_f32(
                            fx.Vector(
                                fx.ptr_load(
                                    fred + (s2 * FNPC + lane_i) * 4,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                )
                            )
                        )
                        facc = (
                            f_ if facc is None else [facc[i] + f_[i] for i in range(8)]
                        )
                    fob = CD.bf16x8_to_f32(CD.f32x8_to_bf16(facc))
                    fwf = CD.bf16x8_to_f32(fwv)
                    fxv = [fob[e] * (fwf[e] + 1.0) for e in range(8)]
                    fsq = fxv[0] * fxv[0]
                    for e in range_constexpr(1, 8):
                        fsq = fsq + fxv[e] * fxv[e]
                    if fw == 0:
                        fx.ptr_store(fsq, fsqs + lane_i)
                    raw_bar()  # F2
                    # ---- stats: thread (w, l < 16) pushes P(4h .. 4h + 3) to consumer (t, l // 2) on rank w
                    fh = lane_i % 2
                    fsp = lane_i // 2
                    fP = []
                    for e in range_constexpr(4):
                        kk_ = fh * 4 + e
                        p_ = fx.ptr_load(fsqs + kk_ * FAS)
                        for c_ in range_constexpr(1, FAS):
                            p_ = p_ + fx.ptr_load(fsqs + kk_ * FAS + c_)
                        fP.append(p_)
                    fsok = lane_i < 16
                    CD.push(
                        fwp,
                        R_FST,
                        fpar,
                        (ft * 8 + fx.min(fsp, 7)) * 64 + rk * 8 + fs,
                        fh,
                        CD.canon(CD.f32_i32x4(fP)),
                        fsok & fgood,
                    )
                    fgs, _ff2 = CD.wait(
                        me,
                        pl,
                        R_FST,
                        fpar,
                        [bid_i * 64 + fw * 8 + fx.min(fsp, 7)],
                        [fh],
                        [fsok],
                        ffail,
                        rk,
                        bid_i,
                        fw,
                        lane_i,
                        3,
                        1,
                        True,
                    )
                    if fsok:
                        fx.ptr_store(
                            fgs[0].bitcast(fx.Float32),
                            fstl + (fw * 8 + fsp) * 8 + fh * 4,
                        )
                    raw_bar()  # F3
                    # ---- scale of the atom's route (sources rank-major, slice-minor), x * scale -> LDS
                    fss = fx.ptr_load(fstl + fkq)
                    for src_ in range_constexpr(1, 64):
                        fss = fss + fx.ptr_load(fstl + src_ * 8 + fkq)
                    fsc = hw_rsq(fss * (1.0 / 4096) + FEPS) * ftw
                    if fw == 0:
                        for e in range_constexpr(8):
                            fx.ptr_store(fxv[e] * fsc, fys + lane_i * 8 + e)
                    raw_bar()  # F4
                    # ---- out atom c (lanes c < 8): sum over the 8 routes k = 0..7
                    fc = fx.min(lane_i, 7)
                    fo = []
                    for e in range_constexpr(8):
                        a_ = fx.ptr_load(fys + fc * 8 + e)
                        for k_ in range_constexpr(1, 8):
                            a_ = a_ + fx.ptr_load(fys + (k_ * FAS + fc) * 8 + e)
                        fo.append(a_)
                    foat = CD.canon(CD.f32x8_to_bf16(fo))
                    fcok = lane_i < 8
                    CD.push(
                        fwp,
                        R_FAG,
                        fpar,
                        rk,
                        bid_i * FAS + fc,
                        foat,
                        fcok & fnotme & fgood,
                    )
                    CD.st4(
                        _addr(OD),
                        (ft * 4096 + rk * 512 + (fs * FAS + fc) * 8) // 2,
                        foat,
                        fcok & fisme,
                        CD.CM_SYS,
                    )
                    fga, _ff3 = CD.wait(
                        me,
                        pl,
                        R_FAG,
                        fpar,
                        [fw],
                        [bid_i * FAS + fc],
                        [fcok & fnotme],
                        ffail,
                        rk,
                        bid_i,
                        fw,
                        lane_i,
                        2,
                        1,
                        True,
                    )
                    CD.st4(
                        _addr(OD),
                        (ft * 4096 + fw * 512 + (fs * FAS + fc) * 8) // 2,
                        fga[0],
                        fcok & fnotme,
                        CD.CM_SYS,
                    )
                    _waitvm(0)  # out stores acknowledged
                    raw_bar()  # F5
                    if (fw == 0) & (lane_i == 0):
                        fx.generic_store(
                            _to_ptr_global(a_flg + fx.Int64(bid_i * (4 * FLS))),
                            fx.Int32(flc + 1),
                            memory_order=fx.AtomicOrdering.Monotonic,
                            syncscope="agent",
                        )
                    d_prefetch(dpre_f)  # The rest after F
                else:
                    for _b in range_constexpr(NFBAR):
                        raw_bar()
            else:
                if wid_i < NWD:
                    d_prefetch()  # Non-F CTAs prefetch at entry
            if (
                wid_i == POLL_WAVE
            ):  # every lane polls one F CTA's flag word (one vector load a round)
                tgfl = lcd + 1
                t0o = memrealtime()

                def fl_ld():
                    return poll_agent(a_flg + fx.Int64(lane_i * (4 * FLS)))

                flv = fl_ld()
                pnd = ballot((flv - tgfl) < 0) != 0
                lato = fx.Int32(0)
                while pnd & (lato == 0) & (hfail == 0):
                    rocdl.s_sleep(1)
                    flv = fl_ld()
                    pnd = ballot((flv - tgfl) < 0) != 0
                    lato = (memrealtime() - t0o > TIMEOUT_TICKS).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                if (lato != 0) & (lane_i == 0):
                    _record(H, bid_i, flv, tgfl, 12)
                fence_acquire_agent_avnone()
            c_sync()  # Out is visible to the CTA
        if const_expr(full):

            def fopt_d():
                # wave 9 checks the MoE-done flags (s1 visibility for B) in parallel
                # with D's MFMAs; waves 0..7 poll R_FAG directly
                mf_wait()
                if wid_i < NWD:
                    da0 = fx.Vector.filled(4, 0.0, fx.Float32)
                    da1 = fx.Vector.filled(4, 0.0, fx.Float32)
                    f_lc_d = fx.Int32(
                        bo.buffer_load(
                            _rs(_addr(LC), GRID * 4), bid_i, vec_width=1, is_scalar=True
                        )
                    )
                    f_par_d = f_lc_d & 1
                    f_sr = 2 * kq_d + wid_i // 4
                    f_s0 = (wid_i % 4) * 2
                    f_td = lane_i // 8
                    f_fc = lane_i % 8
                    f_ok = f_td < m_i
                    R_FAG_D = CD.Region(fx.Int32(off_fag), 8, FG * FAS)
                    f_sl0 = R_FAG_D.slot(f_par_d, f_sr, (f_td * 8 + f_s0) * 8 + f_fc)
                    f_sl1 = R_FAG_D.slot(
                        f_par_d, f_sr, (f_td * 8 + f_s0 + 1) * 8 + f_fc
                    )

                    def d_fag_ld():
                        v0_ = CD.ld4(me, f_sl0, f_ok, CD.CM_SYS)
                        v1_ = CD.ld4(me, f_sl1, f_ok, CD.CM_SYS)
                        return fx.Vector.from_elements(
                            [v0_[e] for e in range(4)] + [v1_[e] for e in range(4)],
                            fx.Int32,
                        )

                    f_hfail = CD.ld1(me, 0, CD.CM_SYS)
                    f_hlate = fx.Int32(0)
                    f_cat, f_late, _f_fd = CD.poll(d_fag_ld, me, f_hfail | f_hlate, 1)
                    f_lu = (ballot((f_late | f_hlate) != 0) != 0).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                    if f_lu != 0:
                        CD.fail_record(
                            f_lu,
                            pl,
                            me,
                            rk,
                            bid_i,
                            wid_i,
                            lane_i,
                            12,
                            f_sr,
                            (f_td * 8 + f_s0) * 8 + f_fc,
                        )
                    fx.ptr_store(
                        fx.Vector.from_elements([f_cat[e] for e in range(4)], fx.Int32),
                        ibuf + (dring(0) + CWBD_) // 4 + 4 * lane_i,
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(
                            [f_cat[4 + e] for e in range(4)], fx.Int32
                        ),
                        ibuf + (dring(1) + CWBD_) // 4 + 4 * lane_i,
                    )
                    _waitvm(0)  # all weight DMAs from d_prefetch landed
                    lgkm0()  # R_FAG atoms in LDS
                    for j in range_constexpr(NCHD_):
                        rb_ = dring(j) // 2
                        dfr_ = []
                        for s_ in range_constexpr(2):
                            a0_ = fx.ptr_load(
                                buf + fx.Int64(rb_ + (s_ * TPD) * 512 + 8 * lane_i),
                                result_type=fx.Vector.make_type(8, fx.BFloat16),
                            )
                            a1_ = fx.ptr_load(
                                buf
                                + fx.Int64(
                                    rb_ + (s_ * TPD + TPD - 1) * 512 + 8 * lane_i
                                ),
                                result_type=fx.Vector.make_type(8, fx.BFloat16),
                            )
                            bb_ = fx.ptr_load(
                                buf
                                + fx.Int64(
                                    rb_ + CWBD_ // 2 + 8 * ((ln % 8) * 8 + s_ * 4 + lg)
                                ),
                                result_type=fx.Vector.make_type(8, fx.BFloat16),
                            )
                            dfr_.append((a0_, a1_, bb_))
                        rocdl.sched_barrier(0)
                        for s_ in range_constexpr(2):
                            a0_, a1_, bb_ = dfr_[s_]
                            da0 = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.f32x4, [a0_, bb_, da0, 0, 0, 0]
                                )
                            )
                        rocdl.sched_barrier(0)
                    fx.ptr_store(
                        da0,
                        fbuf
                        + fx.Int64(O_DRED_ // 4 + ((wid_i * 2 + 0) * 64 + lane_i) * 4),
                    )
                    fx.ptr_store(
                        da1,
                        fbuf
                        + fx.Int64(O_DRED_ // 4 + ((wid_i * 2 + 1) * 64 + lane_i) * 4),
                    )

            fopt_d()
        else:
            if (wid_i < NWD) & is_dcta:
                for j in range_constexpr(dst):
                    d_issue_o(j)  # Weights already in flight
                for j in range_constexpr(NCHD_):
                    younger = d_younger(j)
                    _waitvm(younger)
                    rocdl.sched_barrier(0)
                    rb_ = dring(j) // 2
                    dfr = []
                    for s_ in range_constexpr(2):
                        a0 = fx.ptr_load(
                            buf + fx.Int64(rb_ + (s_ * TPD) * 512 + 8 * lane_i),
                            result_type=fx.Vector.make_type(8, fx.BFloat16),
                        )
                        a1 = fx.ptr_load(
                            buf
                            + fx.Int64(rb_ + (s_ * TPD + TPD - 1) * 512 + 8 * lane_i),
                            result_type=fx.Vector.make_type(8, fx.BFloat16),
                        )
                        bb = fx.ptr_load(
                            buf
                            + fx.Int64(
                                rb_ + CWBD_ // 2 + 8 * ((ln % 8) * 8 + s_ * 4 + lg)
                            ),
                            result_type=fx.Vector.make_type(8, fx.BFloat16),
                        )
                        dfr.append((a0, a1, bb))
                    rocdl.sched_barrier(0)
                    for s_ in range_constexpr(2):
                        a0, a1, bb = dfr[s_]
                        dacc0 = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.f32x4, [a0, bb, dacc0, 0, 0, 0]
                            )
                        )
                    rocdl.sched_barrier(0)
                fx.ptr_store(
                    dacc0,
                    fbuf + fx.Int64(O_DRED_ // 4 + ((wid_i * 2 + 0) * 64 + lane_i) * 4),
                )
                fx.ptr_store(
                    dacc1,
                    fbuf + fx.Int64(O_DRED_ // 4 + ((wid_i * 2 + 1) * 64 + lane_i) * 4),
                )
        raw_bar()  # The D ring is consumed, partials in LDS

        # ---- B prologue part 1 (independent of D) + D epilogue (wave 11) + hop poll (wave 9)
        def issue_acts_br():
            if wid < MMAX:
                b_rs = _rs(_addr(BR), fx.Int32(m) * (K * 2))
                for i in range_constexpr(HB // 1024):
                    _dmam(
                        lds_at(O_B + t * HB, 1024 * i),
                        fx.Int32((t * K + k0) * 2 + 1024 * i + 16 * lane),
                        b_rs,
                        zero,
                        " sc1",
                    )

        if is_dcta:  # (replicated: every CTA)
            issue_acts_nb()
        if wid_i == DEP_WAVE:
            if const_expr(full):
                pass
            else:
                tsd_ri = (
                    kq_d * 28 + lane_i
                )  # 112 atoms = 7 src ranks x 16 atoms, 28 a quarter CTA
                tsd_rpi = tsd_ri // 16
                tsd_rp = tsd_rpi + (tsd_rpi >= drank).select(fx.Int32(1), fx.Int32(0))
                R_TA = CD.Region(fx.Int32(off_ag) + bag_delta(), BAG_KEYS, BAG_NA)
                CD.st4(
                    me,
                    R_TA.slot(1 - (lcd & 1), tsd_rp * 64 + cb_d, tsd_ri % 16),
                    CD.sentinel4(),
                    lane_i < 28,
                    CD.CM_SYS,
                )
            tsum_ = None
            for w_ in range_constexpr(NWD):
                v_ = fx.Vector(
                    fx.ptr_load(
                        fbuf + fx.Int64(O_DRED_ // 4 + ((w_ * 2) * 64 + lane_i) * 4),
                        result_type=fx.Vector.make_type(4, fx.Float32),
                    )
                )
                vv_ = [fx.Float32(v_[i]) for i in range(4)]
                tsum_ = vv_ if tsum_ is None else [tsum_[i] + vv_[i] for i in range(4)]
            pd_a = _addr(STD)
            av_store_b128_f32(
                pd_a + fx.Int64(((cb_d * 4 + kq_d) * 64 + lane_i) * 16),
                fx.Vector.from_elements(tsum_, fx.Float32),
            )
            _waitvm(0)  # partial acknowledged (agent)
            tgtt = (lcd + 1) * 4
            oldt = fx.Int32(0)
            if lane_i == 0:
                oldt = rmw_add_acqrel_avnone(
                    cnt_a + fx.Int64((C_TC + cb_d) * (LINE * 4)), 1
                )
                if (((oldt & fx.Int32(-4)) + 4) != tgtt) & (hfail == 0):
                    _record(H, bid_i, oldt, tgtt, 11)
            oldtu = fx.Int32(_readlane(oldt, 0))
            if oldtu == tgtt - 1:  # the last of the tile's 4 quarters
                bag_g = fx.Int32(0)
                bag_g = CD.ld1(
                    me, 0, CD.CM_SYS
                )  # with the quarter partials (one wait for both)
                acc_ = None
                for q_ in range_constexpr(4):
                    v_ = av_load_b128_f32(
                        pd_a + fx.Int64(((cb_d * 4 + q_) * 64 + lane_i) * 16)
                    )
                    vv_ = [fx.Float32(v_[i]) for i in range(4)]
                    acc_ = vv_ if acc_ is None else [acc_[i] + vv_[i] for i in range(4)]
                d_ln = lane_i % 16
                d_lg = lane_i // 16
                pr = [bf16_pair(acc_[0], acc_[1]), bf16_pair(acc_[2], acc_[3])]  # ty: ignore[not-subscriptable]
                if d_ln < m_i:
                    st_i64(
                        _addr(BR) + fx.Int64((d_ln * NDN + dcol + 4 * d_lg) * 2),
                        (fx.Int64(pr[0]) & fx.Int64(0xFFFFFFFF))
                        | (fx.Int64(pr[1]) << 32),
                    )
                bag_par = lcd & 1
                R_BAG = CD.Region(fx.Int32(off_ag) + bag_delta(), BAG_KEYS, BAG_NA)
                bag_x = CD.canon(
                    fx.Vector.from_elements(
                        [pr[0], pr[1], xshfl(pr[0], 16), xshfl(pr[1], 16)],
                        fx.Int32,
                    )
                )
                bag_ok = ((d_lg % 2) == 0) & (d_ln < m_i) & (bag_g == 0)
                if const_expr(full):
                    for rp in tuple((drank + r_) % 8 for r_ in range(1, 8)):
                        if const_expr(rp != drank):
                            CD.push(
                                pl[rp],
                                R_BAG,
                                bag_par,
                                drank * 64 + cb_d,
                                d_ln * 2 + d_lg // 2,
                                bag_x,
                                bag_ok,
                            )
                    _waitvm(7)  # branch acknowledged (agent), not the pushes
                else:
                    for rp in range_constexpr(8):
                        if const_expr(rp != drank):
                            CD.push(
                                pl[rp],
                                R_BAG,
                                bag_par,
                                drank * 64 + cb_d,
                                d_ln * 2 + d_lg // 2,
                                bag_x,
                                bag_ok,
                            )
                    _waitvm(0)  # branch acknowledged (agent), not the pushes
                if lane_i == 0:
                    if const_expr(full):
                        atomic_add_agent(a_dk_own, 1)
                    else:
                        oldd2 = rmw_add_acqrel_avnone(a_dk_own, 1)
                        if (((oldd2 & fx.Int32(-ARRD)) + ARRD) != tgtd) & (hfail == 0):
                            _record(H, bid_i, oldd2, tgtd, 10)
        if (wid_i == DEP_WAVE) & is_dcta & (bid_i >= (GRID)):
            tsd = []
            for tt in range_constexpr(TPD):
                tsum_ = None
                for w_ in range_constexpr(NWD):
                    v_ = fx.Vector(
                        fx.ptr_load(
                            fbuf
                            + fx.Int64(
                                O_DRED_ // 4 + ((w_ * 2 + tt) * 64 + lane_i) * 4
                            ),
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                    )
                    vv_ = [fx.Float32(v_[i]) for i in range(4)]
                    tsum_ = (
                        vv_ if tsum_ is None else [tsum_[i] + vv_[i] for i in range(4)]
                    )
                tsd.append(tsum_)
            d_ln = lane_i % 16
            d_lg = lane_i // 16
            br_a = _addr(BR)
            ss0 = fx.Float32(0.0)
            ss1 = fx.Float32(0.0)
            ss2 = fx.Float32(0.0)
            ss3 = fx.Float32(0.0)
            for tt in range_constexpr(TPD):
                pr = [
                    bf16_pair(tsd[tt][0], tsd[tt][1]),
                    bf16_pair(tsd[tt][2], tsd[tt][3]),
                ]
                if d_ln < m_i:
                    st_i64(
                        br_a + fx.Int64((d_ln * NDN + dcol + 16 * tt + 4 * d_lg) * 2),
                        (fx.Int64(pr[0]) & fx.Int64(0xFFFFFFFF))
                        | (fx.Int64(pr[1]) << 32),
                    )
            _waitvm(0)  # branch acknowledged (agent)
            oldd = fx.Int32(0)
            if lane_i == 0:
                oldd = rmw_add_acqrel_avnone(a_dk_own, 1)
                if (((oldd & fx.Int32(-ARRL)) + ARRL) != tgtd) & (hfail == 0):
                    _record(H, bid_i, oldd, tgtd, 10)
        if (wid_i == POLL_WAVE) & ((kr_i // 2) == drank):  # Own kr only
            if lane_i == 0:
                t0d = memrealtime()

                def dk_pend():
                    cj = poll_agent(cnt_a + fx.Int64((C_DK + kr_i) * (LINE * 4)))
                    return ((cj - tgtd) < 0).select(fx.Int32(1), fx.Int32(0)), cj

                pnd, cd = dk_pend()
                lated = fx.Int32(0)
                if const_expr(full):
                    hfx = hfail  # loop-local copy (hfail is a closure variable)
                    while (pnd != 0) & (lated == 0) & (hfx == 0):
                        rocdl.s_sleep(1)
                        hfx = _gw(hfx, me)  # + global failure word
                        pnd, cd = dk_pend()
                        lated = (memrealtime() - t0d > TIMEOUT_TICKS).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                else:
                    while (pnd != 0) & (lated == 0) & (hfail == 0):
                        rocdl.s_sleep(16)
                        pnd, cd = dk_pend()
                        lated = (memrealtime() - t0d > TIMEOUT_TICKS).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                if lated != 0:
                    _record(H, bid_i, cd, tgtd, 9)
                fence_acquire_agent_avnone()
        c_sync()  # Branch of this K range is visible to the CTA

        def tsd_recv():  # Row t of the peer K range kr from the BAG inbox
            if wid < MMAX:
                lc_r = fx.Int32(
                    bo.buffer_load(
                        _rs(_addr(LC), GRID * 4), bid_i, vec_width=1, is_scalar=True
                    )
                )
                R_TB = CD.Region(fx.Int32(off_ag) + bag_delta(), BAG_KEYS, BAG_NA)
                tsd_sl = R_TB.slot(
                    lc_r & 1,
                    (kr_i // 2) * 64 + (kr_i % 2) * 32 + lane_i // 2,
                    wid_i * 2 + lane_i % 2,
                )
                tsd_in = wid_i < m_i

                def tsd_ld():
                    return CD.ld4(me, tsd_sl, tsd_in, CD.CM_SYS)

                if const_expr(full):
                    tsd_f0 = CD.ld1(me, 0, CD.CM_SYS)
                    tsd_v, tsd_late, _tsd_f = CD.poll(tsd_ld, me, tsd_f0, 1)
                else:
                    tsd_v, tsd_late, _tsd_f = CD.poll(
                        tsd_ld, me, CD.ld1(me, 0, CD.CM_SYS), 1
                    )
                fx.ptr_store(
                    tsd_v, ibuf + fx.Int64(O_B // 4 + wid_i * (HB // 4) + 4 * lane_i)
                )
                tsd_lu = (ballot(tsd_late != 0) != 0).select(fx.Int32(1), fx.Int32(0))
                if tsd_lu != 0:  # timeout only: record + broadcast code 17
                    CD.fail_record(
                        tsd_lu, pl, me, rk, bid_i, wid_i, lane_i, 17, kr_i // 2, wid_i
                    )

        if (kr_i // 2) == drank:
            issue_acts_br()
            if const_expr(full):
                for j in range_constexpr(ST):
                    issue_pro(j)
        else:
            if const_expr(full):
                for j in range_constexpr(ST):
                    issue_pro(j)
            tsd_recv()
        if const_expr(not full):
            if is_dcta | (bid_i < GRID):  # (replicated: every CTA)
                for j in range_constexpr(ST):
                    issue_pro(j)
        # wave 10 (no DMA): the C index chain, after the DMA issue in program order
        if wid_i == NW - 1:
            lc_w = fx.Int32(
                bo.buffer_load(
                    _rs(_addr(LC), GRID * 4), bid_i, vec_width=1, is_scalar=True
                )
            )
            pp_ = 1 - (lc_w & 1)
            rrs, rag = ar_regions(fx.Int32(off_rs), fx.Int32(off_ag))
            own_ = (bid_i // 32) == rk
            for k_ in range_constexpr(
                4
            ):  # owner CTA: RS slots [pp][s][tile][j], s != rank (7 x 32)
                s_ = 2 * k_ + lane_i // 32
                CD.st4(
                    me,
                    rrs.slot(pp_, s_, (bid_i % 32) * 32 + lane_i % 32),
                    CD.sentinel4(),
                    own_ & (s_ != rk),
                    CD.CM_SYS,
                )
            CD.st4(
                me,
                rag.slot(pp_, bid_i, lane_i % 32),
                CD.sentinel4(),
                ((bid_i // 32) != rk) & (lane_i < 32),
                CD.CM_SYS,
            )
            if const_expr(full):
                f_ri2 = bid_i * 16 + lane_i
                R_FAG_R2 = CD.Region(fx.Int32(off_fag), 8, FG * FAS)
                CD.st4(
                    me,
                    R_FAG_R2.slot(pp_, f_ri2 // 512, f_ri2 % 512),
                    CD.sentinel4(),
                    lane_i < 16,
                    CD.CM_SYS,
                )
                tsd_ri2 = kq_d * 28 + lane_i
                tsd_rpi2 = tsd_ri2 // 16
                tsd_rp2 = tsd_rpi2 + (tsd_rpi2 >= drank).select(
                    fx.Int32(1), fx.Int32(0)
                )
                R_TA2 = CD.Region(fx.Int32(off_ag) + bag_delta(), BAG_KEYS, BAG_NA)
                CD.st4(
                    me,
                    R_TA2.slot(pp_, tsd_rp2 * 64 + cb_d, tsd_ri2 % 16),
                    CD.sentinel4(),
                    lane_i < 28,
                    CD.CM_SYS,
                )
        rocdl.sched_barrier(0)
        _waitvm(ST * IPC_B)  # this wave's activation DMAs landed
        raw_bar()  # B barrier 1
        if tid == POLL_TID:
            atomic_add_agent(a_act, 1)  # ACT[kr]
        # ---- build hi / lo operand tiles + statistics partial sums
        col = CPL * lane
        sv = [
            fx.Float32(x)
            for x in fx.Vector(
                fx.ptr_load(
                    fbuf + fx.Int64(O_S // 4 + t * (SB // 4) + col),
                    result_type=fx.Vector.make_type(CPL, fx.Float32),
                )
            )
        ]
        av = [
            fx.Float32(x)
            for x in fx.Vector(
                fx.ptr_load(
                    fbuf + fx.Int64(O_AL // 4 + col),
                    result_type=fx.Vector.make_type(CPL, fx.Float32),
                )
            )
        ]
        ev = [
            fx.Float32(x)
            for x in fx.Vector(
                fx.ptr_load(
                    fbuf + fx.Int64(O_BE // 4 + col),
                    result_type=fx.Vector.make_type(CPL, fx.Float32),
                )
            )
        ]

        def bf_row(off_b):
            v = fx.Vector(
                fx.ptr_load(
                    buf + fx.Int64(off_b // 2 + col),
                    result_type=fx.Vector.make_type(CPL, fx.BFloat16),
                )
            )
            return [fx.Float32(v[i].to(fx.Float32)) for i in range(CPL)]

        br = bf_row(O_B + t * HB)
        pw = bf_row(O_PW)
        gw = bf_row(O_GW)
        raw_bar()  # B alias barrier (staging read before the tiles)
        stt_a = _addr(STT)
        s0 = fx.Float32(0.0)
        s1 = fx.Float32(0.0)
        s2 = fx.Float32(0.0)
        s3 = fx.Float32(0.0)
        if wid < MMAX:
            ahi, a_lo, bhi, blo = [], [], [], []
            for i in range_constexpr(CPL):
                x1 = br[i] * (pw[i] + 1.0)
                u = av[i] * sv[i]
                v = ev[i] * x1
                s0 = s0 + x1 * x1
                s1 = s1 + u * u
                s2 = s2 + u * v
                s3 = s3 + v * v
                gg = gw[i] + 1.0
                a = gg * u
                b = gg * v
                a_h = a.to(fx.BFloat16)
                b_h = b.to(fx.BFloat16)
                ahi.append(a_h)
                bhi.append(b_h)
                a_lo.append((a - a_h.to(fx.Float32)).to(fx.BFloat16))
                blo.append((b - b_h.to(fx.Float32)).to(fx.BFloat16))
            for tl, (hi, lo_) in ((0, (ahi, a_lo)), (1, (bhi, blo))):
                fx.ptr_store(
                    fx.Vector.from_elements(hi, fx.BFloat16),
                    buf + fx.Int64(O_TILE // 2 + tl * TILE_E + t * TROW + col),
                )
                fx.ptr_store(
                    fx.Vector.from_elements(lo_, fx.BFloat16),
                    buf + fx.Int64(O_TILE // 2 + tl * TILE_E + (t + 8) * TROW + col),
                )
            if is_stcp:  # stats_pub "drain"
                rr = [wave_sum(x) for x in (s0, s1, s2, s3)]
                if lane == 0:
                    av_store_b128_f32(
                        stt_a + fx.Int64(((kr_i * MMAX) + fx.Int32(t)) * 16),
                        fx.Vector.from_elements(rr, fx.Float32),
                    )
                _waitvm(0)
        wg_sync()  # B build barrier
        if is_stcp & is_poll:
            rmw_add_acqrel_avnone(a_sta, 1)

        # ---- K loop, tile waves only
        def wfrag(stg, s):
            c = s * 4 + lg
            slot_ = ln * CPR + swz(ln, c)
            return fx.ptr_load(
                buf + fx.Int64(ring_b // 2 + stg * STAGE + slot_ * DMA_VEC),
                result_type=fx.Vector.make_type(8, fx.BFloat16),
            )

        def afrag(tl, kk):
            return fx.ptr_load(
                buf + fx.Int64(O_TILE // 2 + tl * TILE_E + ln * TROW + kk + 8 * lg),
                result_type=fx.Vector.make_type(8, fx.BFloat16),
            )

        accp = fx.Vector.filled(4, 0.0, fx.Float32)
        accq = fx.Vector.filled(4, 0.0, fx.Float32)

        def kloop(accp, accq):
            for j in range_constexpr(CHUNKS):
                stg = j % ST
                younger = min(CHUNKS, j + ST) - 1 - j
                _waitvm(younger * IPC_B)
                rocdl.sched_barrier(0)
                if const_expr(j == CHUNKS - 1):
                    scal = c_scalars()
                fr = []
                for s in range_constexpr(STEPS_C):
                    kk = j * KC + 32 * s
                    fr.append((wfrag(stg, s), afrag(0, kk), afrag(1, kk)))
                if const_expr(j + ST < CHUNKS):
                    lgkm0()
                    issue_chunk(j + ST)
                rocdl.sched_barrier(0)
                for s in range_constexpr(STEPS_C):
                    w_fr, ap, aq = fr[s]
                    accp = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [w_fr, ap, accp, 0, 0, 0])
                    )
                    accq = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [w_fr, aq, accq, 0, 0, 0])
                    )
                rocdl.sched_barrier(0)
            return accp, accq, scal

        lc = fx.Int32(0)
        rolev = fx.Int32(0)
        seq_len = fx.Int32(0)
        if wid_i < TPG:
            accp, accq, (lc, rolev, seq_len) = kloop(accp, accq)
        else:
            lc, rolev, seq_len = c_scalars()
        pv, qv = [], []
        for i in range_constexpr(4):
            p = fx.Float32(accp[i])
            q = fx.Float32(accq[i])
            pv.append(p + xshfl(p, 8))
            qv.append(q + xshfl(q, 8))
        p_a = _addr(PQ)
        if (ln < MMAX) & is_bt:  # pqi 2: PQ[kr][t][n / 2] = (p, p, q, q)
            off = fx.Int64(
                ((kr_i * MMAX + fx.Int32(ln)) * (N // 2) + n0 // 2 + fx.Int32(lg)) * 16
            )
            av_store_b128_f32(
                p_a + off,
                fx.Vector.from_elements([pv[0], pv[1], qv[0], qv[1]], fx.Float32),
            )
            av_store_b128_f32(
                p_a + off + 64,
                fx.Vector.from_elements([pv[2], pv[3], qv[2], qv[3]], fx.Float32),
            )
        _waitvm(0)
        # ---- prefetch of what does not depend on other CTAs (wave 8: stream' inputs;
        # wave 0: slot / pos)
        is_sw = wid_i == SW_WAVE
        sw_t = lane_i // 8
        sw_c = fx.Int32(k0) + 32 * tg_i + 4 * (lane_i % 8)
        sw_e = sw_t * K + sw_c
        sw_s = fx.Vector(
            ld(is_sw, S, m_i * (K * 4), sw_e, 4, T.f32, cm=FCM)
        )  # A's stream'
        tsw_own = (kr_i // 2) == drank
        tsw_lc = fx.Int32(
            bo.buffer_load(_rs(_addr(LC), GRID * 4), bid_i, vec_width=1, is_scalar=True)
        )
        R_TC = CD.Region(fx.Int32(off_ag) + bag_delta(), BAG_KEYS, BAG_NA)
        tsw_cl = 32 * tg_i + 4 * (lane_i % 8)
        tsw_i = (
            R_TC.slot(
                tsw_lc & 1,
                (kr_i // 2) * 64 + (kr_i % 2) * 32 + tsw_cl // 16,
                sw_t * 2 + (tsw_cl % 16) // 8,
            )
            + (tsw_cl % 8) // 2
        )
        tsw_ok = is_sw & (sw_t < m_i) & ((kr_i // 2) != drank)
        tsw_p = fx.Vector(
            bo.buffer_load(
                CD.rs(me),
                tsw_ok.select(tsw_i, fx.Int32(CD.OOB)),
                vec_width=2,
                dtype=T.i32,
                cache_modifier=CD.CM_SYS,
            )
        )
        tsw_l = fx.Vector(
            ld(is_sw & tsw_own, BR, m_i * (K * 2), sw_e // 2, 2, T.i32, cm=CM_DEV)
        )
        sw_b = fx.Vector.from_elements(
            [fx.Int32(tsw_l[i_]) | fx.Int32(tsw_p[i_]) for i_ in range(2)], fx.Int32
        )
        sw_pw = fx.Vector(ld(is_sw, PW, K * 2, sw_c // 2, 2, T.i32))
        sw_al = fx.Vector(ld(is_sw, AL, K * 4, sw_c, 4, T.f32))
        sw_be = fx.Vector(ld(is_sw, BE, K * 4, sw_c, 4, T.f32))
        tk = kr_i
        is_task0 = (wid_i == 0) & (kr_i < NTASKG)
        qk_c = is_task0 & is_qkg & (kr_i < 8)
        e_t = qk_c.select(kr_i, lane_i // 8)
        slot = fx.Int32(ld(is_task0, SLOT, m_i * 8, e_t * 2, 1, T.i32))
        if const_expr(rope):
            pos = fx.Int32(ld(qk_c, POS, m_i * 8, kr_i * 2, 1, T.i32))
        if wid_i == IDX_WAVE:
            pg0, pg1, pg2, pg3, pg4, pg5, pg6, pg7 = idx_loads()
        if wid_i == IDX_WAVE:  # page ids -> LDS (ordered by the arrival barrier)
            for r_, pgv in enumerate(
                (pg0, pg1, pg2, pg3, pg4, pg5, pg6, pg7)[: PGMAX // 64]
            ):
                fx.ptr_store(pgv, pgl + lane_i + 64 * r_)
        # ---- arrival + waits
        if wid_i == NW - 1:
            _waitvm(0)  # deferred re-arm stores performed before this CTA goes on
        wg_sync()  # B arrival barrier
        # The epoch, the C role and seq_len (scalar loads issued in the last K-loop
        # iteration, landed during the P / Q
        # store ack) and the C geometry: after the arrival barrier (first use), not on
        # wave 8's path to it.
        tag = lc + 1
        par = lc & 1
        tgt16 = tag * ARR
        role, ctx, lo, nseg, ct0, ct1, nst, npg = c_geom(rolev, seq_len)
        kvh = (rolev >> 23) & 1  # Role word
        jseg = (rolev >> 16) & 127
        is_att = ((rolev & ATT_BIT) != 0) & (
            jseg < nseg
        )  # an attention role is active only for jseg < nseg
        is_mrg = (rolev & MRG_BIT) != 0
        role = is_att.select(fx.Int32(1), fx.Int32(2))
        ra = (rolev >> 3) & 15  # merge item: q head, first token
        rb = rolev & 7
        # ---- C: old-key K/V of attention step 0 (A waves; the CU's weight stream of
        # this CTA is done)
        kvl = ibuf + O_KV // 4
        kvbase = fx.Int32(fx.ptrtoint(kvl))
        mrg = fbuf + O_MRG // 4
        red = fbuf + O_RED // 4
        nkv = ibuf + O_NKV // 4
        qxl = ibuf + O_QX // 4
        ltl = tid_i // 256
        if const_expr(full):
            lkey = 16 * ((tid_i % 256) // 64) + tid_i % 16
            lch = (tid_i % 64) // 16
        else:
            lkey = (tid_i % 256) // 4
            lch = tid_i % 4
        r16 = lane_i % 16
        cg = lane_i // 16
        qr = wid_i % 4
        wtl = wid_i // 4
        m_row = 16 * qr + r16
        tok = m_row // QPK
        head = kvh * QPK + m_row % QPK
        qpos = ctx + tok
        hst = {}  # loop invariants (filled before the loops)

        def _opq(x):  # An opaque copy (no re-association)
            return fx.Int32(
                llvm.inline_asm(
                    T.i32, [fx.Int32(x).ir_value()], "v_mov_b32 $0, $1", "=v,v"
                )
            )

        def hst_fill():
            kb_a = (
                kvbase
                + ((wid_i // 4) * 2 * 64 + lane_i % 16) * KPW * 4
                + 16 * (lane_i // 16)
            )
            vb_a = (
                kvbase
                + (
                    (
                        ((wid_i // 4) * 2 + 1) * 64
                        + 4 * (lane_i // 16)
                        + (lane_i % 16) // 4
                    )
                    * KP
                    + 4 * ((lane_i % 16) % 4)
                )
                * 2
            )
            if const_expr(full):
                wb_a = kvbase + ((ltl * 2) * 64 + lkey) * KPW * 4 + 32 * lch
            else:
                wb_a = (
                    kvbase
                    + (((tid_i // 256) * 2) * 64 + (tid_i % 256) // 4) * KPW * 4
                    + 32 * (tid_i % 4)
                )
            hst["kbs"] = [_opq(kb_a), _opq(kb_a + KBO * 4)]
            hst["vbs"] = [_opq(vb_a), _opq(vb_a + KBO * 4)]
            hst["wbs"] = [_opq(wb_a), _opq(wb_a + KBO * 4)]

        def _kb(n_, kbo):  # The LDS base n_ of the buffer at kbo
            if const_expr(kbo == 0):
                return hst[n_][0]
            return hst[n_][1]
            if const_expr(
                n_ not in hst["cur"]
            ):  # first use in this step: one opaque add
                hst["cur"][n_] = fx.Int32(
                    llvm.inline_asm(
                        T.i32,
                        [fx.Int32(hst[n_][0]).ir_value()],
                        f"v_add_u32 $0, {KBO * 4}, $1",
                        "=v,v",
                    )
                )
            return hst["cur"][n_]

        def lds_at(byte, words):  # I32 LDS pointer = opaque base + DS offset
            return fx.inttoptr(kvl.type, fx.Int64(byte)) + words

        def pg_rd(stp):  # The page id of a step (LDS read)
            return fx.ptr_load(
                pgl + fx.min((2 * stp + ltl) * PGT + lkey // BS, PGMAX - 1)
            )

        def kv_load(stp, pgv=None):
            tl_ = ct0 + 2 * stp + ltl
            kg = tl_ * CT + lkey
            ok = (tl_ < ct1) & (kg < ctx)  # new keys (>= ctx) come from QLL
            pg = pg_rd(stp) if pgv is None else pgv
            if const_expr(swa):
                ok = ok & (kg >= lo)
            base = _addr(KVC) + (
                fx.Int64(fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(pg).ir_value())))
                * fx.Int64(kv_bstride)
                + fx.Int64(kvh * (BS * 2 * HD))
            )
            off = (kg % BS) * HD + 8 * lch
            kv_rs = _rs(base, OOB_BOUND)
            k8 = [
                fx.Vector(
                    bo.buffer_load(
                        kv_rs,
                        ok.select((kg % BS) * (HD // 2) + 4 * lch + o, fx.Int32(OOB)),
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                for o in (0, HD // 4)
            ]
            return fx.Vector.from_elements(
                [k8[j][i] for j in range(2) for i in range(4)], fx.Int32
            )
            off8 = (kg % BS) * (HD // 2) + 4 * lch
            k8 = [
                fx.Vector(
                    bo.buffer_load(
                        kv_rs,
                        ok.select(off8 + o, fx.Int32(OOB)),
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                for o in (0, HD // 4)
            ]
            return fx.Vector.from_elements(
                [
                    _dq8(k8[j][i], hi_)
                    for j in range(2)
                    for i in range(4)
                    for hi_ in (False, True)
                ],
                fx.Int32,
            )
            kvv = [
                fx.Vector(
                    bo.buffer_load(
                        kv_rs,
                        ok.select(off + o, fx.Int32(OOB)),
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                for o in (0, 4, HD // 2, HD // 2 + 4)
            ]
            return fx.Vector.from_elements(
                [kvv[j][i] for j in range(4) for i in range(4)], fx.Int32
            )

        lko = (tid_i - AW * WAVE) // 4  # O-wave key of both tiles (wid >= AW)
        lcho = tid_i % 4

        def o_pg(stp):  # the 2 page ids of step stp (SGPRs)
            if const_expr(not swa):  # The wave-uniform page slot (SALU)
                return [
                    fx.Int32(
                        rocdl.readfirstlane(
                            T.i32,
                            fx.Int32(
                                fx.ptr_load(
                                    pgl
                                    + fx.min(
                                        (2 * stp + t_) * PGT
                                        + (16 * (wid_i - AW)) // BS,
                                        PGMAX - 1,
                                    )
                                )
                            ).ir_value(),
                        )
                    )
                    for t_ in OT
                ]
            return [
                fx.Int32(
                    rocdl.readfirstlane(
                        T.i32,
                        fx.Int32(
                            fx.ptr_load(
                                pgl
                                + fx.min((2 * stp + t_) * PGT + lko // BS, PGMAX - 1)
                            )
                        ).ir_value(),
                    )
                )
                for t_ in OT
            ]

        def ko_load(stp, pgo=None):  # Raw e4m3 K / V of tiles 2 stp, 2 stp + 1
            out = []
            for t_i in range_constexpr(len(OT)):
                t_ = OT[t_i]
                tl_ = ct0 + 2 * stp + t_
                kg = tl_ * CT + lko
                ok = (tl_ < ct1) & (kg < ctx)
                if const_expr(swa):
                    ok = ok & (kg >= lo)
                if const_expr(pgo is None):
                    pg = fx.ptr_load(
                        pgl + fx.min((2 * stp + t_) * PGT + lko // BS, PGMAX - 1)
                    )
                    pgu = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(pg).ir_value()))
                else:
                    pgu = pgo[t_i]  # ty: ignore[not-subscriptable]
                base = _addr(KVC) + (
                    fx.Int64(pgu) * fx.Int64(kv_bstride) + fx.Int64(kvh * (BS * 2 * HD))
                )
                if const_expr(not swa):  # mask = num_records, invariant offsets
                    pk0_o = 16 * (wid_i - AW) - (16 * (wid_i - AW)) % BS
                    nk_o = fx.max(ctx - tl_ * CT - pk0_o, fx.Int32(0))
                    kv_rm = _rs(base, (tl_ < ct1).select(nk_o * (2 * HD), fx.Int32(0)))
                    offi = (lko % BS) * (HD // 2) + 4 * lcho
                    for o in (0, HD // 4):
                        k8 = fx.Vector(
                            bo.buffer_load(kv_rm, offi + o, vec_width=4, dtype=T.i32)
                        )
                        out += [fx.Int32(k8[i]) for i in range(4)]
                    continue
                kv_rs = _rs(base, OOB_BOUND)
                off8 = (kg % BS) * (HD // 2) + 4 * lcho
                for o in (0, HD // 4):
                    k8 = fx.Vector(
                        bo.buffer_load(
                            kv_rs,
                            ok.select(off8 + o, fx.Int32(OOB)),
                            vec_width=4,
                            dtype=T.i32,
                        )
                    )
                    out += [fx.Int32(k8[i]) for i in range(4)]
            return fx.Vector.from_elements(out, fx.Int32)

        kvo0 = fx.Vector.filled(
            len(OT) * NKVW, 0, fx.Int32
        )  # Raw step 0 of the O waves
        kvo1 = fx.Vector.filled(
            len(OT) * NKVW, 0, fx.Int32
        )  # raw step 1 of the O waves
        if is_att & (wid_i >= AW):
            kvo0 = ko_load(fx.Int32(0))
            kvo1 = ko_load(fx.Int32(1))
        kvq0 = fx.Vector.filled(NKVW, 0, fx.Int32)
        kvq1 = fx.Vector.filled(NKVW, 0, fx.Int32)  # The second step in flight
        if is_att & (wid_i < (AW)):  # A group 0 only
            kvq0 = kv_load(fx.Int32(0))
            kvq1 = kv_load(fx.Int32(1))
        # W_o slice of the O waves (merge / free CTAs: waves 8, 10, 11 now; the rest
        # after the release)
        ow = wid_i - AW
        wo_rs_full = HID * QS * 2

        def wo_load(rt, ks, ok=None):
            row = bid_i * ROWS + 16 * rt + r16
            col_ = ow * 256 + 32 * ks + 8 * cg
            nb_ = (
                fx.Int32(wo_rs_full)
                if ok is None
                else ok.select(fx.Int32(wo_rs_full), fx.Int32(0))
            )
            return fx.Vector(
                bo.buffer_load(
                    _rs(_addr(WO), nb_),
                    (row * QS + col_) // 2,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_NT,
                )
            )

        failed = fx.Int32(0)
        f_init = fx.Int32(0)
        old_g = fx.Int32(0)
        t0w = fx.Int64(0)
        if is_poll:
            old_g = rmw_add_acqrel_avnone(a_grp, 1)
            t0w = memrealtime()
            failed = fx.Int32(
                bo.buffer_load(
                    _rs(H, HLT_WORDS * 4),
                    fx.Int32(0),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            f_init = failed
            exp_t = (old_g & fx.Int32(-ARR)) + ARR
            if (exp_t != tgt16) & (
                failed == 0
            ):  # lock step lost: the epoch and the counter disagree
                _record(H, bid_i, old_g, tgt16, 4)
                failed = fx.Int32(1)
            ca = poll_agent(a_act)
            cs = poll_agent(a_sta)
            _c, failed = _wait_ctr(a_act, tgt16, ca, failed, t0w, 2, H, bid_i, 1)
            _c, failed = _wait_ctr(a_sta, tgt16, cs, failed, t0w, 3, H, bid_i, 1)
            fence_acquire_agent_avnone()
        # stream' (wave 8 of every CTA) and the task's statistics: before the release
        vo_t = lane_i // 8
        vo_p = lane_i % 8
        vo_tile = is_qkg.select(VT0 + tg_i, 9 * tg_i + tk)
        is_qk = is_task0 & is_qkg & (tk < 8)
        is_vo = is_task0 & ((tg_i >= QKG) | (tk == 8))
        hf = lane_i // 32
        pp = lane_i % 32
        h = 2 * tg_i + hf
        colh = h * HD + 2 * pp
        qkvd_rs = _rs(_addr(QKVD), m_i * (N * 2))
        qll_a = _addr(QLL)

        def tok_stats(tt):
            acc = None
            for kq in range_constexpr(KR):
                v = av_load_b128_f32(stt_a + fx.Int64(((kq * MMAX) + tt) * 16))
                vs = [fx.Float32(v[i]) for i in range(4)]
                acc = vs if acc is None else [acc[i] + vs[i] for i in range(4)]
            r1 = hw_rsq(acc[0] * fx.Float32(1.0 / K) + fx.Float32(post_eps))  # ty: ignore[not-subscriptable]
            ss = acc[1] + 2.0 * r1 * acc[2] + r1 * r1 * acc[3]  # ty: ignore[not-subscriptable]
            r2 = hw_rsq(ss * fx.Float32(1.0 / K) + fx.Float32(pre_eps))
            return r1, r2

        def sw_store(r1s):
            bw = [fx.Int32(sw_b[0]), fx.Int32(sw_b[1])]
            pww = [fx.Int32(sw_pw[0]), fx.Int32(sw_pw[1])]
            brf = [
                (bw[i // 2] << 16).bitcast(fx.Float32)
                if i % 2 == 0
                else (bw[i // 2] & fx.Int32(-65536)).bitcast(fx.Float32)
                for i in range(4)
            ]
            pwf = [
                (pww[i // 2] << 16).bitcast(fx.Float32)
                if i % 2 == 0
                else (pww[i // 2] & fx.Int32(-65536)).bitcast(fx.Float32)
                for i in range(4)
            ]
            outs = []
            for i in range_constexpr(4):
                x1 = brf[i] * (pwf[i] + 1.0)
                outs.append(
                    fx.Float32(sw_al[i]) * fx.Float32(sw_s[i])
                    + fx.Float32(sw_be[i]) * (x1 * r1s)
                )
            bo.buffer_store(
                fx.Vector.from_elements(outs, fx.Float32),
                _rs(_addr(SOUT), m_i * (K * 4)),
                sw_e,
            )

        r1q = fx.Float32(0.0)
        r2q = fx.Float32(0.0)
        r1v = fx.Float32(0.0)
        r2v = fx.Float32(0.0)
        cs_ = fx.Float32(0.0)
        sn = fx.Float32(0.0)
        wg_sync()  # B barrier A: ACT + statistics acquired
        if is_sw:
            r1s, _r2 = tok_stats(sw_t)
            sw_store(r1s)
        if is_qk & (tk < m_i):
            r1q, r2q = tok_stats(tk)
            if const_expr(rope):
                c_rs = _rs(_addr(CSC), 0xFFFFFFFF)
                cs_ = fx.Float32(
                    bo.buffer_load(c_rs, pos * HD + pp, vec_width=1, dtype=T.f32)
                )
                sn = fx.Float32(
                    bo.buffer_load(
                        c_rs, pos * HD + HD // 2 + pp, vec_width=1, dtype=T.f32
                    )
                )
        if is_vo:
            r1v, r2v = tok_stats(vo_t)
        if is_poll:
            _c, failed = _wait_ctr(a_grp, tgt16, old_g + 1, failed, t0w, 1, H, bid_i, 1)
            fence_acquire_agent_avnone()
        lgkm0()
        wg_sync()  # B release barrier

        # ---- B epilogue tasks: q / k / v / o-gate -> QLL tagged words (+ the KV insert)
        def pq_sum(tt, colx):
            vl = []
            pi = colx // 2
            q8 = pi % 8
            pi = pi - q8 + (q8 % 2) * 4 + q8 // 2
            for kq in range_constexpr(KR):
                e = fx.Int64(((kq * MMAX + tt) * (N // 2) + pi) * 16)
                vl.append(av_load_b128_f32(p_a + e))
            out = []
            for i in range_constexpr(2):
                ps = fx.Float32(vl[0][i])
                qs = fx.Float32(vl[0][2 + i])
                for kq in range_constexpr(1, KR):
                    ps = ps + fx.Float32(vl[kq][i])
                    qs = qs + fx.Float32(vl[kq][2 + i])
                out.append((ps, qs))
            return out

        def blk_addr(sl):
            sl0 = fx.max(sl, fx.Int32(0))
            return sl0, _addr(KVC) + fx.Int64(sl0 >> LBS) * fx.Int64(kv_bstride)

        def tagged(w2):
            return (fx.Int64(tag) << fx.Int64(32)) | (
                fx.Int64(w2) & fx.Int64(0xFFFFFFFF)
            )

        if is_qk & (tk < m_i):
            sums = pq_sum(tk, colh)
            y0, y1 = [r2q * (ps + r1q * qs) for (ps, qs) in sums]
            ssq = butterfly(y0 * y0 + y1 * y1, (1, 2, 4, 8, 16))
            rn = hw_rsq(ssq * fx.Float32(1.0 / HD) + fx.Float32(pre_eps))
            n0_ = y0 * rn
            n1_ = y1 * rn
            if const_expr(rope):
                o0n = n0_ * cs_ - n1_ * sn
                o1n = n0_ * sn + n1_ * cs_
            else:
                o0n, o1n = n0_, n1_
            w2 = bf16_pair(o0n, o1n)
            st_i64(qll_a + fx.Int64((tk * QLLW + colh // 2) * 8), tagged(w2))
            slot_u = fx.Int32(rocdl.readfirstlane(T.i32, slot.ir_value()))
            slot0, blk_a = blk_addr(slot_u)
            isk = h >= NQH
            okk = isk & (slot_u >= 0)
            eidx = (((h - NQH) * BS + (slot0 & (BS - 1))) * (2 * HD) + 2 * pp) // 2
            w8 = _q8pair(w2, KINV)
            bo.buffer_store(
                w8 | (xshfl(w8, 1) << 16),
                _rs(blk_a, 2 * BS * 2 * HD),
                (okk & ((pp % 2) == 0)).select(eidx // 2, fx.Int32(OOB)),
            )
        if is_vo:
            sums = pq_sum(vo_t, vo_tile * TILE + 2 * vo_p)
            y0, y1 = [r2v * (ps + r1v * qs) for (ps, qs) in sums]
            w2 = bf16_pair(y0, y1)
            colv = vo_tile * TILE + 2 * vo_p
            if vo_t < m_i:
                st_i64(qll_a + fx.Int64((vo_t * QLLW + colv // 2) * 8), tagged(w2))
            vt = vo_tile - VT0
            okv = (vt < NKH * HD // TILE) & (vo_t < m_i) & (slot >= 0)
            slot0, blk_a = blk_addr(slot)
            w8v = _q8pair(w2, VINV)
            w8v = w8v | (xshfl(w8v, 1) << 16)
            if okv & ((vo_p % 2) == 0):
                cb8 = (
                    ((vt // 4) * BS + (slot0 & (BS - 1))) * (2 * HD)
                    + HD
                    + (vt % 4) * TILE
                    + 2 * vo_p
                )
                fx.ptr_store(w8v, _to_ptr_global(blk_a + fx.Int64(cb8), fx.Int32, 4))
        if const_expr(full):
            if const_expr(mrg8):
                if tid_i < 8:
                    fx.ptr_store(fx.Int32(0), nkv + tid_i)
        raw_bar()  # barrier T: the CTA's B task has issued all its loads

        def fmax(a, b):
            return (a > b).select(a, b)

        def k_rd(n, c, kbo):  # One K operand (opaque base + DS offset)
            assert kbo in (0, KBO)
            return fx.Vector(
                fx.ptr_load(
                    lds_at(_kb("kbs", kbo), 16 * n * KPW + 16 * c),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            ).bitcast(fx.BFloat16)
            return fx.Vector(
                fx.ptr_load(
                    kvl
                    + kbo
                    + ((wtl * 2) * 64 + 16 * n + r16) * KPW
                    + (32 * c + 8 * cg) // 2,
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            ).bitcast(fx.BFloat16)

        def k_reads(kbo):  # The 8 K operands of the wave's tile
            return [k_rd(n, c, kbo) for n in range(4) for c in range(2)]

        def tr16p(ptr):
            return fx.Vector(
                rocdl.ds_read_tr16_b64(T.vec(4, T.bf16), fx.to_llvm_ptr(ptr)).result,
                (4,),
                fx.BFloat16,
            )

        if const_expr(full):

            def _amax(a, b):  # V_max_f32 without operand canonicalization
                return fx.Float32(
                    llvm.inline_asm(
                        T.f32,
                        [fx.Float32(a).ir_value(), fx.Float32(b).ir_value()],
                        "v_max_f32 $0, $1, $2",
                        "=v,v,v",
                    )
                )

        def st_o(s, kvr, kbo, fast):  # The O waves' stores of step s (2 tiles)
            for t_i in range_constexpr(len(OT)):
                t_ = OT[t_i]
                kvc = fx.Vector.from_elements(
                    [
                        _dq8(kvr[8 * t_i + 4 * kd_ + i // 2], i % 2 == 1)
                        for kd_ in range(2)
                        for i in range(8)
                    ],
                    fx.Int32,
                )
                kgs = (ct0 + 2 * s + t_) * CT + lko
                isnew = (kgs >= ctx) & (kgs < seq_len)
                nrow = fx.min(fx.max(kgs - ctx, fx.Int32(0)), fx.Int32(MMAX - 1))
                for kind in range_constexpr(2):
                    if const_expr(fast):
                        words = [fx.Int32(kvc[8 * kind + i]) for i in range(8)]
                    else:
                        nb_ = nkv + nrow * 64 + 32 * kind + 8 * lcho
                        nw0 = fx.Vector(
                            fx.ptr_load(
                                nb_, result_type=fx.Vector.make_type(4, fx.Int32)
                            )
                        )
                        nw1 = fx.Vector(
                            fx.ptr_load(
                                nb_ + 4, result_type=fx.Vector.make_type(4, fx.Int32)
                            )
                        )
                        words = [
                            isnew.select(fx.Int32(nw0[i]), fx.Int32(kvc[8 * kind + i]))
                            for i in range(4)
                        ] + [
                            isnew.select(
                                fx.Int32(nw1[i]), fx.Int32(kvc[8 * kind + 4 + i])
                            )
                            for i in range(4)
                        ]
                    wq = hst["wos"][0 if kbo == 0 else 1]
                    fx.ptr_store(
                        fx.Vector.from_elements(words[:4], fx.Int32),
                        lds_at(wq, (t_ * 2 + kind) * 64 * KPW),
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements(words[4:], fx.Int32),
                        lds_at(wq, (t_ * 2 + kind) * 64 * KPW + 4),
                    )

        def hst_ofill():  # The O waves' store bases (opaque)
            wo_a = kvbase + (lko * KPW + 8 * lcho) * 4
            hst["wos"] = [_opq(wo_a), _opq(wo_a + KBO * 4)]

        def o_iter3(t, kvr, pgo, kbo, fast):  # loads t + 2 (page ids pgo), stores t,
            st_o(t, kvr, kbo, fast)
            rocdl.sched_barrier(0)
            kvn_ = ko_load(t + 2, pgo)
            pgn_ = o_pg(t + 3)
            raw_bar()
            return kvn_, pgn_[0], pgn_[-1]

        def compute(s, mm, ll, acc, qb, kbo=0, fast=False, kpre=None):
            tl_ = ct0 + 2 * s + wtl
            kb = tl_ * CT
            xs = []
            mx = fx.Float32(NEG)
            d0 = qpos - kb - 4 * cg
            for n in range_constexpr(4):
                sv_ = fx.Vector.filled(4, 0.0, fx.Float32)
                for c in range_constexpr(2):
                    if const_expr(full):
                        if const_expr(kpre is not None):  # Read right after the barrier
                            a = kpre[2 * n + c]  # ty: ignore[not-subscriptable]
                        else:
                            a = k_rd(n, c, kbo)
                    else:
                        a = kpre[2 * n + c]  # ty: ignore[not-subscriptable]
                    sv_ = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [a, qb[c], sv_, 0, 0, 0]
                        )
                    )
                for i in range_constexpr(4):
                    cc = 16 * n + i
                    if const_expr(swa):
                        ok = ((d0 - cc) >= 0) & ((d0 - cc) < WIN)
                    else:
                        ok = d0 >= cc
                    x = (
                        fx.Float32(sv_[i])
                        if fast
                        else ok.select(fx.Float32(sv_[i]), fx.Float32(NEG))
                    )
                    xs.append(x)
                    mx = hw_max(mx, x)
            if const_expr(full):
                hmx = _amax
            else:
                hmx = hw_max
            mx = xred(mx, 16, hmx)
            mx = xred(mx, 32, hmx)
            mj = hmx(mm, mx * QKS)
            mj = (mj > fx.Float32(NEG)).select(mj, fx.Float32(0.0))
            nmj = fx.Float32(0.0) - mj
            ps = [hw_exp2(fma(x, fx.Float32(QKS), nmj)) for x in xs]
            alpha = hw_exp2(mm - mj)
            psum = fx.Float32(0.0)
            for x in ps:
                psum = psum + x
            ll = ll * alpha + psum
            acc = [
                fx.Vector.from_elements(
                    [acc[j][i] * alpha for i in range(4)], fx.Float32
                )
                for j in range(4)
            ]
            for c in range_constexpr(2):
                pb = fx.Vector.from_elements(
                    [
                        bf16_pair(ps[(2 * c) * 4 + 0], ps[(2 * c) * 4 + 1]),
                        bf16_pair(ps[(2 * c) * 4 + 2], ps[(2 * c) * 4 + 3]),
                        bf16_pair(ps[(2 * c + 1) * 4 + 0], ps[(2 * c + 1) * 4 + 1]),
                        bf16_pair(ps[(2 * c + 1) * 4 + 2], ps[(2 * c + 1) * 4 + 3]),
                    ],
                    fx.Int32,
                ).bitcast(fx.BFloat16)
                for j in range_constexpr(4):
                    vq = _kb("vbs", kbo)
                    lo_ = tr16p(lds_at(vq, (32 * c * KP + 16 * j) // 2))
                    hi_ = tr16p(lds_at(vq, (32 * c * KP + 16 * j + 16 * KP) // 2))
                    a = lo_.shuffle(hi_, [0, 1, 2, 3, 4, 5, 6, 7])
                    acc[j] = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [a, pb, acc[j], 0, 0, 0]
                        )
                    )
            return mj, ll, acc

        def step(s, kvc, mm, ll, acc, qb, kvc2=None, kbo=0, fast=False, pgs=None):
            hst["cur"] = {}  # This step's 2nd-buffer bases
            pass
            raw_bar()
            kpre = None
            kpre = k_reads(kbo)
            kvn = fx.Vector.filled(NKVW, 0x38383838, fx.Int32)
            rocdl.sched_barrier(0)
            tile_u = fx.Int32(
                rocdl.readfirstlane(T.i32, fx.Int32(ct0 + 2 * s + wtl).ir_value())
            )
            m2, l2, a0_, a1_, a2_, a3_ = mm, ll, acc[0], acc[1], acc[2], acc[3]
            if tile_u < (ct1):  # wave-uniform
                m2, l2, ac2 = compute(s, mm, ll, acc, qb, kbo, fast, kpre)
                a0_, a1_, a2_, a3_ = ac2[0], ac2[1], ac2[2], ac2[3]
            return m2, l2, [a0_, a1_, a2_, a3_], kvc2, kvn
            return m2, l2, [a0_, a1_, a2_, a3_], kvn

        def health_rd():
            return fx.Int32(
                bo.buffer_load(
                    _rs(H, HLT_WORDS * 4),
                    fx.Int32(0),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )

        is_aw = wid_i < AW
        # ---- AR#1 state (uniform; no loads): peer bases, own base (health word = dword
        # 0), regions, owner of tile bid
        ar1s = fx.Int64(0)
        ar2s = fx.Int64(0)
        ar3s = fx.Int64(0)
        ar4s = fx.Int64(0)
        R_RS, R_AG = ar_regions(fx.Int32(off_rs), fx.Int32(off_ag))
        owner = bid_i // 32
        is_owner = owner == rk
        srcs = ibuf + O_SRC // 4
        c1s = fx.Int64(0)
        c2s = fx.Int64(0)
        c3s = fx.Int64(0)
        h_m = ra
        if const_expr(full):
            if const_expr(mrg8):
                mi_m = fx.Int32(
                    rocdl.readfirstlane(T.i32, fx.Int32(wid_i // 4).ir_value())
                )
                mw_m = fx.Int32(
                    rocdl.readfirstlane(T.i32, fx.Int32(wid_i % 4).ir_value())
                )
                t_m = rb + mi_m
                live = is_mrg & (t_m < m_i)
                live0 = live & (mw_m == 0)
            else:
                t_m = rb + fx.min(
                    wid_i, fx.Int32(IPC - 1)
                )  # IPC items (h, rb + w) on waves w < IPC
                live = is_mrg & (wid_i < IPC) & (t_m < m_i)
        else:
            t_m = rb + fx.min(
                wid_i, fx.Int32(IPC - 1)
            )  # IPC items (h, rb + w) on waves w < IPC
            live = is_mrg & (wid_i < IPC) & (t_m < m_i)
        kvh_m = h_m // QPK
        if is_aw:
            # ============================================================ A program
            # (waves 0..7)
            if is_att:
                # q of the 8 heads of kv head kvh (QLL tagged words, polled until this
                # launch's tag): each tile lane polls one of the two 32-wide d chunks
                # (4 words a lane) and the waves swap the chunks through LDS after
                # barrier Q (the two tile lanes need the same q: half the poll bytes)
                qtok = tok < m_i
                qrow = qll_a + fx.Int64(
                    (fx.min(tok, m_i - 1) * QLLW + head * (HD // 2) + 4 * cg) * 8
                )
                NQW = 4

                def ld_q():
                    return [
                        ld_tagged(qrow + fx.Int64((16 * wtl + e) * 8)) for e in range(4)
                    ]
                    return [
                        ld_tagged(qrow + fx.Int64((16 * c + e) * 8))
                        for c in range(2)
                        for e in range(4)
                    ]

                def q_pend(ws_):
                    bad = fx.Int32(0)
                    for w_ in ws_:
                        bad = bad | (w_tag(w_) != tag).select(fx.Int32(1), fx.Int32(0))
                    return qtok & (bad != 0)

                fq = health_rd()
                tq0 = memrealtime()
                lateq = fx.Int32(0)
                qw = ld_q()
                while q_pend(qw) & (lateq == 0) & (fq == 0):
                    rocdl.s_sleep(1)
                    if const_expr(full):
                        fq = _gw(fq, me)  # + global failure word
                    qw = ld_q()
                    lateq = (memrealtime() - tq0 > TIMEOUT_TICKS).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                if lateq != 0:
                    _record(H, bid_i, fx.Int32(0), tag, 5)
                z = fx.Int32(0)
                qv_ = [
                    fx.Vector.from_elements(
                        [qtok.select(fx.Int32(qw[4 * c + e]), z) for e in range(4)],
                        fx.Int32,
                    )
                    for c in range(NQW // 4)
                ]
                fx.ptr_store(qv_[0], qxl + ((qr * 2 + wtl) * 64 + lane_i) * 4)
                # new keys of kv head kvh (only the CTA whose key range holds them): QLL
                # -> NKV (LDS)
                has_new = (ct0 < ct1) & (ct1 * CT > ctx)
                if (wid_i == AO_WAVE) & has_new:
                    kw_ = qll_a + fx.Int64(
                        (QS // 2 + 64 * (lane_i // 32) + 32 * kvh + lane_i % 32) * 8
                    )

                    def ld_n():
                        return [
                            ld_tagged(
                                kw_
                                + fx.Int64(fx.min(fx.Int32(tt), m_i - 1) * (QLLW * 8))
                            )
                            for tt in range(MMAX)
                        ]

                    def n_pend(ws_):
                        bad = fx.Int32(0)
                        for tt in range_constexpr(MMAX):
                            bad = bad | ((m_i > tt) & (w_tag(ws_[tt]) != tag)).select(
                                fx.Int32(1), fx.Int32(0)
                            )
                        return bad != 0

                    nw = ld_n()
                    laten = fx.Int32(0)
                    while n_pend(nw) & (laten == 0) & (fq == 0):
                        rocdl.s_sleep(1)
                        if const_expr(full):
                            fq = _gw(fq, me)  # + global failure word
                        nw = ld_n()
                        laten = (memrealtime() - tq0 > TIMEOUT_TICKS).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    if laten != 0:
                        _record(H, bid_i, fx.Int32(1), tag, 5)
                    for tt in range_constexpr(MMAX):
                        inv_ = (lane_i < 32).select(fx.Float32(KINV), fx.Float32(VINV))
                        fx.ptr_store(
                            _dq8(_q8pair(fx.Int32(nw[tt]), inv_), False),
                            nkv + tt * 64 + lane_i,
                        )
                raw_bar()  # Q (q chunks + NKV in LDS)
                oth = fx.Vector(
                    fx.ptr_load(
                        qxl + ((qr * 2 + 1 - wtl) * 64 + lane_i) * 4,
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                )
                q0 = (wtl == 0).select(qv_[0], oth)
                q1 = (wtl == 0).select(oth, qv_[0])
                qb = [q0.bitcast(fx.BFloat16), q1.bitcast(fx.BFloat16)]
                hst_fill()  # loop invariants
                mm = fx.Float32(NEG)
                ll = fx.Float32(0.0)
                acc = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
                kvq = kvq0
                kvq2 = kvq1
                s = fx.Int32(0)
                pgs = fx.Int32(0)
                if const_expr(not swa):  # Interior steps (both tiles < ctx) first
                    s_int = fx.min(fx.max((ctx // CT - ct0) // 2, fx.Int32(0)), nst)
                    while (
                        s + 1 < s_int
                    ):  # pairs (the step count stays 2 x ceil(nst / 2))
                        mm, ll, acc, kva, kvb = step(
                            s, kvq, mm, ll, acc, qb, kvq2, 0, True
                        )
                        mm, ll, acc, kvq, kvq2 = step(
                            s + 1,
                            kva,
                            mm,
                            ll,
                            acc,
                            qb,
                            kvb,
                            KBO,
                            True,
                        )
                        s = s + 2
                while s < nst:  # (no register rotation at the back edge: a rotation
                    mm, ll, acc, kva, kvb = step(
                        s, kvq, mm, ll, acc, qb, kvq2
                    )  # waits for the loads)
                    mm, ll, acc, kvq, kvq2 = step(s + 1, kva, mm, ll, acc, qb, kvb, KBO)
                    s = s + 2
                lt = xred(ll, 16, lambda a, b: a + b)
                lt = xred(lt, 32, lambda a, b: a + b)
                mb = (qr * 64 + lane_i) * 18
                if wtl == 1:
                    fx.ptr_store(mm, mrg + mb)
                    fx.ptr_store(lt, mrg + mb + 1)
                    for j in range_constexpr(4):
                        for i in range_constexpr(4):
                            fx.ptr_store(acc[j][i], mrg + mb + 2 + 4 * j + i)
                raw_bar()  # B3 (tile-lane merge)
                tq = mrg + qr * (64 * 18)
                rowq = _addr(LLP) + fx.Int64(
                    ((kvh * CPG + jseg) * 64 + 16 * qr) * (LLW * 8)
                )
                seg_row = (kvh * CPG + jseg) * 64 + m_row
                if (wtl == 0) & (nst > 0):
                    m1 = fx.ptr_load(mrg + mb)
                    l1 = fx.ptr_load(mrg + mb + 1)
                    mx2 = fmax(mm, m1)
                    a0 = hw_exp2(mm - mx2)
                    a1 = hw_exp2(m1 - mx2)
                    lf = lt * a0 + l1 * a1
                    ovs = []
                    for j in range_constexpr(4):
                        ovs.append(
                            [
                                acc[j][i] * a0
                                + fx.ptr_load(mrg + mb + 2 + 4 * j + i) * a1
                                for i in range(4)
                            ]
                        )
                    for j in range_constexpr(4):
                        fx.ptr_store(
                            fx.Vector.from_elements(ovs[j], fx.Float32),
                            tq + r16 * 68 + 16 * j + 4 * cg,
                        )
                    if cg == 0:
                        rowa = _addr(LLP) + fx.Int64(seg_row * (LLW * 8))
                        st_tagged(rowa + fx.Int64(HD * 8), mx2, tag)
                        st_tagged(rowa + fx.Int64((HD + 1) * 8), lf, tag)
                raw_bar()  # transposed rows -> both tile lanes
                if nst > 0:
                    tvals = [
                        fx.ptr_load(tq + (8 * wtl + n) * 68 + lane_i) for n in range(8)
                    ]
                    rocdl.sched_barrier(0)
                    for n in range_constexpr(8):
                        st_tagged(
                            rowq + fx.Int64(((8 * wtl + n) * LLW + lane_i) * 8),
                            tvals[n],
                            tag,
                        )
                if const_expr(full):
                    if const_expr(mrg8):
                        if tid_i < 8:
                            fx.ptr_store(fx.Int32(0), nkv + tid_i)
                c_sync()  # B4 (partials issued)
            if is_mrg:
                if const_expr(full):
                    # o-gate word of item (t_m, h_m) (lane d), then the LL hop-1 merge
                    if const_expr(mrg8):
                        gp = fx.Int32(0)
                        if mw_m == 0:
                            gpa = qll_a + fx.Int64(
                                (
                                    fx.min(t_m, m_i - 1) * QLLW
                                    + OG0 // 2
                                    + (HD // 2) * h_m
                                    + lane_i // 2
                                )
                                * 8
                            )
                            fo = health_rd()
                            to0 = memrealtime()
                            gpw = ld_tagged(gpa)
                            lateo = fx.Int32(0)
                            while (
                                live0 & (w_tag(gpw) != tag) & (lateo == 0) & (fo == 0)
                            ):
                                rocdl.s_sleep(1)
                                fo = _gw(fo, me)  # + global failure word
                                gpw = ld_tagged(gpa)
                                lateo = (memrealtime() - to0 > TIMEOUT_TICKS).select(
                                    fx.Int32(1), fx.Int32(0)
                                )
                            if lateo != 0:
                                _record(H, bid_i, fx.Int32(0), tag, 6)
                            gp = fx.Int32(gpw)
                    else:
                        gpa = qll_a + fx.Int64(
                            (
                                fx.min(t_m, m_i - 1) * QLLW
                                + OG0 // 2
                                + (HD // 2) * h_m
                                + lane_i // 2
                            )
                            * 8
                        )
                        fo = health_rd()
                        to0 = memrealtime()
                        gpw = ld_tagged(gpa)
                        lateo = fx.Int32(0)
                        while live & (w_tag(gpw) != tag) & (lateo == 0) & (fo == 0):
                            rocdl.s_sleep(1)
                            fo = _gw(fo, me)  # + global failure word
                            gpw = ld_tagged(gpa)
                            lateo = (memrealtime() - to0 > TIMEOUT_TICKS).select(
                                fx.Int32(1), fx.Int32(0)
                            )
                        if lateo != 0:
                            _record(H, bid_i, fx.Int32(0), tag, 6)
                        gp = fx.Int32(gpw)
                else:
                    # o-gate word of item (t_m, h_m) (lane d), then the LL hop-1 merge
                    gpa = qll_a + fx.Int64(
                        (
                            fx.min(t_m, m_i - 1) * QLLW
                            + OG0 // 2
                            + (HD // 2) * h_m
                            + lane_i // 2
                        )
                        * 8
                    )
                    fo = health_rd()
                    to0 = memrealtime()
                    gpw = ld_tagged(gpa)
                    lateo = fx.Int32(0)
                    while live & (w_tag(gpw) != tag) & (lateo == 0) & (fo == 0):
                        rocdl.s_sleep(1)
                        gpw = ld_tagged(gpa)
                        lateo = (memrealtime() - to0 > TIMEOUT_TICKS).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    if lateo != 0:
                        _record(H, bid_i, fx.Int32(0), tag, 6)
                    gp = fx.Int32(gpw)
                if live:
                    row = t_m * QPK + h_m % QPK
                    p0_ = fx.Float32(0.0)
                    p1_ = fx.Float32(0.0)
                    p2_ = fx.Float32(0.0)
                    p3_ = fx.Float32(0.0)
                    Ls = fx.Float32(0.0)
                    late = fx.Int32(0)
                    if nseg <= CPG0:  # <= 16 segments
                        if const_expr(full):
                            if (mw_m == 0) if const_expr(mrg8) else True:
                                srs = [
                                    _addr(LLP)
                                    + fx.Int64(
                                        ((kvh_m * CPG + k) * 64 + row) * (LLW * 8)
                                    )
                                    for k in range(CPG0)
                                ]
                                oks = [nseg > k for k in range(CPG0)]
                                failedm = health_rd()
                                tl0 = memrealtime()

                                def ld_ok(k, word):
                                    return ld_tagged(
                                        oks[k].select(srs[k], srs[0])
                                        + fx.Int64(word * 8)
                                    )

                                sk = fx.min(lane_i, fx.Int32(CPG0 - 1))
                                okl = (lane_i < nseg) & (lane_i < CPG0)
                                srl = _addr(LLP) + fx.Int64(
                                    (
                                        (kvh_m * CPG + okl.select(sk, fx.Int32(0))) * 64
                                        + row
                                    )
                                    * (LLW * 8)
                                )
                                hm = ld_tagged(srl + fx.Int64(HD * 8))
                                late = fx.Int32(0)
                                while (
                                    okl
                                    & (w_tag(hm) != tag)
                                    & (late == 0)
                                    & (failedm == 0)
                                ):
                                    rocdl.s_sleep(1)
                                    failedm = _gw(failedm, me)  # + global failure word
                                    hm = ld_tagged(srl + fx.Int64(HD * 8))
                                    late = (memrealtime() - tl0 > TIMEOUT_TICKS).select(
                                        fx.Int32(1), fx.Int32(0)
                                    )

                                def load_ol():
                                    out = [ld_ok(k, lane_i) for k in range(CPG0)]
                                    out.append(ld_tagged(srl + fx.Int64((HD + 1) * 8)))
                                    return out

                                def pend2(ws_):
                                    bad = fx.Int32(0)
                                    for k in range_constexpr(CPG0):
                                        bad = bad | (
                                            oks[k] & (w_tag(ws_[k]) != tag)
                                        ).select(fx.Int32(1), fx.Int32(0))
                                    bad = bad | (
                                        okl & (w_tag(ws_[CPG0]) != tag)
                                    ).select(fx.Int32(1), fx.Int32(0))
                                    return bad

                                wv = load_ol()
                                while (pend2(wv) != 0) & (late == 0) & (failedm == 0):
                                    rocdl.s_sleep(1)
                                    failedm = _gw(failedm, me)  # + global failure word
                                    wv = load_ol()
                                    late = (memrealtime() - tl0 > TIMEOUT_TICKS).select(
                                        fx.Int32(1), fx.Int32(0)
                                    )
                                mval = w_val(hm)
                                lval = w_val(wv[CPG0])
                                if late != 0:
                                    _record(H, bid_i, fx.Int32(0), tag, 7)
                                mv = okl.select(mval, fx.Float32(NEG))
                                Mx = mv
                                for off_ in (32, 16, 8, 4, 2, 1):
                                    Mx = fmax(Mx, xshfl(Mx, off_))
                                wk = okl.select(hw_exp2(mval - Mx), fx.Float32(0.0))
                                Ls = okl.select(
                                    wk * lval, fx.Float32(0.0)
                                )  # mask the product
                                for off_ in (32, 16, 8, 4, 2, 1):
                                    Ls = Ls + xshfl(Ls, off_)
                                wks = [readlane(wk, k) for k in range(CPG0)]
                                parts = [fx.Float32(0.0) for _ in range(4)]
                                for k in range_constexpr(CPG0):
                                    parts[k % 4] = parts[k % 4] + wks[k] * w_val(wv[k])
                                p0_, p1_, p2_, p3_ = (
                                    parts[0],
                                    parts[1],
                                    parts[2],
                                    parts[3],
                                )
                        else:
                            srs = [
                                _addr(LLP)
                                + fx.Int64(((kvh_m * CPG + k) * 64 + row) * (LLW * 8))
                                for k in range(CPG0)
                            ]
                            oks = [nseg > k for k in range(CPG0)]
                            failedm = health_rd()
                            tl0 = memrealtime()

                            def ld_ok(k, word):
                                return ld_tagged(
                                    oks[k].select(srs[k], srs[0]) + fx.Int64(word * 8)
                                )

                            sk = fx.min(lane_i, fx.Int32(CPG0 - 1))
                            okl = (lane_i < nseg) & (lane_i < CPG0)
                            srl = _addr(LLP) + fx.Int64(
                                ((kvh_m * CPG + okl.select(sk, fx.Int32(0))) * 64 + row)
                                * (LLW * 8)
                            )
                            hm = ld_tagged(srl + fx.Int64(HD * 8))
                            late = fx.Int32(0)
                            while (
                                okl & (w_tag(hm) != tag) & (late == 0) & (failedm == 0)
                            ):
                                rocdl.s_sleep(1)
                                hm = ld_tagged(srl + fx.Int64(HD * 8))
                                late = (memrealtime() - tl0 > TIMEOUT_TICKS).select(
                                    fx.Int32(1), fx.Int32(0)
                                )

                            def load_ol():
                                out = [ld_ok(k, lane_i) for k in range(CPG0)]
                                out.append(ld_tagged(srl + fx.Int64((HD + 1) * 8)))
                                return out

                            def pend2(ws_):
                                bad = fx.Int32(0)
                                for k in range_constexpr(CPG0):
                                    bad = bad | (
                                        oks[k] & (w_tag(ws_[k]) != tag)
                                    ).select(fx.Int32(1), fx.Int32(0))
                                bad = bad | (okl & (w_tag(ws_[CPG0]) != tag)).select(
                                    fx.Int32(1), fx.Int32(0)
                                )
                                return bad

                            wv = load_ol()
                            while (pend2(wv) != 0) & (late == 0) & (failedm == 0):
                                rocdl.s_sleep(1)
                                wv = load_ol()
                                late = (memrealtime() - tl0 > TIMEOUT_TICKS).select(
                                    fx.Int32(1), fx.Int32(0)
                                )
                            mval = w_val(hm)
                            lval = w_val(wv[CPG0])
                            if late != 0:
                                _record(H, bid_i, fx.Int32(0), tag, 7)
                            mv = okl.select(mval, fx.Float32(NEG))
                            Mx = mv
                            for off_ in (32, 16, 8, 4, 2, 1):
                                Mx = fmax(Mx, xshfl(Mx, off_))
                            wk = okl.select(hw_exp2(mval - Mx), fx.Float32(0.0))
                            Ls = okl.select(
                                wk * lval, fx.Float32(0.0)
                            )  # mask the product
                            for off_ in (32, 16, 8, 4, 2, 1):
                                Ls = Ls + xshfl(Ls, off_)
                            wks = [readlane(wk, k) for k in range(CPG0)]
                            parts = [fx.Float32(0.0) for _ in range(4)]
                            for k in range_constexpr(CPG0):
                                parts[k % 4] = parts[k % 4] + wks[k] * w_val(wv[k])
                            p0_, p1_, p2_, p3_ = parts[0], parts[1], parts[2], parts[3]
                    else:
                        failedm = health_rd()
                        tl0 = memrealtime()
                        # M / l of segment q * 64 + lane; data in chunks of 16
                        # segments (registers as CPG 16)
                        NSL = (CPG + 63) // 64
                        okls, srls = [], []
                        for q_ in range_constexpr(NSL):
                            sg_ = lane_i + 64 * q_
                            okq = (sg_ < nseg) & (sg_ < CPG)
                            okls.append(okq)
                            srls.append(
                                _addr(LLP)
                                + fx.Int64(
                                    (
                                        (kvh_m * CPG + okq.select(sg_, fx.Int32(0)))
                                        * 64
                                        + row
                                    )
                                    * (LLW * 8)
                                )
                            )

                        def load_ml():
                            return [
                                ld_tagged(srls[q_] + fx.Int64(HD * 8))
                                for q_ in range(NSL)
                            ] + [
                                ld_tagged(srls[q_] + fx.Int64((HD + 1) * 8))
                                for q_ in range(NSL)
                            ]

                        def pend_ml(v_):
                            bad = fx.Int32(0)
                            for q_ in range_constexpr(2 * NSL):
                                bad = bad | (
                                    okls[q_ % NSL] & (w_tag(v_[q_]) != tag)
                                ).select(fx.Int32(1), fx.Int32(0))
                            return bad

                        ml = load_ml()
                        late = fx.Int32(0)
                        while (pend_ml(ml) != 0) & (late == 0) & (failedm == 0):
                            rocdl.s_sleep(1)
                            if const_expr(full):
                                failedm = _gw(failedm, me)  # + global failure word
                            ml = load_ml()
                            late = (memrealtime() - tl0 > TIMEOUT_TICKS).select(
                                fx.Int32(1), fx.Int32(0)
                            )
                        mvs = [
                            okls[q_].select(w_val(ml[q_]), fx.Float32(NEG))
                            for q_ in range(NSL)
                        ]
                        Mx = mvs[0]
                        for q_ in range_constexpr(1, NSL):
                            Mx = fmax(Mx, mvs[q_])
                        for off_ in (32, 16, 8, 4, 2, 1):
                            Mx = fmax(Mx, xshfl(Mx, off_))
                        wkq = [
                            okls[q_].select(
                                hw_exp2(w_val(ml[q_]) - Mx), fx.Float32(0.0)
                            )
                            for q_ in range(NSL)
                        ]
                        Ls = okls[0].select(
                            wkq[0] * w_val(ml[NSL]), fx.Float32(0.0)
                        )  # mask the product
                        for q_ in range_constexpr(1, NSL):
                            Ls = Ls + okls[q_].select(
                                wkq[q_] * w_val(ml[NSL + q_]), fx.Float32(0.0)
                            )
                        for off_ in (32, 16, 8, 4, 2, 1):
                            Ls = Ls + xshfl(Ls, off_)
                        if const_expr(full):
                            if const_expr(mrg8):
                                # mrg8: 4 A-waves per merge item (mw_m = 0..3) handle 2
                                # chunks each (interleaved: mw_m, 4+mw_m)
                                for c_step in range_constexpr(2):
                                    s_c = 16 * (4 * c_step + mw_m)
                                    if nseg > s_c:
                                        sr0 = _addr(LLP) + fx.Int64(
                                            ((kvh_m * CPG + s_c) * 64 + row) * (LLW * 8)
                                        )
                                        srs = [
                                            sr0 + fx.Int64(j_ * 64 * LLW * 8)
                                            for j_ in range(16)
                                        ]
                                        oks = [nseg > (s_c + j_) for j_ in range(16)]

                                        def ld_c8(j_):
                                            return ld_tagged(
                                                oks[j_].select(srs[j_], sr0)
                                                + fx.Int64(lane_i * 8)
                                            )

                                        def pend_c8(ws_):
                                            bad = fx.Int32(0)
                                            for j_ in range_constexpr(16):
                                                bad = bad | (
                                                    oks[j_] & (w_tag(ws_[j_]) != tag)
                                                ).select(fx.Int32(1), fx.Int32(0))
                                            return bad

                                        wv = [ld_c8(j_) for j_ in range(16)]
                                        while (
                                            (pend_c8(wv) != 0)
                                            & (late == 0)
                                            & (failedm == 0)
                                        ):
                                            rocdl.s_sleep(1)
                                            failedm = _gw(
                                                failedm, me
                                            )  # + global failure word
                                            wv = [ld_c8(j_) for j_ in range(16)]
                                            late = (
                                                memrealtime() - tl0 > TIMEOUT_TICKS
                                            ).select(fx.Int32(1), fx.Int32(0))
                                        pl_ = [p0_, p1_, p2_, p3_]
                                        for j_ in range_constexpr(16):
                                            wk_k = readlane(wkq[c_step], 16 * mw_m + j_)
                                            pl_[j_ % 4] = pl_[j_ % 4] + oks[j_].select(
                                                wk_k * w_val(wv[j_]), fx.Float32(0.0)
                                            )
                                        p0_, p1_, p2_, p3_ = (
                                            pl_[0],
                                            pl_[1],
                                            pl_[2],
                                            pl_[3],
                                        )
                                if late != 0:
                                    _record(H, bid_i, fx.Int32(0), tag, 7)
                                if mw_m != 0:
                                    fx.ptr_store(
                                        fx.Vector.from_elements(
                                            [p0_, p1_, p2_, p3_], fx.Float32
                                        ),
                                        mrg + ((mi_m * 4 + mw_m) * 64 + lane_i) * 4,
                                    )
                                    AMP.rel_wg()
                                    if lane_i == 0:
                                        AMP.lds_st(nkv + mi_m * 4 + mw_m, fx.Int32(1))
                                else:
                                    while (
                                        (
                                            (AMP.lds_ld(nkv + mi_m * 4 + 1) == 0)
                                            | (AMP.lds_ld(nkv + mi_m * 4 + 2) == 0)
                                            | (AMP.lds_ld(nkv + mi_m * 4 + 3) == 0)
                                        )
                                        & (late == 0)
                                        & (failedm == 0)
                                    ):
                                        rocdl.s_sleep(1)
                                        failedm = _gw(
                                            failedm, me
                                        )  # + global failure word
                                        late = (
                                            memrealtime() - tl0 > TIMEOUT_TICKS
                                        ).select(fx.Int32(1), fx.Int32(0))
                                    AMP.acq_wg()
                                    for w_ in range_constexpr(1, 4):
                                        pv_ = fx.Vector(
                                            fx.ptr_load(
                                                mrg
                                                + ((mi_m * 4 + w_) * 64 + lane_i) * 4,
                                                result_type=fx.Vector.make_type(
                                                    4, fx.Float32
                                                ),
                                            )
                                        )
                                        p0_ = p0_ + fx.Float32(pv_[0])
                                        p1_ = p1_ + fx.Float32(pv_[1])
                                        p2_ = p2_ + fx.Float32(pv_[2])
                                        p3_ = p3_ + fx.Float32(pv_[3])
                            else:
                                for c_ in range_constexpr(CPG // 16):
                                    if (
                                        nseg > 16 * c_
                                    ):  # uniform: chunk c_ holds an active segment
                                        ks_ = list(range(16 * c_, 16 * c_ + 16))
                                        srs = [
                                            _addr(LLP)
                                            + fx.Int64(
                                                ((kvh_m * CPG + k) * 64 + row)
                                                * (LLW * 8)
                                            )
                                            for k in ks_
                                        ]
                                        oks = [nseg > k for k in ks_]

                                        def ld_c(j_):
                                            return ld_tagged(
                                                oks[j_].select(srs[j_], srs[0])
                                                + fx.Int64(lane_i * 8)
                                            )

                                        def pend_c(ws_):
                                            bad = fx.Int32(0)
                                            for j_ in range_constexpr(16):
                                                bad = bad | (
                                                    oks[j_] & (w_tag(ws_[j_]) != tag)
                                                ).select(fx.Int32(1), fx.Int32(0))
                                            return bad

                                        wv = [ld_c(j_) for j_ in range(16)]
                                        while (
                                            (pend_c(wv) != 0)
                                            & (late == 0)
                                            & (failedm == 0)
                                        ):
                                            rocdl.s_sleep(1)
                                            failedm = _gw(
                                                failedm, me
                                            )  # + global failure word
                                            wv = [ld_c(j_) for j_ in range(16)]
                                            late = (
                                                memrealtime() - tl0 > TIMEOUT_TICKS
                                            ).select(fx.Int32(1), fx.Int32(0))
                                        pl_ = [p0_, p1_, p2_, p3_]
                                        for j_ in range_constexpr(16):
                                            k = ks_[j_]
                                            wk_k = readlane(wkq[k // 64], k % 64)
                                            pl_[k % 4] = pl_[k % 4] + oks[j_].select(
                                                wk_k * w_val(wv[j_]), fx.Float32(0.0)
                                            )
                                        p0_ = pl_[0]
                                        p1_ = pl_[1]
                                        p2_ = pl_[2]
                                        p3_ = pl_[3]
                                if late != 0:
                                    _record(H, bid_i, fx.Int32(0), tag, 7)
                        else:
                            for c_ in range_constexpr(CPG // 16):
                                if (
                                    nseg > 16 * c_
                                ):  # uniform: chunk c_ holds an active segment
                                    ks_ = list(range(16 * c_, 16 * c_ + 16))
                                    srs = [
                                        _addr(LLP)
                                        + fx.Int64(
                                            ((kvh_m * CPG + k) * 64 + row) * (LLW * 8)
                                        )
                                        for k in ks_
                                    ]
                                    oks = [nseg > k for k in ks_]

                                    def ld_c(j_):
                                        return ld_tagged(
                                            oks[j_].select(srs[j_], srs[0])
                                            + fx.Int64(lane_i * 8)
                                        )

                                    def pend_c(ws_):
                                        bad = fx.Int32(0)
                                        for j_ in range_constexpr(16):
                                            bad = bad | (
                                                oks[j_] & (w_tag(ws_[j_]) != tag)
                                            ).select(fx.Int32(1), fx.Int32(0))
                                        return bad

                                    wv = [ld_c(j_) for j_ in range(16)]
                                    while (
                                        (pend_c(wv) != 0) & (late == 0) & (failedm == 0)
                                    ):
                                        rocdl.s_sleep(1)
                                        wv = [ld_c(j_) for j_ in range(16)]
                                        late = (
                                            memrealtime() - tl0 > TIMEOUT_TICKS
                                        ).select(fx.Int32(1), fx.Int32(0))
                                    pl_ = [p0_, p1_, p2_, p3_]
                                    for j_ in range_constexpr(16):
                                        k = ks_[j_]
                                        wk_k = readlane(wkq[k // 64], k % 64)
                                        pl_[k % 4] = pl_[k % 4] + oks[j_].select(
                                            wk_k * w_val(wv[j_]), fx.Float32(0.0)
                                        )
                                    p0_ = pl_[0]
                                    p1_ = pl_[1]
                                    p2_ = pl_[2]
                                    p3_ = pl_[3]
                            if late != 0:
                                _record(H, bid_i, fx.Int32(0), tag, 7)
                    if const_expr(full):
                        if (mw_m == 0) if const_expr(mrg8) else True:
                            parts = [p0_, p1_, p2_, p3_]
                            Ad = (parts[0] + parts[1]) + (parts[2] + parts[3])
                            od = Ad * hw_rcp(
                                (Ls > fx.Float32(0.0)).select(Ls, fx.Float32(1.0))
                            )
                            if const_expr(_f32(vscale) != 1.0):  # Aiter's v_descale
                                od = od * fx.Float32(_f32(vscale))
                            ss_ = od * od
                            for off_ in (32, 16, 8, 4, 2, 1):
                                ss_ = ss_ + xshfl(ss_, off_)
                            rstd = hw_rsq(
                                ss_ * fx.Float32(1.0 / HD) + fx.Float32(1e-05)
                            )
                            gfv = ((lane_i % 2) == 0).select(
                                (gp << 16).bitcast(fx.Float32),
                                (gp & fx.Int32(-65536)).bitcast(fx.Float32),
                            )
                            yd = (
                                od
                                * rstd
                                * hw_rcp(
                                    fx.Float32(1.0) + hw_exp2(gfv * fx.Float32(-LOG2E))
                                )
                            )
                            hb = fx.Int32(bf16_pair(yd, yd)) & fx.Int32(0xFFFF)
                            p2 = hb | (xshfl(hb, 1) << 16)
                            p4 = (fx.Int64(xshfl(p2, 2)) << fx.Int64(32)) | (
                                fx.Int64(p2) & fx.Int64(0xFFFFFFFF)
                            )
                            if (lane_i % 4) == 0:
                                st_i64(
                                    _addr(AO2)
                                    + fx.Int64(
                                        ((par * MMAX + t_m) * QS + h_m * HD + lane_i)
                                        * 2
                                    ),
                                    p4,
                                )
                    else:
                        parts = [p0_, p1_, p2_, p3_]
                        Ad = (parts[0] + parts[1]) + (parts[2] + parts[3])
                        od = Ad * hw_rcp(
                            (Ls > fx.Float32(0.0)).select(Ls, fx.Float32(1.0))
                        )
                        ss_ = od * od
                        for off_ in (32, 16, 8, 4, 2, 1):
                            ss_ = ss_ + xshfl(ss_, off_)
                        rstd = hw_rsq(ss_ * fx.Float32(1.0 / HD) + fx.Float32(1e-05))
                        gfv = ((lane_i % 2) == 0).select(
                            (gp << 16).bitcast(fx.Float32),
                            (gp & fx.Int32(-65536)).bitcast(fx.Float32),
                        )
                        yd = (
                            od
                            * rstd
                            * hw_rcp(
                                fx.Float32(1.0) + hw_exp2(gfv * fx.Float32(-LOG2E))
                            )
                        )
                        hb = fx.Int32(bf16_pair(yd, yd)) & fx.Int32(0xFFFF)
                        p2 = hb | (xshfl(hb, 1) << 16)
                        p4 = (fx.Int64(xshfl(p2, 2)) << fx.Int64(32)) | (
                            fx.Int64(p2) & fx.Int64(0xFFFFFFFF)
                        )
                        if (lane_i % 4) == 0:
                            st_i64(
                                _addr(AO2)
                                + fx.Int64(
                                    ((par * MMAX + t_m) * QS + h_m * HD + lane_i) * 2
                                ),
                                p4,
                            )
                if const_expr(full):
                    if ((mw_m == 0) if const_expr(mrg8) else (wid_i < IPC)) & (
                        (lane_i % 4) == 0
                    ):  # reset the other parity (every item, every launch)
                        st_i64(
                            _addr(AO2)
                            + fx.Int64(
                                (((1 - par) * MMAX + t_m) * QS + h_m * HD + lane_i) * 2
                            ),
                            fx.Int64(SENT),
                        )
                else:
                    if (wid_i < IPC) & (
                        (lane_i % 4) == 0
                    ):  # reset the other parity (every item, every launch)
                        st_i64(
                            _addr(AO2)
                            + fx.Int64(
                                (((1 - par) * MMAX + t_m) * QS + h_m * HD + lane_i) * 2
                            ),
                            fx.Int64(SENT),
                        )
            raw_bar()  # O2
            if tid_i == 0:
                bo.buffer_store(lc + 1, _rs(_addr(LC), GRID * 4), bid_i)
        else:
            # ============================================================ O program
            # (waves 8..11)
            if is_att:  # mirror: (Q), 2 a step, B3, (w8), B4
                raw_bar()
                s2_ = fx.Int32(0)
                hst_ofill()
                ra_ = kvo0
                rb_ = kvo1
                pga_ = o_pg(fx.Int32(2))
                p0_ = pga_[0]
                p1_ = pga_[-1]
                if const_expr(not swa):
                    s_io = fx.min(fx.max((ctx // CT - ct0) // 2, fx.Int32(0)), nst)
                    while s2_ + 1 < s_io:
                        rc_, q0_, q1_ = o_iter3(s2_, ra_, [p0_, p1_], 0, True)
                        rd_, p0_, p1_ = o_iter3(s2_ + 1, rb_, [q0_, q1_], KBO, True)
                        ra_ = rc_
                        rb_ = rd_
                        s2_ = s2_ + 2
                while s2_ < nst:
                    rc_, q0_, q1_ = o_iter3(s2_, ra_, [p0_, p1_], 0, False)
                    rd_, p0_, p1_ = o_iter3(s2_ + 1, rb_, [q0_, q1_], KBO, False)
                    ra_ = rc_
                    rb_ = rd_
                    s2_ = s2_ + 2
                raw_bar()
                raw_bar()
                raw_bar()
            wf = [wo_load(rt, ks) for rt in range(2) for ks in range(8)]
            tokok = r16 < m_i
            af = []
            rowb = _addr(AO2) + fx.Int64((par * MMAX * QS + ow * 256 + 4 * lane_i) * 2)

            def ld_a():
                return [
                    ld_tagged(rowb + fx.Int64((fx.min(fx.Int32(tt), m_i - 1) * QS) * 2))
                    for tt in range(MMAX)
                ]

            def a_pend(ws_):
                bad = fx.Int32(0)
                for tt in range_constexpr(MMAX):
                    bad = bad | ((m_i > tt) & (ws_[tt] == fx.Int64(SENT))).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                return bad

            fl3 = health_rd()
            g0 = CD.ld1(
                me, 0, CD.CM_SYS
            )  # global word (a peer failed, or sticky): no push. Lands during hop 2
            late3 = fx.Int32(0)
            tl3 = memrealtime()
            # hint phase: one load a lane (token row 0 = 512 B a wave, 2 KB a CTA a
            # round instead of 16 KB) until it is valid
            hw0 = ld_tagged(rowb)
            while (hw0 == fx.Int64(SENT)) & (late3 == 0) & (fl3 == 0):
                rocdl.s_sleep(1)
                if const_expr(full):
                    fl3 = _gw(fl3, me)  # + global failure word
                hw0 = ld_tagged(rowb)
                late3 = (memrealtime() - tl3 > TIMEOUT_TICKS).select(
                    fx.Int32(1), fx.Int32(0)
                )
            aw_ = ld_a()
            while (a_pend(aw_) != 0) & (late3 == 0) & (fl3 == 0):
                rocdl.s_sleep(1)
                if const_expr(full):
                    fl3 = _gw(fl3, me)  # + global failure word
                aw_ = ld_a()
                late3 = (memrealtime() - tl3 > TIMEOUT_TICKS).select(
                    fx.Int32(1), fx.Int32(0)
                )
            if late3 != 0:
                _record(H, bid_i, fx.Int32(0), tag, 8)
            lf2 = health_rd()  # re-read after hop 2 (its latency sits before the push)
            tb = kvl + ow * 1024  # 4 KB of the K/V tile area
            for tt in range_constexpr(MMAX):
                w_ = aw_[tt]
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Int32(w_), fx.Int32(w_ >> fx.Int64(32))], fx.Int32
                    ),
                    tb + tt * 128 + 2 * lane_i,
                )
            z = fx.Int32(0)
            for ks in range_constexpr(8):
                v = fx.Vector(
                    fx.ptr_load(
                        tb
                        + fx.min(r16, fx.Int32(MMAX - 1)) * 128
                        + (32 * ks + 8 * cg) // 2,
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                )
                af.append(
                    fx.Vector.from_elements(
                        [tokok.select(fx.Int32(v[i]), z) for i in range(4)], fx.Int32
                    ).bitcast(fx.BFloat16)
                )
            for rt in range_constexpr(2):
                accw = fx.Vector.filled(4, 0.0, fx.Float32)
                for ks in range_constexpr(8):
                    accw = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32),
                            [
                                wf[rt * 8 + ks].bitcast(fx.BFloat16),
                                af[ks],
                                accw,
                                0,
                                0,
                                0,
                            ],
                        )
                    )
                fx.ptr_store(accw, red + ((ow * 2 + rt) * 64 + lane_i) * 4)
            raw_bar()  # O2 (K partials in LDS)
            if ow < 2:
                tot = None
                for w2_ in range_constexpr(OW):
                    v2 = fx.Vector(
                        fx.ptr_load(
                            red + ((w2_ * 2 + ow) * 64 + lane_i) * 4,
                            result_type=fx.Vector.make_type(4, fx.Float32),
                        )
                    )
                    vs = [fx.Float32(v2[i]) for i in range(4)]
                    tot = vs if tot is None else [tot[i] + vs[i] for i in range(4)]
                yw = fx.Vector.from_elements(
                    [bf16_pair(tot[0], tot[1]), bf16_pair(tot[2], tot[3])],  # ty: ignore[not-subscriptable]
                    fx.Int32,
                )
                w0 = fx.Int32(yw[0])
                w1 = fx.Int32(yw[1])
                xa = CD.canon(
                    fx.Vector.from_elements(
                        [w0, w1, xshfl(w0, 16), xshfl(w1, 16)], fx.Int32
                    )
                )
                aok = ((cg % 2) == 0) & (r16 < MMAX)
                ja = r16 * 4 + 2 * ow + cg // 2
                good = (lf2 == 0) & (late3 == 0) & (g0 == 0)
                CD.push(
                    CD.sel(pl, owner),
                    R_RS,
                    par,
                    rk,
                    (bid_i % 32) * 32 + ja,
                    xa,
                    aok & (owner != rk) & good,
                )
                if is_owner & aok:
                    fx.ptr_store(xa, srcs + (rk * 32 + ja) * 4)
                # this rank's B / C part failed: broadcast code 11 (peers stop at
                # once instead of reducing garbage)
                bad = (ow == 0) & ((lf2 != 0) | (late3 != 0))
                CD.fail_record(
                    bad.select(fx.Int32(1), fx.Int32(0)),
                    pl,
                    me,
                    rk,
                    bid_i,
                    wid_i,
                    lane_i,
                    AR_LOC,
                    fx.Int32(0),
                    fx.Int32(0),
                )

        # =============================================================== AR#1: owner reduce / all-gather poll
        def ar_wait(region, keys, atoms, oks, failed0, code):
            n_ = len(atoms)

            def load_all():
                vs = [
                    CD.ld4(me, region.slot(par, keys[i], atoms[i]), oks[i], CD.CM_SYS)
                    for i in range(n_)
                ]
                return fx.Vector.from_elements(
                    [v[e] for v in vs for e in range(4)], fx.Int32
                )

            cat, late_, f2_ = CD.poll(load_all, me, failed0, 1)
            CD.fail_record(
                late_, pl, me, rk, bid_i, wid_i, lane_i, code, keys[0], atoms[0]
            )
            return [
                fx.Vector.from_elements([cat[4 * i + e] for e in range(4)], fx.Int32)
                for i in range(n_)
            ], f2_

        ja2 = tid_i % 32
        sa = tid_i // 32  # owner: source / destination rank (waves 0..3)
        tok_a = ja2 // 4
        yidx = (tok_a * HID + bid_i * ROWS + 8 * (ja2 % 4)) // 2
        y_a = _addr(Y)
        if is_owner:
            lfo = fx.Int32(0)
            if wid_i < 4:
                lfo = health_rd() | CD.ld1(
                    me, 0, CD.CM_SYS
                )  # local B / C or global word set: exit at once
                got, _fo = ar_wait(
                    R_RS, [sa], [(bid_i % 32) * 32 + ja2], [sa != rk], lfo, AR_RS
                )
                if sa != rk:
                    fx.ptr_store(got[0], srcs + (sa * 32 + ja2) * 4)
            raw_bar()  # R: the 8 sources of the tile in LDS (own from O waves)
            if wid_i < 4:
                racc = None
                for src_ in range_constexpr(8):
                    fsrc = CD.bf16x8_to_f32(
                        fx.Vector(
                            fx.ptr_load(
                                srcs + (src_ * 32 + ja2) * 4,
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                        )
                    )
                    racc = (
                        fsrc if racc is None else [racc[i] + fsrc[i] for i in range(8)]
                    )
                ysum = CD.f32x8_to_bf16(racc)
                CD.push(
                    CD.sel(pl, sa),
                    R_AG,
                    par,
                    bid_i,
                    ja2,
                    ysum,
                    (sa != rk) & (lfo == 0),
                )
                CD.st4(y_a, yidx, ysum, (sa == rk) & (tok_a < m_i))
        else:
            if wid_i == 0:
                lfa = health_rd() | CD.ld1(me, 0, CD.CM_SYS)
                got2, _fa = ar_wait(R_AG, [bid_i], [ja2], [lane_i < 32], lfa, AR_AG)
                CD.st4(y_a, yidx, got2[0], (lane_i < 32) & (tok_a < m_i))

    if full:

        @flyc.kernel(known_block_size=[THR, 1, 1])
        def kernel(
            DESC: fx.Pointer,
            m: fx.Int32,
            kv_bstride: fx.Int32,
            rank: fx.Int32,
            off_rs: fx.Int32,
            off_ag: fx.Int32,
            off_frs: fx.Int32,
            off_fst: fx.Int32,
            off_fag: fx.Int32,
        ):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            drs = _rs(_addr_raw(DESC), 70 * 8)
            ps = [_DSlot(drs, i) for i in range(70)]
            _kernel_body(
                *ps[:30],
                m,
                kv_bstride,
                *ps[30:38],
                rank,
                off_rs,
                off_ag,
                *ps[38:41],
                off_frs,
                off_fst,
                off_fag,
                *ps[41:70],
                lds.buf.ptr,
            )

        @flyc.jit
        def launch(
            DESC: fx.Pointer,
            m: fx.Int32,
            kv_bstride: fx.Int32,
            rank: fx.Int32,
            off_rs: fx.Int32,
            off_ag: fx.Int32,
            off_frs: fx.Int32,
            off_fst: fx.Int32,
            off_fag: fx.Int32,
            stream: fx.Stream,
        ):
            kernel(
                DESC, m, kv_bstride, rank, off_rs, off_ag, off_frs, off_fst, off_fag
            ).launch(grid=(GRID, 1, 1), block=(THR, 1, 1), stream=stream)
    else:

        @flyc.kernel(known_block_size=[THR, 1, 1])
        def kernel(
            W: fx.Pointer,
            S: fx.Pointer,
            BR: fx.Pointer,
            AL: fx.Pointer,
            BE: fx.Pointer,
            PW: fx.Pointer,
            GW: fx.Pointer,
            PQ: fx.Pointer,
            STT: fx.Pointer,
            SOUT: fx.Pointer,
            KVC: fx.Pointer,
            SLOT: fx.Pointer,
            POS: fx.Pointer,
            CSC: fx.Pointer,
            CNT: fx.Pointer,
            HLT: fx.Pointer,
            DBG: fx.Pointer,
            BT: fx.Pointer,
            SEQ: fx.Pointer,
            WO: fx.Pointer,
            Y: fx.Pointer,
            LC: fx.Pointer,
            LLP: fx.Pointer,
            AO2: fx.Pointer,
            ROLE: fx.Pointer,
            QLL: fx.Pointer,
            QKVD: fx.Pointer,
            WU: fx.Pointer,
            OD: fx.Pointer,
            STD: fx.Pointer,
            m: fx.Int32,
            kv_bstride: fx.Int32,
            P0: fx.Int64,
            P1: fx.Int64,
            P2: fx.Int64,
            P3: fx.Int64,
            P4: fx.Int64,
            P5: fx.Int64,
            P6: fx.Int64,
            P7: fx.Int64,
            rank: fx.Int32,
            off_rs: fx.Int32,
            off_ag: fx.Int32,
            INP: fx.Pointer,
            WPN: fx.Pointer,
            TWF: fx.Pointer,
            off_frs: fx.Int32,
            off_fst: fx.Int32,
            off_fag: fx.Int32,
            A_Y: fx.Pointer,
            A_S: fx.Pointer,
            A_AL: fx.Pointer,
            A_BE: fx.Pointer,
            A_PW: fx.Pointer,
            A_WP: fx.Pointer,
            A_WR: fx.Pointer,
            A_EW: fx.Pointer,
            A_EB: fx.Pointer,
            A_SOUT: fx.Pointer,
            A_P64: fx.Pointer,
            A_IDS: fx.Pointer,
            A_TW: fx.Pointer,
            A_STW: fx.Pointer,
            A_PWB: fx.Pointer,
            A_TB: fx.Pointer,
            A_HLT: fx.Pointer,
            A_DBG: fx.Pointer,
            A_W13: fx.Pointer,
            A_S13: fx.Pointer,
            A_W2: fx.Pointer,
            A_S2: fx.Pointer,
            A_OUT: fx.Pointer,
            A_H: fx.Pointer,
            A_IDT: fx.Pointer,
            A_AMX: fx.Pointer,
            A_XQ: fx.Pointer,
            A_XS: fx.Pointer,
            A_OVR: fx.Pointer,
        ):
            lds = fx.SharedAllocator().allocate(Lds).peek()
            _kernel_body(
                W,
                S,
                BR,
                AL,
                BE,
                PW,
                GW,
                PQ,
                STT,
                SOUT,
                KVC,
                SLOT,
                POS,
                CSC,
                CNT,
                HLT,
                DBG,
                BT,
                SEQ,
                WO,
                Y,
                LC,
                LLP,
                AO2,
                ROLE,
                QLL,
                QKVD,
                WU,
                OD,
                STD,
                m,
                kv_bstride,
                P0,
                P1,
                P2,
                P3,
                P4,
                P5,
                P6,
                P7,
                rank,
                off_rs,
                off_ag,
                INP,
                WPN,
                TWF,
                off_frs,
                off_fst,
                off_fag,
                A_Y,
                A_S,
                A_AL,
                A_BE,
                A_PW,
                A_WP,
                A_WR,
                A_EW,
                A_EB,
                A_SOUT,
                A_P64,
                A_IDS,
                A_TW,
                A_STW,
                A_PWB,
                A_TB,
                A_HLT,
                A_DBG,
                A_W13,
                A_S13,
                A_W2,
                A_S2,
                A_OUT,
                A_H,
                A_IDT,
                A_AMX,
                A_XQ,
                A_XS,
                A_OVR,
                lds.buf.ptr,
            )

        @flyc.jit
        def launch(
            W: fx.Pointer,
            S: fx.Pointer,
            BR: fx.Pointer,
            AL: fx.Pointer,
            BE: fx.Pointer,
            PW: fx.Pointer,
            GW: fx.Pointer,
            PQ: fx.Pointer,
            STT: fx.Pointer,
            SOUT: fx.Pointer,
            KVC: fx.Pointer,
            SLOT: fx.Pointer,
            POS: fx.Pointer,
            CSC: fx.Pointer,
            CNT: fx.Pointer,
            HLT: fx.Pointer,
            DBG: fx.Pointer,
            BT: fx.Pointer,
            SEQ: fx.Pointer,
            WO: fx.Pointer,
            Y: fx.Pointer,
            LC: fx.Pointer,
            LLP: fx.Pointer,
            AO2: fx.Pointer,
            ROLE: fx.Pointer,
            QLL: fx.Pointer,
            QKVD: fx.Pointer,
            WU: fx.Pointer,
            OD: fx.Pointer,
            STD: fx.Pointer,
            m: fx.Int32,
            kv_bstride: fx.Int32,
            P0: fx.Int64,
            P1: fx.Int64,
            P2: fx.Int64,
            P3: fx.Int64,
            P4: fx.Int64,
            P5: fx.Int64,
            P6: fx.Int64,
            P7: fx.Int64,
            rank: fx.Int32,
            off_rs: fx.Int32,
            off_ag: fx.Int32,
            INP: fx.Pointer,
            WPN: fx.Pointer,
            TWF: fx.Pointer,
            off_frs: fx.Int32,
            off_fst: fx.Int32,
            off_fag: fx.Int32,
            A_Y: fx.Pointer,
            A_S: fx.Pointer,
            A_AL: fx.Pointer,
            A_BE: fx.Pointer,
            A_PW: fx.Pointer,
            A_WP: fx.Pointer,
            A_WR: fx.Pointer,
            A_EW: fx.Pointer,
            A_EB: fx.Pointer,
            A_SOUT: fx.Pointer,
            A_P64: fx.Pointer,
            A_IDS: fx.Pointer,
            A_TW: fx.Pointer,
            A_STW: fx.Pointer,
            A_PWB: fx.Pointer,
            A_TB: fx.Pointer,
            A_HLT: fx.Pointer,
            A_DBG: fx.Pointer,
            A_W13: fx.Pointer,
            A_S13: fx.Pointer,
            A_W2: fx.Pointer,
            A_S2: fx.Pointer,
            A_OUT: fx.Pointer,
            A_H: fx.Pointer,
            A_IDT: fx.Pointer,
            A_AMX: fx.Pointer,
            A_XQ: fx.Pointer,
            A_XS: fx.Pointer,
            A_OVR: fx.Pointer,
            stream: fx.Stream,
        ):
            kernel(
                W,
                S,
                BR,
                AL,
                BE,
                PW,
                GW,
                PQ,
                STT,
                SOUT,
                KVC,
                SLOT,
                POS,
                CSC,
                CNT,
                HLT,
                DBG,
                BT,
                SEQ,
                WO,
                Y,
                LC,
                LLP,
                AO2,
                ROLE,
                QLL,
                QKVD,
                WU,
                OD,
                STD,
                m,
                kv_bstride,
                P0,
                P1,
                P2,
                P3,
                P4,
                P5,
                P6,
                P7,
                rank,
                off_rs,
                off_ag,
                INP,
                WPN,
                TWF,
                off_frs,
                off_fst,
                off_fag,
                A_Y,
                A_S,
                A_AL,
                A_BE,
                A_PW,
                A_WP,
                A_WR,
                A_EW,
                A_EB,
                A_SOUT,
                A_P64,
                A_IDS,
                A_TW,
                A_STW,
                A_PWB,
                A_TB,
                A_HLT,
                A_DBG,
                A_W13,
                A_S13,
                A_W2,
                A_S2,
                A_OUT,
                A_H,
                A_IDT,
                A_AMX,
                A_XQ,
                A_XS,
                A_OVR,
            ).launch(grid=(GRID, 1, 1), block=(THR, 1, 1), stream=stream)

    return launch


REC_END_BYTES = (
    CD.HLT_REC0 + GRID * 16 * 8
) * 4  # end of the fail-record range read by global_health


def global_health(pws):
    """(global health word, [records]) of the own peer buffer; record = (code, 1, key, atom, CTA, wave, time, rank)."""
    import ctypes

    import torch

    h = torch.zeros(REC_END_BYTES // 4, dtype=torch.int32)
    pws.lib.cudaMemcpy(
        ctypes.c_void_p(h.data_ptr()),
        ctypes.c_void_p(pws.ptrs[pws.rank]),
        REC_END_BYTES,
    )
    r = h[CD.HLT_REC0 :].view(-1, 8)
    idx = torch.nonzero(r[:, 0]).flatten().tolist()
    return int(h[0]), [r[i].tolist() for i in idx]


class LayerWorkspace:
    """The buffers of one build (never shared by two builds or two streams), its
    AR#1 (RS 256 KB, AG 256 KB), AR#2 (RS 1 MB, stats 256 KB, AG 128 KB) and
    branch all-gather inbox regions in the rank's peer buffer, and the phase F
    output OD [8, 4096] bf16. Counters and LC start at epoch 0."""

    def __init__(self, dev, pws):
        import torch

        f32, i32 = torch.float32, torch.int32
        nan = float("nan")
        self.PQ = torch.full((KR, MMAX, N // 2, 4), nan, dtype=f32, device=dev)
        self.STT = torch.full((KR * MMAX * 4,), nan, dtype=f32, device=dev)
        self.cnt_lines = torch.zeros(NCNT, LINE, dtype=i32, device=dev)
        self.STD = torch.full((64 * 4 * 64 * 4,), nan, dtype=f32, device=dev)
        self.hlt = torch.zeros(HLT_WORDS, dtype=i32, device=dev)
        self.dbg = torch.zeros(GRID * NW * DBG_PTS, dtype=i32, device=dev)
        self.lc = torch.zeros(GRID, dtype=i32, device=dev)
        self.LLP = torch.full((LLP_BYTES // 4,), nan, dtype=f32, device=dev)
        self.AO2 = torch.full((2, MMAX, QS // 4), SENT, dtype=torch.int64, device=dev)
        self.QLL = torch.full((MMAX, QLLW * 2), nan, dtype=f32, device=dev)
        self.role = torch.tensor(role_table(), dtype=i32, device=dev)
        self.qkvd = torch.zeros(MMAX, N, dtype=torch.bfloat16, device=dev)
        self.dummy = torch.zeros(64, dtype=f32, device=dev)
        props = torch.cuda.get_device_properties(dev)
        assert props.multi_processor_count >= GRID, (
            "needs 256 co-resident CTAs",
            props.multi_processor_count,
        )
        self.pws = pws
        n_rs, n_ag = ar_region_dwords()
        self.off_rs = pws.alloc_dwords(n_rs)
        self.off_ag = pws.alloc_dwords(n_ag)
        self.OD = torch.full((MMAX, KD), nan, dtype=torch.bfloat16, device=dev)
        a, b, c = f_region_dwords()
        self.off_frs = pws.alloc_dwords(a)
        self.off_fst = pws.alloc_dwords(b)
        self.off_fag = pws.alloc_dwords(c)
        off_bag = pws.alloc_dwords(CD.Region.dwords(BAG_KEYS, BAG_NA))
        assert off_bag == self.off_ag + bag_delta()

    def peer_args(self):
        return list(self.pws.ptrs) + [self.pws.rank, self.off_rs, self.off_ag]

    def health(self):
        h = self.hlt.cpu()
        recs = [
            h[8 + 8 * b : 16 + 8 * b].tolist() for b in range(GRID) if h[8 + 8 * b] != 0
        ]
        return int(h[0]), recs


class FullWorkspace(LayerWorkspace):
    """LayerWorkspace + the P1 table (right after the branch all-gather inbox),
    the phase A + MoE workspace (sharing LC) and its outputs consumed in the
    launch: stream' s1 [8, 8192] fp32, p1 [8, 4096], ids / tw [8, 8] and the
    route rows mo [64, 4096] (F's input)."""

    def __init__(self, dev, pws):
        import torch

        super().__init__(dev, pws)
        self.off_p1 = pws.alloc_dwords(P1_DWORDS)
        assert self.off_p1 == self.off_frs + p1_delta()
        self.am = AMP.AMoEWorkspace(dev)
        self.am.IDT = torch.zeros(2 * 64, dtype=torch.int64, device=dev)
        self.am.a.lc = self.lc
        self.am.lc = self.lc
        self.am.m.lc = self.lc
        self.s1 = torch.full((MMAX, K), float("nan"), dtype=torch.float32, device=dev)
        self.p1 = torch.empty(MMAX, KD, dtype=torch.bfloat16, device=dev)
        self.ids = torch.empty(MMAX, 8, dtype=torch.int32, device=dev)
        self.tw = torch.empty(MMAX, 8, dtype=torch.float32, device=dev)
        self.mo = torch.full((64, KD), float("nan"), dtype=torch.bfloat16, device=dev)
        self._desc_cache = {}
        self._desc_pool = torch.empty((512, 70), dtype=torch.int64, device=dev)
        self._desc_next = 0
        self._desc_stream = torch.cuda.Stream(dev)
        self._hip = None
        # The 8 peer bases as i64 in counter line C_PT (scalar loads of the MoE pushes)
        pt = torch.tensor(list(pws.ptrs), dtype=torch.int64).view(torch.int32)
        self.cnt_lines[C_PT, :16].copy_(pt.to(self.cnt_lines.device))

    def get_desc(self, ptrs_70):
        """Cached 70-element int64 device descriptor table (CUDA-graph capture safe, zero graph-replay overhead)."""
        import ctypes

        import torch

        key = tuple(ptrs_70)
        t = self._desc_cache.get(key)
        if t is not None:
            return t
        idx = self._desc_next
        assert idx < self._desc_pool.shape[0], f"desc pool exhausted ({idx})"
        self._desc_next = idx + 1
        slot = self._desc_pool[idx]
        if torch.cuda.is_current_stream_capturing():
            if self._hip is None:
                hip = ctypes.CDLL("libamdhip64.so")
                hip.hipThreadExchangeStreamCaptureMode.argtypes = [
                    ctypes.POINTER(ctypes.c_int)
                ]
                hip.hipThreadExchangeStreamCaptureMode.restype = ctypes.c_int
                hip.hipMemcpyAsync.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                hip.hipMemcpyAsync.restype = ctypes.c_int
                hip.hipStreamSynchronize.argtypes = [ctypes.c_void_p]
                hip.hipStreamSynchronize.restype = ctypes.c_int
                self._hip = hip
            hip = self._hip
            m = ctypes.c_int(2)  # hipStreamCaptureModeRelaxed
            assert hip.hipThreadExchangeStreamCaptureMode(ctypes.byref(m)) == 0
            try:
                arr = (ctypes.c_int64 * 70)(*key)
                st = ctypes.c_void_p(self._desc_stream.cuda_stream)
                assert (
                    hip.hipMemcpyAsync(
                        ctypes.c_void_p(slot.data_ptr()), arr, 70 * 8, 1, st
                    )
                    == 0
                )
                assert hip.hipStreamSynchronize(st) == 0
            finally:
                assert hip.hipThreadExchangeStreamCaptureMode(ctypes.byref(m)) == 0
        else:
            slot.copy_(torch.tensor(key, dtype=torch.int64, device=self.lc.device))
        self._desc_cache[key] = slot
        return slot

    def ahealth(self):
        return self.am.health()


def run_layer(
    o_r,
    wpn,
    tw,
    stream_t,
    Wu_r,
    branch,
    alpha,
    beta,
    post_w,
    pre_w,
    Wg,
    s_out,
    kv,
    slots,
    pos,
    csc,
    bt,
    seq_lens,
    Wo,
    y,
    ws,
    swa,
    scale,
    post_eps,
    pre_eps,
    kscale,
    vscale,
    drank,
    compile_only=False,
):
    """One launch (or compile only): o_r [8, 8, 4096] bf16 = this rank's MoE
    partial rows, wpn = post_expert_norm weight [4096] bf16, tw [8, 8] fp32
    routing weights, Wu_r = this rank's repacked unpooler rows [1024, 4096],
    branch [8, 8192] bf16 = the output of D (written here, read by B).
    ws = LayerWorkspace."""
    import torch

    m = stream_t.shape[0]
    bs = kv.shape[2]
    assert (
        Wu_r.shape == (1024, KD) and branch.shape == (m, NDN) and branch.is_contiguous()
    )
    assert (
        1 <= m <= MMAX
        and Wg.shape == (N, K)
        and stream_t.dtype == torch.float32
        and s_out.shape == (m, K)
    )
    assert (
        kv.dtype in (torch.uint8, torch.float8_e4m3fn)
        and kv.shape[1:] == (NKH, bs, 2 * HD)
        and kv.stride()[1:] == (bs * 2 * HD, 2 * HD, 1)
    )
    assert (
        slots.dtype == torch.int64
        and pos.dtype == torch.int64
        and bt.dtype == torch.int32
    )
    assert (
        Wo.shape == (HID, QS)
        and Wo.is_contiguous()
        and y.shape == (m, HID)
        and y.is_contiguous()
    )
    assert compile_only or drank == ws.pws.rank
    assert (
        o_r.shape == (MMAX, 8, KD)
        and o_r.dtype == torch.bfloat16
        and o_r.is_contiguous()
    )
    assert (
        wpn.shape == (KD,)
        and tw.shape == (MMAX, 8)
        and tw.dtype == torch.float32
        and tw.is_contiguous()
    )
    exe = compile_layer(
        bs=bs,
        swa=bool(swa),
        rope=csc is not None,
        scale=float(scale),
        post_eps=float(post_eps),
        pre_eps=float(pre_eps),
        drank=drank,
        kscale=kscale,
        vscale=vscale,
    )
    args = (
        ptr_arg(Wg),
        ptr_arg(stream_t),
        ptr_arg(branch),
        ptr_arg(alpha),
        ptr_arg(beta),
        ptr_arg(post_w),
        ptr_arg(pre_w),
        ptr_arg(ws.PQ),
        ptr_arg(ws.STT),
        ptr_arg(s_out),
        ptr_arg(kv),
        ptr_arg(slots),
        ptr_arg(pos),
        ptr_arg(csc if csc is not None else ws.dummy),
        ptr_arg(ws.cnt_lines),
        ptr_arg(ws.hlt),
        ptr_arg(ws.dbg),
        ptr_arg(bt),
        ptr_arg(seq_lens),
        ptr_arg(Wo),
        ptr_arg(y),
        ptr_arg(ws.lc),
        ptr_arg(ws.LLP),
        ptr_arg(ws.AO2),
        ptr_arg(ws.role),
        ptr_arg(ws.QLL),
        ptr_arg(ws.qkvd),
        ptr_arg(Wu_r),
        ptr_arg(ws.OD),
        ptr_arg(ws.STD),
        int(m),
        int(kv.stride(0)),
        *ws.peer_args(),
        ptr_arg(o_r),
        ptr_arg(wpn),
        ptr_arg(tw),
        ws.off_frs,
        ws.off_fst,
        ws.off_fag,
        *([ptr_arg(ws.dummy)] * 29),
        fx.Stream(torch.cuda.current_stream()),
    )
    if compile_only:
        exe._compile_only(*args)
        return
    _run_compiled(exe, *args)


def run_full(
    y,
    stream_t,
    aw,
    Wp,
    Wr,
    wexp,
    route_scale,
    Wu_r,
    wpn,
    alpha,
    beta,
    post_w,
    pre_w,
    Wg,
    s_out,
    kv,
    slots,
    pos,
    csc,
    bt,
    seq_lens,
    Wo,
    y_out,
    branch,
    ws,
    swa,
    scale,
    post_eps,
    pre_eps,
    kscale,
    vscale,
    drank,
    compile_only=False,
):
    """ONE launch for the whole layer: y [8, 8192] bf16 (AR#1 output of the previous layer), stream_t [8, 8192]
    fp32 (residual) -> A -> MoE -> F -> D -> B -> C -> AR#1 -> y_out [8, 8192] (all-reduced), s_out (stream after B),
    KV insert. aw = the phase A weights, Wp = the repacked pooler, Wr = router fp32, wexp = the rank's experts
    (vLLM layout), wpn = post_expert_norm weight. ws = FullWorkspace."""
    import torch

    m = stream_t.shape[0]
    assert m == MMAX and y.shape == (MMAX, K) and y_out.shape == (MMAX, K)
    assert compile_only or ws.off_p1 is not None
    assert kv.dtype in (torch.uint8, torch.float8_e4m3fn)
    am = ws.am
    exe = compile_layer(
        bs=kv.shape[2],
        swa=bool(swa),
        rope=csc is not None,
        scale=float(scale),
        post_eps=float(post_eps),
        pre_eps=float(pre_eps),
        drank=drank,
        route_scale=float(route_scale),
        kscale=kscale,
        vscale=vscale,
        full=True,
    )
    p_args = ws.peer_args()  # P0..P7, rank, off_rs, off_ag
    ptrs_70 = [
        Wg.data_ptr(),
        ws.s1.data_ptr(),
        branch.data_ptr(),
        alpha.data_ptr(),
        beta.data_ptr(),
        post_w.data_ptr(),
        pre_w.data_ptr(),
        ws.PQ.data_ptr(),
        ws.STT.data_ptr(),
        s_out.data_ptr(),
        kv.data_ptr(),
        slots.data_ptr(),
        pos.data_ptr(),
        (csc if csc is not None else ws.dummy).data_ptr(),
        ws.cnt_lines.data_ptr(),
        ws.hlt.data_ptr(),
        ws.dbg.data_ptr(),
        bt.data_ptr(),
        seq_lens.data_ptr(),
        Wo.data_ptr(),
        y_out.data_ptr(),
        ws.lc.data_ptr(),
        ws.LLP.data_ptr(),
        ws.AO2.data_ptr(),
        ws.role.data_ptr(),
        ws.QLL.data_ptr(),
        ws.qkvd.data_ptr(),
        Wu_r.data_ptr(),
        ws.OD.data_ptr(),
        ws.STD.data_ptr(),
        *[int(x) for x in p_args[:8]],
        ws.mo.data_ptr(),
        wpn.data_ptr(),
        ws.tw.data_ptr(),
        y.data_ptr(),
        stream_t.data_ptr(),
        aw["a_attn"].data_ptr(),
        aw["b_attn"].data_ptr(),
        aw["pre_ffn_w"].data_ptr(),
        Wp.data_ptr(),
        Wr.data_ptr(),
        aw["pre_exp_w"].data_ptr(),
        aw["ebias"].data_ptr(),
        ws.s1.data_ptr(),
        ws.p1.data_ptr(),
        ws.ids.data_ptr(),
        ws.tw.data_ptr(),
        am.a.STW.data_ptr(),
        am.a.PWB.data_ptr(),
        am.a.TB.data_ptr(),
        am.hlt.data_ptr(),
        am.dbg.data_ptr(),
        wexp["w13"].data_ptr(),
        wexp["s13"].data_ptr(),
        wexp["w2"].data_ptr(),
        wexp["s2"].data_ptr(),
        ws.mo.data_ptr(),
        am.m.H.data_ptr(),
        am.IDT.data_ptr(),
        am.AMX.data_ptr(),
        am.XQ.data_ptr(),
        am.XS.data_ptr(),
        am.IDT.data_ptr(),
    ]
    args = (
        ptr_arg(ws.get_desc(ptrs_70)),
        int(m),
        int(kv.stride(0)),
        int(p_args[8]),
        int(p_args[9]),
        int(p_args[10]),
        int(ws.off_frs),
        int(ws.off_fst),
        int(ws.off_fag),
        fx.Stream(torch.cuda.current_stream()),
    )
    if compile_only:
        exe._compile_only(*args)
        return
    _run_compiled(exe, *args)
