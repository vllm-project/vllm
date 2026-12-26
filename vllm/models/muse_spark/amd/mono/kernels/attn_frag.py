# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: B002, E501, E741, SIM102, SIM108

# Vendored from AMD's Muse Spark FlyDSL monokernel kernels (mk/attn_frag.py):
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""The verify attention of one Muse Spark layer as a fragment of the persistent kernels: K3
and HA run it at their head (attn = "swa" / "full"), so the layer's attention and its decoder
work are one launch.

Shapes (a TP8 rank): 16 q heads, 2 kv heads (QPK = 8), head dim 64, 8 query tokens a request,
NR requests (K3 S8: 1, S16: 2; HA S32: 4). K / V bf16 (or e4m3, below) in the layer's vLLM LBHNC cache
`[block][2][16][K 64 | V 64]` (block 16); the page table is the layer group's block_table
(int32 `[NR][stride]`); seq_used = vLLM's seq_lens (int32 [NR], keys incl. the 8 new ones).
q [8 NR, 16, 64] bf16 (row stride 1024, without the QK scale); out attn_o [8 NR, 1024] bf16.
SWA: vLLM's window (2047, 0), keys qpos - key < 2048, and only keys in the window are read
(vLLM frees the blocks before it: their block-table entries are stale).

Split: group = (request, kv head), CPG CTAs a group; every split covers all 64 rows (8 tokens x
8 heads) of its kv head and writes (m, l, unnormalized o) for them (fp32, device scope) + one
tagged flag a CTA; with `tagged` the partials carry the tag themselves (below).

SWA: CTA j of a group takes tiles [lo_t + j tps, +tps) of 64 keys (tps = ceil(n_t / CPG) at run
time). 8 waves = 4 row quarters (16 rows) x 2 tile lanes; a step = 2 tiles. K / V tiles: global
-> VGPR (PD steps ahead; one 64-bit block base a wave, a wave loads the 16 keys of one block) ->
LDS. S^T = K Q^T (16x16x32 bf16 MFMA, a lane holds one q row), online softmax (exp2 domain; masks
on tiles a row does not fully see only), O^T = V^T P^T (P^T lane-local by a key permutation inside
the 32-key k block; V^T from LDS with ds_read_b64_tr_b16). The 2 tile lanes merge in LDS.

Full: the group's keys in units of 32 (two blocks), split into contiguous runs over all the
group's waves (balanced to one unit), so a wave never waits for the others inside its run. A
wave holds its run's block ids one pair a lane, loads K straight into the MFMA A operand (channel
16 g + 8 c + e <-> k slot 8 g + e of chunk c, q staged in LDS alike) and V into its own LDS slice,
read back transposed. The reference max of a row moves only when the row's max passes it by
more than RESCALE_LOG2 (one wave-uniform branch a unit), so acc / l are rarely rescaled. The 8
waves merge in LDS in a fixed order.

Full at NR = 2 with `bal` (requests of unequal length): instead of CPG CTAs a group, the 128 CTAs
of a kv head are split between the two requests in proportion to their 32-key units, each request
on a contiguous CTA range (a CTA never holds keys of two requests). Every CTA computes the split
from seq_lens; two requests whose 32-key unit counts differ by at most 1/128 of their sum take
the fixed split's code.

Merge: item = (group, row) -> one output row of 64 d. NR = 1: CTA 2i (merge_top: CTA
BLOCKS - NI + i) merges item i with 512 threads (32 segment lanes x 16 d-quads); NR >= 2:
NR / 2 items a CTA. Poll the group's flags, load the partials, merge (max trick; a split
without keys for the row has m = -inf) per thread, over lanes and over waves, out = o / l ->
bf16 (gate_eps, K3: then x rms(x) sigmoid(g) per head) -> attn_o and the same rows as tagged
pairs (P_AO), which the consumer (K3 stage O, HA ng) polls directly.

`tagged` (SWA, NR = 1): each 4 d of a partial row are two 16 B units, (o0, o1, o2, tag) and (o3, m, l,
tag), in two planes `[seg][row][d quad]` of the scratch (P_T). A merge thread polls the two units
it needs, so the split has no store drain and no flag, and the merge no second round trip after the
flag. It needs a 16 B aligned dwordx4 store to be seen whole or not at all by a dwordx4 load. The
ISA does not promise that for more than 8 B; it is how gfx950 behaves as far as we could observe.

Descriptor (int64 words, device memory; vllm_desc): 0 q, 1 the KV cache base, 2 its block stride
in elements (a value), 3 block table, 4 seq_lens, 5 attn_o (out), 6 part (scratch of
part_bytes()), 7 block-table row stride (elements, low half) and the next SWA layer that reads the
same block table and seq_lens (high half; -1 = none), 8 real requests (requests >= it are graph
padding: no split, zero output rows, their flags still set), 9 the softmax scale x log2(e) as
fp32 bits, 10 / 11 the layer's K / V scale (fp32 [1]). A fragment's descriptor is row `layer` of a
table of TABLE_ROWS rows, followed by the geometry records (table_words()).

Geometry records (`rec`, SWA): a split CTA needs seq_len, then its page ids, before it can issue a
K / V load: two dependent round trips a layer for values that are the same in every SWA layer of
a KV cache group. So each split CTA writes what it used into the record of the group's next SWA
layer, and that layer's CTA of the same index loads its record together with the descriptor. The
epoch alone says whether a record counts: it belongs to one table, whose rows name writer and
reader with the same block table and seq_lens, and each forward has its own epoch. Without a
record of this forward (the group's first SWA layer) the CTA takes the two round trips. Records
serve the split only: the merge reads seq_lens.

kv_fp8: the cache holds e4m3 (`[block][2][16][K 64 | V 64]` bytes). A lane loads its 16 K and 16 V
channels as 2 dwordx4 and widens them to bf16 (exact) before the MFMAs / LDS; the K scale
multiplies the softmax scale and the V scale the merged output, so the MFMAs are the bf16 ones.
"""

from functools import partial
from types import SimpleNamespace

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.kernels_common import LOG2E
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T, as_ir_value

from .dev import (
    BLOCKS,
    CM_DEV,
    CM_NT,
    OOB_BOUND,
    OOB_DW,
    THREADS,
    WAVES,
    ballot,
    bf16_pair,
    butterfly,
    fresh,
    hw_exp2,
    ld_i32,
    ld_i32_if,
    ld_vec,
    ld_vec_if,
    mb_poll,
    mb_put,
    mb_put2,
    mfma_bf16,
    o_apply,
    o_ss,
    permlane_swap,
    readlane,
    rsrc,
    spin_bounded,
    st_if,
    traced,
    uniform,
    xred,
    xshfl,
)

HKV, QPK, HD, BS, TILE, NQ = 2, 8, 64, 16, 64, 8
RESCALE_LOG2 = 8.0  # softmax reference-max slack (log2 units)
NH = HKV * QPK
WIN_SWA = 2048  # vLLM's window (2047, 0) -> keys qpos - key < 2048
KP = 72  # LDS row stride of a K / V tile (bf16)
KPW = KP // 2
NEG = float("-inf")
PGMAX = 512  # page ids a CTA staged in one round (128 tiles)
# keys a request the page staging covers (max_position_embeddings)
VLLM_MAX_KEYS = 1 << 20
REGION_IDS = {"aseg": 40}
DESC_WORDS = 12
TABLE_ROWS = 64
SWA_CPG = 17  # split CTAs a group at most (SWA): 2 tiles a CTA, 34 tiles at most in the window
# geometry record of (layer, request, split CTA of a group), dwords: 0 epoch, 1 seq_len,
# 8-15 the page ids of the CTA's 2 tiles (wave w uses id w)
REC_NR = 2  # requests at most
REC_DW = 16
REC_BYTES = TABLE_ROWS * REC_NR * SWA_CPG * REC_DW * 4

# parts of the scratch buffer (bytes); the segment count is always BLOCKS (G x CPG <= 256)
P_O = 0  # partial o, fp32 [seg][row][64]
P_ML = BLOCKS * 64 * HD * 4  # (m, l) [seg][row]
P_SF = P_ML + BLOCKS * 64 * 2 * 4  # one tagged flag a segment
P_IF = BLOCKS * 64 * (HD + 4) * 8  # one tagged flag an output row
P_AO = P_IF + 16 * 128 * 8  # attn_o as tagged pairs [row][512 words]
# tagged partials: 2 planes [seg][row][16 d quads] of 16 B units
P_T = P_AO + 128 * 512 * 8
T_SEGS = HKV * SWA_CPG  # split CTAs of one request
T_PLANE = T_SEGS * 64 * 16  # units a plane
P_END = P_T + 2 * T_PLANE * 16
assert P_SF + BLOCKS * 8 <= P_IF


def part_bytes():
    return P_END


def table_words():
    """int64 words of a descriptor table: its rows, then the geometry records (zeroed when made)."""
    return TABLE_ROWS * DESC_WORDS + REC_BYTES // 8


BAL_CB = BLOCKS // HKV  # CTAs a kv head (bal: full attention, NR = 2)


def default_cpg(NR, swa):
    g = NR * HKV
    if swa:
        return min(BLOCKS // g, SWA_CPG)
    return BLOCKS // g


def make(
    NR,
    swa,
    maxk=VLLM_MAX_KEYS,
    nq=NQ,
    qcm=0,
    kvcm=None,
    kv_fp8=False,
    if_flag=True,
    merge_top=False,
    bal=False,
    gate_eps=None,
    rec=False,
    tagged=False,
):
    """The fragment for NR requests; swa = SWA (window 2048) or full attention; kv_fp8 = an e4m3
    cache. It stages enough page ids a CTA for maxk keys a request (PGN); maxk = the most keys a
    request (full attention: a wave holds its run's block ids, one pair a lane). nq < NQ: nq query
    rows a request (q / out row nq req + tok; query slots tok >= nq are padding, not stored);
    qcm / kvcm: the q / K / V load cache policies (a launch that wrote q and the KV itself reads
    them at device scope). if_flag=False: no P_IF flag a merged row (and no store drain ahead of
    it), for a consumer that polls the P_AO pairs only. `hooks["pre_merge"]` = (fn, *args), set
    while the consumer traces, runs at the merge's entry; its result goes to `hooks["early"]`.
    merge_top: with fewer output rows than CTAs, the merge items sit on the last CTAs (one
    item a CTA) when those are clear of the split CTAs, so no CTA both splits and merges.
    bal (full attention, NR = 2): a kv head's BLOCKS / HKV CTAs are split between the two
    requests in proportion to their keys (a plan computed on device), instead of a fixed
    CPG a request; a request's CTAs are contiguous and the merge folds a variable count of
    partials.
    gate_eps: the merge publishes bf16(o rms(o) sigmoid(g)) per head (eps in the rms)
    instead of o; `run(..., gate=(g, g_stride))` gives the gate rows (bf16, row
    stride g_stride elements, the output's columns).
    rec (SWA): geometry records; `run` takes `entry_loads(...)` and the epoch read after it.
    tagged (SWA, NR = 1): the split -> merge partials as tagged 16 B units, no flag."""
    assert swa or (nq == NQ and qcm == 0), (
        "full attention: nq / qcm are SWA-only options"
    )
    assert swa or not (rec or tagged), "rec / tagged: SWA only"
    hooks = {}
    # K / V load cache policy: cached for SWA, nontemporal for full
    KCM = (0 if swa else CM_NT) if kvcm is None else kvcm

    G = NR * HKV
    CPG = default_cpg(NR, swa)
    # steps a CTA at the window / at 32k context
    NST = -(-(-(-(34 if swa else 512) // CPG)) // 2)
    PD = max(1, min(4, NST))  # K / V steps in flight
    assert G * CPG <= BLOCKS
    # a record holds the page ids of one step
    assert not rec or (CPG == SWA_CPG and NR <= REC_NR and PD == 1), (NR, CPG, PD)
    assert not tagged or (NR == 1 and G * CPG <= T_SEGS), (NR, CPG)
    NI = NR * NQ * NH  # output rows
    if NI >= BLOCKS:
        IPC = NI // BLOCKS
        STR = 1
    else:
        IPC = 1
        STR = BLOCKS // NI
    # merge items on CTAs BLOCKS - NI .. (one a CTA) instead of every STR-th CTA
    MTOP = merge_top and STR > 1 and G * CPG <= BLOCKS - NI
    TPI = THREADS // IPC
    WPI = TPI // 64
    SL = TPI // 16
    assert not bal or (not swa and NR == 2), "bal: full attention at NR = 2"
    SPT = -(-(BAL_CB if bal else CPG) // SL)
    assert IPC * TPI == THREADS and WPI >= 1 and NI <= 16 * 128 and PGMAX == THREADS
    # the gated merge: a row's 16 d-quad lanes are one DPP row of a wave
    assert gate_eps is None or TPI % 64 == 0
    WIN = WIN_SWA if swa else 0
    PGN = PGMAX  # page ids staged a CTA (LDS)

    # full attention: waves split the keys in units of UK keys, cyclic over the group's waves
    UK = 2 * BS
    QRW = HD // 2 + 4  # q row stride in LDS (dwords)
    HDP = HD + 4  # fp32 row stride of the wave merge (no bank conflicts)
    NWG = CPG * WAVES  # waves a group
    UPW = -(
        -(-(-maxk // UK)) // NWG
    )  # units a wave at maxk keys (one page pair a lane)
    PDU = 2  # units in flight a wave
    # page-pair registers a lane: unit 64 c + lane of the wave's run in chunk c (one chunk up to
    # 64 units a wave; HA S32 at maxk 1M: 128 units, 2 chunks)
    NCH = max(1, -(-UPW // 64))
    assert swa or NCH <= 4, UPW
    # bal: the plan gives a request at least ceil(units / BAL_UNITS_CTA) CTAs, so a wave's run
    # stays within its NCH x 64 page-pair lanes
    BAL_UNITS_CTA = 64 * NCH * WAVES

    @fx.struct
    class LdsW:
        # [wave][key][KP bf16]: this wave's V unit (widened), then [wave][row 16][64] fp32 for the wave merge
        vw: fx.Array[fx.Int32, WAVES * max(UK * KPW, 32 * HDP), 16]
        ml: fx.Array[fx.Float32, WAVES * 64 * 2, 16]  # [wave][row][m, l]
        ql: fx.Array[fx.Int32, 64 * QRW, 16]  # the kv head's q rows (bf16, padded)
        mg2: fx.Array[fx.Float32, 8 * 16 * 6, 16]  # merge: [wave][d quad][M, L, A 4]

    @fx.struct
    class Lds:
        kv: fx.Array[fx.Int32, 2 * 2 * 64 * KPW, 16]  # [tile lane][K | V][key][KP bf16]
        # tile lane 1 -> 0: [quarter][lane][m, l, acc 16]
        mrg: fx.Array[fx.Float32, 4 * 64 * 18, 16]
        mg2: fx.Array[fx.Float32, 8 * 16 * 6, 16]  # merge: [wave][d quad][M, L, A 4]
        # the CTA's page ids, staged once (off the K / V vmcnt chain)
        pg: fx.Array[fx.Int32, PGN, 16]

    def fmax(a, b):
        return (a > b).select(a, b)

    def fadd(a, b):
        return a + b

    def p64(dv, i):
        lo = uniform(dv[2 * i])
        hi = uniform(dv[2 * i + 1])
        return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))

    def desc_loads(dptr):
        dv = []
        for i in range(DESC_WORDS // 2):
            v4 = ld_vec(dptr, 4 * i, 4)
            dv += [v4[e] for e in range(4)]
        return dv

    def scales(dv, issued=None):
        """(softmax scale, V scale of e4m3 KV), waited for here; issued: their loads."""
        qks, vs = uniform(dv[18]).bitcast(fx.Float32), None
        if const_expr(kv_fp8):
            k = ld_i32(p64(dv, 10), 0) if issued is None else issued[0]
            qks = qks * uniform(k).bitcast(fx.Float32)
            v = ld_i32(p64(dv, 11), 0) if issued is None else issued[1]
            vs = uniform(v).bitcast(fx.Float32)
        return qks, vs

    def desc(dv):
        """The descriptor from its loaded dwords. rec: the scale loads are only issued here, so
        that no wait for them precedes the K / V loads; `scaled` reads them."""
        issued = qks = vs = None
        if const_expr(rec):
            if const_expr(kv_fp8):
                issued = [ld_i32(p64(dv, i), 0) for i in (10, 11)]
        else:
            qks, vs = scales(dv)
        return SimpleNamespace(
            q=p64(dv, 0),
            k=p64(dv, 1),
            v=p64(dv, 2),
            pt=p64(dv, 3),
            used=p64(dv, 4),
            out=p64(dv, 5),
            part=p64(dv, 6),
            pts=uniform(dv[14]),
            nxt=dv[15],
            nreq=uniform(dv[16]),
            qks=qks,
            vs=vs,
            scales=partial(scales, dv, issued),
        )

    def scaled(d):
        """D with its scales `qks` and `vs`; rec: waited for here."""
        if not rec:
            return d
        qks, vs = d.scales()
        return SimpleNamespace(**{**vars(d), "qks": qks, "vs": vs})

    def seq_len_of(d, req):
        return uniform(ld_i32(d.used, req))

    def geom(seq_len):
        """Run-time key-tile range of a request with seq_len keys (uniform)."""
        ctx = seq_len - nq
        if const_expr(swa):
            lo = fx.max(ctx - WIN + 1, 0)
        else:
            lo = fx.Int32(0)
        lo_t = lo // TILE
        hi_t = (seq_len + TILE - 1) // TILE
        n_t = hi_t - lo_t
        tps = fx.max((n_t + CPG - 1) // CPG, 1)
        nseg = (n_t + tps - 1) // tps
        if const_expr(not swa):
            n_u = (seq_len + UK - 1) // UK
            nseg = fx.min((n_u + WAVES - 1) // WAVES, CPG)
        return seq_len, ctx, lo_t, hi_t, tps, nseg

    def udiv(a, b):
        """Unsigned division of nonnegative int32 values."""
        return fx.Int32(fx.Uint32(a) // (b if isinstance(b, int) else fx.Uint32(b)))

    def plan_seq(d):
        """bal: the two requests' seq_lens (uniform; seq_lens may hold only nreq entries)."""
        return [
            uniform(ld_i32(d.used, fx.min(fx.Int32(r), d.nreq - 1))) for r in range(2)
        ]

    def plan_pick(d, sq):
        """bal: request 0's CTAs of a kv head (uniform): of the two CTA counts around the
        proportional split (each request at least one CTA, and enough for a wave's run to fit
        its page-pair lanes), the one whose busier request has fewer units a CTA."""
        n = [
            (d.nreq > r).select(udiv(sq[r] + (UK - 1), UK), fx.Int32(0))
            for r in range(2)
        ]
        lo = [
            (x > 0).select(udiv(x + (BAL_UNITS_CTA - 1), BAL_UNITS_CTA), fx.Int32(0))
            for x in n
        ]
        f = udiv(n[0] * BAL_CB, fx.max(n[0] + n[1], 1))

        def clamp(c):
            return fx.min(fx.max(c, lo[0]), BAL_CB - lo[1])

        def load(c):  # the busier request's units a CTA = x / y
            x = fx.max(n[0] * (BAL_CB - c), n[1] * c)
            return fx.Int64(x), fx.Int64(c * (BAL_CB - c))

        a = clamp(f)
        b = clamp(f + 1)
        xa, ya = load(a)
        xb, yb = load(b)
        pick_a = (n[0] == 0) | (n[1] == 0) | (xa * yb <= xb * ya)
        return uniform(pick_a.select(a, b))

    def wave_run(n_u, jseg, wave, nwg):
        """(first unit, units) of wave `wave` of CTA jseg of a request with n_u units over nwg waves:
        contiguous runs, balanced to one unit."""
        wg = jseg * WAVES + wave
        nb = udiv(n_u, nwg) if not isinstance(nwg, int) else n_u // nwg
        rem = n_u - nb * nwg
        u0 = uniform(wg * nb + fx.min(wg, rem))
        nu = uniform(nb + (wg < rem).select(fx.Int32(1), fx.Int32(0)))
        return u0, nu

    def page_pairs(d, req, u0, nu, seq_len, lane):
        """Page pair of unit i (key UK (u0 + i)) in lane i % 64 of chunk i // 64."""
        pg0, pg1 = [], []
        for c in range_constexpr(NCH):
            lu = lane + 64 * c
            pu = u0 + lu
            pok0 = (lu < nu) & (pu * UK < seq_len)
            pok1 = (lu < nu) & (pu * UK + BS < seq_len)
            pg0.append(ld_i32_if(pok0, d.pt, req * d.pts + 2 * pu, OOB_BOUND))
            pg1.append(ld_i32_if(pok1, d.pt, req * d.pts + 2 * pu + 1, OOB_BOUND))
        return pg0, pg1

    def q_index(req, kvh, tid):
        """The kv head's 64 q rows, once a CTA: thread t = (row t // 8, 8 channels)."""
        qrow = tid // 8
        return (
            (NQ * req + qrow // QPK) * (NH * HD)
            + (kvh * QPK + qrow % QPK) * HD
            + 8 * (tid % 8)
        ) // 2

    def bal_even(d, sq):
        """bal: two requests whose unit counts differ by at most 1 / BAL_CB of their sum take the
        fixed split (BAL_CB / 2 CTAs a request), the plan's pick for them, without the plan."""
        n0 = udiv(sq[0] + (UK - 1), UK)
        n1 = udiv(sq[1] + (UK - 1), UK)
        gap = fx.max(n0 - n1, n1 - n0)
        return (d.nreq > 1) & (n0 > 0) & (n1 > 0) & (gap * BAL_CB <= n0 + n1)

    @traced
    def plan_c0(d, sq, even):
        c0 = fx.Int32(BAL_CB // 2)
        if ~even:
            c0 = plan_pick(d, sq)
        return c0

    def bal_seg(c0, req):
        """bal: (first CTA of request req within its kv head, its CTA count)."""
        first = (req > 0).select(c0, fx.Int32(0))
        cnt = (req > 0).select(BAL_CB - c0, c0)
        return first, cnt

    def tr16(kvb, byte):
        ptr = fx.to_llvm_ptr(fx.inttoptr(kvb.type, fx.Int64(byte)))
        return fx.Vector(
            rocdl.ds_read_tr16_b64(T.vec(4, T.bf16), ptr).result, (4,), fx.BFloat16
        )

    def kv_load(d, t0, t1, seq_len, kvh, step, pgl, ltl, lkey, lch, wlo=None, pg=None):
        tile = t0 + 2 * step + ltl
        kg = tile * TILE + lkey
        ok = (tile < t1) & (kg < seq_len)
        if const_expr(pg is None):
            pg = fx.ptr_load(
                pgl + fx.min((2 * step + ltl) * (TILE // BS) + lkey // BS, PGN - 1)
            )
        if const_expr(swa):
            # keys before the window: no access (vLLM frees their blocks)
            ok = ok & (kg >= wlo)
        if const_expr(kv_fp8):
            base = d.k + fx.Int64(uniform(pg)) * d.v + fx.Int64(kvh * (BS * 2 * HD))
            # dwords: row (kg % 16) of 128 e4m3, channels [16 lch, 16 lch + 16)
            off = (kg % BS) * (HD // 2) + 4 * lch
            kv = [ld_vec_if(ok, base, off + o, 4, OOB_BOUND, KCM) for o in (0, HD // 4)]
            return fx.Vector.from_elements(
                [kv[j][i] for j in range(2) for i in range(4)], fx.Int32
            )
        base = d.k + (
            fx.Int64(uniform(pg)) * d.v + fx.Int64(kvh * (BS * 2 * HD))
        ) * fx.Int64(2)
        # dwords: row (kg % 16) of 128 bf16, channels [16 lch, 16 lch + 16)
        off = (kg % BS) * HD + 8 * lch
        kv = [
            ld_vec_if(ok, base, off + o, 4, OOB_BOUND, KCM)
            for o in (0, 4, HD // 2, HD // 2 + 4)
        ]
        return fx.Vector.from_elements(
            [kv[j][i] for j in range(4) for i in range(4)], fx.Int32
        )

    def fmaxn(a, b):
        # scores and maxima are never NaN (masked keys are -inf): no canonicalization
        return fx.maxnumf(a, b, fastmath=arith.FastMathFlags.nnan)

    def ffma(a, b, c):
        return fx.Float32(
            llvm.call_intrinsic(
                T.f32,
                "llvm.fma.f32",
                [
                    fx.Float32(a).ir_value(),
                    fx.Float32(b).ir_value(),
                    fx.Float32(c).ir_value(),
                ],
                [],
                [],
            )
        )

    def widen(w):
        """One dword of 4 e4m3 -> 2 bf16 pair words (exact)."""
        out = []
        for hi in (False, True):
            v = fx.Vector(
                rocdl.cvt_scalef32_pk_bf16_fp8(
                    T.vec(2, T.bf16),
                    as_ir_value(fx.Int32(w)),
                    as_ir_value(fx.Float32(1.0)),
                    hi,
                ),
                (2,),
                fx.BFloat16,
            )
            out.append(v.bitcast(fx.Int32)[0])
        return out

    @traced
    def tile_math(d, m, l, acc, raw, edge, kb, tin, qpos, g):
        xs = raw
        if edge != 0:
            ys = []
            for n in range_constexpr(4):
                for i in range_constexpr(4):
                    key = kb + 16 * n + 4 * g + i
                    ok = tin & (key <= qpos)
                    if const_expr(swa):
                        ok = ok & ((qpos - key) < WIN)
                    ys.append(ok.select(raw[4 * n + i], fx.Float32(NEG)))
            xs = ys
        mx = xs[0]
        for i in range_constexpr(1, 16):
            mx = fmaxn(mx, xs[i])
        mx = xred(mx, 16, fmaxn)
        mx = xred(mx, 32, fmaxn)
        # scores in the log2 domain: x * qks (qks > 0 keeps the order)
        mj = fmaxn(m, mx * d.qks)
        mj = (mj > fx.Float32(NEG)).select(mj, fx.Float32(0.0))
        nmj = fx.Float32(0.0) - mj
        ps = [hw_exp2(ffma(x, d.qks, nmj)) for x in xs]
        alpha = hw_exp2(m - mj)
        psum = ps[0]
        for i in range_constexpr(1, 16):
            psum = psum + ps[i]
        l = l * alpha + psum
        if ballot(mj > m) != fx.Int64(0):
            acc = [
                fx.Vector.from_elements(
                    [acc[j][i] * alpha for i in range(4)], fx.Float32
                )
                for j in range(4)
            ]
        return mj, l, acc, ps

    def step(
        d,
        s,
        kvc,
        m,
        l,
        acc,
        t0,
        t1,
        seq_len,
        kvh,
        pgl,
        ltl,
        lkey,
        lch,
        wtl,
        r16,
        g,
        qpos,
        qb,
        kvl,
        kvbase,
        ctx,
        wlo=None,
        load=True,
    ):
        """One step (2 tiles): K / V of step s (kvc) -> LDS, the loads of step s + PD issued, then this wave's tile."""
        if const_expr(kv_fp8):
            kvc = [w for i in range(8) for w in widen(kvc[i])]
        gpu.barrier()
        for kind in range_constexpr(2):
            words = [kvc[8 * kind + i] for i in range(8)]
            b0 = ((ltl * 2 + kind) * 64 + lkey) * KPW + 8 * lch
            fx.ptr_store(fx.Vector.from_elements(words[:4], fx.Int32), kvl + b0)
            fx.ptr_store(fx.Vector.from_elements(words[4:], fx.Int32), kvl + b0 + 4)
        gpu.barrier()
        rocdl.sched_barrier(0)
        kvn = None
        if const_expr(load):
            kvn = kv_load(d, t0, t1, seq_len, kvh, s + PD, pgl, ltl, lkey, lch, wlo)
        rocdl.sched_barrier(0)
        tile = t0 + 2 * s + wtl
        kb = tile * TILE
        tin = tile < t1
        # a tile is interior when every row sees all its keys: no per-score masks
        edge = (~tin) | (kb + (TILE - 1) > ctx)
        if const_expr(swa):
            edge = edge | (kb < ctx + NQ - WIN)
        edge = uniform(edge.select(fx.Int32(1), fx.Int32(0)))
        # S^T = K Q^T: lane holds q row r16, keys 16 n + 4 g + i
        raw = []
        for n in range_constexpr(4):
            sv = fx.Vector.filled(4, 0.0, fx.Float32)
            for c in range_constexpr(2):
                a = fx.Vector(
                    fx.ptr_load(
                        kvl
                        + ((wtl * 2) * 64 + 16 * n + r16) * KPW
                        + (32 * c + 8 * g) // 2,
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                ).bitcast(fx.BFloat16)
                sv = mfma_bf16(a, qb[c], sv)
            raw += [sv[i] for i in range(4)]
        m, l, acc, ps = tile_math(d, m, l, acc, raw, edge, kb, tin, qpos, g)
        # O^T += V^T P^T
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
                row1 = 32 * c + 4 * g + r16 // 4
                col = 16 * j + 4 * (r16 % 4)
                vb = kvbase + (((wtl * 2 + 1) * 64 + row1) * KP + col) * 2
                lo_ = tr16(kvl, vb)
                hi_ = tr16(kvl, vb + 16 * KP * 2)
                a = lo_.shuffle(hi_, [0, 1, 2, 3, 4, 5, 6, 7])
                acc[j] = mfma_bf16(a, pb, acc[j])
        return m, l, acc, kvn

    def t_unit(seg, row, dq):
        """Dword index of a tagged unit in plane 0 of P_T."""
        return ((seg * 64 + row) * 16 + dq) * 4

    def t_store(d, tag, seg, row, dq, o, m, l):
        """tagged: 4 d of a partial row (o, with the row's m and l) as two 16 B units."""
        i = t_unit(seg, row, dq)
        res = rsrc(d.part + fx.Int64(P_T))
        for plane, unit in enumerate((o[:3], (o[3], m, l))):
            w = [v.bitcast(fx.Int32) for v in unit]
            v = fx.Vector.from_elements([*w, tag], fx.Int32)
            bo.buffer_store(v, res, i + plane * 4 * T_PLANE, cache_modifier=CM_DEV)

    def t_poll(d, tag, health, ok, seg, row, dq):
        """tagged: wait for the two units of t_store; returns (m, l) and o as int32 vectors
        (zeros when not ok)."""
        i = P_T // 4 + t_unit(seg, row, dq)
        at = [ok.select(x, fx.Int32(OOB_DW)) for x in (i, i + 4 * T_PLANE)]

        def load():
            v = [ld_vec(d.part, x, 4, CM_DEV, OOB_BOUND) for x in at]
            return fx.Vector.from_elements(
                [u[e] for u in v for e in range(4)], fx.Int32
            )

        def pending(v):
            return (ok & (v[3] != tag)) | (ok & (v[7] != tag))

        w = spin_bounded(load, pending, health, REGION_IDS["aseg"], seg, tag, tag_at=3)
        ml = fx.Vector.from_elements([w[5], w[6]], fx.Int32)
        return ml, fx.Vector.from_elements([w[0], w[1], w[2], w[4]], fx.Int32)

    def rec_index(layer, req, jseg):
        return ((fx.Int32(layer) * NR + fx.min(req, NR - 1)) * CPG + jseg) * REC_DW

    def entry_loads(dptr, layer, tid, bid):
        """rec: issue the loads of the descriptor and of this CTA's geometry record. Called before
        anything waits for a load (the epoch), so the entry is one round trip."""
        row = DESC_WORDS * 8
        recs = (
            dptr
            + fx.Int64(TABLE_ROWS * row)
            - fx.Int64(fx.Int32(layer)) * fx.Int64(row)
        )
        dv = desc_loads(dptr)
        rocdl.sched_barrier(0)
        ok = bid < G * CPG
        i = rec_index(layer, bid // CPG // HKV, bid % CPG)
        entry = SimpleNamespace(
            dv=dv,
            recs=recs,
            head=ld_vec_if(ok, recs, i, 2, OOB_BOUND),
            page=ld_i32_if(ok, recs, i + 8 + tid // 64, OOB_BOUND),
        )
        rocdl.sched_barrier(0)
        return entry

    def rec_store(recs, own, page, req, jseg, tid):
        """Write the record of the group's next SWA layer; own = (epoch, seq_len, that layer). No
        drain: its reader is a later launch. The request's two kv heads write the same values."""
        ep, seq_len, nxt = own
        i = rec_index(fx.max(nxt, fx.Int32(0)), req, jseg)
        ok = nxt >= 0
        st_if(ok & (tid % 64 == 0), page, recs, i + 8 + tid // 64)
        st_if(
            ok & (tid == 0), fx.Vector.from_elements([ep, seq_len], fx.Int32), recs, i
        )

    @traced
    def split(d, tag, tid, bid, lane, wave, L, entry, epoch):
        kvl = L.kv.ptr
        kvbase = fx.Int32(fx.ptrtoint(kvl))
        grp = bid // CPG
        jseg = bid % CPG
        req = grp // HKV
        kvh = grp % HKV
        seq_len, hit, own = None, fx.Boolean(False), []
        if const_expr(rec):
            # The same in every wave of the CTA (the miss path has a barrier): a launch writes
            # records of later layers only, never the one it reads.
            seq_len = uniform(entry.head[1])
            # seq_len 0: never written (the zeros must not match an epoch wrapped to 0)
            hit = (bid < G * CPG) & (uniform(entry.head[0]) == epoch) & (seq_len > 0)
            if ~hit:
                seq_len = seq_len_of(d, req)
        else:
            seq_len = seq_len_of(d, req)
        seq_len, ctx, lo_t, hi_t, tps, nseg = geom(seq_len)
        if const_expr(rec):
            # the next layer's record, in VGPRs until it is written: no SGPR stays live
            # across the split for it
            own = [fresh(v) for v in (epoch, seq_len, uniform(d.nxt))]
        t0 = lo_t + jseg * tps
        t1 = fx.min(t0 + tps, hi_t)
        wlo = None
        if const_expr(swa):
            wlo = fx.max(ctx - WIN + 1, 0)  # the first key in the window
        if (bid < G * CPG) & (req < d.nreq):
            if t0 < t1:
                nst = (t1 - t0 + 1) // 2
                # load lanes: tile lane, key, 16 B chunk
                ltl = tid // 256
                lkey = (tid % 256) // 4
                lch = tid % 4

                # this wave: row quarter qr (16 q rows), tile lane wtl
                qr = wave % 4
                wtl = wave // 4
                r16 = lane % 16
                g = lane // 16
                m_row = 16 * qr + r16
                tok = m_row // QPK
                head = kvh * QPK + m_row % QPK
                qpos = ctx + tok
                qb = [
                    ld_vec(
                        d.q,
                        ((nq * req + tok) * (NH * HD) + head * HD + 32 * c + 8 * g)
                        // 2,
                        4,
                        qcm,
                    ).bitcast(fx.BFloat16)
                    for c in range(2)
                ]
                pgl = L.pg.ptr
                pk = t0 * (TILE // BS) + tid  # page tid of the CTA's range
                pok = (tid < (t1 - t0) * (TILE // BS)) & (pk * BS < seq_len)
                if const_expr(swa):
                    # blocks before the window: stale ids, not read
                    pok = pok & ((pk + 1) * BS > wlo)
                page = None
                if const_expr(rec):
                    page = entry.page
                    if ~hit:
                        pgv = ld_i32_if(pok, d.pt, req * d.pts + pk, OOB_BOUND)
                        fx.ptr_store(pgv, pgl + fx.min(tid, PGMAX - 1))
                        gpu.barrier()
                        page = fx.ptr_load(pgl + ltl * (TILE // BS) + lkey // BS)
                else:
                    pgv = ld_i32_if(pok, d.pt, req * d.pts + pk, OOB_BOUND)
                    fx.ptr_store(pgv, pgl + fx.min(tid, PGMAX - 1))
                    gpu.barrier()
                kvq = []
                # in step order: the scheduler must not move slot 0 behind the others
                for i in range_constexpr(PD):
                    kvq.append(
                        kv_load(
                            d, t0, t1, seq_len, kvh, i, pgl, ltl, lkey, lch, wlo, page
                        )
                    )
                    rocdl.sched_barrier(0)
                ds = scaled(d)
                m = fx.Float32(NEG)
                l = fx.Float32(0.0)
                acc = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
                s = fx.Int32(0)
                # whole trips of PD steps, then the remaining steps (a dead step costs nothing)
                nfull = (nst // PD) * PD
                while s < nfull:
                    # PD steps a trip with fixed register slots (a rotated list makes LLVM copy the slots at the back
                    # edge behind a vmcnt wait)
                    for j in range_constexpr(PD):
                        m, l, acc, kvn = step(
                            ds,
                            s + j,
                            kvq[j],
                            m,
                            l,
                            acc,
                            t0,
                            t1,
                            seq_len,
                            kvh,
                            pgl,
                            ltl,
                            lkey,
                            lch,
                            wtl,
                            r16,
                            g,
                            qpos,
                            qb,
                            kvl,
                            kvbase,
                            ctx,
                            wlo,
                        )
                        kvq = kvq[:j] + [kvn] + kvq[j + 1 :]
                    s = s + PD
                for j in range_constexpr(PD - 1):
                    if s + j < nst:
                        m, l, acc, _ = step(
                            ds,
                            s + j,
                            kvq[j],
                            m,
                            l,
                            acc,
                            t0,
                            t1,
                            seq_len,
                            kvh,
                            pgl,
                            ltl,
                            lkey,
                            lch,
                            wtl,
                            r16,
                            g,
                            qpos,
                            qb,
                            kvl,
                            kvbase,
                            ctx,
                            wlo,
                            load=False,
                        )
                lt = xred(l, 16, fadd)
                lt = xred(lt, 32, fadd)
                mrg = L.mrg.ptr
                mb = (qr * 64 + lane) * 18
                if wtl == 1:
                    fx.ptr_store(m, mrg + mb)
                    fx.ptr_store(lt, mrg + mb + 1)
                    for j in range_constexpr(4):
                        for i in range_constexpr(4):
                            fx.ptr_store(acc[j][i], mrg + mb + 2 + 4 * j + i)
                gpu.barrier()
                if wtl == 0:
                    m1 = fx.ptr_load(mrg + mb)
                    l1 = fx.ptr_load(mrg + mb + 1)
                    mm = fmax(m, m1)
                    a0 = hw_exp2(m - mm)
                    a1 = hw_exp2(m1 - mm)
                    lf = lt * a0 + l1 * a1
                    seg = grp * CPG + jseg
                    po = d.part + fx.Int64(P_O)
                    for j in range_constexpr(4):
                        ov = [
                            acc[j][i] * a0 + fx.ptr_load(mrg + mb + 2 + 4 * j + i) * a1
                            for i in range(4)
                        ]
                        if const_expr(tagged):
                            t_store(d, tag, seg, m_row, 4 * j + g, ov, mm, lf)
                        else:
                            bo.buffer_store(
                                fx.Vector.from_elements(
                                    [v_.bitcast(fx.Int32) for v_ in ov], fx.Int32
                                ),
                                rsrc(po),
                                ((seg * 64 + m_row) * HD + 16 * j + 4 * g),
                                cache_modifier=CM_DEV,
                            )
                    if const_expr(not tagged):
                        if g == 0:
                            bo.buffer_store(
                                fx.Vector.from_elements(
                                    [mm.bitcast(fx.Int32), lf.bitcast(fx.Int32)],
                                    fx.Int32,
                                ),
                                rsrc(d.part + fx.Int64(P_ML)),
                                (seg * 64 + m_row) * 2,
                                cache_modifier=CM_DEV,
                            )
                if const_expr(rec):
                    rec_store(entry.recs, own, page, req, jseg, tid)
                if const_expr(tagged):
                    gpu.barrier()  # the LDS is reused after the split
                else:
                    rocdl.s_waitcnt(vmcnt=0, expcnt=0, lgkmcnt=0)
                    gpu.barrier()
                    if tid == 0:
                        mb_put(
                            tag, d.part + fx.Int64(P_SF), grp * CPG + jseg, fx.Int32(1)
                        )

    def unit_load(d, nleft, kvh, i, nu, pg0, pg1, r16, g):
        """Raw K / V of this wave's unit i (nleft = keys from the unit's first key to the end):
        lane (r16, g) holds key r16 of each of the unit's two pages, channels [16 g, 16 g + 16)
        of K and of V; keys past the end read as zero (no access)."""
        ok_u = i < nu
        if const_expr(NCH == 1):
            p = [readlane(pg0[0], fx.min(i, 63)), readlane(pg1[0], fx.min(i, 63))]
        else:
            li = i & 63
            p = []
            for pgs in (pg0, pg1):
                v = readlane(pgs[0], li)
                for c in range_constexpr(1, NCH):
                    v = (i >= 64 * c).select(readlane(pgs[c], li), v)
                p.append(v)
        out = []
        for n in range_constexpr(2):
            ok = ok_u & (r16 < nleft - (16 * n))
            if const_expr(kv_fp8):
                base = (
                    d.k + fx.Int64(uniform(p[n])) * d.v + fx.Int64(kvh * (BS * 2 * HD))
                )
                off = r16 * (HD // 2) + 4 * g
                out.append(
                    [
                        ld_vec_if(ok, base, off + o, 4, OOB_BOUND, CM_NT)
                        for o in (0, HD // 4)
                    ]
                )
            else:
                base = d.k + (
                    fx.Int64(uniform(p[n])) * d.v + fx.Int64(kvh * (BS * 2 * HD))
                ) * fx.Int64(2)
                off = r16 * HD + 8 * g
                out.append(
                    [
                        ld_vec_if(ok, base, off + o, 4, OOB_BOUND, CM_NT)
                        for o in (0, 4, HD // 2, HD // 2 + 4)
                    ]
                )
        return out

    @traced
    def _grow(ms, ls, accs, mxs):
        """Move a row block's reference max to max(m, mxs) and rescale it, for every row block,
        when any row of the wave passes its reference by more than RESCALE_LOG2 (one wave-uniform
        branch a unit)."""
        up = mxs[0] > ms[0] + fx.Float32(RESCALE_LOG2)
        for rb in range_constexpr(1, 4):
            up = up | (mxs[rb] > ms[rb] + fx.Float32(RESCALE_LOG2))
        if ballot(up) != fx.Int64(0):
            nms, nls, naccs = [], [], []
            for rb in range_constexpr(4):
                mj = fmaxn(ms[rb], mxs[rb])
                alpha = (ms[rb] > fx.Float32(NEG)).select(
                    hw_exp2(ms[rb] - mj), fx.Float32(0.0)
                )
                nls.append(ls[rb] * alpha)
                naccs.append(
                    [
                        fx.Vector.from_elements(
                            [accs[rb][j][i] * alpha for i in range(4)], fx.Float32
                        )
                        for j in range(4)
                    ]
                )
                nms.append(mj)
            ms, ls, accs = nms, nls, naccs
        return ms, ls, accs

    def unit(d, raw, ms, ls, accs, kb, edge, ctx, qb, vwl, vwb, r16, g):
        """One unit (UK keys x 64 rows) of this wave. The reference max of a row only moves when
        the row's max passes it by more than RESCALE_LOG2 (p <= 2^RESCALE_LOG2), so the rescale of
        acc / l is rare."""
        if const_expr(kv_fp8):
            kw = [[w for i in range(4) for w in widen(raw[n][0][i])] for n in range(2)]
            vv = [[w for i in range(4) for w in widen(raw[n][1][i])] for n in range(2)]
        else:
            kw = [[raw[n][h][i] for h in (0, 1) for i in range(4)] for n in range(2)]
            vv = [[raw[n][h][i] for h in (2, 3) for i in range(4)] for n in range(2)]
        # The previous unit's transposed V reads (an integer-built LDS pointer the scheduler
        # cannot alias) stay ahead of this unit's V stores to the same slice.
        rocdl.sched_barrier(0)
        # V -> this wave's LDS slice ([key][KP]); LDS keeps a wave's accesses in order
        for n in range_constexpr(2):
            b0 = (16 * n + r16) * KPW + 8 * g
            fx.ptr_store(fx.Vector.from_elements(vv[n][:4], fx.Int32), vwl + b0)
            fx.ptr_store(fx.Vector.from_elements(vv[n][4:], fx.Int32), vwl + b0 + 4)
        # K as the MFMA A operand: channel 16 g + 8 c + e <-> k slot 8 g + e of chunk c (Q alike)
        ka = [
            [
                fx.Vector.from_elements(kw[n][4 * c : 4 * c + 4], fx.Int32).bitcast(
                    fx.BFloat16
                )
                for c in range(2)
            ]
            for n in range(2)
        ]
        # scores: lane (r16, g) holds keys 16 n + 4 g + i of row 16 rb + r16
        xs = []
        for rb in range_constexpr(4):
            raws = []
            for n in range_constexpr(2):
                sv = fx.Vector.filled(4, 0.0, fx.Float32)
                for c in range_constexpr(2):
                    sv = mfma_bf16(ka[n][c], qb[rb][c], sv)
                raws += [sv[i] for i in range(4)]
            if const_expr(edge):
                qpos = ctx + (16 * rb + r16) // QPK
                raws = [
                    ((kb + 16 * (i // 4) + 4 * g + i % 4) <= qpos).select(
                        raws[i], fx.Float32(NEG)
                    )
                    for i in range(8)
                ]
            xs.append(raws)
        # The score MFMAs and their VALU readers stay in separate scheduling regions: a VALU
        # read interleaved a few slots behind the 16x16x32 MFMA that wrote its operand can
        # see a stale value.
        rocdl.sched_barrier(0)
        mxs = []
        for rb in range_constexpr(4):
            mx = xs[rb][0]
            for i in range_constexpr(1, 8):
                mx = fmaxn(mx, xs[rb][i])
            mx = xred(mx, 16, fmaxn)
            mxs.append(xred(mx, 32, fmaxn) * d.qks)
        ms, ls, accs = _grow(ms, ls, accs, mxs)
        va = []
        for j in range_constexpr(4):
            row1 = 4 * g + r16 // 4
            col = 16 * j + 4 * (r16 % 4)
            vb = vwb + (row1 * KP + col) * 2
            lo_ = tr16(vwl, vb)
            hi_ = tr16(vwl, vb + 16 * KP * 2)
            va.append(lo_.shuffle(hi_, [0, 1, 2, 3, 4, 5, 6, 7]))
        nls, naccs = [], []
        for rb in range_constexpr(4):
            nm = fx.Float32(0.0) - ms[rb]
            if const_expr(edge):
                # rows that have seen no key yet (m = -inf) take p = 0
                nm = (ms[rb] > fx.Float32(NEG)).select(nm, fx.Float32(0.0))
            ps = [hw_exp2(ffma(x, d.qks, nm)) for x in xs[rb]]
            psum = ps[0]
            for i in range_constexpr(1, 8):
                psum = psum + ps[i]
            nls.append(ls[rb] + psum)
            pb = fx.Vector.from_elements(
                [
                    bf16_pair(ps[0], ps[1]),
                    bf16_pair(ps[2], ps[3]),
                    bf16_pair(ps[4], ps[5]),
                    bf16_pair(ps[6], ps[7]),
                ],
                fx.Int32,
            ).bitcast(fx.BFloat16)
            naccs.append([mfma_bf16(va[j], pb, accs[rb][j]) for j in range(4)])
        return ms, nls, naccs

    @traced
    def split_w(d, tag, tid, bid, lane, wave, L, pl=None):
        if const_expr(bal):
            assert pl is not None
            c0, sq, even = pl
            req = fx.Int32(0)
            kvh = fx.Int32(0)
            jseg = fx.Int32(0)
            seq_len = fx.Int32(0)
            nseg = fx.Int32(0)
            u0 = fx.Int32(0)
            nu = fx.Int32(0)
            seg = fx.Int32(0)
            if even:  # the fixed split's mapping and arithmetic
                grp_e = bid // CPG
                jseg = bid % CPG
                req = grp_e // HKV
                kvh = grp_e % HKV
                seq_len = (req > 0).select(sq[1], sq[0])
                nseg = fx.min(udiv(seq_len + (UK * WAVES - 1), UK * WAVES), CPG)
                u0, nu = wave_run(udiv(seq_len + (UK - 1), UK), jseg, wave, NWG)
                seg = grp_e * CPG + jseg
            else:
                kvh = bid // BAL_CB
                sb = bid % BAL_CB
                req = (sb >= c0).select(fx.Int32(1), fx.Int32(0))
                first, cnt = bal_seg(c0, req)
                jseg = sb - first
                seq_len = (req > 0).select(sq[1], sq[0])
                nseg = fx.min(udiv(seq_len + (UK * WAVES - 1), UK * WAVES), cnt)
                u0, nu = wave_run(
                    udiv(seq_len + (UK - 1), UK), jseg, wave, uniform(cnt * WAVES)
                )
                seg = bid
            ctx = seq_len - nq
        else:
            grp = bid // CPG
            jseg = bid % CPG
            req = grp // HKV
            kvh = grp % HKV
            seq_len, ctx, lo_t, hi_t, tps, nseg = geom(seq_len_of(d, req))
            nwg = NWG
            # set below (the names are shared with the bal path)
            u0 = nu = seg = fx.Int32(0)
        if (bid < G * CPG) & (req < d.nreq):
            if jseg < nseg:
                r16 = lane % 16
                g = lane // 16
                n_u = (seq_len + UK - 1) // UK
                u0, nu = (u0, nu) if const_expr(bal) else wave_run(n_u, jseg, wave, nwg)
                pg0, pg1 = page_pairs(d, req, u0, nu, seq_len, lane)
                qv = ld_vec(d.q, q_index(req, kvh, tid), 4)
                ql = L.ql.ptr
                qrow = tid // 8
                fx.ptr_store(qv, ql + qrow * QRW + 4 * (tid % 8))
                gpu.barrier()
                qb = []
                for rb in range_constexpr(4):
                    qb.append(
                        [
                            fx.Vector(
                                fx.ptr_load(
                                    ql + (16 * rb + r16) * QRW + 8 * g + 4 * c,
                                    result_type=fx.Vector.make_type(4, fx.Int32),
                                )
                            ).bitcast(fx.BFloat16)
                            for c in range(2)
                        ]
                    )
                vwl = L.vw.ptr + wave * max(UK * KPW, 32 * HDP)
                vwb = fx.Int32(fx.ptrtoint(vwl))
                ms = [fx.Float32(NEG) for _ in range(4)]
                ls = [fx.Float32(0.0) for _ in range(4)]
                accs = [
                    [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
                    for _ in range(4)
                ]

                def key0(i):
                    return (u0 + i) * UK

                # units whose keys every query row sees (no masks): u < (ctx + 1) // UK
                nint = uniform(fx.min(fx.max((ctx + 1) // UK - u0, 0), nu))
                kvq = []
                for j in range_constexpr(PDU):
                    kvq.append(
                        unit_load(
                            d,
                            seq_len - key0(fx.Int32(j)),
                            kvh,
                            fx.Int32(j),
                            nu,
                            pg0,
                            pg1,
                            r16,
                            g,
                        )
                    )
                    rocdl.sched_barrier(0)
                i = fx.Int32(0)
                nfull = (nint // PDU) * PDU
                while i < nfull:
                    for j in range_constexpr(PDU):
                        cur = kvq[j]
                        ms, ls, accs = unit(
                            d,
                            cur,
                            ms,
                            ls,
                            accs,
                            key0(i + j),
                            False,
                            ctx,
                            qb,
                            vwl,
                            vwb,
                            r16,
                            g,
                        )
                        kvn = unit_load(
                            d,
                            seq_len - key0(i + j + PDU),
                            kvh,
                            i + j + PDU,
                            nu,
                            pg0,
                            pg1,
                            r16,
                            g,
                        )
                        kvq = kvq[:j] + [kvn] + kvq[j + 1 :]
                    i = i + PDU
                # the rest (fewer than PDU interior units, then at most two edge units), masked
                for j in range_constexpr(PDU + 1):
                    if i + j < nu:
                        cur = (
                            kvq[j]
                            if j < PDU
                            else unit_load(
                                d,
                                seq_len - key0(i + j),
                                kvh,
                                i + j,
                                nu,
                                pg0,
                                pg1,
                                r16,
                                g,
                            )
                        )
                        ms, ls, accs = unit(
                            d,
                            cur,
                            ms,
                            ls,
                            accs,
                            key0(i + j),
                            True,
                            ctx,
                            qb,
                            vwl,
                            vwb,
                            r16,
                            g,
                        )
                # merge the 8 waves (fixed order): m / l of every row, then 16-row blocks of o
                lts = []
                for rb in range_constexpr(4):
                    lt = xred(ls[rb], 16, fadd)
                    lts.append(xred(lt, 32, fadd))
                mlp = L.ml.ptr
                if g == 0:
                    for rb in range_constexpr(4):
                        fx.ptr_store(ms[rb], mlp + (wave * 64 + 16 * rb + r16) * 2)
                        fx.ptr_store(lts[rb], mlp + (wave * 64 + 16 * rb + r16) * 2 + 1)
                gpu.barrier()
                seg = seg if const_expr(bal) else grp * CPG + jseg
                vw0 = L.vw.ptr
                Ms = []
                for rb in range_constexpr(4):
                    row = 16 * rb + r16
                    Mr = fx.Float32(NEG)
                    for w in range_constexpr(WAVES):
                        Mr = fmaxn(Mr, fx.ptr_load(mlp + (w * 64 + row) * 2))
                    Ms.append(Mr)
                    if (wave == 0) & (g == 0):
                        Lr = fx.Float32(0.0)
                        for w in range_constexpr(WAVES):
                            mw = fx.ptr_load(mlp + (w * 64 + row) * 2)
                            lw = fx.ptr_load(mlp + (w * 64 + row) * 2 + 1)
                            Lr = (
                                Lr
                                + (mw > fx.Float32(NEG)).select(
                                    hw_exp2(mw - Mr), fx.Float32(0.0)
                                )
                                * lw
                            )
                        bo.buffer_store(
                            fx.Vector.from_elements(
                                [Mr.bitcast(fx.Int32), Lr.bitcast(fx.Int32)], fx.Int32
                            ),
                            rsrc(d.part + fx.Int64(P_ML)),
                            (seg * 64 + row) * 2,
                            cache_modifier=CM_DEV,
                        )
                # two rounds of 32 rows: [wave][row 32][HDP] fp32; lane holds d 16 j + 4 g .. + 4 of row r16
                for h in range_constexpr(2):
                    if const_expr(h > 0):
                        gpu.barrier()
                    for q in range_constexpr(2):
                        rb = 2 * h + q
                        own = (ms[rb] > fx.Float32(NEG)).select(
                            hw_exp2(ms[rb] - Ms[rb]), fx.Float32(0.0)
                        )
                        for j in range_constexpr(4):
                            fx.ptr_store(
                                fx.Vector.from_elements(
                                    [
                                        (accs[rb][j][e] * own).bitcast(fx.Int32)
                                        for e in range(4)
                                    ],
                                    fx.Int32,
                                ),
                                vw0 + (wave * 32 + 16 * q + r16) * HDP + 16 * j + 4 * g,
                            )
                    gpu.barrier()
                    # thread t: row t // 16 of the 32, d quad 4 (t % 16)
                    rr = tid // 16
                    dd = 4 * (tid % 16)
                    o = [fx.Float32(0.0) for _ in range(4)]
                    for w in range_constexpr(WAVES):
                        v4 = fx.Vector(
                            fx.ptr_load(
                                vw0 + (w * 32 + rr) * HDP + dd,
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                        )
                        o = [o[e] + v4[e].bitcast(fx.Float32) for e in range(4)]
                    bo.buffer_store(
                        fx.Vector.from_elements(
                            [x.bitcast(fx.Int32) for x in o], fx.Int32
                        ),
                        rsrc(d.part + fx.Int64(P_O)),
                        (seg * 64 + 32 * h + rr) * HD + dd,
                        cache_modifier=CM_DEV,
                    )
                rocdl.s_waitcnt(vmcnt=0, expcnt=0, lgkmcnt=0)
                gpu.barrier()
                if tid == 0:
                    mb_put(tag, d.part + fx.Int64(P_SF), seg, fx.Int32(1))

    def comb(Ma, La, Aa, Mb, Lb, Ab):
        M = fmax(Ma, Mb)
        wa = (Ma > fx.Float32(NEG)).select(hw_exp2(Ma - M), fx.Float32(0.0))
        wb = (Mb > fx.Float32(NEG)).select(hw_exp2(Mb - M), fx.Float32(0.0))
        return M, La * wa + Lb * wb, [Aa[i] * wa + Ab[i] * wb for i in range(4)]

    def swap(off, v):
        a, b = permlane_swap(off, v.bitcast(fx.Int32), v.bitcast(fx.Int32))
        return a.bitcast(fx.Float32), b.bitcast(fx.Float32)

    def store_row(d, tag, req, tok, head, dq, w2):
        """Merged output row (req, tok), head `head`, d-quad dq: attn_o and the tagged pairs."""
        bo.buffer_store(
            w2,
            rsrc(d.out),
            ((nq * req + tok) * (NH * HD) + head * HD + 4 * dq) // 2,
            cache_modifier=CM_DEV,
        )
        mb_put2(
            tag,
            d.part + fx.Int64(P_AO),
            ((nq * req + tok) * (NH * HD) + head * HD + 4 * dq) // 2,
            w2[0],
            w2[1],
        )

    @traced
    def merge(d, tag, health, tid, bid, lane, wave, L, gate):
        if const_expr(MTOP):
            has = bid >= BLOCKS - NI
            item = bid - (BLOCKS - NI)
        elif const_expr(STR > 1):
            has = (bid % STR) == 0
            item = bid // STR
        else:
            has = bid >= 0
            item = bid * IPC + tid // TPI
        pre = hooks.get("pre_merge", ())
        if const_expr(pre):
            # ahead of the segment-flag wait (vmcnt retires in order)
            hooks["early"] = pre[0](*pre[1:])
        if has:
            itl = tid // TPI
            tt = tid % TPI
            sl = tt // 16
            dq = tt % 16
            grp = item // 64
            row = item % 64
            req = grp // HKV
            kvh = grp % HKV
            real = req < d.nreq
            if const_expr(bal):
                # the plan again from seq_lens: nothing of it stays live across the split
                sq = plan_seq(d)
                seq_len = (req > 0).select(sq[1], sq[0])
                nseg = fx.Int32(0)
                sbase = fx.Int32(0)
                if bal_even(d, sq):
                    nseg = fx.min(udiv(seq_len + (UK * WAVES - 1), UK * WAVES), CPG)
                    sbase = grp * CPG
                else:
                    first, cnt = bal_seg(plan_pick(d, sq), req)
                    nseg = fx.min(udiv(seq_len + (UK * WAVES - 1), UK * WAVES), cnt)
                    sbase = kvh * BAL_CB + first
            else:
                seq_len, ctx, lo_t, hi_t, tps, nseg = geom(
                    seq_len_of(d, fx.min(req, d.nreq - 1))
                )

            def segi(x):
                return sbase + x if const_expr(bal) else grp * CPG + x

            mls, os_ = [], []
            sf = d.part + fx.Int64(P_SF)
            specs, oks = [], []
            for k in range_constexpr(SPT):
                sg = sl + SL * k
                specs.append((sf, segi(sg), 1))
                oks.append((sg < nseg) & real)
            if const_expr(tagged):
                assert SPT == 1, SPT
                ml, o4 = t_poll(d, tag, health, oks[0], segi(sl), row, dq)
                mls.append(ml)
                os_.append(o4)
            else:
                mb_poll(tag, health, specs, REGION_IDS["aseg"], oks=oks)
            for k in range_constexpr(0 if tagged else SPT):
                seg = segi(sl) + SL * k
                mls.append(
                    ld_vec_if(
                        oks[k],
                        d.part + fx.Int64(P_ML),
                        (seg * 64 + row) * 2,
                        2,
                        P_SF - P_ML,
                        CM_DEV,
                    )
                )
                os_.append(
                    ld_vec_if(
                        oks[k],
                        d.part + fx.Int64(P_O),
                        (seg * 64 + row) * HD + 4 * dq,
                        4,
                        P_ML,
                        CM_DEV,
                    )
                )
            tok = row // QPK
            head = kvh * QPK + row % QPK
            gcol = head * HD + 4 * dq
            if const_expr(gate_eps is not None):
                gw = ld_vec_if(
                    tt < 16,
                    gate[0],
                    ((nq * req + tok) * gate[1] + gcol) // 2,
                    2,
                    OOB_BOUND,
                )
            M = fx.Float32(NEG)
            for k in range_constexpr(SPT):
                M = oks[k].select(fmax(M, mls[k][0].bitcast(fx.Float32)), M)
            Ls = fx.Float32(0.0)
            A = [fx.Float32(0.0) for _ in range(4)]
            for k in range_constexpr(SPT):
                mk = mls[k][0].bitcast(fx.Float32)
                # a segment without keys for this row carries m = -inf
                w = (oks[k] & (mk > fx.Float32(NEG))).select(
                    hw_exp2(mk - M), fx.Float32(0.0)
                )
                Ls = Ls + w * mls[k][1].bitcast(fx.Float32)
                A = [A[i] + w * os_[k][i].bitcast(fx.Float32) for i in range(4)]
            for off in (16, 32):
                ma, mb_ = swap(off, M)
                la, lb = swap(off, Ls)
                aa, ab = [], []
                for i in range(4):
                    x_, y_ = swap(off, A[i])
                    aa.append(x_)
                    ab.append(y_)
                M, Ls, A = comb(ma, la, aa, mb_, lb, ab)
            g2 = L.mg2.ptr
            wi = tt // 64
            if lane < 16:
                b = ((itl * WPI + wi) * 16 + dq) * 6
                fx.ptr_store(M, g2 + b)
                fx.ptr_store(Ls, g2 + b + 1)
                for i in range_constexpr(4):
                    fx.ptr_store(A[i], g2 + b + 2 + i)
            gpu.barrier()
            if tt < 16:
                b0 = ((itl * WPI) * 16 + dq) * 6
                M = fx.ptr_load(g2 + b0)
                Ls = fx.ptr_load(g2 + b0 + 1)
                A = [fx.ptr_load(g2 + b0 + 2 + i) for i in range(4)]
                for w_ in range_constexpr(1, WPI):
                    b = ((itl * WPI + w_) * 16 + dq) * 6
                    M, Ls, A = comb(
                        M,
                        Ls,
                        A,
                        fx.ptr_load(g2 + b),
                        fx.ptr_load(g2 + b + 1),
                        [fx.ptr_load(g2 + b + 2 + i) for i in range(4)],
                    )
                f = fx.Float32(1.0) / (Ls > fx.Float32(0.0)).select(Ls, fx.Float32(1.0))
                if const_expr(kv_fp8):
                    f = f * scaled(d).vs
                xw = [bf16_pair(A[0] * f, A[1] * f), bf16_pair(A[2] * f, A[3] * f)]
                if const_expr(gate_eps is not None):
                    # the head's 64 d on lanes 0..15 (4 a lane): a lane pair sums its
                    # 8 values in the order k3.o_gate does (bitwise with it)
                    gpw = [xshfl(w, 1) for w in xw]
                    gev = (dq % 2) == 0
                    gsq = [gev.select(a, b) for a, b in zip(xw + gpw, gpw + xw)]
                    gss = butterfly(o_ss(gsq), (2, 4, 8))
                    xw = o_apply(xw, [gw[0], gw[1]], gss, HD, gate_eps)
                w2 = fx.Vector.from_elements(xw, fx.Int32)
                if const_expr(nq == NQ):
                    store_row(d, tag, req, tok, head, dq, w2)
                else:
                    if tok < nq:  # query slot nq .. NQ - 1 of a request: padding
                        store_row(d, tag, req, tok, head, dq, w2)
                if const_expr(if_flag):
                    rocdl.s_waitcnt(vmcnt=0, expcnt=0, lgkmcnt=0)
                    if tt == 0:
                        mb_put(tag, d.part + fx.Int64(P_IF), item, fx.Int32(1))

    def run(
        dptr, tag, health, tid, bid, lane, wave, L, gate=None, entry=None, epoch=None
    ):
        """The whole fragment; returns (the attn_o pointer, the tagged attn_o rows). rec:
        `entry` = entry_loads(...), `epoch` = this forward's epoch."""
        assert (gate is None) == (gate_eps is None)
        assert rec == (entry is not None) == (epoch is not None)
        d = desc(desc_loads(dptr) if entry is None else entry.dv)
        pl = None
        if const_expr(bal):
            sq = plan_seq(d)
            even = bal_even(d, sq)
            pl = (plan_c0(d, sq, even), sq, even)
        if const_expr(swa):
            split(d, tag, tid, bid, lane, wave, L, entry, epoch)
        else:
            split_w(d, tag, tid, bid, lane, wave, L, pl)
        merge(d, tag, health, tid, bid, lane, wave, L, gate)
        return d.out, d.part + fx.Int64(P_AO)

    return SimpleNamespace(
        Lds=Lds if swa else LdsW,
        run=run,
        entry_loads=entry_loads,
        rec=rec,
        hooks=hooks,
        split_ctas=G * CPG,
        key=f"attnfrag_nr{NR}_{'swa' if swa else 'full'}_c{CPG}_p{PD}_k{KCM}"
        + (f"_q{nq}_qc{qcm}" if (nq, qcm) != (NQ, 0) else "")
        + ("_kv8" if kv_fp8 else "")
        + ("" if if_flag else "_noif")
        + ("_mt" if MTOP else "")
        + ("_bal" if bal else "")
        + (f"_pc{NCH}" if (not swa and NCH > 1) else "")
        + (f"_g{gate_eps:g}" if gate_eps is not None else "")
        + ("_rec" if rec else "")
        + ("_tagged" if tagged else "")
        + f"_{_SRC_HASH}",
    )


with open(__file__, "rb") as _f:
    import hashlib as _hl

    _SRC_HASH = _hl.sha1(_f.read()).hexdigest()[:12]


def vllm_scale_word(scale):
    """Descriptor word 9: scale x log2(e) as fp32 bits (an int64 word)."""
    import struct

    return struct.unpack("<i", struct.pack("<f", float(scale) * LOG2E))[0]


def vllm_desc(
    q,
    kv_cache,
    block_table,
    seq_lens,
    out,
    part,
    nreq,
    scale,
    k_scale,
    v_scale,
    next_layer=-1,
):
    """The DESC_WORDS descriptor words of one layer: q [8 nreq.., 16 x 64] bf16 rows,
    kv_cache the layer's `[block][2][16][128]` bf16 or e4m3 (uint8) view (block stride = kv_cache.stride(0)), block_table int32
    `[>= nreq][stride]` of the layer's group, seq_lens int32 [>= nreq], out attn_o [rows, 1024] bf16, part the scratch
    (int32, part_bytes()), nreq the requests of the step (graph padding included: seq_len 0 = no keys, zero rows),
    k_scale / v_scale the layer's fp32 [1] scales (read by kv_fp8 builds), next_layer the next SWA layer (a later
    one) with this block_table and seq_lens, whose geometry record a `rec` build writes; -1 = none."""
    import torch

    assert (
        q.dtype == torch.bfloat16
        and q.stride(-1) == 1
        and q.shape[-1] * (q.shape[-2] if q.dim() == 3 else 1) % (NH * HD) == 0
    )
    assert kv_cache.dtype in (
        torch.bfloat16,
        torch.uint8,
        torch.float8_e4m3fn,
    ) and tuple(kv_cache.shape[1:]) == (
        HKV,
        BS,
        2 * HD,
    ), kv_cache.shape
    assert tuple(kv_cache.stride()[1:]) == (BS * 2 * HD, 2 * HD, 1), kv_cache.stride()
    assert (
        block_table.dtype == torch.int32
        and block_table.stride(1) == 1
        and block_table.shape[0] >= nreq
        and block_table.stride(0) < 1 << 31
        and -1 <= next_layer < TABLE_ROWS
    )
    assert (
        seq_lens.dtype == torch.int32
        and seq_lens.is_contiguous()
        and seq_lens.shape[0] >= nreq
    )
    assert (
        out.dtype == torch.bfloat16
        and out.is_contiguous()
        and part.numel() * part.element_size() >= part_bytes()
    )
    for s in (k_scale, v_scale):
        assert s.dtype == torch.float32 and s.numel() == 1, (s.dtype, s.shape)
    return [
        q.data_ptr(),
        kv_cache.data_ptr(),
        kv_cache.stride(0),
        block_table.data_ptr(),
        seq_lens.data_ptr(),
        out.data_ptr(),
        part.data_ptr(),
        block_table.stride(0) + (next_layer << 32),
        nreq,
        vllm_scale_word(scale),
        k_scale.data_ptr(),
        v_scale.data_ptr(),
    ]
