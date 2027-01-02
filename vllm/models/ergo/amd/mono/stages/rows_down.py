# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The routed down projection on w2 in the row layout (`LayerBuild.w2_rows`,
`AmdKernelsConfig.ergo_relu2_row_skip`): it reads only the w2 rows whose
ReLU² activation is nonzero for some pick of a slot.

w2's row layout (amd-kernels `w2_shuffled_to_rows_`, in place): per expert and
1024-column slice, one 512 B row per intermediate index, the 8-byte halves of
each 16-byte chunk swapped on rows with bit 5 set; the e8m0 scales keep
AITER's shuffled layout.

    mask  (`experts.ug_task`): a bit per intermediate column with a nonzero
          e4m3 code in some pick of the slot, a word per 32-column group ->
          the tagged mailbox DMASK (task k's word at task k + 1's barrier, the
          last one after the close barrier)
    down  CTA b = 8 g + p owns hidden columns 256 g .. and K part p (512 rows)
          of every slot. Waves 4-7 load: loader k plans slots k, k + 4, ..
          (their live rows of the K part, compacted, 8 a unit) into a
          circular ring of 1 KB LDS units by async DMA, with the slot's dense
          scales and its picks' INTER / INTERS. Waves 0-3
          compute 64 columns each: per slot 4 K steps x 4 16-column tiles of
          the scaled MFMA, dead rows read a zero row -> fp32 partials DPART.
    hand-off  CTA b reduces its two row groups (b, b + 256) over the 8 K
          parts in part order -> bf16 y in LDS and its partial sums of
          squares -> SSQE, as `experts.run_down` does.

Outputs are bit-identical to `experts.run_down`'s: the same 4-MFMA chain per
K part from zero, the same operands (the transposing reads give the shuffled
layout's lane order), the K parts summed from zero in part order; a dead row
only adds exact zeros.

A loader DMAs a slot's INTER / INTERS once, with no ready check: ug publishes a
task's mask word only once the task's INTER / INTERS stores are done
(`experts.ug_task`), and the loader issues the DMAs only after it has read the
mask words of every task that wrote its K part.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import BLOCKS, THREADS, WAVES
from vllm.models.ergo.amd.mono.common.ops import (
    fresh,
    lane_gather,
    popcount,
    sfresh64,
)
from vllm.models.ergo.amd.mono.common.sync import _spin, sreg
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf16_pair,
    bf16_round,
    lds_addr,
    lds_dma16,
    lds_ptr,
    lds_read,
    lds_read_now,
    lds_signal,
    lds_wait,
    lds_wait_ready,
    lds_write,
    readlane,
    rsrc,
    traced,
    uniform,
    xred,
)
from vllm.models.ergo.amd.mono.stages import experts as X
from vllm.models.ergo.amd.mono.stages import ring as RG

H, I, TOPK, ROWS = L.HIDDEN, L.INTER, L.TOPK, L.ROWS  # noqa: E741
KPARTS = 8  # K parts of a slot: a CTA's K part p is rows 512 p ..
KP_ROWS = I // KPARTS
GROUPS = I // 32  # mask words a slot (ug's 32-column groups)
HG = H // (BLOCKS // KPARTS)  # 256 hidden columns a CTA
SLICE_B = 512  # bytes of a row of a 1024-column slice
UNIT = 1024  # ring unit: one async DMA of 64 lanes x 16 B
SIDE = 6  # a fill's side units: table, INTERS, 4 scale units; INTER after them
LOADERS = 4  # waves 4 .. 7
READY = -(1 << 31)  # a descriptor's / chain word's valid bit
DEAD = 0xFFFF  # table entry of a dead row (the zero row)
OOB = 0x7FFFFFF0  # an async DMA offset past every buffer: zeros, no request
INTERS_B = I // 32 * 4  # bytes of a pick's INTERS row
DEAD_AT = 0x70000000  # a listed row's offset past every buffer (a padding row)
LIST_B = KP_ROWS * 4  # bytes of a loader's row list
INTER_AUX = CM_DEV | CM_NT  # INTER / INTERS async DMAs
NG = BLOCKS // KPARTS  # h-groups
LINE = 32  # fp32 a DPART line: a producer CTA writes whole 128-byte lines


def scratch_regions(s: int, tp: int):
    """(name, bytes) of the row down's scratch: DMASK (tagged pairs, a slot's
    groups), DFLAG (tagged pairs, a CTA's partials ready) and DPART (fp32
    `[pick][h-group][column / LINE][K part][LINE]`: an owner thread reads a
    column quad's 8 parts)."""
    return [
        ("dmask", L.local(tp) * GROUPS * 8),
        ("dflag", BLOCKS * 8),
        ("dpart", s * TOPK * BLOCKS * HG * 4),
    ]


def min_units(s: int) -> int:
    """Ring units the densest fill needs: side + every row + a no-straddle pad."""
    side = SIDE + (s + 1) // 2
    return side + KP_ROWS // 8 + side - 1


def context(c, scratch, scr, lds, ring, units, mb):
    """The row down's `c` entries. `lds`: the Smem fields dn_done (fills each
    compute wave finished), dn_ch (chain: slot v's first unit | READY), dn_fd
    (a fill: first unit, pk | v << 8 | READY, side byte offset, first row
    unit), dn_pk (slot v's pick ids by column), dn_zero (the zero row), dn_msk
    (ug's mask words by `red` half)."""
    nslot = c["slots"]
    return {
        "dmask": sreg(scratch, scr["dmask"][0], "dmask"),
        "dflag": sreg(scratch, scr["dflag"][0], "dflag"),
        "dpart": scratch + fx.Int64(scr["dpart"][0]),
        "dn_units": units,
        "dn_ring": lds_addr(ring.ring.ptr),
        # cleared at the kernel's start: (address, words) of each
        "dn_clear": [
            (lds_addr(lds.dn_done.ptr), 4),
            (lds_addr(lds.dn_ch.ptr), nslot + 1),
            (lds_addr(lds.dn_fd.ptr), 4 * nslot),
            (lds_addr(lds.dn_zero.ptr), 32),
        ],
        "dn_done": lds_addr(lds.dn_done.ptr),
        "dn_ch": lds_addr(lds.dn_ch.ptr),
        "dn_fd": lds_addr(lds.dn_fd.ptr),
        "dn_zero": lds_addr(lds.dn_zero.ptr),
        "dn_pk": lds.dn_pk.ptr,
        "dn_msk": lds.dn_msk.ptr,
        "msk_addr": lds_addr(lds.dn_msk.ptr),
        "dmask_bytes": scr["dmask"][1],
        "dn_tag": mb.tag,
    }


@traced
def clear_once(c):
    """The counters, chain, descriptors and zero row := 0 (kernel start)."""
    tid = c["tid"]
    for base, words in c["dn_clear"]:
        for i in range_constexpr(-(-words // THREADS)):
            if tid + THREADS * i < words:
                lds_write(base + 4 * (tid + THREADS * i), 0)


# ---------------------------------------------------------------- lanes
def _tr4(addr):
    """ds_read_b64_tr_b4: lane p of each 16-lane group names a row of 16
    nibbles; lane l gets nibble l of the group's 16 rows (row p in nibble p)."""
    return fx.Vector(rocdl.ds_read_tr4_b64_(T.vec(2, T.i32), lds_ptr(addr)))


def _permute(dst, v):
    """Send v to lane `dst` (ds_permute)."""
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.amdgcn.ds.permute",
            [(fx.Int32(dst) * 4).ir_value(), fx.Int32(v).ir_value()],
            [],
            [],
        )
    )


def _mbcnt(lo, hi):
    """Set bits of the mask (lo, hi) below this lane."""
    m = fx.Int32(rocdl.mbcnt_lo(T.i32, fx.Int32(lo).ir_value(), fx.Int32(0).ir_value()))
    return fx.Int32(rocdl.mbcnt_hi(T.i32, fx.Int32(hi).ir_value(), m.ir_value()))


def _lo32(m):
    return fx.Int64(m).to(fx.Int32)


def _row_scan(x):
    """Inclusive prefix sum within each 16-lane row (DPP row_shr)."""
    for ctrl in (0x111, 0x112, 0x114, 0x118):
        x = x + fx.Int32(update_dpp_i32(fx.Int32(0), x, ctrl, 0xF, 0xF, True))
    return x


# ---------------------------------------------------------------- loaders
def _listed(q):
    """Byte offset of live row q in a loader's list, `[q % 8][q / 8]`: a lane
    takes one row of a unit, so it reads those of four units at once."""
    return (q & 7) * (LIST_B // 8) + (q >> 3) * 4


@traced
def _inter_dma(c, ring, side, P, pk, ni, p):
    """The slot's INTERS (unit side + 1) and INTER (units side + SIDE ..)."""
    s, lane = c["S"], c["lane"]
    r_is = rsrc(c["inters"], s * TOPK * INTERS_B)
    r_i = rsrc(c["inter"], s * TOPK * I)
    jj = lane >> 2
    vo = (jj < pk).select(
        lane_gather(P, jj) * INTERS_B + (16 * p + 4 * (lane & 3)) * 4, fx.Int32(OOB)
    )
    lds_dma16(r_is, ring + (side + 1) * UNIT, vo, INTER_AUX, tracked=False)
    i = fx.Int32(0)
    while i < ni:
        t = 2 * i + (lane >> 5)
        gc = (lane & 31) ^ t  # LDS chunk position x holds chunk x ^ pick
        vo = (t < pk).select(
            lane_gather(P, t) * I + KP_ROWS * p + 16 * gc, fx.Int32(OOB)
        )
        lds_dma16(r_i, ring + (side + SIDE + i) * UNIT, vo, INTER_AUX, tracked=False)
        i = i + 1


@traced
def _load(c, nu, k4):
    """Loader k4: slots k4, k4 + 4, .. (one fill each) into the ring."""
    s, sp, lane, bid, rt, a = (
        c["S"],
        c["s_pad"],
        c["lane"],
        c["bid"],
        c["rt"],
        c["args"],
    )
    n_u, ring = c["dn_units"], c["dn_ring"]
    o_done, o_ch, o_fd = c["dn_done"], c["dn_ch"], c["dn_fd"]
    tag = c["dn_tag"]
    p, g = bid % KPARTS, bid // KPARTS
    sl, q = g // 4, g % 4
    lg, lr = lane >> 4, lane & 15
    r_m = rsrc(c["dmask"].value, c["dmask_bytes"])  # bounded: masked lanes read nothing
    # the weights' bases through opaque copies: the loop then holds two
    # registers each, not the kernel-argument block they were loaded in
    w2 = sfresh64(a["w2"])
    r_s = rsrc(sfresh64(a["w2s"]), RG.nx(c) * H * (I // 32))
    nw = L.w2_expert_bytes()
    rowbase = sl * (I * SLICE_B) + q * 128 + p * (KP_ROWS * SLICE_B)
    # the loader's row list, in `red` (free until the hand-off's barrier), past
    # the lists where dead rows' writes go, and the lane's part of the list
    jr = lane >> 3
    rowlist = uniform(lds_addr(c["red"]) + k4 * LIST_B)
    spare = lds_addr(c["red"]) + LOADERS * LIST_B + 4 * lane
    mine = rowlist + _listed(jr)
    # a DMA's lane: compact row l / 8 of the unit, 16 B chunk l % 8; the 32-byte
    # pair pp of compact row ps holds the row's pair pp - ps
    chunk = rowbase + 16 * (2 * ((((lane & 7) >> 1) - jr) & 3) + (lane & 1))

    def mload(v0):
        # lane L: own slot v0 + 4 (L / 16), group 16 p + L % 16 (8 B pairs)
        ms = v0 + 4 * lg
        return fx.Vector(
            bo.buffer_load(
                r_m,
                (ms * GROUPS + 16 * p + lr) * 2,
                vec_width=2,
                dtype=T.i32,
                cache_modifier=CM_DEV,
                mask=ms < nu,
            )
        )

    v = fx.Int32(k4)
    v0 = fx.Int32(k4)
    mv = mload(v0)
    while v < nu:
        if v - v0 >= 4 * LOADERS:
            v0 = v
            mv = mload(v0)
        jw = (v - v0) >> 2
        mv = _spin(
            lambda v0=v0: mload(v0),
            lambda m, jw=jw: (lg == jw) & (m[1] != tag),
            first=mv,
        )
        # lanes 0-15: the K part's 16 mask words
        wv = lane_gather(mv[0], 16 * jw + lr)
        # the slot's picks by column: lane lr < pk holds its pick id
        kt = fx.ptr_load(rt["kof"] + (v * sp + fx.min(lane, s - 1)))
        live_t = (lane < s) & (kt >= 0)
        bal = _lo32(ballot(live_t))
        pk = popcount(bal)
        rk = _mbcnt(bal, 0)
        P = _permute(live_t.select(rk, pk + lane - rk), lane * TOPK + kt)
        ni = (pk + 1) >> 1
        # plan: the live rows before each group's
        nl = (lane < 16).select(popcount(wv), fx.Int32(0))
        inc = _row_scan(nl)
        pre = inc - nl
        rows = readlane(inc, 15)
        nd = (rows + 7) >> 3
        # place the fill after slot v - 1's (the chain); its side never wraps
        cum = fx.Int32(0)
        if v > 0:
            cum = lds_wait_ready(o_ch + 4 * v) & 0x7FFFFFFF
        s0u = cum % n_u
        pad = (s0u + SIDE + ni > n_u).select(n_u - s0u, fx.Int32(0))
        side = (s0u + pad) % n_u
        rowunit0 = cum + pad + SIDE + ni
        endu = rowunit0 + nd
        desc = pk | (v << 8)
        if lane == 0:
            lds_write(o_fd + 16 * v, cum, desc, side * UNIT, rowunit0)
            lds_write(o_ch + 4 * (v + 1), endu | READY)
        # space: every unit before the oldest unretired fill's is free
        dn = lds_read_now(o_done, 4)
        r = uniform(fx.min(fx.min(dn[0], dn[1]), fx.min(dn[2], dn[3])))
        c0 = uniform(lds_read_now(o_fd + 16 * fx.min(r, v)))
        while (r < v) & (endu > c0 + n_u):
            rocdl.s_sleep(2)
            dn = lds_read_now(o_done, 4)
            r = uniform(fx.min(fx.min(dn[0], dn[1]), fx.min(dn[2], dn[3])))
            c0 = uniform(lds_read_now(o_fd + 16 * fx.min(r, v)))
        # table: lane (lg, lr), entry 2 st + h = K step st's row 32 lg + 16 h + lr
        # -> its ring row; list: the byte offsets of the live rows, in order, and
        # DEAD_AT for the rest of the last unit
        sideb = ring + side * UNIT
        row0 = (rowunit0 % n_u) * 8
        es = []
        for st in range_constexpr(4):
            wd = lane_gather(wv, 4 * st + lg)
            pr = lane_gather(pre, 4 * st + lg)
            for h in range_constexpr(2):
                bit = 16 * h + lr
                live = ((wd >> bit) & 1) != 0
                nth = pr + popcount(wd & ((fx.Int32(1) << bit) - 1))
                rr = row0 + nth
                rr = (rr >= n_u * 8).select(rr - n_u * 8, rr)
                es.append(live.select(rr, fx.Int32(DEAD)))
                lds_write(
                    live.select(rowlist + _listed(nth), spare),
                    (32 * lg + lr + 128 * st + 16 * h) * SLICE_B,
                )
        lds_write(
            sideb + lane * 16, *[es[2 * i] | (es[2 * i + 1] << 16) for i in range(4)]
        )
        nth = (nd - 1) * 8 + jr
        lds_write((nth >= rows).select(rowlist + _listed(nth), spare), DEAD_AT)
        # the live rows, 8 a DMA
        e = uniform(fx.min(fx.max(fx.ptr_load(rt["expert"] + v), 0), RG.nx(c) - 1))
        r_w = rsrc(w2 + fx.Int64(e) * nw, nw)
        at = ring + (rowunit0 % n_u) * UNIT
        i = fx.Int32(0)
        while i + 4 <= nd:
            ro = lds_read(mine + 4 * i, 4)
            for x in range_constexpr(4):
                lds_dma16(r_w, at, ro[x] + chunk, CM_NT, tracked=False)
                at = at + UNIT
                at = (at == ring + n_u * UNIT).select(ring, at)
            i = i + 4
        while i < nd:
            lds_dma16(r_w, at, lds_read(mine + 4 * i) + chunk, CM_NT, tracked=False)
            at = at + UNIT
            at = (at == ring + n_u * UNIT).select(ring, at)
            i = i + 1
        # scales, AITER's shuffled layout: unit 2 + j = row pairs 2 j, 2 j + 1
        # of the CTA, K chunks 2 p, 2 p + 1
        for jj in range_constexpr(4):
            pr2 = 32 * sl + 8 * q + 2 * jj + (lane >> 5)
            vo = ((e * (H // 32) + pr2) * (I // 256) + 2 * p) * 256 + 16 * (lane & 31)
            lds_dma16(r_s, sideb + (2 + jj) * UNIT, vo, 0, tracked=False)
        _inter_dma(c, ring, side, P, pk, ni, p)
        lds_wait(dma=True)  # the fill landed
        if lane < 16:
            fx.ptr_store(P.to(fx.Int8), c["dn_pk"] + (16 * v + lane))
        lds_wait()
        if lane == 0:
            lds_write(o_fd + 16 * v + 4, desc | READY)
        v = v + LOADERS


# ---------------------------------------------------------------- compute
@traced
def _compute(c, nu, cw):
    """Compute wave cw: columns 64 cw .. of every fill, in fill order."""
    lane, bid = c["lane"], c["bid"]
    ring, o_fd, zero = c["dn_ring"], c["dn_fd"], c["dn_zero"]
    lg, lr = lane >> 4, lane & 15
    hsw = (lg & 1) * 8  # rows with bit 5 set hold the 8-byte halves swapped
    r_dp = rsrc(c["dpart"], c["S"] * TOPK * BLOCKS * HG * 4)
    f = fx.Int32(0)
    while f < nu:
        pk = lds_wait_ready(o_fd + 16 * f + 4) & 0xFF
        sb0 = ring + uniform(lds_read(o_fd + 16 * f + 8))
        tb = lds_read(sb0 + lane * 16, 4)
        # two bases a row: tiles 0, 2 at a0 (+0, +16), tiles 1, 3 at a1
        a0, a1 = [], []
        for k in range_constexpr(8):
            e = (tb[k // 2] >> (16 * (k % 2))) & 0xFFFF
            ad = (e == DEAD).select(zero, ring + e * 128 + 32 * ((cw + e) & 3))
            a0.append(ad + hsw)
            a1.append(ad + 8 - hsw)
        sw = [
            [lds_read(sb0 + (2 + cw) * UNIT + ((pr * 2 + qq) * 64 + lane) * 4)
             for qq in range(2)]
            for pr in range(2)
        ]  # fmt: skip
        sbs = [lds_read(sb0 + UNIT + (lr * 16 + 4 * st + lg) * 4) for st in range(4)]
        ib = sb0 + SIDE * UNIT + lr * 512
        acc = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(4)]
        for st in range_constexpr(4):
            b = [lds_read(ib + 16 * ((8 * st + 4 * h + lg) ^ lr), 4) for h in range(2)]
            bb = [b[h][x] for h in range(2) for x in range(4)]
            for j in range_constexpr(4):
                base = a1 if j % 2 else a0
                t0 = _tr4(base[2 * st] + 16 * (j // 2))
                t1 = _tr4(base[2 * st + 1] + 16 * (j // 2))
                acc[j] = X.mfma_a4b8(
                    fx.Vector.from_elements([t0[0], t0[1], t1[0], t1[1]], fx.Int32),
                    fx.Vector.from_elements(bb, fx.Int32),
                    acc[j],
                    sw[j // 2][st // 2],
                    sbs[st],
                    (st % 2) * 2 + j % 2,
                )
        lds_wait()
        if lane == 0:
            lds_signal(c["dn_done"] + 4 * cw)
        if lr < pk:
            pid = fx.ptr_load(c["dn_pk"] + (16 * f + lr)).to(fx.Int32)
            g, p = bid // KPARTS, bid % KPARTS
            ln = ((pid * NG + g) * (HG // LINE) + 2 * cw) * KPARTS + p
            for j in range_constexpr(4):
                at = (ln + (j // 2) * KPARTS) * LINE + 16 * (j % 2) + 4 * lg
                bo.buffer_store(acc[j], r_dp, at, cache_modifier=CM_DEV)
        f = f + 1


# ---------------------------------------------------------------- hand-off
@traced
def run_down(c, nu, fin):
    """Every slot's K part p of the CTA's 256 columns (loaders / compute),
    then the CTA's two row groups over the 8 K parts -> `y_lds`, SSQE.
    Returns `fin()`'s loads, issued under the hand-off's reduce."""
    # lane math from a fresh thread id: none of it shares (and keeps live
    # through ug) the earlier stages' registers
    tid = fresh(c["tid"])
    lane = tid & 63
    c = {**c, "tid": tid, "lane": lane}
    bid = c["bid"]
    w = uniform(c["wave"])
    if w >= WAVES - LOADERS:
        _load(c, nu, w - (WAVES - LOADERS))
    else:
        _compute(c, nu, w)
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if (tid == 0) & (nu > 0):
        c["put"](c["dflag"], bid, 1)
    g0 = bid // 16
    if (lane < 16) & (nu > 0):
        src = (lane < 8).select(KPARTS * g0 + lane, KPARTS * (g0 + 16) + lane - 8)
        c["poll"]([(c["dflag"], src, 1)])
    gpu.barrier()  # the partials' loads below stay behind the flags
    return _handoff(c, g0, fin)


@traced
def _handoff(c, g0, fin):
    """The CTA's two row groups over the 8 K parts: thread (pick tid / 4, quad qq)
    sums rows 4 qq .. 4 qq + 3 of both row groups over the 8 K parts in part
    order; row pairs and the first two levels of the SSQE tree in-thread, the
    last two across the pick's 4 lanes. Returns `fin()`'s loads."""
    s, bid, rt, local, sp, tid = (
        c["S"],
        c["bid"],
        c["rt"],
        c["local"],
        c["s_pad"],
        c["tid"],
    )
    pick, qq = tid >> 2, tid & 3
    t, k = pick // TOPK, pick & (TOPK - 1)
    le, u, mine = X.local_pick(c, fx.min(t, s - 1), k)
    loc = (pick < s * TOPK) & mine
    r_dp = rsrc(c["dpart"], s * TOPK * BLOCKS * HG * 4)
    parts = []
    for j in range_constexpr(2):
        ln = ((pick * NG + g0 + 16 * j) * (HG // LINE) + (bid % 16) // 2) * KPARTS
        col = 16 * (bid % 2) + 4 * qq
        parts.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_dp,
                        (ln + pp) * LINE + col,
                        vec_width=4,
                        dtype=T.f32,
                        cache_modifier=CM_DEV,
                        mask=loc,
                    )
                )
                for pp in range(KPARTS)
            ]
        )
    late = fin()
    ys = []
    for j in range_constexpr(2):
        yj = []
        for x in range_constexpr(4):
            tot = fx.Float32(0.0)
            for pp in range_constexpr(KPARTS):
                tot = tot + parts[j][pp][x]
            yj.append(bf16_round(tot))
        ys.append(yj)
    if const_expr(not c["ring"]):
        u = fx.ptr_load(rt["flag"] + fx.min(fx.max(le, 0), local - 1))
    if loc:
        for j in range_constexpr(2):
            for h in range_constexpr(2):
                fx.ptr_store(
                    bf16_pair(ys[j][2 * h], ys[j][2 * h + 1]).bitcast(fx.Int32),
                    c["y_lds"] + (((u * 2 + j) * (ROWS // 2) + 2 * qq + h) * sp + t),
                )
    sq = [ys[0][x] * ys[0][x] + ys[1][x] * ys[1][x] for x in range(4)]
    sq = (sq[0] + sq[1]) + (sq[2] + sq[3])
    for off in range_constexpr(2):
        sq = xred(sq, 1 << off, lambda x, y: x + y)
    if loc & (qq == 0):
        c["put"](c["ssqe"], pick * BLOCKS + bid, sq)
    return late
