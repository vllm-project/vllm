# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The boundaries' all-reduces and norms on row owners
(`LayerBuild.row_owners`), in place of `boundary.stage_attn_boundary` and
`stage_ffn_boundary`: rank t % TP sums every rank's partials of row t, so it
holds the whole row, takes the row's norms with one exchange inside the GPU
and pushes the finished row (x; `out`) to every rank. Two hops between the
ranks, and no row sums among them.

    owner tasks    boundary task 8 k + i: columns 1024 k .. of the rank's i-th
                   row. Tasks go round the 8 XCDs, so a row's 8 tasks share an
                   XCD and two rows never share one
    landing tasks  (CTAs `F.F0` .. + `NRED`) a finished row's words -> XBUF, XQ,
                   XQS, XQF; `out`, OUTF

The residual stays on its owner: RES1 and `res_out` hold the rank's own rows
only, which are all the next launch reads. With `aux` set (a reader outside
the launches follows: the drafter's auxiliary states) the owners also push
the residual rounded to bf16, the format that reader takes, and the other
ranks' rows of `res_out` are filled with it.

Every launch of a step uses the same words, and no push overtakes its reader's
re-arm: a rank pushes AR1 again only after this launch's `out`, which the owner
sends after it re-armed the row's AR1; AR2 / AR3 again only after the owner's
next x; and an owner pushes to a rank again only after that rank's next
partials, sent once its landings are done.

The formulas and roundings are `stages.boundary`'s; only the order the row
sums are added in differs."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Float32

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import WAVES
from vllm.models.ergo.amd.mono.common import copies as CP
from vllm.models.ergo.amd.mono.common.sync import (
    poll_sent_many,
    put_sent,
    rearm_sent,
    sent_word,
)
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    bf2_f32,
    bf16_pair,
    bf16_round,
    butterfly,
    rsrc,
    traced,
)
from vllm.models.ergo.amd.mono.stages import allreduce as AR
from vllm.models.ergo.amd.mono.stages import boundary as B

H = L.HIDDEN
XCDS = 8
TASKS = 8  # owner tasks a row
TASK_COLS = H // TASKS
# the finished rows' landings, `[row][hidden / 2]` sentinel words: x, `out`,
# the residual (`aux`)
REGIONS = ("own_x", "own_out", "own_res")
REGION_PAIRS = L.TILE_M * H // 4


def applies(s: int, tp: int, tpx: bool) -> bool:
    """Whether a step of `s` rows runs on row owners (the same on every rank):
    the two-shot widths of `allreduce.two_shot`."""
    return tp == 8 and not tpx and AR.two_shot(s) and s <= L.TILE_M


def is_owner(c):
    """Boundary task `bid` holds a row's columns (two rows a rank at most)."""
    return c["bid"] % XCDS < -(-c["S"] // c["tp"])


def _row(c):
    """The owner task's (row, live, first column of the lane's pair)."""
    t = c["rank"] + c["tp"] * (c["bid"] % XCDS)
    col = c["bid"] // XCDS * TASK_COLS + 2 * c["tid"]
    return fx.min(t, c["S"] - 1), t < c["S"], col


@traced
def _partials(c, regions, t, live, col):
    """Every rank's partials of the lane's pair, summed in rank order and
    rounded to bf16 (`[region]` pairs), and re-armed."""
    tp = c["tp"]
    own = {r: c["peer"][r + "_own"] for r in regions}
    at = [AR._word(src, c["S"], t, col) for src in range(tp)]
    ws = poll_sent_many([(own[r], i, live) for r in regions for i in at])
    for r in regions:
        rearm_sent(own[r], at, [live] * tp)
    sums = [AR._rank_sum(ws[k * tp : (k + 1) * tp]) for k in range(len(regions))]
    return [(bf16_round(lo), bf16_round(hi)) for lo, hi in sums]


def _packed_sums(lane, vals):
    """The wave's sums of `vals` (at most 16), lane q holding sum q: from the
    exchange step that splits their lanes on, two values share a register."""
    for b in range(4):
        off, out = 1 << b, []
        for j in range(0, len(vals), 2):
            two = [butterfly(v, (off,)) for v in vals[j : j + 2]]
            odd = (lane & off) != 0
            out.append(odd.select(two[1], two[0]) if len(two) == 2 else two[0])
        vals = out
    assert len(vals) == 1
    return butterfly(vals[0], (32, 16))


@traced
def _row_sums(c, box, terms):
    """The row's sums of the lanes' `terms` over its 8 tasks -> LDS `stats`
    `[0][q]`, the same bits on every task."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    n, k0 = len(terms), c["bid"] % XCDS * TASKS

    def slot(k, q):
        return (k0 + k) * B.STAT_SLOTS + q

    w = _packed_sums(lane, terms)
    if lane < n:
        fx.ptr_store(w, red + (lane * WAVES + wave))
    gpu.barrier()
    if tid < n:
        acc = fx.ptr_load(red + (tid * WAVES))
        for i in range_constexpr(1, WAVES):
            acc = acc + fx.ptr_load(red + (tid * WAVES + i))
        c["put_words"](box, slot(c["bid"] // XCDS, tid), [acc.bitcast(fx.Int32)])
        got = c["poll_masked"]([(box, slot(k, tid), 1) for k in range(TASKS)])
        tot = B.f32_of(got[0][0])
        for k in range_constexpr(1, TASKS):
            tot = tot + B.f32_of(got[k][0])
        fx.ptr_store(tot, c["stats"] + tid)
    gpu.barrier()


@traced
def _push(c, region, t, live, col, v):
    """The lane's pair of a finished row -> every rank's landing."""
    w = sent_word(bf16_pair(v[0], v[1]))
    if live:
        for p in range_constexpr(c["tp"]):
            put_sent(c["peer"][region][p], (t * H + col) // 2, w)


@traced
def _store_z(addr, t, live, col, z):
    if live:
        bo.buffer_store(
            fx.Vector.from_elements([z[0], z[1]], Float32), rsrc(addr), t * H + col
        )


@traced
def stage_attn(c):
    """AR1 -> the row's x and residual (`B.stage_attn_boundary`). The row's
    inputs load ahead of the wait for its partials."""
    a = c["args"]
    t, live, col = _row(c)
    w = B.attn_weights(a, col)
    fw, x = B._f2(a["ffn_w"], col), B._f2(a["residual"], t * H + col)
    (b,) = _partials(c, ("ar1",), t, live, col)
    _row_sums(c, c["stat1"], B.attn_terms(w, b, x))
    r1, r2 = B.attn_scales(c, 0)
    z = B.attn_mix(w, b, x, r1)
    _store_z(c["res1"], t, live, col, z)
    y = [bf16_round(z[d] * r2 * fw[d]) for d in range(2)]
    _push(c, "own_x", t, live, col, y)


@traced
def stage_ffn(c):
    """AR2, AR3 -> the row's `out` and residual (`B.stage_ffn_boundary`)."""
    a = c["args"]
    t, live, col = _row(c)
    w = B.ffn_weights(a, col)
    nw, x = B._f2(a["next_w"], col), B._f2(c["res1"], t * H + col)
    sh, g = _partials(c, ("ar2", "ar3"), t, live, col)
    _row_sums(c, c["stat2"], B.ffn_terms(w, sh, g, x))
    r3, r4, r5 = B.ffn_scales(c, 0)
    z = B.ffn_mix(w, sh, g, x, r3, r4)
    _store_z(a["res_out"], t, live, col, z)
    _push(c, "own_out", t, live, col, [z[d] * r5 * nw[d] for d in range(2)])
    if a["aux"] != 0:
        _push(c, "own_res", t, live, col, z)


@traced
def _landed(c, region, j):
    """Columns 128 j .. of every row from its landing, re-armed:
    `[(row, live, column, word)]`, a wave a row."""
    s, col = c["S"], j * L.COLS + 2 * c["lane"]
    own = c["peer"][region + "_own"]
    tts = [c["wave"] + WAVES * p for p in range(B.token_passes(s))]
    ts, live = [fx.min(tt, s - 1) for tt in tts], [tt < s for tt in tts]
    at = [(t * H + col) // 2 for t in ts]
    ws = poll_sent_many([(own, i, lv) for i, lv in zip(at, live)])
    rearm_sent(own, at, live)
    return [(ts[p], live[p], col, ws[p]) for p in range(len(ts))]


@traced
def land_x(c, j):
    for t, live, col, w in _landed(c, "own_x", j):
        B.store_x(c, j, t, live, col, *bf2_f32(w))
    CP.publish(c, "xqf", j)


@traced
def land_out(c, j):
    for t, live, col, w in _landed(c, "own_out", j):
        if live:
            # device scope: the attention front's tasks read it (`stages.front`)
            bo.buffer_store(
                fx.Int32(w),
                rsrc(c["args"]["out"]),
                (t * H + col) // 2,
                cache_modifier=CM_DEV,
            )
    CP.publish(c, "outf", j)


@traced
def land_residual(c, j):
    """`aux`: the other ranks' rows of `res_out`, bf16 values in fp32."""
    for t, live, col, w in _landed(c, "own_res", j):
        _store_z(
            c["args"]["res_out"], t, live & (t % c["tp"] != c["rank"]), col, bf2_f32(w)
        )
