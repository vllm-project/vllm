# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""This rank's routed experts (EP: whole experts, the union U of its picked
ones) on the scaled MFMA, MXFP8 activations x MXFP4 weights, with Ergo's
per-expert output RMSNorm, as amd-kernels' single-rank experts compute them:

    ug      (|U| x 128 tasks, every CTA): 32 intermediate columns of a slot's
            expert, K 8192 split over 4 wave pairs, against every token's
            MXFP8 x in LDS; relu2 in fp32, MXFP8 (a 32-column block) -> the
            pick's INTER row and e8m0 word (INTERS; INTER is its own ready tag)
    down    (512 x 16 hidden rows, two a CTA): every slot's w2 rows, K 4096
            split over the 8 waves, against its picks' INTER -> bf16 y in LDS;
            the CTA's partial sum of squares a pick -> SSQE
    enorm   (a CTA a pick): the 256 partials in CTA order -> RSTD
    combine (the CTA's rows): bf16(y rstd scale_e) x the route weight, summed
            in top-k order (fp32) -> bf16 partial -> every rank's AR3

A pick is a route (t, k) to this rank, numbered t TOPK + k."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.ergo.amd.mono import layout as L
from vllm.models.ergo.amd.mono.base import BLOCKS, THREADS, WAVES, row_sum
from vllm.models.ergo.amd.mono.common.ops import sfresh64
from vllm.models.ergo.amd.mono.common.sync import _spin
from vllm.models.ergo.amd.mono.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf2_f32,
    bf16_pair,
    bf16_round,
    hw_rsq,
    lds_addr,
    lds_barrier,
    lds_dma16,
    lds_read,
    lds_signal,
    lds_wait_ge,
    rsrc,
    traced,
    uniform,
    wave_sum,
    xred,
    xshfl,
)
from vllm.models.ergo.amd.mono.stages import allreduce as AR
from vllm.models.ergo.amd.mono.stages import front as F
from vllm.models.ergo.amd.mono.stages import ring as RG
from vllm.models.ergo.amd.mono.stages.boundary import e8m0, fp8x2
from vllm.models.ergo.amd.mono.stages.route import pick_index, pick_weight

H, I, TOPK = L.HIDDEN, L.INTER, L.TOPK  # noqa: E741
ROWS, TILE_M = L.ROWS, L.TILE_M
UG_COLS = 32  # intermediate columns an ug task: one MX block
UG_GROUPS = I // UG_COLS  # 128
UG_STEPS = H // L.FP4_STEP // 4  # 16: a wave's K quarter of w1
DN_STEPS = I // L.FP4_STEP // WAVES  # 4: a wave's K eighth of w2
DOWN_TASKS = H // ROWS  # 512
XQ_PITCH = H + 16  # bytes of a token's MXFP8 x row in LDS
INTERS_WORDS = I // 32  # e8m0 words of a pick's INTER row


def xq_lds_words(s):
    """LDS words of every token's MXFP8 x when s <= 16 (above 16, ug streams
    x from L2 to leave room for 32-token YLds)."""
    if s > TILE_M:
        return 1
    return (s * XQ_PITCH + s * (H // 32)) // 4


def y_lds_words(local: int = L.LOCAL, s_pad: int = TILE_M):
    """LDS i32 words (bf16 pairs of rows 2 rp, 2 rp + 1) of the CTA's y:
    `[slot][row group 2][ROWS / 2][s_pad]`."""
    return local * 2 * (ROWS // 2) * s_pad


def mfma_a4b8(a, b, acc, sa, sb, opsel_a=0):
    """Acc + A B^T over 128 K: A a lane's 16 B of e2m1 (4 i32), B its 32 B of
    e4m3 (8 i32), `sa` / `sb` their e8m0 codes (`opsel_a` picks A's byte of
    the `sa` word; B's is the low byte)."""
    return fx.Vector(
        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.vec(4, T.f32),
            [
                fx.Vector(a).ir_value(),
                fx.Vector(b).ir_value(),
                fx.Vector(acc).ir_value(),
                4,
                0,
                opsel_a,
                fx.Int32(sa).ir_value(),
                0,
                fx.Int32(sb).ir_value(),
            ],
        )
    )


def _ld4(r, dword, cm=0, mask=None):
    return fx.Vector(
        bo.buffer_load(r, dword, vec_width=4, dtype=T.i32, cache_modifier=cm, mask=mask)
    )


def _ld1(r, dword, cm=0, mask=None):
    return fx.Int32(
        bo.buffer_load(r, dword, vec_width=1, dtype=T.i32, cache_modifier=cm, mask=mask)
    )


def _code(word, byte):
    return (word >> (8 * byte)) & 0xFF


# ---------------------------------------------------------------- x in LDS
@traced
def xq_to_lds(c):
    """Every token's MXFP8 x (XQ codes, XQS words; device scope) -> LDS by
    LDS-DMA, nothing waited for (`xq_wait`): wave w copies 1 KB of each
    token's codes, the first waves the scale words. Issued before the first
    ug task's weights, the wait leaves those in flight."""
    s, tid, lane, wave = c["S"], c["tid"], c["lane"], c["wave"]
    xl = lds_addr(c["xq_lds"])
    assert H == WAVES * 64 * 16
    r_x = rsrc(c["xq"], s * H)
    for t in range_constexpr(s):
        lds_dma16(
            r_x, xl + (t * XQ_PITCH + wave * 1024), t * H + wave * 1024 + lane * 16
        )
    if tid < s * H // 32 // 16:
        r_s = rsrc(c["xqs"], s * H // 32)
        lds_dma16(r_s, xl + (s * XQ_PITCH + wave * 1024), tid * 16)


def xq_wait(n):
    """`xq_to_lds`' copies landed in every wave; the newest `n` VMEM ops,
    issued after them, stay in flight."""
    rocdl.s_waitcnt(vmcnt=n)
    lds_barrier()


UG_LOADS = UG_STEPS + UG_STEPS // 2  # VMEM ops of one `ug_loads`


# ---------------------------------------------------------------- ug
def _nx(c):
    return RG.nx(c) if c["ring"] else c["local"]


def _expert(c, u):
    """Slot u's row of the rank's expert tensors, clamped into them: a
    prefetch past the union (or into an empty one) still reads inside the
    weights."""
    u = fx.min(fx.max(u, 0), c["local"] - 1)
    return uniform(fx.min(fx.max(fx.ptr_load(c["rt"]["expert"] + u), 0), _nx(c) - 1))


def ug_loads(c, task, live=None):
    """Task `task`'s w1 operands for this wave (row group 2 g + wave % 2, K
    quarter wave / 2) and its scale words (a word two steps); none read
    unless `live`."""
    lane, wave, a = c["lane"], c["wave"], c["args"]
    u, g = task // UG_GROUPS, task % UG_GROUPS
    e = _expert(c, u)
    nx = _nx(c)
    nw = L.w1_expert_bytes()
    # bounded: a stray offset reads zeros, never past the weights
    r_w = rsrc(a["w13"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w13s"], nx * I * (H // 32))
    rg = 2 * g + wave % 2
    st0 = (wave // 2) * UG_STEPS
    tiles = [
        _ld4(r_w, L.fp4_tile_dword(rg, H, st0 + i, lane), CM_NT, live)
        for i in range(UG_STEPS)
    ]
    words = [
        _ld1(r_s, L.scale_dword(e, I, H, rg, st0 + 2 * i, lane), 0, live)
        for i in range(UG_STEPS // 2)
    ]
    # one VMEM instruction each, `UG_LOADS` in all (`xq_wait` and the w2_rows
    # mask publish in `ug_task` count on it)
    assert len(tiles) + len(words) == UG_LOADS
    return tiles, words


@traced
def ug_task(c, task, ops, half, close):
    """Task (slot u, column group g): the gate rows x every token's x ->
    relu2 -> MXFP8 -> INTER / INTERS of each pick of u's expert. At s <= 16 it
    reduces in `red` half `half`; the CTA's next task uses the other, so only
    its last task (`close`) ends with a barrier before `red` is reused. With
    `w2_rows` it also publishes its slot's live-row mask (`rows_down`)."""
    s, tid, lane, wave, red, rt, sp = (
        c["S"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["rt"],
        c["s_pad"],
    )
    nt = L.ntiles(s)
    if const_expr(nt == 1):
        red = red + half * (WAVES * 64 * 4)
    tiles, words = ops
    u, g = task // UG_GROUPS, task % UG_GROUPS
    gg = lane // 16
    st0 = (wave // 2) * UG_STEPS
    accs = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(nt)]
    if const_expr(s <= TILE_M):
        t = fx.min(lane % 16, s - 1)
        xl = c["xq_lds"]
        sbase = s * XQ_PITCH // 4
        for i in range_constexpr(UG_STEPS):
            st = st0 + i
            at = (t * XQ_PITCH + st * 128 + 16 * gg) // 4
            lo = fx.Vector(
                fx.ptr_load(xl + at, result_type=fx.Vector.make_type(4, fx.Int32))
            )
            hi = fx.Vector(
                fx.ptr_load(
                    xl + (at + 16), result_type=fx.Vector.make_type(4, fx.Int32)
                )
            )
            xb = fx.Vector.from_elements(
                [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
            )
            sb = _code(fx.ptr_load(xl + (sbase + t * (H // 128) + st)), gg)
            sa = _code(words[i // 2], L.scale_byte(wave % 2, i % 2))
            accs[0] = mfma_a4b8(tiles[i], xb, accs[0], sa, sb)
    else:
        r_x = rsrc(c["xq"], s * H)
        r_xs = rsrc(c["xqs"], s * H // 32)
        for i in range_constexpr(UG_STEPS):
            st = st0 + i
            sa = _code(words[i // 2], L.scale_byte(wave % 2, i % 2))
            for tm in range_constexpr(nt):
                t = fx.min(tm * TILE_M + lane % 16, s - 1)
                at = (t * H + st * 128 + 16 * gg) // 4
                lo = _ld4(r_x, at, 0)
                hi = _ld4(r_x, at + 16, 0)
                xb = fx.Vector.from_elements(
                    [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
                )
                sb = _code(_ld1(r_xs, t * (H // 128) + st, 0), gg)
                accs[tm] = mfma_a4b8(tiles[i], xb, accs[tm], sa, sb)
    # thread: token tid / 32, column tid % 32 (row group h = column / 16)
    ti = tid // 32
    col = tid % 32
    for tm in range_constexpr(nt):
        fx.ptr_store(accs[tm], red + (wave * 64 + lane) * 4)
        if const_expr(c["w2_rows"]):
            # the CTA's previous task's INTER / INTERS stores are done before
            # its mask goes out: vmcnt counts a wave's vector loads and stores
            # together and retires them in issue order (gfx9), and since those
            # stores the wave has issued only the next task's prefetch
            # (`UG_LOADS`); the last task has none
            rocdl.s_waitcnt(vmcnt=0 if close else UG_LOADS)
        gpu.barrier()
        if const_expr(c["w2_rows"]):
            _publish_mask(c, task - BLOCKS, 1 - half, task >= BLOCKS)
        t_cnt = min(TILE_M, s - tm * TILE_M)
        v = fx.Float32(0.0)
        for kq in range_constexpr(4):
            v = v + _red_at(red, 2 * kq + col // 16, col % 16, fx.min(ti, t_cnt - 1))
        v = fx.max(v, fx.Float32(0.0))
        v = v * v
        amax = v
        for off in range_constexpr(5):
            amax = xred(amax, 1 << off, fx.max)
        code = e8m0(amax)
        pair = fp8x2(v, xshfl(v, 1), code)
        # sign bits clear even for a NaN (`inter_ready`)
        word = (pair | (xshfl(pair, 2) << 16)) & 0x7F7F7F7F
        tg = tm * TILE_M + ti
        k = pick_index(rt, fx.min(u, c["local"] - 1) * sp + fx.min(tg, s - 1))
        if (ti < t_cnt) & (k >= 0):
            pick = tg * TOPK + k
            if col % 4 == 0:
                bo.buffer_store(
                    word,
                    rsrc(c["inter"], s * TOPK * I),
                    (pick * I + g * UG_COLS + col) // 4,
                    cache_modifier=CM_DEV,
                )
            if col == 0:
                bo.buffer_store(
                    code,
                    rsrc(c["inters"], s * TOPK * INTERS_WORDS * 4),
                    pick * INTERS_WORDS + g,
                    cache_modifier=CM_DEV,
                )
        # no ready flag: INTER is its own (`inter_ready`)
        if const_expr(c["w2_rows"]):
            live = (ti < t_cnt) & (k >= 0) & ((pair & 0x7F) != 0)
            _stage_mask(c, live, half, close)
        if const_expr(nt > 1 or close):
            gpu.barrier()
    if const_expr(c["w2_rows"] and close):
        _publish_mask(c, task, half)


def _stage_mask(c, live, half, close):
    """`rows_down`'s mask: this wave's live columns (two tokens) ->
    `msk[half][wave]` (every lane stores the same word: no branch in ug's
    loop); the last task first waits for its own INTER / INTERS stores, as
    its mask goes out at its close barrier."""
    bal = ballot(live)
    word = bal.to(fx.Int32) | (bal >> 32).to(fx.Int32)
    if const_expr(close):
        rocdl.s_waitcnt(vmcnt=0)
    fx.ptr_store(word, c["dn_msk"] + (half * WAVES + c["wave"]))


def _publish_mask(c, task, half, ok=True):
    """Task `task`'s mask (every wave's `_stage_mask`, past a barrier) ->
    DMASK[task] (task = slot GROUPS + group), from thread 0: the other
    threads' stores fall past the region (no branch in ug's loop)."""
    base = c["msk_addr"] + half * (4 * WAVES)
    lo, hi = lds_read(base, 4), lds_read(base + 16, 4)
    w = lo[0]
    for x in [lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]:
        w = w | x
    nbytes = c["dmask_bytes"]
    at = ((c["tid"] == 0) & ok).select(task * 2, fx.Int32(nbytes // 4))
    bo.buffer_store(
        fx.Vector.from_elements([w, c["dn_tag"]], fx.Int32),
        rsrc(c["dmask"].value, nbytes),
        at,
        cache_modifier=CM_DEV,
    )


def _red_at(red, w, r, t):
    """Row r, token t of wave w's MFMA tile in `red`."""
    return fx.ptr_load(red + ((w * 64 + 16 * (r // 4) + t) * 4 + r % 4))


def _scalar_bases(c):
    """`c` with the weight bases through opaque scalar copies: under SGPR
    pressure the kernel-argument tuple they come from is spilled whole and
    would be reloaded on every task."""
    a = c["args"]
    return {**c, "args": {**a, "w13": sfresh64(a["w13"]), "w13s": sfresh64(a["w13s"])}}


@traced
def run_ug(c, nu):
    """The union's ug tasks over every CTA, from CTA 255 down; the next task's
    weights in flight under this one's MFMAs (the first ones under the x copy
    into LDS), and under the CTA's last task the first down slot's w2 tiles
    and scale words instead (returned for `run_down`)."""
    if const_expr(c["w2_rows"]):
        c = _scalar_bases(c)
    total = nu * UG_GROUPS
    last = total - 1
    task = c["bid"]
    if const_expr(c["S"] <= TILE_M):
        xq_to_lds(c)
    ops = ug_loads(c, fx.max(fx.min(task, last), 0), task < total)
    if const_expr(c["S"] <= TILE_M):
        xq_wait(UG_LOADS)
    half = fx.Int32(0)
    while task + BLOCKS < total:
        nxt = ug_loads(c, task + BLOCKS)
        ug_task(c, task, ops, half, close=False)
        half = 1 - half
        ops = nxt
        task = task + BLOCKS
    # (`rows_down` loads its weights itself)
    w0 = None if c["w2_rows"] else down_wloads(c, fx.Int32(0), nu > 0)
    if task < total:
        ug_task(c, task, ops, half, close=True)
    return w0


# ---------------------------------------------------------------- down
def _load_inter_tile(c, u, tm, live_u=None):
    """Load `DN_STEPS` of INTER/INTERS for token tile `tm` of slot `u` (none
    read unless `live_u`)."""
    s, lane, wave, rt, sp = c["S"], c["lane"], c["wave"], c["rt"], c["s_pad"]
    st0 = wave * DN_STEPS
    gg = lane // 16
    ti = lane % 16
    tg = fx.min(tm * TILE_M + ti, s - 1)
    slots = c["slots"]
    k = pick_index(rt, fx.min(fx.max(u, 0), slots - 1) * sp + tg)
    live = (k >= 0) & (tm * TILE_M + ti < s)
    if const_expr(live_u is not None):
        live = live & live_u
    pick = tg * TOPK + fx.max(k, 0)
    r_i = rsrc(c["inter"], s * TOPK * I)
    r_is = rsrc(c["inters"], s * TOPK * INTERS_WORDS * 4)
    xs = []
    for i in range(DN_STEPS):
        at = (pick * I + (st0 + i) * 128 + 16 * gg) // 4
        cm = c["inter_cm"]
        lo = _ld4(r_i, at, cm, live)
        hi = _ld4(r_i, at + 16, cm, live)
        sb = _ld1(r_is, pick * INTERS_WORDS + 4 * (st0 + i) + gg, cm, live)
        xs.append((lo, hi, sb))
    return xs


# INTER is its own ready tag: ReLU² output is non-negative (`ug_task` clears the
# sign bit a NaN could carry), and a re-armed word has every bit set
TAG_DATA = -0x7F7F7F80  # 0x80808080: every e4m3 byte's sign bit
TAG_SENT = -1  # a re-armed INTER / INTERS word


def _inter_flat(xs):
    w = []
    for lo, hi, sb in xs:
        w += [lo[d] for d in range(4)] + [hi[d] for d in range(4)] + [sb]
    return fx.Vector.from_elements(w, fx.Int32)


def _inter_unflat(v, n):
    return [
        (
            fx.Vector.from_elements([v[9 * i + d] for d in range(4)], fx.Int32),
            fx.Vector.from_elements([v[9 * i + 4 + d] for d in range(4)], fx.Int32),
            v[9 * i + 8],
        )
        for i in range(n)
    ]


@traced
def _inter_tile_ready(c, u, tm, xs=None):
    """Slot u's INTER operands of token tile `tm` (`_load_inter_tile`; `xs`:
    loaded already) re-loaded until no byte carries the sentinel's sign bit
    and no scale word has bits above its e8m0 code: a wave waits only on the
    ug tasks that wrote its K eighth."""
    n = DN_STEPS

    def load_all():
        return _inter_flat(_load_inter_tile(c, u, tm))

    def pending(v):
        d = v[0]
        sbs = v[8]
        for i in range_constexpr(n):
            for e in range_constexpr(8):
                if const_expr(i or e):
                    d = d | v[9 * i + e]
            if const_expr(i):
                sbs = sbs | v[9 * i + 8]
        return ((d & fx.Int32(TAG_DATA)) != 0) | ((sbs & fx.Int32(-256)) != 0)

    v = _spin(load_all, pending, first=None if xs is None else _inter_flat(xs))
    return _inter_unflat(v, n)


def inter_ready(c, u, ops):
    """`down_loads`' `ops` of slot u with its INTER tile ready (at s > 16
    `down_slot` waits on each tile itself)."""
    if const_expr(c["S"] > TILE_M):
        return ops
    return (*ops[:-1], _inter_tile_ready(c, u, 0, ops[-1]))


@traced
def stage_inter_rearm(c, k, n):
    """This rank's INTER / INTERS of the launch's picks (TPX: and its HSX)
    := the sentinel, on CTA k of n, once `out` is complete on this rank (every
    down on this rank has read them by then); the next writer runs in a later
    launch (TPX: a peer's, after this rank's next AR1 push)."""
    s, tid = c["S"], c["tid"]
    F.wait_out(c)
    sent = fx.Vector.filled(4, TAG_SENT, fx.Int32)
    regions = [
        (c["inter"], s * TOPK * I),
        (c["inters"], s * TOPK * INTERS_WORDS * 4),
    ]
    if const_expr(c["tpx"]):
        regions.append((c["hsx"], s * L.SHARED_INTER * 2))
    for base, nbytes in regions:
        n16 = nbytes // 16
        r = rsrc(base, nbytes)
        for q in range_constexpr(-(-n16 // (n * THREADS))):
            e = (q * n + k) * THREADS + tid
            if e < n16:
                bo.buffer_store(sent, r, e * 4, cache_modifier=c["inter_cm"])


def down_loads(c, u, live=None):
    """Slot u's operands for both row groups of this CTA (bid, bid + BLOCKS)
    in this wave's K eighth: w2 tiles + scale words, and for s <= 16 its picks'
    INTER loaded once and shared across both row groups (none read unless
    `live`)."""
    xs0 = _load_inter_tile(c, u, 0, live) if c["S"] <= TILE_M else ()
    return (*down_wloads(c, u, live), xs0)


def down_wloads(c, u, live=None):
    """`down_loads`' w2 tiles and scale words (they do not wait on INTER)."""
    bid, lane, wave, a = c["bid"], c["lane"], c["wave"], c["args"]
    e = _expert(c, u)
    nx = _nx(c)
    nw = L.w2_expert_bytes()
    r_w = rsrc(a["w2"] + fx.Int64(e) * nw, nw)
    r_s = rsrc(a["w2s"], nx * H * (I // 32))
    st0 = wave * DN_STEPS
    rg0, rg1 = bid, bid + BLOCKS
    tiles0 = [
        _ld4(r_w, L.fp4_tile_dword(rg0, I, st0 + i, lane), CM_NT, live)
        for i in range(DN_STEPS)
    ]
    tiles1 = [
        _ld4(r_w, L.fp4_tile_dword(rg1, I, st0 + i, lane), CM_NT, live)
        for i in range(DN_STEPS)
    ]
    words0 = [
        _ld1(r_s, L.scale_dword(e, H, I, rg0, st0 + 2 * i, lane), 0, live)
        for i in range(DN_STEPS // 2)
    ]
    words1 = [
        _ld1(r_s, L.scale_dword(e, H, I, rg1, st0 + 2 * i, lane), 0, live)
        for i in range(DN_STEPS // 2)
    ]
    return tiles0, tiles1, words0, words1


@traced
def down_slot(c, u, ops, rgs=None, j=None):
    """Both row groups (bid, bid + BLOCKS; `rgs`) of slot u on ONE read of
    INTER: w2 x INTER -> bf16 y (packed pairs) -> LDS `y[j][0..1]` (j = u by
    default); writes per-token sum of squares over all 32 rows into
    `ssq_lds`."""
    s, bid, tid, lane, wave, red, sp = (
        c["S"],
        c["bid"],
        c["tid"],
        c["lane"],
        c["wave"],
        c["red"],
        c["s_pad"],
    )
    nt = L.ntiles(s)
    tiles0, tiles1, words0, words1, xs0 = ops
    rg0, rg1 = (bid, bid + BLOCKS) if rgs is None else rgs
    xs_u = u
    u = u if j is None else j
    red_stride = WAVES * 64 * 4
    pairs = c["dn_pairs"]
    if const_expr(pairs):
        # consecutive slots alternate two `red` pairs, and no barrier closes a
        # slot: each wave counts its partials in (arrivals of pair u % 2), only
        # the waves holding output rows wait for all of them and reduce, then
        # count out; a wave reuses a pair once its last reduction counted out
        nred = -(-ROWS * s // 64)
        rnd = u // 2
        red = red + (u % 2) * (2 * red_stride)
        arr = lds_addr(c["dnc"]) + (u % 2) * 4
        done = arr + 8
        nthr = 64 * nred  # the waves holding output rows
    else:
        nthr = ROWS * TILE_M
    for tm in range_constexpr(nt):
        xs = xs0 if const_expr(s <= TILE_M) else _inter_tile_ready(c, xs_u, tm)
        acc0 = fx.Vector.filled(4, 0.0, fx.Float32)
        acc1 = fx.Vector.filled(4, 0.0, fx.Float32)
        for i in range_constexpr(DN_STEPS):
            lo, hi, sb = xs[i]
            xb = fx.Vector.from_elements(
                [lo[d] for d in range(4)] + [hi[d] for d in range(4)], fx.Int32
            )
            sa0 = _code(words0[i // 2], (i % 2) * 2 + rg0 % 2)
            sa1 = _code(words1[i // 2], (i % 2) * 2 + rg1 % 2)
            acc0 = mfma_a4b8(tiles0[i], xb, acc0, sa0, sb)
            acc1 = mfma_a4b8(tiles1[i], xb, acc1, sa1, sb)
        t_cnt = min(TILE_M, s - tm * TILE_M)
        if const_expr(s <= TILE_M):
            # Dual red buffer (16 KB): both row groups reduced in one pass
            if const_expr(pairs):
                lds_wait_ge(done, rnd * nred)
            fx.ptr_store(acc0, red + (wave * 64 + lane) * 4)
            fx.ptr_store(acc1, red + (red_stride + (wave * 64 + lane) * 4))
            if const_expr(pairs):
                if lane == 0:
                    lds_signal(arr)
                if wave < nred:
                    lds_wait_ge(arr, (rnd + 1) * WAVES)
            else:
                gpu.barrier()
            sq = fx.Float32(0.0)
            if tid < nthr:
                tt, r = tid // ROWS, tid % ROWS
                tc = fx.min(tt, t_cnt - 1)
                y0 = bf16_round(row_sum(red, r, tc))
                y0_hi = xshfl(y0, 1)
                y1 = bf16_round(row_sum(red + red_stride, r, tc))
                y1_hi = xshfl(y1, 1)
                if r % 2 == 0:
                    fx.ptr_store(
                        bf16_pair(y0, y0_hi).bitcast(fx.Int32),
                        c["y_lds"]
                        + (
                            ((u * 2 + 0) * (ROWS // 2) + (r // 2)) * sp
                            + tm * TILE_M
                            + tt
                        ),
                    )
                    fx.ptr_store(
                        bf16_pair(y1, y1_hi).bitcast(fx.Int32),
                        c["y_lds"]
                        + (
                            ((u * 2 + 1) * (ROWS // 2) + (r // 2)) * sp
                            + tm * TILE_M
                            + tt
                        ),
                    )
                sq = y0 * y0 + y1 * y1
            for off in range_constexpr(4):
                sq = xred(sq, 1 << off, lambda a, b: a + b)
            if (tid < nthr) & (tid % ROWS == 0):
                fx.ptr_store(sq, c["ssq_lds"] + (u * sp + tm * TILE_M + tid // ROWS))
            if const_expr(pairs):
                if (wave < nred) & (lane == 0):
                    lds_signal(done)
            else:
                gpu.barrier()
        else:
            # Single red buffer (8 KB) to stay <= 160 KB LDS at s=32, local=64
            sq = fx.Float32(0.0)
            for part, acc in ((0, acc0), (1, acc1)):
                fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
                gpu.barrier()
                if tid < ROWS * TILE_M:
                    tt, r = tid // ROWS, tid % ROWS
                    y = bf16_round(row_sum(red, r, fx.min(tt, t_cnt - 1)))
                    y_hi = xshfl(y, 1)
                    if r % 2 == 0:
                        fx.ptr_store(
                            bf16_pair(y, y_hi).bitcast(fx.Int32),
                            c["y_lds"]
                            + (
                                ((u * 2 + part) * (ROWS // 2) + (r // 2)) * sp
                                + tm * TILE_M
                                + tt
                            ),
                        )
                    sq = sq + y * y
                gpu.barrier()
            for off in range_constexpr(4):
                sq = xred(sq, 1 << off, lambda a, b: a + b)
            if (tid < ROWS * TILE_M) & (tid % ROWS == 0):
                fx.ptr_store(sq, c["ssq_lds"] + (u * sp + tm * TILE_M + tid // ROWS))


@traced
def _down_slots(c, nu, w0, fin):
    """`run_down`'s slots: slot 0's w2 from `w0`, each next slot's operands in
    flight under this one's MFMAs, and under the last slot's `fin()`'s loads
    (the next stage's weights; returned) instead of a dead prefetch."""
    u = fx.Int32(0)
    live = nu > 0
    ops = (*w0, _load_inter_tile(c, fx.Int32(0), 0, live) if c["S"] <= TILE_M else ())
    while u + 1 < nu:
        # slot u's INTER checked before the next slot's loads issue, so a
        # re-poll queues behind nothing newer than slot u's loads
        ops = inter_ready(c, u, ops)
        nxt = down_loads(c, u + 1)
        down_slot(c, u, ops)
        ops = nxt
        u = u + 1
    late = fin()
    if nu > 0:
        ops = inter_ready(c, u, ops)
        down_slot(c, u, ops)
    return late


@traced
def run_down(c, nu, w0, fin):
    """Both row groups of this CTA over every slot u = 0 .. nu - 1 (fused per
    slot so INTER is read once and next slot's w2 is in flight under 8 MFMAs;
    slot 0's w2 is `w0`, from `run_ug`); waits per slot on its INTER
    (`inter_ready`) so early CTAs overlap with the ug tail; each pick's
    partial sum of squares over the CTA's 32 rows -> `SSQE[pick][CTA]`.
    Returns `fin()`'s loads, issued under the last slot."""
    s, tid, bid, rt, local, sp = (
        c["S"],
        c["tid"],
        c["bid"],
        c["rt"],
        c["local"],
        c["s_pad"],
    )
    late = _down_slots(c, nu, w0, fin)
    gpu.barrier()
    # every pick of a slot's tokens: its CTA partial -> SSQE
    for q in range_constexpr(local * sp // THREADS):
        jj = tid + THREADS * q
        u, tt = jj // sp, jj % sp
        if (u < nu) & (tt < s):
            k = pick_index(rt, u * sp + tt)
            if k >= 0:
                v = fx.ptr_load(c["ssq_lds"] + (u * sp + tt))
                c["put"](c["ssqe"], (tt * TOPK + k) * BLOCKS + bid, v)
    return late


def local_pick(c, t, k):
    """(enorm row, union slot (ring only), whether this rank runs pick
    (t, k))."""
    e = fx.ptr_load(c["rt"]["route"] + (t * 2 * TOPK + k))
    if c["ring"]:
        return RG.pick_slot(c, e)
    le = e - c["rank"] * c["local"]
    return le, None, (le >= 0) & (le < c["local"])


@traced
def stage_enorm(c):
    """CTA p < S TOPK: pick p's 256 partials in CTA order -> its rstd -> RSTD p
    (picks to other ranks skipped)."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    p = c["bid"]
    t, k = p // TOPK, p % TOPK
    mine = local_pick(c, fx.min(t, s - 1), k)[2]
    if (p < s * TOPK) & mine:
        v = fx.Float32(0.0)
        if tid < BLOCKS:
            v = c["poll"]([(c["ssqe"], p * BLOCKS + tid, 1)])[0][0].bitcast(fx.Float32)
        v = wave_sum(v)
        if lane == 0:
            fx.ptr_store(v, red + wave)
        gpu.barrier()
        if tid == 0:
            tot = fx.ptr_load(red + 0)
            for w in range_constexpr(1, BLOCKS // 64):
                tot = tot + fx.ptr_load(red + w)
            c["put"](
                c["rstd"], p, hw_rsq(tot * fx.Float32(1.0 / H) + fx.Float32(c["eps"]))
            )
        gpu.barrier()


@traced
def stage_combine(c):
    """The CTA's rows (two row groups): bf16(y rstd scale_e) x the route
    weight, summed over each token's local picks in top-k order -> bf16
    partials -> every rank's AR3 (zeros for a token with no local pick)."""
    s, tid, bid, rt, sp = c["S"], c["tid"], c["bid"], c["rt"], c["s_pad"]
    a = c["args"]
    half_thr = (ROWS // 2) * s
    act = tid < 2 * half_thr
    tc = fx.min(tid, 2 * half_thr - 1)
    part = tc // half_thr
    rem = tc % half_thr
    t, rp = rem // (ROWS // 2), rem % (ROWS // 2)
    rgd = bid + BLOCKS * part
    ring = c["ring"]
    r_en = rsrc(a["enorm"], _nx(c) * H * 4)
    # every (pick, row) norm scale this thread needs, in flight before the
    # RSTD poll (out of range, so not read, for another rank's picks)
    scs = []
    for k in range_constexpr(TOPK):
        le, _, ok = local_pick(c, t, k)
        mine = act & ok
        scs.append(
            [
                fx.Float32(
                    bo.buffer_load(
                        r_en,
                        mine.select(
                            le * H + rgd * ROWS + 2 * rp + d, fx.Int32(0x1FFFFFFF)
                        ),
                        vec_width=1,
                        dtype=T.f32,
                    )
                )
                for d in range(2)
            ]
        )
    # every local pick's rstd -> LDS
    if tid < s * TOPK:
        tt, k = tid // TOPK, tid % TOPK
        if local_pick(c, tt, k)[2]:
            r = c["poll"]([(c["rstd"], tid, 1)])[0][0]
            fx.ptr_store(r.bitcast(fx.Float32), c["rstd_lds"] + tid)
    gpu.barrier()
    if act:
        acc = [fx.Float32(0.0), fx.Float32(0.0)]
        for k in range_constexpr(TOPK):
            le, u_r, loc = local_pick(c, t, k)
            if loc:
                u = u_r if const_expr(ring) else fx.ptr_load(rt["flag"] + le)
                r = fx.ptr_load(c["rstd_lds"] + (t * TOPK + k))
                wt = pick_weight(c, t, k)
                yw = fx.ptr_load(
                    c["y_lds"] + (((u * 2 + part) * (ROWS // 2) + rp) * sp + t)
                )
                ys = bf2_f32(yw)
                for d in range_constexpr(2):
                    acc[d] = acc[d] + bf16_round(ys[d] * r * scs[k][d]) * wt
        v0, v1 = bf16_round(acc[0]), bf16_round(acc[1])
        AR.push(c, "ar3", t, rgd * ROWS + 2 * rp, [v0, v1])
    gpu.barrier()
