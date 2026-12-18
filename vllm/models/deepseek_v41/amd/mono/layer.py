# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mono decode layer's two launches (README): K1 = the attention seam
(`stages.seam`: slice, gate, the norm into vLLM's MXFP8) + the attention front
(`attention.front`); K2 = the attention back (`attention.back`, wo_b pushed
to every rank) + the FFN seam (the TP sum folded in) + the MoE (`stages.moe`,
its all-reduce in-kernel too). A layer whose attention vLLM runs takes the FFN
launch instead: K2 with the attention back replaced by a push of vLLM's
unreduced wo_b output (`seam.stage_push`).

Tags: K1's hand-offs carry 2 e + 1, K2's 2 e + 2 (e: the launch pair's epoch,
moved on by K2's CTA 0 at its end), so K2's seam may reuse K1's seam regions.
Peer regions alternate by e's parity; every rank runs the same launches, so
the epochs agree across ranks.
"""

import functools
from dataclasses import dataclass
from typing import cast

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T

from .attention import back as mb_back
from .attention import front as mb_front
from .attention.device import (
    BLOCKS,
    CM_DEV,
    THREADS,
    DualBase,
    gstore,
    kernel_symbol,
    memrealtime,
    rsrc,
)
from .attention.plan import (
    COPIES,
    HIDDEN,
    WINDOW,
    Dims,
    back_scratch,
    flag_stride,
    front_scratch,
    index_qx_bytes,
)
from .common.arch import GFX942
from .common.mx import udiv
from .common.ops import bf16_pair, butterfly, fp8_pack4, fresh, peer_bases, traced
from .common.plan import first_task, key_tuple
from .common.sync import Mailbox, dense_put, preg, sreg
from .sources import SOURCES
from .stages import gemv as stages_gemv
from .stages import moe, seam
from .stages.dims import Dims as StageDims
from .stages.moe_shape import EXPERTS, SORT_NETS, TOPK, MoeBuild, route_shape

_STREAM = fx.Stream(None)
MAX_TOKENS = 48
# routed experts and top-k of the DSpark draft's layers, on the tuned paths at
# TP4 / TP8
DRAFT_ROUTING = (128, 3)
# At TP4 the tp4_tuned extras (tag-free peer words, a shorter pre-MoE chain,
# `MonoBuild.tp4_tuned`) serve steps of up to this many rows (1 - 4 requests
# with 5 DSpark drafts); wider steps keep the plain tuned build.
TP4_TUNED_MAX_ROWS = 24
X_WORDS = HIDDEN // 4
X_GROUPS = HIDDEN // 32
SLICES = seam.SLICES  # 160
# K1's MXFP8 x and the MoE's: plain words in both, the same size, so the two
# launches share the MoE's (placed later); any other name is one region, so a
# word is never a tag to one launch and data to another
SHARED_REGIONS = ("x8", "x8s")
# the MoE's ug queue, down arrival count and down unit queue, a word a slot
COUNTERS = ("ugq", "dq") if GFX942 else ("ugq", "dq", "dnq")
COUNTER_WORDS = len(COUNTERS) * 256
# the epoch buffer, in words: the epoch, a mark a CTA (back.EPOCH_MARKS), then on
# lines of their own the MoE's counters
EPOCH_COUNTERS = -(-(mb_back.EPOCH_MARKS + BLOCKS) // 64) * 64
EPOCH_WORDS = EPOCH_COUNTERS + COUNTER_WORDS
# A timeline build of K2 stamps the clock into one record of K2_POINTS i64 a
# CTA. The attention back uses points 0 .. BACK_POINTS - 1. The FFN seam's
# three task loops (push, reduce and slice, then gate, then norm; a tuned seam
# runs the norms before the gates) end at the next three points, and the MoE's
# seven stages (moe.TL_STAGES) at the seven
# after those. The last points (moe.TL_UG_POINTS) split the ug stage of a
# step with one token tile.
K2_SEAM_POINT = mb_back.BACK_POINTS
K2_POINTS = K2_SEAM_POINT + 3 + len(moe.TL_STAGES) + len(moe.TL_UG_POINTS)


def _reread_cached(body):
    """Trace a tp4_tuned build's re-read weight streams (router gate, routed
    e8m0 scales, shared and seam FP8 GEMV rows) with the default cache policy:
    the NT hint bypasses the MALL, so a second reader misses. Routed FP4 tiles
    (`common.mx`, read once) and every other build keep NT."""

    @functools.wraps(body)
    def run(key, *args, **kwargs):
        if not key.tp4_tuned:
            return body(key, *args, **kwargs)
        mods = (moe, stages_gemv)
        saved = [m.CM_NT for m in mods]
        for m in mods:
            vars(m)["CM_NT"] = 0
        try:
            return body(key, *args, **kwargs)
        finally:
            for m, nt in zip(mods, saved):
                vars(m)["CM_NT"] = nt

    return run


@dataclass(frozen=True, slots=True)
class MonoBuild:
    tokens: int
    tp: int
    ratio: int  # the layer's compress ratio (its attention's key sources)
    timeline: bool = False
    # K1's seam folds the previous layer's output into the residual; off for a
    # residual that arrives settled (the first layer, after an Engram)
    fold: bool = True
    # the layer selects its own top-k (an index source): K1 hands its normed
    # input and qr out for vLLM's indexer, K2 builds the key table
    index: bool = False
    # a layer of the DSpark draft: its routed experts and top-k, the FP4 groups
    # of an ug task, and the width of its (non-causal) SWA index rows. On
    # gfx942 a draft layer takes only the FFN launch, built with its routed
    # experts and top-k.
    experts: int = EXPERTS
    topk: int = TOPK
    ug_groups: int = 2
    swa_width: int = WINDOW
    # the generic code where the tuned paths would apply (the tests' reference)
    generic: bool = False
    # plain fp8 KV rows (--kv-cache-dtype fp8_e4m3) and fp8 q, with fp8 MFMAs in
    # the attention (`back.stage_split_plain`), instead of fp8_ds_mla records
    plain_fp8_kv: bool = False
    # the FFN launch (`build_mono_ffn`): its MoE and scratch are the generic ones
    ffn: bool = False

    @property
    def tuned(self) -> bool:
        """A layer on gfx950 whose tuned paths are on (bit-exact against the
        generic ones): a target layer at TP2, or a target or DSpark draft layer
        at TP4 / TP8. No tuned path reads the compress ratio, so every ratio
        takes them. Its scratch layout is its own (`scratch_layout`)."""
        target = (self.experts, self.topk, self.swa_width) == (EXPERTS, TOPK, WINDOW)
        return (
            not GFX942
            and not self.generic
            and not self.ffn
            and (
                (self.tp == 2 and target and self.ug_groups == 2)
                or (
                    self.tp in (4, 8)
                    and self.ug_groups in (1, 2)
                    and (target or (self.experts, self.topk) == DRAFT_ROUTING)
                )
            )
            # the shared offload needs that many CTAs (``moe.DSH_RANKS``)
            and moe.DSH_RANKS <= BLOCKS
        )

    @property
    def tp4_tuned(self) -> bool:
        """The tuned build of a target compress-ratio-2 layer at TP4, for steps of
        up to `TP4_TUNED_MAX_ROWS` rows: its FFN seam and MoE all-gathers move
        tag-free words, and the serial chain in front of the MoE is shortened
        (all bit-exact against the generic code). Other tuned builds at TP4
        (ratios 0 and 1, the DSpark draft, wider steps) keep the plain tuned build."""
        return (
            self.tuned
            and self.tp == 4
            and self.tokens <= TP4_TUNED_MAX_ROWS
            and self.ratio == 2
            and (self.experts, self.topk, self.ug_groups, self.swa_width)
            == (EXPERTS, TOPK, 2, WINDOW)
        )

    @property
    def dense_seam(self) -> bool:
        """The FFN seam's peer all-gather moves tag-free words: every layer's K2
        and the FFN launch at TP4, for steps of up to `TP4_TUNED_MAX_ROWS` rows."""
        return self.tuned_seam and self.tp == 4 and self.tokens <= TP4_TUNED_MAX_ROWS

    @property
    def tuned_front(self) -> bool:
        from vllm.platforms.rocm import get_cdna_version

        return self.tuned or (
            get_cdna_version() == 4 and not self.generic and self.tp in (4, 8)
        )

    @property
    def tuned_seam(self) -> bool:
        """K2's and the FFN launch's FFN seam: tuned wherever K1 is (on the
        generic scratch layout at TP4 / TP8)."""
        return self.tuned_front

    @property
    def fast(self) -> bool:
        """gfx942's generic target builds take the arch-independent parts of
        the tuned paths: the fused seam reduce / slice (per-tile mixes, so the
        generic 64 KB scratch stays), the batched polls, the norm's preloaded
        weights, the MoE's gate / shared weights in flight before x's wait.
        Bit-exact against the generic code."""
        return (
            GFX942
            and not self.generic
            and not self.plain_fp8_kv
            and self.tp in (4, 8)
            and (self.experts, self.topk, self.ug_groups, self.swa_width)
            == (EXPERTS, TOPK, 2, WINDOW)
        )


def _moe_key(key: MonoBuild) -> MoeBuild:
    return MoeBuild(
        tokens=key.tokens,
        experts=key.experts,
        topk=key.topk,
        tp=key.tp,
        ug_groups=key.ug_groups,
        tuned=key.tuned,
        fast=key.fast,
    )


def _ffn_symbol_params(key: MonoBuild) -> dict:
    """The FFN launch's symbol parameters. The timeline flag tells a timeline
    build apart, as in K1's and K2's symbols. The draft's build adds its
    expert count, so that a profile tells the two FFN launches apart."""
    params = dict(s=key.tokens, tp=key.tp, tl=key.timeline)
    if key.experts != EXPERTS:
        params["e"] = key.experts
    return params


def _front_key(key: MonoBuild):
    return mb_front.FrontBuild(
        key.tokens,
        key.tp,
        key.ratio,
        key.timeline,
        key.swa_width,
        key.tuned_front,
        key.plain_fp8_kv,
        key.fast,
    )


def _symbol_params(key: MonoBuild) -> dict:
    """The kernel symbol's draft-only parameters and the KV format (none for
    a target layer over fp8_ds_mla records)."""
    out: dict[str, int | str] = {}
    if key.experts != EXPERTS:
        out["e"] = key.experts
    if key.topk != TOPK:
        out["k"] = key.topk
    if key.ug_groups != 2:
        out["g"] = key.ug_groups
    if key.swa_width != WINDOW:
        out["w"] = key.swa_width
    if key.plain_fp8_kv:
        out["kv"] = "fp8"
    return out


def _fast(tp: int, experts: int, topk: int, ug_groups: int) -> bool:
    """`MonoBuild.fast` from the dims a runner's scratch allocation carries (the
    runner passes no build): a gfx942 target layer's scratch takes the tuned
    flags' copies (`attention.plan.back_scratch`'s `fcopy`)."""
    return GFX942 and tp in (4, 8) and (experts, topk, ug_groups) == (EXPERTS, TOPK, 2)


def _back_key(key: MonoBuild):
    return mb_back.BackBuild(
        key.tokens,
        key.tp,
        key.ratio,
        key.timeline,
        key.tuned,
        key.plain_fp8_kv,
        # the window's keys in one split chunk: no combine stage
        fuse=not GFX942
        and key.ratio == 0
        and not key.index
        and key.swa_width == WINDOW
        and key.tp in (4, 8)
        and mb_back.chunk_keys(Dims(key.tp), key.tokens) >= WINDOW,
        fast=key.fast,
    )


def scratch_layout(
    s: int,
    tp: int,
    experts: int = EXPERTS,
    topk: int = TOPK,
    ug_groups: int = 2,
    tuned: bool = False,
    front: bool = False,
    fast: bool = False,
) -> dict:
    """Every region of step width s's launches -> (byte offset, bytes), disjoint:
    K1's front and seam, K2's back, the MoE's regions, the normed rows and their
    flags. Each width has a scratch of its own (`DSV41MonoLayer.scratch`):
    under another width's layout a mailbox pair's tag word could be plain data,
    which a poll may take for a current tag. The MoE's counters, whose slots
    outlive a step width, are in the epoch buffer. The MoE regions follow the
    runner's routing and FP4 groups of an ug task: with one group a task (the
    DSpark draft's runner) the ug flags take twice the room of two groups.
    `tuned`: a tuned build's layout (`MonoBuild.tuned`), in a scratch of its
    own."""
    d = Dims(tp)
    out: dict = {}
    off = 0

    def place(regions):
        nonlocal off
        base = off
        for name, (o, n) in regions.items():
            assert name not in out or name in SHARED_REGIONS, name
            out[name] = (base + o, n)
        off = max(off, base + max(o + n for o, n in regions.values()))
        off = -(-off // 256) * 256

    place(front_scratch(s, d, tuned or front, fast))
    place(seam.scratch_layout(s))
    place(back_scratch(s, d, start=0, tuned=tuned, fcopy=fast))
    mkey = MoeBuild(
        tokens=s,
        experts=experts,
        topk=topk,
        tp=tp,
        ug_groups=ug_groups,
        tuned=tuned,
        fast=fast,
    )
    regions = moe.scratch_layout(mkey).items()
    mr = {n: v for n, v in regions if n not in COUNTERS}
    lo = min(o for o, _ in mr.values())
    place({n: (o - lo, n_) for n, (o, n_) in mr.items()})
    xstride = -(-s // 16) * 16  # the polled x flags' copy stride (pairs)
    place(
        {
            "normed": (0, s * HIDDEN * 2),
            "xrdy_moe": (
                s * HIDDEN * 2 + 256,
                (COPIES * xstride if fast else s) * 8,
            ),
        }
    )
    place({"krdy": (0, s * 8)})
    place({"fmix": (0, s * seam.MIX * 8)})
    place({"qx8b": (0, index_qx_bytes(s))})
    return out


def scratch_bytes(
    s: int = MAX_TOKENS,
    tp: int = 2,
    experts: int = EXPERTS,
    topk: int = TOPK,
    ug_groups: int = 2,
    tuned: bool = False,
    front: bool = False,
) -> int:
    layout = scratch_layout(
        s,
        tp,
        experts,
        topk,
        ug_groups,
        tuned,
        front,
        _fast(tp, experts, topk, ug_groups),
    )
    return max(o + n for o, n in layout.values())


def _layout(key: MonoBuild) -> dict:
    return scratch_layout(
        key.tokens,
        key.tp,
        key.experts,
        key.topk,
        key.ug_groups,
        key.tuned,
        key.tuned_front,
        key.fast,
    )


def peer_half_bytes(tp: int) -> int:
    """One parity's peer regions: the attention's partials, then the MoE's."""
    return seam.attn_peer_bytes(MAX_TOKENS, tp) + moe.peer_bytes(MAX_TOKENS, tp)


def dense_bytes(tp: int) -> int:
    """One parity's tag-free ATTN (and, the same size, FFN) region: the tagged
    region's pairs as single words."""
    return seam.attn_peer_bytes(MAX_TOKENS, tp) // 2


def peer_alloc_bytes(tp: int) -> int:
    """The runner's peer buffer: both parities' tagged halves, then at TP4 each
    parity's tag-free ATTN and FFN regions (`dense_shift`)."""
    return 2 * peer_half_bytes(tp) + (4 * dense_bytes(tp) if tp == 4 else 0)


def dense_shift(tp: int, ep):
    """Bytes from parity `ep`'s tagged base to its tag-free ATTN region (the FFN
    region follows it)."""
    half = peer_half_bytes(tp)
    return fx.Int64(2 * half) + fx.Int64(ep & 1) * fx.Int64(2 * dense_bytes(tp) - half)


def _late_gates(key: MonoBuild) -> bool:
    """K1's FFN-seam gates (read by K2 only) run on their CTAs after the wqkv part
    where they do not fit on CTAs without one (`_k1_tasks`: past 16 rows): ahead
    of the part they held up its partials, and the norms and wq_b behind them."""
    return (
        key.tp4_tuned
        and mb_front.WQKV_TASKS * mb_front.WQKV_KPARTS + 2 * key.tokens > BLOCKS
    )


def _epoch(epoch):
    return fx.Int32(bo.buffer_load(rsrc(epoch), 0, vec_width=1, dtype=T.i32))


class _Once:
    """`f()` on the first call, the same value after."""

    def __init__(self, f):
        self.f, self.value, self.done = f, None, False

    def __call__(self):
        if not self.done:
            self.value, self.done = self.f(), True
        return self.value


# ---------------------------------------------------------------- K1


@traced
def store_x8(c, t, col, ys, live):
    """The attention seam's norm output (`seam.stage_norm`'s 8 columns at
    `col`) -> vLLM's MXFP8 of each 32 (the attention's input quant) -> the
    front's X8 / X8S, plain at device scope."""
    amax = abs(ys[0])
    for y in ys[1:]:
        amax = fx.max(amax, abs(y))
    code = moe.vllm_mx_code(butterfly(amax, (1, 2), fx.max))
    mul = ((254 - code) << 23).bitcast(fx.Float32)
    w0 = fp8_pack4(*[ys[i] * mul for i in range(4)])
    w1 = fp8_pack4(*[ys[4 + i] * mul for i in range(4)])
    if live:
        bo.buffer_store(
            fx.Vector.from_elements([w0, w1], fx.Int32),
            rsrc(c["x8"]),
            t * X_WORDS + col // 4,
            cache_modifier=CM_DEV,
        )
        if c["tid"] % 4 == 0:
            bo.buffer_store(
                code, rsrc(c["x8s"]), t * X_GROUPS + col // 32, cache_modifier=CM_DEV
            )


@traced
def publish_x8(c, t):
    """Token t's two XRDY flags (one a wqkv K half) once its X8 / X8S landed."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if const_expr(c["tuned"] or c.get("fast", False)):
        # every copy (``plan.COPIES``): thread 2 j + h copy j's flag of half h
        if c["tid"] < 2 * COPIES:
            at = c["tid"] // 2 * flag_stride(2 * c["S"]) + 2 * t + c["tid"] % 2
            c["mb"].put(c["xrdy"], at, fx.Int32(1))
    elif c["tid"] < 2:
        c["mb"].put(c["xrdy"], 2 * t + c["tid"], fx.Int32(1))
    gpu.barrier()


def _k1_tasks(key: MonoBuild):
    s = key.tokens
    NORM0 = SLICES  # the norms on the CTAs past the slices: the wqkv waits on them
    GATE0 = SLICES + s + (8 if key.fast and SLICES + 2 * s + 8 <= BLOCKS else 0)
    n_wqkv = mb_front.WQKV_TASKS * mb_front.WQKV_KPARTS
    if key.tuned_front and n_wqkv + 2 * s <= BLOCKS:
        # the gates on CTAs without a wqkv part (past the front's key-table /
        # qkv CTAs) while they fit: on a wqkv CTA a gate holds up its partials
        GATE0 = n_wqkv + s
    assert GATE0 + s <= BLOCKS
    return NORM0, GATE0


def _rls(tp: int) -> int:
    """The LDS row stride of the seam's `rl` / `fl`."""
    return seam.RL_STRIDE if tp in (4, 8) and not GFX942 else seam.KT


def _k1_lds(key: MonoBuild):
    s = key.tokens
    stride = _rls(key.tp)

    @fx.struct
    class SeamLds:
        red: fx.Array[
            fx.Float32,
            seam.red_words(
                s, key.tuned_front or (key.fast and len(seam.token_tiles(s)) <= 2)
            ),
            16,
        ]
        rl: fx.Array[fx.Float32, s * stride, 16]
        fl: fx.Array[fx.Float32, seam.MIX * stride, 16]

    return SeamLds, mb_front.front_lds(s, Dims(key.tp))


@_reread_cached
@traced
def _k1_body(
    key: MonoBuild, seam_view, front_view, A: dict, ep_of, tid=None, fused=None
):
    s, tp = key.tokens, key.tp
    layout = _layout(key)
    fkey = _front_key(key)
    NORM0, GATE0 = _k1_tasks(key)
    scratch = A["scratch"]
    bid = fx.block_idx.x
    sl = seam_view()
    ep = ep_of()
    tag = (ep << 1) + 1
    fargs = {
        "x": 0,
        "x_stride": 0,
        "wqkv": A["wqkv"],
        "wqkv_s": A["wqkv_s"],
        "qn_w": A["qn_w"],
        "kvn_w": A["kvn_w"],
        "wqb": A["wqb"],
        "wqb_s": A["wqb_s"],
        "cos_sin": A["cos_sin"],
        "pos": A["pos"],
        "slot": A["slot"],
        "swa": A["swa"],
        "swa_stride": A["swa_stride"],
        "swa_block": A["swa_block"],
        "q": A["q"],
        "swa_idx": A["swa_idx"],
        "swa_lens": A["swa_lens"],
        "comp_block": A["comp_block"],
        "comp_bt": A["comp_bt"],
        "bt_stride": A["bt_stride"],
        "topk": A["topk"],
        "t2r": A["t2r"],
        "kt": A["kt"],
        "klen": A["klen"],
        "qr_out": A["qr_out"],
        "kv_scale": A["kv_scale"],
        "q_scale_inv": A["q_scale_inv"],
    }
    flayout = {
        n: layout[n] for n in front_scratch(s, Dims(tp), key.tuned_front, key.fast)
    }
    if not GFX942:
        flayout["qx8b"] = layout["qx8b"]
    c = mb_front.front_context(fkey, front_view(), fargs, scratch, tag, flayout)
    if const_expr(tid is not None):
        c["tid"], c["lane"], c["wave"] = tid, tid % 64, tid // 64
    c["index"] = key.index
    c["qx"] = key.index and not GFX942  # K1 emits the MXFP8 qr bytes (gfx950)
    amb = Mailbox(tag)
    if const_expr(DUAL and key.tuned_seam and tp in DUAL_TPS):
        # K1's seam chain (slice -> gate -> norm) on the same dual zone
        _enable_dual(amb, layout, scratch, bid, only=("lin", "pmix"))
        if const_expr(_dual_offs(layout) is not None and "qkvp" in c):
            zone, local = cast(tuple, amb.dual)[:2]
            for r in ("qkvp", "qrdy", "fxrdy"):
                if const_expr(DUAL_SRC.get(r, r) in c):
                    c[DUAL_SRC.get(r, r)] = DualBase(zone, local, _dual_offs(layout)[r])
    if const_expr(tid is None):
        tid = fx.thread_idx.x
    ca = {
        "S": s,
        "tid": tid,
        "bid": bid,
        "lane": tid % 64,
        "wave": tid // 64,
        "rl": sl.rl.ptr,
        "fl": sl.fl.ptr,
        "rls": _rls(tp),
        "red": sl.red.ptr,
        "put": amb.put,
        "put_bf": amb.put_bf,
        "put_words": amb.put_words,
        "poll": amb.poll,
        "args": {
            "res_in": A["res_in"],
            "pend": A["pend"],
            "post_in": A["post_in"],
            "comb_in": A["comb_in"],
            "pre_in": A["pre_in"],
            "hc_fn": A["hc_fn"],
            "hc_scale": A["hc_scale"],
            "hc_base": A["hc_base"],
            "norm_w": A["attn_w"],
            "res_out": A["res_out"],
            "post_out": A["post_out"],
            "comb_out": A["comb_out"],
            "pre_out": A["pre_out"],
        },
        "d": StageDims(tp),
        "fold": key.fold,
        "tuned": key.tuned_front,
        "gate_dpp": key.tp4_tuned and s > 16,
        "fast": key.fast,
    }
    if const_expr(fused is not None):
        assert key.tuned_front and key.fold
        ca["fused"] = fused
    for region in ("lin", "pmix"):
        ca[region] = sreg(scratch, layout[region][0], region)
    if const_expr(key.timeline):
        c["tl"], c["tl_points"] = A["tl"], mb_front.FRONT_POINTS

    def seam_slice():
        for task in range(first_task(bid, 0), SLICES, BLOCKS):
            if const_expr((key.tuned_front or key.fast) and key.fold):
                # the fold and the slice fused, a thread's columns in
                # registers throughout (a fast build keeps ``slice_mix``'s
                # small LDS ``red``)
                seam.stage_reduce_slice(
                    ca,
                    task,
                    False,
                    key.tuned_front or (key.fast and len(seam.token_tiles(s)) <= 2),
                )
            else:
                seam.stage_slice(ca, task)
        gpu.barrier()

    def store(*v):
        store_x8(c, *v)
        if const_expr(key.index):
            store_normed(A["normed_out"], *v, wide=key.tuned_front)

    def gates():
        for t in range(first_task(bid, GATE0), s, BLOCKS):
            seam.stage_gate(ca, t)
        gpu.barrier()

    def seam_rest():
        for t in range(first_task(bid, NORM0), s, BLOCKS):
            # ``publish_x8`` drains and barriers before the flag, so this norm
            # needs no tail barrier of its own
            seam.stage_norm(ca, t, store, tail_barrier=False)
            publish_x8(c, t)
        if const_expr(not key.fast and not _late_gates(key)):
            gates()
        else:
            gpu.barrier()

    def late_gates():
        gpu.barrier()
        gates()

    def seam_gate():
        # The gate's outputs (the next step's mixes) nothing in this launch
        # waits on: past the q / kv norms, so it does not hold up the wqkv
        # partials (and qrdy) that the whole front's wq_b waits on.
        for t in range(first_task(bid, GATE0), s, BLOCKS):
            seam.stage_gate(ca, t)
        gpu.barrier()

    if const_expr(_late_gates(key)):
        c["after_wqkv_part"] = late_gates

    mb_front.run_front(
        c,
        fkey,
        bid,
        x8_given=True,
        before_wqkv=seam_slice,
        after_wqkv=seam_rest,
        after_qkv=seam_gate if key.fast else None,
    )


def build_mono_k1(key: MonoBuild):
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    SeamLds, FrontLds = _k1_lds(key)
    _k1_tasks(key)

    @fx.union
    class K1Lds:
        seam: SeamLds  # type: ignore[valid-type]
        front: FrontLds  # type: ignore[valid-type]

    name = kernel_symbol(
        "dsv41_mono_k1",
        s=s,
        tp=tp,
        r=key.ratio,
        tl=key.timeline,
        f=key.fold,
        i=key.index,
        **_symbol_params(key),
    )
    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k1(
        res_in: Int64,
        pend: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        attn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        wqkv: Int64,
        wqkv_s: Int64,
        qn_w: Int64,
        kvn_w: Int64,
        wqb: Int64,
        wqb_s: Int64,
        cos_sin: Int64,
        pos: Int64,
        slot: Int64,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        q: Int64,
        swa_idx: Int64,
        swa_lens: Int64,
        comp_block: Int32,
        comp_bt: Int64,
        bt_stride: Int32,
        topk: Int64,
        t2r: Int64,
        kt: Int64,
        klen: Int64,
        normed_out: Int64,
        qr_out: Int64,
        kv_scale: Int64,
        q_scale_inv: Int64,
        scratch: Int64,
        epoch: Int64,
        tl: Int64,
    ):
        _ = keyed
        lds = fx.SharedAllocator().allocate(K1Lds)
        A = dict(
            res_in=res_in,
            pend=pend,
            post_in=post_in,
            comb_in=comb_in,
            pre_in=pre_in,
            hc_fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            attn_w=attn_w,
            res_out=res_out,
            post_out=post_out,
            comb_out=comb_out,
            pre_out=pre_out,
            wqkv=wqkv,
            wqkv_s=wqkv_s,
            qn_w=qn_w,
            kvn_w=kvn_w,
            wqb=wqb,
            wqb_s=wqb_s,
            cos_sin=cos_sin,
            pos=pos,
            slot=slot,
            swa=swa,
            swa_stride=swa_stride,
            swa_block=swa_block,
            q=q,
            swa_idx=swa_idx,
            swa_lens=swa_lens,
            comp_block=comp_block,
            comp_bt=comp_bt,
            bt_stride=bt_stride,
            topk=topk,
            t2r=t2r,
            kt=kt,
            klen=klen,
            normed_out=normed_out,
            qr_out=qr_out,
            kv_scale=kv_scale,
            q_scale_inv=q_scale_inv,
            scratch=scratch,
            tl=tl,
        )
        _k1_body(
            key,
            lambda: lds.seam.peek(),
            lambda: lds.front.peek(),
            A,
            lambda: _epoch(epoch),
        )

    @flyc.jit
    def launch(
        res_in: Int64,
        pend: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        attn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        wqkv: Int64,
        wqkv_s: Int64,
        qn_w: Int64,
        kvn_w: Int64,
        wqb: Int64,
        wqb_s: Int64,
        cos_sin: Int64,
        pos: Int64,
        slot: Int64,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        q: Int64,
        swa_idx: Int64,
        swa_lens: Int64,
        comp_block: Int32,
        comp_bt: Int64,
        bt_stride: Int32,
        topk: Int64,
        t2r: Int64,
        kt: Int64,
        klen: Int64,
        normed_out: Int64,
        qr_out: Int64,
        kv_scale: Int64,
        q_scale_inv: Int64,
        scratch: Int64,
        epoch: Int64,
        tl: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k1(
            res_in,
            pend,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            attn_w,
            res_out,
            post_out,
            comb_out,
            pre_out,
            wqkv,
            wqkv_s,
            qn_w,
            kvn_w,
            wqb,
            wqb_s,
            cos_sin,
            pos,
            slot,
            swa,
            swa_stride,
            swa_block,
            q,
            swa_idx,
            swa_lens,
            comp_block,
            comp_bt,
            bt_stride,
            topk,
            t2r,
            kt,
            klen,
            normed_out,
            qr_out,
            kv_scale,
            q_scale_inv,
            scratch,
            epoch,
            tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- K2


@traced
def put_xtag(c, t, col, ys, live):
    """The normed row's 8 values also as tagged bf16 pairs (`moe.stage_router`
    polls them instead of the row's flag and a load)."""
    if live:
        c["put_bf"](c["xtag"], t * HIDDEN + col, ys[0:4])
        c["put_bf"](c["xtag"], t * HIDDEN + col + 4, ys[4:8])


@traced
def store_normed(normed, t, col, ys, live, wide=False):
    """The FFN seam's norm output -> the MoE input row (bf16, device scope:
    this launch reads it). `wide`: the 8 values as one 16-byte store (a store
    each kept the publish's drain behind 24 of them)."""
    if const_expr(wide):  # noqa: SIM102 (a build-time and a run-time test)
        if live:
            words = [
                bf16_pair(ys[2 * j], ys[2 * j + 1]).bitcast(fx.Int32) for j in range(4)
            ]
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                rsrc(normed),
                (t * HIDDEN + col) // 2,
                cache_modifier=CM_DEV,
            )
    elif live:
        for j in range_constexpr(8):
            bo.buffer_store(
                ys[j].to(fx.BFloat16),
                rsrc(normed),
                t * HIDDEN + col + j,
                cache_modifier=CM_DEV,
            )


def _seam_lds(s, tuned=False, stride=seam.KT):
    @fx.struct
    class SeamLds:
        # a token tile's mix partials, tuned every tile's (``seam.slice_mix_all``)
        red: fx.Array[fx.Float32, seam.red_words(s, tuned), 16]
        rl: fx.Array[fx.Float32, s * stride, 16]
        fl: fx.Array[fx.Float32, seam.MIX * stride, 16]
        pl: fx.Array[fx.Float32, s * seam.COLS, 16]

    return SeamLds


# ---------------------------------------------------------------- per-IOD dual copies
# MI355X homes each 8 KiB run of a 2 MiB page on one of the two I/O dies, alternating;
# a poll of a line homed on the far die costs ~1.5x. The K2 FFN seam's chain regions
# keep two copies, one per die (`Mailbox.enable_dual`): the puts write both, a poll
# reads the one homed on its CTA's die (XCD = bid % 8; dies = XCDs 0-3 / 4-7). Which
# copy is homed on which die depends on the page: the runner calibrates it once
# (`common.numa.numa_k`) into the word past the layout; a wrong value costs speed only.
DUAL = True
# The TPs the dual-copy mailbox serves.
DUAL_TPS = (4, 8)
DUAL_REGIONS = (
    "lin",
    "pmix",
    "logit",
    "route",
    "x8rdy",
    "xrdy",
    "mid",
    "mids",
    "smid",
    "smq",
    "smc",
    "sdo",
    "qkvp",
    "qrdy",
    "srdy",
    "crdy",
    "ardy",
    "fxrdy",
)
# a dual region's layout name where it differs (K2's MoE XRDY, K1 front's XRDY)
DUAL_SRC = {"xrdy": "xrdy_moe", "fxrdy": "xrdy"}
ZONE_ALIGN = 2 << 20
DUAL_EXTRA = 64 + 2 * ZONE_ALIGN  # bytes the scratch holds past its layout


def _dual_offs(layout):
    """Dual region -> its logical byte offset in the zone; None when a wide
    step's regions do not fit one page's copies."""
    offs, x = {}, 0
    for r in DUAL_REGIONS:
        if DUAL_SRC.get(r, r) not in layout:
            continue  # a build without the region (e.g. no down_y)
        n = layout[DUAL_SRC.get(r, r)][1]
        offs[r] = x
        x += -(-n // 256) * 256
    return offs if x <= (1 << 20) else None


def _enable_dual(amb, layout, scratch, bid, only=None):
    end = max(o + n for o, n in layout.values())
    offs = _dual_offs(layout)
    if offs is None:
        return
    kaddr = scratch + fx.Int64(end)
    zone = (kaddr + fx.Int64(64 + ZONE_ALIGN - 1)) & fx.Int64(-ZONE_ALIGN)
    k = fx.Int32(bo.buffer_load(rsrc(kaddr), 0, vec_width=1, dtype=T.i32)) & fx.Int32(1)
    # the die this CTA runs on: XCC_ID 0-3 / 4-7 (the CTA -> XCD map is not bid % 8)
    xcc = fx.Int32(
        llvm.inline_asm(
            T.i32,
            [],
            "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)",
            "=s",
            has_side_effects=True,
        )
    )
    local = ((xcc >> fx.Int32(2)) & fx.Int32(1)) ^ k
    if only is not None:
        offs = {r: o for r, o in offs.items() if r in only}
    amb.enable_dual(zone, local, offs)


@_reread_cached
@traced
def run_ffn(
    key: MonoBuild,
    lds,
    a: dict,
    amb,
    bases,
    own,
    rank,
    ep,
    part=None,
    tl=None,
    fuse=False,
):
    """K2's FFN half on this CTA: the FFN seam (the attention's TP partials --
    `part` pushed to every rank's ATTN region first -- summed and folded into
    the residual), the MoE and its all-reduce into `a["out"]`, then the
    launch pair's epoch moved on. `tl`: K2's timeline record base (a
    timeline build), stamped from point K2_SEAM_POINT on."""
    s, tp = key.tokens, key.tp
    # The scratch is laid out for the routing and the FP4 groups of the
    # runner that owns it. K2 runs on the runner of its own layers, the
    # target's or the DSpark draft's. The FFN launch (``part``) always runs on
    # the target's runner, also for a gfx942 draft layer, so it reads the
    # target's layout.
    if const_expr(part is None):
        layout = scratch_layout(
            s,
            tp,
            key.experts,
            key.topk,
            key.ug_groups,
            key.tuned,
            key.tuned_front,
            key.fast,
        )
    else:
        layout = scratch_layout(
            s, tp, fast=not key.generic and _fast(tp, EXPERTS, TOPK, 2)
        )
    mkey = _moe_key(key)
    rs = route_shape(mkey)
    GATE0 = SLICES
    NORM0 = SLICES + s
    bid = fx.block_idx.x
    tid = fx.thread_idx.x

    def mark(point, core_clock=False):
        # Thread 0 of the CTA stores the 100 MHz clock at this CTA's record,
        # the same way the attention back's stamps do. With core_clock it
        # stores the shader clock counter (s_memtime) instead. Two such
        # stamps divided by two 100 MHz stamps give the clock the CUs ran
        # at in between.
        if const_expr(tl is not None):  # noqa: SIM102 (a build-time and a run-time test)
            if tid == 0:
                if const_expr(core_clock):
                    t = fx.Int64(
                        llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memtime", [], [], [])
                    )
                else:
                    t = memrealtime()
                w = fx.Vector.from_elements([fx.Int32(t), fx.Int32(t >> 32)], fx.Int32)
                bo.buffer_store(w, rsrc(tl), (bid * K2_POINTS + point) * 2)

    sl = lds.seam.peek()
    scratch = a["scratch"]
    if const_expr(DUAL and key.tuned_seam and tp in DUAL_TPS):
        _enable_dual(amb, layout, scratch, bid)
    seam_args = (
        "res_in",
        "post_in",
        "comb_in",
        "pre_in",
        "hc_fn",
        "hc_scale",
        "hc_base",
        "res_out",
        "post_out",
        "comb_out",
        "pre_out",
    )
    ca = {
        "S": s,
        "tid": tid,
        "bid": bid,
        "lane": tid % 64,
        "wave": tid // 64,
        "rl": sl.rl.ptr,
        "fl": sl.fl.ptr,
        "rls": _rls(tp),
        "early_fl": tp in (4, 8) and not GFX942,
        "red": sl.red.ptr,
        "pend_lds": sl.pl.ptr,
        "tuned": key.tuned_seam,
        "fast": key.fast,
        "put": amb.put,
        "put_bf": amb.put_bf,
        "put_words": amb.put_words,
        "poll": amb.poll,
        "peer_addr": lambda p: bases[p],
        "rank": rank,
        "sym": own,
        "args": {n: a[n] for n in seam_args} | {"norm_w": a["ffn_w"]},
        "d": StageDims(tp),
    }
    normed = scratch + fx.Int64(layout["normed"][0])
    for region in ("lin", "pmix"):
        ca[region] = sreg(scratch, layout[region][0], region)
    if const_expr(fuse):
        ca["fmix"] = sreg(scratch, layout["fmix"][0], "fmix")
    # In the FFN launch the layout holds the MoE regions at the target's
    # routing. A build with fewer experts or picks (a gfx942 DSpark draft
    # layer's) uses the same regions, so each of its regions must fit in the
    # target's. The MoE's counters are in the epoch buffer, not in this
    # layout.
    mregions = {n: v for n, v in moe.scratch_layout(mkey).items() if n not in COUNTERS}
    for region, (_, size) in mregions.items():
        assert size <= layout[region][1], (region, size, layout[region][1])
    mlayout = {n: layout[n] for n in mregions}
    mlayout["xrdy"] = layout["xrdy_moe"]
    margs = moe.moe_args(
        normed,
        a["gate_w"],
        a["bias"],
        a["w13"],
        a["w13_s"],
        a["w2"],
        a["w2_s"],
        a["sgu"],
        a["sgu_s"],
        a["sw2"],
        a["sw2_s"],
        a["out"],
    )
    cb = moe.moe_context(
        s, rs, lds.moe.peek(), amb, bases, mlayout, scratch, margs, rank, own
    )
    cb["x_cm"], cb["x_ready"] = CM_DEV, True
    # a fast build: the polled x flags in copies, CTA b polling copy b % COPIES
    cb["xstride"] = -(-s // 16) * 16
    cb["xcopy"] = fx.block_idx.x % COPIES * cb["xstride"] if key.fast else 0
    cb["early_bias"] = key.tuned_seam or key.fast
    cb["push_bases"] = a.get("push_bases") if tp in (4, 8) else None
    cb["tag"] = ep & 255
    for i, region in enumerate(COUNTERS):
        cb[region] = sreg(a["epoch"], 4 * (EPOCH_COUNTERS + i * moe.TAGS), region)
    cb["skip_reduce"] = fuse
    if const_expr(key.dense_seam):
        # tag-free words for the seam's and (past a fused K1's reads) the MoE's
        # all-gather: this rank's regions, and the peers' for the FFN launch's
        # and the MoE's push
        dshift = dense_shift(tp, ep)
        ca["dense_own"] = preg(own + dshift, 0, "attn")
        if const_expr(part is not None):
            ca["dense_peers"] = [preg(b + dshift, 0, "attn") for b in bases]
        if const_expr(key.tp4_tuned and not fuse):
            ffn = dense_bytes(tp)
            cb["dense_own"] = preg(own + dshift, ffn, "ffn")
            cb["dense_peers"] = [preg(b + dshift, ffn, "ffn") for b in bases]
    cb["xq_fused"] = key.fast

    def store_norm(t, col, ys, live):
        store_normed(normed, t, col, ys, live, wide=True)
        if const_expr("xtag" in cb):
            put_xtag(cb, t, col, ys, live)
        if const_expr(key.fast):
            moe.store_norm_x8(
                cb["x8"], cb["x8s"], cb["x8r"], cb["x8rs"], t, col, ys, live
            )

    # In K2 the attention back half stamps point 0. The FFN launch has no
    # attention, so it stamps its own start here.
    if const_expr(part is not None):
        mark(0)
    summed = key.fast and part is None
    if const_expr(key.fast and part is None):
        # The all-reduce's fold: rank `rank` owns hidden columns
        # [rank * HIDDEN/tp, (rank + 1) * HIDDEN/tp) and sums the four ranks'
        # partials of its quarter in rank order (local reads), then pushes the
        # bf16 sums to every rank (`stage_reduce_slice`'s threads then read one
        # spec instead of summing four).
        n_sum = seam.sum_quarter_tasks(tp)
        for q in range(first_task(bid, 0), n_sum, BLOCKS):
            seam.stage_sum_quarter(ca, q, rank)
        gpu.barrier()
    if const_expr(key.tuned_seam or key.fast):
        # reduce and slice fused, then the norms (the MoE waits on them), then
        # the gates, whose outputs nothing in this launch waits on: past one
        # router group on the route CTAs after the route (``after_route``)
        bank = key.fast and part is None
        for task in range(first_task(bid, 0), SLICES, BLOCKS):
            if const_expr(part is not None):
                seam.stage_push(ca, task, part)
            # a fast build banks the mix: only `lin` is on the critical path
            # (the norm, then the router), so the fn weights, `rl` and the mix
            # run past the router task (`stage_slice_mix`)
            seam_all = key.tuned_seam or (key.fast and len(seam.token_tiles(s)) <= 2)
            seam.stage_reduce_slice(
                ca,
                task,
                True,
                seam_all,
                summed=summed,
                rest=not bank,
            )
        if const_expr(bank):

            def seam_mix():
                for task in range(first_task(bid, 0), SLICES, BLOCKS):
                    seam.stage_slice_mix(ca, task)

            cb["after_router"] = seam_mix
        mark(K2_SEAM_POINT)
        for t in range(first_task(bid, NORM0), s, BLOCKS):
            seam.stage_norm(ca, t, store_norm, tail_barrier=False)
            if const_expr(key.fast):
                moe.publish_x_flags(cb, cb["xrdy"], cb["x8rdy"], t)
            else:
                moe.publish_x_flag(cb, cb["xrdy"], t)
        mark(K2_SEAM_POINT + 1)
        if const_expr(bank or rs.router_groups[0] > 1):
            cb["after_route"] = lambda t: seam.stage_gate(ca, t)
        else:
            for t in range(first_task(bid, GATE0), s, BLOCKS):
                seam.stage_gate(ca, t)
    else:
        for task in range(first_task(bid, 0), SLICES, BLOCKS):
            if const_expr(part is not None):
                seam.stage_push(ca, task, part)
            seam.stage_reduce(ca, task)
            seam.stage_slice(ca, task)
        mark(K2_SEAM_POINT)
        for t in range(first_task(bid, GATE0), s, BLOCKS):
            seam.stage_gate(ca, t)
        mark(K2_SEAM_POINT + 1)
        for t in range(first_task(bid, NORM0), s, BLOCKS):
            seam.stage_norm(ca, t, lambda *v: store_normed(normed, *v))
            moe.publish_x_flag(cb, cb["xrdy"], t)
    gpu.barrier()
    mark(K2_SEAM_POINT + 2)

    # ---- the MoE, its all-reduce into ``out``
    if const_expr(tl is not None):
        cb["tl_mark"] = mark
    moe.run_moe(cb, mkey, bid, 0, K2_SEAM_POINT + 2)

    def reset():
        # the MoE counter slot 128 launch pairs ahead: its last use long
        # done, its next use far off
        slot = (ep + 128) & 255
        # clear every counter, also those this build does not use
        for region in COUNTERS:
            gstore(cb[region].value + fx.Int64(slot * 4), fx.Int32(0), words=1)

    end = {"bid": bid - (BLOCKS - 1) if fuse else bid, "tid": tid}
    mb_back.epoch_end(end, a["epoch"], ep, reset)


@_reread_cached
@traced
def _k2_body(key: MonoBuild, lds, A: dict, ep_of, fuse=False):
    s, tp = key.tokens, key.tp
    layout = _layout(key)
    bkey = _back_key(key)
    half = peer_half_bytes(tp)
    scratch, peers, rank, tl = A["scratch"], A["peers"], A["rank"], A["tl"]
    bid = fx.block_idx.x
    bargs = {
        n: A[n]
        for n in (
            "q",
            "swa",
            "swa_stride",
            "swa_block",
            "comp",
            "comp_stride",
            "comp_block",
            "kt",
            "klen",
            "pos",
            "sink",
            "qk_scale",
            "kv_scale",
            "q_scale",
            "cos_sin",
            "woa",
            "woa_s",
            "wob",
            "wob_s",
        )
    }
    bargs.update(out=0, out_stride=0, zrec=A["zrec"])
    blayout = {
        n: layout[n]
        for n in back_scratch(s, Dims(tp), start=0, tuned=key.tuned, fcopy=key.fast)
    }
    # the split unit's first loads go out ahead of the epoch and peer table
    # loads (gfx950 TP4 / TP8)
    ahead = not GFX942 and tp in (4, 8)
    pre = rows = None
    if const_expr(not ahead):
        ep = ep_of()
        tag = (ep << 1) + 2
        par = fx.Int64(ep & 1) * fx.Int64(half)
        bases = [b + par for b in peer_bases(peers, tp)]
        own = A["sym"] + par
    views = {"split": lds.split.peek(), "gemv": lds.gemv.peek()}
    c = mb_back.back_context(
        bkey, views, bargs, scratch, None if ahead else tag, blayout
    )
    if const_expr(ahead):
        n_split = mb_back.back_plan(bkey)[1]
        if const_expr(not key.index and n_split <= BLOCKS):
            pre = mb_back.split_head(c, fx.min(bid, n_split - 1))
        ep = ep_of()
        table = peer_bases(peers, tp)
        if const_expr(pre is not None and key.plain_fp8_kv):
            rows = mb_back.split_rows(c, bid, pre)
        tag = (ep << 1) + 2
        par = fx.Int64(ep & 1) * fx.Int64(half)
        bases = [b + par for b in table]
        own = A["sym"] + par
        c["mb"] = mb_back.Mailbox(tag)
    amb = Mailbox(tag)
    if const_expr(
        DUAL and key.tuned_seam and tp in DUAL_TPS and _dual_offs(layout) is not None
    ):
        # the attention back's ready flags on the dual zone too
        dmb = Mailbox(tag)
        _enable_dual(dmb, layout, scratch, fx.block_idx.x, only=())
        for r in ("srdy", "crdy", "ardy"):
            if const_expr(r in c):
                c[r] = DualBase(*cast(tuple, dmb.dual)[:2], _dual_offs(layout)[r])

    if const_expr(key.dense_seam):
        dshift = dense_shift(tp, ep)
        dense_dst = [preg(b + dshift, 0, "attn") for b in bases]

    own_cols = seam.sum_quarter_cols(tp)  # hidden columns a rank folds

    def push(t, col, v0, v1):
        # this rank's bf16 partial pair to every rank's ATTN region (or, on a
        # fast gfx942 build, to the owner rank that folds the four partials in
        # `stage_sum_quarter` and broadcasts the sum)
        if const_expr(key.dense_seam):
            w = bf16_pair(v0, v1).bitcast(fx.Int32)
            for p in range_constexpr(tp):
                dense_put(dense_dst[p], seam.dense_pair(rank, t, s, col), [w])
        elif const_expr(key.fast):
            b = bases[0]
            for p in range_constexpr(1, tp):
                b = (udiv(col, own_cols) == p).select(bases[p], b)
            amb.put_bf(
                preg(b, 0, "attn"), 2 * seam.attn_region_pair(rank, t, s, col), [v0, v1]
            )
        else:
            for p in range_constexpr(tp):
                dst = preg(bases[p], 0, "attn")
                amb.put_bf(dst, 2 * seam.attn_region_pair(rank, t, s, col), [v0, v1])

    c["wob_out"] = push
    if const_expr(key.timeline):
        c["tl"], c["tl_points"] = tl, K2_POINTS
    if const_expr(not ahead):
        mb_back.epoch_begin(c, A["epoch"], ep)
    if const_expr(key.index):
        # the key table, from the top-k vLLM's indexer selected after K1,
        # on the last CTAs: each split task waits on its token's
        ckt = {
            "S": s,
            "tid": c["tid"],
            "dev": True,
            "ratio": key.ratio,
            "swa_width": key.swa_width,
            "args": {
                n: A[n]
                for n in (
                    "slot",
                    "swa_idx",
                    "swa_lens",
                    "pos",
                    "t2r",
                    "topk",
                    "comp_block",
                    "comp_bt",
                    "bt_stride",
                    "kt",
                    "klen",
                )
            },
        }
        c["krdy"] = sreg(scratch, layout["krdy"][0], "krdy")
        for t in range(first_task(bid, BLOCKS - s), s, BLOCKS):
            mb_front.stage_kt(ckt, t)
            mb_back.publish(c, c["krdy"], t)
    mb_back.run_back(c, bkey, bid, pre, rows)
    gpu.barrier()
    if const_expr(ahead):
        # after the first loads, which the mark's store would hold back
        mb_back.epoch_begin(c, A["epoch"], ep)

    ffn = {
        n: A[n]
        for n in (
            "res_in",
            "post_in",
            "comb_in",
            "pre_in",
            "hc_fn",
            "hc_scale",
            "hc_base",
            "ffn_w",
            "res_out",
            "post_out",
            "comb_out",
            "pre_out",
            "gate_w",
            "bias",
            "w13",
            "w13_s",
            "w2",
            "w2_s",
            "sgu",
            "sgu_s",
            "sw2",
            "sw2_s",
            "out",
            "scratch",
            "epoch",
        )
    }
    ffn["push_bases"] = lambda: [b + par for b in peer_bases(peers, tp)]
    run_ffn(
        key,
        lds,
        ffn,
        amb,
        bases,
        own,
        rank,
        ep,
        tl=tl if key.timeline else None,
        fuse=fuse,
    )


def build_mono_k2(key: MonoBuild):
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    mkey = _moe_key(key)
    rs = route_shape(mkey)
    assert rs.experts // 64 in SORT_NETS
    BackM = mb_back.back_lds_members(s, Dims(tp))
    SplitLds, GemvLds = BackM["split"], BackM["gemv"]
    MoeLds = moe.moe_smem(s, rs, False)
    assert SLICES + 2 * s <= BLOCKS
    SeamLds = _seam_lds(
        s,
        key.tuned_seam or (key.fast and len(seam.token_tiles(s)) <= 2),
        _rls(key.tp),
    )

    @fx.union
    class K2Lds:
        split: SplitLds  # type: ignore[valid-type]
        gemv: GemvLds  # type: ignore[valid-type]
        seam: SeamLds  # type: ignore[valid-type]
        moe: MoeLds  # type: ignore[valid-type]

    name = kernel_symbol(
        "dsv41_mono_k2",
        s=s,
        tp=tp,
        r=key.ratio,
        tl=key.timeline,
        i=key.index,
        **_symbol_params(key),
    )
    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k2(
        q: Int64,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        comp: Int64,
        comp_stride: Int64,
        comp_block: Int32,
        kt: Int64,
        klen: Int64,
        slot: Int64,
        swa_idx: Int64,
        swa_lens: Int64,
        t2r: Int64,
        topk: Int64,
        comp_bt: Int64,
        bt_stride: Int32,
        pos: Int64,
        sink: Int64,
        qk_scale: Int32,
        kv_scale: Int64,
        q_scale: Int64,
        cos_sin: Int64,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        zrec: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        tl: Int64,
    ):
        _ = keyed
        lds = fx.SharedAllocator().allocate(K2Lds)
        A = dict(
            q=q,
            swa=swa,
            swa_stride=swa_stride,
            swa_block=swa_block,
            comp=comp,
            comp_stride=comp_stride,
            comp_block=comp_block,
            kt=kt,
            klen=klen,
            slot=slot,
            swa_idx=swa_idx,
            swa_lens=swa_lens,
            t2r=t2r,
            topk=topk,
            comp_bt=comp_bt,
            bt_stride=bt_stride,
            pos=pos,
            sink=sink,
            qk_scale=qk_scale,
            kv_scale=kv_scale,
            q_scale=q_scale,
            cos_sin=cos_sin,
            woa=woa,
            woa_s=woa_s,
            wob=wob,
            wob_s=wob_s,
            zrec=zrec,
            res_in=res_in,
            post_in=post_in,
            comb_in=comb_in,
            pre_in=pre_in,
            hc_fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            ffn_w=ffn_w,
            res_out=res_out,
            post_out=post_out,
            comb_out=comb_out,
            pre_out=pre_out,
            gate_w=gate_w,
            bias=bias,
            w13=w13,
            w13_s=w13_s,
            w2=w2,
            w2_s=w2_s,
            sgu=sgu,
            sgu_s=sgu_s,
            sw2=sw2,
            sw2_s=sw2_s,
            out=out,
            scratch=scratch,
            sym=sym,
            peers=peers,
            rank=rank,
            epoch=epoch,
            tl=tl,
        )
        _k2_body(key, lds, A, _Once(lambda: _epoch(epoch)))

    @flyc.jit
    def launch(
        q: Int64,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        comp: Int64,
        comp_stride: Int64,
        comp_block: Int32,
        kt: Int64,
        klen: Int64,
        slot: Int64,
        swa_idx: Int64,
        swa_lens: Int64,
        t2r: Int64,
        topk: Int64,
        comp_bt: Int64,
        bt_stride: Int32,
        pos: Int64,
        sink: Int64,
        qk_scale: Int32,
        kv_scale: Int64,
        q_scale: Int64,
        cos_sin: Int64,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        zrec: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        tl: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k2(
            q,
            swa,
            swa_stride,
            swa_block,
            comp,
            comp_stride,
            comp_block,
            kt,
            klen,
            slot,
            swa_idx,
            swa_lens,
            t2r,
            topk,
            comp_bt,
            bt_stride,
            pos,
            sink,
            qk_scale,
            kv_scale,
            q_scale,
            cos_sin,
            woa,
            woa_s,
            wob,
            wob_s,
            zrec,
            res_in,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            ffn_w,
            res_out,
            post_out,
            comb_out,
            pre_out,
            gate_w,
            bias,
            w13,
            w13_s,
            w2,
            w2_s,
            sgu,
            sgu_s,
            sw2,
            sw2_s,
            out,
            scratch,
            sym,
            peers,
            rank,
            epoch,
            tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


# ---------------------------------------------------------------- the FFN launch


def build_mono_ffn(key: MonoBuild):
    """The FFN launch of a layer whose attention vLLM ran (`part`: this rank's
    unreduced wo_b output, bf16 [S, HIDDEN]): K2's FFN half, the partial pushed
    to every rank first. It takes a launch pair's epoch, as K2 does."""
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS
    rs = route_shape(_moe_key(key))
    assert rs.experts // 64 in SORT_NETS
    MoeLds = moe.moe_smem(s, rs, False)
    half = peer_half_bytes(tp)
    assert SLICES + 2 * s <= BLOCKS
    SeamLds = _seam_lds(
        s,
        key.tuned_seam or (key.fast and len(seam.token_tiles(s)) <= 2),
        _rls(key.tp),
    )

    @fx.union
    class FfnLds:
        seam: SeamLds  # type: ignore[valid-type]
        moe: MoeLds  # type: ignore[valid-type]

    name = kernel_symbol("dsv41_mono_ffn", **_ffn_symbol_params(key))
    keyed = key_tuple(key, SOURCES)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kffn(
        part: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        tl: Int64,
    ):
        _ = keyed
        lds = fx.SharedAllocator().allocate(FfnLds)
        ep = _epoch(epoch)
        par = fx.Int64(ep & 1) * fx.Int64(half)
        bases = [b + par for b in peer_bases(peers, tp)]
        mb_back.epoch_begin({"bid": fx.block_idx.x, "tid": fx.thread_idx.x}, epoch, ep)
        a = dict(
            res_in=res_in,
            post_in=post_in,
            comb_in=comb_in,
            pre_in=pre_in,
            hc_fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            ffn_w=ffn_w,
            res_out=res_out,
            post_out=post_out,
            comb_out=comb_out,
            pre_out=pre_out,
            gate_w=gate_w,
            bias=bias,
            w13=w13,
            w13_s=w13_s,
            w2=w2,
            w2_s=w2_s,
            sgu=sgu,
            sgu_s=sgu_s,
            sw2=sw2,
            sw2_s=sw2_s,
            out=out,
            scratch=scratch,
            epoch=epoch,
        )
        amb = Mailbox((ep << 1) + 2)
        run_ffn(
            key, lds, a, amb, bases, sym + par, rank, ep, part=part,
            tl=tl if key.timeline else None,
        )  # fmt: skip

    @flyc.jit
    def launch(
        part: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        tl: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kffn(
            part,
            res_in,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            ffn_w,
            res_out,
            post_out,
            comb_out,
            pre_out,
            gate_w,
            bias,
            w13,
            w13_s,
            w2,
            w2_s,
            sgu,
            sgu_s,
            sw2,
            sw2_s,
            out,
            scratch,
            sym,
            peers,
            rank,
            epoch,
            tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


K2K1_ARGS = (
    "hc_fn",
    "hc_scale",
    "hc_base",
    "attn_w",
    "res_out",
    "post_out",
    "comb_out",
    "pre_out",
    "wqkv",
    "wqkv_s",
    "qn_w",
    "kvn_w",
    "wqb",
    "wqb_s",
    "cos_sin",
    "pos",
    "slot",
    "swa",
    "swa_stride",
    "swa_block",
    "q",
    "swa_idx",
    "swa_lens",
    "comp_block",
    "comp_bt",
    "bt_stride",
    "topk",
    "t2r",
    "kt",
    "klen",
    "normed_out",
    "qr_out",
    "kv_scale",
    "q_scale_inv",
    "tl",
    "res_in",
    "pend",
    "post_in",
    "comb_in",
    "pre_in",
    "scratch",
    "sym",
)
K2K1_I32 = ("bt_stride", "comp_block", "swa_block")


@traced
def _k1_args_from_block(blk):
    r = rsrc(blk)
    words = []
    for w0 in range_constexpr(0, 2 * len(K2K1_ARGS), 4):
        v = fx.Vector(bo.buffer_load(r, w0, vec_width=4, is_scalar=True))
        words += [v[e] for e in range(4)]
    out = {}
    for i, n in enumerate(K2K1_ARGS):
        lo, hi = fx.Int32(words[2 * i]), fx.Int32(words[2 * i + 1])
        if n in K2K1_I32:
            out[n] = lo
        else:
            out[n] = (fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))
    return out


def build_mono_k2k1(key: MonoBuild, nkey: MonoBuild):
    s, tp = key.tokens, key.tp
    assert 1 <= s <= MAX_TOKENS and not GFX942
    assert (nkey.tokens, nkey.tp) == (s, tp) and nkey.fold
    assert (key.tuned, key.tuned_front) == (nkey.tuned, nkey.tuned_front)
    assert key.tuned_front and key.tuned_seam
    # a model's layers share one KV format
    assert key.plain_fp8_kv == nkey.plain_fp8_kv
    assert (key.experts, key.topk, key.ug_groups, key.swa_width) == (
        nkey.experts,
        nkey.topk,
        nkey.ug_groups,
        nkey.swa_width,
    )
    assert _layout(key) == _layout(nkey)
    layout = _layout(key)
    mkey = _moe_key(key)
    rs = route_shape(mkey)
    assert rs.experts // 64 in SORT_NETS
    BackM = mb_back.back_lds_members(s, Dims(tp))
    SplitLds, GemvLds = BackM["split"], BackM["gemv"]
    MoeLds = moe.moe_smem(s, rs, False)
    assert SLICES + 2 * s <= BLOCKS
    SeamLds = _seam_lds(
        s,
        key.tuned_seam or (key.fast and len(seam.token_tiles(s)) <= 2),
        _rls(key.tp),
    )
    Seam1Lds, FrontLds = _k1_lds(nkey)
    _k1_tasks(nkey)

    @fx.union
    class K2K1Lds:
        split: SplitLds  # type: ignore[valid-type]
        gemv: GemvLds  # type: ignore[valid-type]
        seam: SeamLds  # type: ignore[valid-type]
        moe: MoeLds  # type: ignore[valid-type]
        seam1: Seam1Lds  # type: ignore[valid-type]
        front: FrontLds  # type: ignore[valid-type]

    name = kernel_symbol(
        "dsv41_mono_k2k1",
        s=s,
        tp=tp,
        r=key.ratio,
        n=nkey.ratio,
        tl=key.timeline,
        i=key.index,
        j=nkey.index,
        **_symbol_params(key),
    )
    keyed = key_tuple(key, SOURCES) + key_tuple(nkey, SOURCES)
    ffn_off = moe.ffn_offset(s, tp)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k2k1(
        q: Int64,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        comp: Int64,
        comp_stride: Int64,
        comp_block: Int32,
        kt: Int64,
        klen: Int64,
        slot: Int64,
        swa_idx: Int64,
        swa_lens: Int64,
        t2r: Int64,
        topk: Int64,
        comp_bt: Int64,
        bt_stride: Int32,
        pos: Int64,
        sink: Int64,
        qk_scale: Int32,
        kv_scale: Int64,
        q_scale: Int64,
        cos_sin: Int64,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        zrec: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        tl: Int64,
        k1_args: Int64,
    ):
        _ = keyed
        lds = fx.SharedAllocator().allocate(K2K1Lds)
        ep_of = _Once(lambda: _epoch(epoch))
        A = dict(
            q=q,
            swa=swa,
            swa_stride=swa_stride,
            swa_block=swa_block,
            comp=comp,
            comp_stride=comp_stride,
            comp_block=comp_block,
            kt=kt,
            klen=klen,
            slot=slot,
            swa_idx=swa_idx,
            swa_lens=swa_lens,
            t2r=t2r,
            topk=topk,
            comp_bt=comp_bt,
            bt_stride=bt_stride,
            pos=pos,
            sink=sink,
            qk_scale=qk_scale,
            kv_scale=kv_scale,
            q_scale=q_scale,
            cos_sin=cos_sin,
            woa=woa,
            woa_s=woa_s,
            wob=wob,
            wob_s=wob_s,
            zrec=zrec,
            res_in=res_in,
            post_in=post_in,
            comb_in=comb_in,
            pre_in=pre_in,
            hc_fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            ffn_w=ffn_w,
            res_out=res_out,
            post_out=post_out,
            comb_out=comb_out,
            pre_out=pre_out,
            gate_w=gate_w,
            bias=bias,
            w13=w13,
            w13_s=w13_s,
            w2=w2,
            w2_s=w2_s,
            sgu=sgu,
            sgu_s=sgu_s,
            sw2=sw2,
            sw2_s=sw2_s,
            out=out,
            scratch=scratch,
            sym=sym,
            peers=peers,
            rank=rank,
            epoch=epoch,
            tl=tl,
        )
        _k2_body(key, lds, A, ep_of, fuse=True)
        ep = ep_of()
        B = _k1_args_from_block(k1_args)
        gpu.barrier()
        par = fx.Int64(ep & 1) * fx.Int64(peer_half_bytes(tp))
        k2mb = Mailbox((ep << 1) + 2)
        fused = {
            "mix": sreg(B["scratch"], layout["fmix"][0], "fmix"),
            "red": preg(B["sym"] + par, ffn_off, "ffn"),
            "poll": k2mb.poll,
            "out": B["pend"],
        }
        _k1_body(
            nkey,
            lambda: lds.seam1.peek(),
            lambda: lds.front.peek(),
            B,
            lambda: ep + 1,
            tid=fresh(fx.thread_idx.x),
            fused=fused,
        )

    @flyc.jit
    def launch(
        q: Int64,
        swa: Int64,
        swa_stride: Int64,
        swa_block: Int32,
        comp: Int64,
        comp_stride: Int64,
        comp_block: Int32,
        kt: Int64,
        klen: Int64,
        slot: Int64,
        swa_idx: Int64,
        swa_lens: Int64,
        t2r: Int64,
        topk: Int64,
        comp_bt: Int64,
        bt_stride: Int32,
        pos: Int64,
        sink: Int64,
        qk_scale: Int32,
        kv_scale: Int64,
        q_scale: Int64,
        cos_sin: Int64,
        woa: Int64,
        woa_s: Int64,
        wob: Int64,
        wob_s: Int64,
        zrec: Int64,
        res_in: Int64,
        post_in: Int64,
        comb_in: Int64,
        pre_in: Int64,
        hc_fn: Int64,
        hc_scale: Int64,
        hc_base: Int64,
        ffn_w: Int64,
        res_out: Int64,
        post_out: Int64,
        comb_out: Int64,
        pre_out: Int64,
        gate_w: Int64,
        bias: Int64,
        w13: Int64,
        w13_s: Int64,
        w2: Int64,
        w2_s: Int64,
        sgu: Int64,
        sgu_s: Int64,
        sw2: Int64,
        sw2_s: Int64,
        out: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        tl: Int64,
        k1_args: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k2k1(
            q,
            swa,
            swa_stride,
            swa_block,
            comp,
            comp_stride,
            comp_block,
            kt,
            klen,
            slot,
            swa_idx,
            swa_lens,
            t2r,
            topk,
            comp_bt,
            bt_stride,
            pos,
            sink,
            qk_scale,
            kv_scale,
            q_scale,
            cos_sin,
            woa,
            woa_s,
            wob,
            wob_s,
            zrec,
            res_in,
            post_in,
            comb_in,
            pre_in,
            hc_fn,
            hc_scale,
            hc_base,
            ffn_w,
            res_out,
            post_out,
            comb_out,
            pre_out,
            gate_w,
            bias,
            w13,
            w13_s,
            w2,
            w2_s,
            sgu,
            sgu_s,
            sw2,
            sw2_s,
            out,
            scratch,
            sym,
            peers,
            rank,
            epoch,
            tl,
            k1_args,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch
