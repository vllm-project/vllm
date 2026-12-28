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
    stamp,
)
from .attention.plan import (
    COPIES,
    COPIES_256,
    HIDDEN,
    Q_RANK,
    WINDOW,
    Dims,
    back_scratch,
    flag_copy,
    flag_stride,
    front_scratch,
    index_qx_bytes,
    on_copy,
)
from .common.arch import GFX942, k2_ctas
from .common.mx import clamp_fp8, udiv
from .common.ops import (
    bf16_pair,
    butterfly,
    fp8_pack4,
    fresh,
    peer_bases,
    traced,
    uniform,
    xshfl,
)
from .common.plan import FAST_CTAS, first_task, key_tuple
from .common.sync import Mailbox, dense_put, preg, publish, sreg
from .sources import SOURCES
from .stages import gemv as stages_gemv
from .stages import moe, seam
from .stages.dims import Dims as StageDims
from .stages.ixp import ixp_prefetch, stage_ixp
from .stages.moe_shape import (
    EXPERTS,
    SORT_NETS,
    TAG_FREE_TPS,
    TOPK,
    MoeBuild,
    route_shape,
)

_STREAM = fx.Stream(None)
MAX_TOKENS = 48
# routed experts and top-k of the DSpark draft's layers, on the tuned paths at
# TP4 / TP8
DRAFT_ROUTING = (128, 3)
# At TP4 / TP8 the tp4_tuned extras (tag-free peer words, a shorter pre-MoE chain,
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
assert mb_back.EPOCH_MARKS + FAST_CTAS <= EPOCH_COUNTERS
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
    # the generic code where the tuned paths would apply (the tests'
    # reference). K2's grid is not one of them: on a GPU whose K2 takes
    # FAST_CTAS CTAs a generic key keeps them, the fast MoE and the folded w13
    generic: bool = False
    # plain fp8 KV rows (--kv-cache-dtype fp8_e4m3) and fp8 q, with fp8 MFMAs in
    # the attention (`back.stage_split_plain`), instead of fp8_ds_mla records
    plain_fp8_kv: bool = False
    # the FFN launch (`build_mono_ffn`): its MoE and scratch are the generic ones
    ffn: bool = False
    # K2's CTAs (K1 and the FFN launch run BLOCKS); 0: this GPU's
    # (`arch.k2_ctas`)
    ctas: int = 0
    # an index source's indexer projections in K1 (`stages.ixp`, between the
    # q / kv norms and wq_b): the compressor's kv_score rows and the indexer's
    # weights_proj rows (0: none); gfx950, plain fp8 KV only
    ixp_kv: int = 0
    ixp_w: int = 0

    def __post_init__(self):
        if not self.ctas:
            ctas = BLOCKS if self.ffn else k2_ctas(self.tp)
            object.__setattr__(self, "ctas", ctas)

    @property
    def fast(self) -> bool:
        """gfx942 at TP8 on an MI300X (`arch.k2_ctas`): K2 runs one
        CTA a CU (the CTAs past BLOCKS take the MoE's ug and down stages and
        the attention all-reduce's owner sums), and K1 and K2 take the paths
        built for that grid. They give the other paths' values bit for bit.
        The FFN launch keeps its BLOCKS CTAs and paths."""
        return GFX942 and self.tp == 8 and self.ctas == FAST_CTAS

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
        """The tuned build of a target compress-ratio-2 layer at TP4 / TP8, for steps of
        up to `TP4_TUNED_MAX_ROWS` rows: its FFN seam and MoE all-gathers move
        tag-free words, and the serial chain in front of the MoE is shortened
        (all bit-exact against the generic code). Other tuned builds at TP4 / TP8
        (ratios 0 and 1, the DSpark draft, wider steps) keep the plain tuned build."""
        return (
            self.tuned
            and self.tp in TAG_FREE_TPS
            and self.tokens <= TP4_TUNED_MAX_ROWS
            and self.ratio == 2
            and (self.experts, self.topk, self.ug_groups, self.swa_width)
            == (EXPERTS, TOPK, 2, WINDOW)
        )

    @property
    def dense_seam(self) -> bool:
        """The FFN seam's peer all-gather moves tag-free words: every layer's K2
        and the FFN launch at TP4 / TP8, for steps of up to `TP4_TUNED_MAX_ROWS`
        rows. Not gfx942's `fast` build: its attention all-reduce's RS and AG
        regions sit where the tag-free ones would (`rsag_shift`)."""
        return (
            self.tuned_seam
            and not self.fast
            and self.tp in TAG_FREE_TPS
            and self.tokens <= TP4_TUNED_MAX_ROWS
        )

    @property
    def tuned_front(self) -> bool:
        """K1's tuned seam and attention front (bit-exact against the generic
        ones, on the generic scratch layout plus the front's flag copies):
        gfx950 at TP4 / TP8, gfx942's `fast` build."""
        from vllm.platforms.rocm import get_cdna_version

        if self.tuned:
            return True
        if self.generic:
            return False
        if GFX942:
            return self.fast and not self.plain_fp8_kv
        return get_cdna_version() == 4 and self.tp in (4, 8)

    @property
    def tuned_seam(self) -> bool:
        """K2's and the FFN launch's FFN seam: tuned wherever K1 is (on the
        generic scratch layout at TP4 / TP8)."""
        return self.tuned_front

    @property
    def back_fast(self) -> bool:
        """K2's attention back of gfx942's `fast` build (`back.BackBuild.fast`,
        bit-exact against the generic one), on `tuned_front`'s scratch
        layout."""
        return self.fast and self.tuned_front

    @property
    def fast_256(self) -> bool:
        """gfx942's 256-CTA TP4 target builds take the arch-independent parts
        of the tuned paths: the fused seam reduce / slice (per-tile mixes past
        two tiles, so the 64 KB LDS fits), the batched polls, the norm's
        preloaded weights, and the MoE's gate / shared weights in flight before
        x's wait. Scoped to TP4 so gfx950 and gfx942 TP8 (`fast` / `#74922`)
        stay untouched."""
        return (
            GFX942
            and not self.fast
            and not self.generic
            and not self.plain_fp8_kv
            and self.tp == 4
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
        ctas=key.ctas,
        fast_256=key.fast_256,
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
        key.fast_256,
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
    if key.ixp_kv or key.ixp_w:
        out["x"] = f"{key.ixp_kv}w{key.ixp_w}"
    return out


def _fast_256(tp: int, experts: int, topk: int, ug_groups: int, ctas: int = 0) -> bool:
    """`MonoBuild.fast_256` from the dims a runner's scratch allocation carries
    (the runner passes no build): a gfx942 TP4 target layer's scratch takes
    the flag copies (`attention.plan.COPIES_256`)."""
    return GFX942 and tp == 4 and (experts, topk, ug_groups) == (EXPERTS, TOPK, 2)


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
        fast=key.back_fast,
        fast_256=key.fast_256,
    )


def scratch_layout(
    s: int,
    tp: int,
    experts: int = EXPERTS,
    topk: int = TOPK,
    ug_groups: int = 2,
    tuned: bool = False,
    front: bool = False,
    ctas: int = 0,
    fast_256: bool = False,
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
    own. `ctas`: `MonoBuild.ctas`."""
    d = Dims(tp)
    ctas = ctas or k2_ctas(tp)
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

    place(front_scratch(s, d, tuned or front, fast_256))
    place(seam.scratch_layout(s))
    # gfx942's fast build (``MonoBuild.back_fast``): its back's own flags, and
    # its regions past the others'
    fast = GFX942 and tp == 8 and front and ctas == FAST_CTAS
    assert not (fast and fast_256)
    place(back_scratch(s, d, start=0, tuned=tuned, fast=fast, fast_256=fast_256))
    mkey = MoeBuild(
        tokens=s,
        experts=experts,
        topk=topk,
        tp=tp,
        ug_groups=ug_groups,
        tuned=tuned,
        ctas=ctas,
        fast_256=fast_256,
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
                (COPIES_256 * xstride if fast_256 else s) * 8,
            ),
        }
    )
    place({"krdy": (0, s * 8)})
    place({"fmix": (0, s * seam.MIX * 8)})
    if not GFX942:
        place({"qx8b": (0, index_qx_bytes(s))})
    if fast:
        # K2's square partials of the norm (``seam.stage_reduce_slice_sq``): a
        # token's SQ_TASKS f32 pairs
        place({"nsq": (0, s * seam.SQ_TASKS * 8 if s <= moe.TILE else 256)})
        # the router's logits (``moe.stage_router_sq`` -> ``moe.stage_route``) in
        # lines of their own: off the line LOGIT's first pairs share with X8RDY's
        # flags, polled by every CTA while the route waits on the logits
        one = s <= moe.TILE
        place({"rlogit": (0, s * experts * moe.ROUTER_PARTS * 8 if one else 256)})
        # the split plan's QX8 words and codes as mailbox pairs
        qp = split_fits(s, fast)
        place({"qx8p": (0, s * Q_RANK // 4 * 8 if qp else 256)})
        place({"qx8sp": (0, s * Q_RANK // 32 * 8 if qp else 256)})
    return out


def scratch_bytes(
    s: int = MAX_TOKENS,
    tp: int = 2,
    experts: int = EXPERTS,
    topk: int = TOPK,
    ug_groups: int = 2,
    tuned: bool = False,
    front: bool = False,
    ctas: int = 0,
) -> int:
    layout = scratch_layout(
        s,
        tp,
        experts,
        topk,
        ug_groups,
        tuned,
        front,
        ctas,
        _fast_256(tp, experts, topk, ug_groups, ctas),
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
        key.ctas,
        key.fast_256,
    )


def peer_half_bytes(tp: int) -> int:
    """One parity's peer regions: the attention's partials, then the MoE's."""
    return seam.attn_peer_bytes(MAX_TOKENS, tp) + moe.peer_bytes(MAX_TOKENS, tp)


def dense_bytes(tp: int) -> int:
    """One parity's tag-free ATTN (and, the same size, FFN) region: the tagged
    region's pairs as single words."""
    return seam.attn_peer_bytes(MAX_TOKENS, tp) // 2


def rsag_bytes() -> int:
    """One parity's RS and AG regions of the fast build's attention all-reduce
    (`attn_rsag`)."""
    return seam.rs_peer_bytes(MAX_TOKENS) + seam.ag_peer_bytes(MAX_TOKENS)


def has_err_word(tp: int) -> bool:
    """A rank's peer buffer has the tag-free waits' sticky error word
    (`dense_err_offset`): TP4 / TP8 on gfx950. gfx942 runs no tag-free wait
    (`MonoBuild.tuned` and `dense_seam` are off there) and keeps main's buffer."""
    return tp in TAG_FREE_TPS and not GFX942


def peer_alloc_bytes(tp: int) -> int:
    """The runner's peer buffer: both parities' tagged halves, then at TP4 (and
    TP8 on gfx950) each parity's tag-free ATTN and FFN regions (`dense_shift`),
    or in gfx942's fast build (`arch.k2_ctas`) each parity's RS and AG regions
    (`rsag_shift`), then the tag-free waits' sticky error word
    (`dense_err_offset`, `has_err_word`)."""
    return dense_err_offset(tp) + (256 if has_err_word(tp) else 0)


def dense_err_offset(tp: int) -> int:
    """Byte offset of the tag-free waits' sticky error word in a rank's
    peer buffer (past the tag-free and the RS / AG regions;
    `common.sync.dense_poll`)."""
    dense = tp == 4 or has_err_word(tp)
    n = 2 * peer_half_bytes(tp) + (4 * dense_bytes(tp) if dense else 0)
    return n + (2 * rsag_bytes() if k2_ctas(tp) == FAST_CTAS else 0)


def dense_shift(tp: int, ep):
    """Bytes from parity `ep`'s tagged base to its tag-free ATTN region (the FFN
    region follows it)."""
    half = peer_half_bytes(tp)
    return fx.Int64(2 * half) + fx.Int64(ep & 1) * fx.Int64(2 * dense_bytes(tp) - half)


def rsag_shift(tp: int, ep):
    """Bytes from parity `ep`'s tagged base to its RS region (the AG region
    follows it)."""
    half = peer_half_bytes(tp)
    return fx.Int64(2 * half) + fx.Int64(ep & 1) * fx.Int64(rsag_bytes() - half)


def _late_gates(key: MonoBuild) -> bool:
    """K1's FFN-seam gates (read by K2 only) run on their CTAs after the wqkv part
    where they do not fit on CTAs without one (`_k1_tasks`: past 16 rows): ahead
    of the part they held up its partials, and the norms and wq_b behind them."""
    return (
        key.tp4_tuned
        and mb_front.WQKV_TASKS * mb_front.WQKV_KPARTS + 2 * key.tokens > BLOCKS
    )


def attn_rsag(key: MonoBuild) -> bool:
    """K2's attention all-reduce as a reduce-scatter + all-gather
    (`seam.stage_rs_owner`) in gfx942's fast build: the CTAs past BLOCKS run
    the owners' sums (one an owned wo_b task). The generic build keeps the
    all-to-all push."""
    return key.back_fast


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
    w0 = fp8_pack4(*[clamp_fp8(ys[i] * mul) for i in range(4)])
    w1 = fp8_pack4(*[clamp_fp8(ys[4 + i] * mul) for i in range(4)])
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
def store_x8_fast(c, t, col, ys, live):
    """The attention seam's norm output (`seam.stage_norm`'s 8 columns at
    `col`; `seam.stage_norm_part`'s 4, 8 threads a 32-group) -> vLLM's MXFP8
    of each 32 (the attention's input quant) -> the front's X8 / X8S, plain
    at device scope. Word for word and code for code the NaN-propagating
    amax and `clamp_fp8` of each value (`xq_chunk_k2`'s recipe): the amax
    is `front.group_amax`'s, and the clamp is a no-op under `moe.vllm_mx_code`'s
    ceil codes -- a finite amax a with q = RN(max(a, FLT_MIN) / FP8_MAX):
    a normal q gives a code with 2^(code - 127) >= q, a subnormal one code 1
    (q > 2^-127) or 0 (q <= 2^-127), and either way |y| 2^(127 - code) <=
    a 2^(127 - code) <= FP8_MAX (1 + 2^-23), which as an f32 is at most
    FP8_MAX (or one ulp past it, which the conversion's RNE takes to
    FP8_MAX's byte). A group whose amax is an inf or a NaN keeps the clamp
    (a NaN amax: code 254, a zero multiplier; an inf amax: code 0 under
    gfx942's negative default NaN, a 2^127 multiplier)."""
    amax = mb_front.group_amax(ys, (1, 2) if len(ys) == 8 else (1, 2, 4))
    code = moe.vllm_mx_code(amax)
    xmul = ((254 - code) << 23).bitcast(fx.Float32)
    ps = [y * xmul for y in ys]
    if amax.bitcast(fx.Int32) >= fx.Int32(0x7F800000):
        # a group whose max is not finite takes the generic clamp: gfx942's
        # default NaN is negative (0xFFC00000), so an infinite max gets code
        # 0 and a 2^127 multiplier, products only the clamp saturates
        ps = [clamp_fp8(p) for p in ps]
    w0 = fp8_pack4(*[ps[i] for i in range(4)])
    if const_expr(len(ys) == 8):
        w1 = fp8_pack4(*[ps[4 + i] for i in range(4)])
    if live:
        bo.buffer_store(
            fx.Vector.from_elements([w0, w1], fx.Int32) if len(ys) == 8 else w0,
            rsrc(c["x8"]),
            t * X_WORDS + col // 4,
            cache_modifier=CM_DEV,
        )
        if c["tid"] % (32 // len(ys)) == 0:
            bo.buffer_store(
                code, rsrc(c["x8s"]), t * X_GROUPS + col // 32, cache_modifier=CM_DEV
            )


@traced
def store_normed_k1(normed, t, col, ys, live):
    """`store_normed` (wide) of `seam.stage_norm_part`'s 4 values: one 8-byte
    store."""
    if live:
        words = [
            bf16_pair(ys[2 * j], ys[2 * j + 1]).bitcast(fx.Int32) for j in range(2)
        ]
        bo.buffer_store(
            fx.Vector.from_elements(words, fx.Int32),
            rsrc(normed),
            (t * HIDDEN + col) // 2,
            cache_modifier=CM_DEV,
        )


@traced
def publish_x8(c, t):
    """Token t's two XRDY flags (one a wqkv K half) once its X8 / X8S landed."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if const_expr(c["tuned"] or c.get("fast_256", False)):
        # every copy: thread 2 j + h writes copy j's flag of half h
        nc = COPIES_256 if c.get("fast_256", False) else COPIES
        if c["tid"] < 2 * nc:
            at = c["tid"] // 2 * flag_stride(2 * c["S"]) + 2 * t + c["tid"] % 2
            c["mb"].put(c["xrdy"], at, fx.Int32(1))
    elif c["tid"] < 2:
        c["mb"].put(c["xrdy"], 2 * t + c["tid"], fx.Int32(1))
    gpu.barrier()


@traced
def publish_x8_part(c, t, ch):
    """The split norm's XRDY flag of (token t, chunk ch) in every copy
    (`plan.COPIES`; thread j copy j, `front.split_flag`) once its X8 / X8S
    landed."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if c["tid"] < COPIES:
        at = mb_front.split_flag(c, fx.min(c["tid"], COPIES - 1), t, ch)
        c["mb"].put(c["xrdy"], at, fx.Int32(1))
    gpu.barrier()


def split_fits(s: int, fast: bool) -> bool:
    """Width s on the split plan (`_k1_split`; `fast`: K1 of the fast build)."""
    n_wqkv = mb_front.WQKV_TASKS * mb_front.WQKV_KPARTS
    return fast and n_wqkv + 2 * s + seam.NORM_PARTS * s <= BLOCKS


def _k1_split(key: MonoBuild):
    """gfx942's fast build while one token tile's work fits the CTAs without a
    wqkv part: each token's norm split over `seam.NORM_PARTS` CTAs (a column
    chunk each, its own XRDY flag) past the key-table / qkv and the gate
    CTAs, and the qkv stage split into its q half (the qkv CTAs) and its kv
    half (the first norm CTAs, idle by then). None: the one-CTA norm."""
    s = key.tokens
    n_wqkv = mb_front.WQKV_TASKS * mb_front.WQKV_KPARTS
    norm0 = n_wqkv + 2 * s
    if not split_fits(s, key.fast and key.tuned_front):
        return None
    return {"parts": seam.NORM_PARTS, "norm0": norm0, "kv0": norm0}


def _k1_tasks(key: MonoBuild):
    s = key.tokens
    NORM0 = SLICES  # the norms on the CTAs past the slices: the wqkv waits on them
    GATE0 = SLICES + s + (8 if key.fast_256 and SLICES + 2 * s + 8 <= BLOCKS else 0)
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
            seam.red_words(s, key.tuned_front, key.fast_256),
            16,
        ]
        rl: fx.Array[fx.Float32, s * stride, 16]
        fl: fx.Array[fx.Float32, seam.MIX * stride, 16]

    # the split plan's q half stages a row of q in `xl` (`front.stage_q_k1`)
    q_words = Q_RANK if _k1_split(key) is not None else 0
    return SeamLds, mb_front.front_lds(s, Dims(key.tp), q_words, key.fast_256)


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
    split = _k1_split(key) if fused is None else None
    # the split plan's fused fold + slice, its layer-input operands loaded here
    pre_fold = split is not None and key.fold
    if const_expr(pre_fold):
        # the slice's layer-input operands first: the epoch's load goes out
        # behind them, so its wait (the tag's) is their wait too
        task0 = first_task(bid, 0)
        tid0 = fx.thread_idx.x if tid is None else tid
        pre = seam.fold_slice_loads_k1(s, tid0, A, task0)
    ep = ep_of()
    if const_expr(pre_fold):
        rocdl.sched_barrier(0)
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
        n: layout[n] for n in front_scratch(s, Dims(tp), key.tuned_front, key.fast_256)
    }
    if not GFX942:
        flayout["qx8b"] = layout["qx8b"]
    c = mb_front.front_context(fkey, front_view(), fargs, scratch, tag, flayout)
    if const_expr(split is not None):
        # the split plan's q half puts QX8 as mailbox pairs (`front.stage_q_k1`)
        c["qx8p"] = scratch + fx.Int64(layout["qx8p"][0])
        c["qx8sp"] = scratch + fx.Int64(layout["qx8sp"][0])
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
        "fast_256": key.fast_256,
    }
    if const_expr(fused is not None):
        assert key.tuned_front and key.fold
        ca["fused"] = fused
    for region in ("lin", "pmix"):
        ca[region] = sreg(scratch, layout[region][0], region)
    if const_expr(key.timeline):
        c["tl"], c["tl_points"] = A["tl"], mb_front.FRONT_POINTS
    if const_expr(split is not None):
        # chunk 2's XRDY flags sit in the QRDY copies' spare pairs
        # (`front.split_flag`): the pairs from the xrdy region to qrdy
        qd = flayout["qrdy"][0] - flayout["xrdy"][0]
        assert split is not None and qd > 0 and qd % 8 == 0
        c["split"] = dict(split, qdelta=qd // 8)

    def seam_slice():
        if const_expr(pre_fold):
            # the fold and the slice fused: the fn weights out, the layer
            # input (its lin pairs, the norm's input) on the operands already
            # loaded; the rest past the wqkv weights' issue (`seam_rest`)
            ca["fs"] = seam.slice_fn_loads_k1(ca, task0)
            for task in range(task0, SLICES, BLOCKS):
                seam.fold_slice_k1(ca, task, pre)
        else:
            for task in range(first_task(bid, 0), SLICES, BLOCKS):
                if const_expr(key.tuned_front and key.fold):
                    # the fold and the slice fused, a thread's columns in
                    # registers throughout
                    seam.stage_reduce_slice(ca, task, reduce=False)
                elif const_expr(key.fast_256 and key.fold):
                    # the fold and the slice fused on 256-CTA gfx942 builds
                    # (keeping ``slice_mix``'s small LDS ``red`` past 2 tiles)
                    seam.stage_reduce_slice(
                        ca,
                        task,
                        False,
                        len(seam.token_tiles(s)) <= 2,
                    )
                else:
                    seam.stage_slice(ca, task)
            gpu.barrier()

    def store(*v):
        if const_expr((key.fast and key.tuned_front) or key.fast_256):
            store_x8_fast(c, *v)
        else:
            store_x8(c, *v)
        if const_expr(key.index):
            if const_expr(len(v[2]) == 4):
                store_normed_k1(A["normed_out"], *v)
            else:
                store_normed(A["normed_out"], *v, wide=key.tuned_front)

    def gates():
        for t in range(first_task(bid, GATE0), s, BLOCKS):
            if const_expr(split is not None):
                seam.stage_gate_k1(ca, t)
            else:
                seam.stage_gate(ca, t)
        gpu.barrier()

    def seam_rest():
        if const_expr(pre_fold):
            for task in range(task0, SLICES, BLOCKS):
                seam.slice_tail_k1(ca, task, ca["fs"])
            gpu.barrier()
        if const_expr(split is not None):
            assert split is not None
            np_ = split["parts"]
            for u in range(first_task(bid, split["norm0"]), np_ * s, BLOCKS):
                t, ch = u // np_, u % np_
                seam.stage_norm_part(ca, t, ch, store)
                publish_x8_part(c, t, ch)
        else:
            for t in range(first_task(bid, NORM0), s, BLOCKS):
                # ``publish_x8`` drains and barriers before the flag, so a
                # fast_256 norm needs no tail barrier of its own
                seam.stage_norm(ca, t, store, tail_barrier=not key.fast_256)
                publish_x8(c, t)
        if const_expr(not key.fast_256 and not _late_gates(key)):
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

    ixp = None
    ixp_pre = None
    held = {}
    if const_expr(key.ixp_kv or key.ixp_w):
        assert key.index and key.plain_fp8_kv and not GFX942

        def ixp_pre():
            held["w"] = ixp_prefetch(c, key.ixp_kv, key.ixp_w, A["ixp"])

        def ixp():
            # every token's X8 published (normed stored before it)
            xcopy = flag_copy(c, bid, flag_stride(2 * s))
            mb_front.await_flags(c, c["xrdy"], s, lambda u: on_copy(xcopy, 2 * u))
            stage_ixp(
                c, s, key.ixp_kv, key.ixp_w, A["ixp"], A["normed_out"],
                wvs0=held.get("w"),
            )  # fmt: skip
            gpu.barrier()
            stamp(c, 5)

    mb_front.run_front(
        c,
        fkey,
        bid,
        x8_given=True,
        before_wqkv=seam_slice,
        after_wqkv=seam_rest,
        before_wqb=ixp,
        after_wqkv_stage=ixp_pre,
        after_qkv=seam_gate if key.fast_256 else None,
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
        ixp: Int64,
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
            ixp=ixp,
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
        ixp: Int64,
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
            ixp,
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


@traced
def xq_chunk_k2(c, t, col, ys, live):
    """`moe.stage_xq` on K2's sq seam norm (`seam.stage_norm_sq`): token t's 8
    values `ys` at col .. (a lane quad holds a 32-group) -> this chunk's words
    and the group's codes of both MXFP8 codings, the values, codes and layout
    of `moe.put_mxfp8_group` and `moe.put_mxfp8_group_vllm`. The quad's amax
    is the largest |y| bit pattern (non-negative floats order as their bits,
    a NaN's above every number's). No `clamp_fp8` for a finite amax: the ceil
    codes keep |y / scale| <= FP8_MAX (1 + 2^-15), which the conversion's RNE
    takes to the clamp's byte, and a NaN converts to the one FNUZ NaN byte
    either way. An inf or NaN amax: the routed coding has code 254 and a zero
    inverse (values 0 or NaN); the vLLM coding keeps the clamp, as
    `store_x8_fast` does. `live`: a real chunk (a quad's lanes agree)."""
    m = ys[0].bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF)
    for y in ys[1:]:
        m = fx.max(m, y.bitcast(fx.Int32) & fx.Int32(0x7FFFFFFF))
    for off in (1, 2):
        m = fx.max(m, xshfl(m, off))
    amax0 = m.bitcast(fx.Float32)
    g = col // 32
    j = col // 8 % 4
    at = t * moe.X8_WORDS + g * 8 + 2 * j
    code = moe.code_ceil(
        fx.max(amax0, fx.Float32(1e-10)) * fx.Float32(1.0 / moe.FP8_MAX)
    )
    inv = moe.rcp_pow2(code)
    wr = [fp8_pack4(*[ys[2 * i + h] * inv for i in range(4)]) for h in range(2)]
    code_v = moe.vllm_mx_code(amax0)
    inv_v = ((254 - code_v) << 23).bitcast(fx.Float32)
    pv = [y * inv_v for y in ys]
    if m >= fx.Int32(0x7F800000):
        # a max that is not finite: the generic clamp (`store_x8_fast`)
        pv = [clamp_fp8(p) for p in pv]
    wv = [fp8_pack4(*[pv[4 * h + i] for i in range(4)]) for h in range(2)]
    if live:
        moe.st_dev(fx.Vector.from_elements(wr, fx.Int32), c["x8r"], at)
        moe.st_dev(fx.Vector.from_elements(wv, fx.Int32), c["x8"], at)
        if j == 0:
            moe.st_dev(fx.Int32(code), c["x8rs"], t * (HIDDEN // 32) + g)
            moe.st_dev(fx.Int32(code_v), c["x8s"], t * (HIDDEN // 32) + g)


@traced
def norm_k2(ca, cb, t, tid):
    """K2's sq seam norm of token t (`_k2_sq`): the MoE's xq of its values on
    every wave (`seam.stage_norm_sq`, `xq_chunk_k2`), then the X8 rows' flag.
    No rows: the router makes its own (`moe.stage_router_sq`)."""
    seam.stage_norm_sq(ca, t, lambda *v: xq_chunk_k2(cb, *v))
    publish(cb["put"], cb["x8rdy"], t, 1, tid == 0)


def _seam_lds(s, tuned=False, stride=seam.KT, sq_lds=False, fast_256=False):
    @fx.struct
    class SeamLds:
        # a token tile's mix partials, tuned every tile's (``seam.slice_mix_all``)
        red: fx.Array[fx.Float32, seam.red_words(s, tuned, fast_256), 16]
        rl: fx.Array[fx.Float32, s * stride, 16]
        fl: fx.Array[fx.Float32, seam.MIX * stride, 16]
        pl: fx.Array[fx.Float32, s * seam.COLS, 16]

    if not sq_lds:
        return SeamLds

    @fx.struct
    class SeamSqLds:
        red: fx.Array[fx.Float32, seam.red_words(s, tuned, fast_256), 16]
        rl: fx.Array[fx.Float32, s * stride, 16]
        fl: fx.Array[fx.Float32, seam.MIX * stride, 16]
        pl: fx.Array[fx.Float32, s * seam.COLS, 16]
        # ``seam.stage_reduce_slice_sq``'s values of the norm's threads
        sq: fx.Array[fx.Float32, seam.sq_lds_words(s), 16]

    return SeamSqLds


def _k2_sq(key: MonoBuild) -> bool:
    """K2's tuned FFN seam at one token tile with the attention all-reduce's
    owners (`attn_rsag`): the router tasks on CTAs no seam task holds make
    their x themselves from LIN and the norm's square partials
    (`seam.stage_reduce_slice_sq`, `moe.stage_router_sq`) -- the norm's
    hop and its rows off the routing's path."""
    return key.tokens <= moe.TILE and attn_rsag(key)


def _seam_task(key: MonoBuild, b, base):
    """`first_task` of the FFN seam, whose task tables are the first BLOCKS
    CTAs': a CTA of K2 past them (`MonoBuild.ctas`) runs none."""
    ft = first_task(b, base)
    if const_expr(key.ctas == BLOCKS):
        return ft
    return (b < BLOCKS).select(ft, fx.Int32(1 << 20))


# ---------------------------------------------------------------- per-IOD dual copies
# MI355X homes each 8 KiB run of a 2 MiB page on one of the two I/O dies, alternating;
# a poll of a line homed on the far die costs ~1.5x. The K2 FFN seam's chain regions
# keep two copies, one per die (`Mailbox.enable_dual`): the puts write both, a poll
# reads the one homed on its CTA's die (XCD = bid % 8; dies = XCDs 0-3 / 4-7). Which
# copy is homed on which die depends on the page: the runner calibrates it once
# (`common.numa.numa_k`) into the word past the layout; a wrong value costs speed only.
# MI355X only: gfx942's fast build keeps single copies.
DUAL = not GFX942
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
        layout = _layout(key)
    else:
        layout = scratch_layout(
            s,
            tp,
            ctas=key.ctas,
            fast_256=not key.generic and _fast_256(tp, EXPERTS, TOPK, 2, key.ctas),
        )
    mkey = _moe_key(key)
    rs = route_shape(mkey)
    GATE0 = SLICES
    NORM0 = SLICES + s
    # (``_k2_sq``) the router's x from LIN and the norm's square partials
    sq = _k2_sq(key)
    bid = fx.block_idx.x
    tid = fx.thread_idx.x
    assert key.ffn == (part is not None) and key.ctas in (BLOCKS, FAST_CTAS)
    assert not key.ffn or key.ctas == BLOCKS

    def first_task(b, base):
        return _seam_task(key, b, base)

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
        "fast_256": key.fast_256,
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
    if const_expr(sq):
        # the norm CTAs run the MoE's xq (`norm_k2`)
        cb["xq_fused"] = True
        assert s * moe.ROUTER_SQ_ROW <= sum(moe.stage_lds(s, rs)["words"].values())
        ca["nsq"] = cb["nsq"] = sreg(scratch, layout["nsq"][0], "nsq")
        cb["rlogit"] = sreg(scratch, layout["rlogit"][0], "rlogit")
        ca["sq_lds"] = sl.sq.ptr
        cb["lin"] = ca["lin"]
        cb["norm_w"] = a["ffn_w"]
        cb["rs_owners"] = seam.RS_TASKS // tp
        cb["route_par"] = True
        cb["route_fast"] = True
    # a fast_256 build: the polled x flags in copies, CTA b polling copy b % COPIES_256
    cb["xstride"] = -(-s // 16) * 16
    cb["xcopy"] = fx.block_idx.x % COPIES_256 * cb["xstride"] if key.fast_256 else 0
    cb["early_bias"] = key.tuned_seam or key.fast_256
    cb["router_early"] = key.fast and key.tuned_seam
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
        # bounded tag-free waits flag this rank's sticky error word
        start = own - fx.Int64(ep & 1) * fx.Int64(peer_half_bytes(tp))
        ca["dense_err"] = cb["dense_err"] = preg(start, dense_err_offset(tp), "err")
        if const_expr(part is not None):
            ca["dense_peers"] = [preg(b + dshift, 0, "attn") for b in bases]
        if const_expr(key.tp4_tuned and not fuse):
            ffn = dense_bytes(tp)
            cb["dense_own"] = preg(own + dshift, ffn, "ffn")
            cb["dense_peers"] = [preg(b + dshift, ffn, "ffn") for b in bases]
    if const_expr(key.fast_256):
        cb["xq_fused"] = True

    def store_norm(t, col, ys, live):
        store_normed(normed, t, col, ys, live, wide=True)
        if const_expr("xtag" in cb):
            put_xtag(cb, t, col, ys, live)
        if const_expr(key.fast_256):
            moe.store_norm_x8(
                cb["x8"], cb["x8s"], cb["x8r"], cb["x8rs"], t, col, ys, live
            )

    # In K2 the attention back half stamps point 0. The FFN launch has no
    # attention, so it stamps its own start here.
    if const_expr(part is not None):
        mark(0)
    if const_expr(attn_rsag(key)):
        assert key.ctas - BLOCKS >= seam.RS_TASKS // tp
        # the attention all-reduce's owner sums on the CTAs past BLOCKS (no
        # seam or attention work there): one owned wo_b task a CTA, polled from
        # the launch's start; the slice tasks poll their all-gathered sums
        xs = rsag_shift(tp, ep)
        ag = seam.rs_peer_bytes(MAX_TOKENS)
        ca["rs_own"] = preg(own + xs, 0, "rs")
        ca["ag_own"] = preg(own + xs, ag, "ag")
        ca["ag_peers"] = [preg(b + xs, ag, "ag") for b in bases]
        j = bid - BLOCKS
        if (j >= 0) & (j < seam.RS_TASKS // tp):
            seam.stage_rs_owner(ca, j)
    summed = key.fast_256 and part is None
    if const_expr(summed):
        # The all-reduce's fold: rank `rank` owns hidden columns
        # [rank * HIDDEN/tp, (rank + 1) * HIDDEN/tp) and sums the ranks'
        # partials of its quarter in rank order (local reads), then pushes the
        # bf16 sums to every rank (`stage_reduce_slice`'s threads then read one
        # spec instead of summing all ranks).
        n_sum = seam.sum_quarter_tasks(tp)
        for q in range(first_task(bid, 0), n_sum, BLOCKS):
            seam.stage_sum_quarter(ca, q, rank)
        gpu.barrier()
    if const_expr(key.tuned_seam or key.fast_256):
        # reduce and slice fused, then the norms (the MoE waits on them), then
        # the gates, whose outputs nothing in this launch waits on: past one
        # router group on the route CTAs after the route (``after_route``)
        bank = key.fast_256 and part is None
        for task in range(first_task(bid, 0), SLICES, BLOCKS):
            if const_expr(part is not None):
                seam.stage_push(ca, task, part)
            if const_expr(sq):
                seam.stage_reduce_slice_sq(ca, task)
            elif const_expr(key.fast_256):
                # a fast_256 build banks the mix: only `lin` is on the critical
                # path (the norm, then the router), so the fn weights, `rl` and
                # the mix run past the router task (`stage_slice_mix`)
                seam.stage_reduce_slice(
                    ca,
                    task,
                    True,
                    len(seam.token_tiles(s)) <= 2,
                    summed=summed,
                    rest=not bank,
                )
            else:
                seam.stage_reduce_slice(ca, task)
        if const_expr(bank):

            def seam_mix():
                for task in range(first_task(bid, 0), SLICES, BLOCKS):
                    seam.stage_slice_mix(ca, task)

            cb["after_router"] = seam_mix
        mark(K2_SEAM_POINT)
        for t in range(first_task(bid, NORM0), s, BLOCKS):
            if const_expr(sq):
                norm_k2(ca, cb, t, tid)
            else:
                seam.stage_norm(ca, t, store_norm, tail_barrier=False)
                if const_expr(key.fast_256):
                    moe.publish_x_flags(cb, cb["xrdy"], cb["x8rdy"], t)
                else:
                    publish(cb["put"], cb["xrdy"], t, 1, tid == 0)
        mark(K2_SEAM_POINT + 1)
        if const_expr(sq):
            # a router CTA's gate weights in flight from here, ahead of the
            # drain at the router's entry (``moe.router_sq_early``)
            cb["router_wf"] = moe.router_sq_early(cb, bid)
        if const_expr(bank or rs.router_groups[0] > 1):
            cb["after_route"] = lambda t: seam.stage_gate(ca, t)
        else:
            if const_expr(sq):
                # (``_k2_sq``: no fused mix) K1's gate, bit for bit, its
                # Sinkhorn on DPP, on the attention all-reduce's owners past
                # the route's (``moe.run_moe``): free from their owned sums on,
                # done before the routing lands; the gate CTAs (SLICES ..) run
                # router tasks (``moe.router_sq_task``)
                assert 2 * s <= seam.RS_TASKS // tp
                g = bid - (BLOCKS + s)
                for t in range(
                    ((g >= 0) & (g < s)).select(g, fx.Int32(1 << 20)), s, BLOCKS
                ):
                    seam.stage_gate_k1(ca, t)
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

    end = {"bid": bid - (BLOCKS - 1) if fuse else bid, "tid": tid, "ctas": key.ctas}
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
    # gfx942 at TP8: every argument line into the scalar cache at once, then the
    # split loads that need no earlier result, in flight with the epoch's and
    # the peers' (``back.kernarg_prefetch``, ``back.split_preload``)
    spre = None
    if const_expr(bkey.fast and not fuse):
        mb_back.kernarg_prefetch(8 * len(A))
        # the epoch's load behind the prefetch, ahead of the split's
        ep_of()
        if const_expr(not key.index and mb_back.split_preloads(bkey)):
            spre = mb_back.split_preload(bkey, A, bid)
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
        for n in back_scratch(
            s,
            Dims(tp),
            start=0,
            tuned=key.tuned,
            fast=key.back_fast,
            fast_256=key.fast_256,
        )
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
    if const_expr(spre is not None):
        # ... and its key records once the key table word lands
        c["split_pre"] = spre
        mb_back.split_records(c, bkey, bid)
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

    # wo_b's partials leave by one of three exclusive ways (`push`)
    rsag = attn_rsag(key)
    assert not (rsag and key.dense_seam)
    if const_expr(key.dense_seam):
        dshift = dense_shift(tp, ep)
        dense_dst = [preg(b + dshift, 0, "attn") for b in bases]
    if const_expr(rsag):
        rshift = rsag_shift(tp, ep)

    own_cols = seam.sum_quarter_cols(tp)  # hidden columns a rank folds

    def push(t, col, v0, v1):
        if const_expr(key.dense_seam):
            # this rank's bf16 partial pair to every rank's ATTN region
            w = bf16_pair(v0, v1).bitcast(fx.Int32)
            for p in range_constexpr(tp):
                dense_put(dense_dst[p], seam.dense_pair(rank, t, s, col), [w])
        elif const_expr(rsag):
            # this rank's bf16 partial pair to its wo_b task's owner only (the
            # reduce-scatter, `seam.stage_rs_owner`). The owner, task % tp, is
            # one rank a CTA: a CTA's two tasks are BLOCKS apart.
            task = col // seam.RS_ROWS
            owner = uniform(task % tp)
            base = bases[0]
            for p in range_constexpr(1, tp):
                base = fx.Int64((owner == p).select(bases[p], base))
            rsd = preg(base + rshift, 0, "rs")
            rp = (col % seam.RS_ROWS) // 2
            amb.put_bf(rsd, 2 * seam.rs_pair(rank, task // tp, t, s, rp, tp), [v0, v1])
        elif const_expr(key.fast_256):
            # this rank's bf16 partial pair to the owner rank that folds the
            # partials in `stage_sum_quarter` and broadcasts the sum
            b = bases[0]
            for p in range_constexpr(1, tp):
                b = (udiv(col, own_cols) == p).select(bases[p], b)
            amb.put_bf(
                preg(b, 0, "attn"), 2 * seam.attn_region_pair(rank, t, s, col), [v0, v1]
            )
        else:
            # this rank's bf16 partial pair to every rank's ATTN region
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
    if const_expr(key.ctas == BLOCKS):
        mb_back.run_back(c, bkey, bid, pre, rows)
    elif bid < BLOCKS:
        mb_back.run_back(c, bkey, bid)
    else:
        # a CTA past BLOCKS runs no attention back (its start stamped, as the
        # back stamps the others')
        stamp(c, 0)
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
    BackM = mb_back.back_lds_members(s, Dims(tp), key.fast_256)
    SplitLds, GemvLds = BackM["split"], BackM["gemv"]
    MoeLds = moe.moe_smem(s, rs, False)
    assert SLICES + 2 * s <= BLOCKS
    SeamLds = _seam_lds(s, key.tuned_seam, _rls(key.tp), _k2_sq(key), key.fast_256)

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
        ).launch(grid=(key.ctas,), block=(THREADS,), stream=stream)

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
    SeamLds = _seam_lds(s, key.tuned_seam, _rls(key.tp), False, key.fast_256)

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
    "ixp",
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
    BackM = mb_back.back_lds_members(s, Dims(tp), key.fast_256)
    SplitLds, GemvLds = BackM["split"], BackM["gemv"]
    MoeLds = moe.moe_smem(s, rs, False)
    assert SLICES + 2 * s <= BLOCKS
    SeamLds = _seam_lds(s, key.tuned_seam, _rls(key.tp), False, key.fast_256)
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
        **({"nx": f"{nkey.ixp_kv}w{nkey.ixp_w}"} if nkey.ixp_kv or nkey.ixp_w else {}),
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
