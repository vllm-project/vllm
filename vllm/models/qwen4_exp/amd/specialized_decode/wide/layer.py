# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The wide decode's launches: one persistent kernel per GDN layer, and two per
QSA layer around vLLM's attention (`LayerBuild.kind`):

    gdn        [stats] attn mix -> GDN proj + conv -> recurrence + gated norm
               -> out_proj -> TP exchange -> attn combine
               -> mlp mix -> router -> route + quantize -> experts
               -> TP exchange -> mlp combine
    qsa_front  [stats] attn mix -> x -> qkv_proj + index_qk_proj
               (vLLM's QSA attention follows)
    qsa_back   o_proj (gated) -> TP exchange -> attn combine -> the MLP half

An MTP verify step splits a GDN layer around vLLM's GDN core, which applies
the spec-decode metadata (each draft's state slot, the accepted tokens):

    gdn_front  [stats] attn mix -> x
               (vLLM's in_proj, GDN core and gated norm follow)
    gdn_back   out_proj -> TP exchange -> attn combine -> the MLP half

Phases are separated by grid barriers; an exchange's readers wait on its line
flags instead. Up to `tiled.RESIDENT_MAX` rows a mix is one phase and so is
GDN proj -> out_proj -> attn combine: their hand-offs are tagged pairs
(`stages.tagged`), and each GEMM's first weights are issued inside the
barrier before it. A launch reads the multi-stream state, updates it in place
(`state`, [rows, HC * HIDDEN] bf16, materialized: the next launch, a PLE
layer and the final mixer read it as is) and leaves `rrms` of every (row,
stream) in its scratch for the next launch's mix; `stats` computes them
first when the state comes from vLLM (layer 0, after a PLE layer).
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr
from flydsl.expr.typing import Int32, Int64

from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import (
    LAUNCH_KINDS,
    launch_id,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
    Grid,
    TraceInvariant,
    grid_sync,
    prologue,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import (
    ld,
    ld_ptr64,
    memrealtime,
    st,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.plan import (
    KernelAbi,
    key_tuple,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
    BLOCKS,
    HC,
    HIDDEN,
    LOWRANK,
    MAX_TOKENS,
    SLOTS,
    THREADS,
    shard,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import exchange as ex_
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import (
    gdn,
    hc,
    moe,
    tagged,
    tiled,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import qsa as qsa_

KINDS = LAUNCH_KINDS
BACKS = ("qsa_back", "gdn_back")  # a layer's second launch
ATTN, MLP = 0, 1  # a layer's two exchanges


@dataclass(frozen=True)
class LayerBuild:
    kind: str
    tokens: int
    tp: int
    stats: bool = False  # the input state came from vLLM: compute its rrms first
    qkvz_shuffled: bool = False  # in_proj_qkvz on AITER's ASM FP4 GEMM layout
    out_shuffled: bool = False  # out_proj likewise
    # the experts' padded intermediate rows a rank: TP2's by default; a TP1
    # caller passes the weights'
    rip: int = 384
    hc_eps: float = 1e-6
    gdn_eps: float = 1e-6
    trace: bool = False  # CTA 0 stamps the clock at every phase end (``phase_names``)
    allreduce: str = "bf16"  # the TP exchange's line codec (``exchange.CODECS``)
    projected: bool = False  # TP1 back consumes a completed BF16 projection

    def __post_init__(self):
        if self.projected and (self.tp != 1 or self.kind != "gdn_back"):
            raise ValueError("Projected input requires a TP1 gdn_back launch")
        if self.kind not in KINDS:
            raise ValueError(f"layer kind {self.kind!r}")
        if self.allreduce not in ex_.CODECS:
            raise ValueError(f"all-reduce codec {self.allreduce!r}")
        cap = shard(self.tp).MAX_TOKENS
        if not 1 <= self.tokens <= cap:
            raise ValueError(f"{self.tokens} rows at TP{self.tp}: 1 to {cap}")


ABI = KernelAbi(
    (
        "state",
        "x",
        "scratch",
        "a_norm",
        "a_di",
        "a_up",
        "m_norm",
        "m_di",
        "m_up",
        "w_qkvz",
        "w_qkvz_s",
        "w_ba",
        "w_conv",
        "a_log",
        "dt_bias",
        "gdn_norm",
        "w_out",
        "w_out_s",
        "conv_state",
        "conv_stride",
        "ssm",
        "ssm_stride",
        "st_idx",
        "attn",
        "gate",
        "w_gate",
        "w13",
        "w13s",
        "w2",
        "w2s",
        "peers",
        "rank",
        "epoch",
        "layer",
        "sync",
        "sync_next",
        "folds",
        "health",
        "alarm",
        "trace",
        "w_qkv",
        "w_ix",
        "qkv_out",
        "ix_out",
    )
)
TRACE_WORDS = 32  # i64 stamps a layer in the trace buffer
TRACE_BACK = 8  # where a QSA layer's second launch stamps in its layer's row


def phase_names(key) -> list[str]:
    """The stamps of a traced build (`LayerBuild.trace`), in order: each
    marks the end of the named phase ("start": the kernel's start)."""
    parts = ["mix_down", "mix_reduce", "mix_up"]
    if tiled.resident(key.tokens):
        parts = ["mix_down+up"]  # one phase (hc.mix_resident)
    mix = lambda t: [f"{t}.{p}" for p in parts]  # noqa: E731
    mlp = mix("mlp") + moe.phase_names(key.tokens)
    out = ["start"] + (["stats"] if key.stats else [])
    if key.kind not in BACKS:
        out += mix("attn")
    if key.kind == "qsa_front":
        out += ["qsa_proj"]
    if key.kind == "gdn":
        gdn_ = ["gdn_proj+conv", "gdn_recur", "out+allreduce+combine"]
        if tiled.resident(key.tokens):
            gdn_ = ["gdn+out+allreduce+combine"]  # one phase (tagged hand-offs)
        out += gdn_ + mlp
    if key.kind in BACKS:
        out += ["combine" if key.projected else "out+allreduce+combine"] + mlp
    return out


# --------------------------------------------------------------------------
# scratch: a width's intermediate buffers at static offsets
# --------------------------------------------------------------------------


def _part_words(sh, rows: int) -> int:
    plans = [
        hc.down_plan(rows),
        gdn.proj_plan(sh),
        gdn.out_plan(sh.VALUE_DIM),
        gdn.out_plan(sh.QSA_CORE),
        moe.router_plan(),
    ]
    return max(p.partial_words(rows) for p in plans)


def _resident_chunks(sh) -> int:
    """K chunks of the longest GEMM unit, which a resident stage holds."""
    plans = [
        hc.down_plan(1),
        gdn.proj_plan(sh),
        gdn.ba_plan(sh),
        gdn.out_plan(sh.VALUE_DIM),
        gdn.out_plan(sh.QSA_CORE),
        moe.router_plan(),
        qsa_.qkv_plan(sh),
        qsa_.ix_plan(),
    ]
    return max([p.per for p in plans] + [hc.UP_CHUNKS])


def scratch_layout(sh, rows: int) -> dict[str, tuple[int, int]]:
    """Name -> (byte offset, bytes) of a width's scratch, 256-byte aligned.
    `split` (the MoE's split-unit marks) comes first and is sized for the
    widest step, so every width's marks share one zeroed region that nothing
    else writes."""
    sizes = {
        "split": MAX_TOKENS * SLOTS * 4,
        "rrms": rows * HC * 4,
        "inj_a": rows * HC * 4,
        "inj_m": rows * HC * 4,
        "down": rows * LOWRANK * 2,
        "qkv": gdn.handoff_words(sh, rows)[0] * 4,
        "z": rows * sh.VALUE_DIM * 2,
        "ba": gdn.handoff_words(sh, rows)[1] * 4,
        "core": gdn.handoff_words(sh, rows)[2] * 4,
        "part": _part_words(sh, rows) * 4,
        # out_proj's partials where it shares a phase with the projection
        "opart": gdn.out_plan(sh.VALUE_DIM).partial_words(rows) * 4
        if tiled.resident(rows)
        else 0,
        "route": 2 * rows * SLOTS * 4,
        "x4": rows * HIDDEN // 8 * 4,
        "x4s": rows * HIDDEN // 32 * 4,
        "mpart": rows * SLOTS * HIDDEN * 4,
        "mpart2": rows * SLOTS * HIDDEN * 4,
        "mixp": hc.mix_words(rows)[0] * 4,
        "mixd": hc.mix_words(rows)[1] * 4,
    }
    out, off = {}, 0
    for name, n in sizes.items():
        out[name] = (off, n)
        off = (off + n + 255) // 256 * 256
    return out


def scratch_bytes(sh, widths) -> int:
    """Bytes that hold the scratch of any of `widths`: a resident width's tagged
    buffers can need more than a wider width's."""
    return max(o + n for w in widths for o, n in scratch_layout(sh, w).values())


class Scratch(TraceInvariant):
    """A width's scratch buffers (`scratch_layout`) as byte addresses."""

    rrms: fx.Int64
    inj_a: fx.Int64
    inj_m: fx.Int64
    down: fx.Int64
    qkv: fx.Int64
    z: fx.Int64
    ba: fx.Int64
    core: fx.Int64
    part: fx.Int64
    opart: fx.Int64
    route: fx.Int64
    x4: fx.Int64
    x4s: fx.Int64
    mpart: fx.Int64
    mpart2: fx.Int64
    split: fx.Int64
    mixp: fx.Int64
    mixd: fx.Int64

    def __init__(self, base, sh, rows: int):
        for name, (off, _) in scratch_layout(sh, rows).items():
            setattr(self, name, fx.Int64(base) + fx.Int64(off))


# --------------------------------------------------------------------------
# the kernels
# --------------------------------------------------------------------------

_BUILDS: dict = {}
_STREAM = fx.Stream(None)


def build(key: LayerBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    S, tp = key.tokens, key.tp
    sh = shard(tp)
    shape = moe.Shape(S, key.rip, sh.RI)
    MoeLds = moe.lds_struct(shape)
    aux_words = max(hc.up_lds_words(S), ex_.GroupTile.words(S), gdn.recur_lds_words())
    chunks = _resident_chunks(sh)

    @fx.struct
    class GemmLds:
        stage: fx.Array[fx.Int32, tiled.stage_words(S, chunks), 16]
        aux: fx.Array[fx.Int32, aux_words, 16]

    @fx.union
    class PhaseLds:
        gemm: GemmLds
        moe: MoeLds  # type: ignore[valid-type]

    @fx.struct
    class Smem:
        word: fx.Array[fx.Int32, 4, 16]

    if key.kind == "qsa_front":
        part_bytes = scratch_layout(sh, S)["part"][1]
        assert qsa_.partial_words(sh, S) * 4 <= part_bytes, "qsa_proj partials"
    keyed = key_tuple(key)
    name = f"q4w_{key.kind}_s{S}_tp{tp}" + ("_st" if key.stats else "")
    name += "" if key.allreduce == "bf16" else f"_{key.allreduce}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        state: Int64,
        x: Int64,
        scratch: Int64,
        a_norm: Int64,
        a_di: Int64,
        a_up: Int64,
        m_norm: Int64,
        m_di: Int64,
        m_up: Int64,
        w_qkvz: Int64,
        w_qkvz_s: Int64,
        w_ba: Int64,
        w_conv: Int64,
        a_log: Int64,
        dt_bias: Int64,
        gdn_norm: Int64,
        w_out: Int64,
        w_out_s: Int64,
        conv_state: Int64,
        conv_stride: Int64,
        ssm: Int64,
        ssm_stride: Int64,
        st_idx: Int64,
        attn: Int64,
        gate: Int64,
        w_gate: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        sync: Int64,
        sync_next: Int64,
        folds: Int64,
        health: Int64,
        alarm: Int64,
        trace: Int64,
        w_qkv: Int64,
        w_ix: Int64,
        qkv_out: Int64,
        ix_out: Int64,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        sm = alloc.allocate(Smem).peek()
        ph = alloc.allocate(PhaseLds)
        gl, ml = ph.gemm.peek(), ph.moe.peek()
        g = Grid(
            tid,
            bid,
            sync,
            sync_next,
            folds,
            health,
            alarm,
            sm.word.ptr,
            layer,
            launch_id(key.kind, S),
        )
        prologue(g)
        scr = Scratch(scratch, sh, S)
        aux_f32 = fx.recast_iter(fx.Float32, gl.aux.ptr)
        gemm = tiled.Gemm(gl.stage.ptr, S, tid, chunks=chunks)
        up_gemm = tiled.Gemm(gl.stage.ptr, S, tid, k_total=LOWRANK, chunks=chunks)
        bases = [ld_ptr64(peers, r) for r in range(tp)]
        own = bases[0]
        for r in fx.range_constexpr(1, tp):
            own = (rank == r).select(bases[r], own)
        ep = ld(epoch, 0, fx.Int32)
        names: list[str] = []
        first = TRACE_BACK if key.kind in BACKS else 0

        def stamp(name):
            if const_expr(key.trace):
                if (bid == 0) & (tid == 0):
                    st(trace, layer * TRACE_WORDS + first + len(names), memrealtime())
                names.append(name)

        def end_phase(name, issue=None):
            """The phase's grid barrier; at resident widths `issue()` (the
            next phase's first weights, or the small MoE path's
            `stage_rows`) runs inside it, its result returned."""
            out = grid_sync(g, issue if tiled.resident(S) else None)
            stamp(name)
            return out

        stamp("start")

        def exchange(kind: int):
            slot = (layer % 2) * 2 + kind
            tag = ep * 128 + layer * 2 + kind + 1
            return ex_.Exchange(bases, own, rank, tp, slot, tag, S, key.allreduce)

        # Past ``tiled.RESIDENT_MAX`` and up to ``tiled.PRELOAD_ROWS``, a GEMM
        # phase's static weights are issued in an earlier phase, where the grid
        # waits (``tiled.unit_preload``), and reach the GEMM as its
        # ``pending``: mix_up's while mix_down runs (they land in its GEMM, not
        # at the reduce's barrier), the GDN input projection's and the router's
        # while mix_reduce runs, out_proj's while the recurrence runs, the MLP
        # mix's W_di while the attention combine waits for the peer. Above it,
        # mix_up's loads are issued as mix_reduce starts (``hc.UpLoads``).
        early = tiled.RESIDENT_MAX < S <= tiled.PRELOAD_ROWS

        def ahead(weights, plan):
            return tiled.unit_preload(gemm, weights, plan, g.bid) if early else None

        def mix(tag, kind, norm, di, up, inj, pending=None, then=None, nxt=None):
            """`pending`: the down GEMM's first weights in flight, at the
            resident widths `hc.mix_issue`'s, else `ahead`'s. The next
            GEMM's are issued by `then()` inside the last barrier at the
            resident widths, by `ahead(*nxt)` as mix_reduce starts at the
            others, and returned."""
            if const_expr(tiled.resident(S)):
                hc.mix_resident(
                    g,
                    gemm,
                    up_gemm,
                    aux_f32,
                    state,
                    scr.rrms,
                    norm,
                    di,
                    up,
                    x,
                    inj,
                    (scr.mixp, scr.mixd),
                    ep * 128 + layer * 2 + kind + 1,
                    S,
                    pending,
                )
                return end_phase(f"{tag}.mix_down+up", then)
            if const_expr(early):
                pre = hc.UpLoads(g, up_gemm, up, state, scr.rrms, norm, S)
            hc.mix_down(g, gemm, state, scr.rrms, norm, di, scr.part, pending)
            end_phase(f"{tag}.mix_down")
            pre_next = None if nxt is None else ahead(*nxt)
            if const_expr(not early):
                pre = hc.UpLoads(g, up_gemm, up, state, scr.rrms, norm, S)
            hc.mix_reduce(g, scr.part, scr.down, inj, S, True)
            end_phase(f"{tag}.mix_reduce")
            hc.mix_up(g, up_gemm, aux_f32, scr.down, up, x, S, pre)
            end_phase(f"{tag}.mix_up")
            return pre_next

        def back(
            weights,
            source,
            k,
            pending=None,
            name="out+allreduce+combine",
            part=scr.part,
            fold0=0,
        ):
            xch = exchange(ATTN)
            tile = ex_.GroupTile(gl.aux.ptr, S)
            gdn.out(g, gemm, weights, source, part, tile, xch, k, fold0, pending)
            pre_down = ahead(hc.down_weights(m_di), hc.down_plan(S))
            hc.combine(g, xch, state, scr.inj_a, scr.rrms, S, key.hc_eps)
            issued = end_phase(name, lambda: hc.mix_issue(g, m_di, m_up, S))
            return issued if tiled.resident(S) else pre_down

        def mlp_half(pending):
            mw = moe.Weights(w_gate, w13, w13s, w2, w2s)
            pre = moe.prefetch(g, shape, mw)  # in flight through the mix
            router_w = (moe.router_weights(w_gate), moe.router_plan())
            routed = mix(
                "mlp", MLP, m_norm, m_di, m_up, scr.inj_m, pending, nxt=router_w
            )
            xch = exchange(MLP)
            moe.mlp(
                g,
                shape,
                gemm,
                ml,
                x,
                mw,
                moe.Bufs(
                    scr.part,
                    scr.route,
                    scr.x4,
                    scr.x4s,
                    scr.mpart,
                    scr.mpart2,
                    scr.split,
                ),
                xch,
                end_phase,
                pre if moe.small(S) else routed,
            )
            hc.combine(g, xch, state, scr.inj_m, scr.rrms, S, key.hc_eps)
            if const_expr(key.trace):
                end_phase(moe.phase_names(S)[-1])

        down_w = None
        if const_expr(key.stats):
            pre_attn = ahead(hc.down_weights(a_di), hc.down_plan(S))
            hc.stats(g, state, scr.rrms, S, key.hc_eps)
            issued = end_phase("stats", lambda: hc.mix_issue(g, a_di, a_up, S))
            down_w = issued if tiled.resident(S) else pre_attn
        if const_expr(key.kind == "qsa_front"):
            mix("attn", ATTN, a_norm, a_di, a_up, scr.inj_a, down_w)
            qsa_.proj(g, gemm, sh, w_qkv, w_ix, x, qkv_out, ix_out, scr.part, S)
            if const_expr(key.trace):
                end_phase("qsa_proj")
        if const_expr(key.kind == "gdn"):
            w = gdn.Bufs(
                **sh._asdict(),
                qkvz=w_qkvz,
                qkvz_s=w_qkvz_s,
                shuffled=key.qkvz_shuffled,
                ba=w_ba,
                conv=w_conv,
                a_log=a_log,
                dt_bias=dt_bias,
                norm=gdn_norm,
            )
            b = gdn.Bufs(
                **sh._asdict(),
                x=x,
                qkv=scr.qkv,
                z=scr.z,
                ba=scr.ba,
                core=scr.core,
                part=scr.part,
                st_idx=st_idx,
                conv_state=conv_state,
                conv_stride=conv_stride,
                ssm=ssm,
                ssm_stride=ssm_stride,
            )
            proj_w = mix(
                "attn",
                ATTN,
                a_norm,
                a_di,
                a_up,
                scr.inj_a,
                down_w,
                lambda: gdn.proj_issue(g, w),
                (gdn.proj_weights(w), gdn.proj_plan(sh)),
            )
            out_w = tiled.Fp4Weights(
                w_out, w_out_s, HIDDEN, sh.VALUE_DIM, key.out_shuffled
            )
            if const_expr(tiled.resident(S)):
                # one phase: the recurrence polls the projection's tagged
                # outputs, out_proj the recurrence's (its weights issued
                # before the recurrence, to land under it)
                gtag = ep * 128 + layer * 2 + 1
                gdn.proj(g, gemm, w, b, S, 0, proj_w, gtag)
                pending = tiled.issue_unit(bid, tid, out_w, gdn.out_plan(sh.VALUE_DIM))
                gdn.recur(g, w, b, aux_f32, S, key.gdn_eps, None, gtag)
                source = tagged.Pairs(g, scr.core, sh.VALUE_DIM, gtag)
                name = "gdn+out+allreduce+combine"
                # no grid barrier separates the two folds: counters and
                # partials of their own
                part, fold0 = scr.opart, gdn.proj_plan(sh).groups
            else:
                gdn.proj(g, gemm, w, b, S, 0, proj_w)
                end_phase("gdn_proj+conv")
                # lands under the recurrence
                pending = ahead(out_w, gdn.out_plan(sh.VALUE_DIM))
                gdn.recur(g, w, b, aux_f32, S, key.gdn_eps)
                end_phase("gdn_recur")
                source = tiled.Source(scr.core, sh.VALUE_DIM)  # type: ignore[assignment]
                name = "out+allreduce+combine"
                part, fold0 = scr.part, 0
            mlp_half(back(out_w, source, sh.VALUE_DIM, pending, name, part, fold0))
        if const_expr(key.kind == "gdn_front"):
            mix("attn", ATTN, a_norm, a_di, a_up, scr.inj_a, down_w)
        if const_expr(key.projected):
            pre_down = ahead(hc.down_weights(m_di), hc.down_plan(S))
            hc.combine(
                g, exchange(ATTN), state, scr.inj_a, scr.rrms, S, key.hc_eps, attn
            )
            issued = end_phase("combine", lambda: hc.mix_issue(g, m_di, m_up, S))
            mlp_half(issued if tiled.resident(S) else pre_down)
        if const_expr(key.kind == "gdn_back" and not key.projected):
            pending = back(
                tiled.Fp4Weights(
                    w_out, w_out_s, HIDDEN, sh.VALUE_DIM, key.out_shuffled
                ),
                tiled.Source(attn, sh.VALUE_DIM),
                sh.VALUE_DIM,
            )
            mlp_half(pending)
        if const_expr(key.kind == "qsa_back"):
            pending = back(
                tiled.Bf16Weights(w_out, HIDDEN, sh.QSA_CORE),
                gdn.GatedCore(attn, gate, sh.QSA_CORE),
                sh.QSA_CORE,
            )
            mlp_half(pending)
        if const_expr(key.trace):
            assert names == phase_names(key), (names, phase_names(key))

    @flyc.jit
    def launch(
        state: Int64,
        x: Int64,
        scratch: Int64,
        a_norm: Int64,
        a_di: Int64,
        a_up: Int64,
        m_norm: Int64,
        m_di: Int64,
        m_up: Int64,
        w_qkvz: Int64,
        w_qkvz_s: Int64,
        w_ba: Int64,
        w_conv: Int64,
        a_log: Int64,
        dt_bias: Int64,
        gdn_norm: Int64,
        w_out: Int64,
        w_out_s: Int64,
        conv_state: Int64,
        conv_stride: Int64,
        ssm: Int64,
        ssm_stride: Int64,
        st_idx: Int64,
        attn: Int64,
        gate: Int64,
        w_gate: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        sync: Int64,
        sync_next: Int64,
        folds: Int64,
        health: Int64,
        alarm: Int64,
        trace: Int64,
        w_qkv: Int64,
        w_ix: Int64,
        qkv_out: Int64,
        ix_out: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kernel(
            state,
            x,
            scratch,
            a_norm,
            a_di,
            a_up,
            m_norm,
            m_di,
            m_up,
            w_qkvz,
            w_qkvz_s,
            w_ba,
            w_conv,
            a_log,
            dt_bias,
            gdn_norm,
            w_out,
            w_out_s,
            conv_state,
            conv_stride,
            ssm,
            ssm_stride,
            st_idx,
            attn,
            gate,
            w_gate,
            w13,
            w13s,
            w2,
            w2s,
            peers,
            rank,
            epoch,
            layer,
            sync,
            sync_next,
            folds,
            health,
            alarm,
            trace,
            w_qkv,
            w_ix,
            qkv_out,
            ix_out,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(kernel, launch)
    _BUILDS[key] = launch
    return launch


def run(key: LayerBuild, args: dict) -> None:
    """Launch `key`'s kernel on the current stream; `args`: every ABI name
    (tensors by data pointer, ints as is)."""
    from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

    vals = [
        v.data_ptr() if isinstance(v, torch.Tensor) else int(v) for v in ABI.pack(args)
    ]
    _run_compiled(build(key), *vals, torch.cuda.current_stream())


def compile_only(key: LayerBuild) -> None:
    """Compile `key`'s kernel without launching it (FlyDSL's compile-only
    mode returns before the launch)."""
    import os

    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        f = build(key)
        f(*ABI.zeros(), stream=torch.cuda.current_stream())
    finally:
        if old is None:
            del os.environ["COMPILE_ONLY"]
        else:
            os.environ["COMPILE_ONLY"] = old
