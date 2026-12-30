# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`layer`'s three launches as one kernel: TP1, from `ONE_MIN_TOKENS` rows, on 256
CTAs. The launch's `which` says which of them it is:

    half 0   mix (not BACK)
             GDN: proj -> recurrence -> out_proj    FRONT: qkv and index
             projections, the end    BACK: o_proj (gated)
             -> into the state
    half 1   mix -> router -> route + quantize -> experts -> into the state

A CU pair's instruction cache holds 64 KB. Code past it, or code that follows
another kernel's, comes from the L2 at about 0.25 us a KB. Here a layer's two
mixes are one piece of code run twice, and a QSA layer's launches run the GDN
layer's mixes and experts.

The pointers come from a table in memory (`TABLE`), and each piece of code loads
those it uses: 45 arguments held over the loop would spill. The phases are `direct`,
`gdn_ring`, `moe_ring` and `qsa.proj_wide`; the state carries its sums of squares
(`direct`), which `squares` computes for a state from vLLM.
"""

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr
from flydsl.expr.typing import Int32, Int64

from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import (
    UNKNOWN_LAYER,
    launch_id,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
    Grid,
    TraceInvariant,
    arrive,
    grid_sync,
    prologue,
    wait,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import (
    fresh,
    ld,
    sld64,
    unlikely,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.plan import (
    KernelAbi,
    key_tuple,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.layer import place
from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
    BLOCKS,
    HC,
    MAX_TOKENS,
    ONE_MIN_TOKENS,
    THREADS,
    shard,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import (
    direct,
    gdn,
    gdn_ring,
    hc,
    moe,
    moe_ring,
    tiled,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import qsa as qsa_

GDN, FRONT, BACK = 0, 1, 2
# grid barriers up to and with the one the second half's mix starts behind
LEAD = {GDN: 7, BACK: 2}

# in the order the pieces use them: neighbours load together
TABLE = (
    "state",
    "x",
    "scratch",
    "folds",
    "health",
    "alarm",
    "epoch",
    "st_idx",
    "a_norm",
    "a_di",
    "a_up",
    "m_norm",
    "m_di",
    "m_up",
    "w_out",
    "attn",
    "w_qkvz",
    "w_ba",
    "w_conv",
    "a_log",
    "dt_bias",
    "gdn_norm",
    "conv_state",
    "ssm",
    "conv_stride",
    "ssm_stride",
    "gate",
    "w_qkv",
    "w_ix",
    "qkv_out",
    "ix_out",
    "w_gate",
    # the routed experts' tensors, then the shared expert's own (`moe_ring.Tensors`)
    "w13",
    "w13s",
    "w2",
    "w2s",
    "shared_w13",
    "shared_w13s",
    "shared_w2",
    "shared_w2s",
)
ABI = KernelAbi(("table", "sync", "sync_next", "layer", "which"))


@dataclass(frozen=True)
class Build:
    model: str  # the sizes (`layout.MODELS`)
    tokens: int
    rip: int  # the experts' padded intermediate rows
    hc_eps: float = 1e-6
    gdn_eps: float = 1e-6

    def __post_init__(self):
        sh = shard(1, self.model)
        if not ONE_MIN_TOKENS <= self.tokens <= sh.MAX_TOKENS:
            raise ValueError(f"{self.tokens} rows: {ONE_MIN_TOKENS} to {sh.MAX_TOKENS}")
        if not fits(sh, self.rip):
            raise ValueError(f"{self.model} at {self.rip} expert rows on {BLOCKS} CTAs")


def fits(sh, rip: int) -> bool:
    """The phases are planned for one unit on each of 256 CTAs."""
    return (
        BLOCKS == 256
        and direct.fits(sh)
        and gdn_ring.proj_plan(sh).units == BLOCKS
        and sh.HEADS_PER_K == 2
        and sh.VALUE_DIM == sh.QSA_CORE
        and moe_ring.fits(sh, rip)
    )


# --------------------------------------------------------------------------
# scratch
# --------------------------------------------------------------------------


def scratch_layout(sh, rows: int) -> dict[str, tuple[int, int]]:
    """`layer.scratch_layout` of this launch."""
    plans = [
        gdn_ring.proj_plan(sh),
        gdn.out_plan(sh, sh.VALUE_DIM),
        gdn.out_plan(sh, sh.QSA_CORE),
        moe.router_plan(sh),
    ]
    part = max(
        direct.part_words(sh, rows),
        qsa_.partial_words(sh, rows),
        qsa_.wide_words(sh, rows),
        *(p.partial_words(rows) for p in plans),
    )
    return place(
        {
            "split": MAX_TOKENS * sh.SLOTS * 4,
            "rsq": rows * HC * direct.rsq_groups(sh) * 4,
            "inj_a": rows * HC * 4,
            "inj_m": rows * HC * 4,
            "down": rows * sh.LOWRANK * 2,
            "ba": gdn.ba_plan(sh).partial_words(rows) * 4,
            "core": rows * sh.VALUE_DIM * 2,
            "part": part * 4,
            "route": 2 * rows * sh.SLOTS * 4,
            "x4": rows * sh.HIDDEN // 8 * 4,
            "x4s": rows * sh.HIDDEN // 32 * 4,
            "mpart": rows * sh.SLOTS * sh.HIDDEN * 4,
            "mpart2": rows * sh.SLOTS * sh.HIDDEN * 4,
        }
    )


def scratch_bytes(sh, widths) -> int:
    """Bytes that hold the scratch of any of `widths`."""
    return max(o + n for w in widths for o, n in scratch_layout(sh, w).values())


class Scratch(TraceInvariant):
    """A width's scratch buffers (`scratch_layout`) as byte addresses."""

    def __init__(self, base, sh, rows: int):
        for name, (off, _) in scratch_layout(sh, rows).items():
            setattr(self, name, fx.Int64(base) + fx.Int64(off))


# --------------------------------------------------------------------------
# the kernel
# --------------------------------------------------------------------------

_STREAM = fx.Stream(None)


@functools.cache
def build(key: Build):
    S, sh = key.tokens, shard(1, key.model)
    shape = moe.Shape(S, key.rip, sh)
    MoeLds = moe.expert_lds_struct(shape)
    aux_words = max(hc.up_lds_words(S), gdn.recur_lds_words(sh))
    early = S <= tiled.PRELOAD_ROWS
    out_plan = gdn.out_plan(sh, sh.VALUE_DIM)

    @fx.struct
    class GemmLds:
        stage: fx.Array[fx.Int32, tiled.stage_words(S, stream=True), 16]
        aux: fx.Array[fx.Int32, aux_words, 16]

    @fx.union
    class PhaseLds:
        gemm: GemmLds
        moe: MoeLds  # type: ignore[valid-type]

    @fx.struct
    class Smem:
        word: fx.Array[fx.Int32, 4, 16]
        slots: fx.Array[fx.Int32, gdn_ring.slot_words(sh), 16]

    keyed = key_tuple(key)

    @flyc.kernel(name=f"q4w_one_s{S}", known_block_size=[THREADS, 1, 1])
    def kernel(table: Int64, sync: Int64, sync_next: Int64, layer: Int32, which: Int32):
        _ = keyed
        alloc = fx.SharedAllocator()
        sm = alloc.allocate(Smem).peek()
        ph = alloc.allocate(PhaseLds)
        gl, ml = ph.gemm.peek(), ph.moe.peek()
        aux_f32 = fx.recast_iter(fx.Float32, gl.aux.ptr)
        is_gdn, is_front, is_back = which == GDN, which == FRONT, which == BACK
        lead = is_gdn.select(
            fx.Int32(LEAD[GDN]), is_back.select(fx.Int32(LEAD[BACK]), fx.Int32(0))
        )

        # What a branch or the loop assigned here would be carried out of it, loads
        # in flight too, so each piece is a function. Each takes its pointers and
        # its grid `fresh`: else the compiler computes every piece's addresses in
        # front of the loop, and they stay live over its GEMMs.

        def of(*names):
            """These entries of the launch's table."""
            t = fresh(table)
            return [sld64(t, TABLE.index(n)) for n in names]

        def grid():
            folds, health, alarm = of("folds", "health", "alarm")
            return Grid(
                fresh(fx.Int32(fx.thread_idx.x), lane=True),
                fresh(fx.Int32(fx.block_idx.x)),
                fresh(sync),
                fresh(sync_next),
                folds,
                health,
                alarm,
                sm.word.ptr,
                UNKNOWN_LAYER,
                launch_id("one", S),
                sh,
                far_give_up=True,
            )

        def scratch():
            return Scratch(of("scratch")[0], sh, S)

        def stage(g):
            return tiled.Gemm(gl.stage.ptr, S, g.tid, stream=True)

        def mix(mlp):
            """A block's input `x` and injection scales; `mlp`: the second half's."""
            g, scr = grid(), scratch()
            gemm = stage(g)
            an, ad, au, mn, md, mu, state, x = of(
                "a_norm", "a_di", "a_up", "m_norm", "m_di", "m_up", "state", "x"
            )
            norm, di = mlp.select(mn, an), mlp.select(md, ad)
            up, inj = mlp.select(mu, au), mlp.select(scr.inj_m, scr.inj_a)
            up_gemm = tiled.Gemm(
                gl.stage.ptr, S, g.tid, k_total=sh.LOWRANK, stream=True
            )
            g.at(mlp.select(lead, fx.Int32(0)))

            def up_loads():
                return direct.UpLoads(
                    g, up_gemm, up, state, scr.rsq, norm, S, key.hc_eps
                )

            if mlp:
                arrive(g)
            # no CTA writes them, so they may land in the barrier's wait
            pending = direct.down_loads(g, di) if early else None
            if mlp:
                wait(g)
            ahead = up_loads() if early else None
            source = direct.NormedState(sh, state, scr.rsq, norm, key.hc_eps)
            direct.mix_down(g, gemm, source, di, scr.part, S, pending)
            grid_sync(g)
            ahead = ahead if early else up_loads()
            direct.mix_reduce(g, scr.part, scr.down, inj, S)
            grid_sync(g)
            hc.mix_up(g, up_gemm, aux_f32, scr.down, up, x, S, ahead)

        def front():
            g, scr = grid(), scratch()
            gemm = stage(g)
            w_qkv, w_ix, qkv_out, ix_out, x = of(
                "w_qkv", "w_ix", "qkv_out", "ix_out", "x"
            )
            g.at(fx.Int32(0), 2)
            grid_sync(g)
            if const_expr(early):
                qsa_.proj(g, gemm, sh, w_qkv, w_ix, x, qkv_out, ix_out, scr.part, S)
            else:
                qsa_.proj_wide(g, gemm, w_qkv, w_ix, x, scr.part, S)
                grid_sync(g)
                qsa_.sum_wide(g, scr.part, qkv_out, ix_out, S)

        def gdn_block():
            """The GDN from its projection to out_proj's partials."""
            g, scr = grid(), scratch()
            gemm = stage(g)
            qkvz, ba, conv, a_log, dt_bias, norm = of(
                "w_qkvz", "w_ba", "w_conv", "a_log", "dt_bias", "gdn_norm"
            )
            x, st_idx, conv_state, ssm, conv_stride, ssm_stride, w_out = of(
                "x",
                "st_idx",
                "conv_state",
                "ssm",
                "conv_stride",
                "ssm_stride",
                "w_out",
            )
            w = gdn.Bufs(
                **sh._asdict(),
                qkvz=qkvz,
                ba=ba,
                conv=conv,
                a_log=a_log,
                dt_bias=dt_bias,
                norm=norm,
            )
            b = gdn.Bufs(
                **sh._asdict(),
                x=x,
                ba=scr.ba,
                core=scr.core,
                part=scr.part,
                st_idx=st_idx,
                conv_state=conv_state,
                conv_stride=conv_stride,
                ssm=ssm,
                ssm_stride=ssm_stride,
            )
            slots = sm.slots.ptr
            out_w = tiled.Bf16Weights(w_out, sh.HIDDEN, sh.VALUE_DIM)
            g.at(fx.Int32(0), 2)
            gdn_ring.load_slots(g, b, slots, S)
            proj_w = grid_sync(g, lambda: gdn_ring.proj_loads(g, w))
            gdn_ring.proj(g, gemm, w, b, S, proj_w)
            norm_w = grid_sync(g, lambda: gdn_ring.norm_load(g, w))
            gdn_ring.recur(g, w, b, aux_f32, slots, S, key.gdn_eps, norm_w)
            ahead = grid_sync(
                g,
                (lambda: tiled.unit_preload(gemm, out_w, out_plan, g.bid))
                if early
                else None,
            )
            source = tiled.Source(scr.core, sh.VALUE_DIM)
            gdn_ring.out(g, gemm, out_w, source, scr.part, sh.VALUE_DIM, ahead)

        def back():
            """A QSA layer's o_proj, to its partials."""
            g, scr = grid(), scratch()
            gemm = stage(g)
            w_out, attn, gate = of("w_out", "attn", "gate")
            weights = tiled.Bf16Weights(w_out, sh.HIDDEN, sh.QSA_CORE)
            source = gdn.GatedCore(attn, gate, sh.QSA_CORE)
            gdn_ring.out(g, gemm, weights, source, scr.part, sh.QSA_CORE)

        def attn_combine():
            g, scr = grid(), scratch()
            g.at(is_gdn.select(fx.Int32(5), fx.Int32(0)))
            grid_sync(g)
            state = of("state")[0]
            direct.combine(g, scr.part, out_plan.splits, state, scr.inj_a, scr.rsq, S)

        def mlp_block():
            g, scr = grid(), scratch()
            gemm = stage(g)
            state, x, w_gate = of("state", "x", "w_gate")
            tensors = moe_ring.Tensors(
                fresh(table), TABLE.index("w13"), TABLE.index("shared_w13")
            )
            b = moe.Bufs(
                scr.part,
                scr.route,
                scr.x4,
                scr.x4s,
                scr.mpart,
                scr.mpart2,
                scr.split,
            )
            tag = ld(of("epoch")[0], 0, fx.Int32) * 128 + layer * 2 + 2
            g.at(lead, 2)
            router_w = grid_sync(
                g,
                (
                    lambda: tiled.unit_preload(
                        gemm, moe.router_weights(sh, w_gate), moe.router_plan(sh), g.bid
                    )
                )
                if early
                else None,
            )
            moe.router(g, gemm, w_gate, x, scr.part, router_w)
            grid_sync(g)
            moe.quantize_rows(g, x, scr.x4, scr.x4s, S)
            moe_ring.route(g, scr.part, scr.route, S)
            grid_sync(g)
            moe_ring.experts(g, shape, moe.lds_view(ml), b, tensors, tag)
            grid_sync(g)
            moe_ring.combine(g, b, tag, state, scr.inj_m, scr.rsq, S)

        def body(half):
            if (half == 1) | (which != BACK):
                mix(half == 1)
            if half == 0:
                # the QSA's pieces go behind the rest: what most launches step
                # through stays in one stretch of code
                if unlikely(is_front):
                    front()
                else:
                    if unlikely(is_back):
                        back()
                    else:
                        gdn_block()
                    attn_combine()
            else:
                mlp_block()

        prologue(grid())
        halves = is_front.select(fx.Int32(1), fx.Int32(2))
        for half in range(fx.Int32(0), halves, fx.Int32(1)):
            body(half)

    @flyc.jit
    def launch(
        table: Int64,
        sync: Int64,
        sync_next: Int64,
        layer: Int32,
        which: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kernel(table, sync, sync_next, layer, which).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    ABI.check(kernel, launch)
    return launch
