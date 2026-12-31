# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The wide decode's stages on MI355X against float64 references with the
stock path's rounding points, at the shapes of Qwen3.8-Flash-Next at TP2 and
TP1, one GPU (the TP exchange with one rank): the batch-tiled GEMM on each weight
format, the gated residual (stats, mix, combine), the gated delta net (input
projection + conv, recurrence + gated norm, out_proj into the exchange) and
the MoE (router, routing, AITER-layout experts in place, combine).

Tolerances: an output rounded to bf16 is within one bf16 ulp (2^-8 relative)
of the reference rounded at the same points, two where it follows another
bf16-rounded value; a max-relative bound of 1e-2 covers that. Routing is
compared as sets: bf16 logits tie at the top-k boundary, so a few rows may
pick different experts; their outputs are excluded from the MoE bound."""

import json
import os
from pathlib import Path

import pytest
import torch

from vllm.platforms import current_platform

from . import reference as ref
from .reference import mxfp4, shuffle_data, shuffle_scale

# Measured MI355X per-row worst-case relative L2 tolerances (~1.3-1.5x headroom).
GEMM_BF16_RTOL = 1e-5  # measured ~1e-6 (f32 accumulation of bf16 products)
GEMM_MXFP4_RTOL = 1e-5  # measured ~1e-6 (f32 accumulation of dequantized MXFP4)
HC_RRMS_RTOL = 1e-5  # measured ~2e-6 (fp32 rsqrt)
HC_INJ_RTOL = 1e-3  # measured ~5e-4 (bf16 intermediate + sigmoid)
HC_RTOL = 1e-2  # measured ~5e-3 (two bf16 roundings)
GDN_RTOL = 1e-2  # measured ~5e-3 (bf16 conv/core/state)
GDN_OUT_RTOL = 2e-2  # measured ~1e-2 (bf16 core -> MXFP4 out_proj)
MOE_ROUTE_AGREE_MIN = 0.85
MOE_LOGIT_MARGIN = 1e-3  # non-tie logit gap above which routing must agree
MOE_WS_ATOL = 1e-5  # measured ~2e-6
MOE_MEDIAN_RTOL = 5e-3  # measured ~2e-3
MOE_RTOL = 5e-2  # measured ~2e-2 (worst-row across active rows)
EXCHANGE_INT4_MEDIAN_FACTOR = 1.5
EXCHANGE_INT4_MEDIAN_ATOL = 5e-3
EXCHANGE_INT4_MAX_RTOL = 0.25  # worst-row INT4 line codec + MoE error
QSA_ATTN_RTOL = 1e-2  # measured ~5e-3 (fp32 softmax -> bf16)
QSA_SCORE_RTOL = 1e-5  # measured ~2e-6 (f32 MFMA scores)
QSA_PROJ_RTOL = 1e-2  # measured ~4e-3 (bf16 GEMM)
QSA_PREP_RTOL = 1e-2  # measured ~5e-3 (GemmaRMSNorm + RoPE -> bf16)
TWO_SIDED_SLACK = 1.08  # mono worst-row error <= 1.08x stock's error vs exact f64


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


pytestmark = pytest.mark.skipif(
    not _on_gfx950(), reason="the wide kernels need gfx950 (MI355X)"
)

ROWS = 128
# the step widths each stage is checked at: every width 1-5, the partial
# exchange lines of 12 and 129, and every new capture size through 192
WIDTHS = [1, 2, 3, 4, 5, 8, 12, 16, 32, 128, 129, *range(136, 193, 8)]
SMALL = [w for w in WIDTHS if w <= 16]
CODECS = ["bf16", "int4"]


def _tp2_skip():
    """TP2 needs the full 256-CU grid (`runtime.platform_reasons`)."""
    if not _on_gfx950():
        return []
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import BLOCKS

    return [pytest.mark.skipif(BLOCKS < 256, reason=f"TP2 on {BLOCKS} CUs")]


def tp_cases(tp2, tp1):
    """`pytest.param`s `(tp, *case)`: TP2's cases keep the ids they have
    without `tp`, TP1's are `tp1-<case>`."""
    params = []
    for tp, cases, prefix in ((2, tp2, ""), (1, tp1, "tp1-")):
        marks = _tp2_skip() if tp == 2 else []
        for case in cases:
            case = case if isinstance(case, tuple) else (case,)
            params.append(
                pytest.param(
                    tp, *case, id=prefix + "-".join(map(str, case)), marks=marks
                )
            )
    return params


def row_rel_l2(a: torch.Tensor, b: torch.Tensor, floor: float = 1e-12) -> torch.Tensor:
    """Per-row relative L2 error `||a_r - b_r||_2 / max(||b_r||_2, floor)`."""
    a2 = a.double().cpu().reshape(a.shape[0], -1)
    b2 = b.double().cpu().reshape(b.shape[0], -1)
    return (a2 - b2).norm(dim=1) / b2.norm(dim=1).clamp(min=floor)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """Worst-row relative L2 error for >=2D tensors, or whole-tensor relative
    L2 for 1D tensors (with safe floor for near-zero rows)."""
    if a.ndim <= 1:
        a1, b1 = a.double().cpu().flatten(), b.double().cpu().flatten()
        return ((a1 - b1).norm() / b1.norm().clamp(min=1e-12)).item()
    return row_rel_l2(a, b).max().item()


class Harness:
    """A one-GPU launch environment: sync slots, health, a one-rank mailbox."""

    def __init__(self):
        from aiter.ops.flydsl.quick_allreduce_int4_ipc import UncachedIpcHeap

        from vllm.models.qwen4_exp.amd.specialized_decode.runtime.peer import (
            _DeviceBytes,
        )
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.common import grid
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import exchange

        self.dev = torch.device("cuda")
        self.sync = torch.zeros(grid.sync_words(), dtype=torch.int32, device=self.dev)
        self.health = torch.zeros(8192, dtype=torch.int32, device=self.dev)
        self.epoch = torch.zeros(4, dtype=torch.int32, device=self.dev)
        nbytes = exchange.mailbox_bytes(1)
        self.mbox = UncachedIpcHeap.alloc_uncached(nbytes)
        self.mbox_t = torch.as_tensor(
            _DeviceBytes(self.mbox, nbytes), device=self.dev
        ).view(torch.int32)
        self.mbox_t.zero_()
        self.seq = 0

    def sync_args(self):
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
            FOLD_BASE,
            SLOT_WORDS,
        )

        base = self.sync.data_ptr()
        k = self.seq % 2
        self.seq += 1
        return [
            base + 4 * k * SLOT_WORDS,
            base + 4 * (1 - k) * SLOT_WORDS,
            base + 4 * FOLD_BASE,
            self.health.data_ptr(),
        ]

    def exchange_y(self, rows, slot, codec="bf16"):
        """The rank's partial in exchange slot `slot` as [rows, HIDDEN]."""
        return exchange_lines(self.mbox_t, 1, slot, 0, rows, codec)


def exchange_lines(mbox, tp, slot, src, rows, codec):
    """Source rank `src`'s lines in exchange slot `slot` of a mailbox (i32
    words) as [rows, HIDDEN]."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import HIDDEN
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import (
        exchange as ex,
    )

    words, lpg = ex.row_words(), ex.lines_per_group(rows)
    at = (slot * tp + src) * words
    row = mbox[at : at + ex.payload_words(rows, codec)]
    if codec == "int4":
        return ref.int4_lines(row, rows, ex.GROUPS, lpg, HIDDEN)
    y = row.contiguous().view(torch.bfloat16).view(ex.GROUPS, lpg, ex.TOKENS, ex.COLS)
    return y.permute(1, 2, 0, 3).reshape(lpg * ex.TOKENS, HIDDEN)[:rows]


@pytest.fixture(scope="module")
def harness():
    return Harness()


# --------------------------------------------------------------------------
# kernels: one stage family a launch, built from the package's stages
# --------------------------------------------------------------------------


def _gemm_kernel(rows, n, k, splits, fmt, fold):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import Int64

    default_stream = fx.Stream(None)

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
        Grid,
        grid_sync,
        prologue,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import CM_DEV, st
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import BLOCKS, THREADS
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import tiled

    plan = tiled.SplitK(n, k, splits)

    @fx.struct
    class Smem:
        stage: fx.Array[fx.Int32, tiled.stage_words(rows, plan.per), 16]
        word: fx.Array[fx.Int32, 4, 16]

    def weights(w, ws):
        if fmt == "bf16":
            return tiled.Bf16Weights(w, n, k)
        return tiled.Fp4Weights(w, ws, n, k, shuffled=fmt == "fp4_asm")

    @flyc.kernel(
        name=f"t_gemm_{rows}_{n}_{k}_{splits}_{fmt}_{int(fold)}",
        known_block_size=[THREADS, 1, 1],
    )
    def kern(
        x: Int64,
        w: Int64,
        ws: Int64,
        out: Int64,
        part: Int64,
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
    ):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        sm = fx.SharedAllocator().allocate(Smem).peek()
        g = Grid(tid, bid, s0, s1, folds, health, fx.Int64(0), sm.word.ptr)
        prologue(g)
        gemm = tiled.Gemm(sm.stage.ptr, rows, tid, k_total=k, chunks=plan.per)
        if fx.const_expr(not fold):
            tiled.gemm_units(
                bid,
                BLOCKS,
                gemm,
                tiled.Source(x, k),
                weights(w, ws),
                plan,
                tiled.partial_epilogue(gemm, plan, part),
            )
            grid_sync(g)
            n4 = plan.padded // 4
            for i in range(bid * THREADS + tid, rows * n4, BLOCKS * THREADS):
                tot = tiled.sum_partials4(part, plan, rows, i // n4, i % n4 * 4)
                st(out, i * 4, fx.Vector.from_elements(tot, fx.Float32), cm=CM_DEV)
        else:

            def finish(group, first, lane, acc):
                for t in fx.range_constexpr(gemm.tiles):
                    token = t * 16 + lane % 16
                    if token < rows:
                        st(out, token * plan.padded + first + lane // 16 * 4, acc[t])

            epi, after = tiled.fold(g, gemm, plan, part, 0, finish)
            tiled.gemm_units(
                bid, BLOCKS, gemm, tiled.Source(x, k), weights(w, ws), plan, epi, after
            )

    @flyc.jit
    def launch(
        x: Int64,
        w: Int64,
        ws: Int64,
        out: Int64,
        part: Int64,
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
        stream: fx.Stream = default_stream,
    ):
        kern(x, w, ws, out, part, s0, s1, folds, health).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch, plan


def _check_gemm(harness, rows, n, k, splits, fmt, fold):
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(rows, k, generator=gen).to(torch.bfloat16)
    if fmt == "bf16":
        w = (torch.randn(n, k, generator=gen) * 0.05).to(torch.bfloat16)
        wref, wd, wsd = w.double(), w.cuda(), torch.zeros(1, device="cuda")
    else:
        packed, sc, wref = mxfp4(n, k, gen)
        if fmt == "fp4_triton":
            wd, wsd = packed.cuda(), sc.T.contiguous().cuda()
        else:
            wd, wsd = shuffle_data(packed).cuda(), shuffle_scale(sc).cuda()
    launch, plan = _gemm_kernel(rows, n, k, splits, fmt, fold)
    out = torch.zeros(rows, plan.padded, device="cuda")
    part = torch.zeros(plan.partial_words(rows), device="cuda")
    xd = x.cuda()
    launch(
        xd.data_ptr(),
        wd.data_ptr(),
        wsd.data_ptr(),
        out.data_ptr(),
        part.data_ptr(),
        *harness.sync_args(),
        torch.cuda.current_stream(),
    )
    torch.accelerator.synchronize()
    assert harness.health[0].item() == 0
    gemm_rtol = GEMM_BF16_RTOL if fmt == "bf16" else GEMM_MXFP4_RTOL
    assert rel(out[:, :n], x.double() @ wref.double().T) < gemm_rtol


@pytest.mark.parametrize(
    "rows, fmt",
    [(ROWS, "fp4_triton"), (ROWS, "fp4_asm"), (1, "fp4_asm"), (12, "fp4_asm")]
    + [(w, fmt) for w in (136, 160, 192) for fmt in ("fp4_triton", "fp4_asm")]
    + [(w, "bf16") for w in WIDTHS],
)
@pytest.mark.parametrize("fold", [False, True])
def test_tiled_gemm(harness, rows, fmt, fold):
    """`x @ W.T` of the gated residual's down shape (split K, summed in order
    or folded by the last arriver), bf16 or MXFP4 weights in either AITER
    layout: f32 accumulation of exact bf16 products."""
    _check_gemm(harness, rows, 352, 2560, 4, fmt, fold)


@pytest.mark.parametrize("rows", [1, 2, 4, 8, 16])
@pytest.mark.parametrize(
    "n, k, splits, fmt, fold",
    [
        (352, 2560, 2, "bf16", False),
        (256, 2560, 4, "fp4_asm", True),
        (192, 320, 1, "bf16", False),
    ],
)
def test_tiled_gemm_resident(harness, rows, n, k, splits, fmt, fold):
    """The resident stage of widths up to `tiled.RESIDENT_MAX`: a unit's
    whole K slice (10 chunks, 5 chunks, a ragged K of 320) staged once."""
    _check_gemm(harness, rows, n, k, splits, fmt, fold)


def test_fp4_shuffle_matches_aiter():
    """The shuffled layout the kernels read is AITER's `shuffle_weight`."""
    from aiter.ops.shuffle import shuffle_weight

    gen = torch.Generator().manual_seed(1)
    packed = torch.randint(0, 256, (2, 64, 128), generator=gen, dtype=torch.uint8)
    assert torch.equal(
        shuffle_weight(packed.cuda(), layout=(16, 16)).cpu().view(torch.uint8),
        shuffle_data(packed),
    )


# --------------------------------------------------------------------------
# the gated residual: stats, mix (down, reduce, up), exchange push, combine
# --------------------------------------------------------------------------

EPS = 1e-6


def _hc_kernel(rows, codec="bf16", combine=True, cold=False, projected=False):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import Int64

    default_stream = fx.Stream(None)

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
        Grid,
        grid_sync,
        prologue,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import (
        CM_DEV,
        ld_i32x4,
        lds_st,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        BLOCKS,
        HIDDEN,
        LOWRANK,
        THREADS,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import exchange as ex
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import hc, tiled

    chunks = max(hc.down_plan(rows).per, hc.UP_CHUNKS)
    aux_words = max(hc.up_lds_words(rows), ex.GroupTile.words(rows))

    @fx.struct
    class Smem:
        stage: fx.Array[fx.Int32, tiled.stage_words(rows, chunks), 16]
        aux: fx.Array[fx.Int32, aux_words, 16]
        word: fx.Array[fx.Int32, 4, 16]

    @flyc.kernel(
        name=f"t_hc_{rows}_{codec}_{int(combine)}_{int(cold)}_{int(projected)}",
        known_block_size=[THREADS, 1, 1],
    )
    def kern(
        state: Int64,
        norm_w: Int64,
        w_di: Int64,
        w_up: Int64,
        x_out: Int64,
        inj: Int64,
        rrms: Int64,
        part: Int64,
        down: Int64,
        y: Int64,
        mbox: Int64,
        rrms2: Int64,
        epoch: Int64,
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
    ):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        sm = fx.SharedAllocator().allocate(Smem).peek()
        g = Grid(tid, bid, s0, s1, folds, health, fx.Int64(0), sm.word.ptr)
        prologue(g)
        # past the resident widths the down weights issued during the stats, as
        # the layer kernels do up to ``tiled.PRELOAD_ROWS``
        pre = None
        if fx.const_expr(not tiled.resident(rows)):
            down_w = hc.down_weights(w_di)
            early = tiled.Gemm(sm.stage.ptr, rows, tid, chunks=chunks)
            pre = tiled.unit_preload(early, down_w, hc.down_plan(rows), g.bid)
        hc.stats(g, state, rrms, rows, EPS)
        gemm = tiled.Gemm(sm.stage.ptr, rows, tid, chunks=chunks)
        up = tiled.Gemm(sm.stage.ptr, rows, tid, k_total=LOWRANK, chunks=chunks)
        if fx.const_expr(tiled.resident(rows)):
            # one phase with tagged hand-offs, its weights issued inside the
            # barrier before it (or, ``cold``, in it), as the layer kernels do
            # (``part``, ``down``: the tagged partials and low-rank rows)
            issue = None if cold else (lambda: hc.mix_issue(g, w_di, w_up, rows))
            pending = grid_sync(g, issue)
            tag = fx.Int32(ld_i32x4(epoch, 0)[0]) * 128 + 7
            hc.mix_resident(
                g,
                gemm,
                up,
                sm.aux.ptr,
                state,
                rrms,
                norm_w,
                w_di,
                w_up,
                x_out,
                inj,
                (part, down),
                tag,
                rows,
                pending,
            )
        else:
            grid_sync(g)
            pre_up = hc.UpLoads(g, up, w_up, state, rrms, norm_w, rows)
            hc.mix_down(g, gemm, state, rrms, norm_w, w_di, part, pre)
            grid_sync(g)
            hc.mix_reduce(g, part, down, inj, rows, True)
            grid_sync(g)
            hc.mix_up(g, up, sm.aux.ptr, down, w_up, x_out, rows, pre_up)
        if fx.const_expr(projected):
            grid_sync(g)
            xch = ex.Exchange([fx.Int64(mbox)], mbox, 0, 1, 1, fx.Int32(0), rows, codec)
            hc.combine(g, xch, state, inj, rrms2, rows, EPS, y)
        elif fx.const_expr(combine):
            grid_sync(g)
            # y through a one-rank exchange (a 64-column group a CTA), then the
            # combine
            tag = fx.Int32(ld_i32x4(epoch, 0)[0]) * 128 + 5
            xch = ex.Exchange([fx.Int64(mbox)], mbox, 0, 1, 1, tag, rows, codec)
            tile = ex.GroupTile(sm.aux.ptr, rows)
            for grp in range(bid, ex.GROUPS, BLOCKS):
                for idx in range(tid, rows * 8, THREADS):
                    token, piece = idx // 8, idx % 8
                    at = (token * HIDDEN + grp * 64 + piece * 8) // 2
                    w = ld_i32x4(y, at, CM_DEV)
                    lds_st(tile.ptr + token * ex.GroupTile.STRIDE + piece * 4, w)
                fx.barrier()
                ex.push_tile(g, xch, tile, grp)
                fx.barrier()
            hc.combine(g, xch, state, inj, rrms2, rows, EPS)

    @flyc.jit
    def launch(
        state: Int64,
        norm_w: Int64,
        w_di: Int64,
        w_up: Int64,
        x_out: Int64,
        inj: Int64,
        rrms: Int64,
        part: Int64,
        down: Int64,
        y: Int64,
        mbox: Int64,
        rrms2: Int64,
        epoch: Int64,
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
        stream: fx.Stream = default_stream,
    ):
        kern(
            state,
            norm_w,
            w_di,
            w_up,
            x_out,
            inj,
            rrms,
            part,
            down,
            y,
            mbox,
            rrms2,
            epoch,
            s0,
            s1,
            folds,
            health,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


@pytest.mark.parametrize("codec", CODECS)
@pytest.mark.parametrize("rows", WIDTHS)
def test_gated_residual(harness, rows, codec):
    """The mix's normalized gated mean and injection scales, the combine's new
    state and its rrms; with `int4` exchange lines the combine adds the
    codec's round trip of the block output."""
    _check_gated_residual(harness, rows, codec, True)


@pytest.mark.parametrize("cold", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 4, 8, 16])
def test_gated_residual_resident(harness, rows, cold):
    """The one-phase mix of the resident widths, its weights issued ahead or
    (`cold`) in the phase, then the combine."""
    _check_gated_residual(harness, rows, "bf16", True, cold)


@pytest.mark.parametrize("rows", [4, 8, 32])
def test_projected_back(harness, rows):
    """A completed TP1 projection feeds combine without a peer exchange."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layer as K

    key = K.LayerBuild(kind="gdn_back", tokens=rows, tp=1, projected=True)
    K.compile_only(key)
    assert K.phase_names(key)[1] == "combine"
    _check_gated_residual(harness, rows, "bf16", True, projected=True)


@pytest.mark.parametrize("kind,tp", [("gdn_front", 1), ("gdn_back", 2)])
def test_projected_back_rejects_invalid_launch(kind, tp):
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layer as K

    with pytest.raises(ValueError, match="TP1 gdn_back"):
        K.LayerBuild(kind=kind, tokens=4, tp=tp, projected=True)


@pytest.mark.parametrize("rows", [4, 8])
def test_fp8_verify_projection(rows):
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.guards import (
        check_fp8_projection,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L

    x = torch.empty(rows, L.HIDDEN, dtype=torch.bfloat16, device="cuda")
    check_fp8_projection(torch.empty_like(x), x)
    for invalid in (
        x.float(),
        x[:-1],
        x.t().contiguous().t(),
        torch.empty_like(x, device="cpu"),
    ):
        with pytest.raises(RuntimeError, match="contiguous BF16 attention projection"):
            check_fp8_projection(invalid, x)


def test_fp8_verify_guards():
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.guards import (
        _fp8_reasons,
    )

    # Quark stores a transposed view of [N, K] and one scale per output.
    linear = torch.nn.Linear(96, 2560, bias=False)
    w = torch.empty((96, 2560), dtype=torch.float8_e4m3fn).t()
    linear.weight = torch.nn.Parameter(w, requires_grad=False)
    assert _fp8_reasons("ba", linear, 96, 2560)
    linear.register_buffer("weight_scale", torch.ones(96, 1))
    assert not _fp8_reasons("ba", linear, 96, 2560)
    for weight in (w.contiguous(), w.t(), w.bfloat16()):
        linear.weight = torch.nn.Parameter(weight, requires_grad=False)
        assert _fp8_reasons("ba", linear, 96, 2560)
    linear.weight = torch.nn.Parameter(w, requires_grad=False)
    for scale in (torch.ones(96, 1).half(), torch.ones(1, 1)):
        linear.weight_scale = scale
        assert _fp8_reasons("ba", linear, 96, 2560)


def _check_gated_residual(harness, rows, codec, combine, cold=False, projected=False):
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        DOWN_ROWS,
        HC,
        HC_HIDDEN,
        HIDDEN,
        LOWRANK,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import hc

    gen = torch.Generator().manual_seed(1)
    state = (torch.randn(rows, HC_HIDDEN, generator=gen) * 2).to(torch.bfloat16)
    norm_w = (torch.randn(HC_HIDDEN, generator=gen) * 0.1).to(torch.bfloat16)
    w_di = (torch.randn(DOWN_ROWS, HC_HIDDEN, generator=gen) * 0.02).to(torch.bfloat16)
    w_up = (torch.randn(HC_HIDDEN, LOWRANK, generator=gen) * 0.1).to(torch.bfloat16)
    y = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)
    y_lines = ref.int4_roundtrip(y) if codec == "int4" else y
    mixed, inj_r, new, rrms_r, rrms2_r = ref.gated_residual(
        state, norm_w, w_di, w_up, y_lines, HC, LOWRANK, EPS
    )

    d = {
        n: v.cuda()
        for n, v in dict(state=state, norm_w=norm_w, w_di=w_di, w_up=w_up, y=y).items()
    }
    x_out = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    inj, rrms, rrms2 = (torch.zeros(rows, HC, device="cuda") for _ in range(3))
    words = max(hc.down_plan(rows).partial_words(rows), hc.mix_words(rows)[0])
    part = torch.zeros(words, device="cuda")
    down = torch.zeros(rows, 2 * LOWRANK, dtype=torch.bfloat16, device="cuda")
    harness.mbox_t.zero_()
    _hc_kernel(rows, codec, combine, cold, projected)(
        d["state"].data_ptr(),
        d["norm_w"].data_ptr(),
        d["w_di"].data_ptr(),
        d["w_up"].data_ptr(),
        x_out.data_ptr(),
        inj.data_ptr(),
        rrms.data_ptr(),
        part.data_ptr(),
        down.data_ptr(),
        d["y"].data_ptr(),
        harness.mbox,
        rrms2.data_ptr(),
        harness.epoch.data_ptr(),
        *harness.sync_args(),
        torch.cuda.current_stream(),
    )
    torch.accelerator.synchronize()
    assert harness.health[0].item() == 0
    assert rel(rrms, rrms_r) < HC_RRMS_RTOL
    assert rel(inj, inj_r) < HC_INJ_RTOL
    assert rel(x_out, mixed) < HC_RTOL
    if combine:
        assert rel(d["state"], new) < HC_RTOL
        assert rel(rrms2, rrms2_r) < HC_INJ_RTOL


# --------------------------------------------------------------------------
# the TP exchange between two ranks, both mailboxes on this GPU
# --------------------------------------------------------------------------

SENTINEL = 0x5A5A5A5A  # a mailbox word no launch wrote


@pytest.fixture(scope="module")
def mailboxes():
    """Two ranks' mailboxes (uncached, as the peer-mapped ones) on one GPU."""
    from aiter.ops.flydsl.quick_allreduce_int4_ipc import UncachedIpcHeap

    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.peer import (
        _DeviceBytes,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import exchange

    nbytes = exchange.mailbox_bytes(2)
    ptrs = [UncachedIpcHeap.alloc_uncached(nbytes) for _ in range(2)]
    views = [
        torch.as_tensor(_DeviceBytes(p, nbytes), device="cuda").view(torch.int32)
        for p in ptrs
    ]
    return ptrs, views


def _exchange_kernel(rows, codec):
    """Rank `rank` of a two-rank exchange in slot 1: with `push`, its
    partial `y` [rows, HIDDEN] into both mailboxes (a 64-column group a
    CTA, as `gdn.out`'s last arrivers push); with `combine`, the combine
    of both ranks' lines from its own mailbox into `state`."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import Int32, Int64

    default_stream = fx.Stream(None)

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
        Grid,
        prologue,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import (
        CM_DEV,
        ld_i32x4,
        lds_st,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        BLOCKS,
        HIDDEN,
        THREADS,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import exchange as ex
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import hc

    @fx.struct
    class Smem:
        tile: fx.Array[fx.Int32, ex.GroupTile.words(rows), 16]
        word: fx.Array[fx.Int32, 4, 16]

    @flyc.kernel(name=f"t_xch_{rows}_{codec}", known_block_size=[THREADS, 1, 1])
    def kern(
        y: Int64,
        mbox0: Int64,
        mbox1: Int64,
        state: Int64,
        inj: Int64,
        rrms: Int64,
        epoch: Int64,
        rank: Int32,
        push: Int32,
        combine: Int32,
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
    ):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        sm = fx.SharedAllocator().allocate(Smem).peek()
        g = Grid(tid, bid, s0, s1, folds, health, fx.Int64(0), sm.word.ptr)
        prologue(g)
        bases = [fx.Int64(mbox0), fx.Int64(mbox1)]
        own = (rank == 1).select(bases[1], bases[0])
        tag = fx.Int32(ld_i32x4(epoch, 0)[0]) * 128 + 7
        xch = ex.Exchange(bases, own, rank, 2, 1, tag, rows, codec)
        tile = ex.GroupTile(sm.tile.ptr, rows)
        if push != 0:
            for grp in range(bid, ex.GROUPS, BLOCKS):
                for idx in range(tid, rows * 8, THREADS):
                    token, piece = idx // 8, idx % 8
                    w = ld_i32x4(
                        y, (token * HIDDEN + grp * 64 + piece * 8) // 2, CM_DEV
                    )
                    lds_st(tile.ptr + token * ex.GroupTile.STRIDE + piece * 4, w)
                fx.barrier()
                ex.push_tile(g, xch, tile, grp)
                fx.barrier()
        if combine != 0:
            hc.combine(g, xch, state, inj, rrms, rows, EPS)

    @flyc.jit
    def launch(
        y: Int64,
        mbox0: Int64,
        mbox1: Int64,
        state: Int64,
        inj: Int64,
        rrms: Int64,
        epoch: Int64,
        rank: Int32,
        push: Int32,
        combine: Int32,
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
        stream: fx.Stream = default_stream,
    ):
        kern(
            y,
            mbox0,
            mbox1,
            state,
            inj,
            rrms,
            epoch,
            rank,
            push,
            combine,
            s0,
            s1,
            folds,
            health,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


@pytest.mark.parametrize("codec", CODECS)
@pytest.mark.parametrize("rows", WIDTHS)
def test_exchange_two_ranks(harness, mailboxes, rows, codec):
    """Rank 1 pushes, then rank 0 pushes and combines, then rank 1 combines:
    both ranks' new states are the same bits (each decodes both copies, its
    own included, and adds them in rank order) and match the reference; each
    mailbox holds both ranks' lines and tagged flags, and nothing past a
    partial line's rows, past the step's payload or past its flags."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        HC,
        HC_HIDDEN,
        HIDDEN,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import exchange as ex

    ptrs, views = mailboxes
    gen = torch.Generator().manual_seed(4)
    ys = [torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16) for _ in "01"]
    state = (torch.randn(rows, HC_HIDDEN, generator=gen) * 2).to(torch.bfloat16)
    inj = 0.5 + torch.rand(rows, HC, generator=gen)
    lines = [ref.int4_roundtrip(y) if codec == "int4" else y.float() for y in ys]
    y = ref.bf((lines[0] + lines[1]).double())
    x = state.double().view(rows, HC, HIDDEN)
    new = ref.bf(x + y[:, None, :] * inj[..., None]).view(rows, HC_HIDDEN)

    for v in views:
        v.fill_(SENTINEL)
    yd = [y.cuda() for y in ys]
    states = [state.cuda() for _ in "01"]
    injd = inj.cuda()
    rrms = [torch.zeros(rows, HC, device="cuda") for _ in "01"]
    launch = _exchange_kernel(rows, codec)
    for rank, push, combine in ((1, 1, 0), (0, 1, 1), (1, 0, 1)):
        launch(
            yd[rank].data_ptr(),
            *ptrs,
            states[rank].data_ptr(),
            injd.data_ptr(),
            rrms[rank].data_ptr(),
            harness.epoch.data_ptr(),
            rank,
            push,
            combine,
            *harness.sync_args(),
            torch.cuda.current_stream(),
        )
    torch.accelerator.synchronize()
    assert harness.health[0].item() == 0
    assert torch.equal(states[0], states[1])
    assert torch.equal(rrms[0], rrms[1])
    assert rel(states[0], new) < HC_RTOL

    tag = harness.epoch[0].item() * 128 + 7
    words, lpg, lw = ex.row_words(), ex.lines_per_group(rows), ex.line_words(codec)
    live = torch.zeros(lpg * ex.TOKENS, dtype=torch.bool)
    live[:rows] = True
    for mbox in views:
        for src in range(2):
            got = exchange_lines(mbox, 2, 1, src, rows, codec).double().cpu()
            if codec == "int4":
                assert rel(got, lines[src]) < HC_RTOL
            else:
                assert torch.equal(got, ys[src].double())
            row = mbox[(2 + src) * words : (3 + src) * words].cpu()
            payload = row[: ex.payload_words(rows, codec)].view(ex.GROUPS, lpg, lw)
            if codec == "bf16":
                dead = payload.view(ex.GROUPS, lpg * ex.TOKENS, 32)[:, ~live]
            else:
                codes = payload[..., :64].reshape(ex.GROUPS, lpg * ex.TOKENS, 8)
                scales = payload[..., 64:].reshape(ex.GROUPS, lpg * ex.TOKENS, 2)
                dead = torch.cat([codes[:, ~live], scales[:, ~live]], -1)
            assert (dead == SENTINEL).all()
            rest = row[ex.payload_words(rows, codec) : ex.FLAGS_AT]
            assert (rest == SENTINEL).all()
            flags = row[ex.FLAGS_AT :]
            assert (flags[: ex.flag_words(rows)] == tag).all()
            assert (flags[ex.flag_words(rows) :] == SENTINEL).all()


# --------------------------------------------------------------------------
# the gated delta net: in_proj + conv, recurrence + gated norm, out_proj
# --------------------------------------------------------------------------


def _gdn_kernel(sh, rows, out=True, conv_stride=None, ssm_stride=None):
    """The GDN test launch. `conv_stride` and `ssm_stride` are the elements
    between two state slots (default: dense slots). vLLM pads the Mamba
    page to the attention page with prefix caching, so the slots of a real
    cache are further apart than a slot's size."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import Int64

    default_stream = fx.Stream(None)

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
        Grid,
        grid_sync,
        prologue,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import ld_i32x4
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        BLOCKS,
        HIDDEN,
        THREADS,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import exchange as ex
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import (
        gdn,
        tagged,
        tiled,
    )

    chunks = max(gdn.proj_plan(sh).per, gdn.out_plan(sh.VALUE_DIM).per)

    @fx.struct
    class Smem:
        stage: fx.Array[fx.Int32, tiled.stage_words(rows, chunks), 16]
        tile: fx.Array[fx.Int32, ex.GroupTile.words(rows), 16]
        red: fx.Array[fx.Float32, gdn.recur_lds_words(), 16]
        word: fx.Array[fx.Int32, 4, 16]

    conv_stride = conv_stride or 3 * sh.CONV_DIM
    ssm_stride = ssm_stride or sh.NV * 128 * 128
    name = f"t_gdn_tp{sh.TP}_{rows}_{int(out)}_{conv_stride}_{ssm_stride}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kern(
        x: Int64,
        wq: Int64,
        wq_scale: Int64,
        wba: Int64,
        wconv: Int64,
        a_log: Int64,
        dt_bias: Int64,
        normw: Int64,
        wo: Int64,
        wo_scale: Int64,
        qkv: Int64,
        z: Int64,
        ba: Int64,
        core: Int64,
        part: Int64,
        st_idx: Int64,
        conv_state: Int64,
        ssm: Int64,
        mbox: Int64,
        epoch: Int64,
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
    ):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        sm = fx.SharedAllocator().allocate(Smem).peek()
        g = Grid(tid, bid, s0, s1, folds, health, fx.Int64(0), sm.word.ptr)
        prologue(g)
        w = gdn.Bufs(
            **sh._asdict(),
            qkvz=wq,
            qkvz_s=wq_scale,
            shuffled=False,
            ba=wba,
            conv=wconv,
            a_log=a_log,
            dt_bias=dt_bias,
            norm=normw,
        )
        b = gdn.Bufs(
            **sh._asdict(),
            x=x,
            qkv=qkv,
            z=z,
            ba=ba,
            core=core,
            part=part,
            st_idx=st_idx,
            conv_state=conv_state,
            ssm=ssm,
            conv_stride=fx.Int64(conv_stride),
            ssm_stride=fx.Int64(ssm_stride),
        )
        # at the resident widths each GEMM's first weights are issued ahead,
        # the out_proj's inside the barrier before it, and the recurrence
        # polls the projection's tagged outputs, as the layer kernels do
        pre = tiled.resident(rows)
        gemm = tiled.Gemm(sm.stage.ptr, rows, tid, chunks=chunks)
        weights = tiled.Fp4Weights(wo, wo_scale, HIDDEN, sh.VALUE_DIM, False)
        if fx.const_expr(pre):
            gtag = fx.Int32(ld_i32x4(epoch, 0)[0]) * 128 + 9
            gdn.proj(g, gemm, w, b, rows, 0, gdn.proj_issue(g, w), gtag)
            gdn.recur(g, w, b, sm.red.ptr, rows, EPS, None, gtag)
            out_w = tiled.issue_unit(bid, tid, weights, gdn.out_plan(sh.VALUE_DIM))
            source = tagged.Pairs(g, core, sh.VALUE_DIM, gtag)
        else:
            # each GEMM's first weights preloaded, out_proj's during the
            # recurrence, as the layer kernels do up to ``tiled.PRELOAD_ROWS``
            proj_w = tiled.unit_preload(
                gemm, gdn.proj_weights(w), gdn.proj_plan(sh), g.bid
            )
            gdn.proj(g, gemm, w, b, rows, 0, proj_w)
            grid_sync(g)
            out_w = None
            if fx.const_expr(out):
                out_w = tiled.unit_preload(
                    gemm, weights, gdn.out_plan(sh.VALUE_DIM), g.bid
                )
            gdn.recur(g, w, b, sm.red.ptr, rows, EPS)
            source = tiled.Source(core, sh.VALUE_DIM)
            if fx.const_expr(out):
                grid_sync(g)
        if fx.const_expr(out):
            tag = fx.Int32(ld_i32x4(epoch, 0)[0]) * 128 + 3
            xch = ex.Exchange([fx.Int64(mbox)], mbox, 0, 1, 0, tag, rows)
            gdn.out(
                g,
                gemm,
                weights,
                source,
                part,
                ex.GroupTile(sm.tile.ptr, rows),
                xch,
                sh.VALUE_DIM,
                max(200, gdn.proj_plan(sh).groups),
                out_w,
            )

    @flyc.jit
    def launch(
        x: Int64,
        wq: Int64,
        wq_scale: Int64,
        wba: Int64,
        wconv: Int64,
        a_log: Int64,
        dt_bias: Int64,
        normw: Int64,
        wo: Int64,
        wo_scale: Int64,
        qkv: Int64,
        z: Int64,
        ba: Int64,
        core: Int64,
        part: Int64,
        st_idx: Int64,
        conv_state: Int64,
        ssm: Int64,
        mbox: Int64,
        epoch: Int64,
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
        stream: fx.Stream = default_stream,
    ):
        kern(
            x,
            wq,
            wq_scale,
            wba,
            wconv,
            a_log,
            dt_bias,
            normw,
            wo,
            wo_scale,
            qkv,
            z,
            ba,
            core,
            part,
            st_idx,
            conv_state,
            ssm,
            mbox,
            epoch,
            s0,
            s1,
            folds,
            health,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


@pytest.mark.parametrize("tp, rows", tp_cases(WIDTHS, (32, 64, 96, 128)))
def test_gated_delta_net(harness, tp, rows):
    """Conv outputs and states, z, the recurrent states, the gated-norm core
    and out_proj through the exchange; padding rows (slot 0: rows 3 and the
    last, the last alone below five rows, none at one row) leave the states
    alone and give a zero core."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import shard

    pads = sorted({min(3, rows - 1), rows - 1}) if rows > 1 else []
    _check_gated_delta_net(harness, shard(tp), rows, pads, True)


@pytest.mark.parametrize("tp, rows", tp_cases([1, 2, 4, 8, 16], (1, 16)))
def test_gated_delta_net_resident(harness, tp, rows):
    """The gated delta net at the resident widths, out_proj through the
    exchange; the last row of two or more pads."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import shard

    _check_gated_delta_net(
        harness, shard(tp), rows, [rows - 1] if rows > 1 else [], True
    )


def _check_gated_delta_net(harness, sh, rows, pads, out):
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import HIDDEN
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import gdn

    gen = torch.Generator().manual_seed(2)
    slots = rows + 9
    x = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)
    wq_data, wq_scale, wq = mxfp4(sh.QKVZ, HIDDEN, gen, 115, 121)
    wba = (torch.randn(sh.BA, HIDDEN, generator=gen) * 0.02).to(torch.bfloat16)
    wconv = (torch.randn(sh.CONV_DIM, 1, 4, generator=gen) * 0.5).to(torch.bfloat16)
    a_log = torch.randn(sh.NV, generator=gen) * 0.5
    dt_bias = (torch.randn(sh.NV, generator=gen) * 0.5).to(torch.bfloat16)
    normw = (1 + torch.randn(128, generator=gen) * 0.1).to(torch.bfloat16)
    wo_data, wo_scale, wo = mxfp4(HIDDEN, sh.VALUE_DIM, gen, 116, 121)
    st_idx = (torch.randperm(slots - 1, generator=gen)[:rows] + 1).to(torch.int32)
    st_idx[pads] = 0
    conv_state = torch.randn(slots, 3, sh.CONV_DIM, generator=gen).to(torch.bfloat16)
    ssm = torch.randn(slots, sh.NV, 128, 128, generator=gen) * 0.05
    conv_r, z_r, cs_r, ssm_r, core_r, y_r = ref.gated_delta_net(
        x, wq, wba, wconv, a_log, dt_bias, normw, wo, st_idx, conv_state, ssm, EPS
    )

    d = {
        n: v.cuda()
        for n, v in dict(
            x=x,
            wq_data=wq_data,
            wq_scale=wq_scale.T.contiguous(),
            wba=wba,
            wconv=wconv,
            a_log=a_log,
            dt_bias=dt_bias,
            normw=normw,
            wo_data=wo_data,
            wo_scale=wo_scale.T.contiguous(),
            st_idx=st_idx,
            conv_state=conv_state,
            ssm=ssm,
        ).items()
    }
    qkv_words, ba_words, core_words = gdn.handoff_words(sh, rows)
    qkv = torch.zeros(qkv_words, dtype=torch.int32, device="cuda")
    z = torch.zeros(rows, sh.VALUE_DIM, dtype=torch.bfloat16, device="cuda")
    ba = torch.zeros(ba_words, device="cuda")
    core = torch.zeros(core_words, dtype=torch.int32, device="cuda")
    part = torch.zeros(
        max(
            gdn.proj_plan(sh).partial_words(rows),
            gdn.out_plan(sh.VALUE_DIM).partial_words(rows),
        ),
        device="cuda",
    )
    harness.mbox_t.zero_()
    _gdn_kernel(sh, rows, out)(
        *[
            d[n].data_ptr()
            for n in (
                "x",
                "wq_data",
                "wq_scale",
                "wba",
                "wconv",
                "a_log",
                "dt_bias",
                "normw",
                "wo_data",
                "wo_scale",
            )
        ],
        qkv.data_ptr(),
        z.data_ptr(),
        ba.data_ptr(),
        core.data_ptr(),
        part.data_ptr(),
        d["st_idx"].data_ptr(),
        d["conv_state"].data_ptr(),
        d["ssm"].data_ptr(),
        harness.mbox,
        harness.epoch.data_ptr(),
        *harness.sync_args(),
        torch.cuda.current_stream(),
    )
    torch.accelerator.synchronize()
    assert harness.health[0].item() == 0
    if qkv_words == rows * sh.QKVZ:  # tagged (bf16 pair, tag) pairs, z included
        qkvz = qkv.view(rows, sh.QKVZ // 2, 2)[:, :, 0].contiguous()
        qkvz = qkvz.view(torch.bfloat16).view(rows, sh.QKVZ)
        qkv, z = qkvz[:, : sh.CONV_DIM], qkvz[:, sh.CONV_DIM :]
    else:
        qkv = qkv.view(torch.bfloat16).view(rows, sh.CONV_DIM)
    if core_words == rows * sh.VALUE_DIM:  # tagged (bf16 pair, tag) pairs
        core = core.view(rows, sh.VALUE_DIM // 2, 2)[:, :, 0].contiguous()
    core = core.view(torch.bfloat16).view(rows, sh.VALUE_DIM)
    assert rel(qkv, conv_r) < GDN_RTOL
    assert rel(z, z_r) < GDN_RTOL
    assert rel(d["conv_state"], cs_r) < GDN_RTOL
    assert rel(d["ssm"], ssm_r) < GDN_RTOL
    assert rel(core, core_r) < GDN_RTOL
    for p in pads:
        assert core[p].abs().max().item() == 0
    if out:
        assert rel(harness.exchange_y(rows, 0), y_r) < GDN_OUT_RTOL


def _gdn_weights(sh, gen):
    """Random GDN weights of one rank of shard `sh`: (kernel tensors by name,
    the reference's dequantized weights)."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import HIDDEN

    wq_data, wq_scale, wq = mxfp4(sh.QKVZ, HIDDEN, gen, 115, 121)
    wba = (torch.randn(sh.BA, HIDDEN, generator=gen) * 0.02).to(torch.bfloat16)
    wconv = (torch.randn(sh.CONV_DIM, 1, 4, generator=gen) * 0.5).to(torch.bfloat16)
    a_log = torch.randn(sh.NV, generator=gen) * 0.5
    dt_bias = (torch.randn(sh.NV, generator=gen) * 0.5).to(torch.bfloat16)
    normw = (1 + torch.randn(128, generator=gen) * 0.1).to(torch.bfloat16)
    wo_data, wo_scale, wo = mxfp4(HIDDEN, sh.VALUE_DIM, gen, 116, 121)
    dev = dict(
        wq_data=wq_data,
        wq_scale=wq_scale.T.contiguous(),
        wba=wba,
        wconv=wconv,
        a_log=a_log,
        dt_bias=dt_bias,
        normw=normw,
        wo_data=wo_data,
        wo_scale=wo_scale.T.contiguous(),
    )
    return {n: v.cuda() for n, v in dev.items()}, (
        wq,
        wba,
        wconv,
        a_log,
        dt_bias,
        normw,
        wo,
    )


def _gdn_step(harness, sh, rows, w, x, st_idx, conv_state, ssm):
    """One GDN launch (no out_proj) of rows `x` on state slots `st_idx`,
    updating `conv_state` and `ssm` in place (their slot strides as they
    come) -> the gated-norm core [rows, sh.VALUE_DIM] bf16."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import gdn

    # A new epoch a step: the tagged hand-offs of the resident widths and the
    # exchange tag carry the epoch, so a second launch on the same buffers
    # must not see the first launch's tags as ready.
    harness.epoch[0] += 1
    qkv_words, ba_words, core_words = gdn.handoff_words(sh, rows)
    qkv = torch.zeros(qkv_words, dtype=torch.int32, device="cuda")
    z = torch.zeros(rows, sh.VALUE_DIM, dtype=torch.bfloat16, device="cuda")
    ba = torch.zeros(ba_words, device="cuda")
    core = torch.zeros(core_words, dtype=torch.int32, device="cuda")
    part = torch.zeros(
        max(
            gdn.proj_plan(sh).partial_words(rows),
            gdn.out_plan(sh.VALUE_DIM).partial_words(rows),
        ),
        device="cuda",
    )
    harness.mbox_t.zero_()
    _gdn_kernel(sh, rows, False, conv_state.stride(0), ssm.stride(0))(
        x.data_ptr(),
        *[
            w[n].data_ptr()
            for n in (
                "wq_data",
                "wq_scale",
                "wba",
                "wconv",
                "a_log",
                "dt_bias",
                "normw",
                "wo_data",
                "wo_scale",
            )
        ],
        qkv.data_ptr(),
        z.data_ptr(),
        ba.data_ptr(),
        core.data_ptr(),
        part.data_ptr(),
        st_idx.data_ptr(),
        conv_state.data_ptr(),
        ssm.data_ptr(),
        harness.mbox,
        harness.epoch.data_ptr(),
        *harness.sync_args(),
        torch.cuda.current_stream(),
    )
    torch.accelerator.synchronize()
    assert harness.health[0].item() == 0
    if core_words == rows * sh.VALUE_DIM:  # tagged (bf16 pair, tag) pairs
        core = core.view(rows, sh.VALUE_DIM // 2, 2)[:, :, 0].contiguous()
    return core.view(torch.bfloat16).view(rows, sh.VALUE_DIM)


def _padded_states(sh, slots, gen, pad_conv, pad_ssm):
    """GDN conv and recurrent states of `slots` slots laid out as vLLM binds
    them with prefix caching: each slot padded past its size (the Mamba page
    padded to the attention page), so slot strides exceed the slot size. The
    padding is filled with a marker the kernels must not touch."""
    conv_dim, nv = sh.CONV_DIM, sh.NV
    conv_raw = torch.full((slots, 3 * conv_dim + pad_conv), 7.0).to(torch.bfloat16)
    ssm_raw = torch.full((slots, nv * 128 * 128 + pad_ssm), 7.0)
    conv = conv_raw[:, : 3 * conv_dim].view(slots, 3, conv_dim)
    ssm = ssm_raw[:, : nv * 128 * 128].view(slots, nv, 128, 128)
    conv.copy_(torch.randn(slots, 3, conv_dim, generator=gen).to(torch.bfloat16))
    ssm.copy_(torch.randn(slots, nv, 128, 128, generator=gen) * 0.05)
    return conv_raw, ssm_raw, conv, ssm


@pytest.mark.parametrize("tp, rows", tp_cases([1, 4, 16, 32, 128], (1, 4, 16, 32, 128)))
def test_gated_delta_net_prefix_cache_boundary(harness, tp, rows):
    """GDN prefix caching (`--enable-prefix-caching`) across a block boundary,
    on slots padded as vLLM pads them. Step 1 decodes every row on its old
    block's slot. vLLM's pre-forward copy then moves each state to the new
    block's slot (`MambaHybridModelState.preprocess_state`), and step 2
    decodes on the new slot. Checks: the new slots end where two in-place
    steps of the float64 reference end, the old slots still hold the state
    after step 1 (the cached prefix), and no other slot or padding changed.
    The last row of two or more is a graph pad row (slot 0) in both steps."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        HIDDEN,
        shard,
    )

    sh = shard(tp)
    gen = torch.Generator().manual_seed(5)
    w, (wq, wba, wconv, a_log, dt_bias, normw, wo) = _gdn_weights(sh, gen)
    slots = 2 * rows + 9
    perm = torch.randperm(slots - 1, generator=gen)[: 2 * rows] + 1
    old_idx = perm[:rows].to(torch.int32)
    new_idx = perm[rows:].to(torch.int32)
    pads = [rows - 1] if rows > 1 else []
    old_idx[pads] = 0
    new_idx[pads] = 0
    conv_raw, ssm_raw, conv, ssm = _padded_states(sh, slots, gen, 96, 1024)
    x1 = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)
    x2 = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)

    # The reference: two decode steps of each row on one slot, in place.
    def ref_step(x, idx, cs, ss):
        _, _, cs, ss, core, _ = ref.gated_delta_net(
            x, wq, wba, wconv, a_log, dt_bias, normw, wo, idx, cs, ss, EPS
        )
        return core, cs, ss

    core1_r, cs1_r, ss1_r = ref_step(x1, old_idx, conv, ssm)
    # The reference's second step runs on the old slots too: the copy moves
    # the state but does not change it, so the new slot must end equal to it.
    core2_r, cs2_r, ss2_r = ref_step(x2, old_idx, cs1_r, ss1_r)

    conv_raw_d, ssm_raw_d = conv_raw.cuda(), ssm_raw.cuda()
    conv_d = conv_raw_d[:, : conv[0].numel()].view(conv.shape)
    ssm_d = ssm_raw_d[:, : ssm[0].numel()].view(ssm.shape)
    old_d, new_d = old_idx.cuda(), new_idx.cuda()

    core1 = _gdn_step(harness, sh, rows, w, x1.cuda(), old_d, conv_d, ssm_d)
    live = [r for r in range(rows) if r not in pads]
    o, n = old_idx[live].long(), new_idx[live].long()
    assert rel(core1, core1_r) < 1e-2
    assert rel(conv_d[o], cs1_r[o]) < 1e-2
    assert rel(ssm_d[o], ss1_r[o]) < 1e-2

    # vLLM's prefix-caching pre-copy: the whole state of the old block's slot to
    # the new block's slot, before the next forward.
    conv_d[new_d[live]] = conv_d[old_d[live]]
    ssm_d[new_d[live]] = ssm_d[old_d[live]]
    after1_conv, after1_ssm = conv_raw_d.clone(), ssm_raw_d.clone()

    core2 = _gdn_step(harness, sh, rows, w, x2.cuda(), new_d, conv_d, ssm_d)
    assert rel(core2, core2_r) < 1e-2
    assert rel(conv_d[n], cs2_r[o]) < 1e-2
    assert rel(ssm_d[n], ss2_r[o]) < 1e-2
    for p in pads:
        assert core2[p].abs().max().item() == 0
    # Only the new slots changed in step 2: the old slots keep the cached
    # prefix state, and every other slot and all padding stay as they were.
    changed = torch.zeros(slots, dtype=torch.bool)
    changed[n] = True
    keep = (~changed).nonzero().flatten().cuda()
    assert torch.equal(conv_raw_d[keep], after1_conv[keep])
    assert torch.equal(ssm_raw_d[keep], after1_ssm[keep])
    # The padding past each slot still holds the marker after both steps.
    cpad, spad = conv[0].numel(), ssm[0].numel()
    assert torch.equal(conv_raw_d[:, cpad:].cpu(), conv_raw[:, cpad:])
    assert torch.equal(ssm_raw_d[:, spad:].cpu(), ssm_raw[:, spad:])


# --------------------------------------------------------------------------
# the MoE: router, routing + activation quant, experts in place, combine
# --------------------------------------------------------------------------

# the experts' padded intermediate a rank, by TP (real: 320 at TP2, 640 at TP1)
RIP = {1: 640, 2: 384}


def _moe_kernel(sh, rows, codec="bf16"):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import Int64

    default_stream = fx.Stream(None)

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
        Grid,
        grid_sync,
        prologue,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import ld_i32x4
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.plan import (
        source_digest,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import BLOCKS, THREADS
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import exchange as ex
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import moe, tiled

    digest = source_digest()  # FlyDSL does not hash the stages' sources
    rip = RIP[sh.TP]
    shape = moe.Shape(rows, rip, sh.RI)
    MoeLds = moe.lds_struct(shape)

    @fx.struct
    class GemmLds:
        stage: fx.Array[fx.Int32, tiled.stage_words(rows), 16]

    @fx.union
    class PhaseLds:
        gemm: GemmLds
        moe: MoeLds  # type: ignore[valid-type]

    @fx.struct
    class Smem:
        word: fx.Array[fx.Int32, 4, 16]

    @flyc.kernel(
        name=f"t_moe_tp{sh.TP}_{rows}_{codec}", known_block_size=[THREADS, 1, 1]
    )
    def kern(
        x: Int64,
        w_gate: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        part: Int64,
        route: Int64,
        x4: Int64,
        x4s: Int64,
        mpart: Int64,
        mpart2: Int64,
        flags: Int64,
        mbox: Int64,
        epoch: Int64,
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
    ):
        _ = (digest, sh, rip)
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        alloc = fx.SharedAllocator()
        sm = alloc.allocate(Smem).peek()
        ph = alloc.allocate(PhaseLds)
        g = Grid(tid, bid, s0, s1, folds, health, fx.Int64(0), sm.word.ptr)
        prologue(g)
        tag = fx.Int32(ld_i32x4(epoch, 0)[0]) * 128 + 9
        gemm = tiled.Gemm(ph.gemm.peek().stage.ptr, rows, tid)
        # past the resident widths the router's weights issued ahead, as the
        # layer kernels do up to ``tiled.PRELOAD_ROWS``
        pre = None
        if fx.const_expr(not tiled.resident(rows)):
            router_w = moe.router_weights(w_gate)
            pre = tiled.unit_preload(gemm, router_w, moe.router_plan(), g.bid)
        moe.mlp(
            g,
            shape,
            gemm,
            ph.moe.peek(),
            x,
            moe.Weights(w_gate, w13, w13s, w2, w2s),
            moe.Bufs(part, route, x4, x4s, mpart, mpart2, flags),
            ex.Exchange([fx.Int64(mbox)], mbox, 0, 1, 2, tag, rows, codec),
            lambda name, between=None: grid_sync(g, between),
            pre,
        )

    @flyc.jit
    def launch(
        x: Int64,
        w_gate: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        part: Int64,
        route: Int64,
        x4: Int64,
        x4s: Int64,
        mpart: Int64,
        mpart2: Int64,
        flags: Int64,
        mbox: Int64,
        epoch: Int64,
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
        stream: fx.Stream = default_stream,
    ):
        _ = (digest, sh, rip)
        kern(
            x,
            w_gate,
            w13,
            w13s,
            w2,
            w2s,
            part,
            route,
            x4,
            x4s,
            mpart,
            mpart2,
            flags,
            mbox,
            epoch,
            s0,
            s1,
            folds,
            health,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    return launch


def _expert_weights(gen, experts, rows, k, rows_real, k_real):
    """MXFP4 experts [experts, rows, k] in AITER's shuffled layouts, zero past
    `rows_real` rows of each half (`rows` covers two) and past `k_real`:
    (data, scales [experts, rows, pad8(k / 32)], dequantized f32)."""
    codes = torch.randint(0, 16, (experts, rows, k), generator=gen, dtype=torch.uint8)
    codes[:, :, k_real:] = 0
    cols = (k // 32 + 7) // 8 * 8
    sc = torch.full((experts, rows, cols), 127, dtype=torch.uint8)
    sc[:, :, : k // 32] = torch.randint(
        115, 128, (experts, rows, k // 32), generator=gen, dtype=torch.uint8
    )
    half = rows // 2 if rows_real < rows else rows
    for h in range(rows // half):
        codes[:, h * half + rows_real : (h + 1) * half] = 0
    deq = ref.E2M1[codes.long()] * torch.pow(
        2.0, sc[:, :, : k // 32].float() - 127
    ).repeat_interleave(32, -1)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return (
        shuffle_data(packed),
        shuffle_scale(sc.view(experts * rows, cols)).view(experts, rows, cols),
        deq,
    )


def _routed_inputs(gen, rows, picks):
    """`x` and a router gate whose top-k of row `b` is `picks[b]`: each
    expert has a near-orthogonal direction `u_e`; a row is the sum of its
    experts' directions (slightly unequal) plus noise, the gate rows `2
    u_e`."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        E_ALL,
        EXPERTS,
        HIDDEN,
    )

    u = torch.randn(EXPERTS, HIDDEN, generator=gen)
    u = u / u.norm(dim=1, keepdim=True)
    x = 0.05 * torch.randn(rows, HIDDEN, generator=gen)
    for b, pick in enumerate(picks):
        w = 1 + 0.1 * torch.rand(len(pick), 1, generator=gen)
        x[b] += (u[list(pick)] * w).sum(0) * 4
    gate = torch.randn(E_ALL, HIDDEN, generator=gen) * 0.05
    gate[:EXPERTS] = u * 2
    return x.to(torch.bfloat16), gate.to(torch.bfloat16)


def _split_assignments(ids):
    """The (row, slot) assignments of a step's split units (`moe.pieces`):
    units are (expert, <= 16 rows) in expert order, and a last round at most
    half full (every unit below 129 units, so every row of a narrow step)
    runs as two halves a unit."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        BLOCKS,
        E_ALL,
    )

    counts = torch.bincount(ids.flatten().long(), minlength=E_ALL).tolist()
    sizes = [min(16, c - k) for c in counts for k in range(0, c, 16)]
    r = len(sizes) % BLOCKS
    split = r if 0 < r <= BLOCKS // 2 else 0
    return sum(sizes[len(sizes) - split :])


def _skewed_picks(rows, gen):
    """A real-checkpoint-like B128 routing: 20 hot experts of 24 rows and 280
    of about 3 (328 units with the shared expert's 8: 72 run as halves)."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import TOPK

    left = torch.zeros(512, dtype=torch.long)
    left[:20] = 24
    rest = rows * TOPK - 480
    left[20:300] = rest // 280
    left[20 : 20 + rest % 280] += 1
    picks = []
    for _ in range(rows):
        pick = torch.topk(left.float() + 1e-3 * torch.rand(512, generator=gen), TOPK)
        left[pick.indices] -= 1
        picks.append(pick.indices.tolist())
    return picks


@pytest.mark.parametrize(
    "tp, rows, routing, codec",
    tp_cases(
        [
            (32, "random", "bf16"),
            (128, "random", "bf16"),
            (32, "hot", "bf16"),
            (128, "skewed", "bf16"),
            (128, "random", "int4"),
            (192, "hot", "bf16"),
            (192, "skewed", "bf16"),
        ]
        + [(w, "random", c) for w in (129, 136, 160, 192) for c in CODECS]
        + [(w, "random", c) for w in SMALL for c in CODECS]
        + [(w, "hot", "bf16") for w in (1, 4, 12)],
        [
            (12, "random", "bf16"),
            (16, "random", "int4"),
            (32, "hot", "bf16"),
            (64, "random", "bf16"),
            (64, "skewed", "bf16"),
            (96, "random", "bf16"),
            (128, "random", "bf16"),
            (128, "skewed", "bf16"),
        ],
    ),
)
def test_moe(harness, tp, rows, routing, codec):
    """Routing (as sets: bf16 logits tie at the top-k boundary) and weights,
    then the rows whose routing agrees against the reference's MXFP4
    activations; at most a few rows may route differently. Narrow `hot`
    (every row on the same experts) and `skewed` (from 128 rows) routings run
    split units as intermediate halves; 192 hot rows fill over half a grid, so
    do not."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        BLOCKS,
        E_ALL,
        EXPERTS,
        HIDDEN,
        SLOTS,
        TOPK,
        shard,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import moe

    sh = shard(tp)
    gen = torch.Generator().manual_seed(3)
    if routing == "random":
        x = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)
        w_gate = (torch.randn(E_ALL, HIDDEN, generator=gen) * 0.05).to(torch.bfloat16)
    elif routing == "hot":
        x, w_gate = _routed_inputs(gen, rows, [list(range(TOPK))] * rows)
    else:
        x, w_gate = _routed_inputs(gen, rows, _skewed_picks(rows, gen))
    rip = RIP[sh.TP]
    w13, w13s, w13d = _lazy_expert_weights(gen, E_ALL, 2 * rip, HIDDEN, sh.RI, HIDDEN)
    w2, w2s, w2d = _lazy_expert_weights(gen, E_ALL, HIDDEN, rip, HIDDEN, sh.RI)
    y_r, ids_r, ws_r = ref.moe(x, w_gate, w13d, w2d, EXPERTS, TOPK, sh.RI, rip)
    logits_r = ref.bf(x.double() @ w_gate.double().T)
    top_v_r, _ = torch.topk(logits_r[:, :EXPERTS], TOPK + 1, dim=-1)
    non_tie = (top_v_r[:, TOPK - 1] - top_v_r[:, TOPK]) > MOE_LOGIT_MARGIN

    d = {
        n: v.cuda()
        for n, v in dict(x=x, w_gate=w_gate, w13=w13, w13s=w13s, w2=w2, w2s=w2s).items()
    }
    part = torch.zeros(moe.router_plan().partial_words(rows), device="cuda")
    route = torch.zeros(2 * rows * SLOTS, dtype=torch.int32, device="cuda")
    x4 = torch.zeros(rows, HIDDEN // 8, dtype=torch.int32, device="cuda")
    x4s = torch.zeros(rows, HIDDEN // 32, dtype=torch.int32, device="cuda")
    mpart = torch.zeros(rows * SLOTS, HIDDEN, device="cuda")
    mpart2 = torch.zeros(rows * SLOTS, HIDDEN, device="cuda")
    flags = torch.zeros(rows * SLOTS, dtype=torch.int32, device="cuda")
    harness.mbox_t.zero_()
    _moe_kernel(sh, rows, codec)(
        *[d[n].data_ptr() for n in ("x", "w_gate", "w13", "w13s", "w2", "w2s")],
        part.data_ptr(),
        route.data_ptr(),
        x4.data_ptr(),
        x4s.data_ptr(),
        mpart.data_ptr(),
        mpart2.data_ptr(),
        flags.data_ptr(),
        harness.mbox,
        harness.epoch.data_ptr(),
        *harness.sync_args(),
        torch.cuda.current_stream(),
    )
    torch.accelerator.synchronize()
    assert harness.health[0].item() == 0
    ids = route[: rows * SLOTS].view(rows, SLOTS).cpu()
    ws = route[rows * SLOTS :].view(torch.float32).view(rows, SLOTS).cpu()
    agree = (torch.sort(ids, 1).values == torch.sort(ids_r.int(), 1).values).all(1)
    assert agree.float().mean().item() >= MOE_ROUTE_AGREE_MIN
    if non_tie.any():
        assert agree[non_tie].all()
    ws_err = (torch.sort(ws, 1).values - torch.sort(ws_r.float(), 1).values).abs()[
        agree
    ]
    assert ws_err.max().item() < MOE_WS_ATOL
    # Replay identical fixed router expert IDs and weights for expert output check.
    y_fixed_r, _, _ = ref.moe(
        x,
        w_gate,
        w13d,
        w2d,
        EXPERTS,
        TOPK,
        sh.RI,
        RIP[sh.TP],
        ids=ids.long(),
        ws=ws.double(),
    )
    y = harness.exchange_y(rows, 2, codec).double().cpu()
    err = row_rel_l2(y, y_fixed_r)
    if codec == "int4":
        q_err = row_rel_l2(ref.int4_roundtrip(y_fixed_r), y_fixed_r)
        assert (
            err.median().item()
            < EXCHANGE_INT4_MEDIAN_FACTOR * q_err.median().item()
            + EXCHANGE_INT4_MEDIAN_ATOL
        )
        assert err.max().item() < EXCHANGE_INT4_MAX_RTOL
    else:
        assert err.median().item() < MOE_MEDIAN_RTOL
        assert err.max().item() < MOE_RTOL
    tag = harness.epoch[0].item() * 128 + 9
    marked = (flags == tag).sum().item()
    if moe.small(rows):  # the small-batch path splits no units (test_moe_small)
        assert marked == 0
        return
    assert marked == _split_assignments(ids)
    if (
        routing == "skewed" and rows >= 128 and BLOCKS == 256
    ):  # below, its units are whole
        assert marked > 0
    if routing == "hot":
        assert marked == (0 if rows == 192 else rows * SLOTS)


class _LazyDequant:
    """`w[e]`: expert `e` of e2m1 `codes` / E8M0 `scales` dequantized to
    f32 on first use (a test routes to few of the 513 experts)."""

    def __init__(self, codes, scales, k):
        self.codes, self.scales, self.k, self.cache = codes, scales, k, {}

    def __getitem__(self, e):
        if e not in self.cache:
            sc = self.scales[e][:, : self.k // 32].float()
            self.cache[e] = ref.E2M1[self.codes[e].long()] * torch.pow(
                2.0, sc - 127
            ).repeat_interleave(32, -1)
        return self.cache[e]


def _lazy_expert_weights(gen, experts, rows, k, rows_real, k_real):
    """MXFP4 experts [experts, rows, k] in AITER's shuffled layouts, zero past
    `rows_real` rows of each half (`rows` covers two) and past `k_real`:
    (data, scales [experts, rows, pad8(k / 32)], dequantized f32 per expert on
    use)."""
    codes = torch.randint(0, 16, (experts, rows, k), generator=gen, dtype=torch.uint8)
    codes[:, :, k_real:] = 0
    cols = (k // 32 + 7) // 8 * 8
    sc = torch.full((experts, rows, cols), 127, dtype=torch.uint8)
    sc[:, :, : k // 32] = torch.randint(
        115, 128, (experts, rows, k // 32), generator=gen, dtype=torch.uint8
    )
    half = rows // 2 if rows_real < rows else rows
    for h in range(rows // half):
        codes[:, h * half + rows_real : (h + 1) * half] = 0
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return (
        shuffle_data(packed),
        shuffle_scale(sc.view(experts * rows, cols)).view(experts, rows, cols),
        _LazyDequant(codes, sc, k),
    )


@pytest.fixture(scope="module")
def small_moe_weights():
    """`weights(tp)`: the experts at `tp` on the device, with their
    dequantized references, built on first use."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        E_ALL,
        HIDDEN,
        shard,
    )

    built = {}

    def weights(tp):
        if tp not in built:
            sh, rip = shard(tp), RIP[tp]
            gen = torch.Generator().manual_seed(5)
            w13, w13s, w13d = _lazy_expert_weights(
                gen, E_ALL, 2 * rip, HIDDEN, sh.RI, HIDDEN
            )
            w2, w2s, w2d = _lazy_expert_weights(gen, E_ALL, HIDDEN, rip, HIDDEN, sh.RI)
            dev = {
                n: v.cuda() for n, v in dict(w13=w13, w13s=w13s, w2=w2, w2s=w2s).items()
            }
            built[tp] = dev, w13d, w2d
        return built[tp]

    return weights


@pytest.mark.parametrize(
    "tp, rows, routing, codec",
    tp_cases(
        [
            (1, "picked", "bf16"),
            (2, "picked", "bf16"),
            (3, "picked", "bf16"),
            (4, "picked", "bf16"),
            (5, "picked", "bf16"),
            (7, "shared", "bf16"),
            (8, "picked", "bf16"),
            (8, "random", "bf16"),
            (8, "hot", "bf16"),
            (8, "shared", "bf16"),
            (8, "inactive", "bf16"),
            (8, "picked", "int4"),
            (12, "picked", "bf16"),
            (12, "inactive", "bf16"),
        ],
        [
            (1, "picked", "bf16"),
            (8, "random", "bf16"),
            (8, "hot", "bf16"),
            (8, "picked", "int4"),
            (12, "picked", "bf16"),
            (12, "inactive", "bf16"),
        ],
    ),
)
def test_moe_small(harness, small_moe_weights, tp, rows, routing, codec):
    """The small-batch MoE path (rows <= `moe.SMALL_MAX`: GEMV router, local
    routing, gate/up pieces, down by output owners into the exchange) against
    the reference, as `test_moe`. `picked`: every row its own 10 experts
    with clear logit margins; `hot`: every row the same 10; `shared`: rows
    drawing 10 of 16 experts; `inactive`: the last three rows zero (padding),
    which route to experts 0..9 (ties go to the lower expert) with equal
    weights and give exactly zero. `int4`: the exchange's INT4 lines."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        E_ALL,
        EXPERTS,
        HIDDEN,
        SLOTS,
        TOPK,
        shard,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import moe

    sh = shard(tp)
    assert moe.small(rows)
    dev, w13d, w2d = small_moe_weights(tp)
    gen = torch.Generator().manual_seed(rows)
    idle = 3 if routing == "inactive" else 0
    if routing == "random":
        x = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)
        w_gate = (torch.randn(E_ALL, HIDDEN, generator=gen) * 0.05).to(torch.bfloat16)
    else:
        pool = torch.randperm(EXPERTS, generator=gen)
        if routing == "hot":
            picks = [pool[:TOPK].tolist()] * rows
        elif routing == "shared":
            picks = [
                pool[:16][torch.randperm(16, generator=gen)[:TOPK]].tolist()
                for _ in range(rows)
            ]
        else:
            picks = [
                torch.randperm(EXPERTS, generator=gen)[:TOPK].tolist()
                for _ in range(rows)
            ]
        x, w_gate = _routed_inputs(gen, rows, picks)
        if idle:
            x[rows - idle :] = 0
    y_r, ids_r, ws_r = ref.moe(x, w_gate, w13d, w2d, EXPERTS, TOPK, sh.RI, RIP[sh.TP])
    logits_r = ref.bf(x[: rows - idle].double() @ w_gate.double().T)
    top_v_r, _ = torch.topk(logits_r[:, :EXPERTS], TOPK + 1, dim=-1)
    non_tie = (top_v_r[:, TOPK - 1] - top_v_r[:, TOPK]) > MOE_LOGIT_MARGIN

    part = torch.zeros(moe.router_plan().partial_words(rows), device="cuda")
    route = torch.zeros(2 * rows * SLOTS, dtype=torch.int32, device="cuda")
    x4 = torch.zeros(rows, HIDDEN // 8, dtype=torch.int32, device="cuda")
    x4s = torch.zeros(rows, HIDDEN // 32, dtype=torch.int32, device="cuda")
    mpart = torch.zeros(rows * SLOTS, HIDDEN, device="cuda")
    mpart2 = torch.zeros(rows * SLOTS, HIDDEN, device="cuda")
    flags = torch.zeros(rows * SLOTS, dtype=torch.int32, device="cuda")
    harness.mbox_t.zero_()
    _moe_kernel(sh, rows, codec)(
        x.cuda().data_ptr(),
        w_gate.cuda().data_ptr(),
        *[dev[n].data_ptr() for n in ("w13", "w13s", "w2", "w2s")],
        part.data_ptr(),
        route.data_ptr(),
        x4.data_ptr(),
        x4s.data_ptr(),
        mpart.data_ptr(),
        mpart2.data_ptr(),
        flags.data_ptr(),
        harness.mbox,
        harness.epoch.data_ptr(),
        *harness.sync_args(),
        torch.cuda.current_stream(),
    )
    torch.accelerator.synchronize()
    assert harness.health[0].item() == 0
    ids = route[: rows * SLOTS].view(rows, SLOTS).cpu()
    ws = route[rows * SLOTS :].view(torch.float32).view(rows, SLOTS).cpu()
    y = harness.exchange_y(rows, 2, codec).double().cpu()
    live = rows - idle
    if idle:
        expect = list(range(TOPK)) + [EXPERTS]
        assert (ids[live:] == torch.tensor(expect, dtype=torch.int32)).all()
        assert (ws[live:, :TOPK] == ws[live:, :1]).all()
        assert (ws[live:, :TOPK].sum(1) - 1).abs().max().item() < 1e-6
        assert (ws[live:, TOPK] == 0.5).all()
        assert (y[live:] == 0).all()
    ids, ws, y, ids_r, ws_r, y_r = (t[:live] for t in (ids, ws, y, ids_r, ws_r, y_r))
    agree = (torch.sort(ids, 1).values == torch.sort(ids_r.int(), 1).values).all(1)
    if routing == "random":
        assert agree.float().mean().item() >= MOE_ROUTE_AGREE_MIN
        if non_tie.any():
            assert agree[non_tie].all()
    else:
        assert agree.all()
    ws_err = (torch.sort(ws, 1).values - torch.sort(ws_r.float(), 1).values).abs()[
        agree
    ]
    assert ws_err.max().item() < MOE_WS_ATOL
    y_fixed_r, _, _ = ref.moe(
        x[:live],
        w_gate,
        w13d,
        w2d,
        EXPERTS,
        TOPK,
        sh.RI,
        RIP[sh.TP],
        ids=ids.long(),
        ws=ws.double(),
    )
    err = row_rel_l2(y, y_fixed_r)
    if codec == "int4":
        q_err = row_rel_l2(ref.int4_roundtrip(y_fixed_r), y_fixed_r)
        assert (
            err.median().item()
            < EXCHANGE_INT4_MEDIAN_FACTOR * q_err.median().item()
            + EXCHANGE_INT4_MEDIAN_ATOL
        )
        assert err.max().item() < EXCHANGE_INT4_MAX_RTOL
    else:
        assert err.median().item() < MOE_MEDIAN_RTOL
        assert err.max().item() < MOE_RTOL
    assert (flags != 0).sum().item() == 0  # no split marks on this path


def test_decode_widths_take_every_capture_size():
    """Every CUDA graph capture size in 1-192 at TP2, 1-64 at TP1 (128 CUs:
    1-128), gets a
    build (vLLM pads a step to the smallest captured width that holds it),
    and a build of any width in that range is valid; a TP the kernels are not
    built for has none."""
    from vllm.config import CompilationConfig, VllmConfig
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime import decode_widths
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layer import LayerBuild
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import BLOCKS

    widths = (1, 2, 3, 4, 8, 12, 16, 24, 32, 64, 128, 129, 136, 160, 184, 192)
    config = VllmConfig()
    config.compilation_config = CompilationConfig(
        cudagraph_capture_sizes=[*widths, 193, 200, 256]
    )
    for tp, cap in ((2, 192), (1, 128 if BLOCKS == 128 else 64)):
        config.parallel_config.tensor_parallel_size = tp
        assert decode_widths(config) == tuple(w for w in widths if w <= cap)
        for rows in range(1, cap + 1):
            LayerBuild(kind="gdn", tokens=rows, tp=tp)
        for rows in (0, cap + 1):
            with pytest.raises(ValueError):
                LayerBuild(kind="gdn", tokens=rows, tp=tp)
    config.parallel_config.tensor_parallel_size = 4
    assert decode_widths(config) == ()
    with pytest.raises(ValueError):
        LayerBuild(kind="gdn", tokens=1, tp=3)


def test_unsupported_tp_is_refused_with_every_reason():
    """TP4 under `--monokernel` gets the aggregated config-time refusal (the
    TP and the other reasons, here expert parallelism), not `shard`'s
    ValueError nor a capture-size reason (it has no cap)."""
    from types import SimpleNamespace

    from vllm.config import VllmConfig
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime import (
        specialized_decode_config,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L

    config = VllmConfig()
    config.kernel_config.monokernel = True
    config.parallel_config.tensor_parallel_size = 4
    config.parallel_config.enable_expert_parallel = True
    config.model_config = SimpleNamespace(
        enable_sleep_mode=False,
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(**dict(zip(L.SHAPE_NAMES, L.SHAPES))),
    )
    with pytest.raises(ValueError) as refusal:
        specialized_decode_config(config)
    message = str(refusal.value)
    assert "TP 4 (TP1 only)" in message
    assert "expert parallelism" in message
    assert "no CUDA graph capture size" not in message


def test_tp2_is_refused():
    """The kernels are built for TP2 (`L.TPS`), but `--monokernel` serves TP1
    only (`SERVED_TPS`): TP2 gets the config-time refusal naming it, and no
    capture-size reason."""
    from types import SimpleNamespace

    from vllm.config import CompilationConfig, VllmConfig
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime import (
        SERVED_TPS,
        specialized_decode_config,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L

    assert 2 in L.TPS and SERVED_TPS == (1,)
    config = VllmConfig()
    config.kernel_config.monokernel = True
    config.parallel_config.tensor_parallel_size = 2
    config.compilation_config = CompilationConfig(cudagraph_capture_sizes=[1, 8, 64])
    config.model_config = SimpleNamespace(
        enable_sleep_mode=False,
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(**dict(zip(L.SHAPE_NAMES, L.SHAPES))),
    )
    with pytest.raises(ValueError) as refusal:
        specialized_decode_config(config)
    message = str(refusal.value)
    assert "TP 2 (TP1 only)" in message
    assert "no CUDA graph capture size" not in message


def test_give_up_records_decode():
    """`decode_records` reads back the records `grid.give_up` writes, the
    earliest first, and `describe_records` names each wait."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import (
        RECORD_WORDS,
        SITE_FOLD,
        SITE_GRID,
        decode_records,
        describe_records,
        launch_id,
    )

    words = [0] * (4 * RECORD_WORDS)
    words[0] = 1
    words[2 * RECORD_WORDS : 3 * RECORD_WORDS] = [
        *(1, SITE_GRID, 8, 12, 1, 900, 7, launch_id("gdn", 16)),
        *(1 << 3, 1 << 8, 0, 0),
    ]
    words[3 * RECORD_WORDS : 4 * RECORD_WORDS] = [
        *(1, SITE_FOLD, 3, 5, 2, 800, 7, launch_id("qsa_back", 1)),
        *(0, 0, 0, 0),
    ]
    records = decode_records(words)
    assert [r["cta"] for r in records] == [2, 1]
    assert (records[0]["site"], records[0]["launch"]) == ("fold", "qsa_back s1")
    assert records[1]["stripes_behind"] == [3, 40]
    text = describe_records(records)
    assert "CTA 2 at fold, layer 7 (qsa_back s1): seen 3, waited for 5" in text
    assert "CTA 1 at grid barrier, layer 7 (gdn s16)" in text
    assert "stripes behind [3, 40]" in text


def test_grid_barrier_give_up_records_the_wait():
    """A CTA that skips a grid barrier: every other CTA gives up after
    `WAIT_SECONDS`, sets FAILED and records the barrier with the layer and
    launch it was built with and the skipping CTA's stripe behind."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import Int32, Int64

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import (
        FAILED,
        decode_records,
        health_words,
        launch_id,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
        FOLD_BASE,
        PER_STRIPE,
        SLOT_WORDS,
        Grid,
        grid_sync,
        prologue,
        sync_words,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import BLOCKS, THREADS

    skip = 5
    default_stream = fx.Stream(None)

    @fx.struct
    class Smem:
        word: fx.Array[fx.Int32, 4, 16]

    @flyc.kernel(name="t_give_up", known_block_size=[THREADS, 1, 1])
    def kern(s0: Int64, s1: Int64, folds: Int64, health: Int64, layer: Int32):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        sm = fx.SharedAllocator().allocate(Smem).peek()
        g = Grid(
            tid,
            bid,
            s0,
            s1,
            folds,
            health,
            fx.Int64(0),
            sm.word.ptr,
            layer,
            launch_id("gdn", 4),
        )
        prologue(g)
        if fx.Int32(bid) != fx.Int32(skip):
            grid_sync(g)

    @flyc.jit
    def launch(
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
        layer: Int32,
        stream: fx.Stream = default_stream,
    ):
        kern(s0, s1, folds, health, layer).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    sync = torch.zeros(sync_words(), dtype=torch.int32, device="cuda")
    health = torch.zeros(health_words(BLOCKS), dtype=torch.int32, device="cuda")
    base = sync.data_ptr()
    launch(
        base,
        base + 4 * SLOT_WORDS,
        base + 4 * FOLD_BASE,
        health.data_ptr(),
        7,
        torch.cuda.current_stream(),
    )
    torch.accelerator.synchronize()
    assert health[FAILED].item() == 1
    records = decode_records(health.tolist())
    assert sorted(r["cta"] for r in records) == [b for b in range(BLOCKS) if b != skip]
    stripe = (skip % 8) * 8 + (skip // 8) % 8
    for r in records:
        assert (r["site"], r["layer"], r["launch"]) == ("grid barrier", 7, "gdn s4")
        assert r["target"] == PER_STRIPE
        assert r["stripes_behind"] == [stripe]


def test_mtp_widths_hold_whole_requests():
    """With MTP every planned step is a verify step of whole requests: the
    builds are the capture sizes that are multiples of
    num_speculative_tokens + 1."""
    from types import SimpleNamespace

    from vllm.models.qwen4_exp.amd.specialized_decode.runtime import (
        decode_widths,
        verify_rows,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import BLOCKS

    sizes = [1, 2, 3, 4, 8, 12, 16, 24, 32, 64, 128, 136, 256]
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=sizes),
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )
    assert verify_rows(config) == 4
    assert decode_widths(config, 4) == (4, 8, 12, 16, 24, 32, 64, 128, 136)
    assert decode_widths(config, 3) == (3, 12, 24)
    config.parallel_config.tensor_parallel_size = 1
    cap = 128 if BLOCKS == 128 else 64
    expect = tuple(s for s in (4, 8, 12, 16, 24, 32, 64, 128) if s <= cap)
    assert decode_widths(config, 4) == expect
    assert verify_rows(SimpleNamespace(speculative_config=None)) == 1


def _gdn_md(**kw):
    from types import SimpleNamespace

    md = dict(
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=2,
        spec_sequence_masks=torch.ones(2, dtype=torch.bool),
        uniform_spec_sequence_length=4,
        spec_state_indices_tensor=torch.zeros(2, 4, dtype=torch.int32),
        non_spec_state_indices_tensor=None,
    )
    md.update(kw)
    return {"gdn": SimpleNamespace(**md)}


@pytest.mark.parametrize(
    "md, width, q, reason",
    [
        (_gdn_md(), 8, 4, None),
        (_gdn_md(), 12, 4, "not uniform"),
        (_gdn_md(uniform_spec_sequence_length=None), 8, 4, "not uniform"),
        (_gdn_md(num_decodes=1), 8, 4, "not pure verify"),
        (_gdn_md(num_prefills=1), 8, 4, "not pure decode"),
        (
            _gdn_md(num_spec_decodes=0, spec_sequence_masks=None),
            8,
            4,
            "not spec-verify",
        ),
        (_gdn_md(), 8, 1, "spec-verify"),
    ],
)
def test_verify_routing(md, width, q, reason):
    """With MTP the kernels take pure verify steps of whole uniform requests
    filling the width; without, no verify step."""
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.routing import (
        step_reason,
    )

    assert step_reason(md, "gdn", width, q) == reason


@pytest.mark.parametrize("interleaved", [False, True])
def test_gdn_verify_core_gate(monkeypatch, interleaved):
    """A verify step's gated norm takes z where vLLM's GDN core leaves it: in
    qkvz on the flat [q, k, v, z] layout, in the z buffer the core fills on
    the GQA-interleaved one."""
    from types import SimpleNamespace

    # registers torch.ops.vllm.qwen_gdn_attention_core
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn  # noqa: F401
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime import layers

    n, heads, hk, hv = 4, 2, 3, 5
    key_dim, value_dim = heads * hk, heads * hv
    qkv_size = 2 * key_dim + value_dim
    qkvz = torch.randn(n, qkv_size + value_dim)
    z_core = torch.randn(n, heads, hv)

    def core(qkvz_, ba, z_out, core_out, layer_name, use_aiter):
        core_out.zero_()
        if interleaved:
            z_out.copy_(z_core)

    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_attention_core", core)
    a = SimpleNamespace(
        in_proj_qkvz=lambda x: (qkvz, None),
        in_proj_ba=lambda x: (torch.zeros(n, 2 * heads), None),
        num_v_heads=heads,
        tp_size=1,
        head_v_dim=hv,
        key_dim=key_dim,
        value_dim=value_dim,
        prefix="model.layers.0.linear_attn",
        gqa_interleaved_layout=interleaved,
        enable_fused_gdn_spec_decode=False,
        norm=lambda core_out, z: core_out + z,
    )
    out = layers.gdn_verify_core(a, torch.zeros(n, 8))
    want = z_core if interleaved else qkvz[:, qkv_size:].view(n, heads, hv)
    torch.testing.assert_close(out, want.reshape(n, -1), rtol=0, atol=0)


def test_gdn_verify_core_fused_mtp(monkeypatch):
    """With the fused spec-decode GDN enabled, a verify step runs the stock
    forward's fused MTP decode (conv, recurrence, gated norm in one op) and
    returns its output unchanged."""
    from types import SimpleNamespace

    # registers the qwen_gdn_attention_core* custom ops
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn  # noqa: F401
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime import layers

    n, heads, hv = 4, 2, 5
    normed = torch.randn(n, heads, hv, dtype=torch.bfloat16)

    def fused(qkvz, ba, core_out, layer_name):
        core_out.copy_(normed)

    def generic(*args, **kwargs):
        raise AssertionError("the generic GDN core ran")

    monkeypatch.setattr(
        torch.ops.vllm, "qwen_gdn_attention_core_fused_norm_packed", fused
    )
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_attention_core", generic)
    a = SimpleNamespace(
        in_proj_qkvz=lambda x: (torch.zeros(n, 8, dtype=x.dtype), None),
        in_proj_ba=lambda x: (torch.zeros(n, 2 * heads, dtype=x.dtype), None),
        num_v_heads=heads,
        tp_size=1,
        head_v_dim=hv,
        prefix="model.layers.0.linear_attn",
        enable_fused_gdn_spec_decode=True,
        norm=SimpleNamespace(weight=torch.ones(hv, dtype=torch.bfloat16)),
    )
    out = layers.gdn_verify_core(a, torch.zeros(n, 8, dtype=torch.bfloat16))
    torch.testing.assert_close(out, normed.reshape(n, -1), rtol=0, atol=0)


@pytest.mark.parametrize(
    "tp, rows",
    tp_cases([4, 16, 128], [4, 16, 64]),
)
def test_verify_builds(tp, rows):
    """gdn_front and gdn_back, a verify step's GDN launches, compile at
    verify widths in the TP's all-reduce codecs (TP1: bf16 only)."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layer as K

    for codec in ("bf16", "int4") if tp == 2 else ("bf16",):
        for kind, extra in (("gdn_front", {"stats": True}), ("gdn_back", {})):
            key = K.LayerBuild(kind=kind, tokens=rows, tp=tp, allreduce=codec, **extra)
            K.compile_only(key)
            assert K.phase_names(key)


@pytest.mark.parametrize(
    "tp, level, min_mb, min_kb, rows, codec",
    tp_cases(
        [
            ("NONE", 0, 0, 192, "bf16"),
            ("INT3", 0, 0, 192, "bf16"),
            ("FP", 0, 0, 192, "bf16"),
            ("INT4", 2, 0, 1, "bf16"),
            ("INT4", 2, 0, 192, "bf16"),
            ("INT4", 0, 0, 1, "int4"),
            ("INT4", 0, 0, 192, "int4"),
            ("INT4", 0, 256, 51, "bf16"),
            ("INT4", 0, 256, 52, "int4"),
        ],
        [("INT4", 0, 0, 192, "bf16")],
    ),
)
def test_allreduce_codec_follows_quickreduce(
    monkeypatch, tp, level, min_mb, min_kb, rows, codec
):
    """The TP exchange quantizes to INT4 only when QuickReduce is set to INT4
    and the bf16 payload exceeds QuickReduce's TP2 byte thresholds; at TP1
    nothing is reduced, so it is exact whatever the setting."""
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.layers import (
        allreduce_codec,
    )

    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", level)
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB", str(min_mb))
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB", str(min_kb))
    assert allreduce_codec(tp, rows) == codec


def test_unsupported_rejects_batch_invariant(monkeypatch):
    """`unsupported()` refuses `VLLM_BATCH_INVARIANT=1`."""
    from types import SimpleNamespace

    from vllm.config import CompilationMode
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime import unsupported
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "1")
    text_cfg = SimpleNamespace(**dict(zip(L.SHAPE_NAMES, L.SHAPES)))
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enable_sleep_mode=False,
            hf_text_config=text_cfg,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            use_ubatching=False,
            use_sequence_parallel_moe=False,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=False,
            use_replayssm=False,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
        ),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0),
            prefetch=SimpleNamespace(offload_group_size=0),
        ),
        lora_config=None,
        kv_transfer_config=None,
        aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
        weight_transfer_config=None,
        speculative_config=None,
        compilation_config=SimpleNamespace(mode=CompilationMode.VLLM_COMPILE),
    )
    reasons = unsupported(cfg)
    assert any("VLLM_BATCH_INVARIANT" in r for r in reasons), reasons


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_unsupported_allows_gdn_prefix_caching(monkeypatch, prefix_caching):
    """`unsupported()` gives the same reasons with and without GDN prefix caching:
    the kernels update the slot of the current block in place, which is what
    vLLM prepares with prefix caching on."""
    from types import SimpleNamespace

    from vllm.config import CompilationMode
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime import unsupported
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L

    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "1")
    text_cfg = SimpleNamespace(**dict(zip(L.SHAPE_NAMES, L.SHAPES)))
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enable_sleep_mode=False,
            hf_text_config=text_cfg,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            use_ubatching=False,
            use_sequence_parallel_moe=False,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=prefix_caching,
            use_replayssm=False,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
        ),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0),
            prefetch=SimpleNamespace(offload_group_size=0),
        ),
        lora_config=None,
        kv_transfer_config=None,
        aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
        weight_transfer_config=None,
        speculative_config=None,
        compilation_config=SimpleNamespace(mode=CompilationMode.VLLM_COMPILE),
    )
    reasons = unsupported(cfg)
    assert not any("prefix caching" in r for r in reasons), reasons


@pytest.mark.parametrize(
    "tp, hidden, wide",
    [(1, 2560, True), (1, 2048, False), (1, None, False), (2, 2560, True)],
)
def test_serves_wide_dispatch(tp, hidden, wide):
    """`--monokernel` takes the wide kernels at TP != 1 and for TP1 of
    Qwen3.8-Flash-Next (hidden 2560); TP1 of other shapes (Qwen4-35B, hidden
    2048) goes to the Qwen4-35B monokernel, so the wide config is None there,
    not a refusal."""
    from types import SimpleNamespace

    from vllm.models.qwen4_exp.amd.specialized_decode.runtime import (
        serves_wide,
        specialized_decode_config,
    )

    text = SimpleNamespace() if hidden is None else SimpleNamespace(hidden_size=hidden)
    cfg = SimpleNamespace(
        kernel_config=SimpleNamespace(monokernel=True),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        model_config=SimpleNamespace(hf_text_config=text),
    )
    assert serves_wide(cfg) is wide
    if not wide:
        assert specialized_decode_config(cfg) is None


def _connector_names() -> list[str]:
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    return sorted(KVConnectorFactory._registry)


def _unsupported_reasons(
    monkeypatch, tp, prefix_caching=True, kv_transfer=None, spec=None
) -> list[str]:
    """`unsupported()` of a wide-shape deployment at `tp` that differs from a
    supported one only in the given settings."""
    from types import SimpleNamespace

    from vllm.config import CompilationMode
    from vllm.models.qwen4_exp.amd.specialized_decode import runtime
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L

    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "1")
    monkeypatch.setattr(runtime, "gdn_aiter_triton_available", lambda: True)
    return runtime.unsupported(
        SimpleNamespace(
            model_config=SimpleNamespace(
                dtype=torch.bfloat16,
                enable_sleep_mode=False,
                hf_text_config=SimpleNamespace(**dict(zip(L.SHAPE_NAMES, L.SHAPES))),
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=tp,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                enable_expert_parallel=False,
                enable_eplb=False,
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
                use_ubatching=False,
                use_sequence_parallel_moe=False,
            ),
            cache_config=SimpleNamespace(
                enable_prefix_caching=prefix_caching,
                use_replayssm=False,
                mamba_cache_dtype="auto",
                mamba_ssm_cache_dtype="auto",
            ),
            offload_config=SimpleNamespace(
                uva=SimpleNamespace(cpu_offload_gb=0),
                prefetch=SimpleNamespace(offload_group_size=0),
            ),
            lora_config=None,
            kv_transfer_config=kv_transfer,
            aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
            weight_transfer_config=None,
            speculative_config=spec,
            compilation_config=SimpleNamespace(mode=CompilationMode.VLLM_COMPILE),
        )
    )


@pytest.mark.parametrize("connector", _connector_names())
@pytest.mark.parametrize("tp", [1, 2])
def test_unsupported_kv_connectors(monkeypatch, tp, connector):
    """Every registered KV connector but SimpleCPUOffloadConnector adds the KV
    transfer refusal (and only it) at both TPs: the kernels read and write the
    KV cache with no connector hooks, while SimpleCPUOffloadConnector moves
    whole blocks between steps."""
    from types import SimpleNamespace

    base = _unsupported_reasons(monkeypatch, tp)
    connected = _unsupported_reasons(
        monkeypatch,
        tp,
        kv_transfer=SimpleNamespace(kv_connector=connector, kv_role="kv_both"),
    )
    refused = sorted(set(connected) - set(base))
    if connector == "SimpleCPUOffloadConnector":
        assert refused == []
    else:
        assert refused == [
            "KV transfer connectors other than SimpleCPUOffloadConnector"
        ]


@pytest.mark.parametrize("tp", [1, 2])
def test_unsupported_allows_prefix_caching_with_mtp(monkeypatch, tp):
    """MTP with GDN prefix caching adds no refusal: a verify step updates each
    request's current-block state slot in place, as a decode step does."""
    from types import SimpleNamespace

    mtp = SimpleNamespace(
        method="mtp",
        num_speculative_tokens=3,
        enable_adaptive_verification=False,
        uses_dynamic_speculative_decoding=lambda: False,
    )
    base = _unsupported_reasons(monkeypatch, tp, prefix_caching=False)
    both = _unsupported_reasons(monkeypatch, tp, spec=mtp)
    assert sorted(set(both) - set(base)) == []


def test_qsa_invalid_inputs_raise_value_error():
    """`indexer.score` and `attention.sparse_attention` raise `ValueError` on
    invalid shapes or dtypes."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import attention, indexer

    q_bad = torch.zeros(2, 4, 64, dtype=torch.bfloat16)
    kc = torch.zeros(2, 64, 1, 128, dtype=torch.bfloat16)
    tbl = torch.zeros(2, 1, dtype=torch.int32)
    t2r = torch.zeros(2, dtype=torch.int32)
    pos = torch.zeros(2, dtype=torch.int32)
    seq = torch.zeros(2, dtype=torch.int32)
    logits = torch.zeros(2, 64, dtype=torch.float32)
    vis = torch.zeros(2, dtype=torch.int32)
    with pytest.raises(ValueError):
        indexer.score(q_bad, kc, tbl, t2r, pos, seq, 4, logits, vis)

    q_f32 = torch.zeros(2, 4, 128, dtype=torch.float32)
    with pytest.raises(ValueError):
        indexer.score(q_f32, kc, tbl, t2r, pos, seq, 4, logits, vis)

    aq_bad = torch.zeros(2, 12, 128, dtype=torch.bfloat16)
    kv = torch.zeros(2, 1, 64, 512, dtype=torch.bfloat16)
    sel = torch.zeros(2, 512, dtype=torch.int32)
    attn_out = torch.zeros(2, 12, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        attention.sparse_attention(aq_bad, kv, sel, tbl, t2r, seq, 4, attn_out)

    aq_f32 = torch.zeros(2, 12, 256, dtype=torch.float32)
    attn_out_f32 = torch.zeros(2, 12, 256, dtype=torch.float32)
    with pytest.raises(ValueError):
        attention.sparse_attention(aq_f32, kv, sel, tbl, t2r, seq, 4, attn_out_f32)


@pytest.mark.parametrize("rows", WIDTHS)
def test_qsa_sparse_attention(rows):
    """`wide.attention` over a strided paged K | V pool against float64
    softmax attention of each row's tokens: the selected compressed blocks
    (all of a row's complete blocks in any order up to 512, else 512 of them)
    and the open tail, from no context to past the 2048-token budget, with a
    hole (-1) in a list and (from two rows) a padded row (request -1, zero
    output)."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import attention

    gen = torch.Generator().manual_seed(rows)
    page, heads, hd, top, ratio = 96, 12, 256, 512, 4
    contexts = [[5001, 0, 1, 37, 2048, 2051, 3003][r % 7] for r in range(rows)]
    pages_per_row = -(-max(contexts) // page)
    blocks = rows * pages_per_row + 1
    stride = page * 2 * hd + 4096  # pages apart in the pool, as vLLM's hybrid pool
    pool = torch.randn(blocks * stride, generator=gen).to(torch.bfloat16)
    kv = pool.as_strided((blocks, 1, page, 2 * hd), (stride, page * 2 * hd, 2 * hd, 1))
    table = (
        torch.randperm(blocks - 1, generator=gen)[: rows * pages_per_row] + 1
    ).view(rows, -1)
    t2r = torch.arange(rows, dtype=torch.int32)
    pad = 1 if rows > 1 else None
    if pad is not None:
        t2r[pad] = -1
    sel = torch.full((rows, top), -1, dtype=torch.int32)
    for r, c in enumerate(contexts):
        sel[r, : min(c // ratio, top)] = torch.randperm(c // ratio, generator=gen)[
            :top
        ].int()
    sel[4 if rows > 4 else 0, 3] = -1  # a hole
    q = (torch.randn(rows, heads, hd, generator=gen) * 0.5).to(torch.bfloat16)

    expect = torch.zeros(rows, heads, hd, dtype=torch.float64)
    for r, c in enumerate(contexts):
        chosen = sel[r][sel[r] >= 0].long()
        t = torch.cat(
            [
                (chosen[:, None] * ratio + torch.arange(ratio)).flatten(),
                torch.arange(c // ratio * ratio, c),
            ]
        )
        if t2r[r] < 0 or not t.numel():
            continue
        rec = kv[table[r][t // page], 0, t % page].double()  # [tokens, 512]
        k, v = rec[:, :hd], rec[:, hd:]
        p = torch.softmax(q[r].double() @ k.T / hd**0.5, dim=-1)
        expect[r] = p @ v

    dev = torch.device("cuda")
    out = torch.empty(rows, heads, hd, dtype=torch.bfloat16, device=dev)
    attention.sparse_attention(
        q.to(dev),
        pool.to(dev).as_strided(kv.shape, kv.stride()),
        sel.to(dev),
        table.int().to(dev).contiguous(),
        t2r.to(dev),
        torch.tensor(contexts, dtype=torch.int32, device=dev),
        ratio,
        out,
    )
    if pad is not None:
        assert out[pad].abs().max().item() == 0
    assert rel(out.float(), expect) < QSA_ATTN_RTOL


@pytest.mark.parametrize("q", [2, 4])
def test_qsa_sparse_attention_verify(q):
    """An MTP verify step's rows through `per_row`: each row of a request
    attends up to its own position (a causal tail inside the request's
    drafts), against float64 softmax attention; the requests' contexts end
    inside a block, on a block edge and past the 2048-token budget."""
    from vllm.models.qwen4_exp.amd.specialized_decode.runtime.layers import per_row
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import attention

    gen = torch.Generator().manual_seed(q)
    page, heads, hd, top, ratio = 96, 12, 256, 512, 4
    seq_lens = [37, 2049, 4097]  # the requests' lengths with all q drafts
    reqs = len(seq_lens)
    rows = reqs * q
    pages_per_req = -(-max(seq_lens) // page)
    blocks = reqs * pages_per_req + 1
    stride = page * 2 * hd + 4096
    pool = torch.randn(blocks * stride, generator=gen).to(torch.bfloat16)
    kv = pool.as_strided((blocks, 1, page, 2 * hd), (stride, page * 2 * hd, 2 * hd, 1))
    table = (
        torch.randperm(blocks - 1, generator=gen)[: reqs * pages_per_req] + 1
    ).view(reqs, -1)
    t2r = torch.arange(reqs, dtype=torch.int32).repeat_interleave(q)
    positions = torch.tensor(
        [s - q + j for s in seq_lens for j in range(q)], dtype=torch.int64
    )
    sel = torch.full((rows, top), -1, dtype=torch.int32)
    for r in range(rows):
        complete = (int(positions[r]) + 1) // ratio
        sel[r, : min(complete, top)] = torch.randperm(complete, generator=gen)[
            :top
        ].int()
    qv = (torch.randn(rows, heads, hd, generator=gen) * 0.5).to(torch.bfloat16)

    expect = torch.zeros(rows, heads, hd, dtype=torch.float64)
    for r in range(rows):
        c = int(positions[r]) + 1
        chosen = sel[r][sel[r] >= 0].long()
        t = torch.cat(
            [
                (chosen[:, None] * ratio + torch.arange(ratio)).flatten(),
                torch.arange(c // ratio * ratio, c),
            ]
        )
        rec = kv[table[t2r[r]][t // page], 0, t % page].double()
        k, v = rec[:, :hd], rec[:, hd:]
        p = torch.softmax(qv[r].double() @ k.T / hd**0.5, dim=-1)
        expect[r] = p @ v

    dev = torch.device("cuda")
    row_table, row_req, row_len = per_row(
        table.int().to(dev).contiguous(), t2r.to(dev), positions.to(dev)
    )
    out = torch.empty(rows, heads, hd, dtype=torch.bfloat16, device=dev)
    attention.sparse_attention(
        qv.to(dev),
        pool.to(dev).as_strided(kv.shape, kv.stride()),
        sel.to(dev),
        row_table,
        row_req,
        row_len,
        ratio,
        out,
        dense=True,
    )
    assert rel(out.float(), expect) < 1e-2


@pytest.mark.parametrize("rows", WIDTHS)
def test_qsa_indexer_scores(rows):
    """`wide.indexer.score` over a strided paged compressed-key pool
    against float64 `sum_h relu(q_h . k_c) / sqrt(128)` on each row's
    visible columns, and the visible counts exactly (a padded row, from three
    rows, sees none)."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import indexer

    gen = torch.Generator().manual_seed(rows)
    page, width, heads, dim, ratio = 64, 40, 4, 128, 4
    contexts = [[9001, 0, 3, 37, 2048, 4095, 6000][r % 7] for r in range(rows)]
    stride = page * dim + 1024
    pool_pages = rows * width + 1
    pool = torch.randn(pool_pages * stride, generator=gen).to(torch.bfloat16)
    kc = pool.as_strided((pool_pages, page, 1, dim), (stride, dim, dim, 1))
    table = (
        (torch.randperm(pool_pages - 1, generator=gen) + 1)[: rows * width]
        .view(rows, width)
        .int()
    )
    t2r = torch.arange(rows, dtype=torch.int32)
    if rows > 2:
        t2r[2] = -1
    q = torch.randn(rows, heads, dim, generator=gen).to(torch.bfloat16)
    seq = torch.tensor(contexts, dtype=torch.int32)
    positions = (seq - 1).clamp(min=0).long()

    dev = torch.device("cuda")
    columns = width * page
    logits = torch.full((rows, columns), float("nan"), device=dev)
    visible = torch.full((rows,), -7, dtype=torch.int32, device=dev)
    indexer.score(
        q.to(dev),
        pool.to(dev).as_strided(kc.shape, kc.stride()),
        table.to(dev),
        t2r.to(dev),
        positions.to(dev),
        seq.to(dev),
        ratio,
        logits,
        visible,
    )
    visible, logits = visible.cpu(), logits.cpu()
    for r, c in enumerate(contexts):
        want = 0 if t2r[r] < 0 else min(c // ratio, columns)
        assert visible[r].item() == want
        if not want:
            continue
        cols = torch.arange(want)
        keys = kc[table[r][cols // page].long(), cols % page, 0].double()  # [want, dim]
        expect = (q[r].double() @ keys.T).clamp(min=0).sum(0) / dim**0.5
        assert rel(logits[r, :want], expect) < QSA_SCORE_RTOL


@pytest.mark.parametrize("rows", [1, 4, 8, 16, 128, 136, 192])
def test_qsa_select(rows):
    """`wide.indexer.score` with the in-kernel top-k (`selected`) against
    vLLM's `top_k_per_row_decode` on the same scores, compared as sets: a
    row within the budget lists all of its blocks in order (-1 after) without
    scoring; a longer row picks stock's 512 but for ties at the boundary
    (stock's pick among ties is arbitrary; ours takes the lowest blocks), in
    ascending order. Rows from no context to the most keys the select stages
    in LDS (`select.MAX_KEYS`) and past them, and a padded row."""
    from vllm import _custom_ops as ops
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import indexer, select

    gen = torch.Generator().manual_seed(rows)
    page, heads, dim, ratio, top = 128, 4, 128, 4, 512
    base = [9001, 0, 3, 2048, 2051, 2120, 37, 6000, 33000, 2600]
    contexts = [base[r % len(base)] for r in range(rows)]
    if rows >= 4:
        # the most LDS-staged keys (page 128: the page table leaves the LDS
        # room for them), then past them: the select re-reads the scores
        contexts[rows // 2] = select.MAX_KEYS * ratio
        contexts[rows // 2 + 1] = (select.MAX_KEYS + 300) * ratio
    width = -(-max(contexts) // page)
    need = [-(-c // page) for c in contexts]
    stride = page * dim + 1024
    pool_pages = sum(need) + 1
    pool = torch.randn(pool_pages * stride, generator=gen).to(torch.bfloat16)
    kc = pool.as_strided((pool_pages, page, 1, dim), (stride, dim, dim, 1))
    order = (torch.randperm(pool_pages - 1, generator=gen) + 1).int()
    table = torch.full((rows, width), -1, dtype=torch.int32)
    at = 0
    for r, n in enumerate(need):
        table[r, :n] = order[at : at + n]
        at += n
    t2r = torch.arange(rows, dtype=torch.int32)
    if rows > 1:
        t2r[1] = -1
    q = torch.randn(rows, heads, dim, generator=gen).to(torch.bfloat16)
    seq = torch.tensor(contexts, dtype=torch.int32)
    positions = (seq - 1).clamp(min=0).long()

    ref_logits, ref_visible, ref_selected = ref.qsa_score_select(
        q, kc, table, t2r, seq, ratio, top
    )

    dev = torch.device("cuda")
    args = (
        q.to(dev),
        pool.to(dev).as_strided(kc.shape, kc.stride()),
        table.to(dev),
        t2r.to(dev),
        positions.to(dev),
        seq.to(dev),
        ratio,
    )
    columns = width * page
    logits = torch.zeros(rows, columns, device=dev)
    visible = torch.empty(rows, dtype=torch.int32, device=dev)
    indexer.score(*args, logits, visible)
    stock = torch.empty(rows, top, dtype=torch.int32, device=dev)
    ops.top_k_per_row_decode(
        logits, 1, visible, stock, rows, logits.stride(0), logits.stride(1), top
    )
    mine_logits = torch.zeros(rows, columns, device=dev)
    mine_visible = torch.empty(rows, dtype=torch.int32, device=dev)
    mine = torch.full((rows, top), -7, dtype=torch.int32, device=dev)
    for _ in range(2):  # the arrival counters reset themselves
        indexer.score(*args, mine_logits, mine_visible, selected=mine)
    assert torch.equal(mine_visible, visible)
    assert torch.equal(mine_visible.cpu(), ref_visible)
    logits, stock, mine, visible = logits.cpu(), stock.cpu(), mine.cpu(), visible.cpu()
    for r in range(rows):
        v = int(visible[r].item())
        got = mine[r][mine[r] >= 0]
        assert torch.equal(got, got.sort().values), r
        assert (mine[r] >= 0).sum().item() == min(v, top), r
        assert set(stock[r][stock[r] >= 0].tolist()) <= set(range(v)), r
        if v <= top:
            assert torch.equal(mine[r][:v], torch.arange(v, dtype=torch.int32)), r
            assert (mine[r][v:] == -1).all(), r
            assert torch.equal(mine[r], ref_selected[r]), r
            assert set(stock[r][stock[r] >= 0].tolist()) == set(range(v)), r
            continue
        assert rel(logits[r, :v], ref_logits[r, :v]) < QSA_SCORE_RTOL, r
        scores = logits[r, :v]
        ours, theirs = set(got.tolist()), set(stock[r].tolist())
        ref_set = set(ref_selected[r].tolist())
        boundary = scores[got.long()].min().item()
        assert scores[stock[r].long()].min().item() == boundary, r
        # every score above the boundary is in mono, stock, and f64 reference
        above = set(torch.nonzero(scores > boundary).flatten().tolist())
        assert above <= ours and above <= theirs, r
        ref_boundary = ref_logits[r, ref_selected[r].long()].min().item()
        ref_above = set(
            torch.nonzero(ref_logits[r, :v] > ref_boundary + 1e-4).flatten().tolist()
        )
        assert ref_above <= ref_set and ref_above <= ours, r
        assert all(scores[i].item() == boundary for i in ours ^ theirs), r
        ties = torch.nonzero(scores == boundary).flatten()
        assert torch.equal(
            got[scores[got.long()] == boundary], ties[: top - len(above)].int()
        ), r


@pytest.mark.parametrize("spread", [False, True])
@pytest.mark.parametrize("rows", [1, 8, 16, 32, 128, 192])
def test_qsa_sparse_attention_dense(rows, spread):
    """`wide.attention` with `dense`: a row within the budget attends all
    of its complete blocks and the tail whatever its list holds; a longer row
    reads its list as before. `spread`: every split merges a slice of the
    output. Twice (the arrival counters reset themselves), against float64
    softmax attention."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import attention

    gen = torch.Generator().manual_seed(100 + rows)
    page, heads, hd, top, ratio = 96, 12, 256, 512, 4
    contexts = [[1100, 0, 1, 37, 2048, 2051, 3003, 5001][r % 8] for r in range(rows)]
    pages_per_row = -(-max(contexts) // page)
    blocks = rows * pages_per_row + 1
    stride = page * 2 * hd + 4096
    pool = torch.randn(blocks * stride, generator=gen).to(torch.bfloat16)
    kv = pool.as_strided((blocks, 1, page, 2 * hd), (stride, page * 2 * hd, 2 * hd, 1))
    table = (
        torch.randperm(blocks - 1, generator=gen)[: rows * pages_per_row] + 1
    ).view(rows, -1)
    t2r = torch.arange(rows, dtype=torch.int32)
    if rows > 1:
        t2r[1] = -1
    sel = torch.full((rows, top), -3, dtype=torch.int32)  # unread for short rows
    for r, c in enumerate(contexts):
        if c // ratio > top:
            sel[r] = torch.randperm(c // ratio, generator=gen)[:top].int()
    if rows > 7:
        sel[7, 3] = -1  # a hole in a long row's list
    q = (torch.randn(rows, heads, hd, generator=gen) * 0.5).to(torch.bfloat16)

    expect = torch.zeros(rows, heads, hd, dtype=torch.float64)
    for r, c in enumerate(contexts):
        if c // ratio > top:
            chosen = sel[r][sel[r] >= 0].long()
        else:
            chosen = torch.arange(c // ratio)
        t = torch.cat(
            [
                (chosen[:, None] * ratio + torch.arange(ratio)).flatten(),
                torch.arange(c // ratio * ratio, c),
            ]
        )
        if t2r[r] < 0 or not t.numel():
            continue
        rec = kv[table[r][t // page], 0, t % page].double()
        k, v = rec[:, :hd], rec[:, hd:]
        p = torch.softmax(q[r].double() @ k.T / hd**0.5, dim=-1)
        expect[r] = p @ v

    dev = torch.device("cuda")
    args = (
        q.to(dev),
        pool.to(dev).as_strided(kv.shape, kv.stride()),
        sel.to(dev),
        table.int().to(dev).contiguous(),
        t2r.to(dev),
        torch.tensor(contexts, dtype=torch.int32, device=dev),
        ratio,
    )
    for _ in range(2):
        out = torch.full((rows, heads, hd), 3.0, dtype=torch.bfloat16, device=dev)
        attention.sparse_attention(*args, out, dense=True, spread=spread)
        if rows > 1:
            assert out[1].abs().max().item() == 0
        assert rel(out.float(), expect) < QSA_ATTN_RTOL


def _qsa_proj_kernel(sh, rows):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import Int64

    default_stream = fx.Stream(None)

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import (
        Grid,
        prologue,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import BLOCKS, THREADS
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import qsa, tiled

    chunks = max(qsa.qkv_plan(sh).per, qsa.ix_plan().per)  # a resident unit's K slice

    @fx.struct
    class Smem:
        stage: fx.Array[fx.Int32, tiled.stage_words(rows, chunks), 16]
        word: fx.Array[fx.Int32, 4, 16]

    @flyc.kernel(name=f"t_qsa_proj_tp{sh.TP}_{rows}", known_block_size=[THREADS, 1, 1])
    def kern(
        x: Int64,
        w_qkv: Int64,
        w_ix: Int64,
        qkv: Int64,
        ix: Int64,
        part: Int64,
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
    ):
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        sm = fx.SharedAllocator().allocate(Smem).peek()
        g = Grid(tid, bid, s0, s1, folds, health, fx.Int64(0), sm.word.ptr)
        prologue(g)
        gemm = tiled.Gemm(sm.stage.ptr, rows, tid, chunks=chunks)
        qsa.proj(g, gemm, sh, w_qkv, w_ix, x, qkv, ix, part, rows)

    @flyc.jit
    def launch(
        x: Int64,
        w_qkv: Int64,
        w_ix: Int64,
        qkv: Int64,
        ix: Int64,
        part: Int64,
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
        stream: fx.Stream = default_stream,
    ):
        kern(x, w_qkv, w_ix, qkv, ix, part, s0, s1, folds, health).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    return launch


@pytest.mark.parametrize(
    "tp, rows", tp_cases([1, 4, 8, 16, 128, 136, 192], (1, 16, 64, 128))
)
def test_qsa_proj(harness, tp, rows):
    """qsa_front's projection phase: `x @ W_qkv.T` and `x @ W_ix.T` (bf16
    weights in vLLM's row-major layout), f32 accumulation of exact bf16
    products rounded to bf16 once, against float64 and against torch's bf16
    GEMM (the stock `qkv_proj` / `index_qk_proj`); rows past the step
    untouched."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import HIDDEN, shard
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import qsa

    sh = shard(tp)
    gen = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)
    w_qkv = (torch.randn(sh.QKV, HIDDEN, generator=gen) * 0.05).to(torch.bfloat16)
    w_ix = (torch.randn(qsa.IX, HIDDEN, generator=gen) * 0.05).to(torch.bfloat16)
    dev = torch.device("cuda")
    xd, wqd, wid = x.to(dev), w_qkv.to(dev), w_ix.to(dev)
    qkv = torch.full((rows + 1, sh.QKV), 7.0, dtype=torch.bfloat16, device=dev)
    ix = torch.full((rows + 1, qsa.IX), 7.0, dtype=torch.bfloat16, device=dev)
    part = torch.zeros(qsa.partial_words(sh, rows), device=dev)
    launch = _qsa_proj_kernel(sh, rows)
    for _ in range(2):  # the fold counters reset themselves
        launch(
            xd.data_ptr(),
            wqd.data_ptr(),
            wid.data_ptr(),
            qkv.data_ptr(),
            ix.data_ptr(),
            part.data_ptr(),
            *harness.sync_args(),
            torch.cuda.current_stream(),
        )
    torch.accelerator.synchronize()
    assert harness.health[0].item() == 0
    for out, w, wd in ((qkv, w_qkv, wqd), (ix, w_ix, wid)):
        assert (out[rows] == 7.0).all()
        assert (
            rel(out[:rows].float(), ref.bf(x.double() @ w.double().T)) < QSA_PROJ_RTOL
        )
        assert rel(out[:rows].float(), (xd @ wd.T).float()) < QSA_PROJ_RTOL


@pytest.mark.parametrize("rows", [1, 4, 8, 16, 32])
def test_qsa_score_prepare(rows):
    """`wide.indexer.score` with vLLM's fused prepare in the launch
    (`prep`) against `ops.qsa_prepare` and the plain score on its output:
    the main queries, gates, K | V cache rows, the raw-key ring (keys and
    MRoPE positions), the compressed keys of the rows that complete a group
    (rotated at MRoPE positions read from the ring) and the scores, from
    decode rows of the projections; then the selection of those scores. A
    padded row writes no cache."""
    from vllm.models.qwen4_exp.amd.ops.qsa_prepare import qsa_prepare
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import indexer

    gen = torch.Generator().manual_seed(200 + rows)
    dev = torch.device("cuda")
    page, cpage, size, ratio, top = 64, 64, 4, 4, 512
    seqs = [4096, 2052, 1031, 8, 3001, 2048, 37, 5000, 6]
    seqs = [seqs[r % len(seqs)] for r in range(rows)]
    lp = torch.tensor([s - 1 for s in seqs])
    t2r = torch.arange(rows, dtype=torch.int32)
    if rows > 2:
        t2r[2] = -1
    live = t2r >= 0

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16)

    qkv, ixqk = rnd(rows, indexer.QKV_ROW), rnd(rows, indexer.IX_ROW)
    qn, kn, iqn, ikn = rnd(256, scale=0.2), rnd(256, scale=0.2), rnd(128), rnd(128)
    cos_sin = (torch.rand(8192, 64, generator=gen) * 2 - 1).to(torch.bfloat16)
    rope = torch.zeros(3, rows + 5, dtype=torch.int64)
    rope[:, :rows] = lp  # a decode row's three axes agree
    # main K | V: a page a row
    kv = rnd(rows + 1, 1, page, 512)
    main_slots = torch.tensor(
        [(r + 1) * page + int(lp[r]) % page if live[r] else -1 for r in range(rows)]
    )
    # the raw-key rings: one a request, keys then (t, h, w) of an image-like
    # position, so the compressed key's MRoPE axes differ
    ring = rnd(rows + 1, size, 140)
    for r in range(rows):
        for j in range(size):
            p = int(lp[r]) - ((int(lp[r]) - j) % size)
            ring[r + 1, j, 128:].view(torch.int64)[:] = torch.tensor(
                [p % 8000, (p + 3) % 8000, (p + 11) % 8000]
            )
    ring_table = torch.arange(1, rows + 1, dtype=torch.int32).view(rows, 1)
    ring_slots = torch.tensor(
        [(r + 1) * size + int(lp[r]) % size if live[r] else -1 for r in range(rows)]
    )
    # compressed keys: pages a row, then a padding page 0
    width = -(-(max(seqs) // ratio) // cpage)
    kc = rnd(rows * width + 1, cpage, 1, 128)
    ctable = (torch.randperm(rows * width, generator=gen) + 1).int().view(rows, width)
    comp_slots = torch.full((rows,), -1, dtype=torch.int64)
    for r in range(rows):
        b = int(lp[r]) // ratio
        if live[r] and (int(lp[r]) + 1) % ratio == 0:
            comp_slots[r] = int(ctable[r, b // cpage]) * cpage + b % cpage
    seq = torch.tensor(seqs, dtype=torch.int32)
    eps, ix_eps = 1e-6, 1e-6

    # stock: the fused prepare, then the plain scores of its queries
    d = dict(dev=dev)
    s_kv, s_ring, s_kc = kv.to(dev), ring.to(dev), kc.to(dev)
    s_ixq = torch.empty(rows, 4, 128, dtype=torch.bfloat16, device=dev)
    s_gate = torch.empty(rows, 12, 256, dtype=torch.bfloat16, device=dev)
    work = torch.stack([t2r.long(), torch.zeros(rows, dtype=torch.long)], 1)
    ixqk_d, qkv_d = ixqk.to(dev), qkv.to(dev)
    s_q, _ = qsa_prepare(
        ixqk_d[:, :512],
        ixqk_d[:, 512:],
        rope.to(dev)[:, :rows],
        cos_sin.to(dev),
        iqn.to(dev),
        ikn.to(dev),
        ix_eps,
        s_ixq,
        s_ring,
        ring_slots.to(dev),
        ring_table.to(dev),
        torch.arange(rows + 1, dtype=torch.int32, device=dev),
        lp.to(dev),
        s_kc,
        comp_slots.to(dev),
        work.int().to(dev),
        compress_ratio=ratio,
        mrope_section=(11, 11, 10),
        rope_pos_offset=128,
        main_qkv=qkv_d,
        main_q_norm_weight=qn.to(dev),
        main_k_norm_weight=kn.to(dev),
        main_eps=eps,
        main_kv_cache=s_kv.transpose(1, 2),
        main_slot_mapping=main_slots.to(dev),
        main_k_scale=1.0,
        main_v_scale=1.0,
        main_gate_out=s_gate,
    )
    columns = width * cpage
    s_logits = torch.zeros(rows, columns, device=dev)
    s_vis = torch.empty(rows, dtype=torch.int32, device=dev)
    common = (ctable.to(dev), t2r.to(dev), lp.to(dev), seq.to(dev), ratio)
    indexer.score(s_ixq, s_kc, *common, s_logits, s_vis)

    # the score launch's own prepare
    m_kv, m_ring, m_kc = kv.to(dev), ring.to(dev), kc.to(dev)
    query = torch.empty(rows, 12, 256, dtype=torch.bfloat16, device=dev)
    gate = torch.empty_like(query)
    logits = torch.zeros(rows, columns, device=dev)
    vis = torch.empty(rows, dtype=torch.int32, device=dev)
    sel = torch.full((rows, top), -7, dtype=torch.int32, device=dev)
    prep = indexer.Prep(
        ixqk_d,
        qkv_d,
        query,
        gate,
        rope.to(dev),
        cos_sin.to(dev),
        qn.to(dev),
        kn.to(dev),
        iqn.to(dev),
        ikn.to(dev),
        eps,
        ix_eps,
        (11, 10),
        m_kv,
        main_slots.to(dev),
        m_ring,
        ring_slots.to(dev),
        ring_table.to(dev),
        comp_slots.to(dev),
    )
    indexer.score(None, m_kc, *common, logits, vis, selected=sel, prep=prep)
    torch.accelerator.synchronize()
    del d

    assert torch.equal(vis, s_vis)
    assert torch.equal(gate, s_gate)
    assert rel(query.float(), s_q.float()) < QSA_PREP_RTOL
    assert torch.equal(m_ring, s_ring)

    # Pure-torch float64 ground truth for prepare + score
    (
        ref_mq,
        ref_mgate,
        ref_mk,
        ref_mv,
        _,
        ref_comp_k,
        ref_comp_valid,
    ) = ref.qsa_prepare_ref(
        ixqk,
        qkv,
        rope,
        cos_sin,
        qn,
        kn,
        iqn,
        ikn,
        eps,
        ix_eps,
        (11, 10),
        ring,
        ring_table,
        t2r,
        lp,
        comp_slots,
        ratio,
    )
    assert rel(query.cpu(), ref_mq) < QSA_PREP_RTOL
    assert rel(gate.cpu(), ref_mgate) < QSA_PREP_RTOL
    for r in range(rows):
        if live[r]:
            ms = int(main_slots[r])
            got_kv = m_kv[ms // page, 0, ms % page].cpu()
            assert rel(got_kv[:256], ref_mk[r]) < QSA_PREP_RTOL
            assert rel(got_kv[256:], ref_mv[r]) < QSA_PREP_RTOL
        if ref_comp_valid[r]:
            cs = int(comp_slots[r])
            got_ck = m_kc[cs // cpage, cs % cpage, 0].cpu()
            assert rel(got_ck, ref_comp_k[r]) < QSA_PREP_RTOL

    for mine, stock, init in ((m_kv, s_kv, kv), (m_kc, s_kc, kc)):
        mine, stock = mine.cpu(), stock.cpu()
        changed = (stock != init).flatten(1).any(1) | (mine != init).flatten(1).any(1)
        assert torch.equal(mine[~changed], stock[~changed])
        assert rel(mine.float(), stock.float()) < QSA_PREP_RTOL
    logits, s_logits, vis, sel = logits.cpu(), s_logits.cpu(), vis.cpu(), sel.cpu()
    for r in range(rows):
        v = int(vis[r])
        if v <= top:
            assert torch.equal(sel[r][:v], torch.arange(v, dtype=torch.int32)), r
            continue
        assert rel(logits[r, :v], s_logits[r, :v]) < QSA_PREP_RTOL, r
        got = sel[r][sel[r] >= 0].long()
        assert got.numel() == top, r
        boundary = logits[r, got].min()
        rest = torch.ones(v, dtype=torch.bool)
        rest[got] = False
        assert (logits[r, :v][rest] <= boundary).all(), r


def _stats(err: torch.Tensor) -> dict[str, float]:
    return {
        "median": float(err.median().item()),
        "max": float(err.max().item()),
    }


def _two_sided_gemm(harness) -> dict:
    from aiter import gemm_a4w4, per_1x32_f4_quant_hip

    rows, n, k = 32, 352, 2560
    gen = torch.Generator().manual_seed(11)
    x = torch.randn(rows, k, generator=gen).to(torch.bfloat16)
    packed, sc, wref = mxfp4(n, k, gen, lo=115, hi=128)
    wd = shuffle_data(packed).cuda()
    wsd = shuffle_scale(sc).cuda()
    xd = x.cuda()

    launch, plan = _gemm_kernel(rows, n, k, 4, "fp4_asm", True)
    out = torch.zeros(rows, plan.padded, device="cuda")
    part = torch.zeros(plan.partial_words(rows), device="cuda")
    launch(
        xd.data_ptr(),
        wd.data_ptr(),
        wsd.data_ptr(),
        out.data_ptr(),
        part.data_ptr(),
        *harness.sync_args(),
        torch.cuda.current_stream(),
    )
    torch.accelerator.synchronize()
    assert harness.health[0].item() == 0

    xq, xs = per_1x32_f4_quant_hip(xd, shuffle=True)
    stock_y = gemm_a4w4(
        xq,
        wd.view(xq.dtype),
        xs,
        wsd.view(xs.dtype),
        dtype=torch.bfloat16,
        bpreshuffle=True,
    )[:rows]

    exact = x.double() @ wref.double().T
    mono_err = row_rel_l2(out[:, :n], exact)
    stock_err = row_rel_l2(stock_y, exact)
    assert mono_err.max().item() < stock_err.max().item(), (
        f"expected W4A16 mono ({mono_err.max().item():.3e}) < "
        f"W4A4 stock ({stock_err.max().item():.3e})"
    )
    assert mono_err.max().item() < GEMM_MXFP4_RTOL
    return {
        "stage": "Dense MXFP4 GEMM (M=32, N=352, K=2560)",
        "mono": _stats(mono_err),
        "stock": _stats(stock_err),
    }


def _two_sided_gdn(harness, sh) -> dict:
    from aiter import gemm_a4w4, per_1x32_f4_quant_hip

    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import HIDDEN
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import gdn
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule,
    )

    rows = 16
    gen = torch.Generator().manual_seed(12)
    slots = rows + 9
    x = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)
    wq_data, wq_scale, wq = mxfp4(sh.QKVZ, HIDDEN, gen, 115, 121)
    wba = (torch.randn(sh.BA, HIDDEN, generator=gen) * 0.02).to(torch.bfloat16)
    wconv = (torch.randn(sh.CONV_DIM, 1, 4, generator=gen) * 0.5).to(torch.bfloat16)
    a_log = torch.randn(sh.NV, generator=gen) * 0.5
    dt_bias = (torch.randn(sh.NV, generator=gen) * 0.5).to(torch.bfloat16)
    normw = (1 + torch.randn(128, generator=gen) * 0.1).to(torch.bfloat16)
    wo_data, wo_scale, wo = mxfp4(HIDDEN, sh.VALUE_DIM, gen, 116, 121)
    st_idx = (torch.randperm(slots - 1, generator=gen)[:rows] + 1).to(torch.int32)
    conv_state = torch.randn(slots, 3, sh.CONV_DIM, generator=gen).to(torch.bfloat16)
    ssm = torch.randn(slots, sh.NV, 128, 128, generator=gen) * 0.05

    _, _, _, _, _, y_exact = ref.gated_delta_net(
        x, wq, wba, wconv, a_log, dt_bias, normw, wo, st_idx, conv_state, ssm, EPS
    )

    # Mono
    d = {
        n: v.cuda()
        for n, v in dict(
            x=x,
            wq_data=wq_data,
            wq_scale=wq_scale.T.contiguous(),
            wba=wba,
            wconv=wconv,
            a_log=a_log,
            dt_bias=dt_bias,
            normw=normw,
            wo_data=wo_data,
            wo_scale=wo_scale.T.contiguous(),
            st_idx=st_idx,
            conv_state=conv_state,
            ssm=ssm,
        ).items()
    }
    qkv_words, ba_words, core_words = gdn.handoff_words(sh, rows)
    qkv = torch.zeros(qkv_words, dtype=torch.int32, device="cuda")
    z = torch.zeros(rows, sh.VALUE_DIM, dtype=torch.bfloat16, device="cuda")
    ba = torch.zeros(ba_words, device="cuda")
    core = torch.zeros(core_words, dtype=torch.int32, device="cuda")
    part = torch.zeros(
        max(
            gdn.proj_plan(sh).partial_words(rows),
            gdn.out_plan(sh.VALUE_DIM).partial_words(rows),
        ),
        device="cuda",
    )
    harness.mbox_t.zero_()
    _gdn_kernel(sh, rows, True)(
        *[
            d[n].data_ptr()
            for n in (
                "x",
                "wq_data",
                "wq_scale",
                "wba",
                "wconv",
                "a_log",
                "dt_bias",
                "normw",
                "wo_data",
                "wo_scale",
            )
        ],
        qkv.data_ptr(),
        z.data_ptr(),
        ba.data_ptr(),
        core.data_ptr(),
        part.data_ptr(),
        d["st_idx"].data_ptr(),
        d["conv_state"].data_ptr(),
        d["ssm"].data_ptr(),
        harness.mbox,
        harness.epoch.data_ptr(),
        *harness.sync_args(),
        torch.cuda.current_stream(),
    )
    torch.accelerator.synchronize()
    assert harness.health[0].item() == 0
    mono_y = harness.exchange_y(rows, 0).cpu()

    # Stock AITER/vLLM ops path
    xd = x.cuda()
    wq_shuf = shuffle_data(wq_data).cuda()
    wq_sc_shuf = shuffle_scale(wq_scale).cuda()
    wo_shuf = shuffle_data(wo_data).cuda()
    wos_shuf = shuffle_scale(wo_scale).cuda()
    xq, xs = per_1x32_f4_quant_hip(xd, shuffle=True)
    s_qkvz = gemm_a4w4(
        xq,
        wq_shuf.view(xq.dtype),
        xs,
        wq_sc_shuf.view(xs.dtype),
        dtype=torch.bfloat16,
        bpreshuffle=True,
    )[:rows]
    s_ba = xd @ wba.cuda().T
    s_cs = conv_state.cuda().transpose(1, 2).contiguous()
    s_conv_out = causal_conv1d_update(
        s_qkvz[:, : sh.CONV_DIM],
        s_cs,
        wconv.squeeze(1).cuda(),
        None,
        "silu",
        conv_state_indices=st_idx.cuda(),
    )
    sq = s_conv_out[:, : sh.KEY_DIM].view(1, rows, sh.NK, 128)
    sk = s_conv_out[:, sh.KEY_DIM : 2 * sh.KEY_DIM].view(1, rows, sh.NK, 128)
    sv = s_conv_out[:, 2 * sh.KEY_DIM :].view(1, rows, sh.NV, 128)
    s_beta = torch.sigmoid(s_ba[:, : sh.NV].float()).view(1, rows, sh.NV)
    s_g = (
        -torch.exp(a_log.cuda().float())
        * torch.nn.functional.softplus(
            s_ba[:, sh.NV :].float() + dt_bias.cuda().float()
        )
    ).view(1, rows, sh.NV)
    s_ssm = ssm.cuda().clone()
    cu_seqlens = torch.arange(rows + 1, dtype=torch.int32, device="cuda")
    s_core, _ = fused_recurrent_gated_delta_rule(
        sq,
        sk,
        sv,
        g=s_g,
        beta=s_beta,
        initial_state=s_ssm,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=st_idx.cuda(),
        use_qk_l2norm_in_kernel=True,
    )
    so = s_core.view(rows, sh.NV, 128).float()
    so_n = so * torch.rsqrt((so * so).mean(-1, keepdim=True) + EPS) * normw.cuda()
    sz = s_qkvz[:, sh.CONV_DIM :].view(rows, sh.NV, 128)
    s_core_gated = (so_n * torch.sigmoid(sz.float())).to(torch.bfloat16).view(rows, -1)
    cq, cs = per_1x32_f4_quant_hip(s_core_gated, shuffle=True)
    stock_y = gemm_a4w4(
        cq,
        wo_shuf.view(cq.dtype),
        cs,
        wos_shuf.view(cs.dtype),
        dtype=torch.bfloat16,
        bpreshuffle=True,
    )[:rows]

    mono_err = row_rel_l2(mono_y, y_exact)
    stock_err = row_rel_l2(stock_y, y_exact)
    assert mono_err.max().item() < GDN_OUT_RTOL
    return {
        "stage": f"GDN block (M={rows})",
        "mono": _stats(mono_err),
        "stock": _stats(stock_err),
    }


def _two_sided_moe(harness, sh, rows: int) -> dict:
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        E_ALL,
        EXPERTS,
        HIDDEN,
        SLOTS,
        TOPK,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import moe

    rip = RIP[sh.TP]
    gen = torch.Generator().manual_seed(20 + rows)
    x = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)
    w_gate = (torch.randn(E_ALL, HIDDEN, generator=gen) * 0.05).to(torch.bfloat16)
    w13, w13s, w13d = _expert_weights(gen, E_ALL, 2 * rip, HIDDEN, sh.RI, HIDDEN)
    w2, w2s, w2d = _expert_weights(gen, E_ALL, HIDDEN, rip, HIDDEN, sh.RI)

    d = {
        n: v.cuda()
        for n, v in dict(x=x, w_gate=w_gate, w13=w13, w13s=w13s, w2=w2, w2s=w2s).items()
    }
    part = torch.zeros(moe.router_plan().partial_words(rows), device="cuda")
    route = torch.zeros(2 * rows * SLOTS, dtype=torch.int32, device="cuda")
    x4 = torch.zeros(rows, HIDDEN // 8, dtype=torch.int32, device="cuda")
    x4s = torch.zeros(rows, HIDDEN // 32, dtype=torch.int32, device="cuda")
    mpart = torch.zeros(rows * SLOTS, HIDDEN, device="cuda")
    mpart2 = torch.zeros(rows * SLOTS, HIDDEN, device="cuda")
    flags = torch.zeros(rows * SLOTS, dtype=torch.int32, device="cuda")
    harness.mbox_t.zero_()
    _moe_kernel(sh, rows, "bf16")(
        *[d[n].data_ptr() for n in ("x", "w_gate", "w13", "w13s", "w2", "w2s")],
        part.data_ptr(),
        route.data_ptr(),
        x4.data_ptr(),
        x4s.data_ptr(),
        mpart.data_ptr(),
        mpart2.data_ptr(),
        flags.data_ptr(),
        harness.mbox,
        harness.epoch.data_ptr(),
        *harness.sync_args(),
        torch.cuda.current_stream(),
    )
    torch.accelerator.synchronize()
    assert harness.health[0].item() == 0
    ids = route[: rows * SLOTS].view(rows, SLOTS).cpu()
    ws = route[rows * SLOTS :].view(torch.float32).view(rows, SLOTS).cpu()
    mono_y = harness.exchange_y(rows, 2, "bf16").cpu()

    exact_y, _, _ = ref.exact_moe(
        x,
        w_gate,
        w13d,
        w2d,
        EXPERTS,
        TOPK,
        sh.RI,
        rip,
        ids=ids.long(),
        ws=ws.double(),
    )

    w13_d = d["w13"].view(torch.float4_e2m1fn_x2)
    w2_d = d["w2"].view(torch.float4_e2m1fn_x2)
    w13_d.is_shuffled = True  # type: ignore[attr-defined]
    w2_d.is_shuffled = True  # type: ignore[attr-defined]
    stock_y = fused_moe(
        d["x"],
        w13_d,
        w2_d,
        ws.float().cuda(),
        ids.int().cuda(),
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        w1_scale=d["w13s"].view(torch.float8_e8m0fnu),
        w2_scale=d["w2s"].view(torch.float8_e8m0fnu),
        intermediate_pad=rip - sh.RI,
    )

    mono_err = row_rel_l2(mono_y, exact_y)
    stock_err = row_rel_l2(stock_y, exact_y)
    kind = "small" if moe.small(rows) else "wide"
    return {
        "stage": f"MoE {kind} (M={rows})",
        "mono": _stats(mono_err),
        "stock": _stats(stock_err),
    }


def _two_sided_qsa_attn() -> dict:
    from vllm.models.qwen4_exp.amd.ops.qsa import (
        expand_qsa_block_indices_cuda,
        qsa_sparse_paged_attention,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import attention

    rows, page, heads, hd, top, ratio = 16, 96, 12, 256, 512, 4
    gen = torch.Generator().manual_seed(30)
    contexts = [1100, 37, 2048, 2051, 3003, 5001, 256, 1500] * 2
    pages_per_row = -(-max(contexts) // page)
    blocks = rows * pages_per_row + 1
    stride = page * 2 * hd + 4096
    pool = torch.randn(blocks * stride, generator=gen).to(torch.bfloat16)
    kv = pool.as_strided((blocks, 1, page, 2 * hd), (stride, page * 2 * hd, 2 * hd, 1))
    table = (
        torch.randperm(blocks - 1, generator=gen)[: rows * pages_per_row] + 1
    ).view(rows, -1)
    t2r = torch.arange(rows, dtype=torch.int32)
    sel = torch.full((rows, top), -1, dtype=torch.int32)
    for r, c in enumerate(contexts):
        if c // ratio > top:
            sel[r] = torch.randperm(c // ratio, generator=gen)[:top].int()
        else:
            sel[r, : c // ratio] = torch.arange(c // ratio, dtype=torch.int32)
    q = (torch.randn(rows, heads, hd, generator=gen) * 0.5).to(torch.bfloat16)

    expect = torch.zeros(rows, heads, hd, dtype=torch.float64)
    for r, c in enumerate(contexts):
        chosen = sel[r][sel[r] >= 0].long()
        t = torch.cat(
            [
                (chosen[:, None] * ratio + torch.arange(ratio)).flatten(),
                torch.arange(c // ratio * ratio, c),
            ]
        )
        rec = kv[table[r][t // page], 0, t % page].double()
        k, v = rec[:, :hd], rec[:, hd:]
        p = torch.softmax(q[r].double() @ k.T / hd**0.5, dim=-1)
        expect[r] = p @ v

    dev = torch.device("cuda")
    qd = q.to(dev)
    kvd = pool.to(dev).as_strided(kv.shape, kv.stride())
    seld = sel.to(dev)
    tbld = table.int().to(dev).contiguous()
    t2rd = t2r.to(dev)
    seqd = torch.tensor(contexts, dtype=torch.int32, device=dev)

    mono_out = torch.empty_like(qd)
    attention.sparse_attention(
        qd, kvd, seld, tbld, t2rd, seqd, ratio, mono_out, dense=True
    )

    qpos = (seqd - 1).clamp(min=0)
    logical = expand_qsa_block_indices_cuda(seld, qpos, seqd, t2rd, ratio, top * ratio)
    k_cache = kvd[..., :hd].transpose(1, 2).contiguous()
    v_cache = kvd[..., hd:].transpose(1, 2).contiguous()
    stock_out = qsa_sparse_paged_attention(qd, k_cache, v_cache, logical, tbld, t2rd)

    mono_err = row_rel_l2(mono_out, expect)
    stock_err = row_rel_l2(stock_out, expect)
    assert mono_err.max().item() < QSA_ATTN_RTOL
    return {
        "stage": f"QSA sparse attention (M={rows})",
        "mono": _stats(mono_err),
        "stock": _stats(stock_err),
    }


@pytest.mark.parametrize(
    "tp", [pytest.param(2, id="tp2", marks=_tp2_skip()), pytest.param(1, id="tp1")]
)
def test_two_sided_numerics_report(harness, monkeypatch, tp):
    """Two-sided `mono` vs `stock vLLM/AITER` vs `exact float64` comparison
    across dense MXFP4 GEMM, GDN, MoE (small and wide), and QSA sparse
    attention, saving durable Markdown and JSON reports."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import shard

    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "1")
    sh = shard(tp)
    rows = [
        _two_sided_gemm(harness),
        _two_sided_gdn(harness, sh),
        _two_sided_moe(harness, sh, 8),
        _two_sided_moe(harness, sh, 32),
        _two_sided_qsa_attn(),
    ]
    for r in rows:
        assert r["mono"]["max"] <= max(
            TWO_SIDED_SLACK * r["stock"]["max"], QSA_ATTN_RTOL
        ), (
            f"{r['stage']}: mono max {r['mono']['max']:.4e} vs "
            f"stock {r['stock']['max']:.4e}"
        )
    report_env = os.environ.get("QWEN4_MONO_REPORT_DIR")
    if report_env:
        report_dir = Path(report_env)
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "two_sided_errors.json").write_text(
            json.dumps(rows, indent=2) + "\n"
        )
        lines = [
            "# Two-Sided Stage Numerics vs Exact Float64 (MI355X)",
            "",
            (
                "| Stage | Mono Median Rel L2 | Mono Max Rel L2 | "
                "Stock Median Rel L2 | Stock Max Rel L2 |"
            ),
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for r in rows:
            lines.append(
                f"| {r['stage']} | {r['mono']['median']:.4e} | "
                f"{r['mono']['max']:.4e} | {r['stock']['median']:.4e} | "
                f"{r['stock']['max']:.4e} |"
            )
        (report_dir / "two_sided_errors.md").write_text("\n".join(lines) + "\n")
