# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The wide decode's stages on MI355X against float64 references with the
stock path's rounding points, at the shapes of Qwen3.8-Flash-Next, one GPU (the
TP exchange with one rank): the batch-tiled GEMM on each weight format, the
gated residual (stats, mix, combine), the gated delta net (input projection +
conv, recurrence + gated norm, out_proj into the exchange) and
the MoE (router, routing, AITER-layout experts in place, combine).

Tolerances: an output rounded to bf16 is within one bf16 ulp (2^-8 relative)
of the reference rounded at the same points, two where it follows another
bf16-rounded value; a max-relative bound of 1e-2 covers that. Routing is
compared as sets: bf16 logits tie at the top-k boundary, so a few rows may
pick different experts; their outputs are excluded from the MoE bound."""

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
QSA_PROJ_RTOL = 1e-2  # measured ~4e-3 (bf16 GEMM)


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
# exchange line of 12, and wider ones to 128
WIDTHS = [1, 2, 3, 4, 5, 8, 12, 16, 32, 64, 128]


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

        from vllm.models.qwen4_exp.amd.specialized_decode.wide.common import grid
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.peer import (
            _DeviceBytes,
        )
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

    def exchange_y(self, rows, slot):
        """The rank's partial in exchange slot `slot` as [rows, HIDDEN]."""
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import HIDDEN
        from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import (
            exchange as ex,
        )

        lpg, at = ex.lines_per_group(rows), slot * ex.row_words()
        y = self.mbox_t[at : at + ex.payload_words(rows)].contiguous()
        y = y.view(torch.bfloat16).view(ex.GROUPS, lpg, ex.TOKENS, ex.COLS)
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


def _hc_kernel(rows, combine=True, cold=False):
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
        name=f"t_hc_{rows}_{int(combine)}_{int(cold)}",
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
        if fx.const_expr(combine):
            grid_sync(g)
            # y through a one-rank exchange (a 64-column group a CTA), then the
            # combine
            tag = fx.Int32(ld_i32x4(epoch, 0)[0]) * 128 + 5
            xch = ex.Exchange([fx.Int64(mbox)], mbox, 0, 1, 1, tag, rows)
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


@pytest.mark.parametrize("rows", WIDTHS)
def test_gated_residual(harness, rows):
    """The mix's normalized gated mean and injection scales, the combine's new
    state and its rrms."""
    _check_gated_residual(harness, rows, True)


@pytest.mark.parametrize("cold", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 4, 8, 16])
def test_gated_residual_resident(harness, rows, cold):
    """The one-phase mix of the resident widths, its weights issued ahead or
    (`cold`) in the phase, then the combine."""
    _check_gated_residual(harness, rows, True, cold)


def _check_gated_residual(harness, rows, combine, cold=False):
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
    mixed, inj_r, new, rrms_r, rrms2_r = ref.gated_residual(
        state, norm_w, w_di, w_up, y, HC, LOWRANK, EPS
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
    _hc_kernel(rows, combine, cold)(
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


@pytest.mark.parametrize("rows", [32, 64, 96, 128])
def test_gated_delta_net(harness, rows):
    """Conv outputs and states, z, the recurrent states, the gated-norm core
    and out_proj through the exchange; padding rows (slot 0: rows 3 and the
    last, the last alone below five rows, none at one row) leave the states
    alone and give a zero core."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import shard

    pads = sorted({min(3, rows - 1), rows - 1}) if rows > 1 else []
    _check_gated_delta_net(harness, shard(1), rows, pads, True)


@pytest.mark.parametrize("rows", [1, 2, 5, 16])
def test_gated_delta_net_resident(harness, rows):
    """The gated delta net at the resident widths, out_proj through the
    exchange; the last row of two or more pads."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import shard

    _check_gated_delta_net(
        harness, shard(1), rows, [rows - 1] if rows > 1 else [], True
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


@pytest.mark.parametrize("rows", [1, 4, 16, 32, 128])
def test_gated_delta_net_prefix_cache_boundary(harness, rows):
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

    sh = shard(1)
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

RIP = 640  # the experts' padded intermediate


def _moe_kernel(sh, rows):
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
    rip = RIP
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

    @flyc.kernel(name=f"t_moe_{rows}", known_block_size=[THREADS, 1, 1])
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
            ex.Exchange([fx.Int64(mbox)], mbox, 0, 1, 2, tag, rows),
            lambda between=None: grid_sync(g, between),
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
    "rows, routing",
    [
        (12, "random"),
        (16, "random"),
        (32, "hot"),
        (64, "random"),
        (64, "skewed"),
        (96, "random"),
        (128, "random"),
        (128, "skewed"),
    ],
)
def test_moe(harness, rows, routing):
    """Routing (as sets: bf16 logits tie at the top-k boundary) and weights,
    then the rows whose routing agrees against the reference's MXFP4
    activations; at most a few rows may route differently. Narrow `hot`
    (every row on the same experts) and `skewed` (from 128 rows) routings run
    split units as intermediate halves."""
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

    sh = shard(1)
    gen = torch.Generator().manual_seed(3)
    if routing == "random":
        x = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)
        w_gate = (torch.randn(E_ALL, HIDDEN, generator=gen) * 0.05).to(torch.bfloat16)
    elif routing == "hot":
        x, w_gate = _routed_inputs(gen, rows, [list(range(TOPK))] * rows)
    else:
        x, w_gate = _routed_inputs(gen, rows, _skewed_picks(rows, gen))
    rip = RIP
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
    _moe_kernel(sh, rows)(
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
        RIP,
        ids=ids.long(),
        ws=ws.double(),
    )
    y = harness.exchange_y(rows, 2).double().cpu()
    err = row_rel_l2(y, y_fixed_r)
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
        assert marked == rows * SLOTS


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
    """The experts on the device, and their dequantized references."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        E_ALL,
        HIDDEN,
        shard,
    )

    ri = shard(1).RI
    gen = torch.Generator().manual_seed(5)
    w13, w13s, w13d = _lazy_expert_weights(gen, E_ALL, 2 * RIP, HIDDEN, ri, HIDDEN)
    w2, w2s, w2d = _lazy_expert_weights(gen, E_ALL, HIDDEN, RIP, HIDDEN, ri)
    dev = {n: v.cuda() for n, v in dict(w13=w13, w13s=w13s, w2=w2, w2s=w2s).items()}
    return dev, w13d, w2d


@pytest.mark.parametrize(
    "rows, routing",
    [
        (1, "picked"),
        (3, "picked"),
        (7, "shared"),
        (8, "random"),
        (8, "hot"),
        (8, "picked"),
        (12, "picked"),
        (12, "inactive"),
    ],
)
def test_moe_small(harness, small_moe_weights, rows, routing):
    """The small-batch MoE path (rows <= `moe.SMALL_MAX`: GEMV router, local
    routing, gate/up pieces, down by output owners into the exchange) against
    the reference, as `test_moe`. `picked`: every row its own 10 experts
    with clear logit margins; `hot`: every row the same 10; `shared`: rows
    drawing 10 of 16 experts; `inactive`: the last three rows zero (padding),
    which route to experts 0..9 (ties go to the lower expert) with equal
    weights and give exactly zero."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
        E_ALL,
        EXPERTS,
        HIDDEN,
        SLOTS,
        TOPK,
        shard,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import moe

    sh = shard(1)
    assert moe.small(rows)
    dev, w13d, w2d = small_moe_weights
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
    y_r, ids_r, ws_r = ref.moe(x, w_gate, w13d, w2d, EXPERTS, TOPK, sh.RI, RIP)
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
    _moe_kernel(sh, rows)(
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
    y = harness.exchange_y(rows, 2).double().cpu()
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
        RIP,
        ids=ids.long(),
        ws=ws.double(),
    )
    err = row_rel_l2(y, y_fixed_r)
    assert err.median().item() < MOE_MEDIAN_RTOL
    assert err.max().item() < MOE_RTOL
    assert (flags != 0).sum().item() == 0  # no split marks on this path


def test_decode_widths_take_every_capture_size():
    """Every CUDA graph capture size in 1-64 (128 CUs: 1-128) gets a build (vLLM
    pads a step to the smallest captured width that holds it), and a build of
    any width in that range is valid; a TP the kernels are not built for has
    none."""
    from vllm.config import CompilationConfig, VllmConfig
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layer import LayerBuild
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import BLOCKS
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import decode_widths

    widths = (1, 2, 3, 4, 8, 12, 16, 24, 32, 64, 128, 129, 136, 160, 184, 192)
    config = VllmConfig()
    config.compilation_config = CompilationConfig(
        decode_cudagraph_capture_request_sizes=[*widths, 193, 200, 256]
    )
    for tp, cap in ((1, 128 if BLOCKS == 128 else 64),):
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


def test_tp2_is_refused():
    """The kernels are built for TP2 (`L.TPS`), but `--monokernel` serves TP1
    only (`SERVED_TPS`): TP2 gets the config-time refusal naming it, and no
    capture-size reason."""
    from types import SimpleNamespace

    from vllm.config import CompilationConfig, VllmConfig
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import (
        SERVED_TPS,
        specialized_decode_config,
    )

    assert 2 in L.TPS and SERVED_TPS == (1,)
    config = VllmConfig()
    config.kernel_config.monokernel = True
    config.parallel_config.tensor_parallel_size = 2
    config.compilation_config = CompilationConfig(
        decode_cudagraph_capture_request_sizes=[1, 8, 64]
    )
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


def test_unsupported_rejects_batch_invariant(monkeypatch):
    """`unsupported()` refuses `VLLM_BATCH_INVARIANT=1`."""
    from types import SimpleNamespace

    from vllm.config import CompilationMode
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import unsupported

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
            tensor_parallel_size=1,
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
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import unsupported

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
            tensor_parallel_size=1,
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


@pytest.mark.parametrize("hidden, wide", [(2560, True), (2048, False)])
def test_serves_wide_dispatch(hidden, wide):
    """Fails if `--monokernel` sends Qwen4-35B (hidden 2048) to the wide kernels,
    or Qwen3.8-Flash-Next (hidden 2560) to the Qwen4-35B ones."""
    from types import SimpleNamespace

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import (
        serves_wide,
        specialized_decode_config,
    )

    cfg = SimpleNamespace(
        kernel_config=SimpleNamespace(monokernel=True),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(hidden_size=hidden)
        ),
    )
    assert serves_wide(cfg) is wide
    if not wide:
        assert specialized_decode_config(cfg) is None


def _connector_names() -> list[str]:
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    return sorted(KVConnectorFactory._registry)


@pytest.mark.parametrize("connector", _connector_names())
def test_unsupported_refuses_every_kv_connector(monkeypatch, connector):
    """Every registered KV connector adds the KV transfer refusal (and only it):
    the kernels read and write the KV cache with no connector
    hooks."""
    from types import SimpleNamespace

    from vllm.config import CompilationMode
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import unsupported

    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "1")

    def cfg(kv_transfer_config):
        return SimpleNamespace(
            model_config=SimpleNamespace(
                dtype=torch.bfloat16,
                enable_sleep_mode=False,
                hf_text_config=SimpleNamespace(**dict(zip(L.SHAPE_NAMES, L.SHAPES))),
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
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
                enable_prefix_caching=True,
                use_replayssm=False,
                mamba_cache_dtype="auto",
                mamba_ssm_cache_dtype="auto",
            ),
            offload_config=SimpleNamespace(
                uva=SimpleNamespace(cpu_offload_gb=0),
                prefetch=SimpleNamespace(offload_group_size=0),
            ),
            lora_config=None,
            kv_transfer_config=kv_transfer_config,
            aux_output_config=SimpleNamespace(enable_return_routed_experts=False),
            weight_transfer_config=None,
            speculative_config=None,
            compilation_config=SimpleNamespace(mode=CompilationMode.VLLM_COMPILE),
        )

    base = unsupported(cfg(None))
    connected = unsupported(
        cfg(SimpleNamespace(kv_connector=connector, kv_role="kv_both"))
    )
    assert sorted(set(connected) - set(base)) == ["KV transfer connectors"]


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


@pytest.mark.parametrize("rows", [1, 16, 64, 128])
def test_qsa_proj(harness, rows):
    """qsa_front's projection phase: `x @ W_qkv.T` and `x @ W_ix.T` (bf16
    weights in vLLM's row-major layout), f32 accumulation of exact bf16
    products rounded to bf16 once, against float64 and against torch's bf16
    GEMM (the stock `qkv_proj` / `index_qk_proj`); rows past the step
    untouched."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import HIDDEN, shard
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import qsa

    sh = shard(1)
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
