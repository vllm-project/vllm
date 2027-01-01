# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The wide decode's stages on one GPU against float64 references with the stock
path's rounding points, at the shapes of Qwen3.8-Flash-Next, and the checks that
refuse a deployment.

Tolerances: an output rounded to bf16 is within one bf16 ulp (2^-8 relative) of
the reference, two where it follows another bf16-rounded value; 1e-2 covers that.
bf16 router logits tie at the top-k boundary, so a few rows may pick other
experts: routing is compared as sets, and those rows leave the MoE bound."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("the wide kernels need ROCm", allow_module_level=True)

from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout as L  # noqa: E402
from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import (  # noqa: E402
    platform_reasons,
)

if _why := platform_reasons(1):
    pytest.skip("; ".join(_why), allow_module_level=True)

from . import reference as ref  # noqa: E402
from .reference import mxfp4, shuffle_data, shuffle_scale  # noqa: E402


def served(*cases):
    """The cases (rows, or tuples that start with rows) this GPU serves at TP1."""
    cap = L.shard(1).MAX_TOKENS
    return [c for c in cases if (c[0] if isinstance(c, tuple) else c) <= cap]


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


def _by_expert(ids: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    """A row's routing weights in the order of their expert ids."""
    return ws.gather(1, ids.argsort(1))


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
        self.reset()

    def reset(self):
        """As built: a wait that gave up in one test must not fail the next."""
        for words in (self.sync, self.health, self.epoch, self.mbox_t):
            words.zero_()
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
def _harness():
    return Harness()


@pytest.fixture
def harness(_harness):
    _harness.reset()
    return _harness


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
        g = Grid(tid, bid, s0, s1, folds, health, sm.word.ptr)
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
    "rows, n, k, splits, fmt, fold",
    served(
        *[(r, 352, 2560, 4, "bf16", True) for r in (1, 5, 12, 16, 32, 64, 128)],
        *[(r, 352, 2560, 4, "bf16", False) for r in (5, 64)],
        *[(r, 352, 2560, 4, "fp4_triton", True) for r in (12, 64)],
        *[(r, 352, 2560, 4, "fp4_asm", True) for r in (12, 64)],
        # whole K slices staged once: 10 chunks, 5 chunks, a ragged K
        (16, 352, 2560, 2, "bf16", False),
        (5, 256, 2560, 4, "fp4_asm", True),
        (16, 192, 320, 1, "bf16", False),
    ),
)
def test_tiled_gemm(harness, rows, n, k, splits, fmt, fold):
    """Fails if a split-K GEMM unit reads the wrong weights or rows, or a
    partial is dropped or summed twice, on either MXFP4 layout or bf16."""
    _check_gemm(harness, rows, n, k, splits, fmt, fold)


# --------------------------------------------------------------------------
# the gated residual: stats, mix (down, reduce, up), exchange push, combine
# --------------------------------------------------------------------------

EPS = 1e-6


def _hc_kernel(rows, cold):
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
        name=f"t_hc_{rows}_{int(cold)}",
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
        g = Grid(tid, bid, s0, s1, folds, health, sm.word.ptr)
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


@pytest.mark.parametrize(
    "rows, cold",
    served(
        *[(r, False) for r in (1, 5, 8, 12, 16, 32, 64, 128)], (1, True), (16, True)
    ),
)
def test_gated_residual(harness, rows, cold):
    """Fails if the mix's output or injection scales, or the combine's new state
    or its rrms, are wrong. `cold`: the one-phase mix (up to 16 rows) issues its
    weights in the phase, not ahead of it."""
    _check_gated_residual(harness, rows, cold)


def _check_gated_residual(harness, rows, cold):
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
    _hc_kernel(rows, cold)(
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
        g = Grid(tid, bid, s0, s1, folds, health, sm.word.ptr)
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


@pytest.mark.parametrize("rows", served(1, 2, 5, 16, 32, 64, 96, 128))
def test_gated_delta_net(harness, rows):
    """Fails if the conv, the recurrence, the gated norm or out_proj is wrong,
    or a padding row (state slot 0) changes a state or gives a non-zero core."""
    pads = sorted({min(3, rows - 1), rows - 1}) if rows > 1 else []
    _check_gated_delta_net(harness, L.shard(1), rows, pads)


def _check_gated_delta_net(harness, sh, rows, pads):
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
    _gdn_kernel(sh, rows)(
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


@pytest.mark.parametrize("rows", served(1, 4, 16, 64, 128))
def test_gated_delta_net_prefix_cache_boundary(harness, rows):
    """Fails if a step after a prefix-cache block boundary does not continue from
    the copied state, or writes the old slot (the cached prefix), another slot
    or the padding between slots.

    Step 1 runs on the old block's slot, vLLM's pre-forward copy
    (`MambaHybridModelState.preprocess_state`) moves the state to the new
    block's slot, and step 2 runs there. The last row pads (slot 0)."""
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
        g = Grid(tid, bid, s0, s1, folds, health, sm.word.ptr)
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
    served(
        (12, "random"),
        (16, "random"),
        (32, "hot"),
        (64, "random"),
        (64, "skewed"),
        (96, "random"),
        (128, "random"),
        (128, "skewed"),
    ),
)
def test_moe(harness, rows, routing):
    """Fails if a row is routed to the wrong experts, an expert's output or weight
    is wrong, or the last round's units are split wrongly. `hot`: every row on
    the same experts; `skewed`: a few experts take most rows."""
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
    ws_err = _by_expert(ids, ws) - _by_expert(ids_r, ws_r.float())
    ws_err = ws_err[agree].abs()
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
    served(
        (1, "picked"),
        (7, "shared"),
        (8, "random"),
        (8, "hot"),
        (12, "picked"),
        (12, "inactive"),
    ),
)
def test_moe_small(harness, small_moe_weights, rows, routing):
    """Fails if the small-batch path (up to `moe.SMALL_MAX` rows) routes or computes
    a row wrongly, or a padding row is not exactly zero. `picked`: every row its
    own experts; `hot`: all the same; `shared`: 10 of 16; `inactive`: the last
    three rows pad."""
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
    ws_err = _by_expert(ids, ws) - _by_expert(ids_r, ws_r.float())
    ws_err = ws_err[agree].abs()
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


def test_tag_words_hold_only_tags():
    """Fails if a width stores plain data where a resident width compares tags, or
    a resident width's tagged buffers move: a stale word could then pass as a
    tag."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layer import (
        scratch_layout,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import tiled

    tagged = ("split", "qkv", "ba", "core", "mixp", "mixd")
    sh = L.shard(1)
    one = scratch_layout(sh, 1)
    end = max(sum(one[name]) for name in tagged)
    for rows in range(1, sh.MAX_TOKENS + 1):
        layout = scratch_layout(sh, rows)
        fixed = tagged if tiled.resident(rows) else ("split",)
        assert all(layout[name] == one[name] for name in fixed), rows
        plain = [at for name, (at, _) in layout.items() if name not in fixed]
        assert min(plain) >= end, rows


@pytest.fixture
def deployment(monkeypatch):
    """A deployment `--monokernel` serves."""
    from transformers import Qwen4ExpTextConfig

    from tests.config_utils import create_test_model_config
    from vllm.config import (
        CacheConfig,
        CompilationConfig,
        CUDAGraphMode,
        KernelConfig,
        VllmConfig,
    )

    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "1")
    config = VllmConfig(
        cache_config=CacheConfig(mamba_ssm_cache_dtype="float32"),
        kernel_config=KernelConfig(monokernel=True),
    )
    config.compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_cudagraph_capture_request_sizes=[1, 7, 64, 128, 129, 256],
    )
    text = Qwen4ExpTextConfig(  # type: ignore[call-arg]
        architectures=["Qwen4ExpForCausalLM"],
        num_hidden_layers=3,
        output_gate_type="sigmoid",
        **dict(zip(L.SHAPE_NAMES, L.SHAPES)),
    )
    config.model_config = create_test_model_config(text, dtype=torch.bfloat16)
    return config


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_decode_widths(deployment, prefix_caching):
    """Fails if a decode graph size this GPU serves gets no kernels, a wider one
    does, or GDN prefix caching is refused."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.layer import LayerBuild
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import (
        specialized_decode_config,
    )

    deployment.cache_config.enable_prefix_caching = prefix_caching
    cap = 128 if L.BLOCKS == 128 else 64
    config = specialized_decode_config(deployment)
    assert config.widths == tuple(w for w in (1, 7, 64, 128) if w <= cap)
    LayerBuild(kind="gdn", tokens=cap, tp=1)
    with pytest.raises(ValueError):
        LayerBuild(kind="gdn", tokens=cap + 1, tp=1)


def _refuse_tp2(config, monkeypatch):
    config.parallel_config.tensor_parallel_size = 2


def _refuse_expert_parallel(config, monkeypatch):
    config.parallel_config.enable_expert_parallel = True


def _refuse_kv_connector(config, monkeypatch):
    from vllm.config import KVTransferConfig

    config.kv_transfer_config = KVTransferConfig(
        kv_connector="NixlConnector", kv_role="kv_both"
    )


def _refuse_batch_invariant(config, monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")


def _refuse_piecewise(config, monkeypatch):
    from vllm.config import CUDAGraphMode

    config.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE


def _refuse_eager(config, monkeypatch):
    from vllm.config import CUDAGraphMode

    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE


def _refuse_hidden_states(config, monkeypatch):
    from vllm.config.aux_output import AuxOutputConfig

    config.aux_output_config = AuxOutputConfig(
        hidden_state_layer_ids=[1], object_key_prefix="test"
    )


def _refuse_speculation(config, monkeypatch):
    from vllm.config import SpeculativeConfig

    config.speculative_config = SpeculativeConfig(method="suffix")


def _refuse_lora(config, monkeypatch):
    from vllm.config import LoRAConfig

    config.lora_config = LoRAConfig()


def _refuse_weight_updates(config, monkeypatch):
    from vllm.config import WeightTransferConfig

    config.weight_transfer_config = WeightTransferConfig()


def _refuse_scaled_beta(config, monkeypatch):
    config.model_config.hf_text_config.linear_allow_neg_eigval = True


def _refuse_two(config, monkeypatch):
    _refuse_lora(config, monkeypatch)
    _refuse_scaled_beta(config, monkeypatch)


def _refuse_wide_graphs(config, monkeypatch):
    config.compilation_config.decode_cudagraph_capture_request_sizes = [256]


@pytest.mark.parametrize(
    "change, why",
    [
        (_refuse_tp2, r"TP 2 \(TP1 only\)"),
        (_refuse_expert_parallel, "expert parallelism"),
        (_refuse_kv_connector, "KV transfer connectors"),
        (_refuse_batch_invariant, "VLLM_BATCH_INVARIANT"),
        (_refuse_piecewise, "without FULL CUDA graphs"),
        (_refuse_eager, "without FULL CUDA graphs"),
        (_refuse_hidden_states, "intermediate hidden states"),
        (_refuse_speculation, "speculative decoding"),
        (_refuse_lora, "LoRA"),
        (_refuse_weight_updates, "weight updates"),
        (_refuse_scaled_beta, "linear_allow_neg_eigval"),
        (_refuse_two, "LoRA; .*linear_allow_neg_eigval"),
        (_refuse_wide_graphs, "no decode CUDA graph size"),
    ],
)
def test_refusals(deployment, monkeypatch, change, why):
    """Fails if `--monokernel` starts on a deployment the kernels would serve
    wrongly or never run on, or if the error leaves out one of its reasons."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import (
        specialized_decode_config,
    )

    change(deployment, monkeypatch)
    with pytest.raises(ValueError, match=why):
        specialized_decode_config(deployment)


@pytest.mark.parametrize(
    "change, why",
    [
        ({}, None),
        ({"num_prefills": 1, "num_decodes": 3}, "not pure decode"),
        ({"num_spec_decodes": 1}, "spec-verify"),
        ({"num_decodes": 0}, "no decode"),
    ],
)
def test_step_routing(change, why):
    """Fails if a prefill, mixed or spec-verify step whose token count is a built
    width runs on the kernels, or a pure decode step does not."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime.routing import (
        step_reason,
    )
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    counts = dict(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=4,
        num_decode_tokens=4,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=4,
    )
    md = GDNAttentionMetadata(
        **(counts | change),
        non_spec_state_indices_tensor=torch.arange(4, dtype=torch.int32),
    )
    assert step_reason({"gdn": md}, "gdn", 4) == why
    assert step_reason({"gdn": md}, "gdn", 5) is not None


def _launch_wait(name, body, buf, out, health, layer):
    """One launch of every workgroup running `body(g, buf, out)`, a wait, as layer
    `layer` of a 4-row GDN launch."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import Int32, Int64

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import launch_id
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common import grid

    default_stream = fx.Stream(None)

    @fx.struct
    class Smem:
        word: fx.Array[fx.Int32, 4, 16]

    @flyc.kernel(name=name, known_block_size=[L.THREADS, 1, 1])
    def kern(
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
        layer: Int32,
        buf: Int64,
        out: Int64,
    ):
        sm = fx.SharedAllocator().allocate(Smem).peek()
        g = grid.Grid(
            fx.thread_idx.x,
            fx.block_idx.x,
            s0,
            s1,
            folds,
            health,
            sm.word.ptr,
            layer,
            launch_id("gdn", 4),
        )
        grid.prologue(g)
        body(g, buf, out)

    @flyc.jit
    def launch(
        s0: Int64,
        s1: Int64,
        folds: Int64,
        health: Int64,
        layer: Int32,
        buf: Int64,
        out: Int64,
        stream: fx.Stream = default_stream,
    ):
        kern(s0, s1, folds, health, layer, buf, out).launch(
            grid=(L.BLOCKS,), block=(L.THREADS,), stream=stream
        )

    sync = torch.zeros(grid.sync_words(), dtype=torch.int32, device="cuda")
    base = sync.data_ptr()
    launch(
        base,
        base + 4 * grid.SLOT_WORDS,
        base + 4 * grid.FOLD_BASE,
        health.data_ptr(),
        layer,
        buf.data_ptr(),
        out.data_ptr(),
        torch.cuda.current_stream(),
    )
    torch.accelerator.synchronize()


def _health():
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import health_words

    return torch.zeros(health_words(L.BLOCKS), dtype=torch.int32, device="cuda")


def test_grid_barrier_give_up_records_the_wait():
    """Fails if a workgroup missing at a grid barrier hangs the launch, or the
    records do not name the barrier, its layer and launch and who is missing."""
    import flydsl.expr as fx

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import (
        FAILED,
        decode_records,
    )
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common import grid, ops

    skip = 5

    @ops.traced
    def body(g, buf, out):
        if g.bid != fx.Int32(skip):
            grid.grid_sync(g)

    health, unused = _health(), torch.zeros(1, device="cuda")
    _launch_wait("t_give_up_grid", body, unused, unused, health, 7)
    assert health[FAILED].item() == 1
    records = decode_records(health.tolist())
    assert sorted(r["cta"] for r in records) == [
        b for b in range(L.BLOCKS) if b != skip
    ]
    stripe = (skip % 8) * 8 + (skip // 8) % 8
    for r in records:
        assert (r["site"], r["layer"], r["launch"]) == ("grid barrier", 7, "gdn s4")
        assert r["target"] == grid.PER_STRIPE
        assert r["stripes_behind"] == [stripe]


def _check_give_up(health, site, seen, target):
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import (
        FAILED,
        decode_records,
    )

    assert health[FAILED].item() == 1
    records = decode_records(health.tolist())
    assert sorted(r["cta"] for r in records) == list(range(L.BLOCKS))
    for r in records:
        assert (r["site"], r["layer"], r["launch"]) == (site, 7, "gdn s4")
        assert (r["seen"], r["target"]) == (seen, target)


def test_tagged_give_up_records_the_wait():
    """Fails if a (value, tag) pair that is never published hangs the launch, or the
    records do not name the hand-off and the tags seen and waited for."""
    import flydsl.expr as fx

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common import ops
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import tagged

    tag, stale, missing = 1000, 700, 5

    @ops.traced
    def body(g, buf, out):
        got = tagged.poll(g, [(buf, g.lane, 1)], fx.Int32(tag))
        ops.st(out, g.lane, got[0][0], ops.CM_DEV)

    values = torch.arange(64, dtype=torch.int32, device="cuda") + 1
    pairs = torch.stack([values, torch.full_like(values, tag)], dim=1)
    pairs[missing, 1] = stale
    out, health = torch.zeros_like(values), _health()
    _launch_wait("t_give_up_tagged", body, pairs, out, health, 7)
    _check_give_up(health, "tagged hand-off", stale, tag)
    assert torch.equal(out, values)


def test_exchange_give_up_stays_on_its_line():
    """Fails if an exchange line whose flag is never set hangs the launch, if the
    records do not name the wait, or if the payload loads after it, or after any
    later wait of the failed rank, leave the line."""
    import flydsl.expr as fx

    from vllm.models.qwen4_exp.amd.specialized_decode.wide.common import ops
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import exchange as ex

    # a lane reads 8 columns of token `wave` from the line of column group `lane // 8`
    rows, slot, tag, stale, missing = ex.TOKENS, 1, 1000, 700, 3

    @ops.traced
    def body(g, buf, out):
        xch = ex.Exchange([buf], buf, 0, 1, slot, tag, rows)
        group = g.lane // 8
        gates = ex.wait_lines(g, xch, [group])
        got = xch.get(0, group, g.wave, g.lane % 8, gates[0])
        low = fx.Vector.from_elements(got[:4], fx.Float32)
        high = fx.Vector.from_elements(got[4:], fx.Float32)
        ops.st(out, g.tid * 8, low, ops.CM_DEV)
        ops.st(out, g.tid * 8 + 4, high, ops.CM_DEV)

    gen = torch.Generator(device="cuda").manual_seed(0)
    words = ex.mailbox_bytes(1) // 4
    payload = torch.randn(2 * words, generator=gen, device="cuda").to(torch.bfloat16)
    mailbox = payload.clone().view(torch.int32)
    row = slot * ex.row_words()
    flags = mailbox[row + ex.FLAGS_AT :][: ex.flag_words(rows)]
    flags.fill_(tag)
    flags[missing] = stale

    tid = torch.arange(L.THREADS, device="cuda")
    lane, wave = tid % 64, tid // 64
    first = row + lane // 8 * ex.LINE_DWORDS + wave * 32 + lane % 8 * 4
    want = payload[(2 * first)[:, None] + torch.arange(8, device="cuda")].float()
    health = _health()
    for _ in range(2):  # the second launch finds the rank failed and does not wait
        out = torch.zeros(L.THREADS, 8, device="cuda")
        _launch_wait("t_give_up_exchange", body, mailbox, out, health, 7)
        _check_give_up(health, "TP exchange line", stale, tag)
        assert torch.equal(out, want)


@pytest.mark.parametrize("hidden, wide", [(2560, True), (2048, False)])
def test_serves_wide_dispatch(deployment, hidden, wide):
    """Fails if `--monokernel` sends Qwen4-35B (hidden 2048) to the wide kernels,
    or Qwen3.8-Flash-Next (hidden 2560) to the Qwen4-35B ones."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide.runtime import (
        serves_wide,
        specialized_decode_config,
    )

    deployment.model_config.hf_text_config.hidden_size = hidden
    assert serves_wide(deployment) is wide
    assert (specialized_decode_config(deployment) is not None) is wide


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
        g = Grid(tid, bid, s0, s1, folds, health, sm.word.ptr)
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


@pytest.mark.parametrize("rows", served(1, 16, 64, 128))
def test_qsa_proj(harness, rows):
    """Fails if qsa_front's `qkv_proj` or `index_qk_proj` differs from the float64
    product or from torch's bf16 one, or writes past the step's rows."""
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
