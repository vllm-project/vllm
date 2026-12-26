# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: B007, B008, B023, E501, E741, SIM102, SIM108
"""Qwen4-35B-A3B (vLLM's Qwen4Exp) monokernel: a run of consecutive GDN decoder
layers of a speculative verify (or a decode step) of R requests x L tokens.

Built for the Qwen4-35B geometry (`config`), vLLM's caches and the BF16
checkpoint:

* bf16 GDN projections (`in_proj_qkvz`, `in_proj_ba`, `out_proj`) on packed
  bf16 tiles (`packing.pack_bf16`, AITER's `shuffle_weight (16, 16)` order);
* routed experts in MXFP4 (vLLM's AITER layout, read in place) or bf16 (AITER
  shuffle), and a bf16 shared expert next to them (its own tasks);
* GDN states in vLLM's speculative layout: the request's state is read from slot
  `state_indices[r, num_accepted - 1]`, the state after token j is written to
  `state_indices[r, j]`; the conv window rolls in place in slot
  `state_indices[r, 0]` (`causal_conv1d_update` with `num_accepted_tokens`).

A launch may open with a QSA layer's half after its attention (`qsa`: output
gate, o_proj, combine, MLP mix, router, MoE; `moe`: from the combine of vLLM's
o_proj output) and close with the next QSA layer's attention mix (`mix`). The
QSA attention, the PLE block, the embedding, the final mixer and the MTP draft
model run in vLLM between the launches.

One persistent launch of 256 CTAs x 512 threads runs whole GDN decoder layers::

    per layer: mix a -> in_proj -> conv + gated delta rule -> out_proj
      -> mix m -> router -> gate / up -> down (+ the shared expert)

R requests x L tokens = S rows (compile-time, S <= 32; row t = request t // L,
draft step t % L):

* bf16 skinny GEMMs (`mfma_f32_16x16x32_bf16`) with the S rows as MFMA N-columns
  in NCT = ceil(S / 16) column tiles that share the weight registers;
* GDN: the gated delta rule runs each request's L tokens in order on its own
  register-resident state and writes the state / conv window after every token;
* MoE: per-row top-8, the union of the routed experts of all rows (+ shared) is
  computed once; only the routed (row, expert) pairs are handed to the down
  projection.

Every stage is a list of tasks; a task runs on CTA (base + t) % 256 and every CTA
walks the stages in order. There is no grid-wide barrier: dependencies only point
to earlier stages and all CTAs are co-resident, so every wait makes progress.
Stages hand values over through tagged-pair mailboxes in a global scratch buffer,
tagged `epoch * LAUNCH_SLOTS + launch + 1`; each wait runs under the guard
(`common/guard.py`): past its deadline it stops the launch (TP 1: a failure stays
on this GPU), so no step runs on with words that never arrived.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from . import layout as LY
from .common import guard
from .common.arch import GFX942
from .common.epoch import kernel_symbol
from .common.gfx942 import mfma_bf16_k32
from .common.ops import (
    CM_DEV,
    CM_NT,
    bf2_f32,
    bf16_pair,
    butterfly,
    fresh,
    global_load,
    load_ptr64,
)
from .common.ops import bf16_round as bf_round
from .common.ops import fp8_roundtrip as _fp8_roundtrip
from .common.ops import hw_exp as _exp
from .common.ops import hw_rcp as _rcp
from .common.ops import hw_rsq as _rsq
from .common.ops import mxfp4_to_bf16x8 as _mxfp4_to_bf16x8
from .common.ops import rsrc as _rsrc
from .common.ops import uniform as _uniform
from .common.ops import wave_umax as _wave_umax
from .common.ops import xred as _xred
from .common.ops import xshfl as _xshfl
from .common.plan import BLOCKS, THREADS, WAVES, kernel_sources, key_tuple
from .common.sync import _spin
from .config import (
    EPS,
    GDN_DK,
    GDN_DV,
    GDN_HV,
    GDN_KEY_DIM,
    GDN_QKVZ,
    GDN_VAL_DIM,
    GFX942_MAX_T,
    HC,
    HC_DIM,
    HC_LOWRANK,
    HIDDEN,
    MAX_R,
    MAX_T,
    MOE_INTER,
    N_EXPERTS,
    TOPK,
    MonoBuild,
)
from .layout import scratch_layout

SOURCES = kernel_sources(__name__)

POLL_MAX = 24
# 158 KB arena (gfx950: 160 KB per CU); gfx942: its whole 64 KB (one CTA a CU)
LDS_WORDS = 16384 if GFX942 else 40448
RED_OFF = 0  # MFMA accumulator exchange: [tile][column tile][wave][lane][4] f32
NEG_INF = -3.0e38


def act_stride(n):
    """LDS row stride (words) of a `[T][n]` bf16 activation: n/2 + 4 keeps (stride / 4) odd, so the 16 MFMA
    B-operand rows (one per token) of a ds_read_b128 land on distinct bank quads."""
    s = n // 2 + 4
    assert (s // 4) % 2 == 1, n
    return s


def _ordered_i32(v):
    """Side-effecting copy with a memory clobber: memory operations are not reordered across it (bounds how far
    the scheduler hoists independent weight loads)."""
    return fx.Int32(
        llvm.InlineAsmOp(
            T.i32,
            [as_ir_value(fx.Int32(v))],
            "v_mov_b32 $0, $1",
            "=v,v,~{memory}",
            has_side_effects=True,
        ).result
    )


def _pin(vals, mem=False):
    """Fake use of f32 values by a side-effecting asm: the instructions producing them (MFMAs) stay before the
    next side-effecting operation (barrier) instead of being sunk past it with their operands live. mem: also a
    compiler memory barrier (later LDS / global loads are not hoisted above it)."""
    for i in range(0, len(vals), 8):
        part = vals[i : i + 8]
        llvm.InlineAsmOp(
            None,
            [as_ir_value(fx.Float32(v)) for v in part],
            "",
            ",".join(["v"] * len(part)) + (",~{memory}" if mem else ""),
            has_side_effects=True,
        )


def _log2(v):
    return fx.Float32(
        llvm.call_intrinsic(
            T.f32, "llvm.amdgcn.log.f32", [fx.Float32(v).ir_value()], [], []
        )
    )


# Batcher's odd-even merge sort of 8 elements: compare-exchange pairs (a, b), a receives the larger
_MERGE_SORT_8 = (
    (0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (1, 2), (5, 6),
    (0, 4), (1, 5), (2, 6), (3, 7), (2, 4), (3, 5), (1, 2), (3, 4), (5, 6),
)  # fmt: skip


@functools.cache
def _bitonic_pairs(n):
    """Compare-exchange pairs (a, b) of a descending bitonic sort of n = 2^k elements: a receives the larger."""
    out = []
    k = 2
    while k <= n:
        j = k // 2
        while j >= 1:
            for i in range(n):
                partner = i ^ j
                if partner > i:
                    out.append((i, partner) if (i & k) == 0 else (partner, i))
            j //= 2
        k *= 2
    return tuple(out)


def build_qwen4_mono_kernel(key: MonoBuild):
    """Return the `@flyc.jit` launcher of one launch (`MonoBuild`): the layers
    of `key.plan` for R = `key.nreq` requests x L = `key.ntok` tokens. The
    pointer table has one row per layer plus a global row."""
    keyed = key_tuple(key, SOURCES)
    plan, nreq, ntok = key.layers, key.nreq, key.ntok
    ssm_bf16 = key.ssm_bf16
    MOE_FMT = key.moe
    # vLLM's GDN caches (elements): conv state slot / channel / window strides and
    # the window length, SSM state slot stride, spec state-index row stride
    CONV_SLOT, CONV_CH, CONV_WIN = key.conv_slot, key.conv_ch, key.conv_win
    CONV_LEN, SSM_SLOT, SIDX_ROW = key.conv_len, key.ssm_slot, key.sidx_row
    R, L = nreq, ntok
    NT = R * L
    assert 1 <= R <= MAX_R and 1 <= NT <= MAX_T
    n_layers = len(plan)
    final_mix, front, prelude = key.final_mix, key.front, key.prelude
    if GFX942 and ("att" in plan or final_mix or front or prelude or MOE_FMT != "bf16"):
        # no MXFP4 MFMA, FNUZ FP8 conversions, 64 KB of LDS (the QSA attention's
        # work areas need 135 KB)
        raise ValueError(
            f"{key}: gfx942 builds the split plan's launches (gdn, qsa / moe "
            "heads, mix tails) with bf16 experts only"
        )
    if GFX942 and NT > GFX942_MAX_T:
        raise ValueError(
            f"{key}: {NT} rows, gfx942's LDS fits launches of {GFX942_MAX_T}"
        )
    KV_PAGE, COMP_PAGE, RAW_ROW = key.kv_page, key.comp_page, key.raw_row
    rope_in_ring = key.rope_in_ring
    KV_BF16, IDX_BF16 = key.kv_bf16, key.idx_bf16
    KVE = 2 if KV_BF16 else 1  # bytes per main KV cache element
    CKE = 2 if IDX_BF16 else 1  # bytes per compressed index-key element
    NSEG = key.nseg
    MAXB = NSEG * LY.SEG_BLOCKS  # index-score slots per row
    # segment counts the merge stage is traced for (a row takes the narrowest that fits)
    MERGE_TIERS = sorted({min(NSEG, k) for k in (4, 9, 16)} | {NSEG})
    regions, _ = scratch_layout(n_layers + 2, NT, R, plan, front, NSEG)
    CN = LY.cnew_slots(L)
    G = BLOCKS
    NCT = (NT + 15) // 16  # MFMA column tiles of the S rows
    KPH = LY.kphases(NT)  # K phases of the K=2560 activation GEMMs
    KH = HIDDEN // KPH  # K elements staged per phase
    S_ACT = act_stride(KH)  # [S][2560 / KPH] activation rows
    # OP_KS: out_proj / o_proj K parts staged one after the other (og [S][4096 / OP_KS] bf16 in the LDS);
    # OG_BATCH: og polls per round (next to the out_proj weight vectors)
    # (gfx942: two parts from 5 rows; one part of [S][4096] bf16 rows fits its LDS up to 6)
    OP_1 = 4 if GFX942 else 8  # rows staged in one part
    OP_KS = 1 if NT <= OP_1 else 2
    S_OG = act_stride(GDN_VAL_DIM // OP_KS)
    OG_BATCH = 12
    # branch-aligned mixer K split: 4 K slices, one 2560-wide slice a residual branch, rstd applied after the GEMV
    # (T in 4, 8, 16: a thread's quads lie in one row). Other T keep the 10 slices of 1024 (T = 32: a [32][2560]
    # Hn tile would need the whole LDS).
    MIX_BRANCH = NT in (4, 8, 16)
    S_HNS = act_stride(HIDDEN if MIX_BRANCH else 1024)  # [S][slice] Hn K-slice of a mix
    S_TACT = act_stride(HC_LOWRANK)  # [S][256]
    SG = LY.dn_sg(NT)  # expert slots per down K-group
    BF_PIECE = 4  # bf16 expert units (16 x 64 K, 8 VGPRs) a wave_mma piece
    # MXFP4 expert units (16 x 128 K, 4 VGPRs) a piece (whole tasks a piece measured 2.5x slower)
    MX_PIECE_GU = (HIDDEN // 128) // 2
    MX_PIECE_DN = MOE_INTER // 128
    S_MID = act_stride(SG * MOE_INTER)  # [S][SG * 640]
    NS_MAX = LY.max_slots(NT)
    NPAIR = LY.MOE_PAIR  # (row, expert) pairs per row
    CSPLIT = LY.core_split(NT)
    C_ROWS, C_TASKS, C_RPT, C_KPT, C_RED = LY.core_geom(CSPLIT)
    RED_SLOT = WAVES * 64 * 4  # words of one (tile, column tile) accumulator slot
    KPG = LY.gu_kphases(NT)  # K phases (CTA halves) of the MoE gate/up
    S_GU = act_stride(HIDDEN // KPG)  # [S][2560 / KPG] gate/up activation rows
    # work area above the accumulator slots of tile 0 (NCT = 1: 4 tiles; gfx942:
    # the one tile the launches' stages exchange, its LDS has no room to spare)
    W0 = (4 if NCT == 1 and not GFX942 else NCT) * RED_SLOT

    # ---- LDS map (f32 words); stage work areas alias each other above W0
    # tail (every CTA, whole launch): batch tokens, rope positions, per-request tables, work prefix sums
    EMB_TOK = LDS_WORDS - 32  # [S] token ids (prelude / MTP launches)
    POS3 = EMB_TOK - 3 * 32  # [3][S] rope positions of the batch rows
    RQ_REQ = POS3 - MAX_R  # [R] req pool index
    RQ_MS = RQ_REQ - MAX_R  # [R] GDN state slot the request starts from (<= 0: none)
    RQ_P0 = RQ_MS - MAX_R  # [R] position of the request's first verify token
    SC_PFX = RQ_P0 - 24  # [R + 1] prefix sums of the index-score tiles of the requests
    SL_PFX = SC_PFX - 48  # [S + 1] prefix sums of the rows' top-512 selection tasks
    ASC = SL_PFX - 32  # [S] per-token FP8 activation scale of the current GEMM
    AINV = ASC - 32  # [S] its reciprocal (448 / amax)
    RQ_CS = AINV - MAX_R  # [R] GDN conv state slot (state_indices[r, 0]; <= 0: none)
    RQ_OFF = RQ_CS - MAX_R  # [R] conv window offset of the request (num_accepted - 1)
    RQ_DST = RQ_OFF - 32  # [S] GDN state slot of row t's state (<= 0: not stored)
    TAIL_OFF = RQ_DST
    # persistent across the MoE stages of a layer: route tables
    PERS_WORDS = NS_MAX + 512 + 2 * NT * 16 + NT + 16 + 2 * SG * NT
    PERS_OFF = TAIL_OFF - PERS_WORDS
    SLOT_E = PERS_OFF  # [NS] expert id of slot
    SLOT_OF = SLOT_E + NS_MAX  # [512] slot of expert (valid where flagged)
    FLAG = SLOT_OF  # aliases SLOT_OF before it is written: [512] flags
    TOPI = SLOT_OF + 512  # [S][16] top-10 ids (int)
    TOPW = TOPI + NT * 16  # [S][16] weights
    SHG = TOPW + NT * 16  # [S] shared gate
    NSV = SHG + NT  # [1] number of slots, [8] wave totals
    WTOT = NSV + 4
    RNK = NSV + 16  # [SG][S] down: pair rank of (group slot, row) (-1: not routed)
    SWG = RNK + SG * NT  # [SG][S] down: route weight of (group slot, row)
    assert SWG + SG * NT <= TAIL_OFF
    # mix
    MIX_RSTD = W0  # [S][4]
    MIX_HNS = MIX_RSTD + 4 * NT  # [S][S_HNS]
    MIX_TACT = MIX_HNS + NT * S_HNS  # [S][S_TACT]
    MIX_OUTS = MIX_TACT + NT * S_TACT  # [S][64]
    assert MIX_OUTS + 128 * NT + THREADS <= TAIL_OFF
    # GEMV activation
    OUTS = W0  # small per-stage outputs ([S][16] words, merge scratch) after the GEMM (ACT dead)
    ACT = W0 + 256
    assert ACT + NT * S_OG <= TAIL_OFF, "out_proj activation does not fit LDS"
    # GDN out_proj: [S][48] per (row, head) gated-RMS rstd x 448 / row amax (the og FP8 quantization factor)
    OPINV = ACT + NT * S_OG
    assert OPINV + NT * GDN_HV <= TAIL_OFF
    assert ACT + NT * S_ACT <= TAIL_OFF
    # MoE (wave-level tasks, no accumulator exchange): small outputs at 0, then the gate/up activation (live with
    # the route tables) / the staged mid of a down group
    MOE_OUTS = 0  # down: routed pair list [SG S], then the group sums [S][16]
    GU_ACT = 512
    assert GU_ACT + NT * S_GU <= PERS_OFF, (
        "gate/up activation + route tables do not fit LDS"
    )
    # GDN core
    C_STRIDE = 2 * GDN_DK + C_ROWS  # 288: conv outputs of a row (q 128, k 128, v 32)
    C_Q = W0  # [S][C_STRIDE] f32 conv outputs
    C_Z = C_Q + NT * C_STRIDE  # [S][C_ROWS]
    C_O = C_Z + NT * C_ROWS  # [S][C_ROWS]
    C_SC = C_O + NT * C_ROWS  # [S][4] beta, decay, k.q
    C_BA = C_SC + 4 * NT  # [THREADS] scratch (the o of lanes that own none)
    assert C_BA + THREADS <= TAIL_OFF
    # MoE down: staged mid of a slot group
    MID = 512
    assert MID + NT * S_MID <= PERS_OFF and 16 * NT <= MID
    # QSA attention (per task) / select
    ATT_OFF = W0
    ATT_KS = 132
    ATT_VS = 72
    ATT_KV_WORDS = max(64 * ATT_KS, 256 * ATT_VS // 2)
    # per kv head: K [64][ATT_KS] words, then V^T [256][ATT_VS] bf16
    ATT_Q_OFF = ATT_OFF + 2 * ATT_KV_WORDS
    ATT_S_OFF = ATT_Q_OFF + 2 * 16 * ATT_KS  # Q [2][16][264] bf16 (rows 8..15 zero)
    ATT_P_OFF = ATT_S_OFF + 2 * 16 * 64  # S [2][16][64] f32
    # P [2][16][72] bf16; then m[16], l[16], token flags [64] at + 64
    ATT_M_OFF = ATT_P_OFF + 2 * 16 * ATT_VS // 2
    # (the att stages' areas: not built for gfx942, see above)
    assert GFX942 or ATT_M_OFF + 128 <= TAIL_OFF
    KEYS_OFF = W0
    QI_OFF = W0 + 64  # scores: [4 S][QS] words of index q rows
    PREP_OFF = W0  # prep scratch
    PREP_KEYS = W0 + 2048  # raw index keys of a request's tokens: [L][128] f32
    assert GFX942 or (
        QI_OFF + 4 * NT * 68 <= TAIL_OFF and PREP_KEYS + L * 128 <= TAIL_OFF
    )
    # a prep CTA runs one task: q / KV heads write [S][128] words at PREP_OFF, the
    # index path [4 L][64] words there and its raw keys at PREP_KEYS
    assert GFX942 or (
        PREP_OFF + NT * 128 <= TAIL_OFF and PREP_OFF + 4 * L * 64 <= PREP_KEYS
    )

    @fx.struct
    class Smem:
        work: fx.Array[fx.Float32, LDS_WORDS, 16]

    kernel_name = kernel_symbol(
        "qwen4_mono_layers",
        s=NT,
        r=R,
        p="".join(k[0] for k in plan),
        b=int(ssm_bf16),
        f=int(final_mix),
        x=front or "n",
        e=int(prelude),
    )

    @flyc.kernel(name=kernel_name, known_block_size=[THREADS, 1, 1])
    def qwen4_mono_kernel(
        h_in: Int64,
        h_out: Int64,
        ptab: Int64,
        scratch: Int64,
        epoch: Int64,
        launch_id: Int32,
        blk: Int64,
        gate: Int64,
        inj: Int64,
        xout: Int64,
        injout: Int64,
    ):
        _ = keyed
        # every wait of this launch runs under the guard (deadline, error words);
        # TP 1: no peers, a failure stops this GPU's launch
        with guard.scope(guard.Guard(epoch)):
            tid = fx.thread_idx.x
            bid = fx.block_idx.x
            lane = tid % 64
            wave = tid // 64
            lds = fx.SharedAllocator().allocate(Smem).peek()
            xs = lds.work.ptr
            xi = fx.recast_iter(fx.Int32, xs)
            # bf16 view of the arena (element index = 2 * word)
            xb = fx.recast_iter(fx.BFloat16, xs)
            red = xs + RED_OFF
            v4f = fx.Vector.make_type(4, fx.Float32)

            # this launch's tag: word 0 of the guard block is the step epoch, which
            # the host bumps after a step's last launch
            step_value = _uniform(
                bo.buffer_load(_rsrc(epoch), 0, vec_width=1, dtype=T.i32)
            )
            tag = step_value * LY.LAUNCH_SLOTS + launch_id + 1

            # ---- helpers
            def ptr(layer, slot):
                return load_ptr64(ptab, layer * LY.N_PTR + slot)

            def rsrc_if(addr, live, nbytes):
                """Buffer descriptor that is empty (loads return 0, no traffic) when `live` is false."""
                # aiter's descriptor takes an i64 byte count (every size here is < 2^31)
                return _rsrc(
                    addr, fx.Int64(fx.Int32(live.select(fx.Int32(nbytes), fx.Int32(0))))
                )

            def lds_ld(p, i):
                return fx.ptr_load(p + i)

            def lds_st(p, i, v):
                fx.ptr_store(v, p + i)

            def sigmoid(v):
                return _rcp(fx.Float32(1.0) + _exp(-v))

            def mb(layer, name):
                return scratch + fx.Int64(regions[f"L{layer}.{name}"])

            def put(base_addr, i, v):
                bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
                bo.buffer_store(
                    fx.Vector.from_elements([bits, tag], fx.Int32),
                    _rsrc(base_addr),
                    i * 2,
                    cache_modifier=CM_DEV,
                )

            def put_bf(base_addr, i, a, b):
                put(base_addr, i, bf16_pair(a, b))

            def poll(specs, batch=POLL_MAX):
                """Specs = [(base_addr, pair index, npairs in {1, 2}[, ok])] -> [[Int32 bits]]. Entries with a false
                (per-lane) ok are not waited for: they read pair 0 of their mailbox and return 0."""
                if const_expr(len(specs) == 0):
                    return []
                if const_expr(len(specs) > batch):
                    return poll(specs[:batch], batch) + poll(specs[batch:], batch)
                oks = [sp[3] if len(sp) > 3 else None for sp in specs]

                def load_all():
                    words = []
                    for sp, ok in zip(specs, oks):
                        b, i, n = sp[0], sp[1], sp[2]
                        if const_expr(ok is not None):
                            i = ok.select(fx.Int32(i), fx.Int32(0))
                        w = fx.Vector(
                            bo.buffer_load(
                                _rsrc(b),
                                fx.Int32(i) * 2,
                                vec_width=2 * n,
                                dtype=T.i32,
                                cache_modifier=CM_DEV,
                            )
                        )
                        words += [w[e] for e in range(2 * n)]
                    return fx.Vector.from_elements(words, fx.Int32)

                nw = sum(2 * sp[2] for sp in specs)
                okw = []
                for sp, ok in zip(specs, oks):
                    okw += [ok] * sp[2]

                def pending(v):
                    bad = None
                    for q in range_constexpr(nw // 2):
                        bq = v[2 * q + 1] != tag
                        if const_expr(okw[q] is not None):
                            bq = bq & okw[q]
                        bad = bq if bad is None else (bad | bq)
                    return bad

                # under the guard: a deadline, checked every CHECK_POLLS polls
                v = _spin(load_all, pending)
                res, e = [], 0
                for sp, ok in zip(specs, oks):
                    vals = [v[e + 2 * q] for q in range(sp[2])]
                    if const_expr(ok is not None):
                        vals = [ok.select(x, fx.Int32(0)) for x in vals]
                    res.append(vals)
                    e += 2 * sp[2]
                return res

            def wave_sum(v):
                return butterfly(v, (32, 16, 8, 4, 2, 1))

            def block_sums(vs):
                ws = [wave_sum(v) for v in vs]
                if lane == 0:
                    for i in range_constexpr(len(vs)):
                        lds_st(red, i * WAVES + wave, ws[i])
                gpu.barrier()
                tots = []
                for i in range_constexpr(len(vs)):
                    t = lds_ld(red, i * WAVES)
                    for w in range_constexpr(1, WAVES):
                        t = t + lds_ld(red, i * WAVES + w)
                    tots.append(t)
                gpu.barrier()
                return tots

            def block_sums_many(vs, chunk=64):
                """block_sums over long lists, in chunks that fit the reduction area."""
                out = []
                for c0 in range_constexpr(0, len(vs), chunk):
                    out += block_sums(vs[c0 : c0 + chunk])
                return out

            # ---- MFMA skinny-GEMM machinery (tokens = N columns)
            def tcol(ct):
                """Row of this lane's MFMA B / C column in column tile ct (clamped: columns >= S duplicate the last row)."""
                return fx.min(lane % 16 + 16 * ct, NT - 1)

            def bcol(act_off, stride, k_word):
                """-> (ct -> LDS word of this lane's B operand (8 bf16) for the K chunk at k_word of [S][..] rows)."""
                return lambda ct: (
                    act_off + tcol(ct) * stride + k_word + (lane // 16) * 4
                )

            def unit_bf16(w_rsrc, rg, kc, NKC, b_word, coef=None, subs=(0, 1)):
                """16 rows x 64 K (chunk kc; subs: its 32-K halves to use) of a packed bf16 weight."""
                wv = [
                    (
                        sp,
                        fx.Vector(
                            bo.buffer_load(
                                w_rsrc,
                                (((rg * NKC + kc) * 2 + sp) * 64 + lane) * 4,
                                vec_width=4,
                                dtype=T.i32,
                            )
                        ),
                    )
                    for sp in subs
                ]
                return ("bf16", wv, coef, b_word, None)

            def unit_f8(w_rsrc, rg, kc, NKC, b_word, coef=None, q=False, qinv=None):
                """16 rows x 128 K (chunk kc of NKC) of a k128-packed FP8 weight (two 1 KB halves). q: the activation is
                bf16 in LDS (b_word from bcolq), quantized when the B operand is built with AINV of the lane's row, or
                with qinv(ct), the LDS word of a per-unit factor, if given."""
                # SGLang's AITER layout (shuffle_weight (16, 16) of the FP8 [N, K] weight): the (rg, kc) tile is 2 KB at
                # word (rg NKC + kc) 512, lane (r, g) half h holds K 128 kc + 32 g + 16 h .. +16 at word (2 g + h) 64 + 4 r
                wv = [
                    fx.Vector(
                        bo.buffer_load(
                            w_rsrc,
                            (rg * NKC + kc) * 512
                            + ((lane // 16) * 2 + h) * 64
                            + (lane % 16) * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=CM_NT,
                        )
                    )
                    for h in range(2)
                ]
                return ("f8q" if q else "f8", wv, coef, b_word, qinv)

            def bcolq(act_off, stride, k_word):
                """-> (ct -> LDS word of this lane's 32 bf16 activation values for the 128-K chunk at k_word (bf16 words))."""
                return lambda ct: (
                    act_off + tcol(ct) * stride + k_word + (lane // 16) * 16
                )

            def bcol8(act_off, stride, k_word):
                """-> (ct -> LDS word of this lane's 32 FP8 activation bytes for the 128-K chunk at k_word of [S][..] rows)."""
                return lambda ct: (
                    act_off + tcol(ct) * stride + k_word + (lane // 16) * 8
                )

            def mxfp4a_sdw(s_rsrc, rg, d, K):
                """The lane's scale dword of 8-group block d (128-K chunks 2 d, 2 d + 1) of row tile rg: bytes
                (kc % 2) * 2 + rg % 2."""
                D = (K // 32 + 7) // 8
                return fx.Int32(
                    bo.buffer_load(
                        s_rsrc,
                        ((((rg // 2) * D + d) * 4 + lane // 16) * 16 + lane % 16),
                        vec_width=1,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )

            def unit_mxfp4a(w_rsrc, s_rsrc, rg, kc, K, b_word, coef=None, sdw=None):
                """16 rows x 128 K (chunk kc) of an expert matrix in SGLang's AITER MXFP4 layout. Weights
                (shuffle_weight (16, 16)): the tile's 1 KB is contiguous, lane l = row l % 16, K [32 (l / 16), +32) as 4
                words of 8 values; the MFMA K32 step s takes word s, so step s / lane group j covers K 32 j + 8 s + e (the
                B operand from bcolq, + 4 words per step). Scales (e8m0_shuffle, 32-row x 8-group blocks, byte
                ((((a D + kc / 2) 4 + j) 16 + c) 2 + kc % 2) 2 + b for expert row 32 a + 16 b + c, group 4 kc + j): one
                scale per lane and chunk (group 4 kc + j)."""
                raw = fx.Vector(
                    bo.buffer_load(
                        w_rsrc,
                        ((rg * (K // 128) + kc) * 64 + lane) * 4,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                D = (K // 32 + 7) // 8
                dw = (((rg // 2) * D + kc // 2) * 4 + lane // 16) * 16 + lane % 16
                # sdw: the dword preloaded by the task (mxfp4a_sdw)
                if const_expr(sdw is None):
                    sdw = fx.Int32(
                        bo.buffer_load(
                            s_rsrc,
                            dw,
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=CM_NT,
                        )
                    )
                sw = sdw.shrui(
                    fx.Int32(8) * (fx.Int32(2) * (fx.Int32(kc) % 2) + fx.Int32(rg) % 2)
                )
                return ("mxfp4a", (raw, sw), coef, b_word, None)

            def mma_units(acc, units, nct=NCT):
                """acc: nct x 4 f32 (column tile major); every unit's weights feed the MFMAs of all column tiles."""
                acc = list(acc)
                invs = None
                if const_expr(any(u[0] == "f8q" for u in units)):
                    invs = [lds_ld(xs, AINV + tcol(ct)) for ct in range(nct)]
                for fmt, wv, coef, bw, qinv in units:
                    # 16 x 128 FP8 weight tile x 128 x 16 FP8 activation (W8A8)
                    if const_expr(fmt in ("f8", "f8q")):
                        a8 = fx.Vector.from_elements(
                            [wv[h][e] for h in range(2) for e in range(4)], fx.Int32
                        )
                        for ct in range_constexpr(nct):
                            cf = coef(ct) if const_expr(callable(coef)) else coef
                            if const_expr(fmt == "f8"):
                                bv = [
                                    fx.Vector(
                                        fx.ptr_load(
                                            xs + (bw(ct) + 4 * h), result_type=v4f
                                        )
                                    ).bitcast(fx.Int32)
                                    for h in range(2)
                                ]
                                b8 = fx.Vector.from_elements(
                                    [bv[h][e] for h in range(2) for e in range(4)],
                                    fx.Int32,
                                )
                            else:  # 32 bf16 (16 words) -> per-token FP8 (AITER: cvt(x * (1 / (amax / 448))))
                                bv = [
                                    fx.Vector(
                                        fx.ptr_load(
                                            xs + (bw(ct) + 4 * h), result_type=v4f
                                        )
                                    ).bitcast(fx.Int32)
                                    for h in range(4)
                                ]
                                inv = invs[ct] if qinv is None else lds_ld(xs, qinv(ct))
                                words = []
                                for j in range_constexpr(8):
                                    l0, h0 = bf2_f32(bv[j // 2][(j % 2) * 2])
                                    l1, h1 = bf2_f32(bv[j // 2][(j % 2) * 2 + 1])
                                    w01 = fx.Int32(
                                        rocdl.cvt_pk_fp8_f32(
                                            T.i32,
                                            l0 * inv,
                                            h0 * inv,
                                            fx.Int32(0),
                                            False,
                                        )
                                    )
                                    words.append(
                                        fx.Int32(
                                            rocdl.cvt_pk_fp8_f32(
                                                T.i32, l1 * inv, h1 * inv, w01, True
                                            )
                                        )
                                    )
                                b8 = fx.Vector.from_elements(words, fx.Int32)
                            # E8M0 1.0: per-channel / per-token scales are applied to the outputs
                            one = fx.Int32(127)
                            c = fx.Vector(
                                rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                                    T.vec(4, T.f32),
                                    [
                                        a8,
                                        b8,
                                        fx.Vector.filled(4, 0.0, fx.Float32),
                                        0,
                                        0,
                                        0,
                                        one,
                                        0,
                                        one,
                                    ],
                                )
                            )
                            for e in range_constexpr(4):
                                if const_expr(cf is None):
                                    acc[ct * 4 + e] = acc[ct * 4 + e] + c[e]
                                else:
                                    acc[ct * 4 + e] = acc[ct * 4 + e] + c[e] * cf
                    else:
                        if const_expr(fmt == "bf16"):
                            av = [(sp, w.bitcast(fx.BFloat16)) for sp, w in wv]
                        else:  # mxfp4a: one scale per lane (group 4 kc + lane / 16)
                            raw, packed = wv
                            av = []
                            sc = ((packed & fx.Int32(0xFF)) << fx.Int32(23)).bitcast(
                                fx.Float32
                            )
                            for sp in range_constexpr(4):
                                av.append((sp, _mxfp4_to_bf16x8(raw[sp], sc)))
                        # words between the B operands of K32 steps
                        BSTEP = 4 if fmt == "mxfp4a" else 16
                        for ct in range_constexpr(nct):
                            # per-lane factor (e.g. per-row rstd)
                            cf = coef(ct) if const_expr(callable(coef)) else coef
                            c = fx.Vector.filled(4, 0.0, fx.Float32)
                            for sp, a in av:
                                b = fx.ptr_load(
                                    xs + (bw(ct) + sp * BSTEP), result_type=v4f
                                ).bitcast(fx.BFloat16)
                                if const_expr(GFX942):
                                    # no 16x16x32 bf16 MFMA: two 16x16x16
                                    c = mfma_bf16_k32(a, b, c)
                                else:
                                    c = fx.Vector(
                                        rocdl.mfma_f32_16x16x32_bf16(
                                            T.vec(4, T.f32), [a, b, c]
                                        )
                                    )
                            for e in range_constexpr(4):
                                if const_expr(cf is None):
                                    acc[ct * 4 + e] = acc[ct * 4 + e] + c[e]
                                else:
                                    acc[ct * 4 + e] = acc[ct * 4 + e] + c[e] * cf
                return acc

            def zero_acc():
                return [fx.Float32(0.0)] * (4 * NCT)

            def store_acc(acc, tile=0):
                for ct in range_constexpr(NCT):
                    fx.ptr_store(
                        fx.Vector.from_elements(acc[4 * ct : 4 * ct + 4], fx.Float32),
                        red + (((tile * NCT + ct) * WAVES + wave) * 64 + lane) * 4,
                    )

            def red_rows(w0, nw, r, t, tile=0):
                """Row r (0..15), batch row (column) t of the summed MFMA tiles of waves [w0, w0 + nw)."""
                tot = fx.Float32(0.0)
                base = (
                    tile * NCT * RED_SLOT
                    + (t // 16) * RED_SLOT
                    + 16 * (r // 4) * 4
                    + (t % 16) * 4
                    + r % 4
                )
                for j in range_constexpr(nw):
                    tot = tot + lds_ld(red, base + (w0 + j) * 256)
                return tot

            def gemm_tile(units, tile=0):
                store_acc(mma_units(zero_acc(), units), tile)

            # ---- activation staging
            def stage_bf16_mb(
                base_addr,
                n_elems,
                act_off,
                stride,
                batch=POLL_MAX,
                row_elems=None,
                elem0=0,
            ):
                """LDS bf16 [S][n_elems] (row stride words) := elements [elem0, elem0 + n_elems) of the packed bf16
                mailbox [S][row_elems]; poll rounds of `batch` 16-byte polls per thread (4 VGPRs each, live next to
                any prefetched weights), each round stored before the next is issued."""
                row_elems = n_elems if row_elems is None else row_elems
                nq = n_elems // 4  # 16-byte polls per row
                tot = NT * nq
                full = tot // THREADS
                for i0 in range_constexpr(0, full, batch):
                    qs = [tid + i * THREADS for i in range(i0, min(i0 + batch, full))]
                    vals = poll(
                        [
                            (
                                base_addr,
                                (q // nq) * (row_elems // 2)
                                + elem0 // 2
                                + (q % nq) * 2,
                                2,
                            )
                            for q in qs
                        ],
                        batch,
                    )
                    for i in range_constexpr(len(qs)):
                        q = qs[i]
                        w = act_off + (q // nq) * stride + (q % nq) * 2
                        lds_st(xi, w, vals[i][0])
                        lds_st(xi, w + 1, vals[i][1])
                if const_expr(tot % THREADS):
                    q = tid + full * THREADS
                    if q < tot:
                        v = poll(
                            [
                                (
                                    base_addr,
                                    (q // nq) * (row_elems // 2)
                                    + elem0 // 2
                                    + (q % nq) * 2,
                                    2,
                                )
                            ]
                        )[0]
                        w = act_off + (q // nq) * stride + (q % nq) * 2
                        lds_st(xi, w, v[0])
                        lds_st(xi, w + 1, v[1])
                gpu.barrier()

            # ---- residual-stream sources
            # src = (kind, addr, ssq_kind, ssq_addr, nparts): kind "global" (bf16 [T][HC_DIM]) or "mb" (pairs)

            def stage_bf16_global(
                addr, n_elems, act_off, stride, row_elems=None, elem0=0
            ):
                """LDS bf16 [S][n_elems] := elements [elem0, elem0 + n_elems) of plain global bf16 [S][row_elems]."""
                row_elems = n_elems if row_elems is None else row_elems
                nq = n_elems // 4
                tot = NT * nq
                r = _rsrc(addr)
                for i in range_constexpr((tot + THREADS - 1) // THREADS):
                    q = fx.min(tid + i * THREADS, tot - 1)
                    w = fx.Vector(
                        bo.buffer_load(
                            r,
                            (q // nq) * (row_elems // 2) + elem0 // 2 + (q % nq) * 2,
                            vec_width=2,
                            dtype=T.i32,
                        )
                    )
                    o = act_off + (q // nq) * stride + (q % nq) * 2
                    lds_st(xi, o, w[0])
                    lds_st(xi, o + 1, w[1])
                gpu.barrier()

            def h_words(src, t, word_idx):
                """[(t, w) for w in word_idx] -> Int32 bf16 pairs of H (one batched poll for mailboxes)."""
                kind, addr = src[0], src[1]
                if const_expr(kind == "global"):
                    r = _rsrc(addr)
                    return [
                        fx.Int32(
                            bo.buffer_load(
                                r, t * (HC_DIM // 2) + w, vec_width=1, dtype=T.i32
                            )
                        )
                        for w in word_idx
                    ]
                return [
                    v[0]
                    for v in poll([(addr, t * (HC_DIM // 2) + w, 1) for w in word_idx])
                ]

            def h_quads(src, tq):
                """[(t, q)] -> f32 x4 of H elements 4q..4q+3 of token t."""
                kind, addr = src[0], src[1]
                if const_expr(kind == "global"):
                    r = _rsrc(addr)
                    ws = [
                        fx.Vector(
                            bo.buffer_load(
                                r, t * (HC_DIM // 2) + q * 2, vec_width=2, dtype=T.i32
                            )
                        )
                        for t, q in tq
                    ]
                else:
                    ws = [
                        fx.Vector.from_elements(v, fx.Int32)
                        for v in poll(
                            [(addr, t * (HC_DIM // 2) + q * 2, 2) for t, q in tq]
                        )
                    ]
                return [w.bitcast(fx.BFloat16).to(fx.Float32) for w in ws]

            def hn_value(t, k, hv, wn):
                """bf16(Hn[t, k]) from H value hv and norm weight wn."""
                r = lds_ld(xs, MIX_RSTD + t * 4 + k // HIDDEN)
                return bf_round(hv * r * (fx.Float32(1.0) + wn))

            def placed(base):
                """Task index of this CTA in a stage placed at CTA `base` (task k on CTA (base + k) % G)."""
                base = base % G
                if const_expr(base == 0):
                    return bid
                return (bid + (G - base)) % G

            def mix_branch(src):
                """The mix of residual source src runs the branch-aligned K split (MIX_BRANCH builds, mailbox / global
                sources; the prelude's embedding sources keep the 10 slices)."""
                return MIX_BRANCH and src[0] in ("mb", "global")

            def mix_ks(src):
                return LY.MIX_BRANCH_KSPLIT if mix_branch(src) else LY.MIX_KSPLIT

            # ---- hyper-connection mix
            def stage_mix(layer, hc, src, p_norm, p_down, p_up, x_out=None, *, base):
                """x[t] = mean_b sigmoid(W_up silu(W_down Hn[t] / HC))_b * Hn[t]_b -> mailbox mixx [T][2560];
                combine-gate partials (per K-slice; the gate's rows are the last tile of the down weight) -> injp.
                Down tasks start at CTA `base`, up tasks right after the down tasks."""
                NKC_D = HC_DIM // 64
                BR = mix_branch(src)
                MKS = mix_ks(src)
                MDT = LY.mix_down_tasks(BR)
                CPT = NKC_D // MKS  # 16 chunks = 1024 K per slice (BR: 40 = one branch)
                CPW = CPT // WAVES
                SLICE_Q = CPT * 16  # quads of a slice row
                dtask = placed(base)
                is_dn = dtask < MDT
                r_wd = _rsrc(ptr(layer, p_down))
                rg_d = fx.min(dtask, MDT - 1) // MKS
                ks_d = fx.min(dtask, MDT - 1) % MKS
                k0 = ks_d * (CPT * 64)
                dunits = [
                    unit_bf16(
                        r_wd,
                        rg_d,
                        ks_d * CPT + wave * CPW + c,
                        NKC_D,
                        bcol(MIX_HNS, S_HNS, (wave * CPW + c) * 32),
                    )
                    for c in range(CPW)
                ]
                r_wn = _rsrc(ptr(layer, p_norm))
                mixd = mb(layer, hc + ".mixd")
                mixx = mb(layer, hc + ".mixx")

                def br_rstd(t):
                    """BR: rstd of row t's branch ks_d from the down CTA's wave partials (wave order)."""
                    ss = lds_ld(xs, MIX_OUTS + t * WPT)
                    for w_ in range_constexpr(1, WPT):
                        ss = ss + lds_ld(xs, MIX_OUTS + t * WPT + w_)
                    return _rsq(ss * (1.0 / HIDDEN) + EPS)

                # quads of the Hn K-slice [k0, k0 + 64 CPT) of all tokens
                NQ = SLICE_Q * NT
                NIQ = (NQ + THREADS - 1) // THREADS
                hitems = []
                # BR: a thread's quads all lie in row bt (THREADS / T threads a row, whole waves)
                TPT = THREADS // NT
                # wave partials of a row (T = 16: half a wave a row, one partial)
                WPT = max(TPT // 64, 1)
                if const_expr(BR):
                    assert (TPT % 64 == 0 or TPT == 32) and SLICE_Q % TPT == 0
                    NIQ = SLICE_Q // TPT
                    bt = tid // TPT
                    hitems = [(bt, tid % TPT + TPT * i) for i in range(NIQ)]
                for i in range_constexpr(0 if BR else NIQ):
                    # affine in i: the poll addresses share base registers
                    if const_expr(NQ % THREADS == 0):
                        hitems.append(
                            (tid // SLICE_Q + (THREADS // SLICE_Q) * i, tid % SLICE_Q)
                        )
                    else:
                        q = fx.min(tid + i * THREADS, NQ - 1)
                        hitems.append((q // SLICE_Q, q % SLICE_Q))
                # BR at T = 16 (20 quads a thread): rounds of MIX_BR_ROUND quads, the norm weights loaded with their
                # round (one batch of 20 spilled VGPRs)
                MIX_BR_ROUND = 5
                BRQ = NIQ if NIQ <= 2 * MIX_BR_ROUND else MIX_BR_ROUND
                # BR: no rstd before the GEMV. The down CTA holds its whole branch: the sum of squares of each row's
                # branch, reduced over the CTA (fixed order), scales the GEMV output (rstd is a per-(t, branch) scalar
                # and the GEMV linear); only down CTAs read H (below)
                if const_expr(not BR):
                    # one poll round: this wave's sum-of-squares partials (rstd of its (t, b) combos) + the H quads
                    _, haddr, skind, saddr, npart = src
                    NC = 4 * NT
                    NPL = (npart + 63) // 64
                    combos = [c0 + wave for c0 in range(0, NC, WAVES)]
                    sidx = [
                        (c if c0_ + WAVES <= NC else fx.min(c, NC - 1)) * npart
                        + (
                            lane + 64 * i
                            if 64 * i + 64 <= npart
                            else fx.min(lane + 64 * i, npart - 1)
                        )
                        for c0_, c in zip(range(0, NC, WAVES), combos)
                        for i in range(NPL)
                    ]
                    hspecs = [(t, k0 // 4 + j) for t, j in hitems]
                    if const_expr(skind == "mb" and src[0] == "mb"):
                        got = poll(
                            [(saddr, j_, 1) for j_ in sidx]
                            + [
                                (haddr, t * (HC_DIM // 2) + q * 2, 2) for t, q in hspecs
                            ],
                            32,
                        )
                        svals = [g_[0].bitcast(fx.Float32) for g_ in got[: len(sidx)]]
                        hvs = [
                            fx.Vector.from_elements(g_, fx.Int32)
                            for g_ in got[len(sidx) :]
                        ]  # bf16, widened at use
                    else:
                        if const_expr(skind == "global"):
                            r_ss = _rsrc(saddr)
                            svals = [
                                fx.Int32(
                                    bo.buffer_load(r_ss, j_, vec_width=1, dtype=T.i32)
                                ).bitcast(fx.Float32)
                                for j_ in sidx
                            ]
                        else:
                            svals = [
                                g_[0].bitcast(fx.Float32)
                                for g_ in poll([(saddr, j_, 1) for j_ in sidx])
                            ]
                        hvs = h_quads(src, hspecs)
                    for ci in range_constexpr(len(combos)):
                        acc = fx.Float32(0.0)
                        for i in range_constexpr(NPL):
                            acc = acc + (lane + 64 * i < npart).select(
                                svals[ci * NPL + i], fx.Float32(0.0)
                            )
                        tot = wave_sum(acc)
                        if (lane == 0) & (combos[ci] < NC):
                            lds_st(
                                xs,
                                MIX_RSTD + combos[ci],
                                _rsq(tot * (1.0 / HIDDEN) + EPS),
                            )
                    gpu.barrier()
                if is_dn:
                    if const_expr(BR):
                        sst = fx.Float32(0.0)
                        for r0 in range_constexpr(0, NIQ, BRQ):
                            its = hitems[r0 : r0 + BRQ]
                            br_specs = [(t, k0 // 4 + j) for t, j in its]
                            wvr = [
                                bo.buffer_load(
                                    r_wn,
                                    (k0 + 4 * j) // 2,
                                    vec_width=2,
                                    dtype=T.i32,
                                )
                                for _, j in its
                            ]
                            if const_expr(src[0] == "mb"):
                                br_hv = [
                                    fx.Vector.from_elements(g_, fx.Int32)
                                    .bitcast(fx.BFloat16)
                                    .to(fx.Float32)
                                    for g_ in poll(
                                        [
                                            (src[1], t * (HC_DIM // 2) + q * 2, 2)
                                            for t, q in br_specs
                                        ]
                                    )
                                ]
                            else:
                                br_hv = h_quads(src, br_specs)
                            for n_ in range_constexpr(len(its)):
                                t, j = its[n_]
                                hq = br_hv[n_]
                                # sum of squares of row bt's branch (thread order, then the wave / half-wave butterfly)
                                sst = sst + (
                                    hq[0] * hq[0]
                                    + hq[1] * hq[1]
                                    + hq[2] * hq[2]
                                    + hq[3] * hq[3]
                                )
                                wv = (
                                    fx.Vector(wvr[n_])
                                    .bitcast(fx.BFloat16)
                                    .to(fx.Float32)
                                )
                                o = [
                                    bf_round(hq[e] * (fx.Float32(1.0) + wv[e]))
                                    for e in range(4)
                                ]
                                lds_st(
                                    xs,
                                    MIX_HNS + t * S_HNS + j * 2,
                                    bf16_pair(o[0], o[1]),
                                )
                                lds_st(
                                    xs,
                                    MIX_HNS + t * S_HNS + j * 2 + 1,
                                    bf16_pair(o[2], o[3]),
                                )
                        if const_expr(TPT >= 64):
                            ws_ = wave_sum(sst)
                            if lane == 0:
                                lds_st(xs, MIX_OUTS + wave, ws_)
                        else:
                            ws_ = butterfly(sst, (16, 8, 4, 2, 1))
                            if lane % 32 == 0:
                                lds_st(xs, MIX_OUTS + bt, ws_)
                    for n_ in range_constexpr(0 if BR else NIQ):
                        t, j = hitems[n_]
                        k = k0 + 4 * j
                        wv = (
                            fx.Vector(
                                bo.buffer_load(r_wn, k // 2, vec_width=2, dtype=T.i32)
                            )
                            .bitcast(fx.BFloat16)
                            .to(fx.Float32)
                        )
                        hq = hvs[n_]
                        if const_expr(src[0] == "mb" and skind == "mb"):
                            hq = hq.bitcast(fx.BFloat16).to(fx.Float32)
                        o = [hn_value(t, k, hq[e], wv[e]) for e in range(4)]
                        lds_st(xs, MIX_HNS + t * S_HNS + j * 2, bf16_pair(o[0], o[1]))
                        lds_st(
                            xs, MIX_HNS + t * S_HNS + j * 2 + 1, bf16_pair(o[2], o[3])
                        )
                    gpu.barrier()
                    gemm_tile(dunits)
                    gpu.barrier()
                    if rg_d < LY.MIX_DOWN_RG - 1:
                        if tid < 16 * NT:
                            r = tid % 16
                            t = tid // 16
                            put(
                                mixd,
                                (ks_d * NT + t) * HC_LOWRANK + rg_d * 16 + r,
                                red_rows(0, WAVES, r, t) * br_rstd(t)
                                if BR
                                else red_rows(0, WAVES, r, t),
                            )
                    else:  # combine-gate tile: rows 0..3 = Hn[t, slice] . Winj_b[slice]
                        if tid < 4 * NT:
                            b = tid % 4
                            t = tid // 4
                            put(
                                mb(layer, hc + ".injp"),
                                (ks_d * NT + t) * 4 + b,
                                red_rows(0, WAVES, b, t) * br_rstd(t)
                                if BR
                                else red_rows(0, WAVES, b, t),
                            )
                        if const_expr(BR):
                            # the gate tile also publishes rstd[t][branch] for the up epilogue (injp slice
                            # MIX_RSTD_SLICE, past the branch split's slices)
                            if tid < NT:
                                put(
                                    mb(layer, hc + ".injp"),
                                    (LY.MIX_RSTD_SLICE * NT + tid) * 4 + ks_d,
                                    br_rstd(tid),
                                )
                # ---- up + branch mean: task u covers outputs [16u, 16u+16) of all 4 branches, all tokens
                NKC_U = HC_LOWRANK // 64
                utask = placed(base + MDT)
                is_up = utask < LY.MIX_UP_TASKS
                r_wu = rsrc_if(ptr(layer, p_up), is_up, HC_DIM * HC_LOWRANK * 2)
                u = fx.min(utask, LY.MIX_UP_TASKS - 1)
                b = wave // 2
                h = wave % 2
                pre = []
                for c in range_constexpr((NKC_U + 1) // 2):
                    kk = h + 2 * c
                    kc = fx.min(kk, NKC_U - 1)
                    pre.append(
                        unit_bf16(
                            r_wu,
                            b * (HIDDEN // 16) + u,
                            kc,
                            NKC_U,
                            bcol(MIX_TACT, S_TACT, kc * 32),
                            coef=(kk < NKC_U).select(fx.Float32(1.0), fx.Float32(0.0)),
                        )
                    )
                if is_up:
                    NPP = NT * (HC_LOWRANK // 2)
                    NI = (NPP + THREADS - 1) // THREADS
                    qs = [fx.min(tid + i * THREADS, NPP - 1) for i in range(NI)]
                    # + the residual words of this thread's output elements o = tid + p THREADS < 64 T:
                    #   token o // 64, k = bb * HIDDEN + 16 u + r
                    NOP = (64 * NT + THREADS - 1) // THREADS
                    hspec = []
                    if const_expr(src[0] == "mb"):
                        for p_ in range_constexpr(NOP):
                            o_ = fx.min(tid + p_ * THREADS, 64 * NT - 1)
                            ko = ((o_ % 64) // 16) * HIDDEN + u * 16 + o_ % 16
                            hspec.append(
                                (src[1], (o_ // 64) * (HC_DIM // 2) + ko // 2, 1)
                            )
                    # BR: + rstd[t][b] (published by the down's gate tile) on threads < 4 T
                    rspec = (
                        [
                            (
                                mb(layer, hc + ".injp"),
                                LY.MIX_RSTD_SLICE * NT * 4 + fx.min(tid, 4 * NT - 1),
                                1,
                                tid < 4 * NT,
                            )
                        ]
                        if BR
                        else []
                    )
                    ICH = 5  # output pairs per poll round (their 10 K-slice partials live together)
                    for i0 in range_constexpr(0, NI, ICH):
                        ii = list(range(i0, min(i0 + ICH, NI)))
                        extra = rspec + hspec if i0 == 0 else []
                        # rstd's word: right after this round's K-slice partials
                        r_at = len(ii) * MKS
                        parts = poll(
                            [
                                (
                                    mixd,
                                    (s_ * NT + qs[i] // (HC_LOWRANK // 2)) * HC_LOWRANK
                                    + (qs[i] % (HC_LOWRANK // 2)) * 2,
                                    2,
                                )
                                for i in ii
                                for s_ in range(MKS)
                            ]
                            + extra,
                            32 if NT <= 8 else 16,
                        )
                        if const_expr(BR and i0 == 0):
                            if tid < 4 * NT:
                                lds_st(
                                    xi,
                                    MIX_RSTD + tid,
                                    parts[r_at][0],
                                )
                        if const_expr(src[0] == "mb" and i0 == 0):
                            for p_ in range_constexpr(NOP):
                                lds_st(
                                    xi,
                                    MIX_OUTS + 64 * NT + tid + p_ * THREADS,
                                    parts[len(parts) - NOP + p_][0],
                                )
                        for k_ in range_constexpr(len(ii)):
                            i = ii[k_]
                            q = qs[i]
                            d0 = fx.Float32(0.0)
                            d1 = fx.Float32(0.0)
                            for s_ in range_constexpr(MKS):
                                d0 = d0 + parts[k_ * MKS + s_][0].bitcast(fx.Float32)
                                d1 = d1 + parts[k_ * MKS + s_][1].bitcast(fx.Float32)
                            d0 = d0 * (1.0 / HC)
                            d1 = d1 * (1.0 / HC)
                            if tid + i * THREADS < NPP:
                                lds_st(
                                    xs,
                                    MIX_TACT
                                    + (q // (HC_LOWRANK // 2)) * S_TACT
                                    + q % (HC_LOWRANK // 2),
                                    bf16_pair(d0 * sigmoid(d0), d1 * sigmoid(d1)),
                                )
                gpu.barrier()
                if is_up:
                    gemm_tile(pre)
                    gpu.barrier()
                    for p_ in range_constexpr((64 * NT + THREADS - 1) // THREADS):
                        o_ = tid + p_ * THREADS
                        if o_ < 64 * NT:
                            t = o_ // 64
                            bb = (o_ % 64) // 16
                            r = o_ % 16
                            uval = red_rows(bb * 2, 2, r, t)
                            k = bb * HIDDEN + u * 16 + r
                            if const_expr(src[0] == "mb"):
                                w = lds_ld(xi, MIX_OUTS + 64 * NT + o_)
                            else:
                                w = h_words(src, t, [k // 2])[0]
                            lo, hi = bf2_f32(w)
                            hv = (k % 2 == 0).select(lo, hi)
                            wn = fx.Float32(
                                fx.BFloat16(
                                    bo.buffer_load(r_wn, k, vec_width=1, dtype=T.bf16)
                                )
                            )
                            lds_st(
                                xs,
                                MIX_OUTS + o_,
                                sigmoid(uval) * hn_value(t, k, hv, wn),
                            )
                    gpu.barrier()
                    if tid < 8 * NT:
                        t = tid // 8
                        p = tid % 8
                        xv = []
                        for e in range_constexpr(2):
                            r = p * 2 + e
                            o_ = MIX_OUTS + t * 64 + r
                            s_ = (
                                lds_ld(xs, o_)
                                + lds_ld(xs, o_ + 16)
                                + lds_ld(xs, o_ + 32)
                                + lds_ld(xs, o_ + 48)
                            )
                            xv.append(s_ * (1.0 / HC))
                        put_bf(mixx, t * (HIDDEN // 2) + u * 8 + p, xv[0], xv[1])
                        if const_expr(x_out is not None):
                            bo.buffer_store(
                                bf16_pair(xv[0], xv[1]).bitcast(fx.Int32),
                                _rsrc(x_out),
                                t * (HIDDEN // 2) + u * 8 + p,
                            )
                    gpu.barrier()

            def combine_rows(
                layer, hc, src, rg, block_val, dst, dst_ssq, out_global=False, inj=None
            ):
                """dst[t, b*HIDDEN + 16 rg + r] = H + block_out[t, 16 rg + r] * gate[t, b], the combine gate
                2 sigmoid(Hn[t] . Winj_b / HC) from the mix's per-slice partials (tid < 32 T); plus the per-(t, b)
                sum-of-squares partial rg of the new stream. block_val(p, t) -> (v0, v1)."""
                NQ = 32 * NT
                for i in range_constexpr((NQ + THREADS - 1) // THREADS):
                    q = tid + i * THREADS
                    if q < NQ:
                        t = q // 32
                        b = (q % 32) // 8
                        p = q % 8
                        row = b * HIDDEN + rg * 16 + p * 2
                        injp = mb(layer, hc + ".injp")
                        # inj: the injection logits are a global f32 [S, 4] (no mix partials)
                        gspecs = (
                            [
                                (injp, (s_ * NT + t) * 4 + b, 1)
                                for s_ in range(mix_ks(src))
                            ]
                            if inj is None
                            else []
                        )
                        # one batched poll: residual word + combine-gate partials
                        if const_expr(src[0] == "mb"):
                            got = poll(
                                [(src[1], t * (HC_DIM // 2) + row // 2, 1)] + gspecs
                            )
                            hw = got[0][0]
                            gp = got[1:]
                        else:
                            hw = h_words(src, t, [row // 2])[0]
                            gp = poll(gspecs)
                        if const_expr(inj is None):
                            gsum = gp[0][0].bitcast(fx.Float32)
                            for s_ in range_constexpr(1, mix_ks(src)):
                                gsum = gsum + gp[s_][0].bitcast(fx.Float32)
                        else:
                            gsum = fx.Float32(
                                bo.buffer_load(
                                    _rsrc(inj), t * 4 + b, vec_width=1, dtype=T.f32
                                )
                            )
                        gt = fx.Float32(2.0) * sigmoid(gsum * (1.0 / HC))
                        h0, h1 = bf2_f32(hw)
                        v0, v1 = block_val(p, t)
                        o0 = bf_round(h0 + v0 * gt)
                        o1 = bf_round(h1 + v1 * gt)
                        put_bf(dst, t * (HC_DIM // 2) + row // 2, o0, o1)
                        if const_expr(out_global):
                            bo.buffer_store(
                                bf16_pair(o0, o1).bitcast(fx.Int32),
                                _rsrc(h_out),
                                t * (HC_DIM // 2) + row // 2,
                            )
                        ss = o0 * o0 + o1 * o1
                        for off in (4, 2, 1):
                            ss = _xred(ss, off, lambda a, c: a + c)
                        if p == 0:
                            put(dst_ssq, (t * 4 + b) * LY.NPART + rg, ss)
                            if const_expr(out_global):
                                bo.buffer_store(
                                    ss.bitcast(fx.Int32),
                                    _rsrc(ptr(GI, LY.G_HOUT_SSQ)),
                                    (t * 4 + b) * LY.NPART + rg,
                                )

            # ---- K = 2560 activation GEMMs (+ the GDN input projection)
            def act_gemm(stage_phase, r_w, NTI, rg_of, emit):
                """Row tiles rg_of(i) (i < NTI) of a packed bf16 [*, 2560] weight times the S activation rows.
                stage_phase(h): stage K phase h of the activation into ACT [S][2560 / KPH] (+ barrier); emit(i, rg):
                outputs of tile i from the accumulator slot (tile 0). KPH = 1: tiles one after the other, next weights in
                flight during the MMAs; KPH = 2: per K half all tiles (accumulators kept), then the outputs."""
                NKC = HIDDEN // 64
                if const_expr(KPH == 1):
                    CPW = NKC // WAVES

                    def units_for(i):
                        rg = rg_of(i)
                        return [
                            unit_bf16(
                                r_w,
                                rg,
                                wave * CPW + c,
                                NKC,
                                bcol(ACT, S_ACT, (wave * CPW + c) * 32),
                            )
                            for c in range(CPW)
                        ]

                    cur = units_for(0)
                    stage_phase(0)
                    for i in range_constexpr(NTI):
                        nxt = units_for(i + 1) if i + 1 < NTI else None
                        gemm_tile(cur)
                        gpu.barrier()
                        emit(i, rg_of(i))
                        gpu.barrier()
                        cur = nxt
                else:
                    NQ = 2 * NKC // KPH  # 32-K sub-chunks per phase
                    QPW = NQ // WAVES

                    def units_for(i, h):
                        # opaque row group: the loads stay behind the previous tile's MMAs (one tile of weights in flight)
                        rg = _ordered_i32(rg_of(i))
                        return [
                            unit_bf16(
                                r_w,
                                rg,
                                0,
                                NKC,
                                bcol(ACT, S_ACT, -h * (KH // 2)),
                                subs=(h * NQ + wave * QPW + j,),
                            )
                            for j in range(QPW)
                        ]

                    accs = [zero_acc() for _ in range(NTI)]
                    for h in range_constexpr(KPH):
                        if const_expr(h > 0):
                            gpu.barrier()  # every wave is done with the previous K phase
                        cur = units_for(0, h)
                        stage_phase(h)
                        for i in range_constexpr(NTI):
                            nxt = units_for(i + 1, h) if i + 1 < NTI else None
                            accs[i] = mma_units(accs[i], cur)
                            cur = nxt
                        if const_expr(h + 1 < KPH):
                            # phase h MMAs complete before the next K phase is staged
                            for i in range_constexpr(NTI):
                                _pin(accs[i])
                    for i in range_constexpr(NTI):
                        store_acc(accs[i])
                        gpu.barrier()
                        emit(i, rg_of(i))
                        gpu.barrier()

            def stage_mb_phase(addr):
                return lambda h: stage_bf16_mb(
                    addr, KH, ACT, S_ACT, row_elems=HIDDEN, elem0=h * KH
                )

            def emit_bf_rows(mbx, row_words, valid=None):
                """emit(i, rg): rows [16 rg, 16 rg + 16) of every batch row -> bf16 pairs of mailbox [S][row_words]."""

                def emit(i, rg):
                    for p0 in range_constexpr(0, 8 * NT, THREADS):
                        q = tid + p0
                        ok = q < 8 * NT
                        if const_expr(valid is not None):
                            ok = ok & valid(i)
                        if ok:
                            t = q // 8
                            p = q % 8
                            put_bf(
                                mbx,
                                t * row_words + rg * 8 + p,
                                red_rows(0, WAVES, p * 2, t),
                                red_rows(0, WAVES, p * 2 + 1, t),
                            )

                return emit

            def stage_in_proj(layer):
                """bf16 in_proj: row tiles bid + i G of the packed [q k v | z | b | a] weight x the mixer output;
                CTAs [0, BA_TILES) also run the b / a tiles (in_proj_ba, rows QKVZ ..) after theirs, on the staged
                activation."""
                r_ip = _rsrc(ptr(layer, LY.P_IP))
                emit = emit_bf_rows(mb(layer, "ip"), LY.IP_ROWS // 2)
                act_gemm(
                    stage_mb_phase(mb(layer, "a.mixx")),
                    r_ip,
                    LY.IP_RG_MAIN // G,
                    lambda i: bid + i * G,
                    emit,
                )
                BA_TILES = (LY.IP_ROWS - GDN_QKVZ) // 16
                if bid < BA_TILES:
                    rg = LY.IP_RG_MAIN + bid
                    NKC = HIDDEN // 64
                    CPW = NKC // WAVES
                    gemm_tile(
                        [
                            unit_bf16(
                                r_ip,
                                rg,
                                wave * CPW + c,
                                NKC,
                                bcol(ACT, S_ACT, (wave * CPW + c) * 32),
                            )
                            for c in range(CPW)
                        ]
                    )
                    gpu.barrier()
                    emit(0, rg)
                    gpu.barrier()

            def conv_state_rsrc(layer, cs):
                """Descriptor of vLLM conv state slot cs (empty for a slot <= 0: a padded request)."""
                return rsrc_if(
                    ptr(layer, LY.P_CONV_STATE)
                    + fx.Int64(fx.max(cs, 0)) * (CONV_SLOT * 2),
                    cs > 0,
                    CONV_SLOT * 2,
                )

            def conv_roll(r_cs, ch, win):
                """The rolled conv window of channel ch (vLLM's): window[i] := win[i + 1] for i < K - 2 + L (the K - 1
                inputs before each draft token stay addressable from num_accepted - 1)."""
                for k_ in range_constexpr(LY.CONV_K - 2 + L):
                    bo.buffer_store(
                        fx.Float32(win[k_ + 1]).to(fx.BFloat16),
                        r_cs,
                        ch * CONV_CH + k_ * CONV_WIN,
                    )

            # ---- GDN: conv + recurrence over the T tokens
            def stage_core(layer):
                """Task (value head h, V-row split s), all R requests: conv1d over each request's L tokens from its
                conv window (vLLM: slot state_indices[r, 0], window at num_accepted - 1), bf16 b/a projections,
                l2norm, gated delta rule token by token on the register-resident state of the request (read from
                slot state_indices[r, num_accepted - 1], the state after token j -> slot state_indices[r, j]);
                og[t] = bf16(rmsnorm(o) w sigmoid(z)) with the head's CSPLIT ssq partials exchanged here (a put +
                poll between core tasks). The task's own v channels roll their conv windows here; the q / k
                channels, shared by the tasks of a k head, roll theirs in out_proj (stage_conv_qk), after every
                core task has read them."""
                is_core = bid < C_TASKS
                ip = mb(layer, "ip")
                bc = fx.min(bid, C_TASKS - 1)
                h = bc // CSPLIT
                s = bc % CSPLIT
                kh = h // (GDN_HV // (GDN_KEY_DIM // GDN_DK))
                RPT, KPT, ROWS = C_RPT, C_KPT, C_ROWS
                j = tid // RPT
                c = tid % RPT
                srow = (h * GDN_DV + s * ROWS + j) * GDN_DK + c * KPT
                msl = [_uniform(lds_ld(xi, RQ_MS + r_)) for r_ in range(R)]
                ESZ = 2 if ssm_bf16 else 4
                SSM_BYTES = GDN_HV * GDN_DV * GDN_DK * ESZ  # a slot's data
                sts = []
                for r_ in range_constexpr(R):
                    r_ssm = rsrc_if(
                        ptr(layer, LY.P_SSM_STATE)
                        + fx.Int64(fx.max(msl[r_], 0)) * (SSM_SLOT * ESZ),
                        is_core & (msl[r_] > 0),
                        SSM_BYTES,
                    )
                    if const_expr(ssm_bf16):
                        sts.append(
                            [
                                fx.Vector(
                                    bo.buffer_load(
                                        r_ssm,
                                        (srow + 4 * q) // 2,
                                        vec_width=2,
                                        dtype=T.i32,
                                    )
                                )
                                .bitcast(fx.BFloat16)
                                .to(fx.Float32)
                                for q in range(KPT // 4)
                            ]
                        )
                    else:
                        sts.append(
                            [
                                fx.Vector(
                                    bo.buffer_load(
                                        r_ssm, srow + 4 * q, vec_width=4, dtype=T.f32
                                    )
                                )
                                for q in range(KPT // 4)
                            ]
                        )
                r_cw = _rsrc(ptr(layer, LY.P_CONV_W))
                # conv channels of this task: q, k of head kh + its v rows
                NCH = 2 * GDN_DK + ROWS
                tc = fx.min(tid, NCH - 1)
                ch = (tc < GDN_DK).select(
                    kh * GDN_DK + tc,
                    (tc < 2 * GDN_DK).select(
                        GDN_KEY_DIM + kh * GDN_DK + (tc - GDN_DK),
                        2 * GDN_KEY_DIM + h * GDN_DV + s * ROWS + (tc - 2 * GDN_DK),
                    ),
                )
                cw = (
                    fx.Vector(bo.buffer_load(r_cw, ch * 2, vec_width=2, dtype=T.i32))
                    .bitcast(fx.BFloat16)
                    .to(fx.Float32)
                )
                cst = []  # per request: the K - 1 inputs before its first token, of channel ch
                r_css = []
                for r_ in range_constexpr(R):
                    r_cs = conv_state_rsrc(layer, _uniform(lds_ld(xi, RQ_CS + r_)))
                    off_ = _uniform(lds_ld(xi, RQ_OFF + r_))
                    r_css.append(r_cs)
                    cst.append(
                        [
                            fx.Float32(
                                fx.BFloat16(
                                    bo.buffer_load(
                                        r_cs,
                                        ch * CONV_CH + (off_ + k_) * CONV_WIN,
                                        vec_width=1,
                                        dtype=T.bf16,
                                    )
                                )
                            )
                            for k_ in range(LY.CONV_K - 1)
                        ]
                    )
                if is_core:
                    if tid < NCH:
                        xw = poll(
                            [
                                (ip, t * (LY.IP_ROWS // 2) + ch // 2, 1)
                                for t in range(NT)
                            ]
                        )
                        for r_ in range_constexpr(R):
                            win = list(cst[r_])
                            for j_ in range_constexpr(L):
                                xlo, xhi = bf2_f32(xw[r_ * L + j_][0])
                                win.append((ch % 2 == 0).select(xlo, xhi))
                            for j_ in range_constexpr(L):
                                t = r_ * L + j_
                                acc = cw[0] * win[j_]
                                for k_ in range_constexpr(1, LY.CONV_K):
                                    acc = acc + cw[k_] * win[j_ + k_]
                                lds_st(
                                    xs,
                                    C_Q + t * C_STRIDE + tid,
                                    bf_round(acc * sigmoid(acc)),
                                )
                            # the task's own v channels roll their window now (no other task reads them)
                            if tid >= 2 * GDN_DK:
                                conv_roll(r_css[r_], ch, win)
                    if (tid >= NCH) & (tid < NCH + ROWS):
                        zr = (
                            GDN_KEY_DIM * 2
                            + GDN_VAL_DIM
                            + h * GDN_DV
                            + s * ROWS
                            + (tid - NCH)
                        )
                        zw = poll(
                            [
                                (ip, t * (LY.IP_ROWS // 2) + zr // 2, 1)
                                for t in range(NT)
                            ]
                        )
                        for t in range_constexpr(NT):
                            zlo, zhi = bf2_f32(zw[t][0])
                            lds_st(
                                xs,
                                C_Z + t * ROWS + (tid - NCH),
                                (zr % 2 == 0).select(zlo, zhi),
                            )
                    gpu.barrier()
                    # wave w: tokens w, w + WAVES, ..: their b / a (in_proj's bf16 outputs, polled together), q/k l2
                    # norms and k.q -> LDS scalars
                    dtb = fx.Float32(
                        bo.buffer_load(
                            _rsrc(ptr(layer, LY.P_DT_BIAS)), h, vec_width=1, dtype=T.f32
                        )
                    )
                    nega = fx.Float32(
                        bo.buffer_load(
                            _rsrc(ptr(layer, LY.P_NEG_A)), h, vec_width=1, dtype=T.f32
                        )
                    )
                    TPW = (NT + WAVES - 1) // WAVES
                    toks = [wave + WAVES * k_ for k_ in range(TPW)]
                    tcs = [fx.min(t_, NT - 1) for t_ in toks]
                    tok_ok = [t_ < NT for t_ in toks]
                    bw = poll(
                        [
                            (
                                ip,
                                tcs[k_] * (LY.IP_ROWS // 2)
                                + (GDN_QKVZ + ab * GDN_HV + h) // 2,
                                1,
                                tok_ok[k_],
                            )
                            for k_ in range(TPW)
                            for ab in range(2)
                        ]
                    )
                    for k_ in range_constexpr(TPW):
                        if tok_ok[k_]:
                            t = tcs[k_]
                            pbs = []
                            for ab in range_constexpr(2):
                                lo_, hi_ = bf2_f32(bw[2 * k_ + ab][0])
                                pbs.append((h % 2 == 0).select(lo_, hi_))
                            pb, pa = pbs
                            qv = [
                                lds_ld(xs, C_Q + t * C_STRIDE + lane + 64 * i)
                                for i in range(GDN_DK // 64)
                            ]
                            kv = [
                                lds_ld(xs, C_Q + t * C_STRIDE + GDN_DK + lane + 64 * i)
                                for i in range(GDN_DK // 64)
                            ]
                            sqq = qv[0] * qv[0]
                            sqk = kv[0] * kv[0]
                            dqk = qv[0] * kv[0]
                            for i in range_constexpr(1, GDN_DK // 64):
                                sqq = sqq + qv[i] * qv[i]
                                sqk = sqk + kv[i] * kv[i]
                                dqk = dqk + qv[i] * kv[i]
                            sqq, sqk, dqk = (wave_sum(v_) for v_ in (sqq, sqk, dqk))
                            rq = _rsq(sqq + 1e-6) * (GDN_DK**-0.5)
                            rk = _rsq(sqk + 1e-6)
                            for i in range_constexpr(GDN_DK // 64):
                                lds_st(
                                    xs, C_Q + t * C_STRIDE + lane + 64 * i, qv[i] * rq
                                )
                                lds_st(
                                    xs,
                                    C_Q + t * C_STRIDE + GDN_DK + lane + 64 * i,
                                    kv[i] * rk,
                                )
                            if lane == 0:
                                # vLLM: the gating in f32 of in_proj_ba's bf16 outputs
                                xa = pa + dtb
                                sp = (xa > 20.0).select(
                                    xa,
                                    _log2(fx.Float32(1.0) + _exp(xa))
                                    * 0.6931471805599453,
                                )
                                lds_st(xs, C_SC + t * 4, sigmoid(pb))
                                lds_st(xs, C_SC + t * 4 + 1, _exp(nega * sp))
                                lds_st(xs, C_SC + t * 4 + 2, dqk * rq * rk)
                    gpu.barrier()
                    NQ4 = KPT // 4

                    def rowsum2(a_, b_):
                        for off in C_RED:
                            a_ = _xred(a_, off, lambda x_, y_: x_ + y_)
                            b_ = _xred(b_, off, lambda x_, y_: x_ + y_)
                        return a_, b_

                    # gated delta rule, token by token: o_t = decay (S q) + vnew (k . q) needs only S of the previous
                    # step, so the two row reductions of a token run side by side; the R requests' chains are
                    # independent and run interleaved (step j of every request, then step j + 1)
                    svs = [
                        [sts[r_][q][e] for q in range(NQ4) for e in range(4)]
                        for r_ in range(R)
                    ]

                    def store_state(r_, j_, sv):
                        """State slot state_indices[r_, j_] := the state after token j_ (none for a slot <= 0)."""
                        dst = _uniform(lds_ld(xi, RQ_DST + r_ * L + j_))
                        r_dst = rsrc_if(
                            ptr(layer, LY.P_SSM_STATE)
                            + fx.Int64(fx.max(dst, 0)) * (SSM_SLOT * ESZ),
                            dst > 0,
                            SSM_BYTES,
                        )
                        for q in range_constexpr(NQ4):
                            st4 = fx.Vector.from_elements(
                                sv[4 * q : 4 * q + 4], fx.Float32
                            )
                            if const_expr(ssm_bf16):
                                bo.buffer_store(
                                    st4.to(fx.BFloat16).bitcast(fx.Int32),
                                    r_dst,
                                    (srow + 4 * q) // 2,
                                )
                            else:
                                bo.buffer_store(st4, r_dst, srow + 4 * q)

                    # NT <= 4: the per-token state stores are issued after the og / ssq puts (they would otherwise
                    # sit in the memory queue ahead of them); the states stay in registers until then
                    DEFER_ST = NT <= 4
                    pend = []
                    own_o = c == 0
                    # lanes c != 0 store their (unused) o here, no branch
                    o_junk = C_BA + tid
                    for j_ in range_constexpr(L):
                        for r_ in range_constexpr(R):
                            t = r_ * L + j_
                            sv = svs[r_]
                            qq = [
                                fx.Vector(
                                    fx.ptr_load(
                                        xs + (C_Q + t * C_STRIDE + c * KPT + 4 * q),
                                        result_type=v4f,
                                    )
                                )
                                for q in range(NQ4)
                            ]
                            kk = [
                                fx.Vector(
                                    fx.ptr_load(
                                        xs
                                        + (
                                            C_Q
                                            + t * C_STRIDE
                                            + GDN_DK
                                            + c * KPT
                                            + 4 * q
                                        ),
                                        result_type=v4f,
                                    )
                                )
                                for q in range(NQ4)
                            ]
                            vj = lds_ld(xs, C_Q + t * C_STRIDE + 2 * GDN_DK + j)
                            beta = lds_ld(xs, C_SC + t * 4)
                            decay = lds_ld(xs, C_SC + t * 4 + 1)
                            kq = lds_ld(xs, C_SC + t * 4 + 2)
                            kf = [kk[q][e] for q in range(NQ4) for e in range(4)]
                            qf = [qq[q][e] for q in range(NQ4) for e in range(4)]
                            sk = sv[0] * kf[0]
                            sq_ = sv[0] * qf[0]
                            for e in range_constexpr(1, KPT):
                                sk = sk + sv[e] * kf[e]
                                sq_ = sq_ + sv[e] * qf[e]
                            sk, sq_ = rowsum2(sk, sq_)
                            vnew = (vj - decay * sk) * beta
                            o = decay * sq_ + vnew * kq
                            sv = [sv[e] * decay + kf[e] * vnew for e in range(KPT)]
                            svs[r_] = sv
                            if const_expr(DEFER_ST):
                                pend.append((r_, j_, sv))
                            else:
                                store_state(r_, j_, sv)
                            lds_st(xs, own_o.select(C_O + t * ROWS + j, o_junk), o)
                    gpu.barrier()
                    # outputs: per-(row, task) sum of squares of o (rounded to bf16 like vLLM's recurrent output);
                    # then, with the head's split partials, og = bf16(o rstd w sigmoid(z)) (vLLM's RMSNormGated,
                    # norm before the sigmoid gate)
                    for t0 in range_constexpr(0, NT, WAVES):
                        if wave + t0 < NT:
                            t = wave + t0
                            ov = (lane < ROWS).select(
                                bf_round(
                                    lds_ld(xs, C_O + t * ROWS + fx.min(lane, ROWS - 1))
                                ),
                                fx.Float32(0.0),
                            )
                            ss = wave_sum(ov * ov)
                            if lane == 0:
                                put(mb(layer, "ssq"), t * C_TASKS + bc, ss)
                    nwl = fx.Float32(
                        bo.buffer_load(
                            _rsrc(ptr(layer, LY.P_NORM_W)),
                            s * ROWS + fx.min(lane, ROWS - 1),
                            vec_width=1,
                            dtype=T.f32,
                        )
                    )
                    sqs = poll(
                        [
                            (
                                mb(layer, "ssq"),
                                tcs[k_] * C_TASKS + h * CSPLIT + p,
                                1,
                                tok_ok[k_],
                            )
                            for k_ in range(TPW)
                            for p in range(CSPLIT)
                        ]
                    )
                    for k_ in range_constexpr(TPW):
                        if tok_ok[k_]:
                            t = tcs[k_]
                            sq = sqs[k_ * CSPLIT : (k_ + 1) * CSPLIT]
                            tot = sq[0][0].bitcast(fx.Float32)
                            for p in range_constexpr(1, CSPLIT):
                                tot = tot + sq[p][0].bitcast(fx.Float32)
                            rs = _rsq(tot * (1.0 / GDN_DV) + EPS)
                            jl = fx.min(lane, ROWS - 1)
                            on = bf_round(lds_ld(xs, C_O + t * ROWS + jl)) * rs * nwl
                            og = bf_round(on * sigmoid(lds_ld(xs, C_Z + t * ROWS + jl)))
                            og = (lane < ROWS).select(og, fx.Float32(0.0))
                            nb_ = _xshfl(og, 1)
                            if (lane < ROWS) & (lane % 2 == 0):
                                put_bf(
                                    mb(layer, "og"),
                                    t * (GDN_VAL_DIM // 2)
                                    + (h * GDN_DV + s * ROWS + lane) // 2,
                                    og,
                                    nb_,
                                )
                    for k_ in range_constexpr(len(pend)):
                        store_state(*pend[k_])
                    gpu.barrier()

            def stage_conv_qk(layer, task, ntask):
                """The q / k channels' conv windows (shared by the HV / HK x CSPLIT core tasks of a k head) roll after
                every core task has read them: task `task` of `ntask` (the caller has polled the core's
                outputs) takes 2 KEY_DIM / ntask channels of every request."""
                CPT_ = 2 * GDN_KEY_DIM // ntask
                assert CPT_ * ntask == 2 * GDN_KEY_DIM and CPT_ <= 64
                # wave w: requests w, w + WAVES, .. (a slot descriptor is wave-uniform), lane: channel
                for r0 in range_constexpr(0, R, WAVES):
                    r_ = fx.min(wave + r0, R - 1)
                    if (wave + r0 < R) & (lane < CPT_):
                        ch = task * CPT_ + lane
                        cs = _uniform(lds_ld(xi, RQ_CS + r_))
                        off_ = _uniform(lds_ld(xi, RQ_OFF + r_))
                        r_cs = conv_state_rsrc(layer, cs)
                        win = [
                            fx.Float32(
                                fx.BFloat16(
                                    bo.buffer_load(
                                        r_cs,
                                        ch * CONV_CH + (off_ + k_) * CONV_WIN,
                                        vec_width=1,
                                        dtype=T.bf16,
                                    )
                                )
                            )
                            for k_ in range(LY.CONV_K - 1)
                        ]
                        xw = poll(
                            [
                                (
                                    mb(layer, "ip"),
                                    (r_ * L + j_) * (LY.IP_ROWS // 2) + ch // 2,
                                    1,
                                )
                                for j_ in range(L)
                            ]
                        )
                        for j_ in range_constexpr(L):
                            xlo, xhi = bf2_f32(xw[j_][0])
                            win.append((ch % 2 == 0).select(xlo, xhi))
                        conv_roll(r_cs, ch, win)

            # ---- norm + out_proj + combine
            def stage_og_ext(attn, gate, n_elems, elem0=0):
                """A QSA layer's gated attention output bf16(attn * bf16(sigmoid(gate))) (vLLM's bf16 [S, 4096]
                tensors), elements [elem0, elem0 + n_elems) of every row -> the og LDS rows."""
                nq = n_elems // 4
                tot = NT * nq
                r_a, r_g = _rsrc(attn), _rsrc(gate)
                for i in range_constexpr((tot + THREADS - 1) // THREADS):
                    q = tid + i * THREADS
                    if q < tot:
                        e = (q // nq) * (GDN_VAL_DIM // 2) + elem0 // 2 + (q % nq) * 2
                        av, gv = (
                            fx.Vector(bo.buffer_load(r, e, vec_width=2, dtype=T.i32))
                            .bitcast(fx.BFloat16)
                            .to(fx.Float32)
                            for r in (r_a, r_g)
                        )
                        o = [av[k] * bf_round(sigmoid(gv[k])) for k in range(4)]
                        w = ACT + (q // nq) * S_OG + (q % nq) * 2
                        lds_st(xs, w, bf16_pair(o[0], o[1]))
                        lds_st(xs, w + 1, bf16_pair(o[2], o[3]))
                gpu.barrier()

            def stage_out_proj(layer, src, ext=None, kind="gdn"):
                """bf16 out_proj (GDN) / o_proj (QSA) + combine: row tile rg of the packed [HIDDEN, K] weight times the
                og rows (staged in OP_KS K parts), then the HC combine into the residual streams. GDN: the q / k conv
                windows roll here (stage_conv_qk), once the og rows (every core task's output) have landed. ext: a
                QSA layer, (attention output, gate, injection logits) of vLLM instead of the og / mix mailboxes."""

                def stage_og(elem0=0):
                    if const_expr(ext is not None):
                        stage_og_ext(ext[0], ext[1], KP, elem0)
                    else:
                        stage_bf16_mb(
                            mb(layer, "og"),
                            KP,
                            ACT,
                            S_OG,
                            batch=OG_BATCH,
                            row_elems=KO,
                            elem0=elem0,
                        )

                optask = placed(LY.op_base(NT, kind))
                is_op = optask < LY.OUT_RG
                rg = fx.min(optask, LY.OUT_RG - 1)
                KO = GDN_VAL_DIM
                r_w = rsrc_if(ptr(layer, LY.P_OUT), is_op, HIDDEN * KO * 2)
                NKC = KO // 64  # 64-K chunks of a row tile
                NKH = NKC // OP_KS  # chunks per staged K part
                CPW = NKH // WAVES
                KP = KO // OP_KS

                def part_units(hh):
                    # part hh + 1 loads stay behind part hh's MMAs
                    rg_p = rg if hh == 0 else _ordered_i32(rg)
                    return [
                        unit_bf16(
                            r_w,
                            rg_p,
                            hh * NKH + wave * CPW + c,
                            NKC,
                            bcol(ACT, S_OG, (wave * CPW + c) * 32),
                        )
                        for c in range(CPW)
                    ]

                units0 = part_units(0)
                if is_op:
                    stage_og()
                    # K part hh + 1: weights issued before the MMA of part hh (the og polls of part hh are done)
                    nxt = part_units(1) if OP_KS > 1 else None
                    acc = mma_units(zero_acc(), units0)
                    for hh in range_constexpr(1, OP_KS):
                        cur = nxt
                        nxt = part_units(hh + 1) if hh + 1 < OP_KS else None
                        _pin(acc)  # part hh - 1 MMAs complete before part hh is staged
                        gpu.barrier()
                        stage_og(hh * KP)
                        acc = mma_units(acc, cur)
                    store_acc(acc)
                    gpu.barrier()
                    for p0 in range_constexpr(0, 16 * NT, THREADS):
                        q = tid + p0
                        if q < 16 * NT:
                            lds_st(xs, OUTS + q, red_rows(0, WAVES, q % 16, q // 16))
                    gpu.barrier()
                    combine_rows(
                        layer,
                        "a",
                        src,
                        rg,
                        lambda p, t: (
                            lds_ld(xs, OUTS + t * 16 + 2 * p),
                            lds_ld(xs, OUTS + t * 16 + 2 * p + 1),
                        ),
                        mb(layer, "h1"),
                        mb(layer, "h1ssq"),
                        inj=None if ext is None else ext[2],
                    )
                    gpu.barrier()
                    if const_expr(ext is None and kind == "gdn"):
                        stage_conv_qk(layer, rg, LY.OUT_RG)

            def stage_combine_ext(layer, src, blk, inj):
                """A QSA layer's attention combine: h1 = combine(src, blk, inj) with vLLM's attention output blk
                (bf16 [S, HIDDEN]) and its attention mix's injection logits inj (f32 [S, 4]); row tile rg on
                out_proj's CTAs."""
                optask = placed(LY.op_base(NT))
                if optask < LY.OUT_RG:
                    rg = optask
                    r_blk = _rsrc(blk)

                    def block_val(p, t):
                        return bf2_f32(
                            fx.Int32(
                                bo.buffer_load(
                                    r_blk,
                                    t * (HIDDEN // 2) + rg * 8 + p,
                                    vec_width=1,
                                    dtype=T.i32,
                                )
                            )
                        )

                    combine_rows(
                        layer,
                        "a",
                        src,
                        rg,
                        block_val,
                        mb(layer, "h1"),
                        mb(layer, "h1ssq"),
                        inj=inj,
                    )
                gpu.barrier()

            # ---- MoE
            def stage_router(layer, base):
                rtask = placed(base)
                if rtask < LY.ROUTER_RG:
                    logit = mb(layer, "logit")

                    def emit(i, rg):
                        for p0 in range_constexpr(0, 16 * NT, THREADS):
                            q = tid + p0
                            if q < 16 * NT:
                                put(
                                    logit,
                                    (q // 16) * LY.ROUTER_ROWS + rg * 16 + q % 16,
                                    red_rows(0, WAVES, q % 16, q // 16),
                                )

                    act_gemm(
                        stage_mb_phase(mb(layer, "m.mixx")),
                        _rsrc(ptr(layer, LY.P_ROUTER)),
                        1,
                        lambda i: rtask,
                        emit,
                    )

            def sort_desc(ks, ids, pairs):
                """Compare-exchange (key, id) lists per lane over pairs (a, b), a receiving the larger: keys
                descending (unsigned), ties lower id first."""
                for a_, b_ in pairs:
                    first = (fx.Uint32(ks[a_]) > fx.Uint32(ks[b_])) | (
                        (ks[a_] == ks[b_]) & (ids[a_] < ids[b_])
                    )
                    ka, kb2, ia, ib = ks[a_], ks[b_], ids[a_], ids[b_]
                    ks[a_], ks[b_] = first.select(ka, kb2), first.select(kb2, ka)
                    ids[a_], ids[b_] = first.select(ia, ib), first.select(ib, ia)
                return ks, ids

            def half_umax(v):
                """Unsigned max over the 32 lanes of a half wave."""

                def umax(a, b):
                    return (fx.Uint32(a) > fx.Uint32(b)).select(a, b)

                for off in (16, 8, 4, 2, 1):
                    v = _xred(v, off, umax)
                return v

            def topk_row(logit, t, width, ok=None):
                """Top-k of row t's router logits (softmax renormalized) + shared gate -> LDS on a wave (width 64)
                or a half wave (width 32, rows with a false ok are skipped): each lane sorts its 512 / width logits,
                then every round takes the lanes' maximum head."""
                NI = N_EXPERTS // width
                ll = lane if width == 64 else lane % 32
                extra = () if ok is None else (ok,)
                got = poll(
                    [
                        (logit, t * LY.ROUTER_ROWS + ll + width * i, 1) + extra
                        for i in range(NI)
                    ]
                    + [(logit, t * LY.ROUTER_ROWS + N_EXPERTS, 1) + extra]
                )
                ks = []
                for i in range_constexpr(NI):
                    # vLLM's router: the gate GEMM's bf16 logits (the same top-k on near-ties)
                    kb = bf_round(got[i][0].bitcast(fx.Float32)).bitcast(fx.Int32)
                    ks.append((kb >= 0).select(kb ^ fx.Int32(-(2**31)), ~kb))
                ids = [ll + width * i for i in range(NI)]
                if const_expr(width == 64):
                    ks, ids = sort_desc(
                        ks, ids, _MERGE_SORT_8 if NI == 8 else _bitonic_pairs(NI)
                    )
                    lane_max = _wave_umax
                else:
                    ks, ids = sort_desc(ks, ids, _bitonic_pairs(NI))
                    lane_max = half_umax
                ks = ks + [fx.Int32(0)]
                ids = ids + [fx.Int32(N_EXPERTS)]
                sel_k, sel_i = [], []
                for r in range_constexpr(TOPK):
                    m = lane_max(ks[0])
                    winner = lane_max(
                        (ks[0] == m).select((N_EXPERTS - 1) - ids[0], fx.Int32(0))
                    )
                    expert = (N_EXPERTS - 1) - winner
                    hit = (ks[0] == m) & (ids[0] == expert)
                    ks = [hit.select(ks[i + 1], ks[i]) for i in range(NI)] + [ks[NI]]
                    ids = [hit.select(ids[i + 1], ids[i]) for i in range(NI)] + [
                        ids[NI]
                    ]
                    sel_k.append(m)
                    sel_i.append(expert)
                lg = [
                    (sel_k[r] < 0)
                    .select(sel_k[r] ^ fx.Int32(-(2**31)), ~sel_k[r])
                    .bitcast(fx.Float32)
                    for r in range(TOPK)
                ]
                ws = [_exp(lg[r] - lg[0]) for r in range(TOPK)]
                tot = ws[0]
                for r in range_constexpr(1, TOPK):
                    tot = tot + ws[r]
                inv = _rcp(tot)
                write = ll == 0
                if const_expr(ok is not None):
                    write = ok & write
                if write:
                    for r in range_constexpr(TOPK):
                        lds_st(xi, TOPI + t * 16 + r, fx.Int32(sel_i[r]))
                        lds_st(xs, TOPW + t * 16 + r, ws[r] * inv)
                        lds_st(xi, FLAG + sel_i[r], fx.Int32(1))
                    lds_st(
                        xs, SHG + t, sigmoid(bf_round(got[NI][0].bitcast(fx.Float32)))
                    )

            def route(layer):
                """Every CTA: per-row top-k, union of the selected experts (sorted by id) + shared expert as slots."""
                logit = mb(layer, "logit")
                lds_st(xi, FLAG + tid, fx.Int32(0))
                gpu.barrier()
                if const_expr(NT <= WAVES):
                    if wave < NT:
                        topk_row(logit, wave, 64)
                else:  # two rows per wave (half waves), S / 16 rounds
                    for t0 in range_constexpr(0, NT, 2 * WAVES):
                        t = t0 + 2 * wave + lane // 32
                        topk_row(logit, fx.min(t, NT - 1), 32, t < NT)
                gpu.barrier()
                f = lds_ld(xi, FLAG + tid)
                incl = fx.coop.warp_inclusive_scan(f, fx.ReductionOp.ADD, width=64)
                wtot = fx.Int32(rocdl.readlane(T.i32, fx.Int32(incl), fx.Int32(63)))
                if lane == 63:
                    lds_st(xi, WTOT + wave, wtot)
                gpu.barrier()
                before = fx.Int32(0)
                total = fx.Int32(0)
                for w in range_constexpr(WAVES):
                    wc = lds_ld(xi, WTOT + w)
                    before = before + (wave > w).select(wc, fx.Int32(0))
                    total = total + wc
                slot = before + incl - f
                gpu.barrier()  # FLAG (aliasing SLOT_OF) fully read
                if f != 0:
                    lds_st(xi, SLOT_E + slot, tid)
                    lds_st(xi, SLOT_OF + tid, slot)
                if tid == 0:
                    lds_st(xi, SLOT_E + total, fx.Int32(LY.SHARED_EXPERT))
                    lds_st(xi, NSV, total + 1)
                gpu.barrier()

            def n_slots():
                return _uniform(lds_ld(xi, NSV))

            def pair_rank(t, sl, e, ns):
                """Rank of expert e (slot sl) in row t's top-k (TOPK: the shared slot; -1: not routed)."""
                rk = (sl == ns - 1).select(fx.Int32(TOPK), fx.Int32(-1))
                for r in range_constexpr(TOPK):
                    rk = (lds_ld(xi, TOPI + t * 16 + r) == e).select(fx.Int32(r), rk)
                return rk

            def pair_weight(t, rk):
                w = lds_ld(xs, SHG + t)
                for r in range_constexpr(TOPK):
                    w = (rk == r).select(lds_ld(xs, TOPW + t * 16 + r), w)
                return w

            def put4(base_addr, i, vals):
                """Tagged pairs i .. i + 3 := vals (two 16-byte stores)."""
                for h_ in range_constexpr(2):
                    bo.buffer_store(
                        fx.Vector.from_elements(
                            [
                                vals[2 * h_].bitcast(fx.Int32),
                                tag,
                                vals[2 * h_ + 1].bitcast(fx.Int32),
                                tag,
                            ],
                            fx.Int32,
                        ),
                        _rsrc(base_addr),
                        (i + 2 * h_) * 2,
                        cache_modifier=CM_DEV,
                    )

            def wave_mma(unit_fn, n_units, piece, acc_of=None, nacc=1):
                """One wave's accumulator(s) over units 0 .. n_units - 1 (unit u -> accumulator acc_of(u)), issued in
                pieces (piece k + 1's weights in flight during piece k's MMAs)."""
                accs = [zero_acc() for _ in range(nacc)]
                starts = list(range(0, n_units, piece))
                cur = [unit_fn(u) for u in range(0, min(piece, n_units))]
                for i_, s0 in enumerate(starts):
                    nxt = None
                    if i_ + 1 < len(starts):
                        nxt = [
                            unit_fn(u)
                            for u in range(
                                starts[i_ + 1], min(starts[i_ + 1] + piece, n_units)
                            )
                        ]
                    for a_ in range_constexpr(nacc):
                        mine = [
                            cur[k_]
                            for k_ in range(len(cur))
                            if (acc_of(s0 + k_) if acc_of else 0) == a_
                        ]
                        if const_expr(len(mine) > 0):
                            accs[a_] = mma_units(accs[a_], mine)
                    pins = []
                    for a_ in range_constexpr(nacc):
                        pins += list(accs[a_])
                    # piece k's operands are consumed before piece k + 1's LDS reads
                    _pin(pins, mem=True)
                    for a_ in range_constexpr(nacc):
                        accs[a_] = pins[a_ * len(accs[a_]) : (a_ + 1) * len(accs[a_])]
                    cur = nxt
                return accs[0] if nacc == 1 else accs

            def stage_gate_up(layer):
                """Wave-level tasks over all CTAs, all S rows as MFMA columns, no barriers in the task loop; only the
                routed (row, expert) pairs p = t * NPAIR + rank are published: mid[p][512] = silu(g) * u (bf16, the up
                rows of a tile are lane ^ 32). An MXFP4 slot (routed experts of the MXFP4 build, vLLM's AITER layout
                read in place) has a task per 16-row gate/up tile; a bf16 slot (the shared expert; every slot of the
                BF16 build) GU_KQ tasks per tile, one per K part (the bytes of an MXFP4 task): parts 1.. publish f32
                gate/up partials, part 0 adds them."""
                assert KPG == 1
                # x2 lands before the router logits
                stage_bf16_mb(mb(layer, "m.mixx"), HIDDEN, GU_ACT, S_GU)
                route(layer)
                gu = ptr(layer, LY.P_GU)
                gus = ptr(layer, LY.P_GU_S)
                shg = ptr(layer, LY.P_SH_GU)
                mid = mb(layer, "mid")
                gupart = mb(layer, "gupart")
                ns = n_slots()
                TPS = LY.GU_PAIRS  # tiles per slot
                KQ = LY.GU_KQ
                if const_expr(MOE_FMT == "bf16"):
                    nq_slots = ns  # bf16 slots: every slot
                else:
                    nq_slots = ns - 1  # the MXFP4 slots: all but the shared one (last)
                n_mx = 0 if MOE_FMT == "bf16" else nq_slots * TPS  # MXFP4 tasks first
                ntask = n_mx + (ns - nq_slots if MOE_FMT != "bf16" else ns) * TPS * KQ
                gw = bid * WAVES + wave
                NWV = G * WAVES
                nloop = _uniform((ntask - gw + NWV - 1) // NWV)
                NKC = HIDDEN // 64  # 64-K bf16 chunks
                NKQ = NKC // KQ  # of a K part
                KTP = HIDDEN // 128  # 128-K MXFP4 chunks
                PS = LY.MOE_PAIR * NT * 2 * MOE_INTER  # partial pairs of a K part

                def publish(accg, accu, sl, e, tile):
                    for ct in range_constexpr(NCT):
                        t = lane % 16 + 16 * ct
                        tc = fx.min(t, NT - 1)
                        rk = pair_rank(tc, sl, e, ns)
                        ok = (t < NT) & (rk >= 0)
                        # this lane's 4 rows of the gate tile (and of the up tile)
                        rows = 4 * (lane // 16)
                        hv = []
                        for i in range_constexpr(4):
                            g = accg[ct * 4 + i]
                            hv.append(g * sigmoid(g) * accu[ct * 4 + i])
                        if ok:
                            base = (
                                (tc * NPAIR + rk) * MOE_INTER + tile * 16 + rows
                            ) // 2
                            put_bf(mid, base, hv[0], hv[1])
                            put_bf(mid, base + 1, hv[2], hv[3])

                def gu_bf16(base, sl, e, tile, kq):
                    """K part kq of the gate tile `tile` and the up tile `tile + GU_PAIRS` of a bf16 slot."""
                    r_g = _rsrc(base)
                    accg, accu = wave_mma(
                        lambda u: unit_bf16(
                            r_g,
                            tile + (0 if u < NKQ else LY.GU_PAIRS),
                            kq * NKQ + u % NKQ,
                            NKC,
                            bcol(GU_ACT, S_GU, (kq * NKQ + u % NKQ) * 32),
                        ),
                        2 * NKQ,
                        BF_PIECE,
                        acc_of=lambda u: 0 if u < NKQ else 1,
                        nacc=2,
                    )
                    rows = 4 * (lane // 16)
                    if kq > 0:
                        for ct in range_constexpr(NCT):
                            t = lane % 16 + 16 * ct
                            tc = fx.min(t, NT - 1)
                            rk = pair_rank(tc, sl, e, ns)
                            if (t < NT) & (rk >= 0):
                                pidx = (
                                    (kq - 1) * PS
                                    + (tc * NPAIR + rk) * (2 * MOE_INTER)
                                    + tile * 16
                                    + rows
                                )
                                put4(gupart, pidx, accg[ct * 4 : ct * 4 + 4])
                                put4(
                                    gupart, pidx + MOE_INTER, accu[ct * 4 : ct * 4 + 4]
                                )
                    else:
                        tot_g, tot_u = list(accg), list(accu)
                        for ct in range_constexpr(NCT):
                            t = lane % 16 + 16 * ct
                            tc = fx.min(t, NT - 1)
                            rk = pair_rank(tc, sl, e, ns)
                            ok = (t < NT) & (rk >= 0)
                            pb = (
                                (tc * NPAIR + fx.max(rk, fx.Int32(0))) * (2 * MOE_INTER)
                                + tile * 16
                                + rows
                            )
                            got = poll(
                                [
                                    (
                                        gupart,
                                        q_ * PS + pb + gu_ * MOE_INTER + 2 * hf,
                                        2,
                                        ok,
                                    )
                                    for q_ in range(KQ - 1)
                                    for gu_ in range(2)
                                    for hf in range(2)
                                ]
                            )
                            for q_ in range_constexpr(KQ - 1):
                                for i in range_constexpr(4):
                                    tot_g[ct * 4 + i] = tot_g[ct * 4 + i] + got[
                                        q_ * 4 + i // 2
                                    ][i % 2].bitcast(fx.Float32)
                                    tot_u[ct * 4 + i] = tot_u[ct * 4 + i] + got[
                                        q_ * 4 + 2 + i // 2
                                    ][i % 2].bitcast(fx.Float32)
                        publish(tot_g, tot_u, sl, e, tile)

                def gu_mxfp4(sl, e, tile):
                    # units [0, KTP): gate tile `tile`; [KTP, 2 KTP): up tile `tile + UP_TILE0`
                    r_g = _rsrc(gu + fx.Int64(e) * LY.GU_BYTES)
                    r_s = _rsrc(gus + fx.Int64(e) * LY.GU_SBYTES)
                    accg, accu = wave_mma(
                        lambda u: unit_mxfp4a(
                            r_g,
                            r_s,
                            tile + (0 if u < KTP else LY.UP_TILE0),
                            u % KTP,
                            HIDDEN,
                            bcolq(GU_ACT, S_GU, (u % KTP) * 64),
                        ),
                        2 * KTP,
                        MX_PIECE_GU,
                        acc_of=lambda u: 0 if u < KTP else 1,
                        nacc=2,
                    )
                    publish(accg, accu, sl, e, tile)

                def bf16_task(q):
                    """bf16 task q: (slot, tile, K part); the K parts of a tile are tasks q .. q + KQ - 1 (part 0 last
                    of them, so its siblings were issued first)."""
                    kq = KQ - 1 - q % KQ
                    tile = (q // KQ) % TPS
                    if const_expr(MOE_FMT == "bf16"):
                        sl = q // (KQ * TPS)
                    else:
                        sl = ns - 1
                    e = _uniform(lds_ld(xi, SLOT_E + sl))
                    base = (e == LY.SHARED_EXPERT).select(
                        shg, gu + fx.Int64(fx.min(e, N_EXPERTS - 1)) * LY.GU_BYTES_BF16
                    )
                    gu_bf16(base, sl, e, tile, kq)

                for it, _c in range(fx.Int32(0), nloop, 1, init=[fx.Int32(0)]):
                    it = fx.Int32(it)
                    task = gw + it * NWV
                    if const_expr(MOE_FMT == "bf16"):
                        bf16_task(task)
                    else:
                        if task < n_mx:
                            sl = task // TPS
                            gu_mxfp4(sl, _uniform(lds_ld(xi, SLOT_E + sl)), task % TPS)
                        else:
                            bf16_task(task - n_mx)
                    _ = yield [fx.Int32(0)]
                gpu.barrier()

            def stage_down(layer, h1_src, out_global):
                """Expert-group split down projection: CTA block of group g stages mid of its slots (routed pairs; zero
                for unrouted rows) once and loops over its output row groups; partials dpart[g][t][HIDDEN]; then CTA
                rg < DN_RG sums the groups, applies the combine and publishes h2 (+ sum-of-squares partials). A group
                holds SG slots; with MXFP4 routed experts the bf16 shared expert (the last slot) is a group of its
                own."""
                KT = MOE_INTER // 128  # 128-K MXFP4 chunks per slot
                NKCD = MOE_INTER // 64  # 64-K bf16 chunks per slot
                dn = ptr(layer, LY.P_DN)
                dns = ptr(layer, LY.P_DN_S)
                shd = ptr(layer, LY.P_SH_DN)
                mid = mb(layer, "mid")
                dpart = mb(layer, "dpart")
                ns = n_slots()
                SPLIT_SH = MOE_FMT != "bf16"
                nsr = ns - 1 if SPLIT_SH else ns  # slots of the SG-slot groups
                ngr = (nsr + SG - 1) // SG
                ng = ngr + 1 if SPLIT_SH else ngr
                cpg = G // ng  # CTAs per group
                g = bid // cpg
                jj = bid % cpg
                live_g = g < ng
                gc = fx.min(g, ng - 1)

                def slot_of(sj):
                    """(slot, valid) of slot sj of this CTA's group."""
                    if const_expr(not SPLIT_SH):
                        sl_ = gc * SG + sj
                        return sl_, sl_ < ns
                    if const_expr(sj == 0):
                        sh_g = gc == ngr
                        return sh_g.select(ns - 1, gc * SG), sh_g | (gc * SG < nsr)
                    return gc * SG + sj, (gc != ngr) & (gc * SG + sj < nsr)

                # pair rank / route weight of (group slot sj, row t); zero-filled mid tile
                for q0 in range_constexpr(0, SG * NT, THREADS):
                    q = tid + q0
                    if q < SG * NT:
                        sj = q // NT
                        t = q % NT
                        rk = fx.Int32(-1)
                        for sj_ in range_constexpr(SG):
                            sl_, ok_ = slot_of(sj_)
                            slc = fx.min(sl_, ns - 1)
                            rk_ = pair_rank(t, slc, lds_ld(xi, SLOT_E + slc), ns)
                            rk = (sj == sj_).select(ok_.select(rk_, fx.Int32(-1)), rk)
                        lds_st(xi, RNK + q, rk)
                        lds_st(
                            xs,
                            SWG + q,
                            (rk >= 0).select(pair_weight(t, rk), fx.Float32(0.0)),
                        )
                NZ = NT * S_MID
                for z0 in range_constexpr(0, NZ, THREADS):
                    if tid + z0 < NZ:
                        lds_st(xi, MID + tid + z0, fx.Int32(0))
                gpu.barrier()
                # routed (slot, row) pairs of the group, compacted -> PLIST (wave 0)
                PLIST = MOE_OUTS  # [SG * S] (dead until the combine)
                if wave == 0:
                    cnt = fx.Int32(0)
                    for q0 in range_constexpr(0, SG * NT, 64):
                        q = lane + q0
                        f = (
                            (q < SG * NT)
                            & (lds_ld(xi, RNK + fx.min(q, SG * NT - 1)) >= 0)
                        ).select(fx.Int32(1), fx.Int32(0))
                        incl = fx.coop.warp_inclusive_scan(
                            f, fx.ReductionOp.ADD, width=64
                        )
                        if f != 0:
                            lds_st(xi, PLIST + cnt + incl - 1, q)
                        cnt = cnt + fx.Int32(
                            rocdl.readlane(T.i32, fx.Int32(incl), fx.Int32(63))
                        )
                    if lane == 0:
                        lds_st(xi, NSV + 1, cnt)
                gpu.barrier()
                npr = _uniform(lds_ld(xi, NSV + 1))
                if live_g:
                    # stage the routed rows' mid of the group's slots: LDS [S][SG * 512] (zero elsewhere)
                    NQP = MOE_INTER // 4  # 16-byte output quads per pair
                    IB = 4  # items per thread per poll round
                    nit = npr * NQP
                    nround = (nit + THREADS * IB - 1) // (THREADS * IB)
                    for it, _c in range(fx.Int32(0), nround, 1, init=[fx.Int32(0)]):
                        it = fx.Int32(it)
                        items = []
                        for k_ in range_constexpr(IB):
                            i = (it * IB + k_) * THREADS + tid
                            ok = i < nit
                            ic = fx.min(i, nit - 1)
                            pq = lds_ld(xi, PLIST + ic // NQP)
                            kq = ic % NQP
                            sj = pq // NT
                            t = pq % NT
                            rk = fx.max(lds_ld(xi, RNK + pq), fx.Int32(0))
                            items.append((ok, t, sj, kq, rk))
                        hw = poll(
                            [
                                (
                                    mid,
                                    ((t * NPAIR + rk) * MOE_INTER + 4 * kq) // 2,
                                    2,
                                    ok,
                                )
                                for ok, t, sj, kq, rk in items
                            ]
                        )
                        for n_ in range_constexpr(len(items)):
                            ok, t, sj, kq, rk = items[n_]
                            if ok:
                                o = MID + t * S_MID + sj * (MOE_INTER // 2) + kq * 2
                                lds_st(xi, o, hw[n_][0])
                                lds_st(xi, o + 1, hw[n_][1])
                        _ = yield [fx.Int32(0)]
                gpu.barrier()
                # wave-level row-group tasks: wave w of CTA jj takes rg = jj * 8 + w + k * cpg * 8 (all of the group's K)
                jw = jj * WAVES + wave
                nrg = live_g.select(
                    (LY.DN_RG - jw + cpg * WAVES - 1) // (cpg * WAVES), fx.Int32(0)
                )
                nrg = _uniform(nrg)
                slots = []
                for sj in range_constexpr(SG):
                    sl_, ok_ = slot_of(sj)
                    slc = fx.min(sl_, ns - 1)
                    slots.append((_uniform(lds_ld(xi, SLOT_E + slc)), ok_))

                def coef_of(sj):
                    return lambda ct, sj=sj: lds_ld(xs, SWG + sj * NT + tcol(ct))

                def put_part(acc, rg):
                    for ct in range_constexpr(NCT):
                        t = lane % 16 + 16 * ct
                        if t < NT:
                            put4(
                                dpart,
                                (gc * NT + t) * HIDDEN + rg * 16 + 4 * (lane // 16),
                                acc[ct * 4 : ct * 4 + 4],
                            )

                def dn_bf16(rds, nsl, rg):
                    """bf16 down of the group's first nsl slots (descriptors rds) for row tile rg."""
                    acc = wave_mma(
                        lambda u: unit_bf16(
                            rds[u // NKCD],
                            rg,
                            u % NKCD,
                            NKCD,
                            bcol(
                                MID,
                                S_MID,
                                (u // NKCD) * (MOE_INTER // 2) + (u % NKCD) * 32,
                            ),
                            coef=coef_of(u // NKCD),
                        ),
                        nsl * NKCD,
                        BF_PIECE,
                    )
                    put_part(acc, rg)

                def dn_mxfp4(rg):
                    rds = [
                        (
                            rsrc_if(dn + fx.Int64(e) * LY.DN_BYTES, ok_, LY.DN_BYTES),
                            rsrc_if(
                                dns + fx.Int64(e) * LY.DN_SBYTES, ok_, LY.DN_SBYTES
                            ),
                        )
                        for e, ok_ in slots
                    ]
                    # the task's scale dwords (blocks of 8 groups per slot) ahead of its weight stream: an AITER scale
                    # block is 256 B per 32 rows x 8 groups, of which one unit uses 64 B
                    sdws = [
                        [
                            mxfp4a_sdw(rds[sj][1], rg, d, LY.MOE_INTER_PAD)
                            for d in range((KT + 1) // 2)
                        ]
                        for sj in range(SG)
                    ]

                    def dn_unit(u):
                        sj, kt = u // KT, u % KT
                        return unit_mxfp4a(
                            rds[sj][0],
                            rds[sj][1],
                            rg,
                            kt,
                            LY.MOE_INTER_PAD,
                            bcolq(MID, S_MID, sj * (MOE_INTER // 2) + kt * 64),
                            coef=coef_of(sj),
                            sdw=sdws[sj][kt // 2],
                        )

                    NU = SG * KT
                    acc = wave_mma(dn_unit, NU, min(MX_PIECE_DN, NU))
                    put_part(acc, rg)

                for ir, _c in range(fx.Int32(0), nrg, 1, init=[fx.Int32(0)]):
                    ir = fx.Int32(ir)
                    rg = jw + ir * (cpg * WAVES)
                    if const_expr(SPLIT_SH):
                        if gc == ngr:
                            dn_bf16([rsrc_if(shd, live_g, LY.DN_BYTES_BF16)], 1, rg)
                        else:
                            dn_mxfp4(rg)
                    else:
                        dn_bf16(
                            [
                                rsrc_if(
                                    (e == LY.SHARED_EXPERT).select(
                                        shd,
                                        dn
                                        + fx.Int64(fx.min(e, N_EXPERTS - 1))
                                        * LY.DN_BYTES_BF16,
                                    ),
                                    ok_,
                                    LY.DN_BYTES_BF16,
                                )
                                for e, ok_ in slots
                            ],
                            SG,
                            rg,
                        )
                    _ = yield [fx.Int32(0)]
                gpu.barrier()
                if bid < LY.DN_RG:
                    rg = bid
                    # sum the group partials of rows [16 rg, 16 rg + 16) for all rows -> LDS MOE_OUTS[t][16]
                    # (poll rounds of NGC groups, only the ng live groups)
                    NGC = 16
                    nround = (ng + NGC - 1) // NGC
                    for p0 in range_constexpr(0, 16 * NT, THREADS):
                        q = tid + p0
                        qok = q < 16 * NT
                        qc = fx.min(q, 16 * NT - 1)
                        t = qc // 16
                        r = qc % 16
                        res = None
                        for it, st in range(
                            fx.Int32(0), nround, 1, init=[fx.Float32(0.0)]
                        ):
                            it = fx.Int32(it)
                            g0 = it * NGC
                            vs = poll(
                                [
                                    (
                                        dpart,
                                        ((g0 + i) * NT + t) * HIDDEN + rg * 16 + r,
                                        1,
                                        qok & (g0 + i < ng),
                                    )
                                    for i in range(NGC)
                                ]
                            )
                            tot = st[0]
                            for i in range_constexpr(NGC):
                                tot = tot + vs[i][0].bitcast(fx.Float32)
                            res = yield [tot]
                        tot = fx.Float32(
                            res[0] if isinstance(res, (list, tuple)) else res
                        )
                        if qok:
                            lds_st(xs, MOE_OUTS + q, tot)
                    gpu.barrier()
                    combine_rows(
                        layer,
                        "m",
                        h1_src,
                        rg,
                        lambda p, t: (
                            lds_ld(xs, MOE_OUTS + t * 16 + 2 * p),
                            lds_ld(xs, MOE_OUTS + t * 16 + 2 * p + 1),
                        ),
                        mb(layer, "h2"),
                        mb(layer, "h2ssq"),
                        out_global,
                    )
                    gpu.barrier()

            GI = n_layers  # global pointer-table row
            n_out = n_layers - (plan[-1] == "mix")  # the layer that writes h_out

            # ---- QSA (sparse full attention) on vLLM's paged caches
            def ld32(rs, i):
                return fx.Int32(bo.buffer_load(rs, i, vec_width=1, dtype=T.i32))

            def req_p0(r):
                """Logical position of request r's first verify token (uniform for a uniform r)."""
                return _uniform(lds_ld(xi, RQ_P0 + r))

            def ptr_i32(layer, slot):
                """The low word of a pointer-table entry (a stride or a small count)."""
                return _uniform(ld32(_rsrc(ptab), (layer * LY.N_PTR + slot) * 2))

            def bt_row(layer, slot, stride_slot, r):
                """Block-table row of request r (r uniform)."""
                return _rsrc(
                    ptr(layer, slot)
                    + fx.Int64(r) * (fx.Int64(ptr_i32(layer, stride_slot)) * 4)
                )

            def kv_slot(bt, tok):
                """Main KV cache slot (page * KV_PAGE + offset) of logical token tok of a request."""
                return ld32(bt, tok // KV_PAGE) * KV_PAGE + tok % KV_PAGE

            def kv_addr(layer, slot, kvh, v):
                """64-bit address of KV head kvh's K (v 0) or V (v 1) row of a main KV slot."""
                return (
                    ptr(layer, LY.P_KV)
                    + fx.Int64(slot // KV_PAGE) * ptr(layer, LY.P_KV_STRIDE)
                    + fx.Int64(
                        (
                            (slot % KV_PAGE) * (LY.QSA_HKV * 2 * LY.QSA_D)
                            + kvh * 2 * LY.QSA_D
                            + v * LY.QSA_D
                        )
                        * KVE
                    )
                )

            def ring_addr(layer, rblk, p):
                """64-bit address of the raw index-key ring row of position p in ring block rblk."""
                return (
                    ptr(layer, LY.P_RAW)
                    + fx.Int64(rblk) * ptr(layer, LY.P_RAW_STRIDE)
                    + fx.Int64((p % LY.RING) * RAW_ROW * 2)
                )

            def comp_addr(layer, page, row):
                return (
                    ptr(layer, LY.P_COMP)
                    + fx.Int64(page) * ptr(layer, LY.P_COMP_STRIDE)
                    + fx.Int64(row * (LY.IDX_D * CKE))
                )

            def fp8x4_bf16(word):
                """4 FP8 (E4M3) bytes -> 2 words of bf16 pairs."""
                f2 = fx.Vector.make_type(2, fx.Float32)
                lo = fx.Vector(rocdl.cvt_pk_f32_fp8(res=f2, src=word, word_sel=False))
                hi = fx.Vector(rocdl.cvt_pk_f32_fp8(res=f2, src=word, word_sel=True))
                return (
                    bf16_pair(lo[0], lo[1]).bitcast(fx.Int32),
                    bf16_pair(hi[0], hi[1]).bitcast(fx.Int32),
                )

            def fp8_word(a, b, c, d):
                """4 f32 -> 4 FP8 (E4M3) bytes in one word (vLLM's cast: round to nearest)."""
                w = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, a, b, fx.Int32(0), False))
                return fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, c, d, w, True))

            def fp8_rt(v):
                """V rounded through FP8 (E4M3), as a value the cache holds."""
                return _fp8_roundtrip(v, v)[0]

            def find_bucket(pfx_off, n, i):
                """Bucket b < n with pfx[b] <= i < pfx[b + 1] of a prefix-sum table in LDS."""
                b = fx.Int32(0)
                for k_ in range_constexpr(1, n):
                    b = b + (i >= lds_ld(xi, pfx_off + k_)).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                return b

            def rope_axis(i):
                """MRoPE (interleaved, section 11/11/10) axis of rotary pair i < 32."""
                m3 = i % 3
                return (m3 == 1).select(
                    fx.Int32(1), ((m3 == 2) & (i < 30)).select(fx.Int32(2), fx.Int32(0))
                )

            def rope_apply(x, e, cs):
                """Neox rope of element e (< 64, lanes = elements within one wave) with partner x[e ^ 32], with the
                (cos, sin) of rope_cs (loaded ahead of the producer poll)."""
                partner = _xshfl(x, 32)
                c, sn = cs
                return (e < 32).select(x * c - partner * sn, x * c + partner * sn)

            def rope_cs(e, p3, r_cos):
                """(cos, sin) of rope element e at the position p3 (callable axis -> position)."""
                i = e % 32
                ax = rope_axis(i)
                p = (ax == 0).select(p3(0), (ax == 1).select(p3(1), p3(2)))
                c = fx.Float32(
                    fx.BFloat16(
                        bo.buffer_load(r_cos, p * 64 + i, vec_width=1, dtype=T.bf16)
                    )
                )
                sn = fx.Float32(
                    fx.BFloat16(
                        bo.buffer_load(
                            r_cos, p * 64 + 32 + i, vec_width=1, dtype=T.bf16
                        )
                    )
                )
                return c, sn

            def tok_p3(t):
                return lambda a: lds_ld(xi, POS3 + a * NT + t)

            def qp_elems(qp, specs):
                """[(t, e)] -> elements e of token t of the fused projection mailbox (one batched poll)."""
                ws = poll([(qp, t * (LY.QP_ROWS // 2) + e // 2, 1) for t, e in specs])
                out = []
                for i in range_constexpr(len(specs)):
                    lo, hi = bf2_f32(ws[i][0])
                    out.append((specs[i][1] % 2 == 0).select(lo, hi))
                return out

            def stage_qsa_proj(layer):
                """The bf16 q|gate / KV / index projection of the attention mix's output (row tile bid + i G)."""
                act_gemm(
                    stage_mb_phase(mb(layer, "a.mixx")),
                    _rsrc(ptr(layer, LY.P_QP)),
                    (LY.QP_RG + G - 1) // G,
                    lambda i: fx.min(bid + i * G, LY.QP_RG - 1),
                    emit_bf_rows(
                        mb(layer, "qp"),
                        LY.QP_ROWS // 2,
                        valid=lambda i: bid + i * G < LY.QP_RG,
                    ),
                )

            def heads_norm_rope(
                qp,
                base_of,
                n,
                w_addr,
                r_cos,
                rope,
                out_off,
                ntok_heads,
                extra=(),
                out_stride=None,
            ):
                """Elements of ntok_heads (token, head) rows of width n (one per 256- or 128-thread group):
                bf16(gemma_rmsnorm) then (e < 64) neox rope -> LDS bf16 at out_off + row * n/2 words.
                base_of(row) -> (token, element offset in qp). All passes (THREADS // n rows each) share one poll
                round and one block reduction."""
                RPI = THREADS // n  # rows per pass
                e = tid % n
                passes = []
                for r0 in range_constexpr(0, ntok_heads, RPI):
                    row = r0 + tid // n
                    rowc = fx.min(row, ntok_heads - 1)
                    t, base = base_of(rowc)
                    passes.append((row, rowc, t, base))
                wv = fx.Float32(
                    fx.BFloat16(
                        bo.buffer_load(_rsrc(w_addr), e, vec_width=1, dtype=T.bf16)
                    )
                )
                css = (
                    [rope_cs(e, tok_p3(t), r_cos) for _, _, t, _ in passes]
                    if const_expr(rope)
                    else []
                )
                xall = qp_elems(
                    qp, [(t, base + e) for _, _, t, base in passes] + list(extra)
                )
                xv = xall[: len(passes)]
                xext = xall[len(passes) :]
                xx = [
                    (passes[i][0] < ntok_heads).select(xv[i], fx.Float32(0.0))
                    for i in range(len(passes))
                ]
                WPR = n // 64
                for i in range_constexpr(len(passes)):
                    ws = wave_sum(xx[i] * xx[i])
                    if lane == 0:
                        lds_st(red, i * WAVES + wave, ws)
                gpu.barrier()
                w0 = (wave // WPR) * WPR
                for i in range_constexpr(len(passes)):
                    row, rowc, t, base = passes[i]
                    tsel = lds_ld(red, i * WAVES + w0)
                    for w_ in range_constexpr(1, WPR):
                        tsel = tsel + lds_ld(red, i * WAVES + w0 + w_)
                    rstd = _rsq(tsel * (1.0 / n) + EPS)
                    y = bf_round(xx[i] * rstd * (fx.Float32(1.0) + wv))
                    if const_expr(rope):
                        yr = bf_round(rope_apply(y, e, css[i]))
                        y = (e < 64).select(yr, y)
                    if row < ntok_heads:
                        fx.ptr_store(
                            y.to(fx.BFloat16),
                            xb
                            + (
                                out_off * 2
                                + rowc * (n if out_stride is None else out_stride)
                                + e
                            ),
                        )
                gpu.barrier()
                return xext

            def stage_qsa_prep(layer):
                """CTAs [PREP_BASE, + 16): the attention q heads; + 16, + 17: the KV heads (norm, rope, FP8 KV cache
                store at the main slot mapping, the rounded values to kvnew); + 18 + r: request r's index q (norm, rope,
                FP8-rounded -> qi), its raw index keys -> the ring, and every group completed in the batch: the pooled
                key (older members from the ring), norm, rope at the group's first position, FP8 -> the compressed
                cache at the compressed slot mapping and to cnew."""
                qp = mb(layer, "qp")
                r_cos = _rsrc(ptr(GI, LY.G_COS))
                ptask = placed(LY.PREP_BASE)
                if ptask < LY.PREP_Q_TASKS:
                    h = ptask
                    heads_norm_rope(
                        qp,
                        lambda row: (row, h * 2 * LY.QSA_D),
                        LY.QSA_D,
                        ptr(layer, LY.P_QNORM),
                        r_cos,
                        True,
                        PREP_OFF,
                        NT,
                    )
                    NW = NT * (LY.QSA_D // 2)
                    for i in range_constexpr((NW + THREADS - 1) // THREADS):
                        q = tid + i * THREADS
                        if q < NW:
                            t = q // (LY.QSA_D // 2)
                            put(
                                mb(layer, "q"),
                                t * (LY.QSA_HQ * LY.QSA_D // 2)
                                + h * (LY.QSA_D // 2)
                                + q % (LY.QSA_D // 2),
                                lds_ld(xi, PREP_OFF + q),
                            )
                    gpu.barrier()
                if (ptask >= LY.PREP_K_CTA) & (ptask < LY.PREP_K_CTA + LY.QSA_HKV):
                    kvh = ptask - LY.PREP_K_CTA
                    kvnew = mb(layer, "kvnew")
                    r_slot = _rsrc(ptr(layer, LY.P_SLOT))
                    NW = NT * (LY.QSA_D // 2)
                    NIW = (NW + THREADS - 1) // THREADS
                    qcs = [fx.min(tid + i * THREADS, NW - 1) for i in range(NIW)]
                    # 128 threads (2 waves) per token: its slot is wave-uniform (loaded ahead of the poll)
                    slots = [_uniform(ld32(r_slot, (qc // 128) * 2)) for qc in qcs]
                    vall = heads_norm_rope(
                        qp,
                        lambda row: (row, LY.QP_K_OFF + kvh * LY.QSA_D),
                        LY.QSA_D,
                        ptr(layer, LY.P_KNORM),
                        r_cos,
                        True,
                        PREP_OFF,
                        NT,
                        extra=[
                            (
                                qc // 128,
                                LY.QP_V_OFF + kvh * LY.QSA_D + 2 * (qc % 128) + d_,
                            )
                            for qc in qcs
                            for d_ in range(2)
                        ],
                    )
                    for i in range_constexpr(NIW):
                        q = tid + i * THREADS
                        qc = qcs[i]
                        t = qc // 128
                        e = qc % 128
                        k0, k1 = bf2_f32(lds_ld(xi, PREP_OFF + q))
                        v0, v1 = vall[2 * i], vall[2 * i + 1]
                        slot = slots[i]
                        live = (q < NW) & (slot >= 0)
                        if const_expr(KV_BF16):
                            # the bf16 cache holds the values as they are
                            k0r, k1r, v0r, v1r = k0, k1, v0, v1
                            if live:
                                bo.buffer_store(
                                    bf16_pair(k0, k1).bitcast(fx.Int32),
                                    _rsrc(kv_addr(layer, slot, kvh, 0)),
                                    e,
                                )
                                bo.buffer_store(
                                    bf16_pair(v0, v1).bitcast(fx.Int32),
                                    _rsrc(kv_addr(layer, slot, kvh, 1)),
                                    e,
                                )
                        else:
                            # FP8 cache values (unit scales); lanes pair up into whole words for the stores
                            k0r, k1r = _fp8_roundtrip(k0, k1)
                            v0r, v1r = _fp8_roundtrip(v0, v1)
                            kn0, kn1 = _xshfl(k0, 1), _xshfl(k1, 1)
                            vn0, vn1 = _xshfl(v0, 1), _xshfl(v1, 1)
                            if live & (e % 2 == 0):
                                bo.buffer_store(
                                    fp8_word(k0, k1, kn0, kn1),
                                    _rsrc(kv_addr(layer, slot, kvh, 0)),
                                    e // 2,
                                )
                                bo.buffer_store(
                                    fp8_word(v0, v1, vn0, vn1),
                                    _rsrc(kv_addr(layer, slot, kvh, 1)),
                                    e // 2,
                                )
                        if q < NW:
                            put(
                                kvnew,
                                t * (2 * LY.QSA_HKV * LY.QSA_D // 2)
                                + kvh * (LY.QSA_D // 2)
                                + e,
                                bf16_pair(k0r, k1r),
                            )
                            put(
                                kvnew,
                                t * (2 * LY.QSA_HKV * LY.QSA_D // 2)
                                + LY.QSA_HKV * (LY.QSA_D // 2)
                                + kvh * (LY.QSA_D // 2)
                                + e,
                                bf16_pair(v0r, v1r),
                            )
                    gpu.barrier()
                itask = ptask - LY.PREP_IDX_CTA0
                if (itask >= 0) & (itask < R):
                    r = itask
                    tok0 = r * L
                    pos0 = req_p0(r)
                    rbt = bt_row(layer, LY.P_RBT, LY.P_RBT_STRIDE, r)
                    rblk = _uniform(ld32(rbt, 0))
                    r_rslot = _rsrc(ptr(layer, LY.P_RSLOT))
                    r_cslot = _rsrc(ptr(layer, LY.P_CSLOT))
                    gfirst = pos0 // 4  # first group that can complete in these tokens
                    tidk = tid % 128
                    wk = fx.Float32(
                        fx.BFloat16(
                            bo.buffer_load(
                                _rsrc(ptr(layer, LY.P_IKNORM)),
                                tidk,
                                vec_width=1,
                                dtype=T.bf16,
                            )
                        )
                    )
                    # the older ring members and rope position of each token's group (loaded before any ring store:
                    # the 8-row ring keeps the open group's members apart from the batch's rows)
                    pre = []
                    for j in range_constexpr(L):
                        pos = pos0 + j
                        ps = pos - 3  # group start: rope position of the first member
                        rmem = [
                            fx.Float32(
                                fx.BFloat16(
                                    bo.buffer_load(
                                        _rsrc(
                                            ring_addr(
                                                layer,
                                                rblk,
                                                fx.max(ps + m_, fx.Int32(0)),
                                            )
                                        ),
                                        tidk,
                                        vec_width=1,
                                        dtype=T.bf16,
                                    )
                                )
                            )
                            for m_ in range(4)
                        ]
                        if const_expr(rope_in_ring):
                            r_rp = _rsrc(
                                ring_addr(layer, rblk, fx.max(ps, fx.Int32(0)))
                            )
                            rp_buf = [
                                _uniform(ld32(r_rp, LY.IDX_D // 2 + 2 * a))
                                for a in range(3)
                            ]
                        else:
                            rp_buf = [fx.max(ps, fx.Int32(0))] * 3
                        tsb = ps - pos0
                        done = (pos + 1) % 4 == 0

                        def sp3(a, tsb=tsb, rp_buf=rp_buf, done=done):
                            from_lds = lds_ld(
                                xi, POS3 + a * NT + tok0 + fx.max(tsb, fx.Int32(0))
                            )
                            return done.select(
                                (tsb >= 0).select(from_lds, rp_buf[a]), fx.Int32(0)
                            )

                        cs = rope_cs(tid, sp3, r_cos)
                        cslot = _uniform(ld32(r_cslot, (tok0 + j) * 2))
                        rslot = _uniform(ld32(r_rslot, (tok0 + j) * 2))
                        pre.append((rmem, cs, cslot, rslot))
                    NK = L * LY.IDX_D
                    NIK = (NK + THREADS - 1) // THREADS
                    qks = [fx.min(tid + i * THREADS, NK - 1) for i in range(NIK)]
                    kspecs = [
                        (
                            tok0 + q // LY.IDX_D,
                            LY.QP_IDX_OFF + LY.IDX_HQ * LY.IDX_D + q % LY.IDX_D,
                        )
                        for q in qks
                    ]
                    kall = heads_norm_rope(
                        qp,
                        lambda row: (
                            tok0 + row // LY.IDX_HQ,
                            LY.QP_IDX_OFF + (row % LY.IDX_HQ) * LY.IDX_D,
                        ),
                        LY.IDX_D,
                        ptr(layer, LY.P_IQNORM),
                        r_cos,
                        True,
                        PREP_OFF,
                        LY.IDX_HQ * L,
                        extra=kspecs,
                    )
                    # the index q as vLLM's indexer query holds it (bf16, or FP8-rounded)
                    NW = L * (LY.IDX_HQ * LY.IDX_D // 2)
                    for i in range_constexpr((NW + THREADS - 1) // THREADS):
                        q = tid + i * THREADS
                        if q < NW:
                            if const_expr(IDX_BF16):
                                qword = lds_ld(xi, PREP_OFF + q)
                            else:
                                a_, b_ = bf2_f32(lds_ld(xi, PREP_OFF + q))
                                ar, br = _fp8_roundtrip(a_, b_)
                                qword = bf16_pair(ar, br)
                            put(
                                mb(layer, "qi"),
                                tok0 * (LY.IDX_HQ * LY.IDX_D // 2) + q,
                                qword,
                            )
                    # raw index k of every token -> LDS (f32) and its ring row; a completed group (pos % 4 == 3) is
                    # pooled from its 4 members (batch members from LDS, older ones from the ring)
                    for i in range_constexpr(NIK):
                        if tid + i * THREADS < NK:
                            lds_st(xs, PREP_KEYS + qks[i], kall[i])
                    gpu.barrier()
                    for j in range_constexpr(L):
                        pos = pos0 + j
                        rmem, cs, cslot, rslot = pre[j]
                        if (tid < LY.IDX_D) & (rslot >= 0):
                            r_row = _rsrc(
                                ring_addr(layer, rslot // LY.RING, rslot % LY.RING)
                            )
                            bo.buffer_store(
                                fx.Float32(
                                    lds_ld(xs, PREP_KEYS + j * LY.IDX_D + tid)
                                ).to(fx.BFloat16),
                                r_row,
                                tid,
                            )
                            if const_expr(rope_in_ring):
                                if tid < 3:
                                    bo.buffer_store(
                                        fx.Vector.from_elements(
                                            [
                                                lds_ld(xi, POS3 + tid * NT + tok0 + j),
                                                fx.Int32(0),
                                            ],
                                            fx.Int32,
                                        ),
                                        r_row,
                                        LY.IDX_D // 2 + 2 * tid,
                                    )
                        if (pos + 1) % 4 == 0:
                            acc = fx.Float32(0.0)
                            if tid < LY.IDX_D:
                                for g in range_constexpr(4):
                                    pm = pos - 3 + g
                                    src_batch = pm >= pos0
                                    tb = fx.max(pm - pos0, fx.Int32(0))
                                    from_lds = bf_round(
                                        lds_ld(xs, PREP_KEYS + tb * LY.IDX_D + tid)
                                    )
                                    acc = acc + src_batch.select(from_lds, rmem[g])
                            m = bf_round(acc * 0.25)
                            mm = (tid < LY.IDX_D).select(m, fx.Float32(0.0))
                            ss = block_sums([mm * mm])[0]
                            rstd = _rsq(ss * (1.0 / LY.IDX_D) + EPS)
                            yk = bf_round(mm * rstd * (fx.Float32(1.0) + wk))
                            ykr = bf_round(rope_apply(yk, tid, cs))
                            yk = (tid < 64).select(ykr, yk)
                            y1, y2 = _xshfl(yk, 1), _xshfl(yk, 2)
                            crow = _rsrc(
                                comp_addr(layer, cslot // COMP_PAGE, cslot % COMP_PAGE)
                            )
                            if const_expr(IDX_BF16):
                                # the compressed cache's bf16 row: lanes 2 w, 2 w + 1 -> word w
                                if (tid < LY.IDX_D) & (tid % 2 == 0) & (cslot >= 0):
                                    bo.buffer_store(
                                        bf16_pair(yk, y1).bitcast(fx.Int32),
                                        crow,
                                        tid // 2,
                                    )
                                ykr8 = yk
                            else:
                                # the compressed cache's FP8 row: lanes 4 w .. 4 w + 3 -> word w
                                y3 = _xshfl(y1, 2)  # lane ^ 3
                                if (tid < LY.IDX_D) & (tid % 4 == 0) & (cslot >= 0):
                                    bo.buffer_store(
                                        fp8_word(yk, y1, y2, y3), crow, tid // 4
                                    )
                                ykr8 = fp8_rt(yk)
                            if tid < LY.IDX_D:
                                fx.ptr_store(
                                    ykr8.to(fx.BFloat16), xb + (PREP_OFF * 2 + tid)
                                )
                            gpu.barrier()
                            if tid < LY.IDX_D // 2:
                                put(
                                    mb(layer, "cnew"),
                                    (r * CN + pos // 4 - gfirst) * (LY.IDX_D // 2)
                                    + tid,
                                    lds_ld(xi, PREP_OFF + tid),
                                )
                            gpu.barrier()

            QS = 68  # LDS row stride (words) of the index q rows [4 S][128] bf16 ((stride / 4) odd)

            def scores_item(layer, item):
                """Score work item -> (request r, pos0, first group of the batch, block, block clamped, comp BT row)."""
                r = _uniform(find_bucket(SC_PFX, R, item))
                tile = item - lds_ld(xi, SC_PFX + r)
                pos0 = req_p0(r)
                cblk = tile * 16 + lane % 16
                nb = (pos0 + L) // 4  # blocks visible to the request's last row
                bc = fx.min(cblk, fx.max(nb - 1, fx.Int32(0)))
                return (
                    r,
                    pos0,
                    pos0 // 4,
                    cblk,
                    bc,
                    bt_row(layer, LY.P_CBT, LY.P_CBT_STRIDE, r),
                )

            def stage_qsa_scores(layer):
                """Index logits of every complete block for every row: ilog[t][b] for b < nb_t = (pos_t + 1) // 4.
                Work item = (request r, tile of 16 blocks of its context), handled by the global wave item % (256 * 8).
                MFMA: A = index q rows (row, head) of request r from LDS, B = 16 compressed keys (blocks), k = 128 dims;
                a lane's 4 accumulator rows are the 4 heads of one row -> logit = sum relu / sqrt(128) in-lane."""
                ntile = _uniform(lds_ld(xi, SC_PFX + R))
                stask = placed(LY.SCORES_BASE)
                if stask * WAVES < ntile:
                    qi = mb(layer, "qi")
                    gw = stask * WAVES + wave
                    nloop = (ntile - gw + G * WAVES - 1) // (G * WAVES)
                    cnew = mb(layer, "cnew")
                    ilog = mb(layer, "ilog")

                    def item_setup(item):
                        r, pos0, gfirst, cblk, bc, cbt = scores_item(layer, item)
                        page = ld32(cbt, bc // COMP_PAGE)
                        row = comp_addr(layer, page, bc % COMP_PAGE)
                        kb = []
                        for ks in range_constexpr(4):
                            koff = fx.Int64((ks * 32 + (lane // 16) * 8) * CKE)
                            if const_expr(IDX_BF16):
                                kb.append(fx.Vector(global_load(row + koff, 4)))
                            else:
                                w2 = fx.Vector(global_load(row + koff, 2))
                                a0, a1 = fp8x4_bf16(w2[0])
                                b0, b1 = fp8x4_bf16(w2[1])
                                kb.append(
                                    fx.Vector.from_elements([a0, a1, b0, b1], fx.Int32)
                                )
                        return r, pos0, gfirst, cblk, bc, kb

                    def cnew_specs(r, gfirst, bc, ok):
                        return [
                            (
                                cnew,
                                (r * CN + fx.max(bc - gfirst, fx.Int32(0))) * 64
                                + ks * 16
                                + (lane // 16) * 4
                                + 2 * hf,
                                2,
                                ok,
                            )
                            for ks in range(4)
                            for hf in range(2)
                        ]

                    def item_finish(r, pos0, cblk, kb, live):
                        for rt in range_constexpr((4 * L + 15) // 16):
                            row = r * (4 * L) + fx.min(rt * 16 + lane % 16, 4 * L - 1)
                            cacc = fx.Vector.filled(4, 0.0, fx.Float32)
                            for ks in range_constexpr(4):
                                a_ = fx.ptr_load(
                                    xs
                                    + (QI_OFF + row * QS + ks * 16 + (lane // 16) * 4),
                                    result_type=v4f,
                                ).bitcast(fx.BFloat16)
                                cacc = fx.Vector(
                                    rocdl.mfma_f32_16x16x32_bf16(
                                        T.vec(4, T.f32),
                                        [a_, kb[ks].bitcast(fx.BFloat16), cacc],
                                    )
                                )
                            j = rt * 4 + lane // 16  # verify token of the request
                            logit = fx.Float32(0.0)
                            for e in range_constexpr(4):
                                logit = logit + fx.max(cacc[e], fx.Float32(0.0))
                            nb_t = (pos0 + j + 1) // 4
                            if live & (j < L) & (cblk < nb_t):
                                put(
                                    ilog,
                                    (r * L + j) * MAXB + cblk,
                                    logit * (1.0 / (128**0.5)),
                                )

                    live0 = gw < ntile
                    r0, p00, gf0, blk0, bc0, kb0 = item_setup(gw)
                    inb0 = live0 & (
                        bc0 >= gf0
                    )  # compressed inside this batch: from the mailbox
                    NW = 256 * NT
                    NIW = (NW + THREADS - 1) // THREADS
                    qv = poll(
                        [(qi, fx.min(tid + i * THREADS, NW - 1), 1) for i in range(NIW)]
                        + cnew_specs(r0, gf0, bc0, inb0)
                    )
                    for i in range_constexpr(NIW):
                        w_ = tid + i * THREADS
                        # word w_ of row t = w_ // 256: head (w_ % 256) // 64, word w_ % 64
                        if w_ < NW:
                            lds_st(
                                xi,
                                QI_OFF
                                + ((w_ // 256) * 4 + (w_ % 256) // 64) * QS
                                + w_ % 64,
                                qv[i][0],
                            )
                    cv = qv[NIW:]
                    kb0 = [
                        fx.Vector.from_elements(
                            [
                                inb0.select(x, kb0[ks][e])
                                for e, x in enumerate(cv[2 * ks] + cv[2 * ks + 1])
                            ],
                            fx.Int32,
                        )
                        for ks in range(4)
                    ]
                    gpu.barrier()
                    item_finish(r0, p00, blk0, kb0, live0)
                    for it, _c in range(fx.Int32(1), nloop, 1, init=[fx.Int32(0)]):
                        it = fx.Int32(it)
                        item = gw + it * (G * WAVES)
                        r, pos0, gfirst, cblk, bc, kb = item_setup(item)
                        if (
                            bc >= gfirst
                        ):  # compressed inside this batch: from the mailbox
                            v = poll(cnew_specs(r, gfirst, bc, None))
                            kb = [
                                fx.Vector.from_elements(
                                    v[2 * ks] + v[2 * ks + 1], fx.Int32
                                )
                                for ks in range(4)
                            ]
                        item_finish(r, pos0, cblk, kb, live0)
                        _ = yield [fx.Int32(0)]
                    gpu.barrier()

            def radix_topk(item_keys, item_ok, topk, emit):
                """Exact radix top-k of the CTA's items (orderable u32 keys, per-thread lists); emit(slot, j) for the
                selected items of this thread (per-wave private 256-bin LDS histograms, ties: lowest scan order)."""
                keys = xi + KEYS_OFF
                SCR = WAVES * 256
                ITEMS = len(item_keys)
                # prefilter: if every thread holds an item and topk == THREADS, at least topk items are >= the smallest
                # per-thread maximum m, so items < m cannot be selected (cuts the contended histogram atomics ~10x)
                imin = fx.Int32(-(2**31))
                smax = imin
                has = fx.Int32(0)
                for jj in range_constexpr(ITEMS):
                    # signed order == unsigned key order
                    sk = fx.Int32(item_keys[jj] ^ fx.Uint32(2**31))
                    smax = item_ok[jj].select(fx.max(smax, sk), smax)
                    has = has | item_ok[jj].select(fx.Int32(1), fx.Int32(0))
                mval = (has != 0).select(smax, fx.Int32(2**31 - 1))
                for off in (32, 16, 8, 4, 2, 1):
                    mval = _xred(mval, off, fx.min)
                    has = _xred(has, off, fx.min)
                if lane == 0:
                    lds_st(keys, SCR + 16 + wave, mval)
                    lds_st(keys, SCR + 24 + wave, has)
                gpu.barrier()
                m_all = lds_ld(keys, SCR + 16)
                h_all = lds_ld(keys, SCR + 24)
                for w in range_constexpr(1, WAVES):
                    m_all = fx.min(m_all, lds_ld(keys, SCR + 16 + w))
                    h_all = fx.min(h_all, lds_ld(keys, SCR + 24 + w))
                use_f = (h_all != 0) & (topk == THREADS)
                thr = use_f.select(m_all, imin)
                item_ok = [
                    ok & (fx.Int32(k ^ fx.Uint32(2**31)) >= thr)
                    for ok, k in zip(item_ok, item_keys)
                ]
                gpu.barrier()

                def clear_hist():
                    for q in range_constexpr(WAVES * 256 // THREADS):
                        lds_st(keys, tid + q * THREADS, fx.Int32(0))

                def select_digit(shift, prefix, remain):
                    digit = 255 - fx.min(tid, 255)
                    count = fx.Int32(0)
                    for w in range_constexpr(WAVES):
                        count = count + lds_ld(keys, w * 256 + digit)
                    count = (tid < 256).select(count, fx.Int32(0))
                    inclusive = fx.coop.warp_inclusive_scan(
                        count, fx.ReductionOp.ADD, width=64
                    )
                    wave_total = fx.Int32(
                        rocdl.readlane(T.i32, fx.Int32(inclusive), fx.Int32(63))
                    )
                    if (wave < 4) & (lane == 63):
                        lds_st(keys, SCR + wave, wave_total)
                    gpu.barrier()
                    before_wave = fx.Int32(0)
                    for w in range_constexpr(4):
                        before_wave = before_wave + (wave > w).select(
                            lds_ld(keys, SCR + w), fx.Int32(0)
                        )
                    above = before_wave + inclusive - count
                    hit = (tid < 256) & (above < remain) & (above + count >= remain)
                    if hit:
                        lds_st(
                            keys,
                            SCR + 8,
                            fx.Int32(prefix | (fx.Uint32(digit) << shift)),
                        )
                        lds_st(keys, SCR + 9, remain - above)
                    gpu.barrier()
                    return fx.Uint32(lds_ld(keys, SCR + 8)), lds_ld(keys, SCR + 9)

                prefix = fx.Uint32(0)
                remain = topk
                prefix_mask = 0
                for shift in (24, 16, 8, 0):
                    clear_hist()
                    gpu.barrier()
                    for jj in range_constexpr(ITEMS):
                        k = item_keys[jj]
                        if item_ok[jj] & ((k & fx.Uint32(prefix_mask)) == prefix):
                            digit = fx.Int32((k >> shift) & fx.Uint32(255))
                            fx.atomic_add(
                                keys + (wave * 256 + digit),
                                fx.Int32(1),
                                syncscope="workgroup",
                            )
                    gpu.barrier()
                    prefix, remain = select_digit(shift, prefix, remain)
                    prefix_mask |= 255 << shift
                threshold = prefix
                gt = [ok & (k > threshold) for ok, k in zip(item_ok, item_keys)]
                eq = [ok & (k == threshold) for ok, k in zip(item_ok, item_keys)]

                def scan_flags(flags):
                    local = fx.Int32(0)
                    offs = []
                    for f in flags:
                        offs.append(local)
                        local = local + f.select(fx.Int32(1), fx.Int32(0))
                    inclusive = fx.coop.warp_inclusive_scan(
                        local, fx.ReductionOp.ADD, width=64
                    )
                    wave_total = fx.Int32(
                        rocdl.readlane(T.i32, fx.Int32(inclusive), fx.Int32(63))
                    )
                    if lane == 63:
                        lds_st(keys, SCR + wave, wave_total)
                    gpu.barrier()
                    before = fx.Int32(0)
                    total = fx.Int32(0)
                    for w in range_constexpr(WAVES):
                        wc = lds_ld(keys, SCR + w)
                        before = before + (wave > w).select(wc, fx.Int32(0))
                        total = total + wc
                    base = before + inclusive - local
                    return [base + o for o in offs], total

                gt_off, n_gt = scan_flags(gt)
                gpu.barrier()
                eq_off, _ = scan_flags(eq)
                gpu.barrier()
                need_eq = topk - n_gt
                for jj in range_constexpr(ITEMS):
                    if gt[jj]:
                        emit(gt_off[jj], jj)
                    if eq[jj] & (eq_off[jj] < need_eq):
                        emit(n_gt + eq_off[jj], jj)

            def okey(bits):
                return fx.Uint32((bits >= 0).select(bits ^ fx.Int32(-(2**31)), ~bits))

            def put_sel(sel, slot, cblk, loc):
                bo.buffer_store(
                    fx.Vector.from_elements(
                        [fx.Int32(cblk), tag, fx.Int32(loc), tag], fx.Int32
                    ),
                    _rsrc(sel),
                    slot * 4,
                    cache_modifier=CM_DEV,
                )

            def sel_count(n):
                """Blocks the top-512 selection keeps of n candidate blocks: all of them up to 512. The segment
                select (n: the segment's blocks), the merge (n: a segment's candidates) and the attention (n: the
                row's blocks, which it counts itself instead of polling the select's count) all use it."""
                return fx.min(fx.Int32(512), n)

            def stage_qsa_select(layer):
                """Top-512 blocks per row. Task (row t, segment s), tasks from the top CTA down: exact radix top-512 of
                the blocks [8192 s, 8192 s + 8192) (16 per thread). One segment (contexts < 32k): the result is final
                -> sel[t]; else candidates -> cand[t][s], merged by CTA sel2_cta0 + t (stage_qsa_merge_select). A
                selected block carries the main KV slot of its first token."""
                ntask = _uniform(lds_ld(xi, SL_PFX + NT))
                ci = (G - 1) - bid
                nloop = (ntask - ci + G - 1) // G
                for it, _c in range(fx.Int32(0), nloop, 1, init=[fx.Int32(0)]):
                    it = fx.Int32(it)
                    i_task = ci + it * G
                    t = _uniform(find_bucket(SL_PFX, NT, i_task))
                    sg = i_task - lds_ld(xi, SL_PFX + t)
                    r = t // L
                    pos0 = req_p0(r)
                    bt = bt_row(layer, LY.P_BT, LY.P_BT_STRIDE, r)
                    nb = (pos0 + t % L + 1) // 4
                    nseg = fx.max(
                        (nb + LY.SEG_BLOCKS - 1) // LY.SEG_BLOCKS, fx.Int32(1)
                    )
                    ITEMS = LY.SEG_BLOCKS // THREADS  # 16
                    b0 = sg * LY.SEG_BLOCKS
                    nbs = fx.min(fx.max(nb - b0, fx.Int32(0)), fx.Int32(LY.SEG_BLOCKS))
                    topk = sel_count(nbs)
                    item_idx = [
                        b0 + tid + THREADS * j_ for j_ in range_constexpr(ITEMS)
                    ]  # interleaved
                    item_ok = [i < nb for i in item_idx]
                    last = fx.max(nb - 1, fx.Int32(0))
                    item_loc = [kv_slot(bt, fx.min(i, last) * 4) for i in item_idx]
                    # nb == 0: nothing to select; poll a pair this layer already published instead of ilog[-1]
                    ilog = (nb > 0).select(
                        mb(layer, "ilog") + fx.Int64(t) * (MAXB * 8),
                        mb(layer, "qi"),
                    )
                    got = poll([(ilog, fx.min(i, last), 1) for i in item_idx], ITEMS)
                    item_keys = [okey(got[jj][0]) for jj in range(ITEMS)]
                    sel = mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
                    cs = t * NSEG + sg
                    if nseg == 1:
                        radix_topk(
                            item_keys,
                            item_ok,
                            topk,
                            lambda slot, jj: put_sel(
                                sel, slot, item_idx[jj], item_loc[jj]
                            ),
                        )
                        if tid == 0:
                            put(sel, 1024, topk)
                    else:
                        ck = mb(layer, "cand_k")
                        cbl = mb(layer, "cand_bl")

                        def emit(slot, jj):
                            put(ck, cs * 512 + slot, got[jj][0])
                            put_sel(
                                cbl + fx.Int64(cs * 512 * 16),
                                slot,
                                item_idx[jj],
                                item_loc[jj],
                            )

                        radix_topk(item_keys, item_ok, topk, emit)
                    gpu.barrier()
                    _ = yield [fx.Int32(0)]

            def stage_qsa_merge_select(layer):
                """Long contexts: CTA sel2_cta0 + t merges the segment top-512s of row t (one candidate per
                (segment, thread)) into its top-512 -> sel[t]. Traced for segment-count tiers up to the build's
                NSEG; a row takes the narrowest tier its segments fit in."""
                SEL2 = LY.sel2_cta0(NT)

                def merge(t, nb, nseg, n):
                    # segment i holds min(512, its block count) candidates (known without polling cand_n)
                    cnt = [
                        sel_count(fx.max(nb - i * LY.SEG_BLOCKS, fx.Int32(0)))
                        for i in range(n)
                    ]
                    item_ok = [(i < nseg) & (tid < cnt[i]) for i in range(n)]
                    # invalid items poll candidate 0 of segment 0 (always present)
                    cidx = [
                        item_ok[i].select((t * NSEG + i) * 512 + tid, t * NSEG * 512)
                        for i in range(n)
                    ]
                    ck = mb(layer, "cand_k")
                    cbl = mb(layer, "cand_bl")
                    got = poll(
                        [(ck, c, 1) for c in cidx] + [(cbl, c * 2, 2) for c in cidx],
                        2 * n,
                    )
                    item_keys = [okey(got[i][0]) for i in range(n)]
                    blks = [got[n + i][0] for i in range(n)]
                    locs = [got[n + i][1] for i in range(n)]
                    sel = mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
                    radix_topk(
                        item_keys,
                        item_ok,
                        fx.Int32(512),
                        lambda slot, jj: put_sel(sel, slot, blks[jj], locs[jj]),
                    )
                    if tid == 0:
                        put(sel, 1024, fx.Int32(512))
                    gpu.barrier()

                if bid >= SEL2:
                    t = bid - SEL2
                    nb = (req_p0(t // L) + t % L + 1) // 4
                    nseg = (nb + LY.SEG_BLOCKS - 1) // LY.SEG_BLOCKS
                    for k_ in range_constexpr(len(MERGE_TIERS)):
                        lo = 1 if k_ == 0 else MERGE_TIERS[k_ - 1]
                        if (nseg > lo) & (nseg <= MERGE_TIERS[k_]):
                            merge(t, nb, nseg, MERGE_TIERS[k_])

            def attn_task(layer, t, c, task, is_blk):
                """Split flash-decode on MFMA: task (token t, chunk c of 64 selected tokens) -> partial (o, m, l) of all
                16 heads in part slot `task`; waves [4 kvh, 4 kvh + 4) serve kv head kvh. K / V of the KV cache are
                FP8 (unit scales), widened to bf16 in LDS; batch tokens of the row's request (pos >= pos0) come from
                kvnew (the values the cache holds). `is_blk` (trace time): a chunk of 16 selected blocks; else the
                tail chunk (the <= 3 tokens of the incomplete last block, c = 32)."""
                r = t // L
                pos0 = req_p0(r)
                bt = bt_row(layer, LY.P_BT, LY.P_BT_STRIDE, r)
                pos = pos0 + t % L
                seq = pos + 1
                sel = mb(layer, "sel") + fx.Int64(t) * (LY.SEL_STRIDE * 8)
                j = tid // 8
                ch = tid % 8
                qmb = mb(layer, "q")
                QW = LY.QSA_HQ * LY.QSA_D // 2  # q words of a row
                nsel = sel_count(seq // 4)
                qspec = [
                    (qmb, t * QW + tid + i * THREADS, 1) for i in range(QW // THREADS)
                ]
                NQS = len(qspec)
                if const_expr(is_blk):
                    si = c * 16 + j // 4
                    got = poll(qspec + [(sel, fx.min(si, 511) * 2, 2, si < nsel)])
                else:
                    got = poll(qspec)
                for i in range_constexpr(NQS):
                    pq = tid + i * THREADS
                    hd = pq // 128
                    lds_st(
                        xi,
                        ATT_Q_OFF
                        + ((hd // LY.QSA_GROUP) * 16 + hd % LY.QSA_GROUP) * ATT_KS
                        + pq % 128,
                        got[i][0],
                    )
                # rows GROUP .. 15 of each KV head's Q tile are zero
                NZ = LY.QSA_HKV * (16 - LY.QSA_GROUP) * 128
                for i in range_constexpr((NZ + THREADS - 1) // THREADS):
                    z = tid + i * THREADS
                    if z < NZ:
                        zr = z // 128
                        lds_st(
                            xi,
                            ATT_Q_OFF
                            + (
                                (zr // (16 - LY.QSA_GROUP)) * 16
                                + LY.QSA_GROUP
                                + zr % (16 - LY.QSA_GROUP)
                            )
                            * ATT_KS
                            + z % 128,
                            fx.Int32(0),
                        )
                if const_expr(is_blk):
                    tok = got[NQS][0] * 4 + j % 4
                    valid = si < nsel
                    locv = got[NQS][1] + j % 4
                else:
                    tok = (seq // 4) * 4 + j
                    valid = tok < seq
                    locv = kv_slot(bt, fx.min(tok, seq - 1))
                tokc = fx.min(fx.max(tok, fx.Int32(0)), seq - 1)

                # thread ch holds dims 16 (ch + 8 q) .. + 16 of its K / V rows (16-byte FP8 or 32-byte bf16
                # chunks)
                def kv_words(kvh, v, q):
                    """Chunk q of the K (v 0) / V (v 1) row as 8 words of bf16 pairs."""
                    a = kv_addr(layer, locv, kvh, v) + fx.Int64((ch + 8 * q) * 16 * KVE)
                    if const_expr(KV_BF16):
                        w0 = fx.Vector(global_load(a, 4))
                        w1 = fx.Vector(global_load(a + fx.Int64(16), 4))
                        return [w0[e] for e in range(4)] + [w1[e] for e in range(4)]
                    w = fx.Vector(global_load(a, 4))
                    return [x for e in range(4) for x in fp8x4_bf16(w[e])]

                # an invalid token's row is zero (its slot may be the null block, whose bytes other caches
                # sharing the page may leave NaN: 0 * NaN in P V)
                kw = []
                vw = []
                for kvh in range_constexpr(LY.QSA_HKV):
                    kw.append(
                        [
                            [valid.select(w, fx.Int32(0)) for w in kv_words(kvh, 0, q)]
                            for q in range(2)
                        ]
                    )
                    vw.append(
                        [
                            [valid.select(w, fx.Int32(0)) for w in kv_words(kvh, 1, q)]
                            for q in range(2)
                        ]
                    )
                if valid & (tokc >= pos0):
                    kvnew = mb(layer, "kvnew")
                    tb = r * L + tokc - pos0
                    KVW = 2 * LY.QSA_HKV * LY.QSA_D // 2
                    for kvh in range_constexpr(LY.QSA_HKV):
                        kn = poll(
                            [
                                (
                                    kvnew,
                                    tb * KVW + kvh * 128 + (ch + 8 * q) * 8 + 2 * hf,
                                    2,
                                )
                                for q in range(2)
                                for hf in range(4)
                            ]
                        )
                        vn = poll(
                            [
                                (
                                    kvnew,
                                    tb * KVW
                                    + LY.QSA_HKV * 128
                                    + kvh * 128
                                    + (ch + 8 * q) * 8
                                    + 2 * hf,
                                    2,
                                )
                                for q in range(2)
                                for hf in range(4)
                            ]
                        )
                        kw[kvh] = [
                            [x for hf in range(4) for x in kn[q * 4 + hf]]
                            for q in range(2)
                        ]
                        vw[kvh] = [
                            [x for hf in range(4) for x in vn[q * 4 + hf]]
                            for q in range(2)
                        ]
                for kvh in range_constexpr(LY.QSA_HKV):
                    for q in range_constexpr(2):
                        for e in range_constexpr(8):
                            lds_st(
                                xi,
                                ATT_OFF
                                + kvh * ATT_KV_WORDS
                                + j * ATT_KS
                                + (ch + 8 * q) * 8
                                + e,
                                kw[kvh][q][e],
                            )
                if ch == 0:
                    lds_st(
                        xi,
                        ATT_M_OFF + 64 + j,
                        valid.select(fx.Int32(1), fx.Int32(0)),
                    )
                gpu.barrier()
                # ---- S = Q K^T (MFMA): wave -> (kv head, 16-token tile), full 256 dims
                kvw = wave // 4
                nt_ = wave % 4
                cacc = fx.Vector.filled(4, 0.0, fx.Float32)
                for ks in range_constexpr(8):
                    dw = ks * 16 + (lane // 16) * 4
                    a = fx.ptr_load(
                        xs + (ATT_Q_OFF + (kvw * 16 + lane % 16) * ATT_KS + dw),
                        result_type=v4f,
                    ).bitcast(fx.BFloat16)
                    bk = fx.ptr_load(
                        xs
                        + (
                            ATT_OFF
                            + kvw * ATT_KV_WORDS
                            + (nt_ * 16 + lane % 16) * ATT_KS
                            + dw
                        ),
                        result_type=v4f,
                    ).bitcast(fx.BFloat16)
                    cacc = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, bk, cacc])
                    )
                for i in range_constexpr(4):
                    lds_st(
                        xs,
                        ATT_S_OFF
                        + kvw * 1024
                        + (4 * (lane // 16) + i) * 64
                        + nt_ * 16
                        + lane % 16,
                        cacc[i],
                    )
                gpu.barrier()
                # ---- V^T into the K regions (K is dead), softmax of the 2 x 16 (padded) head rows -> P (bf16)
                for kvh in range_constexpr(LY.QSA_HKV):
                    for q in range_constexpr(2):
                        for e in range_constexpr(8):
                            lo_, hi_ = bf2_f32(vw[kvh][q][e])
                            for k_, val in ((0, lo_), (1, hi_)):
                                fx.ptr_store(
                                    val.to(fx.BFloat16),
                                    xb
                                    + (
                                        (ATT_OFF + kvh * ATT_KV_WORDS) * 2
                                        + ((ch + 8 * q) * 16 + 2 * e + k_) * ATT_VS
                                        + j
                                    ),
                                )
                okv = lds_ld(xi, ATT_M_OFF + 64 + lane) != 0
                for r_ in range_constexpr(4):
                    row = wave + 8 * r_  # (kvh, head) row: kvh = row // 16
                    hl = row % 16
                    sv = lds_ld(xs, ATT_S_OFF + row * 64 + lane) * (1.0 / 16.0)
                    live = okv & (hl < LY.QSA_GROUP)
                    sv = live.select(sv, fx.Float32(NEG_INF))
                    mx = sv
                    for off in (32, 16, 8, 4, 2, 1):
                        mx = _xred(mx, off, fx.max)
                    pv = live.select(_exp(sv - mx), fx.Float32(0.0))
                    sm = wave_sum(pv)
                    fx.ptr_store(
                        pv.to(fx.BFloat16),
                        xb + (ATT_P_OFF * 2 + row * ATT_VS + lane),
                    )
                    if (lane == 0) & (hl < LY.QSA_GROUP):
                        hh = (row // 16) * LY.QSA_GROUP + hl
                        lds_st(xs, ATT_M_OFF + hh, mx)
                        lds_st(xs, ATT_M_OFF + LY.QSA_HQ + hh, sm)
                gpu.barrier()
                # ---- O = P V (MFMA): wave -> (kv head, 64 dims)
                part = mb(layer, "part")
                pbase = task * LY.PART_STRIDE
                for t2 in range_constexpr(4):
                    n0 = nt_ * 64 + t2 * 16
                    oacc = fx.Vector.filled(4, 0.0, fx.Float32)
                    for ks in range_constexpr(2):
                        ke = ks * 32 + (lane // 16) * 8
                        a = fx.ptr_load(
                            xs
                            + (ATT_P_OFF + ((kvw * 16 + lane % 16) * ATT_VS + ke) // 2),
                            result_type=v4f,
                        ).bitcast(fx.BFloat16)
                        bv = fx.ptr_load(
                            xs
                            + (
                                ATT_OFF
                                + kvw * ATT_KV_WORDS
                                + ((n0 + lane % 16) * ATT_VS + ke) // 2
                            ),
                            result_type=v4f,
                        ).bitcast(fx.BFloat16)
                        oacc = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, bv, oacc])
                        )
                    if lane < 4 * LY.QSA_GROUP:  # rows (heads) 4 (lane // 16) + i < 8
                        for i in range_constexpr(4):
                            put(
                                part,
                                pbase
                                + (kvw * LY.QSA_GROUP + 4 * (lane // 16) + i) * LY.QSA_D
                                + n0
                                + lane % 16,
                                oacc[i],
                            )
                if tid < 2 * LY.QSA_HQ:
                    put(
                        part,
                        pbase + LY.QSA_HQ * LY.QSA_D + tid,
                        lds_ld(xs, ATT_M_OFF + tid),
                    )
                gpu.barrier()

            def stage_qsa_attn(layer):
                """The 32 block chunks of every token (task (t, c) -> part slot t * ATT_TASKS + c)."""
                NTASK = NT * LY.ATT_BLK_TASKS
                nloop = (NTASK - bid + G - 1) // G
                for it, _c in range(fx.Int32(0), nloop, 1, init=[fx.Int32(0)]):
                    it = fx.Int32(it)
                    task = bid + it * G
                    t = task // LY.ATT_BLK_TASKS
                    c = task % LY.ATT_BLK_TASKS
                    attn_task(layer, t, c, t * LY.ATT_TASKS + c, True)
                    _ = yield [fx.Int32(0)]

            def stage_qsa_tail(layer):
                """The tail chunk of token t (part slot t * ATT_TASKS + 32) on CTA tail_base + t: it needs only q and
                kvnew / the KV cache, not the selection."""
                tt = placed(LY.tail_base(R, NT))
                if tt < NT:
                    attn_task(
                        layer,
                        tt,
                        LY.ATT_BLK_TASKS,
                        tt * LY.ATT_TASKS + LY.ATT_BLK_TASKS,
                        False,
                    )

            def stage_qsa_merge(layer):
                """Task (token, head): combine the chunk partials, sigmoid gate -> og."""
                qp = mb(layer, "qp")
                NTASK = NT * LY.MERGE_TASKS
                MG = G
                nloop = (NTASK - bid + MG - 1) // MG
                for it, _c in range(fx.Int32(0), nloop, 1, init=[fx.Int32(0)]):
                    it = fx.Int32(it)
                    task = bid + it * MG
                    t = task // LY.MERGE_TASKS
                    h = task % LY.MERGE_TASKS
                    part = mb(layer, "part")
                    NC = LY.ATT_CHUNKS
                    tb = t * LY.ATT_TASKS * LY.PART_STRIDE
                    if tid < NC:
                        pb = tb + tid * LY.PART_STRIDE + LY.QSA_HQ * LY.QSA_D
                        ml = poll([(part, pb + h, 1), (part, pb + LY.QSA_HQ + h, 1)])
                        lds_st(xs, OUTS + tid, ml[0][0].bitcast(fx.Float32))
                        lds_st(xs, OUTS + 64 + tid, ml[1][0].bitcast(fx.Float32))
                    gpu.barrier()
                    if tid < LY.QSA_D:
                        d = tid
                        M = lds_ld(xs, OUTS)
                        for cc in range_constexpr(1, NC):
                            M = fx.max(M, lds_ld(xs, OUTS + cc))
                        Ls = fx.Float32(0.0)
                        O = fx.Float32(0.0)
                        got = poll(
                            [
                                (part, tb + cc * LY.PART_STRIDE + h * LY.QSA_D + d, 1)
                                for cc in range(NC)
                            ]
                            + [
                                (
                                    qp,
                                    t * (LY.QP_ROWS // 2)
                                    + (h * 2 * LY.QSA_D + LY.QSA_D + d) // 2,
                                    1,
                                )
                            ],
                            NC + 1,
                        )
                        for cc in range_constexpr(NC):
                            mc = lds_ld(xs, OUTS + cc)
                            wgt = (mc > NEG_INF * 0.5).select(
                                _exp(mc - M), fx.Float32(0.0)
                            )
                            Ls = Ls + wgt * lds_ld(xs, OUTS + 64 + cc)
                            O = O + wgt * got[cc][0].bitcast(fx.Float32)
                        glo, ghi = bf2_f32(got[NC][0])
                        gt = (d % 2 == 0).select(glo, ghi)
                        og = bf_round(O * _rcp(Ls)) * bf_round(sigmoid(gt))
                        fx.ptr_store(og.to(fx.BFloat16), xb + ((OUTS + 128) * 2 + tid))
                    gpu.barrier()
                    if tid < LY.QSA_D // 2:
                        put(
                            mb(layer, "og"),
                            t * (LY.QSA_OUT_K // 2) + h * (LY.QSA_D // 2) + tid,
                            lds_ld(xi, OUTS + 128 + tid),
                        )
                    gpu.barrier()
                    _ = yield [fx.Int32(0)]

            # ---- PLE (the PLE layer's block before its decoder) and the MTP draft's input fusion
            def stage_ple_emb():
                """Prelude, CTA G - S + t (row t: request t // L, step t % L): the row's 16 n-gram ids as vLLM's
                `_ple_ngram_ids_kernel` hashes them (the token and its predecessors, from the step or the request's
                n-gram context, an EOS ending the history), then the bf16 n-gram embedding rows -> G_PLE_EMB[t], which
                the next launch's PLE projects."""
                PRE0 = G - NT
                if bid >= PRE0:
                    t = bid - PRE0
                    r = t // L
                    j = t % L
                    r_ids = _rsrc(ptr(GI, LY.G_INPUT_IDS))
                    r_ctx = _rsrc(ptr(GI, LY.G_NGRAM_CTX))
                    r_meta = _rsrc(ptr(GI, LY.G_NGRAM_META))

                    def ld64(i):
                        w = fx.Vector(
                            bo.buffer_load(r_meta, i * 2, vec_width=2, dtype=T.i32)
                        )
                        return (fx.Int64(w[1]) << 32) | fx.Int64(fx.Uint32(w[0]))

                    def tok(k):
                        """Token k of request r's step (k < 0: its n-gram context, newest last)."""
                        from_ids = ld32(r_ids, r * L + fx.max(k, fx.Int32(0)))
                        from_ctx = ld32(
                            r_ctx,
                            r * LY.NGRAM_CTX + fx.max(k + LY.NGRAM_CTX, fx.Int32(0)),
                        )
                        return fx.Int64((k >= 0).select(from_ids, from_ctx))

                    if tid < LY.NGRAM_HEADS:
                        eos = ld64(3)
                        c1 = tok(j - 1)
                        c2 = (c1 == eos).select(eos, tok(j - 2))
                        mixed = (tok(j) * ld64(0)) ^ (c1 * ld64(1))
                        mixed3 = mixed ^ (c2 * ld64(2))
                        m = (tid < LY.HEADS_PER_NGRAM).select(mixed, mixed3)
                        size = ld64(4 + tid)
                        rem = m % size  # truncated, as Triton's
                        rem = (rem < 0).select(rem + size, rem)
                        nid = rem + ld64(4 + LY.NGRAM_HEADS + tid)
                        lds_st(xi, PREP_OFF + 2 * tid, fx.Int32(nid))
                        lds_st(xi, PREP_OFF + 2 * tid + 1, fx.Int32(nid >> 32))
                    gpu.barrier()
                    r_emb = _rsrc(ptr(GI, LY.G_PLE_EMB))
                    DW = LY.NGRAM_DIM // 2  # dwords a row (64: a lane each)
                    for rr in range_constexpr((LY.NGRAM_HEADS + WAVES - 1) // WAVES):
                        hd = wave + WAVES * rr
                        if hd < LY.NGRAM_HEADS:
                            lo = _uniform(lds_ld(xi, PREP_OFF + 2 * hd))
                            hi = _uniform(lds_ld(xi, PREP_OFF + 2 * hd + 1))
                            row = ptr(GI, LY.G_NGRAM_W) + (
                                (fx.Int64(hi) << 32) | fx.Int64(fx.Uint32(lo))
                            ) * (LY.NGRAM_DIM * 2)
                            w = fx.Int32(
                                bo.buffer_load(
                                    _rsrc(row), lane, vec_width=1, dtype=T.i32
                                )
                            )
                            bo.buffer_store(
                                w, r_emb, t * (LY.PLE_DIM // 2) + hd * DW + lane
                            )
                    gpu.barrier()

            def stage_ple_proj():
                """[key; value] = kv_proj emb[t] (the prelude's rows): 640 row groups (<= 3 a CTA) -> mailbox ple_kv."""
                emb = ptr(GI, LY.G_PLE_EMB)
                act_gemm(
                    lambda h: stage_bf16_global(
                        emb, KH, ACT, S_ACT, row_elems=HIDDEN, elem0=h * KH
                    ),
                    _rsrc(ptr(0, LY.P_PLE_KV)),
                    (LY.PLE_RG + G - 1) // G,
                    lambda i: fx.min(bid + i * G, LY.PLE_RG - 1),
                    emit_bf_rows(
                        mb(0, "ple_kv"),
                        LY.PLE_ROWS // 2,
                        valid=lambda i: bid + i * G < LY.PLE_RG,
                    ),
                )

            def stage_ple_apply(src):
                """Every CTA, token by token: the 4 branch gates (in every CTA), the gated value and its group norm
                (vLLM's `ple_gate`); then the dilated short conv of channels [32 bid, 32 bid + 32) over the step's
                tokens on the request's state (vLLM's `ple_conv`, spec mode: from the window at the last accepted
                token, the window after the step written back in place) -> mailbox ple_h[t] = H + bf16(gated +
                silu(conv)) with its sum-of-squares partials (64 a (row, branch))."""
                kv = mb(0, "ple_kv")
                NQ = HC_DIM // 4 // THREADS  # quads a thread: quad i lies in branch i
                assert NQ == HC
                js = [tid + i * THREADS for i in range(NQ)]
                c0 = bid * LY.PLE_CH
                PO = W0  # [S][96]: gated, normed, H of this CTA's 32 channels
                PH = PO + NT * 96  # [S][32] the PLE output
                assert PH + NT * 32 <= TAIL_OFF

                def ldw(slot, j):
                    return (
                        fx.Vector(
                            bo.buffer_load(
                                _rsrc(ptr(0, slot)), j * 2, vec_width=2, dtype=T.i32
                            )
                        )
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                    )

                wk = [ldw(LY.P_PLE_NK, j) for j in js]
                wq = [ldw(LY.P_PLE_NQ, j) for j in js]
                wc = [ldw(LY.P_PLE_NC, j) for j in js]

                def sq(v):
                    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]

                one = fx.Float32(1.0)
                for t in range_constexpr(NT):
                    hv = h_quads(src, [(t, j) for j in js])
                    got = poll(
                        [(kv, t * (LY.PLE_ROWS // 2) + j * 2, 2) for j in js]
                        + [(kv, t * (LY.PLE_ROWS // 2) + HC_DIM // 2 + tid * 2, 2)]
                    )
                    key = [
                        fx.Vector.from_elements(got[i], fx.Int32)
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                        for i in range(NQ)
                    ]
                    val = (
                        fx.Vector.from_elements(got[NQ], fx.Int32)
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                    )
                    tots = block_sums([sq(k) for k in key] + [sq(h_) for h_ in hv])
                    rk = [_rsq(x * (1.0 / HIDDEN) + EPS) for x in tots[:NQ]]
                    rq = [_rsq(x * (1.0 / HIDDEN) + EPS) for x in tots[NQ:]]
                    prods = []
                    for i in range_constexpr(NQ):
                        pr = fx.Float32(0.0)
                        for e in range_constexpr(4):
                            kn = bf_round(key[i][e] * rk[i] * (one + wk[i][e]))
                            qn = bf_round(hv[i][e] * rq[i] * (one + wq[i][e]))
                            pr = pr + bf_round(kn * qn)
                        prods.append(pr)
                    gs = block_sums(prods)
                    gv = []
                    for i in range_constexpr(NQ):
                        d = bf_round(bf_round(gs[i]) * (1.0 / HIDDEN**0.5))
                        mag = bf_round(
                            _rcp(_rsq(fx.max(fx.max(d, -d), fx.Float32(1.0e-6))))
                        )
                        sgn = (d > 0.0).select(
                            one, (d < 0.0).select(-one, fx.Float32(0.0))
                        )
                        g = bf_round(sigmoid(sgn * mag))
                        gv.append([bf_round(g * val[e]) for e in range(4)])
                    tc = block_sums([sq(g_) for g_ in gv])
                    rc = [_rsq(x * (1.0 / HIDDEN) + EPS) for x in tc]
                    for i in range_constexpr(NQ):
                        for e in range_constexpr(4):
                            li_ = js[i] * 4 + e - c0
                            if (li_ >= 0) & (li_ < LY.PLE_CH):
                                gvn = bf_round(gv[i][e] * rc[i] * (one + wc[i][e]))
                                lds_st(xs, PO + t * 96 + li_, gv[i][e])
                                lds_st(xs, PO + t * 96 + 32 + li_, gvn)
                                lds_st(xs, PO + t * 96 + 64 + li_, hv[i][e])
                gpu.barrier()
                if tid < LY.PLE_CH:
                    c = c0 + tid
                    cw = (
                        fx.Vector(
                            bo.buffer_load(
                                _rsrc(ptr(0, LY.P_PLE_CW)),
                                c * 2,
                                vec_width=2,
                                dtype=T.i32,
                            )
                        )
                        .bitcast(fx.BFloat16)
                        .to(fx.Float32)
                    )
                    r_sl = _rsrc(ptr(0, LY.P_PLE_SLOTS))
                    r_na = _rsrc(ptr(0, LY.P_PLE_NACC))
                    sl_stride = ptr_i32(0, LY.P_PLE_SLOT_STRIDE)
                    st_stride = ptr(0, LY.P_PLE_STATE_STRIDE)
                    SW = (
                        LY.PLE_STATE_LEN + L - 1
                    )  # the state window (vLLM: 9 + num_speculative_tokens)
                    for r_ in range_constexpr(R):
                        sid = _uniform(ld32(r_sl, r_ * sl_stride))
                        off = fx.min(
                            fx.max(_uniform(ld32(r_na, r_)) - 1, fx.Int32(0)),
                            fx.Int32(L - 1),
                        )
                        # vLLM's null block (a graph's pad request): no state read or write
                        r_st = rsrc_if(
                            ptr(0, LY.P_PLE_STATE) + fx.Int64(sid) * st_stride,
                            sid != 0,
                            SW * HC_DIM * 2,
                        )
                        olds = [
                            fx.Float32(
                                fx.BFloat16(
                                    bo.buffer_load(
                                        r_st,
                                        (off + h) * HC_DIM + c,
                                        vec_width=1,
                                        dtype=T.bf16,
                                    )
                                )
                            )
                            for h in range(LY.PLE_STATE_LEN)
                        ]
                        nrm = [
                            lds_ld(xs, PO + (r_ * L + j_) * 96 + 32 + tid)
                            for j_ in range(L)
                        ]
                        for j_ in range_constexpr(L):
                            t = r_ * L + j_
                            acc = fx.Float32(0.0)
                            for k in range_constexpr(LY.PLE_KS):
                                h = j_ + LY.PLE_DIL * k
                                tap = (
                                    olds[h]
                                    if h < LY.PLE_STATE_LEN
                                    else nrm[h - LY.PLE_STATE_LEN]
                                )
                                acc = acc + cw[k] * tap
                            cv = bf_round(acc)
                            co = bf_round(cv * sigmoid(cv))
                            ple = bf_round(lds_ld(xs, PO + t * 96 + tid) + co)
                            lds_st(
                                xs,
                                PH + t * 32 + tid,
                                bf_round(lds_ld(xs, PO + t * 96 + 64 + tid) + ple),
                            )
                        # the window after the step: [old from offset + 1 .. 8, the step's L conv inputs]
                        for i in range_constexpr(SW):
                            m_ = i + 1
                            v = (
                                olds[m_]
                                if m_ < LY.PLE_STATE_LEN
                                else nrm[m_ - LY.PLE_STATE_LEN]
                            )
                            bo.buffer_store(
                                fx.Float32(v).to(fx.BFloat16), r_st, i * HC_DIM + c
                            )
                gpu.barrier()
                NPP = NT * (LY.PLE_CH // 2)
                for q0 in range_constexpr(0, NPP, THREADS):
                    q = tid + q0
                    if q < NPP:
                        t = q // (LY.PLE_CH // 2)
                        p = q % (LY.PLE_CH // 2)
                        put_bf(
                            mb(0, "ple_h"),
                            t * (HC_DIM // 2) + c0 // 2 + p,
                            lds_ld(xs, PH + t * 32 + 2 * p),
                            lds_ld(xs, PH + t * 32 + 2 * p + 1),
                        )
                if wave == 0:
                    for t in range_constexpr(NT):
                        v = (lane < LY.PLE_CH).select(
                            lds_ld(xs, PH + t * 32 + fx.min(lane, LY.PLE_CH - 1)),
                            fx.Float32(0.0),
                        )
                        ss = wave_sum(v * v)
                        if lane == 0:
                            put(
                                mb(0, "ple_ssq"),
                                (t * 4 + c0 // HIDDEN) * LY.PLE_PARTS
                                + (c0 % HIDDEN) // LY.PLE_CH,
                                ss,
                            )
                gpu.barrier()

            def stage_mtp_fusion():
                """The MTP draft's input: H[t] = fc_embedding(norm_e(embed(token t))) (every branch) + fc_hidden(
                norm_h(hidden[t]) of the branch) -> mailbox mtp_h (+ sum-of-squares partials). CTA rg < 128: output rows
                [16 rg, 16 rg + 16) of both projections, the Gemma-normalized activation rows staged per K phase."""
                if bid < LY.OUT_RG:
                    rg = bid
                    EMB_TOK = OUTS  # [S] token ids
                    MF_RS = OUTS + 32  # [S] embedding rstd, [S] hidden rstd
                    MF_E = ACT + NT * S_ACT  # [S][16] bf16-rounded fc_embedding outputs
                    assert MF_E + NT * 16 <= TAIL_OFF
                    r_ids = _rsrc(ptr(GI, LY.G_INPUT_IDS))
                    if tid < NT:
                        lds_st(xi, EMB_TOK + tid, ld32(r_ids, tid))
                    gpu.barrier()
                    emb_w = ptr(GI, LY.G_EMBED_W)
                    hin = ptr(GI, LY.G_MTP_HIN)

                    def erow(t):
                        return emb_w + fx.Int64(lds_ld(xi, EMB_TOK + t)) * (HIDDEN * 2)

                    def hrow(t):
                        return hin + fx.Int64(t) * (HC_DIM * 2)

                    def quad(addr):
                        w = fx.Vector.from_elements(global_load(addr, 2), fx.Int32)
                        return w.bitcast(fx.BFloat16).to(fx.Float32)

                    # rstd of every embedding and hidden row: a wave a row
                    for t0 in range_constexpr(0, NT, WAVES):
                        t = t0 + wave
                        if t < NT:
                            ae = fx.Float32(0.0)
                            for i in range_constexpr(HIDDEN // 4 // 64):
                                v = quad(erow(t) + fx.Int64((lane + 64 * i) * 8))
                                ae = (
                                    ae
                                    + v[0] * v[0]
                                    + v[1] * v[1]
                                    + v[2] * v[2]
                                    + v[3] * v[3]
                                )
                            ah = fx.Float32(0.0)
                            for i in range_constexpr(HC_DIM // 4 // 64):
                                v = quad(hrow(t) + fx.Int64((lane + 64 * i) * 8))
                                ah = (
                                    ah
                                    + v[0] * v[0]
                                    + v[1] * v[1]
                                    + v[2] * v[2]
                                    + v[3] * v[3]
                                )
                            ae, ah = wave_sum(ae), wave_sum(ah)
                            if lane == 0:
                                lds_st(xs, MF_RS + t, _rsq(ae * (1.0 / HIDDEN) + EPS))
                                lds_st(
                                    xs, MF_RS + NT + t, _rsq(ah * (1.0 / HC_DIM) + EPS)
                                )
                    gpu.barrier()

                    def staged(row_of, rs0, w_slot, w0):
                        """stage_phase(h): ACT [S][KH] := bf16(x[t][K0 + k] rstd[t] (1 + w[w0 + K0 + k])), K0 = h KH."""
                        r_w = _rsrc(ptr(GI, w_slot))
                        nq = KH // 4

                        def phase(h):
                            tot = NT * nq
                            for i in range_constexpr((tot + THREADS - 1) // THREADS):
                                q = fx.min(tid + i * THREADS, tot - 1)
                                t = q // nq
                                k = h * KH + (q % nq) * 4
                                x = quad(row_of(t) + fx.Int64(k * 2))
                                w = (
                                    fx.Vector(
                                        bo.buffer_load(
                                            r_w, (w0 + k) // 2, vec_width=2, dtype=T.i32
                                        )
                                    )
                                    .bitcast(fx.BFloat16)
                                    .to(fx.Float32)
                                )
                                rs = lds_ld(xs, rs0 + t)
                                y = [
                                    bf_round(x[e] * rs * (fx.Float32(1.0) + w[e]))
                                    for e in range(4)
                                ]
                                o = ACT + t * S_ACT + (q % nq) * 2
                                lds_st(xi, o, bf16_pair(y[0], y[1]))
                                lds_st(xi, o + 1, bf16_pair(y[2], y[3]))
                            gpu.barrier()

                        return phase

                    def emit_e(i, rg_):
                        for q0 in range_constexpr(0, 16 * NT, THREADS):
                            q = tid + q0
                            if q < 16 * NT:
                                lds_st(
                                    xs,
                                    MF_E + q,
                                    bf_round(red_rows(0, WAVES, q % 16, q // 16)),
                                )

                    act_gemm(staged(erow, MF_RS, LY.G_MTP_NE, 0), _rsrc(ptr(GI, LY.G_MTP_FE)), 1,
                             lambda i: rg, emit_e)  # fmt: skip
                    for b in range_constexpr(HC):

                        def emit_h(i, rg_, b=b):
                            for q0 in range_constexpr(0, 8 * NT, THREADS):
                                q = tid + q0
                                if q < 8 * NT:
                                    t = q // 8
                                    p = q % 8
                                    o = [
                                        bf_round(
                                            lds_ld(xs, MF_E + t * 16 + 2 * p + e)
                                            + bf_round(red_rows(0, WAVES, 2 * p + e, t))
                                        )
                                        for e in range(2)
                                    ]
                                    put_bf(
                                        mb(0, "mtp_h"),
                                        t * (HC_DIM // 2)
                                        + (b * HIDDEN + 16 * rg) // 2
                                        + p,
                                        o[0],
                                        o[1],
                                    )
                                    ss = o[0] * o[0] + o[1] * o[1]
                                    for off_ in (4, 2, 1):
                                        ss = _xred(ss, off_, lambda a_, c_: a_ + c_)
                                    if p == 0:
                                        put(
                                            mb(0, "mtp_ssq"),
                                            (t * 4 + b) * LY.NPART + rg,
                                            ss,
                                        )

                        act_gemm(
                            staged(lambda t, b=b: hrow(t) + fx.Int64(b * HIDDEN * 2), MF_RS + NT,
                                   LY.G_MTP_NH, b * HIDDEN),
                            _rsrc(ptr(GI, LY.G_MTP_FH)), 1, lambda i: rg, emit_h,
                        )  # fmt: skip

            # ---- layer program
            def load_state_tables(layer):
                """Per-request tables of a GDN layer (every CTA): the state slots of vLLM's speculative layout (the
                layer's KV cache group's). Request r starts from slot state_indices[r, num_accepted - 1], row
                t = (r, j) stores its state to state_indices[r, j], and the conv window of slot
                state_indices[r, 0] starts at num_accepted - 1 (0 for a decode step)."""
                gpu.barrier()  # the previous layer's readers are done
                r_sidx = _rsrc(ptr(layer, LY.P_SIDX))
                if tid < R:
                    nacc = fx.Int32(
                        bo.buffer_load(
                            _rsrc(ptr(GI, LY.G_NACC)), tid, vec_width=1, dtype=T.i32
                        )
                    )
                    okacc = (nacc >= 1) & (nacc <= SIDX_ROW)
                    acc1 = fx.max(fx.min(nacc, SIDX_ROW), fx.Int32(1)) - 1
                    src_ = fx.Int32(
                        bo.buffer_load(
                            r_sidx, tid * SIDX_ROW + acc1, vec_width=1, dtype=T.i32
                        )
                    )
                    lds_st(xi, RQ_MS + tid, okacc.select(src_, fx.Int32(-1)))
                    cs_ = fx.Int32(
                        bo.buffer_load(r_sidx, tid * SIDX_ROW, vec_width=1, dtype=T.i32)
                    )
                    lds_st(xi, RQ_CS + tid, okacc.select(cs_, fx.Int32(-1)))
                    lds_st(
                        xi,
                        RQ_OFF + tid,
                        fx.min(acc1, fx.Int32(CONV_LEN - (LY.CONV_K - 1))),
                    )
                if tid < NT:
                    lds_st(
                        xi,
                        RQ_DST + tid,
                        fx.Int32(
                            bo.buffer_load(
                                r_sidx,
                                (tid // L) * SIDX_ROW + tid % L,
                                vec_width=1,
                                dtype=T.i32,
                            )
                        ),
                    )
                gpu.barrier()

            tid0 = fx.thread_idx.x
            if const_expr("att" in plan):
                # per-request tables (every CTA): rope positions of the rows, the first logical position of the
                # requests, prefix sums of the index-score tiles and of the selection tasks
                r_pos = _rsrc(ptr(GI, LY.G_POS))
                pos_stride = ptr_i32(GI, LY.G_POS_STRIDE)
                if tid < 3 * NT:
                    a_ = tid // NT
                    t_ = tid % NT
                    lds_st(xi, POS3 + tid, ld32(r_pos, (a_ * pos_stride + t_) * 2))
                if tid < R:
                    # a graph's pad requests (sequence length 0) work at position 0 and store nothing
                    sl_ = ld32(_rsrc(ptr(GI, LY.G_SEQ)), tid)
                    lds_st(xi, RQ_P0 + tid, fx.max(sl_ - L, fx.Int32(0)))
                gpu.barrier()
                if tid == 0:
                    acc_ = fx.Int32(0)
                    for r_ in range_constexpr(R):
                        lds_st(xi, SC_PFX + r_, acc_)
                        acc_ = acc_ + ((lds_ld(xi, RQ_P0 + r_) + L) // 4 + 15) // 16
                    lds_st(xi, SC_PFX + R, acc_)
                    acc_ = fx.Int32(0)
                    for t_ in range_constexpr(NT):
                        lds_st(xi, SL_PFX + t_, acc_)
                        nb_ = (lds_ld(xi, RQ_P0 + t_ // L) + t_ % L + 1) // 4
                        acc_ = acc_ + fx.max(
                            (nb_ + LY.SEG_BLOCKS - 1) // LY.SEG_BLOCKS, fx.Int32(1)
                        )
                    lds_st(xi, SL_PFX + NT, acc_)
                gpu.barrier()
            if const_expr(prelude):
                stage_ple_emb()
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
            src = ("global", h_in, "global", ptr(GI, LY.G_HIN_SSQ), LY.NPART)
            if const_expr(front == "ple"):
                stage_ple_proj()
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
                stage_ple_apply(src)
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
                src = ("mb", mb(0, "ple_h"), "mb", mb(0, "ple_ssq"), LY.PLE_PARTS)
            elif const_expr(front == "mtp"):
                stage_mtp_fusion()
                tid = fresh(tid0)
                lane = tid % 64
                wave = tid // 64
                src = ("mb", mb(0, "mtp_h"), "mb", mb(0, "mtp_ssq"), LY.NPART)
            gpu.barrier()
            for li in range_constexpr(n_layers):
                if const_expr(plan[li] == "att"):
                    stage_mix(
                        li,
                        "a",
                        src,
                        LY.P_HCA_NORM,
                        LY.P_HCA_DOWN,
                        LY.P_HCA_UP,
                        base=LY.MIXA_BASE + LY.mix_shift(mix_branch(src)),
                    )
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    # the tail after the selection stages, so a CTA's scores / select tasks never wait for its tail
                    for stage in (
                        stage_qsa_proj,
                        stage_qsa_prep,
                        stage_qsa_scores,
                        stage_qsa_select,
                        stage_qsa_merge_select,
                        stage_qsa_tail,
                        stage_qsa_attn,
                        stage_qsa_merge,
                    ):
                        stage(li)
                        tid = fresh(tid0)
                        lane = tid % 64
                        wave = tid // 64
                    stage_out_proj(li, src, kind="att")
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                elif const_expr(plan[li] == "qsa"):
                    gpu.barrier()
                    stage_out_proj(li, src, (blk, gate, inj))
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                elif const_expr(plan[li] == "moe"):
                    stage_combine_ext(li, src, blk, inj)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                elif const_expr(plan[li] == "gdn"):
                    stage_mix(
                        li,
                        "a",
                        src,
                        LY.P_HCA_NORM,
                        LY.P_HCA_DOWN,
                        LY.P_HCA_UP,
                        base=LY.MIXA_BASE + LY.mix_shift(mix_branch(src)),
                    )
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    load_state_tables(li)
                    stage_in_proj(li)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    stage_core(li)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    stage_out_proj(li, src)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                if const_expr(plan[li] == "mix"):
                    # the next (QSA) layer's attention mix: block input and injection logits to vLLM
                    stage_mix(
                        li,
                        "a",
                        src,
                        LY.P_HCA_NORM,
                        LY.P_HCA_DOWN,
                        LY.P_HCA_UP,
                        x_out=xout,
                        base=LY.MIXA_BASE + LY.mix_shift(mix_branch(src)),
                    )
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    if (bid == 0) & (tid < 4 * NT):
                        gp = poll(
                            [
                                (mb(li, "a.injp"), s_ * NT * 4 + tid, 1)
                                for s_ in range(mix_ks(src))
                            ]
                        )
                        gsum = gp[0][0].bitcast(fx.Float32)
                        for s_ in range_constexpr(1, mix_ks(src)):
                            gsum = gsum + gp[s_][0].bitcast(fx.Float32)
                        bo.buffer_store(gsum, _rsrc(injout), tid)
                else:
                    h1 = ("mb", mb(li, "h1"), "mb", mb(li, "h1ssq"), LY.NPART)
                    pk = (
                        "att" if plan[li] == "att" else "gdn"
                    )  # placement of the stages after out_proj
                    mbase = LY.mixm_base(NT, pk) + LY.mix_shift(mix_branch(h1))
                    stage_mix(
                        li,
                        "m",
                        h1,
                        LY.P_HCM_NORM,
                        LY.P_HCM_DOWN,
                        LY.P_HCM_UP,
                        base=mbase,
                    )
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    stage_router(li, LY.router_base(NT, mix_branch(h1), pk))
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    stage_gate_up(li)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    stage_down(li, h1, li == n_out - 1)
                    tid = fresh(tid0)
                    lane = tid % 64
                    wave = tid // 64
                    src = ("mb", mb(li, "h2"), "mb", mb(li, "h2ssq"), LY.NPART)
            if const_expr(final_mix):
                # the model-level hyper-connection mixer (no combine): row n_layers + 1 holds its weights
                stage_mix(
                    n_layers + 1,
                    "a",
                    src,
                    LY.P_HCA_NORM,
                    LY.P_HCA_DOWN,
                    LY.P_HCA_UP,
                    x_out=ptr(GI, LY.G_FIN_OUT),
                    base=LY.MIXA_BASE,
                )

    @flyc.jit
    def launch(
        h_in: Int64,
        h_out: Int64,
        ptab: Int64,
        scratch: Int64,
        epoch: Int64,
        launch_id: Int32,
        blk: Int64,
        gate: Int64,
        inj: Int64,
        xout: Int64,
        injout: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = keyed
        qwen4_mono_kernel(
            h_in, h_out, ptab, scratch, epoch, launch_id, blk, gate, inj, xout, injout
        ).launch(grid=(G,), block=(THREADS,), stream=stream)

    return launch
