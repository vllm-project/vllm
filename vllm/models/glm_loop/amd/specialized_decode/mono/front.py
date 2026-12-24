# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/glm/kernel.py
"""Section 1: the q_a / kv_a projection (the front) of the GLM-5.4 attention launch.

Each stage is a traced function of the kernel's context (`kernel.py`): it takes the
names it reads as keyword arguments and returns the ones later stages read."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from vllm.models.deepseek_v4.amd.mono.common.ops import hw_rsq as _rsq
from vllm.models.deepseek_v4.amd.mono.common.ops import rsrc as _rsrc
from vllm.models.deepseek_v4.amd.mono.common.ops import traced
from vllm.models.deepseek_v4.amd.mono.common.plan import THREADS, WAVES

from .config import (
    EPS,
    HIDDEN,
    KV_LORA,
    PE_DIM,
    Q_LORA,
)
from .layout import (
    FRONT_K_BIG,
    FRONT_SMALL_CTAS,
    INDEX_DIM,
    INDEX_HEADS,
    INDEX_TILE,
    N_QKV_A,
    QKV_A_TILE,
)


@traced
def stage_qkv_a(
    *,
    AT_CM,
    G,
    NORM_ROWS,
    S,
    SAMPLE_TILE,
    attention_k_chunks_per_unit,
    bf16_pair,
    block_sums,
    emit_out,
    g_in,
    get2_many,
    index_arg,
    lds_ld,
    lds_st,
    load_x_rmsnorm,
    mb,
    mma_units,
    n_sel,
    outs,
    put,
    r_h,
    reduce_rows,
    run_units,
    s_qkv_a,
    stage_x_rmsnorm,
    start,
    tid,
    unit_bf16,
    unit_fp8x2,
    w_qkv_a,
    wave,
    with_indexer,
    xs,
    **_,
):
    """The q_a / kv_a projection of the RMS-normalized input rows, K-split over the grid."""
    r_wqa, r_sqa = _rsrc(w_qkv_a), _rsrc(s_qkv_a)
    QA_NKC = HIDDEN // 64
    QA_UNITS = QA_NKC // (attention_k_chunks_per_unit * WAVES)
    IW_CPW = QA_NKC // WAVES
    N_INDEX_K = INDEX_DIM // QKV_A_TILE if const_expr(with_indexer) else 0
    N_INDEX_W = INDEX_HEADS // QKV_A_TILE if const_expr(with_indexer) else 0
    if const_expr(with_indexer):
        r_wik, r_sik = _rsrc(index_arg(0)), _rsrc(index_arg(1))
        r_wiw = _rsrc(index_arg(2))

    def ld_h(sample_base):
        """Loader of input rows sample_base + s, elements k .. k + 3, for (s, k) pairs."""

        def f(sks):
            res = []
            for s, k in sks:
                w = fx.Vector(
                    bo.buffer_load(
                        r_h,
                        ((sample_base + s) * HIDDEN + k) // 2,
                        vec_width=2,
                        dtype=T.i32,
                    )
                )
                v = w.bitcast(fx.BFloat16).to(fx.Float32)
                res.append([v[j] for j in range(4)])
            return res

        return f

    def front_tile(t, make_unit, n_units, publish, ptpc=False, ahead=None):
        """One 16-row tile of a projection of the RMS-normalized input rows: the
        first NORM_ROWS samples' input loads, the weight units (issued once and kept
        in registers for every group of SAMPLE_TILE samples), then per group the
        RMSNorm into LDS (NORM_ROWS samples at a time), the MFMAs, the row reduction
        and `publish(sample_base, group_count, acc, scales)`. A later group with
        fewer samples reuses the first group's units: their extra MFMA columns read
        stale LDS and are not emitted. `ahead`: only the first `ahead` units go
        out before the staging, the rest after it, and a later group loads its units
        again; the sum keeps the units' order."""
        ahead = n_units if ahead is None else ahead

        def stage(sample_base, count, loaded, first):
            ld = ld_h(sample_base)
            stage_x_rmsnorm(ld, HIDDEN, g_in, loaded=loaded, count=count, first=first)
            return []

        pre = None
        for sample_base in range_constexpr(0, S, SAMPLE_TILE):
            group_count = min(SAMPLE_TILE, S - sample_base)
            scales = []
            if const_expr(ahead < n_units):
                pre = None
            # a NextN layer polls the pushed rows two at a time: their tags then fit
            # in registers next to the weights in flight
            NR = NORM_ROWS
            for first in range_constexpr(0, group_count, NR):
                count = min(NR, group_count - first)
                h_ld = load_x_rmsnorm(ld_h(sample_base + first), HIDDEN, g_in, count)
                if const_expr(pre is None):
                    pre = [make_unit(c, group_count) for c in range(ahead)]
                scales += stage(sample_base + first, count, h_ld, first)
            gpu.barrier()
            if const_expr(ahead == n_units):
                acc = mma_units([fx.Float32(0.0) for _ in range(4)], pre)
            else:
                acc = run_units(
                    lambda c, g=group_count: make_unit(c, g), n_units, ahead, pre
                )
            publish(sample_base, group_count, acc, scales)

    def front_part(t, tiles, k0, kn, boxes):
        """The K range [k0, k0 + kn) of q_a / kv_a tiles `tiles` against bf16(x *
        gamma) of the input rows (not normalized: the consumers scale the summed
        parts by the row's rstd): every tile's weight units issued after the first
        NORM_ROWS samples' input loads, the scaled inputs into LDS, then per tile the
        MFMAs, the row reduction and its rows' partial sums into `boxes` (the q_a
        and kv_a mailboxes of this K range). `tiles`: (tile, published) pairs."""
        per = kn // (4 * THREADS)
        units = kn // 128 // WAVES

        def load(sample_base, count):
            ks = [k0 + (tid + i * THREADS) * 4 for i in range(per)]
            gs = []
            for k in ks:
                g = fx.Vector(
                    bo.buffer_load(_rsrc(g_in), k // 2, vec_width=2, dtype=T.i32)
                )
                g = g.bitcast(fx.BFloat16).to(fx.Float32)
                gs.append([g[j] for j in range(4)])
            vals = ld_h(sample_base)([(s, k) for s in range(count) for k in ks])
            return ks, gs, vals

        def unit(tile, c, group_count):
            kc = k0 // 64 + (wave * units + c) * 2
            return unit_fp8x2(
                r_wqa,
                r_sqa,
                tile,
                kc,
                QA_NKC,
                HIDDEN,
                (n_sel(group_count) * kn + kc * 64 - k0) // 2,
                shuffled=False,
                cm=AT_CM,
            )

        pre = None
        for sample_base in range_constexpr(0, S, SAMPLE_TILE):
            group_count = min(SAMPLE_TILE, S - sample_base)
            for first in range_constexpr(0, group_count, NORM_ROWS):
                count = min(NORM_ROWS, group_count - first)
                ks, gs, vals = load(sample_base + first, count)
                if const_expr(pre is None):
                    pre = [
                        [unit(tile, c, group_count) for c in range(units)]
                        for tile, _ in tiles
                    ]
                for s in range_constexpr(count):
                    for i in range_constexpr(per):
                        a = vals[s * per + i]
                        for j in range_constexpr(2):
                            lds_st(
                                xs,
                                ((first + s) * kn + ks[i] - k0) // 2 + j,
                                bf16_pair(
                                    a[2 * j] * gs[i][2 * j],
                                    a[2 * j + 1] * gs[i][2 * j + 1],
                                ),
                            )
            gpu.barrier()
            for (tile, published), tile_units in zip(tiles, pre):
                acc = mma_units([fx.Float32(0.0) for _ in range(4)], tile_units)
                reduce_rows(1, acc, emit_out(QKV_A_TILE), group_count)
                gpu.barrier()
                live = tid < group_count * QKV_A_TILE
                if const_expr(published is not True):
                    live = live & published
                if live:
                    s = sample_base + tid // QKV_A_TILE
                    row = tile * QKV_A_TILE + tid % QKV_A_TILE
                    v = lds_ld(outs, tid)
                    if row < Q_LORA:
                        put(mb(boxes[0]), s * Q_LORA + row, v)
                    else:
                        put(mb(boxes[1]), s * (KV_LORA + PE_DIM) + row - Q_LORA, v)

    # with the indexer, the index tiles on the last CTAs, alone, and the K rests two
    # a CTA on the CTAs before them
    N_REST_CTAS = FRONT_SMALL_CTAS - N_INDEX_K - N_INDEX_W
    assert 2 * N_REST_CTAS >= N_QKV_A

    def rests(t, j, n_rest_ctas):
        second = j + n_rest_ctas
        front_part(
            t,
            [(j, True), (fx.min(second, N_QKV_A - 1), second < N_QKV_A)],
            FRONT_K_BIG,
            HIDDEN - FRONT_K_BIG,
            ("q_a2", "kv_a2"),
        )

    for t in range(start("qkv_a"), G, G):
        t = fx.Int32(t)
        j = t - N_QKV_A
        if t < N_QKV_A:
            front_part(t, [(t, True)], 0, FRONT_K_BIG, ("q_a", "kv_a"))
        else:
            if const_expr(with_indexer):
                if j < N_REST_CTAS:
                    rests(t, j, N_REST_CTAS)
            else:
                rests(t, j, FRONT_SMALL_CTAS)
        if const_expr(with_indexer):
            tk = j - N_REST_CTAS
            tw = tk - N_INDEX_K

            def put_index(name, rows, tile):
                def f(sample_base, group_count, acc, _):
                    reduce_rows(1, acc, emit_out(INDEX_TILE), group_count)
                    gpu.barrier()
                    if tid < group_count * INDEX_TILE:
                        s = sample_base + tid // INDEX_TILE
                        row = tile * INDEX_TILE + tid % INDEX_TILE
                        put(mb(name), s * rows + row, lds_ld(outs, tid))

                return f

            def u_index_k(c, group_count):
                if const_expr(with_indexer):
                    kc = wave * IW_CPW + c
                    return unit_bf16(
                        r_wik,
                        tk,
                        kc,
                        QA_NKC,
                        (n_sel(group_count) * HIDDEN + kc * 64) // 2,
                    )
                kc = (wave * QA_UNITS + c) * 2
                return unit_fp8x2(
                    r_wik,
                    r_sik,
                    tk,
                    kc,
                    QA_NKC,
                    HIDDEN,
                    (n_sel(group_count) * HIDDEN + kc * 64) // 2,
                    shuffled=False,
                )

            def u_index_w(c, group_count):
                kc = wave * IW_CPW + c
                return unit_bf16(
                    r_wiw,
                    tw,
                    kc,
                    QA_NKC,
                    (n_sel(group_count) * HIDDEN + kc * 64) // 2,
                )

            # the index tiles: above 4 rows the K tiles issue half their weights
            # and the weights tiles a quarter before the rows' staging, the rest
            # after, so they and the 8 rows' inputs fit in registers
            if (tk >= 0) & (tk < N_INDEX_K):
                n_k = IW_CPW if const_expr(with_indexer) else QA_UNITS
                front_tile(
                    t,
                    u_index_k,
                    n_k,
                    put_index("index_k", INDEX_DIM, tk),
                    ahead=n_k // 2 if const_expr(S > 4) else n_k,
                )
            if (tw >= 0) & (tw < N_INDEX_W):
                front_tile(
                    t,
                    u_index_w,
                    IW_CPW,
                    put_index("index_w", INDEX_HEADS, tw),
                    ahead=IW_CPW // 4 if const_expr(S > 4) else IW_CPW,
                )

    def x_rstd(s):
        """The rstd of input row s (sum of squares in stage_x_rmsnorm's order)."""
        per = HIDDEN // (4 * THREADS)
        vals = ld_h(s)([(0, (tid + i * THREADS) * 4) for i in range(per)])
        ss = fx.Float32(0.0)
        for v in vals:
            for j in range_constexpr(4):
                ss = ss + v[j] * v[j]
        return _rsq(block_sums([ss])[0] * (1.0 / HIDDEN) + EPS)

    def ld_qa(sks, rstd):
        """q_a elements k .. k + 3 of rows s: its K parts' sum times the row's rstd."""
        v = get2_many(
            [
                (mb(box), s * Q_LORA + k + j)
                for s, k in sks
                for box in ("q_a", "q_a2")
                for j in (0, 2)
            ]
        )
        out = []
        for i in range_constexpr(len(sks)):
            a = list(v[4 * i]) + list(v[4 * i + 1])
            b = list(v[4 * i + 2]) + list(v[4 * i + 3])
            out.append([(a[e] + b[e]) * rstd for e in range(4)])
        return out

    return ld_qa, x_rstd
