# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/glm/kernel.py
"""Sections 2-3: the q_a RMSNorm and each row's KV RMSNorm, k_pe RoPE and cache write.

Each stage is a traced function of the kernel's context (`kernel.py`): it takes the
names it reads as keyword arguments and returns the ones later stages read."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.deepseek_v4.amd.mono.common.ops import hw_rsq as _rsq
from vllm.models.deepseek_v4.amd.mono.common.ops import rsrc as _rsrc
from vllm.models.deepseek_v4.amd.mono.common.ops import traced
from vllm.models.deepseek_v4.amd.mono.common.ops import uniform as _uniform
from vllm.models.deepseek_v4.amd.mono.common.ops import xshfl as _xshfl
from vllm.models.glm_loop.amd.specialized_decode.mono.common.ops import bpermute_i32
from vllm.models.glm_loop.amd.specialized_decode.mono.common.ops import (
    fp8_roundtrip as _fp8_roundtrip,
)

from .config import (
    EPS,
    KV_LORA,
    PE_DIM,
    Q_LORA,
)
from .layout import (
    QKV_A_TILE,
    fp8_kv_upper_pair_lane,
    fp8_pe_upper_pair_lane,
)


@traced
def stage_cache(
    *,
    G,
    QK_DIM,
    S,
    bf16_round,
    block_sums,
    g_kv,
    hint_wait,
    kv_block_stride,
    kv_cache,
    kv_row_rsrc,
    lane,
    ld_bf16,
    ld_rope,
    mb,
    pe_cache,
    poll,
    put,
    put2,
    rope_cos,
    rope_sin,
    row_slot,
    row_writes_cache,
    start,
    tid,
    x_rstd,
    **_,
):
    """Each row's KV RMSNorm and k_pe RoPE, written to the cache."""
    for s in range(start("cache"), S, G):
        s = fx.Int32(s)
        r_kv = _rsrc(kv_cache)
        r_pe = _rsrc(pe_cache)
        # gamma and the RoPE factors are issued ahead of the wait
        g = ld_bf16(_rsrc(g_kv), tid)
        tpe = tid % (PE_DIM // 2)
        c = ld_rope(rope_cos, s, tpe)
        sn = ld_rope(rope_sin, s, tpe)
        rstd_x = x_rstd(s)
        hint_wait(
            (KV_LORA + PE_DIM) // QKV_A_TILE,
            lambda k: (
                mb("kv_a"),
                s * (KV_LORA + PE_DIM) + k * QKV_A_TILE + QKV_A_TILE - 1,
            ),
            mark=("cache", s),
        )
        # the row's kv latent and k_pe pair, both K parts, in one poll
        got = poll(
            [(mb(box), s * (KV_LORA + PE_DIM) + tid, 1) for box in ("kv_a", "kv_a2")]
            + [
                (
                    mb(box),
                    s * (KV_LORA + PE_DIM) + KV_LORA + (tid % (PE_DIM // 2)) * 2,
                    2,
                )
                for box in ("kv_a", "kv_a2")
            ]
        )
        v = (got[0][0].bitcast(fx.Float32) + got[1][0].bitcast(fx.Float32)) * rstd_x
        x0 = (got[2][0].bitcast(fx.Float32) + got[3][0].bitcast(fx.Float32)) * rstd_x
        x1 = (got[2][1].bitcast(fx.Float32) + got[3][1].bitcast(fx.Float32)) * rstd_x
        ssq = block_sums([v * v])[0]
        slot = row_slot(s)
        active = row_writes_cache(s)
        value = v * _rsq(ssq * (1.0 / KV_LORA) + EPS) * g
        value = bf16_round(value)
        kvn, _ = _fp8_roundtrip(value, value)
        kv_row = slot * (QK_DIM // 4)
        if const_expr(kv_block_stride):
            r_kv = r_pe = kv_row_rsrc(kv_cache, slot)
            kv_row = fx.Int32(0)
        if active:
            pair = fx.Int32(
                rocdl.cvt_pk_fp8_f32(T.i32, kvn, _xshfl(kvn, 1), fx.Int32(0), False)
            ) & fx.Int32(0xFFFF)
            upper_pair = bpermute_i32(fp8_kv_upper_pair_lane(lane) * 4, pair)
            if lane % 4 == 0:
                bo.buffer_store(
                    pair | (upper_pair << 16),
                    r_kv,
                    kv_row + tid // 4,
                )
        put(mb("kvnew"), s * KV_LORA + tid, kvn)
        if tid < PE_DIM // 2:
            p0, p1 = x0 * c - x1 * sn, x0 * sn + x1 * c
            p0, p1 = bf16_round(p0), bf16_round(p1)
            p0, p1 = _fp8_roundtrip(p0, p1)
            if active:
                pair = fx.Int32(
                    rocdl.cvt_pk_fp8_f32(T.i32, p0, p1, fx.Int32(0), False)
                ) & fx.Int32(0xFFFF)
                upper_pair = bpermute_i32(fp8_pe_upper_pair_lane(lane) * 4, pair)
                if lane % 2 == 0:
                    bo.buffer_store(
                        pair | (upper_pair << 16),
                        r_pe,
                        kv_row + KV_LORA // 4 + tid // 2,
                    )
            put2(mb("penew"), s * PE_DIM + tid * 2, p0, p1)


@traced
def score_plan(
    *,
    S,
    block_table,
    bt_stride,
    lds_st,
    plan,
    positions,
    req_ids,
    sld_i32,
    slot_mapping,
    tid,
    **_,
):
    """The indexer's row grouping and its planner. Built again after each
    `reload_args`, so `plan_layout` loads through the stage's pointer arguments."""
    SCORE_ROWS = 4
    # bits of a row index or a group's size in the packed scoring layout
    GROUP_BITS = 3 if S <= 8 else 4

    def score_groups(bounds, page_of, slot_of):
        """Bit s of the first value: row s leads a group of rows scored together,
        up to SCORE_ROWS consecutive rows of one request; GROUP_BITS a row of the
        second: the rows of the group it leads, and of the third: its request's
        first row in the launch. A row is of the previous row's request when its
        page table maps that row's position to the slot that row writes (a page
        being written is its request's alone); `page_of(r, key)`: the block of
        row r's page table holding key `key`. From 4 rows a row joins only at the
        next position, so a run spans at most two of each row's slices."""
        same = [fx.Int32(0)]
        for r in range_constexpr(1, S):
            prev = fx.max(bounds[r - 1] - 1, fx.Int32(0))
            at = page_of(r, prev) * 64 + (prev % 64)
            same.append(
                ((bounds[r - 1] > 0) & (at == slot_of(r - 1))).select(
                    fx.Int32(1), fx.Int32(0)
                )
            )
        leads, sizes, firsts = fx.Int32(0), fx.Int64(0), fx.Int64(0)
        lead, run, first = fx.Int32(0), fx.Int32(0), fx.Int32(0)
        for r in range_constexpr(S):
            live = bounds[r] > 0
            first = (live & (same[r] != 0)).select(first, fx.Int32(r))
            joins = live & (same[r] != 0) & (run > 0) & (run < SCORE_ROWS)
            if const_expr(r > 0):
                joins = joins & (bounds[r] == bounds[r - 1] + 1)
            starts = live & (joins.select(fx.Int32(1), fx.Int32(0)) == 0)
            leads = leads | starts.select(fx.Int32(1 << r), fx.Int32(0))
            firsts = firsts | starts.select(
                fx.Int64(first) << (GROUP_BITS * r), fx.Int64(0)
            )
            lead = starts.select(fx.Int32(r), lead)
            run = live.select(joins.select(run + 1, fx.Int32(1)), fx.Int32(0))
            shift = fx.Int64(lead) * GROUP_BITS
            sizes = live.select(
                (sizes & ~(fx.Int64((1 << GROUP_BITS) - 1) << shift))
                | (fx.Int64(run) << shift),
                sizes,
            )
        return _uniform(leads), sizes, firsts

    def plan_layout():
        """The scoring layout into the plan words, from scalar loads of each row's
        cache slot, position and page-table row."""
        p_slot = [sld_i32(slot_mapping + fx.Int64(8 * r)) for r in range(S)]
        p_pos = [sld_i32(positions + fx.Int64(8 * r)) for r in range(S)]
        p_req = [sld_i32(req_ids + fx.Int64(4 * r)) for r in range(S)]
        # index_bound's value
        p_bound = [(p_slot[r] >= 0).select(p_pos[r] + 1, fx.Int32(0)) for r in range(S)]
        p_page = [None] + [
            sld_i32(
                block_table
                + fx.Int64(
                    p_req[r] * bt_stride + fx.max(p_bound[r - 1] - 1, fx.Int32(0)) // 64
                )
                * 4
            )
            for r in range(1, S)
        ]
        p_leads, p_sizes, p_firsts = score_groups(
            p_bound, lambda r, key: p_page[r], lambda r: p_slot[r]
        )
        if tid == 0:
            lds_st(plan, 0, p_leads)
            lds_st(plan, 1, fx.Int32(p_sizes))
            lds_st(plan, 2, fx.Int32(p_sizes >> 32))
            lds_st(plan, 3, fx.Int32(p_firsts))
            lds_st(plan, 4, fx.Int32(p_firsts >> 32))
            for r in range_constexpr(S):
                lds_st(plan, 5 + r, p_bound[r])
                lds_st(plan, 5 + S + r, p_req[r])
        gpu.barrier()

    return GROUP_BITS, SCORE_ROWS, plan_layout, score_groups


@traced
def stage_q_norm(
    *,
    G,
    PLANNED,
    S,
    bf2_f32,
    bid,
    g_q,
    hint_wait,
    ld_qa,
    lds_ld,
    mb,
    plan_layout,
    put_bf,
    stage_x_rmsnorm,
    start,
    tid,
    x_rstd,
    xs,
    **_,
):
    """One q_a RMSNorm CTA per row, shared downstream (on CTAs past them, an indexer layer's scoring plan)."""
    if const_expr(PLANNED):
        # on the CTAs that score (past the q_norm ones), once their front tile is
        # done
        if bid >= S:
            plan_layout()
    for s_norm in range(start("q_norm"), S, G):
        s_norm = fx.Int32(s_norm)
        rstd_x = x_rstd(s_norm)
        hint_wait(
            Q_LORA // QKV_A_TILE,
            lambda k: (
                mb("q_a"),
                s_norm * Q_LORA + k * QKV_A_TILE + QKV_A_TILE - 1,
            ),
            mark=("q_norm", s_norm),
        )

        def ld_qa_one(sks):
            return ld_qa([(s_norm, k) for _, k in sks], rstd_x)

        stage_x_rmsnorm(ld_qa_one, Q_LORA, g_q, count=1)
        gpu.barrier()
        k = tid * 4
        w0 = lds_ld(xs, k // 2)
        w1 = lds_ld(xs, k // 2 + 1)
        a0, a1 = bf2_f32(w0.bitcast(fx.Int32))
        a2, a3 = bf2_f32(w1.bitcast(fx.Int32))
        put_bf(mb("q_an"), s_norm * Q_LORA + k, [a0, a1, a2, a3])
