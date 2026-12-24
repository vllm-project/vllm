# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/glm/kernel.py
"""Sections 6-7: split merge with W_UV, and o_proj.

Each stage is a traced function of the kernel's context (`kernel.py`): it takes the
names it reads as keyword arguments and returns the ones later stages read."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr

from vllm.models.deepseek_v4.amd.mono.common.ops import hw_rcp as _rcp
from vllm.models.deepseek_v4.amd.mono.common.ops import rsrc as _rsrc
from vllm.models.deepseek_v4.amd.mono.common.ops import traced
from vllm.models.deepseek_v4.amd.mono.common.plan import WAVES
from vllm.models.glm_loop.amd.specialized_decode.mono.common.ops import hw_exp as _exp
from vllm.models.glm_loop.amd.specialized_decode.mono.common.ops import wave_max

from .config import (
    HIDDEN,
    KV_LORA,
    NOPE_DIM,
    V_DIM,
)
from .layout import N_ROW_TILES, ROW_TILE, UV_TILE, dcp_local_uv_tile
from .tiles import (
    NEG,
)


@traced
def stage_o(
    *,
    AT_CM,
    G,
    N_UV,
    O_K,
    S,
    attention_b_word,
    attention_k_chunks_per_unit,
    bf16_pair,
    emit_out,
    hint_wait,
    lds_ld,
    mb,
    n_sel,
    outs,
    reduce_rows,
    run_units,
    s_o,
    stage_x_pairs,
    start,
    tid,
    unit_attention,
    w_o,
    wave,
    x_out,
    **_,
):
    """o_proj of every row: this rank's unreduced attention output to x_out."""
    r_wo, r_so = _rsrc(w_o), _rsrc(s_o)
    O_NKC = O_K // 64
    O_R = ROW_TILE // 16
    O_WPR = WAVES // O_R
    O_UNITS = O_NKC // (attention_k_chunks_per_unit * O_WPR)
    for t in range(start("o"), N_ROW_TILES, G):
        t = fx.Int32(t)

        def u_o(c):
            kc = ((wave % O_WPR) * O_UNITS + c) * attention_k_chunks_per_unit
            return unit_attention(
                r_wo,
                r_so,
                t * O_R + wave // O_WPR,
                kc,
                O_NKC,
                O_K,
                128,
                attention_b_word(n_sel() * O_K + kc * 64),
                shuffled=True,
                cm=AT_CM,
            )

        pre = [u_o(c) for c in range(O_UNITS)]
        hint_wait(
            S * N_UV,
            lambda k: (
                mb("o"),
                (k // N_UV) * O_K + (k % N_UV) * UV_TILE + UV_TILE - 1,
            ),
            mark=("o", t),
        )
        stage_x_pairs("o", S * O_K, lambda k: k)
        gpu.barrier()
        acc = run_units(u_o, O_UNITS, O_UNITS, pre)
        reduce_rows(O_R, acc, emit_out(ROW_TILE))
        gpu.barrier()
        if tid < S * ROW_TILE // 2:
            s = tid // (ROW_TILE // 2)
            r = (tid % (ROW_TILE // 2)) * 2
            bo.buffer_store(
                bf16_pair(
                    lds_ld(outs, s * ROW_TILE + r),
                    lds_ld(outs, s * ROW_TILE + r + 1),
                ),
                _rsrc(x_out),
                (s * HIDDEN + t * ROW_TILE + r) // 2,
            )


@traced
def stage_uv(
    *,
    G,
    H,
    N_SPLIT,
    N_UV,
    O_K,
    S,
    attention_b_word,
    attention_k_chunks_per_unit,
    bf16_pair,
    bf16_round,
    bf2_f32,
    emit_out,
    hint_wait,
    lane,
    lds_ld,
    lds_st,
    mb,
    misc,
    outs,
    poll,
    pre_poll,
    put_bf,
    red,
    reduce_rows,
    run_units,
    s_uv,
    start,
    tid,
    unit_attention,
    w_uv,
    wave,
    wave_sum,
    xs,
    **_,
):
    """Split merge and W_UV: o = W_UV (softmax-weighted latent) of every row and head."""
    r_wuv, r_suv = _rsrc(w_uv), _rsrc(s_uv)
    UV_NKC = KV_LORA // 64
    UV_R = UV_TILE // 16
    UV_WPR = WAVES // UV_R
    UV_UNITS = UV_NKC // (attention_k_chunks_per_unit * UV_WPR)
    for tt in range(start("uv"), S * N_UV, G):
        tt = fx.Int32(tt)
        s = tt // N_UV  # sample
        t = tt % N_UV  # global 64-row tile
        local_t = dcp_local_uv_tile(t, H)
        head = t // (V_DIM // UV_TILE)

        def u_uv(c):
            kc = ((wave % UV_WPR) * UV_UNITS + c) * attention_k_chunks_per_unit
            rg = local_t * UV_R + wave // UV_WPR
            head_rgs = V_DIM // 16
            rg = (
                (rg // head_rgs) * ((NOPE_DIM + V_DIM) // 16)
                + NOPE_DIM // 16
                + rg % head_rgs
            )
            return unit_attention(
                r_wuv,
                r_suv,
                rg,
                kc,
                UV_NKC,
                KV_LORA,
                128,
                attention_b_word(kc * 64),
                scale_rows=128,
                coef=(None),
            )

        pre = [u_uv(c) for c in range(UV_UNITS)]
        hint_wait(
            N_SPLIT,
            lambda k: (mb("sp_l"), (s * N_SPLIT + k) * H + head),
            mark=("uv", tt),
        )
        pre_poll(N_SPLIT, lambda k: (mb("sp_l"), (s * N_SPLIT + k) * H + head))
        # Four 16-split quarters keep each poll and its live payload bounded.
        # Every thread owns one (quarter, half-of-latent) pair and processes
        # its two latent-pair positions sequentially; red holds quarter sums.
        SPH = (N_SPLIT + 3) // 4
        dp_lo = tid % (KV_LORA // 4)
        hf = tid // (KV_LORA // 4)
        spi = fx.min(lane, N_SPLIT - 1)

        def quarter_split(j, first=0):
            """`first` + split j of this thread's quarter; the last quarter may be
            short, and stays on the last split."""
            if const_expr(N_SPLIT % 4):
                return first + fx.min(hf * SPH + j, N_SPLIT - 1)
            return first + hf * SPH + j

        ml = (s * N_SPLIT + spi) * H + head
        ml_got = poll([(mb("sp_m"), ml, 1), (mb("sp_l"), ml, 1)])
        if wave == 0:  # per-split weights exp(m - M) / L for this head -> misc[sp]
            ok_sp = lane < N_SPLIT
            m_sp = ok_sp.select(ml_got[0][0].bitcast(fx.Float32), fx.Float32(NEG))
            l_sp = ok_sp.select(ml_got[1][0].bitcast(fx.Float32), fx.Float32(0.0))
            m_all = wave_max(m_sp)
            w_sp = _exp(m_sp - m_all)
            den = wave_sum(l_sp * w_sp)
            if ok_sp:
                lds_st(
                    misc,
                    lane,
                    w_sp * (den > 0.0).select(_rcp(den), fx.Float32(0.0)),
                )
            if lane == 0:
                lds_st(misc, N_SPLIT, m_all)
                lds_st(misc, N_SPLIT + 1, den)
        gpu.barrier()
        for dh in range_constexpr(2):
            dp = dp_lo + dh * (KV_LORA // 4)
            got = poll(
                [
                    (
                        mb("sp_acc"),
                        (quarter_split(j, s * N_SPLIT) * H + head) * (KV_LORA // 2)
                        + dp,
                        1,
                    )
                    for j in range(SPH)
                ]
            )
            o0 = fx.Float32(0.0)
            o1 = fx.Float32(0.0)
            for j in range_constexpr(SPH):
                wj = lds_ld(misc, quarter_split(j))
                if const_expr(N_SPLIT % 4):  # past the last split
                    wj = (hf * SPH + j < N_SPLIT).select(wj, fx.Float32(0.0))
                a0, a1 = bf2_f32(got[j][0])
                o0 = o0 + a0 * wj
                o1 = o1 + a1 * wj
            lds_st(red, (hf * (KV_LORA // 2) + dp) * 2, o0)
            lds_st(red, (hf * (KV_LORA // 2) + dp) * 2 + 1, o1)
        gpu.barrier()
        uv_valid = tid < KV_LORA // 2
        uv0, uv1 = fx.Float32(0.0), fx.Float32(0.0)
        if uv_valid:
            o0 = fx.Float32(0.0)
            o1 = fx.Float32(0.0)
            for q in range_constexpr(4):
                o0 = o0 + lds_ld(red, (q * (KV_LORA // 2) + tid) * 2)
                o1 = o1 + lds_ld(red, (q * (KV_LORA // 2) + tid) * 2 + 1)
            uv0, uv1 = bf16_round(o0), bf16_round(o1)
            lds_st(xs, tid, bf16_pair(uv0, uv1))
        gpu.barrier()
        acc = run_units(u_uv, UV_UNITS, UV_UNITS, pre)
        reduce_rows(UV_R, acc, emit_out(UV_TILE), 1)
        gpu.barrier()
        if tid < UV_TILE // 4:
            r = tid * 4
            put_bf(
                mb("o"),
                s * O_K + local_t * UV_TILE + r,
                [lds_ld(outs, r + j) for j in range(4)],
            )
