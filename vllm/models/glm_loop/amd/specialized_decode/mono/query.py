# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/glm/kernel.py
"""Section 4: q_b (+RoPE) and the absorbed query q_lat = W_UK^T q_nope.

Each stage is a traced function of the kernel's context (`kernel.py`): it takes the
names it reads as keyword arguments and returns the ones later stages read."""

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr

from vllm.models.deepseek_v4.amd.mono.common.ops import rsrc as _rsrc
from vllm.models.deepseek_v4.amd.mono.common.ops import traced
from vllm.models.deepseek_v4.amd.mono.common.plan import WAVES

from .config import (
    KV_LORA,
    NOPE_DIM,
    PE_DIM,
    Q_LORA,
)
from .layout import INDEX_Q_ROWS, INDEX_TILE, Q_B_TILE, UK_TILE


@traced
def stage_uk(
    *,
    AT_CM,
    G,
    H,
    N_UK,
    S,
    UK_PER_HEAD,
    attention_b_word,
    hint_wait,
    lane,
    lds_ld,
    mb,
    n_sel,
    put_bf,
    red,
    run_units,
    s_uk,
    stage_x_pairs,
    start,
    tid,
    unit_attention,
    w_uk,
    wave,
    **_,
):
    """The absorbed query q_lat = W_UK^T q_nope of every row and head."""
    r_wuk, r_suk = _rsrc(w_uk), _rsrc(s_uk)
    UK_NKC = NOPE_DIM // 64
    for t in range(start("uk"), N_UK, G):
        t = fx.Int32(t)
        head = t // UK_PER_HEAD

        def u_uk(c):
            return unit_attention(
                r_wuk,
                r_suk,
                t * WAVES + wave,
                c,
                UK_NKC,
                NOPE_DIM,
                64,
                attention_b_word(n_sel() * NOPE_DIM + c * 64),
                coef=(None),
                cm=AT_CM,
            )

        pre = [u_uk(c) for c in range(UK_NKC)]
        hint_wait(
            NOPE_DIM // Q_B_TILE,
            lambda k: (
                mb("q_nope"),
                ((S - 1) * H + head) * NOPE_DIM + k * Q_B_TILE + Q_B_TILE - 1,
            ),
            mark=("uk", t),
        )
        stage_x_pairs(
            "q_nope",
            S * NOPE_DIM,
            lambda k: ((k // NOPE_DIM) * H + head) * NOPE_DIM + k % NOPE_DIM,
        )
        gpu.barrier()
        acc = run_units(u_uk, UK_NKC, UK_NKC, pre)
        fx.ptr_store(
            fx.Vector.from_elements(acc, fx.Float32), red + (wave * 64 + lane) * 4
        )
        gpu.barrier()
        if tid < S * UK_TILE // 4:
            k = tid * 4
            s = k // UK_TILE
            r0 = k % UK_TILE
            vals = []
            for j in range_constexpr(4):
                r = r0 + j
                ww = r // 16
                value = lds_ld(red, (ww * 64 + s + 16 * ((r % 16) // 4)) * 4 + r % 4)
                vals.append(value)
            put_bf(
                mb("q_lat"),
                (s * H + head) * KV_LORA + (t % UK_PER_HEAD) * UK_TILE + r0,
                vals,
            )


@traced
def stage_q_b(
    *,
    AT_CM,
    G,
    H,
    N_QB,
    QB_PER_HEAD,
    S,
    attention_b_word,
    attention_k_chunks_per_unit,
    emit_out,
    hint_wait,
    index_arg,
    ld_rope,
    lds_ld,
    mb,
    mma_units,
    n_sel,
    outs,
    put_bf,
    reduce_rows,
    rope_cos,
    rope_sin,
    run_units,
    s_q_b,
    stage_x_pairs,
    start,
    tid,
    u_index_q,
    unit_attention,
    w_q_b,
    wave,
    with_indexer,
    **_,
):
    """q_b (+RoPE on its pe dims) of the normalized q_a rows."""
    r_wqb, r_sqb = _rsrc(w_q_b), _rsrc(s_q_b)
    QB_NKC = Q_LORA // 64
    QB_UNITS = QB_NKC // (attention_k_chunks_per_unit * WAVES)
    if const_expr(with_indexer):
        r_wiq, r_siq = _rsrc(index_arg(3)), _rsrc(index_arg(4))

    def qb_task(t, fuse):
        """q_b tile t; `fuse`: index-query tile t too, on the same staged
        q_lora rows (the indexer launch's tiles 0 .. G - 1)."""

        def u_qb(c):
            kc = (wave * QB_UNITS + c) * attention_k_chunks_per_unit
            return unit_attention(
                r_wqb,
                r_sqb,
                t,
                kc,
                QB_NKC,
                Q_LORA,
                128,
                attention_b_word(n_sel() * Q_LORA + kc * 64),
                shuffled=False,
                cm=AT_CM,
            )

        pre = [u_qb(c) for c in range(QB_UNITS)]
        if const_expr(fuse):
            # this CTA's index-query tile reuses the normalized q_lora tile: its
            # weights are issued before the wait too
            iq_t = t
            iq_pre = [
                u_index_q(iq_t, QB_UNITS, c, r_wiq, r_siq) for c in range(QB_UNITS)
            ]
        hint_wait(
            S,
            lambda s: (mb("q_an"), (s * Q_LORA + Q_LORA - 2) // 2),
            mark=("q_b", t),
        )
        stage_x_pairs("q_an", S * Q_LORA, lambda k: k)
        gpu.barrier()
        if const_expr(fuse):
            iq_acc = mma_units([fx.Float32(0.0) for _ in range(4)], iq_pre)
            reduce_rows(1, iq_acc, emit_out(INDEX_TILE))
            gpu.barrier()
            if tid < S * INDEX_TILE // 4:
                s = tid // (INDEX_TILE // 4)
                r = (tid % (INDEX_TILE // 4)) * 4
                put_bf(
                    mb("index_q"),
                    s * INDEX_Q_ROWS + iq_t * INDEX_TILE + r,
                    [lds_ld(outs, s * INDEX_TILE + r + j) for j in range(4)],
                )
        acc = run_units(u_qb, QB_UNITS, QB_UNITS, pre)
        reduce_rows(1, acc, emit_out(Q_B_TILE))
        gpu.barrier()
        head = t // QB_PER_HEAD
        hoff = (t % QB_PER_HEAD) * Q_B_TILE
        if hoff < NOPE_DIM:
            if tid < S * Q_B_TILE // 4:
                s = tid // (Q_B_TILE // 4)
                r = (tid % (Q_B_TILE // 4)) * 4
                put_bf(
                    mb("q_nope"),
                    (s * H + head) * NOPE_DIM + hoff + r,
                    [lds_ld(outs, s * Q_B_TILE + r + j) for j in range(4)],
                )
        else:
            if tid < S * Q_B_TILE // 2:
                s = tid // (Q_B_TILE // 2)
                pr = tid % (Q_B_TILE // 2)
                i = hoff - NOPE_DIM + pr * 2
                x0 = lds_ld(outs, s * Q_B_TILE + pr * 2)
                x1 = lds_ld(outs, s * Q_B_TILE + pr * 2 + 1)
                c = ld_rope(rope_cos, s, i // 2)
                sn = ld_rope(rope_sin, s, i // 2)
                put_bf(
                    mb("q_pe"),
                    (s * H + head) * PE_DIM + i,
                    [x0 * c - x1 * sn, x0 * sn + x1 * c],
                )

    for t in range(start("q_b"), N_QB, G):
        qb_task(fx.Int32(t), with_indexer)
