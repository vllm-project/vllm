# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/glm/kernel.py
"""Sections 3a-4b of an indexer layer: index query and key, scores and the exact top-2048.

Each stage is a traced function of the kernel's context (`kernel.py`): it takes the
names it reads as keyword arguments and returns the ones later stages read."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from vllm.models.deepseek_v4.amd.mono.common.mx import FP8_MAX
from vllm.models.deepseek_v4.amd.mono.common.ops import (
    CM_DEV,
    div_rn,
    fp8_pack4,
    permlane_swap,
    traced,
)
from vllm.models.deepseek_v4.amd.mono.common.ops import fresh as _fresh
from vllm.models.deepseek_v4.amd.mono.common.ops import hw_rsq as _rsq
from vllm.models.deepseek_v4.amd.mono.common.ops import rsrc as _rsrc
from vllm.models.deepseek_v4.amd.mono.common.ops import uniform as _uniform
from vllm.models.deepseek_v4.amd.mono.common.ops import xshfl as _xshfl
from vllm.models.deepseek_v4.amd.mono.common.plan import THREADS, WAVES
from vllm.models.glm_loop.amd.specialized_decode.mono.common.ops import (
    fp8_to_bf16x8 as _fp8_to_bf16x8,
)
from vllm.models.glm_loop.amd.specialized_decode.mono.common.ops import (
    read_lane_i32,
    wave_max,
)

from .config import PE_DIM, Q_LORA
from .layout import (
    INDEX_DIM,
    INDEX_HEADS,
    INDEX_KEYS_PER_TASK,
    INDEX_Q_ROWS,
    INDEX_SEL_DIGITS,
    INDEX_SEL_ITEMS,
    INDEX_TILE,
    paged_select_lds,
    select_slices,
)


@traced
def stage_index_scores(
    *,
    G,
    GROUP_BITS,
    LDS_KEYS,
    PLANNED,
    S,
    SCORE_ROWS,
    X_WORDS,
    bid,
    index_block,
    index_block_stride,
    index_bound,
    index_max_seq,
    index_request,
    index_scale_word,
    index_value_word,
    indices,
    keys,
    lane,
    lds_ld,
    lds_st,
    mb,
    out_indices,
    page_rsrc,
    plan,
    plan_layout,
    poll,
    put,
    row_slot,
    score_groups,
    tag,
    tid,
    wave,
    with_indexer,
    xs,
    **_,
):
    """Index scores of every key a row may attend (an indexer layer), and each row's first-digit counts; returns what the selection reads."""
    if const_expr(with_indexer):
        r_index_cache = _rsrc(indices)
        r_out_indices = _rsrc(out_indices)
        hist = fx.recast_iter(fx.Int32, xs)

        def radix_key(bits):
            return (bits >= 0).select(bits ^ fx.Int32(-(2**31)), ~bits)

        WAVE_ROWS = 2
        SET_WAVES = WAVES * WAVE_ROWS // SCORE_ROWS
        PAGE_WORDS = (64 * (INDEX_DIM + 4)) // 4
        BATCH_PAGES = 8
        BATCH_WORDS = BATCH_PAGES * PAGE_WORDS
        # a CTA scores at least SCORE_PAGES pages of a request, or all of them
        SCORE_PAGES = 2
        # runs go to CTAs S .. G - 1: the q_norm CTAs (with the rows' index-key and
        # cache tasks) score nothing
        SCORE_CTAS = G - S
        MAX_RUN_PAGES = max(
            SCORE_PAGES,
            (index_max_seq // 64 + SCORE_CTAS - 1) // SCORE_CTAS,
        )
        BT_OFF = BATCH_WORDS  # the run's block ids, after the batch
        # from 4 rows, after them: the run's first-digit counts, 64 bins a (row,
        # slice segment); a run spans at most two of a row's slices
        SH_OFF = BT_OFF + MAX_RUN_PAGES
        SH_WORDS = SCORE_ROWS * 2 * 64
        assert SH_OFF + SH_WORDS <= X_WORDS and SH_WORDS == THREADS
        GROUP_PAGE = 64 // 16  # 16-key groups a page
        GROUP_SHIFT = GROUP_PAGE.bit_length() - 1
        assert GROUP_PAGE == 1 << GROUP_SHIFT

        def swap(off, x, y):
            """v_permlane{16,32}_swap of two f32 registers."""
            a, b = permlane_swap(off, x.bitcast(fx.Int32), y.bitcast(fx.Int32))
            return a.bitcast(fx.Float32), b.bitcast(fx.Float32)

        def head_sums(halves):
            """Each row's score from its two head halves' lane partials (`halves`: one or
            two rows of [h0, h1]): a half sums its four lane rows as (r0 + r1) + (r2 + r3),
            then the row's score is h0 + h1, as two butterflies a half would. Lanes 0-31
            hold the first row's score, lanes 32-63 the second's."""
            ts = []
            for h0, h1 in halves:
                a, b = swap(16, h0, h1)
                ts.append(
                    a + b
                )  # lane rows: h0 (0 + 1), h1 (0 + 1), h0 (2 + 3), h1 (2 + 3)
            c, d = swap(32, ts[0], ts[-1])
            u = c + d  # lane rows: h0, h1 of the first row, then of the second
            e, f = swap(16, u, u)
            return e + f

        K8 = INDEX_DIM // 4 + 1  # a new key's pairs: its value words, its scale
        assert INDEX_Q_ROWS == THREADS * 8
        assert INDEX_KEYS_PER_TASK == 64
        # paired scoring: a wave's next DEPTH groups' keys are in flight while it
        # scores one; a lane's words of a group for 32-dim chunk k32 are KEY_STEP[k32]
        # words past those for chunk 0
        DEPTH = 2
        KEY_STEP = [
            index_value_word(0, 0, k32 * 32) - index_value_word(0, 0, 0)
            for k32 in range(INDEX_DIM // 32)
        ]
        r_scores = _rsrc(mb("index_scores"), S * index_max_seq * 8)
        assert SCORE_ROWS * INDEX_Q_ROWS // 2 <= BATCH_WORDS
        assert SCORE_ROWS * INDEX_HEADS <= LDS_KEYS and S * K8 <= THREADS
        kw = fx.recast_iter(fx.Int32, xs)
        # a request's runs from this CTA on (past the q_norm and uk CTAs' work)
        SCORE_BASE = 101

        def plan_bound(i):
            """Row i's index bound."""
            if const_expr(PLANNED):
                return _uniform(lds_ld(plan, 5 + i))
            return index_bound(i)

        def plan_request(i):
            """Row i's page-table row."""
            if const_expr(PLANNED):
                return _uniform(lds_ld(plan, 5 + S + i))
            return _uniform(index_request(i))

        def group_keys(i, n_g, g_lo, n_run_groups):
            """The words of the wave's i-th group of the run (16 keys from group g_lo +
            SET_WAVES i) a lane holds as MFMA B operands, for each 32-dim chunk two, then
            the lane's key's scale; past the wave's n_g groups, the cache's first word."""
            ok = i < n_g
            g = fx.min(g_lo + i * SET_WAVES, fx.Int32(n_run_groups - 1))
            blk = lds_ld(kw, BT_OFF + (g >> GROUP_SHIFT))
            off0 = (g & (GROUP_PAGE - 1)) * 16
            r_page = r_index_cache
            if const_expr(index_block_stride):
                r_page = page_rsrc(indices, blk, index_block_stride)
                blk = fx.Int32(0)
            vw = (
                index_value_word(blk, off0, 0)
                + index_value_word(0, lane % 16, 0)
                + index_value_word(0, 0, (lane // 16) * 8)
            )
            words = []
            for k32 in range_constexpr(INDEX_DIM // 32):
                v = fx.Vector(
                    bo.buffer_load(
                        r_page,
                        ok.select(vw + KEY_STEP[k32], fx.Int32(0)),
                        vec_width=2,
                        dtype=T.i32,
                    )
                )
                words += [v[0], v[1]]
            words.append(
                fx.Int32(
                    bo.buffer_load(
                        r_page,
                        ok.select(index_scale_word(blk, off0) + lane % 16, fx.Int32(0)),
                        vec_width=1,
                        dtype=T.i32,
                    )
                )
            )
            return words

        def with_new_keys(ws, k0, new_bounds):
            """A group's words (keys k0 .. k0 + 15) with the keys this launch writes (key
            new_bounds[r] - 1 of each row r of the request) taken from their rows'
            index_k8 pairs: the FP8 values and scale as cached, before the cache store
            is visible."""
            key = k0 + lane % 16
            r_new = fx.Int32(-1)
            near = fx.Int32(0)
            for r in range_constexpr(S):
                pos = new_bounds[r] - 1
                r_new = (key == pos).select(fx.Int32(r), r_new)
                near = near | ((pos >= k0) & (pos < k0 + 16)).select(
                    fx.Int32(1), fx.Int32(0)
                )
            w0, w1, w2, w3, w4, w5, w6, w7, w8 = ws
            if _uniform(near) != 0:
                items = [
                    8 * k32 + 2 * (lane // 16) + j
                    for k32 in range(INDEX_DIM // 32)
                    for j in range(2)
                ] + [fx.Int32(K8 - 1)]
                got = poll(
                    [
                        (
                            mb("index_k8"),
                            fx.max(r_new, fx.Int32(0)) * K8 + it,
                            1,
                        )
                        for it in items
                    ],
                    batch=len(items),
                )
                mine = r_new >= 0
                w0 = mine.select(got[0][0], w0)
                w1 = mine.select(got[1][0], w1)
                w2 = mine.select(got[2][0], w2)
                w3 = mine.select(got[3][0], w3)
                w4 = mine.select(got[4][0], w4)
                w5 = mine.select(got[5][0], w5)
                w6 = mine.select(got[6][0], w6)
                w7 = mine.select(got[7][0], w7)
                w8 = mine.select(got[8][0], w8)
            return [w0, w1, w2, w3, w4, w5, w6, w7, w8]

        def group_accs(ws, g, key_lo, n_rows, qf, new_bounds):
            """Group g's (16 keys from key_lo + 16 g; words `ws`) head-half
            accumulators for the wave's `n_rows` rows, and the keys' scales."""
            ws = with_new_keys(ws, key_lo + g * 16, new_bounds)
            accs = [
                [
                    fx.Vector.filled(4, 0.0, fx.Float32),
                    fx.Vector.filled(4, 0.0, fx.Float32),
                ]
                for _ in range(n_rows)
            ]
            for k32 in range_constexpr(INDEX_DIM // 32):
                kv = _fp8_to_bf16x8(ws[2 * k32], ws[2 * k32 + 1])
                for ri in range_constexpr(n_rows):
                    for hg in range_constexpr(2):
                        accs[ri][hg] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [qf[ri][hg][k32], kv, accs[ri][hg]]
                            )
                        )
            return accs, ws[8].bitcast(fx.Float32)

        def store_scores(accs, k_scale, g, key_lo, s0, rows_w, wf, seg):
            """Group g's scores for the wave's rows `rows_w` [(row in the group, bound,
            live)], stored as pairs where a key is below its row's bound, and counted
            in the run's first-digit bins: `seg` = (the lane's row's bins, the
            first key of its second slice segment). Each head half is k_scale * the
            sum over its heads of relu(acc) * weight, summed from 0 in head order;
            the first term is one fma with 0, which rounds as 0 + product does."""
            halves = []
            for ri in range_constexpr(len(rows_w)):
                parts = []
                for hg in range_constexpr(2):
                    acc, w = accs[ri][hg], wf[ri][hg]
                    partial = fmath.fma(
                        fx.max(acc[0], fx.Float32(0.0)), w[0], fx.Float32(0.0)
                    )
                    for e in range_constexpr(1, 4):
                        partial = partial + fx.max(acc[e], fx.Float32(0.0)) * w[e]
                    parts.append(partial * k_scale)
                halves.append(parts)
            # lanes 0-15 hold the first row's scores, lanes 32-47 the second's
            score = head_sums(halves)
            second = lane >= 32
            r_w = second.select(rows_w[-1][0], rows_w[0][0])
            bound_r = second.select(
                rows_w[-1][2].select(rows_w[-1][1], fx.Int32(0)),
                rows_w[0][2].select(rows_w[0][1], fx.Int32(0)),
            )
            key = key_lo + g * 16 + lane % 16
            ok = (lane % 32 < 16) & (key < bound_r)
            bo.buffer_store(
                fx.Vector.from_elements([score.bitcast(fx.Int32), tag], fx.Int32),
                r_scores,
                ((s0 + r_w) * index_max_seq + key) * 2,
                mask=ok,
                cache_modifier=CM_DEV,
            )
            bins, seg1 = seg
            digit = fx.Int32(fx.Uint32(radix_key(score.bitcast(fx.Int32))) >> 26)
            at = bins + (key >= seg1).select(fx.Int32(64), fx.Int32(0)) + digit
            if ok:
                fx.atomic_add(kw + at, fx.Int32(1), syncscope="workgroup")

        def score_group(s0, n, req, c0):
            """This CTA's run of the keys of rows s0 .. s0 + n - 1 of a request whose
            first row in the launch is c0."""
            rows = [fx.min(s0 + r, fx.Int32(S - 1)) for r in range(SCORE_ROWS)]
            bounds = [
                (fx.Int32(r) < n).select(plan_bound(rows[r]), fx.Int32(0))
                for r in range(SCORE_ROWS)
            ]
            bound_g = bounds[0]
            for r in range_constexpr(1, SCORE_ROWS):
                bound_g = fx.max(bound_g, bounds[r])
            bound_g = _uniform(bound_g)
            n_pages = (bound_g + 64 - 1) // 64
            runs = fx.min(
                fx.Int32(SCORE_CTAS), (n_pages + SCORE_PAGES - 1) // SCORE_PAGES
            )
            per = (n_pages + runs - 1) // runs
            first_run = (SCORE_BASE - S + s0 * (G // S)) % SCORE_CTAS
            run = (fx.Int32(bid) - S + (SCORE_CTAS - first_run)) % SCORE_CTAS
            p_lo = run * per
            p_hi = fx.min(p_lo + per, n_pages)
            even = runs == SCORE_CTAS
            p_lo = even.select(run * n_pages // runs, p_lo)
            p_hi = even.select((run + 1) * n_pages // runs, p_hi)
            if (fx.Int32(bid) >= S) & (run < runs) & (p_lo < p_hi):
                # the run's block ids: loaded with the query's poll, stored after it
                bt_word = index_block(
                    req,
                    (p_lo + fx.min(fx.Int32(tid), p_hi - p_lo - 1)) * 64,
                )
                # the rows' queries, rotated and transformed by index_qh, in one poll
                specs = []
                for r in range_constexpr(SCORE_ROWS):
                    for i in range_constexpr(2):
                        specs.append(
                            (
                                mb("index_qh"),
                                rows[r] * (INDEX_Q_ROWS // 2)
                                + fx.Int32(tid) * 4
                                + 2 * i,
                                2,
                            )
                        )
                specs.append(
                    (
                        mb("index_w"),
                        s0 * INDEX_HEADS + fx.min(fx.Int32(tid), n * INDEX_HEADS - 1),
                        1,
                    )
                )
                got = poll(specs, batch=len(specs))
                if tid < p_hi - p_lo:
                    lds_st(kw, BT_OFF + tid, bt_word)
                gpu.barrier()
                for r in range_constexpr(SCORE_ROWS):
                    # a thread's 4 words: head tid // 16, dims 8 * (tid % 16) ..
                    q_at = r * (INDEX_Q_ROWS // 2) + fx.Int32(tid) * 4
                    # in MFMA operand order (head half, 32-dim chunk, lane), so a
                    # wave reads its fragments without bank conflicts
                    head = fx.Int32(tid) // 16
                    q_at = (
                        r * (INDEX_Q_ROWS // 2)
                        + (
                            (
                                (head // 16) * (INDEX_DIM // 32)
                                + (fx.Int32(tid) % 16) // 4
                            )
                            * 64
                            + head % 16
                            + 16 * (fx.Int32(tid) % 4)
                        )
                        * 4
                    )
                    for i in range_constexpr(4):
                        lds_st(
                            xs,
                            q_at + i,
                            got[r * 2 + i // 2][i % 2].bitcast(fx.Float32),
                        )
                if tid < SCORE_ROWS * INDEX_HEADS:
                    lds_st(keys, tid, got[SCORE_ROWS * 2][0])
                lds_st(kw, SH_OFF + tid, fx.Int32(0))
                gpu.barrier()
                # this wave's rows: their queries (A operands of both head halves)
                # and head weights, held for the whole run
                wave_u = _uniform(wave)
                r_first = (wave_u // SET_WAVES) * WAVE_ROWS
                rows_w, qf, wf = [], [], []
                bound_max = fx.Int32(0)
                for ri in range_constexpr(WAVE_ROWS):
                    r_w = r_first + ri
                    s_w = s0 + fx.min(r_w, n - 1)
                    bound_w = _uniform(plan_bound(s_w))
                    live_w = r_w < n
                    bound_max = fx.max(bound_max, live_w.select(bound_w, fx.Int32(0)))
                    rows_w.append((r_w, bound_w, live_w))
                    qf.append(
                        [
                            [
                                fx.Vector.from_elements(
                                    [
                                        lds_ld(
                                            xs,
                                            r_w * (INDEX_Q_ROWS // 2)
                                            + (
                                                (hg * (INDEX_DIM // 32) + k32) * 64
                                                + lane
                                            )
                                            * 4
                                            + j,
                                        )
                                        for j in range(4)
                                    ],
                                    fx.Float32,
                                ).bitcast(fx.BFloat16)
                                for k32 in range(INDEX_DIM // 32)
                            ]
                            for hg in range(2)
                        ]
                    )
                    wf.append(
                        [
                            [
                                lds_ld(
                                    keys,
                                    r_w * INDEX_HEADS + hg * 16 + (lane // 16) * 4 + e,
                                ).bitcast(fx.Float32)
                                for e in range(4)
                            ]
                            for hg in range(2)
                        ]
                    )
                new_bounds = [
                    ((fx.Int32(r) >= c0) & (fx.Int32(r) < s0 + n)).select(
                        index_bound(r), fx.Int32(0)
                    )
                    for r in range(S)
                ]
                # each wave set's waves split the run's 16-key groups; a wave's
                # groups load straight into registers, DEPTH ahead
                key_lo = p_lo * 64
                n_run_groups = (p_hi - p_lo) * GROUP_PAGE
                g_lo = wave_u % SET_WAVES
                g_hi = fx.min(
                    n_run_groups,
                    (fx.max(bound_max - key_lo, fx.Int32(0)) + 15) // 16,
                )
                n_g = (fx.max(g_hi - g_lo, fx.Int32(0)) + SET_WAVES - 1) // SET_WAVES
                n_g = (r_first < n).select(n_g, fx.Int32(0))
                # the lane's row's first-digit bins, and the first key of the
                # row's slice after the one holding the run's first key
                seg1 = []
                for _row, bound_w, _live in rows_w:
                    _, per_w = select_slices(bound_w, fx.min, fx.max)
                    seg1.append((key_lo // per_w + 1) * per_w)
                second = lane >= 32
                seg = (
                    SH_OFF + second.select(rows_w[-1][0], rows_w[0][0]) * 128,
                    second.select(seg1[-1], seg1[0]),
                )
                bufs = []
                for i in range_constexpr(DEPTH):
                    bufs += group_keys(fx.Int32(i), n_g, g_lo, n_run_groups)
                nw = len(bufs) // DEPTH

                def scan_group(ws, gi, refill):
                    """The wave's gi-th group; its words' registers take the group
                    DEPTH on once its MFMAs have read them (the scale moved out first)."""
                    g = g_lo + gi * SET_WAVES
                    accs, k_scale = group_accs(ws, g, key_lo, WAVE_ROWS, qf, new_bounds)
                    if const_expr(refill is not None):
                        k_scale = _fresh(k_scale.bitcast(fx.Int32)).bitcast(fx.Float32)
                        refill += group_keys(gi + DEPTH, n_g, g_lo, n_run_groups)
                    store_scores(accs, k_scale, g, key_lo, s0, rows_w, wf, seg)

                for j, held in range(0, n_g // DEPTH, 1, init=bufs):
                    refill = []
                    for i in range_constexpr(DEPTH):
                        scan_group(
                            [fx.Int32(held[i * nw + e]) for e in range(nw)],
                            fx.Int32(j) * DEPTH + i,
                            refill,
                        )
                    last = yield refill
                for i in range_constexpr(DEPTH - 1):
                    gi = (n_g // DEPTH) * DEPTH + i
                    if gi < n_g:
                        scan_group(
                            [fx.Int32(last[i * nw + e]) for e in range(nw)],
                            gi,
                            None,
                        )
                # each live row's counts, a pair of bins a thread: pairs 0-31 its
                # first slice segment's, 32-63 its second's (a later run's LDS
                # stores also wait here for every wave's last block-id read)
                gpu.barrier()
                if fx.Int32(tid) < n * 64:
                    put(
                        mb("score_hist"),
                        ((s0 + fx.Int32(tid) // 64) * G + run) * 64
                        + fx.Int32(tid) % 64,
                        lds_ld(kw, SH_OFF + 2 * fx.Int32(tid))
                        | (lds_ld(kw, SH_OFF + 2 * fx.Int32(tid) + 1) << 16),
                    )

        if const_expr(PLANNED):
            # the scoring layout; the q_norm CTAs plan it now, for their selection
            # slices (they score nothing)
            if bid < S:
                plan_layout()
            row_leads = _uniform(lds_ld(plan, 0))
            leads = (fx.Int32(bid) >= S).select(row_leads, fx.Int32(0))
            sizes = fx.Int64(fx.Uint32(_uniform(lds_ld(plan, 1)))) | (
                fx.Int64(_uniform(lds_ld(plan, 2))) << 32
            )
            firsts = fx.Int64(fx.Uint32(_uniform(lds_ld(plan, 3)))) | (
                fx.Int64(_uniform(lds_ld(plan, 4))) << 32
            )
        else:
            leads, sizes, firsts = score_groups(
                [index_bound(r) for r in range(S)],
                lambda r, key: index_block(index_request(r), key),
                row_slot,
            )
            row_leads = leads
        for s in range(0, S, 1):
            s = fx.Int32(s)
            if ((leads >> s) & 1) != 0:
                n = fx.Int32(
                    (sizes >> (fx.Int64(s) * GROUP_BITS))
                    & fx.Int64((1 << GROUP_BITS) - 1)
                )
                c0 = fx.Int32(
                    (firsts >> (fx.Int64(s) * GROUP_BITS))
                    & fx.Int64((1 << GROUP_BITS) - 1)
                )
                score_group(s, n, plan_request(s), _uniform(c0))
        return (
            SCORE_CTAS,
            SCORE_PAGES,
            hist,
            r_out_indices,
            radix_key,
            row_leads,
            sizes,
        )
    return None


@traced
def stage_index_select(
    *,
    G,
    GROUP_BITS,
    S,
    SEL_BINS,
    SEL_CAP,
    SEL_CHUNK,
    SEL_ITEMS,
    SEL_SLICES,
    X_WORDS,
    index_block,
    index_bound,
    index_max_seq,
    index_request,
    keys,
    lane,
    lds_ld,
    lds_st,
    mb,
    poll,
    put,
    put2,
    red,
    row_index_bounds,
    scored,
    start,
    tag,
    tid,
    topk,
    warm_code,
    wave,
    with_indexer,
    xs,
    **_,
):
    """The exact top-2048 of each row's scores (an indexer layer), `scored`: what `stage_index_scores` returned."""
    if const_expr(with_indexer):
        SCORE_CTAS, SCORE_PAGES, hist, r_out_indices, radix_key, row_leads, sizes = (
            scored
        )

        def scan_pair(first, second, parity):
            """Exclusive block offsets of two flag lists in one scan.

            Wave totals and running bases are double-buffered by `parity`
            (the chunk index), so consecutive chunks need one barrier each.
            Returns (first offsets, second offsets, first total, second total),
            offsets already include the running bases.
            """
            local = fx.Int32(0)
            local_offsets = []
            for a, b in zip(first, second):
                local_offsets.append(local)
                local = (
                    local
                    + a.select(fx.Int32(1), fx.Int32(0))
                    + b.select(fx.Int32(1 << 16), fx.Int32(0))
                )
            inclusive = fx.coop.warp_inclusive_scan(local, fx.ReductionOp.ADD, width=64)
            slot = 256 + parity * WAVES
            if lane == 63:
                lds_st(keys, slot + wave, read_lane_i32(inclusive, 63))
            gpu.barrier()
            before = fx.Int32(0)
            total = fx.Int32(0)
            for w in range_constexpr(WAVES):
                wave_count = lds_ld(keys, slot + w)
                before = before + (wave > w).select(wave_count, fx.Int32(0))
                total = total + wave_count
            thread_base = before + inclusive - local
            base_a = lds_ld(keys, 272 + parity * 2)
            base_b = lds_ld(keys, 273 + parity * 2)
            offs = [thread_base + off for off in local_offsets]
            n_a = total & fx.Int32(0xFFFF)
            n_b = total >> 16
            if tid == 0:
                lds_st(keys, 272 + (1 - parity) * 2, base_a + n_a)
                lds_st(keys, 273 + (1 - parity) * 2, base_b + n_b)
            return (
                [base_a + (o & fx.Int32(0xFFFF)) for o in offs],
                [base_b + (o >> 16) for o in offs],
                base_a + n_a,
                base_b + n_b,
            )

        def set_bases(a, b):
            if tid == 0:
                lds_st(keys, 272, a)
                lds_st(keys, 273, b)
            gpu.barrier()

        # Selection: each row's exact top-k over its slices, SEL_SLICES CTAs at
        # most, each a run of the row's keys in position order. A radix select by
        # 6-bit digits from the top: per digit every slice publishes the histogram
        # of its keys under the prefix found so far, and every slice reads all of
        # them, finds the digit holding the remain-th key and counts the keys above
        # it in the slices before its own. Once the prefix has 12 or 24 bits and its
        # keys fit the candidate stage, or has all 32, the prefix is the threshold's:
        # each slice writes its keys above it (their places known), and its keys
        # with the prefix go to the row's first slice, which resolves them (or, at
        # 32 bits, ties, take their places directly). The lists are the one-CTA
        # radix select's: keys above the threshold's 12-bit (24-, 32-bit) prefix in
        # position order, then the prefix's keys above the threshold, then its ties.
        # the keys a slice holds at most, as radix keys in LDS, in chunks of SEL_CHUNK
        SLICE_KEYS, SBINS, STOT, SALIST = paged_select_lds(index_max_seq, 64, THREADS)
        assert SEL_CHUNK == THREADS * INDEX_SEL_ITEMS
        DIGITS = ((26, 6), (20, 6), (14, 6), (8, 6), (2, 6), (0, 2))
        assert len(DIGITS) == INDEX_SEL_DIGITS
        HIST_PAIRS = 32  # a slice's 64 counts, two 16-bit counts a pair
        # LDS words: the slice's keys, its block ids, its bins (and the digit
        # found), the row's bins
        SBT = SLICE_KEYS
        assert SALIST + topk <= X_WORDS and SEL_SLICES * HIST_PAIRS <= 4 * THREADS
        assert SLICE_KEYS < 1 << 16
        skeys = fx.recast_iter(fx.Int32, xs)
        sbins = fx.recast_iter(fx.Int32, xs + SBINS)
        stot = fx.recast_iter(fx.Int32, xs + STOT)

        red_i = fx.recast_iter(fx.Int32, red)

        def block_isums(vs):
            """Block-wide sums of several per-thread Int32 values."""
            ws = [
                read_lane_i32(
                    fx.coop.warp_inclusive_scan(v, fx.ReductionOp.ADD, width=64), 63
                )
                for v in vs
            ]
            if lane == 0:
                for i in range_constexpr(len(vs)):
                    lds_st(red_i, i * WAVES + wave, ws[i])
            gpu.barrier()
            tots = []
            for i in range_constexpr(len(vs)):
                t = lds_ld(red_i, i * WAVES)
                for w in range_constexpr(1, WAVES):
                    t = t + lds_ld(red_i, i * WAVES + w)
                tots.append(t)
            gpu.barrier()
            return tots

        def chunk_slots(chunk):
            """This thread's places in a chunk of the slice (position order)."""
            first_ = chunk * SEL_CHUNK + fx.Int32(tid) * SEL_ITEMS
            return [first_ + j for j in range(SEL_ITEMS)]

        # the selection's stores take resources made once, outside its branches
        r_indices = _rsrc(mb("indices"))

        def publish_slot(s, out_begin, p, slot):
            """Place p of row s's list := cache slot `slot`."""
            bo.buffer_store(
                fx.Vector.from_elements([slot, tag], fx.Int32),
                r_indices,
                (s * topk + p) * 2,
                cache_modifier=CM_DEV,
            )
            bo.buffer_store(slot, r_out_indices, out_begin + p, cache_modifier=CM_DEV)

        def resolve(s, req, out_begin, count, level, prefix, remain, n_cand):
            """The row's candidates (the keys under `prefix`'s top 32 - `level`
            bits with their cache slots, in position order, staged in LDS): the
            remain-th largest, then
            places count - remain_at_entry .. count - 1 of the list: the
            candidates above it, then its first ties."""
            n_win = count - remain

            def cand_pass(shift, bits, prefix, remain):
                """The next `bits` (≤ 10) of the threshold below `prefix`: a
                histogram of the candidates under it (2^bits bins in LDS, the slice's
                dead keys), then the bin holding the remain-th."""
                nb = 1 << bits
                mask = (0xFFFFFFFF << (shift + bits)) & 0xFFFFFFFF
                per = (nb + THREADS - 1) // THREADS
                for b in range_constexpr(per):
                    if fx.Int32(tid) + b * THREADS < nb:
                        lds_st(skeys, fx.Int32(tid) + b * THREADS, fx.Int32(0))
                gpu.barrier()
                for c in range(fx.Int32(tid), n_cand, fx.Int32(THREADS)):
                    key = fx.Uint32(
                        lds_ld(xs, SEL_BINS + fx.Int32(c) * 2).bitcast(fx.Int32)
                    )
                    if (key & fx.Uint32(mask)) == prefix:
                        digit = fx.Int32((key >> shift) & fx.Uint32(nb - 1))
                        fx.atomic_add(skeys + digit, fx.Int32(1), syncscope="workgroup")
                gpu.barrier()
                # the bins from the top: per bins a thread, then waves, then the block
                cs = [
                    (fx.Int32(tid) * per + q < nb).select(
                        lds_ld(
                            skeys,
                            fx.max(nb - 1 - (fx.Int32(tid) * per + q), fx.Int32(0)),
                        ),
                        fx.Int32(0),
                    )
                    for q in range(per)
                ]
                local = cs[0]
                for q in range_constexpr(1, per):
                    local = local + cs[q]
                inc = fx.coop.warp_inclusive_scan(local, fx.ReductionOp.ADD, width=64)
                if lane == 63:
                    lds_st(keys, 256 + wave, inc)
                gpu.barrier()
                running = inc - local
                for w in range_constexpr(WAVES):
                    running = running + (wave > w).select(
                        lds_ld(keys, 256 + w), fx.Int32(0)
                    )
                for q in range_constexpr(per):
                    digit = nb - 1 - (fx.Int32(tid) * per + q)
                    if (running < remain) & (running + cs[q] >= remain):
                        lds_st(
                            keys,
                            280,
                            fx.Int32(prefix | (fx.Uint32(digit) << shift)),
                        )
                        lds_st(keys, 281, remain - running)
                    running = running + cs[q]
                gpu.barrier()
                return fx.Uint32(lds_ld(keys, 280)), lds_ld(keys, 281)

            if const_expr(level == 20):
                prefix, remain = cand_pass(10, 10, prefix, remain)
                prefix, remain = cand_pass(0, 10, prefix, remain)
            else:
                prefix, remain = cand_pass(0, 8, prefix, remain)
            set_bases(n_win, fx.Int32(0))
            out_gt = count - remain
            n_cand_chunks = (n_cand + SEL_CHUNK - 1) // SEL_CHUNK
            for chunk in range(fx.Int32(0), n_cand_chunks, fx.Int32(1)):
                chunk = fx.Int32(chunk)
                idx = chunk_slots(chunk)
                safe = [fx.min(c, n_cand - 1) for c in idx]
                valid = [c < n_cand for c in idx]
                item_keys = [
                    fx.Uint32(lds_ld(xs, SEL_BINS + c * 2).bitcast(fx.Int32))
                    for c in safe
                ]
                values = [
                    lds_ld(xs, SEL_BINS + c * 2 + 1).bitcast(fx.Int32) for c in safe
                ]
                gt = [v & (k > prefix) for v, k in zip(valid, item_keys)]
                eq = [v & (k == prefix) for v, k in zip(valid, item_keys)]
                gt_offsets, eq_offsets, _, _ = scan_pair(gt, eq, chunk & 1)
                for j in range_constexpr(SEL_ITEMS):
                    if gt[j]:
                        lds_st(red, gt_offsets[j], values[j].bitcast(fx.Float32))
                    if eq[j] & (eq_offsets[j] < remain):
                        lds_st(
                            red,
                            out_gt + eq_offsets[j],
                            values[j].bitcast(fx.Float32),
                        )
            gpu.barrier()
            for batch in range_constexpr((topk + THREADS - 1) // THREADS):
                j = tid + batch * THREADS
                if (j >= n_win) & (j < count):
                    publish_slot(s, out_begin, j, lds_ld(red, j).bitcast(fx.Int32))

        def sel_digit(s, c, n_sl, level, shift, bits, lo, hi, n_chunks, prefix, remain):
            """One radix digit of row s on its slice c (of n_sl; keys lo .. hi - 1 in
            LDS): this slice's histogram of its keys under `prefix`, every
            slice's, the digit holding the remain-th key. Returns (digit, keys still
            needed in it, keys in it, keys above it, those in the slices before c,
            keys in it in the slices before c). From 4 rows the first digit's
            histogram is already published, and its totals zeroed."""
            top = shift + bits
            hbase = ((s * len(DIGITS) + level) * SEL_SLICES) * HIST_PAIRS
            if const_expr(level != 0):
                if tid < 64:
                    lds_st(sbins, tid, fx.Int32(0))
                    lds_st(stot, tid, fx.Int32(0))
                gpu.barrier()
                for chunk in range(fx.Int32(0), n_chunks, fx.Int32(1)):
                    slots = chunk_slots(fx.Int32(chunk))
                    for j in range_constexpr(SEL_ITEMS):
                        key = fx.Uint32(lds_ld(skeys, slots[j]))
                        under = lo + slots[j] < hi
                        if const_expr(top < 32):
                            under = under & ((key >> top) == (prefix >> top))
                        if under:
                            fx.atomic_add(
                                sbins
                                + fx.Int32((key >> shift) & fx.Uint32((1 << bits) - 1)),
                                fx.Int32(1),
                                syncscope="workgroup",
                            )
                gpu.barrier()
                if tid < HIST_PAIRS:
                    put(
                        mb("sel_hist"),
                        hbase + c * HIST_PAIRS + tid,
                        lds_ld(sbins, 2 * tid) | (lds_ld(sbins, 2 * tid + 1) << 16),
                    )
            n_pairs = n_sl * HIST_PAIRS
            qs = [fx.Int32(tid) + q * THREADS for q in range(4)]
            got = poll(
                [(mb("sel_hist"), hbase + fx.min(q, n_pairs - 1), 1) for q in qs],
                batch=4,
            )
            words = [(qs[q] < n_pairs).select(got[q][0], fx.Int32(0)) for q in range(4)]
            for q in range_constexpr(4):
                bin2 = (qs[q] % HIST_PAIRS) * 2
                fx.atomic_add(
                    stot + bin2, words[q] & fx.Int32(0xFFFF), syncscope="workgroup"
                )
                fx.atomic_add(
                    stot + bin2 + 1,
                    (words[q] >> 16) & fx.Int32(0xFFFF),
                    syncscope="workgroup",
                )
            gpu.barrier()
            # the digit holding the remain-th key: wave 0 scans from the top
            if wave == 0:
                cnt = lds_ld(stot, 63 - fx.Int32(lane))
                inc = fx.coop.warp_inclusive_scan(cnt, fx.ReductionOp.ADD, width=64)
                above = inc - cnt
                if (above < remain) & (inc >= remain):
                    lds_st(sbins, 64, 63 - fx.Int32(lane))
                    lds_st(sbins, 65, remain - above)
                    lds_st(sbins, 66, cnt)
                    lds_st(sbins, 67, above)
            gpu.barrier()
            digit = lds_ld(sbins, 64)
            rem = lds_ld(sbins, 65)
            in_bin = lds_ld(sbins, 66)
            a_all = lds_ld(sbins, 67)
            # the slices before c: their keys above the digit and in it
            mine_above = fx.Int32(0)
            mine_in = fx.Int32(0)
            for q in range_constexpr(4):
                before = (qs[q] < n_pairs) & (qs[q] // HIST_PAIRS < c)
                for h in range_constexpr(2):
                    bn = (qs[q] % HIST_PAIRS) * 2 + h
                    n_b = before.select(
                        (words[q] >> (16 * h)) & fx.Int32(0xFFFF), fx.Int32(0)
                    )
                    mine_above = mine_above + (bn > digit).select(n_b, fx.Int32(0))
                    mine_in = mine_in + (bn == digit).select(n_b, fx.Int32(0))
            sums = block_isums([mine_above, mine_in])
            return digit, rem, in_bin, a_all, sums[0], sums[1]

        def first_digit(s, c, bound, lo, hi, per):
            """From 4 rows: slice c's first-digit histogram (keys lo .. hi - 1, per
            a slice, of row s's bound) as the sum of its scoring runs' segments,
            published before its scores are read. The row's group of rows and so
            its runs are the scoring's: its rows are at consecutive positions, the
            group's last one bounds the run layout. Also zeroes the totals."""
            m = row_leads & ((fx.Int32(2) << s) - 1)
            lead = fx.Int32(0)
            for r in range_constexpr(S):
                lead = (((m >> r) & 1) != 0).select(fx.Int32(r), lead)
            n_rows = fx.Int32(
                (sizes >> (fx.Int64(lead) * GROUP_BITS))
                & fx.Int64((1 << GROUP_BITS) - 1)
            )
            bound_g = bound + lead + n_rows - 1 - s
            n_pg = (bound_g + 64 - 1) // 64
            runs = fx.min(fx.Int32(SCORE_CTAS), (n_pg + SCORE_PAGES - 1) // SCORE_PAGES)
            per_g = (n_pg + runs - 1) // runs
            even = runs == SCORE_CTAS

            p0 = lo // 64
            r0 = even.select(((p0 + 1) * runs - 1) // n_pg, p0 // per_g)
            # thread: run r0 + tid / 32 (r0's when that run starts past the slice),
            # pair tid % 32 of the run's segment in this slice: its second when the
            # run starts in the slice before
            i = fx.Int32(tid) // HIST_PAIRS
            p_lo = even.select((r0 + i) * n_pg // runs, (r0 + i) * per_g)
            mine = p_lo <= (hi - 1) // 64
            run = mine.select(r0 + i, r0)
            seg = (mine & (p_lo * 64 < lo)).select(fx.Int32(1), fx.Int32(0))
            w = poll(
                [
                    (
                        mb("score_hist"),
                        ((s * G + run) * 2 + seg) * HIST_PAIRS
                        + fx.Int32(tid) % HIST_PAIRS,
                        1,
                    )
                ],
                batch=1,
            )[0][0]
            lds_st(red_i, tid, mine.select(w, fx.Int32(0)))
            if tid < 64:
                lds_st(stot, tid, fx.Int32(0))
            gpu.barrier()
            # a bin's sum is at most the slice's keys (< 2^16): pairs add as words
            if tid < HIST_PAIRS:
                total = lds_ld(red_i, tid)
                for q in range_constexpr(1, THREADS // HIST_PAIRS):
                    total = total + lds_ld(red_i, q * HIST_PAIRS + tid)
                put(
                    mb("sel_hist"),
                    (s * len(DIGITS) * SEL_SLICES + c) * HIST_PAIRS + tid,
                    total,
                )

        def sel_place(st, p, i):
            """Place p of the slice's row := key i (its block id from LDS)."""
            s, req, out_begin, lo, hi, first_page = st[:6]
            blk = lds_ld(hist, SBT + i // 64 - first_page)
            publish_slot(s, out_begin, p, blk * 64 + i % 64)

        def sel_stage(st, chunk, in_base, e):
            """Entry e of a chunk's compacted keys under the prefix: a tie placed
            (at 32 bits) or a candidate staged for the row's first slice."""
            s, req, out_begin, lo, hi, first_page, low, lp, low_mask = st[:9]
            prefix_i, decided, remain, above_all, in_before = st[9:]
            word = lds_ld(skeys, chunk * SEL_CHUNK + e)
            pos = lo + chunk * SEL_CHUNK + (word & fx.Int32(0xFFF))
            rk = in_before + in_base + e
            if (decided == 32) & (rk < remain):
                sel_place(st, above_all + rk, pos)
            if decided != 32:
                blk = lds_ld(hist, SBT + pos // 64 - first_page)
                put2(
                    mb("sel_cand"),
                    (s * SEL_CAP + rk) * 2,
                    prefix_i | fx.Int32(fx.Uint32(word) >> 12),
                    blk * 64 + pos % 64,
                )

        def sel_place_chunk(st, chunk):
            """A chunk's keys under the prefix, compacted in place in its own LDS
            words (a word each: the key's bits below the prefix, its place in the
            chunk), then staged or placed a thread an entry; its keys above the
            prefix listed after the slice's keys."""
            s, req, out_begin, lo, hi, first_page, low, lp, low_mask = st[:9]
            slots = chunk_slots(chunk)
            ks = [fx.Uint32(lds_ld(skeys, q)) for q in slots]
            valid = [lo + q < hi for q in slots]
            above_f = [v & ((k >> low) > lp) for v, k in zip(valid, ks)]
            in_f = [v & ((k >> low) == lp) for v, k in zip(valid, ks)]
            a_offs, i_offs, _, in_end = scan_pair(above_f, in_f, chunk & 1)
            in_base = lds_ld(keys, 273 + (chunk & 1) * 2)
            gpu.barrier()
            for j in range_constexpr(SEL_ITEMS):
                if above_f[j]:
                    lds_st(skeys, SALIST + a_offs[j], lo + slots[j])
                if in_f[j]:
                    lds_st(
                        skeys,
                        chunk * SEL_CHUNK + i_offs[j] - in_base,
                        (fx.Int32(ks[j] & low_mask) << 12)
                        | (slots[j] - chunk * SEL_CHUNK),
                    )
            gpu.barrier()
            for e in range(fx.Int32(tid), in_end - in_base, fx.Int32(THREADS)):
                sel_stage(st, chunk, in_base, fx.Int32(e))

        # Rows' slices interleave (slice c of row s is task c * S + s) when every
        # row has at most G / S slices, so short rows' slices share one compact
        # range of CTAs; else each row's take a run of SEL_SLICES tasks, whole rows
        # a round of the grid, so a row never waits on a slice queued behind another
        # row's.
        max_slices = fx.Int32(0)
        for r in range_constexpr(S):
            max_slices = fx.max(
                max_slices, select_slices(index_bound(r), fx.min, fx.max)[0]
            )
        interleave = _uniform(max_slices) * S <= G
        for t in range(start("index_slice"), S * SEL_SLICES, G):
            t = fx.Int32(t)
            s = interleave.select(t % S, t // SEL_SLICES)
            c = interleave.select(t // S, t % SEL_SLICES)
            bound = _uniform(index_bound(s))
            n_sl, per = select_slices(bound, fx.min, fx.max)
            # the timeline's task: the row's slice, whatever the CTA
            t = s * SEL_SLICES + c
            if (bound > 0) & (c < n_sl):
                # the selection's and split's code, while the scores are pending
                warm_code(65536)
                req = _uniform(index_request(s))
                count = fx.min(fx.Int32(topk), bound)
                out_begin, _ = row_index_bounds(s)
                lo = c * per
                hi = fx.min(lo + per, bound)
                n_chunks = (per + SEL_CHUNK - 1) // SEL_CHUNK
                first_page = lo // 64
                n_pages = (hi + 64 - 1) // 64 - first_page
                for pg in range(fx.Int32(tid), n_pages, fx.Int32(THREADS)):
                    pg = fx.Int32(pg)
                    lds_st(
                        hist,
                        SBT + pg,
                        index_block(req, (first_page + pg) * 64),
                    )

                def stage_scores(chunk, between=None):
                    """A chunk of the slice's scores, as radix keys in LDS."""
                    slots = chunk_slots(chunk)
                    vals = poll(
                        [
                            (
                                mb("index_scores"),
                                s * index_max_seq + fx.max(fx.min(lo + q, hi - 1), lo),
                                1,
                            )
                            for q in slots
                        ],
                        batch=SEL_ITEMS,
                        between=between,
                    )
                    for j in range_constexpr(SEL_ITEMS):
                        lds_st(skeys, slots[j], radix_key(vals[j][0]))

                chunk0 = 0
                # the first chunk's scores load while the first digit is summed
                stage_scores(fx.Int32(0), lambda: first_digit(s, c, bound, lo, hi, per))
                chunk0 = 1
                for chunk in range(fx.Int32(chunk0), n_chunks, fx.Int32(1)):
                    stage_scores(fx.Int32(chunk))
                gpu.barrier()
                prefix, remain = fx.Uint32(0), count
                above_before, above_all = fx.Int32(0), fx.Int32(0)
                in_before, in_all = fx.Int32(0), fx.Int32(0)
                done, decided = fx.Int32(0), fx.Int32(0)
                for level, (shift, bits) in enumerate(DIGITS):
                    if done == 0:
                        digit, remain, in_all, a_all, a_before, in_before = sel_digit(
                            s,
                            c,
                            n_sl,
                            level,
                            shift,
                            bits,
                            lo,
                            hi,
                            n_chunks,
                            prefix,
                            remain,
                        )
                        above_all = above_all + a_all
                        above_before = above_before + a_before
                        prefix = prefix | (fx.Uint32(digit) << shift)
                        if const_expr(shift == 0):
                            done = fx.Int32(1)
                            decided = fx.Int32(32)
                        elif const_expr(32 - shift in (12, 24)):
                            fits = in_all <= SEL_CAP
                            done = fits.select(fx.Int32(1), fx.Int32(0))
                            decided = fits.select(fx.Int32(32 - shift), fx.Int32(0))
                # this slice's keys above the threshold's prefix take their places;
                # its keys under it are ties placed, or candidates staged
                low = fx.Uint32(32 - decided)
                lp = prefix >> low
                # the key bits below the prefix (none at 32 bits)
                low_mask = (decided < 32).select(
                    fx.Uint32(0xFFFFFFFF) >> fx.Uint32(fx.min(decided, fx.Int32(31))),
                    fx.Uint32(0),
                )

                st = (
                    s,
                    req,
                    out_begin,
                    lo,
                    hi,
                    first_page,
                    low,
                    lp,
                    low_mask,
                    fx.Int32(prefix.bitcast(fx.Int32)),
                    decided,
                    remain,
                    above_all,
                    in_before,
                )

                set_bases(fx.Int32(0), fx.Int32(0))
                for pchunk in range(fx.Int32(0), n_chunks, fx.Int32(1)):
                    sel_place_chunk(st, fx.Int32(pchunk))
                gpu.barrier()
                n_above = lds_ld(keys, 272 + (n_chunks & 1) * 2)
                for pe in range(fx.Int32(tid), n_above, fx.Int32(THREADS)):
                    sel_place(
                        st,
                        above_before + fx.Int32(pe),
                        lds_ld(skeys, SALIST + fx.Int32(pe)),
                    )
                # the row's first slice resolves the candidates
                if (c == 0) & (decided < 32):
                    gpu.barrier()
                    for c0 in range(fx.Int32(0), in_all, fx.Int32(4 * THREADS)):
                        cs = [
                            fx.Int32(c0) + fx.Int32(tid) + q * THREADS for q in range(4)
                        ]
                        kv = poll(
                            [
                                (
                                    mb("sel_cand"),
                                    (s * SEL_CAP + fx.min(ci, in_all - 1)) * 2,
                                    2,
                                )
                                for ci in cs
                            ],
                            batch=4,
                        )
                        for q in range_constexpr(4):
                            if cs[q] < in_all:
                                lds_st(
                                    xs,
                                    SEL_BINS + cs[q] * 2,
                                    kv[q][0].bitcast(fx.Float32),
                                )
                                lds_st(
                                    xs,
                                    SEL_BINS + cs[q] * 2 + 1,
                                    kv[q][1].bitcast(fx.Float32),
                                )
                    gpu.barrier()
                    if decided == 12:
                        resolve(s, req, out_begin, count, 20, prefix, remain, in_all)
                    else:
                        resolve(s, req, out_begin, count, 8, prefix, remain, in_all)
                gpu.barrier()


@traced
def stage_index_key(
    *,
    G,
    S,
    block_sums,
    index_arg,
    index_block_stride,
    index_scale_word,
    index_value_word,
    indices,
    ld_f32,
    ld_rope,
    mb,
    page_rsrc,
    poll,
    put,
    rope_cos,
    rope_sin,
    row_slot,
    row_writes_cache,
    start,
    tid,
    with_indexer,
    **_,
):
    """Each row's index key: LayerNorm, RoPE and Hadamard, written to the index cache."""
    if const_expr(with_indexer):
        # ========= 3a. each row's index key: LayerNorm, RoPE, Hadamard -> index cache
        # one task a row, on the row's q_norm CTA after its index-query tile
        for s in range(start("index_key"), S, G):
            s = fx.Int32(s)
            # the LayerNorm weight and bias and the RoPE factors ahead of the wait
            r_gik, r_bik = _rsrc(index_arg(5)), _rsrc(index_arg(6))
            r_index_cache = _rsrc(indices)
            i0 = fx.min(tid, INDEX_DIM // 2 - 1) * 2
            ik_g = [ld_f32(r_gik, i0 + j) for j in range(2)]
            ik_b = [ld_f32(r_bik, i0 + j) for j in range(2)]
            tpe = tid % (PE_DIM // 2)
            c = ld_rope(rope_cos, s, tpe)
            sn = ld_rope(rope_sin, s, tpe)
            slot = row_slot(s)
            active = row_writes_cache(s)
            # Index keys use LayerNorm (not RMSNorm), interleaved RoPE on the
            # first 64 dimensions, then the 128-point Hadamard that SGLang's
            # gfx950 indexer applies to the keys it caches and to its queries.
            # the row's key in one poll
            live = tid < INDEX_DIM
            ik_one = fx.min(tid, INDEX_DIM - 1)
            ik_two = fx.min(tid, INDEX_DIM // 2 - 1) * 2
            got = poll(
                [
                    (mb("index_k"), s * INDEX_DIM + ik_one, 1),
                    (mb("index_k"), s * INDEX_DIM + ik_two, 2),
                ]
            )
            ik = got[0][0].bitcast(fx.Float32)
            k0, k1 = got[1][0].bitcast(fx.Float32), got[1][1].bitcast(fx.Float32)
            mean = block_sums([live.select(ik, fx.Float32(0.0))])[0] * (1.0 / INDEX_DIM)
            centered = live.select(ik - mean, fx.Float32(0.0))
            rstd = _rsq(
                block_sums([centered * centered])[0] * (1.0 / INDEX_DIM) + 1.0e-6
            )
            if tid < INDEX_DIM // 2:
                v0 = (k0 - mean) * rstd * ik_g[0] + ik_b[0]
                v1 = (k1 - mean) * rstd * ik_g[1] + ik_b[1]
                if tid < PE_DIM // 2:
                    v0, v1 = v0 * c - v1 * sn, v0 * sn + v1 * c
                # the index cache's ue8m0 quant: scale = 2^ceil(log2(max(amax, 1e-4) / 448))
                amax = wave_max(fx.max(fmath.absf(v0), fmath.absf(v1)))
                bits = div_rn(
                    fx.max(amax, fx.Float32(1.0e-4)),
                    fx.Float32(FP8_MAX),
                    fx.Float32(1.0 / FP8_MAX),
                ).bitcast(fx.Int32)
                exponent = (bits >> 23) & fx.Int32(0xFF)
                exponent = exponent + ((bits & fx.Int32(0x7FFFFF)) != 0).select(
                    fx.Int32(1), fx.Int32(0)
                )
                k_scale = (exponent << 23).bitcast(fx.Float32)
                k_inv = ((fx.Int32(254) - exponent) << 23).bitcast(fx.Float32)
                q0, q1 = v0 * k_inv, v1 * k_inv
                word = fp8_pack4(q0, q1, _xshfl(q0, 1), _xshfl(q1, 1))
                block = slot // 64
                off = slot % 64
                r_index_page = (
                    page_rsrc(indices, block, index_block_stride)
                    if index_block_stride
                    else r_index_cache
                )
                block = fx.Int32(0) if index_block_stride else block
                if active & (tid % 2 == 0):
                    bo.buffer_store(
                        word, r_index_page, index_value_word(block, off, i0)
                    )
                if tid % 2 == 0:
                    put(mb("index_k8"), s * (INDEX_DIM // 4 + 1) + tid // 2, word)
                if tid == 0:
                    put(
                        mb("index_k8"),
                        s * (INDEX_DIM // 4 + 1) + INDEX_DIM // 4,
                        k_scale,
                    )
                if active & (tid == 0):
                    bo.buffer_store(k_scale, r_index_page, index_scale_word(block, off))
            gpu.barrier()


@traced
def stage_index_q(
    *,
    G,
    N_QB,
    S,
    bf16_pair,
    bf2_f32,
    emit_out,
    hint_wait,
    index_arg,
    lane,
    ld_rope,
    lds_ld,
    mb,
    mma_units,
    n_sel,
    outs,
    poll,
    put,
    put_bf,
    reduce_rows,
    rope_cos,
    rope_sin,
    stage_x_pairs,
    start,
    tid,
    unit_fp8x2,
    wave,
    with_indexer,
    **_,
):
    """Each row's index query, rotated and Hadamard-transformed once."""
    if const_expr(with_indexer):
        # The 128 CTAs without q_b work produce the other 128 index-query tiles
        # concurrently, the q_norm CTAs theirs right after q_norm (ahead of the
        # row's index key and KV rows). They reload q_a, but remove one full GEMV
        # from the q_b CTAs' serialized critical path.
        N_INDEX_Q_EXTRA = max(INDEX_Q_ROWS // INDEX_TILE - N_QB, 0)
        IQ_NKC = Q_LORA // 64
        IQ_UNITS = IQ_NKC // (2 * WAVES)
        r_wiq, r_siq = _rsrc(index_arg(3)), _rsrc(index_arg(4))

        def u_index_q(iq_t, units, c, r_wiq, r_siq):
            """K unit c of index-query tile iq_t, each wave taking `units` units
            of two 64-k chunks of the normalized q_lora rows (weights `r_wiq`, scales
            `r_siq`: the calling stage's resources)."""
            kc = (wave * units + c) * 2
            return unit_fp8x2(
                r_wiq,
                r_siq,
                iq_t,
                kc,
                IQ_NKC,
                Q_LORA,
                (n_sel() * Q_LORA + kc * 64) // 2,
                shuffled=False,
            )

        def index_q_extra(tt):
            iq_t = N_QB + tt
            pre = [u_index_q(iq_t, IQ_UNITS, c, r_wiq, r_siq) for c in range(IQ_UNITS)]
            hint_wait(
                S,
                lambda s: (mb("q_an"), (s * Q_LORA + Q_LORA - 2) // 2),
                mark=("index_q", iq_t),
            )
            stage_x_pairs("q_an", S * Q_LORA, lambda k: k)
            gpu.barrier()
            iq_acc = mma_units([fx.Float32(0.0) for _ in range(4)], pre)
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

        for tt in range(start("index_q"), N_INDEX_Q_EXTRA, G):
            index_q_extra(fx.Int32(tt))

        # ========= each row's index query, rotated and Hadamard-transformed once:
        # 8 heads a task, a wave a head, lane l holding values 2l and 2l + 1
        def index_qh_tasks():
            for t in range(start("index_qh"), S * INDEX_HEADS // 8, G):
                t = fx.Int32(t)
                s = t // (INDEX_HEADS // 8)
                h = (t % (INDEX_HEADS // 8)) * 8 + fx.Int32(wave)
                kq = fx.Int32(lane) * 2
                c = ld_rope(rope_cos, s, fx.min(kq, PE_DIM - 2) // 2)
                sn = ld_rope(rope_sin, s, fx.min(kq, PE_DIM - 2) // 2)
                q_pair = s * (INDEX_Q_ROWS // 2) + h * (INDEX_DIM // 2) + fx.Int32(lane)
                q0, q1 = bf2_f32(poll([(mb("index_q"), q_pair, 1)])[0][0])
                if kq < PE_DIM:
                    q0, q1 = q0 * c - q1 * sn, q0 * sn + q1 * c
                put(mb("index_qh"), q_pair, bf16_pair(q0, q1))

        # At TP4 q_b runs on every CTA and its tasks, later in a CTA's order,
        # produce every index-query tile, so these tasks run after q_b there
        assert N_INDEX_Q_EXTRA >= 0
        if const_expr(N_INDEX_Q_EXTRA > 0):
            index_qh_tasks()
    return ((u_index_q if with_indexer else None),)
