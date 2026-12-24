# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/glm/kernel.py
"""Section 5: the sparse MLA split (32 keys x 8 heads a tile), and its early KV loads.

Each stage is a traced function of the kernel's context (`kernel.py`): it takes the
names it reads as keyword arguments and returns the ones later stages read."""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.deepseek_v4.amd.mono.common.ops import rsrc as _rsrc
from vllm.models.deepseek_v4.amd.mono.common.ops import traced
from vllm.models.deepseek_v4.amd.mono.common.ops import xshfl as _xshfl
from vllm.models.deepseek_v4.amd.mono.common.plan import THREADS, WAVES
from vllm.models.glm_loop.amd.specialized_decode.mono.common.ops import (
    fp8_to_bf16x8 as _fp8_to_bf16x8,
)
from vllm.models.glm_loop.amd.specialized_decode.mono.common.ops import hw_exp as _exp
from vllm.models.glm_loop.amd.specialized_decode.mono.common.ops import (
    read_lane_i32,
    wave_max,
)

from .config import (
    KV_LORA,
    PE_DIM,
    SOFTMAX_SCALE,
)
from .layout import Q_B_TILE, UK_TILE, split_acc_head, split_score_column
from .tiles import NEG


@traced
def stage_split(
    *,
    G,
    H,
    KPW,
    KS,
    KT_OFF,
    N_SPLIT,
    N_UK,
    OUT_OFF,
    OUT_WORDS,
    PS,
    PT_OFF,
    QK_DIM,
    QS,
    RED_OFF,
    S,
    SC,
    SPLIT_EARLY,
    SPLIT_KEYS,
    UK_PER_HEAD,
    attn_keys,
    bf16_pair,
    get,
    hint_wait,
    indices,
    ktile,
    kv_cache,
    lane,
    lds_ld,
    lds_st,
    mb,
    misc,
    pe_cache,
    petile,
    pl,
    poll,
    put,
    put_bf,
    red,
    row_index_bounds,
    row_slot,
    row_writes_cache,
    scratch,
    split_early,
    split_kv_loads,
    split_tile_keys,
    start,
    tid,
    topk,
    v4f,
    wave,
    wave_sum,
    window,
    with_indexer,
    xs,
    **_,
):
    """The sparse MLA split: a tile's keys x a head group's partial softmax and latent sums."""
    r_kv = _rsrc(kv_cache)
    r_pe = _rsrc(pe_cache)
    r_idx = _rsrc(indices)

    def split_keys(t, s):
        """(keys in the tile's bank, the tile's place in it, in the window) of split
        tile t of sample s; wave 0 writes its cache rows to LDS (without the
        indexer)."""
        r_keys, index_base, nkeys, sparse, bank_t, in_window = split_tile_keys(t, s)
        if const_expr(not window):
            r_keys = r_idx
        if wave == 0:
            if lane < SPLIT_KEYS:
                k_pos = bank_t * SPLIT_KEYS + lane
                k_cl = (k_pos < nkeys).select(k_pos, 0)
                idx = fx.Int32(0)
                if sparse:
                    idx = fx.Int32(
                        bo.buffer_load(
                            r_keys, index_base + k_cl, vec_width=1, dtype=T.i32
                        )
                    )
                lds_st(attn_keys, lane, idx)
        return nkeys, bank_t, in_window

    # a row this launch appends, staged by split as bf16 pairs: latent then k_pe;
    # with the indexer, before the selection's wait, in the reduction and output
    # regions (q is staged by then), else in the (still unused) q region
    NEW_ROW_WORDS = (KV_LORA + PE_DIM) // 2
    assert S * NEW_ROW_WORDS <= KT_OFF, "new rows are staged in split's q region"
    NEW_ROWS_OFF = (RED_OFF + 3) // 4 * 4
    assert not with_indexer or (
        NEW_ROWS_OFF + S * NEW_ROW_WORDS <= OUT_OFF + OUT_WORDS
    ), "new rows are staged in split's reduction region"

    def stage_new_rows(base):
        """Every row this launch appends, from the cache tasks' kvnew / penew pairs,
        as bf16 pairs at LDS `base`."""
        pe_word = fx.min(tid - KV_LORA // 2, PE_DIM // 2 - 1)
        is_kv = tid < KV_LORA // 2
        got = poll(
            [
                (
                    is_kv.select(fx.Int64(SC["kvnew"]), fx.Int64(SC["penew"]))
                    + scratch,
                    is_kv.select(r * KV_LORA + tid * 2, r * PE_DIM + pe_word * 2),
                    2,
                )
                for r in range(S)
            ]
        )
        if tid < NEW_ROW_WORDS:
            for r in range_constexpr(S):
                a0 = got[r][0].bitcast(fx.Float32)
                a1 = got[r][1].bitcast(fx.Float32)
                lds_st(base, r * NEW_ROW_WORDS + tid, bf16_pair(a0, a1))

    def copy_new_rows(base, news):
        """This wave's keys that are rows this launch appends: their staged rows
        (at LDS `base`) to the keys' tile rows."""
        for jj in range_constexpr(KPW):
            j = wave * KPW + jj
            sn = news[jj]
            if sn >= 0:
                row = base + (sn * NEW_ROW_WORDS + lane * 4)
                fx.ptr_store(
                    fx.ptr_load(row, result_type=v4f),
                    ktile + (j * KS + lane * 4),
                )
                if lane < PE_DIM // 2:
                    lds_st(
                        petile,
                        j * PS + lane,
                        lds_ld(base, sn * NEW_ROW_WORDS + KV_LORA // 2 + lane),
                    )

    def new_rows():
        """(writes cache, slot) of every row of this launch, for gather_kv."""
        return [(row_writes_cache(s), row_slot(s)) for s in range(S)]

    def gather_kv(rows, early=None, staged=None, in_window=None):
        """Each wave copies its 8 keys' KV latent (1 KB) + k_pe (128 B) rows into
        the LDS tiles: the cache rows of all 8 keys are loaded at once (or were,
        `early`: (the keys a lane, their rows)), then, if any key is a row this
        launch appends, the CTA polls those rows from the cache tasks' kvnew /
        penew pairs (their loads issued behind the cache rows'; or they were,
        `staged`: their LDS base), then the rest is stored."""
        if const_expr(early is None):
            krows = [lds_ld(attn_keys, wave * KPW + jj) for jj in range(KPW)]
            raws = split_kv_loads(krows, r_kv, r_pe, in_window=in_window)
        else:
            krows = [read_lane_i32(early[0], jj) for jj in range(KPW)]
            raws = early[1]
        news = []
        for jj in range_constexpr(KPW):
            sn = fx.Int32(-1)
            for new_s in range_constexpr(S):
                active, slot = rows[new_s]
                if const_expr(in_window is not None):
                    # the prefix bank's slots are of another cache
                    active = active & in_window
                sn = (active & (krows[jj] == slot)).select(fx.Int32(new_s), sn)
            news.append(sn)
        if const_expr(staged is not None):
            copy_new_rows(staged, news)
        else:
            # every row this launch appends, if a key of this task is one: polled
            # once by the whole CTA into the (still unused) q region, then copied
            # to the keys' tile rows
            any_new = news[0] >= 0
            for jj in range_constexpr(1, KPW):
                any_new = any_new | (news[jj] >= 0)
            if lane == 0:
                lds_st(misc, wave, any_new.select(fx.Float32(1.0), fx.Float32(0.0)))
            gpu.barrier()
            block_new = lds_ld(misc, 0)
            for w in range_constexpr(1, WAVES):
                block_new = block_new + lds_ld(misc, w)
            if block_new > 0.0:
                stage_new_rows(xs)
                gpu.barrier()
                copy_new_rows(xs, news)
        for jj in range_constexpr(KPW):
            j = wave * KPW + jj
            kv, pe = raws[jj]
            if news[jj] < 0:
                fx.ptr_store(
                    _fp8_to_bf16x8(kv[0], kv[1]).bitcast(fx.Float32),
                    ktile + (j * KS + lane * 4),
                )
                if lane < PE_DIM // 8:
                    fx.ptr_store(
                        _fp8_to_bf16x8(pe[0], pe[1]).bitcast(fx.Float32),
                        petile + (j * PS + lane * 4),
                    )

    N_HEAD_GROUPS = H // WAVES

    def wait_q(tt, s):
        N_PE_T = PE_DIM // Q_B_TILE
        hint_wait(
            N_UK + H * N_PE_T + 1,
            lambda k: (
                (k < N_UK).select(
                    fx.Int64(SC["q_lat"]),
                    (k < N_UK + H * N_PE_T).select(
                        fx.Int64(SC["q_pe"]), fx.Int64(SC["penew"])
                    ),
                )
                + scratch,
                (k < N_UK).select(
                    (s * H + k // UK_PER_HEAD) * KV_LORA
                    + (k % UK_PER_HEAD) * UK_TILE
                    + UK_TILE
                    - 1,
                    (k < N_UK + H * N_PE_T).select(
                        (s * H + (k - N_UK) // N_PE_T) * PE_DIM
                        + ((k - N_UK) % N_PE_T) * Q_B_TILE
                        + Q_B_TILE
                        - 1,
                        s * PE_DIM + PE_DIM - 1,
                    ),
                ),
            ),
            mark=("split", tt),
        )

    def stage_q(s):
        """Q of all heads -> bf16 Q[h][576] (words h * 288 + d / 2): latent 512 then pe 64."""
        NQ = H * KV_LORA // 4 // THREADS
        tpe = fx.min(tid, H * PE_DIM // 4 - 1)
        qv = poll(
            [
                (mb("q_lat"), (s * H * KV_LORA + (tid + i * THREADS) * 4) // 2, 2)
                for i in range(NQ)
            ]
            + [(mb("q_pe"), (s * H * PE_DIM + tpe * 4) // 2, 2)]
        )
        for i in range_constexpr(NQ):
            w4 = tid + i * THREADS
            qw = (w4 // (KV_LORA // 4)) * QS + (w4 % (KV_LORA // 4)) * 2
            lds_st(xs, qw, qv[i][0].bitcast(fx.Float32))
            lds_st(xs, qw + 1, qv[i][1].bitcast(fx.Float32))
        if tid < H * PE_DIM // 4:
            hh = tid // (PE_DIM // 4)
            qw = hh * QS + KV_LORA // 2 + (tid % (PE_DIM // 4)) * 2
            lds_st(xs, qw, qv[NQ][0].bitcast(fx.Float32))
            lds_st(xs, qw + 1, qv[NQ][1].bitcast(fx.Float32))

    def split_wave_keys(t, s):
        """(nkeys, sparse, this wave's keys: lane j < KPW key j) of sample s's
        selection; each wave polls its own keys."""
        index_base, index_end = row_index_bounds(s)
        nkeys = index_end - index_base
        sparse = index_end > index_base
        k_pos = t * SPLIT_KEYS + wave * KPW + fx.min(lane, KPW - 1)
        idx = (k_pos < nkeys).select(k_pos, 0)
        if sparse:
            idx = get(mb("indices"), s * topk + idx)
        return nkeys, sparse, idx

    for tt in range(start("split"), S * N_HEAD_GROUPS * N_SPLIT, G):
        tt = fx.Int32(tt)
        s = tt // (N_HEAD_GROUPS * N_SPLIT)
        head_group = (tt // N_SPLIT) % N_HEAD_GROUPS
        t = tt % N_SPLIT
        h = head_group * WAVES + wave
        rows = new_rows()
        bank_t = t
        if const_expr(with_indexer):
            # q and this launch's rows are staged before the selection's wait;
            # once a wave's keys land it issues their cache rows
            wait_q(tt, s)
            stage_q(s)
            stage_new_rows(xs + NEW_ROWS_OFF)
            gpu.barrier()
            nkeys, sparse, wave_keys = split_wave_keys(t, s)
            gather_kv(
                rows,
                (
                    wave_keys,
                    split_kv_loads(
                        [read_lane_i32(wave_keys, jj) for jj in range(KPW)],
                        r_kv,
                        r_pe,
                    ),
                ),
                staged=xs + NEW_ROWS_OFF,
            )
        else:
            if const_expr(SPLIT_EARLY):  # the tile's rows are already loaded
                _, _, nkeys, _, bank_t, in_window = split_tile_keys(t, s)
            else:
                nkeys, bank_t, in_window = split_keys(t, s)
            gpu.barrier()
            # before waiting for q: the cache tasks end before uk
            gather_kv(
                rows,
                split_early if const_expr(SPLIT_EARLY) else None,
                in_window=in_window,
            )
            wait_q(tt, s)
            stage_q(s)
        gpu.barrier()
        # scores = K Q^T on MFMA.  The 64-key tile maps the eight waves to
        # (four row groups, two K halves); the batch-8 32-key tile uses two
        # row groups and four waves per K half.  All waves subsequently own
        # one attention head for softmax and P@V.
        hn = head_group * WAVES + fx.min(lane % 16, WAVES - 1)
        rgk = wave % (SPLIT_KEYS // 16)
        c = fx.Vector.filled(4, 0.0, fx.Float32)
        for st in range_constexpr(QK_DIM // 32 // 2):
            kst = ((wave // (SPLIT_KEYS // 16)) % 2) * (QK_DIM // 32 // 2) + st
            key = rgk * 16 + lane % 16
            kw = (kst < KV_LORA // 32).select(
                KT_OFF + key * KS + kst * 16,
                PT_OFF + key * PS + (kst - KV_LORA // 32) * 16,
            )
            a = fx.ptr_load(xs + (kw + (lane // 16) * 4), result_type=v4f).bitcast(
                fx.BFloat16
            )
            b = fx.ptr_load(
                xs + (hn * QS + kst * 16 + (lane // 16) * 4), result_type=v4f
            ).bitcast(fx.BFloat16)
            c = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, b, c]))
        if const_expr(SPLIT_KEYS == 64) or wave < 4:
            fx.ptr_store(c, red + (wave * 64 + lane) * 4)
        gpu.barrier()
        # split-local softmax: wave h, lane = key j (score = sum of the two K halves)
        kidx = bank_t * SPLIT_KEYS + lane
        valid = (lane < SPLIT_KEYS) & (kidx < nkeys)
        r16 = lane % 16
        cl = split_score_column(wave, lane)
        key_rg = fx.min(lane // 16, SPLIT_KEYS // 16 - 1)
        half_stride = SPLIT_KEYS // 16
        raw = lds_ld(red, (key_rg * 64 + cl) * 4 + r16 % 4) + lds_ld(
            red, ((key_rg + half_stride) * 64 + cl) * 4 + r16 % 4
        )
        sc_v = valid.select(raw * SOFTMAX_SCALE, fx.Float32(NEG))
        m = wave_max(sc_v)
        p = valid.select(_exp(sc_v - m), fx.Float32(0.0))
        lsum = wave_sum(p)
        p_n = _xshfl(p, 1)
        if (lane < SPLIT_KEYS) & (lane % 2 == 0):
            lds_st(pl, h * (SPLIT_KEYS // 2) + lane // 2, bf16_pair(p, p_n))
        gpu.barrier()
        # O = P V on MFMA: heads M, keys K, latent dims N.  Each V word holds
        # a dim pair (even dim low), so one read feeds two MFMAs (even / odd dims):
        # each wave owns 2 groups of 32 dims.  V is read key-strided from the tile.
        for g in range_constexpr(KV_LORA // 32 // WAVES):
            dw = (wave * (KV_LORA // 32 // WAVES) + g) * 16 + lane % 16  # dim pair word
            c0 = fx.Vector.filled(4, 0.0, fx.Float32)
            c1 = fx.Vector.filled(4, 0.0, fx.Float32)
            for js in range_constexpr(SPLIT_KEYS // 32):
                a = fx.ptr_load(
                    pl + (hn * (SPLIT_KEYS // 2) + js * 16 + (lane // 16) * 4),
                    result_type=v4f,
                ).bitcast(fx.BFloat16)
                ws = [
                    fx.ptr_load(
                        ktile + ((js * 32 + (lane // 16) * 8 + i) * KS + dw)
                    ).bitcast(fx.Int32)
                    for i in range(8)
                ]
                w_lo = [(ws[2 * i] & 0xFFFF) | (ws[2 * i + 1] << 16) for i in range(4)]
                w_hi = [
                    fx.Int32(fx.Uint32(ws[2 * i]) >> 16) | (ws[2 * i + 1] & -65536)
                    for i in range(4)
                ]
                b0 = fx.Vector.from_elements(w_lo, fx.Int32).bitcast(fx.BFloat16)
                b1 = fx.Vector.from_elements(w_hi, fx.Int32).bitcast(fx.BFloat16)
                c0 = fx.Vector(
                    rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, b0, c0])
                )
                c1 = fx.Vector(
                    rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a, b1, c1])
                )
            if lane < 32:
                for e in range_constexpr(4):
                    hh = split_acc_head(head_group, lane // 16, e)
                    put_bf(
                        mb("sp_acc"),
                        ((s * N_SPLIT + t) * H + hh) * KV_LORA + dw * 2,
                        [c0[e], c1[e]],
                    )
        if lane == 0:  # written last: the merge's readiness hint
            put(mb("sp_m"), (s * N_SPLIT + t) * H + h, m)
            put(mb("sp_l"), (s * N_SPLIT + t) * H + h, lsum)


@traced
def stage_split_early(
    *,
    H,
    KPW,
    N_SPLIT,
    N_SPLIT_TILES,
    SPLIT_EARLY,
    SPLIT_KEYS,
    kv_cache,
    lane,
    pe_cache,
    split_kv_loads,
    split_tile_keys,
    start,
    wave,
    **_,
):
    """Above 4 rows without the indexer: issue split's KV cache rows early, on CTAs that also hold a q_norm, q_b or uk task."""
    if const_expr(SPLIT_EARLY):
        e_tt = fx.Int32(start("split"))
        e_has = e_tt < N_SPLIT_TILES
        e_tt = fx.min(e_tt, N_SPLIT_TILES - 1)

        def e_rsrc(addr, live=None):
            """A CTA without a split tile loads nothing (no round trip to wait), nor
            does a tile without keys from its key list."""
            ok = e_has if live is None else e_has & live
            return bo.create_buffer_resource_from_addr(
                addr,
                num_records_bytes=ok.select(fx.Int64(0xFFFFFFFF), fx.Int64(0)),
            )

        # lane j < KPW: key j of this wave
        e_idx, e_base, e_keys, e_sparse, e_t, e_window = split_tile_keys(
            e_tt % N_SPLIT, e_tt // ((H // WAVES) * N_SPLIT), e_rsrc, keyed=True
        )
        e_pos = e_t * SPLIT_KEYS + wave * KPW + fx.min(lane, KPW - 1)
        e_cl = (e_pos < e_keys).select(e_pos, 0)
        e_key = fx.Int32(bo.buffer_load(e_idx, e_base + e_cl, vec_width=1, dtype=T.i32))
        e_key = e_sparse.select(e_key, fx.Int32(0))
        split_early = (
            e_key,
            split_kv_loads(
                [read_lane_i32(e_key, jj) for jj in range(KPW)],
                e_rsrc(kv_cache),
                e_rsrc(pe_cache),
                e_rsrc,
                e_window,
            ),
        )
    return ((split_early if SPLIT_EARLY else None),)


@traced
def split_plan(
    *,
    G,
    H,
    N_PREFIX,
    N_SPLIT,
    QK_DIM,
    S,
    SPLIT_KEYS,
    indices,
    kv_block_stride,
    kv_cache,
    kv_row_rsrc,
    lane,
    out_indices,
    sparse_kv_indptr,
    window,
    with_indexer,
    **_,
):
    """Split's tile geometry and its key / KV-row loaders."""
    KPW = SPLIT_KEYS // WAVES
    N_SPLIT_TILES = S * (H // WAVES) * N_SPLIT
    SPLIT_EARLY = S > 4 and not with_indexer and N_SPLIT_TILES <= G

    def split_bounds(s, indptr=None):
        """(first index, keys, sparse) of sample s's selection."""
        rs = _rsrc(sparse_kv_indptr) if indptr is None else indptr
        begin = fx.Int32(bo.buffer_load(rs, s, vec_width=1, dtype=T.i32))
        end = fx.Int32(bo.buffer_load(rs, s + 1, vec_width=1, dtype=T.i32))
        return begin, end - begin, end > begin

    def split_tile_keys(t, s, mk=None, keyed=False):
        """(resource, first index, keys, whether there are any, the tile's place in
        its bank, in the window) of split tile t of sample s. `mk` makes the
        resources; `keyed`: `mk(address, live)`, and the key list's resource holds
        nothing for a tile without keys, so a load at its first index reads 0 rather
        than the entry past the list's end."""
        begin, nkeys, some = split_bounds(
            s, None if mk is None else mk(sparse_kv_indptr)
        )
        mk = mk or _rsrc
        if const_expr(not window):
            keys = mk(indices, some) if keyed else mk(indices)
            return keys, begin, nkeys, some, t, None
        in_window = t >= N_PREFIX
        row = s * (window + 1)
        count = fx.Int32(
            bo.buffer_load(mk(out_indices), row + window, vec_width=1, dtype=T.i32)
        )
        nkeys = in_window.select(count, nkeys)
        keys = in_window.select(out_indices, indices)
        keys = mk(keys, nkeys > 0) if keyed else mk(keys)
        return (
            keys,
            in_window.select(row, begin),
            nkeys,
            nkeys > 0,
            in_window.select(t - N_PREFIX, t),
            in_window,
        )

    def split_kv_loads(krows, kv_rs, pe_rs, mk=None, in_window=None):
        """Issue the KV latent and k_pe cache rows of this wave's keys. Strided pages:
        one resource a key's row, made by `mk`."""
        pe_lanes = PE_DIM // 8
        pe_lane = fx.min(lane, pe_lanes - 1)
        raws = []
        for jj in range_constexpr(KPW):
            row = krows[jj] * (QK_DIM // 4)
            if const_expr(kv_block_stride):
                kv_rs = pe_rs = kv_row_rsrc(kv_cache, krows[jj], mk, in_window)
                row = fx.Int32(0)
            kv = fx.Vector(
                bo.buffer_load(kv_rs, row + lane * 2, vec_width=2, dtype=T.i32)
            )
            pe = fx.Vector(
                bo.buffer_load(
                    pe_rs,
                    row + KV_LORA // 4 + pe_lane * 2,
                    vec_width=2,
                    dtype=T.i32,
                )
            )
            raws.append((kv, pe))
        return raws

    return KPW, N_SPLIT_TILES, SPLIT_EARLY, split_kv_loads, split_tile_keys
