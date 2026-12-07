# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels of the fused LM head / sampling / verify path of the
DeepSeek-V4.1 mono decode (PLAN_V2 M8, G3).

The vocabulary is sharded over the TP ranks. Instead of all-gathering the
logits ([rows, 129280] bf16) and running vLLM's logits-stats, rejection and
resample kernels, each rank reduces its own [rows, V / tp] logits to a few
words a row (`local_pick`), the ranks exchange those words (one tiny
all-gather), and one kernel per step (`verify`) reduces them across ranks and
verifies the drafts of every request.

Each (row, column split of the shard) is one program, so a 16160-column shard
row is read by 8 programs at once; the partials (one per split) are reduced
by `verify` together with the ranks', all in one 2D tile. Per partial, the
words (`W = 4 + 3 R`, int32 holding fp32 bit patterns) are

    0 m      max of z = logit / T over the split          (top-p rows)
    1 s      sum exp(z - m) over the split                (top-p rows)
    2 l_max  largest logit of the split
    3 id     its id (lowest on ties)
    4 + 3 r  score_r, id_r, logit_r of the split's best token of the r-th
             Gumbel race z + g_r (r = 0 is the row's draw; r > 0 only for
             top-p rows)

The Gumbel noise is vLLM's own (`murmur3_uniform32` keyed (request seed,
position of the row, global token id)), so a temperature row's draw equals
`gumbel_sample`'s on the same logits. Race r > 0 salts the seed with
`spec_step_seed(seed, r)`.

Top-p rows (nucleus sampling by rejection): the R races give R independent
draws y_r of softmax(z). A draw is inside the nucleus iff the probability
mass of the tokens with a larger logit is below top_p; the first draw inside
is a sample of the nucleus distribution (rejection sampling of p restricted
to the nucleus). If none of the R draws is inside, the greedy token is taken
(probability (1 - top_p) ** R at most). `mass` computes that mass per draw
over the shard.
"""

import functools

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _log1p_neg_stable,
    murmur3_uniform32,
    spec_step_seed,
    tl_rand32,
)

# Races of a top-p row.
TOPP_RACES = 8
# Columns of a shard row one program reads.
SPLIT = 2048
_INT_MAX = tl.constexpr(0x7FFFFFFF)
_NEG_INF = tl.constexpr(float("-inf"))


class StopIds:
    """The per-request stop tokens that min_tokens masks (vLLM's
    LogitBiasState: [reqs, 128] ids, their counts, the lengths below which
    they are masked). `width` is the ids a row compares against."""

    def __init__(self, ids, num, min_lens, width: int) -> None:
        self.ids, self.num, self.min_lens = ids, num, min_lens
        self.width = triton.next_power_of_2(max(width, 1)) if width > 0 else 0

    def args(self, device):
        if self.width == 0:
            z = torch.zeros(1, dtype=torch.int32, device=device)
            return z, 0, z, z
        return self.ids, self.ids.stride(0), self.num, self.min_lens


_NO_STOP = StopIds(None, None, None, 0)


def _launch(kernel, grid, warmup: bool):
    """`kernel[grid]`, or with `warmup` the compile of that variant only."""
    return functools.partial(kernel.warmup, grid=grid) if warmup else kernel[grid]


@triton.jit
def _stop_ids(stop_ids_ptr, stop_stride, num_stop_ptr, min_lens_ptr, req_state, pos,
              STOP_N: tl.constexpr):  # fmt: skip
    """The token ids of the row's request that min_tokens masks at this
    position (-1 when none): as vLLM's `_bias_kernel` applies them."""
    num_stop = tl.load(num_stop_ptr + req_state)
    min_len = tl.load(min_lens_ptr + req_state)
    on = (num_stop > 0) & (pos + 1 < min_len)
    sidx = tl.arange(0, STOP_N)
    return tl.load(
        stop_ids_ptr + req_state * stop_stride + sidx,
        mask=(sidx < num_stop) & on,
        other=-1,
    )


def pack_words(races: int) -> int:
    return 4 + 3 * races


@triton.jit
def _f32_word(x):
    return x.to(tl.int32, bitcast=True)


@triton.jit
def _word_f32(x):
    return x.to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["vocab_start", "n_valid"])
def _local_pick_kernel(
    logits_ptr,
    logits_stride,
    out_ptr,
    expanded_idx_mapping_ptr,
    temperature_ptr,
    top_p_ptr,
    seed_ptr,
    logits_indices_ptr,
    positions_ptr,
    stop_ids_ptr,
    stop_stride,
    num_stop_ptr,
    min_lens_ptr,
    vocab_start,
    n_valid,
    SPLITS: tl.constexpr,
    SPLIT_COLS: tl.constexpr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    SAMPLE: tl.constexpr,
    TOPP: tl.constexpr,
    STOP_N: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    req_state = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    temp = tl.load(temperature_ptr + req_state).to(tl.float32)
    top_p = tl.load(top_p_ptr + req_state).to(tl.float32)
    seed = tl.load(seed_ptr + req_state)
    pos = tl.load(positions_ptr + tl.load(logits_indices_ptr + row))
    topp_i = ((temp != 0.0) & (top_p < 1.0)).to(tl.int32)
    row_ptr = logits_ptr + row.to(tl.int64) * logits_stride
    col0 = split * SPLIT_COLS
    if STOP_N > 0:
        sids = _stop_ids(
            stop_ids_ptr,
            stop_stride,
            num_stop_ptr,
            min_lens_ptr,
            req_state,
            pos,
            STOP_N,
        )

    best_l = tl.full((), _NEG_INF, tl.float32)
    best_i = tl.full((), 0, tl.int32) + vocab_start + col0
    rr = tl.arange(0, R)
    cand_s = tl.full((R,), _NEG_INF, tl.float32)
    cand_i = tl.zeros((R,), tl.int32) + vocab_start + col0
    cand_l = tl.full((R,), _NEG_INF, tl.float32)
    m_run = tl.full((), _NEG_INF, tl.float32)
    s_run = tl.zeros((), tl.float32)

    for start in range(col0, tl.minimum(col0 + SPLIT_COLS, n_valid), BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = (offs < n_valid) & (offs < col0 + SPLIT_COLS)
        lg = tl.load(row_ptr + offs, mask=mask, other=_NEG_INF).to(tl.float32)
        lg = tl.where(lg != lg, _NEG_INF, lg)
        if STOP_N > 0:
            hit = tl.sum(
                ((vocab_start + offs)[:, None] == sids[None, :]).to(tl.int32), axis=1
            )
            lg = tl.where(hit > 0, _NEG_INF, lg)
        # Greedy candidate: strict > keeps the earlier (lower) id on ties.
        bmax = tl.max(lg, axis=0)
        bidx = tl.argmax(lg, axis=0)
        upd = bmax > best_l
        best_l = tl.where(upd, bmax, best_l)
        best_i = tl.where(upd, vocab_start + start + bidx, best_i)
        if SAMPLE:
            gid = vocab_start + offs
            z = tl.where(temp != 1.0, lg / temp, lg)
            seeds = spec_step_seed(seed, rr)
            u = murmur3_uniform32(seeds[:, None], pos, gid[None, :])
            noise = -tl.log(-_log1p_neg_stable(u))
            score = z[None, :] + noise
            live = mask[None, :] & (rr[:, None] <= topp_i * (R - 1))
            score = tl.where(live, score, _NEG_INF)
            smax = tl.max(score, axis=1)
            sidx = tl.argmax(score, axis=1)
            sel = offs[None, :] == (start + sidx)[:, None]
            slg = tl.sum(tl.where(sel, lg[None, :], 0.0), axis=1)
            sup = smax > cand_s
            cand_s = tl.where(sup, smax, cand_s)
            cand_i = tl.where(sup, vocab_start + start + sidx, cand_i)
            cand_l = tl.where(sup, slg, cand_l)
            if TOPP:
                zmax = tl.max(z, axis=0)
                m_new = tl.maximum(m_run, zmax)
                m_safe = tl.where(m_new == _NEG_INF, 0.0, m_new)
                e = tl.where(mask, tl.exp(z - m_safe), 0.0)
                s_run = s_run * tl.exp(m_run - m_safe) + tl.sum(e, axis=0)
                m_run = m_new

    base = out_ptr + (row * SPLITS + split).to(tl.int64) * W
    tl.store(base + 0, _f32_word(m_run))
    tl.store(base + 1, _f32_word(s_run))
    tl.store(base + 2, _f32_word(best_l))
    tl.store(base + 3, best_i)
    tl.store(base + 4 + 3 * rr, _f32_word(cand_s))
    tl.store(base + 5 + 3 * rr, cand_i)
    tl.store(base + 6 + 3 * rr, _f32_word(cand_l))


def num_splits(local_cols: int) -> int:
    return triton.cdiv(local_cols, SPLIT)


def local_pick(
    logits: torch.Tensor,
    out: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    top_p: torch.Tensor,
    seeds: torch.Tensor,
    logits_indices: torch.Tensor,
    positions: torch.Tensor,
    vocab_start: int,
    n_valid: int,
    sample: bool,
    topp: bool,
    stop: "StopIds | None" = None,
    warmup: bool = False,
) -> None:
    """out: [rows, splits, W] int32 (splits = num_splits(logits.shape[1]))."""
    rows = logits.shape[0]
    races = TOPP_RACES if topp else 1
    splits = num_splits(logits.shape[1])
    assert out.shape == (rows, splits, pack_words(races))
    _launch(_local_pick_kernel, (rows, splits), warmup)(
        logits,
        logits.stride(0),
        out,
        expanded_idx_mapping,
        temperature,
        top_p,
        seeds,
        logits_indices,
        positions,
        *(stop or _NO_STOP).args(logits.device),
        vocab_start,
        n_valid,
        SPLITS=splits,
        SPLIT_COLS=SPLIT,
        BLOCK=1024 if races == 1 else 512,
        R=races,
        W=pack_words(races),
        SAMPLE=sample,
        TOPP=topp,
        STOP_N=(stop or _NO_STOP).width,
        num_warps=4,
    )


@triton.jit
def _part_base(g_ptr, row, rows, j, S: tl.constexpr, W: tl.constexpr):
    """Address of the words of partial j (rank j // S, split j % S) of a row
    in the gathered tensor [tp, rows, S, W]."""
    return g_ptr + ((j // S) * rows + row) * (S * W) + (j % S) * W


@triton.jit
def _tile_mask(rm, j, NP):
    return rm[:, None] & (j < NP)


@triton.jit
def _stats_tile(
    g_ptr, row, rm, rows, NP, S: tl.constexpr, W: tl.constexpr, TPS: tl.constexpr
):
    """(M, Z) of z over the whole vocabulary, per row of the tile."""
    j = tl.arange(0, TPS)[None, :]
    mk = _tile_mask(rm, j, NP)
    base = _part_base(g_ptr, row[:, None], rows, j, S, W)
    m = tl.where(mk, _word_f32(tl.load(base + 0, mask=mk, other=0)), _NEG_INF)
    s = _word_f32(tl.load(base + 1, mask=mk, other=0))
    big = tl.max(m, axis=1)
    big = tl.where(big == _NEG_INF, 0.0, big)
    z = tl.sum(
        tl.where(mk & (m != _NEG_INF), s * tl.exp(m - big[:, None]), 0.0), axis=1
    )
    return big, z


@triton.jit
def _argmax_tile(
    g_ptr, row, rm, rows, NP, S: tl.constexpr, W: tl.constexpr, TPS: tl.constexpr
):
    """Id of the largest logit of the vocabulary (lowest on ties), per row."""
    j = tl.arange(0, TPS)[None, :]
    mk = _tile_mask(rm, j, NP)
    base = _part_base(g_ptr, row[:, None], rows, j, S, W)
    lv = tl.where(mk, _word_f32(tl.load(base + 2, mask=mk, other=0)), _NEG_INF)
    ids = tl.load(base + 3, mask=mk, other=_INT_MAX)
    best = tl.max(lv, axis=1)
    return tl.min(tl.where(lv == best[:, None], ids, _INT_MAX), axis=1)


@triton.jit
def _cands_tile(
    g_ptr,
    row,
    rm,
    rows,
    NP,
    S: tl.constexpr,
    W: tl.constexpr,
    TPS: tl.constexpr,
    R: tl.constexpr,
):
    """The R draws over the whole vocabulary, per row: ids [QP, R], logits."""
    j = tl.arange(0, TPS)[None, None, :]
    rr = tl.arange(0, R)[None, :, None]
    mk = rm[:, None, None] & (j < NP) & (rr >= 0)
    base = _part_base(g_ptr, row[:, None, None], rows, j, S, W) + 3 * rr
    sc = tl.where(mk, _word_f32(tl.load(base + 4, mask=mk, other=0)), _NEG_INF)
    ids = tl.load(base + 5, mask=mk, other=_INT_MAX)
    lg = _word_f32(tl.load(base + 6, mask=mk, other=0))
    best = tl.max(sc, axis=2)
    win = (sc == best[:, :, None]) & mk
    wid = tl.min(tl.where(win, ids, _INT_MAX), axis=2)
    wlg = tl.max(tl.where(win & (ids == wid[:, :, None]), lg, _NEG_INF), axis=2)
    return wid, wlg


@triton.jit(do_not_specialize=["vocab_start", "n_valid", "NP", "rows"])
def _mass_kernel(
    logits_ptr,
    logits_stride,
    g_ptr,
    mass_ptr,
    expanded_idx_mapping_ptr,
    temperature_ptr,
    logits_indices_ptr,
    positions_ptr,
    stop_ids_ptr,
    stop_stride,
    num_stop_ptr,
    min_lens_ptr,
    vocab_start,
    n_valid,
    NP,
    rows,
    SPLITS: tl.constexpr,
    SPLIT_COLS: tl.constexpr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
    TPS: tl.constexpr,
    W: tl.constexpr,
    STOP_N: tl.constexpr,
):
    """Per row and draw: sum over this program's columns of exp(z - M) of the
    tokens whose logit is larger than the draw's."""
    row = tl.program_id(0)
    split = tl.program_id(1)
    req_state = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    temp = tl.load(temperature_ptr + req_state).to(tl.float32)
    one = tl.arange(0, 1)
    rvec = row + one
    rm = one >= 0
    big, _z = _stats_tile(g_ptr, rvec, rm, rows, NP, SPLITS, W, TPS)
    _ids, thr = _cands_tile(g_ptr, rvec, rm, rows, NP, SPLITS, W, TPS, R)
    big_s = tl.sum(big, axis=0)
    thr_r = tl.sum(thr, axis=0)
    col0 = split * SPLIT_COLS
    row_ptr = logits_ptr + row.to(tl.int64) * logits_stride
    acc = tl.zeros((R,), tl.float32)
    if STOP_N > 0:
        pos = tl.load(positions_ptr + tl.load(logits_indices_ptr + row))
        sids = _stop_ids(
            stop_ids_ptr,
            stop_stride,
            num_stop_ptr,
            min_lens_ptr,
            req_state,
            pos,
            STOP_N,
        )
    for start in range(col0, tl.minimum(col0 + SPLIT_COLS, n_valid), BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = (offs < n_valid) & (offs < col0 + SPLIT_COLS)
        lg = tl.load(row_ptr + offs, mask=mask, other=_NEG_INF).to(tl.float32)
        lg = tl.where(lg != lg, _NEG_INF, lg)
        if STOP_N > 0:
            hit = tl.sum(
                ((vocab_start + offs)[:, None] == sids[None, :]).to(tl.int32), axis=1
            )
            lg = tl.where(hit > 0, _NEG_INF, lg)
        z = tl.where(temp != 1.0, lg / temp, lg)
        e = tl.where(mask, tl.exp(z - big_s), 0.0)
        above = lg[None, :] > thr_r[:, None]
        acc += tl.sum(tl.where(above, e[None, :], 0.0), axis=1)
    rr = tl.arange(0, R)
    tl.store(mass_ptr + (row * SPLITS + split) * R + rr, acc)


def mass(
    logits: torch.Tensor,
    gathered: torch.Tensor,
    out: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    vocab_start: int,
    n_valid: int,
    tp: int,
    logits_indices: torch.Tensor,
    positions: torch.Tensor,
    stop: "StopIds | None" = None,
    warmup: bool = False,
) -> None:
    """out: [rows, splits, TOPP_RACES] float32."""
    rows = logits.shape[0]
    splits = num_splits(logits.shape[1])
    _launch(_mass_kernel, (rows, splits), warmup)(
        logits,
        logits.stride(0),
        gathered,
        out,
        expanded_idx_mapping,
        temperature,
        logits_indices,
        positions,
        *(stop or _NO_STOP).args(logits.device),
        vocab_start,
        n_valid,
        tp * splits,
        rows,
        SPLITS=splits,
        SPLIT_COLS=SPLIT,
        BLOCK=512,
        R=TOPP_RACES,
        TPS=triton.next_power_of_2(tp * splits),
        W=pack_words(TOPP_RACES),
        STOP_N=(stop or _NO_STOP).width,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["NP", "rows"])
def _verify_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    num_rejected_ptr,
    g_ptr,
    mass_ptr,
    NP,
    rows,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    expanded_local_pos_ptr,
    logits_indices_ptr,
    input_ids_ptr,
    positions_ptr,
    seq_lens_ptr,
    prefill_len_ptr,
    temperature_ptr,
    top_p_ptr,
    seed_ptr,
    rates_ptr,
    S: tl.constexpr,
    TPS: tl.constexpr,
    QP: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    SAMPLE: tl.constexpr,
    TOPP: tl.constexpr,
    SYNTHETIC: tl.constexpr,
):
    """Per request: the picks of all its rows at once from the gathered
    partials of the ranks, then, in order, verification by match (or by the
    synthetic acceptance rates) of its drafts: the sampled tokens, num_sampled
    and num_rejected."""
    req = tl.program_id(0)
    req_state = tl.load(idx_mapping_ptr + req).to(tl.int64)
    start = tl.load(cu_num_logits_ptr + req)
    end = tl.load(cu_num_logits_ptr + req + 1)
    n = end - start
    seq_len = tl.load(seq_lens_ptr + req)
    prefill_len = tl.load(prefill_len_ptr + req_state)
    temp = tl.load(temperature_ptr + req_state).to(tl.float32)
    top_p = tl.load(top_p_ptr + req_state).to(tl.float32)
    seed = tl.load(seed_ptr + req_state)

    q = tl.arange(0, QP)
    qm = q < n
    rowv = start + q
    pick = _argmax_tile(g_ptr, rowv, qm, rows, NP, S, W, TPS)
    if SAMPLE:
        rr = tl.arange(0, R)[None, :]
        cid, _cl = _cands_tile(g_ptr, rowv, qm, rows, NP, S, W, TPS, R)
        drawn = tl.sum(tl.where(rr == 0, cid, 0), axis=1)
        if TOPP:
            _big, zsum = _stats_tile(g_ptr, rowv, qm, rows, NP, S, W, TPS)
            j3 = tl.arange(0, TPS)[None, None, :]
            r3 = tl.arange(0, R)[None, :, None]
            mk3 = qm[:, None, None] & (j3 < NP) & (r3 >= 0)
            mptr = (
                mass_ptr
                + ((j3 // S) * rows + rowv[:, None, None]) * (S * R)
                + (j3 % S) * R
                + r3
            )
            ms = tl.load(mptr, mask=mk3, other=0.0)
            frac = tl.sum(ms, axis=2) / zsum[:, None]
            first = tl.min(tl.where(frac < top_p, rr, R), axis=1)
            inside = tl.sum(tl.where(rr == first[:, None], cid, 0), axis=1)
            drawn = tl.where(top_p < 1.0, tl.where(first < R, inside, pick), drawn)
        pick = tl.where(temp != 0.0, drawn, pick)

    accepted = tl.zeros((), tl.int32)
    verifying = tl.full((), 1, tl.int32)
    for i in range(0, n):
        if verifying != 0:
            row = start + i
            out = tl.sum(tl.where(q == i, pick, 0), axis=0).to(tl.int64)
            if i < n - 1:
                nxt = tl.load(logits_indices_ptr + row + 1)
                draft = tl.load(input_ids_ptr + nxt).to(tl.int64)
                npos = tl.load(positions_ptr + nxt)
                nlocal = tl.load(expanded_local_pos_ptr + row + 1)
                placeholder = (nlocal > 0) & (npos - nlocal < prefill_len)
                if SYNTHETIC:
                    pos = tl.load(positions_ptr + tl.load(logits_indices_ptr + row))
                    u = tl_rand32(seed, pos, includes_zero=False)
                    acc = (u < tl.load(rates_ptr + i)) & ~placeholder
                else:
                    acc = (draft == out) & ~placeholder
                out = tl.where(acc, draft, out)
                accepted += acc.to(tl.int32)
                verifying = acc.to(tl.int32)
            tl.store(sampled_ptr + req * sampled_stride + i, out)
    num_sampled = accepted + 1
    chunked = seq_len < prefill_len
    tl.store(num_sampled_ptr + req, tl.where(chunked, 0, num_sampled))
    tl.store(num_rejected_ptr + req, tl.where(chunked, 0, n - num_sampled))


def verify(
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    gathered: torch.Tensor,
    mass_gathered: torch.Tensor | None,
    tp: int,
    local_cols: int,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    logits_indices: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    prefill_len: torch.Tensor,
    temperature: torch.Tensor,
    top_p: torch.Tensor,
    seeds: torch.Tensor,
    synthetic_rates: torch.Tensor | None,
    sample: bool,
    topp: bool,
    warmup: bool = False,
) -> None:
    """sampled: [num_reqs, width]; gathered: [tp, rows, splits, W] int32 of
    the ranks' `local_pick` outputs (splits = num_splits(local_cols))."""
    num_reqs = idx_mapping.shape[0]
    rows = logits_indices.shape[0]
    races = TOPP_RACES if topp else 1
    splits = num_splits(local_cols)
    _launch(_verify_kernel, (num_reqs,), warmup)(
        sampled,
        sampled.stride(0),
        num_sampled,
        num_rejected,
        gathered,
        mass_gathered if mass_gathered is not None else gathered,
        tp * splits,
        rows,
        cu_num_logits,
        idx_mapping,
        expanded_local_pos,
        logits_indices,
        input_ids,
        positions,
        seq_lens,
        prefill_len,
        temperature,
        top_p,
        seeds,
        synthetic_rates if synthetic_rates is not None else temperature,
        S=splits,
        TPS=triton.next_power_of_2(tp * splits),
        QP=triton.next_power_of_2(sampled.shape[1]),
        R=races,
        W=pack_words(races),
        SAMPLE=sample,
        TOPP=topp,
        SYNTHETIC=synthetic_rates is not None,
        num_warps=4 if topp else 2,
    )
