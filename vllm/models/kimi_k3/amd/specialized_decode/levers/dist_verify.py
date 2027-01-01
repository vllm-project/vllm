# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``K31_DIST_VERIFY=1``: the C1 verification chain on each rank's own vocabulary
shard, with two small cross-rank exchanges instead of the target and draft
logits all-gathers (TP8, one request, eight logits rows).

``fused_verify`` reads the full 8 x 163840 target and 7 x 163840 draft logits,
which every rank gathered (the NF12 head publishes 2.6 MB to every peer, the
Markov chain's readers pull 2.3 MB). Here a rank reads only its own 20480-column
shard of both and exchanges, in tagged 64-bit words written to the peers with
write-through stores (the ``fused_verify`` / ``context_publish`` protocol, the
generation in the high word, two parity halves so a fast peer never overwrites
words still being read):

1. statistics: workgroup (row, tile) of a rank reduces one 10240-column tile of
   a row (the seven target rows and the seven draft rows) to (max, sum exp), the
   logit of the drafted token when the tile owns it and the tile's argmax token;
   the four words go to every rank. The bonus row has no statistics (it never
   enters a log-probability).
2. every workgroup polls the 14 x 16 partials once, combines them into the target
   and draft log-sum-exps and the drafted tokens' log-probabilities, replays the
   acceptance of all seven steps at once and resamples ITS 256 columns of the
   first rejected (or the bonus) row; the (noised maximum, token) pair goes to
   every rank.
3. workgroup 0 of every rank polls the 8 x 80 pairs, takes the maximum (first
   index on ties) and writes the resampled token and the counts.

The expressions of every value are ``fused_verify``'s (log-probabilities from the
same statistics, residual logits, noise keyed by the global token id); only the
partition of the vocabulary into reduction blocks differs, so the FP32 sums
associate differently (last-bit differences of the log-sum-exps).

Operands are views of the full-width tensors: the rank's shard is the columns
``rank * 20480`` onward. Every rank must run the same sequence of launches.
"""

import os
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.levers.fused_verify import (
    _f32,
    _inserts,
    _lane0,
    _opaque0,
    _pick,
    _pick_f32,
    _pick_int,
    _sel8,
    _trap,
)
from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, tl_rand32
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_max_and_sumexp,
)

logger = init_logger(__name__)

TP = 8
SHARD = 20480  # a rank's vocabulary columns
NUM_STEPS = 7
# Statistics tiles a row per rank: 2 tiles of 10240 columns (loaded as 8192 + 2048).
NT_V = 2
NT = tl.constexpr(NT_V)
TILE = tl.constexpr(SHARD // NT_V)
NWG = 80  # workgroups: 14 * NT statistics tiles; every one resamples 256 columns
STAT_E = TP * NT_V  # partials a row
STAT_E_C = tl.constexpr(STAT_E)
E_PAD_V = 16  # the row's partial slots, padded to a power of two
E_PAD = tl.constexpr(E_PAD_V)
STAT_PLANES = 3  # max, sumexp, drafted logit (the argmax token when greedy)
# K31_DIST_VERIFY_COPIES: copies of the statistics region a sender writes (workgroup
# pid polls copy pid % COPIES): fewer pollers share a few uncached lines.
COPIES = int(os.getenv("K31_DIST_VERIFY_COPIES", "1"))
STAT_WORDS = 14 * STAT_PLANES * E_PAD_V  # words a copy
STAT_WORDS_C = tl.constexpr(STAT_WORDS)
COPIES_C = tl.constexpr(COPIES)
RES_BASE = tl.constexpr(COPIES * STAT_WORDS)
RES_WORDS = 2 * TP * NWG  # 1280
HALF = -(-(COPIES * STAT_WORDS + 2 * TP * NWG) // 64) * 64  # words a parity half
INBOX_WORDS = 2 * HALF
HALF_C = tl.constexpr(HALF)
INBOX_BYTES = INBOX_WORDS * 8
SPIN_LIMIT = tl.constexpr(1 << 22)
# Program size (warps).
WARPS = int(os.getenv("K31_DIST_VERIFY_WARPS", "4"))

assert RES_BASE.value + RES_WORDS <= HALF


def enabled() -> bool:
    return os.getenv("K31_DIST_VERIFY", "0") == "1"


@triton.jit
def _nap():
    # Back-off between polls (s_sleep units of 64 clocks).
    tl.inline_asm_elementwise(
        "s_sleep 1\n\tv_mov_b32 $0, 0",
        "=v",
        [],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wsend(addr, word64):
    """One write-through 64-bit store per lane (each lane its own word)."""
    tl.inline_asm_elementwise(
        "global_store_dwordx2 $1, $2, off sc0 sc1\n\ts_nop 2\n\tv_mov_b32 $0, 0",
        "=&v,v,v",
        [addr.to(tl.int64), word64.to(tl.int64, bitcast=True)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _bits(x):
    """The lane-0 bits of a 32-bit value, as a uniform scalar (see _send)."""
    return _lane0(x.to(tl.int32, bitcast=True))


@triton.jit
def _tagged(bits32, generation):
    return bits32.to(tl.uint32, bitcast=True).to(tl.uint64) | (
        generation.to(tl.uint32).to(tl.uint64) << 32
    )


@triton.jit
def _poll3(p0, p1, p2, mask, generation):
    """Poll three tagged word tensors until all carry ``generation``."""
    want = generation.to(tl.uint32).to(tl.uint64)
    z = _opaque0()
    a = tl.load(p0 + z, mask=mask, other=0, cache_modifier=".cv").to(
        tl.uint64, bitcast=True
    )
    b = tl.load(p1 + z, mask=mask, other=0, cache_modifier=".cv").to(
        tl.uint64, bitcast=True
    )
    c = tl.load(p2 + z, mask=mask, other=0, cache_modifier=".cv").to(
        tl.uint64, bitcast=True
    )
    good = ((a >> 32) == want) & ((b >> 32) == want) & ((c >> 32) == want)
    ok = tl.min(tl.where(mask, good, 1).to(tl.int32), axis=0)
    spins = 0
    while (ok == 0) & (spins < SPIN_LIMIT):
        _nap()
        z = _opaque0()
        a = tl.load(p0 + z, mask=mask, other=0, cache_modifier=".cv").to(
            tl.uint64, bitcast=True
        )
        b = tl.load(p1 + z, mask=mask, other=0, cache_modifier=".cv").to(
            tl.uint64, bitcast=True
        )
        c = tl.load(p2 + z, mask=mask, other=0, cache_modifier=".cv").to(
            tl.uint64, bitcast=True
        )
        good = ((a >> 32) == want) & ((b >> 32) == want) & ((c >> 32) == want)
        ok = tl.min(tl.where(mask, good, 1).to(tl.int32), axis=0)
        spins += 1
    if ok == 0:
        _trap()
    return (
        (a & 0xFFFFFFFF).to(tl.uint32),
        (b & 0xFFFFFFFF).to(tl.uint32),
        (c & 0xFFFFFFFF).to(tl.uint32),
    )


@triton.jit
def _poll2(p0, p1, mask, generation):
    """Poll two tagged word tensors until both carry ``generation``."""
    want = generation.to(tl.uint32).to(tl.uint64)
    z = _opaque0()
    a = tl.load(p0 + z, mask=mask, other=0, cache_modifier=".cv").to(
        tl.uint64, bitcast=True
    )
    b = tl.load(p1 + z, mask=mask, other=0, cache_modifier=".cv").to(
        tl.uint64, bitcast=True
    )
    good = ((a >> 32) == want) & ((b >> 32) == want)
    ok = tl.min(tl.where(mask, good, 1).to(tl.int32), axis=0)
    spins = 0
    while (ok == 0) & (spins < SPIN_LIMIT):
        _nap()
        z = _opaque0()
        a = tl.load(p0 + z, mask=mask, other=0, cache_modifier=".cv").to(
            tl.uint64, bitcast=True
        )
        b = tl.load(p1 + z, mask=mask, other=0, cache_modifier=".cv").to(
            tl.uint64, bitcast=True
        )
        good = ((a >> 32) == want) & ((b >> 32) == want)
        ok = tl.min(tl.where(mask, good, 1).to(tl.int32), axis=0)
        spins += 1
    if ok == 0:
        _trap()
    return (a & 0xFFFFFFFF).to(tl.uint32), (b & 0xFFFFFFFF).to(tl.uint32)


@triton.jit
def _lse_rows(maxes, sumexps):
    """Log-sum-exp over axis 1 of [rows, partials] (``_lse`` per row) and the
    row maxima."""
    gmax = tl.max(maxes, axis=1)
    gs = tl.sum(sumexps * tl.exp(maxes - gmax[:, None]), axis=1)
    return gmax + tl.log(gs), gmax


@triton.jit
def _tile_reduce(x, col0, local_tok, valid, N: tl.constexpr, greedy):
    """(max, sum exp, the drafted token's logit if inside, first argmax column)
    of an N-column fp32 block that starts at column ``col0``."""
    cols = col0 + tl.arange(0, N)
    m, s = _compute_max_and_sumexp(x)
    pick = tl.sum(tl.where((cols == local_tok) & valid, x, 0.0), axis=0)
    if greedy:
        _, idx = tl.max(x, axis=0, return_indices=True)
        idx = col0 + idx
    else:
        idx = col0 + tl.zeros((), tl.int32)
    return m, s, pick, idx


@triton.jit
def _push_stats(
    pid,
    r_temp,
    start_idx,
    BASE,
    rank,
    generation,
    half,
    draft_sampled_ptr,
    tstat_ptr,
    dstat_ptr,
    target_ptr,
    target_stride,
    draft_ptr,
    draft_stride_1,
    peers_ptr,
):
    """Row ``pid`` (0..6 target, 7..13 draft) of the non-greedy statistics: this
    rank's (max, sum exp) from the head's / the Markov producers' partials and the
    drafted token's logit (when this rank owns it), as tagged words to every rank's
    inbox at slot ``rank``."""
    is_draft_p = pid >= 7
    step_p = tl.where(is_draft_p, pid - 7, pid)
    s_draft_p = tl.load(draft_sampled_ptr + start_idx + 1 + step_p).to(tl.int64)
    tok_p = tl.maximum(s_draft_p, 0) - BASE
    owned = (s_draft_p >= 0) & (tok_p >= 0) & (tok_p < 20480)
    tok_c = tl.where(owned, tok_p, 0)
    b = tl.arange(0, 256)
    valid = tl.where(is_draft_p, b < 40, b < 256)
    t_addr = tstat_ptr.to(tl.int64) + ((b * 8 + step_p) * 2) * 4
    d_addr = dstat_ptr.to(tl.int64) + ((step_p * 40 + b) * 2) * 4
    addr = tl.where(is_draft_p, d_addr, t_addr)
    pm = tl.load(addr.to(tl.pointer_type(tl.float32)), mask=valid, other=float("-inf"))
    ps = tl.load((addr + 4).to(tl.pointer_type(tl.float32)), mask=valid, other=0.0)
    val_addr = tl.where(
        is_draft_p,
        draft_ptr.to(tl.int64) + (step_p * draft_stride_1 + BASE + tok_c) * 2,
        target_ptr.to(tl.int64) + (step_p * target_stride + BASE + tok_c) * 2,
    )
    val = tl.load(val_addr.to(tl.pointer_type(tl.bfloat16)), mask=owned, other=0.0).to(
        tl.float32
    )
    pick_p = tl.where(is_draft_p, val / r_temp, val)
    mx_p = tl.max(pm, axis=0)
    sm_p = tl.where(
        mx_p > float("-inf"),
        tl.sum(tl.where(pm > float("-inf"), ps * tl.exp(pm - mx_p), 0.0), axis=0),
        0.0,
    )
    lane_p = tl.arange(0, 32 * COPIES_C)
    peer_p = lane_p % 8
    k_p = tl.minimum(lane_p // 8, 3 * COPIES_C - 1)
    copy_p = k_p // 3
    widx_p = k_p % 3
    bits_p = tl.where(
        widx_p == 0,
        _bits(mx_p),
        tl.where(widx_p == 1, _bits(sm_p), _bits(pick_p)),
    )
    dst_peer_p = tl.load(peers_ptr + peer_p).to(tl.pointer_type(tl.uint64))
    dst_p = (
        dst_peer_p + half + copy_p * STAT_WORDS_C + (pid * 3 + widx_p) * E_PAD + rank
    )
    _wsend(dst_p, _tagged(bits_p, generation))


@triton.jit(do_not_specialize=["generation", "rank"])
def _dist_verify_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    inbox_ptr,  # own inbox (uint64 words, uncached peer memory)
    peers_ptr,  # int64 [8]: every rank's inbox address
    target_ptr,  # [8, V] full width (only the shard is read)
    target_stride,
    draft_ptr,  # [1, 7, V]
    draft_stride_1,
    draft_sampled_ptr,
    pos_ptr,
    temp_ptr,
    seed_ptr,
    synthetic_conditional_rates_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    expanded_idx_mapping_ptr,
    seq_lens_ptr,
    prefill_len_ptr,
    num_rejected_ptr,
    generation,
    rank,
    tstat_ptr,
    dstat_ptr,
    SYNTHETIC_MODE: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
):
    pid = tl.program_id(0)
    BASE = tl.multiple_of(rank * 20480, 16)
    half = (generation & 1).to(tl.int64) * HALF_C
    own = inbox_ptr + half

    # ---- request operands (loads only, issued first) ----
    req_idx = 0
    r_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    lanes = tl.arange(0, 8)
    step_lanes = lanes < 7
    v_draft = tl.load(
        draft_sampled_ptr + start_idx + 1 + lanes, mask=step_lanes, other=0
    )
    v_pos = tl.load(pos_ptr + start_idx + lanes)
    v_state = tl.load(expanded_idx_mapping_ptr + start_idx + lanes).to(tl.int64)
    v_valid_state = v_state >= 0
    v_temp = tl.load(temp_ptr + v_state, mask=v_valid_state, other=0.0).to(tl.float32)
    v_seed = tl.load(seed_ptr + v_state, mask=v_valid_state, other=0)
    if SYNTHETIC_MODE:
        v_rate = tl.load(
            synthetic_conditional_rates_ptr + lanes, mask=step_lanes, other=0.0
        )
    if HAS_COUNTS:
        v_prefill = tl.load(prefill_len_ptr + v_state, mask=v_valid_state, other=0)
        seq_len = tl.load(seq_lens_ptr + req_idx)
    # The request's temperature: the load at the predicted state (0) runs beside the
    # state's own load; only another state pays a second round trip.
    r_temp = tl.load(temp_ptr).to(tl.float32)
    if r_state_idx != 0:
        r_temp = tl.load(temp_ptr + r_state_idx).to(tl.float32)
    is_greedy = r_temp == 0.0

    # ---- resample prefetch: this workgroup's 256 columns of the 8 target and
    # 7 draft rows (the rows' pre-temperature draft logits divided below) ----
    rcol = pid * 256 + tl.arange(0, 256)  # local column
    rblock = BASE + rcol  # global token id
    tp = target_ptr + BASE + rcol
    t0 = tl.load(tp)
    t1 = tl.load(tp + target_stride)
    t2 = tl.load(tp + 2 * target_stride)
    t3 = tl.load(tp + 3 * target_stride)
    t4 = tl.load(tp + 4 * target_stride)
    t5 = tl.load(tp + 5 * target_stride)
    t6 = tl.load(tp + 6 * target_stride)
    t7 = tl.load(tp + 7 * target_stride)
    dp = draft_ptr + BASE + rcol
    d0 = tl.load(dp)
    d1 = tl.load(dp + draft_stride_1)
    d2 = tl.load(dp + 2 * draft_stride_1)
    d3 = tl.load(dp + 3 * draft_stride_1)
    d4 = tl.load(dp + 4 * draft_stride_1)
    d5 = tl.load(dp + 5 * draft_stride_1)
    d6 = tl.load(dp + 6 * draft_stride_1)

    # ---- 1. statistics tile of (row, tile): rows 0..6 target, 7..13 draft ----
    do_tiles = pid < 14 * NT
    if tstat_ptr is not None:
        # K31_DIST_VERIFY_STATS: partial statistics replace the tile reads, but a
        # greedy request needs the target argmax: it keeps the tile path.
        do_tiles = do_tiles & is_greedy
        if (pid < 14) & (not is_greedy):
            _push_stats(
                pid, r_temp, start_idx, BASE, rank, generation, half, draft_sampled_ptr,
                tstat_ptr, dstat_ptr, target_ptr, target_stride, draft_ptr,
                draft_stride_1, peers_ptr,
            )  # fmt: skip
    if do_tiles:
        row14 = pid // NT
        tile = pid % NT
        is_draft = row14 >= 7
        step = tl.where(is_draft, row14 - 7, row14)
        c0 = tile * TILE
        offs_a = tl.max_contiguous(tl.multiple_of(c0 + tl.arange(0, 8192), 8), 8)
        offs_b = tl.max_contiguous(tl.multiple_of(c0 + 8192 + tl.arange(0, 2048), 8), 8)
        # The tile's loads first (two unmasked power-of-two blocks, 16-byte
        # loads): nothing before them waits for a scalar load.
        if is_draft:
            off = tl.multiple_of(step.to(tl.int64) * draft_stride_1 + BASE, 16)
            xa = tl.load(draft_ptr + off + offs_a)
            xb = tl.load(draft_ptr + off + offs_b)
        else:
            off = tl.multiple_of(step.to(tl.int64) * target_stride + BASE, 16)
            xa = tl.load(target_ptr + off + offs_a)
            xb = tl.load(target_ptr + off + offs_b)
        s_draft = tl.load(draft_sampled_ptr + start_idx + 1 + step).to(tl.int64)
        s_valid = s_draft >= 0
        local_tok = tl.maximum(s_draft, 0) - BASE
        xa = xa.to(tl.float32)
        xb = xb.to(tl.float32)
        if is_draft:
            xa = xa / r_temp
            xb = xb / r_temp
        ma, sa, pa, ia = _tile_reduce(xa, c0, local_tok, s_valid, 8192, is_greedy)
        mb, sb, pb, ib = _tile_reduce(
            xb, c0 + 8192, local_tok, s_valid, 2048, is_greedy
        )
        mx = tl.maximum(ma, mb)
        sm = tl.where(
            mx > float("-inf"), sa * tl.exp(ma - mx) + sb * tl.exp(mb - mx), 0.0
        )
        pick = pa + pb
        arg = (BASE + tl.where(ma >= mb, ia, ib)).to(tl.int32)
        e = rank * NT + tile
        lane = tl.arange(0, 32 * COPIES_C)
        peer_i = lane % 8
        # three planes in every copy; the spare lanes repeat the last store
        k = tl.minimum(lane // 8, 3 * COPIES_C - 1)
        copy = k // 3
        widx = k % 3
        b0, b1 = _bits(mx), _bits(sm)
        b2 = tl.where(is_greedy, _lane0(arg), _bits(pick))
        bits = tl.where(widx == 0, b0, tl.where(widx == 1, b1, b2))
        dst_peer = tl.load(peers_ptr + peer_i).to(tl.pointer_type(tl.uint64))
        dst = dst_peer + half + copy * STAT_WORDS_C + (row14 * 3 + widx) * E_PAD + e
        _wsend(dst, _tagged(bits, generation))

    # ---- 2. poll the 14 x E partials (target rows 0..6, draft rows 7..13) ----
    idx = tl.arange(0, 8 * E_PAD)
    st = idx // E_PAD
    ee = idx % E_PAD
    n_e = tl.zeros((), tl.int32) + STAT_E_C
    if tstat_ptr is not None:
        n_e = tl.where(is_greedy, STAT_E_C, 8)
    pmask = (st < 7) & (ee < n_e)
    mine = own + (pid % COPIES_C) * STAT_WORDS_C
    tbase = mine + (st * 3) * E_PAD + ee
    dbase = mine + ((st + 7) * 3) * E_PAD + ee
    tm_b, ts_b, tx_b = _poll3(
        tbase, tbase + E_PAD, tbase + 2 * E_PAD, pmask, generation
    )
    dm_b, ds_b, dx_b = _poll3(
        dbase, dbase + E_PAD, dbase + 2 * E_PAD, pmask, generation
    )
    e_idx = tl.arange(0, E_PAD)[None, :]
    evalid = e_idx < n_e
    tm = tl.where(evalid, tl.reshape(_f32(tm_b), [8, E_PAD]), float("-inf"))
    tsx = tl.where(evalid, tl.reshape(_f32(ts_b), [8, E_PAD]), 0.0)
    tx = tl.where(evalid, tl.reshape(_f32(tx_b), [8, E_PAD]), 0.0)
    dm = tl.where(evalid, tl.reshape(_f32(dm_b), [8, E_PAD]), float("-inf"))
    dsx = tl.where(evalid, tl.reshape(_f32(ds_b), [8, E_PAD]), 0.0)
    dx = tl.where(evalid, tl.reshape(_f32(dx_b), [8, E_PAD]), 0.0)
    t_lse, t_max = _lse_rows(tm, tsx)
    d_lse, _dmax = _lse_rows(dm, dsx)
    t_pick = tl.sum(tx, axis=1)  # one owner a row; the others hold 0
    d_pick = tl.sum(dx, axis=1)
    # greedy: the target argmax token of each step (first maximal partial)
    ta = tl.reshape(tx_b.to(tl.int32, bitcast=True), [8, E_PAD])
    first_e = tl.min(tl.where(tm == t_max[:, None], e_idx, 99), axis=1)
    t_argmax = tl.sum(tl.where(e_idx == first_e[:, None], ta, 0), axis=1)

    # ---- 3a. the rejection loop's acceptance, all seven steps at once ----
    seed = tl.load(seed_ptr + r_state_idx)
    v_u = tl_rand32(seed, v_pos, includes_zero=False)
    v_valid_draft = v_draft >= 0
    v_clamped = tl.maximum(0, v_draft).to(tl.int64)
    if not SYNTHETIC_MODE:
        v_log_u = tl.log(v_u)
    store_rows = pid == 0
    if is_greedy:
        v_argmax = t_argmax.to(tl.int64)
        if SYNTHETIC_MODE:  # noqa: SIM108 (constexpr branch)
            v_acc = v_u < v_rate
        else:
            v_acc = v_argmax == v_clamped
        v_acc = v_acc & v_valid_draft
        m = tl.min(tl.where(step_lanes & ~v_acc, lanes, 7), axis=0)
        # The greedy loop stores at every step while verifying (i <= m).
        tl.store(
            sampled_ptr + req_idx * sampled_stride + lanes,
            tl.where(v_acc, v_clamped, v_argmax),
            mask=step_lanes
            & (lanes <= m)
            & ~((lanes == m) & _inserts(m, start_idx, end_idx, v_temp, lanes))
            & store_rows,
        )
        target_lse = tl.zeros((), tl.float32)
        draft_lse = tl.zeros((), tl.float32)
    else:
        if SYNTHETIC_MODE:
            v_acc = v_u < v_rate
        else:
            # Probability ratio test: log_p(x) > log(u) + log_q(x)
            v_acc = (t_pick - t_lse) > v_log_u + (d_pick - d_lse)
        v_ok = v_acc & v_valid_draft
        m = tl.min(tl.where(step_lanes & ~v_ok, lanes, 7), axis=0)
        valid_m = _pick_int(v_valid_draft.to(tl.int32), lanes, m) != 0
        last = tl.where((m < 7) & valid_m, m, m - 1)
        target_lse = tl.where(last >= 0, _pick_f32(t_lse, lanes, last), 0.0)
        draft_lse = tl.where(last >= 0, _pick_f32(d_lse, lanes, last), 0.0)
        tl.store(
            sampled_ptr + req_idx * sampled_stride + lanes,
            v_clamped,
            mask=step_lanes
            & (lanes <= last)
            & ~((lanes == m) & _inserts(m, start_idx, end_idx, v_temp, lanes))
            & store_rows,
        )
    accepted_length = m.to(tl.int64)

    # ---- 3b. resample this workgroup's 256 columns of row m ----
    resample_idx = accepted_length
    resample_token_idx = start_idx + resample_idx
    g_state_idx = _pick_int(v_state, lanes, resample_idx)
    g_temp = _pick_f32(v_temp, lanes, resample_idx)
    is_bonus = resample_token_idx == end_idx - 1
    resampling = not (g_temp == 0.0 and not is_bonus)
    if resampling:
        rejected_draft_token = tl.where(
            is_bonus, 0, _pick_int(v_draft.to(tl.int64), lanes, resample_idx)
        )
        is_valid_rejected_draft = rejected_draft_token >= 0
        f0 = t0.to(tl.float32)
        f1 = t1.to(tl.float32)
        f2 = t2.to(tl.float32)
        f3 = t3.to(tl.float32)
        f4 = t4.to(tl.float32)
        f5 = t5.to(tl.float32)
        f6 = t6.to(tl.float32)
        f7 = t7.to(tl.float32)
        target_logits = _sel8(resample_idx, f0, f1, f2, f3, f4, f5, f6, f7)
        if is_bonus or not is_valid_rejected_draft:
            residual_logits = target_logits
        else:
            q0 = d0.to(tl.float32) / _pick_f32(v_temp, lanes, 0)
            q1 = d1.to(tl.float32) / _pick_f32(v_temp, lanes, 1)
            q2 = d2.to(tl.float32) / _pick_f32(v_temp, lanes, 2)
            q3 = d3.to(tl.float32) / _pick_f32(v_temp, lanes, 3)
            q4 = d4.to(tl.float32) / _pick_f32(v_temp, lanes, 4)
            q5 = d5.to(tl.float32) / _pick_f32(v_temp, lanes, 5)
            q6 = d6.to(tl.float32) / _pick_f32(v_temp, lanes, 6)
            draft_logits = _sel8(resample_idx, q0, q1, q2, q3, q4, q5, q6, q6)
            target_log_probs = target_logits - target_lse
            draft_log_probs = draft_logits - draft_lse
            ratio = tl.exp(draft_log_probs - target_log_probs)
            residual_logits = tl.where(
                ratio < 1.0,
                target_log_probs + tldevice.log1p(-ratio),
                float("-inf"),
            ).to(tl.float32)
        g_valid = g_state_idx >= 0
        g_noise_temp = tl.where(g_valid, g_temp, 0.0)
        g_seed = _pick_int(v_seed, lanes, resample_idx)
        g_pos = _pick_int(v_pos, lanes, resample_idx)
        rmask = rblock < 163840
        value, ridx = gumbel_noised_argmax(
            residual_logits,
            rblock,
            rmask,
            g_seed,
            g_pos,
            g_noise_temp,
            IS_DRAFTING=False,
            USE_FP64=False,
            APPLY_TEMPERATURE=False,
        )
        token_id = (BASE + pid * 256 + ridx).to(tl.int32)
        lane2 = tl.arange(0, 16)
        peer2 = lane2 % 8
        plane = lane2 // 8
        rbits = tl.where(plane == 0, _bits(value), _lane0(token_id))
        dst2 = (
            tl.load(peers_ptr + peer2).to(tl.pointer_type(tl.uint64))
            + half
            + RES_BASE
            + plane * 640
            + (rank * 80 + pid)
        )
        _wsend(dst2, _tagged(rbits, generation))

    # ---- 4. workgroup 0: _insert_resampled_kernel (+ the final counts) ----
    if pid == 0:
        num_sampled = accepted_length.to(tl.int32)
        i_start = start_idx.to(tl.int32)
        i_end = end_idx
        i_token_idx = i_start + num_sampled
        if HAS_COUNTS:
            prefill_len = _pick_int(v_prefill, lanes, num_sampled)
            chunked = seq_len < prefill_len
            final_accepted = tl.where(chunked, 0, num_sampled + 1)
            final_rejected = tl.where(chunked, 0, i_end - i_start - final_accepted)
            tl.store(num_sampled_ptr + req_idx, final_accepted)
            tl.store(num_rejected_ptr + req_idx, final_rejected)
        else:
            tl.store(num_sampled_ptr + req_idx, num_sampled + 1)
        i_temp = _pick_f32(v_temp, lanes, num_sampled)
        i_bonus = i_token_idx == i_end - 1
        if not (i_temp == 0.0 and not i_bonus):
            r = tl.arange(0, 1024)
            r_mask = r < 640
            res0 = own + RES_BASE + r
            v_bits, i_bits = _poll2(res0, res0 + 640, r_mask, generation)
            local_max = _f32(v_bits)
            local_max = tl.where(r_mask, local_max, float("-inf"))
            # NaN maxima would make tl.argmax return an out-of-range index.
            local_max = tl.where(local_max != local_max, float("-inf"), local_max)
            best = tl.argmax(local_max, axis=0)
            resampled = _pick(i_bits, r, best)
            tl.store(
                sampled_ptr + req_idx * sampled_stride + num_sampled,
                resampled.to(tl.int32, bitcast=True).to(tl.int64),
            )


class Wire:
    """Every rank's uncached inbox (two parity halves) and the launch generation."""

    def __init__(self, device, group, rank: int, tp: int = TP):
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import (
            PeerBuffer,
        )

        self.rank = rank
        self.peers = PeerBuffer(INBOX_BYTES, group, rank, tp, device)
        self.peers.bytes.zero_()
        self.inbox = self.peers.bytes.view(torch.uint64)
        self.generation = 0
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=group)

    def next_generation(self) -> int:
        # The zeroed words carry generation 0, which is never used.
        self.generation = self.generation % 0xFFFFFFF0 + 1
        return self.generation


def supported(num_logits: int, num_speculative_steps: int, vocab_size: int) -> bool:
    return (
        num_logits == 8 and num_speculative_steps == NUM_STEPS and vocab_size == 163840
    )


def run(
    wire: Wire,
    target_logits: torch.Tensor,
    draft_values: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    synthetic_conditional_rates: torch.Tensor | None,
    count_metadata: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    *,
    warmup: bool = False,
    require_warm: bool = False,
):
    """The one-request C1 verification of this rank's shard (all ranks call it
    for the same step). ``target_logits`` [8, V] and ``draft_values`` [1, 7, V]
    only need valid columns ``rank * 20480 ..+ 20480``. Returns (sampled,
    num_sampled) like ``fused_verify.run``. ``require_warm``: never compile in a
    timed step (a rank stuck in JIT would leave its peers polling): an operand
    specialization the warmup did not compile raises."""
    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1
    assert draft_values.ndim == 3 and draft_values.stride(-1) == 1
    sampled = draft_sampled.new_empty(1, NUM_STEPS + 1, dtype=torch.int64)
    num_sampled = sampled.new_empty(1, dtype=torch.int32)
    seq_lens, prefill_len, num_rejected = count_metadata or (None, None, None)
    args: tuple[Any, ...] = (
        sampled,
        sampled.stride(0),
        num_sampled,
        wire.inbox,
        wire.peers.addresses,
        target_logits,
        target_logits.stride(0),
        draft_values,
        draft_values.stride(1),
        draft_sampled,
        pos,
        temperature,
        seed,
        synthetic_conditional_rates,
        cu_num_logits,
        idx_mapping,
        expanded_idx_mapping,
        seq_lens,
        prefill_len,
        num_rejected,
        0,  # generation (_GENERATION)
        wire.rank,
        _STATE.tstat if STATS else None,
        _STATE.dstat if STATS else None,
    )
    options = dict(
        SYNTHETIC_MODE=synthetic_conditional_rates is not None,
        HAS_COUNTS=count_metadata is not None,
        num_warps=WARPS,
    )
    key = _key(args, options)
    if warmup:
        _dist_verify_kernel.warmup(*args, **options, grid=(NWG,))
        _WARM.add(key)
        return None
    if require_warm and key not in _WARM:
        # A per-rank fallback here would leave the peers polling for this rank's
        # words: stop loudly (the warmup compiles the production operands).
        raise RuntimeError(
            "K31_DIST_VERIFY: the verification's operand specialization was not "
            f"warmed on this rank ({key})"
        )
    args = args[:_GENERATION] + (wire.next_generation(),) + args[_GENERATION + 1 :]
    _dist_verify_kernel[(NWG,)](*args, **options)
    return sampled, num_sampled


_WARM: set = set()
_GENERATION = 20  # position of the generation among the launch operands


def _key(args, options):
    """A superset of Triton's specialization of the operands: dtype and 16-byte
    alignment of every pointer, 1 / multiple-of-16 of every integer (the
    generation and the rank are never specialized)."""
    key: list[Any] = []
    for i, a in enumerate(args):
        if i in (_GENERATION, _GENERATION + 1):
            continue
        if isinstance(a, torch.Tensor):
            key.append((a.dtype, a.device, a.data_ptr() % 16 == 0))
        elif isinstance(a, bool) or a is None:
            key.append(a)
        elif isinstance(a, int):
            key.append((a == 1, a % 16 == 0))
        else:
            key.append(type(a))
    return tuple(key), tuple(sorted(options.items()))


# ---------------------------------------------------------------------------
# Admission and the runtime hooks (K31_DIST_VERIFY=1)
# ---------------------------------------------------------------------------


class _State:
    wire: Wire | None = None
    group: Any = None
    # K31_DIST_VERIFY_STATS: the head's per-CTA and the Markov chain's per-producer
    # (max, sum exp) partials, read by the statistics workgroups instead of the logits.
    tstat: Any = None
    dstat: Any = None
    # (rows, dtype) -> (own shard, gathered shards): allocated at install, before the
    # KV cache profile; the fallback path never allocates at run time.
    gather_buffers: dict = {}


_STATE = _State()


STATS = os.getenv("K31_DIST_VERIFY_STATS", "0") == "1"


def target_stat():
    """float32 [256, 8, 2] the NF12 head writes (None: statistics off)."""
    return _STATE.tstat


def draft_stat():
    """float32 [7, 40, 2] the Markov producers write (None: statistics off)."""
    return _STATE.dstat


def active() -> bool:
    """The distributed verification is admitted on every rank (the target head
    publishes only locally, the Markov chain fills only the local draft
    columns): from then on every consumer of the full logits goes through
    ``gather_full`` unless ``verify`` serves the step."""
    return _STATE.wire is not None


def install(spec, mono, group, agree, logger) -> None:
    """Collective, once on all eight ranks after the Markov table is admitted and
    before any graph capture. All-or-nothing: a decline on any rank leaves every
    rank on the stock protocol; once admitted the target head and the Markov
    chain are captured in the matching protocol (the NF12 head then must serve
    every rank, see head_fan._compressed)."""
    if not enabled():
        return
    reason = None
    try:
        rank = mono.runner.rank
        if mono.markov_table is None:
            reason = "no Markov table"
        elif os.getenv("K31_HEAD_NF12") != "1" or os.getenv("K31_HEAD_FAN") != "2":
            reason = "needs K31_HEAD_NF12=1 and K31_HEAD_FAN=2"
        elif os.getenv("K31_FUSED_VERIFY", "0") != "2":
            reason = "needs K31_FUSED_VERIFY=2"
        elif spec.num_speculative_steps != NUM_STEPS or spec.max_num_reqs != 1:
            reason = "needs one request and seven draft steps"
        elif group is None or group.size() != TP or group.rank() != rank:
            reason = "needs the TP8 group"
        elif torch.cuda.is_current_stream_capturing():
            reason = "active graph capture"
    except Exception as exc:  # noqa: BLE001
        reason = f"eligibility check failed ({exc})"
    if not agree(reason is None, group):
        # Nothing is committed yet: every rank stays on the stock protocol.
        logger.warning(
            "K31_DIST_VERIFY off on TP8 (rank-local reason: %s)", reason or "a peer"
        )
        return
    device = mono.runner.epoch.device
    _STATE.wire = Wire(device, group, mono.runner.rank)
    _STATE.group = group
    _STATE.gather_buffers = {
        (rows, torch.bfloat16): (
            torch.empty((rows, SHARD), dtype=torch.bfloat16, device=device),
            torch.empty((TP, rows, SHARD), dtype=torch.bfloat16, device=device),
        )
        for rows in (8, NUM_STEPS)
    }
    if STATS:
        _STATE.tstat = torch.zeros((256, 8, 2), dtype=torch.float32, device=device)
        _STATE.dstat = torch.zeros(
            (NUM_STEPS, 40, 2), dtype=torch.float32, device=device
        )
    logger.info(
        "K31_DIST_VERIFY admitted: local target logits, local draft logits, "
        "shard verification on rank %d",
        mono.runner.rank,
    )


def verify(verify, logits, batch, cache, samples, counts):
    """The one-request C1 verification of this rank's shard through ``run``, or
    None when the step needs the full logits (the caller then gathers them).
    Every condition is replicated state, so all ranks decide alike."""
    import numpy as np

    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    wire = _STATE.wire
    if wire is None or not _WARM:
        # No warmup ever ran (uniform across ranks): every step gathers.
        return None
    sampler = verify.sampler
    if (
        type(cache) is not DraftLogitsCache
        or cache.row_mapping is not None
        or logits.dim() != 2
        or tuple(logits.shape) != (8, 163840)
        or logits.dtype != torch.bfloat16
        or logits.stride(-1) != 1
        or tuple(cache.values.shape) != (1, 7, 163840)
        or cache.values.dtype != torch.bfloat16
        or cache.values.stride(-1) != 1
        or verify.use_block_verification
        or verify.fly_window_size != 0
        or verify.watermark_key is not None
        or sampler.trace_replay_state is not None
        or sampler.use_fp64_gumbel
        or samples.shape != (8,)
        or batch.idx_mapping.shape != (1,)
        or batch.cu_num_logits.shape != (2,)
        or batch.expanded_idx_mapping.shape != (8,)
        or not supported(8, verify.num_speculative_steps, 163840)
        or np.any(sampler.needs_logits_processing[batch.idx_mapping_np])
    ):
        return None
    out = run(
        wire,
        logits,
        cache.values,
        samples,
        batch.cu_num_logits,
        batch.positions,
        batch.idx_mapping,
        batch.expanded_idx_mapping,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        verify.synthetic_conditional_rates,
        counts,
        require_warm=True,
    )
    if out is not None:
        logger.info_once("K31_DIST_VERIFY verified C1 drafts on the rank's shard")
    return out


def warm(verify, logits, cache, samples, batch_like, counts) -> None:
    """Compile ``run``'s launch for the C1 operands without running it."""
    wire = _STATE.wire
    if wire is None:
        return
    sampler = verify.sampler
    run(
        wire,
        logits,
        cache.values,
        samples,
        batch_like.cu_num_logits,
        batch_like.positions,
        batch_like.idx_mapping,
        batch_like.expanded_idx_mapping,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        verify.synthetic_conditional_rates,
        counts,
        warmup=True,
    )


def new_step(target_logits: torch.Tensor) -> None:
    """A fresh step's logits: no gather done yet."""
    target_logits._sd_dist_gathered = False


def gather_full(target_logits: torch.Tensor, draft_cache) -> None:
    """Fill the other ranks' columns of the target logits [8, V] and of the draft
    logits cache [1, 7, V] (a step the shard verification does not serve: any
    logits processor, logprobs, a grammar, a non-C1 batch). Collective over the
    TP group; slow (two all-gathers), meant for rare steps."""
    import torch.distributed as dist

    from vllm.distributed import get_tp_group

    if getattr(target_logits, "_sd_dist_gathered", False):
        return
    tp = get_tp_group()
    rank, pg = tp.rank_in_group, tp.device_group
    for full in (target_logits, None if draft_cache is None else draft_cache.values):
        if full is None:
            continue
        rows = full.shape[-2]
        view = full.view(rows, TP, SHARD)
        held = _STATE.gather_buffers.get((rows, full.dtype))
        if held is None:
            held = (
                torch.empty((rows, SHARD), dtype=full.dtype, device=full.device),
                torch.empty((TP, rows, SHARD), dtype=full.dtype, device=full.device),
            )
        mine, shards = held
        mine.copy_(view[:, rank])
        dist.all_gather_into_tensor(shards, mine, group=pg)
        view.copy_(shards.permute(1, 0, 2))
    target_logits._sd_dist_gathered = True
