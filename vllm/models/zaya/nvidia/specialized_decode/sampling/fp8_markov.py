# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequential Markov draft sampling with FP8 weights, one launch per draft step.

`SingleForwardSpeculator._propose` runs, for each of the `k` draft steps, the Markov
embedding gather (`markov_w1[prev]`), its FP8 quantization, the FP8 bias GEMM
over the whole vocabulary (`markov_w2`: 262272 x 256 FP8 rows, 67 MB), the add
to the base logits, the Gumbel sample (its kernel, a torch argmax over the block
maxima and a gather) and the copy into `draft_tokens`.

This is Kimi K3's `FusedMarkov` step kernel
(`vllm/models/kimi_k3/nvidia/specialized_decode/drafter/markov.py`) with three
changes for ZAYA:

* FP8 rows on both sides. `markov_w2` is the head's `fp8_markov_w2` (FP8 rows
  and one FP32 scale per vocabulary entry). `markov_w1` is quantized once at
  load, row by row, with the same `scaled_fp8_quant` the loop applies to
  `markov_w1[prev]` on every step (`quantize_markov_w1`): the kernel gathers
  256 FP8 bytes and one scale, so the quantization launch is gone and the
  values multiplied are the loop's own.
* The select launch is folded into the next step's prologue (`FOLD`): every
  program reduces the previous step's per-program maxima of its rows (a few
  KB, L2-resident), so a chain of `k` steps is `k + 1` launches, not `2k`.
* Step 0's previous token and the sample position come from the speculator's
  `_prev` and `bonus_pos` buffers.

Exactness: the same sampling as the loop. The bias is the FP32-accumulated FP8
dot product times the two scales, rounded once to the logits dtype (the GEMM's
output dtype); the add is one FP32 add rounded to the logits dtype; the
optional draft calibration is one FP32 multiply by 1/tau rounded to the logits
dtype, as `calibrate_draft_logits` in the loop; the cache holds the logits
before temperature (calibrated, so they are the ones sampled); the Gumbel
noise is vLLM's own draw (`murmur3` keyed by the request seed mixed with the
draft step, the position plus the draft salt, and the token id). Only the
summation order of the 256-term dot product can differ from cuBLAS, as any
GEMM tiling may. Ties keep the first token, as the loop's two-level argmax
does.
"""

import importlib.util
import os

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _log1p_neg_stable,
    murmur3_hash32,
    murmur3_uniform32,
    murmur3_uniform64,
    spec_step_seed,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

from ...common import _LAUNCH_PDL, _PDL

# Vocabulary rows of markov_w2 a tile multiplies at a time (tensor-core N).
VT = 64
# Request rows a program multiplies at once (tensor-core M).
RB = 16
# Per-program maxima reduced at a time in the folded select.
SEL = 256
_DRAFT_NOISE_SALT = 1 << 30
# murmur3 domain of the two-stage draw's range uniform (independent of the
# per-token Gumbel noise, which is domain 0).
_RANGE_DOMAIN = tl.constexpr(0x3A7C0D)
_LOG2E = tl.constexpr(1.4426950408889634)
_PERSISTENT_MAX_STEPS = 16
_IS_HIP = tl.constexpr(current_platform.is_rocm())


_HAS_CUTEDSL_MARKOV = (
    current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and importlib.util.find_spec("cutlass") is not None
    and importlib.util.find_spec("cutlass.cute") is not None
)


def _cutedsl_markov_enabled() -> bool:
    if not _HAS_CUTEDSL_MARKOV:
        return False
    env = os.environ.get("ZAYA_CUTEDSL_MARKOV")
    if env is not None:
        return env not in ("0", "false", "False", "no")
    return True


def _persistent_markov_enabled() -> bool:
    if not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ):
        return False
    env = os.environ.get("ZAYA_PERSISTENT_MARKOV")
    if env is not None:
        return env not in ("0", "false", "False", "no")
    return True


@triton.jit
def _add_rn(a, b):
    # One rounded FP32 add, kept apart from the dot (see K3's `_add_rn`). On
    # ROCm a plain add: both operands are conversions, so nothing contracts.
    if _IS_HIP:
        out = a + b
    else:
        out = tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;",
            "=r,r,r",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    return out


@triton.jit
def _gumbel_key(lf, temp, seed, pos, v, USE_FP64: tl.constexpr):
    """`gumbel_noised_argmax`'s key of FP32 logits `lf`."""
    noisy = temp != 0.0
    lf = tl.where(noisy, lf / temp, lf)
    if USE_FP64:
        lf = lf.to(tl.float64)
        u = murmur3_uniform64(seed, pos, v)
        g = -tl.log(-tl.log(u))
    else:
        u = murmur3_uniform32(seed, pos, v)
        g = -tl.log(-_log1p_neg_stable(u))
    return tl.where(noisy, lf + g, lf)


@triton.jit
def _first_rows(x, RB: tl.constexpr, RS: tl.constexpr, VT: tl.constexpr):
    """Rows [0, RS) of `x` [RB, VT] (RB 16 or 32, RS a power of two): the tensor
    cores multiply RB rows, the sampling runs only on the rows in use."""
    if RB == 32 and RS < 32:
        x, _ = tl.split(tl.permute(tl.reshape(x, (2, 16, VT)), (1, 2, 0)))
    if RS < 16:
        x, _ = tl.split(tl.permute(tl.reshape(x, (2, 8, VT)), (1, 2, 0)))
    if RS < 8:
        x, _ = tl.split(tl.permute(tl.reshape(x, (2, 4, VT)), (1, 2, 0)))
    if RS < 4:
        x, _ = tl.split(tl.permute(tl.reshape(x, (2, 2, VT)), (1, 2, 0)))
    if RS < 2:
        x, _ = tl.split(tl.permute(tl.reshape(x, (2, 1, VT)), (1, 2, 0)))
    return x


@triton.jit
def _select(max_ptr, arg_ptr, rows64, rmask, NB: tl.constexpr, SEL: tl.constexpr):
    """Each row's token of a step: the first of its largest per-program maxima."""
    best = tl.full(rows64.shape, float("-inf"), max_ptr.dtype.element_ty)
    bidx = tl.zeros(rows64.shape, tl.int64)
    for c in tl.static_range(0, NB, SEL):
        j = c + tl.arange(0, SEL)
        m = tl.load(
            max_ptr + rows64[:, None] * NB + j[None, :],
            mask=rmask[:, None] & (j < NB)[None, :],
            other=float("-inf"),
        )
        bv, bi = tl.max(
            m, axis=1, return_indices=True, return_indices_tie_break_left=True
        )
        take = bv > best
        best = tl.where(take, bv, best)
        bidx = tl.where(take, (c + bi).to(tl.int64), bidx)
    return tl.load(arg_ptr + rows64 * NB + bidx, mask=rmask, other=0)


@triton.jit
def _fp8_markov_step_kernel(
    prev_ptr,  # [rows] int64: the previous tokens of step 0, or of this step (not FOLD)
    sel_max_ptr,  # [rows_cap, NB] the previous step's per-program maxima (FOLD)
    sel_arg_ptr,
    tokens_ptr,  # draft_tokens [rows, k] int64
    tokens_stride,
    w1q_ptr,  # markov_w1 [V1, RANK] FP8 rows
    w1s_ptr,  # [V1] FP32 row scales
    w2q_ptr,  # markov_w2 [V, RANK] FP8 rows
    w2s_ptr,  # [V] FP32 row scales
    base_ptr,  # base logits [rows, k, V]
    base_stride0,
    base_stride1,
    cache_ptr,  # draft logits [rows, k, V]
    cache_stride0,
    cache_stride1,
    row_map_ptr,  # DraftLogitsCache.row_mapping or None
    inv_scale_ptr,  # [rows, k] FP32 draft calibration 1/tau (CALIBRATE)
    inv_scale_stride,
    idx_map_ptr,  # [rows] int32 request state index (negative: padding)
    pos_ptr,  # [rows] int64 position of the newest token (step i samples at + i)
    temp_ptr,
    seeds_ptr,
    out_max_ptr,  # [rows_cap, NB] this step's per-program maxima
    out_arg_ptr,
    out_sum_ptr,  # [rows_cap, NB] summed exp(x - max) per program (TWO_STAGE)
    bias_ptr,  # [rows, V] the step's Markov bias in the logits dtype (BIAS_IN)
    bias_stride,
    num_rows,
    vocab,
    STEP: tl.constexpr,
    NB: tl.constexpr,
    RANK: tl.constexpr,
    VB: tl.constexpr,  # vocabulary entries a program owns (multiple of VT)
    VT: tl.constexpr,
    RB: tl.constexpr,
    RS: tl.constexpr,  # rows sampled per program: min(RB, next_power_of_2(num_rows))
    SEL: tl.constexpr,
    FOLD: tl.constexpr,
    USE_FP64: tl.constexpr,
    SALT: tl.constexpr,
    CALIBRATE: tl.constexpr,
    TWO_STAGE: tl.constexpr = False,
    BIAS_IN: tl.constexpr = False,
    SWAP: tl.constexpr = False,
):
    # Row chunks of one vocabulary range run as neighbouring programs, so the
    # range's markov_w2 tiles come from L2 for all but the first.
    pid = tl.program_id(1)
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    rmask = rows < num_rows
    rows64 = rows.to(tl.int64)
    if STEP == 0 or not FOLD:
        prev = tl.load(prev_ptr + rows64, mask=rmask, other=0)
    else:
        prev = _select(sel_max_ptr, sel_arg_ptr, rows64, rmask, NB, SEL)
        tl.store(
            tokens_ptr + rows64 * tokens_stride + (STEP - 1),
            prev,
            mask=rmask & (pid == 0),
        )
    if not BIAS_IN:
        k = tl.arange(0, RANK)
        # [RB, RANK] FP8 Markov embeddings of the previous tokens (padding rows
        # read token 0's and are masked out below).
        emb = tl.load(w1q_ptr + prev[:, None] * RANK + k[None, :])
        emb_scale = tl.load(w1s_ptr + prev)
    req = tl.load(idx_map_ptr + rows64, mask=rmask, other=-1).to(tl.int64)
    valid = req >= 0
    crow = draft_logits_row(req, row_map_ptr)
    cmask = rmask & valid & (crow >= 0)
    if CALIBRATE:
        inv_scale = tl.load(
            inv_scale_ptr + rows64 * inv_scale_stride + STEP, mask=rmask, other=1.0
        )
    # The rows sampled (the first RS of the program's RB).
    srows = (tl.program_id(0) * RB + tl.arange(0, RS)).to(tl.int64)
    smask = srows < num_rows
    sreq = tl.load(idx_map_ptr + srows, mask=smask, other=-1).to(tl.int64)
    svalid = sreq >= 0
    temp = tl.load(temp_ptr + sreq, mask=svalid, other=0.0).to(tl.float32)
    seed = spec_step_seed(tl.load(seeds_ptr + sreq, mask=svalid, other=0), STEP)
    pos = tl.load(pos_ptr + srows, mask=smask, other=0) + STEP + SALT

    if TWO_STAGE:
        # The masses' tempered logits by one multiply per token (the draw
        # inside the chosen range divides, as the loop does)
        inv_temp = tl.where(temp != 0.0, 1.0 / temp, 1.0)
    best_val = tl.full([RS], float("-inf"), tl.float64 if USE_FP64 else tl.float32)
    best_idx = tl.zeros([RS], tl.int64)
    if TWO_STAGE:
        # Per lane (each element of the [RS, VT] tile): running max of the
        # tempered logits, the sum of exp(x - max) and the first token at the
        # max. Reduced across lanes once, after the loop.
        acc_m = tl.full([RS, VT], float("-inf"), tl.float32)
        acc_s = tl.zeros([RS, VT], tl.float32)
        acc_i = tl.zeros([RS, VT], tl.int32)
    v0 = pid * VB
    for t in range(0, VB, VT):
        v = v0 + t + tl.arange(0, VT)
        vmask = v < vocab
        bmask = rmask[:, None] & vmask[None, :]
        if BIAS_IN:
            # The bias GEMM's output (`Fp8FusedMarkov.run`), already rounded to
            # the logits dtype
            bias = tl.load(
                bias_ptr + rows64[:, None] * bias_stride + v[None, :],
                mask=bmask,
                other=0.0,
                eviction_policy="evict_first",
            )
        else:
            vc = tl.minimum(v, vocab - 1).to(tl.int64)
            w = tl.load(
                w2q_ptr + vc[:, None] * RANK + k[None, :], eviction_policy="evict_last"
            )
            w_scale = tl.load(w2s_ptr + vc)
            # The bias: one FP32-accumulated FP8 dot product per (row, token),
            # scaled and rounded to the logits dtype like the GEMM output; the
            # add rounds once like a tensor add.
            if SWAP:
                # Vocabulary as the MMA's M, requests as its N
                acc = tl.trans(tl.dot(w, tl.trans(emb), out_dtype=tl.float32))
            else:
                acc = tl.dot(emb, tl.trans(w), out_dtype=tl.float32)
            bias = acc * emb_scale[:, None] * w_scale[None, :]
        base = tl.load(
            base_ptr
            + rows64[:, None] * base_stride0
            + STEP * base_stride1
            + v[None, :],
            mask=bmask,
            other=0.0,
            eviction_policy="evict_first",
        )
        dt = base.dtype
        logits = _add_rn(base.to(tl.float32), bias.to(dt).to(tl.float32)).to(dt)
        if CALIBRATE:
            # The speculator's `calibrate_draft_logits`: one FP32 multiply
            # rounded to the logits dtype. The cache must hold exactly the
            # logits sampled below, since the rejection sampler verifies each
            # draft against it
            logits = (logits.to(tl.float32) * inv_scale[:, None]).to(dt)
        tl.store(
            cache_ptr
            + crow[:, None] * cache_stride0
            + STEP * cache_stride1
            + v[None, :],
            logits,
            mask=cmask[:, None] & vmask[None, :],
        )
        if TWO_STAGE:
            lf = _first_rows(logits.to(tl.float32), RB, RS, VT)
            x = lf * inv_temp[:, None]
            x = tl.where(vmask[None, :], x, float("-inf"))
            gt = x > acc_m
            d = tl.where(gt, acc_m - x, x - acc_m)
            e = tl.where(x > float("-inf"), tl.exp2(d * _LOG2E), 0.0)
            acc_s = tl.where(gt, acc_s * e + 1.0, acc_s + e)
            acc_i = tl.where(gt, v[None, :], acc_i)
            acc_m = tl.where(gt, x, acc_m)
        else:
            x = _gumbel_key(
                _first_rows(logits.to(tl.float32), RB, RS, VT),
                temp[:, None],
                seed[:, None],
                pos[:, None],
                v[None, :],
                USE_FP64,
            )
            x = tl.where(vmask[None, :], x, float("-inf"))
            bv, bi = tl.max(
                x, axis=1, return_indices=True, return_indices_tie_break_left=True
            )
            take = bv > best_val
            best_val = tl.where(take, bv, best_val)
            best_idx = tl.where(take, (v0 + t + bi).to(tl.int64), best_idx)
    if TWO_STAGE:
        best_val = tl.max(acc_m, axis=1)
        at_max = acc_m == best_val[:, None]
        best_idx = tl.min(tl.where(at_max, acc_i, 2147483647), axis=1).to(tl.int64)
        lane_w = tl.where(
            acc_m > float("-inf"), tl.exp2((acc_m - best_val[:, None]) * _LOG2E), 0.0
        )
        tl.store(
            out_sum_ptr + srows * NB + pid, tl.sum(acc_s * lane_w, axis=1), mask=smask
        )
    tl.store(out_max_ptr + srows * NB + pid, best_val, mask=smask)
    tl.store(out_arg_ptr + srows * NB + pid, best_idx, mask=smask)


@triton.jit
def _fp8_markov_select_kernel(
    max_ptr,
    arg_ptr,
    prev_ptr,
    tokens_ptr,
    tokens_stride,
    num_rows,
    STEP: tl.constexpr,
    NB: tl.constexpr,
    RB: tl.constexpr,
    SEL: tl.constexpr,
    WRITE_PREV: tl.constexpr,
):
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    rmask = rows < num_rows
    rows64 = rows.to(tl.int64)
    tok = _select(max_ptr, arg_ptr, rows64, rmask, NB, SEL)
    if WRITE_PREV:
        tl.store(prev_ptr + rows64, tok, mask=rmask)
    tl.store(tokens_ptr + rows64 * tokens_stride + STEP, tok, mask=rmask)


@triton.jit
def _fp8_markov_two_stage_select_kernel(
    max_ptr,  # [rows_cap, NB] per-program max of the tempered logits
    sum_ptr,  # [rows_cap, NB] per-program sum of exp(x - max)
    arg_ptr,  # [rows_cap, NB] per-program first token at the max
    prev_ptr,
    tokens_ptr,
    tokens_stride,
    cache_ptr,  # draft logits [rows, k, V]: the step's logits as sampled
    cache_stride0,
    cache_stride1,
    idx_map_ptr,
    pos_ptr,
    temp_ptr,
    seeds_ptr,
    vocab,
    STEP: tl.constexpr,
    NB: tl.constexpr,
    PNB: tl.constexpr,  # next_power_of_2(NB)
    VB: tl.constexpr,
    SALT: tl.constexpr,
    WRITE_PREV: tl.constexpr,
    PDL: tl.constexpr = False,
    GRID_Y: tl.constexpr = 0,
    MAX_SLOTS: tl.constexpr = 0,
    N_VOCAB: tl.constexpr = 0,
    MAX_SPAN: tl.constexpr = 1,
):
    """One row's token of a step in two stages: a program's vocabulary range by
    inverse CDF over the ranges' masses, then the Gumbel argmax of the cached
    logits of that range, with the loop's noise. In law the one-stage draw:
    P(x) = W(range(x)) / W * exp(x) / W(range(x))."""
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, PNB)
    jm = j < NB
    req = tl.load(idx_map_ptr + row).to(tl.int64)
    valid = req >= 0
    temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
    if GRID_Y > 0:
        row_stride = GRID_Y * MAX_SLOTS
        total_tiles = (vocab + N_VOCAB - 1) // N_VOCAB
        ct: tl.constexpr = VB // N_VOCAB
        base_t = total_tiles // GRID_Y
        rem_t = total_tiles - base_t * GRID_Y
        big_tiles = rem_t * (base_t + 1)
        t0 = j * ct
        t1 = tl.minimum(t0 + ct, total_tiles) - 1
        by0 = tl.where(
            t0 < big_tiles, t0 // (base_t + 1), rem_t + (t0 - big_tiles) // base_t
        )
        ts0 = tl.where(
            t0 < big_tiles, by0 * (base_t + 1), big_tiles + (by0 - rem_t) * base_t
        )
        by1 = tl.where(
            t1 < big_tiles, t1 // (base_t + 1), rem_t + (t1 - big_tiles) // base_t
        )
        sl0 = (t0 // ct) - (ts0 // ct)
        off0 = row * row_stride + by0 * MAX_SLOTS + sl0
        m = tl.load(max_ptr + off0, mask=jm, other=float("-inf"))
        m = tl.where(m != m, float("-inf"), m)
        s = tl.load(sum_ptr + off0, mask=jm, other=0.0)
        a = tl.load(arg_ptr + off0, mask=jm, other=0x7FFFFFFF).to(tl.int64)
        for k in tl.static_range(1, MAX_SPAN):
            hk = jm & (by0 + k <= by1)
            offk = row * row_stride + (by0 + k) * MAX_SLOTS
            mk = tl.load(max_ptr + offk, mask=hk, other=float("-inf"))
            mk = tl.where(mk != mk, float("-inf"), mk)
            sk = tl.load(sum_ptr + offk, mask=hk, other=0.0)
            ak = tl.load(arg_ptr + offk, mask=hk, other=0x7FFFFFFF).to(tl.int64)
            take_k = hk & ((mk > m) | ((mk == m) & (ak < a)))
            nm = tl.maximum(m, mk)
            s = tl.where(
                hk,
                tl.where(
                    nm > float("-inf"),
                    s * tl.exp(m - nm) + sk * tl.exp(mk - nm),
                    0.0,
                ),
                s,
            )
            m = tl.where(hk, nm, m)
            a = tl.where(take_k, ak, a)
        first_max = tl.argmax(m, axis=0)
        tok = tl.sum(tl.where(j == first_max, a, 0), axis=0)
    else:
        m = tl.load(max_ptr + row * NB + j, mask=jm, other=float("-inf"))
        m = tl.where(m != m, float("-inf"), m)
        first_max = tl.argmax(m, axis=0)
        tok = tl.load(arg_ptr + row * NB + first_max)
    if valid and temp != 0.0:
        seed = spec_step_seed(tl.load(seeds_ptr + req), STEP)
        pos = tl.load(pos_ptr + row) + STEP + SALT
        if GRID_Y == 0:
            s = tl.load(sum_ptr + row * NB + j, mask=jm, other=0.0)
        w = tl.where(m > float("-inf"), s * tl.exp(m - tl.max(m, axis=0)), 0.0)
        w = tl.where(w == w, w, 0.0)
        total = tl.sum(w, axis=0)
        bits = murmur3_hash32(seed, pos, tl.full((), 0, tl.int32), domain=_RANGE_DOMAIN)
        u = ((bits >> 16).to(tl.int32).to(tl.float32) * 1.52587890625e-05) + (
            (bits & 0xFFFF).to(tl.int32).to(tl.float32) + 0.5
        ) * 2.3283064365386963e-10
        chosen = tl.sum((tl.cumsum(w, axis=0) <= u * total).to(tl.int32), axis=0)
        chosen = tl.minimum(chosen, tl.max(tl.where(w > 0.0, j, -1), axis=0))
        if total > 0.0:
            v = chosen * VB + tl.arange(0, VB)
            vmask = v < vocab
            lf = tl.load(
                cache_ptr + req * cache_stride0 + STEP * cache_stride1 + v,
                mask=vmask,
                other=float("-inf"),
            ).to(tl.float32)
            x = _gumbel_key(lf, temp, seed, pos, v, False)
            x = tl.where(vmask, x, float("-inf"))
            _, bi = tl.max(
                x, axis=0, return_indices=True, return_indices_tie_break_left=True
            )
            tok = (chosen * VB + bi).to(tl.int64)
    if WRITE_PREV:
        tl.store(prev_ptr + row, tok)
    tl.store(tokens_ptr + row * tokens_stride + STEP, tok)


@triton.jit
def _pack_key_f32(val, idx):
    """Pack `(FP32 score, lowest vocab idx wins)` into a monotone nonzero uint64
    key so GPU-scope `atomic_max` reduces the exact left-tie-broken argmax."""
    bits = val.to(tl.uint32, bitcast=True)
    bits = tl.where(bits == 0x80000000, 0, bits)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
    ordered = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0xFFFFFFFF, ordered)
    low = (0xFFFFFFFF - idx.to(tl.uint32)).to(tl.uint64)
    return (ordered.to(tl.uint64) << 32) | low


@triton.jit
def _grid_barrier_lane0(counter_ptr, epoch_ptr, last_arr, target_epoch):
    """Thread-0 GPU-scope arrival counter + release/acquire epoch spin."""
    return tl.inline_asm_elementwise(
        """
        {
            .reg .u32 %t, %arr, %cur;
            .reg .pred %p0, %plast, %plt, %pwait;
            mov.u32 %t, %tid.x;
            mov.u32 %arr, 0;
            mov.u32 %cur, 0;
            setp.eq.u32 %p0, %t, 0;
            @%p0 fence.acq_rel.gpu;
            @%p0 atom.relaxed.gpu.global.add.u32 %arr, [$1], 1;
            setp.eq.u32 %plast, %arr, $3;
            and.pred %plast, %p0, %plast;
            @%plast st.release.gpu.global.u32 [$2], $4;
        L_spin:
            @%p0 ld.acquire.gpu.global.u32 %cur, [$2];
            setp.lt.u32 %plt, %cur, $4;
            and.pred %pwait, %p0, %plt;
            @%pwait bra L_spin;
            mov.u32 $0, %cur;
        }
        """,
        "=r,l,l,r,r",
        [counter_ptr, epoch_ptr, last_arr, target_epoch],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _grid_barrier(counter_ptr, epoch_ptr, last_arr, target_epoch):
    tl.debug_barrier()
    out = _grid_barrier_lane0(counter_ptr, epoch_ptr, last_arr, target_epoch)
    tl.debug_barrier()
    return out


@triton.jit
def _persistent_fp8_markov_kernel(
    prev_in_ptr,
    tokens_ptr,
    tokens_stride,
    w1q_ptr,
    w1s_ptr,
    w2q_ptr,
    w2s_ptr,
    base_ptr,
    base_stride0,
    base_stride1,
    cache_ptr,
    cache_stride0,
    cache_stride1,
    row_map_ptr,
    inv_scale_ptr,
    inv_scale_stride,
    idx_map_ptr,
    pos_ptr,
    temp_ptr,
    seeds_ptr,
    ordinal_ptr,
    bar_ptr,
    max_keys_ptr,
    num_rows,
    vocab,
    num_ctas,
    k_steps,
    MAX_STEPS: tl.constexpr,
    RANK: tl.constexpr,
    VT: tl.constexpr,
    RB: tl.constexpr,
    RS: tl.constexpr,
    SALT: tl.constexpr,
    CALIBRATE: tl.constexpr,
    PDL: tl.constexpr,
):
    """Single-launch persistent FP8 Markov chain across all `k_steps` draft
    steps (for `num_rows <= RB`, co-resident grid `num_ctas`).

    Uses double-buffered parity (`ordinal & 1`) for the GPU-scope barrier and
    `uint64` `atomic_max` reduction buffers so CUDA graphs replay indefinitely
    without host-side buffer resets.
    """
    if PDL:
        tl.extra.cuda.gdc_wait()

    pid = tl.program_id(0)
    ordinal = tl.load(ordinal_ptr, cache_modifier=".cg")
    parity = ordinal & 1
    other_parity = 1 - parity

    if pid == 0:
        tl.store(bar_ptr + other_parity * 2 + 0, 0)
        tl.store(bar_ptr + other_parity * 2 + 1, 0)
        rr = tl.arange(0, RB)
        for s in range(k_steps):
            tl.store(
                max_keys_ptr + (other_parity * MAX_STEPS + s) * RB + rr,
                tl.zeros([RB], tl.uint64),
            )

    rows = tl.arange(0, RB)
    rmask = rows < num_rows
    rows64 = rows.to(tl.int64)
    req = tl.load(idx_map_ptr + rows64, mask=rmask, other=-1).to(tl.int64)
    valid = req >= 0
    crow = draft_logits_row(req, row_map_ptr)
    cmask = rmask & valid & (crow >= 0)

    srows = tl.arange(0, RS).to(tl.int64)
    smask = srows < num_rows
    sreq = tl.load(idx_map_ptr + srows, mask=smask, other=-1).to(tl.int64)
    svalid = sreq >= 0
    temp = tl.load(temp_ptr + sreq, mask=svalid, other=0.0).to(tl.float32)
    base_seed = tl.load(seeds_ptr + sreq, mask=svalid, other=0)
    base_pos = tl.load(pos_ptr + srows, mask=smask, other=0) + SALT

    total_tiles = tl.cdiv(vocab, VT)
    tiles_per_cta = (total_tiles + num_ctas - 1) // num_ctas
    t_start = pid * tiles_per_cta
    t_end = tl.minimum(t_start + tiles_per_cta, total_tiles)

    prev = tl.load(prev_in_ptr + rows64, mask=rmask, other=0)
    k = tl.arange(0, RANK)
    counter_ptr = bar_ptr + parity * 2 + 0
    epoch_ptr = bar_ptr + parity * 2 + 1

    for step in range(k_steps):
        emb = tl.load(w1q_ptr + prev[:, None] * RANK + k[None, :])
        emb_scale = tl.load(w1s_ptr + prev)
        if CALIBRATE:
            inv_scale = tl.load(
                inv_scale_ptr + rows64 * inv_scale_stride + step,
                mask=rmask,
                other=1.0,
            )
        seed = spec_step_seed(base_seed, step)
        pos = base_pos + step

        best_val = tl.full([RS], float("-inf"), tl.float32)
        best_idx = tl.zeros([RS], tl.int32)

        for t in range(t_start, t_end):
            v = t * VT + tl.arange(0, VT)
            vmask = v < vocab
            bmask = rmask[:, None] & vmask[None, :]
            vc = tl.minimum(v, vocab - 1).to(tl.int64)
            w = tl.load(
                w2q_ptr + vc[:, None] * RANK + k[None, :],
                eviction_policy="evict_last",
            )
            w_scale = tl.load(w2s_ptr + vc, eviction_policy="evict_last")
            acc = tl.dot(emb, tl.trans(w), out_dtype=tl.float32)
            bias = acc * emb_scale[:, None] * w_scale[None, :]
            base = tl.load(
                base_ptr
                + rows64[:, None] * base_stride0
                + step * base_stride1
                + v[None, :],
                mask=bmask,
                other=0.0,
                eviction_policy="evict_first",
            )
            dt = base.dtype
            logits = _add_rn(base.to(tl.float32), bias.to(dt).to(tl.float32)).to(dt)
            if CALIBRATE:
                logits = (logits.to(tl.float32) * inv_scale[:, None]).to(dt)
            tl.store(
                cache_ptr
                + crow[:, None] * cache_stride0
                + step * cache_stride1
                + v[None, :],
                logits,
                mask=cmask[:, None] & vmask[None, :],
            )
            x = _gumbel_key(
                _first_rows(logits.to(tl.float32), RB, RS, VT),
                temp[:, None],
                seed[:, None],
                pos[:, None],
                v[None, :],
                False,
            )
            x = tl.where(vmask[None, :], x, float("-inf"))
            bv, bi = tl.max(
                x, axis=1, return_indices=True, return_indices_tie_break_left=True
            )
            take = bv > best_val
            best_val = tl.where(take, bv, best_val)
            best_idx = tl.where(take, (t * VT + bi).to(tl.int32), best_idx)

        keys = _pack_key_f32(best_val, best_idx)
        step_off = (parity * MAX_STEPS + step) * RB
        tl.atomic_max(
            max_keys_ptr + step_off + srows,
            keys,
            mask=smask,
            sem="relaxed",
            scope="gpu",
        )
        _ = _grid_barrier(counter_ptr, epoch_ptr, (step + 1) * num_ctas - 1, step + 1)
        win_key = tl.load(
            max_keys_ptr + step_off + rows,
            mask=rmask,
            other=0,
            cache_modifier=".cg",
        )
        prev = (0xFFFFFFFF - (win_key & 0xFFFFFFFF)).to(tl.int64)
        prev = tl.where(rmask, prev, 0)
        if pid == 0:
            tl.store(tokens_ptr + rows64 * tokens_stride + step, prev, mask=rmask)

    if pid == 0:
        tl.store(ordinal_ptr, ordinal + 1)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()


def quantize_markov_w1(w1: torch.Tensor, chunk: int = 32768):
    """`markov_w1` [V, rank] as the FP8 rows and [V] scales `scaled_fp8_quant`
    gives `markov_w1[token]` (per-token dynamic), so a gather of the table is
    the loop's quantized embedding."""
    from vllm import _custom_ops as ops

    q, s = [], []
    for i in range(0, w1.shape[0], chunk):
        xq, xs = ops.scaled_fp8_quant(
            w1[i : i + chunk].contiguous(), use_per_token_if_dynamic=True
        )
        q.append(xq)
        s.append(xs.reshape(-1).float())
    return torch.cat(q).contiguous(), torch.cat(s).contiguous()


class Fp8FusedMarkov:
    """The fused Markov chain of one speculator (scratch sized for its largest
    batch, allocated once so captured graphs keep their addresses)."""

    def __init__(
        self,
        vocab,
        rank,
        max_rows,
        device,
        use_fp64=False,
        vb=512,
        fold=True,
        slice_rows=True,
        two_stage=False,
        gemm_rows=None,
        logits_dtype=torch.bfloat16,
        tile=(VT, RB, False, 4),
    ):
        # (vocabulary per tile, requests per program, swapped dot, warps)
        self.vt, self.rb, self.swap, self.num_warps = tile
        assert vb % self.vt == 0 and rank % 32 == 0 and self.rb in (16, 32)
        self.vocab, self.rank, self.vb, self.fold = vocab, rank, vb, fold
        self.use_fp64, self.slice_rows = use_fp64, slice_rows
        self.nb = triton.cdiv(vocab, vb)
        # Two-stage draw: per-program masses in the step, then one select
        # program per row (unfolded) draws inside the chosen range from the
        # cached logits. Needs the cache indexed by request state.
        self.two_stage = two_stage and not use_fp64
        if self.two_stage:
            self.fold = False
            self.sums = torch.empty(
                max_rows, self.nb, dtype=torch.float32, device=device
            )
        dt = torch.float64 if use_fp64 else torch.float32
        # Two sets: a folded step reads the previous step's while writing its own.
        self.bufs = [
            (
                torch.empty(max_rows, self.nb, dtype=dt, device=device),
                torch.empty(max_rows, self.nb, dtype=torch.int64, device=device),
            )
            for _ in range(2)
        ]
        self.prev = torch.zeros(max_rows, dtype=torch.int64, device=device)
        # From `gemm_rows` rows (two-stage chains only) each step's bias is one
        # FP8 GEMM over the whole vocabulary (`markov_w1[prev] @ markov_w2.T`
        # with the two row scales, rounded to the logits dtype as the loop's
        # GEMM does), and the step kernel streams it: at a hundred rows its
        # in-kernel dot of 16 rows per tile costs more than the rest of the
        # step together.
        self.gemm_rows = gemm_rows if self.two_stage else None
        if self.gemm_rows is not None:
            self.emb = torch.empty(max_rows, rank, dtype=torch.uint8, device=device)
            self.emb_scale = torch.empty(max_rows, dtype=torch.float32, device=device)
            self.bias = torch.empty(max_rows, vocab, dtype=logits_dtype, device=device)
        # Double-buffered scratch for the single-launch persistent kernel
        # (allocated once so CUDA graph captures keep fixed addresses).
        self._num_sms = (
            torch.cuda.get_device_properties(device).multi_processor_count
            if torch.device(device).type == "cuda"
            else 0
        )
        self._p_ordinal = torch.zeros(1, dtype=torch.int32, device=device)
        self._p_bar = torch.zeros(2, 2, dtype=torch.int32, device=device)
        self._p_max_keys = torch.zeros(
            2, _PERSISTENT_MAX_STEPS, RB, dtype=torch.uint64, device=device
        )
        self._p_ctas: dict[tuple[int, bool, bool], int] = {}
        self._cutedsl_runner = None
        self._cutedsl_high_b_runner = None
        if (
            _HAS_CUTEDSL_MARKOV
            and not self.two_stage
            and not self.use_fp64
            and rank == 256
            and torch.device(device).type == "cuda"
        ):
            from .cutedsl_fp8_markov import CuTeDSLFp8Markov

            self._cutedsl_runner = CuTeDSLFp8Markov(
                vocab=vocab,
                rank=rank,
                device=device,
                pdl=_PDL,
            )
        elif (
            _HAS_CUTEDSL_MARKOV
            and self.two_stage
            and not self.use_fp64
            and rank == 256
            and torch.device(device).type == "cuda"
        ):
            from .cutedsl_fp8_markov import CuTeDSLFp8MarkovHighB

            self._cutedsl_high_b_runner = CuTeDSLFp8MarkovHighB(
                vocab=vocab,
                rank=rank,
                max_rows=max_rows,
                device=device,
                pdl=_PDL,
            )

    def _bias_gemm(self, num_reqs, prev, w1, w2q, w2s):
        emb, emb_scale = self.emb[:num_reqs], self.emb_scale[:num_reqs]
        torch.index_select(w1[0].view(torch.uint8), 0, prev[:num_reqs], out=emb)
        torch.index_select(w1[1], 0, prev[:num_reqs], out=emb_scale)
        torch._scaled_mm(
            emb.view(w1[0].dtype),
            w2q.t(),
            scale_a=emb_scale.view(-1, 1),
            scale_b=w2s.view(1, -1),
            out_dtype=self.bias.dtype,
            out=self.bias[:num_reqs],
        )

    def _run_persistent(
        self,
        num_reqs,
        n_spec,
        prev,
        base_logits,
        w1,
        w2,
        w2s,
        cache,
        row_mapping,
        idx_mapping,
        pos,
        temperature,
        seeds,
        tokens,
        inv_scale,
    ) -> None:
        rs = min(RB, triton.next_power_of_2(num_reqs)) if self.slice_rows else RB
        num_warps = 4
        num_stages = 2 if (rs <= 2 or rs >= RB) else 3
        total_tiles = triton.cdiv(self.vocab, VT)
        key = (rs, inv_scale is not None, row_mapping is not None)
        nctas = self._p_ctas.get(key)
        probe = nctas is None and not torch.cuda.is_current_stream_capturing()
        launch_ctas = min(total_tiles, self._num_sms) if nctas is None else nctas

        k_obj = _persistent_fp8_markov_kernel[(launch_ctas,)](
            prev,
            tokens,
            tokens.stride(0),
            w1[0],
            w1[1],
            w2[0],
            w2s,
            base_logits,
            base_logits.stride(0),
            base_logits.stride(1),
            cache,
            cache.stride(0),
            cache.stride(1),
            row_mapping,
            inv_scale,
            0 if inv_scale is None else inv_scale.stride(0),
            idx_mapping,
            pos,
            temperature,
            seeds,
            self._p_ordinal,
            self._p_bar,
            self._p_max_keys,
            num_reqs,
            self.vocab,
            launch_ctas,
            n_spec,
            MAX_STEPS=_PERSISTENT_MAX_STEPS,
            RANK=self.rank,
            VT=VT,
            RB=RB,
            RS=rs,
            SALT=_DRAFT_NOISE_SALT,
            CALIBRATE=inv_scale is not None,
            PDL=_PDL,
            num_warps=num_warps,
            num_stages=num_stages,
            **_LAUNCH_PDL,
        )
        if probe:
            max_blk = 1
            try:
                import cuda.bindings.driver as cuda_drv

                err, mb = cuda_drv.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    k_obj.function,
                    num_warps * 32,
                    k_obj.metadata.shared,
                )
                if err == cuda_drv.CUresult.CUDA_SUCCESS and mb >= 1:
                    max_blk = int(mb)
            except Exception:
                max_blk = 1
            self._p_ctas[key] = min(total_tiles, self._num_sms * max_blk)

    def run(
        self,
        num_reqs,
        prev,  # [num_reqs] int64
        base_logits,  # [num_reqs, k, V]
        w1,  # (FP8 [V, rank], FP32 [V]) from quantize_markov_w1
        w2,  # (FP8 [V, rank], FP32 [1, V]): the head's fp8_markov_w2
        cache,  # draft logits [rows, k, V]
        row_mapping,
        idx_mapping,  # [num_reqs] int32
        pos,  # [num_reqs] int64
        temperature,
        seeds,
        tokens,  # [num_reqs, k] int64
        inv_scale=None,  # [num_reqs, k] FP32 draft calibration 1/tau, or None
    ):
        n_spec = base_logits.shape[1]
        if n_spec <= 0 or num_reqs <= 0:
            return
        two_stage = self.two_stage and row_mapping is None
        w2s = w2[1].reshape(-1)
        if (
            _persistent_markov_enabled()
            and not two_stage
            and not self.use_fp64
            and 1 <= num_reqs <= RB
            and n_spec <= _PERSISTENT_MAX_STEPS
            and self._num_sms > 0
        ):
            if (
                _cutedsl_markov_enabled()
                and self._cutedsl_runner is not None
                and base_logits.dtype == torch.bfloat16
                and cache.dtype == torch.bfloat16
                and tokens.stride(-1) == 1
                and base_logits.stride(-1) == 1
                and cache.stride(-1) == 1
                and (base_logits.data_ptr() % 16 == 0)
                and (cache.data_ptr() % 16 == 0)
                and (inv_scale is None or inv_scale.stride(-1) == 1)
            ):
                self._cutedsl_runner.run(
                    num_reqs,
                    prev,
                    base_logits,
                    w1,
                    w2,
                    cache,
                    row_mapping,
                    idx_mapping,
                    pos,
                    temperature,
                    seeds,
                    tokens,
                    inv_scale,
                )
                return
            self._run_persistent(
                num_reqs,
                n_spec,
                prev,
                base_logits,
                w1,
                w2,
                w2s,
                cache,
                row_mapping,
                idx_mapping,
                pos,
                temperature,
                seeds,
                tokens,
                inv_scale,
            )
            return
        if (
            two_stage
            and _cutedsl_markov_enabled()
            and self._cutedsl_high_b_runner is not None
            and num_reqs <= self._cutedsl_high_b_runner.max_rows
            and base_logits.dtype == torch.bfloat16
            and cache.dtype == torch.bfloat16
            and w1[0].dtype == torch.float8_e4m3fn
            and w2[0].dtype == torch.float8_e4m3fn
            and w1[0].is_contiguous()
            and w2[0].is_contiguous()
            and tokens.stride(-1) == 1
            and base_logits.stride(-1) == 1
            and cache.stride(-1) == 1
            and (base_logits.data_ptr() % 16 == 0)
            and (cache.data_ptr() % 16 == 0)
            and (w2[1].data_ptr() % 16 == 0)
            and (inv_scale is None or inv_scale.stride(-1) == 1)
        ):
            self._cutedsl_high_b_runner.run(
                num_reqs,
                prev,
                base_logits,
                w1,
                w2,
                cache,
                idx_mapping,
                pos,
                temperature,
                seeds,
                tokens,
                inv_scale,
            )
            return
        gemm = (
            two_stage
            and self.gemm_rows is not None
            and num_reqs >= self.gemm_rows
            and base_logits.dtype == self.bias.dtype
        )
        # The GEMM path's step only streams: 128-token tiles of 16 rows, 8 warps
        vt, rb, swap, num_warps = (
            (128, RB, False, 8)
            if gemm
            else (
                self.vt,
                self.rb,
                self.swap,
                self.num_warps,
            )
        )
        grid = (triton.cdiv(num_reqs, rb), self.nb)
        sel_grid = (triton.cdiv(num_reqs, RB),)
        for step in range(n_spec):
            sel_max, sel_arg = self.bufs[(step + 1) % 2]
            out_max, out_arg = self.bufs[step % 2]
            if gemm:
                self._bias_gemm(
                    num_reqs, prev if step == 0 else self.prev, w1, w2[0], w2s
                )
            _fp8_markov_step_kernel[grid](
                prev if step == 0 else self.prev,
                sel_max,
                sel_arg,
                tokens,
                tokens.stride(0),
                w1[0],
                w1[1],
                w2[0],
                w2s,
                base_logits,
                base_logits.stride(0),
                base_logits.stride(1),
                cache,
                cache.stride(0),
                cache.stride(1),
                row_mapping,
                inv_scale,
                0 if inv_scale is None else inv_scale.stride(0),
                idx_mapping,
                pos,
                temperature,
                seeds,
                out_max,
                out_arg,
                self.sums if two_stage else out_max,
                self.bias if gemm else None,
                self.bias.stride(0) if gemm else 0,
                num_reqs,
                self.vocab,
                STEP=step,
                NB=self.nb,
                RANK=self.rank,
                VB=self.vb,
                VT=vt,
                RB=rb,
                RS=(
                    min(rb, triton.next_power_of_2(num_reqs)) if self.slice_rows else rb
                ),
                SEL=SEL,
                FOLD=self.fold,
                USE_FP64=self.use_fp64,
                SALT=_DRAFT_NOISE_SALT,
                CALIBRATE=inv_scale is not None,
                TWO_STAGE=two_stage,
                BIAS_IN=gemm,
                SWAP=swap,
                num_warps=num_warps,
                num_stages=2,
            )
            last = step == n_spec - 1
            if two_stage:
                _fp8_markov_two_stage_select_kernel[(num_reqs,)](
                    out_max,
                    self.sums,
                    out_arg,
                    self.prev,
                    tokens,
                    tokens.stride(0),
                    cache,
                    cache.stride(0),
                    cache.stride(1),
                    idx_mapping,
                    pos,
                    temperature,
                    seeds,
                    self.vocab,
                    STEP=step,
                    NB=self.nb,
                    PNB=triton.next_power_of_2(self.nb),
                    VB=self.vb,
                    SALT=_DRAFT_NOISE_SALT,
                    WRITE_PREV=not last,
                    num_warps=4,
                )
            elif last or not self.fold:
                _fp8_markov_select_kernel[sel_grid](
                    out_max,
                    out_arg,
                    self.prev,
                    tokens,
                    tokens.stride(0),
                    num_reqs,
                    STEP=step,
                    NB=self.nb,
                    RB=RB,
                    SEL=SEL,
                    WRITE_PREV=not last,
                )
