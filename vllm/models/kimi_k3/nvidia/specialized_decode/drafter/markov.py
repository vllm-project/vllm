# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark's sequential Markov sampling, one launch per draft step.

`DSparkSpeculator._sample_sequential` runs, for each of the `k` draft steps,
the Markov embedding of the previous token, the bias GEMV over the whole
vocabulary (`markov_w2`: 163840 x 256 BF16, 84 MB, replicated), the add to the
base logits ([R, 163840] written twice), the Gumbel sample (its kernel, a torch
argmax over the block maxima and a gather) and the copy into `draft_tokens`:
about nine launches and three full-vocabulary [R, V] tensors per step.

Here each step is two launches. The step kernel's programs each own 256
vocabulary entries and 16 request rows: they gather the rows' Markov embeddings
(`markov_w1[prev]`), stream their `markov_w2` range in [64, rank] tiles and
multiply all rows at once on the tensor cores (FP32 accumulation), add the base
logits, write the step's logits into the draft logits cache and keep each row's
Gumbel-max over their range. A select launch (one program per row) takes the
first of the largest per-program maxima, which is the step's token: it writes
`draft_tokens` and the next step's previous token.

Exactness: the same sampling as vLLM's loop. The bias is the FP32 dot product of
the embedding and the `markov_w2` row rounded once to the logits dtype (the GEMV
output dtype), the add is one FP32 add rounded to the logits dtype (a BF16 tensor
add), the cache holds the logits before temperature, and the Gumbel noise is
vLLM's own draw (`murmur3` keyed by the request seed mixed with the draft step,
the position before the sampled token plus the draft salt, and the token id),
divided by the temperature exactly as `gumbel_noised_argmax` does. Only the
summation order of the 256-term bias dot product differs from cuBLAS's GEMV, as
any GEMM tiling may; ties keep the first token as vLLM's two-level argmax does.
"""

import os

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu import k31_ab
from vllm.v1.worker.gpu.sample.gumbel import (
    _log1p_neg_stable,
    murmur3_uniform32,
    murmur3_uniform64,
    spec_step_seed,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

logger = init_logger(__name__)

# Vocabulary rows of markov_w2 a tile multiplies at a time (tensor-core N).
VT = 64
_DRAFT_NOISE_SALT = 1 << 30


@triton.jit
def _add_rn(a, b):
    # One rounded FP32 add, kept apart from the dot: the compiler would otherwise
    # fold the base logits into the dot's accumulator (another summation order).
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _gumbel_key(lf, temp, seed, pos, v, USE_FP64: tl.constexpr):
    """`gumbel_noised_argmax`'s key of FP32 logits `lf` (temperature applied
    in FP32, then the draft-salted noise; plain logits at temperature 0)."""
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
def _gumbel_log_arg32(seed, pos, v):
    """The argument of the outer log of `_gumbel_key`'s FP32 noise
    `-log(-log1p(-u))`: the noise is `-log` of it. The step kernel takes that
    last log itself, so its add to the logits compiles as in
    `gumbel_noised_argmax` (a stored noise, added in another kernel, rounds
    differently: 1 ulp on about a fifth of the keys)."""
    u = murmur3_uniform32(seed, pos, v)
    return -_log1p_neg_stable(u)


@triton.jit
def _markov_noise_kernel(
    noise_ptr,  # [rows_cap, k, V] FP32
    noise_stride0,
    noise_stride1,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    seeds_ptr,
    vocab,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    SALT: tl.constexpr,
):
    # Program (vocabulary block, row * K + step): the step's noise (up to its
    # last log) of one row, which depends only on the request seed, the position
    # and the token id.
    v = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    flat = tl.program_id(1)
    row = (flat // K).to(tl.int64)
    step = flat % K
    req = tl.load(idx_map_ptr + row * idx_stride + step).to(tl.int64)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=req >= 0, other=0), step)
    pos = tl.load(pos_ptr + row * pos_stride + step) - 1
    pos = pos.to(tl.int64) + SALT
    arg = _gumbel_log_arg32(seed, pos, v)
    tl.store(
        noise_ptr + row * noise_stride0 + step * noise_stride1 + v, arg, mask=v < vocab
    )


@triton.jit
def _markov_step_kernel(
    prev_tok_ptr,  # [rows_cap] the previous step's tokens (select kernel)
    input_ids_ptr,
    anchor_idx_ptr,  # [rows] step 0's previous token: input_ids[anchor_idx[r]]
    w1_ptr,  # markov_w1 [V1, RANK]
    w2_ptr,  # markov_w2 [V, RANK]
    base_ptr,  # this step's base logits of row r at r * base_stride + v
    base_stride,
    cache_ptr,  # draft logits [rows, k, V]
    cache_stride0,
    cache_stride1,
    row_map_ptr,  # DraftLogitsCache.row_mapping or None
    idx_map_ptr,  # [rows, k] the row's request state index
    idx_stride,
    pos_ptr,  # [rows, k] the sampled token's position
    pos_stride,
    temp_ptr,
    seeds_ptr,
    out_max_ptr,  # [rows_cap, NB] this step's per-program maxima
    out_arg_ptr,
    noise_ptr,  # [rows_cap, k, V] FP32 ``_gumbel_log_arg32`` (``_markov_noise_kernel``)
    noise_stride0,
    noise_stride1,
    num_rows,
    vocab,
    NB,
    STEP: tl.constexpr,
    RANK: tl.constexpr,
    VB: tl.constexpr,  # vocabulary entries a program owns (multiple of VT)
    VT: tl.constexpr,
    RB: tl.constexpr,  # rows a program holds (tensor-core M)
    USE_FP64: tl.constexpr,
    SALT: tl.constexpr,
    NOISE: tl.constexpr,  # read the precomputed noise instead of hashing
):
    # Row chunks of one vocabulary range run as neighbouring programs, so the
    # range's markov_w2 tiles come from L2 for all but the first.
    pid = tl.program_id(1)
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    rmask = rows < num_rows
    rows64 = rows.to(tl.int64)
    # The previous token of each row: the anchor at step 0, else the select
    # launch's token of the previous step.
    if STEP == 0:
        anchor = tl.load(anchor_idx_ptr + rows, mask=rmask, other=0)
        prev = tl.load(input_ids_ptr + anchor, mask=rmask, other=0).to(tl.int64)
    else:
        prev = tl.load(prev_tok_ptr + rows64, mask=rmask, other=0)
    k = tl.arange(0, RANK)
    # [RB, RANK] Markov embeddings of the previous tokens.
    emb = tl.load(
        w1_ptr + prev[:, None] * RANK + k[None, :], mask=rmask[:, None], other=0.0
    )
    req = tl.load(idx_map_ptr + rows64 * idx_stride + STEP, mask=rmask, other=-1)
    req = req.to(tl.int64)
    valid = req >= 0
    crow = draft_logits_row(req, row_map_ptr)
    temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), STEP)
    pos = tl.load(pos_ptr + rows64 * pos_stride + STEP, mask=rmask, other=1) - 1
    pos = pos.to(tl.int64) + SALT
    cmask = rmask & valid & (crow >= 0)

    best_val = tl.full([RB], float("-inf"), tl.float64 if USE_FP64 else tl.float32)
    best_idx = tl.zeros([RB], tl.int64)
    v0 = pid * VB
    for t in range(0, VB, VT):
        v = v0 + t + tl.arange(0, VT)
        vmask = v < vocab
        w = tl.load(
            w2_ptr + v[:, None].to(tl.int64) * RANK + k[None, :],
            mask=vmask[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        # The bias: one FP32 dot product per (row, token), rounded to the logits
        # dtype like the GEMV output; the add rounds once like a tensor add.
        acc = tl.dot(emb, tl.trans(w))
        bmask = rmask[:, None] & vmask[None, :]
        base = tl.load(
            base_ptr + rows64[:, None] * base_stride + v[None, :],
            mask=bmask,
            other=0.0,
            eviction_policy="evict_first",
        )
        dt = base.dtype
        logits = _add_rn(base.to(tl.float32), acc.to(dt).to(tl.float32)).to(dt)
        tl.store(
            cache_ptr
            + crow[:, None] * cache_stride0
            + STEP * cache_stride1
            + v[None, :],
            logits,
            mask=cmask[:, None] & vmask[None, :],
        )
        if NOISE:
            # ``_gumbel_key``'s FP32 path with the hash and the inner log read
            # back: the same operations, in the same kernel, from the outer log on.
            noisy = temp[:, None] != 0.0
            arg = tl.load(
                noise_ptr
                + rows64[:, None] * noise_stride0
                + STEP * noise_stride1
                + v[None, :],
                mask=bmask & noisy,
                other=1.0,
            )
            lf = logits.to(tl.float32)
            lf = tl.where(noisy, lf / temp[:, None], lf)
            x = tl.where(noisy, lf + -tl.log(arg), lf)
        else:
            x = _gumbel_key(
                logits.to(tl.float32),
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
    tl.store(out_max_ptr + rows64 * NB + pid, best_val, mask=rmask)
    tl.store(out_arg_ptr + rows64 * NB + pid, best_idx, mask=rmask)


@triton.jit
def _markov_select_kernel(
    max_ptr,
    arg_ptr,
    prev_tok_ptr,
    tokens_ptr,
    tokens_stride,
    num_rows,
    NB,
    STEP: tl.constexpr,
    NB_POW2: tl.constexpr,
):
    # Row r's token of step STEP: the first of its largest per-program maxima.
    r = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, NB_POW2)
    m = tl.load(max_ptr + r * NB + j, mask=j < NB, other=float("-inf"))
    best = tl.argmax(m, axis=0, tie_break_left=True)
    tok = tl.load(arg_ptr + r * NB + best)
    tl.store(prev_tok_ptr + r, tok)
    tl.store(tokens_ptr + r * tokens_stride + STEP, tok)


@triton.jit
def _markov_pstep_kernel(
    prev_tok_ptr,
    input_ids_ptr,
    anchor_idx_ptr,
    w1_ptr,
    w2_ptr,
    base_ptr,
    base_stride,
    cache_ptr,
    cache_stride0,
    cache_stride1,
    row_map_ptr,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    temp_ptr,
    seeds_ptr,
    out_max_ptr,  # [rows_cap, NP] per-program maxima
    out_arg_ptr,
    ticket_ptr,  # [row blocks] int32, 0 between launches (the last program resets it)
    tokens_ptr,
    tokens_stride,
    noise_ptr,
    noise_stride0,
    noise_stride1,
    num_rows,
    vocab,
    NT,  # VT tiles over the vocabulary
    NP,  # programs per row block (persistent: about one per SM)
    STEP: tl.constexpr,
    RANK: tl.constexpr,
    VT: tl.constexpr,
    RB: tl.constexpr,
    USE_FP64: tl.constexpr,
    SALT: tl.constexpr,
    NOISE: tl.constexpr,
    REV: tl.constexpr,  # scan backwards to reuse the prior step's tail in L2
    NP_POW2: tl.constexpr,
    STAGES: tl.constexpr,
):
    # devbase_sampler PSTEP: `_markov_step_kernel` + `_markov_select_kernel` in one
    # persistent launch. Program pid owns the contiguous VT tiles
    # [pid * NT // NP, (pid + 1) * NT // NP) and streams them through one
    # software-pipelined loop (STAGES markov_w2 tiles in flight), so the W2
    # stream no longer stops for every tile's epilogue (the served kernel holds one
    # W2 buffer: load, wait, dot, epilogue, next). Every tile's arithmetic is the
    # served kernel's (same [RB, RANK] x [RANK, VT] dot, same rounding, same noise),
    # so logits and keys are bitwise the same; the token is the first index of the
    # row's largest key over the vocabulary, as before (ties: first tile, first
    # index). The last program of a row block to finish (an acq_rel ticket) does
    # the select and resets the ticket.
    pid = tl.program_id(1)
    rblk = tl.program_id(0)
    rows = rblk * RB + tl.arange(0, RB)
    rmask = rows < num_rows
    rows64 = rows.to(tl.int64)
    if STEP == 0:
        anchor = tl.load(anchor_idx_ptr + rows, mask=rmask, other=0)
        prev = tl.load(input_ids_ptr + anchor, mask=rmask, other=0).to(tl.int64)
    else:
        prev = tl.load(prev_tok_ptr + rows64, mask=rmask, other=0)
    k = tl.arange(0, RANK)
    emb = tl.load(
        w1_ptr + prev[:, None] * RANK + k[None, :], mask=rmask[:, None], other=0.0
    )
    req = tl.load(idx_map_ptr + rows64 * idx_stride + STEP, mask=rmask, other=-1)
    req = req.to(tl.int64)
    valid = req >= 0
    crow = draft_logits_row(req, row_map_ptr)
    temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), STEP)
    pos = tl.load(pos_ptr + rows64 * pos_stride + STEP, mask=rmask, other=1) - 1
    pos = pos.to(tl.int64) + SALT
    cmask = rmask & valid & (crow >= 0)

    # Running maximum per (row, lane) across this program's tiles; the cross-lane
    # argmax (a shuffle tree with index tie-breaks) runs once per program, not once
    # per tile. Same token: the first vocabulary index of the row's largest key.
    best_val = tl.full([RB, VT], float("-inf"), tl.float64 if USE_FP64 else tl.float32)
    best_idx = tl.full([RB, VT], 2**62, tl.int64)
    t_lo = pid * NT // NP
    t_hi = (pid + 1) * NT // NP
    for i in tl.range(0, t_hi - t_lo, num_stages=STAGES):
        if REV:  # noqa: SIM108 - Triton constexpr
            t = t_hi - 1 - i
        else:
            t = t_lo + i
        v = t * VT + tl.arange(0, VT)
        vmask = v < vocab
        w = tl.load(
            w2_ptr + v[:, None].to(tl.int64) * RANK + k[None, :],
            mask=vmask[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        acc = tl.dot(emb, tl.trans(w))
        bmask = rmask[:, None] & vmask[None, :]
        base = tl.load(
            base_ptr + rows64[:, None] * base_stride + v[None, :],
            mask=bmask,
            other=0.0,
            eviction_policy="evict_first",
        )
        dt = base.dtype
        logits = _add_rn(base.to(tl.float32), acc.to(dt).to(tl.float32)).to(dt)
        tl.store(
            cache_ptr
            + crow[:, None] * cache_stride0
            + STEP * cache_stride1
            + v[None, :],
            logits,
            mask=cmask[:, None] & vmask[None, :],
        )
        if NOISE:
            noisy = temp[:, None] != 0.0
            arg = tl.load(
                noise_ptr
                + rows64[:, None] * noise_stride0
                + STEP * noise_stride1
                + v[None, :],
                mask=bmask & noisy,
                other=1.0,
            )
            lf = logits.to(tl.float32)
            lf = tl.where(noisy, lf / temp[:, None], lf)
            x = tl.where(noisy, lf + -tl.log(arg), lf)
        else:
            x = _gumbel_key(
                logits.to(tl.float32),
                temp[:, None],
                seed[:, None],
                pos[:, None],
                v[None, :],
                USE_FP64,
            )
        x = tl.where(vmask[None, :], x, float("-inf"))
        if REV:  # noqa: SIM108 - Triton constexpr
            take = x >= best_val  # a later-scanned tile has smaller ids: it wins ties
        else:
            take = x > best_val
        take = take & vmask[None, :]
        best_val = tl.where(take, x, best_val)
        best_idx = tl.where(take, v[None, :].to(tl.int64), best_idx)
    row_max = tl.max(best_val, axis=1)
    row_arg = tl.min(tl.where(best_val == row_max[:, None], best_idx, 2**62), axis=1)
    tl.store(out_max_ptr + rows64 * NP + pid, row_max, mask=rmask)
    tl.store(out_arg_ptr + rows64 * NP + pid, row_arg, mask=rmask)
    # Last-program select: every thread's stores are ordered before the ticket by
    # the CTA barrier + the gpu-scope release (cumulative); the last program
    # acquires, so it reads every program's maxima.
    tl.debug_barrier()
    old = tl.atomic_add(ticket_ptr + rblk, 1, sem="acq_rel", scope="gpu")
    if old == NP - 1:
        j = tl.arange(0, NP_POW2)
        m = tl.load(
            out_max_ptr + rows64[:, None] * NP + j[None, :],
            mask=rmask[:, None] & (j < NP)[None, :],
            other=float("-inf"),
            cache_modifier=".cg",
        )
        sel = tl.argmax(m, axis=1, tie_break_left=True)
        tok = tl.load(
            out_arg_ptr + rows64 * NP + sel, mask=rmask, other=0, cache_modifier=".cg"
        )
        tl.store(prev_tok_ptr + rows64, tok, mask=rmask)
        tl.store(tokens_ptr + rows64 * tokens_stride + STEP, tok, mask=rmask)
        tl.atomic_xchg(ticket_ptr + rblk, 0, sem="relaxed", scope="gpu")


# PSTEP (devbase_sampler, opt-in K31_MARKOV_PSTEP=1): the persistent one-launch
# step above. Defaults are the best 1-GPU arm (GB300, rank 512, k 5; 5-step chain
# b1/b3/b8 36.2/37.1/37.4 us per step vs the served 45.7/53.5/49.7, bitwise):
# K31_MARKOV_PSTEP_VT 32 (W2 tile [32, rank]), _STAGES 3 (Triton keeps 2 tile
# buffers + the [16, rank] embedding, ~80 KB SMEM), _CPS 2 programs per SM,
# _WARPS 4, _REV 1 (odd steps scan last-to-first so a step starts on the W2 tiles
# the previous step left in L2; ~2 %).
PSTEP_ENV = "K31_MARKOV_PSTEP"


# Vocabulary entries a program owns: 640 programs at 163840, about four per SM
# (GB300, one cold step, us: VB 256 -> 22, 1024 -> 40; a bare markov_w2 read
# streams at 15 us, bytes / 7.5 TB/s + the ~3.5 us kernel boundary).
VB = 256
# Request rows a program multiplies at once (the tensor-core M; more rows run as
# further programs over the same, then L2-resident, markov_w2 range).
RB = 16
# Sampled rows (requests x draft steps) up to which the Gumbel noise of all the
# steps is computed ahead, up to its last log, beside the lm_head
# (``_markov_noise_kernel``): the step kernels then read it instead of hashing
# [RB, VT] tiles whose rows are mostly padding (one request at c1: 16x the needed
# hashes and logs; GB300 ncu of a warm step: 41K cycles at 0.65 issued warps per
# scheduler, L2 at 17 %). They keep the last log, so that the keys round as in
# ``gumbel_noised_argmax`` (bit-equal; a fully precomputed noise is 1 ulp off on
# about a fifth of the keys). R1 k=4 graph with the noise kernel, us: 94 -> 82.
NOISE_ROWS = 32
NOISE_BLOCK = 1024


def _wave_fit_vb(vocab: int, rank: int, device, flag: str | None = None) -> int:
    """Vocabulary entries per step program. At rank 512 (Kimi K3.1 DSpark,
    markov_w2 168 MB) the step program holds 84 KB of SMEM, so two run per SM;
    VB 256 then makes 640 programs = 2.1 waves on GB300 and the third wave
    (32 programs) streams at a fraction of HBM. The partition does not change
    any value (each logit is the same K = rank dot product; the select takes
    the first of the largest per-program maxima and programs keep the first
    index on ties), so VB is sized for exactly one wave: GB300 rank 512,
    VB 576 = 285 programs, 1-GPU graph 5 steps + selects 50.7 -> 40.7 us/step,
    tokens and draft logits bitwise (drafter_owner DRF-MKV-VB, 12-12).
    Rank < 512 keeps VB (tuned at rank 256: four programs per SM)."""
    if flag is None:
        flag = os.environ.get("K31_MARKOV_WAVE_VB", "1")
    if rank < 512 or flag != "1":
        return VB
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    per_wave = 2 * sms  # 84 KB SMEM per program at rank 512 -> 2 per SM
    return VT * triton.cdiv(vocab, VT * per_wave)


class FusedMarkov:
    """The fused Markov steps of one speculator (scratch sized for its largest
    batch, allocated once so captured graphs keep their addresses)."""

    def __init__(self, vocab, rank, max_rows, device, use_fp64):
        self.vocab, self.rank, self.use_fp64 = vocab, rank, use_fp64
        self.vb = _wave_fit_vb(vocab, rank, device)
        self.nb = triton.cdiv(vocab, self.vb)
        self.nb_pow2 = triton.next_power_of_2(self.nb)
        logger.info_once(
            "DSpark Markov step: VB %d, %d programs per row block", self.vb, self.nb
        )
        # K31_AB (harness_speed): every VB a variant serves; the served value stays
        # self.vb / self.nb; bufs are sized for the widest (most programs).
        self.vbs = {
            f: _wave_fit_vb(vocab, rank, device, f)
            for f in k31_ab.values("K31_MARKOV_WAVE_VB", "1")
        }
        nb_max = max([self.nb] + [triton.cdiv(vocab, v) for v in self.vbs.values()])
        dt = torch.float64 if use_fp64 else torch.float32
        self.pstep = os.environ.get(PSTEP_ENV, "1") == "1"
        # K31_AB: provision PSTEP if any variant runs it; `run` reads the arm's value.
        self.pstep_any = "1" in k31_ab.values(PSTEP_ENV, "1")
        if self.pstep_any:
            sms = torch.cuda.get_device_properties(device).multi_processor_count
            cps = int(os.environ.get(PSTEP_ENV + "_CPS", "2"))
            self.vt = int(os.environ.get(PSTEP_ENV + "_VT", "32"))
            self.nt = triton.cdiv(vocab, self.vt)
            self.pnb = min(self.nt, cps * sms)  # programs per row block
            self.pnb_pow2 = triton.next_power_of_2(self.pnb)
            self.pbufs = (
                torch.empty(max_rows, self.pnb, dtype=dt, device=device),
                torch.empty(max_rows, self.pnb, dtype=torch.int64, device=device),
            )
            self.stages = int(os.environ.get(PSTEP_ENV + "_STAGES", "3"))
            self.rev = os.environ.get(PSTEP_ENV + "_REV", "1") == "1"
            self.warps = int(os.environ.get(PSTEP_ENV + "_WARPS", "4"))
            self.tickets = torch.zeros(
                triton.cdiv(max_rows, RB), dtype=torch.int32, device=device
            )
            logger.info_once(
                "DSpark Markov PSTEP: %d programs, %d stages, rev %s",
                self.pnb,
                self.stages,
                self.rev,
            )
        self.bufs = (
            torch.empty(max_rows, nb_max, dtype=dt, device=device),
            torch.empty(max_rows, nb_max, dtype=torch.int64, device=device),
        )
        self.prev = torch.zeros(max_rows, dtype=torch.int64, device=device)
        self.max_rows = max_rows
        self.device = device
        self.noise = None  # [NOISE_ROWS * V] FP32, at the first noise launch
        self.stream = None

    def noise_rows(self, num_reqs, n_spec):
        """Whether this batch's Gumbel noise is precomputed (FP32 noise, at most
        `NOISE_ROWS` sampled rows)."""
        return not self.use_fp64 and 1 <= num_reqs * n_spec <= NOISE_ROWS

    def fork_noise(self, spec, num_reqs, n_spec):
        """Launch this draft step's Gumbel noise on a side stream (it depends only
        on the seeds, the positions and the token ids, not on any logits), so it
        runs beside the lm_head; `join` before the steps read it."""
        if self.noise is None:
            self.noise = torch.empty(
                NOISE_ROWS * self.vocab, dtype=torch.float32, device=self.device
            )
            self.stream = torch.cuda.Stream(device=self.device)
        main = torch.cuda.current_stream(self.device)
        assert self.stream is not None
        self.stream.wait_stream(main)
        noise = self.noise[: num_reqs * n_spec * self.vocab].view(
            num_reqs, n_spec, self.vocab
        )
        idx_map = spec.sample_idx_mapping[: num_reqs * n_spec].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[: num_reqs * n_spec].view(num_reqs, n_spec)
        with torch.cuda.stream(self.stream):
            grid = (triton.cdiv(self.vocab, NOISE_BLOCK), num_reqs * n_spec)
            _markov_noise_kernel[grid](
                noise,
                noise.stride(0),
                noise.stride(1),
                idx_map,
                idx_map.stride(0),
                sample_pos,
                sample_pos.stride(0),
                spec.seeds,
                self.vocab,
                K=n_spec,
                BLOCK=NOISE_BLOCK,
                SALT=_DRAFT_NOISE_SALT,
                num_warps=4,
            )
        return noise

    def join(self):
        torch.cuda.current_stream(self.device).wait_stream(self.stream)

    def run(self, spec, num_reqs, base_logits, w1, w2, noise=None):
        """`base_logits`: [num_reqs, k, V]; writes the draft logits cache and
        `spec.draft_tokens[:num_reqs]`. `noise`: `fork_noise`'s (joined), or
        None to hash the noise in the steps."""
        n_spec = base_logits.shape[1]
        use_noise = noise is not None
        if noise is None:
            noise = self.prev  # unused pointer (NOISE=False)
            noise_strides = (0, 0)
        else:
            noise_strides = (noise.stride(0), noise.stride(1))
        rb = RB
        vb, nb, nb_pow2 = self.vb, self.nb, self.nb_pow2
        pstep = self.pstep
        if k31_ab.ENABLED:  # the arm's switches (capture time / this step)
            pstep = self.pstep_any and k31_ab.env(PSTEP_ENV, "1") == "1"
            vb = self.vbs.get(k31_ab.env("K31_MARKOV_WAVE_VB", "1"), self.vb)
            nb = triton.cdiv(self.vocab, vb)
            nb_pow2 = triton.next_power_of_2(nb)
        grid = (triton.cdiv(num_reqs, rb), nb)
        idx_map = spec.sample_idx_mapping[: num_reqs * n_spec].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[: num_reqs * n_spec].view(num_reqs, n_spec)
        cache = spec.draft_logits.values
        tokens = spec.draft_tokens
        # PSTEP serves one row block (<= RB requests: the DEP decode band). Above it
        # each row block would re-stream markov_w2 with ~2 x SMs programs, slower
        # than the served kernel in A/B.
        if pstep and num_reqs <= rb:
            k31_ab.note("pstep")
            out_max, out_arg = self.pbufs
            for step in range(n_spec):
                _markov_pstep_kernel[(1, self.pnb)](
                    self.prev,
                    spec.input_buffers.input_ids,
                    spec._anchor_idx,
                    w1,
                    w2,
                    base_logits[:, step],
                    base_logits.stride(0),
                    cache,
                    cache.stride(0),
                    cache.stride(1),
                    spec.draft_logits.row_mapping,
                    idx_map,
                    idx_map.stride(0),
                    sample_pos,
                    sample_pos.stride(0),
                    spec.temperature,
                    spec.seeds,
                    out_max,
                    out_arg,
                    self.tickets,
                    tokens,
                    tokens.stride(0),
                    noise,
                    *noise_strides,
                    num_reqs,
                    self.vocab,
                    self.nt,
                    self.pnb,
                    STEP=step,
                    RANK=self.rank,
                    VT=self.vt,
                    RB=rb,
                    USE_FP64=self.use_fp64,
                    SALT=_DRAFT_NOISE_SALT,
                    NOISE=use_noise,
                    REV=self.rev and step % 2 == 1,
                    NP_POW2=self.pnb_pow2,
                    STAGES=self.stages,
                    num_warps=self.warps,
                )
            return
        if vb != self.vb:
            k31_ab.note(f"vb{vb}")
        for step in range(n_spec):
            out_max, out_arg = self.bufs
            _markov_step_kernel[grid](
                self.prev,
                spec.input_buffers.input_ids,
                spec._anchor_idx,
                w1,
                w2,
                base_logits[:, step],
                base_logits.stride(0),
                cache,
                cache.stride(0),
                cache.stride(1),
                spec.draft_logits.row_mapping,
                idx_map,
                idx_map.stride(0),
                sample_pos,
                sample_pos.stride(0),
                spec.temperature,
                spec.seeds,
                out_max,
                out_arg,
                noise,
                *noise_strides,
                num_reqs,
                self.vocab,
                nb,
                STEP=step,
                RANK=self.rank,
                VB=vb,
                VT=VT,
                RB=rb,
                USE_FP64=self.use_fp64,
                SALT=_DRAFT_NOISE_SALT,
                NOISE=use_noise,
                num_warps=4,
                num_stages=2,
            )
            _markov_select_kernel[(num_reqs,)](
                out_max,
                out_arg,
                self.prev,
                tokens,
                tokens.stride(0),
                num_reqs,
                nb,
                STEP=step,
                NB_POW2=nb_pow2,
            )


def why_not(spec, model, num_reqs):
    """Why this draft step takes vLLM's loop, or None when the fused launches
    compute the same sampling."""
    head = model.model.markov_head
    if spec.draft_logits is None:
        return "greedy drafts"
    if spec.draft_watermarker is not None:
        return "a draft watermarker"
    if spec._d2t_scatter_index is not None:
        return "a reduced draft vocabulary"
    if spec.use_confidence_head:
        return "the confidence head"
    if spec.acceptance_estimator is not None:
        return "the acceptance estimator"
    if hasattr(model, "apply_output_logit_transform"):
        return "an output logit transform"
    lp = model.logits_processor
    if lp.scale != 1.0 or lp.soft_cap is not None:
        return "scaled logits"
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return "Markov weights not bf16"
    rank = w1.shape[1]
    if w2.shape[1] != rank or rank % 16 or rank & (rank - 1) or rank > 512:
        return f"Markov rank {rank}"
    if not (w1.is_contiguous() and w2.is_contiguous()):
        return "Markov weight layout"
    if head.markov_w2.quant_method.__class__.__name__ != "UnquantizedEmbeddingMethod":
        return "a quantized Markov head"
    if num_reqs < 1:
        return "no requests"
    return None


_FUSED: dict = {}


def sample_sequential(spec, model, num_reqs: int, head_hidden: torch.Tensor) -> bool:
    """`DSparkSpeculator._sample_sequential` with the fused launches. Returns
    False, having done nothing, when this step takes vLLM's loop."""
    why = why_not(spec, model, num_reqs)
    if why is not None:
        logger.info_once("DSpark fused Markov sampling off: %s", why)
        return False
    n_spec = spec.num_speculative_steps
    num_sample = num_reqs * n_spec
    head = model.model.markov_head
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    sharded = _sharded(spec, model, w2, head_hidden.device)
    if sharded is not None and sharded.serves(spec, num_reqs, n_spec):
        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
        local = sharded.local_logits(model, sample_hidden)
        if local.shape[-1] == sharded.vs:
            steps = sharded.steps
            # K31_MK1_RT=0 (runtime, read per draft call: per bench case / capture)
            # keeps the launch path although the one-launch steps are built.
            if (
                steps is not None
                and os.environ.get("K31_MK1_RT", "1") != "0"
                and steps.serves(num_reqs, n_spec, local)
            ):
                steps.run(spec, num_reqs, local, w1, w2)
                return True
            noise = sharded.fork_noise(spec, num_reqs, n_spec)
            if noise is not None:
                sharded.join()
            sharded.run(spec, num_reqs, local, w1, w2, noise)
            return True
        sharded.disable(f"lm_head shard width {local.shape[-1]}")
    if envs.K31_DRF_NODE_MARKOV:
        from .node_markov import sample

        if sample(spec, num_reqs, head_hidden, w1, w2):
            return True
    fused = _fused(spec, w1, w2, head_hidden.device)
    noise = None
    if fused.noise_rows(num_reqs, n_spec):
        noise = fused.fork_noise(spec, num_reqs, n_spec)
    sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
    base_logits = model.compute_draft_logits(sample_hidden)
    if noise is not None:
        fused.join()
    cache = spec.draft_logits.values
    vocab = base_logits.shape[-1]
    if (
        base_logits.dtype not in (torch.bfloat16, torch.float32)
        or base_logits.dtype != cache.dtype
        or base_logits.stride(-1) != 1
        or w2.shape[0] != vocab
        or cache.shape[-1] < vocab
    ):
        logger.info_once(
            "DSpark fused Markov sampling off: %s base logits, %s cache",
            base_logits.dtype,
            cache.dtype,
        )
        return _loop_rest(spec, model, num_reqs, base_logits)
    fused.run(spec, num_reqs, base_logits.view(num_reqs, n_spec, vocab), w1, w2, noise)
    return True


def _fused(spec, w1, w2, device):
    """The speculator's FusedMarkov (markov_w2's vocabulary; `sample_sequential`
    checks it against the base logits')."""
    vocab, rank = w2.shape[0], w1.shape[1]
    key = (device, vocab, rank, bool(spec.use_fp64_gumbel))
    fused = _FUSED.get(key)
    if fused is None or fused.max_rows < spec.max_num_reqs:
        fused = FusedMarkov(vocab, rank, spec.max_num_reqs, device, key[-1])
        _FUSED[key] = fused
        logger.info_once(
            "DSpark fused Markov sampling: vocabulary %d, rank %d, %d programs",
            vocab,
            rank,
            fused.nb,
        )
    return fused


def _loop_rest(spec, model, num_reqs, base_logits) -> bool:
    """The loop of vLLM from its base logits on (base logits computed once)."""
    n_spec = spec.num_speculative_steps
    num_sample = num_reqs * n_spec
    base_logits = base_logits.view(num_reqs, n_spec, -1)
    idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
    sample_pos = spec.sample_pos[:num_sample].view(num_reqs, n_spec)
    prev = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
    for i in range(n_spec):
        bias = model.markov_bias(model.markov_embed(prev))
        draft = spec._sample_logits(
            base_logits[:, i] + bias, idx_map[:, i], sample_pos[:, i], i
        )
        spec.draft_tokens[:num_reqs, i] = draft
        prev = draft
    return True


# --------------------------------------------------------------------------------
# Vocabulary-sharded steps (TP ranks)
# --------------------------------------------------------------------------------
@triton.jit
def _markov_noise_shard_kernel(
    noise_ptr,  # [rows_cap, k, V / TP] FP32: this rank's vocabulary range
    noise_stride0,
    noise_stride1,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    seeds_ptr,
    vocab,  # the range's length
    voff,  # the range's first token id
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    SALT: tl.constexpr,
):
    # ``_markov_noise_kernel`` over [voff, voff + vocab): hashed with the global id.
    v = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    flat = tl.program_id(1)
    row = (flat // K).to(tl.int64)
    step = flat % K
    req = tl.load(idx_map_ptr + row * idx_stride + step).to(tl.int64)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=req >= 0, other=0), step)
    pos = tl.load(pos_ptr + row * pos_stride + step) - 1
    pos = pos.to(tl.int64) + SALT
    arg = _gumbel_log_arg32(seed, pos, v + voff)
    tl.store(
        noise_ptr + row * noise_stride0 + step * noise_stride1 + v, arg, mask=v < vocab
    )


@triton.jit
def _publish_markov_tile(mc, logits, req, base_col, STEP: tl.constexpr, K: tl.constexpr):
    # One 16-byte vector per lane from the rounded 16 x 64 BF16 tile. Clean
    # the same (+0, -0) pair as Publish, never changing the selection logits.
    bits = logits.to(tl.uint16, bitcast=True)
    lo, hi = tl.split(tl.reshape(bits, (16, 32, 2)))
    words = lo.to(tl.uint32) | (hi.to(tl.uint32) << 16)
    words = tl.where(words == 0x80000000, 0, words).to(tl.uint32)
    even, odd = tl.split(tl.reshape(words, (16, 16, 2)))
    a, c = tl.split(tl.reshape(even, (16, 8, 2)))
    b, d = tl.split(tl.reshape(odd, (16, 8, 2)))
    lane = tl.arange(0, 128)
    offset = (lane % 8) * 8 + base_col
    row = tl.broadcast_to(tl.reshape(req, (16, 1)), (16, 8))
    slots = tl.reshape(row, (128,))
    live = slots >= 0
    start = (tl.where(live, slots, 0) * K + STEP) * 163840
    addr = mc + (start + offset) * 2
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.s32 p, $6, 0; "
        "@p multimem.st.relaxed.sys.global.v4.f32 [$1], {$2, $3, $4, $5}; "
        "mov.u32 $0, 0; }",
        constraints="=r,l,f,f,f,f,r",
        args=[
            addr,
            tl.reshape(a, (128,)).to(tl.float32, bitcast=True),
            tl.reshape(b, (128,)).to(tl.float32, bitcast=True),
            tl.reshape(c, (128,)).to(tl.float32, bitcast=True),
            tl.reshape(d, (128,)).to(tl.float32, bitcast=True),
            live.to(tl.int32),
        ],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _markov_shard_step_kernel(
    prev_tok_ptr,
    input_ids_ptr,
    anchor_idx_ptr,
    w1_ptr,  # markov_w1 [V1, RANK]
    w2_ptr,  # this rank's markov_w2 rows [V / TP, RANK]
    base_ptr,  # this step's local base logits of row r at r * base_stride + v
    base_stride,
    out_ptr,  # local final logits, or the symmetric cache multicast address
    out_stride0,
    out_stride1,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    temp_ptr,
    seeds_ptr,
    out_max_ptr,
    out_arg_ptr,
    noise_ptr,  # [rows_cap, k, V / TP] FP32 (``_markov_noise_shard_kernel``)
    noise_stride0,
    noise_stride1,
    num_rows,
    vocab,  # the range's length
    NB,
    voff,  # the range's first token id
    STEP: tl.constexpr,
    RANK: tl.constexpr,
    VB: tl.constexpr,
    VT: tl.constexpr,
    RB: tl.constexpr,
    SALT: tl.constexpr,
    NOISE: tl.constexpr,
    DIRECT: tl.constexpr,
    CACHE_K: tl.constexpr,
):
    # The local logits and Gumbel keys have the same rounding and token
    # order with either cache store. The maxima carry global token ids.
    pid = tl.program_id(1)
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    rmask = rows < num_rows
    rows64 = rows.to(tl.int64)
    if STEP == 0:
        anchor = tl.load(anchor_idx_ptr + rows, mask=rmask, other=0)
        prev = tl.load(input_ids_ptr + anchor, mask=rmask, other=0).to(tl.int64)
    else:
        prev = tl.load(prev_tok_ptr + rows64, mask=rmask, other=0)
    k = tl.arange(0, RANK)
    emb = tl.load(
        w1_ptr + prev[:, None] * RANK + k[None, :], mask=rmask[:, None], other=0.0
    )
    req = tl.load(idx_map_ptr + rows64 * idx_stride + STEP, mask=rmask, other=-1)
    req = req.to(tl.int64)
    valid = req >= 0
    temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), STEP)
    pos = tl.load(pos_ptr + rows64 * pos_stride + STEP, mask=rmask, other=1) - 1
    pos = pos.to(tl.int64) + SALT

    best_val = tl.full([RB], float("-inf"), tl.float32)
    best_idx = tl.zeros([RB], tl.int64)
    v0 = pid * VB
    for t in range(0, VB, VT):
        v = v0 + t + tl.arange(0, VT)
        vmask = v < vocab
        w = tl.load(
            w2_ptr + v[:, None].to(tl.int64) * RANK + k[None, :],
            mask=vmask[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        acc = tl.dot(emb, tl.trans(w))
        bmask = rmask[:, None] & vmask[None, :]
        base = tl.load(
            base_ptr + rows64[:, None] * base_stride + v[None, :],
            mask=bmask,
            other=0.0,
            eviction_policy="evict_first",
        )
        dt = base.dtype
        logits = _add_rn(base.to(tl.float32), acc.to(dt).to(tl.float32)).to(dt)
        if DIRECT:
            tl.static_assert(RB == 16 and VB == 64 and VT == 64)
            _publish_markov_tile(out_ptr, logits, req, voff + v0 + t, STEP, CACHE_K)
        else:
            tl.store(
                out_ptr
                + rows64[:, None] * out_stride0
                + STEP * out_stride1
                + v[None, :],
                logits,
                mask=bmask,
            )
        if NOISE:
            noisy = temp[:, None] != 0.0
            arg = tl.load(
                noise_ptr
                + rows64[:, None] * noise_stride0
                + STEP * noise_stride1
                + v[None, :],
                mask=bmask & noisy,
                other=1.0,
            )
            lf = logits.to(tl.float32)
            lf = tl.where(noisy, lf / temp[:, None], lf)
            x = tl.where(noisy, lf + -tl.log(arg), lf)
        else:
            x = _gumbel_key(
                logits.to(tl.float32),
                temp[:, None],
                seed[:, None],
                pos[:, None],
                (v + voff)[None, :],
                False,
            )
        x = tl.where(vmask[None, :], x, float("-inf"))
        bv, bi = tl.max(
            x, axis=1, return_indices=True, return_indices_tie_break_left=True
        )
        take = bv > best_val
        best_val = tl.where(take, bv, best_val)
        best_idx = tl.where(take, (voff + v0 + t + bi).to(tl.int64), best_idx)
    tl.store(out_max_ptr + rows64 * NB + pid, best_val, mask=rmask)
    tl.store(out_arg_ptr + rows64 * NB + pid, best_idx, mask=rmask)


@triton.jit
def _markov_vote_kernel(
    max_ptr, arg_ptr, box, mc, rank, prev, tokens, stride,
    STEP: tl.constexpr,
):
    # One warp per row, only for direct TP8 publication. Keep the two
    # alternating vote mailboxes and the final cache barrier.
    r = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, 512)
    m = tl.load(max_ptr + r * 320 + j, mask=j < 320, other=float("-inf"))
    best = tl.argmax(m, axis=0, tie_break_left=True)
    key = tl.load(max_ptr + r * 320 + best).to(tl.int32, bitcast=True)
    tok = tl.load(arg_ptr + r * 320 + best).to(tl.int32)
    # Match the stock Lamport gather's signed-zero cleaning.
    key = tl.where(key == -2147483648, 0, key)
    lane = tl.arange(0, 32)
    addr = mc + (r * 32 + rank * 4) * 4
    dep = tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.eq.s32 p, $4, 0; "
        "@p multimem.st.relaxed.sys.global.v4.f32 [$1], {$2, $3, $5, $5}; "
        "mov.u32 $0, 0; }",
        constraints="=r,l,f,f,r,f",
        args=[addr, key.to(tl.float32, bitcast=True), tok.to(tl.float32, bitcast=True),
              lane, tl.full((32,), 0.0, tl.float32)],
        dtype=tl.int32, is_pure=False, pack=1,
    )
    # Consume all four words from every rank before resetting any word.
    src = box + r * 32 + lane
    vals = tl.load(src + dep, volatile=True)
    while tl.max((vals == -2147483648).to(tl.int32), axis=0) != 0:
        vals = tl.load(src, volatile=True)
    even, odd = tl.split(tl.reshape(vals, (16, 2)))
    keys, _ = tl.split(tl.reshape(even, (8, 2)))
    ids, _ = tl.split(tl.reshape(odd, (8, 2)))
    winner = tl.argmax(keys.to(tl.float32, bitcast=True), axis=0, tie_break_left=True)
    selected = tl.max(tl.where(tl.arange(0, 8) == winner, ids, -1), axis=0)
    tl.store(prev + r, selected.to(tl.int64))
    tl.store(tokens + r * stride + STEP, selected.to(tl.int64))
    tl.store(src, -2147483648)


@triton.jit
def _markov_local_select_kernel(
    max_ptr, arg_ptr, packed_ptr, NB, NB_POW2: tl.constexpr
):
    # Row r's first largest per-program maximum on this rank -> (key bits, token).
    r = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, NB_POW2)
    m = tl.load(max_ptr + r * NB + j, mask=j < NB, other=float("-inf"))
    best = tl.argmax(m, axis=0, tie_break_left=True)
    key = tl.load(max_ptr + r * NB + best)
    tok = tl.load(arg_ptr + r * NB + best)
    tl.store(packed_ptr + r * 4, key.to(tl.int32, bitcast=True))
    tl.store(packed_ptr + r * 4 + 1, tok.to(tl.int32))


@triton.jit
def _markov_global_select_kernel(
    gathered_ptr,  # [rows, TP * 4] int32: every rank's (key bits, token, 0, 0)
    gathered_stride,
    prev_tok_ptr,
    tokens_ptr,
    tokens_stride,
    W: tl.constexpr,
    W_POW2: tl.constexpr,
    STEP: tl.constexpr,
):
    # The first largest key over the ranks (rank order is token order): the step's
    # token, as the stock select's first of the largest per-program maxima.
    r = tl.program_id(0).to(tl.int64)
    w = tl.arange(0, W_POW2)
    bits = tl.load(gathered_ptr + r * gathered_stride + w * 4, mask=w < W, other=0)
    m = bits.to(tl.float32, bitcast=True)
    m = tl.where(w < W, m, float("-inf"))
    best = tl.argmax(m, axis=0, tie_break_left=True)
    tok = tl.load(gathered_ptr + r * gathered_stride + best * 4 + 1).to(tl.int64)
    tl.store(prev_tok_ptr + r, tok)
    tl.store(tokens_ptr + r * tokens_stride + STEP, tok)


@triton.jit
def _markov_cache_scatter_kernel(
    src_ptr,  # [rows * k, V] gathered final logits
    src_stride,
    cache_ptr,
    cache_stride0,
    cache_stride1,
    row_map_ptr,
    idx_map_ptr,
    idx_stride,
    vocab,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # The stock step kernel's cache store, from the gathered logits: row (r, step)
    # into the request's cache row, nothing for a row without one.
    flat = tl.program_id(0)
    r = (flat // K).to(tl.int64)
    step = flat % K
    req = tl.load(idx_map_ptr + r * idx_stride + step).to(tl.int64)
    crow = draft_logits_row(req, row_map_ptr)
    ok = (req >= 0) & (crow >= 0)
    v = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = (v < vocab) & ok
    x = tl.load(src_ptr + flat.to(tl.int64) * src_stride + v, mask=m)
    tl.store(cache_ptr + crow * cache_stride0 + step * cache_stride1 + v, x, mask=m)


def _gather_final(comm, final):
    """[M, V / TP] -> [M, V]: the mailbox gather, or vLLM's TP all-gather above its
    rows (`ShardedMarkov.rows_cap` > ROWS_CAP)."""
    full = comm.gather_logits(final)
    if full is None:
        from vllm.distributed import get_tp_group

        full = get_tp_group().all_gather(final, dim=-1)
    return full


SCATTER_BLOCK = 2048
SHARD_VB = 64


class ShardedMarkov:
    """The vocabulary-sharded fused Markov steps of one speculator over the
    drafter's TP mailboxes (`comm.DrafterComm`). Built eagerly (collective: two
    small Lamport mailboxes) at the first draft outside a graph capture."""

    def __init__(self, comm, vocab, max_rows, device):
        from .comm import PAIR_SENT, ROWS_CAP, LamportRows, compile_gather

        self.comm, self.tp, self.rank = comm, comm.tp, comm.rank
        self.vocab, self.vs = vocab, vocab // comm.tp
        self.voff = self.rank * self.vs
        # More, smaller programs over the 1 / TP range (64 entries each: the launch
        # sweep's fastest; the per-entry math and the first-max order do not change).
        self.vb = SHARD_VB
        self.nb = triton.cdiv(self.vs, self.vb)
        self.nb_pow2 = triton.next_power_of_2(self.nb)
        # Requests per call (the per-request scratch) and sampled rows (R * k: the
        # logits gather's mailbox rows).
        self.max_rows = min(max_rows, ROWS_CAP)
        # VLLM_KIMI_K3_MARKOV_SHARD_ROWS: serve up to that many sampled rows; above
        # ROWS_CAP the final logits gather takes vLLM's TP all-gather (same [M, V]
        # layout). Default 256 in the hybrid decode (VLLM_KIMI_K3_HYBRID_EP_MOE), 320
        # (every request of a call at k = 5) in the low-latency decode
        # (VLLM_KIMI_K3_LOW_LATENCY_DECODE), else ROWS_CAP.
        import vllm.envs as envs

        rows = envs.VLLM_KIMI_K3_MARKOV_SHARD_ROWS
        if rows is None:
            rows = 0
            if envs.VLLM_KIMI_K3_HYBRID_EP_MOE:
                rows = 256
            elif envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE:
                rows = 320
        self.rows_cap = max(ROWS_CAP, rows)
        self.calls = 0
        self.off = False
        self.device = device
        rows = self.max_rows
        self.out_max = torch.empty(rows, self.nb, dtype=torch.float32, device=device)
        self.out_arg = torch.empty(rows, self.nb, dtype=torch.int64, device=device)
        self.prev = torch.zeros(rows, dtype=torch.int64, device=device)
        self.packed = torch.zeros(rows, 4, dtype=torch.int32, device=device)
        self.gathered = torch.empty(rows, 4 * self.tp, dtype=torch.int32, device=device)
        self.boxes = [
            LamportRows(comm.group, device, (ROWS_CAP, 4 * self.tp), PAIR_SENT)
            for _ in range(2)
        ]
        self.exchange = compile_gather(
            self.tp, 4, ROWS_CAP, PAIR_SENT, True, True, device
        )
        self.noise = None
        self.stream = None
        self.steps = None  # ShardedMarkovSteps (K31_MK1), built by `_sharded`
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=comm.group)

    def serves(self, spec, num_reqs, n_spec):
        if self.off:
            return False
        rows = num_reqs * n_spec
        cache = spec.draft_logits.values
        return (
            1 <= num_reqs <= self.max_rows
            and rows <= self.rows_cap
            and cache.dtype == torch.bfloat16
            and cache.shape[-1] >= self.vocab
        )

    def fork_noise(self, spec, num_reqs, n_spec):
        """This rank's range of the step noise on a side stream (`fork_noise`),
        or None when the steps hash it (more than `NOISE_ROWS` sampled rows)."""
        if not 1 <= num_reqs * n_spec <= NOISE_ROWS:
            return None
        if self.noise is None:
            self.noise = torch.empty(
                NOISE_ROWS * self.vs, dtype=torch.float32, device=self.device
            )
            self.stream = torch.cuda.Stream(device=self.device)
        assert self.stream is not None
        main = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(main)
        noise = self.noise[: num_reqs * n_spec * self.vs].view(
            num_reqs, n_spec, self.vs
        )
        idx_map = spec.sample_idx_mapping[: num_reqs * n_spec].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[: num_reqs * n_spec].view(num_reqs, n_spec)
        with torch.cuda.stream(self.stream):
            grid = (triton.cdiv(self.vs, NOISE_BLOCK), num_reqs * n_spec)
            _markov_noise_shard_kernel[grid](
                noise,
                noise.stride(0),
                noise.stride(1),
                idx_map,
                idx_map.stride(0),
                sample_pos,
                sample_pos.stride(0),
                spec.seeds,
                self.vs,
                self.voff,
                K=n_spec,
                BLOCK=NOISE_BLOCK,
                SALT=_DRAFT_NOISE_SALT,
                num_warps=4,
            )
        return noise

    def join(self):
        torch.cuda.current_stream(self.device).wait_stream(self.stream)

    def local_logits(self, model, hidden):
        """The lm_head shard's base logits [M, V / TP] (`draft_logits` without its
        vocabulary gather)."""
        cached = getattr(model, "_draft_lm_head_gemm", None)
        gemm = cached[1] if cached is not None else None
        x = hidden.contiguous()
        if gemm is not None:
            out = torch.empty(x.shape[0], gemm.n, dtype=x.dtype, device=x.device)
            gemm.run(x, out)
            return out
        return model.logits_processor._apply_head(model.lm_head, x, None)

    def disable(self, reason):
        logger.info_once("DSpark Markov sampling stays replicated: %s", reason)
        self.off = True

    def run(self, spec, num_reqs, local, w1, w2, noise):
        n_spec = local.shape[0] // num_reqs
        vs = self.vs
        self.calls += 1
        base = local.view(num_reqs, n_spec, vs)
        if noise is None:
            noise_t, ns = self.prev, (0, 0)
        else:
            noise_t, ns = noise, (noise.stride(0), noise.stride(1))
        w2s = w2[self.voff : self.voff + vs]
        idx_map = spec.sample_idx_mapping[: num_reqs * n_spec].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[: num_reqs * n_spec].view(num_reqs, n_spec)
        tokens = spec.draft_tokens
        grid = (triton.cdiv(num_reqs, RB), self.nb)
        packed = self.packed[:num_reqs]
        gathered = self.gathered[:num_reqs]
        # The standalone writer is separate so a dense B2 cache gather
        # retains its original eligibility. B1–4 never use this writer.
        publisher = getattr(spec, "_markov_publisher", None)
        if publisher is None and n_spec == 5 and 5 <= num_reqs <= 9:
            publisher = getattr(spec, "_standalone_markov_writer", None)
        direct = (
            (
                (n_spec == 7 and 2 <= num_reqs <= 32)
                or (n_spec == 5 and 3 <= num_reqs <= 64)
            )
            and publisher is not None
            and publisher.mc != 0
            and publisher.rank == self.rank
            and self.tp == 8
            and n_spec == publisher.k
            and (noise is None) == (num_reqs * n_spec > NOISE_ROWS)
            and self.vocab == 163840
            and vs == 20480
            and self.vb == VT == 64
            and RB == 16
            and w2.shape == (163840, 512)
            and spec.draft_logits.values is publisher.values
            and spec.draft_logits.row_mapping is None
            and local.dtype == torch.bfloat16
            and local.is_contiguous()
            and idx_map.dtype == torch.int64
            and idx_map.is_contiguous()
            and num_reqs not in getattr(getattr(publisher, "owner", None), "widths", ())
            and (
                num_reqs in publisher.widths
                or (
                    self.comm.logits is not None
                    and self.comm.vocab_shard == vs
                    and len(local) <= self.comm.logits_cap
                    and (len(local) <= 64 or len(local) in self.comm.extra_logits_rows)
                )
            )
        )
        from ..cutedsl.common import watchdog as wd

        fuse_vote = (
            direct
            and (
                publisher is getattr(spec, "_markov_publisher", None)
                or (
                    n_spec == 5
                    and 5 <= num_reqs <= 9
                    and publisher is getattr(spec, "_standalone_markov_writer", None)
                )
            )
            and self.nb == 320
            and self.nb_pow2 == 512
            and not wd.ENABLED
        )
        if direct:
            # Finish all previous cache reads before any rank starts writing.
            # Each step owns a different cache slice, each rank a disjoint
            # vocabulary range. The per-step votes use separate mailboxes.
            output, stride0, stride1 = publisher.mc, 0, 0
            publisher.sync.barrier(channel=0)
        else:
            final = torch.empty_like(local)
            output = final.view(num_reqs, n_spec, vs)
            stride0, stride1 = output.stride(0), output.stride(1)
        for step in range(n_spec):
            _markov_shard_step_kernel[grid](
                self.prev,
                spec.input_buffers.input_ids,
                spec._anchor_idx,
                w1,
                w2s,
                base[:, step],
                base.stride(0),
                output,
                stride0,
                stride1,
                idx_map,
                idx_map.stride(0),
                sample_pos,
                sample_pos.stride(0),
                spec.temperature,
                spec.seeds,
                self.out_max,
                self.out_arg,
                noise_t,
                *ns,
                num_reqs,
                vs,
                self.nb,
                self.voff,
                STEP=step,
                RANK=w2.shape[1],
                VB=self.vb,
                VT=VT,
                RB=RB,
                SALT=_DRAFT_NOISE_SALT,
                NOISE=noise is not None,
                DIRECT=direct,
                CACHE_K=n_spec if direct else 0,
                num_warps=4,
                num_stages=2,
            )
            if fuse_vote:
                box, mc = self.boxes[step % 2].view()
                _markov_vote_kernel[(num_reqs,)](
                    self.out_max, self.out_arg, box, mc, self.rank,
                    self.prev, tokens, tokens.stride(0), STEP=step, num_warps=1,
                )
                continue
            _markov_local_select_kernel[(num_reqs,)](
                self.out_max, self.out_arg, packed, self.nb, NB_POW2=self.nb_pow2
            )
            box, mc = self.boxes[step % 2].view()
            self.exchange(packed, gathered, box, mc, self.rank, 1)
            _markov_global_select_kernel[(num_reqs,)](
                gathered,
                gathered.stride(0),
                self.prev,
                tokens,
                tokens.stride(0),
                W=self.tp,
                W_POW2=triton.next_power_of_2(self.tp),
                STEP=step,
            )
        if direct:
            # All TP ranks must observe the full cache before verification.
            publisher.sync.barrier(channel=0)
            return
        if (
            publisher is not None
            and num_reqs in publisher.widths
            and n_spec == publisher.k
            and spec.draft_logits.values is publisher.values
            and spec.draft_logits.row_mapping is None
        ):
            publisher.publish(final, idx_map, 1)
            return
        full = _gather_final(self.comm, final)
        cache = spec.draft_logits.values
        _markov_cache_scatter_kernel[
            (num_reqs * n_spec, triton.cdiv(self.vocab, SCATTER_BLOCK))
        ](
            full,
            full.stride(0),
            cache,
            cache.stride(0),
            cache.stride(1),
            spec.draft_logits.row_mapping,
            idx_map,
            idx_map.stride(0),
            self.vocab,
            K=n_spec,
            BLOCK=SCATTER_BLOCK,
            num_warps=4,
        )


_SHARDED: dict = {}


def _small_dcp8(spec, w2):
    """The GB300 k5 draft shape whose 320 cooperative CTAs fit with eight rows."""
    from ... import nvfp4_view

    config = getattr(spec, "vllm_config", None)
    if config is None or spec.num_speculative_steps != 5 or w2.shape != (163840, 512):
        return False
    # DFlashSpeculator replaces parallel_config with the draft layout. The
    # sliding-window DSpark draft uses DCP1 even when the target uses DCP8.
    pc = getattr(config.speculative_config, "target_parallel_config", None)
    return (
        pc is not None
        and pc.tensor_parallel_size == pc.decode_context_parallel_size == 8
        and pc.pipeline_parallel_size == pc.data_parallel_size == 1
        and not pc.enable_expert_parallel
        and not nvfp4_view.enabled(config.model_config.hf_config)
        and not any(
            os.environ.get(key)
            for key in (STEPS_WARPS_ENV, STEPS_VT_ENV, STEPS_CTAS_ENV, STEPS_MODE_ENV)
        )
    )


def _sharded(spec, model, w2, device):
    """The speculator's ShardedMarkov, or None when the sampling stays replicated:
    no drafter mailboxes (TP 1, no multicast), a head other than the plain BF16
    vocab-parallel one, a padded or uneven vocabulary, FP64 Gumbel keys, or a first
    use under a graph capture (the mailboxes are built eagerly)."""
    import os

    if os.environ.get("VLLM_K3_SHARDED_MARKOV", "1") == "0":
        return None
    comm = getattr(model, "_drafter_comm", None)
    if comm is None:
        logger.info_once(
            "DSpark Markov sampling stays replicated: no drafter mailboxes"
        )
        return None
    vocab = w2.shape[0]
    lp, head = model.logits_processor, model.lm_head
    checks = (
        ("no drafter mailboxes", comm is None),
        ("no logits mailbox", comm is not None and comm.logits is None),
        ("TP 1", comm is not None and comm.tp <= 1),
        ("FP64 Gumbel keys", bool(spec.use_fp64_gumbel)),
        ("uneven vocabulary", comm is not None and vocab % comm.tp != 0),
        ("vocab shard", comm is not None and vocab // comm.tp != comm.vocab_shard),
        ("padded vocabulary", lp.org_vocab_size != vocab),
        ("lm_head TP", comm is not None and getattr(head, "tp_size", 1) != comm.tp),
        ("logits as input", bool(lp.logits_as_input)),
        ("head dtype", getattr(lp, "head_dtype", None) not in (None, torch.bfloat16)),
        ("head weight dtype", head.weight.dtype != torch.bfloat16),
    )
    for reason, failed in checks:
        if failed:
            logger.info_once("DSpark Markov sampling stays replicated: %s", reason)
            return None
    cached = getattr(model, "_draft_lm_head_gemm", None)
    if cached is None or cached[0] is not head.weight:
        # draft_logits' choice: DraftGemm for a plain BF16 head, else the head's GEMM.
        from .linears import DraftGemm

        plain = (
            type(head.quant_method).__name__ == "UnquantizedEmbeddingMethod"
            and head.weight.dim() == 2
        )
        model._draft_lm_head_gemm = (
            head.weight,
            DraftGemm(head.weight) if plain else None,
        )
    key = (device, vocab, comm.tp, comm.rank)
    sharded = _SHARDED.get(key)
    if sharded is None:
        if torch.cuda.is_current_stream_capturing():
            logger.info_once(
                "DSpark Markov sampling stays replicated: first use in a capture"
            )
            return None
        sharded = ShardedMarkov(comm, vocab, spec.max_num_reqs, device)
        _SHARDED[key] = sharded
        logger.info_once(
            "DSpark Markov sampling sharded over %d ranks (%d tokens each)",
            comm.tp,
            sharded.vs,
        )
        import vllm.envs as envs

        # Default on at TP16 with VLLM_KIMI_K3_LOW_LATENCY_DECODE.
        # TP32 (TP32-NONLAYER): the same one-launch steps over 32 ranks (W = 32,
        # half the tiles per rank); K31_TP32_MK1=0 keeps TP32 on the launches.
        small = comm.tp == 8 and _small_dcp8(spec, w2)
        tp_ok = (
            small
            or comm.tp == 16
            or (comm.tp == 32 and os.environ.get("K31_TP32_MK1", "1") == "1")
        )
        on = envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE and tp_ok
        if os.environ.get(STEPS_ENV, "1" if on else "0") == "1":
            # Collective: every rank builds it here, at the same first draft.
            head_w1 = model.model.markov_head.markov_w1.weight
            sharded.steps = ShardedMarkovSteps.build(
                sharded, spec, spec.num_speculative_steps, head_w1, w2, small=small
            )
    return sharded


# --------------------------------------------------------------------------------
# Vocabulary-sharded steps, all draft steps in one launch (K31_MK1=1)
# --------------------------------------------------------------------------------
STEPS_ENV = "K31_MK1"
STEPS_CTAS_ENV = "K31_MK1_CTAS"  # CTA count override (tuning), 0 = default
# Variant (tests): default one tile per CTA only; "any" also fewer CTAs (each over
# several tiles).
STEPS_MODE_ENV = "K31_MK1_MODE"
STEPS_VT_ENV = "K31_MK1_VT"  # vocabulary entries per tile (tuning), default VT
STEPS_WARPS_ENV = "K31_MK1_WARPS"  # warps per CTA (tuning), default 4
# Requests the one-launch steps serve (more take ShardedMarkov's launches).
STEPS_RMAX = 4
# A rank's best (key, token) of a row as one ordered word: the key's order bits
# (32) above the inverted token id (18): the integer maximum is the largest key and,
# among equal keys, the smallest token, as the stock first-max argmax. A mailbox
# word carries the call's tag above them (bits 50-62, so the word stays positive).
_TOKEN_BITS = tl.constexpr(18)
_TAG_SHIFT = tl.constexpr(50)
_TAG_MOD = tl.constexpr(8191)


@triton.jit
def _store_sys_b64(addr, value, ok):
    # A relaxed system-scope 64-bit store to `addr` where `ok` (peer mailboxes).
    return tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.s32 p, $3, 0; "
        "@p st.relaxed.sys.global.b64 [$1], $2; mov.b64 $0, $2; }",
        "=l,l,l,r",
        [addr, value, ok],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _launch_dependents():
    # griddepcontrol.launch_dependents (a no-op for a dependent without PDL).
    tl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; // $0",
        "=r",
        [],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


# Every integer but the request count and the rank is fixed for a speculator, so
# the launched kernel is the one compiled (and checked) at build: specialized on
# them (measured faster in A/B: graph replay of the 16-rank K=7 call).
@triton.jit(do_not_specialize=["num_rows", "rank"])
def _markov_shard_steps_kernel(
    input_ids_ptr,
    anchor_idx_ptr,
    w1_ptr,  # markov_w1 [V1, RANK]
    w2_ptr,  # this rank's markov_w2 rows [V / TP, RANK]
    base_ptr,  # local base logits of (row, step) at row * s0 + step * s1 + v
    base_stride0,
    base_stride1,
    out_ptr,  # local final logits [rows, k, V / TP]
    out_stride0,
    out_stride1,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    temp_ptr,
    seeds_ptr,
    noise_ptr,  # [RMAX, K, V / TP] FP32 scratch
    words_ptr,  # [2, K, RMAX, ctas] int64: every program's tagged best word
    count_ptr,  # [K] int64 arrivals per step (only grows)
    box_ptr,  # this rank's mailbox [2, K, RMAX, W] int64
    peers_ptr,  # [W] int64: every rank's mailbox address
    tokens_ptr,
    tokens_stride,
    num_rows,
    vocab,  # the range's length
    voff,  # the range's first token id
    num_tiles,
    rank,
    ctas,
    K: tl.constexpr,
    W: tl.constexpr,
    W_POW2: tl.constexpr,
    RANK: tl.constexpr,
    VT: tl.constexpr,
    RB: tl.constexpr,
    RMAX: tl.constexpr,
    SALT: tl.constexpr,
    CTAS_POW2: tl.constexpr,
    RK_POW2: tl.constexpr,  # a power of two >= RMAX * K
    SMALL_TP8: tl.constexpr,
    ROW_OWNERS: tl.constexpr,
    HOIST: tl.constexpr,  # one tile per program, its markov_w2 tile loaded once
    FIXED_B2: tl.constexpr = False,
):
    # The K steps of `ShardedMarkov.run` in one grid of `ctas` programs, each owning
    # the VT-entry tiles pid, pid + ctas, ... of the rank's range. Per step and tile:
    # ``_markov_shard_step_kernel``'s bias, add, rounding, cache-bound logits and key
    # (FP32 keys, the noise up to its last log read back as with
    # ``_markov_noise_shard_kernel``); the program's first-max over its tiles as an
    # ordered word (key order bits, inverted token), tagged with the call. The step's
    # token is the largest word over the ranks (`_markov_global_select_kernel`'s
    # first largest key): each designated owner (fixed or elected by arrival)
    # takes the largest of the rank's words and stores it into this rank's slot of
    # every rank's mailbox; every program polls the W slots. The waits (the words
    # of this rank's programs, the mailbox) are on programs of the same grid on
    # every rank, all resident (cooperative launch, checked when built): other
    # kernels can delay them but not block them.
    if FIXED_B2:
        tl.static_assert(SMALL_TP8)
        tl.static_assert(HOIST)
        tl.static_assert(ROW_OWNERS)
        tl.static_assert(RMAX == 4)
        tl.static_assert(K == 5)
        tl.static_assert(W == 8)
    pid = tl.program_id(0)
    if not FIXED_B2:
        # The call: every program adds 1 to the step-0 counter per call and this one
        # has not yet, so it reads [call * ctas, call * ctas + ctas - 1].
        call = tl.load(count_ptr, volatile=True) // ctas
        tag = call % _TAG_MOD + 1
        par = call % 2
    rows = tl.arange(0, RB)
    rmask = rows < num_rows
    rows64 = rows.to(tl.int64)
    k = tl.arange(0, RANK)
    r4 = tl.arange(0, RMAX)
    j = tl.arange(0, W_POW2)
    g = tl.arange(0, CTAS_POW2)
    slot_mask = (r4[:, None] < num_rows) & (j[None, :] < W)
    if not FIXED_B2:
        peers = tl.load(peers_ptr + j, mask=j < W, other=0)
        # Step 0's previous token, and (one tile per program) the program's markov_w2
        # tile and step 0's inputs that do not depend on a token: issued first, they
        # load while the noise is checked.
        anchor = tl.load(anchor_idx_ptr + rows, mask=rmask, other=0)
        prev = tl.load(input_ids_ptr + anchor, mask=rmask, other=0).to(tl.int64)
        if HOIST:
            vh = pid * VT + tl.arange(0, VT)
            vhmask = vh < vocab
            hmask = rmask[:, None] & vhmask[None, :]
            wh = tl.load(
                w2_ptr + vh[:, None].to(tl.int64) * RANK + k[None, :],
                mask=vhmask[:, None],
                other=0.0,
            )
            req_n = tl.load(idx_map_ptr + rows64 * idx_stride, mask=rmask, other=-1)
            req_n = req_n.to(tl.int64)
            temp_n = tl.load(temp_ptr + req_n, mask=req_n >= 0, other=0.0).to(
                tl.float32
            )
            base_n = tl.load(
                base_ptr + rows64[:, None] * base_stride0 + vh[None, :],
                mask=hmask,
                other=0.0,
                eviction_policy="evict_first",
            )
    # The noise of the sampled rows (zero temperature: no noise), every step.
    rk = tl.arange(0, RK_POW2)
    rkm = rk < num_rows * K
    rk_req = tl.load(
        idx_map_ptr + (rk // K).to(tl.int64) * idx_stride + rk % K, mask=rkm, other=-1
    ).to(tl.int64)
    rk_temp = tl.load(temp_ptr + rk_req, mask=rkm & (rk_req >= 0), other=0.0)
    if tl.sum(tl.where(rk_temp.to(tl.float32) != 0.0, 1, 0)) > 0:
        if SMALL_TP8:
            # Only when HOIST and num_tiles == ctas, 1 <= num_rows <= 4 and K=5.
            for start in range(0, num_rows * K, 4):
                rs = start + tl.arange(0, 4)
                r = (rs // K).to(tl.int64)
                st = rs % K
                active = rs < num_rows * K
                req = tl.load(
                    idx_map_ptr + r * idx_stride + st, mask=active, other=-1
                ).to(tl.int64)
                valid = active & (req >= 0)
                temp_rs = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
                use = valid & (temp_rs != 0.0)
                seed = spec_step_seed(tl.load(seeds_ptr + req, mask=use, other=0), st)
                pos = tl.load(pos_ptr + r * pos_stride + st, mask=use, other=0) - 1
                pos = pos.to(tl.int64) + SALT
                v = pid * VT + tl.arange(0, VT)
                arg = _gumbel_log_arg32(seed[:, None], pos[:, None], v[None, :] + voff)
                offsets = rs[:, None].to(tl.int64) * vocab + v[None, :]
                tl.store(
                    noise_ptr + offsets, arg, mask=use[:, None] & (v[None, :] < vocab)
                )
        else:
            for rs in range(0, num_rows * K):
                r = rs // K
                st = rs % K
                req = tl.load(idx_map_ptr + r.to(tl.int64) * idx_stride + st).to(
                    tl.int64
                )
                t_rs = tl.load(temp_ptr + req, mask=req >= 0, other=0.0).to(tl.float32)
                if t_rs != 0.0:
                    seed = spec_step_seed(
                        tl.load(seeds_ptr + req, mask=req >= 0, other=0), st
                    )
                    pos = tl.load(pos_ptr + r.to(tl.int64) * pos_stride + st) - 1
                    pos = pos.to(tl.int64) + SALT
                    row = noise_ptr + (r * K + st).to(tl.int64) * vocab
                    for t in range(pid, num_tiles, ctas):
                        v = t * VT + tl.arange(0, VT)
                        arg = _gumbel_log_arg32(seed, pos, v + voff)
                        tl.store(row + v, arg, mask=v < vocab)
        tl.debug_barrier()
    if FIXED_B2:
        # Load the weight tile after noise to avoid spills. Each CTA advances
        # its own generation once per B2 launch, independent of arrival order.
        anchor = tl.load(anchor_idx_ptr + rows, mask=rmask, other=0)
        prev = tl.load(input_ids_ptr + anchor, mask=rmask, other=0).to(tl.int64)
        if HOIST:
            vh = pid * VT + tl.arange(0, VT)
            vhmask = vh < vocab
            hmask = rmask[:, None] & vhmask[None, :]
            wh = tl.load(
                w2_ptr + vh[:, None].to(tl.int64) * RANK + k[None, :],
                mask=vhmask[:, None],
                other=0.0,
            )
            req_n = tl.load(idx_map_ptr + rows64 * idx_stride, mask=rmask, other=-1)
            req_n = req_n.to(tl.int64)
            temp_n = tl.load(temp_ptr + req_n, mask=req_n >= 0, other=0.0).to(
                tl.float32
            )
            base_n = tl.load(
                base_ptr + rows64[:, None] * base_stride0 + vh[None, :],
                mask=hmask,
                other=0.0,
                eviction_policy="evict_first",
            )
        call = tl.load(count_ptr + 8 + pid, volatile=True)
        tag = call % _TAG_MOD + 1
        par = call % 2
        peers = tl.load(peers_ptr + j, mask=j < W, other=0)
    if HOIST:
        arg_n = tl.load(
            noise_ptr + (rows64[:, None] * K) * vocab + vh[None, :],
            mask=hmask & (temp_n[:, None] != 0.0),
            other=1.0,
        )
    for step in range(0, K):
        emb = tl.load(
            w1_ptr + prev[:, None] * RANK + k[None, :], mask=rmask[:, None], other=0.0
        )
        if HOIST:
            temp = temp_n
        else:
            req = tl.load(
                idx_map_ptr + rows64 * idx_stride + step, mask=rmask, other=-1
            )
            req = req.to(tl.int64)
            temp = tl.load(temp_ptr + req, mask=req >= 0, other=0.0).to(tl.float32)
        noisy = temp[:, None] != 0.0
        best_val = tl.full([RB], float("-inf"), tl.float32)
        best_idx = tl.zeros([RB], tl.int64)
        if HOIST:
            acc = tl.dot(emb, tl.trans(wh))
            base = base_n
            dt = base.dtype
            hlogits = _add_rn(base.to(tl.float32), acc.to(dt).to(tl.float32)).to(dt)
            arg = arg_n
            lf = hlogits.to(tl.float32)
            lf = tl.where(noisy, lf / temp[:, None], lf)
            x = tl.where(noisy, lf + -tl.log(arg), lf)
            x = tl.where(vhmask[None, :], x, float("-inf"))
            bv, bi = tl.max(
                x, axis=1, return_indices=True, return_indices_tie_break_left=True
            )
            take = bv > best_val
            best_val = tl.where(take, bv, best_val)
            best_idx = tl.where(take, (voff + pid * VT + bi).to(tl.int64), best_idx)
        else:
            for t in range(pid, num_tiles, ctas):
                v = t * VT + tl.arange(0, VT)
                vmask = v < vocab
                w = tl.load(
                    w2_ptr + v[:, None].to(tl.int64) * RANK + k[None, :],
                    mask=vmask[:, None],
                    other=0.0,
                    eviction_policy="evict_last",
                )
                acc = tl.dot(emb, tl.trans(w))
                bmask = rmask[:, None] & vmask[None, :]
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
                logits = _add_rn(base.to(tl.float32), acc.to(dt).to(tl.float32)).to(dt)
                tl.store(
                    out_ptr
                    + rows64[:, None] * out_stride0
                    + step * out_stride1
                    + v[None, :],
                    logits,
                    mask=bmask,
                )
                arg = tl.load(
                    noise_ptr + (rows64[:, None] * K + step) * vocab + v[None, :],
                    mask=bmask & noisy,
                    other=1.0,
                )
                lf = logits.to(tl.float32)
                lf = tl.where(noisy, lf / temp[:, None], lf)
                x = tl.where(noisy, lf + -tl.log(arg), lf)
                x = tl.where(vmask[None, :], x, float("-inf"))
                bv, bi = tl.max(
                    x, axis=1, return_indices=True, return_indices_tie_break_left=True
                )
                take = bv > best_val
                best_val = tl.where(take, bv, best_val)
                best_idx = tl.where(take, (voff + t * VT + bi).to(tl.int64), best_idx)
        # The ordered word: -0 as +0 (equal keys), then the float order as unsigned.
        bits = best_val.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
        bits = tl.where(bits == 0x80000000, 0, bits)
        order = tl.where(bits >= 0x80000000, 0xFFFFFFFF - bits, bits + 0x80000000)
        packed = (order << _TOKEN_BITS) | ((1 << _TOKEN_BITS) - 1 - best_idx)
        slot = (par * K + step) * RMAX
        for i in tl.static_range(RMAX):
            if i < num_rows:
                word = tl.max(tl.where(rows == i, packed, 0), axis=0)
                # A strong store (the last program polls it), its old value unused.
                tl.atomic_xchg(
                    words_ptr + (slot + i) * ctas + pid,
                    (tag << _TAG_SHIFT) | word,
                    sem="relaxed",
                    scope="gpu",
                )
        if not FIXED_B2:
            old = tl.atomic_add(count_ptr + step, 1, sem="relaxed", scope="gpu")
        if ROW_OWNERS:
            if FIXED_B2:
                # CTAs 0 and 1 independently wait for every tagged local word.
                i = pid
                owns_row = i < num_rows
            else:
                ticket = old % ctas
                i = ticket - (ctas - num_rows)
                owns_row = i >= 0
            if owns_row:
                ws = words_ptr + (slot + i) * ctas + g
                gm = g < ctas
                got = tl.load(ws, mask=gm, other=0, volatile=True)
                miss = tl.sum(tl.where(gm & ((got >> _TAG_SHIFT) != tag), 1, 0))
                while miss > 0:
                    got = tl.load(ws, mask=gm, other=0, volatile=True)
                    miss = tl.sum(tl.where(gm & ((got >> _TAG_SHIFT) != tag), 1, 0))
                # Read again: every word is final now, in every thread's copy.
                got = tl.load(ws, mask=gm, other=0, volatile=True)
                best = tl.max(tl.where(gm, got, 0), axis=0)
                addr = peers[None, :] + ((slot + r4[:, None]) * W + rank) * 8
                data = best + tl.zeros([RMAX, W_POW2], tl.int64)
                _store_sys_b64(
                    addr, data, (slot_mask & (r4[:, None] == i)).to(tl.int32)
                )
        else:
            if old % ctas == ctas - 1:
                # The last CTA waits for tagged stores from this rank
                # and sends each row maximum to all peers.
                best = tl.zeros([RMAX], tl.int64)
                for i in tl.static_range(RMAX):
                    if i < num_rows:
                        ws = words_ptr + (slot + i) * ctas + g
                        gm = g < ctas
                        got = tl.load(ws, mask=gm, other=0, volatile=True)
                        miss = tl.sum(tl.where(gm & ((got >> _TAG_SHIFT) != tag), 1, 0))
                        while miss > 0:
                            got = tl.load(ws, mask=gm, other=0, volatile=True)
                            miss = tl.sum(
                                tl.where(gm & ((got >> _TAG_SHIFT) != tag), 1, 0)
                            )
                        # Read again: every word is final now, in every thread's copy.
                        got = tl.load(ws, mask=gm, other=0, volatile=True)
                        best = tl.where(
                            r4 == i, tl.max(tl.where(gm, got, 0), axis=0), best
                        )
                addr = peers[None, :] + ((slot + r4[:, None]) * W + rank) * 8
                data = best[:, None] + tl.zeros([RMAX, W_POW2], tl.int64)
                _store_sys_b64(addr, data, slot_mask.to(tl.int32))
        if HOIST:
            nxt = step + 1
            more = nxt < K
            req_n = tl.load(
                idx_map_ptr + rows64 * idx_stride + nxt, mask=rmask & more, other=-1
            )
            req_n = req_n.to(tl.int64)
            temp_n = tl.load(temp_ptr + req_n, mask=req_n >= 0, other=0.0)
            temp_n = temp_n.to(tl.float32)
            base_n = tl.load(
                base_ptr
                + rows64[:, None] * base_stride0
                + nxt * base_stride1
                + vh[None, :],
                mask=hmask & more,
                other=0.0,
                eviction_policy="evict_first",
            )
            arg_n = tl.load(
                noise_ptr + (rows64[:, None] * K + nxt) * vocab + vh[None, :],
                mask=hmask & more & (temp_n[:, None] != 0.0),
                other=1.0,
            )
        xs = box_ptr + (slot + r4[:, None]) * W + j[None, :]
        got = tl.load(xs, mask=slot_mask, other=0, volatile=True)
        miss = tl.sum(tl.where(slot_mask & ((got >> _TAG_SHIFT) != tag), 1, 0))
        while miss > 0:
            got = tl.load(xs, mask=slot_mask, other=0, volatile=True)
            miss = tl.sum(tl.where(slot_mask & ((got >> _TAG_SHIFT) != tag), 1, 0))
        # Read again: every slot is final now, in every thread's copy of it.
        got = tl.load(xs, mask=slot_mask, other=0, volatile=True)
        top = tl.max(tl.where(slot_mask, got & ((1 << _TAG_SHIFT) - 1), -1), axis=1)
        tok = (1 << _TOKEN_BITS) - 1 - (top & ((1 << _TOKEN_BITS) - 1))
        if HOIST:
            # The cache-bound logits, off the token's path (read after the grid).
            tl.store(
                out_ptr
                + rows64[:, None] * out_stride0
                + step * out_stride1
                + vh[None, :],
                hlogits,
                mask=hmask,
            )
        tl.store(
            tokens_ptr + r4 * tokens_stride + step,
            tok,
            mask=(r4 < num_rows) & (pid == 0),
        )
        prev = tl.sum(tl.where(rows[:, None] == r4[None, :], tok[None, :], 0), axis=1)
    # The logits gather that follows (launched with PDL) may start: every program
    # of this grid is resident, and it waits for this grid's end to read.
    if FIXED_B2:
        # Entries 0..4 track stock progress. Entries 8..327 are private
        # generations, read only by this CTA on the next B2 invocation.
        tl.debug_barrier()
        tl.store(count_ptr + 8 + pid, call + 1)
        tl.store(count_ptr + pid, (call + 1) * ctas, mask=pid < K)
    _launch_dependents()


def _resident_ctas(kernel, device) -> int:
    """CTAs of the compiled `kernel` the device holds at once (the occupancy API
    times the SM count), 0 when unknown."""
    import ctypes

    try:
        if getattr(kernel, "function", None) is None:
            kernel._init_handles()
        lib = ctypes.CDLL("libcuda.so.1")
        blocks = ctypes.c_int(0)
        rc = lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blocks),
            ctypes.c_void_p(int(kernel.function)),
            ctypes.c_int(32 * int(kernel.metadata.num_warps)),
            ctypes.c_size_t(int(kernel.metadata.shared)),
        )
        if rc != 0:
            logger.warning("DSpark Markov one-launch steps: occupancy rc %d", rc)
            return 0
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        return int(blocks.value) * int(sms)
    except Exception as exc:  # no occupancy answer: the launches stay as they are
        logger.warning("DSpark Markov one-launch steps: occupancy %s", exc)
        return 0


class ShardedMarkovSteps:
    """`ShardedMarkov.run` with all draft steps in one cooperative launch
    (`_markov_shard_steps_kernel`), then the same logits gather and cache scatter.
    Built eagerly (collective) next to its ShardedMarkov; `ok` is the same on every
    rank (MIN over the TP group), so every rank takes the same path for a step."""

    def __init__(self, sharded, n_spec, *, small=False):
        import os

        from ..symm import peer_rendezvous

        comm = sharded.comm
        self.sharded, self.comm, self.k = sharded, comm, n_spec
        self.tp, self.rank, self.device = comm.tp, comm.rank, sharded.device
        self.vs, self.voff, self.vocab = sharded.vs, sharded.voff, sharded.vocab
        self.small = small
        self.why = ""
        self.vt = int(os.environ.get(STEPS_VT_ENV, "0") or 0) or VT
        self.tiles = triton.cdiv(self.vs, self.vt)
        self.ctas = 1
        dev = self.device
        self.noise = torch.zeros(
            STEPS_RMAX * n_spec * self.vs, dtype=torch.float32, device=dev
        )
        # The small k5 layout shares a steps object across B1 through B4.
        # B1 leaves row 1 untouched. After 2 * _TAG_MOD calls its old peer
        # words could match B2's parity and tag. Count each width separately
        # and isolate its mailboxes so every active row advances every call.
        slots = 2 * n_spec * STEPS_RMAX
        banks = STEPS_RMAX if small else 1
        words = slots * self.tiles
        self.words = torch.zeros(
            (banks, words) if small else (words,), dtype=torch.int64, device=dev
        )
        # Preserve 16-byte pointer alignment for the compiled B1 through B4 launches.
        counts = (banks, (n_spec + 3) // 4 * 4) if small else (n_spec,)
        self.count = torch.zeros(counts, dtype=torch.int64, device=dev)
        import torch.distributed._symmetric_memory as symm_mem

        self.box_words = slots * self.tp
        self.box = symm_mem.empty(banks * self.box_words, dtype=torch.int64, device=dev)
        self.box.zero_()
        handle = peer_rendezvous(self.box, comm.group)
        pointers = [int(p) for p in handle.buffer_ptrs]
        offset = self.box_words * self.box.element_size()
        addresses = (
            [[p + b * offset for p in pointers] for b in range(banks)]
            if small
            else pointers
        )
        self.peers = torch.tensor(addresses, dtype=torch.int64, device=dev)
        self._handle = handle
        self.kernel = None
        self.meta = None
        self.owner_kernel = None
        self.owner_meta = None
        self.cache_gathers = {}
        self.cache_capacity = 0
        self.fixed_counts: dict[int, torch.Tensor] = {}
        self.fixed_kernel = self.fixed_meta = None
        self.resident = 0
        self.ok = False

    def _can_gather_to_cache(self, spec, width):
        # The dense cache is [request, step, vocabulary]. The launcher
        # addresses it in int32 words, with one request index per step.
        if self.comm.logits is None:
            return False
        box, mc = self.comm.logits.view()
        cache = spec.draft_logits
        values = cache.values
        indices = spec.sample_idx_mapping
        return (
            self.k == 5
            and self.tp == 8
            and self.vs == 20480
            and self.comm.logits_cap == 64
            and mc != 0
            and box.shape == (64, 81920)
            and box.dtype == torch.int32
            and box.device == self.device
            and box.is_contiguous()
            and box.data_ptr() % 16 == 0
            and getattr(spec, "_markov_publisher", None) is None
            and getattr(spec, "_sharded_sequential_comm", None) is None
            and cache.row_mapping is None
            and spec.max_num_reqs == self.cache_capacity >= width
            and values.shape == (self.cache_capacity, 5, 163840)
            and values.dtype == torch.bfloat16
            and values.numel() // 2 < 2**31
            and values.is_contiguous()
            and indices.dtype == torch.int64
            and indices.ndim == 1
            and indices.numel() >= width * 5
            and indices.is_contiguous()
            and indices.device == values.device == self.device
            and indices.data_ptr() % 16 == values.data_ptr() % 16 == 0
        )

    def _prepare_fixed_owners(self, spec, w1, w2):
        # FIXED_B2 is compiled once at two requests. num_rows is dynamic.
        # Each selected physical width must advance its own generation with
        # its word/mailbox bank, even when some request slots are inactive.
        dev = self.device
        if not (
            self.owner_meta is not None
            and self.owner_meta["SMALL_TP8"]
            and self.ctas == self.tiles == 320
            and torch.cuda.get_device_properties(dev).multi_processor_count == 152
            and "GB300" in torch.cuda.get_device_name(dev)
        ):
            return False
        self.fixed_counts = {
            width: torch.zeros(328, dtype=torch.int64, device=dev)
            for width in (2, 3, 4)
        }
        meta = dict(self.owner_meta, FIXED_B2=True)
        kernel = self._compile(spec, w1, w2, meta)
        if _resident_ctas(kernel, dev) < self.ctas or kernel.n_spills:
            return False
        self.fixed_kernel, self.fixed_meta = kernel, meta
        return True

    @classmethod
    def build(cls, sharded, spec, n_spec, w1, w2, *, small=False):
        """The steps object (`ok` False when it cannot serve, the same on every
        rank). Collective over the drafter TP group."""
        import os

        import vllm.envs as envs

        comm = sharded.comm
        dev = sharded.device
        steps = cls(sharded, n_spec, small=small)
        flag, why = 1, ""
        mode = os.environ.get(STEPS_MODE_ENV, "hoist").split(",")
        warps = int(os.environ.get(STEPS_WARPS_ENV, "4") or 4)
        try:
            # Keep device-local checks inside the collective build so one
            # unsupported rank disables the cooperative path for every rank.
            if small and torch.cuda.get_device_capability(dev) != (10, 3):
                raise ValueError("TP8 cooperative steps require SM103")
            if spec.use_fp64_gumbel:
                raise ValueError("FP64 Gumbel keys")
            if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
                raise ValueError("Markov weights not bf16")
            # One tile per CTA (its markov_w2 tile kept across the steps) when the
            # device holds that grid at once; "any" (tests) also tries fewer CTAs.
            want = int(os.environ.get(STEPS_CTAS_ENV, "0") or 0) or steps.tiles
            cands = sorted(
                (
                    c
                    for c in range(1, min(want, steps.tiles) + 1)
                    if steps.tiles % c == 0
                ),
                reverse=True,
            )
            if "any" not in mode:
                cands = [c for c in cands if c == steps.tiles]
            for ctas in cands:
                steps.ctas = ctas  # compiled for this count (a specialized value)
                meta = steps._meta_for(
                    w1,
                    ctas,
                    ctas == steps.tiles,
                    warps,
                )
                kernel = steps._compile(spec, w1, w2, meta)
                resident = _resident_ctas(kernel, dev)
                if small and resident >= ctas:
                    # B1 keeps the serial reduction. Check occupancy of both
                    # compiled variants collectively before capturing either.
                    owner_meta = dict(meta, ROW_OWNERS=True)
                    owner_kernel = steps._compile(spec, w1, w2, owner_meta)
                    resident = min(resident, _resident_ctas(owner_kernel, dev))
                    steps.owner_meta, steps.owner_kernel = owner_meta, owner_kernel
                elif resident >= ctas and steps.tp == 16:
                    if envs.VLLM_KIMI_K3_TP16_WIDE_VERIFY:
                        # Rank-local: the mailbox protocol is the same either way.
                        owner_meta = dict(meta, ROW_OWNERS=True)
                        owner_kernel = steps._compile(spec, w1, w2, owner_meta)
                        if _resident_ctas(owner_kernel, dev) >= ctas:
                            steps.owner_meta = owner_meta
                            steps.owner_kernel = owner_kernel
                if resident >= ctas:
                    steps.ctas, steps.meta = ctas, meta
                    steps.kernel, steps.resident = kernel, resident
                    break
            if steps.meta is None:
                steps.ctas = 1
                raise ValueError(f"{steps.tiles} CTAs do not fit the device at once")
        except Exception as exc:  # compile or occupancy failure: stay on the launches
            flag, why = 0, f"{type(exc).__name__}: {exc}"
        steps.why = why
        fixed = False
        if small and flag:
            try:
                fixed = steps._prepare_fixed_owners(spec, w1, w2)
            except Exception as exc:
                logger.warning_once("DSpark fixed owners unavailable: %s", exc)
        if fixed:
            try:
                from .comm import compile_cache_gather

                steps.cache_capacity = spec.max_num_reqs
                for width in (2, 3, 4):
                    if not steps._can_gather_to_cache(spec, width):
                        break
                    steps.cache_gathers[width] = compile_cache_gather(
                        spec.max_num_reqs, dev, width * 5
                    )
            except Exception as exc:
                logger.warning_once("DSpark cache gather unavailable: %s", exc)
        # MIN elects the highest level supported by every TP rank.
        # 0 keeps original owners, 1 fixes owners. Higher levels give the
        # largest contiguous cache-gather width compiled on all ranks.
        level = int(fixed) + len(steps.cache_gathers)
        t = torch.tensor(
            [flag, steps.ctas, -steps.ctas, level], dtype=torch.int64, device=dev
        )
        torch.distributed.all_reduce(
            t, op=torch.distributed.ReduceOp.MIN, group=comm.group
        )
        steps.ok = bool(t[0].item() == 1 and t[1].item() == -t[2].item())
        if not steps.ok or not t[3].item():
            steps.fixed_counts.clear()
            steps.fixed_kernel = steps.fixed_meta = None
        common = int(t[3].item()) if steps.ok else 0
        steps.cache_gathers = {
            b: op for b, op in steps.cache_gathers.items() if b <= common
        }
        torch.accelerator.synchronize(dev)
        torch.distributed.barrier(group=comm.group)
        if steps.ok:
            assert steps.kernel is not None and steps.meta is not None
            k = steps.kernel
            logger.info_once(
                "DSpark Markov sampling: %d draft steps in one launch over %d ranks "
                "(%d CTAs of %d warps, %d-entry tiles, %d resident, %d regs, "
                "%d B shared)",
                n_spec,
                steps.tp,
                steps.ctas,
                steps.meta["num_warps"],
                steps.vt,
                steps.resident,
                int(getattr(k, "n_regs", -1) or -1),
                int(k.metadata.shared),
            )
        else:
            logger.info_once(
                "DSpark Markov one-launch steps off: %s", why or "another rank"
            )
        return steps

    def serves(self, num_reqs, n_spec, local) -> bool:
        return (
            self.ok
            and (not self.small or num_reqs in (1, 2, 3, 4))
            and n_spec == self.k
            and 1 <= num_reqs <= STEPS_RMAX
            and num_reqs * n_spec <= NOISE_ROWS
            and local.dtype == torch.bfloat16
            and local.is_contiguous()
            and local.shape[0] == num_reqs * n_spec
        )

    def _args(self, spec, num_reqs, base, out, w1, w2s, idx_map, sample_pos):
        tokens = spec.draft_tokens
        words, count, box, peers = self.words, self.count, self.box, self.peers
        if self.small:
            assert num_reqs in (1, 2, 3, 4)
            bank = num_reqs - 1
            words, count, peers = words[bank], count[bank, : self.k], peers[bank]
            box = box.narrow(0, bank * self.box_words, self.box_words)
            count = self.fixed_counts.get(num_reqs, count)
        return (
            spec.input_buffers.input_ids,
            spec._anchor_idx,
            w1,
            w2s,
            base,
            base.stride(0),
            base.stride(1),
            out,
            out.stride(0),
            out.stride(1),
            idx_map,
            idx_map.stride(0),
            sample_pos,
            sample_pos.stride(0),
            spec.temperature,
            spec.seeds,
            self.noise,
            words,
            count,
            box,
            peers,
            tokens,
            tokens.stride(0),
            num_reqs,
            self.vs,
            self.voff,
            self.tiles,
            self.rank,
            self.ctas,
        )

    def _meta_for(self, w1, ctas, hoist, warps):
        return dict(
            K=self.k,
            W=self.tp,
            W_POW2=triton.next_power_of_2(self.tp),
            RANK=w1.shape[1],
            VT=self.vt,
            # Bound register usage for three CTAs per SM. The collective
            # occupancy check in build still decides whether this can run.
            RB=8 if self.small else RB,
            **({"maxnreg": 168} if self.small else {}),
            RMAX=STEPS_RMAX,
            SALT=_DRAFT_NOISE_SALT,
            CTAS_POW2=triton.next_power_of_2(ctas),
            RK_POW2=triton.next_power_of_2(STEPS_RMAX * self.k),
            SMALL_TP8=(
                self.small
                and hoist
                and self.k == 5
                and self.tp == 8
                and self.vt == 64
                and self.vs == 20480
                and w1.shape[1] == 512
                and ctas == self.tiles == 320
                and warps == 4
            ),
            ROW_OWNERS=False,
            HOIST=bool(hoist),
            num_warps=warps,
            num_stages=1,
            launch_cooperative_grid=True,
        )

    def _compile(self, spec, w1, w2, meta):
        """Compile (no launch) the kernel for `meta`."""
        n = self.k
        b = 2 if meta.get("FIXED_B2") else 1
        base = torch.empty(b, n, self.vs, dtype=torch.bfloat16, device=self.device)
        out = torch.empty_like(base)
        w2s = w2[self.voff : self.voff + self.vs]
        idx_map = spec.sample_idx_mapping[: b * n].view(b, n)
        sample_pos = spec.sample_pos[: b * n].view(b, n)
        args = self._args(spec, b, base, out, w1, w2s, idx_map, sample_pos)
        return _markov_shard_steps_kernel.warmup(*args, grid=(self.ctas,), **meta)

    def run(self, spec, num_reqs, local, w1, w2):
        """`ShardedMarkov.run` (same tokens, same cache contents)."""
        n_spec, vs = self.k, self.vs
        base = local.view(num_reqs, n_spec, vs)
        final = torch.empty_like(local)
        out = final.view(num_reqs, n_spec, vs)
        w2s = w2[self.voff : self.voff + vs]
        idx_map = spec.sample_idx_mapping[: num_reqs * n_spec].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[: num_reqs * n_spec].view(num_reqs, n_spec)
        args = self._args(spec, num_reqs, base, out, w1, w2s, idx_map, sample_pos)
        multi = self.owner_kernel is not None and num_reqs > 1
        meta = self.owner_meta if multi else self.meta
        expected = self.owner_kernel if multi else self.kernel
        if num_reqs in self.fixed_counts:
            meta, expected = self.fixed_meta, self.fixed_kernel
        assert meta is not None
        kernel = _markov_shard_steps_kernel[(self.ctas,)](*args, **meta)
        if kernel is not expected:
            logger.warning_once(
                "DSpark Markov one-launch steps: launched a kernel other than the "
                "one checked at build (cooperative launch still checks residency)"
            )
        publisher = getattr(spec, "_markov_publisher", None)
        if (
            publisher is not None
            and num_reqs in publisher.widths
            and n_spec == publisher.k
            and spec.draft_logits.values is publisher.values
            and spec.draft_logits.row_mapping is None
        ):
            publisher.publish(final, idx_map, 1)
            return
        gather = self.cache_gathers.get(num_reqs)
        if gather is not None and self._can_gather_to_cache(spec, num_reqs):
            box, mc = self.comm.logits.view()
            rows = num_reqs * n_spec
            gather(
                final.view(torch.int32).view(rows, 10240),
                spec.draft_logits.values.view(torch.int32).view(-1, 81920),
                box,
                idx_map.view(rows),
                mc,
                self.rank,
                192 // rows,
            )
            return
        full = _gather_final(self.comm, final)
        cache = spec.draft_logits.values
        _markov_cache_scatter_kernel[
            (num_reqs * n_spec, triton.cdiv(self.vocab, SCATTER_BLOCK))
        ](
            full,
            full.stride(0),
            cache,
            cache.stride(0),
            cache.stride(1),
            spec.draft_logits.row_mapping,
            idx_map,
            idx_map.stride(0),
            self.vocab,
            K=n_spec,
            BLOCK=SCATTER_BLOCK,
            num_warps=4,
        )
