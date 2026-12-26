# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31 SAMPTAIL: the rejection sampler (stats -> rejection -> resample -> insert) as
ONE persistent launch (K31_FUSED_VERIFY=1, default off; prototype).

Stock `rejection_sample` runs 4 launches on the step's critical path (local stats
grid, one-program rejection, resample grid, one-program insert), each paying the
tiny-kernel floor. Here one grid of G programs (all resident) runs:
  A. the per-(row, 8192-block) target/draft max + sumexp partials (the stock stats
     body, same block size and warps -> same values);
  -- grid barrier (monotonic arrival counter, no reset needed across replays) --
  B. each program redoes its request's rejection scan from the partials (the stock
     non-block, non-FLy body; ~7 L2 reads of 20 partials) instead of waiting for
     one program -> no second barrier;
  C. the resample of the rejected/bonus row over 1024-blocks (stock body);
  -- the last program to arrive (counter 2) --
  D. inserts the resampled token (stock insert body).
Same RNG draws, same block partition and formulas as the stock kernels; only the
sub-32-element reductions of the scan may run on 4 warps instead of 1 (Q2).
Supported: non-block verification (standard or synthetic), FLy off, no watermark;
anything else takes the stock path (see `fused_supported`).
"""

import os

import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_global_logprobs_and_logsumexp,
    _compute_global_target_argmax,
    _compute_max_and_sumexp,
    _is_bonus_logit,
    _seeded_resample_argmax,
)
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, tl_rand32

VOCAB_BLOCK_SIZE = 8192
RESAMPLE_BLOCK_SIZE = 1024


def fused_enabled() -> bool:
    return os.environ.get("K31_FUSED_VERIFY", "0") == "1"


def fused_supported(use_block_verification, fly_window_size, watermark) -> bool:
    return not use_block_verification and fly_window_size == 0 and not watermark


_STATE: dict = {}


def _counters(device) -> torch.Tensor:
    key = str(device)
    t = _STATE.get(key)
    if t is None:
        # [0] phase-A arrivals, [1] phase-C arrivals; monotonic (int64).
        t = torch.zeros(2, dtype=torch.int64, device=device)
        _STATE[key] = t
    return t


@triton.jit
def _fused_verify_kernel(
    counters_ptr,
    # outputs
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    # stats partials [num_logits, VNB]
    t_argmax_ptr,
    t_max_ptr,
    t_sumexp_ptr,
    d_max_ptr,
    d_sumexp_ptr,
    stats_stride,
    # resample partials [num_reqs, RNB]
    rs_argmax_ptr,
    rs_max_ptr,
    rs_stride,
    # inputs
    target_logits_ptr,
    target_logits_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_vocab_size,
    draft_logits_row_mapping_ptr,
    draft_sampled_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    synthetic_conditional_rates_ptr,
    vocab_size,
    num_logits,
    num_reqs,
    vocab_num_blocks,
    resample_num_blocks,
    G: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RS_BLOCK: tl.constexpr,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    PADDED_RESAMPLE_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    SYNTHETIC_MODE: tl.constexpr,
    USE_FP64: tl.constexpr,
    SKIP_MASKED_BLOCKS: tl.constexpr,
    PADDED_K: tl.constexpr,
    VEC_SCAN: tl.constexpr,
    PH: tl.constexpr,
    FAST: tl.constexpr,
    SPIN_LD: tl.constexpr,
    PADDED_R: tl.constexpr,
):
    pid = tl.program_id(0)

    # ---------------- A. local stats (stock _compute_local_logits_stats_kernel) ----
    n_a = num_logits * vocab_num_blocks
    if PH & 1 == 0:
        n_a = 0
    for item in range(pid, n_a, G):
        logit_idx = (item // vocab_num_blocks).to(tl.int64)
        block_idx = item % vocab_num_blocks
        if not _is_bonus_logit(expanded_local_pos_ptr, logit_idx, num_logits):
            draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)
            req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
            temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
            block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            target_mask = block_offsets < vocab_size
            draft_mask = block_offsets < draft_vocab_size
            target_logits = tl.load(
                target_logits_ptr + logit_idx * target_logits_stride + block_offsets,
                mask=target_mask,
                other=float("-inf"),
            ).to(tl.float32)
            if temp == 0.0:
                value, idx = tl.max(target_logits, axis=0, return_indices=True)
                token_id = block_idx * BLOCK_SIZE + idx
                tl.store(t_argmax_ptr + logit_idx * stats_stride + block_idx, token_id)
                tl.store(t_max_ptr + logit_idx * stats_stride + block_idx, value)
            else:
                target_max, target_sumexp = _compute_max_and_sumexp(target_logits)
                tl.store(t_max_ptr + logit_idx * stats_stride + block_idx, target_max)
                tl.store(
                    t_sumexp_ptr + logit_idx * stats_stride + block_idx, target_sumexp
                )
                if HAS_DRAFT_LOGITS:
                    draft_logits = (
                        tl.load(
                            draft_logits_ptr
                            + tl.maximum(
                                draft_logits_row(
                                    req_state_idx, draft_logits_row_mapping_ptr
                                ),
                                0,
                            )
                            * draft_logits_stride_0
                            + draft_step_idx * draft_logits_stride_1
                            + block_offsets,
                            mask=draft_mask,
                            other=float("-inf"),
                        ).to(tl.float32)
                        / temp
                    )
                    draft_max, draft_sumexp = _compute_max_and_sumexp(draft_logits)
                    tl.store(
                        d_max_ptr + logit_idx * stats_stride + block_idx, draft_max
                    )
                    tl.store(
                        d_sumexp_ptr + logit_idx * stats_stride + block_idx,
                        draft_sumexp,
                    )

    # ---------------- FAST: prefetch phase B/C inputs under the barrier wait ----------
    if FAST:
        f_item = tl.minimum(pid, num_reqs * resample_num_blocks - 1)
        f_active = pid < num_reqs * resample_num_blocks
        f_req = f_item // resample_num_blocks
        f_rsb = f_item % resample_num_blocks
        f_start = tl.load(cu_num_logits_ptr + f_req).to(tl.int64)
        f_end = tl.load(cu_num_logits_ptr + f_req + 1)
        f_nd = f_end - f_start - 1
        f_rs0 = tl.load(idx_mapping_ptr + f_req).to(tl.int64)
        f_seed0 = tl.load(seed_ptr + f_rs0)
        f_temp0 = tl.load(temp_ptr + f_rs0).to(tl.float32)
        r = tl.arange(0, PADDED_R)
        rm = r <= f_nd
        im = r < f_nd
        lr = f_start + r
        d_raw = tl.load(draft_sampled_ptr + lr + 1, mask=im, other=-1).to(tl.int64)
        valid = d_raw >= 0
        d_tok = tl.maximum(0, d_raw)
        posr = tl.load(pos_ptr + lr, mask=rm, other=0)
        eidx = tl.load(expanded_idx_mapping_ptr + lr, mask=rm, other=0).to(tl.int64)
        e_ok = rm & (eidx >= 0)
        tempr = tl.load(temp_ptr + eidx, mask=e_ok, other=0.0).to(tl.float32)
        seedr = tl.load(seed_ptr + eidx, mask=e_ok, other=0)
        tlogit = tl.load(target_logits_ptr + lr * target_logits_stride + d_tok,
                         mask=im & valid, other=float("-inf")).to(tl.float32)
        f_row = tl.maximum(draft_logits_row(f_rs0, draft_logits_row_mapping_ptr), 0)
        if HAS_DRAFT_LOGITS:
            dlogit = (tl.load(draft_logits_ptr + f_row * draft_logits_stride_0
                              + r * draft_logits_stride_1 + d_tok,
                              mask=im & valid & (d_tok < draft_vocab_size),
                              other=float("-inf")).to(tl.float32) / f_temp0)
        f_block = f_rsb * RS_BLOCK + tl.arange(0, RS_BLOCK)
        f_tmask = f_block < vocab_size
        tslice = tl.load(target_logits_ptr + lr[:, None] * target_logits_stride + f_block[None, :],
                         mask=rm[:, None] & f_tmask[None, :], other=float("-inf"))

    # ---------------- grid barrier 1 ------------------------------------------------
    if PH & 2:
        tl.debug_barrier()
        old = tl.atomic_add(counters_ptr, 1, sem="release", scope="gpu")
        target = (old // G + 1) * G
        if SPIN_LD:
            cur = tl.load(counters_ptr, volatile=True)
            while cur < target:
                cur = tl.load(counters_ptr, volatile=True)
            cur = tl.atomic_add(counters_ptr, 0, sem="acquire", scope="gpu")
        else:
            cur = tl.atomic_add(counters_ptr, 0, sem="acquire", scope="gpu")
            while cur < target:
                cur = tl.atomic_add(counters_ptr, 0, sem="acquire", scope="gpu")
        tl.debug_barrier()

    # ---------------- B + C. rejection scan (redundant per program) + resample -----
    if FAST:
        if f_active:
            is_greedy = f_temp0 == 0.0
            u = tl_rand32(f_seed0, posr, includes_zero=False)
            b = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
            bm = im[:, None] & (b[None, :] < vocab_num_blocks)
            off2 = lr[:, None] * stats_stride + b[None, :]
            tmax = tl.load(t_max_ptr + off2, mask=bm, other=float("-inf"), cache_modifier=".cg")
            target_argmax = tl.zeros([PADDED_R], tl.int64)
            t_lse = tl.zeros([PADDED_R], tl.float32)
            d_lse = tl.zeros([PADDED_R], tl.float32)
            if SYNTHETIC_MODE:
                rate = tl.load(synthetic_conditional_rates_ptr + r, mask=im, other=0.0)
            if is_greedy:
                lm = tl.where(tmax != tmax, float("-inf"), tmax)
                mb = tl.argmax(lm, axis=1)
                target_argmax = tl.load(t_argmax_ptr + lr * stats_stride + mb, mask=im, other=0,
                                        cache_modifier=".cg").to(tl.int64)
                if SYNTHETIC_MODE:
                    accepted = u < rate
                else:
                    accepted = target_argmax == d_tok
            else:
                tse = tl.load(t_sumexp_ptr + off2, mask=bm, other=0.0, cache_modifier=".cg")
                gmax = tl.max(tmax, axis=1)
                t_lse = gmax + tl.log(tl.sum(tse * tl.exp(tmax - gmax[:, None]), axis=1))
                tlp = tlogit - t_lse
                if HAS_DRAFT_LOGITS:
                    dmax = tl.load(d_max_ptr + off2, mask=bm, other=float("-inf"), cache_modifier=".cg")
                    dse = tl.load(d_sumexp_ptr + off2, mask=bm, other=0.0, cache_modifier=".cg")
                    dg = tl.max(dmax, axis=1)
                    d_lse = dg + tl.log(tl.sum(dse * tl.exp(dmax - dg[:, None]), axis=1))
                    dlp = dlogit - d_lse
                else:
                    dlp = tl.zeros([PADDED_R], tl.float32)
                if SYNTHETIC_MODE:
                    accepted = u < rate
                else:
                    accepted = tlp > tl.log(u) + dlp
            ok = accepted & valid
            first_fail = tl.min(tl.where(im & (ok == 0), r, PADDED_R), axis=0)
            al = tl.minimum(first_fail, f_nd).to(tl.int64)
            lead = f_rsb == 0
            smask = im & (r <= al) & (valid | is_greedy) & lead
            tok = tl.where(is_greedy & (ok == 0), target_argmax, d_tok)
            tl.store(sampled_ptr + f_req * sampled_stride + r, tok, mask=smask)
            tl.store(num_sampled_ptr + f_req, al.to(tl.int32), mask=lead)
            sel = r == al
            target_lse = tl.sum(tl.where(sel, t_lse, 0.0), axis=0)
            draft_lse = tl.sum(tl.where(sel, d_lse, 0.0), axis=0)
            temp = tl.sum(tl.where(sel, tempr, 0.0), axis=0)
            seed_al = tl.sum(tl.where(sel, seedr, 0), axis=0)
            pos_al = tl.sum(tl.where(sel, posr, 0), axis=0)
            is_bonus = al == f_nd
            rej_tok = tl.sum(tl.where(sel, d_raw, 0), axis=0)
            if not (temp == 0.0 and not is_bonus):
                tlog = tl.max(tl.where(sel[:, None], tslice, float("-inf")), axis=0).to(tl.float32)
                skip = False
                if SKIP_MASKED_BLOCKS:
                    skip = tl.max(tlog, axis=0) == float("-inf")
                if skip:
                    tl.store(rs_argmax_ptr + f_req * rs_stride + f_rsb, f_rsb * RS_BLOCK)
                    tl.store(rs_max_ptr + f_req * rs_stride + f_rsb, float("-inf"))
                else:
                    if is_bonus or not (rej_tok >= 0):
                        residual_logits = tlog
                    elif HAS_DRAFT_LOGITS:
                        dlog = (tl.load(draft_logits_ptr + f_row * draft_logits_stride_0
                                        + al * draft_logits_stride_1 + f_block,
                                        mask=f_block < draft_vocab_size,
                                        other=float("-inf")).to(tl.float32) / temp)
                        target_log_probs = tlog - target_lse
                        draft_log_probs = dlog - draft_lse
                        ratio = tl.exp(draft_log_probs - target_log_probs)
                        residual_logits = tl.where(
                            ratio < 1.0, target_log_probs + tldevice.log1p(-ratio), float("-inf")
                        ).to(tl.float32)
                    else:
                        residual_logits = tl.where(f_block != rej_tok, tlog, float("-inf")).to(tl.float32)
                    value, idx = gumbel_noised_argmax(
                        residual_logits, f_block, f_tmask, seed_al, pos_al, temp,
                        IS_DRAFTING=False, USE_FP64=USE_FP64, APPLY_TEMPERATURE=False,
                    )
                    tl.store(rs_argmax_ptr + f_req * rs_stride + f_rsb, f_rsb * RS_BLOCK + idx)
                    tl.store(rs_max_ptr + f_req * rs_stride + f_rsb, value)
    n_c = num_reqs * resample_num_blocks
    if FAST:
        n_c = 0
    if PH & 4 == 0:
        n_c = 0
    for item in range(pid, n_c, G):
        req_idx = item // resample_num_blocks
        rs_block_idx = item % resample_num_blocks
        lead = rs_block_idx == 0
        req_state_idx0 = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
        start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
        end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
        num_draft_tokens = end_idx - start_idx - 1
        seed0 = tl.load(seed_ptr + req_state_idx0)
        temp0 = tl.load(temp_ptr + req_state_idx0).to(tl.float32)
        is_greedy = temp0 == 0.0

        if VEC_SCAN:
            accepted_length, target_lse, draft_lse = _vec_scan(
                req_idx, lead, start_idx, num_draft_tokens, seed0, temp0, req_state_idx0,
                sampled_ptr, sampled_stride, t_argmax_ptr, t_max_ptr, t_sumexp_ptr,
                d_max_ptr, d_sumexp_ptr, stats_stride, target_logits_ptr,
                target_logits_stride, draft_logits_ptr, draft_logits_stride_0,
                draft_logits_stride_1, draft_vocab_size, draft_logits_row_mapping_ptr,
                draft_sampled_ptr, pos_ptr, synthetic_conditional_rates_ptr,
                vocab_num_blocks, PADDED_VOCAB_NUM_BLOCKS, PADDED_K,
                HAS_DRAFT_LOGITS, SYNTHETIC_MODE,
            )
        else:
            accepted_length, target_lse, draft_lse = _serial_scan(
                req_idx, lead, start_idx, num_draft_tokens, seed0, temp0, req_state_idx0,
                sampled_ptr, sampled_stride, t_argmax_ptr, t_max_ptr, t_sumexp_ptr,
                d_max_ptr, d_sumexp_ptr, stats_stride, target_logits_ptr,
                target_logits_stride, draft_logits_ptr, draft_logits_stride_0,
                draft_logits_stride_1, draft_vocab_size, draft_logits_row_mapping_ptr,
                draft_sampled_ptr, pos_ptr, synthetic_conditional_rates_ptr,
                vocab_num_blocks, PADDED_VOCAB_NUM_BLOCKS,
                HAS_DRAFT_LOGITS, SYNTHETIC_MODE,
            )
        tl.store(num_sampled_ptr + req_idx, accepted_length.to(tl.int32), mask=lead)

        # C. resample (stock _resample_kernel body, no watermark).
        resample_idx = accepted_length
        resample_token_idx = start_idx + resample_idx
        req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(
            tl.int64
        )
        temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
        is_bonus = resample_token_idx == end_idx - 1
        if not (temp == 0.0 and not is_bonus):
            rejected_draft_token = tl.load(
                draft_sampled_ptr + resample_token_idx + 1,
                mask=not is_bonus,
                other=0,
            )
            is_valid_rejected_draft = rejected_draft_token >= 0
            block = rs_block_idx * RS_BLOCK + tl.arange(0, RS_BLOCK)
            t_mask = block < vocab_size
            d_mask = block < draft_vocab_size
            tlog = tl.load(
                target_logits_ptr + resample_token_idx * target_logits_stride + block,
                mask=t_mask,
                other=float("-inf"),
            ).to(tl.float32)
            skip = False
            if SKIP_MASKED_BLOCKS:
                skip = tl.max(tlog, axis=0) == float("-inf")
            if skip:
                tl.store(
                    rs_argmax_ptr + req_idx * rs_stride + rs_block_idx,
                    rs_block_idx * RS_BLOCK,
                )
                tl.store(rs_max_ptr + req_idx * rs_stride + rs_block_idx, float("-inf"))
            else:
                if is_bonus or not is_valid_rejected_draft:
                    residual_logits = tlog
                elif HAS_DRAFT_LOGITS:
                    dlog = (
                        tl.load(
                            draft_logits_ptr
                            + tl.maximum(
                                draft_logits_row(
                                    req_state_idx, draft_logits_row_mapping_ptr
                                ),
                                0,
                            )
                            * draft_logits_stride_0
                            + resample_idx * draft_logits_stride_1
                            + block,
                            mask=d_mask,
                            other=float("-inf"),
                        ).to(tl.float32)
                        / temp
                    )
                    target_log_probs = tlog - target_lse
                    draft_log_probs = dlog - draft_lse
                    ratio = tl.exp(draft_log_probs - target_log_probs)
                    residual_logits = tl.where(
                        ratio < 1.0,
                        target_log_probs + tldevice.log1p(-ratio),
                        float("-inf"),
                    ).to(tl.float32)
                else:
                    residual_logits = tl.where(
                        block != rejected_draft_token, tlog, float("-inf")
                    ).to(tl.float32)
                value, idx = _seeded_resample_argmax(
                    residual_logits,
                    block,
                    t_mask,
                    resample_token_idx,
                    expanded_idx_mapping_ptr,
                    temp_ptr,
                    seed_ptr,
                    pos_ptr,
                    vocab_size,
                    USE_FP64=USE_FP64,
                )
                tl.store(
                    rs_argmax_ptr + req_idx * rs_stride + rs_block_idx,
                    rs_block_idx * RS_BLOCK + idx,
                )
                tl.store(rs_max_ptr + req_idx * rs_stride + rs_block_idx, value)

    # ---------------- D. the last program to arrive inserts ---------------------------
    tl.debug_barrier()
    old2 = tl.atomic_add(counters_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if (old2 % G == G - 1) and (PH & 8 != 0):
        tl.debug_barrier()
        for req_idx in range(0, num_reqs):
            ns = tl.load(num_sampled_ptr + req_idx, cache_modifier=".cg")
            start_idx = tl.load(cu_num_logits_ptr + req_idx)
            end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
            resample_token_idx = start_idx + ns
            req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx)
            temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
            is_bonus = resample_token_idx == end_idx - 1
            if not (temp == 0.0 and not is_bonus):
                blk = tl.arange(0, PADDED_RESAMPLE_NUM_BLOCKS)
                bmask = blk < resample_num_blocks
                lmax = tl.load(
                    rs_max_ptr + req_idx * rs_stride + blk,
                    mask=bmask,
                    other=float("-inf"),
                    cache_modifier=".cg",
                )
                lmax = tl.where(lmax != lmax, float("-inf"), lmax)
                mb = tl.argmax(lmax, axis=0)
                resampled = tl.load(
                    rs_argmax_ptr + req_idx * rs_stride + mb, cache_modifier=".cg"
                )
                tl.store(sampled_ptr + req_idx * sampled_stride + ns, resampled)
            tl.store(num_sampled_ptr + req_idx, ns + 1)

@triton.jit
def _serial_scan(
    req_idx, lead, start_idx, num_draft_tokens, seed0, temp0, req_state_idx0,
    sampled_ptr, sampled_stride, t_argmax_ptr, t_max_ptr, t_sumexp_ptr,
    d_max_ptr, d_sumexp_ptr, stats_stride, target_logits_ptr,
    target_logits_stride, draft_logits_ptr, draft_logits_stride_0,
    draft_logits_stride_1, draft_vocab_size, draft_logits_row_mapping_ptr,
    draft_sampled_ptr, pos_ptr, synthetic_conditional_rates_ptr,
    vocab_num_blocks, PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr, SYNTHETIC_MODE: tl.constexpr,
):
    is_greedy = temp0 == 0.0
    accepted_length = tl.zeros((), tl.int64)
    target_lse = 0.0
    draft_lse = 0.0
    verifying = True
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        d_tok = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        is_valid_draft = d_tok >= 0
        d_tok = tl.maximum(0, d_tok)
        if not is_greedy:
            verifying &= is_valid_draft
        if verifying:
            target_argmax = tl.full((), 0, tl.int64)
            accepted = False
            pos = tl.load(pos_ptr + logit_idx)
            u = tl_rand32(seed0, pos, includes_zero=False)
            if is_greedy:
                target_argmax = _compute_global_target_argmax(
                    t_max_ptr,
                    stats_stride,
                    t_argmax_ptr,
                    stats_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    accepted = target_argmax == d_tok
                accepted &= is_valid_draft
            else:
                tlp, dlp, s_tlse, s_dlse = _compute_global_logprobs_and_logsumexp(
                    d_tok,
                    is_valid_draft,
                    logit_idx,
                    req_state_idx0,
                    i,
                    temp0,
                    target_logits_ptr,
                    target_logits_stride,
                    t_max_ptr,
                    stats_stride,
                    t_sumexp_ptr,
                    stats_stride,
                    draft_logits_ptr,
                    draft_logits_stride_0,
                    draft_logits_stride_1,
                    draft_vocab_size,
                    draft_logits_row_mapping_ptr,
                    d_max_ptr,
                    stats_stride,
                    d_sumexp_ptr,
                    stats_stride,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                    HAS_DRAFT_LOGITS,
                )
                target_lse = s_tlse
                draft_lse = s_dlse
                if SYNTHETIC_MODE:
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted = u < rate
                else:
                    accepted = tlp > tl.log(u) + dlp
            verifying = accepted
            accepted_length += accepted
            tl.store(
                sampled_ptr + req_idx * sampled_stride + i,
                target_argmax if is_greedy and not accepted else d_tok,
                mask=lead,
            )

    return accepted_length, target_lse, draft_lse


@triton.jit
def _vec_scan(
    req_idx, lead, start_idx, num_draft_tokens, seed0, temp0, req_state_idx0,
    sampled_ptr, sampled_stride, t_argmax_ptr, t_max_ptr, t_sumexp_ptr,
    d_max_ptr, d_sumexp_ptr, stats_stride, target_logits_ptr,
    target_logits_stride, draft_logits_ptr, draft_logits_stride_0,
    draft_logits_stride_1, draft_vocab_size, draft_logits_row_mapping_ptr,
    draft_sampled_ptr, pos_ptr, synthetic_conditional_rates_ptr,
    vocab_num_blocks, PADDED_VOCAB_NUM_BLOCKS: tl.constexpr, PADDED_K: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr, SYNTHETIC_MODE: tl.constexpr,
):
    # All draft steps at once (independent per step); the accept chain is the
    # first failing step. Same per-step formulas as the stock scan.
    is_greedy = temp0 == 0.0
    i = tl.arange(0, PADDED_K)
    im = i < num_draft_tokens
    li = start_idx + i
    d_tok = tl.load(draft_sampled_ptr + li + 1, mask=im, other=-1).to(tl.int64)
    valid = d_tok >= 0
    d_tok = tl.maximum(0, d_tok)
    pos = tl.load(pos_ptr + li, mask=im, other=0)
    u = tl_rand32(seed0, pos, includes_zero=False)
    b = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    bm = im[:, None] & (b[None, :] < vocab_num_blocks)
    off2 = li[:, None] * stats_stride + b[None, :]
    tmax = tl.load(t_max_ptr + off2, mask=bm, other=float("-inf"))
    target_argmax = tl.zeros([PADDED_K], tl.int64)
    t_lse = tl.zeros([PADDED_K], tl.float32)
    d_lse = tl.zeros([PADDED_K], tl.float32)
    if is_greedy:
        lm = tl.where(tmax != tmax, float("-inf"), tmax)
        mb = tl.argmax(lm, axis=1)
        target_argmax = tl.load(t_argmax_ptr + li * stats_stride + mb, mask=im, other=0).to(tl.int64)
        if SYNTHETIC_MODE:
            rate = tl.load(synthetic_conditional_rates_ptr + i, mask=im, other=0.0)
            accepted = u < rate
        else:
            accepted = target_argmax == d_tok
        ok = accepted & valid
    else:
        tse = tl.load(t_sumexp_ptr + off2, mask=bm, other=0.0)
        gmax = tl.max(tmax, axis=1)
        t_lse = gmax + tl.log(tl.sum(tse * tl.exp(tmax - gmax[:, None]), axis=1))
        tlogit = tl.load(target_logits_ptr + li * target_logits_stride + d_tok,
                         mask=im & valid, other=float("-inf")).to(tl.float32)
        tlp = tlogit - t_lse
        if HAS_DRAFT_LOGITS:
            row = tl.maximum(draft_logits_row(req_state_idx0, draft_logits_row_mapping_ptr), 0)
            dlogit = (tl.load(draft_logits_ptr + row * draft_logits_stride_0
                              + i * draft_logits_stride_1 + d_tok,
                              mask=im & valid & (d_tok < draft_vocab_size),
                              other=float("-inf")).to(tl.float32) / temp0)
            dmax = tl.load(d_max_ptr + off2, mask=bm, other=float("-inf"))
            dse = tl.load(d_sumexp_ptr + off2, mask=bm, other=0.0)
            dg = tl.max(dmax, axis=1)
            d_lse = dg + tl.log(tl.sum(dse * tl.exp(dmax - dg[:, None]), axis=1))
            dlp = dlogit - d_lse
        else:
            dlp = tl.zeros([PADDED_K], tl.float32)
        if SYNTHETIC_MODE:
            rate = tl.load(synthetic_conditional_rates_ptr + i, mask=im, other=0.0)
            accepted = u < rate
        else:
            accepted = tlp > tl.log(u) + dlp
        ok = accepted & valid
    first_fail = tl.min(tl.where(im & (ok == 0), i, PADDED_K), axis=0)
    accepted_length = tl.minimum(first_fail, num_draft_tokens).to(tl.int64)
    smask = im & (i <= accepted_length) & (valid | is_greedy) & lead
    tok = tl.where(is_greedy & (ok == 0), target_argmax, d_tok)
    tl.store(sampled_ptr + req_idx * sampled_stride + i, tok, mask=smask)
    sel = i == accepted_length
    target_lse = tl.sum(tl.where(sel, t_lse, 0.0), axis=0)
    draft_lse = tl.sum(tl.where(sel, d_lse, 0.0), axis=0)
    return accepted_length, target_lse, draft_lse


def fused_rejection_sample(
    target_logits,
    draft_logits,
    draft_logits_row_mapping,
    draft_sampled,
    cu_num_logits,
    pos,
    idx_mapping,
    expanded_idx_mapping,
    expanded_local_pos,
    temperature,
    seed,
    num_speculative_steps,
    synthetic_conditional_rates,
    use_fp64,
    skip_masked_vocab_blocks,
):
    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, vocab_size = target_logits.shape
    has_draft_logits = draft_logits is not None
    draft_vocab_size = vocab_size
    ds0 = ds1 = 0
    if has_draft_logits:
        draft_vocab_size = draft_logits.size(-1)
        ds0, ds1 = draft_logits.stride(0), draft_logits.stride(1)
    VB = int(os.environ.get("K31_FUSED_VERIFY_VB", str(VOCAB_BLOCK_SIZE)))
    vnb = triton.cdiv(vocab_size, VB)
    rnb = triton.cdiv(vocab_size, RESAMPLE_BLOCK_SIZE)
    dev = target_logits.device
    f32 = torch.float32
    t_argmax = torch.empty(num_logits, vnb, dtype=torch.int64, device=dev)
    t_max = torch.empty(num_logits, vnb, dtype=f32, device=dev)
    t_sumexp = torch.empty(num_logits, vnb, dtype=f32, device=dev)
    d_max = torch.empty(num_logits, vnb, dtype=f32, device=dev)
    d_sumexp = torch.empty(num_logits, vnb, dtype=f32, device=dev)
    rs_argmax = torch.empty(num_reqs, rnb, dtype=torch.int64, device=dev)
    rs_max = torch.empty(
        num_reqs, rnb, dtype=torch.float64 if use_fp64 else f32, device=dev
    )
    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    G = int(os.environ.get("K31_FUSED_VERIFY_G", "0")) or max(
        1, min(num_logits * vnb, 160)
    )
    _fused_verify_kernel[(G,)](
        _counters(dev),
        sampled,
        sampled.stride(0),
        num_sampled,
        t_argmax,
        t_max,
        t_sumexp,
        d_max,
        d_sumexp,
        vnb,
        rs_argmax,
        rs_max,
        rnb,
        target_logits,
        target_logits.stride(0),
        draft_logits,
        ds0,
        ds1,
        draft_vocab_size,
        draft_logits_row_mapping,
        draft_sampled,
        cu_num_logits,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        seed,
        pos,
        synthetic_conditional_rates,
        vocab_size,
        num_logits,
        num_reqs,
        vnb,
        rnb,
        G=G,
        BLOCK_SIZE=VB,
        RS_BLOCK=RESAMPLE_BLOCK_SIZE,
        PADDED_VOCAB_NUM_BLOCKS=triton.next_power_of_2(vnb),
        PADDED_RESAMPLE_NUM_BLOCKS=triton.next_power_of_2(rnb),
        HAS_DRAFT_LOGITS=has_draft_logits,
        SYNTHETIC_MODE=synthetic_conditional_rates is not None,
        USE_FP64=use_fp64,
        SKIP_MASKED_BLOCKS=skip_masked_vocab_blocks,
        PADDED_K=triton.next_power_of_2(max(num_speculative_steps, 2)),
        VEC_SCAN=os.environ.get("K31_FUSED_VERIFY_VEC", "1") == "1",
        PH=int(os.environ.get("K31_FUSED_VERIFY_PH", "15")),
        FAST=os.environ.get("K31_FUSED_VERIFY_FAST", "1") == "1" and num_reqs * rnb <= G,
        PADDED_R=triton.next_power_of_2(num_speculative_steps + 1),
        SPIN_LD=os.environ.get("K31_FUSED_VERIFY_SPINLD", "1") == "1",
        num_warps=int(os.environ.get("K31_FUSED_VERIFY_NW", "4")),
    )
    return sampled, num_sampled
