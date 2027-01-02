# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative verification on the tensor-parallel shards of the vocabulary.

Under tensor parallelism each rank's lm_head computes one contiguous shard of
the vocabulary, and the default path all-gathers full logits rows before
verification. When every request of a batch samples greedily or from at most
`MAX_TOP_K` tokens (which min_p and top-p may narrow, and nothing else edits
its logits), the target distribution of a row is supported on at most k
tokens, and verification only reads:

  * the target's processed logits at those tokens (and their log-sum-exp),
  * the draft's logits at those tokens and at the drafted token, and
  * the draft's log-sum-exp over the whole vocabulary.

Each rank reduces its shard to a fixed-size record per logits row: its own
top-K (value, token id) candidates, the draft logit at each of them, the draft
logit at the drafted token if this rank holds it, and the partial (max,
sum-exp) of the draft row. One all-gather of the records replaces the
full-row gather, and every rank runs the same verification on the merged
records.

Block verification reads nothing else: its residual masses sum
max(p * target - draft, 0), which is 0 wherever the target has no mass, and its
prefix ratios p need both distributions at the drafted tokens only.

The global top-k set is the k largest of the union of the shards' top-K sets
(K >= k), with ties ordered by lower token id. Acceptance draws the same
uniform per (seed, position), and resampling the same Gumbel noise per (seed,
position, token id), as `rejection_sample`. For the same logits the accepted
lengths and sampled tokens therefore match the gathered path up to the
summation order of the log-sum-exps.

Batches the records cannot express use the gathered path (`unsupported_reason`).
"""

from functools import partial
from typing import Any, cast

import numpy as np
import torch

from vllm.distributed.communication_op import tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.gumbel import (
    _log1p_neg_stable,
    murmur3_uniform32,
    spec_step_seed,
    tl_rand32,
)
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.topk_topp_triton import (
    is_supported as top_k_breaks_ties_by_id,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    ChainRejectionSampler,
    gather_draft_sampled,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_max_and_sumexp,
    _is_bonus_logit,
)
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

logger = init_logger(__name__)

# Largest top-k the records carry. Batches sampling from more tokens use the
# gathered path.
MAX_TOP_K = 128
# Vocabulary columns per program of the shard kernels, and per group whose
# maximum bounds a row's top-k from below.
SHARD_BLOCK = 2048
SHARD_GROUP = 32
# Candidates per row at or above that bound that the fast path holds.
CANDIDATES_CAP = 512


@triton.jit
def _pack_key(value, token):
    """64-bit key ordering (value, then lower token id) descending. 0 never
    occurs for a finite or infinite value."""
    bits = (value + 0.0).to(tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
    low = (0xFFFFFFFF - token.to(tl.uint32)).to(tl.uint64)
    return (ordered.to(tl.uint64) << 32) | low


@triton.jit
def _key_value(key):
    ordered = (key >> 32).to(tl.int64)
    bits = tl.where(ordered >= 0x80000000, ordered - 0x80000000, 0xFFFFFFFF - ordered)
    return bits.to(tl.int32).to(tl.float32, bitcast=True)


@triton.jit
def _key_token(key):
    """0 for the key of no candidate, as an argmax over all -inf picks."""
    return tl.where(key != 0, (0xFFFFFFFF - (key & 0xFFFFFFFF)).to(tl.int64), 0)


@triton.jit
def _block_keys(
    logits_ptr, logits_stride, r, b, temp, vocab_start, vocab_local, BLOCK: tl.constexpr
):
    """Keys of one row's block of this rank's columns. 0 off the vocabulary
    and for -inf or NaN logits."""
    cols = b * BLOCK + tl.arange(0, BLOCK)
    mask = cols < vocab_local
    x = tl.load(logits_ptr + r * logits_stride + cols, mask=mask, other=float("-inf"))
    x = x.to(tl.float32)
    if temp != 0.0 and temp != 1.0:
        # As the sampler's temperature kernel, which skips these two values.
        x = x / temp
    keep = mask & (x == x) & (x > float("-inf"))
    return tl.where(keep, _pack_key(x, vocab_start + cols), 0)


@triton.jit(do_not_specialize=["num_logits"])
def _shard_groupmax_kernel(
    # [num_logits, num_blocks * BLOCK // GROUP] max key of each GROUP columns
    gmax_ptr,
    # [num_logits, num_blocks, 2] (max, sum-exp) of the draft block
    dstat_ptr,
    # [num_logits] NaN logits of the row's columns, zeroed, or None
    nans_ptr,
    # [num_logits, >= vocab_local] this rank's logits columns
    logits_ptr,
    logits_stride,
    # [rows, num_steps, draft_vocab] draft logits cache (pre-temperature)
    draft_ptr,
    draft_stride_0,
    draft_stride_1,
    draft_vocab,
    draft_row_mapping_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    # the draft logits' temperature (the target's unless a draft scale is set)
    draft_temp_ptr,
    vocab_start,
    vocab_local,
    num_logits,
    num_blocks,
    BLOCK: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1)
    req = tl.load(expanded_idx_mapping_ptr + r).to(tl.int64)
    temp = tl.load(temp_ptr + req).to(tl.float32)
    key = _block_keys(
        logits_ptr, logits_stride, r, b, temp, vocab_start, vocab_local, BLOCK
    )
    NG: tl.constexpr = BLOCK // GROUP
    gmax = tl.max(tl.reshape(key, (NG, GROUP)), axis=1)
    tl.store(gmax_ptr + (r * num_blocks + b) * NG + tl.arange(0, NG), gmax)

    if nans_ptr is not None:
        cols = b * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(
            logits_ptr + r * logits_stride + cols, mask=cols < vocab_local, other=0.0
        )
        tl.atomic_add(nans_ptr + r, tl.sum((x != x).to(tl.int32), axis=0))

    if HAS_DRAFT_LOGITS:  # noqa: SIM102 (constexpr)
        if temp != 0.0 and not _is_bonus_logit(expanded_local_pos_ptr, r, num_logits):
            cols = b * BLOCK + tl.arange(0, BLOCK)
            step = tl.load(expanded_local_pos_ptr + r)
            row = tl.maximum(draft_logits_row(req, draft_row_mapping_ptr), 0)
            d = tl.load(
                draft_ptr
                + row * draft_stride_0
                + step * draft_stride_1
                + vocab_start
                + cols,
                mask=(cols < vocab_local) & (vocab_start + cols < draft_vocab),
                other=float("-inf"),
            ).to(tl.float32)
            draft_temp = tl.load(draft_temp_ptr + req).to(tl.float32)
            dmax, dsum = _compute_max_and_sumexp(d / draft_temp)
            tl.store(dstat_ptr + (r * num_blocks + b) * 2, dmax)
            tl.store(dstat_ptr + (r * num_blocks + b) * 2 + 1, dsum)


@triton.jit
def _shard_threshold_kernel(
    # [num_logits] a lower bound of the row's K-th largest key
    threshold_ptr,
    # [num_logits] candidates collected so far (reset here)
    count_ptr,
    gmax_ptr,
    num_groups,
    K: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
):
    # The K largest group maxima are K distinct keys of the row, so the
    # smallest of them bounds the row's K-th largest key from below.
    r = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, PADDED_GROUPS)
    g = tl.load(gmax_ptr + r * num_groups + offs, mask=offs < num_groups, other=0)
    top = tl.topk(g, K)
    tl.store(threshold_ptr + r, tl.min(top, axis=0))
    tl.store(count_ptr + r, 0)


@triton.jit
def _shard_collect_kernel(
    # [num_logits, CAP] keys at or above the row's threshold
    cand_ptr,
    count_ptr,
    threshold_ptr,
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    temp_ptr,
    vocab_start,
    vocab_local,
    BLOCK: tl.constexpr,
    CAP: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1)
    req = tl.load(expanded_idx_mapping_ptr + r).to(tl.int64)
    temp = tl.load(temp_ptr + req).to(tl.float32)
    key = _block_keys(
        logits_ptr, logits_stride, r, b, temp, vocab_start, vocab_local, BLOCK
    )
    threshold = tl.load(threshold_ptr + r)
    keep = (key >= threshold) & (key != 0)
    n = tl.sum(keep.to(tl.int32), axis=0)
    if n > 0:
        base = tl.atomic_add(count_ptr + r, n, sem="relaxed")
        slot = base + tl.cumsum(keep.to(tl.int32), axis=0) - 1
        tl.store(cand_ptr + r * CAP + slot, key, mask=keep & (slot < CAP))


@triton.jit(do_not_specialize=["num_logits"])
def _shard_record_kernel(
    # [num_logits, W] the record, as uint64 (keys) and fp32 (the rest) views
    rec_u64_ptr,
    rec_f32_ptr,
    rec_stride,
    cand_ptr,
    count_ptr,
    threshold_ptr,
    dstat_ptr,
    nans_ptr,
    logits_ptr,
    logits_stride,
    draft_ptr,
    draft_stride_0,
    draft_stride_1,
    draft_vocab,
    draft_row_mapping_ptr,
    # [num_logits] input token of each row: the next row's draft (-1 placeholder)
    draft_sampled_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    vocab_start,
    vocab_local,
    num_logits,
    num_blocks,
    K: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    req = tl.load(expanded_idx_mapping_ptr + r).to(tl.int64)
    temp = tl.load(temp_ptr + req).to(tl.float32)
    n = tl.load(count_ptr + r)
    if n <= CAP:
        offs = tl.arange(0, CAP)
        keys = tl.load(cand_ptr + r * CAP + offs, mask=offs < n, other=0)
        top = tl.topk(keys, K)
    else:
        # More candidates than the buffer holds (many equal logits): merge
        # every block's top K above the threshold.
        threshold = tl.load(threshold_ptr + r)
        top = tl.zeros([K], dtype=tl.uint64)
        for b in range(num_blocks):
            key = _block_keys(
                logits_ptr, logits_stride, r, b, temp, vocab_start, vocab_local, BLOCK
            )
            key = tl.where(key >= threshold, key, 0)
            top = tl.topk(tl.join(top, tl.topk(key, K)).reshape(2 * K), K)
    j = tl.arange(0, K)
    # Keys occupy words [0, 2K) of the record.
    tl.store(rec_u64_ptr + r * (rec_stride // 2) + j, top)

    rec = rec_f32_ptr + r * rec_stride
    dmax = float("-inf")
    dsum = 0.0
    draft_at_token = 0.0
    owner = 0.0
    if HAS_DRAFT_LOGITS:  # noqa: SIM102 (constexpr)
        if temp != 0.0 and not _is_bonus_logit(expanded_local_pos_ptr, r, num_logits):
            step = tl.load(expanded_local_pos_ptr + r)
            row = tl.maximum(draft_logits_row(req, draft_row_mapping_ptr), 0)
            base = draft_ptr + row * draft_stride_0 + step * draft_stride_1
            tok = _key_token(top)
            valid = (top != 0) & (tok < draft_vocab)
            dc = tl.load(
                base + tl.where(valid, tok, 0), mask=valid, other=float("-inf")
            )
            tl.store(rec + 2 * K + j, dc.to(tl.float32))
            blocks = tl.arange(0, PADDED_BLOCKS)
            bmask = blocks < num_blocks
            maxes = tl.load(
                dstat_ptr + (r * num_blocks + blocks) * 2,
                mask=bmask,
                other=float("-inf"),
            )
            sums = tl.load(
                dstat_ptr + (r * num_blocks + blocks) * 2 + 1, mask=bmask, other=0.0
            )
            dmax = tl.max(maxes, axis=0)
            dsum = tl.where(
                dmax > float("-inf"), tl.sum(sums * tl.exp(maxes - dmax), axis=0), 0.0
            )
            # The max may drop a NaN block, whose sum is NaN.
            has_nan = tl.sum((sums != sums).to(tl.int32), axis=0) > 0
            dsum = tl.where(has_nan, float("nan"), dsum)
            x = tl.load(draft_sampled_ptr + r + 1)
            if x >= vocab_start and x < vocab_start + vocab_local:
                draft_at_token = tl.load(
                    base + x, mask=x < draft_vocab, other=float("-inf")
                ).to(tl.float32)
                owner = 1.0
    tl.store(rec + 3 * K, dmax)
    tl.store(rec + 3 * K + 1, dsum)
    tl.store(rec + 3 * K + 2, draft_at_token)
    tl.store(rec + 3 * K + 3, owner)
    if nans_ptr is not None:
        tl.store(rec + 3 * K + 4, tl.load(nans_ptr + r).to(tl.float32))


@triton.jit
def _residual_logits(target_log_probs, draft_log_probs):
    """log(max(p - q, 0)) in the rejection sampler's form. A NaN draft
    distribution leaves the target, as there."""
    ratio = tl.exp(draft_log_probs - target_log_probs)
    residual = tl.where(
        ratio < 1.0, target_log_probs + tldevice.log1p(-ratio), float("-inf")
    )
    return tl.where(draft_log_probs == draft_log_probs, residual, target_log_probs).to(
        tl.float32
    )


@triton.jit
def _gumbel_noise(seed, pos, tokens):
    return -tl.log(-_log1p_neg_stable(murmur3_uniform32(seed, pos, tokens)))


@triton.jit
def _argmax_token(score, token, mask):
    """The token with the highest score, the lowest id among equal scores."""
    return _key_token(tl.max(tl.where(mask, _pack_key(score, token), 0), axis=0))


@triton.jit
def _residual_sample(residual, noise, tokens, mask, target_sample):
    """The token drawn from the residual, or the target's own draw if the
    residual is empty, as in the rejection sampler."""
    mask &= residual > float("-inf")
    token = _argmax_token(residual + noise, tokens, mask)
    return tl.where(tl.max(mask.to(tl.int32), axis=0) > 0, token, target_sample)


@triton.jit(do_not_specialize=["num_logits"])
def _verify_rows_kernel(
    # [num_logits] outputs per row
    target_argmax_ptr,
    target_sample_ptr,
    residual_sample_ptr,
    target_logprob_ptr,
    draft_logprob_ptr,
    # [num_logits, TP_PADDED * K, 2] target and draft log-probs of the merged
    # candidates (BLOCK_VERIFICATION with draft logits)
    cand_logprobs_ptr,
    # [tp_size * num_logits, W] gathered records
    rec_u64_ptr,
    rec_f32_ptr,
    rec_stride,
    draft_sampled_ptr,
    pos_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    temp_ptr,
    draft_temp_ptr,
    seed_ptr,
    top_k_ptr,
    top_p_ptr,
    min_p_ptr,
    num_logits,
    K: tl.constexpr,
    TP_SIZE: tl.constexpr,
    # TP_SIZE rounded up to a power of 2 (tl.arange's sizes)
    TP_PADDED: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    BLOCK_VERIFICATION: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    n = tl.arange(0, TP_PADDED * K)
    shard = (n // K).to(tl.int64)
    j = n % K
    src = shard * num_logits + r
    in_records = shard < TP_SIZE
    keys = tl.load(rec_u64_ptr + src * (rec_stride // 2) + j, mask=in_records, other=0)
    req = tl.load(expanded_idx_mapping_ptr + r).to(tl.int64)
    temp = tl.load(temp_ptr + req).to(tl.float32)
    k = tl.load(top_k_ptr + req)
    if temp == 0.0:
        k = 1
    k = tl.minimum(k, K)
    # Best first; k <= K.
    srt = tl.topk(keys, K)
    threshold = tl.max(tl.where(tl.arange(0, K) == k - 1, srt, 0), axis=0)
    kept = (keys >= threshold) & (keys != 0)
    values = _key_value(keys)
    tokens = _key_token(keys)
    best = tl.max(keys, axis=0)
    tl.store(target_argmax_ptr + r, _key_token(best))

    if temp != 0.0:
        # min_p (0: no bound), then top-p over the top-k, as the sampler
        # applies them after the temperature.
        min_p = tl.load(min_p_ptr + req).to(tl.float32)
        min_value = _key_value(best) + tl.log(min_p)
        kept &= values >= min_value
        top_p = tl.load(top_p_ptr + req).to(tl.float32)
        if top_p < 1.0:
            # The smallest prefix of the kept tokens, best first, whose mass
            # reaches top_p of theirs.
            ranked = (srt >= threshold) & (srt != 0)
            ranked &= _key_value(srt) >= min_value
            weight = tl.where(ranked, tl.exp(_key_value(srt) - _key_value(best)), 0.0)
            nucleus = ranked & (
                tl.cumsum(weight, 0) - weight < top_p * tl.sum(weight, axis=0)
            )
            kept &= keys >= tl.min(tl.where(nucleus, srt, 0xFFFFFFFFFFFFFFFF), axis=0)

    vmax = tl.max(tl.where(kept, values, float("-inf")), axis=0)
    target_lse = vmax + tl.log(tl.sum(tl.where(kept, tl.exp(values - vmax), 0.0)))

    seed = tl.load(seed_ptr + req)
    pos = tl.load(pos_ptr + r)
    if temp != 0.0:
        noise = _gumbel_noise(seed, pos, tokens)
    else:
        noise = tl.zeros([TP_PADDED * K], dtype=tl.float32)
    # Bonus token, or the row after a placeholder draft: the target itself.
    target_sample = _argmax_token(values + noise, tokens, kept)
    tl.store(target_sample_ptr + r, target_sample)

    if temp != 0.0 and not _is_bonus_logit(expanded_local_pos_ptr, r, num_logits):
        x = tl.load(draft_sampled_ptr + r + 1)
        match = kept & (tokens == x)
        target_logprob = tl.where(
            tl.max(match.to(tl.int32), axis=0) > 0,
            tl.sum(tl.where(match, values, 0.0), axis=0) - target_lse,
            float("-inf"),
        )
        tl.store(target_logprob_ptr + r, target_logprob)
        if HAS_DRAFT_LOGITS:
            shards = tl.arange(0, TP_PADDED).to(tl.int64)
            has_shard = shards < TP_SIZE
            rec_r = rec_f32_ptr + (shards * num_logits + r) * rec_stride
            dmax = tl.load(rec_r + 3 * K, mask=has_shard, other=float("-inf"))
            dsum = tl.load(rec_r + 3 * K + 1, mask=has_shard, other=0.0)
            gmax = tl.max(dmax, axis=0)
            draft_lse = gmax + tl.log(tl.sum(dsum * tl.exp(dmax - gmax), axis=0))
            owner = tl.load(rec_r + 3 * K + 3, mask=has_shard, other=0.0)
            draft_at_token = tl.sum(
                tl.where(owner > 0.0, tl.load(rec_r + 3 * K + 2, mask=has_shard), 0.0),
                axis=0,
            )
            draft_temp = tl.load(draft_temp_ptr + req).to(tl.float32)
            tl.store(draft_logprob_ptr + r, draft_at_token / draft_temp - draft_lse)

            draft_values = tl.load(
                rec_f32_ptr + src * rec_stride + 2 * K + j, mask=in_records
            )
            target_log_probs = values - target_lse
            draft_log_probs = draft_values / draft_temp - draft_lse
        # The residual max(p - q, 0) this row resamples from if its draft is
        # rejected. In a block it depends on the accepted prefix, so
        # _verify_accept_kernel takes it from the log-probs.
        if BLOCK_VERIFICATION and HAS_DRAFT_LOGITS:
            row = cand_logprobs_ptr + (r * TP_PADDED * K + n) * 2
            tl.store(row, tl.where(kept, target_log_probs, float("-inf")))
            tl.store(row + 1, draft_log_probs)
        else:
            if HAS_DRAFT_LOGITS:
                residual = _residual_logits(target_log_probs, draft_log_probs)
            else:
                # One-hot draft: the target without the rejected token.
                residual = tl.where(tokens != x, values, float("-inf"))
            resampled = _residual_sample(residual, noise, tokens, kept, target_sample)
            tl.store(residual_sample_ptr + r, resampled)


@triton.jit(do_not_specialize=["num_logits"])
def _verify_accept_kernel(
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    num_sampled_ptr,
    target_argmax_ptr,
    target_sample_ptr,
    residual_sample_ptr,
    target_logprob_ptr,
    draft_logprob_ptr,
    draft_sampled_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    synthetic_conditional_rates_ptr,
    # Merged candidates (BLOCK_VERIFICATION with draft logits): their log-probs
    # and, for their tokens, the gathered records
    cand_logprobs_ptr,
    rec_u64_ptr,
    rec_stride,
    num_logits,
    K: tl.constexpr,
    TP_SIZE: tl.constexpr,
    TP_PADDED: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    SYNTHETIC_MODE: tl.constexpr,
    BLOCK_VERIFICATION: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_draft_tokens = end_idx - start_idx - 1
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_greedy = temp == 0.0

    accepted_length = tl.zeros((), tl.int64)
    # Block verification: log of the running joint ratio after draft i, and
    # after the accepted prefix.
    log_p = 0.0
    log_p_accepted = 0.0
    n = tl.arange(0, TP_PADDED * K)
    verifying = True
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        draft_sampled = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        is_valid_draft = draft_sampled >= 0
        draft_sampled = tl.maximum(0, draft_sampled)
        if not is_greedy:
            verifying &= is_valid_draft
        if verifying:
            target_argmax = tl.full((), 0, tl.int64)
            pos = tl.load(pos_ptr + logit_idx)
            step_seed = spec_step_seed(seed, i) if BLOCK_VERIFICATION else seed
            u = tl_rand32(step_seed, pos, includes_zero=False)
            accepted = False
            if is_greedy:
                target_argmax = tl.load(target_argmax_ptr + logit_idx)
                if SYNTHETIC_MODE:
                    accepted = u < tl.load(synthetic_conditional_rates_ptr + i)
                else:
                    accepted = target_argmax == draft_sampled
                accepted &= is_valid_draft
            elif BLOCK_VERIFICATION:
                # Block verification (https://arxiv.org/abs/2403.10444), as
                # _rejection_kernel: the longest prefix whose test passes.
                draft_logprob = 0.0
                if HAS_DRAFT_LOGITS:
                    draft_logprob = tl.load(draft_logprob_ptr + logit_idx)
                log_p += tl.load(target_logprob_ptr + logit_idx) - draft_logprob
                log_p = tl.where(log_p == log_p, tl.minimum(log_p, 0.0), float("-inf"))
                p = tl.exp(log_p)
                h = p
                next_draft = tl.load(
                    draft_sampled_ptr + logit_idx + 2,
                    mask=i < num_draft_tokens - 1,
                    other=-1,
                )
                if next_draft >= 0:
                    if HAS_DRAFT_LOGITS:
                        row = (
                            cand_logprobs_ptr
                            + ((logit_idx + 1) * TP_PADDED * K + n) * 2
                        )
                        draft_probs = tl.exp(tl.load(row + 1))
                        draft_probs = tl.where(
                            draft_probs == draft_probs, draft_probs, 0.0
                        )
                        mass = p * tl.exp(tl.load(row)) - draft_probs
                        mass = tl.sum(tl.maximum(mass, 0.0), axis=0)
                    else:
                        mass = p * (
                            1.0 - tl.exp(tl.load(target_logprob_ptr + logit_idx + 1))
                        )
                    denom = mass + 1.0 - p
                    h = tl.where(denom > 0.0, mass / denom, 1.0)
                    h = tl.where(mass == mass, h, 0.0)
                passed = u <= h
                accepted_length = tl.where(passed, i + 1, accepted_length)
                log_p_accepted = tl.where(passed, log_p, log_p_accepted)
            else:
                if SYNTHETIC_MODE:
                    accepted = u < tl.load(synthetic_conditional_rates_ptr + i)
                else:
                    target_logprob = tl.load(target_logprob_ptr + logit_idx)
                    if HAS_DRAFT_LOGITS:
                        draft_logprob = tl.load(draft_logprob_ptr + logit_idx)
                    else:
                        draft_logprob = 0.0
                    accepted = target_logprob > tl.log(u) + draft_logprob
            if is_greedy or not BLOCK_VERIFICATION:
                verifying = accepted
                accepted_length += accepted
            tl.store(
                sampled_ptr + req_idx * sampled_stride + i,
                target_argmax if is_greedy and not accepted else draft_sampled,
            )

    resample_idx = start_idx + accepted_length
    is_bonus = resample_idx == end_idx - 1
    if not is_greedy or is_bonus:
        rejected_draft = tl.load(
            draft_sampled_ptr + resample_idx + 1, mask=not is_bonus, other=0
        )
        if is_bonus or rejected_draft < 0:
            token = tl.load(target_sample_ptr + resample_idx)
        elif BLOCK_VERIFICATION and HAS_DRAFT_LOGITS:
            src = (n // K).to(tl.int64) * num_logits + resample_idx
            keys = tl.load(
                rec_u64_ptr + src * (rec_stride // 2) + n % K,
                mask=n < TP_SIZE * K,
                other=0,
            )
            tokens = _key_token(keys)
            row = cand_logprobs_ptr + (resample_idx * TP_PADDED * K + n) * 2
            residual = _residual_logits(tl.load(row) + log_p_accepted, tl.load(row + 1))
            noise = _gumbel_noise(seed, tl.load(pos_ptr + resample_idx), tokens)
            token = _residual_sample(
                residual,
                noise,
                tokens,
                keys != 0,
                tl.load(target_sample_ptr + resample_idx),
            )
        else:
            token = tl.load(residual_sample_ptr + resample_idx)
        tl.store(sampled_ptr + req_idx * sampled_stride + accepted_length, token)
    tl.store(num_sampled_ptr + req_idx, (accepted_length + 1).to(tl.int32))


def record_width(k: int) -> int:
    """fp32 words per record: 2K key words, K draft values, 4 scalars, the NaN
    count, and padding to whole 16-byte packs (AITER's all-gather)."""
    return 3 * k + 8


def records_k(max_top_k: int) -> int:
    """Candidates per record for a batch whose largest top-k is `max_top_k`."""
    return max(16, triton.next_power_of_2(max_top_k))


def shard_records(
    # [num_logits, >= vocab_local] this rank's target logits columns
    # [vocab_start, vocab_start + vocab_local), before temperature
    local_logits: torch.Tensor,
    vocab_start: int,
    vocab_local: int,
    draft_logits_cache: DraftLogitsCache | None,
    draft_sampled: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    draft_temperature: torch.Tensor,
    k: int,
    count_nans: bool = False,
) -> torch.Tensor:
    """This rank's [num_logits, record_width(k)] fp32 records."""
    num_logits = local_logits.shape[0]
    device = local_logits.device
    has_draft = draft_logits_cache is not None
    if draft_logits_cache is not None:
        draft = draft_logits_cache.values
        draft_strides = (draft.stride(0), draft.stride(1))
        draft_vocab = draft.shape[-1]
        row_mapping = draft_logits_cache.row_mapping
    else:
        draft, draft_strides, draft_vocab, row_mapping = local_logits, (0, 0), 0, None
    num_blocks = triton.cdiv(vocab_local, SHARD_BLOCK)
    num_groups = num_blocks * (SHARD_BLOCK // SHARD_GROUP)
    gmax = torch.empty(num_logits, num_groups, dtype=torch.uint64, device=device)
    dstat = torch.empty(num_logits, num_blocks, 2, dtype=torch.float32, device=device)
    nans = (
        torch.zeros(num_logits, dtype=torch.int32, device=device)
        if count_nans
        else None
    )
    _shard_groupmax_kernel[(num_logits, num_blocks)](
        gmax,
        dstat,
        nans,
        local_logits,
        local_logits.stride(0),
        draft,
        draft_strides[0],
        draft_strides[1],
        draft_vocab,
        row_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        draft_temperature,
        vocab_start,
        vocab_local,
        num_logits,
        num_blocks,
        BLOCK=SHARD_BLOCK,
        GROUP=SHARD_GROUP,
        HAS_DRAFT_LOGITS=has_draft,
    )
    threshold = torch.empty(num_logits, dtype=torch.uint64, device=device)
    count = torch.empty(num_logits, dtype=torch.int32, device=device)
    _shard_threshold_kernel[(num_logits,)](
        threshold,
        count,
        gmax,
        num_groups,
        K=k,
        PADDED_GROUPS=max(k, triton.next_power_of_2(num_groups)),
    )
    cand = torch.empty(num_logits, CANDIDATES_CAP, dtype=torch.uint64, device=device)
    _shard_collect_kernel[(num_logits, num_blocks)](
        cand,
        count,
        threshold,
        local_logits,
        local_logits.stride(0),
        expanded_idx_mapping,
        temperature,
        vocab_start,
        vocab_local,
        BLOCK=SHARD_BLOCK,
        CAP=CANDIDATES_CAP,
    )
    width = record_width(k)
    record = torch.empty(num_logits, width, dtype=torch.float32, device=device)
    _shard_record_kernel[(num_logits,)](
        record.view(torch.uint64),
        record,
        width,
        cand,
        count,
        threshold,
        dstat,
        nans,
        local_logits,
        local_logits.stride(0),
        draft,
        draft_strides[0],
        draft_strides[1],
        draft_vocab,
        row_mapping,
        draft_sampled,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        vocab_start,
        vocab_local,
        num_logits,
        num_blocks,
        K=k,
        CAP=CANDIDATES_CAP,
        BLOCK=SHARD_BLOCK,
        PADDED_BLOCKS=triton.next_power_of_2(num_blocks),
        HAS_DRAFT_LOGITS=has_draft,
    )
    return record


def verify_from_records(
    # [tp_size * num_logits, record_width(k)] the ranks' records, rank-major
    gathered: torch.Tensor,
    tp_size: int,
    k: int,
    has_draft_logits: bool,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    draft_temperature: torch.Tensor,
    seed: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    min_p: torch.Tensor,
    num_speculative_steps: int,
    synthetic_conditional_rates: torch.Tensor | None = None,
    use_block_verification: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accepted drafts and resampled tokens from the merged records, as
    `rejection_sample` returns them (sampled, num_sampled)."""
    num_logits = gathered.shape[0] // tp_size
    num_reqs = cu_num_logits.shape[0] - 1
    device = gathered.device
    width = record_width(k)
    assert gathered.shape == (tp_size * num_logits, width)
    target_argmax = torch.empty(num_logits, dtype=torch.int64, device=device)
    target_sample = torch.empty_like(target_argmax)
    residual_sample = torch.empty_like(target_argmax)
    target_logprob = torch.empty(num_logits, dtype=torch.float32, device=device)
    draft_logprob = torch.empty_like(target_logprob)
    tp_padded = triton.next_power_of_2(tp_size)
    cand_logprobs = None
    if use_block_verification and has_draft_logits:
        cand_logprobs = torch.empty(
            num_logits, tp_padded * k, 2, dtype=torch.float32, device=device
        )
    _verify_rows_kernel[(num_logits,)](
        target_argmax,
        target_sample,
        residual_sample,
        target_logprob,
        draft_logprob,
        cand_logprobs,
        gathered.view(torch.uint64),
        gathered,
        width,
        draft_sampled,
        pos,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        draft_temperature,
        seed,
        top_k,
        top_p,
        min_p,
        num_logits,
        K=k,
        TP_SIZE=tp_size,
        TP_PADDED=tp_padded,
        HAS_DRAFT_LOGITS=has_draft_logits,
        BLOCK_VERIFICATION=use_block_verification,
    )
    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = torch.empty(num_reqs, dtype=torch.int32, device=device)
    _verify_accept_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        target_argmax,
        target_sample,
        residual_sample,
        target_logprob,
        draft_logprob,
        draft_sampled,
        cu_num_logits,
        idx_mapping,
        temperature,
        seed,
        pos,
        synthetic_conditional_rates,
        cand_logprobs,
        gathered.view(torch.uint64),
        width,
        num_logits,
        K=k,
        TP_SIZE=tp_size,
        TP_PADDED=tp_padded,
        HAS_DRAFT_LOGITS=has_draft_logits,
        SYNTHETIC_MODE=synthetic_conditional_rates is not None,
        BLOCK_VERIFICATION=use_block_verification,
        # Only block verification reads rows of candidates here.
        num_warps=4 if cand_logprobs is not None else 1,
    )
    return sampled, num_sampled


def num_nans_from_records(
    gathered: torch.Tensor, tp_size: int, k: int, cu_num_logits: torch.Tensor
) -> torch.Tensor:
    """[num_reqs] int32 NaN logits per request (`get_num_nans`), from records
    built with `count_nans`."""
    counts = gathered.view(tp_size, -1, record_width(k))[..., 3 * k + 4]
    # Row counts as integers: their running sum would round in FP32.
    ends = counts.sum(dim=0).to(torch.int32).cumsum(0, dtype=torch.int32)
    return torch.nn.functional.pad(ends, (1, 0))[cu_num_logits].diff()


def shard_columns(
    token_ids: list[int], vocab_start: int, vocab_local: int, device: torch.device
) -> torch.Tensor:
    """The local columns of the `token_ids` in this rank's vocabulary shard."""
    return torch.tensor(
        [t - vocab_start for t in token_ids if 0 <= t - vocab_start < vocab_local],
        dtype=torch.int64,
        device=device,
    )


class VocabShardedVerifier:
    """Verifies a step's drafts on the vocabulary shards when the batch allows
    it, and otherwise leaves the step to the gathered path."""

    def __init__(
        self,
        model_state: ModelState,
        sampler: Sampler,
        rejection_sampler: ChainRejectionSampler,
        vocab_start: int,
        vocab_local: int,
        vocab_size: int,
        # Local columns of the model's masked_token_ids (`shard_columns`).
        masked_columns: torch.Tensor | None = None,
    ) -> None:
        self.tp_size = get_tp_group().world_size
        self.model_state = model_state
        self.sampler = sampler
        self.rejection_sampler = rejection_sampler
        self.vocab_start = vocab_start
        self.vocab_local = vocab_local
        self.masked_columns = masked_columns
        # Per request, in the steps before the current one.
        self.max_in_flight_drafts = (
            model_state.vllm_config.max_concurrent_batches - 1
        ) * rejection_sampler.num_speculative_steps
        self.top_k_breaks_ties_by_id = top_k_breaks_ties_by_id(vocab_size)

    @classmethod
    def create(
        cls,
        model_state: ModelState,
        sampler: Sampler,
        rejection_sampler: object,
        speculator: BaseSpeculator | None,
        hidden_size: int,
        vocab_size: int,
        dtype: torch.dtype,
        device: torch.device,
        masked_token_ids: list[int] | None = None,
    ) -> "VocabShardedVerifier | None":
        """The verifier, or None (with a warning) if the model cannot use it."""
        tp = get_tp_group()
        model = model_state.model
        reason = None
        if type(rejection_sampler) is not ChainRejectionSampler:
            reason = "the model uses a custom rejection sampler"
        elif not hasattr(model, "compute_logits_local"):
            reason = f"{type(model).__name__} does not implement compute_logits_local"
        else:
            hidden = torch.zeros(2, hidden_size, dtype=dtype, device=device)
            local_logits = cast(Any, model).compute_logits_local(hidden)
            width = local_logits.shape[-1]
            # Each rank must hold a contiguous, non-empty slice of the vocabulary.
            if not width * (tp.world_size - 1) < vocab_size <= width * tp.world_size:
                reason = (
                    f"its local logits ({width} columns) do not split the "
                    f"vocabulary ({vocab_size}) over {tp.world_size} ranks"
                )
        if reason is not None:
            logger.warning("Disabling vocab-sharded verification: %s.", reason)
            return None
        assert isinstance(rejection_sampler, ChainRejectionSampler)
        start = tp.rank_in_group * width
        end = min(start + width, vocab_size)
        logger.info(
            "Vocab-sharded verification enabled: vocabulary columns [%d, %d) on "
            "this rank.",
            start,
            end,
        )
        masked_columns = (
            shard_columns(masked_token_ids, start, end - start, device)
            if masked_token_ids
            else None
        )
        verifier = cls(
            model_state,
            sampler,
            rejection_sampler,
            start,
            end - start,
            vocab_size,
            masked_columns,
        )
        draft_logits = speculator.draft_logits if speculator is not None else None
        _VerifierWarmup(verifier, local_logits, draft_logits).register_warmup()
        return verifier

    def warmup(
        self,
        k: int,
        local_logits: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
    ) -> None:
        """Run the kernels of top-k bucket `k` on a dummy batch."""
        states = self.sampler.sampling_states
        zeros = partial(torch.zeros, local_logits.shape[0], device=local_logits.device)
        # Dtypes as in InputBatch. Every row is a bonus row: no draft is read.
        draft_sampled, local_pos = zeros(dtype=torch.int32), zeros(dtype=torch.int32)
        idx, pos = zeros(dtype=torch.int64), zeros(dtype=torch.int64)
        cu_num_logits = torch.tensor([0, local_logits.shape[0]]).to(draft_sampled)
        record = shard_records(
            local_logits,
            self.vocab_start,
            self.vocab_local,
            draft_logits,
            draft_sampled,
            idx,
            local_pos,
            states.temperature.gpu,
            states.draft_temperature.gpu,
            k,
            count_nans=self.sampler.compute_nans,
        )
        verify_from_records(
            record.repeat(self.tp_size, 1),
            self.tp_size,
            k,
            draft_logits is not None,
            draft_sampled,
            cu_num_logits,
            pos,
            idx[:1],
            idx,
            local_pos,
            states.temperature.gpu,
            states.draft_temperature.gpu,
            states.seeds.gpu,
            states.top_k.gpu,
            states.top_p.gpu,
            states.min_p.gpu,
            self.rejection_sampler.num_speculative_steps,
            self.rejection_sampler.synthetic_conditional_rates,
            self.rejection_sampler.use_block_verification,
        )

    def unsupported_reason(
        self, input_batch: InputBatch, grammar_output: object | None
    ) -> str | None:
        """Why this batch uses the gathered path, or None."""
        if input_batch.num_draft_tokens == 0:
            return "no drafts"
        if grammar_output is not None:
            return "structured output"
        idx = input_batch.idx_mapping_np
        sampler = self.sampler
        states = sampler.sampling_states
        if sampler.get_logprobs_dims(idx) is not None:
            return "logprobs"
        if np.any(sampler.uses_logits_processors[idx]):
            return "logits processors"
        bias = sampler.logit_bias_state
        if np.any(bias.num_allowed_token_ids.np[idx] > 0) or np.any(
            bias.num_logit_bias.np[idx] > 0
        ):
            return "logit bias or allowed token ids"
        min_lens = np.where(
            bias.num_stop_token_ids.np[idx] > 0, bias.min_lens.np[idx], 0
        )
        # Stop tokens stay masked at positions below min_len - 1. The
        # scheduler counts the drafts of the steps still in flight as computed.
        first_pos = input_batch.num_computed_tokens_np - self.max_in_flight_drafts
        if np.any(min_lens > first_pos + 1):
            return "min_tokens"
        sampled = states.temperature.np[idx] != 0.0
        if np.any(states.top_k.np[idx][sampled] > MAX_TOP_K):
            return f"top-k off or above {MAX_TOP_K}"
        if np.any(sampled) and not self.top_k_breaks_ties_by_id:
            return "the gathered path's top-k keeps ties for this vocabulary"
        return None

    def __call__(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: object | None,
        draft_logits: DraftLogitsCache | None,
    ) -> SamplerOutput | None:
        """The step's sampler output, or None if the gathered path must run."""
        reason = self.unsupported_reason(input_batch, grammar_output)
        if reason is not None:
            logger.debug_once("Vocab-sharded verification skipped a step: %s.", reason)
            return None

        states = self.sampler.sampling_states
        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            self.sampler.req_states.prefill_len.gpu,
        )
        local_logits = cast(Any, self.model_state.model).compute_logits_local(
            self.model_state.select_sample_hidden_states(hidden_states, input_batch)
        )
        if self.masked_columns is not None:
            # As the gathered path does `masked_token_ids`: before the thinking
            # budget forces its end marker.
            local_logits.index_fill_(-1, self.masked_columns, float("-inf"))
        self.sampler.thinking_budget_state.apply(
            local_logits,
            LogitsContext(
                expanded_idx_mapping=input_batch.expanded_idx_mapping,
                idx_mapping=input_batch.idx_mapping,
                idx_mapping_np=input_batch.idx_mapping_np,
                expanded_local_pos=input_batch.expanded_local_pos,
                input_ids=draft_sampled,
                pos=pos,
                seq_lens_upper_bound_np=input_batch.seq_lens_cpu_upper_bound.numpy(),
            ),
            self.vocab_start,
            self.vocab_local,
        )
        idx = input_batch.idx_mapping_np
        top_k = states.top_k.np[idx][states.temperature.np[idx] != 0.0]
        k = records_k(int(top_k.max()) if top_k.size else 1)
        record = shard_records(
            local_logits,
            self.vocab_start,
            self.vocab_local,
            draft_logits,
            draft_sampled,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            states.temperature.gpu,
            states.draft_temperature.gpu,
            k,
            count_nans=self.sampler.compute_nans,
        )
        gathered = tensor_model_parallel_all_gather(record, dim=0)
        sampled, num_sampled = verify_from_records(
            gathered,
            self.tp_size,
            k,
            draft_logits is not None,
            draft_sampled,
            input_batch.cu_num_logits,
            pos,
            input_batch.idx_mapping,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            states.temperature.gpu,
            states.draft_temperature.gpu,
            states.seeds.gpu,
            states.top_k.gpu,
            states.top_p.gpu,
            states.min_p.gpu,
            self.rejection_sampler.num_speculative_steps,
            self.rejection_sampler.synthetic_conditional_rates,
            self.rejection_sampler.use_block_verification,
        )
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=(
                num_nans_from_records(
                    gathered, self.tp_size, k, input_batch.cu_num_logits
                )
                if self.sampler.compute_nans
                else None
            ),
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )


class _VerifierWarmup(VllmJitKernel[int]):
    """JIT warmup of the verifier: one compile key per top-k bucket, compiled
    by running that bucket on a dummy batch, so that every kernel is
    specialized as in serving."""

    def __init__(
        self,
        verifier: VocabShardedVerifier,
        local_logits: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
    ) -> None:
        super().__init__()
        self.verifier = verifier
        self.local_logits = local_logits
        self.draft_logits = draft_logits

    def get_warmup_keys(self) -> list[int]:
        return sorted({records_k(t) for t in range(1, MAX_TOP_K + 1)})

    def compile(self, compile_key: int) -> None:
        self.verifier.warmup(compile_key, self.local_logits, self.draft_logits)
