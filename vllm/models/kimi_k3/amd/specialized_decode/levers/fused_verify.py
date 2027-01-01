# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``K31_FUSED_VERIFY=2``: the C1 verification chain as one launch.

The stock chain (``rejection_sample``) is four launches: per-block logits
statistics, the sequential rejection loop, the per-block residual resample and
the final insert (with ``K31_VERIFY_COUNTS`` the counts). On MI355X each
launch boundary costs several microseconds and the rejection loop issues its
loads one draft step at a time. Here one launch of ``rows * blocks`` (C1:
8 x 20 = 160) workgroups runs the same bodies:

1. workgroup ``(row, block)`` computes one 8192-column statistics tile, the
   body of ``_compute_local_logits_stats_kernel``;
2. seven otherwise idle workgroups of the bonus row each evaluate one draft
   step of ``_rejection_kernel``'s loop (target and draft log-probabilities
   and log-sum-exps, or the greedy target argmax) for every step, verified or
   not;
3. every workgroup replays the loop's sequential acceptance over the seven
   precomputed steps, then computes one 1024-column block of
   ``_resample_kernel``;
4. workgroup 0 runs ``_insert_resampled_kernel``'s body (with the optional
   final counts).

Values cross workgroups only as 64-bit words written once with a
write-through store: the low 32 bits carry the value, the high 32 bits this
launch's generation. A reader polls the words with cache-bypassing loads
until every word carries the generation, then uses the payload bits. No
fence, counter or reset is involved (the ``ops/ll_allreduce`` and
``context_publish`` protocol).

Every value is computed by the same expressions on tensors of the same shape,
layout and ``num_warps`` as the stock launches (4 warps for statistics,
resample and insert; the rejection loop's 32-wide block reductions occupy the
same 32 lanes of one wave at 1 and 4 warps), so every output and intermediate
matches the stock launches bit for bit.

Only the one-request C1 verify (8 logits rows, no block verification, FLy,
watermark or fp64 Gumbel) takes this launch; the caller keeps the stock chain
for anything else."""

import os
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, tl_rand32
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    RESAMPLE_BLOCK_SIZE,
    _compute_max_and_sumexp,
)

logger = init_logger(__name__)

VOCAB_BLOCK_SIZE = 8192
NUM_WARPS = 4
# Tagged words per (row, block) statistics tile and per draft step.
STAT_WORDS = tl.constexpr(5)
STEP_WORDS = tl.constexpr(5)
SPIN_LIMIT = tl.constexpr(1 << 22)
# One copy of the step words per XCD (workgroup pid polls copy pid % 8),
# 512 bytes apart, so 160 polling workgroups do not share a few lines.
STEP_COPIES = tl.constexpr(8)
STEP_PITCH = tl.constexpr(64)


def enabled() -> bool:
    return os.getenv("K31_FUSED_VERIFY", "0") == "2"


@triton.jit
def _opaque0():
    # A zero the compiler cannot see through: a poll at ptr + zero is
    # re-issued every iteration (ops/ll_allreduce).
    return tl.inline_asm_elementwise(
        "v_mov_b32 $0, 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _trap():
    tl.inline_asm_elementwise(
        "s_trap 2", "=v", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _take(words, mask, generation):
    """Poll a tensor of tagged words until every masked word carries
    ``generation``; returns the 32 payload bits (uint32)."""
    want = generation.to(tl.uint32).to(tl.uint64)
    w = tl.load(words + _opaque0(), mask=mask, other=0, cache_modifier=".cv")
    w = w.to(tl.uint64, bitcast=True)
    ok = tl.min(tl.where(mask, ((w >> 32) == want).to(tl.int32), 1), axis=0)
    spins = 0
    while (ok == 0) & (spins < SPIN_LIMIT):
        w = tl.load(words + _opaque0(), mask=mask, other=0, cache_modifier=".cv")
        w = w.to(tl.uint64, bitcast=True)
        ok = tl.min(tl.where(mask, ((w >> 32) == want).to(tl.int32), 1), axis=0)
        spins += 1
    if ok == 0:
        # Never consume a stale word: a lost workgroup is a device fault.
        _trap()
    return (w & 0xFFFFFFFF).to(tl.uint32)


@triton.jit
def _take_one(word, generation):
    want = generation.to(tl.uint32).to(tl.uint64)
    w = tl.load(word + _opaque0(), cache_modifier=".cv").to(tl.uint64, bitcast=True)
    spins = 0
    while ((w >> 32) != want) & (spins < SPIN_LIMIT):
        w = tl.load(word + _opaque0(), cache_modifier=".cv").to(tl.uint64, bitcast=True)
        spins += 1
    if (w >> 32) != want:
        _trap()
    return (w & 0xFFFFFFFF).to(tl.uint32)


@triton.jit
def _f32(bits):
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _lse(maxes, sumexps):
    # _compute_global_logsumexp after its two masked loads.
    global_max = tl.max(maxes, axis=0)
    global_lse = global_max + tl.log(tl.sum(sumexps * tl.exp(maxes - global_max)))
    return global_lse


@triton.jit
def _pick(bits, lanes, i):
    # The lane-i payload of a small uint32 tensor, bit for bit.
    return tl.max(tl.where(lanes == i, bits, 0), axis=0)


@triton.jit
def _pick_int(values, lanes, i):
    # The lane-i element of a small integer tensor (one nonzero term).
    return tl.sum(tl.where(lanes == i, values, 0), axis=0)


@triton.jit
def _pick_f32(values, lanes, i):
    # The lane-i element of a small fp32 tensor, bit for bit.
    bits = values.to(tl.int32, bitcast=True)
    return tl.sum(tl.where(lanes == i, bits, 0), axis=0).to(tl.float32, bitcast=True)


@triton.jit
def _nap():
    # Back off between polls: fewer uncached loads compete with the stores.
    tl.inline_asm_elementwise(
        "s_sleep 1\n\tv_mov_b32 $0, 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _take2(w0, w1, mask, generation):
    """``_take`` of two word tensors in one round trip per poll."""
    want = generation.to(tl.uint32).to(tl.uint64)
    z = _opaque0()
    a = tl.load(w0 + z, mask=mask, other=0, cache_modifier=".cv").to(
        tl.uint64, bitcast=True
    )
    b = tl.load(w1 + z, mask=mask, other=0, cache_modifier=".cv").to(
        tl.uint64, bitcast=True
    )
    ok = tl.min(
        tl.where(mask, ((a >> 32) == want) & ((b >> 32) == want), 1).to(tl.int32),
        axis=0,
    )
    spins = 0
    while (ok == 0) & (spins < SPIN_LIMIT):
        _nap()
        z = _opaque0()
        a = tl.load(w0 + z, mask=mask, other=0, cache_modifier=".cv").to(
            tl.uint64, bitcast=True
        )
        b = tl.load(w1 + z, mask=mask, other=0, cache_modifier=".cv").to(
            tl.uint64, bitcast=True
        )
        ok = tl.min(
            tl.where(mask, ((a >> 32) == want) & ((b >> 32) == want), 1).to(tl.int32),
            axis=0,
        )
        spins += 1
    if ok == 0:
        _trap()
    return (a & 0xFFFFFFFF).to(tl.uint32), (b & 0xFFFFFFFF).to(tl.uint32)


@triton.jit
def _take4(w0, w1, w2, w3, mask, generation):
    """``_take`` of four word tensors in one round trip per poll."""
    want = generation.to(tl.uint32).to(tl.uint64)
    z = _opaque0()
    a = tl.load(w0 + z, mask=mask, other=0, cache_modifier=".cv").to(
        tl.uint64, bitcast=True
    )
    b = tl.load(w1 + z, mask=mask, other=0, cache_modifier=".cv").to(
        tl.uint64, bitcast=True
    )
    c = tl.load(w2 + z, mask=mask, other=0, cache_modifier=".cv").to(
        tl.uint64, bitcast=True
    )
    d = tl.load(w3 + z, mask=mask, other=0, cache_modifier=".cv").to(
        tl.uint64, bitcast=True
    )
    good = ((a >> 32) == want) & ((b >> 32) == want)
    good = good & ((c >> 32) == want) & ((d >> 32) == want)
    ok = tl.min(tl.where(mask, good, 1).to(tl.int32), axis=0)
    spins = 0
    while (ok == 0) & (spins < SPIN_LIMIT):
        _nap()
        z = _opaque0()
        a = tl.load(w0 + z, mask=mask, other=0, cache_modifier=".cv").to(
            tl.uint64, bitcast=True
        )
        b = tl.load(w1 + z, mask=mask, other=0, cache_modifier=".cv").to(
            tl.uint64, bitcast=True
        )
        c = tl.load(w2 + z, mask=mask, other=0, cache_modifier=".cv").to(
            tl.uint64, bitcast=True
        )
        d = tl.load(w3 + z, mask=mask, other=0, cache_modifier=".cv").to(
            tl.uint64, bitcast=True
        )
        good = ((a >> 32) == want) & ((b >> 32) == want)
        good = good & ((c >> 32) == want) & ((d >> 32) == want)
        ok = tl.min(tl.where(mask, good, 1).to(tl.int32), axis=0)
        spins += 1
    if ok == 0:
        _trap()
    return (
        (a & 0xFFFFFFFF).to(tl.uint32),
        (b & 0xFFFFFFFF).to(tl.uint32),
        (c & 0xFFFFFFFF).to(tl.uint32),
        (d & 0xFFFFFFFF).to(tl.uint32),
    )


@triton.jit
def _sel8(i, x0, x1, x2, x3, x4, x5, x6, x7):
    # Element-wise selection of tensor i (0..7), bit for bit.
    lo = tl.where(i == 0, x0, tl.where(i == 1, x1, tl.where(i == 2, x2, x3)))
    hi = tl.where(i == 4, x4, tl.where(i == 5, x5, tl.where(i == 6, x6, x7)))
    return tl.where(i < 4, lo, hi)


@triton.jit
def _lane0(x):
    # The lane-0 bits of a 32-bit value Triton holds in every lane. LLVM adds
    # no wait states before inline asm: a VALU write of the VGPR right before
    # v_readfirstlane would otherwise be read stale on gfx950.
    return tl.inline_asm_elementwise(
        "s_nop 4\n\tv_readfirstlane_b32 $0, $1",
        "=s,v",
        [x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _send(words, value, generation):
    """``_put`` without the wait: the same write-through store
    (``global_store_dwordx2 ... sc0 sc1``) from inline asm. Triton lowers a
    ``.wt`` store to a volatile store, after which LLVM waits for the write
    to reach memory (``s_waitcnt vmcnt(0)``). LLVM does not count this store,
    so its later waits only become more conservative; ``s_nop 2`` keeps the
    payload registers stable while the store reads them (head_fan's send)."""
    # Every lane executes the asm. A reduction's result can differ in the
    # last bit between lanes (an FMA-contracted butterfly step), and _put's
    # tl.store writes thread 0's value: store lane 0's bits in every wave.
    bits = _lane0(value.to(tl.int32, bitcast=True))
    bits = bits.to(tl.uint32, bitcast=True).to(tl.uint64)
    tag = generation.to(tl.uint32).to(tl.uint64) << 32
    word = (bits | tag).to(tl.int64, bitcast=True)
    # The dummy result is early-clobber: it must not share a register with
    # the address or the payload, which the store reads after issue.
    tl.inline_asm_elementwise(
        "global_store_dwordx2 $1, $2, off sc0 sc1\n\ts_nop 2\n\tv_mov_b32 $0, 0",
        "=&v,v,v",
        [words.to(tl.int64), word],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _inserts(m, start_idx, end_idx, v_temp, lanes):
    # Whether the insertion (phase 4) writes sampled[m]: the loop's store
    # there is overwritten, so it is left out instead of racing with it.
    i_temp = _pick_f32(v_temp, lanes, m)
    i_bonus = (start_idx.to(tl.int32) + m.to(tl.int32)) == end_idx - 1
    return not (i_temp == 0.0 and not i_bonus)


@triton.jit
def _keep(x):
    # Materialize x here: an opaque copy keeps LLVM from sinking a value
    # computed ahead of a poll into the branch that uses it after the poll.
    return tl.inline_asm_elementwise(
        "v_mov_b32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=False, pack=1
    )


@triton.jit(do_not_specialize=["generation"])
def _fused_verify2_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    stat_words_ptr,
    step_words_ptr,
    resample_words_ptr,
    target_logits_ptr,
    target_logits_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_logits_row_mapping_ptr,
    draft_sampled_ptr,
    pos_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    synthetic_conditional_rates_ptr,
    seq_lens_ptr,
    prefill_len_ptr,
    num_rejected_ptr,
    generation,
    vocab_size,
    num_logits,
    vocab_num_blocks,
    resample_num_blocks,
    NUM_STEPS: tl.constexpr,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    PADDED_RESAMPLE_NUM_BLOCKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RESAMPLE_BLOCK: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    SYNTHETIC_MODE: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
):
    """The fused verification launch (see the module docstring); its values
    are those of the stock launches. Latency measures:

    * The C1 operand layout (one request in state 0, start row 0, local
      positions 0..7) is predicted, so the statistics and resample loads
      issue at launch instead of after dependent metadata round trips. A
      workgroup whose loaded metadata contradict the prediction recomputes
      from the loaded addresses. No scalar load is masked or conditional on
      the fast path (LLVM would then wait for every load in flight).
    * Every workgroup prefetches its resample block of the eight candidate
      rows (the draft rows already divided by their temperature) while the
      statistics are in flight.
    * Each poll loads all its words in one round trip, and the acceptance
      runs on the seven steps at once (one reduction finds the first
      rejected step) instead of a loop of per-step lane picks.
    """
    pid = tl.program_id(0)
    SPEC: tl.constexpr = draft_logits_row_mapping_ptr is None

    # ---- metadata (addresses need no other load) ----
    logit_idx = (pid // vocab_num_blocks).to(tl.int64)
    block_idx = pid % vocab_num_blocks
    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx).to(tl.int64)
    # _is_bonus_logit without a masked load.
    next_local_pos = tl.load(
        expanded_local_pos_ptr + tl.minimum(logit_idx + 1, num_logits - 1)
    )
    bonus = (logit_idx + 1 >= num_logits) | (next_local_pos == 0)
    req_idx = 0
    r_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    temp_guess = tl.load(temp_ptr).to(tl.float32)

    # ---- 1. statistics tile data at the predicted addresses ----
    block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < vocab_size
    target_raw = tl.load(
        target_logits_ptr + logit_idx * target_logits_stride + block_offsets,
        mask=mask,
        other=float("-inf"),
    )
    if HAS_DRAFT_LOGITS:  # noqa: SIM102 (constexpr branches)
        if SPEC:
            # Predicted: request state 0 (row 0), draft step == logit_idx.
            draft_raw = tl.load(
                draft_logits_ptr + logit_idx * draft_logits_stride_1 + block_offsets,
                mask=mask,
                other=float("-inf"),
            )

    # ---- resample prefetch: block pid of every candidate row (start row 0)
    rblock = pid * RESAMPLE_BLOCK + tl.arange(0, RESAMPLE_BLOCK)
    rmask = (rblock < vocab_size) & (pid < resample_num_blocks)
    tp = target_logits_ptr + rblock
    ts = target_logits_stride
    t0 = tl.load(tp, mask=rmask, other=float("-inf"))
    t1 = tl.load(tp + ts, mask=rmask, other=float("-inf"))
    t2 = tl.load(tp + 2 * ts, mask=rmask, other=float("-inf"))
    t3 = tl.load(tp + 3 * ts, mask=rmask, other=float("-inf"))
    t4 = tl.load(tp + 4 * ts, mask=rmask, other=float("-inf"))
    t5 = tl.load(tp + 5 * ts, mask=rmask, other=float("-inf"))
    t6 = tl.load(tp + 6 * ts, mask=rmask, other=float("-inf"))
    t7 = tl.load(tp + 7 * ts, mask=rmask, other=float("-inf"))
    if HAS_DRAFT_LOGITS:
        dp = draft_logits_ptr + rblock
        ds1 = draft_logits_stride_1
        d0 = tl.load(dp, mask=rmask, other=float("-inf"))
        d1 = tl.load(dp + ds1, mask=rmask, other=float("-inf"))
        d2 = tl.load(dp + 2 * ds1, mask=rmask, other=float("-inf"))
        d3 = tl.load(dp + 3 * ds1, mask=rmask, other=float("-inf"))
        d4 = tl.load(dp + 4 * ds1, mask=rmask, other=float("-inf"))
        d5 = tl.load(dp + 5 * ds1, mask=rmask, other=float("-inf"))
        d6 = tl.load(dp + 6 * ds1, mask=rmask, other=float("-inf"))

    # ---- 1. statistics: _compute_local_logits_stats_kernel's expressions ----
    stat_out = stat_words_ptr + pid * STAT_WORDS
    if not bonus:
        miss = (req_state_idx != 0) | (draft_step_idx != logit_idx)
        if not SPEC:
            miss = True
        temp = temp_guess
        if miss:
            # The stock dependent path (state, temperature, draft row).
            temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
            if HAS_DRAFT_LOGITS:
                draft_raw = tl.load(
                    draft_logits_ptr
                    + tl.maximum(
                        draft_logits_row(req_state_idx, draft_logits_row_mapping_ptr),
                        0,
                    )
                    * draft_logits_stride_0
                    + draft_step_idx * draft_logits_stride_1
                    + block_offsets,
                    mask=mask,
                    other=float("-inf"),
                )
        if temp == 0.0:
            # Greedy sampling. Only the target max/argmax are needed.
            target_logits = target_raw.to(tl.float32)
            value, idx = tl.max(target_logits, axis=0, return_indices=True)
            token_id = block_idx * BLOCK_SIZE + idx
            _send(stat_out + 0, value, generation)
            _send(stat_out + 4, token_id, generation)
        else:
            target_logits = target_raw.to(tl.float32)
            target_max, target_sumexp = _compute_max_and_sumexp(target_logits)
            _send(stat_out + 0, target_max, generation)
            _send(stat_out + 1, target_sumexp, generation)
            if HAS_DRAFT_LOGITS:
                # draft_logits is stored pre-temperature.
                draft_logits = draft_raw.to(tl.float32) / temp
                draft_max, draft_sumexp = _compute_max_and_sumexp(draft_logits)
                _send(stat_out + 2, draft_max, generation)
                _send(stat_out + 3, draft_sumexp, generation)

    # ---- per-row operands (as the stock kernels; dependent addresses) ----
    lanes = tl.arange(0, 8)
    row_lanes = lanes < num_logits
    step_lanes = lanes < NUM_STEPS
    v_draft = tl.load(
        draft_sampled_ptr + start_idx + 1 + lanes, mask=step_lanes, other=0
    )
    v_pos = tl.load(pos_ptr + start_idx + lanes, mask=row_lanes, other=0)
    v_state = tl.load(
        expanded_idx_mapping_ptr + start_idx + lanes, mask=row_lanes, other=0
    ).to(tl.int64)
    v_valid_state = row_lanes & (v_state >= 0)
    v_temp = tl.load(temp_ptr + v_state, mask=row_lanes, other=0.0).to(tl.float32)
    v_seed = tl.load(seed_ptr + v_state, mask=v_valid_state, other=0)
    if SYNTHETIC_MODE:
        v_rate = tl.load(
            synthetic_conditional_rates_ptr + lanes, mask=step_lanes, other=0.0
        )
    if HAS_COUNTS:
        v_prefill = tl.load(prefill_len_ptr + v_state, mask=row_lanes, other=0)
        seq_len = tl.load(seq_lens_ptr + req_idx)
    seed = tl.load(seed_ptr + r_state_idx)
    r_temp = tl.load(temp_ptr + r_state_idx).to(tl.float32)
    is_greedy = r_temp == 0.0

    # ---- resample operands that do not depend on the acceptance, pinned
    # ahead of every poll ----
    f0 = _keep(t0.to(tl.float32))
    f1 = _keep(t1.to(tl.float32))
    f2 = _keep(t2.to(tl.float32))
    f3 = _keep(t3.to(tl.float32))
    f4 = _keep(t4.to(tl.float32))
    f5 = _keep(t5.to(tl.float32))
    f6 = _keep(t6.to(tl.float32))
    f7 = _keep(t7.to(tl.float32))
    if HAS_DRAFT_LOGITS:
        q0 = _keep(d0.to(tl.float32) / _pick_f32(v_temp, lanes, 0))
        q1 = _keep(d1.to(tl.float32) / _pick_f32(v_temp, lanes, 1))
        q2 = _keep(d2.to(tl.float32) / _pick_f32(v_temp, lanes, 2))
        q3 = _keep(d3.to(tl.float32) / _pick_f32(v_temp, lanes, 3))
        q4 = _keep(d4.to(tl.float32) / _pick_f32(v_temp, lanes, 4))
        q5 = _keep(d5.to(tl.float32) / _pick_f32(v_temp, lanes, 5))
        q6 = _keep(d6.to(tl.float32) / _pick_f32(v_temp, lanes, 6))
    # tl_rand32 is elementwise: each step's u, drawn before the poll.
    v_u = tl_rand32(seed, v_pos, includes_zero=False)
    v_valid_draft = v_draft >= 0
    v_clamped = tl.maximum(0, v_draft).to(tl.int64)
    if not SYNTHETIC_MODE:
        v_log_u = _keep(tl.log(v_u))

    # ---- 2. one draft step's math (bonus-row workgroups, as the stock kernel) ----
    step = pid - (num_logits - 1) * vocab_num_blocks
    if (step >= 0) & (step < NUM_STEPS):
        s_logit_idx = start_idx + step
        s_draft = tl.load(draft_sampled_ptr + s_logit_idx + 1).to(tl.int64)
        s_valid = s_draft >= 0
        s_draft = tl.maximum(0, s_draft)
        blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
        blocks_mask = blocks < vocab_num_blocks
        row_words = (
            stat_words_ptr + (s_logit_idx * vocab_num_blocks + blocks) * STAT_WORDS
        )
        step_out = step_words_ptr + step * STEP_WORDS
        target_logit = tl.load(
            target_logits_ptr + s_logit_idx * target_logits_stride + s_draft,
            mask=s_valid & (not is_greedy),
            other=float("-inf"),
        ).to(tl.float32)
        if HAS_DRAFT_LOGITS:
            draft_logit = (
                tl.load(
                    draft_logits_ptr
                    + tl.maximum(
                        draft_logits_row(r_state_idx, draft_logits_row_mapping_ptr),
                        0,
                    )
                    * draft_logits_stride_0
                    + step * draft_logits_stride_1
                    + s_draft,
                    mask=s_valid & (not is_greedy),
                    other=float("-inf"),
                ).to(tl.float32)
                / r_temp
            )
        if is_greedy:
            local_max = _f32(_take(row_words + 0, blocks_mask, generation))
            local_max = tl.where(blocks_mask, local_max, float("-inf"))
            local_max = tl.where(local_max != local_max, float("-inf"), local_max)
            max_block_idx = tl.argmax(local_max, axis=0)
            target_argmax = _take_one(
                stat_words_ptr
                + (s_logit_idx * vocab_num_blocks + max_block_idx) * STAT_WORDS
                + 4,
                generation,
            )
            for c in tl.static_range(STEP_COPIES):
                _send(step_out + c * STEP_PITCH + 4, target_argmax, generation)
        else:
            if HAS_DRAFT_LOGITS:
                m_bits, s_bits, dm_bits, ds_bits = _take4(
                    row_words + 0,
                    row_words + 1,
                    row_words + 2,
                    row_words + 3,
                    blocks_mask,
                    generation,
                )
            else:
                m_bits, s_bits = _take2(
                    row_words + 0, row_words + 1, blocks_mask, generation
                )
            maxes = _f32(m_bits)
            sumexps = _f32(s_bits)
            maxes = tl.where(blocks_mask, maxes, float("-inf"))
            sumexps = tl.where(blocks_mask, sumexps, 0.0)
            target_lse = _lse(maxes, sumexps)
            target_log_prob = target_logit - target_lse
            if HAS_DRAFT_LOGITS:
                d_maxes = _f32(dm_bits)
                d_sumexps = _f32(ds_bits)
                d_maxes = tl.where(blocks_mask, d_maxes, float("-inf"))
                d_sumexps = tl.where(blocks_mask, d_sumexps, 0.0)
                draft_lse = _lse(d_maxes, d_sumexps)
                draft_log_prob = draft_logit - draft_lse
            else:
                draft_log_prob = tl.zeros((), tl.float32)
                draft_lse = tl.zeros((), tl.float32)
            for c in tl.static_range(STEP_COPIES):
                _send(step_out + c * STEP_PITCH + 0, target_log_prob, generation)
                _send(step_out + c * STEP_PITCH + 1, draft_log_prob, generation)
                _send(step_out + c * STEP_PITCH + 2, target_lse, generation)
                _send(step_out + c * STEP_PITCH + 3, draft_lse, generation)

    # ---- 3a. the rejection loop's acceptance, all seven steps at once ----
    # First failing step m (NUM_STEPS if every step is accepted): the loop's
    # accepted_length. The loop stores sampled[i] while still verifying.
    store_rows = pid == 0
    step_words = step_words_ptr + (pid % STEP_COPIES) * STEP_PITCH + lanes * STEP_WORDS
    target_lse = tl.zeros((), tl.float32)
    draft_lse = tl.zeros((), tl.float32)
    if is_greedy:
        argmaxes = _take(step_words + 4, step_lanes, generation)
        v_argmax = argmaxes.to(tl.int32, bitcast=True).to(tl.int64)
        if SYNTHETIC_MODE:  # noqa: SIM108 (constexpr branch)
            v_acc = v_u < v_rate
        else:
            v_acc = v_argmax == v_clamped
        v_acc = v_acc & v_valid_draft
        m = tl.min(tl.where(step_lanes & ~v_acc, lanes, NUM_STEPS), axis=0)
        # The greedy loop stores at every step while verifying (i <= m);
        # the insertion below overwrites step m when it resamples.
        tl.store(
            sampled_ptr + req_idx * sampled_stride + lanes,
            tl.where(v_acc, v_clamped, v_argmax),
            mask=step_lanes
            & (lanes <= m)
            & ~((lanes == m) & _inserts(m, start_idx, end_idx, v_temp, lanes))
            & store_rows,
        )
    else:
        t_lp_bits, d_lp_bits, t_lse_bits, d_lse_bits = _take4(
            step_words + 0,
            step_words + 1,
            step_words + 2,
            step_words + 3,
            step_lanes,
            generation,
        )
        if SYNTHETIC_MODE:
            v_acc = v_u < v_rate
        else:
            # Probability ratio test: log_p(x) > log(u) + log_q(x)
            v_acc = _f32(t_lp_bits) > v_log_u + _f32(d_lp_bits)
        v_ok = v_acc & v_valid_draft
        m = tl.min(tl.where(step_lanes & ~v_ok, lanes, NUM_STEPS), axis=0)
        # The loop updates the LSEs and stores sampled[i] while verifying:
        # every step before m, and step m itself when its draft is valid.
        valid_m = _pick_int(v_valid_draft.to(tl.int32), lanes, m) != 0
        last = tl.where((m < NUM_STEPS) & valid_m, m, m - 1)
        target_lse = tl.where(
            last >= 0, _f32(_pick(t_lse_bits, lanes, last)), target_lse
        )
        draft_lse = tl.where(last >= 0, _f32(_pick(d_lse_bits, lanes, last)), draft_lse)
        tl.store(
            sampled_ptr + req_idx * sampled_stride + lanes,
            v_clamped,
            mask=step_lanes
            & (lanes <= last)
            & ~((lanes == m) & _inserts(m, start_idx, end_idx, v_temp, lanes))
            & store_rows,
        )
    accepted_length = m.to(tl.int64)

    # ---- 3b. resample block pid of the first rejected (or bonus) row ----
    resample_idx = accepted_length
    resample_token_idx = start_idx + resample_idx
    g_state_idx = _pick_int(v_state, lanes, resample_idx)
    g_temp = _pick_f32(v_temp, lanes, resample_idx)
    is_bonus = resample_token_idx == end_idx - 1
    resampling = not (g_temp == 0.0 and not is_bonus)
    if (pid < resample_num_blocks) & resampling:
        rejected_draft_token = tl.where(
            is_bonus, 0, _pick_int(v_draft, lanes, resample_idx)
        )
        is_valid_rejected_draft = rejected_draft_token >= 0
        target_logits = _sel8(resample_idx, f0, f1, f2, f3, f4, f5, f6, f7)
        if start_idx != 0:
            target_logits = tl.load(
                target_logits_ptr + resample_token_idx * target_logits_stride + rblock,
                mask=rmask,
                other=float("-inf"),
            ).to(tl.float32)
        if is_bonus or not is_valid_rejected_draft:
            # Bonus token (no rejections) or -1 placeholder token.
            residual_logits = target_logits
        elif HAS_DRAFT_LOGITS:
            draft_logits = _sel8(resample_idx, q0, q1, q2, q3, q4, q5, q6, q6)
            g_row = tl.maximum(
                draft_logits_row(g_state_idx, draft_logits_row_mapping_ptr), 0
            )
            if g_row != 0:
                draft_logits = (
                    tl.load(
                        draft_logits_ptr
                        + g_row * draft_logits_stride_0
                        + resample_idx * draft_logits_stride_1
                        + rblock,
                        mask=rmask,
                        other=float("-inf"),
                    ).to(tl.float32)
                    / g_temp
                )
            target_log_probs = target_logits - target_lse
            draft_log_probs = draft_logits - draft_lse
            ratio = tl.exp(draft_log_probs - target_log_probs)
            residual_logits = tl.where(
                ratio < 1.0,
                target_log_probs + tldevice.log1p(-ratio),
                float("-inf"),
            ).to(tl.float32)
        else:
            residual_logits = tl.where(
                rblock != rejected_draft_token,
                target_logits,
                float("-inf"),
            ).to(tl.float32)
        # _seeded_resample_argmax: gumbel_block_argmax without a logits cache
        # (its masked loads: zero temperature and seed for an invalid state).
        g_valid = g_state_idx >= 0
        g_noise_temp = tl.where(g_valid, g_temp, 0.0)
        g_seed = _pick_int(v_seed, lanes, resample_idx)
        g_pos = _pick_int(v_pos, lanes, resample_idx)
        value, idx = gumbel_noised_argmax(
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
        token_id = pid * RESAMPLE_BLOCK + idx
        _send(resample_words_ptr + pid * 2 + 0, value, generation)
        _send(resample_words_ptr + pid * 2 + 1, token_id, generation)

    # ---- 4. workgroup 0: _insert_resampled_kernel (+ the final counts) ----
    if pid == 0:
        num_sampled = accepted_length.to(tl.int32)
        i_start = start_idx.to(tl.int32)
        i_end = end_idx
        i_token_idx = i_start + num_sampled
        if HAS_COUNTS:
            # The full verification chunk owns the final counts.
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
            r_blocks = tl.arange(0, PADDED_RESAMPLE_NUM_BLOCKS)
            r_mask = r_blocks < resample_num_blocks
            v_bits, i_bits = _take2(
                resample_words_ptr + r_blocks * 2,
                resample_words_ptr + r_blocks * 2 + 1,
                r_mask,
                generation,
            )
            resampled_local_max = _f32(v_bits)
            resampled_local_max = tl.where(r_mask, resampled_local_max, float("-inf"))
            # NaN max values would make tl.argmax return an out-of-range block.
            resampled_local_max = tl.where(
                resampled_local_max != resampled_local_max,
                float("-inf"),
                resampled_local_max,
            )
            resampled_max_block_idx = tl.argmax(resampled_local_max, axis=0)
            resampled = _pick(i_bits, r_blocks, resampled_max_block_idx)
            tl.store(
                sampled_ptr + req_idx * sampled_stride + num_sampled,
                resampled.to(tl.int32, bitcast=True).to(tl.int64),
            )


class _Scratch:
    """Per-device tagged words and the launch generation."""

    def __init__(self, device, num_logits, vocab_num_blocks, resample_num_blocks):
        from vllm.models.kimi_k3.amd.specialized_decode.runtime import ucmem

        def words(n):
            # K31_UC_SCRATCH=1: uncached, the cross-CTA words skip the L2.
            if torch.cuda.is_current_stream_capturing():
                return torch.zeros(n, dtype=torch.int64, device=device)
            return ucmem.hand_off_zeros(n * 8, device).view(torch.int64)

        tiles = num_logits * vocab_num_blocks
        self.stat_words = words(tiles * STAT_WORDS.value)
        # STEP_COPIES copies of the step words, STEP_PITCH words apart.
        self.step_words = words(STEP_COPIES.value * STEP_PITCH.value)
        self.resample_words = words(resample_num_blocks * 2)
        self.generation = 0

    def next_generation(self) -> int:
        # The zero-initialized words carry generation 0, which is never used.
        self.generation = self.generation % 0xFFFFFFF0 + 1
        return self.generation


_scratch: dict = {}


def _get_scratch(device, num_logits, vocab_num_blocks, resample_num_blocks):
    key = (device, num_logits, vocab_num_blocks, resample_num_blocks)
    s = _scratch.get(key)
    if s is None:
        s = _scratch[key] = _Scratch(
            device, num_logits, vocab_num_blocks, resample_num_blocks
        )
    return s


def geometry(num_logits: int, vocab_size: int):
    vocab_num_blocks = triton.cdiv(vocab_size, VOCAB_BLOCK_SIZE)
    resample_num_blocks = triton.cdiv(vocab_size, RESAMPLE_BLOCK_SIZE)
    return vocab_num_blocks, resample_num_blocks, num_logits * vocab_num_blocks


def supported(num_logits, num_speculative_steps, vocab_size, use_fp64) -> bool:
    """The geometry this launch serves: one request whose bonus row is the
    last of ``num_logits`` rows, whose idle bonus-row workgroups cover the
    draft steps and whose workgroups cover the resample blocks."""
    if use_fp64 or num_logits != num_speculative_steps + 1 or num_logits > 8:
        return False
    vocab_num_blocks, resample_num_blocks, tiles = geometry(num_logits, vocab_size)
    return (
        num_speculative_steps <= vocab_num_blocks <= 32 and resample_num_blocks <= tiles
    )


_warm: set = set()
_GENERATION = 24  # position of the generation among the launch operands


def _key(args, options):
    """A superset of Triton's specialization of these operands: dtype and
    16-byte alignment of every pointer, 1 / multiple-of-16 of every integer
    (the generation is never specialized)."""
    key: list[Any] = []
    for i, a in enumerate(args):
        if i == _GENERATION:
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


def _prepare(operands: tuple, count_metadata):
    (
        target_logits,
        draft_logits_cache,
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
    ) = operands
    assert target_logits.ndim == 2 and target_logits.stride(-1) == 1
    assert cu_num_logits.shape[0] == 2 and idx_mapping.shape[0] == 1
    draft_logits = None
    row_mapping = None
    if draft_logits_cache is not None:
        draft_logits = draft_logits_cache.values
        row_mapping = draft_logits_cache.row_mapping
    num_logits, vocab_size = target_logits.shape
    stride_0 = stride_1 = 0
    if draft_logits is not None:
        assert draft_logits.ndim == 3 and draft_logits.stride(-1) == 1
        stride_0, stride_1 = draft_logits.stride(0), draft_logits.stride(1)
        vocab_size = min(vocab_size, draft_logits.size(-1))
    assert supported(num_logits, num_speculative_steps, vocab_size, False)
    vocab_num_blocks, resample_num_blocks, tiles = geometry(num_logits, vocab_size)
    s = _get_scratch(
        target_logits.device, num_logits, vocab_num_blocks, resample_num_blocks
    )
    sampled = draft_sampled.new_empty(1, num_speculative_steps + 1, dtype=torch.int64)
    num_sampled = sampled.new_empty(1, dtype=torch.int32)
    seq_lens, prefill_len, num_rejected = count_metadata or (None, None, None)
    args = (
        sampled,
        sampled.stride(0),
        num_sampled,
        s.stat_words,
        s.step_words,
        s.resample_words,
        target_logits,
        target_logits.stride(0),
        draft_logits,
        stride_0,
        stride_1,
        row_mapping,
        draft_sampled,
        pos,
        expanded_idx_mapping,
        expanded_local_pos,
        cu_num_logits,
        idx_mapping,
        temperature,
        seed,
        synthetic_conditional_rates,
        seq_lens,
        prefill_len,
        num_rejected,
        0,  # generation (_GENERATION)
        vocab_size,
        num_logits,
        vocab_num_blocks,
        resample_num_blocks,
    )
    options = dict(
        NUM_STEPS=num_speculative_steps,
        PADDED_VOCAB_NUM_BLOCKS=triton.next_power_of_2(vocab_num_blocks),
        PADDED_RESAMPLE_NUM_BLOCKS=triton.next_power_of_2(resample_num_blocks),
        BLOCK_SIZE=VOCAB_BLOCK_SIZE,
        RESAMPLE_BLOCK=RESAMPLE_BLOCK_SIZE,
        HAS_DRAFT_LOGITS=draft_logits is not None,
        SYNTHETIC_MODE=synthetic_conditional_rates is not None,
        HAS_COUNTS=count_metadata is not None,
        num_warps=NUM_WARPS,
    )
    return args, options, tiles, sampled, num_sampled, s


def is_warm(operands: tuple, count_metadata=None) -> bool:
    """Whether ``run`` with these operands (``rejection_sample``'s first
    twelve) reuses a warmed compilation (no JIT in the measured path)."""
    args, options, _, _, _, _ = _prepare(operands, count_metadata)
    return _key(args, options) in _warm


def run(
    operands: tuple,
    count_metadata: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    *,
    warmup: bool = False,
):
    """``rejection_sample`` on its first twelve operands as a tuple."""
    args, options, tiles, sampled, num_sampled, s = _prepare(operands, count_metadata)
    if warmup:
        _fused_verify2_kernel.warmup(*args, **options, grid=(tiles,))
        _warm.add(_key(args, options))
        return None
    args = args[:_GENERATION] + (s.next_generation(),) + args[_GENERATION + 1 :]
    _fused_verify2_kernel[(tiles,)](*args, **options)
    return sampled, num_sampled
