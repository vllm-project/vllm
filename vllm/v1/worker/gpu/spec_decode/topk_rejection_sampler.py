# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-k-first rejection sampling for one-hot speculative decoding.

When every non-greedy request in a verification batch uses a small `top_k`
(`1 <= top_k <= MAX_TOPK`) without full-vocabulary logits processors or
`min_p`, we can extract each row's top-k logits directly from the model
output dtype (e.g. BF16/FP16), apply temperature and `top_p` on the reduced
candidates, and run rejection + Gumbel resampling without materializing a
`[num_logits, vocab_size]` FP32 buffer.
"""

import functools
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, tl_rand32
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

if HAS_TRITON:
    from vllm.v1.worker.gpu.sample import topk_topp_triton

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

_GROUP_SIZE = 32
_GROUPS_PER_SG = 16
_SG_SIZE = _GROUP_SIZE * _GROUPS_PER_SG  # 512
_LEVELS_BLOCK = 4096
_MAX_SPLITS = 32
MAX_TOPK = 128
_MIN_K_PAD = 16


@functools.cache
def _num_sms(device: torch.device) -> int:
    if device.type == "cuda":
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    return 1


def topk_workspace_bytes(
    num_logits: int, vocab_size: int, n_keep: int = MAX_TOPK
) -> int:
    """Estimated bytes for the 2-level group-max and kept top-k workspace."""
    groups = triton.cdiv(vocab_size, _GROUP_SIZE)
    supergroups = triton.cdiv(vocab_size, _SG_SIZE)
    k_pad = max(_MIN_K_PAD, triton.next_power_of_2(max(1, n_keep)))
    return num_logits * ((groups + supergroups) * 4 + k_pad * 12 + 12)


@triton.jit
def _pack_key(val, idx):
    """Pack (float32 value, int32 index) into an ordered int64 key.

    Larger values produce larger keys; ties break by lowest index.
    """
    val = tl.where(val == val, val, float("-inf"))
    val = val + 0.0  # Canonicalize -0.0 to +0.0.
    bits = val.to(tl.int32, bitcast=True)
    ordered = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    inv_idx = 0xFFFFFFFF - idx.to(tl.int64)
    return (ordered.to(tl.int64) << 32) | inv_idx


@triton.jit
def _unpack_val(key):
    ordered = (key >> 32).to(tl.int32)
    bits = tl.where(ordered >= 0, ordered, ordered ^ 0x7FFFFFFF)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _unpack_idx(key):
    return (0xFFFFFFFF - (key & 0xFFFFFFFF)).to(tl.int32)


@triton.jit(do_not_specialize=["vocab_size", "stride", "groups", "supergroups"])
def _topk_levels_kernel(
    logits_ptr,
    lvl1_ptr,
    lvl2_ptr,
    expanded_idx_mapping_ptr,
    temp_ptr,
    vocab_size,
    stride,
    groups,
    supergroups,
    GROUP: tl.constexpr,
    GROUPS_PER_SG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1)
    n_sp = tl.num_programs(1)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)

    SG_ELEMS: tl.constexpr = GROUP * GROUPS_PER_SG
    SG_STEP: tl.constexpr = BLOCK // SG_ELEMS
    G_STEP: tl.constexpr = BLOCK // GROUP
    sgs_per_sp = ((supergroups + n_sp - 1) // n_sp + SG_STEP - 1) // SG_STEP * SG_STEP
    sg_start = sp * sgs_per_sp
    sg_end = tl.minimum(sg_start + sgs_per_sp, supergroups)
    for sg in range(sg_start, sg_end, SG_STEP):
        offs = sg * SG_ELEMS + tl.arange(0, BLOCK)
        x = tl.load(
            logits_ptr + row * stride + offs,
            mask=offs < vocab_size,
            other=float("-inf"),
        ).to(tl.float32)
        if temp != 0.0 and temp != 1.0:
            x = x / temp
        x = tl.where(x == x, x, float("-inf"))
        gmax = tl.max(tl.reshape(x, [G_STEP, GROUP]), axis=1)
        g_offs = sg * GROUPS_PER_SG + tl.arange(0, G_STEP)
        tl.store(lvl1_ptr + row * groups + g_offs, gmax, mask=g_offs < groups)
        sgmax = tl.max(tl.reshape(gmax, [SG_STEP, GROUPS_PER_SG]), axis=1)
        sg_offs = sg + tl.arange(0, SG_STEP)
        tl.store(
            lvl2_ptr + row * supergroups + sg_offs,
            sgmax,
            mask=sg_offs < supergroups,
        )


@triton.jit(do_not_specialize=["vocab_size", "stride", "groups", "supergroups"])
def _select_topk_topp_kernel(
    logits_ptr,
    lvl1_ptr,
    lvl2_ptr,
    kept_vals_ptr,
    kept_ids_ptr,
    kept_lse_ptr,
    argmax_id_ptr,
    expanded_idx_mapping_ptr,
    temp_ptr,
    top_k_ptr,
    top_p_ptr,
    vocab_size,
    stride,
    groups,
    supergroups,
    GROUP: tl.constexpr,
    GROUPS_PER_SG: tl.constexpr,
    K_PAD: tl.constexpr,
    SG_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)

    sg_offs = tl.arange(0, SG_BLOCK)
    sg_vals = tl.load(
        lvl2_ptr + row * supergroups + sg_offs,
        mask=sg_offs < supergroups,
        other=float("-inf"),
    )

    if temp == 0.0:
        _, best_sg = tl.max(sg_vals, axis=0, return_indices=True)
        g_offs = best_sg * GROUPS_PER_SG + tl.arange(0, GROUPS_PER_SG)
        g_vals = tl.load(
            lvl1_ptr + row * groups + g_offs,
            mask=g_offs < groups,
            other=float("-inf"),
        )
        _, best_g_local = tl.max(g_vals, axis=0, return_indices=True)
        best_g = best_sg * GROUPS_PER_SG + best_g_local
        t_offs = best_g * GROUP + tl.arange(0, GROUP)
        t_vals = tl.load(
            logits_ptr + row * stride + t_offs,
            mask=t_offs < vocab_size,
            other=float("-inf"),
        ).to(tl.float32)
        t_vals = tl.where(t_vals == t_vals, t_vals, float("-inf"))
        m, best_t_local = tl.max(t_vals, axis=0, return_indices=True)
        argmax_id = tl.where(m > float("-inf"), best_g * GROUP + best_t_local, 0).to(
            tl.int64
        )
        tl.store(argmax_id_ptr + row, argmax_id)
        tl.store(kept_lse_ptr + row, 0.0)
        return

    req_k = tl.minimum(tl.load(top_k_ptr + req_state_idx).to(tl.int32), K_PAD)
    p = tl.load(top_p_ptr + req_state_idx).to(tl.float32)

    # Under the strict total order on (value, -index), every global top-K
    # element lies inside the top-K supergroups and top-K level-1 groups.
    top_sgs = _unpack_idx(tl.topk(_pack_key(sg_vals, sg_offs), K_PAD))

    g_ids = tl.reshape(
        top_sgs[:, None] * GROUPS_PER_SG + tl.arange(0, GROUPS_PER_SG)[None, :],
        [K_PAD * GROUPS_PER_SG],
    )
    g_vals = tl.load(
        lvl1_ptr + row * groups + g_ids,
        mask=g_ids < groups,
        other=float("-inf"),
    )
    top_gs = _unpack_idx(tl.topk(_pack_key(g_vals, g_ids), K_PAD))

    tok_ids = tl.reshape(
        top_gs[:, None] * GROUP + tl.arange(0, GROUP)[None, :],
        [K_PAD * GROUP],
    )
    raw_vals = tl.load(
        logits_ptr + row * stride + tok_ids,
        mask=tok_ids < vocab_size,
        other=float("-inf"),
    ).to(tl.float32)
    if temp != 1.0:
        raw_vals = raw_vals / temp
    top_keys = tl.sort(tl.topk(_pack_key(raw_vals, tok_ids), K_PAD), descending=True)
    sel_v = _unpack_val(top_keys)
    sel_i = tl.where(sel_v > float("-inf"), _unpack_idx(top_keys).to(tl.int64), 0)

    kp = tl.arange(0, K_PAD)
    argmax_id = tl.sum(tl.where(kp == 0, sel_i, 0), axis=0)
    tl.store(argmax_id_ptr + row, argmax_id)

    keep = (kp < req_k) & (sel_v > float("-inf"))
    if p < 1.0:
        best = tl.max(sel_v, axis=0)
        safe_best = tl.where(best > float("-inf"), best, 0.0)
        weight = tl.where(keep, tl.exp(sel_v - safe_best), 0.0)
        total = tl.sum(weight, axis=0)
        keep = keep & (((tl.cumsum(weight, axis=0) - weight) < p * total) | (kp == 0))

    kv = tl.where(keep, sel_v, float("-inf"))
    km = tl.max(kv, axis=0)
    has_finite = km > float("-inf")
    safe_km = tl.where(has_finite, km, 0.0)
    ke = tl.where(keep, tl.exp(kv - safe_km), 0.0)
    lse = tl.where(has_finite, km + tl.log(tl.sum(ke, axis=0)), float("-inf"))
    tl.store(kept_vals_ptr + row * K_PAD + kp, kv)
    tl.store(kept_ids_ptr + row * K_PAD + kp, sel_i)
    tl.store(kept_lse_ptr + row, lse)


@triton.jit
def _reject_and_resample_topk_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    kept_vals_ptr,
    kept_ids_ptr,
    kept_lse_ptr,
    argmax_id_ptr,
    draft_sampled_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    pos_ptr,
    K_PAD: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
    num_draft_tokens = end_idx - start_idx - 1
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_greedy = temp == 0.0
    kp = tl.arange(0, K_PAD)

    accepted_length = tl.zeros((), tl.int64)
    verifying = True
    for i in range(num_draft_tokens):
        logit_idx = start_idx + i
        draft_tok = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        is_valid_draft = draft_tok >= 0
        draft_tok_safe = tl.maximum(0, draft_tok)
        if not is_greedy:
            verifying &= is_valid_draft
        if verifying:
            if is_greedy:
                target_argmax = tl.load(argmax_id_ptr + logit_idx).to(tl.int64)
                accepted = (target_argmax == draft_tok_safe) & is_valid_draft
                verifying = accepted
                accepted_length += accepted
                out_tok = tl.where(accepted, draft_tok_safe, target_argmax)
                tl.store(sampled_ptr + req_idx * sampled_stride + i, out_tok)
            else:
                pos = tl.load(pos_ptr + logit_idx)
                u = tl_rand32(seed, pos, includes_zero=False)
                row_vals = tl.load(kept_vals_ptr + logit_idx * K_PAD + kp)
                row_ids = tl.load(kept_ids_ptr + logit_idx * K_PAD + kp)
                match = (row_ids == draft_tok_safe) & (row_vals > float("-inf"))
                target_logit = tl.max(tl.where(match, row_vals, float("-inf")), axis=0)
                target_lse = tl.load(kept_lse_ptr + logit_idx)
                accepted = (target_logit - target_lse) > tl.log(u)
                verifying = accepted
                accepted_length += accepted
                tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_tok_safe)

    tl.store(num_sampled_ptr + req_idx, (accepted_length + 1).to(tl.int32))

    resample_token_idx = start_idx + accepted_length
    is_bonus = resample_token_idx == end_idx - 1
    if is_greedy:
        if is_bonus:
            bonus_tok = tl.load(argmax_id_ptr + resample_token_idx).to(tl.int64)
            tl.store(
                sampled_ptr + req_idx * sampled_stride + accepted_length,
                bonus_tok,
            )
        return

    rejected_draft = tl.load(
        draft_sampled_ptr + resample_token_idx + 1,
        mask=not is_bonus,
        other=0,
    ).to(tl.int64)
    is_valid_rejected = rejected_draft >= 0
    row_vals = tl.load(kept_vals_ptr + resample_token_idx * K_PAD + kp)
    row_ids = tl.load(kept_ids_ptr + resample_token_idx * K_PAD + kp)
    target_keep = row_vals > float("-inf")
    residual_keep = target_keep
    if not is_bonus and is_valid_rejected:
        residual_keep = residual_keep & (row_ids != rejected_draft)
    # Match _resample_kernel / _insert_resampled_kernel: when the residual
    # support is empty (e.g. top_k=1 and the sole surviving token was rejected),
    # fall back to drawing from the target support p; only fall back to token 0
    # when the target support itself is empty (all -inf).
    has_residual = tl.sum(residual_keep.to(tl.int32), axis=0) > 0
    has_target = tl.sum(target_keep.to(tl.int32), axis=0) > 0
    keep = tl.where(has_residual, residual_keep, target_keep)
    residual_logits = tl.where(keep, row_vals, float("-inf"))
    pos = tl.load(pos_ptr + resample_token_idx)
    _, win_lane = gumbel_noised_argmax(
        residual_logits,
        row_ids,
        keep,
        seed,
        pos,
        temp,
        IS_DRAFTING=False,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=False,
    )
    resampled = tl.sum(tl.where(kp == win_lane, row_ids, 0), axis=0)
    resampled = tl.where(has_target, resampled, 0)
    tl.store(sampled_ptr + req_idx * sampled_stride + accepted_length, resampled)


def get_topk_first_n_keep(
    rej_sampler: "RejectionSampler",
    logits: torch.Tensor,
    draft_logits: DraftLogitsCache | None,
    idx_mapping_np: np.ndarray,
) -> int:
    """Return batch `n_keep` if top-k-first rejection sampling applies, else 0."""
    if not HAS_TRITON or not hasattr(tl, "topk"):
        return 0
    sampler = rej_sampler.sampler
    # Intentionally exclude Sampler subclasses (e.g. GPUWatermarkSampler)
    # that override sampling semantics.
    if type(sampler) is not Sampler:
        return 0
    if (
        draft_logits is not None
        or rej_sampler.use_block_verification
        or rej_sampler.fly_window_size > 0
        or rej_sampler.synthetic_conditional_rates is not None
        or rej_sampler.watermark_key is not None
        or sampler.return_sampling_mask
    ):
        return 0
    if (
        not logits.is_cuda
        or logits.ndim != 2
        or logits.stride(-1) != 1
        or logits.shape[0] == 0
        or logits.shape[1] == 0
        or idx_mapping_np.size == 0
    ):
        return 0
    if not np.any(sampler.needs_logits_processing[idx_mapping_np]):
        return 0
    if sampler.logprobs_mode in PROCESSED_LOGPROBS_MODES:
        return 0
    for proc in sampler.logits_processors:
        if isinstance(proc, LogitBiasState):
            if np.any(proc.use_logit_bias[idx_mapping_np]):
                return 0
        elif isinstance(proc, PenaltiesState):
            if np.any(proc.use_penalty[idx_mapping_np]):
                return 0
        elif isinstance(proc, BadWordsState):
            if int(proc.num_bad_words.np[idx_mapping_np].max()) > 0:
                return 0
        else:
            return 0
    tb = sampler.thinking_budget_state
    if tb.enabled and np.any(tb.use_thinking_budget[idx_mapping_np]):
        return 0
    states = sampler.sampling_states
    if np.any(states.min_p.np[idx_mapping_np] != 0.0):
        return 0
    temps = states.temperature.np[idx_mapping_np]
    non_greedy = temps != 0.0
    if not np.any(non_greedy):
        return 0
    non_greedy_k = states.top_k.np[idx_mapping_np[non_greedy]]
    if np.any((non_greedy_k < 1) | (non_greedy_k > MAX_TOPK)):
        return 0
    vocab_size = logits.shape[1]
    if not topk_topp_triton.is_supported(vocab_size):
        return 0
    return min(int(non_greedy_k.max()), vocab_size)


def topk_rejection_sample(
    logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seed: torch.Tensor,
    num_speculative_steps: int,
    n_keep: int,
    use_fp64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, vocab_size = logits.shape
    groups = triton.cdiv(vocab_size, _GROUP_SIZE)
    supergroups = triton.cdiv(vocab_size, _SG_SIZE)
    k_pad = max(_MIN_K_PAD, triton.next_power_of_2(n_keep))
    sg_block = max(k_pad, triton.next_power_of_2(supergroups))
    sg_step = _LEVELS_BLOCK // _SG_SIZE
    max_splits = max(1, triton.cdiv(supergroups, sg_step))
    target_blocks = _num_sms(logits.device) * 4
    n_splits = max(
        1,
        min(_MAX_SPLITS, max_splits, triton.cdiv(target_blocks, num_logits)),
    )

    lvl1 = logits.new_empty((num_logits, groups), dtype=torch.float32)
    lvl2 = logits.new_empty((num_logits, supergroups), dtype=torch.float32)
    _topk_levels_kernel[(num_logits, n_splits)](
        logits,
        lvl1,
        lvl2,
        expanded_idx_mapping,
        temperature,
        vocab_size,
        logits.stride(0),
        groups,
        supergroups,
        GROUP=_GROUP_SIZE,
        GROUPS_PER_SG=_GROUPS_PER_SG,
        BLOCK=_LEVELS_BLOCK,
        num_warps=8,
    )

    kept_vals = logits.new_empty((num_logits, k_pad), dtype=torch.float32)
    kept_ids = logits.new_empty((num_logits, k_pad), dtype=torch.int64)
    kept_lse = logits.new_empty((num_logits,), dtype=torch.float32)
    argmax_id = logits.new_empty((num_logits,), dtype=torch.int64)
    # K_PAD == 128 sorts K_PAD * GROUP = 4096 int64 keys per program; 8 warps
    # reduces register pressure and spilling compared to 4 warps.
    select_num_warps = 8 if k_pad >= 128 else 4
    _select_topk_topp_kernel[(num_logits,)](
        logits,
        lvl1,
        lvl2,
        kept_vals,
        kept_ids,
        kept_lse,
        argmax_id,
        expanded_idx_mapping,
        temperature,
        top_k,
        top_p,
        vocab_size,
        logits.stride(0),
        groups,
        supergroups,
        GROUP=_GROUP_SIZE,
        GROUPS_PER_SG=_GROUPS_PER_SG,
        K_PAD=k_pad,
        SG_BLOCK=sg_block,
        num_warps=select_num_warps,
    )

    sampled = draft_sampled.new_empty(
        (num_reqs, num_speculative_steps + 1), dtype=torch.int64
    )
    num_sampled = sampled.new_empty((num_reqs,), dtype=torch.int32)
    _reject_and_resample_topk_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        kept_vals,
        kept_ids,
        kept_lse,
        argmax_id,
        draft_sampled,
        cu_num_logits,
        idx_mapping,
        temperature,
        seed,
        pos,
        K_PAD=k_pad,
        USE_FP64=use_fp64,
        num_warps=1,
    )
    return sampled, num_sampled
