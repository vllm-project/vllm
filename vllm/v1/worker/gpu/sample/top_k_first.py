# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative verification on the top-k of soft-capped logits, selected
before the soft-cap.

`soft_cap * tanh(x / soft_cap)`, rounded to the logits dtype, is
non-decreasing, so the k largest capped logits are the capped k largest raw
logits, up to ties: rounding can make distinct raw logits equal after the cap.
The selection keeps the lowest token ids among the capped logits tied at the
k-th place, as `apply_top_k_top_p_triton` does over the full vocabulary. NaN
logits are never kept.

The kernels read the soft-cap from a table over every value of the 16-bit
logits dtype, computed with `apply_soft_cap`, so each kept logit equals the
one the full-vocabulary path computes.
"""

import functools
import math

import torch

from vllm.model_executor.layers.logits_processor import _topk, apply_soft_cap
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.worker.gpu.sample.gumbel import gumbel_block_argmax, tl_rand32
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)

# Columns per row: the largest top-k this path verifies.
MAX_TOP_K = 64


@functools.cache
def _soft_cap_tables(
    dtype: torch.dtype, device: torch.device, soft_cap: float
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """For each bit pattern of a 16-bit float dtype, its soft-capped value and
    the least value capped to the same value (fp32, NaN for NaN). None if the
    capped values ever decrease."""
    if not math.isfinite(soft_cap) or soft_cap <= 0.0:
        return None
    with gpu_sync_allowed():
        bits = torch.arange(2**16, dtype=torch.int32, device=device)
        values = torch.where(bits >= 2**15, bits - 2**16, bits).to(torch.int16)
        values = values.view(dtype)
        capped = apply_soft_cap(values, soft_cap).float()
        is_nan = values.isnan()
        sorted_values, order = values[~is_nan].float().sort()
        sorted_capped = capped[~is_nan][order]
        if bool(sorted_capped.isnan().any()) or bool(
            (sorted_capped[1:] < sorted_capped[:-1]).any()
        ):
            return None
        lo_index = torch.searchsorted(sorted_capped, capped.nan_to_num())
        lo = sorted_values[lo_index.clamp(max=sorted_values.numel() - 1)]
        lo = lo.masked_fill(is_nan, float("nan"))
    return capped, lo


def soft_cap_preserves_order(
    dtype: torch.dtype, device: torch.device, soft_cap: float
) -> bool:
    """Whether select_top_k_soft_capped supports logits of this dtype."""
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    return _soft_cap_tables(dtype, device, soft_cap) is not None


@triton.jit
def _select_top_k_kernel(
    # [num_rows, MAX_K]
    out_logits_ptr,
    out_ids_ptr,
    # [num_rows, vocab_size]
    logits_ptr,
    logits_stride,
    # [num_rows, MAX_K]
    top_ids_ptr,
    top_ids_stride,
    # [2**16]
    capped_table_ptr,
    lo_table_ptr,
    # [num_rows]
    expanded_idx_mapping_ptr,
    # [max_num_reqs]
    top_k_ptr,
    top_p_ptr,
    temperature_ptr,
    vocab_size,
    MAX_K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + row)
    k = tl.load(top_k_ptr + req_state_idx)
    logits_row = logits_ptr + row * logits_stride
    out_ids_row = out_ids_ptr + row * MAX_K
    cols = tl.arange(0, MAX_K)

    # Capped values of the raw top-MAX_K, ranked by (capped desc, column).
    ids = tl.load(top_ids_ptr + row * top_ids_stride + cols).to(tl.int64)
    raw = tl.load(logits_row + ids)
    bits = raw.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    capped = tl.load(capped_table_ptr + bits)
    valid = capped == capped
    before = valid[None, :] & (
        (capped[None, :] > capped[:, None])
        | ((capped[None, :] == capped[:, None]) & (cols[None, :] < cols[:, None]))
    )
    rank = tl.sum(before.to(tl.int32), axis=1)
    kth = tl.max(tl.where(valid & (rank == k - 1), capped, float("-inf")), axis=0)

    # Kept above the k-th: those capped above it, all in the raw top-MAX_K.
    # Without k valid candidates (NaN logits), the valid ones.
    above = valid & (capped > kth)
    num_above = tl.sum(above.to(tl.int32), axis=0)
    slot = tl.cumsum(above.to(tl.int32), axis=0) - 1
    tl.store(out_ids_row + slot, ids, mask=above)
    has_kth = tl.sum(valid.to(tl.int32), axis=0) >= k
    end = tl.where(has_kth, k, num_above)

    # The rest: the lowest ids capped to the k-th, which are the raw logits in
    # [lo, hi), or [lo, +inf] when nothing caps above the k-th.
    lo = tl.min(
        tl.where(valid & (capped == kth), tl.load(lo_table_ptr + bits), float("inf")),
        axis=0,
    )
    hi = tl.min(tl.where(above, raw.to(tl.float32), float("inf")), axis=0)
    num_ids = num_above
    offset = 0
    while (num_ids < end) & (offset < vocab_size):
        block = offset + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        values = tl.load(logits_row + block, mask=mask, other=0).to(tl.float32)
        in_range = mask & (values >= lo) & ((values < hi) | (num_above == 0))
        in_range = in_range.to(tl.int32)
        num_in_range = tl.sum(in_range, axis=0)
        if num_in_range > 0:
            block_slot = num_ids + tl.cumsum(in_range, axis=0) - 1
            tl.store(
                out_ids_row + block_slot,
                block,
                mask=(in_range > 0) & (block_slot < end),
            )
            num_ids += num_in_range
        offset += BLOCK_SIZE
    tl.debug_barrier()

    # Soft-cap, temperature (as _temperature_kernel) and top-p on the kept.
    kept = cols < end
    ids = tl.load(out_ids_row + cols, mask=kept, other=0)
    raw = tl.load(logits_row + ids, mask=kept, other=0)
    bits = raw.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    logits = tl.load(capped_table_ptr + bits)
    temperature = tl.load(temperature_ptr + req_state_idx).to(tl.float32)
    if temperature != 0.0 and temperature != 1.0:
        logits = logits / temperature
    logits = tl.where(kept, logits, float("-inf"))

    # Fewest most probable logits reaching top_p, lowest ids first among ties.
    top_p = tl.load(top_p_ptr + req_state_idx)
    probs = tl.exp(logits - tl.max(logits, axis=0))
    probs = probs / tl.sum(probs, axis=0)
    before = kept[None, :] & (
        (logits[None, :] > logits[:, None])
        | ((logits[None, :] == logits[:, None]) & (ids[None, :] < ids[:, None]))
    )
    mass_before = tl.sum(tl.where(before, probs[None, :], 0.0), axis=1)
    kept &= (mass_before < top_p) | (top_p >= 1.0)

    tl.store(out_logits_ptr + row * MAX_K + cols, tl.where(kept, logits, float("-inf")))
    tl.store(out_ids_row + cols, ids)


def _select_top_k_torch(
    logits: torch.Tensor,
    top_ids: torch.Tensor,
    tables: tuple[torch.Tensor, torch.Tensor],
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    temperature: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """_select_top_k_kernel on CPU, per row; for tests."""
    capped_table, lo_table = tables
    num_rows = logits.shape[0]
    cols = torch.arange(MAX_TOP_K)
    out_logits = torch.full((num_rows, MAX_TOP_K), float("-inf"))
    out_ids = torch.zeros(num_rows, MAX_TOP_K, dtype=torch.int64)

    def table(values: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        return values[raw.view(torch.int16).long() & 0xFFFF]

    for row in range(num_rows):
        k, p, temp = int(top_k[row]), float(top_p[row]), float(temperature[row])
        ids = top_ids[row].long()
        raw = logits[row, ids]
        capped = table(capped_table, raw)
        valid = ~capped.isnan()
        ranked = cols[valid][capped[valid].sort(descending=True, stable=True)[1]]
        if len(ranked) >= k:
            kth = capped[ranked[k - 1]]
            above = valid & (capped > kth)
            lo = table(lo_table, raw)[valid & (capped == kth)].min()
            hi = raw[above].float().min() if above.any() else torch.tensor(torch.inf)
            values = logits[row].float()
            in_range = (values >= lo) & ((values < hi) | ~above.any())
            group = in_range.nonzero().flatten()[: k - int(above.sum())]
            kept_ids = torch.cat([ids[above], group])
        else:
            kept_ids = ids[valid]

        num_kept = len(kept_ids)
        x = table(capped_table, logits[row, kept_ids])
        if temp not in (0.0, 1.0):
            x = x / temp
        order = sorted(range(num_kept), key=lambda i: (-float(x[i]), int(kept_ids[i])))
        probs = x.softmax(dim=0)
        mass = 0.0
        for i in order:
            if mass < p or p >= 1.0:
                out_logits[row, i] = x[i]
            mass += float(probs[i])
        out_ids[row, :num_kept] = kept_ids
    return out_logits, out_ids


def select_top_k_soft_capped(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    temperature: torch.Tensor,
    soft_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's top-k of the soft-capped logits, with temperature and top-p.

    Args:
        logits: [num_rows, vocab_size] raw logits, bf16 or fp16.
        expanded_idx_mapping: [num_rows] request state of each row.
        top_k: [max_num_reqs] k of each request, from 1 to MAX_TOP_K.
        top_p: [max_num_reqs] top-p of each request.
        temperature: [max_num_reqs] nonzero temperature of each request.
        soft_cap: The soft-cap of the logits.

    Returns:
        ([num_rows, MAX_TOP_K] fp32 logits, masked to -inf outside the top-k
        and top-p, [num_rows, MAX_TOP_K] token ids of those columns).

    """
    tables = _soft_cap_tables(logits.dtype, logits.device, soft_cap)
    assert tables is not None
    _, top_ids = _topk(logits, MAX_TOP_K)
    if logits.device.type == "cpu":
        return _select_top_k_torch(
            logits,
            top_ids,
            tables,
            top_k[expanded_idx_mapping],
            top_p[expanded_idx_mapping],
            temperature[expanded_idx_mapping],
        )
    num_rows, vocab_size = logits.shape
    out_logits = logits.new_empty(num_rows, MAX_TOP_K, dtype=torch.float32)
    out_ids = logits.new_empty(num_rows, MAX_TOP_K, dtype=torch.int64)
    _select_top_k_kernel[(num_rows,)](
        out_logits,
        out_ids,
        logits,
        logits.stride(0),
        top_ids,
        top_ids.stride(0),
        *tables,
        expanded_idx_mapping,
        top_k,
        top_p,
        temperature,
        vocab_size,
        MAX_K=MAX_TOP_K,
        BLOCK_SIZE=8192,
        num_warps=8,
    )
    return out_logits, out_ids


@triton.jit
def _verify_kernel(
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    num_sampled_ptr,
    # [num_logits, MAX_K]
    logits_ptr,
    ids_ptr,
    # [num_logits]
    draft_sampled_ptr,
    # [max_num_reqs, num_draft_logit_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_logits_row_mapping_ptr,
    # [max_num_reqs, num_draft_logit_steps]
    draft_lse_ptr,
    draft_lse_stride_0,
    num_draft_logit_steps,
    draft_vocab_size,
    pos_ptr,
    expanded_idx_mapping_ptr,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_reqs]
    idx_mapping_ptr,
    # [max_num_reqs]
    temp_ptr,
    seed_ptr,
    MAX_K: tl.constexpr,
    USE_FP64: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    req_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    cols = tl.arange(0, MAX_K)
    if HAS_DRAFT_LOGITS:
        draft_row = tl.maximum(
            draft_logits_row(req_state_idx, draft_logits_row_mapping_ptr), 0
        )
    else:
        draft_row = tl.zeros((), tl.int64)

    # Accept while p(draft) / q(draft) > u. Slots >= num_draft_logit_steps
    # (e.g. prompt lookup extensions) are one-hot drafts with q(draft) = 1.
    accepted = tl.zeros((), tl.int64)
    verifying = True
    for i in range(end_idx - start_idx - 1):
        logit_idx = start_idx + i
        draft = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int64)
        verifying &= draft >= 0
        if verifying:
            logits = tl.load(logits_ptr + logit_idx * MAX_K + cols)
            ids = tl.load(ids_ptr + logit_idx * MAX_K + cols)
            max_logit = tl.max(logits, axis=0)
            sumexp = tl.where(
                max_logit > float("-inf"), tl.sum(tl.exp(logits - max_logit)), 0.0
            )
            lse = max_logit + tl.log(sumexp)
            target_logit = tl.max(tl.where(ids == draft, logits, float("-inf")), axis=0)
            target_log_prob = target_logit - lse
            draft_log_prob = 0.0
            if HAS_DRAFT_LOGITS:  # noqa: SIM102
                if i < num_draft_logit_steps:
                    draft_in_vocab = (draft >= 0) & (draft < draft_vocab_size)
                    d_raw = tl.load(
                        draft_logits_ptr
                        + draft_row * draft_logits_stride_0
                        + i * draft_logits_stride_1
                        + draft,
                        mask=draft_in_vocab,
                        other=float("-inf"),
                    ).to(tl.float32)
                    d_lse = tl.load(
                        draft_lse_ptr + draft_row * draft_lse_stride_0 + i
                    ).to(tl.float32)
                    draft_log_prob = d_raw / temp - d_lse
            pos = tl.load(pos_ptr + logit_idx)
            u = tl_rand32(seed, pos, includes_zero=False)
            verifying = target_log_prob > tl.log(u) + draft_log_prob
            accepted += verifying
            tl.store(sampled_ptr + req_idx * sampled_stride + i, draft)

    # As _resample_kernel: the bonus token, or the residual of a rejected
    # draft, with the Gumbel noise of each token id. Outside the target's top-k,
    # p(x) = 0 so max(p(x) - q(x), 0) = 0 and only these MAX_K tokens can win.
    logit_idx = start_idx + accepted
    is_bonus = logit_idx == end_idx - 1
    rejected = tl.load(draft_sampled_ptr + logit_idx + 1, mask=not is_bonus, other=-1)
    logits = tl.load(logits_ptr + logit_idx * MAX_K + cols)
    ids = tl.load(ids_ptr + logit_idx * MAX_K + cols)
    if (not is_bonus) and (rejected >= 0):
        if HAS_DRAFT_LOGITS:
            if accepted < num_draft_logit_steps:
                t_max = tl.max(logits, axis=0)
                t_sumexp = tl.where(
                    t_max > float("-inf"), tl.sum(tl.exp(logits - t_max)), 0.0
                )
                t_lse = t_max + tl.log(t_sumexp)
                t_log_probs = logits - t_lse
                valid_col = (
                    (logits > float("-inf")) & (ids >= 0) & (ids < draft_vocab_size)
                )
                d_raw = tl.load(
                    draft_logits_ptr
                    + draft_row * draft_logits_stride_0
                    + accepted * draft_logits_stride_1
                    + ids,
                    mask=valid_col,
                    other=float("-inf"),
                ).to(tl.float32)
                d_lse = tl.load(
                    draft_lse_ptr + draft_row * draft_lse_stride_0 + accepted
                ).to(tl.float32)
                d_log_probs = d_raw / temp - d_lse
                ratio = tl.exp(d_log_probs - t_log_probs)
                residual = tl.where(
                    (logits > float("-inf")) & (ratio < 1.0),
                    t_log_probs + tldevice.log1p(-ratio),
                    float("-inf"),
                ).to(tl.float32)
                has_any = tl.max(residual, axis=0) > float("-inf")
                logits = tl.where(
                    has_any,
                    residual,
                    tl.where(ids == rejected, float("-inf"), logits),
                )
            else:
                logits = tl.where(ids == rejected, float("-inf"), logits)
        else:
            logits = tl.where(ids == rejected, float("-inf"), logits)
    _, idx = gumbel_block_argmax(
        logits,
        ids,
        cols < MAX_K,
        logit_idx,
        expanded_idx_mapping_ptr,
        temp_ptr,
        seed_ptr,
        pos_ptr,
        None,
        0,
        0,
        None,
        None,
        0,
        None,
        MAX_K,
        IS_DRAFTING=False,
        APPLY_TEMPERATURE=False,
        USE_FP64=USE_FP64,
    )
    token = tl.sum(tl.where(cols == idx, ids, 0), axis=0)
    tl.store(sampled_ptr + req_idx * sampled_stride + accepted, token)
    tl.store(num_sampled_ptr + req_idx, (accepted + 1).to(tl.int32))


def verify_top_k(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    draft_sampled: torch.Tensor,
    pos: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    num_speculative_steps: int,
    use_fp64: bool = False,
    draft_logits_cache: DraftLogitsCache | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """rejection_sample for one-hot or hybrid probabilistic drafts and
    non-greedy requests, on the columns select_top_k_soft_capped returns.

    Returns:
        ([num_reqs, num_speculative_steps + 1] token ids, [num_reqs] number of
        them sampled).

    """
    num_reqs = idx_mapping.shape[0]
    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    draft_logits = None
    draft_logits_row_mapping = None
    draft_lse = None
    draft_logits_stride_0 = 0
    draft_logits_stride_1 = 0
    draft_lse_stride_0 = 0
    num_draft_logit_steps = 0
    draft_vocab_size = 0
    if draft_logits_cache is not None:
        draft_logits = draft_logits_cache.values
        draft_logits_row_mapping = draft_logits_cache.row_mapping
        draft_lse = draft_logits_cache.logsumexp
        draft_logits_stride_0 = draft_logits.stride(0)
        draft_logits_stride_1 = draft_logits.stride(1)
        draft_lse_stride_0 = draft_lse.stride(0)
        num_draft_logit_steps = draft_logits.shape[1]
        draft_vocab_size = draft_logits.shape[2]
    _verify_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        logits,
        token_ids,
        draft_sampled,
        draft_logits,
        draft_logits_stride_0,
        draft_logits_stride_1,
        draft_logits_row_mapping,
        draft_lse,
        draft_lse_stride_0,
        num_draft_logit_steps,
        draft_vocab_size,
        pos,
        expanded_idx_mapping,
        cu_num_logits,
        idx_mapping,
        temperature,
        seed,
        MAX_K=MAX_TOP_K,
        USE_FP64=use_fp64,
        HAS_DRAFT_LOGITS=draft_logits is not None,
        num_warps=1,
    )
    return sampled, num_sampled
