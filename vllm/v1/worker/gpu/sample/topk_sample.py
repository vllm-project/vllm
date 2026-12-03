# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded top-k sampling through AITER on ROCm.

AITER selects candidate token IDs, then one Triton kernel applies per-request
top-k, temperature and top-p before the Gumbel-max draw.
"""

import inspect

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    apply_temperature,
    gumbel_noised_argmax,
)

# Largest per-request top_k the bounded path serves. Selection cost grows with
# k, and beyond this the stock full-vocab kernel is competitive.
BOUNDED_TOPK_MAX = 128


@triton.jit
def _bounded_topk_sample_kernel(
    sampled_ptr,
    logits_ptr,
    logits_stride,
    idx_ptr,
    idx_stride,
    expanded_idx_mapping_ptr,
    top_k_ptr,
    top_p_ptr,
    temp_ptr,
    seeds_ptr,
    pos_ptr,
    KMAX: tl.constexpr,
    KBLOCK: tl.constexpr,
    USE_TOP_P: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    cols = tl.arange(0, KBLOCK)
    in_range = cols < KMAX
    ids = tl.load(idx_ptr + row * idx_stride + cols, mask=in_range, other=0)
    ids = ids.to(tl.int64)
    top_k = tl.load(top_k_ptr + req)
    vals = tl.load(
        logits_ptr + row * logits_stride + ids, mask=in_range, other=float("-inf")
    )
    vals = vals.to(tl.float32)

    temp = tl.load(temp_ptr + req).to(tl.float32)

    # The selector's order is unspecified. Rank by logit and break ties by
    # token ID, matching the full-vocabulary path.
    ids_row = tl.broadcast_to(ids[None, :], (KBLOCK, KBLOCK))
    vals_row = tl.broadcast_to(vals[None, :], (KBLOCK, KBLOCK))
    better = in_range[None, :] & (
        (vals_row > vals[:, None])
        | ((vals_row == vals[:, None]) & (ids_row < ids[:, None]))
    )
    rank = tl.sum(better.to(tl.int32), axis=1)
    live = in_range & (rank < top_k)
    vals = tl.where(live, vals, float("-inf"))

    if USE_TOP_P:
        top_p = tl.load(top_p_ptr + req)
        row_max = tl.max(vals, axis=0)
        weight = tl.where(live, tl.exp(vals - row_max), 0.0)
        weight_row = tl.broadcast_to(weight[None, :], (KBLOCK, KBLOCK))
        above = tl.sum(tl.where(better, weight_row, 0.0), axis=1)
        keep = (above < top_p * tl.sum(weight, axis=0)) | (top_p >= 1.0)
        vals = tl.where(keep, vals, float("-inf"))
        live = live & keep

    seed = tl.load(seeds_ptr + req)
    pos = tl.load(pos_ptr + row)
    value, arg = gumbel_noised_argmax(
        vals,
        ids,
        live,
        seed,
        pos,
        temp,
        IS_DRAFTING=False,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=False,
    )
    sampled = tl.sum(tl.where(cols == arg, ids, 0), axis=0)
    # A completely masked row resolves to the lowest selected token ID, not
    # whichever candidate the selector happened to return first.
    fallback = tl.min(tl.where(in_range, ids, 0x7FFFFFFFFFFFFFFF), axis=0)
    sampled = tl.where(value == float("-inf"), fallback, sampled)
    best = tl.max(vals, axis=0)
    greedy = tl.min(tl.where(vals == best, ids, 0x7FFFFFFFFFFFFFFF), axis=0)
    greedy = tl.where(best == float("-inf"), fallback, greedy)
    tl.store(sampled_ptr + row, tl.where(temp == 0.0, greedy, sampled))


def bounded_topk_available() -> bool:
    from vllm.platforms.rocm import on_gfx942, on_gfx950, on_gfx1250

    if not (on_gfx942() or on_gfx950() or on_gfx1250()):
        return False
    try:
        from aiter.ops.topk_select import topk_select
    except (ImportError, OSError):
        return False
    return "tie" in inspect.signature(topk_select).parameters


def bounded_topk_sample(
    logits: torch.Tensor,  # [num_tokens, vocab_size] bf16/fp16/fp32, unmodified
    max_top_k: int,
    expanded_idx_mapping: torch.Tensor,  # [num_tokens]
    top_k: torch.Tensor,  # [max_num_reqs] int32
    top_p: torch.Tensor | None,  # [max_num_reqs] float32, None if all 1.0
    temperature: torch.Tensor,  # [max_num_reqs]
    seeds: torch.Tensor,  # [max_num_reqs]
    pos: torch.Tensor,  # [num_tokens]
    use_fp64: bool = False,
    scale_logits: bool = False,
) -> torch.Tensor:
    from aiter.ops.topk_select import topk_select

    num_tokens = logits.shape[0]
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    if scale_logits:
        # Selection follows temperature scaling in the full-vocabulary path.
        # Keep the input untouched for raw logprobs.
        select_in = torch.empty_like(logits, dtype=torch.float32).copy_(logits)
        apply_temperature(select_in, expanded_idx_mapping, temperature)
    else:
        select_in = logits if logits.dtype == torch.float32 else logits.float()
    # The existing top-k filter masks NaNs, whereas AITER ranks them first.
    select_in = torch.nan_to_num(select_in, nan=float("-inf"))
    _, idx = topk_select(select_in, max_top_k, tie="low")
    sampled = torch.empty(num_tokens, dtype=torch.int64, device=logits.device)
    _bounded_topk_sample_kernel[(num_tokens,)](
        sampled,
        select_in,
        select_in.stride(0),
        idx,
        idx.stride(0),
        expanded_idx_mapping,
        top_k,
        top_p if top_p is not None else top_k,
        temperature,
        seeds,
        pos,
        KMAX=max_top_k,
        KBLOCK=triton.next_power_of_2(max_top_k),
        USE_TOP_P=top_p is not None,
        USE_FP64=use_fp64,
    )
    return sampled
