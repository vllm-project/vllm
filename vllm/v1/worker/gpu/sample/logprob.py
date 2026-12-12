# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import torch
import torch.nn.functional as F

from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS, SamplingParams
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, UvaBackedTensor

# Upper bound on the topk kernel's per-iteration gather width.
_MAX_TOPK_BLOCK = 1024


@triton.jit
def _online_softmax_rank_loop(
    row_ptr,
    start,
    step,
    vocab_size,
    sampled_x,
    COMPUTE_RANK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    m = float("-inf")
    se = 0.0
    rank = 0
    for base in range(start, vocab_size, step):
        block = base + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        x = tl.load(row_ptr + block, mask=mask, other=float("-inf"))
        if COMPUTE_RANK:
            rank += tl.sum(((x >= sampled_x) & mask).to(tl.int32))
        xf = x.to(tl.float32)
        new_m = tl.maximum(m, tl.max(xf, axis=0))
        safe_m = tl.where(new_m == float("-inf"), 0.0, new_m)
        scale = tl.where(new_m == m, 1.0, tl.exp(m - safe_m))
        se = se * scale + tl.sum(tl.exp(xf - safe_m), axis=0)
        m = new_m
    return m, se, rank


@triton.jit
def _gather_logprobs(
    output_ptr,
    row_ptr,
    topk_ids_ptr,
    topk_ids_stride,
    req_idx,
    lse,
    topk,
    TOPK_BLOCK_SIZE: tl.constexpr,
):
    out_row_ptr = output_ptr + req_idx * topk
    ids_row_ptr = topk_ids_ptr + req_idx * topk_ids_stride
    for j in range(0, topk, TOPK_BLOCK_SIZE):
        k_offset = j + tl.arange(0, TOPK_BLOCK_SIZE)
        k_mask = k_offset < topk
        topk_ids = tl.load(ids_row_ptr + k_offset, mask=k_mask, other=0).to(tl.int64)
        logits = tl.load(row_ptr + topk_ids, mask=k_mask).to(tl.float32)
        tl.store(out_row_ptr + k_offset, logits - lse, mask=k_mask)


@triton.jit
def _topk_log_softmax_kernel(
    output_ptr,
    ranks_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    topk_ids_stride,
    sampled_ids_ptr,
    topk,
    vocab_size,
    COMPUTE_RANK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TOPK_BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + req_idx * logits_stride
    if COMPUTE_RANK:
        sampled_id = tl.load(sampled_ids_ptr + req_idx).to(tl.int64)
        sampled_x = tl.load(row_ptr + sampled_id)
    else:
        sampled_x = 0.0

    # NOTE(woosuk): Make sure that logits and all following operations use FP32.
    m, se, rank = _online_softmax_rank_loop(
        row_ptr, 0, BLOCK_SIZE, vocab_size, sampled_x, COMPUTE_RANK, BLOCK_SIZE
    )
    if COMPUTE_RANK:
        tl.store(ranks_ptr + req_idx, rank)

    _gather_logprobs(
        output_ptr,
        row_ptr,
        topk_ids_ptr,
        topk_ids_stride,
        req_idx,
        m + tl.log(se),
        topk,
        TOPK_BLOCK_SIZE=TOPK_BLOCK_SIZE,
    )


@triton.jit
def _topk_log_softmax_partial_kernel(
    part_mse_ptr,
    part_rank_ptr,
    logits_ptr,
    logits_stride,
    sampled_ids_ptr,
    vocab_size,
    plane_stride,
    SPLITS: tl.constexpr,
    COMPUTE_RANK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    split_idx = tl.program_id(1)
    row_ptr = logits_ptr + req_idx * logits_stride
    if COMPUTE_RANK:
        sampled_id = tl.load(sampled_ids_ptr + req_idx).to(tl.int64)
        sampled_x = tl.load(row_ptr + sampled_id)
    else:
        sampled_x = 0.0

    m, se, rank = _online_softmax_rank_loop(
        row_ptr,
        split_idx * BLOCK_SIZE,
        SPLITS * BLOCK_SIZE,
        vocab_size,
        sampled_x,
        COMPUTE_RANK,
        BLOCK_SIZE,
    )
    out_idx = req_idx * SPLITS + split_idx
    tl.store(part_mse_ptr + out_idx, m)
    tl.store(part_mse_ptr + plane_stride + out_idx, se)
    if COMPUTE_RANK:
        tl.store(part_rank_ptr + out_idx, rank)


@triton.jit
def _topk_log_softmax_finalize_kernel(
    output_ptr,
    ranks_ptr,
    part_mse_ptr,
    part_rank_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    topk_ids_stride,
    topk,
    plane_stride,
    SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    COMPUTE_RANK: tl.constexpr,
    TOPK_BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    s_offs = tl.arange(0, SPLITS_POW2)
    s_mask = s_offs < SPLITS
    base = req_idx * SPLITS + s_offs

    pm = tl.load(part_mse_ptr + base, mask=s_mask, other=float("-inf"))
    pse = tl.load(part_mse_ptr + plane_stride + base, mask=s_mask, other=0.0)
    max_val = tl.max(pm, axis=0)
    safe_m = tl.where(max_val == float("-inf"), 0.0, max_val)
    lse = max_val + tl.log(tl.sum(pse * tl.exp(pm - safe_m), axis=0))

    if COMPUTE_RANK:
        pr = tl.load(part_rank_ptr + base, mask=s_mask, other=0)
        tl.store(ranks_ptr + req_idx, tl.sum(pr, axis=0).to(tl.int64))

    _gather_logprobs(
        output_ptr,
        logits_ptr + req_idx * logits_stride,
        topk_ids_ptr,
        topk_ids_stride,
        req_idx,
        lse,
        topk,
        TOPK_BLOCK_SIZE=TOPK_BLOCK_SIZE,
    )


@triton.jit
def _ranks_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    token_ids_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + req_idx * logits_stride

    token_id = tl.load(token_ids_ptr + req_idx).to(tl.int64)
    x = tl.load(row_ptr + token_id)

    n = 0
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(row_ptr + block, mask=mask, other=float("-inf"))
        n += tl.sum(((logits >= x) & mask).to(tl.int32))
    tl.store(output_ptr + req_idx, n)


def _compute_token_logprobs_impl(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    # NOTE(woosuk): To save GPU memory, we do not materialize the full
    # [batch_size, vocab_size] logprobs tensor. The kernel computes
    # online max + logsumexp (and optionally sampled-token rank) in one pass
    # and only emits logprobs at `token_ids`.
    batch_size, vocab_size = logits.shape
    num_logprobs = token_ids.shape[1]
    compute_rank = sampled_token_ids is not None
    logprobs = logits.new_empty((batch_size, num_logprobs), dtype=torch.float32)
    ranks = (
        torch.empty(batch_size, dtype=torch.int64, device=logits.device)
        if compute_rank
        else None
    )
    if batch_size == 0:
        return logprobs, ranks

    # Cap the kernel's per-iteration width so very large num_logprobs requests
    # stream the gather in bounded-size chunks, avoiding excessive mem use.
    topk_block_size = (
        min(triton.next_power_of_2(num_logprobs), _MAX_TOPK_BLOCK)
        if num_logprobs > 0
        else 1
    )
    sampled_arg = sampled_token_ids if sampled_token_ids is not None else token_ids
    ranks_arg = ranks if ranks is not None else logprobs

    # Split-vocab 2-stage reduction saturates SMs when batch_size is small.
    if batch_size <= 64 and vocab_size >= 32768:
        splits = 16 if batch_size <= 8 else (8 if batch_size <= 32 else 4)
        plane_stride = batch_size * splits
        part_mse = torch.empty(
            (2, batch_size, splits), dtype=torch.float32, device=logits.device
        )
        part_rank = (
            torch.empty((batch_size, splits), dtype=torch.int32, device=logits.device)
            if compute_rank
            else part_mse
        )
        _topk_log_softmax_partial_kernel[(batch_size, splits)](
            part_mse,
            part_rank,
            logits,
            logits.stride(0),
            sampled_arg,
            vocab_size,
            plane_stride,
            SPLITS=splits,
            COMPUTE_RANK=compute_rank,
            BLOCK_SIZE=4096,
            num_warps=4,
        )
        _topk_log_softmax_finalize_kernel[(batch_size,)](
            logprobs,
            ranks_arg,
            part_mse,
            part_rank,
            logits,
            logits.stride(0),
            token_ids,
            token_ids.stride(0),
            num_logprobs,
            plane_stride,
            SPLITS=splits,
            SPLITS_POW2=triton.next_power_of_2(splits),
            COMPUTE_RANK=compute_rank,
            TOPK_BLOCK_SIZE=topk_block_size,
            num_warps=1,
        )
        return logprobs, ranks

    block_size = min(max(triton.next_power_of_2(vocab_size), 1024), 8192)
    num_warps = 8 if block_size >= 4096 else 4
    _topk_log_softmax_kernel[(batch_size,)](
        logprobs,
        ranks_arg,
        logits,
        logits.stride(0),
        token_ids,
        token_ids.stride(0),
        sampled_arg,
        num_logprobs,
        vocab_size,
        COMPUTE_RANK=compute_rank,
        BLOCK_SIZE=block_size,
        TOPK_BLOCK_SIZE=topk_block_size,
        num_warps=num_warps,
    )
    return logprobs, ranks


def compute_token_logprobs(
    logits: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    logprobs, _ = _compute_token_logprobs_impl(logits, token_ids)
    return logprobs


def compute_topk_scores(
    logits: torch.Tensor,
    num_logprobs: int,
    sampled_token_ids: torch.Tensor,
    cu_num_logits: list[int] | torch.Tensor | None = None,
    logprob_token_ids_state: "LogprobTokenIdsState | None" = None,
    expanded_idx_mapping: torch.Tensor | None = None,
    max_per_req_token_ids: int = 0,
    logits_mode: bool = False,
) -> LogprobsTensors:
    assert num_logprobs >= 0
    batch_size, vocab_size = logits.shape
    token_ranks: torch.Tensor | None = None

    if max_per_req_token_ids == 0:
        # Fast path: no request asked for custom logprob_token_ids.
        logprob_token_ids = sampled_token_ids.unsqueeze(-1)
        if num_logprobs > 0:
            topk_indices = torch.topk(logits, num_logprobs, dim=-1).indices
            logprob_token_ids = torch.cat((logprob_token_ids, topk_indices), dim=1)
        if logits_mode:
            scores = logits.gather(-1, logprob_token_ids).to(torch.float32)
        else:
            scores, token_ranks = _compute_token_logprobs_impl(
                logits, logprob_token_ids, sampled_token_ids
            )
    else:
        # Some requests specified logprob_token_ids. Build the [batch_size,
        # 1 + max_cols] token_ids matrix and validity mask on the GPU via a
        # single triton kernel, overriding the topk columns with per-request
        # tokens where applicable.
        assert logprob_token_ids_state is not None
        assert expanded_idx_mapping is not None

        if num_logprobs > 0:
            topk_token_ids = torch.topk(logits, num_logprobs, dim=-1).indices
            topk_token_ids = topk_token_ids.to(torch.int32)
        else:
            # This tensor just used as an int32 pointer, data not accessed.
            topk_token_ids = logprob_token_ids_state.token_ids.gpu

        num_cols = max(num_logprobs, max_per_req_token_ids)
        logprob_token_ids = sampled_token_ids.new_zeros((batch_size, 1 + num_cols))
        valid_mask = torch.zeros_like(logprob_token_ids, dtype=torch.bool)
        _fill_logprob_token_ids_kernel[(batch_size,)](
            logprob_token_ids,
            logprob_token_ids.stride(0),
            valid_mask,
            valid_mask.stride(0),
            sampled_token_ids,
            topk_token_ids,
            topk_token_ids.stride(0),
            expanded_idx_mapping,
            logprob_token_ids_state.num_token_ids.gpu,
            logprob_token_ids_state.token_ids.gpu,
            logprob_token_ids_state.token_ids.gpu.stride(0),
            NUM_TOPK=num_logprobs,
            PADDED_COLS=triton.next_power_of_2(num_cols),
        )
        if logits_mode:
            scores = logits.gather(-1, logprob_token_ids).to(torch.float32)
        else:
            scores, token_ranks = _compute_token_logprobs_impl(
                logits, logprob_token_ids, sampled_token_ids
            )
        scores = scores.masked_fill(~valid_mask, float("-inf"))

    if token_ranks is None:
        token_ranks = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
        if batch_size > 0:
            _ranks_kernel[(batch_size,)](
                token_ranks,
                logits,
                logits.stride(0),
                sampled_token_ids,
                vocab_size,
                BLOCK_SIZE=8192,
            )
    is_tensor = isinstance(cu_num_logits, torch.Tensor)
    return LogprobsTensors(
        logprob_token_ids=logprob_token_ids,
        logprobs=scores,
        selected_token_ranks=token_ranks,
        cu_num_generated_tokens=None if is_tensor else cu_num_logits,
        cu_num_generated_tokens_tensor=cu_num_logits if is_tensor else None,
    )


@triton.jit
def _fill_logprob_token_ids_kernel(
    # [batch_size, 1 + num_cols]
    out_token_ids_ptr,
    out_token_ids_stride,
    # [batch_size, 1 + num_cols]
    out_valid_mask_ptr,
    out_valid_mask_stride,
    sampled_token_ids_ptr,  # [batch_size]
    topk_indices_ptr,  # [batch_size, NUM_TOPK] (unused when NUM_TOPK == 0)
    topk_indices_stride,
    expanded_idx_mapping_ptr,  # [batch_size] -> req_state_idx
    num_per_req_token_ids_ptr,  # [max_num_reqs]
    per_req_token_ids_ptr,  # [max_num_reqs, MAX_LOGPROB_TOKEN_IDS]
    per_req_token_ids_stride,
    NUM_TOPK: tl.constexpr,
    PADDED_COLS: tl.constexpr,
):
    batch_idx = tl.program_id(0)

    # Column 0: always the sampled token, always valid.
    sampled = tl.load(sampled_token_ids_ptr + batch_idx)
    tl.store(out_token_ids_ptr + batch_idx * out_token_ids_stride, sampled)
    tl.store(out_valid_mask_ptr + batch_idx * out_valid_mask_stride, 1)

    req_state_idx = tl.load(expanded_idx_mapping_ptr + batch_idx)
    num_custom = tl.load(num_per_req_token_ids_ptr + req_state_idx)

    col = tl.arange(0, PADDED_COLS)
    tid_base = out_token_ids_ptr + batch_idx * out_token_ids_stride + 1
    mask_base = out_valid_mask_ptr + batch_idx * out_valid_mask_stride + 1

    if num_custom > 0:
        # Override topk with per-request custom tokens.
        src = per_req_token_ids_ptr + req_state_idx * per_req_token_ids_stride
        valid = col < num_custom
    else:
        # Fill with topk indices (no-op when NUM_TOPK == 0).
        src = topk_indices_ptr + batch_idx * topk_indices_stride
        valid = col < NUM_TOPK

    tokens = tl.load(src + col, mask=valid, other=0).to(tl.int64)
    tl.store(tid_base + col, tokens, mask=valid)
    tl.store(mask_base + col, tl.full([PADDED_COLS], 1, tl.int1), mask=valid)


class LogprobTokenIdsState:
    """Per-request override of which token ids' logprobs to return.

    See `SamplingParams.logprob_token_ids`.
    """

    def __init__(self, max_num_reqs: int, device: torch.device):
        self.max_num_reqs = max_num_reqs
        self.num_token_ids = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        self.token_ids = StagedWriteTensor(
            (max_num_reqs, MAX_LOGPROB_TOKEN_IDS),
            dtype=torch.int32,
            device=device,
        )

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        token_ids = sampling_params.logprob_token_ids
        if not token_ids:
            self.num_token_ids.np[req_idx] = 0
            return
        n = len(token_ids)
        if n > MAX_LOGPROB_TOKEN_IDS:
            raise ValueError(
                f"Too many logprob_token_ids: {n}. The max is {MAX_LOGPROB_TOKEN_IDS}."
            )
        self.num_token_ids.np[req_idx] = n
        self.token_ids.stage_write(req_idx, 0, token_ids)

    def apply_staged_writes(self) -> None:
        self.num_token_ids.copy_to_uva()
        self.token_ids.apply_write()

    def max_num_token_ids(self, idx_mapping_np: np.ndarray) -> int:
        return int(self.num_token_ids.np[idx_mapping_np].max(initial=0))


def concat_logprob_stashes(
    parts: list[LogprobsTensors], cu_num_generated_tokens: list[int]
) -> LogprobsTensors:
    """Join the logprobs stashed for the requests committing this step.

    Each stash is as wide as the widest logprobs request in the batch at the
    step that request converged, so stashes from different steps can differ
    in width. Pad the narrow ones the way compute_topk_scores pads a mixed
    batch: token id 0 at -inf, which the output processor never reports.
    """
    width = max(p.logprob_token_ids.shape[1] for p in parts)

    def pad(t: torch.Tensor, value: float) -> torch.Tensor:
        return F.pad(t, (0, width - t.shape[1]), value=value)

    return LogprobsTensors(
        logprob_token_ids=torch.cat([pad(p.logprob_token_ids, 0) for p in parts]),
        logprobs=torch.cat([pad(p.logprobs, float("-inf")) for p in parts]),
        selected_token_ranks=torch.cat([p.selected_token_ranks for p in parts]),
        cu_num_generated_tokens=cu_num_generated_tokens,
    )


def masked_stash_write(
    stash: LogprobsTensors,
    slots: torch.Tensor,
    keep: torch.Tensor,
    new: LogprobsTensors,
) -> None:
    """Write `new` ([n * W] rows) into the per-slot stash where `keep`.

    The PyTorch counterpart of DiffusionGemma's `stash_converged_logprobs`.
    """
    n = slots.shape[0]
    pad = stash.logprobs.shape[-1] - new.logprobs.shape[1]
    ids = F.pad(new.logprob_token_ids.to(torch.int64), (0, pad))
    lps = F.pad(new.logprobs, (0, pad), value=float("-inf"))
    ranks = new.selected_token_ranks.to(torch.int64).view(n, -1)
    W = ranks.shape[1]
    for buf, rows in (
        (stash.logprob_token_ids, ids.view(n, W, -1)),
        (stash.logprobs, lps.view(n, W, -1)),
        (stash.selected_token_ranks, ranks),
    ):
        mask = keep.view(n, *[1] * (rows.dim() - 1))
        buf[slots, :W] = torch.where(mask, rows, buf[slots, :W])
