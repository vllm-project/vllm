# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS, SamplingParams
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, UvaBackedTensor

# Upper bound on the topk kernel's per-iteration gather width.
_MAX_TOPK_BLOCK = 1024


@triton.jit
def _topk_log_softmax_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    topk_ids_stride,
    topk,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    TOPK_BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + req_idx * logits_stride

    max_val = float("-inf")
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=float("-inf"))
        max_val = tl.max(tl.maximum(logits, max_val))
    max_val = max_val.to(tl.float32)

    se = 0.0
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=0.0)
        # NOTE(woosuk): Make sure that logits and all following operations use FP32.
        logits = logits.to(tl.float32)
        e = tl.exp(logits - max_val)
        e = tl.where(block < vocab_size, e, 0.0)
        se += tl.sum(e)
    lse = tl.log(se)

    for j in range(0, topk, TOPK_BLOCK_SIZE):
        k_offset = j + tl.arange(0, TOPK_BLOCK_SIZE)
        k_mask = k_offset < topk
        topk_ids = tl.load(
            topk_ids_ptr + req_idx * topk_ids_stride + k_offset, mask=k_mask, other=0
        )
        logits = tl.load(row_ptr + topk_ids, mask=k_mask)
        logits = logits.to(tl.float32)
        o = logits - max_val - lse
        tl.store(output_ptr + req_idx * topk + k_offset, o, mask=k_mask)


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

    token_id = tl.load(token_ids_ptr + req_idx)
    x = tl.load(row_ptr + token_id)

    n = 0
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=float("-inf"))
        n += tl.sum(((logits >= x) & (block < vocab_size)).to(tl.int32))
    tl.store(output_ptr + req_idx, n)


@triton.jit
def _logprob_token_ranks_kernel(
    output_ptr,
    output_stride,
    logits_ptr,
    logits_stride,
    token_ids_ptr,
    token_ids_stride,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0).to(tl.int64)
    token_idx = tl.program_id(1).to(tl.int64)
    row_ptr = logits_ptr + req_idx * logits_stride

    token_id = tl.load(token_ids_ptr + req_idx * token_ids_stride + token_idx)
    x = tl.load(row_ptr + token_id)

    n = 0
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=float("-inf"))
        n += tl.sum((logits >= x).to(tl.int32))
    tl.store(output_ptr + req_idx * output_stride + token_idx, n)


def compute_token_logprobs(
    logits: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    # NOTE(woosuk): To save GPU memory, we do not materialize the full
    # [batch_size, vocab_size] logprobs tensor. The kernel computes
    # max + logsumexp per row and only emits logprobs at `token_ids`.
    batch_size, vocab_size = logits.shape
    if envs.VLLM_BATCH_INVARIANT and (
        logits.dtype != torch.float32 or logits.stride() != (vocab_size, 1)
    ):
        # The kernel's reduction order follows input dtype and row-stride
        # divisibility, so always run on contiguous FP32 logits.
        logits = torch.empty_like(
            logits, dtype=torch.float32, memory_format=torch.contiguous_format
        ).copy_(logits)
    token_ids = token_ids.to(torch.int64)
    num_logprobs = token_ids.shape[1]
    logprobs = logits.new_empty((batch_size, num_logprobs), dtype=torch.float32)
    # Cap the kernel's per-iteration width so very large num_logprobs requests
    # stream the gather in bounded-size chunks, avoiding excessive mem use.
    topk_block_size = min(triton.next_power_of_2(num_logprobs), _MAX_TOPK_BLOCK)
    _topk_log_softmax_kernel[(batch_size,)](
        logprobs,
        logits,
        logits.stride(0),
        token_ids,
        token_ids.stride(0),
        num_logprobs,
        vocab_size,
        BLOCK_SIZE=1024,
        TOPK_BLOCK_SIZE=topk_block_size,
    )
    return logprobs


def compute_logprob_token_ranks(
    logits: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    batch_size, vocab_size = logits.shape
    num_token_ids = token_ids.shape[1]
    ranks = torch.empty_like(token_ids, dtype=torch.int64)
    _logprob_token_ranks_kernel[(batch_size, num_token_ids)](
        ranks,
        ranks.stride(0),
        logits,
        logits.stride(0),
        token_ids,
        token_ids.stride(0),
        vocab_size,
        BLOCK_SIZE=8192,
    )
    return ranks


def _drop_sampled_token_from_topk(
    topk_token_ids: torch.Tensor,
    sampled_token_ids: torch.Tensor,
    num_logprobs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    is_sampled = topk_token_ids == sampled_token_ids.unsqueeze(-1)
    first_match = is_sampled.cumsum(dim=-1) == 1
    remove_mask = is_sampled & first_match
    sort_keys = remove_mask.to(torch.int8)
    _, perm = sort_keys.sort(dim=-1, stable=True)
    topk_ranks = torch.arange(
        1, topk_token_ids.shape[1] + 1, device=topk_token_ids.device
    ).expand_as(topk_token_ids)
    n_keep = min(num_logprobs, topk_token_ids.shape[1] - 1)
    return (
        topk_token_ids.gather(1, perm)[:, :n_keep],
        topk_ranks.gather(1, perm)[:, :n_keep],
    )


def _topk_token_ids(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Ids of the `k` largest logits in each row, largest first.

    `k` is the largest number of logprobs any request in the batch asks for,
    and `torch.topk` orders tied logits differently for different `k`. With
    batch invariance on, order tied logits by token id, so that a request's top
    logprobs don't depend on what the rest of the batch asks for.
    """
    values, token_ids = torch.topk(logits, k, dim=-1)
    if envs.VLLM_BATCH_INVARIANT:
        token_ids, order = token_ids.sort(dim=-1)
        values = values.gather(-1, order)
        order = values.sort(dim=-1, descending=True, stable=True).indices
        token_ids = token_ids.gather(-1, order)
    return token_ids


def compute_topk_scores(
    logits: torch.Tensor,
    num_logprobs: int,
    sampled_token_ids: torch.Tensor,
    cu_num_logits: list[int] | torch.Tensor | None = None,
    logprob_token_ids_state: "LogprobTokenIdsState | None" = None,
    expanded_idx_mapping: torch.Tensor | None = None,
    max_per_req_token_ids: int = 0,
    logits_mode: bool = False,
    drop_sampled_from_topk: bool = True,
    dedup_token_ids: torch.Tensor | None = None,
) -> LogprobsTensors:
    """Logprobs of the sampled token, then its top-k or requested tokens.

    By default the sampled token is dropped from the top-k columns, which
    then hold the next-best tokens, and `selected_token_ranks` is
    [batch_size, 1 + num_cols] with each column's vocab rank. With
    `drop_sampled_from_topk=False` the top-k columns may repeat the sampled
    token and `selected_token_ranks` is [batch_size], the sampled rank only:
    the layout the diffusion models' per-slot logprobs stashes hold.
    """
    assert num_logprobs >= 0
    batch_size, vocab_size = logits.shape
    topk_ranks: torch.Tensor | None = None
    topk_rows: torch.Tensor | None = None

    def topk() -> torch.Tensor:
        nonlocal topk_ranks
        if not drop_sampled_from_topk:
            return _topk_token_ids(logits, num_logprobs)
        k = min(num_logprobs + 1, vocab_size)
        indices, topk_ranks = _drop_sampled_token_from_topk(
            _topk_token_ids(logits, k),
            sampled_token_ids if dedup_token_ids is None else dedup_token_ids,
            num_logprobs,
        )
        return indices

    if max_per_req_token_ids == 0:
        # Fast path: no request asked for custom logprob_token_ids.
        logprob_token_ids = sampled_token_ids.unsqueeze(-1)
        if num_logprobs > 0:
            topk_indices = topk()
            logprob_token_ids = torch.cat((logprob_token_ids, topk_indices), dim=1)
        if logits_mode:
            scores = logits.gather(-1, logprob_token_ids).to(torch.float32)
        else:
            scores = compute_token_logprobs(logits, logprob_token_ids)
    else:
        # Some requests specified logprob_token_ids. Build the [batch_size,
        # 1 + max_cols] token_ids matrix and validity mask on the GPU via a
        # single triton kernel, overriding the topk columns with per-request
        # tokens where applicable.
        assert logprob_token_ids_state is not None
        assert expanded_idx_mapping is not None

        if num_logprobs > 0:
            topk_token_ids = topk().to(torch.int32)
            num_topk = topk_token_ids.shape[1]
        else:
            # This tensor just used as an int32 pointer, data not accessed.
            topk_token_ids = logprob_token_ids_state.token_ids.gpu
            num_topk = 0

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
            NUM_TOPK=num_topk,
            PADDED_COLS=triton.next_power_of_2(num_cols),
        )
        if topk_ranks is not None:
            num_custom = logprob_token_ids_state.num_token_ids.gpu[expanded_idx_mapping]
            topk_rows = num_custom == 0
        if logits_mode:
            scores = logits.gather(-1, logprob_token_ids).to(torch.float32)
        else:
            scores = compute_token_logprobs(logits, logprob_token_ids)
        scores = scores.masked_fill(~valid_mask, float("-inf"))

    if not drop_sampled_from_topk or max_per_req_token_ids == 0:
        token_ranks = torch.empty(batch_size, dtype=torch.int64, device=logits.device)
        _ranks_kernel[(batch_size,)](
            token_ranks,
            logits,
            logits.stride(0),
            sampled_token_ids,
            vocab_size,
            BLOCK_SIZE=8192,
        )
    if not drop_sampled_from_topk:
        logprob_token_ranks = token_ranks
    elif max_per_req_token_ids == 0:
        logprob_token_ranks = torch.empty_like(logprob_token_ids, dtype=torch.int64)
        logprob_token_ranks[:, 0] = token_ranks
        num_rank_cols = logprob_token_ids.shape[1] - 1
        if num_rank_cols > 0:
            rank_cols = torch.arange(
                1, num_rank_cols + 1, dtype=torch.int64, device=logits.device
            )
            logprob_token_ranks[:, 1:] = rank_cols
            if topk_ranks is not None:
                logprob_token_ranks[:, 1 : 1 + topk_ranks.shape[1]] = topk_ranks
    else:
        logprob_token_ranks = compute_logprob_token_ranks(logits, logprob_token_ids)
        if topk_rows is not None and topk_ranks is not None:
            logprob_token_ranks[topk_rows, 1 : 1 + topk_ranks.shape[1]] = topk_ranks[
                topk_rows
            ]

    is_tensor = isinstance(cu_num_logits, torch.Tensor)
    return LogprobsTensors(
        logprob_token_ids=logprob_token_ids,
        logprobs=scores,
        selected_token_ranks=logprob_token_ranks,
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
