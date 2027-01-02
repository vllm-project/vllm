# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.sampling_params import (
    MAX_DRY_EXTRA_MATCH_LEN,
    MAX_DRY_SEQUENCE_BREAKERS,
    SamplingParams,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, UvaBackedTensor
from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class DRYState(LogitsProcessor):
    def __init__(self, vllm_config: "VllmConfig", req_states: LogitsProcRequestState):
        self.req_states = req_states
        max_num_reqs = req_states.max_num_reqs

        self.multiplier = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.base = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.allowed_length = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        self.range = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        self.num_breakers = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        self.breaker_ids = StagedWriteTensor(
            (max_num_reqs, MAX_DRY_SEQUENCE_BREAKERS),
            dtype=torch.int32,
            device=req_states.device,
        )

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        dry = sampling_params.dry
        if dry is None or dry.multiplier == 0.0:
            self.multiplier.np[req_idx] = 0.0
            return False

        self.multiplier.np[req_idx] = dry.multiplier
        self.base.np[req_idx] = dry.base
        self.allowed_length.np[req_idx] = dry.allowed_length
        self.range.np[req_idx] = dry.range
        breaker_ids = sampling_params._dry_sequence_breaker_ids or []
        self.num_breakers.np[req_idx] = len(breaker_ids)
        self.breaker_ids.stage_write(req_idx, 0, breaker_ids)
        return True

    def apply_staged_writes(self) -> None:
        self.multiplier.copy_to_uva()
        self.base.copy_to_uva()
        self.allowed_length.copy_to_uva()
        self.range.copy_to_uva()
        self.num_breakers.copy_to_uva()
        self.breaker_ids.apply_write()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        use_dry = self.multiplier.np[ctx.idx_mapping_np] > 0.0
        if not np.any(use_dry):
            # No request uses DRY. Skip the kernel launch.
            return logits

        # Upper bound on the number of context tokens each request searches.
        # seq_lens_upper_bound_np may be padded past the batch's requests.
        num_reqs = len(ctx.idx_mapping_np)
        seq_lens = ctx.seq_lens_upper_bound_np[:num_reqs][use_dry]
        ranges = self.range.np[ctx.idx_mapping_np][use_dry]
        windows = np.where(ranges > 0, np.minimum(ranges, seq_lens), seq_lens)
        apply_dry(
            logits,
            ctx.expanded_idx_mapping,
            ctx.expanded_local_pos,
            ctx.pos,
            ctx.input_ids,
            self.req_states.all_token_ids.gpu,
            self.req_states.total_len.gpu,
            self.multiplier.gpu,
            self.base.gpu,
            self.allowed_length.gpu,
            self.range.gpu,
            self.breaker_ids.gpu,
            self.num_breakers.gpu,
            int(windows.max()),
        )
        return logits


@triton.jit
def _load_context_token(
    p,
    mask,
    req_state_idx,
    total_len,
    first_row,
    row,
    all_token_ids_ptr,
    all_token_ids_stride,
    input_ids_ptr,
):
    # Committed tokens live in all_token_ids. The request's first logits row
    # holds the token at position total_len - 1 in input_ids, followed by the
    # draft tokens; a row only sees the draft tokens up to its own.
    committed = p < total_len
    committed_token = tl.load(
        all_token_ids_ptr + req_state_idx * all_token_ids_stride + p,
        mask=mask & committed,
        other=-1,
    )
    draft_row = first_row + p - total_len + 1
    draft_token = tl.load(
        input_ids_ptr + draft_row,
        mask=mask & (p >= total_len) & (draft_row <= row),
        other=-1,
    )
    return tl.where(committed, committed_token, draft_token)


@triton.jit
def _dry_kernel(
    logits_ptr,
    logits_stride,
    orig_logits_ptr,
    orig_logits_stride,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    pos_ptr,
    input_ids_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    multiplier_ptr,
    base_ptr,
    allowed_length_ptr,
    range_ptr,
    breaker_ids_ptr,
    breaker_ids_stride,
    num_breakers_ptr,
    vocab_size,
    MAX_EXTRA_MATCH: tl.constexpr,
    MAX_BREAKERS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    multiplier = tl.load(multiplier_ptr + req_state_idx)
    if multiplier == 0.0:
        return

    # The row predicts the token at position seq_len; the context to search
    # is [start, seq_len).
    seq_len = tl.load(pos_ptr + row).to(tl.int64) + 1
    dry_range = tl.load(range_ptr + req_state_idx).to(tl.int64)
    start = tl.where(dry_range > 0, tl.maximum(seq_len - dry_range, 0), 0)

    # Each lane is a candidate position j: the token at j would be repeated
    # if the tokens before j match the end of the context.
    first_j = start + 1 + tl.program_id(1) * BLOCK_SIZE
    if first_j >= seq_len:
        return
    j = first_j + tl.arange(0, BLOCK_SIZE)

    total_len = tl.load(total_len_ptr + req_state_idx).to(tl.int64)
    first_row = row - tl.load(expanded_local_pos_ptr + row)
    allowed_length = tl.load(allowed_length_ptr + req_state_idx).to(tl.int64)
    num_breakers = tl.load(num_breakers_ptr + req_state_idx)
    breaker_offs = tl.arange(0, MAX_BREAKERS)
    breakers = tl.load(
        breaker_ids_ptr + req_state_idx * breaker_ids_stride + breaker_offs,
        mask=breaker_offs < num_breakers,
        other=-1,
    )
    max_match_len = tl.minimum(seq_len - 1 - start, allowed_length + MAX_EXTRA_MATCH)

    # Extend all lanes' matches backwards one token at a time; a match ends
    # at the first mismatch or sequence breaker.
    alive = j < seq_len
    match_len = tl.zeros([BLOCK_SIZE], dtype=tl.int64)
    i = seq_len * 0
    searching = max_match_len > 0
    while searching:
        tail_token = _load_context_token(
            seq_len - 1 - i,
            i < max_match_len,
            req_state_idx,
            total_len,
            first_row,
            row,
            all_token_ids_ptr,
            all_token_ids_stride,
            input_ids_ptr,
        )
        not_breaker = tl.sum((breakers == tail_token).to(tl.int32)) == 0
        p = j - 1 - i
        alive &= (p >= start) & not_breaker
        token = _load_context_token(
            p,
            alive,
            req_state_idx,
            total_len,
            first_row,
            row,
            all_token_ids_ptr,
            all_token_ids_stride,
            input_ids_ptr,
        )
        alive &= token == tail_token
        match_len += alive.to(tl.int64)
        i += 1
        searching = (i < max_match_len) & (tl.max(alive.to(tl.int32), 0) > 0)

    candidate = _load_context_token(
        j,
        match_len >= allowed_length,
        req_state_idx,
        total_len,
        first_row,
        row,
        all_token_ids_ptr,
        all_token_ids_stride,
        input_ids_ptr,
    )
    # Skips tokens outside the output vocab, e.g. multimodal placeholders.
    penalize = (match_len >= allowed_length) & (candidate >= 0)
    penalize &= candidate < vocab_size
    base = tl.load(base_ptr + req_state_idx)
    exponent = (match_len - allowed_length).to(tl.float32)
    penalty = multiplier * tl.exp2(exponent * tl.log2(base))
    # Several positions may repeat the same token: penalize each token once,
    # by its longest repeat, relative to its logit before this kernel.
    orig_logits = tl.load(
        orig_logits_ptr + row * orig_logits_stride + candidate, mask=penalize
    )
    tl.atomic_min(
        logits_ptr + row * logits_stride + candidate,
        orig_logits - penalty,
        mask=penalize,
    )


def apply_dry(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    pos: torch.Tensor,
    input_ids: torch.Tensor,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
    multiplier: torch.Tensor,
    base: torch.Tensor,
    allowed_length: torch.Tensor,
    dry_range: torch.Tensor,
    breaker_ids: torch.Tensor,
    num_breakers: torch.Tensor,
    max_window: int,
) -> None:
    orig_logits = logits.clone()
    num_tokens, vocab_size = logits.shape
    BLOCK_SIZE = 1024
    grid = (num_tokens, max(triton.cdiv(max_window, BLOCK_SIZE), 1))
    _dry_kernel[grid](
        logits,
        logits.stride(0),
        orig_logits,
        orig_logits.stride(0),
        expanded_idx_mapping,
        expanded_local_pos,
        pos,
        input_ids,
        all_token_ids,
        all_token_ids.stride(0),
        total_len,
        multiplier,
        base,
        allowed_length,
        dry_range,
        breaker_ids,
        breaker_ids.stride(0),
        num_breakers,
        vocab_size,
        MAX_EXTRA_MATCH=MAX_DRY_EXTRA_MATCH_LEN,
        MAX_BREAKERS=MAX_DRY_SEQUENCE_BREAKERS,
        BLOCK_SIZE=BLOCK_SIZE,
    )
