# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Strict thinking for Ergo, a Model Runner V2 logits processor.

While a request reasons, `<ctrl2>` is the only special id it may sample, and
not before the block has a token. `ErgoForCausalLMConfig` adds it for
requests served with the Ergo tokenizer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.tokenizers.ergo import REASONING_END, REASONING_START, ErgoTokenizer
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams


@triton.jit
def _scan_block_end_kernel(
    all_token_ids_ptr,
    all_token_ids_stride,
    slots_ptr,
    total_len_ptr,
    scanned_ptr,
    closed_ptr,
    end_id,
    BLOCK_SIZE: tl.constexpr,
):
    slot = tl.load(slots_ptr + tl.program_id(0)).to(tl.int64)
    end = tl.load(total_len_ptr + slot)
    found = tl.load(closed_ptr + slot).to(tl.int32)
    row = all_token_ids_ptr + slot * all_token_ids_stride
    for start in range(tl.load(scanned_ptr + slot), end, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        tokens = tl.load(row + cols, mask=cols < end, other=-1)
        found = tl.maximum(found, tl.max((tokens == end_id).to(tl.int32), axis=0))
    tl.store(closed_ptr + slot, found != 0)
    tl.store(scanned_ptr + slot, end)


def scan_block_end(
    all_token_ids: torch.Tensor,
    slots: torch.Tensor,
    total_len: torch.Tensor,
    scanned: torch.Tensor,
    closed: torch.Tensor,
    end_id: int,
) -> None:
    """Set `closed` for each slot in `slots` whose tokens in
    `[scanned, total_len)` hold `end_id`, and advance `scanned` to `total_len`.
    """
    _scan_block_end_kernel[(slots.shape[0],)](
        all_token_ids,
        all_token_ids.stride(0),
        slots,
        total_len,
        scanned,
        closed,
        end_id,
        BLOCK_SIZE=128,
    )


def mask_strict_thinking(
    logits: torch.Tensor,
    closed: torch.Tensor,
    input_ids: torch.Tensor,
    local_pos: torch.Tensor,
    pos: torch.Tensor,
    prompt_len: torch.Tensor,
    end_id: int,
    excluded_ids: torch.Tensor,
) -> None:
    """Mask `excluded_ids` on rows that still reason, and `end_id` on rows
    whose block is empty.

    Per logits row: `closed` (the block was closed by committed tokens),
    `input_ids`, `local_pos`, `pos` and the request's `prompt_len`. Rows past
    local position 0 follow this step's draft tokens, which may close it.
    """
    draft_end = ((input_ids == end_id) & (local_pos > 0)).to(torch.int32)
    seen = draft_end.cumsum(0)
    rows = torch.arange(logits.shape[0], device=logits.device)
    thinking = ~closed & (seen == seen[rows - local_pos])
    empty = thinking & (pos + 1 == prompt_len)
    logits[:, excluded_ids] = logits[:, excluded_ids].masked_fill(
        thinking[:, None], float("-inf")
    )
    logits[:, end_id] = logits[:, end_id].masked_fill(empty, float("-inf"))


# Loaded by its import path from ErgoForCausalLMConfig.
class ErgoStrictThinkingLogitsProcessor(LogitsProcessor):  # unref: ignore[unused-class]
    """Reasoning is open when the prompt ends with `<ctrl1>` and closes at the
    first `<ctrl2>`."""

    def __init__(self, vllm_config: VllmConfig, req_states: LogitsProcRequestState):
        from vllm.tokenizers import cached_tokenizer_from_config

        tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
        if not isinstance(tokenizer, ErgoTokenizer):
            raise ValueError("Ergo strict thinking needs the Ergo chat tokenizer")
        self.start_id = tokenizer.control_ids[REASONING_START]
        self.end_id = tokenizer.control_ids[REASONING_END]
        device = req_states.device
        self.excluded_ids = torch.tensor(
            [i for i in tokenizer.all_special_ids if i != self.end_id], device=device
        )
        self.req_states = req_states
        self.closed = torch.ones(
            req_states.max_num_reqs, dtype=torch.bool, device=device
        )
        # Committed tokens checked for `<ctrl2>` so far. Under batch-sharded
        # sampling a rank applies a request only in the steps it samples it.
        self.scanned = torch.zeros(
            req_states.max_num_reqs, dtype=req_states.total_len.gpu.dtype, device=device
        )
        self._new: list[tuple[int, int, int]] = []

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        self._new.append(
            (
                req_idx,
                int(self.req_states.prompt_len.np[req_idx]),
                int(self.req_states.prefill_len.np[req_idx]),
            )
        )
        return True

    def apply_staged_writes(self) -> None:
        if not self._new:
            return
        all_token_ids = self.req_states.all_token_ids.gpu
        idx, prompt_lens, prefill_lens = zip(*self._new)
        self._new.clear()
        device = self.closed.device
        slots = async_tensor_h2d(list(idx), device=device, dtype=torch.int64)
        last = async_tensor_h2d(
            [max(n - 1, 0) for n in prompt_lens], device=device, dtype=torch.int64
        )
        self.closed[slots] = all_token_ids[slots, last] != self.start_id
        self.scanned[slots] = async_tensor_h2d(
            list(prefill_lens), device=device, dtype=self.scanned.dtype
        )
        # A resumed request carries output that may already close the block.
        for slot, start, end in zip(idx, prompt_lens, prefill_lens):
            if end > start:
                self.closed[slot] |= (
                    all_token_ids[slot, start:end] == self.end_id
                ).any()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        all_token_ids = self.req_states.all_token_ids.gpu
        prompt_len = self.req_states.prompt_len.gpu
        scan_block_end(
            all_token_ids,
            ctx.idx_mapping,
            self.req_states.total_len.gpu,
            self.scanned,
            self.closed,
            self.end_id,
        )
        slots = ctx.expanded_idx_mapping
        mask_strict_thinking(
            logits,
            self.closed[slots],
            ctx.input_ids,
            ctx.expanded_local_pos,
            ctx.pos,
            prompt_len[slots],
            self.end_id,
            self.excluded_ids,
        )
        return logits
