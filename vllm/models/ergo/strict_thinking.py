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
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams


def committed_block_end(
    all_token_ids: torch.Tensor,
    slots: torch.Tensor,
    total_len: torch.Tensor,
    prompt_len: torch.Tensor,
    window: int,
    end_id: int,
) -> torch.Tensor:
    """Whether the last `window` committed output tokens of each request slot
    in `slots` hold `end_id`."""
    total = total_len[slots, None]
    cols = total - window + torch.arange(window, device=slots.device)
    recent = all_token_ids[slots[:, None], cols.clamp(min=0)]
    return ((recent == end_id) & (cols >= prompt_len[slots, None])).any(dim=1)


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


class ErgoStrictThinkingLogitsProcessor(LogitsProcessor):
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
        # The most tokens a request commits in one step.
        self.window = 1 + vllm_config.num_speculative_tokens

        self.req_states = req_states
        self.closed = torch.ones(
            req_states.max_num_reqs, dtype=torch.bool, device=device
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
        # A resumed request carries output that may already close the block.
        for slot, start, end in zip(idx, prompt_lens, prefill_lens):
            if end > start:
                self.closed[slot] |= (
                    all_token_ids[slot, start:end] == self.end_id
                ).any()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        all_token_ids = self.req_states.all_token_ids.gpu
        prompt_len = self.req_states.prompt_len.gpu
        reqs = ctx.idx_mapping
        self.closed[reqs] |= committed_block_end(
            all_token_ids,
            reqs,
            self.req_states.total_len.gpu,
            prompt_len,
            self.window,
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
