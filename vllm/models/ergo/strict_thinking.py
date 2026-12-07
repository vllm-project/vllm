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


@triton.jit(
    do_not_specialize=("num_rows", "num_excluded", "end_id"),
    do_not_specialize_on_alignment=(
        "expanded_idx_mapping_ptr",
        "expanded_local_pos_ptr",
        "input_ids_ptr",
        "pos_ptr",
    ),
)
def _strict_thinking_kernel(
    logits_ptr,
    logits_stride,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    prompt_len_ptr,
    scanned_ptr,
    closed_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    input_ids_ptr,
    pos_ptr,
    excluded_ids_ptr,
    num_excluded,
    num_rows,
    end_id,
    BLOCK_SCAN: tl.constexpr,
    BLOCK_EXCL: tl.constexpr,
):
    row = tl.program_id(0)
    # One program per request, anchored at its first logits row (local_pos == 0).
    if tl.load(expanded_local_pos_ptr + row) != 0:
        return

    slot = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    end = tl.load(total_len_ptr + slot)
    found = tl.load(closed_ptr + slot).to(tl.int32)
    if found == 0:
        token_row = all_token_ids_ptr + slot * all_token_ids_stride
        scanned = tl.load(scanned_ptr + slot)
        for start in range(scanned, end, BLOCK_SCAN):
            cols = start + tl.arange(0, BLOCK_SCAN)
            tokens = tl.load(token_row + cols, mask=cols < end, other=-1)
            found = tl.maximum(found, tl.max((tokens == end_id).to(tl.int32), axis=0))
        tl.store(closed_ptr + slot, found != 0)
    tl.store(scanned_ptr + slot, end)

    if found != 0:
        return

    p_len = tl.load(prompt_len_ptr + slot)
    neg_inf = tl.full([BLOCK_EXCL], float("-inf"), dtype=logits_ptr.dtype.element_ty)

    r = row
    active = True
    while (r < num_rows) & active:
        if r > row:
            lp = tl.load(expanded_local_pos_ptr + r)
            tok = tl.load(input_ids_ptr + r)
            if (lp == 0) | (tok == end_id):
                active = False
        if active:
            logits_row = logits_ptr + r.to(tl.int64) * logits_stride
            for off in range(0, num_excluded, BLOCK_EXCL):
                offs = off + tl.arange(0, BLOCK_EXCL)
                mask = offs < num_excluded
                excl = tl.load(excluded_ids_ptr + offs, mask=mask, other=0).to(tl.int64)
                tl.store(logits_row + excl, neg_inf, mask=mask)

            if tl.load(pos_ptr + r) + 1 == p_len:
                tl.store(logits_row + end_id, float("-inf"))
            r += 1


def apply_strict_thinking(
    logits: torch.Tensor,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
    prompt_len: torch.Tensor,
    scanned: torch.Tensor,
    closed: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    input_ids: torch.Tensor,
    pos: torch.Tensor,
    end_id: int,
    excluded_ids: torch.Tensor,
) -> None:
    """Scan newly committed tokens for `end_id` and mask `logits` in place.

    Assumes each request's rows are contiguous and start at `expanded_local_pos == 0`.
    Masks `excluded_ids` on rows that still reason, and `end_id` on rows whose
    block is empty (`pos + 1 == prompt_len`). Rows past local position 0 follow
    this step's draft tokens, which may close the block.
    """
    num_rows = logits.shape[0]
    if num_rows == 0:
        return
    assert logits.stride(1) == 1
    _strict_thinking_kernel[(num_rows,)](
        logits,
        logits.stride(0),
        all_token_ids,
        all_token_ids.stride(0),
        total_len,
        prompt_len,
        scanned,
        closed,
        expanded_idx_mapping,
        expanded_local_pos,
        input_ids,
        pos,
        excluded_ids,
        excluded_ids.numel(),
        num_rows,
        end_id,
        BLOCK_SCAN=128,
        BLOCK_EXCL=256,
    )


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
        excluded = [i for i in tokenizer.all_special_ids if i != self.end_id]
        vocab_size = req_states.vocab_size
        if not all(0 <= i < vocab_size for i in (self.end_id, *excluded)):
            raise ValueError(f"Ergo special token IDs must be within [0, {vocab_size})")
        device = req_states.device
        self.excluded_ids = torch.tensor(excluded, device=device)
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
        apply_strict_thinking(
            logits,
            self.req_states.all_token_ids.gpu,
            self.req_states.total_len.gpu,
            self.req_states.prompt_len.gpu,
            self.scanned,
            self.closed,
            ctx.expanded_idx_mapping,
            ctx.expanded_local_pos,
            ctx.input_ids,
            ctx.pos,
            self.end_id,
            self.excluded_ids,
        )
        return logits
