# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext
from vllm.v1.worker.gpu.states import RequestState

if TYPE_CHECKING:
    from vllm.config.reasoning import ReasoningConfig

_INT32_MAX = np.iinfo(np.int32).max
_COLD_SCAN_BLOCK = 1024
_VOCAB_SCAN_BLOCK = 1024
_MODE_PER_BLOCK = 0
_MODE_TOTAL = 1


class ThinkingBudgetState:
    """Model Runner V2 state for per-request thinking token budgets."""

    def __init__(
        self,
        req_states: RequestState,
        reasoning_config: "ReasoningConfig | None",
    ):
        self.req_states = req_states
        self.max_num_reqs = req_states.max_num_reqs
        self.device = req_states.device

        start_ids = (
            []
            if reasoning_config is None
            else reasoning_config.reasoning_start_token_ids or []
        )
        end_ids = (
            []
            if reasoning_config is None
            else reasoning_config.reasoning_end_token_ids or []
        )
        natural_end_ids = (
            []
            if reasoning_config is None
            else reasoning_config.natural_reasoning_end_token_ids or []
        )
        self.enabled = bool(start_ids and end_ids and natural_end_ids)
        if not self.enabled:
            return

        self.thinking_token_budget = UvaBackedTensor(
            self.max_num_reqs, dtype=torch.int32
        )
        self.thinking_token_budget.np.fill(-1)
        self.thinking_token_budget.copy_to_uva()
        self.thinking_budget_mode = UvaBackedTensor(
            self.max_num_reqs, dtype=torch.int32
        )
        self.thinking_budget_mode.np.fill(_MODE_PER_BLOCK)
        self.thinking_budget_mode.copy_to_uva()
        self.use_thinking_budget = np.zeros(self.max_num_reqs, dtype=bool)
        self.use_cumulative_budget = np.zeros(self.max_num_reqs, dtype=bool)

        self.cached_last_start = torch.full(
            (self.max_num_reqs,), -1, dtype=torch.int32, device=self.device
        )
        self.cached_last_end = torch.full(
            (self.max_num_reqs,), -1, dtype=torch.int32, device=self.device
        )
        self.cached_scan_pos = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self.cached_closed_tokens = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self.cached_open_start = torch.full(
            (self.max_num_reqs,), -1, dtype=torch.int32, device=self.device
        )
        self._reset_reqs: list[int] = []
        self._budget_dirty = False
        self._mode_dirty = False

        self.reasoning_start_token_ids = torch.tensor(
            start_ids, dtype=torch.int32, device=self.device
        )
        self.natural_reasoning_end_token_ids = torch.tensor(
            natural_end_ids, dtype=torch.int32, device=self.device
        )
        self.reasoning_end_token_ids = torch.tensor(
            end_ids, dtype=torch.int32, device=self.device
        )

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        if not self.enabled:
            return False
        budget = sampling_params.thinking_token_budget
        use_thinking_budget = budget is not None
        self.use_thinking_budget[req_idx] = use_thinking_budget
        is_cumulative = (
            use_thinking_budget and sampling_params.thinking_budget_mode == "total"
        )
        self.use_cumulative_budget[req_idx] = is_cumulative
        mode = _MODE_TOTAL if is_cumulative else _MODE_PER_BLOCK
        if budget is None:
            budget = -1
        else:
            budget = min(budget, _INT32_MAX)
            self._reset_reqs.append(req_idx)
        if self.thinking_token_budget.np[req_idx] != budget:
            self.thinking_token_budget.np[req_idx] = budget
            self._budget_dirty = True
        if self.thinking_budget_mode.np[req_idx] != mode:
            self.thinking_budget_mode.np[req_idx] = mode
            self._mode_dirty = True
        return use_thinking_budget

    def apply_staged_writes(self) -> None:
        if not self.enabled:
            return
        if self._reset_reqs:
            idx = async_tensor_h2d(
                self._reset_reqs, dtype=torch.int64, device=self.device
            )
            self.cached_last_start.index_fill_(0, idx, -1)
            self.cached_last_end.index_fill_(0, idx, -1)
            self.cached_scan_pos.index_fill_(0, idx, 0)
            self.cached_closed_tokens.index_fill_(0, idx, 0)
            self.cached_open_start.index_fill_(0, idx, -1)
            self._reset_reqs.clear()
        if self._budget_dirty:
            self.thinking_token_budget.copy_to_uva()
            self._budget_dirty = False
        if self._mode_dirty:
            self.thinking_budget_mode.copy_to_uva()
            self._mode_dirty = False

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> None:
        idx_mapping_np = ctx.idx_mapping_np
        if not self.enabled or not np.any(self.use_thinking_budget[idx_mapping_np]):
            return

        enable_cumulative = bool(np.any(self.use_cumulative_budget[idx_mapping_np]))
        apply_thinking_budget(
            logits,
            ctx.idx_mapping,
            ctx.expanded_idx_mapping,
            self.thinking_token_budget.gpu,
            self.req_states.all_token_ids.gpu,
            self.req_states.total_len.gpu,
            ctx.input_ids,
            ctx.expanded_local_pos,
            self.cached_last_start,
            self.cached_last_end,
            self.cached_scan_pos,
            self.reasoning_start_token_ids,
            self.natural_reasoning_end_token_ids,
            self.reasoning_end_token_ids,
            thinking_budget_mode=(
                self.thinking_budget_mode.gpu if enable_cumulative else None
            ),
            prompt_len=self.req_states.prompt_len.gpu if enable_cumulative else None,
            cached_closed_tokens=(
                self.cached_closed_tokens if enable_cumulative else None
            ),
            cached_open_start=self.cached_open_start if enable_cumulative else None,
            enable_cumulative=enable_cumulative,
        )


@triton.jit
def _load_effective_token(
    all_token_ids_ptr,
    all_token_ids_stride,
    input_ids_ptr,
    cur_req_first_pos,
    req_state_idx,
    total_len,
    pos,
):
    if pos < total_len:
        return tl.load(all_token_ids_ptr + req_state_idx * all_token_ids_stride + pos)
    # In decode/spec-decode, input_ids at local position 0 is the already
    # committed last sampled token. Effective draft-prefix positions start at
    # local position 1.
    input_pos = cur_req_first_pos + pos - total_len + 1
    return tl.load(input_ids_ptr + input_pos)


@triton.jit
def _update_committed_marker_cache_kernel(
    req_ids_ptr,
    thinking_token_budget_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    cached_last_start_ptr,
    cached_last_end_ptr,
    cached_scan_pos_ptr,
    thinking_budget_mode_ptr,
    prompt_len_ptr,
    cached_closed_tokens_ptr,
    cached_open_start_ptr,
    reasoning_start_token_ids_ptr,
    natural_reasoning_end_token_ids_ptr,
    START_LEN: tl.constexpr,
    NATURAL_END_LEN: tl.constexpr,
    MAX_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
    ENABLE_CUMULATIVE: tl.constexpr,
):
    req_state_idx = tl.load(req_ids_ptr + tl.program_id(0))
    budget = tl.load(thinking_token_budget_ptr + req_state_idx)
    if budget < 0:
        return

    if ENABLE_CUMULATIVE:
        mode = tl.load(thinking_budget_mode_ptr + req_state_idx)
        if mode == 1:
            total_len = tl.load(total_len_ptr + req_state_idx)
            scan_pos = tl.load(cached_scan_pos_ptr + req_state_idx)
            closed_tokens = tl.load(cached_closed_tokens_ptr + req_state_idx)
            open_start = tl.load(cached_open_start_ptr + req_state_idx)

            if scan_pos > total_len:
                scan_pos = 0
                closed_tokens = 0
                open_start = -1

            if scan_pos == 0 and closed_tokens == 0 and open_start < 0:
                p_len = tl.load(prompt_len_ptr + req_state_idx)
                if p_len > total_len:
                    p_len = total_len
                p_last_start = tl.full((), -1, tl.int32)
                p_last_end = tl.full((), -1, tl.int32)
                block_hi = p_len
                while block_hi > 0 and p_last_start < 0 and p_last_end < 0:
                    block_lo = block_hi - BLOCK
                    if block_lo < 0:
                        block_lo = 0
                    offs = block_lo + tl.arange(0, BLOCK)

                    start_match = (offs < block_hi) & (offs + START_LEN <= p_len)
                    for j in tl.static_range(0, START_LEN):
                        expected = tl.load(reasoning_start_token_ids_ptr + j)
                        actual = tl.load(
                            all_token_ids_ptr
                            + req_state_idx * all_token_ids_stride
                            + offs
                            + j,
                            mask=offs + j < p_len,
                            other=-1,
                        )
                        start_match = start_match & (actual == expected)

                    end_match = (offs < block_hi) & (offs + NATURAL_END_LEN <= p_len)
                    for j in tl.static_range(0, NATURAL_END_LEN):
                        expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
                        actual = tl.load(
                            all_token_ids_ptr
                            + req_state_idx * all_token_ids_stride
                            + offs
                            + j,
                            mask=offs + j < p_len,
                            other=-1,
                        )
                        end_match = end_match & (actual == expected)

                    p_last_start = tl.max(tl.where(start_match, offs, -1), axis=0)
                    p_last_end = tl.max(tl.where(end_match, offs, -1), axis=0)
                    block_hi = block_lo

                if p_last_start >= 0 and p_last_start > p_last_end:
                    open_start = p_last_start + START_LEN
                else:
                    open_start = -1
                scan_pos = p_len

            for i in tl.range(scan_pos, total_len):
                if open_start < 0:
                    s = i - START_LEN + 1
                    if s >= 0:
                        start_match = True
                        for j in tl.static_range(0, START_LEN):
                            expected = tl.load(reasoning_start_token_ids_ptr + j)
                            actual = tl.load(
                                all_token_ids_ptr
                                + req_state_idx * all_token_ids_stride
                                + s
                                + j
                            )
                            start_match = start_match & (actual == expected)
                        if start_match:
                            open_start = i + 1
                else:
                    e = i - NATURAL_END_LEN + 1
                    if e >= open_start:
                        end_match = True
                        for j in tl.static_range(0, NATURAL_END_LEN):
                            expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
                            actual = tl.load(
                                all_token_ids_ptr
                                + req_state_idx * all_token_ids_stride
                                + e
                                + j
                            )
                            end_match = end_match & (actual == expected)
                        if end_match:
                            closed_tokens += e - open_start
                            open_start = -1

            tl.store(cached_closed_tokens_ptr + req_state_idx, closed_tokens)
            tl.store(cached_open_start_ptr + req_state_idx, open_start)
            tl.store(cached_scan_pos_ptr + req_state_idx, total_len)
            return

    total_len = tl.load(total_len_ptr + req_state_idx)
    scan_pos = tl.load(cached_scan_pos_ptr + req_state_idx)
    last_start = tl.load(cached_last_start_ptr + req_state_idx)
    last_end = tl.load(cached_last_end_ptr + req_state_idx)

    if scan_pos > total_len:
        scan_pos = 0
        last_start = -1
        last_end = -1

    if scan_pos == 0 and last_start < 0 and last_end < 0:
        # Cold scan: walk backward in vectorized blocks, stopping at the first
        # block with a marker; only the relative order of the two positions
        # found matters below.
        block_hi = total_len
        while block_hi > 0 and last_start < 0 and last_end < 0:
            block_lo = block_hi - BLOCK
            if block_lo < 0:
                block_lo = 0
            offs = block_lo + tl.arange(0, BLOCK)

            start_match = (offs < block_hi) & (offs + START_LEN <= total_len)
            for j in tl.static_range(0, START_LEN):
                expected = tl.load(reasoning_start_token_ids_ptr + j)
                actual = tl.load(
                    all_token_ids_ptr + req_state_idx * all_token_ids_stride + offs + j,
                    mask=offs + j < total_len,
                    other=-1,
                )
                start_match = start_match & (actual == expected)

            end_match = (offs < block_hi) & (offs + NATURAL_END_LEN <= total_len)
            for j in tl.static_range(0, NATURAL_END_LEN):
                expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
                actual = tl.load(
                    all_token_ids_ptr + req_state_idx * all_token_ids_stride + offs + j,
                    mask=offs + j < total_len,
                    other=-1,
                )
                end_match = end_match & (actual == expected)

            last_start = tl.max(tl.where(start_match, offs, -1), axis=0)
            last_end = tl.max(tl.where(end_match, offs, -1), axis=0)
            block_hi = block_lo
    else:
        for i in tl.range(scan_pos, total_len):
            if i + START_LEN <= total_len:
                start_match = True
                for j in tl.static_range(0, START_LEN):
                    expected = tl.load(reasoning_start_token_ids_ptr + j)
                    actual = tl.load(
                        all_token_ids_ptr + req_state_idx * all_token_ids_stride + i + j
                    )
                    start_match = start_match & (actual == expected)
                if start_match:
                    last_start = i

            if i + NATURAL_END_LEN <= total_len:
                end_match = True
                for j in tl.static_range(0, NATURAL_END_LEN):
                    expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
                    actual = tl.load(
                        all_token_ids_ptr + req_state_idx * all_token_ids_stride + i + j
                    )
                    end_match = end_match & (actual == expected)
                if end_match:
                    last_end = i

    tl.store(cached_last_start_ptr + req_state_idx, last_start)
    tl.store(cached_last_end_ptr + req_state_idx, last_end)
    new_scan_pos = total_len - (MAX_LEN - 1)
    if new_scan_pos < 0:
        new_scan_pos = 0
    tl.store(cached_scan_pos_ptr + req_state_idx, new_scan_pos)


@triton.jit
def _thinking_budget_kernel(
    logits_ptr,
    logits_stride,
    vocab_size,
    expanded_idx_mapping_ptr,
    thinking_token_budget_ptr,
    thinking_budget_mode_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    input_ids_ptr,
    expanded_local_pos_ptr,
    cached_last_start_ptr,
    cached_last_end_ptr,
    cached_closed_tokens_ptr,
    cached_open_start_ptr,
    reasoning_start_token_ids_ptr,
    natural_reasoning_end_token_ids_ptr,
    reasoning_end_token_ids_ptr,
    START_LEN: tl.constexpr,
    NATURAL_END_LEN: tl.constexpr,
    END_LEN: tl.constexpr,
    VOCAB_BLOCK: tl.constexpr,
    ENABLE_CUMULATIVE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    budget = tl.load(thinking_token_budget_ptr + req_state_idx)
    if budget < 0:
        return

    local_pos = tl.load(expanded_local_pos_ptr + token_idx)
    cur_req_first_pos = token_idx - local_pos
    total_len = tl.load(total_len_ptr + req_state_idx)
    effective_len = total_len + local_pos

    if ENABLE_CUMULATIVE:
        mode = tl.load(thinking_budget_mode_ptr + req_state_idx)
        if mode == 1:
            closed_tokens = tl.load(cached_closed_tokens_ptr + req_state_idx)
            open_start = tl.load(cached_open_start_ptr + req_state_idx)
            for i in tl.range(total_len, effective_len):
                if open_start < 0:
                    s = i - START_LEN + 1
                    if s >= 0:
                        start_match = True
                        for j in tl.static_range(0, START_LEN):
                            expected = tl.load(reasoning_start_token_ids_ptr + j)
                            actual = _load_effective_token(
                                all_token_ids_ptr,
                                all_token_ids_stride,
                                input_ids_ptr,
                                cur_req_first_pos,
                                req_state_idx,
                                total_len,
                                s + j,
                            )
                            start_match = start_match & (actual == expected)
                        if start_match:
                            open_start = i + 1
                else:
                    e = i - NATURAL_END_LEN + 1
                    if e >= open_start:
                        end_match = True
                        for j in tl.static_range(0, NATURAL_END_LEN):
                            expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
                            actual = _load_effective_token(
                                all_token_ids_ptr,
                                all_token_ids_stride,
                                input_ids_ptr,
                                cur_req_first_pos,
                                req_state_idx,
                                total_len,
                                e + j,
                            )
                            end_match = end_match & (actual == expected)
                        if end_match:
                            closed_tokens += e - open_start
                            open_start = -1

            if open_start >= 0:
                in_block = effective_len - open_start
                if in_block < 0:
                    in_block = 0
                if closed_tokens + in_block < budget:
                    return
                end_prefix_len = 0
                max_prefix_len = END_LEN - 1
                if in_block < max_prefix_len:
                    max_prefix_len = in_block
                for prefix_len in tl.static_range(1, END_LEN):
                    if prefix_len <= max_prefix_len:
                        prefix_match = True
                        suffix_start = effective_len - prefix_len
                        for j in tl.static_range(0, END_LEN):
                            if j < prefix_len:
                                expected = tl.load(reasoning_end_token_ids_ptr + j)
                                actual = _load_effective_token(
                                    all_token_ids_ptr,
                                    all_token_ids_stride,
                                    input_ids_ptr,
                                    cur_req_first_pos,
                                    req_state_idx,
                                    total_len,
                                    suffix_start + j,
                                )
                                prefix_match = prefix_match & (actual == expected)
                        if prefix_match:
                            end_prefix_len = prefix_len
                force_token_id = tl.load(reasoning_end_token_ids_ptr + end_prefix_len)
                if force_token_id >= 0 and force_token_id < vocab_size:
                    force_logit = tl.load(
                        logits_ptr + token_idx * logits_stride + force_token_id
                    )
                    if force_logit > -float("inf"):
                        tl.store(
                            logits_ptr + token_idx * logits_stride + force_token_id,
                            1.0e9,
                        )
                return

            if closed_tokens < budget:
                return
            would_reopen = True
            if START_LEN > 1:
                prefix_len = START_LEN - 1
                if effective_len < prefix_len:
                    would_reopen = False
                else:
                    for j in tl.static_range(0, START_LEN - 1):
                        expected = tl.load(reasoning_start_token_ids_ptr + j)
                        actual = _load_effective_token(
                            all_token_ids_ptr,
                            all_token_ids_stride,
                            input_ids_ptr,
                            cur_req_first_pos,
                            req_state_idx,
                            total_len,
                            effective_len - prefix_len + j,
                        )
                        would_reopen = would_reopen & (actual == expected)
            if would_reopen:
                ban_token_id = tl.load(reasoning_start_token_ids_ptr + (START_LEN - 1))
                if ban_token_id >= 0 and ban_token_id < vocab_size:
                    ban_logit = tl.load(
                        logits_ptr + token_idx * logits_stride + ban_token_id
                    )
                    if ban_logit > -float("inf"):
                        other_max = tl.full((), -float("inf"), tl.float32)
                        col_lo = 0
                        while col_lo < vocab_size and other_max == -float("inf"):
                            offs = col_lo + tl.arange(0, VOCAB_BLOCK)
                            mask = (offs < vocab_size) & (offs != ban_token_id)
                            vals = tl.load(
                                logits_ptr + token_idx * logits_stride + offs,
                                mask=mask,
                                other=-float("inf"),
                            )
                            vals = tl.where(vals != vals, -float("inf"), vals)
                            other_max = tl.maximum(other_max, tl.max(vals, axis=0))
                            col_lo += VOCAB_BLOCK
                        if other_max > -float("inf"):
                            tl.store(
                                logits_ptr + token_idx * logits_stride + ban_token_id,
                                -float("inf"),
                            )
            return

    last_start = tl.load(cached_last_start_ptr + req_state_idx)
    last_end = tl.load(cached_last_end_ptr + req_state_idx)

    start_lo = total_len - START_LEN + 1
    if start_lo < 0:
        start_lo = 0
    for i in tl.range(start_lo, effective_len - START_LEN + 1):
        start_match = True
        for j in tl.static_range(0, START_LEN):
            expected = tl.load(reasoning_start_token_ids_ptr + j)
            actual = _load_effective_token(
                all_token_ids_ptr,
                all_token_ids_stride,
                input_ids_ptr,
                cur_req_first_pos,
                req_state_idx,
                total_len,
                i + j,
            )
            start_match = start_match & (actual == expected)
        if start_match:
            last_start = i

    end_lo = total_len - NATURAL_END_LEN + 1
    if end_lo < 0:
        end_lo = 0
    for i in tl.range(end_lo, effective_len - NATURAL_END_LEN + 1):
        end_match = True
        for j in tl.static_range(0, NATURAL_END_LEN):
            expected = tl.load(natural_reasoning_end_token_ids_ptr + j)
            actual = _load_effective_token(
                all_token_ids_ptr,
                all_token_ids_stride,
                input_ids_ptr,
                cur_req_first_pos,
                req_state_idx,
                total_len,
                i + j,
            )
            end_match = end_match & (actual == expected)
        if end_match:
            last_end = i

    if last_start < 0 or last_start <= last_end:
        return

    reasoning_start = last_start + START_LEN
    # If the request resumes from a prompt that already contains generated
    # reasoning content, count it against the remaining budget.
    num_reasoning_tokens = effective_len - reasoning_start
    if num_reasoning_tokens < budget:
        return

    # If the tail already ends with a prefix of the forced end sequence
    # (even from a resumed prompt), continue from the next marker token.
    end_prefix_len = 0
    max_prefix_len = END_LEN - 1
    if effective_len < max_prefix_len:
        max_prefix_len = effective_len

    for prefix_len in tl.static_range(1, END_LEN):
        if prefix_len <= max_prefix_len:
            prefix_match = True
            suffix_start = effective_len - prefix_len
            for j in tl.static_range(0, END_LEN):
                if j < prefix_len:
                    expected = tl.load(reasoning_end_token_ids_ptr + j)
                    actual = _load_effective_token(
                        all_token_ids_ptr,
                        all_token_ids_stride,
                        input_ids_ptr,
                        cur_req_first_pos,
                        req_state_idx,
                        total_len,
                        suffix_start + j,
                    )
                    prefix_match = prefix_match & (actual == expected)
            if prefix_match:
                end_prefix_len = prefix_len

    force_token_id = tl.load(reasoning_end_token_ids_ptr + end_prefix_len)
    tl.store(logits_ptr + token_idx * logits_stride + force_token_id, 1.0e9)


def apply_thinking_budget(
    logits: torch.Tensor,
    req_ids: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    thinking_token_budget: torch.Tensor,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
    input_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    cached_last_start: torch.Tensor,
    cached_last_end: torch.Tensor,
    cached_scan_pos: torch.Tensor,
    reasoning_start_token_ids: torch.Tensor,
    natural_reasoning_end_token_ids: torch.Tensor,
    reasoning_end_token_ids: torch.Tensor,
    thinking_budget_mode: torch.Tensor | None = None,
    prompt_len: torch.Tensor | None = None,
    cached_closed_tokens: torch.Tensor | None = None,
    cached_open_start: torch.Tensor | None = None,
    enable_cumulative: bool = False,
) -> None:
    num_tokens, vocab_size = logits.shape
    start_len = reasoning_start_token_ids.shape[0]
    natural_end_len = natural_reasoning_end_token_ids.shape[0]
    end_len = reasoning_end_token_ids.shape[0]

    _update_committed_marker_cache_kernel[(req_ids.shape[0],)](
        req_ids,
        thinking_token_budget,
        all_token_ids,
        all_token_ids.stride(0),
        total_len,
        cached_last_start,
        cached_last_end,
        cached_scan_pos,
        thinking_budget_mode,
        prompt_len,
        cached_closed_tokens,
        cached_open_start,
        reasoning_start_token_ids,
        natural_reasoning_end_token_ids,
        START_LEN=start_len,
        NATURAL_END_LEN=natural_end_len,
        MAX_LEN=max(start_len, natural_end_len),
        BLOCK=_COLD_SCAN_BLOCK,
        ENABLE_CUMULATIVE=enable_cumulative,
    )

    _thinking_budget_kernel[(num_tokens,)](
        logits,
        logits.stride(0),
        vocab_size,
        expanded_idx_mapping,
        thinking_token_budget,
        thinking_budget_mode,
        all_token_ids,
        all_token_ids.stride(0),
        total_len,
        input_ids,
        expanded_local_pos,
        cached_last_start,
        cached_last_end,
        cached_closed_tokens,
        cached_open_start,
        reasoning_start_token_ids,
        natural_reasoning_end_token_ids,
        reasoning_end_token_ids,
        START_LEN=start_len,
        NATURAL_END_LEN=natural_end_len,
        END_LEN=end_len,
        VOCAB_BLOCK=_VOCAB_SCAN_BLOCK,
        ENABLE_CUMULATIVE=enable_cumulative,
    )
