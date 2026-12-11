# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU and Triton-kernel parity tests for cumulative thinking token budgets.

Covers `thinking_budget_mode="total"` (and backward compatibility of default
`"per_block"`) across:
- `CPUThinkingBudgetState` (`vllm.v1.worker.cpu.sampler`)
- MRV2 Triton kernels (`apply_thinking_budget` in
  `vllm.v1.worker.gpu.sample.thinking_budget`), executed directly on CPU via
  `TRITON_INTERPRET=1` when CUDA is unavailable (or natively on GPU).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.cpu.logits_processors import LogitsContext
from vllm.v1.worker.cpu.sampler import CPUThinkingBudgetState
from vllm.v1.worker.cpu.states import CPURequestState

START = 90
END = 91
START_A = 80
START_B = 81
END_A = 92
END_B = 93
VOCAB_SIZE = 128


@dataclass
class _MockReasoningConfig:
    reasoning_start_token_ids: list[int]
    reasoning_end_token_ids: list[int]
    natural_reasoning_end_token_ids: list[int]


def _make_cpu_req_states(
    tokens: list[int],
    prompt_len: int = 1,
    max_model_len: int | None = None,
) -> tuple[CPURequestState, int]:
    req_states = CPURequestState(
        max_num_reqs=4,
        max_model_len=max_model_len or max(64, len(tokens) + 32),
        max_num_batched_tokens=64,
        vocab_size=VOCAB_SIZE,
        device=torch.device("cpu"),
    )
    req_states.add_request(
        req_id="req",
        prompt_len=prompt_len,
        all_token_ids=tokens,
        num_computed_tokens=len(tokens),
        max_tokens=64,
    )
    return req_states, req_states.req_id_to_index["req"]


def _make_ctx(req_idx: int, input_ids: list[int]) -> LogitsContext:
    num_rows = len(input_ids)
    return LogitsContext(
        expanded_idx_mapping=torch.full((num_rows,), req_idx, dtype=torch.int64),
        idx_mapping=torch.tensor([req_idx], dtype=torch.int64),
        idx_mapping_np=np.array([req_idx], dtype=np.intp),
        expanded_local_pos=torch.arange(num_rows, dtype=torch.int32),
        input_ids=torch.tensor(input_ids, dtype=torch.int32),
        pos=torch.zeros(num_rows, dtype=torch.int32),
        seq_lens_upper_bound_np=np.full(1, num_rows, dtype=np.int64),
    )


def _append_committed(
    req_states: CPURequestState, req_idx: int, new_tokens: list[int]
) -> None:
    cur = int(req_states.total_len[req_idx])
    for offset, tok in enumerate(new_tokens):
        req_states.all_token_ids[req_idx, cur + offset] = tok
    req_states.total_len[req_idx] = cur + len(new_tokens)


class _TritonHarness:
    """Runs the real MRV2 Triton thinking-budget kernels on CPU or GPU."""

    def __init__(
        self,
        cfg: _MockReasoningConfig,
        max_num_reqs: int = 4,
        max_model_len: int = 256,
    ) -> None:
        if not torch.cuda.is_available():
            os.environ["TRITON_INTERPRET"] = "1"
        from vllm.v1.worker.gpu.sample.thinking_budget import (
            apply_thinking_budget,
        )

        self._apply_fn = apply_thinking_budget
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dev = self.device
        self.all_token_ids = torch.zeros(
            (max_num_reqs, max_model_len), dtype=torch.int32, device=dev
        )
        self.prompt_len = torch.zeros(max_num_reqs, dtype=torch.int32, device=dev)
        self.total_len = torch.zeros(max_num_reqs, dtype=torch.int32, device=dev)
        self.budget = torch.full((max_num_reqs,), -1, dtype=torch.int32, device=dev)
        self.mode = torch.zeros(max_num_reqs, dtype=torch.int32, device=dev)
        self.cached_last_start = torch.full(
            (max_num_reqs,), -1, dtype=torch.int32, device=dev
        )
        self.cached_last_end = torch.full(
            (max_num_reqs,), -1, dtype=torch.int32, device=dev
        )
        self.cached_scan_pos = torch.zeros(max_num_reqs, dtype=torch.int32, device=dev)
        self.cached_closed = torch.zeros(max_num_reqs, dtype=torch.int32, device=dev)
        self.cached_open_start = torch.full(
            (max_num_reqs,), -1, dtype=torch.int32, device=dev
        )
        self.start_ids = torch.tensor(
            cfg.reasoning_start_token_ids, dtype=torch.int32, device=dev
        )
        self.nat_end_ids = torch.tensor(
            cfg.natural_reasoning_end_token_ids, dtype=torch.int32, device=dev
        )
        self.end_ids = torch.tensor(
            cfg.reasoning_end_token_ids, dtype=torch.int32, device=dev
        )

    def set_request(
        self,
        req_idx: int,
        tokens: list[int],
        prompt_len: int,
        budget: int | None,
        mode: str = "total",
    ) -> None:
        self.all_token_ids[req_idx].zero_()
        if tokens:
            self.all_token_ids[req_idx, : len(tokens)] = torch.tensor(
                tokens, dtype=torch.int32, device=self.device
            )
        self.prompt_len[req_idx] = prompt_len
        self.total_len[req_idx] = len(tokens)
        self.budget[req_idx] = -1 if budget is None else budget
        self.mode[req_idx] = 1 if (budget is not None and mode == "total") else 0
        self.cached_last_start[req_idx] = -1
        self.cached_last_end[req_idx] = -1
        self.cached_scan_pos[req_idx] = 0
        self.cached_closed[req_idx] = 0
        self.cached_open_start[req_idx] = -1

    def append_tokens(self, req_idx: int, new_tokens: list[int]) -> None:
        cur = int(self.total_len[req_idx].item())
        if new_tokens:
            self.all_token_ids[req_idx, cur : cur + len(new_tokens)] = torch.tensor(
                new_tokens, dtype=torch.int32, device=self.device
            )
            self.total_len[req_idx] = cur + len(new_tokens)

    def apply(
        self,
        logits: torch.Tensor,
        req_ids: list[int],
        expanded_req_ids: list[int],
        input_ids: list[int],
        local_pos: list[int],
        enable_cumulative: bool = True,
    ) -> torch.Tensor:
        out = logits.to(self.device)
        self._apply_fn(
            out,
            torch.tensor(req_ids, dtype=torch.int32, device=self.device),
            torch.tensor(expanded_req_ids, dtype=torch.int32, device=self.device),
            self.budget,
            self.all_token_ids,
            self.total_len,
            torch.tensor(input_ids, dtype=torch.int32, device=self.device),
            torch.tensor(local_pos, dtype=torch.int32, device=self.device),
            self.cached_last_start,
            self.cached_last_end,
            self.cached_scan_pos,
            self.start_ids,
            self.nat_end_ids,
            self.end_ids,
            thinking_budget_mode=self.mode if enable_cumulative else None,
            prompt_len=self.prompt_len if enable_cumulative else None,
            cached_closed_tokens=self.cached_closed if enable_cumulative else None,
            cached_open_start=self.cached_open_start if enable_cumulative else None,
            enable_cumulative=enable_cumulative,
        )
        return out.cpu()


def _reference_cumulative_apply(
    tokens: list[int],
    prompt_len: int,
    budget: int,
    cfg: _MockReasoningConfig,
    row_logits: torch.Tensor,
) -> torch.Tensor:
    """Stateless reference oracle for `thinking_budget_mode="total"`."""
    out = row_logits.clone()
    start = cfg.reasoning_start_token_ids
    nat_end = cfg.natural_reasoning_end_token_ids
    forced_end = cfg.reasoning_end_token_ids
    p_len = min(prompt_len, len(tokens))

    # Determine initial open state from the prompt prefix only.
    p_last_start = -1
    for i in range(p_len - len(start) + 1):
        if tokens[i : i + len(start)] == start:
            p_last_start = i
    p_last_end = -1
    for i in range(p_len - len(nat_end) + 1):
        if tokens[i : i + len(nat_end)] == nat_end:
            p_last_end = i

    open_start = (
        p_last_start + len(start)
        if (p_last_start >= 0 and p_last_start > p_last_end)
        else -1
    )
    closed = 0

    for i in range(p_len, len(tokens)):
        if open_start < 0:
            s = i - len(start) + 1
            if s >= 0 and tokens[s : i + 1] == start:
                open_start = i + 1
        else:
            e = i - len(nat_end) + 1
            if e >= open_start and tokens[e : i + 1] == nat_end:
                closed += e - open_start
                open_start = -1

    if open_start >= 0:
        cumulative = closed + max(0, len(tokens) - open_start)
        if cumulative >= budget:
            max_p = min(len(forced_end) - 1, len(tokens) - open_start)
            end_prefix = 0
            for plen in range(1, max_p + 1):
                if tokens[-plen:] == forced_end[:plen]:
                    end_prefix = plen
            force_tok = forced_end[end_prefix]
            if out[force_tok] > -torch.inf:
                out[force_tok] = 1.0e9
    elif closed >= budget:
        prefix_len = len(start) - 1
        if prefix_len == 0 or (
            len(tokens) >= prefix_len and tokens[-prefix_len:] == start[:prefix_len]
        ):
            ban_tok = start[-1]
            if out[ban_tok] > -torch.inf:
                has_alt = bool(
                    torch.any(out[:ban_tok] > -torch.inf)
                    or torch.any(out[ban_tok + 1 :] > -torch.inf)
                )
                if has_alt:
                    out[ban_tok] = -torch.inf
    return out


@pytest.mark.parametrize("backend", ["cpu", "triton"])
def test_cumulative_regression_case_16_with_natural_close_after_10(
    backend: str,
) -> None:
    """Issue #70700 regression: budget=16, natural close after 10 tokens -> 6 left."""
    cfg = _MockReasoningConfig([START], [END], [END])
    # Prompt=[1], Block 1: START + 10 body + END, answer 20, Block 2: START + 5 body.
    base = [1, START, *range(10, 20), END, 20, START, 30, 31, 32, 33, 34]
    if backend == "cpu":
        rs, idx = _make_cpu_req_states(base, prompt_len=1)
        state = CPUThinkingBudgetState(rs, cfg)
        state.add_request(
            idx, SamplingParams(thinking_token_budget=16, thinking_budget_mode="total")
        )
        logits = torch.zeros((1, VOCAB_SIZE))
        state.apply(logits, _make_ctx(idx, [34]))
        assert torch.count_nonzero(logits) == 0  # 15/16 used

        _append_committed(rs, idx, [35])  # 16/16 used
        logits = torch.zeros((1, VOCAB_SIZE))
        state.apply(logits, _make_ctx(idx, [35]))
        assert logits[0, END] == pytest.approx(1.0e9)

        _append_committed(rs, idx, [END, 40])  # Closed & exhausted -> block reopen
        logits = torch.zeros((1, VOCAB_SIZE))
        state.apply(logits, _make_ctx(idx, [40]))
        assert logits[0, START] == -torch.inf
        assert logits[0, 41] == 0.0
    else:
        h = _TritonHarness(cfg)
        h.set_request(3, base, prompt_len=1, budget=16, mode="total")
        out = h.apply(torch.zeros((1, VOCAB_SIZE)), [3], [3], [34], [0])
        assert torch.count_nonzero(out) == 0

        h.append_tokens(3, [35])
        out = h.apply(torch.zeros((1, VOCAB_SIZE)), [3], [3], [35], [0])
        assert out[0, END] == pytest.approx(1.0e9)

        h.append_tokens(3, [END, 40])
        out = h.apply(torch.zeros((1, VOCAB_SIZE)), [3], [3], [40], [0])
        assert out[0, START] == -torch.inf
        assert out[0, 41] == 0.0


@pytest.mark.parametrize("backend", ["cpu", "triton"])
def test_per_block_default_resets_after_natural_close(backend: str) -> None:
    """Default `per_block` mode keeps resetting budget for each reasoning block."""
    cfg = _MockReasoningConfig([START], [END], [END])
    tokens = [1, START, *range(10, 20), END, 20, START, 30, 31, 32, 33, 34, 35]
    if backend == "cpu":
        rs, idx = _make_cpu_req_states(tokens, prompt_len=1)
        state = CPUThinkingBudgetState(rs, cfg)
        state.add_request(idx, SamplingParams(thinking_token_budget=16))
        logits = torch.zeros((1, VOCAB_SIZE))
        state.apply(logits, _make_ctx(idx, [35]))
        assert torch.count_nonzero(logits) == 0  # Only 6 in block 2 < 16
    else:
        h = _TritonHarness(cfg)
        h.set_request(3, tokens, prompt_len=1, budget=16, mode="per_block")
        out = h.apply(
            torch.zeros((1, VOCAB_SIZE)),
            [3],
            [3],
            [35],
            [0],
            enable_cumulative=False,
        )
        assert torch.count_nonzero(out) == 0


@pytest.mark.parametrize("backend", ["cpu", "triton"])
def test_speculative_rejected_draft_does_not_consume_cumulative_budget(
    backend: str,
) -> None:
    """Rejected speculative drafts must leave remaining cumulative budget unchanged."""
    cfg = _MockReasoningConfig([START], [END], [END])
    # 10 reasoning tokens closed, outside reasoning, 6 tokens left out of 16.
    committed = [1, START, *range(10, 20), END, 20]
    # Speculative step drafts START + 6 body + END (hits 16 at row 7, closes at 8).
    draft_inputs = [20, START, 30, 31, 32, 33, 34, 35, END]
    if backend == "cpu":
        rs, idx = _make_cpu_req_states(committed, prompt_len=1)
        state = CPUThinkingBudgetState(rs, cfg)
        state.add_request(
            idx, SamplingParams(thinking_token_budget=16, thinking_budget_mode="total")
        )
        logits = torch.zeros((len(draft_inputs), VOCAB_SIZE))
        state.apply(logits, _make_ctx(idx, draft_inputs))
        assert torch.count_nonzero(logits[:7]) == 0
        assert logits[7, END] == pytest.approx(1.0e9)
        assert logits[8, START] == -torch.inf

        # All drafts rejected; only non-thinking token 21 committed.
        _append_committed(rs, idx, [21])
        # Next block opens and emits 5 reasoning tokens -> still 1 left (not forced!).
        _append_committed(rs, idx, [START, 50, 51, 52, 53, 54])
        logits2 = torch.zeros((1, VOCAB_SIZE))
        state.apply(logits2, _make_ctx(idx, [54]))
        assert torch.count_nonzero(logits2) == 0

        # 6th token hits exact remaining allowance of 6 -> forced close.
        _append_committed(rs, idx, [55])
        logits3 = torch.zeros((1, VOCAB_SIZE))
        state.apply(logits3, _make_ctx(idx, [55]))
        assert logits3[0, END] == pytest.approx(1.0e9)
    else:
        h = _TritonHarness(cfg)
        h.set_request(2, committed, prompt_len=1, budget=16, mode="total")
        n = len(draft_inputs)
        out = h.apply(
            torch.zeros((n, VOCAB_SIZE)), [2], [2] * n, draft_inputs, list(range(n))
        )
        assert torch.count_nonzero(out[:7]) == 0
        assert out[7, END] == pytest.approx(1.0e9)
        assert out[8, START] == -torch.inf
        assert h.cached_closed[2].item() == 10
        assert h.cached_open_start[2].item() == -1

        h.append_tokens(2, [21, START, 50, 51, 52, 53, 54])
        out2 = h.apply(torch.zeros((1, VOCAB_SIZE)), [2], [2], [54], [0])
        assert torch.count_nonzero(out2) == 0

        h.append_tokens(2, [55])
        out3 = h.apply(torch.zeros((1, VOCAB_SIZE)), [2], [2], [55], [0])
        assert out3[0, END] == pytest.approx(1.0e9)


@pytest.mark.parametrize("backend", ["cpu", "triton"])
def test_structured_output_masks_preserved_at_exhaustion(backend: str) -> None:
    """In `total` mode, preserve grammar masks:
    - Inside reasoning: only favor END if END is legal (> -inf).
    - Outside reasoning: only mask START if a legal alternative (> -inf) remains.
    """
    cfg = _MockReasoningConfig([START], [END], [END])

    # Case 1: Inside reasoning at exhaustion, END is masked by structured output.
    tokens_open = [1, START, 10, 11, 12]
    logits_open_masked = torch.zeros((1, VOCAB_SIZE))
    logits_open_masked[0, END] = -torch.inf

    # Case 2: Outside reasoning at exhaustion, START is the ONLY legal token.
    tokens_closed = [1, START, 10, 11, 12, END, 20]
    logits_only_start = torch.full((1, VOCAB_SIZE), -torch.inf)
    logits_only_start[0, START] = 2.5

    # Case 3: Outside reasoning at exhaustion, START and token 42 are legal.
    logits_with_alt = torch.full((1, VOCAB_SIZE), -torch.inf)
    logits_with_alt[0, START] = 2.5
    logits_with_alt[0, 42] = 1.0

    if backend == "cpu":
        rs1, i1 = _make_cpu_req_states(tokens_open, prompt_len=1)
        s1 = CPUThinkingBudgetState(rs1, cfg)
        s1.add_request(
            i1, SamplingParams(thinking_token_budget=3, thinking_budget_mode="total")
        )
        out1 = logits_open_masked.clone()
        s1.apply(out1, _make_ctx(i1, [12]))
        assert out1[0, END] == -torch.inf  # Grammar mask preserved!

        rs2, i2 = _make_cpu_req_states(tokens_closed, prompt_len=1)
        s2 = CPUThinkingBudgetState(rs2, cfg)
        s2.add_request(
            i2, SamplingParams(thinking_token_budget=3, thinking_budget_mode="total")
        )
        out2 = logits_only_start.clone()
        s2.apply(out2, _make_ctx(i2, [20]))
        assert out2[0, START] == pytest.approx(2.5)  # Sole legal token kept!

        out3 = logits_with_alt.clone()
        s2.apply(out3, _make_ctx(i2, [20]))
        assert out3[0, START] == -torch.inf
        assert out3[0, 42] == pytest.approx(1.0)
    else:
        h = _TritonHarness(cfg)
        h.set_request(0, tokens_open, prompt_len=1, budget=3, mode="total")
        out1 = h.apply(logits_open_masked.clone(), [0], [0], [12], [0])
        assert out1[0, END] == -torch.inf

        h.set_request(1, tokens_closed, prompt_len=1, budget=3, mode="total")
        out2 = h.apply(logits_only_start.clone(), [1], [1], [20], [0])
        assert out2[0, START] == pytest.approx(2.5)

        out3 = h.apply(logits_with_alt.clone(), [1], [1], [20], [0])
        assert out3[0, START] == -torch.inf
        assert out3[0, 42] == pytest.approx(1.0)


@pytest.mark.parametrize("backend", ["cpu", "triton"])
def test_multiturn_prompt_history_not_charged_and_resumed_open_block_counted(
    backend: str,
) -> None:
    """Closed reasoning blocks inside `[:prompt_len]` do not eat the new turn's budget,
    while an open trailing block at `prompt_len` (chat template or resumed) does."""
    cfg = _MockReasoningConfig([START], [END], [END])
    # Prior turn had 5 reasoning tokens in prompt; new turn ends with START.
    prompt = [1, START, 10, 11, 12, 13, 14, END, 20, 21, START]
    p_len = len(prompt)
    tokens = [*prompt, 30, 31]  # 2 tokens in current turn (< budget 3)

    if backend == "cpu":
        rs, idx = _make_cpu_req_states(tokens, prompt_len=p_len)
        s = CPUThinkingBudgetState(rs, cfg)
        s.add_request(
            idx, SamplingParams(thinking_token_budget=3, thinking_budget_mode="total")
        )
        logits = torch.zeros((1, VOCAB_SIZE))
        s.apply(logits, _make_ctx(idx, [31]))
        assert torch.count_nonzero(logits) == 0  # Only 2/3 used, prior 5 ignored!

        _append_committed(rs, idx, [32])  # 3/3 used
        logits = torch.zeros((1, VOCAB_SIZE))
        s.apply(logits, _make_ctx(idx, [32]))
        assert logits[0, END] == pytest.approx(1.0e9)
    else:
        h = _TritonHarness(cfg)
        h.set_request(0, tokens, prompt_len=p_len, budget=3, mode="total")
        out = h.apply(torch.zeros((1, VOCAB_SIZE)), [0], [0], [31], [0])
        assert torch.count_nonzero(out) == 0

        h.append_tokens(0, [32])
        out = h.apply(torch.zeros((1, VOCAB_SIZE)), [0], [0], [32], [0])
        assert out[0, END] == pytest.approx(1.0e9)


@pytest.mark.parametrize("backend", ["cpu", "triton"])
def test_multitoken_markers_budget_zero_nested_start_and_mixed_batch(
    backend: str,
) -> None:
    """Multi-token START/END markers, budget=0, nested START, and mixed batch."""
    cfg = _MockReasoningConfig([START_A, START_B], [END_A, END_B], [END_A, END_B])
    # Req 0: total budget=4, block 1 has 2 body tokens (NAT_END tokens not charged!),
    # block 2 opens with nested [START_A, START_B] inside -> must NOT reset!
    t0 = [
        1,
        START_A,
        START_B,
        10,
        11,
        END_A,
        END_B,
        20,
        START_A,
        START_B,
        START_A,
        START_B,
    ]
    # Req 1: total budget=0 outside reasoning with tail matching START_A -> ban START_B!
    t1 = [1, 20, START_A]
    # Req 2: per_block budget=2 in same batch (block 2 has 1 body token < 2)
    t2 = [1, START_A, START_B, 10, 11, END_A, END_B, 20, START_A, START_B, 30]
    if backend == "cpu":
        rs = CPURequestState(4, 128, 32, VOCAB_SIZE, torch.device("cpu"))
        rs.add_request("r0", 1, t0, len(t0), 32)
        rs.add_request("r1", 1, t1, len(t1), 32)
        rs.add_request("r2", 1, t2, len(t2), 32)
        i0 = rs.req_id_to_index["r0"]
        i1 = rs.req_id_to_index["r1"]
        i2 = rs.req_id_to_index["r2"]
        state = CPUThinkingBudgetState(rs, cfg)
        state.add_request(
            i0, SamplingParams(thinking_token_budget=4, thinking_budget_mode="total")
        )
        state.add_request(
            i1, SamplingParams(thinking_token_budget=0, thinking_budget_mode="total")
        )
        state.add_request(
            i2,
            SamplingParams(thinking_token_budget=2, thinking_budget_mode="per_block"),
        )
        logits = torch.zeros((3, VOCAB_SIZE))
        ctx = LogitsContext(
            expanded_idx_mapping=torch.tensor([i0, i1, i2], dtype=torch.int64),
            idx_mapping=torch.tensor([i0, i1, i2], dtype=torch.int64),
            idx_mapping_np=np.array([i0, i1, i2], dtype=np.intp),
            expanded_local_pos=torch.zeros(3, dtype=torch.int32),
            input_ids=torch.tensor([START_B, START_A, 30], dtype=torch.int32),
            pos=torch.zeros(3, dtype=torch.int32),
            seq_lens_upper_bound_np=np.ones(3, dtype=np.int64),
        )
        state.apply(logits, ctx)
        # 2 + 2 (nested start counted) = 4 >= 4
        assert logits[0, END_A] == pytest.approx(1.0e9)
        assert logits[1, START_B] == -torch.inf  # tail=START_A -> ban START_B
        assert logits[1, START_A] == 0.0  # START_A itself not banned
        assert torch.count_nonzero(logits[2]) == 0  # per_block reset: 1 < 2
    else:
        h = _TritonHarness(cfg)
        h.set_request(0, t0, prompt_len=1, budget=4, mode="total")
        h.set_request(1, t1, prompt_len=1, budget=0, mode="total")
        h.set_request(2, t2, prompt_len=1, budget=2, mode="per_block")
        out = h.apply(
            torch.zeros((3, VOCAB_SIZE)),
            [0, 1, 2],
            [0, 1, 2],
            [START_B, START_A, 30],
            [0, 0, 0],
        )
        assert out[0, END_A] == pytest.approx(1.0e9)
        assert out[1, START_B] == -torch.inf
        assert out[1, START_A] == 0.0
        assert torch.count_nonzero(out[2]) == 0


@pytest.mark.parametrize("backend", ["cpu", "triton"])
def test_incremental_scan_rollback_and_slot_reuse(backend: str) -> None:
    """Verify O(1) incremental scan advancement, rollback rescan, and slot reuse."""
    cfg = _MockReasoningConfig([START], [END], [END])
    tokens = [1, START, 10, 11, END, 20]
    if backend == "cpu":
        rs, idx = _make_cpu_req_states(tokens, prompt_len=1)
        state = CPUThinkingBudgetState(rs, cfg)
        state.add_request(
            idx, SamplingParams(thinking_token_budget=4, thinking_budget_mode="total")
        )
        state.apply(torch.zeros((1, VOCAB_SIZE)), _make_ctx(idx, [20]))
        assert state.cached_scan_pos[idx] == len(tokens)
        assert state.cached_closed_tokens[idx] == 2

        # Simulate preemption rollback (total_len shrinks below cached_scan_pos).
        rs.total_len[idx] = 3  # [1, START, 10]
        state.apply(torch.zeros((1, VOCAB_SIZE)), _make_ctx(idx, [10]))
        assert state.cached_scan_pos[idx] == 3
        assert state.cached_closed_tokens[idx] == 0
        assert state.cached_open_start[idx] == 2

        # Reuse slot with a per_block request -> stale cumulative state cleared.
        rs.all_token_ids[idx, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
        rs.total_len[idx] = len(tokens)
        state.add_request(idx, SamplingParams(thinking_token_budget=2))
        logits = torch.zeros((1, VOCAB_SIZE))
        state.apply(logits, _make_ctx(idx, [20]))
        assert torch.count_nonzero(logits) == 0  # per_block does not ban START
    else:
        h = _TritonHarness(cfg)
        h.set_request(1, tokens, prompt_len=1, budget=4, mode="total")
        h.apply(torch.zeros((1, VOCAB_SIZE)), [1], [1], [20], [0])
        assert h.cached_scan_pos[1].item() == len(tokens)
        assert h.cached_closed[1].item() == 2

        h.total_len[1] = 3
        h.apply(torch.zeros((1, VOCAB_SIZE)), [1], [1], [10], [0])
        assert h.cached_scan_pos[1].item() == 3
        assert h.cached_closed[1].item() == 0
        assert h.cached_open_start[1].item() == 2


@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(_MockReasoningConfig([START], [END], [END]), id="single-token"),
        pytest.param(
            _MockReasoningConfig([START_A, START_B], [END_A, END_B], [END_A, END_B]),
            id="multi-token",
        ),
        pytest.param(
            _MockReasoningConfig([START], [END_A, END_B], [END]),
            id="distinct-forced-end",
        ),
    ],
)
def test_randomized_cpu_triton_oracle_parity(cfg: _MockReasoningConfig) -> None:
    """Bit-for-bit parity across CPU sampler, Triton kernels, and stateless oracle
    over randomized multi-block, speculative-draft, and structured-mask traces."""
    rng = random.Random(20261207 + len(cfg.reasoning_start_token_ids))
    # Weighted alphabet so markers open/close frequently across multiple blocks.
    alphabet = (
        [10, 11, 12, 13, 20, 21]
        + cfg.reasoning_start_token_ids * 3
        + cfg.natural_reasoning_end_token_ids * 3
        + cfg.reasoning_end_token_ids * 2
    )
    for trial in range(15):
        prompt_len = rng.randint(1, 8)
        prompt = [rng.choice(alphabet) for _ in range(prompt_len)]
        budget = rng.choice([0, 1, 2, 3, 5, 8])

        rs, idx = _make_cpu_req_states(prompt, prompt_len=prompt_len, max_model_len=128)
        cpu_state = CPUThinkingBudgetState(rs, cfg)
        cpu_state.add_request(
            idx,
            SamplingParams(thinking_token_budget=budget, thinking_budget_mode="total"),
        )
        triton_h = _TritonHarness(cfg, max_num_reqs=4, max_model_len=128)
        triton_h.set_request(
            idx, prompt, prompt_len=prompt_len, budget=budget, mode="total"
        )

        committed = list(prompt)
        for _step in range(10):
            k = rng.randint(0, 4)  # speculative draft tokens
            draft = [rng.choice(alphabet) for _ in range(k)]
            input_ids = [committed[-1], *draft]
            num_rows = len(input_ids)

            base_logits = torch.zeros((num_rows, VOCAB_SIZE), dtype=torch.float32)
            # Randomly apply structured-output-style -inf masks on some rows.
            for r in range(num_rows):
                mask_kind = rng.randint(0, 3)
                if mask_kind == 1:
                    base_logits[r, cfg.reasoning_end_token_ids[0]] = -torch.inf
                elif mask_kind == 2:
                    base_logits[r, :] = -torch.inf
                    base_logits[r, cfg.reasoning_start_token_ids[-1]] = 1.5
                elif mask_kind == 3:
                    base_logits[r, :] = -torch.inf
                    base_logits[r, cfg.reasoning_start_token_ids[-1]] = 1.5
                    base_logits[r, 7] = 0.5

            cpu_out = base_logits.clone()
            cpu_state.apply(cpu_out, _make_ctx(idx, input_ids))

            triton_out = triton_h.apply(
                base_logits.clone(),
                [idx],
                [idx] * num_rows,
                input_ids,
                list(range(num_rows)),
            )

            torch.testing.assert_close(
                triton_out,
                cpu_out,
                equal_nan=True,
                msg=(
                    f"CPU vs Triton mismatch: trial={trial}, "
                    f"committed={committed}, draft={draft}"
                ),
            )
            for r in range(num_rows):
                effective = committed + draft[:r]
                ref = _reference_cumulative_apply(
                    effective, prompt_len, budget, cfg, base_logits[r]
                )
                torch.testing.assert_close(
                    cpu_out[r],
                    ref,
                    equal_nan=True,
                    msg=(
                        f"CPU vs Oracle mismatch: trial={trial}, "
                        f"row={r}, effective={effective}"
                    ),
                )

            # Commit 1..3 new tokens (reject, partial accept, or full accept).
            accept = rng.randint(0, k)
            new_toks = draft[:accept] + [rng.choice(alphabet)]
            committed.extend(new_toks)
            _append_committed(rs, idx, new_toks)
            triton_h.append_tokens(idx, new_toks)


def test_gpu_thinking_budget_state_class_lifecycle_and_slot_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise `ThinkingBudgetState` staging, mode dirtying, mixed batch, and
    slot reuse directly on CPU via `NonUvaBuffer` + `TRITON_INTERPRET=1`."""
    from types import SimpleNamespace

    import vllm.v1.worker.gpu.buffer_utils as buf_utils
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext as GpuCtx
    from vllm.v1.worker.gpu.sample.thinking_budget import ThinkingBudgetState

    use_cuda = torch.cuda.is_available() and current_platform.is_cuda_alike()
    if not use_cuda:
        monkeypatch.setenv("TRITON_INTERPRET", "1")
        monkeypatch.setattr(buf_utils, "is_uva_available", lambda: False)
        monkeypatch.setattr(buf_utils, "is_pin_memory_available", lambda: False)

    device = torch.device("cuda" if use_cuda else "cpu")
    all_ids = torch.zeros((4, 64), dtype=torch.int32, device=device)
    t0 = [1, START, 10, 11, END, 20, START, 30]  # 2 closed + 1 open = 3
    all_ids[0, : len(t0)] = torch.tensor(t0, dtype=torch.int32, device=device)
    req_states = SimpleNamespace(
        max_num_reqs=4,
        device=device,
        all_token_ids=SimpleNamespace(gpu=all_ids),
        total_len=SimpleNamespace(
            gpu=torch.tensor([len(t0), 0, 0, 0], dtype=torch.int32, device=device)
        ),
        prompt_len=SimpleNamespace(
            gpu=torch.tensor([1, 1, 1, 1], dtype=torch.int32, device=device)
        ),
    )
    cfg = _MockReasoningConfig([START], [END], [END])
    state = ThinkingBudgetState(req_states, cfg)

    # Mode="total" without budget must NOT activate thinking budget.
    assert state.add_request(1, SamplingParams(thinking_budget_mode="total")) is False
    assert not state.use_cumulative_budget[1]

    # Mode="total" with budget=3 activates cumulative mode and forces END at 3.
    assert (
        state.add_request(
            0, SamplingParams(thinking_token_budget=3, thinking_budget_mode="total")
        )
        is True
    )
    state.apply_staged_writes()
    assert state.use_cumulative_budget[0]

    logits = torch.zeros((1, VOCAB_SIZE), device=device)
    idx = torch.tensor([0], dtype=torch.int32, device=device)
    ctx = GpuCtx(
        expanded_idx_mapping=idx,
        idx_mapping=idx,
        idx_mapping_np=np.array([0], dtype=np.int32),
        expanded_local_pos=torch.tensor([0], dtype=torch.int32, device=device),
        input_ids=torch.tensor([30], dtype=torch.int32, device=device),
        pos=torch.tensor([0], dtype=torch.int32, device=device),
        seq_lens_upper_bound_np=np.array([1], dtype=np.int64),
    )
    state.apply(logits, ctx)
    assert logits[0, END].item() == pytest.approx(1.0e9)

    # Slot reuse switching from total -> per_block clears cumulative caches & mode.
    state.add_request(0, SamplingParams(thinking_token_budget=3))
    state.apply_staged_writes()
    assert not state.use_cumulative_budget[0]
    assert state.cached_closed_tokens[0].item() == 0
    assert state.cached_open_start[0].item() == -1

    logits2 = torch.zeros((1, VOCAB_SIZE), device=device)
    state.apply(logits2, ctx)
    assert torch.count_nonzero(logits2).item() == 0  # per_block only sees 1 < 3
