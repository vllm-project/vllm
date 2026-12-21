# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Model Runner V2 inference trace-replay.

Trace-replay forces the sampler to emit a predetermined sequence of decode
token IDs. The replay step for a request is derived from GPU state as
`total_len - prompt_len` (output tokens produced so far), and the trace token
overwrites the sampled token in place before logprobs are computed.
"""

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip("CUDA required for trace-replay tests", allow_module_level=True)

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.trace_replay import (
    TraceReplayState,
    apply_trace_tokens,
    apply_trace_tokens_to_verified,
)
from vllm.v1.worker.gpu.states import RequestState

DEVICE = current_platform.device_type
TEST_MAX_MODEL_LEN = 2048


def _i32(x) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.int32, device=DEVICE)


def _i64(x) -> torch.Tensor:
    return torch.tensor(x, dtype=torch.int64, device=DEVICE)


def _trace_state(max_num_reqs: int) -> TraceReplayState:
    """Build a state whose req_states exposes the buffers apply_trace reads.

    total_len/prompt_len are written by the caller to position each request at
    the desired replay step.
    """
    req_states = cast(
        RequestState,
        SimpleNamespace(
            max_num_reqs=max_num_reqs,
            max_model_len=TEST_MAX_MODEL_LEN,
            device=torch.device(DEVICE),
            total_len=SimpleNamespace(
                gpu=torch.zeros(max_num_reqs, dtype=torch.int32, device=DEVICE)
            ),
            prompt_len=SimpleNamespace(
                gpu=torch.zeros(max_num_reqs, dtype=torch.int32, device=DEVICE)
            ),
        ),
    )
    return TraceReplayState(req_states)


def _set_lens(state: TraceReplayState, total_len, prompt_len) -> None:
    """Position each request at a replay step via total_len - prompt_len."""
    state.req_states.total_len.gpu[: len(total_len)] = _i32(total_len)
    state.req_states.prompt_len.gpu[: len(prompt_len)] = _i32(prompt_len)


# ------------------------------ Kernel ------------------------------------


def test_replay_overwrites_sampled_at_each_step():
    """The trace token for the current step replaces the sampled token."""
    trace = [[100, 101, 102], [200, 201, 202]]
    trace_len = _i32([3, 3])
    trace_token_ids = torch.zeros(
        2, TEST_MAX_MODEL_LEN, dtype=torch.int32, device=DEVICE
    )
    for i, t in enumerate(trace):
        trace_token_ids[i, : len(t)] = _i32(t)
    prompt_len = _i32([5, 8])
    idx_mapping = _i32([0, 1])

    for step in range(3):
        sampled = _i64([-7, -7])  # sentinel that must be overwritten
        total_len = _i32([5 + step, 8 + step])
        apply_trace_tokens(
            sampled, idx_mapping, trace_token_ids, trace_len, total_len, prompt_len
        )
        assert sampled.tolist() == [trace[0][step], trace[1][step]]


def test_past_end_of_trace_leaves_sampled_untouched():
    """Once step >= trace_len, the sampler's own token is kept."""
    trace_token_ids = torch.zeros(
        1, TEST_MAX_MODEL_LEN, dtype=torch.int32, device=DEVICE
    )
    trace_token_ids[0, :2] = _i32([100, 101])
    trace_len = _i32([2])
    prompt_len = _i32([4])
    idx_mapping = _i32([0])

    sampled = _i64([999])
    total_len = _i32([4 + 2])  # step == 2 == trace_len -> out of range
    apply_trace_tokens(
        sampled, idx_mapping, trace_token_ids, trace_len, total_len, prompt_len
    )
    assert sampled.tolist() == [999]


def test_non_trace_request_untouched():
    """trace_len == 0 means the request never uses replay."""
    trace_token_ids = torch.zeros(
        1, TEST_MAX_MODEL_LEN, dtype=torch.int32, device=DEVICE
    )
    trace_len = _i32([0])
    prompt_len = _i32([3])
    idx_mapping = _i32([0])

    sampled = _i64([42])
    total_len = _i32([3])
    apply_trace_tokens(
        sampled, idx_mapping, trace_token_ids, trace_len, total_len, prompt_len
    )
    assert sampled.tolist() == [42]


def test_idx_mapping_indirection_and_negative_skip():
    """batch_idx -> req_state_idx indirection, and negative entries are skipped."""
    # req_state 0: no trace; req_state 1: trace [500, 501].
    trace_token_ids = torch.zeros(
        2, TEST_MAX_MODEL_LEN, dtype=torch.int32, device=DEVICE
    )
    trace_token_ids[1, :2] = _i32([500, 501])
    trace_len = _i32([0, 2])
    prompt_len = _i32([10, 6])

    # batch: [maps to state 1, masked (-1), maps to state 0].
    idx_mapping = _i32([1, -1, 0])
    sampled = _i64([1, 2, 3])
    # Indexed by req_state_idx: state 0 at total_len=10, state 1 at step 1.
    total_len = _i32([10, 6 + 1])
    apply_trace_tokens(
        sampled, idx_mapping, trace_token_ids, trace_len, total_len, prompt_len
    )
    # batch 0 -> state 1 step 1 -> 501; batch 1 masked; batch 2 -> state 0 no trace.
    assert sampled.tolist() == [501, 2, 3]


# --------------------------- TraceReplayState -----------------------------


def test_state_end_to_end():
    """add_request -> apply_staged_writes -> apply_trace overwrites correctly."""
    state = _trace_state(4)
    state.add_request(0, SamplingParams(trace_decode_token_ids=[11, 22, 33]))
    state.add_request(1, SamplingParams())  # no trace
    state.apply_staged_writes()

    idx_mapping = _i32([0, 1])
    sampled = _i64([-1, -1])
    _set_lens(state, [7 + 1, 7, 0, 0], [7, 7, 0, 0])  # req 0 at step 1
    state.apply_trace(sampled, idx_mapping)
    assert sampled.tolist() == [22, -1]


def test_state_leaves_non_trace_batch_unchanged():
    """Requests with trace_len == 0 remain unchanged after a trace was seen."""
    state = _trace_state(4)
    state.add_request(0, SamplingParams(trace_decode_token_ids=[11, 22]))
    state.add_request(1, SamplingParams())
    state.apply_staged_writes()

    # Only the non-trace request (state 1) is in this batch.
    idx_mapping = _i32([1])
    sampled = _i64([555])
    _set_lens(state, [0, 7, 0, 0], [7, 7, 0, 0])
    state.apply_trace(sampled, idx_mapping)
    assert sampled.tolist() == [555]


def test_slot_reuse_clears_trace():
    """Reusing a slot for a non-trace request must not replay stale tokens."""
    state = _trace_state(2)
    state.add_request(0, SamplingParams(trace_decode_token_ids=[11, 22]))
    state.apply_staged_writes()
    # Slot 0 reused by a request without a trace.
    state.add_request(0, SamplingParams())
    state.apply_staged_writes()

    idx_mapping = _i32([0])
    sampled = _i64([888])
    _set_lens(state, [3, 0], [3, 0])
    state.apply_trace(sampled, idx_mapping)
    assert sampled.tolist() == [888]


class TestApplyTraceToVerified:
    @pytest.mark.parametrize(
        "drafts,trace,step,expected_tokens,expected_num_sampled",
        [
            ([10, 11, 12], [10, 11, 12, 13, 14], 0, [10, 11, 12, 13], 4),
            ([10, 99, 12], [10, 11, 12, 13, 14], 0, [10, 11], 2),
            ([99, 11, 12], [10, 11, 12, 13, 14], 0, [10], 1),
            ([-1, -1, -1], [10, 11, 12, 13, 14], 0, [10], 1),
            ([11, 12, 13], [10, 11, 12, 13, 14], 1, [11, 12, 13, 14], 4),
            ([12, 13, 14], [10, 11, 12, 13, 14], 2, [12, 13, 14], 3),
            ([13, 14, 15], [10, 11, 12, 13, 14], 3, [13, 14], 2),
            ([], [10, 11, 12], 1, [11], 1),
        ],
        ids=[
            "all-accepted",
            "reject-middle",
            "reject-first",
            "placeholder-drafts",
            "offset-step",
            "trace-ends-at-bonus",
            "trace-ends-mid-step",
            "no-drafts",
        ],
    )
    def test_accepts_drafts_matching_trace(
        self, drafts, trace, step, expected_tokens, expected_num_sampled
    ):
        num_steps = 3
        prompt_len = 6
        trace_token_ids = torch.zeros(
            1, TEST_MAX_MODEL_LEN, dtype=torch.int32, device=DEVICE
        )
        trace_token_ids[0, : len(trace)] = _i32(trace)
        sampled = torch.full((1, num_steps + 1), -7, dtype=torch.int64, device=DEVICE)
        num_sampled = _i32([1])
        draft_sampled = _i64([5, *drafts])
        cu_num_logits = _i32([0, len(drafts) + 1])

        apply_trace_tokens_to_verified(
            sampled,
            num_sampled,
            draft_sampled,
            cu_num_logits,
            _i32([0]),
            trace_token_ids,
            _i32([len(trace)]),
            _i32([prompt_len + step]),
            _i32([prompt_len]),
        )

        assert num_sampled.tolist() == [expected_num_sampled]
        assert sampled[0, :expected_num_sampled].tolist() == expected_tokens

    def test_batch_with_mixed_requests(self):
        trace_token_ids = torch.zeros(
            3, TEST_MAX_MODEL_LEN, dtype=torch.int32, device=DEVICE
        )
        trace_token_ids[0, :4] = _i32([100, 101, 102, 103])
        trace_token_ids[2, :3] = _i32([300, 301, 302])
        trace_len = _i32([4, 0, 3])
        prompt_len = _i32([4, 4, 4])
        total_len = _i32([5, 9, 7])
        sampled = torch.tensor(
            [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]],
            dtype=torch.int64,
            device=DEVICE,
        )
        num_sampled = _i32([1, 2, 3, 1])
        draft_sampled = _i64([0, 101, 102, 0, 5, 6, 0, 0, 0, 7])
        cu_num_logits = _i32([0, 3, 6, 9, 10])
        idx_mapping = _i32([0, 1, -1, 2])

        apply_trace_tokens_to_verified(
            sampled,
            num_sampled,
            draft_sampled,
            cu_num_logits,
            idx_mapping,
            trace_token_ids,
            trace_len,
            total_len,
            prompt_len,
        )

        assert num_sampled.tolist() == [3, 2, 3, 1]
        assert sampled.tolist() == [
            [101, 102, 103],
            [4, 5, 6],
            [7, 8, 9],
            [10, 11, 12],
        ]


def test_empty_batch_skips_launch(monkeypatch):
    from vllm.v1.worker.gpu.sample import trace_replay

    class _RecordingKernel:
        def __init__(self):
            self.grids = []

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                self.grids.append(tuple(grid))

            return launch

    replay = _RecordingKernel()
    verified = _RecordingKernel()
    monkeypatch.setattr(trace_replay, "_trace_replay_kernel", replay)
    monkeypatch.setattr(trace_replay, "_trace_replay_verified_kernel", verified)

    empty_i64 = torch.empty(0, dtype=torch.int64, device=DEVICE)
    empty_i32 = torch.empty(0, dtype=torch.int32, device=DEVICE)
    empty_trace = torch.empty((0, 8), dtype=torch.int32, device=DEVICE)
    apply_trace_tokens(
        empty_i64, empty_i32, empty_trace, empty_i32, empty_i32, empty_i32
    )
    apply_trace_tokens_to_verified(
        torch.empty((0, 4), dtype=torch.int64, device=DEVICE),
        empty_i32,
        empty_i64,
        _i32([0]),
        empty_i32,
        empty_trace,
        empty_i32,
        empty_i32,
        empty_i32,
    )
    assert replay.grids == []
    assert verified.grids == []

    sampled = torch.zeros(2, dtype=torch.int64, device=DEVICE)
    trace = torch.zeros((2, 8), dtype=torch.int32, device=DEVICE)
    lens = torch.zeros(2, dtype=torch.int32, device=DEVICE)
    idx = _i32([0, 1])
    apply_trace_tokens(sampled, idx, trace, lens, lens, lens)
    apply_trace_tokens_to_verified(
        torch.zeros((2, 4), dtype=torch.int64, device=DEVICE),
        torch.zeros(2, dtype=torch.int32, device=DEVICE),
        torch.zeros(10, dtype=torch.int64, device=DEVICE),
        torch.zeros(3, dtype=torch.int32, device=DEVICE),
        idx,
        trace,
        lens,
        lens,
        lens,
    )
    assert replay.grids == [(2,)]
    assert verified.grids == [(2,)]
