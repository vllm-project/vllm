# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the -1 unproposed draft-slot sentinel in GPUModelRunner."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.worker.gpu.input_batch import combine_sampled_and_draft_tokens
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
from vllm.v1.worker.gpu.states import RequestState

DEVICE = current_platform.device_type


def test_request_state_initializes_and_resets_draft_tokens_to_sentinel():
    """Unproposed draft slots must hold -1, not valid vocab token ID 0."""
    states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=3,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    assert (states.draft_tokens == -1).all()

    states.add_request(
        req_id="req-a",
        prompt_len=8,
        all_token_ids=list(range(10, 18)),
        num_computed_tokens=7,
        max_tokens=16,
    )
    idx_a = states.req_id_to_index["req-a"]
    assert states.draft_tokens[idx_a].tolist() == [-1, -1, -1]

    # Simulate proposed drafts followed by slot reuse for a new request.
    states.draft_tokens[idx_a] = torch.tensor([0, 42, 99], dtype=torch.int64)
    states.remove_request("req-a")
    states.add_request(
        req_id="req-b",
        prompt_len=5,
        all_token_ids=[1, 2, 3, 4, 5],
        num_computed_tokens=4,
        max_tokens=16,
    )
    idx_b = states.req_id_to_index["req-b"]
    assert idx_b == idx_a
    assert states.draft_tokens[idx_b].tolist() == [-1, -1, -1]


def test_request_state_zero_speculative_steps():
    """Zero speculative steps must remain a no-op with an empty (N, 0) tensor."""
    states = RequestState(
        max_num_reqs=2,
        max_model_len=32,
        max_num_batched_tokens=32,
        num_speculative_steps=0,
        vocab_size=64,
        device=torch.device("cpu"),
    )
    assert states.draft_tokens.shape == (2, 0)
    states.add_request(
        req_id="req-0",
        prompt_len=4,
        all_token_ids=[1, 2, 3, 4],
        num_computed_tokens=0,
        max_tokens=8,
    )
    assert states.draft_tokens.shape == (2, 0)


def test_padded_first_decode_step_reports_zero_drafted_and_verified():
    """A padded 1 + K first decode step (prefix-cache hit or P/D remote KV load)
    has never run the drafter and must report 0 drafted and 0 verified tokens,
    while a co-batched decode request reports only its non-sentinel drafts."""
    states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=3,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    # req-running already proposed 2 drafts (third slot unproposed -> -1).
    states.add_request("req-running", 8, list(range(8)), 8, 16)
    idx_running = states.req_id_to_index["req-running"]
    states.draft_tokens[idx_running] = torch.tensor([0, 17, -1], dtype=torch.int64)

    # req-padded enters on a 1 + K padded first step (num_computed == prompt_len - 1).
    states.add_request("req-padded", 8, list(range(8)), 7, 16)
    idx_padded = states.req_id_to_index["req-padded"]

    runner: Any = GPUModelRunner.__new__(GPUModelRunner)
    runner.speculator = object()
    runner.draft_early_exit = None
    runner.req_states = states
    runner.model_state = SimpleNamespace(num_new_sampled_tokens_per_step=1)

    input_batch: Any = SimpleNamespace(
        num_draft_tokens_per_req=np.array([3, 3], dtype=np.int32),
        idx_mapping=torch.tensor([idx_running, idx_padded], dtype=torch.int64),
        cu_num_logits=torch.tensor([0, 4, 8], dtype=torch.int32),
    )

    num_drafted, num_verified = runner._get_num_drafted_and_verified(input_batch)
    assert num_drafted is not None and num_verified is not None
    # Note: token ID 0 in req-running is counted as a real draft, while -1 is not.
    assert num_drafted.tolist() == [2, 0]
    assert num_verified.tolist() == [2, 0]


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Triton kernels require CUDA, ROCm, or XPU",
)
def test_combine_and_gather_preserve_embedding_safety_and_reject_unproposed():
    """combine_sampled_and_draft_tokens must clamp -1 sentinels to 0 in
    input_ids so embedding lookups stay in bounds, while gather_draft_sampled
    must consult req_states.draft_tokens so unproposed (-1) slots are rejected
    even past prefill without rejecting a genuinely proposed token ID 0."""
    device = torch.device(DEVICE)
    vocab_size = 64
    embed = torch.nn.Embedding(vocab_size, 8, device=device)

    # Request 0 (slot 2): padded 1 + 3 first decode step (num_computed=7,
    # prefill_len=8, seq_len=11). Prompt tail token 31 at position 7 must stay
    # intact, and unproposed [-1, -1, -1] draft slots must clamp to 0 in
    # input_ids and gather back as -1 in draft_sampled.
    # Request 1 (slot 0): past-prefill decode step (num_computed=10,
    # prefill_len=8, seq_len=14) where slot 0 proposed valid token ID 0,
    # slot 1 proposed token ID 23, and slot 2 was unproposed (-1).
    input_ids = torch.tensor(
        [31, 9, 9, 9, 5, 5, 5, 5], dtype=torch.int32, device=device
    )
    positions = torch.tensor(
        [7, 8, 9, 10, 10, 11, 12, 13], dtype=torch.int32, device=device
    )
    idx_mapping = torch.tensor([2, 0], dtype=torch.int32, device=device)
    last_sampled_tokens = torch.tensor(
        [[19], [0], [44], [0]], dtype=torch.int64, device=device
    )
    query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([11, 14], dtype=torch.int32, device=device)
    prefill_len = torch.tensor([8, 8, 8, 8], dtype=torch.int32, device=device)
    draft_tokens = torch.full((4, 3), -1, dtype=torch.int64, device=device)
    draft_tokens[0] = torch.tensor([0, 23, -1], dtype=torch.int64, device=device)
    cu_num_logits = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)

    logits_indices = combine_sampled_and_draft_tokens(
        input_ids=input_ids,
        idx_mapping=idx_mapping,
        last_sampled_tokens=last_sampled_tokens,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        prefill_len=prefill_len,
        draft_tokens=draft_tokens,
        cu_num_logits=cu_num_logits,
        num_logits=8,
        num_new_sampled_tokens=1,
    )

    # All input_ids must be non-negative valid vocab IDs for embedding lookup.
    assert input_ids.tolist() == [31, 0, 0, 0, 19, 0, 23, 0]
    assert embed(input_ids).shape == (8, 8)
    # Persistent draft_tokens buffer must retain its -1 sentinels.
    assert draft_tokens[2].tolist() == [-1, -1, -1]
    assert draft_tokens[0].tolist() == [0, 23, -1]

    expanded_idx_mapping = torch.tensor(
        [2, 2, 2, 2, 0, 0, 0, 0], dtype=torch.int32, device=device
    )
    expanded_local_pos = torch.tensor(
        [0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int32, device=device
    )
    draft_sampled, out_pos = gather_draft_sampled(
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
        draft_tokens=draft_tokens,
    )

    # Request 0: prompt tail token 31 at local_pos 0, all 3 padded slots -> -1.
    # Request 1: committed token 19 at local_pos 0, proposed token 0 kept as 0,
    # proposed token 23 kept as 23, unproposed trailing slot -> -1.
    assert draft_sampled.tolist() == [31, -1, -1, -1, 19, 0, 23, -1]
    assert out_pos.tolist() == positions.tolist()

    # Backward-compatible 6-argument call (draft_tokens=None) must still compile
    # and reject prefill-starting placeholder slots.
    compat_sampled, compat_pos = gather_draft_sampled(
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
    )
    assert compat_sampled[:4].tolist() == [31, -1, -1, -1]
    assert compat_pos.tolist() == positions.tolist()
