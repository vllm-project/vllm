# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel-level regression test for `_prepare_prefill_inputs_kernel`.

`InputBuffers` is persistent and this kernel is its only writer on the prefill
path, so a row the kernel skips keeps whatever an earlier batch left there. The
kernel used to write `draft_positions` / `draft_input_ids` over the accepted
prefix only, while the draft prefill forward runs over the whole scheduled
window (so it can reuse the target's attention metadata and slot mappings):
rejected rows therefore ran with another request's position and token id.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    prepare_prefill_inputs,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

MAX_NUM_REQS = 5
BUF_TOKENS = 16
# Seeded into the persistent buffers: no row may keep these.
STALE_POS = 77777
STALE_TOK = 88888


def test_prepare_prefill_inputs_writes_the_whole_window():
    device = torch.device("cuda")

    # Per request (window, num_sampled, num_rejected):
    #   req 0: 4, 1, 2 -> accepted prefix 2 (verification, 2 rejected tokens)
    #   req 1: 3, 1, 0 -> accepted prefix 3 (verification, nothing rejected)
    #   req 2: 3, 0, 0 -> accepted prefix 3 (chunked prefill)
    #   req 3: 2, 0, 1 -> accepted prefix 1 (chunked prefill)
    # `get_num_sampled_and_rejected` zeroes `num_rejected` for chunked prefill, so
    # req 3 is an unreachable combination in production; it is kept because the
    # kernel branches on `num_sampled` and `num_rejected` independently.
    query_start_loc = torch.tensor([0, 4, 7, 10, 12], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([104, 203, 8, 6], dtype=torch.int32, device=device)
    idx_mapping = torch.tensor([2, 0, 4, 1], dtype=torch.int32, device=device)
    target_input_ids = torch.tensor(
        [10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41],
        dtype=torch.int32,
        device=device,
    )
    target_positions = torch.tensor(
        [100, 101, 102, 103, 200, 201, 202, 5, 6, 7, 8, 9],
        dtype=torch.int64,
        device=device,
    )

    num_sampled = torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device)
    num_rejected = torch.tensor([2, 0, 0, 1], dtype=torch.int32, device=device)
    # Indexed by req_state_idx (== idx_mapping[req_idx]).
    last_sampled = torch.tensor([88, 0, 99, 0, 0], dtype=torch.int64, device=device)
    next_prefill_tokens = torch.tensor(
        [0, 66, 0, 0, 77], dtype=torch.int32, device=device
    )

    # The draft buffers are persistent, so seed every buffer with values that
    # must not survive: stale token ids / positions from an earlier batch, and
    # -1 in the ones the kernel has to pad.
    input_buffers = InputBuffers(MAX_NUM_REQS, BUF_TOKENS, device)
    input_buffers.input_ids.fill_(STALE_TOK)
    input_buffers.positions.fill_(STALE_POS)
    input_buffers.query_start_loc.fill_(-1)
    input_buffers.seq_lens.fill_(-1)
    input_batch = SimpleNamespace(
        num_reqs=4,
        input_ids=target_input_ids,
        positions=target_positions,
        idx_mapping=idx_mapping,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
    )
    last_token_indices = torch.full(
        (MAX_NUM_REQS,), -1, dtype=torch.int32, device=device
    )
    current_draft_step = torch.tensor([3], dtype=torch.int32, device=device)

    prepare_prefill_inputs(
        last_token_indices=last_token_indices,
        current_draft_step=current_draft_step,
        input_buffers=input_buffers,
        input_batch=input_batch,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        last_sampled=last_sampled,
        next_prefill_tokens=next_prefill_tokens,
        max_num_reqs=MAX_NUM_REQS,
    )

    window = 12
    # Positions are copied for the whole scheduled window, rejected rows included.
    assert torch.equal(input_buffers.positions[:window], target_positions)
    # Each accepted prefix is shifted left by one and ends with next_token; the
    # rejected tail is cleared instead of keeping the stale ids.
    expected_draft_ids = torch.tensor(
        [11, 99, 0, 0, 21, 22, 88, 31, 32, 77, 66, 0],
        dtype=torch.int32,
        device=device,
    )
    assert torch.equal(input_buffers.input_ids[:window], expected_draft_ids)
    # Nothing past the scheduled window was written.
    assert (input_buffers.positions[window:] == STALE_POS).all()
    assert (input_buffers.input_ids[window:] == STALE_TOK).all()

    # last_token_indices still points at the end of each accepted prefix, and is
    # padded with 0 for CUDA graphs.
    expected_last_indices = torch.tensor(
        [1, 6, 9, 10, 0], dtype=torch.int32, device=device
    )
    assert torch.equal(last_token_indices, expected_last_indices)
    # The draft prefill reuses the target's attention metadata, so the cursors are
    # copied from the target verbatim (rejected tokens included) and padded.
    assert torch.equal(input_buffers.seq_lens[:4], seq_lens)
    assert (input_buffers.seq_lens[4:] == 0).all()
    assert torch.equal(
        input_buffers.query_start_loc,
        torch.tensor([0, 4, 7, 10, 12, 12], dtype=torch.int32, device=device),
    )
    # The new prefill starts a fresh draft step.
    assert current_draft_step.item() == 0
