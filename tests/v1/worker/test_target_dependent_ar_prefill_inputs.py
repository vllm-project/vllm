# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    prepare_prefill_inputs,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prepare_prefill_inputs_overwrites_rejected_tail():
    device = "cuda"
    max_num_reqs = 5
    buf_tokens = 16
    stale_pos = 77777
    stale_tok = 88888

    # Req 0: window=4, rejected=2 -> accepted query_len=2 (sampled)
    # Req 1: window=3, rejected=0 -> accepted query_len=3 (sampled)
    # Req 2: window=3, rejected=1 -> accepted query_len=2 (chunked prefill)
    query_start_loc = torch.tensor([0, 4, 7, 10], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([104, 203, 8], dtype=torch.int32, device=device)
    idx_mapping = torch.tensor([2, 0, 4], dtype=torch.int32, device=device)
    target_input_ids = torch.tensor(
        [10, 11, 12, 13, 20, 21, 22, 30, 31, 32],
        dtype=torch.int32,
        device=device,
    )
    target_positions = torch.tensor(
        [100, 101, 102, 103, 200, 201, 202, 5, 6, 7],
        dtype=torch.int64,
        device=device,
    )

    num_sampled = torch.tensor([1, 1, 0], dtype=torch.int32, device=device)
    num_rejected = torch.tensor([2, 0, 1], dtype=torch.int32, device=device)
    last_sampled = torch.tensor([88, 0, 99, 0, 0], dtype=torch.int64, device=device)
    next_prefill_tokens = torch.tensor(
        [0, 0, 0, 0, 77], dtype=torch.int32, device=device
    )

    # The draft buffers are persistent, so seed them with values that must not
    # survive: stale token ids / positions from an earlier batch.
    input_buffers = InputBuffers(max_num_reqs, buf_tokens, torch.device(device))
    input_buffers.input_ids.fill_(stale_tok)
    input_buffers.positions.fill_(stale_pos)
    input_batch = SimpleNamespace(
        num_reqs=3,
        input_ids=target_input_ids,
        positions=target_positions,
        idx_mapping=idx_mapping,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
    )
    last_token_indices = torch.full(
        (max_num_reqs,), -1, dtype=torch.int32, device=device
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
        max_num_reqs=max_num_reqs,
    )

    # Full scheduled window positions must be copied, including rejected rows.
    assert torch.equal(input_buffers.positions[:10], target_positions)
    # Accepted prefixes are shifted and end with next_token; rejected tails are 0.
    expected_draft_ids = torch.tensor(
        [11, 99, 0, 0, 21, 22, 88, 31, 77, 0],
        dtype=torch.int32,
        device=device,
    )
    assert torch.equal(input_buffers.input_ids[:10], expected_draft_ids)
    # last_token_indices still points to the end of each accepted prefix.
    expected_last_indices = torch.tensor(
        [1, 6, 8, 0, 0], dtype=torch.int32, device=device
    )
    assert torch.equal(last_token_indices, expected_last_indices)
    assert current_draft_step.item() == 0
