# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""prepare_input_buffers must keep state-row indices inside their buffers.

The multi-module MTP kernel indexes last_sampled, next_prefill_tokens,
num_cached_tokens and cached_draft_input_ids with idx_mapping values. An
out-of-range or negative state row reads memory outside the tensor and can
flow into the next draft input token.
"""

import os

import pytest
import torch
from vllm.platforms import current_platform

pytest.importorskip("triton")
if not current_platform.is_cuda_alike() and os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip(
        "requires CUDA-like device or TRITON_INTERPRET=1", allow_module_level=True
    )

from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (  # noqa: E402
    prepare_input_buffers,
)

MAX_NUM_REQS = 4
MAX_NUM_TOKENS = 64
NUM_REQS = 2
QUERY_LEN = 6
NUM_TOKENS = NUM_REQS * QUERY_LEN
NUM_SPEC_STEPS = 3
CACHE_COLS = NUM_SPEC_STEPS - 1
NUM_PREFILL_LOOKAHEAD = 2
EXTRA = 4
PAD = 8

SENTINEL_TOKEN = 55
SENTINEL_OUT = -7
POISON_TOKEN = 777
POISON_CACHED = 333
TARGET_SEQ_LEN = 10
SAMPLED_TOKENS = (42, 43)


def _device() -> torch.device:
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    return torch.device(current_platform.device_type)


def _batch(device: torch.device, idx_values, idx_dtype=torch.int64):
    ib = InputBuffers(MAX_NUM_REQS, MAX_NUM_TOKENS, device)
    batch = InputBatch.make_dummy(NUM_REQS, NUM_TOKENS, ib)
    batch.num_reqs = NUM_REQS
    batch.idx_mapping = torch.tensor(idx_values, dtype=idx_dtype, device=device)
    batch.input_ids = torch.arange(
        100, 100 + NUM_TOKENS, dtype=torch.int32, device=device
    )
    batch.positions = torch.arange(NUM_TOKENS, dtype=torch.int64, device=device)
    batch.seq_lens = torch.full(
        (NUM_REQS,), TARGET_SEQ_LEN, dtype=torch.int32, device=device
    )
    ib.input_ids.fill_(SENTINEL_TOKEN)
    ib.seq_lens.fill_(SENTINEL_TOKEN)
    ib.query_start_loc[0] = 0
    ib.query_start_loc[1] = QUERY_LEN
    ib.query_start_loc[2] = NUM_TOKENS
    return ib, batch


def _meta(device: torch.device):
    num_sampled = torch.ones((NUM_REQS,), dtype=torch.int32, device=device)
    num_rejected = torch.zeros((NUM_REQS,), dtype=torch.int32, device=device)
    last_sampled = torch.tensor(
        list(SAMPLED_TOKENS), dtype=torch.int32, device=device
    )
    next_prefill = torch.zeros(
        (NUM_PREFILL_LOOKAHEAD, MAX_NUM_REQS), dtype=torch.int32, device=device
    )
    cached = torch.full(
        (MAX_NUM_REQS, CACHE_COLS), -1, dtype=torch.int64, device=device
    )
    num_cached = torch.zeros((MAX_NUM_REQS,), dtype=torch.int32, device=device)
    overrides = torch.full(
        (MAX_NUM_REQS, CACHE_COLS), -5, dtype=torch.int64, device=device
    )
    last_token_indices = torch.full(
        (MAX_NUM_REQS,), SENTINEL_OUT, dtype=torch.int64, device=device
    )
    return (
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill,
        cached,
        num_cached,
        overrides,
        last_token_indices,
    )


def _run(
    ib,
    batch,
    num_sampled,
    num_rejected,
    last_sampled,
    next_prefill,
    cached,
    num_cached,
    overrides,
    last_token_indices,
):
    prepare_input_buffers(
        NUM_REQS,
        batch,
        cached,
        num_cached,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill,
        overrides,
        ib,
        last_token_indices,
        MAX_NUM_REQS,
        NUM_SPEC_STEPS,
    )


def _carved(device: torch.device):
    """Views end at MAX_NUM_REQS; padding holds poison values."""
    last_big = torch.full(
        (PAD + MAX_NUM_REQS + EXTRA,), POISON_TOKEN, dtype=torch.int32, device=device
    )
    last_sampled = last_big[PAD : PAD + MAX_NUM_REQS]
    last_sampled[:] = torch.tensor(
        list(SAMPLED_TOKENS) + [0] * (MAX_NUM_REQS - len(SAMPLED_TOKENS)),
        dtype=torch.int32,
        device=device,
    )
    npt_big = torch.full(
        (NUM_PREFILL_LOOKAHEAD, PAD + MAX_NUM_REQS + EXTRA),
        POISON_TOKEN,
        dtype=torch.int32,
        device=device,
    )
    next_prefill = npt_big[:, PAD : PAD + MAX_NUM_REQS]
    next_prefill.zero_()
    nct_big = torch.full(
        (PAD + MAX_NUM_REQS + EXTRA,), POISON_TOKEN, dtype=torch.int32, device=device
    )
    num_cached = nct_big[PAD : PAD + MAX_NUM_REQS]
    num_cached.zero_()
    cid_big = torch.full(
        (PAD + MAX_NUM_REQS + EXTRA, CACHE_COLS),
        POISON_CACHED,
        dtype=torch.int64,
        device=device,
    )
    cached = cid_big[PAD : PAD + MAX_NUM_REQS]
    cached.fill_(-1)
    return last_sampled, next_prefill, num_cached, cached


def test_prepare_input_buffers_valid_metadata_control() -> None:
    device = _device()
    ib, batch = _batch(device, [0, 1])
    (
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill,
        cached,
        num_cached,
        overrides,
        last_token_indices,
    ) = _meta(device)
    _run(
        ib,
        batch,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill,
        cached,
        num_cached,
        overrides,
        last_token_indices,
    )

    assert ib.seq_lens[:NUM_REQS].tolist() == [TARGET_SEQ_LEN] * NUM_REQS
    assert last_token_indices[:NUM_REQS].tolist() == [5, 11]
    assert ib.input_ids[:NUM_TOKENS].tolist() == [
        101,
        102,
        103,
        104,
        105,
        42,
        107,
        108,
        109,
        110,
        111,
        43,
    ]
    assert ib.positions[:NUM_TOKENS].tolist() == list(range(NUM_TOKENS))
    assert overrides[:NUM_REQS].tolist() == [[-1, -1], [-1, -1]]
    assert bool((ib.input_ids[NUM_TOKENS:] == SENTINEL_TOKEN).all())


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("sampled_second", [1, 0])
def test_prepare_input_buffers_rejects_out_of_range_state_rows(
    idx_dtype, sampled_second
) -> None:
    device = _device()
    ib, batch = _batch(device, [0, MAX_NUM_REQS], idx_dtype)
    (
        num_sampled,
        num_rejected,
        _,
        _,
        _,
        _,
        overrides,
        last_token_indices,
    ) = _meta(device)
    num_sampled[1] = sampled_second
    last_sampled, next_prefill, num_cached, cached = _carved(device)
    _run(
        ib,
        batch,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill,
        cached,
        num_cached,
        overrides,
        last_token_indices,
    )

    # Request 0 keeps its normal output.
    assert int(ib.seq_lens[0]) == TARGET_SEQ_LEN
    assert int(last_token_indices[0]) == 5
    assert ib.input_ids[:QUERY_LEN].tolist() == [101, 102, 103, 104, 105, 42]
    # Request 1's out-of-range state row must not be consumed.
    assert ib.input_ids[QUERY_LEN:NUM_TOKENS].tolist() == [SENTINEL_TOKEN] * QUERY_LEN
    assert int(ib.seq_lens[1]) == SENTINEL_TOKEN
    assert int(last_token_indices[1]) == SENTINEL_OUT
    assert overrides[1].tolist() == [-5, -5]
    assert ib.positions[QUERY_LEN:NUM_TOKENS].tolist() == [0] * QUERY_LEN


def test_prepare_input_buffers_rejects_out_of_range_cached_state_rows() -> None:
    device = _device()
    ib, batch = _batch(device, [0, MAX_NUM_REQS])
    (
        num_sampled,
        num_rejected,
        _,
        _,
        _,
        _,
        overrides,
        last_token_indices,
    ) = _meta(device)
    num_rejected[1] = 2
    last_sampled, next_prefill, num_cached, cached = _carved(device)
    _run(
        ib,
        batch,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill,
        cached,
        num_cached,
        overrides,
        last_token_indices,
    )

    assert ib.input_ids[:QUERY_LEN].tolist() == [101, 102, 103, 104, 105, 42]
    assert ib.input_ids[QUERY_LEN:NUM_TOKENS].tolist() == [SENTINEL_TOKEN] * QUERY_LEN
    assert int(last_token_indices[1]) == SENTINEL_OUT
    assert int(ib.seq_lens[1]) == SENTINEL_TOKEN


@pytest.mark.parametrize("negative_idx", [-1, -7])
def test_prepare_input_buffers_rejects_negative_state_rows(negative_idx) -> None:
    device = _device()
    ib, batch = _batch(device, [0, negative_idx])
    (
        num_sampled,
        num_rejected,
        _,
        _,
        _,
        _,
        overrides,
        last_token_indices,
    ) = _meta(device)
    last_sampled, next_prefill, num_cached, cached = _carved(device)
    _run(
        ib,
        batch,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill,
        cached,
        num_cached,
        overrides,
        last_token_indices,
    )

    assert ib.input_ids[:QUERY_LEN].tolist() == [101, 102, 103, 104, 105, 42]
    assert ib.input_ids[QUERY_LEN:NUM_TOKENS].tolist() == [SENTINEL_TOKEN] * QUERY_LEN
    assert int(ib.seq_lens[1]) == SENTINEL_TOKEN
    assert int(last_token_indices[1]) == SENTINEL_OUT
    assert overrides[1].tolist() == [-5, -5]
