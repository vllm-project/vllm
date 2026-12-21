# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""cache_inputs must keep row and token offsets inside the cached buffers.

The kernel receives idx_mapping and last_token_indices directly. Out-of-range
request-state rows write past num_cached_tokens and the cached buffers, and
oversized last token indices read past the draft input tensors.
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

from vllm.v1.worker.gpu.input_batch import InputBuffers  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (  # noqa: E402
    cache_inputs,
)

MAX_NUM_REQS = 4
MAX_NUM_TOKENS = 64
NUM_TOKENS = 12
HIDDEN_SIZE = 8
NUM_SPEC_STEPS = 3
CACHE_COLS = NUM_SPEC_STEPS - 1
EXTRA_REQS = 4
SENTINEL_INT = 1234
SENTINEL_SRC_INT = 777
SENTINEL_FLOAT = -7.0
SENTINEL_SRC_FLOAT = 42.0
SENTINEL_OUT = 99


def _device() -> torch.device:
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    return torch.device(current_platform.device_type)


def _inputs(device: torch.device) -> tuple[InputBuffers, torch.Tensor]:
    ib = InputBuffers(MAX_NUM_REQS, MAX_NUM_TOKENS, device)
    ib.input_ids[:NUM_TOKENS] = torch.arange(
        100, 100 + NUM_TOKENS, dtype=torch.int32, device=device
    )
    ib.query_start_loc[0] = 0
    ib.query_start_loc[1] = 6
    ib.query_start_loc[2] = NUM_TOKENS
    hidden = torch.arange(
        NUM_TOKENS * HIDDEN_SIZE, dtype=torch.float32, device=device
    ).view(NUM_TOKENS, HIDDEN_SIZE)
    return ib, hidden


def _caches(device: torch.device):
    cid = torch.full(
        (MAX_NUM_REQS, CACHE_COLS), SENTINEL_INT, dtype=torch.int64, device=device
    )
    cth = torch.full(
        (MAX_NUM_REQS, CACHE_COLS, HIDDEN_SIZE),
        SENTINEL_FLOAT,
        dtype=torch.float32,
        device=device,
    )
    nct = torch.full((MAX_NUM_REQS,), SENTINEL_OUT, dtype=torch.int32, device=device)
    return cid, cth, nct


def _run(ib, hidden, cid, cth, nct, idx, lti, embeds=None, cached_embeds=None):
    cache_inputs(
        ib,
        embeds,
        hidden,
        cid,
        cached_embeds,
        cth,
        nct,
        lti,
        idx,
        2,
        NUM_SPEC_STEPS,
        embeds is not None,
    )


def test_cache_inputs_valid_metadata_control() -> None:
    device = _device()
    ib, hidden = _inputs(device)
    cid, cth, nct = _caches(device)
    idx = torch.tensor([0, 1], dtype=torch.int32, device=device)
    lti = torch.tensor([5, 10], dtype=torch.int64, device=device)
    _run(ib, hidden, cid, cth, nct, idx, lti)

    assert cid[0].tolist() == [104, 105]
    assert cid[1].tolist() == [109, 110]
    torch.testing.assert_close(cth[0], hidden[4:6], rtol=0, atol=0)
    torch.testing.assert_close(cth[1], hidden[9:11], rtol=0, atol=0)
    assert nct.tolist()[:2] == [2, 2]


def test_cache_inputs_rejects_out_of_range_state_rows() -> None:
    device = _device()
    ib, hidden = _inputs(device)
    cid_buf = torch.full(
        (MAX_NUM_REQS + EXTRA_REQS, CACHE_COLS),
        SENTINEL_INT,
        dtype=torch.int64,
        device=device,
    )
    cth_buf = torch.full(
        (MAX_NUM_REQS + EXTRA_REQS, CACHE_COLS, HIDDEN_SIZE),
        SENTINEL_FLOAT,
        dtype=torch.float32,
        device=device,
    )
    nct_buf = torch.full(
        (MAX_NUM_REQS + EXTRA_REQS,), SENTINEL_OUT, dtype=torch.int32, device=device
    )
    cid = cid_buf[:MAX_NUM_REQS]
    cth = cth_buf[:MAX_NUM_REQS]
    nct = nct_buf[:MAX_NUM_REQS]
    idx = torch.tensor([0, MAX_NUM_REQS], dtype=torch.int32, device=device)
    lti = torch.tensor([5, 9], dtype=torch.int64, device=device)
    _run(ib, hidden, cid, cth, nct, idx, lti)

    # The in-range request is still cached normally.
    assert cid[0].tolist() == [104, 105]
    torch.testing.assert_close(cth[0], hidden[4:6], rtol=0, atol=0)
    assert int(nct[0]) == 2
    # The out-of-range state row must not spill past any of the cache views.
    assert bool((cid_buf[MAX_NUM_REQS:] == SENTINEL_INT).all())
    assert bool((cth_buf[MAX_NUM_REQS:] == SENTINEL_FLOAT).all())
    assert bool((nct_buf[MAX_NUM_REQS:] == SENTINEL_OUT).all())


def test_cache_inputs_rejects_oversized_last_token_index() -> None:
    device = _device()
    ib = InputBuffers(MAX_NUM_REQS, MAX_NUM_TOKENS, device)
    input_ids_buf = torch.full(
        (MAX_NUM_TOKENS,), SENTINEL_SRC_INT, dtype=torch.int32, device=device
    )
    input_ids_buf[:NUM_TOKENS] = torch.arange(
        100, 100 + NUM_TOKENS, dtype=torch.int32, device=device
    )
    # A 16-token view keeps the oversized reads inside the backing allocation.
    ib.input_ids = input_ids_buf[:16]
    ib.query_start_loc[0] = 0
    ib.query_start_loc[1] = 6
    ib.query_start_loc[2] = NUM_TOKENS
    hidden_buf = torch.full(
        (MAX_NUM_TOKENS, HIDDEN_SIZE),
        SENTINEL_SRC_FLOAT,
        dtype=torch.float32,
        device=device,
    )
    hidden_buf[:NUM_TOKENS] = torch.arange(
        NUM_TOKENS * HIDDEN_SIZE, dtype=torch.float32, device=device
    ).view(NUM_TOKENS, HIDDEN_SIZE)
    hidden = hidden_buf[:NUM_TOKENS]
    cid, cth, nct = _caches(device)
    idx = torch.tensor([0, 1], dtype=torch.int32, device=device)
    lti = torch.tensor([5, 60], dtype=torch.int64, device=device)
    _run(ib, hidden, cid, cth, nct, idx, lti)

    assert cid[0].tolist() == [104, 105]
    torch.testing.assert_close(cth[0], hidden[4:6], rtol=0, atol=0)
    assert int(nct[0]) == 2
    assert bool((cid[1] == SENTINEL_INT).all())
    assert bool((cth[1] == SENTINEL_FLOAT).all())
    assert int(nct[1]) == SENTINEL_OUT


def test_cache_inputs_rejects_out_of_range_state_rows_with_input_embeds() -> None:
    device = _device()
    ib, hidden = _inputs(device)
    cid_buf = torch.full(
        (MAX_NUM_REQS + EXTRA_REQS, CACHE_COLS),
        SENTINEL_INT,
        dtype=torch.int64,
        device=device,
    )
    cth_buf = torch.full(
        (MAX_NUM_REQS + EXTRA_REQS, CACHE_COLS, HIDDEN_SIZE),
        SENTINEL_FLOAT,
        dtype=torch.float32,
        device=device,
    )
    nct_buf = torch.full(
        (MAX_NUM_REQS + EXTRA_REQS,), SENTINEL_OUT, dtype=torch.int32, device=device
    )
    emb_buf = torch.full(
        (MAX_NUM_REQS + EXTRA_REQS, CACHE_COLS, HIDDEN_SIZE),
        SENTINEL_FLOAT,
        dtype=torch.float32,
        device=device,
    )
    cid = cid_buf[:MAX_NUM_REQS]
    cth = cth_buf[:MAX_NUM_REQS]
    nct = nct_buf[:MAX_NUM_REQS]
    cached_embeds = emb_buf[:MAX_NUM_REQS]
    idx = torch.tensor([0, MAX_NUM_REQS], dtype=torch.int32, device=device)
    lti = torch.tensor([5, 9], dtype=torch.int64, device=device)
    _run(
        ib,
        hidden,
        cid,
        cth,
        nct,
        idx,
        lti,
        embeds=hidden,
        cached_embeds=cached_embeds,
    )

    torch.testing.assert_close(cached_embeds[0], hidden[4:6], rtol=0, atol=0)
    assert bool((emb_buf[MAX_NUM_REQS:] == SENTINEL_FLOAT).all())
    assert bool((cid_buf[MAX_NUM_REQS:] == SENTINEL_INT).all())
    assert bool((cth_buf[MAX_NUM_REQS:] == SENTINEL_FLOAT).all())
    assert bool((nct_buf[MAX_NUM_REQS:] == SENTINEL_OUT).all())
