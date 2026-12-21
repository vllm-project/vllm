# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounds tests for triton_convert_req_index_to_global_index."""

import os

import pytest
import torch

from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index,
)


def _device() -> torch.device:
    return torch.device(
        "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    )


@pytest.mark.parametrize("with_idx_mapping", [False, True])
@pytest.mark.parametrize("bad_req", [8, 12, -1])
def test_convert_req_index_out_of_range_request_emits_minus_one(
    with_idx_mapping, bad_req
):
    device = _device()
    rows, cols, block_size, num_topk = 8, 4, 64, 128
    # Row 8 is a canary page directly after the table in the same storage, so an
    # out-of-bounds row load deterministically yields page 999 instead of -1.
    pages = (
        torch.arange(rows * cols, dtype=torch.int32, device=device).view(rows, cols)
        + 1
    )
    canary = torch.full((1, cols), 999, dtype=torch.int32, device=device)
    backing = torch.cat([pages, canary], dim=0)
    block_table = backing[:rows]
    req_id = torch.tensor([0, bad_req], dtype=torch.int32, device=device)
    token_indices = torch.arange(num_topk, dtype=torch.int32, device=device).repeat(
        2, 1
    )

    idx_mapping = None
    if with_idx_mapping:
        mapping = torch.arange(rows, dtype=torch.int32, device=device)
        mapping_canary = torch.tensor([999], dtype=torch.int32, device=device)
        idx_mapping = torch.cat([mapping, mapping_canary], dim=0)[:rows]

    out = triton_convert_req_index_to_global_index(
        req_id,
        block_table,
        token_indices,
        BLOCK_SIZE=block_size,
        NUM_TOPK_TOKENS=num_topk,
        idx_mapping=idx_mapping,
    )

    assert (out[1] == -1).all()
    expected_row0 = (
        block_table[0, token_indices[0] // block_size] * block_size
        + token_indices[0] % block_size
    )
    assert torch.equal(out[0], expected_row0)
