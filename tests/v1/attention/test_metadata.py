# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest
import torch

from vllm.platforms import current_platform

requires_triton_device = pytest.mark.skipif(
    not current_platform.is_cuda_alike()
    and os.environ.get("TRITON_INTERPRET") != "1",
    reason="requires a CUDA-like accelerator or TRITON_INTERPRET=1",
)


def _device() -> str:
    return "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"


@requires_triton_device
def test_compute_token_to_req_indices_empty_query_start_loc_is_noop() -> None:
    from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

    query_start_loc = torch.empty(0, dtype=torch.int32, device=_device())
    out = torch.full((10,), 7777, dtype=torch.int32, device=_device())
    result = compute_token_to_req_indices(query_start_loc, out, 10, 10)
    assert torch.equal(out, torch.full_like(out, 7777))
    assert result.shape == (10,)


@requires_triton_device
def test_compute_token_to_req_indices_empty_out_is_noop() -> None:
    from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

    query_start_loc = torch.tensor(
        [0, 2, 5, 8, 10], dtype=torch.int32, device=_device()
    )
    out = torch.empty(0, dtype=torch.int32, device=_device())
    result = compute_token_to_req_indices(query_start_loc, out, 10, 10)
    assert result.numel() == 0


@requires_triton_device
def test_compute_token_to_req_indices_zero_tokens_is_noop() -> None:
    from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

    query_start_loc = torch.tensor([0], dtype=torch.int32, device=_device())
    out = torch.full((10,), 7777, dtype=torch.int32, device=_device())
    result = compute_token_to_req_indices(query_start_loc, out, 0, 0)
    assert torch.equal(out, torch.full_like(out, 7777))
    assert result.numel() == 0


@requires_triton_device
def test_compute_token_to_req_indices_normal_mapping_unchanged() -> None:
    from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

    query_start_loc = torch.tensor(
        [0, 2, 5, 8, 10], dtype=torch.int32, device=_device()
    )
    out = torch.full((10,), -1, dtype=torch.int32, device=_device())
    result = compute_token_to_req_indices(query_start_loc, out, 10, 10)
    assert result.tolist() == [0, 0, 1, 1, 1, 2, 2, 2, 3, 3]
