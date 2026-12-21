# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")


def _test_device():
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        return torch.device(current_platform.device_type)
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    return None


_DEVICE = _test_device()
pytestmark = pytest.mark.skipif(
    _DEVICE is None,
    reason="requires CUDA, ROCm, XPU, or TRITON_INTERPRET=1",
)

from vllm.v1.worker.gpu.sample.prompt_logprob import (  # noqa: E402
    get_prompt_logprobs_token_ids,
)

ROWS = 3
WIDTH = 16
NUM_TOKENS = 12
QUERY_START_LOC = (0, 4, 9, NUM_TOKENS)


def _inputs(num_computed=(4, 2, 6)):
    all_ids = torch.arange(ROWS * WIDTH, dtype=torch.int64).view(ROWS, WIDTH)
    all_ids = all_ids.to(_DEVICE)
    idx_mapping = torch.tensor([0, 1, 2], dtype=torch.int32, device=_DEVICE)
    query_start_loc = torch.tensor(
        QUERY_START_LOC, dtype=torch.int32, device=_DEVICE
    )
    num_computed_tokens = torch.tensor(
        list(num_computed), dtype=torch.int32, device=_DEVICE
    )
    return all_ids, idx_mapping, query_start_loc, num_computed_tokens


def _expected(all_ids, num_computed):
    out = torch.full((NUM_TOKENS,), -1, dtype=torch.int64)
    for row in range(ROWS):
        start, end = QUERY_START_LOC[row], QUERY_START_LOC[row + 1]
        computed = int(num_computed[row])
        for token_idx in range(start, end):
            pos = computed + 1 + (token_idx - start)
            if computed >= 0 and 0 <= pos < WIDTH:
                out[token_idx] = int(all_ids[row, pos])
    return out.to(_DEVICE)


def test_valid_dispatch_matches_documented_semantics():
    all_ids, idx_mapping, query_start_loc, num_computed_tokens = _inputs()
    out = get_prompt_logprobs_token_ids(
        NUM_TOKENS,
        query_start_loc,
        idx_mapping,
        num_computed_tokens,
        all_ids,
    )
    assert torch.equal(out, _expected(all_ids, (4, 2, 6)))


@pytest.mark.parametrize(
    "num_computed",
    [
        (-1, 2, 6),
        (WIDTH, 2, 6),
        (WIDTH + 8, 2, 6),
    ],
)
def test_out_of_range_num_computed_tokens_is_masked(num_computed):
    all_ids, idx_mapping, query_start_loc, num_computed_tokens = _inputs(
        num_computed
    )
    out = get_prompt_logprobs_token_ids(
        NUM_TOKENS,
        query_start_loc,
        idx_mapping,
        num_computed_tokens,
        all_ids,
    )
    assert torch.equal(out, _expected(all_ids, num_computed))
    start, end = QUERY_START_LOC[0], QUERY_START_LOC[1]
    assert torch.all(out[start:end] == -1)


def test_row_boundary_masks_only_out_of_range_lanes():
    num_computed = (WIDTH - 3, 2, 6)
    all_ids, idx_mapping, query_start_loc, num_computed_tokens = _inputs(
        num_computed
    )
    out = get_prompt_logprobs_token_ids(
        NUM_TOKENS,
        query_start_loc,
        idx_mapping,
        num_computed_tokens,
        all_ids,
    )
    assert torch.equal(out, _expected(all_ids, num_computed))
    start, end = QUERY_START_LOC[0], QUERY_START_LOC[1]
    expected_row0 = torch.tensor(
        [WIDTH - 2, WIDTH - 1, -1, -1], dtype=torch.int64, device=_DEVICE
    )
    assert torch.equal(out[start:end], expected_row0)


def test_strided_row_view_uses_full_row_width_as_bound():
    # The row stride (24) is larger than the row width (16); bound checks
    # must use the logical width, not the backing storage extent.
    backing = torch.full((ROWS, 24), -99, dtype=torch.int64, device=_DEVICE)
    all_ids = backing[:, :WIDTH]
    all_ids.copy_(_inputs()[0])
    idx_mapping = torch.tensor([0, 1, 2], dtype=torch.int32, device=_DEVICE)
    query_start_loc = torch.tensor(
        QUERY_START_LOC, dtype=torch.int32, device=_DEVICE
    )
    num_computed_tokens = torch.tensor(
        [WIDTH, 2, 6], dtype=torch.int32, device=_DEVICE
    )
    out = get_prompt_logprobs_token_ids(
        NUM_TOKENS,
        query_start_loc,
        idx_mapping,
        num_computed_tokens,
        all_ids,
    )
    assert torch.all(out[QUERY_START_LOC[0] : QUERY_START_LOC[1]] == -1)
    assert torch.equal(
        out[QUERY_START_LOC[1] :],
        _expected(_inputs()[0], (0, 2, 6))[QUERY_START_LOC[1] :],
    )
