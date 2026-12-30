# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.attention.ops.metadata import compute_token_to_req_indices


@pytest.mark.parametrize("stride", [1, 2])
def test_token_mapping_respects_views_and_padding(stride):
    starts = torch.tensor([0, 2, 2, 5], dtype=torch.int32, device="cuda")
    boundaries = torch.zeros(4 * stride, dtype=torch.int32, device="cuda")
    boundaries[::stride] = starts
    storage = torch.full((6 * stride + 2,), -1, dtype=torch.int32, device="cuda")
    out = storage[1:-1:stride]

    result = compute_token_to_req_indices(boundaries[::stride], out, 5, 6)

    expected = [0, 0, 2, 2, 2, 0]
    assert result.tolist() == expected
    untouched = [-1] * storage.numel()
    untouched[1:-1:stride] = expected
    assert storage.tolist() == untouched
