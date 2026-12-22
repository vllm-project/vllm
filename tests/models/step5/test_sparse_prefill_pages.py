# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page-id validation for Step5 sparse prefill staging."""

import pytest
import torch

from vllm.models.step5.nvidia.ops.sparse_prefill_pages import (
    StagedPrefillPages,
    stage_prefill_pages,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Step5 staging kernels require CUDA"
)

DEVICE = "cuda"


@pytest.mark.parametrize("page_ids", [[0, 1, 10], [0, -1], [0, 10**6]])
def test_stage_prefill_pages_rejects_out_of_range_page_ids(page_ids):
    cache = torch.randn((8, 1, 16, 128), dtype=torch.bfloat16, device=DEVICE)
    staged = StagedPrefillPages(
        pages=torch.tensor(page_ids, dtype=torch.int32, device=DEVICE),
        table=torch.zeros((1, 8), dtype=torch.int32, device=DEVICE),
    )
    with pytest.raises(ValueError, match="page ids"):
        stage_prefill_pages(cache, staged, torch.bfloat16)


def test_stage_prefill_pages_stages_legal_pages():
    torch.manual_seed(0)
    cache = torch.randn((8, 1, 16, 128), dtype=torch.bfloat16, device=DEVICE)
    staged = StagedPrefillPages(
        pages=torch.tensor([0, 3, 7], dtype=torch.int32, device=DEVICE),
        table=torch.zeros((1, 8), dtype=torch.int32, device=DEVICE),
    )
    output = stage_prefill_pages(cache, staged, torch.bfloat16)
    expected = cache[staged.pages.long(), 0].unsqueeze(1)
    assert torch.equal(output, expected)


def test_stage_prefill_pages_accepts_no_pages():
    cache = torch.randn((8, 1, 16, 128), dtype=torch.bfloat16, device=DEVICE)
    staged = StagedPrefillPages(
        pages=torch.empty(0, dtype=torch.int32, device=DEVICE),
        table=torch.zeros((1, 8), dtype=torch.int32, device=DEVICE),
    )
    output = stage_prefill_pages(cache, staged, torch.bfloat16)
    assert output.shape == (0, 1, 16, 128)
