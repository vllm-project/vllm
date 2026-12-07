# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Requires Intel XPU"
)


@pytest.mark.parametrize("block_topk", [8, 512])
@pytest.mark.parametrize("columns", [64, 1024])
@pytest.mark.parametrize("prefill", [False, True])
def test_xpu_qsa_selection_masks_invisible_and_pads_short_rows(
    block_topk, columns, prefill
):
    from vllm.models.qwen4_exp.xpu.ops.qsa_indexer import (
        qsa_select_paged_decode,
        qsa_select_paged_prefill,
    )

    q = torch.zeros((4, 1, 128), dtype=torch.bfloat16, device="xpu")
    q[:, :, :2] = 1
    cache = torch.zeros((columns // 16, 16, 1, 128), dtype=q.dtype, device=q.device)
    scores = torch.arange(columns, device=q.device).reshape(-1, 16)
    cache[:, :, 0, 0] = scores // 128
    cache[:, :, 0, 1] = (scores % 128) / 128
    page_table = torch.arange(columns // 16, dtype=torch.int32, device=q.device).repeat(
        4, 1
    )
    visible_counts = [0, 1, 7, columns]
    visible = torch.tensor(visible_counts, dtype=torch.int32, device=q.device)
    indices = torch.empty((4, block_topk), dtype=torch.int32, device=q.device)

    if prefill:
        query_start_loc = torch.arange(5, dtype=torch.int32, device=q.device)
        qsa_select_paged_prefill(
            q,
            cache,
            page_table,
            query_start_loc,
            visible,
            block_topk * 4,
            4,
            1,
            indices,
            columns * 4,
        )
    else:
        qsa_select_paged_decode(
            q, cache, page_table, visible, block_topk * 4, 4, 1, indices
        )

    expected = torch.full((4, block_topk), -1, dtype=torch.int32)
    for row, visible_count in enumerate(visible_counts):
        count = min(visible_count, block_topk)
        expected[row, :count] = torch.arange(
            visible_count - 1,
            visible_count - count - 1,
            -1,
            dtype=torch.int32,
        )
    actual = indices.cpu()
    torch.testing.assert_close(actual >= 0, expected >= 0, rtol=0, atol=0)
    torch.testing.assert_close(
        actual.sort(dim=-1).values, expected.sort(dim=-1).values, rtol=0, atol=0
    )
