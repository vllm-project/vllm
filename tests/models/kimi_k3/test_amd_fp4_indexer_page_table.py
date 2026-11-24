# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page-table width of the FP4 prefill indexer scorer."""

import pytest

pytest.importorskip("triton")

from vllm.models.kimi_k3.amd.ops.fp4_indexer_prefill import (  # noqa: E402
    _page_table_width,
)


def _minimum(pages: int) -> int:
    # Context pages rounded to 4, plus the scorer's prefetch block.
    return -(-pages // 4) * 4 + 4


@pytest.mark.parametrize("pages", [1, 3, 4, 360, 1019, 1020, 1021, 1024, 3422, 16384])
def test_width_covers_pages_and_prefetch(pages):
    width = _page_table_width(pages)
    assert width >= _minimum(pages)
    assert width >= 1024
    assert width & (width - 1) == 0


def test_width_is_bucketed():
    # 64-token pages: contexts from 64 to 1M tokens.
    widths = {_page_table_width(pages) for pages in range(1, 16385)}
    assert widths == {1024, 2048, 4096, 8192, 16384, 32768}
    # One bucket for every context up to 1020 pages (65k tokens).
    assert {_page_table_width(pages) for pages in range(1, 1021)} == {1024}
