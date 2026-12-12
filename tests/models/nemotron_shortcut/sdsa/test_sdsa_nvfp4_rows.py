# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NVFP4 K/V token row HiSparse moves (K data, K scales, V data, V scales) and
the FlashInfer page-size-1 views of it.."""

import pytest

torch = pytest.importorskip("torch")

from vllm.models.nemotron_shortcut.nvidia.sdsa.nvfp4_rows import (  # noqa: E402
    ROW_ALIGNMENT,
    nvfp4_row_layout,
    nvfp4_row_views,
)

pytestmark = pytest.mark.skip_global_cleanup

HEAD = 256


def test_layout_offsets():
    layout = nvfp4_row_layout(HEAD)
    assert (layout.k_data, layout.k_scale, layout.v_data, layout.v_scale) == (
        0,
        128,
        144,
        272,
    )
    assert (layout.data_bytes, layout.scale_bytes, layout.row_bytes) == (128, 16, 288)
    # HiSparse needs 16-byte aligned rows.
    assert layout.row_bytes % ROW_ALIGNMENT == 0


def test_row_is_two_head_slots():
    # Same bytes as the plain NVFP4 cache's token: two head slots of
    # `head // 2 + head // 16`.
    assert nvfp4_row_layout(HEAD).row_bytes == 2 * (HEAD // 2 + HEAD // 16)


def test_views_match_flashinfer_page_size_one_pages():
    rows = torch.arange(5 * 288, dtype=torch.int64).remainder(251).to(torch.uint8)
    rows = rows.view(5, 288)
    (k, v), (ks, vs) = nvfp4_row_views(rows, HEAD)
    assert k.shape == v.shape == (5, 1, 1, 128) and k.dtype == torch.uint8
    assert ks.shape == vs.shape == (5, 1, 1, 16) and ks.dtype == torch.float8_e4m3fn
    # One page per row, token pitch the part's width; K and V strides match.
    assert k.stride() == v.stride() == (288, 128, 128, 1)
    assert ks.stride() == vs.stride() == (288, 16, 16, 1)
    # The views alias the row bytes.
    for r in (0, 4):
        assert torch.equal(k[r, 0, 0], rows[r, 0:128])
        assert torch.equal(ks.view(torch.uint8)[r, 0, 0], rows[r, 128:144])
        assert torch.equal(v[r, 0, 0], rows[r, 144:272])
        assert torch.equal(vs.view(torch.uint8)[r, 0, 0], rows[r, 272:288])


def test_views_write_through():
    rows = torch.zeros(3, 288, dtype=torch.uint8)
    (k, v), (ks, vs) = nvfp4_row_views(rows, HEAD)
    v[2, 0, 0, 5] = 9
    vs.view(torch.uint8)[1, 0, 0, 3] = 7
    assert rows[2, 144 + 5] == 9 and rows[1, 272 + 3] == 7
    assert int(rows.sum()) == 16


def test_block_views_for_the_slot_mapping_write():
    # Resident blocks of 4 rows, 6 row-strides apart (padded blocks).
    storage = torch.zeros(3 * 6 * 288, dtype=torch.uint8)
    rows = storage.as_strided((3, 4, 288), (6 * 288, 288, 1))
    (k, v), (ks, vs) = nvfp4_row_views(rows, HEAD)
    assert k.shape == (3, 1, 4, 128) and ks.shape == (3, 1, 4, 16)
    # Page stride is the block stride, token stride the row stride.
    assert k.stride(0) == v.stride(0) == ks.stride(0) == 6 * 288
    assert k.stride(2) == v.stride(2) == ks.stride(2) == 288
    # Slot = block * 4 + row writes to block `slot // 4`, row `slot % 4`.
    k[2, 0, 1, 7] = 5
    vs.view(torch.uint8)[1, 0, 3, 15] = 6
    assert storage[2 * 6 * 288 + 1 * 288 + 7] == 5
    assert storage[1 * 6 * 288 + 3 * 288 + 272 + 15] == 6
