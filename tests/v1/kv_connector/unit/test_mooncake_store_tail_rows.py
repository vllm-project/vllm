# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake store `store_tail_rows`: a partial tail block is stored and
loaded as the runs holding its first rows only."""

import torch

from tests.v1.kv_connector.unit.test_mooncake_store_layout import (
    _rank_local_layout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (  # noqa: E501
    RankLocalStoreLayout,
)


def _layout(
    cache: torch.Tensor, num_blocks: int, block_size: int, hash_block_size: int
) -> RankLocalStoreLayout:
    return _rank_local_layout(
        [cache], num_blocks, block_size=block_size, hash_block_size=hash_block_size
    )


def test_tail_rows_of_padded_kernel_blocks():
    # Merged DSA cache: 64-token kernel blocks of 64 x 788 B, each padded to
    # 50512 B, 17 per 1088-token manager block.
    num_blocks, ratio, unit, padded = 4, 17, 64 * 788, 50_512
    raw = torch.zeros(num_blocks * ratio * padded, dtype=torch.uint8)
    cache = raw.as_strided((num_blocks * ratio, 1, 64, 788), (padded, unit, 788, 1))
    layout = _layout(cache, num_blocks, 1088, 64)

    assert layout.enable_tail_rows()
    assert layout.tail_unit_tokens() == 64
    # 100 rows: the first two kernel blocks, without the padding between them.
    addrs, sizes = layout.prepare_value_for_block_rows(2, 100, 0)
    block_addr = raw.data_ptr() + 2 * ratio * padded
    assert addrs == [block_addr, block_addr + padded]
    assert sizes == [unit, unit]
    # 64 rows: one kernel block.
    assert layout.prepare_value_for_block_rows(0, 64, 0) == ([raw.data_ptr()], [unit])


def test_tail_rows_of_dense_block_rows_merge():
    # Manager-block view with dense rows: 64-row units merge into one run.
    num_blocks, block_size, width = 3, 256, 32
    cache = torch.zeros(num_blocks, block_size, width, dtype=torch.bfloat16)
    layout = _layout(cache, num_blocks, block_size, 64)

    assert layout.enable_tail_rows()
    row_bytes = width * cache.element_size()
    addrs, sizes = layout.prepare_value_for_block_rows(1, 100, 0)
    assert addrs == [cache.data_ptr() + block_size * row_bytes]
    assert sizes == [128 * row_bytes]


def test_tail_rows_off_for_per_head_regions():
    # K and V of all blocks in separate planes: not addressable by token runs.
    num_blocks = 4
    kv = torch.zeros(2, num_blocks, 256, 64, dtype=torch.uint8)
    layout = _layout(kv.permute(1, 0, 2, 3), num_blocks, 256, 64)

    assert not layout.enable_tail_rows()
    assert not layout.tail_rows_on


def test_tail_rows_of_adjacent_layers_in_one_segment():
    # Two layers of one block-outermost buffer: their block views are adjacent,
    # so they merge into one segment and the second view sits at an offset.
    num_blocks, block_size, width = 3, 256, 32
    buf = torch.zeros(num_blocks, 2, block_size, width, dtype=torch.bfloat16)
    layout = _rank_local_layout(
        [buf[:, 0], buf[:, 1]],
        num_blocks,
        block_size=block_size,
        hash_block_size=64,
    )

    assert layout.enable_tail_rows()
    row_bytes = width * buf.element_size()
    view_bytes = block_size * row_bytes
    # 100 rows: two 64-row units of each layer view, each merged into one run.
    addrs, sizes = layout.prepare_value_for_block_rows(1, 100, 0)
    block_addr = buf.data_ptr() + 1 * 2 * view_bytes
    assert addrs == [block_addr, block_addr + view_bytes]
    assert sizes == [128 * row_bytes, 128 * row_bytes]


def test_tail_rows_use_the_shard_segment_base():
    # One object per layer range: a tail of range 1 is addressed from range 1's
    # segment, not range 0's.
    num_blocks, block_size = 4, 256
    c0 = torch.zeros(num_blocks, block_size, 32, dtype=torch.bfloat16)
    c1 = torch.zeros(num_blocks, block_size, 16, dtype=torch.bfloat16)
    layout = _rank_local_layout(
        [c0, c1],
        num_blocks,
        block_size=block_size,
        hash_block_size=64,
        layer_ranges=((0, 1), (1, 2)),
    )

    assert layout.enable_tail_rows()
    rows1 = 16 * c1.element_size()
    assert layout.prepare_value_for_block_rows(2, 100, 1) == (
        [c1.data_ptr() + 2 * block_size * rows1],
        [128 * rows1],
    )
    rows0 = 32 * c0.element_size()
    assert layout.prepare_value_for_block_rows(2, 100, 0) == (
        [c0.data_ptr() + 2 * block_size * rows0],
        [128 * rows0],
    )
