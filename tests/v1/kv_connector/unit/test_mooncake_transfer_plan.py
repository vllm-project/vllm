# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_plan import (
    BlockCopy,
    plan_block_descriptors,
)


def test_plan_block_descriptors_empty():
    src, dst, sizes = plan_block_descriptors(())
    assert len(src) == len(dst) == len(sizes) == 0
    assert src.dtype == dst.dtype == sizes.dtype == np.uint64


def test_plan_block_descriptors_merges_and_normalizes_batches():
    # Packed copy (size == src_stride == dst_stride) coalesces contiguous runs
    # after normalizing jointly descending pairs; split=2 expands logical IDs.
    packed = BlockCopy(src=1000, dst=2000, size=64, src_stride=64, dst_stride=64)
    strided = BlockCopy(src=5000, dst=6000, size=32, src_stride=128, dst_stride=128)

    src, dst, sizes = plan_block_descriptors(
        [
            (1, [5, 4, 3], [8, 7, 6], [packed]),
            (2, [2, 1], [4, 3], [strided]),
        ]
    )

    assert src.tolist() == [
        1000 + 3 * 64,
        5000 + 2 * 128,
        5000 + 3 * 128,
        5000 + 4 * 128,
        5000 + 5 * 128,
    ]
    assert dst.tolist() == [
        2000 + 6 * 64,
        6000 + 6 * 128,
        6000 + 7 * 128,
        6000 + 8 * 128,
        6000 + 9 * 128,
    ]
    assert sizes.tolist() == [3 * 64, 32, 32, 32, 32]


def test_plan_block_descriptors_rejects_negative_block_ids():
    """Negative and overflowing block IDs must raise ValueError, never wrap."""
    import pytest

    packed = BlockCopy(src=1000, dst=2000, size=64, src_stride=64, dst_stride=64)
    for split in (1, 2):
        for bad_id in (-1, -(2**63) + 1):
            with pytest.raises(ValueError, match="non-negative"):
                plan_block_descriptors([(split, [0], [bad_id], [packed])])
            with pytest.raises(ValueError, match="non-negative"):
                plan_block_descriptors([(split, [bad_id], [0], [packed])])
    with pytest.raises(ValueError, match="overflows"):
        plan_block_descriptors([(2, [2**62], [0], [packed])])
