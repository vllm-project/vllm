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


def test_plan_block_descriptors_keeps_strided_layers_in_copy_order():
    copies = [BlockCopy(1000 + i, 2000 + i, 4 + i, 64, 96) for i in range(4)]
    src, dst, sizes = plan_block_descriptors([(1, [1, 3], [7, 2], copies)])
    assert src.tolist() == [c.src + b * 64 for c in copies for b in (1, 3)]
    assert dst.tolist() == [c.dst + b * 96 for c in copies for b in (7, 2)]
    assert sizes.tolist() == [c.size for c in copies for _ in range(2)]
