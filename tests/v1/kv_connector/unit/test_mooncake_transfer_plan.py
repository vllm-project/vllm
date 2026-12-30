# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_plan import (
    BlockCopy,
    TransferPlan,
    TransferRequest,
    plan_block_descriptors,
    plan_prepared_block_descriptors,
    plan_transfer_descriptors,
    prepare_block_pair,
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


def test_plan_block_descriptors_rejects_invalid_block_ids():
    """Negative and overflowing block IDs must raise ValueError, never wrap."""
    packed = BlockCopy(src=1000, dst=2000, size=64, src_stride=64, dst_stride=64)
    for split in (1, 2):
        for bad_id in (-1, -(2**63) + 1):
            with pytest.raises(ValueError, match="non-negative"):
                plan_block_descriptors([(split, [0], [bad_id], [packed])])
            with pytest.raises(ValueError, match="non-negative"):
                plan_block_descriptors([(split, [bad_id], [0], [packed])])
    with pytest.raises(ValueError, match="overflows"):
        plan_block_descriptors([(2, [2**62], [0], [packed])])
    with pytest.raises(ValueError, match="int64 range"):
        plan_block_descriptors([(1, [0, 2**63], [0, 1], [packed])])
    with pytest.raises(ValueError, match="int64 range"):
        plan_block_descriptors([(1, [0, 1], [0, 2**63], [packed])])

    # Valid int64 block ID whose byte address (offset + block*stride + size)
    # wraps uint64 must raise ValueError instead of silently wrapping to block 0.
    stride512 = BlockCopy(src=1000, dst=2000, size=512, src_stride=512, dst_stride=512)
    with pytest.raises(ValueError, match="overflows uint64"):
        plan_block_descriptors([(1, [0], [2**62], [stride512])])
    with pytest.raises(ValueError, match="overflows uint64"):
        plan_block_descriptors([(1, [2**62], [0], [stride512])])

    # plan_transfer_descriptors isolates the overflowing request cleanly.
    plan = TransferPlan(by_group={((0, 0),): [stride512]}, splits=(1,))
    ok_req = TransferRequest("ok", [[1]], [[2]])
    bad_req = TransferRequest("bad", [[1]], [[2**62]])
    src, dst, sizes, err_reqs, err_msg = plan_transfer_descriptors(
        [bad_req, ok_req], plan
    )
    assert err_reqs == ["bad"]
    assert err_msg is not None and "overflows uint64" in err_msg
    assert src.tolist() == [1000 + 512]
    assert dst.tolist() == [2000 + 2 * 512]
    assert sizes.tolist() == [512]


def test_prepare_block_pair_handles_numpy_array_inputs():
    """NumPy inputs including [0] and multi-element arrays normalize cleanly."""
    single = prepare_block_pair(np.array([0]), np.array([3]), split=1)
    assert single.src.tolist() == [0]
    assert single.dst.tolist() == [3]

    multi = prepare_block_pair(np.array([5, 4]), np.array([8, 7]), split=1)
    assert multi.src.tolist() == [4, 5]
    assert multi.dst.tolist() == [7, 8]

    with pytest.raises(ValueError, match="non-negative"):
        prepare_block_pair(np.array([0]), np.array([-1]), split=1)


def test_compiled_batches_and_prepared_pairs_preserve_descriptor_order():
    """Mixed contiguous/strided copies preserve exact copy-major output."""
    packed_a = BlockCopy(src=1000, dst=2000, size=64, src_stride=64, dst_stride=64)
    packed_b = BlockCopy(src=3000, dst=4000, size=64, src_stride=64, dst_stride=64)
    strided_a = BlockCopy(src=5000, dst=6000, size=32, src_stride=128, dst_stride=128)
    strided_b = BlockCopy(src=7000, dst=8000, size=32, src_stride=128, dst_stride=128)
    copies = [packed_a, packed_b, strided_a, strided_b, packed_a]

    plan = TransferPlan(by_group={((0, 0),): copies}, splits=(1,))
    req = TransferRequest("r0", [[5, 4, 10]], [[8, 7, 20]])
    src_t, dst_t, sizes_t, err_reqs, err_msg = plan_transfer_descriptors([req], plan)
    assert (err_reqs, err_msg) == ([], None)

    pair = prepare_block_pair([5, 4, 10], [8, 7, 20], split=1)
    src_p, dst_p, sizes_p = plan_prepared_block_descriptors([(pair, copies)])
    np.testing.assert_array_equal(src_t, src_p)
    np.testing.assert_array_equal(dst_t, dst_p)
    np.testing.assert_array_equal(sizes_t, sizes_p)
    # 2 runs for each of 3 packed copies (6) + 3 blocks for each of 2 strided copies (6)
    assert len(sizes_t) == 12
