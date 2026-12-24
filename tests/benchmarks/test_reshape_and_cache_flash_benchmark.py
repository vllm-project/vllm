# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from benchmarks.kernels.benchmark_reshape_and_cache_flash import _make_fp8_kv_caches


@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_fp8_cache_layout(layout: str):
    blocks, slots, heads, dim = 2, 16, 8, 64
    key, value = _make_fp8_kv_caches(blocks, slots, heads, dim, layout, "cpu")

    plane = slots * heads * dim
    slot_stride, head_stride = (
        (heads * dim, dim) if layout == "NHD" else (dim, slots * dim)
    )
    assert key.shape == value.shape == (blocks, slots, heads, dim)
    assert key.stride() == value.stride() == (2 * plane, slot_stride, head_stride, 1)
    assert key.dtype == value.dtype == torch.uint8
    assert key.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
    assert key.untyped_storage().nbytes() == 2 * blocks * plane
    assert key.storage_offset() == 0
    assert value.storage_offset() == plane

    assert not key.any() and not value.any()
    key.fill_(1)
    value.fill_(2)
    assert (key == 1).all() and (value == 2).all()
