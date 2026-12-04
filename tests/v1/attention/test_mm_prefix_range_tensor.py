# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.v1.attention.backends.utils import compute_mm_prefix_range_tensor

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("count,width", [(1, 1), (3, 4), (5, 8), (16, 16)])
def test_range_count_is_bucketed(count, width):
    """The kernel specializes on the range count, so a request's count must
    not compile a kernel of its own."""
    ranges = {0: [(2 * i, 2 * i + 1) for i in range(count)]}
    tensor = compute_mm_prefix_range_tensor(ranges, 1, "cpu")
    assert tensor is not None
    assert tensor.shape == (1, width, 2)
    assert tensor[0, :count].tolist() == [list(r) for r in ranges[0]]
