# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity tests for persistent 128-bit CUDA pinned-host (UVA) PLE lookup."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor


@pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and current_platform.has_device_capability(80)
        and is_uva_available()
    ),
    reason="Requires SM80+ CUDA with UVA",
)
@pytest.mark.parametrize("row_bytes", [64, 128, 256, 512])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("max_ctas", [0, 16])
@pytest.mark.parametrize("num_rows", [0, 1, 31, 64, 2048])
def test_ple_pinned_lookup_parity_and_sharding(
    row_bytes: int, streaming: bool, max_ctas: int, num_rows: int
):
    """Verify vectorized UVA lookup matches CPU slice and zeroes out-of-shard
    IDs across 128B specialized and generic 16B-aligned row widths."""
    torch.manual_seed(0)
    shard_start = 100
    shard_rows = 256
    shard_end = shard_start + shard_rows
    cpu_table = torch.randint(
        0, 256, (shard_rows, row_bytes), dtype=torch.uint8, pin_memory=True
    )
    uva_weight = get_accelerator_view_from_cpu_tensor(cpu_table)

    ids = torch.randint(
        0, shard_end + 100, (num_rows,), dtype=torch.int64, device="cuda"
    )
    out = torch.full((num_rows, row_bytes), 0xAB, dtype=torch.uint8, device="cuda")

    torch.ops._C.qwen4_exp_ple_pinned_lookup(
        uva_weight, ids, out, row_bytes, shard_start, shard_end, max_ctas, streaming
    )

    ids_cpu = ids.cpu()
    expected = torch.zeros((num_rows, row_bytes), dtype=torch.uint8)
    in_range = (ids_cpu >= shard_start) & (ids_cpu < shard_end)
    if in_range.any():
        expected[in_range] = cpu_table[ids_cpu[in_range] - shard_start]
    assert torch.equal(out.cpu(), expected)
