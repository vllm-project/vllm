# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test rank-major messages on one CUDA device."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "width,tp", [(1, 2), (16000, 2), (3, 3), (62080, 4), (16385, 5), (65536, 8)]
)
def test_packed_argmax(width, tp, dtype):
    from vllm.model_executor.layers.packed_argmax import pack, select

    x = torch.full((tp, 10, width), -torch.inf, device="cuda", dtype=dtype)
    x[-1, 0, -1] = torch.finfo(dtype).max
    # A later rank must lose even if its local index is smaller.
    x[0, 1, -1] = x[-1, 1, 0] = -1
    x[-1, 2, 0] = x[-1, 2, -1] = 1
    x[0, 3, -1] = -0.0
    x[-1, 3, 0] = 0.0
    x[0, 4, 0] = torch.inf
    x.view(torch.int16)[-1, 4, -1] = -1  # Negative NaN in either format.
    x[:, 5, -1] = torch.nan
    x[0, 6, 0] = 0
    x.view(torch.int16)[-1, 6, -1] = 1  # Smallest positive subnormal.
    x.view(torch.int16)[0, 7, 0] = -32767
    x[-1, 7, -1] = 0
    x[-1, 8, -1] = torch.inf
    # Row 9 stays all negative infinity, including the masked tail.
    expected = x.transpose(0, 1).flatten(1).float().argmax(1)
    words = torch.cat([pack(shard) for shard in x])
    assert words.dtype == torch.int32 and words.shape == (tp * x.size(1), 1)
    torch.testing.assert_close(select(words, tp, width), expected, atol=0, rtol=0)
