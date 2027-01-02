# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum_scalar


def test_reverse_cumsum_preserves_small_suffix() -> None:
    x = torch.ones((1, 7, 1), device="cuda")
    x[:, 0] = 1e8
    result = chunk_local_cumsum_scalar(x, chunk_size=8, reverse=True)
    expected = x.flip(1).cumsum(1).flip(1)
    torch.testing.assert_close(result[:, 1:], expected[:, 1:], atol=0, rtol=0)
