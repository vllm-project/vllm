# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

from vllm.kernels.triton.fused_pre_fc_norms import fused_pre_fc_norms


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_tokens,hidden_size", [(8, 256), (32, 1024)])
def test_fused_pre_fc_norms_non_contiguous(
    dtype: torch.dtype, num_tokens: int, hidden_size: int
) -> None:

    torch.manual_seed(0)

    ie = torch.randn(num_tokens, hidden_size, dtype=dtype, device="cuda")

    hs = torch.randn(num_tokens, hidden_size, dtype=dtype, device="cuda")

    w1 = torch.randn(hidden_size, dtype=dtype, device="cuda")

    w2 = torch.randn(hidden_size, dtype=dtype, device="cuda")

    ref_out = fused_pre_fc_norms(ie, hs, w1, w2, 1e-6)

    ie_strided = torch.empty(num_tokens, hidden_size * 4, dtype=dtype, device="cuda")[
        ..., ::4
    ]

    ie_strided.copy_(ie)

    hs_strided = torch.empty(num_tokens, hidden_size * 4, dtype=dtype, device="cuda")[
        ..., ::4
    ]

    hs_strided.copy_(hs)

    w1_strided = torch.empty(hidden_size * 4, dtype=dtype, device="cuda")[::4]

    w1_strided.copy_(w1)

    w2_strided = torch.empty(hidden_size * 4, dtype=dtype, device="cuda")[::4]

    w2_strided.copy_(w2)

    assert not ie_strided.is_contiguous()

    assert not hs_strided.is_contiguous()

    assert not w1_strided.is_contiguous()

    assert not w2_strided.is_contiguous()

    strided_out = fused_pre_fc_norms(
        ie_strided, hs_strided, w1_strided, w2_strided, 1e-6
    )

    torch.testing.assert_close(strided_out, ref_out, atol=1e-3, rtol=1e-3)
