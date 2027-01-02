# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused GDN in_proj matches a dense GEMM on both sides of the token threshold."""

import pytest
import torch

from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    GDN_AITER_IN_PROJ_DUAL_SPLITK_AVAILABLE,
    GDN_IN_PROJ_BA_SPLITS,
    MAX_FUSED_IN_PROJ_QKVZBA_TOKENS,
    gdn_in_proj_qkvzba,
)

pytestmark = pytest.mark.skipif(
    not GDN_AITER_IN_PROJ_DUAL_SPLITK_AVAILABLE,
    reason="needs AITER's dual split-K GEMM and fused GDN decode",
)


# 16384 is Qwen3.8-27B's qkvz width, which has a tuned AITER config.
@pytest.mark.parametrize("qkvz_size", [1024, 16384])
@pytest.mark.parametrize(
    "num_tokens",
    [1, MAX_FUSED_IN_PROJ_QKVZBA_TOKENS, MAX_FUSED_IN_PROJ_QKVZBA_TOKENS + 1, 1000],
)
@torch.inference_mode()
def test_in_proj_qkvzba_matches_dense_gemm(num_tokens: int, qkvz_size: int) -> None:
    hidden, ba_size = 5120, 96
    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device="cuda")
    weight = (
        torch.randn(qkvz_size + ba_size, hidden, dtype=torch.bfloat16, device="cuda")
        * 0.05
    )
    qkvz, ba = gdn_in_proj_qkvzba(x, weight, ba_size)
    if num_tokens <= MAX_FUSED_IN_PROJ_QKVZBA_TOKENS:
        assert ba.shape == (GDN_IN_PROJ_BA_SPLITS, num_tokens, ba_size)
        ba = ba.sum(0)
    ref = (x.float() @ weight.float().t()).to(x.dtype)
    torch.testing.assert_close(
        torch.cat([qkvz, ba.to(x.dtype)], dim=-1), ref, atol=6e-2, rtol=1.6e-2
    )
