# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity and fallback tests for _moe_C.moe_fused_mul_sum_bf16_k8."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(80)),
    reason="Requires SM80+ CUDA GPU",
)
@pytest.mark.parametrize("num_tokens", [1, 16, 128, 512])
@pytest.mark.parametrize("wt_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_moe_fused_mul_sum_cuda_dispatch_parity_and_ep_bounds(
    monkeypatch,
    num_tokens: int,
    wt_dtype: torch.dtype,
    id_dtype: torch.dtype,
):
    """Verify env-gated Python dispatch matches Triton on EP padding,
    all-remote zeroing, OOB expert_map ids, and num_valid_tokens truncation."""
    torch.manual_seed(0)
    hidden = 2048
    inputs = torch.randn((num_tokens, 8, hidden), dtype=torch.bfloat16, device="cuda")
    weights = torch.randn((num_tokens, 8), dtype=wt_dtype, device="cuda")
    topk_ids = torch.randint(0, 16, (num_tokens, 8), dtype=id_dtype, device="cuda")
    expert_map = torch.tensor(
        [0, 1, -1, -1, 2, -1, 3, -1, -1, -1, 4, 5, -1, -1, 6, 7],
        dtype=torch.int32,
        device="cuda",
    )
    if num_tokens >= 3:
        topk_ids[0].fill_(-1)  # all-padding -> untouched
        topk_ids[1].fill_(2)  # all-remote -> zeroed
        topk_ids[2, 0] = 999  # out-of-range -> treated as non-local
    num_valid = (
        torch.tensor([num_tokens - 1], dtype=torch.int32, device="cuda")
        if num_tokens >= 4
        else None
    )

    sentinel = 42.0
    ref_out = torch.full(
        (num_tokens, hidden), sentinel, dtype=torch.bfloat16, device="cuda"
    )
    cuda_out = ref_out.clone()

    ref_ids = topk_ids.clone()
    if num_tokens >= 3:
        ref_ids[2, 0] = -1

    monkeypatch.setenv("VLLM_MOE_FUSED_MUL_SUM_CUDA", "0")
    moe_fused_mul_sum(
        inputs,
        weights,
        outputs=ref_out,
        topk_ids=ref_ids,
        expert_map=expert_map,
        num_valid_tokens=num_valid,
    )

    monkeypatch.setenv("VLLM_MOE_FUSED_MUL_SUM_CUDA", "1")
    moe_fused_mul_sum(
        inputs,
        weights,
        outputs=cuda_out,
        topk_ids=topk_ids,
        expert_map=expert_map,
        num_valid_tokens=num_valid,
    )
    torch.testing.assert_close(cuda_out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(80)),
    reason="Requires SM80+ CUDA GPU",
)
def test_moe_fused_mul_sum_cuda_fallbacks(monkeypatch):
    """Verify non-multiple-of-8 hidden sizes and strided outputs fall back
    cleanly to Triton without error when VLLM_MOE_FUSED_MUL_SUM_CUDA=1."""
    torch.manual_seed(0)
    monkeypatch.setenv("VLLM_MOE_FUSED_MUL_SUM_CUDA", "1")

    # Non-multiple-of-8 hidden size
    inp_odd = torch.randn((4, 8, 20), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((4, 8), dtype=torch.float32, device="cuda")
    out_odd = torch.empty((4, 20), dtype=torch.bfloat16, device="cuda")
    moe_fused_mul_sum(inp_odd, w, outputs=out_odd)
    ref_odd = (inp_odd.float() * w.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    torch.testing.assert_close(out_odd, ref_odd, atol=1e-2, rtol=1e-2)

    # Non-top_k=8 (top_k=4) falls back cleanly to Triton
    inp_k4 = torch.randn((4, 4, 64), dtype=torch.bfloat16, device="cuda")
    w_k4 = torch.randn((4, 4), dtype=torch.float32, device="cuda")
    out_k4 = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda")
    moe_fused_mul_sum(inp_k4, w_k4, outputs=out_k4)
    ref_k4 = (inp_k4.float() * w_k4.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    torch.testing.assert_close(out_k4, ref_k4, atol=1e-2, rtol=1e-2)

    # Strided output is rejected by the CUDA guard
    from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import (
        _can_use_moe_fused_mul_sum_cuda,
    )

    inp = torch.randn((4, 8, 64), dtype=torch.bfloat16, device="cuda")
    buf = torch.empty((4, 128), dtype=torch.bfloat16, device="cuda")
    assert not _can_use_moe_fused_mul_sum_cuda(
        inp, w, buf[:, :64], None, None, None, 8, 64
    )
