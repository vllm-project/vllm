# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity tests for SM120 2-CTA/token CUDA hc_combine_norm vs Triton."""

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops.hc import (
    GatedSharedMoEOutput,
    hc_combine_norm,
)
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(120),
    reason="Requires SM120 GPU",
)
@pytest.mark.parametrize("num_tokens", [0, 1, 16, 64, 256, 4096])
@pytest.mark.parametrize("has_shared", [False, True])
@pytest.mark.parametrize("has_inj", [False, True])
@pytest.mark.parametrize("w_shared", [True, False])
@pytest.mark.parametrize("use_pdl", [False, True])
def test_hc_combine_norm_sm120_parity(
    monkeypatch,
    num_tokens: int,
    has_shared: bool,
    has_inj: bool,
    w_shared: bool,
    use_pdl: bool,
):
    """Verify SM120 CUDA hc_combine_norm matches the Triton path across
    optional inputs, PDL on/off, and empty/large batches."""
    torch.manual_seed(0)
    hc_count, hc_dim = 4, 2048
    res = torch.randn(
        num_tokens, hc_count * hc_dim, dtype=torch.bfloat16, device="cuda"
    )
    blk = torch.randn(num_tokens, hc_dim, dtype=torch.bfloat16, device="cuda")
    inj = (
        torch.randn(num_tokens, hc_count, dtype=torch.bfloat16, device="cuda")
        if has_inj
        else None
    )
    shared = (
        torch.randn(num_tokens, hc_dim, dtype=torch.bfloat16, device="cuda")
        if has_shared
        else None
    )
    gate = (
        torch.randn(num_tokens, 1, dtype=torch.bfloat16, device="cuda")
        if has_shared
        else None
    )
    w = torch.randn(
        hc_dim if w_shared else hc_count * hc_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    eps = 1e-6

    block_arg = GatedSharedMoEOutput(blk, shared, gate) if has_shared else blk
    # Force Triton reference even if VLLM_QWEN4_EXP_HC_COMBINE_NORM_CUDA is set.
    monkeypatch.setenv("VLLM_QWEN4_EXP_HC_COMBINE_NORM_CUDA", "0")
    ref_out, ref_y = hc_combine_norm(res, block_arg, inj, w, eps, hc_count)

    out = torch.empty_like(res)
    y = torch.empty_like(res)
    torch.ops._C.qwen4_exp_hc_combine_norm_2048_sm120(
        blk, res, inj, shared, gate, w, out, y, eps, use_pdl
    )
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)

    # Also verify env-gated Python dispatch end-to-end.
    if use_pdl:
        monkeypatch.setenv("VLLM_QWEN4_EXP_HC_COMBINE_NORM_CUDA", "1")
        disp_out, disp_y = hc_combine_norm(res, block_arg, inj, w, eps, hc_count)
        torch.testing.assert_close(disp_out, ref_out, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(disp_y, ref_y, atol=2e-2, rtol=2e-2)
