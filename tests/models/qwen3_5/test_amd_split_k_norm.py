# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The AMD Qwen3.5 model's split-K path (o_proj / out_proj partials reduced by
post_attention_layernorm) matches the GEMM + Gemma add-RMSNorm it replaces."""

import pytest
import torch

from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops

pytestmark = pytest.mark.skipif(
    not is_aiter_found_and_supported(),
    reason="Only test on ROCm with AITER installed and supported",
)


# AITER's gfx950 Triton config for N=256, K=7168 splits K at M <= 16.
@pytest.mark.parametrize("num_tokens, split", [(16, True), (300, False)])
@pytest.mark.parametrize("hidden_size, k", [(256, 7168)])
@torch.inference_mode()
def test_split_k_partials_norm_matches_unfused(
    num_tokens: int,
    split: bool,
    hidden_size: int,
    k: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("The split-K norm path is gfx950-only")
    if not rocm_aiter_ops.is_fused_reduce_add_rmsnorm_supported():
        pytest.skip("Needs AITER's fused_reduce_add_rmsnorm (ROCm/aiter#6678)")

    from vllm.models.qwen3_5.amd.model import Qwen3_5RMSNorm
    from vllm.models.qwen3_5.amd.ops.split_k_linear import (
        SPLIT_K_NORM_MAX_TOKENS,
        SplitKPartialsLinearMethod,
    )

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_SKINNY_GEMM", "0")
    rocm_aiter_ops.refresh_env_variables()
    # Route the GEMM through the AITER Triton kernel whatever the tuned CSV says.
    monkeypatch.setattr(
        "vllm.model_executor.layers.utils._aiter_tuned_gemm_libtype",
        lambda *args: "triton",
    )

    torch.manual_seed(0)
    dtype, device = torch.bfloat16, "cuda"
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.randn(hidden_size, k, dtype=dtype, device=device) / k**0.5,
        requires_grad=False,
    )
    norm = Qwen3_5RMSNorm(hidden_size, eps=1e-6, reduce_split_k=True).to(
        device=device, dtype=dtype
    )
    torch.nn.init.normal_(norm.weight, std=0.1)
    x = torch.randn(num_tokens, k, dtype=dtype, device=device)
    residual = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)

    y = SplitKPartialsLinearMethod().apply(layer, x)
    assert (y.dim() == 3) == split
    assert split == (num_tokens <= SPLIT_K_NORM_MAX_TOKENS)
    out, residual_out = norm.forward_reduced(y, residual.clone())

    ref_out, ref_residual = norm(
        torch.nn.functional.linear(x, layer.weight), residual.clone()
    )
    # atol: one bf16 ulp at |residual| 4-8; only the unfused path rounds before the add.
    torch.testing.assert_close(residual_out, ref_residual, atol=6e-2, rtol=2e-2)
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=2e-2)
