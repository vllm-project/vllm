# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness of the gfx1250 router GEMM behind fp32_router_gemm_dispatch:
aiter tgemm for BF16 router weights, the native Triton kernel for FP32 ones."""

import pytest
import torch

from vllm.platforms import current_platform


def _on_gfx1250() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1250

    return on_gfx1250()


pytestmark = pytest.mark.skipif(
    not _on_gfx1250(), reason="the tgemm router GEMM path is gfx1250-only"
)


# DeepSeek-V4 Pro / Flash, DeepSeek-V4.1 Flash, Kimi-K3, GLM-5.
@pytest.mark.parametrize(
    ("hidden_size", "num_experts"),
    [(7168, 384), (4096, 256), (5120, 384), (7168, 896), (6144, 256)],
)
@pytest.mark.parametrize("num_tokens", [0, 1, 7, 32, 33, 256, 4096])
def test_gfx1250_router_gemm_matches_reference(
    hidden_size: int, num_experts: int, num_tokens: int
) -> None:
    # Importing gate_linear registers the dispatch custom op.
    from vllm.model_executor.layers.fused_moe.router import gate_linear  # noqa: F401
    from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (
        can_use_rocm_fp32_router_gemm,
    )

    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    w = (torch.randn(num_experts, hidden_size, device="cuda") * 0.02).to(torch.bfloat16)
    # gfx1250 takes the tgemm path at every token count, not just M <= 32.
    assert can_use_rocm_fp32_router_gemm(x, w)

    out = torch.ops.vllm.fp32_router_gemm_dispatch(x, w, False)
    ref = x.double() @ w.double().T
    assert out.dtype == torch.float32
    assert out.shape == (num_tokens, num_experts)
    if num_tokens == 0:
        return
    # Measured max error is ~1e-5; 1e-4 also catches a BF16-rounded result.
    torch.testing.assert_close(out.double(), ref, atol=1e-4, rtol=1e-4)
    # The selected experts must not change, except on near-ties at the cutoff.
    ref_top = ref.topk(7, dim=-1).values
    clear = (ref_top[:, 5] - ref_top[:, 6]) > 1e-3
    got = out.topk(6, dim=-1).indices.sort(dim=-1).values
    want = ref.topk(6, dim=-1).indices.sort(dim=-1).values
    assert torch.equal(got[clear], want[clear])


# MiniMax-M3 (FP32 gate weights), plus wider routers.
@pytest.mark.parametrize(
    ("hidden_size", "num_experts"), [(6144, 128), (4096, 256), (7168, 384)]
)
@pytest.mark.parametrize("num_tokens", [0, 1, 7, 32, 33, 256])
def test_gfx1250_fp32_weight_router_gemm_matches_reference(
    hidden_size: int, num_experts: int, num_tokens: int
) -> None:
    from vllm.model_executor.layers.fused_moe.router import gate_linear  # noqa: F401
    from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (
        can_use_rocm_fp32_router_gemm,
    )

    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(num_experts, hidden_size, device="cuda") * 0.02
    assert can_use_rocm_fp32_router_gemm(x, w)

    out = torch.ops.vllm.fp32_router_gemm_dispatch(x, w, False)
    ref = x.double() @ w.double().T
    assert out.dtype == torch.float32
    assert out.shape == (num_tokens, num_experts)
    if num_tokens == 0:
        return
    # FP32 weights and accumulation: far tighter than the BF16-weight path.
    torch.testing.assert_close(out.double(), ref, atol=1e-5, rtol=1e-5)


def test_gfx1250_fp32_weight_router_gemm_token_limit() -> None:
    from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (
        _GFX1250_FP32_MAX_TOKENS,
        can_use_rocm_fp32_router_gemm,
    )

    w = torch.randn(128, 6144, device="cuda", dtype=torch.float32)
    x = torch.randn(_GFX1250_FP32_MAX_TOKENS, 6144, device="cuda", dtype=torch.bfloat16)
    assert can_use_rocm_fp32_router_gemm(x, w)
    x = torch.randn(
        _GFX1250_FP32_MAX_TOKENS + 1, 6144, device="cuda", dtype=torch.bfloat16
    )
    assert not can_use_rocm_fp32_router_gemm(x, w)
