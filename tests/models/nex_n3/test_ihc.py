# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.models.nex_n3.nvidia.ihc import (
    identity_post,
    identity_pre,
    ihc_post_pre,
)
from vllm.platforms import current_platform


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_identity_hc_zero_logits_preserve_stream_residuals(dtype):
    """Zero logits give half-weight readout and unit writeback to each stream."""
    residual = torch.arange(24, dtype=dtype).reshape(2, 4, 3)
    hidden, post = identity_pre(
        residual,
        torch.zeros(8, 12),
        torch.ones(2),
        torch.zeros(8),
        rms_eps=1e-6,
        hc_eps=0,
    )
    expected_hidden = (residual.float().sum(1) / 2).to(dtype)
    torch.testing.assert_close(hidden, expected_hidden, rtol=0, atol=0)
    torch.testing.assert_close(post, torch.ones(2, 4, 1), rtol=0, atol=0)
    actual = identity_post(hidden, residual, post)
    expected = residual + expected_hidden.unsqueeze(1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="Requires CUDA"
            ),
        ),
    ],
)
def test_identity_hc_writeback_rounds_product_before_addition(device):
    """BF16 activation boundaries must survive the FP32 gate computation."""
    hidden = torch.tensor([[1.0]], dtype=torch.bfloat16, device=device)
    residual = torch.tensor([[[0.00390625]]], dtype=torch.bfloat16, device=device)
    post = torch.tensor([[[1.00390625]]], dtype=torch.float32, device=device)
    actual = identity_post(hidden, residual, post)
    expected = residual + post.bfloat16() * hidden.unsqueeze(1)
    fused_fp32 = (residual.float() + post * hidden.unsqueeze(1).float()).bfloat16()
    assert not torch.equal(expected, fused_fp32)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("norm_dtype", [None, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_tokens", [0, 1, 17, 128, 512])
@pytest.mark.parametrize("hidden_size", [1024, 1025])
def test_identity_hc_cuda_applies_epsilon_only_to_pre_gate(
    num_tokens, hidden_size, norm_dtype
):
    """Nex-N3's post gate stays one at zero logits, independently of hc_eps."""
    residual = torch.ones(
        (num_tokens, 4, hidden_size), dtype=torch.bfloat16, device="cuda"
    )
    norm = None
    with set_current_vllm_config(VllmConfig()):
        if norm_dtype is not None:
            norm = RMSNorm(hidden_size, 1e-6, dtype=norm_dtype).to("cuda")
    if norm is not None:
        with torch.no_grad():
            norm.weight.fill_(1.125)
    hidden, post = identity_pre(
        residual,
        torch.zeros((8, 4 * hidden_size), device="cuda"),
        torch.ones(2, device="cuda"),
        torch.zeros(8, device="cuda"),
        rms_eps=1e-6,
        hc_eps=0.125,
        norm=norm,
    )
    value = 2.5 if norm is None else 1.125
    torch.testing.assert_close(hidden, torch.full_like(hidden, value), rtol=0, atol=0)
    torch.testing.assert_close(post, torch.ones_like(post), rtol=0, atol=0)
    updated = identity_post(hidden, residual, post)
    torch.testing.assert_close(
        updated, torch.full_like(updated, 1 + value), rtol=0, atol=0
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_identity_pre_norm_fallback(device):
    """Unsupported kernel dtypes must still apply the decoder's RMSNorm."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    residual = torch.arange(24, dtype=torch.float32, device=device).reshape(2, 4, 3)
    with (
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device=device))),
        torch.inference_mode(),
    ):
        norm = RMSNorm(3, 1e-6, dtype=torch.float32).to(device)
        hidden, post = identity_pre(
            residual,
            torch.zeros(8, 12, device=device),
            torch.ones(2, device=device),
            torch.zeros(8, device=device),
            rms_eps=1e-6,
            hc_eps=0,
            norm=norm,
        )
        expected = norm(residual.sum(1) / 2)
    torch.testing.assert_close(hidden, expected, rtol=0, atol=0)
    torch.testing.assert_close(post, torch.ones(2, 4, 1, device=device), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_identity_pre_norm_rounds_readout_before_normalizing():
    """Fusing the norm must preserve the BF16 readout boundary."""
    residual = torch.tensor(
        [
            [
                [-1.125, -1.15625],
                [0.322265625, -1.265625],
                [-1.3515625, -1.6953125],
                [0.75, -0.5859375],
            ]
        ],
        dtype=torch.bfloat16,
        device="cuda",
    )
    with set_current_vllm_config(VllmConfig()), torch.inference_mode():
        norm = RMSNorm(2, 1e-6, dtype=torch.float32).to("cuda")
        readout = residual.float().sum(1) / 2
        expected = norm(readout.bfloat16())
        without_rounding = norm(readout).bfloat16()
        assert not torch.equal(expected, without_rounding)
        hidden, _ = identity_pre(
            residual,
            torch.zeros(8, 8, device="cuda"),
            torch.ones(2, device="cuda"),
            torch.zeros(8, device="cuda"),
            rms_eps=1e-6,
            hc_eps=0,
            norm=norm,
        )
    torch.testing.assert_close(hidden, expected, rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA Triton")
@pytest.mark.parametrize("num_tokens", [129, 4097])
@pytest.mark.parametrize("hidden_size", [1024, 1025])
def test_identity_tiled_projection_matches_bf16_reference(num_tokens, hidden_size):
    """Exercise both tiled pre-stage sizes, token tails, and masked K/hidden tails."""
    from vllm.models.nex_n3.nvidia.ihc import _ihc_pre_stage1_tiled
    from vllm.triton_utils import triton

    offset = int(num_tokens == 129)
    residual = torch.zeros(
        num_tokens * 4 * hidden_size + offset, device="cuda", dtype=torch.bfloat16
    )[offset:].reshape(num_tokens, 4, hidden_size)
    indices = torch.arange(4, device="cuda")
    residual[:, indices, indices] = 1
    weight = torch.arange(1, 9, device="cuda", dtype=torch.float32)[:, None]
    weight = (weight * 0.01).expand(8, 4 * hidden_size).contiguous()
    num_splits = triton.cdiv(4 * hidden_size, 1024)
    partial = torch.empty(num_tokens, num_splits, 9, device="cuda")
    block_m = 128 if num_tokens >= 4096 else 64
    _ihc_pre_stage1_tiled[(triton.cdiv(num_tokens, block_m), num_splits)](
        residual,
        weight,
        partial,
        num_tokens,
        K_TOTAL=4 * hidden_size,
        HC_MULT=4,
        HC_POW2=4,
        NUM_SPLITS=num_splits,
        BLOCK_K=1024,
        PARTIAL_STRIDE=9,
        BLOCK_M=block_m,
        BLOCK_N=16,
        INNER_K=64,
        num_warps=8 if block_m == 128 else 4,
        num_stages=4,
        enable_fp_fusion=False,
    )
    flat = residual.cpu().flatten(1).float()
    expected = torch.nn.functional.linear(flat, weight.bfloat16().float().cpu())
    torch.testing.assert_close(
        partial[:, :, 1:].sum(1).cpu(), expected, rtol=1e-6, atol=1e-7
    )
    torch.testing.assert_close(
        partial[:, :, 0].sum(1).cpu(), flat.square().sum(1), rtol=0, atol=0
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA Triton")
@pytest.mark.parametrize("num_tokens", [1, 17, 64])
@pytest.mark.parametrize("hidden_size", [1024, 1025])
def test_ihc_post_pre_matches_unfused_decode(num_tokens, hidden_size):
    """Fused decode writeback+readout matches separate identity_post + identity_pre."""
    torch.manual_seed(0)
    sub = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    residual = torch.randn(
        (num_tokens, 4, hidden_size), dtype=torch.bfloat16, device="cuda"
    )
    post = torch.rand((num_tokens, 4, 1), dtype=torch.float32, device="cuda") * 2.0
    weight = torch.randn((8, 4 * hidden_size), dtype=torch.float32, device="cuda") * 0.1
    scale = torch.tensor([0.5, 0.25], dtype=torch.float32, device="cuda")
    bias = torch.linspace(-0.3, 0.3, 8, dtype=torch.float32, device="cuda")
    with set_current_vllm_config(VllmConfig()), torch.inference_mode():
        norm = RMSNorm(hidden_size, 1e-6, dtype=torch.bfloat16).to("cuda")
        norm.weight.copy_(
            torch.linspace(0.75, 1.25, hidden_size, dtype=torch.bfloat16, device="cuda")
        )
        ref_updated = identity_post(sub, residual, post)
        ref_hidden, ref_post = identity_pre(
            ref_updated,
            weight,
            scale,
            bias,
            rms_eps=1e-6,
            hc_eps=0.05,
            norm=norm,
            bf16_decode=True,
        )
        updated, hidden, next_post = ihc_post_pre(
            sub,
            residual,
            post,
            weight,
            scale,
            bias,
            rms_eps=1e-6,
            hc_eps=0.05,
            norm=norm,
        )
    torch.testing.assert_close(updated, ref_updated, rtol=0, atol=0)
    torch.testing.assert_close(next_post, ref_post, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(hidden, ref_hidden, rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA Triton")
@pytest.mark.parametrize("num_tokens", [127, 128])
def test_identity_pre_tiled_boundary_matches_fp32_reference(num_tokens):
    """Verify the 128-token SM90 tiled BF16 dispatch boundary against FP32."""
    hidden_size = 1024
    residual = torch.ones(
        (num_tokens, 4, hidden_size), dtype=torch.bfloat16, device="cuda"
    )
    # 1 + 3*2^-10 rounds down to 1.0 in BF16; scaling by 64 amplifies the gap
    # between FP32 weights (127 tokens) and BF16-rounded tiled weights (128).
    weight = torch.full(
        (8, 4 * hidden_size),
        (1.0 + 3.0 * 2.0**-10) / (4 * hidden_size),
        dtype=torch.float32,
        device="cuda",
    )
    scale = torch.tensor([64.0, 64.0], dtype=torch.float32, device="cuda")
    bias = torch.full((8,), -64.0, dtype=torch.float32, device="cuda")
    ref_fp32_hidden, ref_fp32_post = identity_pre(
        residual.cpu(),
        weight.cpu(),
        scale.cpu(),
        bias.cpu(),
        rms_eps=1e-6,
        hc_eps=0.05,
    )
    ref_bf16_hidden, ref_bf16_post = identity_pre(
        residual.cpu(),
        weight.bfloat16().float().cpu(),
        scale.cpu(),
        bias.cpu(),
        rms_eps=1e-6,
        hc_eps=0.05,
    )
    assert (ref_fp32_post - ref_bf16_post).abs().min() > 0.05

    hidden, post = identity_pre(
        residual, weight, scale, bias, rms_eps=1e-6, hc_eps=0.05
    )
    use_tiled = current_platform.is_device_capability(90) and num_tokens >= 128
    expected_hidden = ref_bf16_hidden if use_tiled else ref_fp32_hidden
    expected_post = ref_bf16_post if use_tiled else ref_fp32_post
    other_post = ref_fp32_post if use_tiled else ref_bf16_post
    torch.testing.assert_close(post.cpu(), expected_post, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(hidden.cpu(), expected_hidden, rtol=1e-2, atol=1e-2)
    assert (post.cpu() - other_post).abs().min() > 0.05
