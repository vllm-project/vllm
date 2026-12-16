# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.config import (
    CompilationConfig,
    CompilationMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.layernorm import LayerNorm, RMSNorm
from vllm.model_executor.models.pixtral import (
    _apply_rotary_emb_vit_complex,
    precompute_freqs_cis_2d,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import set_random_seed

if HAS_TRITON:
    from vllm.kernels.triton.fused_add_layer_norm import fused_add_layer_norm
    from vllm.kernels.triton.fused_vit_rope import fused_vit_complex_rope

_GPU_TRITON = pytest.mark.skipif(
    not current_platform.is_cuda_alike()
    or not torch.cuda.is_available()
    or not HAS_TRITON,
    reason="Requires CUDA/ROCm GPU with Triton",
)

_TOLS = {
    torch.bfloat16: (2e-2, 2e-2),
    torch.float16: (2e-3, 2e-3),
    torch.float32: (1e-5, 1e-5),
}


def test_vit_norm_enforce_enable_under_vllm_compile():
    """Eager ViT norms stay enabled when VLLM_COMPILE sets custom_ops=['none']."""
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=["none"],
        )
    )
    with set_current_vllm_config(config):
        LayerNorm(64, enforce_enable=True)
        RMSNorm(64, enforce_enable=True)
        for op in ("layer_norm", "rms_norm"):
            assert config.compilation_config.enabled_custom_ops[op] == 1
            assert not config.compilation_config.disabled_custom_ops[op]


@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("has_scale", [False, True])
@torch.inference_mode()
def test_layernorm_native_residual_and_scale(
    default_vllm_config, has_residual: bool, has_scale: bool
):
    set_random_seed(13)
    shape = (2, 7, 100)
    N = shape[-1]
    layer = LayerNorm(N, eps=1e-6)
    assert layer.weight is not None and layer.bias is not None
    layer.weight.copy_(torch.randn(N) * 0.1 + 1.0)
    layer.bias.copy_(torch.randn(N) * 0.1)

    x = torch.randn(*shape)
    residual = torch.randn(*shape) if has_residual else None
    scale = torch.randn(N) * 0.1 + 1.0 if has_scale else None

    expected_res = (x * scale if scale is not None else x) + (
        residual if residual is not None else 0
    )
    expected_norm = F.layer_norm(expected_res, (N,), layer.weight, layer.bias, 1e-6)

    out = layer.forward_native(x, residual=residual, scale=scale)
    if has_residual:
        normed, new_res = out
        torch.testing.assert_close(new_res, expected_res)
    else:
        normed = out
    torch.testing.assert_close(normed, expected_norm)


@_GPU_TRITON
@pytest.mark.parametrize(
    ("shape", "dtype", "has_residual", "has_scale", "has_weight", "has_bias"),
    [
        ((0, 128), torch.bfloat16, True, False, True, True),
        ((3, 100), torch.float32, True, True, True, True),  # tail mask + FMA
        ((256, 1024), torch.bfloat16, True, True, True, True),  # InternViT LS
        ((2, 37, 1152), torch.bfloat16, True, False, True, True),  # Qwen3-VL 3D
        ((64, 1152), torch.float16, True, False, True, False),  # bias=None
        ((64, 512), torch.bfloat16, False, False, False, False),  # weight=None
        ((64, 512), torch.float32, False, True, True, True),  # scale-only
    ],
)
@torch.inference_mode()
def test_fused_add_layer_norm_triton(
    default_vllm_config,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    has_residual: bool,
    has_scale: bool,
    has_weight: bool,
    has_bias: bool,
):
    set_random_seed(13)
    device, N = "cuda", shape[-1]
    x = torch.randn(*shape, dtype=dtype, device=device)
    residual = torch.randn(*shape, dtype=dtype, device=device) if has_residual else None
    scale = (
        (torch.randn(N, dtype=dtype, device=device) * 0.1 + 1.0) if has_scale else None
    )
    weight = (
        (torch.randn(N, dtype=dtype, device=device) * 0.1 + 1.0) if has_weight else None
    )
    bias = (
        (torch.randn(N, dtype=dtype, device=device) * 0.1)
        if (has_weight and has_bias)
        else None
    )

    s = x.float()
    if scale is not None:
        s = s * scale.float()
    if residual is not None:
        s = s + residual.float()
    ref_res = s.to(dtype) if (has_residual or has_scale) else x
    ref_norm = F.layer_norm(ref_res, (N,), weight, bias, 1e-6)

    normed, new_res = fused_add_layer_norm(x, residual, weight, bias, 1e-6, scale=scale)
    atol, rtol = _TOLS[dtype]
    torch.testing.assert_close(normed, ref_norm, atol=atol, rtol=rtol)
    if has_residual:
        assert new_res is not None
        if has_scale:
            torch.testing.assert_close(new_res, ref_res, atol=atol, rtol=rtol)
        else:
            torch.testing.assert_close(new_res, ref_res, atol=0, rtol=0)
    else:
        assert new_res is None

    # Also exercise LayerNorm.forward_cuda dispatch when residual is present.
    if has_residual and shape[0] > 0:
        layer = LayerNorm(
            N,
            eps=1e-6,
            elementwise_affine=has_weight,
            bias=has_bias,
            dtype=dtype,
            enforce_enable=True,
        ).to(device)
        if weight is not None and layer.weight is not None:
            layer.weight.copy_(weight)
        if bias is not None and layer.bias is not None:
            layer.bias.copy_(bias)
        ln_norm, ln_res = layer.forward_cuda(x, residual=residual, scale=scale)
        torch.testing.assert_close(ln_norm, ref_norm, atol=atol, rtol=rtol)
        torch.testing.assert_close(ln_res, ref_res, atol=atol, rtol=rtol)


@_GPU_TRITON
@pytest.mark.parametrize(
    ("dtype", "batch", "h", "w", "h_q", "h_k", "head_dim", "strided_qkv"),
    [
        (torch.bfloat16, 1, 32, 32, 16, 16, 64, True),  # Pixtral strided QKV
        (torch.float16, 2, 8, 6, 12, 12, 80, False),  # non-pow2 heads & dim
        (torch.float32, 1, 4, 4, 16, 4, 64, False),  # GQA (H_Q != H_K)
    ],
)
@torch.inference_mode()
def test_fused_vit_complex_rope_triton(
    dtype: torch.dtype,
    batch: int,
    h: int,
    w: int,
    h_q: int,
    h_k: int,
    head_dim: int,
    strided_qkv: bool,
):
    set_random_seed(7)
    device, seq_len = "cuda", h * w
    freqs = torch.view_as_real(
        precompute_freqs_cis_2d(head_dim, height=h, width=w, theta=1e4).reshape(
            seq_len, head_dim // 2
        )
    ).to(device=device, dtype=torch.float32)

    if strided_qkv:
        qkv = torch.randn(
            batch, seq_len, 3 * h_q * head_dim, dtype=dtype, device=device
        )
        q, k, _ = qkv.chunk(3, dim=-1)
        q = q.reshape(batch, seq_len, h_q, head_dim)
        k = k.reshape(batch, seq_len, h_k, head_dim)
    else:
        q = torch.randn(batch, seq_len, h_q, head_dim, dtype=dtype, device=device)
        k = torch.randn(batch, seq_len, h_k, head_dim, dtype=dtype, device=device)

    ref_q, ref_k = _apply_rotary_emb_vit_complex(q, k, freqs)
    out_q, out_k = fused_vit_complex_rope(q, k, freqs)

    atol, rtol = _TOLS[dtype]
    torch.testing.assert_close(out_q, ref_q, atol=atol, rtol=rtol)
    torch.testing.assert_close(out_k, ref_k, atol=atol, rtol=rtol)
    assert out_q.is_contiguous() and out_k.is_contiguous()
