# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Gemma 4 fused post-attn norm + residual add + pre-ff norm + NVFP4 quant."""

from types import SimpleNamespace

import pytest
import torch

from tests.kernels.quantization.nvfp4_utils import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
)
from vllm._custom_ops import scaled_fp4_quant
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import set_random_seed

if not current_platform.has_device_capability(100):
    pytest.skip(
        reason="Gemma 4 fused post-attn NVFP4 kernel requires SM100+.",
        allow_module_level=True,
    )

from vllm.model_executor.layers.fusion.gemma4_post_attn_nvfp4_fusion import (  # noqa: E402
    maybe_gemma4_post_attn_pre_ff_nvfp4,
)

SHAPES = [
    (1, 5376),
    (7, 5376),
    (32, 5376),
    (37, 5376),
    (64, 5376),
    (96, 5376),
    (127, 5376),
    (129, 5376),
    (512, 5376),
    (2048, 5376),
    (1, 1024),
    (37, 1024),
    (127, 1024),
    (129, 1024),
    (17, 2816),
]


def _unfused_ref(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    post_w: torch.Tensor,
    pre_w: torch.Tensor,
    eps: float = 1e-6,
):
    x_f32 = attn_out.float()
    inv1 = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    post = (x_f32 * inv1 * post_w.float()).to(torch.bfloat16)
    res_new = (post + residual).to(torch.bfloat16)
    r_f32 = res_new.float()
    inv2 = torch.rsqrt(r_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    pre = (r_f32 * inv2 * pre_w.float()).to(torch.bfloat16)
    global_scale = (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / pre.abs().max().float().clamp(
        min=1e-6
    )
    packed, sf = scaled_fp4_quant(
        pre,
        global_scale.reshape(1),
        is_sf_swizzled_layout=True,
        backend="flashinfer-cutedsl",
    )
    return res_new, global_scale.reshape(1), packed, sf


@pytest.mark.parametrize("shape", SHAPES)
@torch.inference_mode()
def test_gemma4_post_attn_pre_ff_nvfp4_matches_unfused(default_vllm_config, shape):
    set_random_seed(42)
    torch.set_default_device("cuda:0")
    m, h = shape
    attn_out = torch.randn((m, h), dtype=torch.bfloat16) * 1.5
    residual = torch.randn((m, h), dtype=torch.bfloat16) * 2.0
    post_w = torch.randn((h,), dtype=torch.bfloat16) * 0.5 + 1.0
    pre_w = torch.randn((h,), dtype=torch.bfloat16) * 0.5 + 1.0
    eps = 1e-6

    ref_res, global_scale, ref_fp4, ref_sf = _unfused_ref(
        attn_out, residual, post_w, pre_w, eps
    )

    # Pre-poison output buffers to verify stale bytes and padding rows are overwritten.
    res_out = torch.full_like(residual, 99.0)
    fp4_out = torch.full_like(ref_fp4, 0xFF)
    sf_out = torch.full_like(ref_sf.view(torch.uint8), 0x7F).view(ref_sf.dtype)

    res_in_copy = residual.clone()
    torch.ops.vllm.gemma4_post_attn_pre_ff_nvfp4(
        res_out,
        fp4_out,
        sf_out,
        attn_out,
        residual,
        post_w,
        pre_w,
        global_scale,
        eps,
        eps,
    )

    # residual_in must not be mutated.
    assert torch.equal(residual, res_in_copy)
    # Residual update matches unfused BF16 arithmetic within 1 BF16 ULP.
    torch.testing.assert_close(res_out, ref_res, atol=0.05, rtol=1e-2)

    # Packed FP4 bytes and swizzled E4M3 scales match scaled_fp4_quant tightly.
    fp4_match = (fp4_out == ref_fp4).float().mean().item()
    sf_match = (
        (sf_out.view(torch.uint8) == ref_sf.view(torch.uint8)).float().mean().item()
    )
    assert fp4_match > 0.999, f"fp4 match rate {fp4_match}"
    assert sf_match > 0.999, f"sf match rate {sf_match}"

    # Verify padding rows in [m, round_up(m, 128)) are zeroed.
    k_scales = h // 16
    rows = round_up(m, 128)
    full = (
        sf_out.view(torch.uint8)
        .reshape(rows // 128, k_scales // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(rows, k_scales)
    )
    assert not full[m:].any()


@torch.inference_mode()
def test_maybe_gemma4_post_attn_pre_ff_nvfp4_contract_and_fallback(
    default_vllm_config, monkeypatch
):
    set_random_seed(7)
    torch.set_default_device("cuda:0")
    m, h = 32, 5376
    attn_out = torch.randn((m, h), dtype=torch.bfloat16)
    residual = torch.randn((m, h), dtype=torch.bfloat16)
    post_norm = RMSNorm(h, eps=1e-6).to(dtype=torch.bfloat16, device="cuda:0")
    pre_norm = RMSNorm(h, eps=1e-6).to(dtype=torch.bfloat16, device="cuda:0")
    gate_up = SimpleNamespace(
        _input_quant_key=kNvfp4Dynamic,
        requires_unquantized_input=False,
        input_global_scale_inv=torch.tensor([250.0], dtype=torch.float32),
    )

    mlp_in, res_out = maybe_gemma4_post_attn_pre_ff_nvfp4(
        attn_out, residual, post_norm, pre_norm, gate_up
    )
    assert isinstance(mlp_in, QuantizedActivation)
    assert mlp_in.quant_key == kNvfp4Dynamic
    assert mlp_in.data.shape == (m, h // 2) and mlp_in.data.dtype == torch.uint8
    assert mlp_in.scale.shape == (128, h // 16)
    assert res_out.shape == (m, h) and res_out.dtype == torch.bfloat16

    # LoRA / unquantized consumer fallback.
    gate_up.requires_unquantized_input = True
    mlp_in_fb, res_fb = maybe_gemma4_post_attn_pre_ff_nvfp4(
        attn_out, residual.clone(), post_norm, pre_norm, gate_up
    )
    assert isinstance(mlp_in_fb, torch.Tensor)
    assert mlp_in_fb.shape == (m, h) and mlp_in_fb.dtype == torch.bfloat16
    assert res_fb.shape == (m, h)

    # Env toggle fallback.
    gate_up.requires_unquantized_input = False
    monkeypatch.setenv("VLLM_GEMMA4_FUSE_A8_NVFP4", "0")
    mlp_in_off, _ = maybe_gemma4_post_attn_pre_ff_nvfp4(
        attn_out, residual.clone(), post_norm, pre_norm, gate_up
    )
    assert isinstance(mlp_in_off, torch.Tensor)


@torch.inference_mode()
def test_gemma4_post_attn_pre_ff_nvfp4_cuda_graph_and_compile(default_vllm_config):
    set_random_seed(11)
    torch.set_default_device("cuda:0")
    m, h = 64, 5376
    attn_out = torch.randn((m, h), dtype=torch.bfloat16)
    residual = torch.randn((m, h), dtype=torch.bfloat16)
    post_norm = RMSNorm(h, eps=1e-6).to(dtype=torch.bfloat16, device="cuda:0")
    pre_norm = RMSNorm(h, eps=1e-6).to(dtype=torch.bfloat16, device="cuda:0")
    gate_up = SimpleNamespace(
        _input_quant_key=kNvfp4Dynamic,
        requires_unquantized_input=False,
        input_global_scale_inv=torch.tensor([200.0], dtype=torch.float32),
    )

    eager_qa, eager_res = maybe_gemma4_post_attn_pre_ff_nvfp4(
        attn_out, residual, post_norm, pre_norm, gate_up
    )
    assert isinstance(eager_qa, QuantizedActivation)

    # CUDA graph capture + replay with mutated inputs.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cap_qa, cap_res = maybe_gemma4_post_attn_pre_ff_nvfp4(
            attn_out, residual, post_norm, pre_norm, gate_up
        )
    attn_out.copy_(torch.randn_like(attn_out))
    residual.copy_(torch.randn_like(residual))
    graph.replay()
    fresh_qa, fresh_res = maybe_gemma4_post_attn_pre_ff_nvfp4(
        attn_out, residual, post_norm, pre_norm, gate_up
    )
    assert not torch.equal(eager_qa.data, fresh_qa.data)
    assert torch.equal(cap_qa.data, fresh_qa.data)
    assert torch.equal(cap_qa.scale.view(torch.uint8), fresh_qa.scale.view(torch.uint8))
    assert torch.equal(cap_res, fresh_res)

    # torch.compile fullgraph=True proves zero Dynamo graph breaks.
    @torch.compile(fullgraph=True)
    def fn(a: torch.Tensor, r: torch.Tensor):
        qa, out_r = maybe_gemma4_post_attn_pre_ff_nvfp4(
            a, r, post_norm, pre_norm, gate_up
        )
        return qa.data, qa.scale, out_r

    c_fp4, c_sf, c_res = fn(attn_out, residual)
    assert torch.equal(c_fp4, fresh_qa.data)
    assert torch.equal(c_sf.view(torch.uint8), fresh_qa.scale.view(torch.uint8))
    assert torch.equal(c_res, fresh_res)
