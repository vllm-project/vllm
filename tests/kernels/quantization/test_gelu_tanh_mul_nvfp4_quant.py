# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fused GELU-tanh * up + NVFP4 kernel against the unfused path."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.kernels.quantization.nvfp4_utils import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    dequantize_nvfp4_to_dtype,
)
from vllm._custom_ops import scaled_fp4_quant
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import set_random_seed

if not current_platform.has_device_capability(100):
    pytest.skip(
        reason="Nvfp4 Requires compute capability of 10 or above.",
        allow_module_level=True,
    )

from vllm.model_executor.layers.fusion.gelu_tanh_nvfp4_quant import (  # noqa: E402
    gelu_tanh_and_mul_nvfp4_dynamic,
)

# (M, 2 * d). 43008 is Gemma 4 31B's gate_up width; 2080 pads the scale columns.
SHAPES = [
    (1, 43008),
    (7, 43008),
    (300, 43008),
    (1, 256),
    (5, 96),
    (130, 160),
    (129, 2080),
    (2048, 4096),
]


def _unfused(x: torch.Tensor):
    d = x.shape[-1] // 2
    act = (F.gelu(x[:, :d].float(), approximate="tanh") * x[:, d:].float()).to(x.dtype)
    global_scale = (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX) / act.abs().max().float()
    packed, block_scale = scaled_fp4_quant(act, global_scale)
    return act, global_scale, packed, block_scale


@pytest.mark.parametrize("shape", SHAPES)
@torch.inference_mode()
def test_gelu_tanh_mul_nvfp4_quant_matches_unfused(default_vllm_config, shape):
    set_random_seed(42)
    torch.set_default_device("cuda:0")
    x = torch.randn(shape, dtype=torch.bfloat16) * 3
    act, global_scale, ref_packed, ref_scale = _unfused(x)

    # Outputs holding stale bytes, as under torch.compile buffer reuse.
    packed = torch.full_like(ref_packed, 0xFF)
    block_scale = torch.full_like(ref_scale.view(torch.uint8), 0x7F).view(
        ref_scale.dtype
    )
    torch.ops.vllm.gelu_tanh_and_mul_nvfp4_quant(packed, block_scale, x, global_scale)

    # The same quantization arithmetic; tanh.approx.f32 on SM100+ and fp32
    # rounding can flip ~0.01% of scales at BF16 rounding boundaries.
    scale_match = (block_scale.view(torch.uint8) == ref_scale.view(torch.uint8)).float()
    packed_match = (packed == ref_packed).float()
    assert scale_match.mean().item() > 0.9995, scale_match.mean().item()
    assert packed_match.mean().item() > 0.9995, packed_match.mean().item()

    m, two_d = shape
    deq = dequantize_nvfp4_to_dtype(
        packed, block_scale, global_scale, torch.float32, "cuda:0"
    )
    ref_deq = dequantize_nvfp4_to_dtype(
        ref_packed, ref_scale, global_scale, torch.float32, "cuda:0"
    )
    torch.testing.assert_close(deq, ref_deq, atol=3e-1, rtol=3e-1)

    # Padding rows and scale columns are zeroed.
    k_scales = two_d // 2 // 16
    rows, cols = round_up(m, 128), round_up(k_scales, 4)
    full = (
        block_scale.view(torch.uint8)
        .reshape(rows // 128, cols // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(rows, cols)
    )
    assert not full[m:].any()
    assert not full[:, k_scales:].any()


@torch.inference_mode()
def test_gelu_tanh_mul_nvfp4_quant_bitwise_on_shared_activation(default_vllm_config):
    """Inputs where every fp32 activation is exact in BF16 leave no rounding
    freedom, so the fused bytes must equal scaled_fp4_quant's."""
    set_random_seed(0)
    torch.set_default_device("cuda:0")
    m, d = 64, 1024
    # up = 0 except a few exact values; gate large so gelu(gate) == gate.
    gate = torch.full((m, d), 16.0, dtype=torch.bfloat16)
    up = torch.randint(-8, 9, (m, d)).to(torch.bfloat16) / 4
    x = torch.cat([gate, up], dim=-1)
    act, global_scale, ref_packed, ref_scale = _unfused(x)
    assert torch.equal(act.float(), 16.0 * up.float())
    packed = torch.empty_like(ref_packed)
    block_scale = torch.empty_like(ref_scale)
    torch.ops.vllm.gelu_tanh_and_mul_nvfp4_quant(packed, block_scale, x, global_scale)
    assert torch.equal(packed, ref_packed)
    assert torch.equal(block_scale.view(torch.uint8), ref_scale.view(torch.uint8))


@torch.inference_mode()
def test_gelu_tanh_mul_nvfp4_dynamic_producer(default_vllm_config):
    torch.set_default_device("cuda:0")
    x = torch.randn(3, 5, 256, dtype=torch.bfloat16)
    linear = SimpleNamespace(input_global_scale_inv=torch.tensor([200.0]))
    qa = gelu_tanh_and_mul_nvfp4_dynamic(x, linear)
    assert qa.orig_shape == (3, 5, 128) and qa.orig_dtype == torch.bfloat16
    assert qa.data.shape == (3, 5, 64) and qa.data.dtype == torch.uint8
    assert qa.scale.shape == (128, 8) and qa.scale.dtype == torch.float8_e4m3fn


@torch.inference_mode()
def test_gelu_tanh_mul_nvfp4_quant_cuda_graph(default_vllm_config):
    torch.set_default_device("cuda:0")
    x = torch.randn(32, 43008, dtype=torch.bfloat16)
    linear = SimpleNamespace(input_global_scale_inv=torch.tensor([300.0]))
    eager = gelu_tanh_and_mul_nvfp4_dynamic(x, linear)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = gelu_tanh_and_mul_nvfp4_dynamic(x, linear)
    x.copy_(torch.randn_like(x))
    graph.replay()
    fresh = gelu_tanh_and_mul_nvfp4_dynamic(x, linear)
    assert not torch.equal(eager.data, fresh.data)
    assert torch.equal(captured.data, fresh.data)
    assert torch.equal(captured.scale.view(torch.uint8), fresh.scale.view(torch.uint8))
