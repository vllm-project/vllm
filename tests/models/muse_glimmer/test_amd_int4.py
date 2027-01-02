# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the shared fractional_q4 loader through the ROCm linear method."""

import pytest
import torch
from transformers import PreTrainedConfig

from tests.kernels.quantization.fractional_q4.utils import requires_rdna
from vllm.platforms import current_platform

if not current_platform.is_rocm() or not torch.cuda.is_available():
    pytest.skip("requires ROCm", allow_module_level=True)

from vllm.model_executor.layers.linear import QKVParallelLinear, ReplicatedLinear
from vllm.model_executor.layers.quantization import get_quantization_config


def _config(**kwargs):
    return get_quantization_config("fractional_q4").from_config(kwargs)


def _linear(config, k, n=40):
    return ReplicatedLinear(
        k,
        n,
        bias=True,
        params_dtype=torch.bfloat16,
        quant_config=config,
        disable_tp=True,
        return_bias=False,
    )


@pytest.mark.parametrize(
    "bits,draft,expected",
    [(None, False, 8), (None, True, 16), (8, True, 8), (16, False, 16)],
)
@pytest.mark.parametrize("k", [512, 4096])
def test_fractional_q4_linear(bits, draft, expected, k):
    config = _config(activation_bits=bits)
    arch = "DFlash2Qwen3ForCausalLM" if draft else "MuseGlimmerForCausalLM"
    config.maybe_update_config("test", PreTrainedConfig(architectures=[arch]))
    with torch.device("cuda"):
        layer = _linear(config, k)
    gen = torch.Generator().manual_seed(17)
    x = torch.randn(3, 2, k * 2, generator=gen).bfloat16()[..., ::2]
    x[0, 0].zero_()
    x[1, 0, 0] = 100
    for _ in range(2):
        packed = torch.randint(256, (40, k // 2), dtype=torch.uint8, generator=gen)
        scale = (torch.rand(40, k // 256, generator=gen) / 32).half()
        offset = (-torch.rand(40, k // 256, generator=gen) * 15).half()
        bias = torch.randn(40, generator=gen).bfloat16()
        for param, tensor in (
            (layer.weight_packed, packed),
            (layer.weight_scale, scale),
            (layer.weight_offset, offset),
            (layer.bias, bias),
        ):
            param.weight_loader(param, tensor)
        layer.quant_method.process_weights_after_loading(layer)
        q = torch.stack((packed % 16, packed // 16), -1).flatten(1)
        w = (
            q + offset.double().repeat_interleave(256, 1)
        ) * scale.double().repeat_interleave(256, 1)
        a = x.double()
        if expected == 8:
            peak = (
                (a.abs().amax(-1, keepdim=True) / 127).clamp_min(2**-24).half().double()
            )
            a = (a / peak).round().clamp(-127, 127) * peak
        else:
            w = w.float().bfloat16().double()
        ref = (a @ w.T).bfloat16() + bias
        actual = layer(x.cuda())
        torch.testing.assert_close(actual.cpu(), ref, rtol=0.008, atol=0.001)
        torch.testing.assert_close(layer(x[0, :0].cuda()).cpu(), ref[0, :0])


@pytest.mark.parametrize("n", [40, pytest.param(4096, marks=requires_rdna)])
@pytest.mark.parametrize("k,m", [(4096, 1), (6656, 16), (19968, 128), (6656, 513)])
def test_fractional_q4_kernel_and_fallback(k, m, n):
    """Exact integer fixture for the packed and reference paths, including tails."""
    with torch.device("cuda"):
        layer = _linear(_config(), k, n)
        x = torch.zeros((m, k), dtype=torch.bfloat16)
        x[:, 0] = 127
        x[:, -1] = -3
        layer.weight_packed.fill_(0xA2)
        layer.weight_scale.fill_(0.5)
        layer.weight_offset.fill_(-1.5)
        layer.bias.zero_()
    layer.quant_method.process_weights_after_loading(layer)
    actual = layer(x)
    # Low nibble of the first byte, high nibble of the last byte.
    expected = (127 * (2 - 1.5) - 3 * (10 - 1.5)) * 0.5
    torch.testing.assert_close(
        actual, torch.full_like(actual, expected), rtol=0, atol=0
    )


def test_fractional_q4_fused_qkv():
    layer = QKVParallelLinear(
        512,
        64,
        4,
        1,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=_config(),
        disable_tp=True,
        return_bias=False,
    ).cuda()
    for code, (shard, n) in enumerate(zip("qkv", (256, 64, 64), strict=True), 1):
        for param, cols, value in (
            (layer.weight_packed, 256, code * 17),
            (layer.weight_scale, 2, 0.5),
            (layer.weight_offset, 2, -0.5),
        ):
            param.weight_loader(param, param.new_full((n, cols), value), shard)
    layer.quant_method.process_weights_after_loading(layer)
    x = layer.weight_scale.new_zeros((1, 512), dtype=torch.bfloat16)
    x[0, 0] = 127
    q, k, v = layer(x).split([256, 64, 64], dim=-1)
    for code, out in enumerate((q, k, v), 1):
        expected = torch.full_like(out, 127 * 0.5 * (code - 0.5))
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_fractional_q4_draft_conv_stays_unquantized(dist_init):
    layer = ReplicatedLinear(
        512,
        32,
        bias=False,
        params_dtype=torch.bfloat16,
        quant_config=_config(activation_bits=16),
        prefix="layers.0.attention_conv.kernel_projection",
        disable_tp=True,
    ).cuda()
    layer.weight.fill_(0.5)
    x = layer.weight.new_zeros((1, 512))
    x[0, 0] = 127
    x[0, 1] = 0.375
    actual, _ = layer(x)
    expected = torch.full_like(actual, (127.0 + 0.375) * 0.5)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@requires_rdna
@pytest.mark.parametrize("bits", [8, 16])
def test_fractional_q4_graph_reload(bits):
    """Exercise packed parameters twice and change inputs after capture."""
    with torch.device("cuda"):
        layer = _linear(_config(activation_bits=bits), 4096, 6656)
        x = torch.zeros((1, 4096), dtype=torch.bfloat16)
        layer.bias.zero_()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for code in (1, 3):
            layer.weight_packed.fill_(code * 17)
            layer.weight_scale.fill_(0.5)
            layer.weight_offset.fill_(-0.5)
            layer.quant_method.process_weights_after_loading(layer)
            x.zero_()
            layer(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = layer(x)
            x[0, 0] = 127
            graph.replay()
            expected = torch.full_like(out, 127 * 0.5 * (code - 0.5))
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(stream)
