# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1151 FlyDSL MXFP4 integration with the vLLM linear selector."""

import pytest
import torch

from vllm.model_executor.kernels import linear
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_quark


@pytest.mark.parametrize("activation", [None, kMxfp4Dynamic])
def test_gfx1151_mxfp4_linear(monkeypatch, activation):
    if not current_platform.is_rocm() or not has_quark():
        pytest.skip("requires ROCm and Quark for the emulation reference")
    from vllm.platforms.rocm import on_gfx1151

    if not on_gfx1151():
        pytest.skip("requires gfx1151")
    flydsl = pytest.importorskip("aiter.ops.flydsl")
    if not hasattr(getattr(flydsl, "PreparedMXFP4Weight", None), "from_packed"):
        pytest.skip("requires AITER FlyDSL MXFP4 W4A16")

    monkeypatch.setattr(linear, "_get_linear_backend", lambda **kw: "aiter")
    kernel = linear.init_mxfp4_linear_kernel(activation)
    assert isinstance(kernel, linear.AiterW4A16MxFp4LinearKernel)
    reference = linear.EmulationMxfp4LinearKernel(kernel.config)
    layer = torch.nn.Module()
    n, k = 128, 256
    layer.weight = torch.nn.Parameter(
        torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cuda"), False
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.full((n, k // 32), 121, dtype=torch.uint8, device="cuda"), False
    )
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda")
    inputs = [
        torch.randn((1, m, k), dtype=torch.bfloat16, device="cuda")
        for m in (1, 64, 256)
    ]
    expected = [reference.apply_weights(layer, x, bias) for x in inputs]
    kernel.process_weights_after_loading(layer)
    compiled = torch.compile(
        kernel.apply_weights, backend="eager", fullgraph=True, dynamic=True
    )
    for x, ref in zip(inputs, expected):
        torch.testing.assert_close(
            compiled(layer, x, bias), ref, atol=0.03125, rtol=0.016
        )
