# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from vllm import envs
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
from vllm.model_executor.layers.conv import Conv3dLayer

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(), reason="requires CUDA"
)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize(
    ("kernel", "size"), [((1, 4, 4), (1, 9, 13)), ((2, 4, 4), (5, 8, 12))]
)
def test_patch_projection_is_batch_invariant(monkeypatch, bias, kernel, size):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    rng = torch.Generator().manual_seed(43)

    def sample(shape):
        return torch.randn(shape, generator=rng).to(device="cuda", dtype=torch.bfloat16)

    with set_current_vllm_config(VllmConfig()), torch.inference_mode():
        layer = Conv3dLayer(3, 97, kernel, stride=kernel, bias=bias)
        layer = layer.to(device="cuda", dtype=torch.bfloat16)
        layer.weight.copy_(sample(layer.weight.shape))
        if layer.bias is not None:
            layer.bias.copy_(sample(layer.bias.shape))
        x = sample((64, 3, *size))
        with patch(
            "vllm.model_executor.layers.conv.linear_batch_invariant",
            wraps=linear_batch_invariant,
        ) as project:
            expected = layer.forward_native(x[:1])
            project.assert_called_once()
            reference = F.conv3d(
                x[:1].float(),
                layer.weight.float(),
                None if layer.bias is None else layer.bias.float(),
                stride=kernel,
            ).to(expected.dtype)
            torch.testing.assert_close(expected, reference)
            for forward in (layer.forward_native, layer.forward_cuda):
                for batch_size in (1, 10, 64):
                    batch = x[:batch_size].flip(0)
                    actual = forward(batch)
                    torch.testing.assert_close(
                        actual[-1:].view(torch.int16),
                        expected.view(torch.int16),
                        rtol=0,
                        atol=0,
                    )
            assert project.call_count == 7


@pytest.mark.parametrize(
    ("enabled", "overrides"),
    [
        (False, {}),
        (True, {"stride": 1}),
        (True, {"padding": 1}),
        (True, {"dilation": 2}),
        (True, {"groups": 2}),
    ],
)
def test_patch_projection_fallback(monkeypatch, enabled, overrides):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    kwargs = {"stride": 2} | overrides
    with set_current_vllm_config(VllmConfig()), torch.inference_mode():
        layer = Conv3dLayer(2, 4, 2, **kwargs).cuda()
        layer.weight.fill_(0.25)
        layer.bias.zero_()
        x = torch.ones((2, 2, 6, 6, 6), device="cuda")
        expected = [layer.forward_native(x), layer.forward_cuda(x)]
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", str(int(enabled)))
        monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", enabled)
        with patch("vllm.model_executor.layers.conv.linear_batch_invariant") as project:
            for forward, reference in zip(
                (layer.forward_native, layer.forward_cuda), expected, strict=True
            ):
                torch.testing.assert_close(forward(x), reference, rtol=0, atol=0)
            project.assert_not_called()
