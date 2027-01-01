# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm.model_executor.determinism.batch_invariant import init_batch_invariance
from vllm.model_executor.layers.conv import Conv2dLayer, Conv3dLayer
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Requires CUDA, ROCm, or XPU",
)


def _assert_bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> None:
    if a.dtype in (torch.bfloat16, torch.float16):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
    else:
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "in_c,out_c,kernel,stride,padding,dilation,groups,hw,batches,bias",
    [
        pytest.param(
            3, 1152, 14, 14, 0, 1, 1, 14, (1, 2, 16, 64), True, id="patch_packed"
        ),
        pytest.param(
            3, 1024, 16, 16, 0, 1, 1, 33, (1, 2, 8, 16), False, id="patch_odd_tail"
        ),
        pytest.param(
            512, 512, 3, 1, 1, 1, 1, 16, (1, 2, 8, 32), True, id="conv3x3_s1_p1"
        ),
        pytest.param(
            256, 512, 3, 2, 1, 1, 1, 32, (1, 2, 8, 32), True, id="conv3x3_s2_p1"
        ),
        pytest.param(
            64, 64, 3, 1, 2, 2, 1, 16, (1, 2, 8, 32), True, id="conv3x3_dilated"
        ),
        pytest.param(
            32, 64, 3, 1, 1, 1, 4, 16, (1, 2, 8, 32), True, id="conv3x3_grouped"
        ),
        pytest.param(
            32, 32, 3, 1, 1, 1, 32, 16, (1, 2, 8, 32), False, id="conv3x3_depthwise"
        ),
    ],
)
def test_conv2d_batch_invariant(
    default_vllm_config,
    dtype,
    in_c,
    out_c,
    kernel,
    stride,
    padding,
    dilation,
    groups,
    hw,
    batches,
    bias,
):
    """Conv2dLayer must be bitwise batch-invariant across batch sizes and orderings."""
    init_batch_invariance()
    set_random_seed(0)
    device = current_platform.device_type

    layer = Conv2dLayer(
        in_c,
        out_c,
        kernel,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        bias=bias,
        params_dtype=dtype,
    ).to(device)
    torch.nn.init.normal_(layer.weight, std=0.05)
    if layer.bias is not None:
        torch.nn.init.normal_(layer.bias, std=0.05)

    x_full = torch.randn((max(batches), in_c, hw, hw), device=device, dtype=dtype)
    with torch.inference_mode():
        ref_b1 = layer(x_full[:1]).clone()
        for b in batches[1:]:
            out_b = layer(x_full[:b])
            _assert_bitwise_equal(ref_b1[0], out_b[0])
            # Reversed batch ordering must also preserve bitwise equality.
            out_rev = layer(x_full[:b].flip(0))
            _assert_bitwise_equal(ref_b1[0], out_rev[-1])

        # Also check forward_native matches forward_cuda bit-for-bit under BI.
        _assert_bitwise_equal(ref_b1, layer.forward_native(x_full[:1]))

    expected = F.conv2d(
        x_full[:1].float().cpu(),
        layer.weight.float().cpu(),
        layer.bias.float().cpu() if layer.bias is not None else None,
        stride=layer.stride,
        padding=layer.padding,
        dilation=layer.dilation,
        groups=layer.groups,
    )
    atol = rtol = 5e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(ref_b1.float().cpu(), expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "in_c,out_c,kernel,stride,padding,dilation,groups,thw,batches,bias",
    [
        pytest.param(
            3,
            1152,
            (2, 14, 14),
            (2, 14, 14),
            0,
            1,
            1,
            (2, 14, 14),
            (1, 2, 10, 64),
            True,
            id="patch_qwen3_vl",
        ),
        pytest.param(
            3,
            256,
            (2, 14, 14),
            (2, 14, 14),
            0,
            1,
            1,
            (3, 15, 15),
            (1, 2, 10),
            False,
            id="patch_odd_tail",
        ),
        pytest.param(
            64,
            128,
            (3, 3, 3),
            (1, 2, 2),
            (1, 1, 1),
            1,
            1,
            (4, 16, 16),
            (1, 2, 4, 16),
            True,
            id="conv3d_overlapping",
        ),
        pytest.param(
            16,
            32,
            (2, 3, 3),
            (1, 1, 1),
            (0, 2, 2),
            (1, 2, 2),
            2,
            (4, 12, 12),
            (1, 2, 8),
            True,
            id="conv3d_dilated_grouped",
        ),
    ],
)
def test_conv3d_batch_invariant(
    default_vllm_config,
    dtype,
    in_c,
    out_c,
    kernel,
    stride,
    padding,
    dilation,
    groups,
    thw,
    batches,
    bias,
):
    """Conv3dLayer must be bitwise batch-invariant across batch sizes and orderings."""
    init_batch_invariance()
    set_random_seed(0)
    device = current_platform.device_type

    layer = Conv3dLayer(
        in_c,
        out_c,
        kernel,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        bias=bias,
        params_dtype=dtype,
    ).to(device)
    torch.nn.init.normal_(layer.weight, std=0.05)
    if layer.bias is not None:
        torch.nn.init.normal_(layer.bias, std=0.05)

    x_full = torch.randn((max(batches), in_c, *thw), device=device, dtype=dtype)
    with torch.inference_mode():
        ref_b1 = layer(x_full[:1]).clone()
        for b in batches[1:]:
            out_b = layer(x_full[:b])
            _assert_bitwise_equal(ref_b1[0], out_b[0])
            out_rev = layer(x_full[:b].flip(0))
            _assert_bitwise_equal(ref_b1[0], out_rev[-1])

        _assert_bitwise_equal(ref_b1, layer.forward_native(x_full[:1]))

    expected = F.conv3d(
        x_full[:1].float().cpu(),
        layer.weight.float().cpu(),
        layer.bias.float().cpu() if layer.bias is not None else None,
        stride=layer.stride,
        padding=layer.padding,
        dilation=layer.dilation,
        groups=layer.groups,
    )
    atol = rtol = 5e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(ref_b1.float().cpu(), expected, atol=atol, rtol=rtol)


def test_conv_enable_linear_requires_unit_dilation(default_vllm_config):
    """Non-unit dilation must disable the non-overlapping mulmat shortcut."""
    layer2d = Conv2dLayer(4, 8, kernel_size=2, stride=2, dilation=2)
    layer3d = Conv3dLayer(4, 8, kernel_size=2, stride=2, dilation=(1, 2, 2))
    assert not layer2d.enable_linear
    assert not layer3d.enable_linear


def test_conv_batch_invariant_empty_batch_and_disabled(
    default_vllm_config, monkeypatch
):
    """Empty batches and disabled BI mode must remain numerically valid."""
    device = current_platform.device_type
    layer2d = Conv2dLayer(
        64, 64, kernel_size=3, stride=1, padding=1, params_dtype=torch.bfloat16
    ).to(device)
    torch.nn.init.normal_(layer2d.weight, std=0.05)
    torch.nn.init.normal_(layer2d.bias, std=0.05)

    x_empty = torch.empty((0, 64, 16, 16), device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        assert layer2d(x_empty).shape == (0, 64, 16, 16)

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    x = torch.randn((2, 64, 16, 16), device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        out = layer2d(x)
        expected_conv = F.conv2d(x, layer2d.weight, layer2d.bias, stride=1, padding=1)
    _assert_bitwise_equal(out, expected_conv)
    expected_cpu = F.conv2d(
        x.float().cpu(),
        layer2d.weight.float().cpu(),
        layer2d.bias.float().cpu(),
        stride=1,
        padding=1,
    )
    torch.testing.assert_close(out.float().cpu(), expected_cpu, atol=5e-2, rtol=5e-2)
