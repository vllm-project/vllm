# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import pytest
import torch

from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv_impl
from vllm.platforms import current_platform

requires_triton_kernel = pytest.mark.skipif(
    not current_platform.is_cuda_alike() and os.environ.get("TRITON_INTERPRET") != "1",
    reason="the grouped-conv Triton kernel needs a GPU or TRITON_INTERPRET=1",
)


def _grouped_conv_reference(hidden, delta, base, block_size, num_groups, group_size):
    taps = base.shape[0]
    blocks = hidden.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    position = torch.arange(hidden.shape[0]) % block_size
    for tap in range(1, taps):
        shifted = torch.nn.functional.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        output = output + coefficients[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    return output.flatten(-2)


def _channel_strided(tensor, dim):
    """A view with the same values and shape, but stride 2 along ``dim``."""
    shape = list(tensor.shape)
    shape[dim] *= 2
    storage = torch.randn(shape)
    index = tuple(slice(None, None, 2) if i == dim else slice(None) for i in range(tensor.dim()))
    view = storage[index]
    view.copy_(tensor)
    assert torch.equal(view, tensor)
    assert view.stride(dim) == 2
    return view


@requires_triton_kernel
@pytest.mark.parametrize("strided", ["x", "base", "delta", "all"])
def test_grouped_conv_strided_views(strided: str):
    torch.manual_seed(0)
    rows, channels, taps, group_size, block_size = 16, 32, 3, 4, 8
    num_groups = channels // group_size
    x = torch.randn(rows, channels)
    delta = torch.randn(rows, taps, num_groups)
    base = torch.randn(taps, channels)
    expected = _grouped_conv_reference(
        x, delta, base, block_size, num_groups, group_size
    )

    if strided in ("x", "all"):
        x = _channel_strided(x, 1)
    if strided in ("base", "all"):
        base = _channel_strided(base, 1)
    if strided in ("delta", "all"):
        delta = _channel_strided(delta, 2)

    output = dflash2_grouped_conv_impl(x, delta, base, block_size, group_size)

    torch.testing.assert_close(output, expected)
    assert output.is_contiguous()


@requires_triton_kernel
def test_grouped_conv_empty_rows_stays_contiguous():
    x = torch.empty(0, 32)
    output = dflash2_grouped_conv_impl(
        x, torch.empty(0, 3, 8), torch.empty(3, 32), 8, 4
    )
    assert output.shape == (0, 32)
    assert output.is_contiguous()
