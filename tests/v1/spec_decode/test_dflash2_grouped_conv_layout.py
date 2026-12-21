# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side layout contract tests for the DFlash2 grouped convolution."""

import pytest
import torch

import vllm.model_executor.models.qwen3_dflash2 as dflash2
from vllm.platforms import current_platform


class _RecordingKernel:
    def __init__(self) -> None:
        self.launches: list[tuple] = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return launch


def _inputs(rows: int, channels: int, taps: int, num_groups: int):
    torch.manual_seed(0)
    x = torch.randn(rows, channels)
    delta = torch.randn(rows, taps, num_groups)
    base = torch.randn(taps, channels)
    return x, delta, base


def _column_major(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.transpose(-1, -2).contiguous().transpose(-1, -2)


@pytest.mark.parametrize("layout", ["x", "base", "delta", "all"])
def test_dflash2_grouped_conv_materializes_non_contiguous_inputs(
    monkeypatch: pytest.MonkeyPatch, layout: str
):
    rows, channels, taps, num_groups, group_size, block_size = 16, 64, 3, 8, 8, 8
    x, delta, base = _inputs(rows, channels, taps, num_groups)
    if layout in ("x", "all"):
        x = _column_major(x)
    if layout in ("base", "all"):
        base = _column_major(base)
    if layout in ("delta", "all"):
        delta = delta.permute(1, 2, 0).contiguous().permute(2, 0, 1)

    kernel = _RecordingKernel()
    monkeypatch.setattr(dflash2, "_dflash2_grouped_conv_kernel", kernel)
    out = dflash2.dflash2_grouped_conv_impl(
        x, delta, base, block_size, group_size
    )

    assert len(kernel.launches) == 1
    _, args, kwargs = kernel.launches[0]
    kernel_x, kernel_delta, kernel_base, kernel_out = args[:4]
    for name, tensor in (
        ("x", kernel_x),
        ("delta", kernel_delta),
        ("base", kernel_base),
        ("output", kernel_out),
        ("result", out),
    ):
        assert tensor.is_contiguous(), f"{name} must be contiguous for the kernel"
    assert kwargs["NUM_CHANNELS"] == channels
    assert torch.equal(kernel_x, x)
    assert torch.equal(kernel_delta, delta)
    assert torch.equal(kernel_base, base)
    assert args[4:] == (
        kernel_x.stride(0),
        kernel_delta.stride(0),
        kernel_delta.stride(1),
        kernel_base.stride(0),
        kernel_out.stride(0),
    )


def test_dflash2_grouped_conv_empty_rows(monkeypatch: pytest.MonkeyPatch):
    kernel = _RecordingKernel()
    monkeypatch.setattr(dflash2, "_dflash2_grouped_conv_kernel", kernel)
    x = torch.empty(0, 64)
    delta = torch.empty(0, 3, 8)
    base = torch.empty(3, 64)

    out = dflash2.dflash2_grouped_conv_impl(x, delta, base, 8, 8)

    assert out.shape == (0, 64)
    assert kernel.launches == []


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
def test_dflash2_grouped_conv_accepts_transposed_views_on_cuda():
    rows, channels, taps, num_groups, group_size, block_size = 16, 64, 3, 8, 8, 8
    x, delta, base = _inputs(rows, channels, taps, num_groups)
    x = x.cuda()
    delta = delta.cuda()
    base = base.cuda()

    expected = dflash2._grouped_conv(
        x, delta, base, block_size, num_groups, group_size, taps
    )
    actual = dflash2._grouped_conv(
        _column_major(x),
        delta.permute(1, 2, 0).contiguous().permute(2, 0, 1),
        _column_major(base),
        block_size,
        num_groups,
        group_size,
        taps,
    )

    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected)
