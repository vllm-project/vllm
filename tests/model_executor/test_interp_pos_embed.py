# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for InterpolatedPosEmbed default and opt-in paths."""

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.interp_pos_embed import InterpolatedPosEmbed


def _expected_default_native(
    weight: torch.Tensor,
    tgt_h: int,
    tgt_w: int,
    *,
    mode: str,
    antialias: bool,
    align_corners: bool | None,
    num_prefix_tokens: int,
) -> torch.Tensor:
    dim = weight.size(-1)
    if weight.ndim == 4:
        src_h, src_w = weight.shape[1], weight.shape[2]
        grid = weight
    else:
        src_h = src_w = int((weight.size(-2) - num_prefix_tokens) ** 0.5)
        grid = weight.squeeze(0)[num_prefix_tokens:].view(1, src_h, src_w, dim)
    new_pos = (
        F.interpolate(
            grid.permute(0, 3, 1, 2).contiguous().to(torch.float32),
            size=(tgt_h, tgt_w),
            mode=mode,
            align_corners=align_corners,
            antialias=antialias,
        )
        .to(weight.dtype)
        .permute(0, 2, 3, 1)
    )
    if weight.ndim == 4:
        return new_pos.contiguous()
    new_pos = new_pos.reshape(tgt_h * tgt_w, dim)
    if num_prefix_tokens > 0:
        prefix = weight.squeeze(0)[:num_prefix_tokens]
        new_pos = torch.cat([prefix, new_pos], dim=0)
    return new_pos.unsqueeze(0).contiguous()


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize("weight_ndim", [2, 4])
@pytest.mark.parametrize("max_bytes", [0, 2048])
def test_default_path_preserves_layout_and_no_grad_on_uncached_fallback(
    device: str,
    weight_ndim: int,
    max_bytes: int,
):
    """Regression test for R1: default preserve_input_dtype=False must keep
    contiguous output, expected stride, and requires_grad=False on fallback."""
    torch.manual_seed(0)
    num_prefix = 1 if weight_ndim == 2 else 0
    if weight_ndim == 4:
        weight = torch.randn(
            1, 4, 4, 32, device=device, dtype=torch.float32, requires_grad=True
        )
    else:
        weight = torch.randn(
            16 + num_prefix, 32, device=device, dtype=torch.float32, requires_grad=True
        )

    # Use bilinear (non-Triton on both CPU and CUDA) to exercise the native fallback.
    layer = InterpolatedPosEmbed(
        mode="bilinear",
        antialias=False,
        align_corners=False,
        num_prefix_tokens=num_prefix,
        max_bytes=max_bytes,
    ).to(device)
    assert layer.preserve_input_dtype is False

    # When max_bytes > 0, populate the cache first so (6, 6) overflows.
    if max_bytes > 0:
        with torch.no_grad():
            _ = layer(weight, (4, 4) if weight_ndim == 4 else (5, 5))

    # Call OUTSIDE no_grad/inference_mode with requires_grad=True input.
    out = layer(weight, (6, 6))
    with torch.no_grad():
        expected = _expected_default_native(
            weight,
            6,
            6,
            mode="bilinear",
            antialias=False,
            align_corners=False,
            num_prefix_tokens=num_prefix,
        )

    assert out.shape == expected.shape
    assert out.dtype == weight.dtype
    assert out.device == weight.device
    assert out.is_contiguous()
    assert out.stride() == expected.stride()
    assert out.requires_grad is False
    assert out.grad_fn is None
    assert torch.equal(out, expected)


def test_default_cpu_bicubic_4d_requires_grad_matches_baseline_contract():
    """Exact reproduction of the 4D CPU bicubic max_bytes=0 requires_grad=True case."""
    torch.manual_seed(0)
    weight = torch.randn(1, 4, 4, 32, dtype=torch.float32, requires_grad=True)
    layer = InterpolatedPosEmbed(max_bytes=0)

    out = layer(weight, 6)
    with torch.no_grad():
        expected = _expected_default_native(
            weight,
            6,
            6,
            mode="bicubic",
            antialias=True,
            align_corners=False,
            num_prefix_tokens=0,
        )

    assert out.shape == (1, 6, 6, 32)
    assert out.stride() == (1152, 192, 32, 1)
    assert out.is_contiguous()
    assert out.requires_grad is False
    assert out.grad_fn is None
    assert torch.equal(out, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_preserve_input_dtype_opt_in_contract(dtype: torch.dtype, device: str):
    """Verify preserve_input_dtype=True preserves native dtype/layout, caches hits,
    avoids autograd graph on requires_grad=True input, and refreshes on reload."""
    torch.manual_seed(0)
    weight = torch.randn(16, 32, device=device, dtype=dtype, requires_grad=True)
    layer = InterpolatedPosEmbed(
        mode="bilinear",
        antialias=False,
        align_corners=False,
        num_prefix_tokens=0,
        max_bytes=5120,
        preserve_input_dtype=True,
    ).to(device)

    def native_ref(w: torch.Tensor, h: int, w_: int) -> torch.Tensor:
        with torch.no_grad():
            g = w.reshape(1, 4, 4, 32).permute(0, 3, 1, 2)
            return (
                F.interpolate(g, size=(h, w_), mode="bilinear", align_corners=False)
                .permute(0, 2, 3, 1)
                .reshape(1, h * w_, 32)
            )

    # Cold hit + warm hit + overflow (with requires_grad=True input)
    hit1 = layer(weight, (6, 6))
    with torch.inference_mode():
        hit2 = layer(weight, (6, 6))
    overflow = layer(weight, (8, 8))

    assert hit1 is hit2
    assert hit1.requires_grad is False and hit1.grad_fn is None
    assert overflow.requires_grad is False and overflow.grad_fn is None
    assert torch.equal(hit1, native_ref(weight, 6, 6))
    assert torch.equal(overflow, native_ref(weight, 8, 8))

    # In-place weight update + refresh preserves cached slot pointer
    ptr = hit1.data_ptr()
    with torch.no_grad():
        weight.mul_(1.5).add_(0.25)
    layer.refresh(weight)
    with torch.no_grad():
        hit3 = layer(weight, (6, 6))
    assert hit3.data_ptr() == ptr
    assert torch.equal(hit3, native_ref(weight, 6, 6))
