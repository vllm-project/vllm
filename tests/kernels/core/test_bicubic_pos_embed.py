# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the fused Triton bicubic-AA positional embedding kernel."""

import pytest
import torch

from vllm.kernels.triton.bicubic_pos_embed import interpolate_bicubic_aa_2d
from vllm.model_executor.layers.interp_pos_embed import InterpolatedPosEmbed
from vllm.model_executor.models.vision import interpolate_cls_abs_pos
from vllm.triton_utils import HAS_TRITON


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()), reason="CUDA + Triton required"
)
@pytest.mark.parametrize(
    ("src_h", "src_w", "tgt_h", "tgt_w", "dim", "num_prefix", "dtype"),
    [
        (16, 16, 10, 10, 1024, 1, torch.bfloat16),
        (16, 16, 20, 20, 1024, 1, torch.float16),
        (52, 52, 36, 36, 1792, 1, torch.bfloat16),
        (64, 64, 40, 40, 768, 0, torch.bfloat16),
        (16, 24, 10, 15, 333, 2, torch.float32),
    ],
)
def test_bicubic_aa_matches_native(
    src_h: int,
    src_w: int,
    tgt_h: int,
    tgt_w: int,
    dim: int,
    num_prefix: int,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    src_2d = torch.randn(num_prefix + src_h * src_w, dim, device="cuda", dtype=dtype)
    src_in = src_2d.view(1, src_h, src_w, dim) if num_prefix == 0 else src_2d
    out_shape = (
        (1, num_prefix + tgt_h * tgt_w, dim)
        if num_prefix > 0
        else (1, tgt_h, tgt_w, dim)
    )
    out = torch.empty(out_shape, device="cuda", dtype=dtype)
    layer = InterpolatedPosEmbed(num_prefix_tokens=num_prefix)
    with torch.inference_mode():
        interpolate_bicubic_aa_2d(out, src_2d, src_h, src_w, tgt_h, tgt_w, num_prefix)
        expected = layer._interpolate_native(src_in, tgt_h, tgt_w, src_h, src_w)

    if num_prefix > 0:
        assert torch.equal(out[:, :num_prefix], expected[:, :num_prefix])
    tol = {torch.float32: 5e-5, torch.float16: 2e-3, torch.bfloat16: 1e-2}[dtype]
    torch.testing.assert_close(out, expected, atol=tol, rtol=tol)


# CPU takes the native interpolation path, so the cache tests run on every runner.
_DEVICES = pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not (HAS_TRITON and torch.cuda.is_available()),
                reason="CUDA + Triton required",
            ),
        ),
    ],
)


@_DEVICES
def test_cache_accepts_inference_tensor_weight(device: str) -> None:
    # Parameters are inference tensors when the model is built under
    # torch.inference_mode (e.g. an engine core forked from such a context).
    torch.manual_seed(0)
    layer = InterpolatedPosEmbed(num_prefix_tokens=1).to(device)
    with torch.inference_mode():
        pos = torch.randn(1, 16 * 16 + 1, 64, device=device, dtype=torch.bfloat16)
        first = layer(pos, 10)
        second = layer(pos, 10)
        expected = interpolate_cls_abs_pos(pos, 10)
    assert second.data_ptr() == first.data_ptr()
    torch.testing.assert_close(second, expected, atol=1e-2, rtol=1e-2)


@_DEVICES
def test_refresh_sees_in_place_update_of_inference_weight(device: str) -> None:
    torch.manual_seed(0)
    layer = InterpolatedPosEmbed(num_prefix_tokens=1).to(device)
    with torch.inference_mode():
        pos = torch.randn(1, 16 * 16 + 1, 64, device=device, dtype=torch.bfloat16)
        layer(pos, 10)
        pos.mul_(2)
        layer.refresh(pos)
        out = layer(pos, 10)
        expected = interpolate_cls_abs_pos(pos, 10)
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)


@_DEVICES
def test_in_place_update_of_normal_weight_invalidates_cache(device: str) -> None:
    torch.manual_seed(0)
    layer = InterpolatedPosEmbed(num_prefix_tokens=1).to(device)
    pos = torch.randn(1, 16 * 16 + 1, 64, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        layer(pos, 10)
        pos.mul_(2)
        out = layer(pos, 10)
        expected = interpolate_cls_abs_pos(pos, 10)
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
