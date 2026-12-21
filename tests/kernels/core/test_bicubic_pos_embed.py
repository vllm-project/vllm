# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the fused Triton bicubic-AA positional embedding kernel."""

import pytest
import torch

from vllm.kernels.triton.bicubic_pos_embed import interpolate_bicubic_aa_2d
from vllm.model_executor.layers.interp_pos_embed import InterpolatedPosEmbed
from vllm.model_executor.models.vision import interpolate_cls_abs_pos
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON

DEVICE = current_platform.device_type
HAS_GPU = current_platform.is_cuda_alike() or current_platform.is_xpu()


@pytest.mark.skipif(not (HAS_TRITON and HAS_GPU), reason="GPU + Triton required")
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
    src_2d = torch.randn(num_prefix + src_h * src_w, dim, device=DEVICE, dtype=dtype)
    src_in = src_2d.view(1, src_h, src_w, dim) if num_prefix == 0 else src_2d
    out_shape = (
        (1, num_prefix + tgt_h * tgt_w, dim)
        if num_prefix > 0
        else (1, tgt_h, tgt_w, dim)
    )
    out = torch.empty(out_shape, device=DEVICE, dtype=dtype)
    layer = InterpolatedPosEmbed(num_prefix_tokens=num_prefix)
    with torch.inference_mode():
        interpolate_bicubic_aa_2d(out, src_2d, src_h, src_w, tgt_h, tgt_w, num_prefix)
        expected = layer._interpolate_native(src_in, tgt_h, tgt_w, src_h, src_w)

    if num_prefix > 0:
        assert torch.equal(out[:, :num_prefix], expected[:, :num_prefix])
    tol = {torch.float32: 5e-5, torch.float16: 2e-3, torch.bfloat16: 1e-2}[dtype]
    torch.testing.assert_close(out, expected, atol=tol, rtol=tol)


@pytest.mark.skipif(not (HAS_TRITON and HAS_GPU), reason="GPU + Triton required")
def test_torch_compile_fullgraph() -> None:
    torch.manual_seed(0)
    layer = InterpolatedPosEmbed(num_prefix_tokens=1).to(DEVICE)
    compiled = torch.compile(layer, fullgraph=True, dynamic=True)
    for src_grid, tgt_grid, dim in [(16, 10, 1024), (52, 36, 1792)]:
        pos = torch.randn(
            1, src_grid * src_grid + 1, dim, device=DEVICE, dtype=torch.bfloat16
        )
        with torch.inference_mode():
            out = compiled(pos, tgt_grid)
        torch.testing.assert_close(
            out, interpolate_cls_abs_pos(pos, tgt_grid), atol=1e-2, rtol=1e-2
        )
    assert len(layer._entries) == 0
