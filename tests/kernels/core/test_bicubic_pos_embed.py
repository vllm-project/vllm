# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the fused Triton bicubic-AA positional embedding kernel."""

import pytest
import torch

from vllm.kernels.triton.bicubic_pos_embed import triton_interpolate_abs_pos
from vllm.model_executor.models.deepencoder import ImageEncoderViT
from vllm.model_executor.models.vision import (
    InterpolatedPosEmbedCache,
    interpolate_cls_abs_pos,
)
from vllm.triton_utils import HAS_TRITON


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="CUDA + Triton required",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("src_grid", "tgt_grid", "dim", "input_2d"),
    [
        (16, 8, 1024, False),
        (16, 10, 1024, True),
        (16, 20, 1024, False),
        (16, 16, 1024, False),
        (52, 36, 1792, True),
        (52, 64, 1792, False),
        (64, 8, 768, False),
        (16, 1, 256, False),
        (1, 4, 256, False),
        (16, 10, 777, False),
    ],
)
def test_interpolate_cls_abs_pos_matches_native(
    src_grid: int,
    tgt_grid: int,
    dim: int,
    input_2d: bool,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    shape = (
        (src_grid * src_grid + 1, dim)
        if input_2d
        else (1, src_grid * src_grid + 1, dim)
    )
    abs_pos = torch.randn(shape, device="cuda", dtype=dtype)

    with torch.inference_mode():
        actual = triton_interpolate_abs_pos(abs_pos, tgt_grid)
        expected = interpolate_cls_abs_pos(abs_pos, tgt_grid)

    assert actual is not None
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(actual[:, :1], expected[:, :1])
    atol = {torch.float32: 5e-5, torch.float16: 2e-3, torch.bfloat16: 1e-2}[dtype]
    rtol = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1e-2}[dtype]
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="CUDA + Triton required",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("src_grid", "tgt_grid", "dim"),
    [
        (64, 40, 768),
        (64, 48, 768),
        (64, 80, 768),
        (64, 64, 768),
        (16, 10, 333),
    ],
)
def test_interpolate_2d_abs_pos_matches_native(
    src_grid: int,
    tgt_grid: int,
    dim: int,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    abs_pos = torch.randn(1, src_grid, src_grid, dim, device="cuda", dtype=dtype)

    with torch.inference_mode():
        actual = triton_interpolate_abs_pos(abs_pos, tgt_grid)
        expected = ImageEncoderViT._interpolate_abs_pos(abs_pos, tgt_grid)

    assert actual is not None
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    atol = {torch.float32: 5e-5, torch.bfloat16: 1e-2}[dtype]
    rtol = {torch.float32: 1e-5, torch.bfloat16: 1e-2}[dtype]
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="CUDA + Triton required",
)
def test_offset_view_and_non_contiguous_inputs() -> None:
    torch.manual_seed(0)
    # Offset slice with odd row/channel count to exercise unaligned pointers.
    backing = torch.randn(1, 270, 515, device="cuda", dtype=torch.bfloat16)
    offset_view = backing[:, 3 : 3 + 16 * 16 + 1, 2:513]
    assert not offset_view.is_contiguous()

    with torch.inference_mode():
        actual = triton_interpolate_abs_pos(offset_view, 10)
        expected = interpolate_cls_abs_pos(offset_view, 10)
    assert actual is not None
    assert torch.equal(actual[:, :1], expected[:, :1])
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)

    # Non-contiguous last dim via transpose.
    transposed = torch.randn(512, 257, device="cuda", dtype=torch.bfloat16).t()
    assert transposed.stride(-1) != 1
    with torch.inference_mode():
        actual_t = triton_interpolate_abs_pos(transposed, 10)
        expected_t = interpolate_cls_abs_pos(transposed, 10)
    assert actual_t is not None
    assert torch.equal(actual_t[:, :1], expected_t[:, :1])
    torch.testing.assert_close(actual_t, expected_t, atol=1e-2, rtol=1e-2)


@pytest.mark.usefixtures("default_vllm_config")
def test_cpu_and_autograd_fallback() -> None:
    torch.manual_seed(0)
    cpu_pos = torch.randn(1, 16 * 16 + 1, 64, dtype=torch.float32)
    assert triton_interpolate_abs_pos(cpu_pos, 10) is None

    cache = InterpolatedPosEmbedCache(enforce_enable=True)
    out_cpu = cache(cpu_pos, 10, interpolate_cls_abs_pos)
    ref_cpu = interpolate_cls_abs_pos(cpu_pos, 10)
    assert torch.equal(out_cpu, ref_cpu)

    if torch.cuda.is_available():
        gpu_pos = cpu_pos.cuda().requires_grad_(True)
        gpu_ref = cpu_pos.cuda().requires_grad_(True)
        assert triton_interpolate_abs_pos(gpu_pos, 10) is None
        cache_gpu = InterpolatedPosEmbedCache(enforce_enable=True).cuda()
        out_grad = cache_gpu(gpu_pos, 10, interpolate_cls_abs_pos)
        ref_grad = interpolate_cls_abs_pos(gpu_ref, 10)
        out_grad.sum().backward()
        ref_grad.sum().backward()
        assert gpu_pos.grad is not None and gpu_ref.grad is not None
        torch.testing.assert_close(gpu_pos.grad, gpu_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="CUDA + Triton required",
)
def test_torch_compile_fullgraph() -> None:
    torch.manual_seed(0)
    compiled_cls = torch.compile(
        triton_interpolate_abs_pos, fullgraph=True, dynamic=True
    )
    for src_grid, tgt_grid, dim in [
        (16, 10, 1024),
        (52, 36, 1792),
        (16, 8, 777),
    ]:
        cls_pos = torch.randn(
            1, src_grid * src_grid + 1, dim, device="cuda", dtype=torch.bfloat16
        )
        with torch.inference_mode():
            out_cls = compiled_cls(cls_pos, tgt_grid)
            ref_cls = interpolate_cls_abs_pos(cls_pos, tgt_grid)
        assert out_cls is not None
        assert torch.equal(out_cls[:, :1], ref_cls[:, :1])
        torch.testing.assert_close(out_cls, ref_cls, atol=1e-2, rtol=1e-2)

    compiled_2d = torch.compile(
        triton_interpolate_abs_pos, fullgraph=True, dynamic=True
    )
    for src_grid, tgt_grid, dim in [(32, 20, 768), (64, 40, 768)]:
        sam_pos = torch.randn(
            1, src_grid, src_grid, dim, device="cuda", dtype=torch.bfloat16
        )
        with torch.inference_mode():
            out_2d = compiled_2d(sam_pos, tgt_grid)
            ref_2d = ImageEncoderViT._interpolate_abs_pos(sam_pos, tgt_grid)
        assert out_2d is not None
        torch.testing.assert_close(out_2d, ref_2d, atol=1e-2, rtol=1e-2)
