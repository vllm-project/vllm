# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the fused Triton bicubic-AA positional embedding kernel."""

import pytest
import torch
import torch.nn.functional as F

from vllm.kernels.triton.bicubic_pos_embed import interpolate_bicubic_aa_2d
from vllm.model_executor.layers.interp_pos_embed import InterpolatedPosEmbed
from vllm.model_executor.models.deepencoder import ImageEncoderViT
from vllm.model_executor.models.vision import interpolate_cls_abs_pos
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
    actual = torch.empty(1, tgt_grid * tgt_grid + 1, dim, device="cuda", dtype=dtype)

    with torch.inference_mode():
        interpolate_bicubic_aa_2d(
            actual, abs_pos.squeeze(0), src_grid, src_grid, tgt_grid, tgt_grid, 1
        )
        expected = interpolate_cls_abs_pos(abs_pos, tgt_grid)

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
    actual = torch.empty(1, tgt_grid, tgt_grid, dim, device="cuda", dtype=dtype)

    with torch.inference_mode():
        interpolate_bicubic_aa_2d(
            actual,
            abs_pos.reshape(src_grid * src_grid, dim),
            src_grid,
            src_grid,
            tgt_grid,
            tgt_grid,
            0,
        )
        expected = ImageEncoderViT._interpolate_abs_pos(abs_pos, tgt_grid)

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    atol = {torch.float32: 5e-5, torch.bfloat16: 1e-2}[dtype]
    rtol = {torch.float32: 1e-5, torch.bfloat16: 1e-2}[dtype]
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="CUDA + Triton required",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("src_h", "src_w", "tgt_h", "tgt_w", "num_prefix"),
    [
        (16, 24, 10, 15, 0),
        (16, 24, 10, 15, 2),
        (24, 12, 8, 20, 3),
    ],
)
def test_rectangular_and_multi_prefix(
    src_h: int,
    src_w: int,
    tgt_h: int,
    tgt_w: int,
    num_prefix: int,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    dim = 333
    src = torch.randn(1, num_prefix + src_h * src_w, dim, device="cuda", dtype=dtype)
    actual = torch.empty(1, num_prefix + tgt_h * tgt_w, dim, device="cuda", dtype=dtype)

    with torch.inference_mode():
        interpolate_bicubic_aa_2d(
            actual, src.squeeze(0), src_h, src_w, tgt_h, tgt_w, num_prefix
        )
        ref_patches = (
            F.interpolate(
                src[0, num_prefix:]
                .view(1, src_h, src_w, dim)
                .permute(0, 3, 1, 2)
                .float(),
                size=(tgt_h, tgt_w),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            .to(dtype)
            .permute(0, 2, 3, 1)
            .reshape(tgt_h * tgt_w, dim)
        )
        expected = (
            torch.cat([src[0, :num_prefix], ref_patches], dim=0).unsqueeze(0)
            if num_prefix > 0
            else ref_patches.unsqueeze(0)
        )

    if num_prefix > 0:
        assert torch.equal(actual[:, :num_prefix], expected[:, :num_prefix])
    atol = {torch.float32: 5e-5, torch.bfloat16: 1e-2}[dtype]
    rtol = {torch.float32: 1e-5, torch.bfloat16: 1e-2}[dtype]
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="CUDA + Triton required",
)
def test_offset_view_and_non_contiguous_inputs() -> None:
    torch.manual_seed(0)
    # Offset slice with odd row/channel count and 2 prefix rows (row stride != dim).
    backing = torch.randn(1, 270, 515, device="cuda", dtype=torch.bfloat16)
    offset_view = backing[:, 3 : 3 + 16 * 16 + 2, 2:513]
    assert not offset_view.is_contiguous()

    actual = torch.empty(1, 102, 511, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        interpolate_bicubic_aa_2d(actual, offset_view.squeeze(0), 16, 16, 10, 10, 2)
        ref_patches = (
            F.interpolate(
                offset_view[0, 2:]
                .view(1, 16, 16, 511)
                .permute(0, 3, 1, 2)
                .contiguous()
                .float(),
                size=(10, 10),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            .to(torch.bfloat16)
            .permute(0, 2, 3, 1)
            .reshape(100, 511)
        )
        expected = torch.cat([offset_view[0, :2], ref_patches], dim=0).unsqueeze(0)
    assert torch.equal(actual[:, :2], expected[:, :2])
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)

    # Non-contiguous last dim via transpose.
    transposed = torch.randn(512, 257, device="cuda", dtype=torch.bfloat16).t()
    assert transposed.stride(-1) != 1
    actual_t = torch.empty(1, 101, 512, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        interpolate_bicubic_aa_2d(actual_t, transposed, 16, 16, 10, 10, 1)
        expected_t = interpolate_cls_abs_pos(transposed, 10)
    assert torch.equal(actual_t[:, :1], expected_t[:, :1])
    torch.testing.assert_close(actual_t, expected_t, atol=1e-2, rtol=1e-2)


def test_cpu_fallback() -> None:
    torch.manual_seed(0)
    cpu_pos = torch.randn(1, 16 * 16 + 1, 64, dtype=torch.float32)

    layer = InterpolatedPosEmbed(num_prefix_tokens=1)
    out_cpu = layer(cpu_pos, 10)
    ref_cpu = interpolate_cls_abs_pos(cpu_pos, 10)
    assert torch.equal(out_cpu, ref_cpu)


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="CUDA + Triton required",
)
def test_torch_compile_fullgraph() -> None:
    torch.manual_seed(0)

    def _run_triton_cls(
        abs_pos: torch.Tensor, src_grid: int, tgt_grid: int
    ) -> torch.Tensor:
        out = abs_pos.new_empty(1, tgt_grid * tgt_grid + 1, abs_pos.size(-1))
        interpolate_bicubic_aa_2d(
            out, abs_pos.squeeze(0), src_grid, src_grid, tgt_grid, tgt_grid, 1
        )
        return out

    compiled_cls = torch.compile(_run_triton_cls, fullgraph=True, dynamic=True)
    for src_grid, tgt_grid, dim in [
        (16, 10, 1024),
        (52, 36, 1792),
        (16, 8, 777),
    ]:
        cls_pos = torch.randn(
            1, src_grid * src_grid + 1, dim, device="cuda", dtype=torch.bfloat16
        )
        with torch.inference_mode():
            out_cls = compiled_cls(cls_pos, src_grid, tgt_grid)
            ref_cls = interpolate_cls_abs_pos(cls_pos, tgt_grid)
        assert torch.equal(out_cls[:, :1], ref_cls[:, :1])
        torch.testing.assert_close(out_cls, ref_cls, atol=1e-2, rtol=1e-2)

    def _run_triton_2d(abs_pos: torch.Tensor, tgt_grid: int) -> torch.Tensor:
        src_h, src_w = abs_pos.shape[1], abs_pos.shape[2]
        out = abs_pos.new_empty(1, tgt_grid, tgt_grid, abs_pos.size(-1))
        interpolate_bicubic_aa_2d(
            out,
            abs_pos.reshape(src_h * src_w, abs_pos.shape[3]),
            src_h,
            src_w,
            tgt_grid,
            tgt_grid,
            0,
        )
        return out

    compiled_2d = torch.compile(_run_triton_2d, fullgraph=True, dynamic=True)
    for src_grid, tgt_grid, dim in [(32, 20, 768), (64, 40, 768)]:
        sam_pos = torch.randn(
            1, src_grid, src_grid, dim, device="cuda", dtype=torch.bfloat16
        )
        with torch.inference_mode():
            out_2d = compiled_2d(sam_pos, tgt_grid)
            ref_2d = ImageEncoderViT._interpolate_abs_pos(sam_pos, tgt_grid)
        torch.testing.assert_close(out_2d, ref_2d, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="CUDA + Triton required",
)
def test_out_parameter_writes_in_place() -> None:
    torch.manual_seed(0)
    cls_pos = torch.randn(1, 16 * 16 + 1, 256, device="cuda", dtype=torch.bfloat16)
    out_cls = torch.zeros(1, 10 * 10 + 1, 256, device="cuda", dtype=torch.bfloat16)
    ptr_cls = out_cls.data_ptr()
    with torch.inference_mode():
        interpolate_bicubic_aa_2d(out_cls, cls_pos.squeeze(0), 16, 16, 10, 10, 1)
        ref_cls = interpolate_cls_abs_pos(cls_pos, 10)
    assert out_cls.data_ptr() == ptr_cls
    assert torch.equal(out_cls[:, :1], ref_cls[:, :1])
    torch.testing.assert_close(out_cls, ref_cls, atol=1e-2, rtol=1e-2)

    sam_pos = torch.randn(1, 32, 32, 256, device="cuda", dtype=torch.bfloat16)
    out_2d = torch.zeros(1, 20, 20, 256, device="cuda", dtype=torch.bfloat16)
    ptr_2d = out_2d.data_ptr()
    with torch.inference_mode():
        interpolate_bicubic_aa_2d(
            out_2d, sam_pos.reshape(32 * 32, 256), 32, 32, 20, 20, 0
        )
        ref_2d = ImageEncoderViT._interpolate_abs_pos(sam_pos, 20)
    assert out_2d.data_ptr() == ptr_2d
    torch.testing.assert_close(out_2d, ref_2d, atol=1e-2, rtol=1e-2)

    # Wrong numel or non-contiguous `out` raises ValueError.
    with pytest.raises(ValueError, match="out must be contiguous"):
        interpolate_bicubic_aa_2d(
            torch.empty_like(cls_pos), cls_pos.squeeze(0), 16, 16, 10, 10, 1
        )
    non_contig = torch.empty(
        1, 256, 101, device="cuda", dtype=torch.bfloat16
    ).transpose(1, 2)
    with pytest.raises(ValueError, match="out must be contiguous"):
        interpolate_bicubic_aa_2d(non_contig, cls_pos.squeeze(0), 16, 16, 10, 10, 1)
