# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stride and shape handling in the XPress argmax epilogues."""

import os

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.xpress import kernels


def _test_device():
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        return torch.device(current_platform.device_type)
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    return None


_DEVICE = _test_device()
pytestmark = pytest.mark.skipif(
    _DEVICE is None,
    reason="requires CUDA, ROCm, XPU, or TRITON_INTERPRET=1",
)


def _column_strided(t: torch.Tensor) -> torch.Tensor:
    """Same logical values as `t`, with a padding column after every element."""
    backing = torch.zeros(
        *t.shape[:-1], 2 * t.shape[-1], dtype=t.dtype, device=t.device
    )
    view = backing[..., ::2]
    view.copy_(t)
    assert torch.equal(view, t) and not view.is_contiguous()
    return view


def test_add_argmax_writes_strided_blk_only_inside_view():
    n, b, v, block_v = 2, 3, 100, 32
    rows = n * (b - 1)
    num_v_blocks = (v + block_v - 1) // block_v
    torch.manual_seed(0)
    base = torch.randn(rows, v, device=_DEVICE, dtype=torch.float32)
    bias = torch.randn(rows, v, device=_DEVICE, dtype=torch.float32) * 0.1
    out_val = torch.empty(rows, num_v_blocks, device=_DEVICE, dtype=torch.float32)
    out_idx = torch.empty(rows, num_v_blocks, device=_DEVICE, dtype=torch.int64)
    backing = torch.full((n, b + 1), -7, device=_DEVICE, dtype=torch.int64)
    blk = backing[:, 1:]
    anchors = torch.tensor([11, 22], device=_DEVICE, dtype=torch.int64)
    blk[:, 0] = anchors

    kernels.fused_add_argmax_to_blk(base, bias, out_val, out_idx, blk, block_v=block_v)

    expected = (base + bias).argmax(-1).view(n, b - 1)
    assert torch.equal(blk[:, 0], anchors)
    assert torch.equal(blk[:, 1:], expected)
    assert (backing[:, 0] == -7).all()


@pytest.mark.parametrize(
    "strided_base,strided_bias",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_add_argmax_honors_column_strides(strided_base, strided_bias):
    n, b, v, block_v = 2, 3, 96, 32
    rows = n * (b - 1)
    num_v_blocks = (v + block_v - 1) // block_v
    torch.manual_seed(1)
    base_c = torch.randn(rows, v, device=_DEVICE, dtype=torch.float32)
    bias_c = torch.randn(rows, v, device=_DEVICE, dtype=torch.float32) * 0.1
    base = _column_strided(base_c) if strided_base else base_c
    bias = _column_strided(bias_c) if strided_bias else bias_c
    out_val = torch.empty(rows, num_v_blocks, device=_DEVICE, dtype=torch.float32)
    out_idx = torch.empty(rows, num_v_blocks, device=_DEVICE, dtype=torch.int64)
    blk = torch.zeros(n, b, device=_DEVICE, dtype=torch.int64)

    kernels.fused_add_argmax_to_blk(base, bias, out_val, out_idx, blk, block_v=block_v)

    expected = (base_c + bias_c).argmax(-1).view(n, b - 1)
    assert torch.equal(blk[:, 1:], expected)


def test_add_argmax_honors_strided_scratch():
    n, b, v, block_v = 2, 3, 96, 32
    rows = n * (b - 1)
    num_v_blocks = (v + block_v - 1) // block_v
    torch.manual_seed(3)
    base = torch.randn(rows, v, device=_DEVICE, dtype=torch.float32)
    bias = torch.randn(rows, v, device=_DEVICE, dtype=torch.float32) * 0.1
    val_backing = torch.full(
        (rows, 2 * num_v_blocks), 0.0, device=_DEVICE, dtype=torch.float32
    )
    idx_backing = torch.full(
        (rows, 2 * num_v_blocks), -1, device=_DEVICE, dtype=torch.int64
    )
    out_val = val_backing[:, ::2]
    out_idx = idx_backing[:, ::2]
    ref_val = torch.empty(rows, num_v_blocks, device=_DEVICE, dtype=torch.float32)
    ref_idx = torch.empty(rows, num_v_blocks, device=_DEVICE, dtype=torch.int64)
    blk = torch.zeros(n, b, device=_DEVICE, dtype=torch.int64)
    ref_blk = torch.zeros_like(blk)

    kernels.fused_add_argmax_to_blk(base, bias, out_val, out_idx, blk, block_v=block_v)
    kernels.fused_add_argmax_to_blk(
        base, bias, ref_val, ref_idx, ref_blk, block_v=block_v
    )

    assert torch.equal(blk, ref_blk)
    assert torch.equal(out_val, ref_val)
    assert torch.equal(out_idx, ref_idx)
    assert (val_backing[:, 1::2] == 0.0).all()
    assert (idx_backing[:, 1::2] == -1).all()


@pytest.mark.parametrize("strided", ["none", "base", "bias", "cand", "blk"])
def test_topc_argmax_honors_strides(strided):
    n, b, c, v = 2, 3, 64, 1024
    bm1 = b - 1
    torch.manual_seed(2)
    base_c = torch.randn(n, bm1, c, device=_DEVICE, dtype=torch.bfloat16)
    bias_c = torch.randn(n, bm1, c, device=_DEVICE, dtype=torch.bfloat16) * 0.1
    cand_c = torch.randint(0, v, (n, bm1, c), device=_DEVICE, dtype=torch.int64)
    base = _column_strided(base_c) if strided == "base" else base_c
    bias = _column_strided(bias_c) if strided == "bias" else bias_c
    if strided == "cand":
        cand_backing = torch.full(
            (n, bm1, c + 1), -7, device=_DEVICE, dtype=torch.int64
        )
        cand = cand_backing[:, :, 1:]
        cand.copy_(cand_c)
        assert torch.equal(cand, cand_c) and not cand.is_contiguous()
    else:
        cand = cand_c
    blk_backing = torch.full((n, b + 1), -7, device=_DEVICE, dtype=torch.int64)
    blk = (
        blk_backing[:, 1:]
        if strided == "blk"
        else torch.zeros(n, b, device=_DEVICE, dtype=torch.int64)
    )
    anchors = torch.tensor([11, 22], device=_DEVICE, dtype=torch.int64)
    blk[:, 0] = anchors

    kernels.fused_topc_argmax_to_blk(base, bias, cand, blk)

    best = (base_c + bias_c).argmax(-1, keepdim=True)
    expected = cand_c.gather(-1, best).squeeze(-1)
    assert torch.equal(blk[:, 0], anchors)
    assert torch.equal(blk[:, 1:], expected)
    if strided == "blk":
        assert (blk_backing[:, 0] == -7).all()


def test_add_argmax_rejects_bias_shape_mismatch():
    n, b, v, block_v = 2, 3, 96, 32
    rows = n * (b - 1)
    num_v_blocks = (v + block_v - 1) // block_v
    base = torch.randn(rows, v, device=_DEVICE, dtype=torch.float32)
    bias = torch.randn(rows, v // 2, device=_DEVICE, dtype=torch.float32)
    out_val = torch.empty(rows, num_v_blocks, device=_DEVICE, dtype=torch.float32)
    out_idx = torch.empty(rows, num_v_blocks, device=_DEVICE, dtype=torch.int64)
    blk = torch.zeros(n, b, device=_DEVICE, dtype=torch.int64)

    with pytest.raises(ValueError, match="bias"):
        kernels.fused_add_argmax_to_blk(
            base, bias, out_val, out_idx, blk, block_v=block_v
        )


def test_add_argmax_rejects_scratch_and_blk_shape_mismatch():
    n, b, v, block_v = 2, 3, 96, 32
    rows = n * (b - 1)
    num_v_blocks = (v + block_v - 1) // block_v
    base = torch.randn(rows, v, device=_DEVICE, dtype=torch.float32)
    bias = torch.randn(rows, v, device=_DEVICE, dtype=torch.float32)
    out_val = torch.empty(rows, num_v_blocks, device=_DEVICE, dtype=torch.float32)
    out_idx = torch.empty(rows, num_v_blocks, device=_DEVICE, dtype=torch.int64)
    blk = torch.zeros(n, b, device=_DEVICE, dtype=torch.int64)

    bad_blk = torch.zeros(n, b + 1, device=_DEVICE, dtype=torch.int64)
    with pytest.raises(ValueError, match="blk"):
        kernels.fused_add_argmax_to_blk(
            base, bias, out_val, out_idx, bad_blk, block_v=block_v
        )

    bad_val = torch.empty(rows, num_v_blocks - 1, device=_DEVICE, dtype=torch.float32)
    with pytest.raises(ValueError, match="out_val"):
        kernels.fused_add_argmax_to_blk(
            base, bias, bad_val, out_idx, blk, block_v=block_v
        )


def test_topc_argmax_rejects_shape_mismatches():
    n, b, c = 2, 3, 16
    bm1 = b - 1
    base = torch.zeros(n, bm1, c, device=_DEVICE, dtype=torch.float32)
    bias = torch.zeros_like(base)
    cand = torch.zeros(n, bm1, c, device=_DEVICE, dtype=torch.int64)
    blk = torch.zeros(n, b, device=_DEVICE, dtype=torch.int64)

    with pytest.raises(ValueError, match="bias_c"):
        kernels.fused_topc_argmax_to_blk(
            base, torch.zeros(n, bm1, c // 2, device=_DEVICE), cand, blk
        )
    with pytest.raises(ValueError, match="cand"):
        kernels.fused_topc_argmax_to_blk(
            base, bias, torch.zeros(n, bm1, c // 2, device=_DEVICE), blk
        )
    with pytest.raises(ValueError, match="blk"):
        kernels.fused_topc_argmax_to_blk(
            base, bias, cand, torch.zeros(n, b + 1, device=_DEVICE)
        )
