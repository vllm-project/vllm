# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for masked_moe_sum strided input/output views."""

import os

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")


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

from vllm.model_executor.layers.fused_moe.experts import (  # noqa: E402
    gpt_oss_triton_kernels_moe as _gpt_oss_moe,
)

masked_moe_sum = _gpt_oss_moe.masked_moe_sum

M, TOPK, K = 3, 2, 5


def _values():
    return (
        torch.arange(M * TOPK * K, dtype=torch.float32, device=_DEVICE) * 0.25
    ).reshape(M, TOPK, K)


def _reference(intermediate, topk_ids):
    rows = intermediate.to(torch.float32)
    if topk_ids is not None:
        valid = (topk_ids >= 0).unsqueeze(-1)
        rows = torch.where(valid, rows, torch.zeros_like(rows))
    return rows.sum(dim=1)


def test_contiguous_input_and_output_match_reference():
    inter = _values()
    out = torch.empty((M, K), dtype=torch.float32, device=_DEVICE)
    masked_moe_sum(inter, None, out)
    torch.testing.assert_close(out, _reference(inter, None), rtol=0, atol=0)


def test_strided_intermediate_view_matches_contiguous():
    values = _values()
    backing = torch.full(
        (M, 2 * TOPK, 2 * K), -3.0, dtype=torch.float32, device=_DEVICE
    )
    view = backing[:, ::2, ::2]
    view.copy_(values)
    assert not view.is_contiguous()

    expected = torch.empty((M, K), dtype=torch.float32, device=_DEVICE)
    masked_moe_sum(values, None, expected)

    out = torch.empty((M, K), dtype=torch.float32, device=_DEVICE)
    masked_moe_sum(view, None, out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_strided_output_only_writes_logical_cells():
    inter = _values()
    sentinel = -123.5
    backing = torch.full(
        (2 * M, 2 * K), sentinel, dtype=torch.float32, device=_DEVICE
    )
    out = backing[::2, ::2]
    assert not out.is_contiguous()

    masked_moe_sum(inter, None, out)

    torch.testing.assert_close(out, _reference(inter, None), rtol=0, atol=0)
    logical = torch.zeros_like(backing, dtype=torch.bool)
    logical[::2, ::2] = True
    assert torch.all(backing[~logical] == sentinel)


def test_masked_and_strided_topk_ids_are_honored():
    inter = _values()
    ids_values = torch.tensor(
        [[0, -1], [1, 2], [-1, 0]], dtype=torch.int32, device=_DEVICE
    )
    ids_backing = torch.full(
        (M, 2 * TOPK), 7, dtype=torch.int32, device=_DEVICE
    )
    topk_ids = ids_backing[:, ::2]
    topk_ids.copy_(ids_values)
    assert not topk_ids.is_contiguous()
    inter[ids_values < 0] = float("nan")

    out = torch.empty((M, K), dtype=torch.float32, device=_DEVICE)
    masked_moe_sum(inter, topk_ids, out)
    torch.testing.assert_close(out, _reference(inter, ids_values), rtol=0, atol=0)
