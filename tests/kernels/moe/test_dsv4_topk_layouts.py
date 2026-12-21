# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.fused_moe.router.dsv4_topk import (
    dsv4_topk,
    dsv4_topk_platform_supported,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not dsv4_topk_platform_supported(),
    reason="The DeepSeek V4 fast path runs on CUDA and gfx950.",
)

DEVICE = current_platform.device_type
NUM_TOKENS = 17
NUM_EXPERTS = 256
IMAGE_SENTINEL_LO = 192


def _run(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if bias_vl is None:
        return dsv4_topk(gating_output, correction_bias, torch.int64, 1.5)
    return dsv4_topk(
        gating_output,
        correction_bias,
        torch.int64,
        1.5,
        input_ids=input_ids,
        bias_vl=bias_vl,
        image_sentinel_lo=IMAGE_SENTINEL_LO,
    )


def _reference(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = F.softplus(gating_output.float()).sqrt()
    row_bias = correction_bias.unsqueeze(0).expand_as(scores).clone()
    if bias_vl is not None:
        assert input_ids is not None
        image_mask = (
            (input_ids.long() >= IMAGE_SENTINEL_LO)
            & (input_ids.long() < IMAGE_SENTINEL_LO + 5)
        ).unsqueeze(-1)
        row_bias = torch.where(image_mask, bias_vl.unsqueeze(0), row_bias)
    ids = torch.argsort(scores + row_bias, dim=-1, descending=True, stable=True)[:, :6]
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * 1.5
    return weights.to(torch.float32), ids.to(torch.int64)


def _assert_exact(actual, expected):
    actual_weights, actual_ids = actual
    expected_weights, expected_ids = expected
    torch.testing.assert_close(actual_ids, expected_ids, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)


def test_contiguous_control():
    torch.manual_seed(0)
    gating_output = torch.randn(NUM_TOKENS, NUM_EXPERTS, device=DEVICE)
    correction_bias = torch.randn(NUM_EXPERTS, device=DEVICE)
    weights, ids = _run(gating_output, correction_bias)
    ref_weights, ref_ids = _reference(gating_output, correction_bias)
    torch.testing.assert_close(ids, ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(weights, ref_weights, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("layout", ["row_padded", "transposed"])
def test_strided_gating_output(layout: str):
    torch.manual_seed(0)
    gating_output = torch.randn(NUM_TOKENS, NUM_EXPERTS, device=DEVICE)
    correction_bias = torch.randn(NUM_EXPERTS, device=DEVICE)
    if layout == "row_padded":
        storage = torch.empty(NUM_TOKENS, NUM_EXPERTS + 8, device=DEVICE)
        storage[:, :NUM_EXPERTS] = gating_output
        view = storage[:, :NUM_EXPERTS]
    else:
        storage = gating_output.t().contiguous()
        view = storage.t()
    assert not view.is_contiguous()

    expected = _run(gating_output, correction_bias)
    actual = _run(view, correction_bias)
    _assert_exact(actual, expected)


def test_strided_correction_bias():
    torch.manual_seed(0)
    gating_output = torch.randn(NUM_TOKENS, NUM_EXPERTS, device=DEVICE)
    correction_bias = torch.randn(NUM_EXPERTS, device=DEVICE)
    storage = torch.empty(NUM_EXPERTS * 2, device=DEVICE)
    storage[0::2] = correction_bias
    storage[1::2] = 99.0
    view = storage[0::2]
    assert not view.is_contiguous()

    expected = _run(gating_output, correction_bias)
    actual = _run(gating_output, view)
    _assert_exact(actual, expected)


def test_strided_input_ids_with_bias_vl():
    torch.manual_seed(0)
    gating_output = torch.randn(NUM_TOKENS, NUM_EXPERTS, device=DEVICE)
    correction_bias = torch.randn(NUM_EXPERTS, device=DEVICE)
    bias_vl = torch.randn(NUM_EXPERTS, device=DEVICE)
    input_ids = torch.arange(NUM_TOKENS, device=DEVICE) % 200
    input_ids[::3] = IMAGE_SENTINEL_LO + 2
    storage = torch.full((NUM_TOKENS * 2,), -7, dtype=torch.int64, device=DEVICE)
    storage[0::2] = input_ids
    view = storage[0::2]
    assert not view.is_contiguous()

    expected = _run(gating_output, correction_bias, input_ids, bias_vl)
    actual = _run(gating_output, correction_bias, view, bias_vl)
    _assert_exact(actual, expected)
