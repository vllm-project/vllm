# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the ROCm NVFP4 -> MXFP4 expert requantization path."""

import pytest
import torch

from vllm.model_executor.layers.quantization.online.nvfp4_requant import (
    _nvfp4_requant_act,
    _quantize_mxfp4_moe_weight,
)
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    mxfp4_quantize,
)


def test_requant_act_env(monkeypatch):
    monkeypatch.delenv("VLLM_NVFP4_MOE_REQUANT_ACT", raising=False)
    assert _nvfp4_requant_act() == "a8w4"
    for act in ("a8w4", "a4w4", "a16w4"):
        monkeypatch.setenv("VLLM_NVFP4_MOE_REQUANT_ACT", act.upper())
        assert _nvfp4_requant_act() == act
    monkeypatch.setenv("VLLM_NVFP4_MOE_REQUANT_ACT", "a8w8")
    with pytest.raises(ValueError, match="VLLM_NVFP4_MOE_REQUANT_ACT"):
        _nvfp4_requant_act()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="MXFP4 quantize requires a GPU"
)
def test_batched_quantize_matches_per_expert():
    torch.manual_seed(0)
    weight = (torch.randn(4, 128, 512, device="cuda", dtype=torch.float32) * 0.02).to(
        torch.bfloat16
    )
    q_batched, s_batched = _quantize_mxfp4_moe_weight(weight)
    q_ref = torch.empty_like(q_batched)
    s_ref = torch.empty_like(s_batched)
    for e in range(weight.shape[0]):
        q_ref[e], s_ref[e] = mxfp4_quantize(weight[e])
    assert torch.equal(q_batched, q_ref)
    assert torch.equal(s_batched, s_ref)
