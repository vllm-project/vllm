# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side contract tests for the sparse-indexer BF16->FP32 logits upcast."""

import pytest
import torch

import vllm.model_executor.layers.sparse_attn_indexer as sparse_indexer


def test_as_fp32_logits_rejects_overlapping_row_stride():
    logits = torch.arange(8, dtype=torch.bfloat16).unsqueeze(0).expand(2, 8)
    row_ends = torch.tensor([8, 8], dtype=torch.int32)

    with pytest.raises(AssertionError, match="row stride"):
        sparse_indexer.as_fp32_logits(logits, row_ends)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel")
def test_as_fp32_logits_upscasts_valid_rows():
    logits = torch.arange(16, dtype=torch.float32).reshape(2, 8).to(
        device="cuda", dtype=torch.bfloat16
    )
    row_ends = torch.tensor([8, 8], dtype=torch.int32, device="cuda")

    out = sparse_indexer.as_fp32_logits(logits, row_ends)

    assert torch.equal(out, logits.float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel")
def test_as_fp32_logits_stops_at_logits_width(monkeypatch):
    real_empty = torch.empty

    def sentinel_empty(*args, **kwargs):
        tensor = real_empty(*args, **kwargs)
        tensor.fill_(-123.0)
        return tensor

    monkeypatch.setattr(torch, "empty", sentinel_empty)
    logits = torch.arange(16, dtype=torch.float32).reshape(2, 8).to(
        device="cuda", dtype=torch.bfloat16
    )
    sliced = logits[:, :4]
    row_ends = torch.tensor([8, 8], dtype=torch.int32, device="cuda")

    out = sparse_indexer.as_fp32_logits(sliced, row_ends)

    assert torch.equal(out, sliced.float())
    backing = out.as_strided((2, 8), (out.stride(0), 1))
    expected = torch.full((2, 4), -123.0, device="cuda")
    assert torch.equal(backing[:, 4:], expected)
