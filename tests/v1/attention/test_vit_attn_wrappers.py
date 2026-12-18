# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm.platforms import current_platform
from vllm.v1.attention.ops import vit_attn_wrappers


def _noncontiguous_bshd(device: torch.device | None = None) -> torch.Tensor:
    return (
        torch.arange(120, dtype=torch.float32, device=device)
        .reshape(1, 3, 5, 8)
        .transpose(1, 2)
    )


def test_registered_attention_wrapper_fake_layouts():
    with FakeTensorMode():
        q = _noncontiguous_bshd()
        cu_seqlens = torch.tensor([0, 5], dtype=torch.int32)
        max_seqlen = torch.tensor(5, dtype=torch.int32)
        flashinfer_cu_seqlens = torch.tensor([0, 5, 0, 5], dtype=torch.int32)
        sequence_lengths = torch.tensor([5], dtype=torch.int32)

        outputs = (
            torch.ops.vllm.flash_attn_maxseqlen_wrapper(
                q, q, q, 1, False, None, None, cu_seqlens, max_seqlen
            ),
            torch.ops.vllm.triton_attn_wrapper(
                q, q, q, 1, None, cu_seqlens, max_seqlen
            ),
            torch.ops.vllm.triton_attn_wrapper(
                q, q, q, 1, None, cu_seqlens, max_seqlen, sequence_lengths
            ),
            torch.ops.vllm.torch_sdpa_wrapper(q, q, q, None, None, False),
            torch.ops.vllm.flashinfer_wrapper(
                q,
                q,
                q,
                1.0,
                torch.empty(1, dtype=torch.uint8),
                flashinfer_cu_seqlens,
                max_seqlen,
                sequence_lengths,
                None,
                None,
                None,
                None,
            ),
        )

        assert all(output.is_contiguous() for output in outputs)


def test_aiter_flash_attn_omits_out_and_returns_contiguous_output(
    monkeypatch: pytest.MonkeyPatch,
):
    aiter = ModuleType("aiter")

    def flash_attn_varlen_func(q, k, v, **kwargs):
        assert "out" not in kwargs
        return q

    aiter.__dict__["flash_attn_varlen_func"] = flash_attn_varlen_func
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setattr(
        vit_attn_wrappers, "current_platform", SimpleNamespace(is_rocm=lambda: True)
    )
    q = _noncontiguous_bshd()
    assert not q.is_contiguous()

    output = vit_attn_wrappers.flash_attn_maxseqlen_wrapper(q, q, q, 1, True, None)

    assert torch.equal(output, q)
    assert output.is_contiguous()


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Requires GPU",
)
def test_sdpa_output_layout_without_cu_seqlens():
    q = _noncontiguous_bshd(torch.device(current_platform.device_type))

    output = vit_attn_wrappers.vit_torch_sdpa_wrapper(q, q, q)

    assert output.is_contiguous()


@pytest.mark.parametrize("enable_gqa", [False, True])
def test_sdpa_bounded_scores_match_unchunked(monkeypatch, enable_gqa):
    """Chunking the queries to bound the score matrix does not change the
    result, and a small budget really splits the call."""
    torch.manual_seed(0)
    num_heads, num_kv_heads = 4, (2 if enable_gqa else 4)
    q = torch.randn(1, 37, num_heads, 16)
    k = torch.randn(1, 37, num_kv_heads, 16)
    v = torch.randn(1, 37, num_kv_heads, 16)
    expected = vit_attn_wrappers.apply_sdpa(q, k, v, enable_gqa=enable_gqa)

    calls = []
    real_sdpa = torch.nn.functional.scaled_dot_product_attention

    def spy(*args, **kwargs):
        calls.append(args[0].shape[2])
        return real_sdpa(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    # One query row of scores is 1 * 4 * 37 * 4 bytes: allow 8 rows per call.
    monkeypatch.setattr(vit_attn_wrappers, "_SDPA_MAX_SCORE_BYTES", 8 * 4 * 37 * 4)
    out = vit_attn_wrappers.apply_sdpa(q, k, v, enable_gqa=enable_gqa)

    assert calls == [8, 8, 8, 8, 5]
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
