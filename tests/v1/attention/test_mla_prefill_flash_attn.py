# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor layouts the FLASH_ATTN MLA prefill backend exchanges with its kernel."""

from unittest.mock import patch

import pytest
import torch

from vllm.config import AttentionConfig, VllmConfig, set_current_vllm_config
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.prefill.flash_attn import (
    FlashAttnPrefillBackend,
)

_FA_MODULE = "vllm.v1.attention.backends.mla.prefill.flash_attn"


def test_upstream_flash_attn_head_major_output_is_made_token_major():
    """Upstream flash_attn on ROCm may return a head-major output, while
    merge_attn_states derives each partial's token stride from its head
    stride. The backend must hand back a token-major partial."""
    num_tokens, num_heads, head_size = 5, 3, 8
    expected = torch.randn(num_tokens, num_heads, head_size)
    lse = torch.randn(num_heads, num_tokens)

    def head_major_kernel(**kwargs):
        assert kwargs["return_attn_probs"]
        return expected.transpose(0, 1).contiguous().transpose(0, 1), lse

    backend = object.__new__(FlashAttnPrefillBackend)
    backend.requires_v_padding = False
    backend._is_vllm_fa = False
    backend._is_aiter_triton_fa = False
    backend.flash_attn_varlen_func = None
    q = torch.empty(num_tokens, num_heads, head_size)
    with patch(f"{_FA_MODULE}._FA4_MLA_PREFILL_KERNEL", head_major_kernel):
        attn_out, attn_lse = backend._flash_attn_varlen_diff_headdims(
            q=q, k=q, v=q, return_softmax_lse=True
        )

    assert attn_out.is_contiguous()
    torch.testing.assert_close(attn_out, expected)
    assert attn_lse is lse


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() and FlashAttnPrefillBackend.is_available()),
    reason="requires flash_attn on CUDA or ROCm",
)
def test_equal_head_dims_attend_over_v_without_padding():
    """FA2 needs V's head dim to match Q's and K's. Where the model's already
    do, V stays the strided view `kv_b_proj`'s output splits into, and the
    result may be written in place."""
    device = torch.device(current_platform.device_type)
    num_heads, qk_nope, qk_rope, head_dim = 4, 64, 64, 128
    vllm_config = VllmConfig(attention_config=AttentionConfig(flash_attn_version=2))
    with set_current_vllm_config(vllm_config):
        backend = FlashAttnPrefillBackend(
            num_heads=num_heads,
            scale=head_dim**-0.5,
            kv_lora_rank=256,
            qk_nope_head_dim=qk_nope,
            qk_rope_head_dim=qk_rope,
            v_head_dim=head_dim,
            vllm_config=vllm_config,
        )
    assert not backend.requires_v_padding
    # Upstream flash_attn, used on ROCm, takes no `out`.
    assert backend.supports_out() == current_platform.is_cuda()

    torch.manual_seed(0)
    q, k, kv_nope = (
        torch.randn(rows, num_heads, dim, dtype=torch.bfloat16, device=device)
        for rows, dim in ((48, head_dim), (192, head_dim), (192, qk_nope + head_dim))
    )
    v = kv_nope[..., qk_nope:]
    assert not v.is_contiguous()

    def attend(v, **kwargs):
        return backend._flash_attn_varlen_diff_headdims(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.tensor([0, 17, 48], dtype=torch.int32, device=device),
            cu_seqlens_k=torch.tensor([0, 64, 192], dtype=torch.int32, device=device),
            max_seqlen_q=31,
            max_seqlen_k=128,
            softmax_scale=backend.scale,
            causal=False,
            **kwargs,
        )

    expected, expected_lse = attend(v.contiguous(), return_softmax_lse=True)
    actual, actual_lse = attend(v, return_softmax_lse=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_lse, expected_lse, atol=0, rtol=0)
    if backend.supports_out():
        out = torch.full_like(q, float("nan"))
        attend(v, out=out)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
