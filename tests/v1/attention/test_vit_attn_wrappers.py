# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops import vit_attn_wrappers


def _noncontiguous_bshd(device: torch.device | None = None) -> torch.Tensor:
    return (
        torch.arange(120, dtype=torch.float32, device=device)
        .reshape(1, 3, 5, 8)
        .transpose(1, 2)
    )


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

    output = vit_attn_wrappers.vit_flash_attn_wrapper(q, q, q, 1, True, None)

    assert torch.equal(output, q)
    assert output.is_contiguous()


def test_vit_flash_attn_accepts_int_max_seqlen(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}
    fa_utils = ModuleType("vllm.v1.attention.backends.fa_utils")

    def flash_attn_varlen_func(q, k, v, **kwargs):
        captured.update(kwargs)
        kwargs["out"].copy_(q)
        return kwargs["out"]

    fa_utils.__dict__["flash_attn_varlen_func"] = flash_attn_varlen_func
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.fa_utils", fa_utils)
    monkeypatch.setattr(
        vit_attn_wrappers,
        "current_platform",
        SimpleNamespace(
            is_rocm=lambda: False, is_current_stream_capturing=lambda: False
        ),
    )

    q = _noncontiguous_bshd()
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32)
    output = vit_attn_wrappers.vit_flash_attn_wrapper(
        q, q, q, 1, False, 2, cu_seqlens=cu_seqlens, max_seqlen=3
    )

    assert type(captured["max_seqlen_q"]) is int and captured["max_seqlen_q"] == 3
    assert type(captured["max_seqlen_k"]) is int and captured["max_seqlen_k"] == 3
    assert torch.equal(output, q)


def test_vit_triton_attn_accepts_int_max_seqlen(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}
    triton_mod = ModuleType("vllm.v1.attention.ops.triton_prefill_attention")

    def context_attention_fwd(q, k, v, output, **kwargs):
        captured.update(kwargs)
        output.copy_(q)

    triton_mod.__dict__["context_attention_fwd"] = context_attention_fwd
    monkeypatch.setitem(
        sys.modules, "vllm.v1.attention.ops.triton_prefill_attention", triton_mod
    )

    q = _noncontiguous_bshd()
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32)
    output = vit_attn_wrappers.vit_triton_attn_wrapper(
        q, q, q, 1, cu_seqlens=cu_seqlens, max_seqlen=3
    )

    assert type(captured["max_input_len"]) is int and captured["max_input_len"] == 3
    assert torch.equal(output, q)


def test_vit_flashinfer_accepts_int_max_seqlen(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}
    flashinfer_pkg = ModuleType("flashinfer")
    flashinfer_prefill = ModuleType("flashinfer.prefill")

    def cudnn_batch_prefill_with_kv_cache(q, k, v, scale, workspace_buffer, **kwargs):
        captured.update(kwargs)
        kwargs["out"].copy_(q)
        return kwargs["out"], None

    flashinfer_prefill.__dict__["cudnn_batch_prefill_with_kv_cache"] = (
        cudnn_batch_prefill_with_kv_cache
    )
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer_pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.prefill", flashinfer_prefill)

    q = _noncontiguous_bshd()
    cu_seqlens = torch.tensor([0, 2, 0, 2], dtype=torch.int32)
    seq_lens = torch.tensor([2, 3], dtype=torch.int32)
    output = vit_attn_wrappers.vit_flashinfer_wrapper(
        q,
        q,
        q,
        scale=1.0,
        workspace_buffer=torch.empty(0),
        cu_seqlens=cu_seqlens,
        max_seqlen=3,
        sequence_lengths=seq_lens,
    )

    assert (
        type(captured["max_token_per_sequence"]) is int
        and captured["max_token_per_sequence"] == 3
    )
    assert type(captured["max_sequence_kv"]) is int and captured["max_sequence_kv"] == 3
    assert torch.equal(output, q)


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Requires GPU",
)
def test_sdpa_output_layout_without_cu_seqlens():
    q = _noncontiguous_bshd(torch.device(current_platform.device_type))

    output = vit_attn_wrappers.vit_torch_sdpa_wrapper(q, q, q)

    assert output.is_contiguous()
