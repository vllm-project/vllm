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


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Requires GPU",
)
def test_sdpa_output_layout_without_cu_seqlens():
    q = _noncontiguous_bshd(torch.device(current_platform.device_type))

    output = vit_attn_wrappers.vit_torch_sdpa_wrapper(q, q, q)

    assert output.is_contiguous()
