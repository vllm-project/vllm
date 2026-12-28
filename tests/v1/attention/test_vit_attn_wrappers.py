# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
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


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="Requires GPU",
)
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "lens",
    [
        [4],
        [3, 3, 2, 4, 4, 4],
        [4, 4, 0, 0],
        [0, 0],
    ],
)
def test_sdpa_batches_equal_length_runs(
    batch_size: int, dtype: torch.dtype, lens: list[int]
):
    """Batching equal-length runs (e.g. video frames) preserves per-segment SDPA
    on non-contiguous QKV-unbound inputs and skips zero-length padding runs."""
    torch.manual_seed(0)
    device = torch.device(current_platform.device_type)
    qkv = torch.randn(batch_size, sum(lens), 3, 4, 64, device=device, dtype=dtype)
    q, k, v = qkv.unbind(dim=2)
    assert not q.is_contiguous() if sum(lens) > 1 else True
    cu_seqlens = torch.tensor([0, *itertools.accumulate(lens)], dtype=torch.int32)

    output = vit_attn_wrappers.vit_torch_sdpa_wrapper(q, k, v, cu_seqlens=cu_seqlens)

    assert output.is_contiguous()
    nonzero = [n for n in lens if n > 0]
    if not nonzero:
        assert output.shape == (batch_size, 0, 4, 64)
        return
    splits = (x.split(nonzero, dim=1) for x in (q, k, v))
    expected = torch.cat(
        [vit_attn_wrappers.apply_sdpa(*chunk) for chunk in zip(*splits)], dim=1
    )
    tol = 1e-6 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(output, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize(
    ("seq_len", "k_len", "cu_seqlens"),
    [
        (8, 8, [0, 2, 4]),
        (8, 8, [0, 6, 10]),
        (4, 4, [0, 6, 4]),
        (8, 4, [0, 4, 8]),
    ],
)
def test_sdpa_rejects_invalid_cu_seqlens(
    seq_len: int, k_len: int, cu_seqlens: list[int]
):
    q = torch.zeros(2, seq_len, 4, 64)
    k = torch.zeros(2, k_len, 4, 64)
    cu = torch.tensor(cu_seqlens, dtype=torch.int32)
    with pytest.raises(ValueError, match="cu_seqlens"):
        vit_attn_wrappers.vit_torch_sdpa_wrapper(q, k, k, cu_seqlens=cu)
