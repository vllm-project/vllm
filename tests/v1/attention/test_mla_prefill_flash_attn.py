# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the FLASH_ATTN MLA prefill backend."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from vllm.config import AttentionConfig, VllmConfig, set_current_vllm_config
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.fa_utils import (
    is_fa_version_supported,
    is_flash_attn_varlen_func_available,
)
from vllm.v1.attention.backends.mla.prefill.flash_attn import (
    FlashAttnPrefillBackend,
)

_FA_MODULE = "vllm.v1.attention.backends.mla.prefill.flash_attn"
_SM89 = DeviceCapability(8, 9)


def _build_backend(
    dims: tuple[int, int, int],
    *,
    fa_version: int | None = 2,
    device_capability: DeviceCapability | None = _SM89,
    is_cuda: bool = True,
    is_xpu: bool = False,
    kernel: Callable[..., Any] | None = None,
) -> FlashAttnPrefillBackend:
    qk_nope, qk_rope, v_dim = dims
    vllm_config: Any = SimpleNamespace(
        kernel_config=SimpleNamespace(enable_jit_warmup=False)
    )
    fake_kernel = kernel or (lambda **kwargs: kwargs["q"])
    with (
        patch(f"{_FA_MODULE}.flash_attn_varlen_func", fake_kernel),
        patch(f"{_FA_MODULE}.get_flash_attn_version", return_value=fa_version),
        patch(f"{_FA_MODULE}.current_platform") as platform,
    ):
        platform.get_device_capability.return_value = device_capability
        platform.is_cuda.return_value = is_cuda
        platform.is_xpu.return_value = is_xpu
        platform.is_rocm.return_value = False
        return FlashAttnPrefillBackend(
            num_heads=4,
            scale=1.0,
            kv_lora_rank=256,
            qk_nope_head_dim=qk_nope,
            qk_rope_head_dim=qk_rope,
            v_head_dim=v_dim,
            vllm_config=vllm_config,
        )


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


@pytest.mark.parametrize(
    (
        "dims",
        "fa_version",
        "device_capability",
        "is_cuda",
        "is_xpu",
        "expected_pad",
        "expected_supports_out",
    ),
    [
        # CUDA SM89 FA2: equal dims skip V padding and honor `out`; diff dims pad.
        ((64, 64, 128), 2, _SM89, True, False, False, True),
        ((128, 64, 128), 2, _SM89, True, False, True, False),
        # XPU FA2: equal dims skip V padding and honor `out`.
        ((64, 64, 128), 2, None, False, True, False, True),
        # ROCm upstream flash_attn: equal dims skip padding, never honors `out`.
        ((64, 64, 128), None, None, False, False, False, False),
        # Hopper FA3 natively handles diff head dims.
        ((128, 64, 128), 3, DeviceCapability(9, 0), True, False, False, True),
    ],
)
def test_requires_v_padding_and_supports_out(
    dims: tuple[int, int, int],
    fa_version: int | None,
    device_capability: DeviceCapability | None,
    is_cuda: bool,
    is_xpu: bool,
    expected_pad: bool,
    expected_supports_out: bool,
):
    """`requires_v_padding` must be False when `qk_head_dim == v_head_dim`, and
    `supports_out()` must remain False on upstream ROCm flash_attn."""
    backend = _build_backend(
        dims,
        fa_version=fa_version,
        device_capability=device_capability,
        is_cuda=is_cuda,
        is_xpu=is_xpu,
    )
    assert backend.requires_v_padding is expected_pad
    assert backend.supports_out() is expected_supports_out


@pytest.mark.parametrize("dims", [(64, 64, 128), (128, 64, 128)])
def test_fa2_v_padding_skips_copy_on_equal_headdims(dims: tuple[int, int, int]):
    """Equal-dim MLA passes the strided `kv_nope.split(...)` `v` view directly
    without a zero-width `F.pad` copy; mismatched dims zero-pad `v`."""
    num_tokens, num_heads = 4, 2
    qk_nope, qk_rope, v_dim = dims
    qk_dim = qk_nope + qk_rope
    captured: dict[str, torch.Tensor] = {}

    def fake_kernel(**kwargs):
        captured["v"] = kwargs["v"]
        return torch.empty_like(kwargs["q"])

    backend = _build_backend(dims, kernel=fake_kernel)
    kv_nope = torch.randn(num_tokens, num_heads, qk_nope + v_dim)
    _, v = kv_nope.split([qk_nope, v_dim], dim=-1)
    assert not v.is_contiguous()
    assert v.stride() == (num_heads * (qk_nope + v_dim), qk_nope + v_dim, 1)

    q = torch.randn(num_tokens, num_heads, qk_dim)
    k = torch.randn(num_tokens, num_heads, qk_dim)
    backend._flash_attn_varlen_diff_headdims(q=q, k=k, v=v)

    passed_v = captured["v"]
    if qk_dim == v_dim:
        assert passed_v is v
        assert passed_v.data_ptr() == v.data_ptr()
        assert passed_v.stride() == v.stride()
    else:
        assert passed_v is not v
        assert passed_v.shape == (num_tokens, num_heads, qk_dim)
        assert torch.equal(passed_v[..., :v_dim], v)
        assert torch.equal(
            passed_v[..., v_dim:], torch.zeros(num_tokens, num_heads, qk_dim - v_dim)
        )


def _cuda_fa2_skip_reason() -> str | None:
    if not current_platform.is_cuda() or not torch.cuda.is_available():
        return "requires CUDA"
    if not is_flash_attn_varlen_func_available() or not is_fa_version_supported(2):
        return "requires CUDA FA2"
    return None


_CUDA_FA2_SKIP = _cuda_fa2_skip_reason()


@pytest.mark.skipif(_CUDA_FA2_SKIP is not None, reason=_CUDA_FA2_SKIP or "")
def test_cuda_fa2_strided_v_and_inplace_out_parity():
    """Real CUDA FA2 must match contiguous `v` numerically on the strided
    `kv_nope.split(...)` view, both for `return_softmax_lse=True` and in-place
    `out=` writes."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    num_heads, qk_nope, qk_rope, v_dim = 4, 64, 64, 128
    qk_dim = qk_nope + qk_rope

    vllm_config = VllmConfig(attention_config=AttentionConfig(flash_attn_version=2))
    with set_current_vllm_config(vllm_config):
        backend = FlashAttnPrefillBackend(
            num_heads=num_heads,
            scale=qk_dim**-0.5,
            kv_lora_rank=256,
            qk_nope_head_dim=qk_nope,
            qk_rope_head_dim=qk_rope,
            v_head_dim=v_dim,
            vllm_config=vllm_config,
        )
    assert backend.vllm_flash_attn_version == 2
    assert backend.requires_v_padding is False
    assert backend.supports_out() is True

    cu_seqlens_q = torch.tensor([0, 17, 48], dtype=torch.int32, device=device)
    cu_seqlens_k = torch.tensor([0, 64, 192], dtype=torch.int32, device=device)
    q = torch.randn(48, num_heads, qk_dim, dtype=torch.bfloat16, device=device)
    k = torch.randn(192, num_heads, qk_dim, dtype=torch.bfloat16, device=device)
    kv_nope = torch.randn(
        192, num_heads, qk_nope + v_dim, dtype=torch.bfloat16, device=device
    )
    _, v = kv_nope.split([qk_nope, v_dim], dim=-1)
    assert not v.is_contiguous()
    assert v.stride(-1) == 1

    fa_kwargs: dict[str, Any] = dict(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=31,
        max_seqlen_k=128,
        softmax_scale=backend.scale,
        causal=False,
    )

    strided_res = backend._flash_attn_varlen_diff_headdims(
        q=q, k=k, v=v, return_softmax_lse=True, **fa_kwargs
    )
    contig_res = backend._flash_attn_varlen_diff_headdims(
        q=q, k=k, v=v.contiguous(), return_softmax_lse=True, **fa_kwargs
    )
    assert isinstance(strided_res, tuple) and isinstance(contig_res, tuple)
    out_strided, lse_strided = strided_res
    out_contig, lse_contig = contig_res
    assert torch.isfinite(out_strided).all()
    torch.testing.assert_close(out_strided, out_contig, atol=0.0, rtol=0.0)
    torch.testing.assert_close(lse_strided, lse_contig, atol=0.0, rtol=0.0)

    out_buf = torch.full_like(q, float("nan"))
    out_inplace = backend._flash_attn_varlen_diff_headdims(
        q=q, k=k, v=v, return_softmax_lse=False, out=out_buf, **fa_kwargs
    )
    assert isinstance(out_inplace, torch.Tensor)
    assert out_inplace.data_ptr() == out_buf.data_ptr()
    torch.testing.assert_close(out_inplace, out_contig, atol=0.0, rtol=0.0)
