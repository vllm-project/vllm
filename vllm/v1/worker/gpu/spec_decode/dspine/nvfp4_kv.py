# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 QSA KV row reader for DSpine2."""

from __future__ import annotations

import torch

from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import _load_qat_rows
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim


@triton.jit
def _read_qsa_nvfp4_rows_kernel(
    cache_ptr,
    page_ptr,
    token_ptr,
    valid_ptr,
    k_out_ptr,
    v_out_ptr,
    stride_cache_page,
    stride_cache_token,
    stride_cache_head,
    stride_out_req,
    stride_out_key,
    stride_out_head,
    num_keys,
    CACHE_HEAD_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    NATIVE_E2M1: tl.constexpr,
):
    req = tl.program_id(0)
    block = tl.program_id(1)
    head = tl.program_id(2)
    cols = block * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    mask = cols < num_keys
    offsets = req * num_keys + cols
    page = tl.load(page_ptr + offsets, mask=mask, other=0).to(tl.int64)
    token = tl.load(token_ptr + offsets, mask=mask, other=0).to(tl.int64)
    valid = tl.load(valid_ptr + offsets, mask=mask, other=0) != 0
    row_ptrs = (
        cache_ptr
        + page * stride_cache_page
        + token * stride_cache_token
        + head * stride_cache_head
    )
    k_even, k_odd = _load_qat_rows(row_ptrs, valid, HEAD_DIM, NATIVE_E2M1)
    v_even, v_odd = _load_qat_rows(
        row_ptrs + CACHE_HEAD_SIZE, valid, HEAD_DIM, NATIVE_E2M1
    )

    pairs = tl.arange(0, HEAD_DIM // 2)
    base = (
        req * stride_out_req
        + cols[:, None] * stride_out_key
        + head * stride_out_head
    )
    even_ptrs = base + 2 * pairs[None, :]
    out_mask = mask[:, None]
    tl.store(k_out_ptr + even_ptrs, k_even.to(tl.bfloat16), mask=out_mask)
    tl.store(k_out_ptr + even_ptrs + 1, k_odd.to(tl.bfloat16), mask=out_mask)
    tl.store(v_out_ptr + even_ptrs, v_even.to(tl.bfloat16), mask=out_mask)
    tl.store(v_out_ptr + even_ptrs + 1, v_odd.to(tl.bfloat16), mask=out_mask)


def _dequantize_nvfp4_rows_torch(
    raw: torch.Tensor, head_dim: int
) -> torch.Tensor:
    """Reference decode of `_store_qat_row` rows (CPU or GPU)."""
    cache_head_size = raw.shape[-1]
    assert cache_head_size == head_dim // 2 + head_dim // 16
    packed = raw[..., : head_dim // 2].to(torch.int32)
    scales = raw[..., head_dim // 2 :].contiguous().view(torch.float8_e4m3fn).float()
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=raw.device,
    )
    low = lut[(packed & 0xF).long()]
    high = lut[(packed >> 4).long()]
    values = torch.stack((low, high), dim=-1).reshape(
        *raw.shape[:-1], head_dim
    )
    return (values * scales.repeat_interleave(16, dim=-1)).to(torch.bfloat16)


def _read_qsa_nvfp4_rows_torch(
    cache: torch.Tensor,
    page: torch.Tensor,
    token: torch.Tensor,
    valid: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache_head_size = nvfp4_kv_cache_full_dim(head_dim)
    rows = cache.transpose(1, 2)[page, token].masked_fill(
        ~valid[..., None, None], 0
    )
    key = _dequantize_nvfp4_rows_torch(
        rows[..., :cache_head_size], head_dim
    )
    value = _dequantize_nvfp4_rows_torch(
        rows[..., cache_head_size:], head_dim
    )
    return key, value


def read_qsa_nvfp4_rows(
    cache: torch.Tensor,
    page: torch.Tensor,
    token: torch.Tensor,
    valid: torch.Tensor,
    *,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather physical QSA rows and dequantize NVFP4 K/V to BF16."""
    num_reqs, num_keys = page.shape
    cache_head_size = nvfp4_kv_cache_full_dim(head_dim)
    if (
        cache.ndim != 4
        or cache.dtype != torch.uint8
        or cache.shape[1] != num_kv_heads
        or cache.shape[-1] != 2 * cache_head_size
    ):
        raise ValueError(
            "Expected NVFP4 QSA cache [pages, heads, tokens, 2*packed_head]."
        )
    if not cache.is_cuda:
        return _read_qsa_nvfp4_rows_torch(
            cache, page, token, valid, head_dim
        )
    if head_dim != 256:
        raise NotImplementedError("NVFP4 QSA reader requires head_dim=256.")
    page = page.contiguous()
    token = token.contiguous()
    valid = valid.contiguous()
    key = torch.empty(
        (num_reqs, num_keys, num_kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=cache.device,
    )
    value = torch.empty_like(key)
    block_rows = 16
    grid = (
        num_reqs,
        triton.cdiv(num_keys, block_rows),
        num_kv_heads,
    )
    _read_qsa_nvfp4_rows_kernel[grid](
        cache,
        page,
        token,
        valid,
        key,
        value,
        cache.stride(0),
        cache.stride(2),
        cache.stride(1),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        num_keys,
        CACHE_HEAD_SIZE=cache_head_size,
        HEAD_DIM=head_dim,
        BLOCK_ROWS=block_rows,
        NATIVE_E2M1=current_platform.has_device_capability(100),
        num_warps=4,
    )
    return key, value


__all__ = [
    "read_qsa_nvfp4_rows",
    "_dequantize_nvfp4_rows_torch",
    "_read_qsa_nvfp4_rows_torch",
]
