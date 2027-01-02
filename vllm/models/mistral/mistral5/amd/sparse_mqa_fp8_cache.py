# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse MQA cache writes on gfx950: BF16 or OCP E4M3 with FP32 scales."""

import math

import torch

from vllm.triton_utils import tl, triton

FP8_ROW_BYTES = 528
HEAD_SIZE = 256
GROUP_SIZE = 128
_D = tl.constexpr(HEAD_SIZE)
_GROUP = tl.constexpr(GROUP_SIZE)
_FP8_BYTES = tl.constexpr(FP8_ROW_BYTES)


@triton.jit
def _pow2_scale(amax, floor, FP8_MAX: tl.constexpr):
    scale = tl.maximum(amax, floor) / FP8_MAX
    scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
        tl.float32, bitcast=True
    )
    return scale, tl.where(scale > 0, 1.0 / scale, 0.0)


@triton.jit
def _write_rows(
    key,
    value,
    cache,
    slots,
    key_stride,
    value_stride,
    block_stride,
    amax_floor,
    PAGE_SIZE: tl.constexpr,
    FP8: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + token).to(tl.int64)
    if slot < 0:
        return
    block = slot // PAGE_SIZE
    row_in_block = slot % PAGE_SIZE
    if FP8:
        row = cache + block * block_stride + row_in_block * _FP8_BYTES
        scale_ptr = (row + 2 * _D).to(tl.pointer_type(tl.float32))
        cols = tl.arange(0, _GROUP)
        for group in tl.static_range(4):
            if group < 2:
                src = key + token * key_stride
            else:
                src = value + token * value_stride
            x = tl.load(src + group % 2 * _GROUP + cols).to(tl.float32)
            scale, inv = _pow2_scale(tl.max(tl.abs(x), 0), amax_floor, 448.0)
            q = tl.clamp(x * inv, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(row + group * _GROUP + cols, q.to(tl.uint8, bitcast=True))
            tl.store(scale_ptr + group, scale)
    else:
        row = cache + block * block_stride + row_in_block * (2 * _D)
        cols = tl.arange(0, _D)
        tl.store(row + cols, tl.load(key + token * key_stride + cols))
        tl.store(row + _D + cols, tl.load(value + token * value_stride + cols))


def _write_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    fp8: bool,
    scale_floor: float = 0.0,
) -> None:
    key, value = key.reshape(-1, HEAD_SIZE), value.reshape(-1, HEAD_SIZE)
    row_width = FP8_ROW_BYTES if fp8 else 2 * HEAD_SIZE
    assert cache.dtype == (torch.uint8 if fp8 else torch.bfloat16)
    assert cache.ndim == 3 and cache.shape[2] == row_width
    assert cache.stride(1) == row_width and cache.stride(2) == 1
    assert key.stride(-1) == value.stride(-1) == slot_mapping.stride(0) == 1
    num_tokens = slot_mapping.numel()
    assert num_tokens <= min(key.shape[0], value.shape[0])
    if num_tokens:
        _write_rows[(num_tokens,)](
            key,
            value,
            cache,
            slot_mapping,
            key.stride(0),
            value.stride(0),
            cache.stride(0),
            scale_floor * 448.0,
            PAGE_SIZE=cache.shape[1],
            FP8=fp8,
            num_warps=1,
        )


def write_fp8_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Write 528-byte rows: [K (256) | V (256) | four FP32 power-of-two scales]."""
    if not math.isfinite(scale_floor) or scale_floor < 0:
        raise ValueError(f"Expected a finite nonnegative scale floor: {scale_floor}")
    _write_cache(key, value, cache, slot_mapping, fp8=True, scale_floor=scale_floor)


def write_bf16_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write BF16 [K (256) | V (256)] rows."""
    _write_cache(key, value, cache, slot_mapping, fp8=False)
