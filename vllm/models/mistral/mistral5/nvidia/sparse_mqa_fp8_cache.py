# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Writer of the FP8 sparse MQA KV cache (`kv_cache_dtype="fp8_ds_mla"`).

Each token is stored as a 528-byte row
`[K e4m3 (256) | V e4m3 (256) | 4 fp32 scales]`,
with one power-of-two scale per 128 values.
"""

import math

import torch

from vllm.triton_utils import tl, triton

FP8_ROW_BYTES = 528
_HEAD_SIZE = 256
_GROUP = 128


@triton.jit
def _write_fp8_rows_kernel(
    key_ptr: tl.tensor,
    value_ptr: tl.tensor,
    key_stride: tl.tensor,
    value_stride: tl.tensor,
    cache_ptr: tl.tensor,
    block_stride: tl.tensor,
    slot_mapping_ptr: tl.tensor,
    block_size: tl.tensor,
    amax_floor: tl.tensor,
    HEAD_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    row = (
        cache_ptr
        + (slot // block_size) * block_stride
        + (slot % block_size) * ROW_BYTES
    )
    scales = (row + 2 * HEAD_SIZE).to(tl.pointer_type(tl.float32))
    cols = tl.arange(0, GROUP)
    for part in tl.static_range(2):
        if part == 0:
            src = key_ptr + token * key_stride
        else:
            src = value_ptr + token * value_stride
        for group in tl.static_range(HEAD_SIZE // GROUP):
            x = tl.load(src + group * GROUP + cols).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=0), amax_floor.to(tl.float32))
            scale = amax / 448.0
            tl.static_assert(scale.dtype == tl.float32)
            scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
                tl.float32, bitcast=True
            )
            quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
            quant = tl.clamp(x * quant_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(
                row + part * HEAD_SIZE + group * GROUP + cols,
                quant.to(tl.uint8, bitcast=True),
            )
            tl.store(scales + part * (HEAD_SIZE // GROUP) + group, scale)


def write_fp8_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Quantize `key` and `value` ([tokens, 256], 16-bit) into 528-byte rows."""
    if not torch.compiler.is_compiling():
        assert math.isfinite(scale_floor) and scale_floor >= 0.0, (
            f"Expected finite non-negative scale_floor, got {scale_floor!r}"
        )
    assert cache.dtype == torch.uint8 and cache.shape[-1] == FP8_ROW_BYTES, (
        f"Expected uint8 rows of {FP8_ROW_BYTES} bytes, got {cache.dtype} "
        f"{list(cache.shape)}"
    )
    assert cache.stride(1) == FP8_ROW_BYTES and cache.stride(2) == 1, (
        f"Rows of a block must be contiguous, got strides {cache.stride()}"
    )
    assert key.shape[-1] == value.shape[-1] == _HEAD_SIZE, (
        f"Expected K and V of {_HEAD_SIZE} values, got {key.shape} and {value.shape}"
    )
    key, value = key.reshape(-1, _HEAD_SIZE), value.reshape(-1, _HEAD_SIZE)
    assert key.stride(-1) == 1 and value.stride(-1) == 1, (
        "K and V rows must be contiguous"
    )
    num_tokens = slot_mapping.shape[0]
    if num_tokens == 0:
        return
    _write_fp8_rows_kernel[(num_tokens,)](
        key,
        value,
        key.stride(0),
        value.stride(0),
        cache,
        cache.stride(0),
        slot_mapping,
        cache.shape[1],
        448.0 * float(scale_floor),
        HEAD_SIZE=_HEAD_SIZE,
        GROUP=_GROUP,
        ROW_BYTES=FP8_ROW_BYTES,
        num_warps=1,
    )
