# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Store kernel for the octave3_mla KV cache (layout in `__init__`)."""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.octave_mla import SCALE_GROUP, rotation, row_bytes


@triton.jit
def lut3(code):
    return tl.where(
        code < 4,
        tl.where(
            code < 2,
            tl.where(code == 0, -127.0, -79.0),
            tl.where(code == 2, -45.0, -14.0),
        ),
        tl.where(
            code < 6, tl.where(code == 4, 14.0, 45.0), tl.where(code == 6, 79.0, 127.0)
        ),
    )


@triton.jit
def _octave3_mla_store_kernel(
    kv_ptr,  # [num_tokens, LATENT] fp32, already rotated
    pe_ptr,  # [num_tokens, ROPE] rope dims (unused when ROPE == 0)
    slot_mapping_ptr,
    cache_ptr,
    kv_stride_token,
    pe_stride_token,
    num_slots,
    block_size,
    block_stride_rows,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    GROUP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0 or slot >= num_slots:
        return
    NG: tl.constexpr = LATENT // GROUP
    x = tl.load(
        kv_ptr
        + token * kv_stride_token
        + tl.arange(0, NG)[:, None] * GROUP
        + tl.arange(0, GROUP)[None, :]
    )
    ss = tl.sum(x * x, axis=1)
    rms = tl.maximum(tl.sqrt(ss / GROUP), 1e-12)
    # Nearest Lloyd-Max code of x / rms on the N(0, 1) table (x 59 as int8).
    y = x / rms[:, None] * 59.0
    code = (
        (y > -103.0).to(tl.int32)
        + (y > -62.0).to(tl.int32)
        + (y > -29.5).to(tl.int32)
        + (y > 0.0).to(tl.int32)
        + (y > 29.5).to(tl.int32)
        + (y > 62.0).to(tl.int32)
        + (y > 103.0).to(tl.int32)
    )
    dot = tl.sum(x * lut3(code), axis=1)
    scale = tl.where(dot > 0, ss / tl.maximum(dot, 1e-30), 0.0)  # x . x_hat = |x|^2

    row_idx = (slot // block_size) * block_stride_rows + slot % block_size
    row = cache_ptr + row_idx * ROW_BYTES
    # ROCM_OCTAVE 3-bit packing: a 2-bit plane (uint32 per 16 dims, dim 4 i + b
    # at bits 8 b + 2 i) then a 1-bit plane (uint32 per 32 dims, dim 4 i + b at
    # bit 8 b + i); code = lo + 4 * hi.
    flat = tl.reshape(code, (LATENT,))
    lo = tl.reshape(flat & 3, (LATENT // 16, 16))
    d16 = tl.arange(0, 16)[None, :]
    w2 = tl.sum(lo << (8 * (d16 % 4) + 2 * (d16 // 4)), axis=1)
    hi = tl.reshape(flat >> 2, (LATENT // 32, 32))
    d32 = tl.arange(0, 32)[None, :]
    w1 = tl.sum(hi << (8 * (d32 % 4) + d32 // 4), axis=1)
    rp = row.to(tl.pointer_type(tl.int32))
    tl.store(rp + tl.arange(0, LATENT // 16), w2)
    tl.store(rp + LATENT // 16 + tl.arange(0, LATENT // 32), w1)
    sp = (row + 3 * (LATENT // 8)).to(tl.pointer_type(tl.float16))
    tl.store(sp + tl.arange(0, NG), scale.to(tl.float16))
    if ROPE > 0:
        pe_offs = token * pe_stride_token + tl.arange(0, ROPE)
        pe = tl.load(pe_ptr + pe_offs).to(tl.float32)
        pe_scale = tl.maximum(tl.max(tl.abs(pe), axis=0) / 448.0, 1e-30)
        pe_row = row + 3 * (LATENT // 8) + 2 * NG
        tl.store(
            pe_row + tl.arange(0, ROPE),
            (pe / pe_scale).to(tl.float8e4nv).to(tl.uint8, bitcast=True),
        )
        tl.store((pe_row + ROPE).to(tl.pointer_type(tl.float32)), pe_scale)


def store_octave3_mla(
    kv_c_normed: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache: torch.Tensor,
    k_pe: torch.Tensor | None = None,
) -> None:
    """Rotate, quantize and write the latent (and fp8 rope dims, if any) into
    the paged uint8 cache (`[num_blocks, block_size, row_bytes]`, block stride
    may exceed a block)."""
    num_tokens, latent = kv_c_normed.shape
    if num_tokens == 0:
        return
    rope = 0 if k_pe is None else k_pe.shape[-1]
    if k_pe is None or rope == 0:
        k_pe = None
    else:
        k_pe = k_pe.reshape(num_tokens, rope)
        assert k_pe.stride(1) == 1
    pitch = row_bytes(latent + rope)
    num_blocks, block_size, width = cache.shape
    assert width == pitch and cache.stride()[1:] == (pitch, 1)
    assert cache.stride(0) % pitch == 0
    kv_rot = kv_c_normed.float() @ rotation(latent, kv_c_normed.device)
    _octave3_mla_store_kernel[(num_tokens,)](
        kv_rot,
        kv_rot if k_pe is None else k_pe,
        slot_mapping,
        cache,
        kv_rot.stride(0),
        0 if k_pe is None else k_pe.stride(0),
        num_blocks * block_size,
        block_size,
        cache.stride(0) // pitch,
        LATENT=latent,
        ROPE=rope,
        GROUP=SCALE_GROUP,
        ROW_BYTES=pitch,
        num_warps=4,
    )
