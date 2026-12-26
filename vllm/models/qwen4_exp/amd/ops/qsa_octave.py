# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dequantize Octave KV cache pages to BF16 (the rotated space) for prefill.

QSA prefill reads each selected row once per query and query head; packed rows
would be unpacked thousands of times per chunk. A prefill step instead expands
its requests' pages once and attends to them with the BF16 QSA kernel.

Row layout (vllm/v1/attention/ops/rocm_octave.py): dim d of a 4-bit plane is
nibble (d >> 2) & 1 of byte d & 3 of word d >> 3; of a 3-bit plane, bits
2 ((d >> 2) & 3) of byte d & 3 of 2-bit word d >> 4 plus bit (d >> 2) & 7 of
byte d & 3 of 1-bit word d >> 5. Values are LUT[code] * scale / 64.
"""

import torch

from vllm.triton_utils import tl, triton

_LUT_ONE = tl.constexpr(64.0)


@triton.jit
def _lut_val(c, BITS: tl.constexpr):
    """int8 codebook value of code c; both codebooks are antisymmetric
    (LUT[c] = -LUT[last - c]), so only the negative half is tabled."""
    if BITS == 3:
        m = tl.where(c < 4, c, 7 - c)
        v = tl.where(
            m < 2, tl.where(m < 1, -127.0, -79.0), tl.where(m < 3, -45.0, -14.0)
        )
        return tl.where(c < 4, v, -v)
    m = tl.where(c < 8, c, 15 - c)
    v = tl.where(
        m < 4,
        tl.where(m < 2, tl.where(m < 1, -126.0, -95.0), tl.where(m < 3, -74.0, -58.0)),
        tl.where(m < 6, tl.where(m < 5, -43.0, -30.0), tl.where(m < 7, -18.0, -6.0)),
    )
    return tl.where(c < 8, v, -v)


@triton.jit
def _dim_codes(
    row,
    dims,
    valid,
    OFF: tl.constexpr,
    NDIMS: tl.constexpr,
    BITS: tl.constexpr,
    DBASE: tl.constexpr,
):
    """Codes of dims [1, D] of a plane of NDIMS dims at byte OFF (dim DBASE is
    its first), for rows [N, 1]; -1 outside the plane."""
    rel = dims - DBASE
    inside = valid & (rel >= 0) & (rel < NDIMS)
    rel = tl.maximum(rel, 0)
    byte = 8 * (rel & 3)
    if BITS == 4:
        w = tl.load(
            (row + OFF + 4 * (rel >> 3)).to(tl.pointer_type(tl.int32)),
            mask=inside,
            other=0,
        )
        c = (w >> (byte + 4 * ((rel >> 2) & 1))) & 15
    else:
        lo = tl.load(
            (row + OFF + 4 * (rel >> 4)).to(tl.pointer_type(tl.int32)),
            mask=inside,
            other=0,
        )
        hi = tl.load(
            (row + OFF + NDIMS // 4 + 4 * (rel >> 5)).to(tl.pointer_type(tl.int32)),
            mask=inside,
            other=0,
        )
        c = ((lo >> (byte + 2 * ((rel >> 2) & 3))) & 3) | (
            ((hi >> (byte + ((rel >> 2) & 7))) & 1) << 2
        )
    return tl.where(inside, c, -1)


@triton.jit
def _octave_dequant_kernel(
    cache_ptr,
    block_table_ptr,
    k_out_ptr,
    v_out_ptr,
    stride_c_block,
    stride_c_head,
    stride_c_token,
    stride_table_req,
    first_req,
    num_cache_blocks,
    pages_per_req,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KR: tl.constexpr,
    VB: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Rows ROWS t .. of logical page p of prefill request r -> temp page
    r * pages_per_req + p. grid (requests, pages_per_req * row tiles, heads)."""
    OFF_KN: tl.constexpr = KR // 2
    KN: tl.constexpr = HEAD_DIM - KR
    OFF_V: tl.constexpr = OFF_KN + KN * 3 // 8
    OFF_SC: tl.constexpr = OFF_V + HEAD_DIM * VB // 8
    NKS: tl.constexpr = 4 if KR > 0 else 1
    TILES: tl.constexpr = triton.cdiv(PAGE_SIZE, ROWS)
    r = tl.program_id(0)
    page = tl.program_id(1) // TILES
    tile = tl.program_id(1) % TILES
    head = tl.program_id(2)
    pb = tl.load(
        block_table_ptr
        + (first_req + r) * stride_table_req
        + tl.minimum(page, PAGE_TABLE_WIDTH - 1)
    )
    if (page >= PAGE_TABLE_WIDTH) | (pb < 0) | (pb >= num_cache_blocks):
        return
    toks = tile * ROWS + tl.arange(0, ROWS)
    valid = (toks < PAGE_SIZE)[:, None]
    r2 = (
        cache_ptr
        + pb.to(tl.int64) * stride_c_block
        + head * stride_c_head
        + toks.to(tl.int64) * stride_c_token
    )[:, None]
    d2 = tl.arange(0, HEAD_DIM)[None, :]
    kv = _lut_val(_dim_codes(r2, d2, valid, OFF_KN, KN, 3, KR), 3)
    if KR > 0:
        kv = tl.where(d2 < KR, _lut_val(_dim_codes(r2, d2, valid, 0, KR, 4, 0), 4), kv)
        ks_ptr = r2 + OFF_SC + 2 * (d2 // 64)
    else:
        ks_ptr = r2 + OFF_SC + 0 * d2
    ks = tl.load(ks_ptr.to(tl.pointer_type(tl.float16)), mask=valid, other=0.0)
    vv = _lut_val(_dim_codes(r2, d2, valid, OFF_V, HEAD_DIM, VB, 0), VB)
    vs = tl.load(
        (r2 + OFF_SC + 2 * NKS).to(tl.pointer_type(tl.float16)), mask=valid, other=0.0
    )
    out_rows = ((r * pages_per_req + page) * PAGE_SIZE + toks).to(tl.int64)
    o = (out_rows[:, None] * NUM_KV_HEADS + head) * HEAD_DIM + d2
    scale = 1.0 / _LUT_ONE
    tl.store(
        k_out_ptr + o,
        (kv * ks.to(tl.float32) * scale).to(k_out_ptr.dtype.element_ty),
        mask=valid,
    )
    tl.store(
        v_out_ptr + o,
        (vv * vs.to(tl.float32) * scale).to(v_out_ptr.dtype.element_ty),
        mask=valid,
    )


def octave_prefill_cache(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    first_req: int,
    num_reqs: int,
    max_seq_len: int,
    fmt,
    signs: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BF16 K/V pages (original space) of requests first_req .. + num_reqs and
    a block table addressing them: ([pages, page, heads, D] K, V, table).
    Rows of the table outside those requests are -1."""
    num_blocks, num_kv_heads, page_size, _ = cache.shape
    head_dim = fmt.head_size
    pages_per_req = triton.cdiv(max_seq_len, page_size)
    rows = num_reqs * pages_per_req * page_size
    k = torch.empty(rows, num_kv_heads, head_dim, dtype=dtype, device=cache.device)
    v = torch.empty_like(k)
    rows_tile = 64
    _octave_dequant_kernel[
        (num_reqs, pages_per_req * triton.cdiv(page_size, rows_tile), num_kv_heads)
    ](
        cache,
        block_table,
        k,
        v,
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        block_table.stride(0),
        first_req,
        num_blocks,
        pages_per_req,
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=block_table.shape[1],
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        KR=0 if fmt.compact else fmt.rope_dim,
        VB=fmt.v_bits,
        ROWS=rows_tile,
        num_warps=4,
    )
    torch.ops._C.octave_rotate(k, signs, not fmt.compact, True)
    torch.ops._C.octave_rotate(v, signs, False, True)
    table = torch.full_like(block_table, -1)
    width = min(pages_per_req, block_table.shape[1])
    ids = torch.arange(
        num_reqs * pages_per_req, device=cache.device, dtype=block_table.dtype
    ).view(num_reqs, pages_per_req)
    table[first_req : first_req + num_reqs, :width] = ids[:, :width]
    shape = (num_reqs * pages_per_req, page_size, num_kv_heads, head_dim)
    return k.view(shape), v.view(shape), table
