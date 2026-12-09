# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Portable Triton NVFP4 K/V page codec for MiniMax-M3 on ROCm (gfx1250).

Same page bytes as the gfx950 FlyDSL kernels (see
`tests/kernels/attention/minimax_m3_nvfp4_ref.py`): a 128-token page is
`[K side | V side]`; a side holds every KV head's e2m1 data (8192 B per head)
and then every head's e4m3 block scales (1024 B per head). K data is
token-major with swizzled scales, V data is token-octet-major (a byte holds
two consecutive tokens of one dim) with `[group][token]` scales.

`nvfp4_k_tile` / `nvfp4_v_tile` decode a page into the tiles the Triton sparse
attention kernels multiply; `minimax_m3_nvfp4_kv_insert` quantizes K / V into
the pages with the same math as the reference (bit-exact).
"""

import torch

from vllm.triton_utils import tl, triton

BLOCK = 128
HEAD_DIM = 128
HEAD_DATA_BYTES = BLOCK * HEAD_DIM // 2  # 8192
HEAD_SCALE_BYTES = BLOCK * HEAD_DIM // 16  # 1024
HEAD_BYTES = HEAD_DATA_BYTES + HEAD_SCALE_BYTES  # 9216
# The same sizes as constexprs, for use inside the jitted tile decoders.
_BLOCK_C = tl.constexpr(BLOCK)
_HEAD_DIM_C = tl.constexpr(HEAD_DIM)
_HEAD_DATA_C = tl.constexpr(HEAD_DATA_BYTES)
_HEAD_SCALE_C = tl.constexpr(HEAD_SCALE_BYTES)
_HEAD_BYTES_C = tl.constexpr(HEAD_BYTES)


@triton.jit
def _e4m3_value(b):
    """Non-negative e4m3fn byte (int32) -> fp32, without fp8 hardware types."""
    e = (b >> 3) & 15
    m = (b & 7).to(tl.float32)
    normal = (1.0 + m * 0.125) * tl.exp2((e - 7).to(tl.float32))
    return tl.where(e == 0, m * 0.001953125, normal)  # subnormal: m * 2^-9


# The tile decoders return fp16 in units of 2^-14: placing an e2m1 nibble's
# three magnitude bits as an fp16 exponent/mantissa gives e2m1 * 2^-14 exactly
# (e = 0 lands on the fp16 subnormals), and e2m1 x e4m3 x 2^-14 stays exact in
# fp16 (<= 6 significant bits, >= 2^-24). Callers fold this factor into a
# scalar scale.
NVFP4_TILE_UNIT = tl.constexpr(2.0**14)


@triton.jit
def _fp4_pairs_f16(data):
    """uint8 `[..., n]` -> fp16 `[..., n, 2]` (low, high nibble) in 2^-14 units."""
    b = data.to(tl.int16)
    lo = ((b & 7) << 9) | ((b & 8) << 12)
    hi = ((b & 0x70) << 5) | ((b & 0x80) << 8)
    return tl.join(lo.to(tl.float16, bitcast=True), hi.to(tl.float16, bitcast=True))


@triton.jit
def _scaled(values, scale_bytes):
    """fp16 e2m1 values x e4m3 scale bytes (broadcast alike); exact in fp16."""
    return values * scale_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float16)


@triton.jit
def nvfp4_k_tile(page_ptr, kh, num_kv_heads, tok_mask):
    """K of head `kh` as fp16 `[D, N]` (dims x tokens, `NVFP4_TILE_UNIT` units,
    no global scale) from a page base pointer. `tok_mask` `[N]` zeroes tokens
    outside the sequence. Each token's 64 data bytes are contiguous
    (d = 2 * byte + nibble).
    """
    t = tl.arange(0, _BLOCK_C)
    j = tl.arange(0, _HEAD_DIM_C // 2)
    data = tl.load(page_ptr + kh * _HEAD_DATA_C + t[:, None] * 64 + j[None, :])
    values = tl.reshape(_fp4_pairs_f16(data), (_BLOCK_C, _HEAD_DIM_C))
    g = tl.arange(0, 8)[None, :]
    r = t % 32
    n = 4 * (r // 8) + r % 4
    sb = (
        ((((t // 32) * 4)[:, None] + g // 2) * 16 + n[:, None]) * 2
        + ((r % 8) // 4)[:, None]
    ) * 2 + g % 2
    s = tl.load(
        page_ptr + num_kv_heads * _HEAD_DATA_C + kh * _HEAD_SCALE_C + sb,
        mask=tok_mask[:, None],
        other=0,
    )
    s = tl.reshape(tl.broadcast_to(s[:, :, None], (_BLOCK_C, 8, 16)), (_BLOCK_C, 128))
    return tl.trans(_scaled(values, s))


@triton.jit
def nvfp4_v_tile(page_ptr, kh, num_kv_heads, tok_mask):
    """V of head `kh` as fp16 `[N, D]` (tokens x dims, `NVFP4_TILE_UNIT` units,
    no global scale) from a page base pointer. A token octet's 512 data bytes are
    contiguous (4 bytes per dim, two tokens per byte), read here as `[D, 16, 4]`.
    """
    side = page_ptr + num_kv_heads * _HEAD_BYTES_C
    d = tl.arange(0, _HEAD_DIM_C)[:, None, None]
    o = tl.arange(0, _BLOCK_C // 8)[None, :, None]
    i = tl.arange(0, 4)[None, None, :]
    data = tl.load(side + kh * _HEAD_DATA_C + o * 512 + d * 4 + i)
    # [D, N] with t = 8 * octet + 2 * byte + nibble
    values = tl.reshape(_fp4_pairs_f16(data), (_HEAD_DIM_C, _BLOCK_C))
    t = tl.arange(0, _BLOCK_C)[None, :]
    g = tl.arange(0, 8)[:, None]
    s = tl.load(
        side + num_kv_heads * _HEAD_DATA_C + kh * _HEAD_SCALE_C + g * _BLOCK_C + t,
        mask=tok_mask[None, :],
        other=0,
    )
    s = tl.reshape(tl.broadcast_to(s[:, None, :], (8, 16, _BLOCK_C)), (128, _BLOCK_C))
    return tl.trans(_scaled(values, s))


@triton.jit
def _e4m3_rne_byte(x):
    """fp32 in [0, 448] -> e4m3fn byte, round to nearest even (integer math)."""
    bits = x.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 255
    man = bits & 0x7FFFFF
    # Normal e4m3 (unbiased exponent >= -6): keep 3 mantissa bits.
    m3 = man >> 20
    rem = man & 0xFFFFF
    up = (rem > 0x80000) | ((rem == 0x80000) & ((m3 & 1) == 1))
    normal = ((exp - 127 + 7) << 3) + m3 + up.to(tl.int32)  # carry rolls into exp
    # Subnormal e4m3 (x < 2^-6): x / 2^-9 rounded to nearest even, 0..8.
    y = x * 512.0
    f = tl.floor(y)
    frac = y - f
    fi = f.to(tl.int32)
    sub = fi + ((frac > 0.5) | ((frac == 0.5) & ((fi & 1) == 1))).to(tl.int32)
    return tl.where(exp < 127 - 6, sub, normal)


@triton.jit
def _e2m1_code(y):
    """fp32 -> E2M1 nibble: nearest grid value, ties to the even code, saturating."""
    a = tl.abs(y)
    mag = tl.where(
        a <= 0.25,
        0,
        tl.where(
            a < 0.75,
            1,
            tl.where(
                a <= 1.25,
                2,
                tl.where(
                    a < 1.75,
                    3,
                    tl.where(
                        a <= 2.5, 4, tl.where(a < 3.5, 5, tl.where(a <= 5.0, 6, 7))
                    ),
                ),
            ),
        ),
    )
    sign = (y.to(tl.int32, bitcast=True) >> 31) & 1
    return mag | (sign << 3)


@triton.jit
def _quant_row(x, gs):
    """fp32 `[8, 16]` groups -> (codes int32 `[8, 16]`, scale bytes int32 `[8]`)."""
    inv_gs = 1.0 / gs
    amax = tl.max(tl.abs(x), axis=1)
    sf = tl.minimum(amax * 0.16666667163372040 * inv_gs, 448.0)  # RN_f32(1/6)
    sb = _e4m3_rne_byte(sf)
    sv = _e4m3_value(sb)
    q = tl.where(sv != 0.0, 1.0 / (gs * sv), 0.0)
    return _e2m1_code(x * q[:, None]), sb


@triton.jit
def _nvfp4_kv_insert_kernel(
    k_ptr,  # [n, Hkv, 128] (any strides; last dim contiguous)
    v_ptr,
    slot_ptr,  # [n] int64, < 0 skips
    cache_ptr,  # uint8 pages
    k_scale_ptr,  # fp32 [1]
    v_scale_ptr,
    stride_kn,
    stride_kh,
    stride_vn,
    stride_vh,
    stride_page,
    num_kv_heads,
    ik_ptr,  # [n, 128] index keys (HAS_INDEX)
    islot_ptr,
    icache_ptr,
    stride_ikn,
    stride_ipage,
    HAS_INDEX: tl.constexpr,
):
    tok = tl.program_id(0)
    kh = tl.program_id(1)
    if HAS_INDEX and kh == num_kv_heads:
        _index_insert_token(
            ik_ptr, islot_ptr, icache_ptr, stride_ikn, stride_ipage, tok
        )
        return
    slot = tl.load(slot_ptr + tok)
    if slot < 0:
        return
    page = slot // 128
    t = (slot % 128).to(tl.int32)
    page_ptr = cache_ptr + page.to(tl.int64) * stride_page

    gi = tl.arange(0, 8)
    ei = tl.arange(0, 16)
    dims = gi[:, None] * 16 + ei[None, :]  # [8, 16]

    # ---- K: own 64 data bytes + 8 swizzled scale bytes ----
    k = tl.load(k_ptr + tok * stride_kn + kh * stride_kh + dims).to(tl.float32)
    kc, ksb = _quant_row(k, tl.load(k_scale_ptr).to(tl.float32))
    lo, hi = tl.split(tl.reshape(kc, (64, 2)))
    kbytes = (lo | (hi << 4)).to(tl.uint8)
    tl.store(page_ptr + kh * 8192 + t * 64 + tl.arange(0, 64), kbytes)
    r = t % 32
    n = 4 * (r // 8) + r % 4
    sb_off = ((((t // 32) * 4 + gi // 2) * 16 + n) * 2 + (r % 8) // 4) * 2 + gi % 2
    tl.store(page_ptr + num_kv_heads * 8192 + kh * 1024 + sb_off, ksb.to(tl.uint8))

    # ---- V: one nibble in each of 128 words shared with the token's octet ----
    v = tl.load(v_ptr + tok * stride_vn + kh * stride_vh + dims).to(tl.float32)
    vc, vsb = _quant_row(v, tl.load(v_scale_ptr).to(tl.float32))
    side = page_ptr + num_kv_heads * 9216
    word_ptr = (side + kh * 8192 + (t // 8) * 512 + dims * 4).to(
        tl.pointer_type(tl.int32)
    )
    sh = (t % 8) * 4
    clear = ~(15 << sh)
    # Each token touches only its own nibble, so and-then-or is race free.
    tl.atomic_and(word_ptr, tl.full((8, 16), 0, tl.int32) + clear, sem="relaxed")
    tl.atomic_or(word_ptr, vc << sh, sem="relaxed")
    tl.store(side + num_kv_heads * 8192 + kh * 1024 + gi * 128 + t, vsb.to(tl.uint8))


def minimax_m3_nvfp4_kv_insert(
    k: torch.Tensor,  # [n, Hkv, 128] bf16 (normed + roped)
    v: torch.Tensor,  # [n, Hkv, 128] bf16
    kv_cache: torch.Tensor,  # [blocks, 2*Hkv, 128, 72] uint8
    slot_mapping: torch.Tensor,  # [n] int64
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    index_k: torch.Tensor | None = None,  # [n, 128] bf16 (normed + roped)
    index_cache: torch.Tensor | None = None,  # [blocks, 128, 72] uint8
    index_slot_mapping: torch.Tensor | None = None,  # [n] int64
) -> None:
    """Quantize K / V into NVFP4 pages (FlyDSL byte layout); slots < 0 skip.
    With `index_k`, the same launch also quantizes the index keys into the
    NVFP4 index pages (`minimax_m3_nvfp4_index_insert`)."""
    n, num_kv_heads, head_dim = k.shape
    if n == 0 or kv_cache.numel() == 0:
        if index_k is not None:
            assert index_cache is not None and index_slot_mapping is not None
            minimax_m3_nvfp4_index_insert(index_k, index_cache, index_slot_mapping)
        return
    if index_k is None or index_cache is None or index_cache.numel() == 0:
        has_index = False  # the index arguments below are unused placeholders
        index_k, index_cache, index_slot_mapping = k, kv_cache, slot_mapping
    else:
        has_index = True
        _check_index_insert(index_k, index_cache)
    assert head_dim == HEAD_DIM and v.shape == k.shape
    assert k.stride(2) == 1 and v.stride(2) == 1
    assert kv_cache.dtype == torch.uint8 and kv_cache.shape[1] == 2 * num_kv_heads
    assert kv_cache.stride(0) % 4 == 0
    assert kv_cache.stride(1) == BLOCK * 72 and kv_cache.stride(3) == 1
    _nvfp4_kv_insert_kernel[(n, num_kv_heads + has_index)](
        k,
        v,
        slot_mapping,
        kv_cache,
        k_scale,
        v_scale,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        kv_cache.stride(0),
        num_kv_heads,
        index_k,
        index_slot_mapping,
        index_cache,
        index_k.stride(0),
        index_cache.stride(0),
        HAS_INDEX=has_index,
        num_warps=1,
    )


# ---------------------------------------------------------------------------
# Index-K pages: `[128 tokens x 64 B e2m1][128 tokens x 8 B e4m3 scales]`,
# token-major, no swizzle, no global scale (the FlyDSL index page bytes).
# ---------------------------------------------------------------------------
@triton.jit
def nvfp4_index_tile(page_ptr):
    """A page's index keys as fp16 `[N, D]` (tokens x dims, `NVFP4_TILE_UNIT`
    units): 64 data bytes per token (d = 2 * byte + nibble), then 8 plain e4m3
    group scales per token."""
    t = tl.arange(0, _BLOCK_C)[:, None]
    values = tl.reshape(
        _fp4_pairs_f16(tl.load(page_ptr + t * 64 + tl.arange(0, 64)[None, :])),
        (_BLOCK_C, 128),
    )
    s = tl.load(page_ptr + 8192 + t * 8 + tl.arange(0, 8)[None, :])
    s = tl.reshape(tl.broadcast_to(s[:, :, None], (_BLOCK_C, 8, 16)), (_BLOCK_C, 128))
    return _scaled(values, s)


@triton.jit
def _index_insert_token(k_ptr, slot_ptr, cache_ptr, stride_kn, stride_page, tok):
    slot = tl.load(slot_ptr + tok)
    ok = slot >= 0  # < 0 skips (masked stores, no early return in a helper)
    slot = tl.maximum(slot, 0)
    page = slot // 128
    t = (slot % 128).to(tl.int32)
    page_ptr = cache_ptr + page.to(tl.int64) * stride_page
    gi = tl.arange(0, 8)
    dims = gi[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(k_ptr + tok * stride_kn + dims).to(tl.float32)
    codes, sb = _quant_row(x, 1.0)
    lo, hi = tl.split(tl.reshape(codes, (64, 2)))
    bytes_ = (lo | (hi << 4)).to(tl.uint8)
    tl.store(page_ptr + t * 64 + tl.arange(0, 64), bytes_, mask=ok)
    tl.store(page_ptr + 8192 + t * 8 + gi, sb.to(tl.uint8), mask=ok)


@triton.jit
def _nvfp4_index_insert_kernel(
    k_ptr,  # [n, 128] (last dim contiguous)
    slot_ptr,  # [n] int64, < 0 skips
    cache_ptr,  # uint8 index pages
    stride_kn,
    stride_page,
):
    _index_insert_token(
        k_ptr, slot_ptr, cache_ptr, stride_kn, stride_page, tl.program_id(0)
    )


def _check_index_insert(index_k: torch.Tensor, index_cache: torch.Tensor) -> None:
    assert index_k.shape[1] == HEAD_DIM and index_k.stride(1) == 1
    assert index_cache.dtype == torch.uint8
    assert index_cache.stride(1) == 72 and index_cache.stride(2) == 1


def minimax_m3_nvfp4_index_insert(
    index_k: torch.Tensor,  # [n, 128] bf16 (normed + roped)
    index_cache: torch.Tensor,  # [blocks, 128, 72] uint8
    slot_mapping: torch.Tensor,  # [n] int64
) -> None:
    """Quantize index keys into NVFP4 index pages; slots < 0 skip."""
    n = index_k.shape[0]
    if n == 0 or index_cache.numel() == 0:
        return
    _check_index_insert(index_k, index_cache)
    _nvfp4_index_insert_kernel[(n,)](
        index_k,
        slot_mapping,
        index_cache,
        index_k.stride(0),
        index_cache.stride(0),
        num_warps=1,
    )


@triton.jit
def _nvfp4_kv_dequant_pages_kernel(
    cache_ptr,
    stride_page,
    block_table_ptr,
    stride_bt,
    seq_lens_ptr,
    page_start_ptr,
    out_ptr,
    stride_out_page,
    stride_out_h,
    stride_out_t,
    k_scale_ptr,
    v_scale_ptr,
    num_kv_heads,
    HAS_SCALE: tl.constexpr,
):
    i = tl.program_id(0)  # logical block of the request
    b = tl.program_id(1)
    kh = tl.program_id(2)
    if i >= (tl.load(seq_lens_ptr + b) + _BLOCK_C - 1) // _BLOCK_C:
        return
    page = tl.load(block_table_ptr + b * stride_bt + i).to(tl.int64)
    base = cache_ptr + page * stride_page
    every = tl.full((_BLOCK_C,), 1, tl.int1)
    k = nvfp4_k_tile(base, kh, num_kv_heads, every).to(tl.float32)  # [D, N]
    v = nvfp4_v_tile(base, kh, num_kv_heads, every).to(tl.float32)  # [N, D]
    k = k * NVFP4_TILE_UNIT
    v = v * NVFP4_TILE_UNIT
    if HAS_SCALE:
        k = k * tl.load(k_scale_ptr)
        v = v * tl.load(v_scale_ptr)
    t = tl.arange(0, _BLOCK_C)
    d = tl.arange(0, _HEAD_DIM_C)
    dst = (tl.load(page_start_ptr + b) + i).to(tl.int64)
    o = out_ptr + dst * stride_out_page + kh * stride_out_h
    ty = out_ptr.dtype.element_ty
    tl.store(o + t[None, :] * stride_out_t + d[:, None], k.to(ty))
    tl.store(o + t[:, None] * stride_out_t + _HEAD_DIM_C + d[None, :], v.to(ty))


def minimax_m3_nvfp4_kv_dequant_layout(
    seq_lens: torch.Tensor,  # [num_reqs] int32
    max_seq_len: int,  # >= every seq_len
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(page_start [num_reqs], block_table [num_reqs, cdiv(max_seq_len, 128)])`
    of the compact cache `minimax_m3_nvfp4_kv_dequant_pages` writes: request
    `b`'s pages are stored back to back from `page_start[b]`."""
    num_blocks = (seq_lens + BLOCK - 1) // BLOCK
    page_start = (torch.cumsum(num_blocks, 0) - num_blocks).to(torch.int32)
    block_table = page_start[:, None] + torch.arange(
        triton.cdiv(max_seq_len, BLOCK), device=seq_lens.device, dtype=torch.int32
    )
    return page_start, block_table


def minimax_m3_nvfp4_kv_dequant_pages(
    kv_cache: torch.Tensor,  # uint8 [num_blocks, 2 * num_kv_heads, 128, 72] pages
    block_table: torch.Tensor,  # [num_reqs, max_blocks]
    seq_lens: torch.Tensor,  # [num_reqs] int32
    page_start: torch.Tensor,  # [num_reqs] int32
    max_blocks: int,  # >= every ceil(seq_len / 128)
    total_pages: int,  # >= sum of ceil(seq_len / 128)
    k_scale: torch.Tensor | None,
    v_scale: torch.Tensor | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize every page the requests attend into a compact `dtype` cache
    `[total_pages, num_kv_heads, 128, 2 * 128]` (K | V per token), laid out by
    `minimax_m3_nvfp4_kv_dequant_layout`. e2m1 x e4m3 is exact in fp32 and the
    global scale is applied in fp32 as in the in-kernel decode, so the attend
    sees the same values."""
    num_kv_heads = kv_cache.shape[1] // 2
    num_reqs = seq_lens.shape[0]
    pages = torch.empty(
        max(total_pages, 1),
        num_kv_heads,
        BLOCK,
        2 * HEAD_DIM,
        dtype=dtype,
        device=kv_cache.device,
    )
    has_scale = k_scale is not None
    _nvfp4_kv_dequant_pages_kernel[(max_blocks, num_reqs, num_kv_heads)](
        kv_cache,
        kv_cache.stride(0),
        block_table,
        block_table.stride(0),
        seq_lens,
        page_start,
        pages,
        pages.stride(0),
        pages.stride(1),
        pages.stride(2),
        k_scale if has_scale else pages,
        v_scale if has_scale else pages,
        num_kv_heads,
        HAS_SCALE=has_scale,
    )
    return pages


@triton.jit
def _nvfp4_index_dequant_pages_kernel(
    cache_ptr,
    stride_page,
    block_table_ptr,
    stride_bt,
    seq_lens_ptr,
    page_start_ptr,
    out_ptr,  # [total_pages, 128, 128]
):
    i = tl.program_id(0)  # logical block of the request
    b = tl.program_id(1)
    if i >= (tl.load(seq_lens_ptr + b) + _BLOCK_C - 1) // _BLOCK_C:
        return
    page = tl.load(block_table_ptr + b * stride_bt + i).to(tl.int64)
    keys = nvfp4_index_tile(cache_ptr + page * stride_page).to(tl.float32)
    keys = keys * NVFP4_TILE_UNIT
    if out_ptr.dtype.element_ty == tl.float8e4nv:
        keys = tl.clamp(keys, -448.0, 448.0)  # satfinite; the store rounds (RNE)
    t = tl.arange(0, _BLOCK_C)[:, None]
    d = tl.arange(0, 128)[None, :]
    dst = (tl.load(page_start_ptr + b) + i).to(tl.int64)
    tl.store(
        out_ptr + dst * (_BLOCK_C * 128) + t * 128 + d,
        keys.to(out_ptr.dtype.element_ty),
    )


def minimax_m3_nvfp4_index_dequant_pages(
    index_cache: torch.Tensor,  # uint8 [num_blocks, 128, 72] NVFP4 index pages
    block_table: torch.Tensor,  # [num_reqs, max_blocks]
    seq_lens: torch.Tensor,  # [num_reqs] int32
    page_start: torch.Tensor,  # [num_reqs] int32
    max_blocks: int,  # >= every ceil(seq_len / 128)
    total_pages: int,  # >= sum of ceil(seq_len / 128)
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize every index page the requests score into a compact `dtype`
    cache `[total_pages, 128, 128]`, laid out by
    `minimax_m3_nvfp4_kv_dequant_layout`. e2m1 x e4m3 is exact in bf16;
    float8_e4m3fn keys are `e4m3_rn_satfinite(e2m1 * scale)`, the compact pages
    the NVIDIA Q8KV8 prefill indexer scores."""
    pages = torch.empty(
        max(total_pages, 1), BLOCK, HEAD_DIM, dtype=dtype, device=index_cache.device
    )
    _nvfp4_index_dequant_pages_kernel[(max_blocks, seq_lens.shape[0])](
        index_cache,
        index_cache.stride(0),
        block_table,
        block_table.stride(0),
        seq_lens,
        page_start,
        pages,
    )
    return pages
