# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped Value Attention (GVA) decode kernels: one query token per request,
split-KV over a contiguous or paged cache, then a merge of the splits.

Adapted from Flash-GVA (flash_gva/decode.py); the kernels are unchanged.
"""

import ctypes
import math
import sys

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _tile_pages(
    Pages, start, end, offs_n, PAGE_SIZE: tl.constexpr, BLOCK_N: tl.constexpr
):
    """Pages of the tile of tokens start .. start + BLOCK_N - 1.

    Pages: the request's row of the page table.
    """
    if PAGE_SIZE % BLOCK_N == 0:
        # Tiles start at multiples of BLOCK_N, so the whole tile is in one page: one
        # lookup.
        page = tl.load(Pages + start // PAGE_SIZE, mask=start < end, other=0)
    else:
        # Pages smaller than the tile: one lookup per token.
        n = start + offs_n
        page = tl.load(Pages + n // PAGE_SIZE, mask=n < end, other=0)
    return page.to(tl.int64)


@triton.jit
def _gva_decode_split_kernel(
    Q_tilde,
    Q_rope,
    V,
    K_rope,
    Seqlens,
    Block_table,
    O_part,
    LSE_part,
    qk_scale,
    num_splits,
    max_len,  # tokens one request's cache can hold
    num_pages,  # pages in the pool (paged cache)
    stride_qt_b,
    stride_qt_h,
    stride_qr_b,
    stride_qr_h,
    stride_v_p,
    stride_v_t,
    stride_v_g,  # p: page (paged cache) or request (contiguous); t: token in it
    stride_kr_p,
    stride_kr_t,
    stride_bt_b,
    stride_op_b,
    stride_op_h,
    stride_op_s,
    stride_lp_b,
    stride_lp_h,
    HEADS_PER_GROUP: tl.constexpr,
    D_H: tl.constexpr,
    D_R: tl.constexpr,
    BLOCK_H: tl.constexpr,  # heads of one group, padded to >= 16 for tl.dot
    BLOCK_DH: tl.constexpr,
    BLOCK_DR: tl.constexpr,
    BLOCK_N: tl.constexpr,  # tokens per loop step
    PAGED: tl.constexpr,  # read the cache through Block_table
    PAGE_SIZE: tl.constexpr,  # tokens per page, used only when PAGED
):
    g = tl.program_id(0)
    b = tl.program_id(1)
    split = tl.program_id(2)
    b64 = b.to(tl.int64)
    seqlen = tl.load(Seqlens + b64)
    # A length outside [0, max_len] would read another request's cache or past the end
    # of it: read nothing, and return NaN below.
    seqlen_bad = (seqlen < 0) | (seqlen > max_len)
    # device_assert is compiled in only with TRITON_DEBUG=1: then the first invalid
    # input stops the kernel.
    tl.device_assert(
        (seqlen >= 0) & (seqlen <= max_len),
        "cache_seqlens[b] is outside [0, cache capacity]",
    )
    seqlen = tl.where(seqlen_bad, 0, seqlen).to(tl.int32)

    split_len = tl.cdiv(tl.cdiv(seqlen, num_splits), BLOCK_N) * BLOCK_N
    split_start = split * split_len
    split_end = tl.minimum(split_start + split_len, seqlen)

    offs_h = g * HEADS_PER_GROUP + tl.arange(0, BLOCK_H)  # query heads of group g
    mask_h = tl.arange(0, BLOCK_H) < HEADS_PER_GROUP
    offs_dh = tl.arange(0, BLOCK_DH)
    offs_dr = tl.arange(0, BLOCK_DR)
    offs_n = tl.arange(0, BLOCK_N)
    mask_dh = offs_dh < D_H
    mask_dr = offs_dr < D_R

    q_tilde = tl.load(
        Q_tilde + b64 * stride_qt_b + offs_h[:, None] * stride_qt_h + offs_dh[None, :],
        mask=mask_h[:, None] & mask_dh[None, :],
        other=0.0,
    )  # [BLOCK_H, BLOCK_DH]
    q_rope = tl.load(
        Q_rope + b64 * stride_qr_b + offs_h[:, None] * stride_qr_h + offs_dr[None, :],
        mask=mask_h[:, None] & mask_dr[None, :],
        other=0.0,
    )  # [BLOCK_H, BLOCK_DR]

    e_max = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_DH, BLOCK_H], dtype=tl.float32)  # o transposed

    # Token n of request b is at (page, slot) of the cache.
    if PAGED:
        pages = Block_table + b64 * stride_bt_b  # request b's row of the page table
        page = _tile_pages(pages, split_start, split_end, offs_n, PAGE_SIZE, BLOCK_N)
        bad_tokens = tl.zeros(
            [BLOCK_N], dtype=tl.int32
        )  # tokens whose page is outside the pool
    else:
        page = b64  # contiguous: request b's whole cache is page b

    for start in range(split_start, split_end, BLOCK_N):
        n = start + offs_n  # positions of these tokens in request b
        mask_n = n < split_end
        if PAGED:
            slot = n % PAGE_SIZE
            # A page outside the pool would read past its end: skip those tokens, and
            # return NaN below.
            page_ok = (page >= 0) & (page < num_pages)
            tl.device_assert(
                page_ok | (n >= split_end),
                "block_table holds a page outside [0, num_pages)",
            )
            bad_tokens += tl.where(page_ok, 0, mask_n.to(tl.int32))
            mask_n = mask_n & page_ok
        else:
            slot = n
        v_rows = (
            page * stride_v_p + slot * stride_v_t
        )  # [BLOCK_N] offsets of the tokens' rows
        kr_rows = page * stride_kr_p + slot * stride_kr_t
        if PAGED:
            # Look up the next tile's page now. Its address is then known before that
            # tile is due, instead of each tile waiting for its own page-table load.
            page = _tile_pages(
                pages, start + BLOCK_N, split_end, offs_n, PAGE_SIZE, BLOCK_N
            )

        v = tl.load(
            V + v_rows[:, None] + g * stride_v_g + offs_dh[None, :],
            mask=mask_n[:, None] & mask_dh[None, :],
            other=0.0,
        )
        k_rope = tl.load(
            K_rope + kr_rows[:, None] + offs_dr[None, :],
            mask=mask_n[:, None] & mask_dr[None, :],
            other=0.0,
        )
        s = tl.dot(v, tl.trans(q_tilde)) + tl.dot(k_rope, tl.trans(q_rope))
        s = s * qk_scale
        s = tl.where(mask_n[:, None], s, float("-inf"))

        n_e_max = tl.maximum(tl.max(s, 0), e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        p = tl.exp2(s - n_e_max[None, :])
        # o^T += V^T p^T: [BLOCK_DH, BLOCK_N] x [BLOCK_N, BLOCK_H].
        acc = acc * re_scale[None, :] + tl.dot(tl.trans(v), p.to(v.dtype))
        e_sum = e_sum * re_scale + tl.sum(p, 0)
        e_max = n_e_max

    has_tokens = e_sum > 0
    o = acc / tl.where(has_tokens, e_sum, 1.0)[None, :]
    lse = tl.where(
        has_tokens, (e_max + tl.log2(e_sum)) * 0.6931471805599453, float("-inf")
    )

    # Invalid inputs give NaN, which no valid result can be (lse is finite, or -inf for
    # an empty cache).
    invalid = seqlen_bad
    if PAGED:
        invalid = invalid | (tl.sum(bad_tokens, 0) > 0)
    o = tl.where(invalid, float("nan"), o)
    lse = tl.where(invalid, float("nan"), lse)

    tl.store(
        O_part
        + b64 * stride_op_b
        + offs_h[None, :] * stride_op_h
        + split * stride_op_s
        + offs_dh[:, None],
        o.to(
            O_part.dtype.element_ty
        ),  # fp32 if it gets merged, else already the output dtype
        mask=mask_dh[:, None] & mask_h[None, :],
    )
    tl.store(
        LSE_part + b64 * stride_lp_b + offs_h * stride_lp_h + split, lse, mask=mask_h
    )


@triton.jit
def _gva_merge_kernel(
    O_part,
    LSE_part,
    Out,
    LSE,
    num_splits,
    stride_op_b,
    stride_op_h,
    stride_op_s,
    stride_lp_b,
    stride_lp_h,
    stride_o_b,
    stride_o_h,
    stride_lse_b,
    D_H: tl.constexpr,
    BLOCK_DH: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)

    offs_s = tl.arange(0, BLOCK_S)
    offs_dh = tl.arange(0, BLOCK_DH)
    mask_s = offs_s < num_splits
    mask_dh = offs_dh < D_H

    lse_s = tl.load(
        LSE_part + b * stride_lp_b + h * stride_lp_h + offs_s,
        mask=mask_s,
        other=float("-inf"),
    )  # [BLOCK_S]
    o_s = tl.load(
        O_part
        + b * stride_op_b
        + h * stride_op_h
        + offs_s[:, None] * stride_op_s
        + offs_dh[None, :],
        mask=mask_s[:, None] & mask_dh[None, :],
        other=0.0,
    )  # [BLOCK_S, BLOCK_DH]

    lse_max = tl.max(lse_s, 0)
    lse_max = tl.where(lse_max == float("-inf"), 0.0, lse_max)
    w = tl.exp(lse_s - lse_max)
    w_sum = tl.sum(w, 0)
    has_tokens = w_sum > 0
    o = tl.sum(w[:, None] * o_s, 0) / tl.where(has_tokens, w_sum, 1.0)
    lse = tl.where(has_tokens, lse_max + tl.log(w_sum), float("-inf"))
    # NaN from any split marks invalid inputs (see the split kernel): keep it.
    invalid = tl.max((lse_s != lse_s).to(tl.int32), 0) > 0
    o = tl.where(invalid, float("nan"), o)
    lse = tl.where(invalid, float("nan"), lse)

    tl.store(
        Out + b * stride_o_b + h * stride_o_h + offs_dh,
        o.to(Out.dtype.element_ty),
        mask=mask_dh,
    )
    tl.store(LSE + b * stride_lse_b + h, lse)


_CTAS_PER_SM = {}
# The NVIDIA driver library for windows and linux.
_CUDA_DRIVER_LIB = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"


def _ctas_per_sm(kernel):
    kernel._init_handles()
    n = ctypes.c_int()
    err = ctypes.CDLL(_CUDA_DRIVER_LIB).cuOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(n),
        ctypes.c_void_p(kernel.function),
        32 * kernel.metadata.num_warps,
        ctypes.c_size_t(kernel.metadata.shared),
    )
    assert err == 0, (
        f"cuOccupancyMaxActiveBlocksPerMultiprocessor failed with CUDA error {err}"
    )
    return max(1, n.value)


def _num_splits(ctas_per_split, num_sms, ctas_per_sm, max_splits):
    # Aim for ~2/3 of the occupancy limit per SM, rounded up, and take the first
    # split count that fills at least 90% of those slots. Rounded down, 2 CTAs
    # per SM would give 1: one 4-warp CTA per SM leaves memory bandwidth unused.
    for per_sm in range(max(1, math.ceil(2 * ctas_per_sm / 3)), 0, -1):
        places = per_sm * num_sms
        s = min(max_splits, places // ctas_per_split)
        if s >= 1 and (ctas_per_split * s >= 0.9 * places or s == max_splits):
            return s

    # Otherwise: the fewest splits whose wave efficiency is within 5% of the best.
    slots = num_sms * ctas_per_sm
    if ctas_per_split * max_splits <= slots:
        return max_splits

    def fill(s):
        waves = ctas_per_split * s / slots
        return waves / math.ceil(waves)

    best = max(fill(s) for s in range(1, max_splits + 1))
    return next(s for s in range(1, max_splits + 1) if fill(s) >= 0.95 * best)


def gva_decode_attention(
    q_tilde,
    q_rope,
    v_cache,
    k_rope_cache,
    cache_seqlens,
    softmax_scale,
    block_table=None,
    num_splits=None,
    block_n=64,
    num_stages=3,
):
    """GVA decode: one query token per request against its KV cache.
    q_tilde:       [B, H, d_h], q_nope @ M_h^T
    q_rope:        [B, H, d_r], rotated
    cache_seqlens: [B] int32, number of cached tokens of each request
                   (positions 0 .. cache_seqlens[b] - 1)

    Contiguous cache (block_table=None): request b owns row b.
    v_cache:       [B, T, G, d_h]
    k_rope_cache:  [B, T, d_r], rotated, shared by all heads

    Paged cache: one pool of fixed-size pages shared by all requests.
    v_cache:       [num_pages, page_size, G, d_h]
    k_rope_cache:  [num_pages, page_size, d_r]
    block_table:   [B, max_pages] int32, the pages of request b in order: its
                   token t is at v_cache[block_table[b, t // page_size],
                   t % page_size]

    Checked in the kernel, without a GPU -> CPU sync: 0 <= cache_seqlens[b] <= T
    (contiguous) or max_pages * page_size (paged), and every page a request uses
    is in [0, num_pages). A request that fails reads nothing outside its cache and
    gets NaN in out and lse; the other requests are not affected. With
    TRITON_DEBUG=1 the kernel stops at the first failure instead. Entries of
    block_table past a request's last page are never read. Not checkable: a page
    that is in range but belongs to another request.

    Returns out [B, H, d_h] and lse [B, H].
    """
    B, H, d_h = q_tilde.shape
    num_pages, page_size, G = v_cache.shape[:3]
    d_r = q_rope.shape[-1]
    paged = block_table is not None
    assert q_rope.shape == (B, H, d_r)
    assert v_cache.shape == (num_pages, page_size, G, d_h)
    assert k_rope_cache.shape == (num_pages, page_size, d_r)
    assert cache_seqlens.shape == (B,)
    if paged:
        assert block_table.dim() == 2 and block_table.shape[0] == B
        assert block_table.dtype == torch.int32 and block_table.stride(-1) == 1
        max_len = block_table.shape[1] * page_size
    else:
        assert num_pages == B  # one row per request
        max_len = page_size
    assert H % G == 0
    assert q_tilde.dtype == v_cache.dtype and q_rope.dtype == k_rope_cache.dtype
    for t in (q_tilde, q_rope, v_cache, k_rope_cache):
        assert t.stride(-1) == 1
    # cache_seqlens and block_table are read inside the kernel, so they have to be on
    # the GPU too.
    for t in (q_rope, v_cache, k_rope_cache, cache_seqlens) + (
        (block_table,) if paged else ()
    ):
        assert t.device == q_tilde.device
    assert block_n >= 64 and block_n & (block_n - 1) == 0

    dev = q_tilde.device
    heads_per_group = H // G
    # Every triton block dimension must be a power of 2 & >=16 for 16bits & 8bits
    # For 16bit or 8bit inputs, Triton strictly requires M & N & k >=16
    # where for A * B = (M, K) * (K, N). see issues: https://github.com/triton-
    # lang/triton/issues/2266
    BLOCK_DH = max(16, triton.next_power_of_2(d_h))
    BLOCK_DR = max(16, triton.next_power_of_2(d_r))
    meta = dict(
        HEADS_PER_GROUP=heads_per_group,
        D_H=d_h,
        D_R=d_r,
        BLOCK_H=max(16, triton.next_power_of_2(heads_per_group)),
        BLOCK_DH=BLOCK_DH,
        BLOCK_DR=BLOCK_DR,
        BLOCK_N=block_n,
        PAGED=paged,
        PAGE_SIZE=page_size
        if paged
        else 1,  # a constant when unused, so a new T does not recompile
        num_warps=4,
        num_stages=num_stages,
    )

    def split_args(o_part, lse_part, num_splits):
        return (
            q_tilde,
            q_rope,
            v_cache,
            k_rope_cache,
            cache_seqlens,
            block_table
            if paged
            else cache_seqlens,  # any tensor will do when it is not read
            o_part,
            lse_part,
            softmax_scale * math.log2(math.e),
            num_splits,
            max_len,
            num_pages,
            q_tilde.stride(0),
            q_tilde.stride(1),
            q_rope.stride(0),
            q_rope.stride(1),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            k_rope_cache.stride(0),
            k_rope_cache.stride(1),
            block_table.stride(0) if paged else 0,
            o_part.stride(0),
            o_part.stride(1),
            o_part.stride(2),
            lse_part.stride(0),
            lse_part.stride(1),
        )

    if num_splits is None:
        key = (
            dev,
            q_tilde.dtype,
            q_rope.dtype,
            heads_per_group,
            d_h,
            d_r,
            block_n,
            num_stages,
            meta["PAGED"],
            meta["PAGE_SIZE"],
        )
        if key not in _CTAS_PER_SM:
            o_tmp = torch.empty(B, H, 1, d_h, dtype=torch.float32, device=dev)
            lse_tmp = torch.empty(B, H, 1, dtype=torch.float32, device=dev)
            kernel = _gva_decode_split_kernel.warmup(
                *split_args(o_tmp, lse_tmp, 1), grid=(G, B, 1), **meta
            )
            _CTAS_PER_SM[key] = _ctas_per_sm(kernel)
        num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
        # Up to 128 splits: at batch 1 and long context, 64 splits leave the GPU ~12-19%
        # short of peak bandwidth.
        max_splits = min(triton.cdiv(max_len, block_n), 128)
        num_splits = _num_splits(B * G, num_sms, _CTAS_PER_SM[key], max_splits)
    num_splits = max(1, num_splits)

    o_dtype = q_tilde.dtype if num_splits == 1 else torch.float32
    o_part = torch.empty(B, H, num_splits, d_h, dtype=o_dtype, device=dev)
    lse_part = torch.empty(B, H, num_splits, dtype=torch.float32, device=dev)
    _gva_decode_split_kernel[(G, B, num_splits)](
        *split_args(o_part, lse_part, num_splits), **meta
    )

    if num_splits == 1:
        return o_part[:, :, 0], lse_part[:, :, 0]

    o = torch.empty(B, H, d_h, dtype=q_tilde.dtype, device=dev)
    lse = torch.empty(B, H, dtype=torch.float32, device=dev)
    _gva_merge_kernel[(B, H)](
        o_part,
        lse_part,
        o,
        lse,
        num_splits,
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
        o.stride(0),
        o.stride(1),
        lse.stride(0),
        D_H=d_h,
        BLOCK_DH=BLOCK_DH,
        BLOCK_S=triton.next_power_of_2(num_splits),
    )
    return o, lse
