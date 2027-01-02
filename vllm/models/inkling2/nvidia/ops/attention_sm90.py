# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 relative-bias paged attention for Hopper and SM12x (Triton).

Stands in for tml_fa4 (prefill) and the tcgen05 decode/verify kernel of
`ops/attention.py`, reading the same sheared relative logits of
`attention_prologue`: column `c` of token `t` holds key
`c + cdiv(past + tile_end, 128) * 128 - (E + 256)`, where `tile_end` ends
the token's 128-row query tile (see `qr_clip_rel_tokens`).

A program owns `BLOCK_M` rows (tokens x GQA group) of one request and KV
head, and one KV split: split `s` of `S` takes key blocks `s, s + S, ...`
of the rows' visible range, so a split count that depends only on the batch
holds for every replay of a CUDA graph.
"""

from collections.abc import Callable, Iterator
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

# The query tile of tml_fa4 that shears the relative logits.
_SHEAR_TILE = tl.constexpr(128)

# Output of `_rel_attention_kernel`: fp32 output and natural-log LSE (the
# tml_fa4 replacement), the gated bf16 output, or fp32 split partials with
# log2 LSEs (merged by `_rel_decode_combine_kernel`).
MODE_OUT_LSE = 0
MODE_GATED = 1
MODE_PARTIAL = 2


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))


@triton.jit
def _load_fp8_kv(ptr, offsets, mask, dtype: tl.constexpr, D: tl.constexpr):
    # Load each E4M3 pair once, retaining 16-bit packing for BF16 MMA order.
    # A uint8 cache (no native E4M3 cvt, SM8x) decodes at 2^-8 scale.
    half = tl.arange(0, D // 2)
    pair = tl.load(
        ptr.to(tl.pointer_type(tl.uint16))
        + tl.multiple_of(offsets // 2, D // 2)[:, None]
        + half[None, :],
        mask=mask[:, None],
        other=0,
    )
    if ptr.dtype.element_ty == tl.uint8:
        # Shift each byte into FP16 (exponent bias 15 vs 7, hence 2^-8).
        # NaN (0x7F) is not kept; the software encoder never writes it.
        lo, hi = tl.inline_asm_elementwise(
            """{
            .reg .b32 t, s, m;
            cvt.u32.u16 t, $2;
            prmt.b32 t, t, 0, 0x1404;
            and.b32 s, t, 0x80008000;
            and.b32 m, t, 0x7F007F00;
            shr.u32 m, m, 1;
            or.b32 t, s, m;
            mov.b32 {$0, $1}, t;
            }""",
            "=h,=h,h",
            [pair],
            dtype=(tl.float16, tl.float16),
            is_pure=True,
            pack=1,
        )
    else:
        lo, hi = tl.inline_asm_elementwise(
            "{ .reg .b32 pair; cvt.rn.f16x2.e4m3x2 pair, $2; mov.b32 {$0, $1}, pair; }",
            "=h,=h,h",
            [pair],
            dtype=(tl.float16, tl.float16),
            is_pure=True,
            pack=1,
        )
    return tl.interleave(lo, hi).to(dtype)


# `BlockTable` and `CuSeqlensQ`: a prefill launch after decoding requests
# passes views past them, whose pointers are not 16-byte aligned. The block
# table's row stride is the runner's, which warmup cannot know.
@triton.jit(
    do_not_specialize=["stride_bt"],
    do_not_specialize_on_alignment=[
        "BlockTable",
        "SeqLens",
        "CuSeqlensQ",
        "num_tokens",
        "stride_lse_h",
    ],
)
def _rel_attention_kernel(
    Q,
    K,
    V,
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,
    Lse,
    Gate,
    Sink,
    softmax_scale,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_rel_t,
    stride_bt,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    DRAFT: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1) // num_splits
    split = tl.program_id(1) % num_splits
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    if DRAFT:
        pos = tl.zeros([BLOCK_M], tl.int32) + seqlen_k - 1
        pos_lo = seqlen_k - 1
        pos_hi = seqlen_k - 1
    else:
        pos = past + tok
        pos_lo = past + first_tok
        pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1
    # Visible key blocks of the tile, split `split` taking every
    # `num_splits`-th of them.
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - n_lo - split + num_splits - 1, 0) // num_splits

    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    if not DRAFT:
        tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
        rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
        rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv_off = kv_head * stride_kv_h
    for i in range(num_iters):
        n = n_lo + split + i * num_splits
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        if K.dtype.element_ty.primitive_bitwidth == 8:
            k = _load_fp8_kv(K, kv_ptrs, key_valid, q.dtype, D).T
        else:
            k = tl.load(
                K + kv_ptrs[None, :] + offs_d[:, None],
                mask=key_valid[None, :],
                other=0.0,
            ).to(q.dtype)
        s = tl.dot(q, k) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        if WINDOW > 0:
            visible &= dist < WINDOW
        if not DRAFT:
            in_extent = visible & (dist < E) & row_valid[:, None]
            bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
            s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        if V.dtype.element_ty.primitive_bitwidth == 8:
            v = _load_fp8_kv(V, kv_ptrs, key_valid, q.dtype, D)
        else:
            v = tl.load(
                V + kv_ptrs[:, None] + offs_d[None, :],
                mask=key_valid[:, None],
                other=0.0,
            ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    denom = l_i
    if V.dtype.element_ty == tl.uint8:
        denom = l_i * (1.0 / 256.0)  # undo the 2^-8 software E4M3 decode of V
    o = acc / tl.where(empty, 1.0, denom)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    if MODE == 0:
        tl.store(
            Out
            + token[:, None] * stride_out_t
            + head[:, None] * stride_out_h
            + offs_d[None, :],
            o,
            mask=row_valid[:, None],
        )
        tl.store(
            Lse + head * stride_lse_h + token * stride_lse_t,
            lse2 * 0.6931471805599453,
            mask=row_valid,
        )
    elif MODE == 1:
        cols = head[:, None] * D + offs_d[None, :]
        if not DRAFT:
            gate = tl.load(
                Gate + token[:, None] * stride_gate + cols,
                mask=row_valid[:, None],
                other=0.0,
            )
            sink = tl.load(Sink + token * stride_sink + head, mask=row_valid, other=0.0)
            o = o * _sigmoid(gate.to(tl.float32))
            o = o * _sigmoid(lse2 * 0.6931471805599453 - sink.to(tl.float32))[:, None]
        tl.store(
            Out + token[:, None] * stride_out_t + cols,
            o.to(Out.dtype.element_ty),
            mask=row_valid[:, None],
        )
    else:
        part = (split * num_tokens + token) * H + head
        tl.store(Lse + part, lse2, mask=row_valid)
        tl.store(Out + part[:, None] * D + offs_d[None, :], o, mask=row_valid[:, None])


def _block_m(max_query_len: int, group: int) -> int:
    rows = max_query_len * group
    return 16 if rows <= 16 else 32 if rows <= 32 else 64 if rows <= 64 else 128


def _rel_attention_warmup_inputs(
    *,
    vllm_config: VllmConfig,
    is_local: bool,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rel_extent: int,
    kv_cache: Callable[[], torch.Tensor],
    kv_dtype: torch.dtype,
    gate_sinks: tuple[TritonWarmupTensor, TritonWarmupTensor] | None = None,
    block: int | None = None,
) -> Iterator[dict[str, Any]]:
    """The decode launches of `_decode_attention` (see `decode_warmup_plans`):
    the gated target's (`gate_sinks`) or the draft's (`block`).

    `kv_cache` returns the layer's bound `[blocks, KV heads, page, (K | V)]`
    cache, whose page KV planning may enlarge past the configured block size.
    """
    from .attention import decode_warmup_plans

    dtype = vllm_config.model_config.dtype
    cache = kv_cache().transpose(1, 2)
    kv = TritonWarmupTensor(
        kv_dtype, shape=(1, *cache.shape[1:3], head_dim), strides=cache.stride()
    )
    int32 = TritonWarmupTensor(torch.int32)
    for max_query_len, num_tokens, num_splits in decode_warmup_plans(
        vllm_config, is_local, num_heads, num_kv_heads, rel_extent, block
    ):
        q = TritonWarmupTensor(dtype, shape=(num_tokens, num_heads, head_dim))
        gated_out = TritonWarmupTensor(dtype, shape=(num_tokens, num_heads * head_dim))
        if num_splits == 1:
            out, lse = gated_out, None
        else:
            out = TritonWarmupTensor(
                torch.float32, shape=(num_splits, num_tokens, num_heads, head_dim)
            )
            lse = TritonWarmupTensor(
                torch.float32, shape=(num_splits, num_tokens, num_heads)
            )
        rel_logits = None
        gate = sinks = gated_out
        if gate_sinks is not None:
            rel_logits = TritonWarmupTensor(
                dtype, shape=(num_tokens + 128, num_heads, rel_extent + 256)
            )
            gate, sinks = gate_sinks
        yield dict(
            q=q,
            key_cache=kv,
            value_cache=kv,
            out=out,
            lse=lse,
            rel_logits=rel_logits,
            gate=gate,
            sinks=sinks,
            block_table=int32,
            cache_seqlens=int32,
            cu_seqlens_q=int32,
            max_query_len=max_query_len,
            softmax_scale=head_dim**-0.5,
            window=rel_extent if is_local else 0,
            num_splits=num_splits,
            mode=MODE_GATED if num_splits == 1 else MODE_PARTIAL,
        )


@triton_kernel_dispatcher_with_warmup(
    kernel=_rel_attention_kernel,
    warmup_inputs=_rel_attention_warmup_inputs,
)
def rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    rel_logits: torch.Tensor | None,
    gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    window: int,
    num_splits: int,
    mode: int,
) -> DispatchSpec:
    """Launch `_rel_attention_kernel` over the requests of `cu_seqlens_q`.

    `rel_logits` (sheared, `(T + 128, H, extent + 256)`) is None for the
    DSpark draft: plain block attention with all queries of a request at
    its last position. `window` (keys up to a query's position, inclusive) is
    0 for full layers. `mode` selects the output: `MODE_OUT_LSE` writes the
    fp32 `out` `(T, H, D)` and natural-log `lse` `(H, T)`; `MODE_GATED`
    the bf16 `(T, H * D)` `out` (gated by `gate` and `sinks` unless
    drafting; a single split); `MODE_PARTIAL` the fp32 `out`
    `(S, T, H, D)` and log2 `lse` `(S, T, H)` partials.
    """
    num_tokens, num_heads, head_dim = q.shape
    page, num_kv_heads = key_cache.shape[1:3]
    group = num_heads // num_kv_heads
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert q.stride(2) == 1
    assert mode != MODE_GATED or num_splits == 1
    draft = rel_logits is None
    extent = 0
    if rel_logits is not None:
        extent = rel_logits.shape[2] - 256
        assert rel_logits.stride(1) == rel_logits.shape[2]
        assert rel_logits.stride(2) == 1
    if mode == MODE_GATED and not draft:
        assert gate is not None and sinks is not None
        assert gate.stride(1) == sinks.stride(1) == 1
    # Unused pointers keep the launches typed alike.
    rel = q if rel_logits is None else rel_logits
    gate = q if gate is None else gate
    sinks = q if sinks is None else sinks
    if lse is None:
        lse = out
    block_m = _block_m(max_query_len, group)
    num_stages = 2
    if key_cache.dtype == torch.float8_e4m3fn and not current_platform.supports_fp8():
        # SM8x: software E4M3 decode at 2^-8 (K rescaled here, V in the
        # kernel). Its extra registers spill at BLOCK_M 128, and at 64 with
        # two stages.
        key_cache = key_cache.view(torch.uint8)
        value_cache = value_cache.view(torch.uint8)
        softmax_scale *= 256.0
        block_m = min(block_m, 64)
        num_stages = 1 if block_m == 64 else 2
    tokens_per_tile = block_m // group
    num_reqs = cache_seqlens.shape[0]
    grid = (
        triton.cdiv(max_query_len, tokens_per_tile),
        num_kv_heads * num_splits,
        num_reqs,
    )
    if mode == MODE_OUT_LSE:
        out_strides = (out.stride(0), out.stride(1), lse.stride(0), lse.stride(1))
    elif mode == MODE_GATED:
        assert out.is_contiguous()
        out_strides = (out.stride(0), 0, 0, 0)
    else:
        assert out.is_contiguous() and lse.is_contiguous()
        out_strides = (0, 0, 0, 0)
    return grid, dict(
        Q=q,
        K=key_cache,
        V=value_cache,
        Rel=rel,
        BlockTable=block_table,
        SeqLens=cache_seqlens,
        CuSeqlensQ=cu_seqlens_q,
        Out=out,
        Lse=lse,
        Gate=gate,
        Sink=sinks,
        softmax_scale=softmax_scale,
        num_tokens=num_tokens,
        num_splits=num_splits,
        stride_q_t=q.stride(0),
        stride_q_h=q.stride(1),
        stride_kv_blk=key_cache.stride(0),
        stride_kv_slot=key_cache.stride(1),
        stride_kv_h=key_cache.stride(2),
        stride_rel_t=rel.stride(0),
        stride_bt=block_table.stride(0),
        stride_out_t=out_strides[0],
        stride_out_h=out_strides[1],
        stride_lse_h=out_strides[2],
        stride_lse_t=out_strides[3],
        stride_gate=gate.stride(0),
        stride_sink=sinks.stride(0),
        H=num_heads,
        G=group,
        D=head_dim,
        E=extent,
        PAGE=page,
        WINDOW=window,
        DRAFT=draft,
        MODE=mode,
        BLOCK_M=block_m,
        BLOCK_N=64 if block_m >= 128 else 128 if block_m <= 32 else 64,
        num_warps=8 if block_m >= 128 else 4,
        num_stages=num_stages,
    )
