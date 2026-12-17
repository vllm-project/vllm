# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm grouped decode for TurboQuant K4/V4 pages with a native sidecar."""

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_decode_attention import _page_split_bounds


@triton.jit
def _load_half(cache, offsets, mask):
    # All K4/V4 slot strides and scale offsets are even.
    words = cache.to(tl.pointer_type(tl.uint16))
    return (
        tl.load(words + offsets // 2, mask, 0)
        .to(tl.float16, bitcast=True)
        .to(tl.float32)
    )


@triton.jit
def grouped_stage1(
    Q,
    Cache,
    Table,
    Lengths,
    NativeQ,
    NativeK,
    NativeV,
    Slots,
    Rows,
    Centroids,
    Mid,
    stride_qb,
    stride_qh,
    stride_cb,
    stride_ct,
    stride_ch,
    stride_tb,
    stride_mb,
    stride_mh,
    stride_ms,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_KV_SPLITS: tl.constexpr,
    KV_GROUP_SIZE: tl.constexpr,
    ATTN_SCALE: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    HAS_NATIVE: tl.constexpr,
    HAS_TABLE_ROWS: tl.constexpr,
    BLOCK_HEADS: tl.constexpr = 16,
    LATE_NATIVE_QUERY: tl.constexpr = False,
):
    batch = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    length = tl.load(Lengths + batch)
    lower, upper = _page_split_bounds(length, split, NUM_KV_SPLITS, BLOCK_SIZE)
    if lower >= upper:
        return
    row = tl.load(Rows + batch) if HAS_TABLE_ROWS else batch
    dim = tl.arange(0, HEAD_DIM)
    heads = tl.arange(0, BLOCK_HEADS)
    q_head = kv_head * KV_GROUP_SIZE + heads
    q_mask = heads < KV_GROUP_SIZE
    q = tl.load(
        Q + batch * stride_qb + q_head[:, None] * stride_qh + dim[None, :],
        q_mask[:, None],
        0,
    ).to(tl.bfloat16)
    native_q_offset = (
        batch * NUM_KV_HEADS * KV_GROUP_SIZE + q_head[:, None]
    ) * HEAD_DIM + dim[None, :]
    if HAS_NATIVE and not LATE_NATIVE_QUERY:
        nq = tl.load(NativeQ + native_q_offset, q_mask[:, None], 0).to(tl.bfloat16)
    acc = tl.zeros((BLOCK_HEADS, HEAD_DIM), tl.float32)
    running_max = tl.full((BLOCK_HEADS,), -float("inf"), tl.float32)
    running_sum = tl.zeros((BLOCK_HEADS,), tl.float32)
    offsets = tl.arange(0, BLOCK_KV)
    nibbles = dim // 2
    shift = (dim % 2) * 4

    # Whole-page splits let a tile share a single address and format decision.
    for begin in range(lower, upper, BLOCK_KV):
        visible = begin + offsets < upper
        page = tl.load(Table + row.to(tl.int64) * stride_tb + begin // BLOCK_SIZE)
        slot = tl.load(Slots + page) if HAS_NATIVE else tl.full((), -1, tl.int32)
        if HAS_NATIVE and slot >= 0:
            addresses = (
                (slot.to(tl.int64) * BLOCK_SIZE + offsets) * NUM_KV_HEADS + kv_head
            )[:, None] * HEAD_DIM + dim[None, :]
            nk = tl.load(NativeK + addresses, visible[:, None], 0).to(tl.bfloat16)
            values = tl.load(NativeV + addresses, visible[:, None], 0).to(tl.bfloat16)
            if LATE_NATIVE_QUERY:
                # Keep the unrotated query out of the packed path's live registers.
                nq = tl.load(NativeQ + native_q_offset, q_mask[:, None], 0).to(
                    tl.bfloat16
                )
            scores = tl.dot(nq, tl.trans(nk))
        else:
            base = (
                page.to(tl.int64) * stride_cb
                + offsets * stride_ct
                + kv_head * stride_ch
            )
            # Packed keys use rotated queries. Values stay in their original space.
            k_codes = tl.load(
                Cache + base[:, None] + nibbles[None, :], visible[:, None], 0
            )
            k = tl.load(Centroids + ((k_codes.to(tl.int32) >> shift[None, :]) & 15))
            norm = _load_half(Cache, base + HEAD_DIM // 2, visible)
            norm *= tl.rsqrt(tl.sum(k * k, 1) + 1e-16)
            k = (k * norm[:, None]).to(tl.bfloat16)
            scores = tl.dot(q, tl.trans(k))
            vbase = base + HEAD_DIM // 2 + 2
            v_codes = tl.load(
                Cache + vbase[:, None] + nibbles[None, :], visible[:, None], 0
            )
            v_int = ((v_codes.to(tl.int32) >> shift[None, :]) & 15).to(tl.float32)
            v_scale = _load_half(Cache, vbase + HEAD_DIM // 2, visible)
            v_zero = _load_half(Cache, vbase + HEAD_DIM // 2 + 2, visible)
            values = (v_int * v_scale[:, None] + v_zero[:, None]).to(tl.bfloat16)
        scores = tl.where(visible[None, :], scores * ATTN_SCALE, -float("inf"))
        new_max = tl.maximum(running_max, tl.max(scores, 1))
        rescale = tl.exp(running_max - new_max)
        p = tl.exp(scores - new_max[:, None])
        acc = tl.dot(p.to(tl.bfloat16), values, acc * rescale[:, None])
        running_sum = running_sum * rescale + tl.sum(p, 1)
        running_max = new_max
    base = batch * stride_mb + q_head * stride_mh + split * stride_ms
    tl.store(
        Mid + base[:, None] + dim[None, :], acc / running_sum[:, None], q_mask[:, None]
    )
    tl.store(Mid + base + HEAD_DIM, running_max + tl.log(running_sum), q_mask)
