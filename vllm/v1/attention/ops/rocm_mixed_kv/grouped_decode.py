# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm grouped decode for TurboQuant K4/V4 pages with a native sidecar."""

from vllm.triton_utils import tl, triton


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
):
    batch = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    length = tl.load(Lengths + batch)
    split_len = tl.cdiv(length, NUM_KV_SPLITS)
    lower = split * split_len
    upper = tl.minimum(lower + split_len, length)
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
    if HAS_NATIVE:
        nq = tl.load(
            NativeQ
            + ((batch * NUM_KV_HEADS * KV_GROUP_SIZE + q_head[:, None]) * HEAD_DIM)
            + dim[None, :],
            q_mask[:, None],
            0,
        ).to(tl.bfloat16)
    acc = tl.zeros((BLOCK_HEADS, HEAD_DIM), tl.float32)
    running_max = tl.full((BLOCK_HEADS,), -float("inf"), tl.float32)
    running_sum = tl.zeros((BLOCK_HEADS,), tl.float32)
    epochs = tl.arange(0, BLOCK_KV)
    # A tile of query heads shares one unpack of the keys and values.
    # Native keys use the original queries, while packed keys use rotated queries.
    for begin in range(lower, upper, BLOCK_KV):
        pos = begin + epochs
        visible = pos < upper
        page = tl.load(
            Table + row.to(tl.int64) * stride_tb + pos // BLOCK_SIZE, visible, 0
        )
        offset = pos % BLOCK_SIZE
        base = page.to(tl.int64) * stride_cb + offset * stride_ct + kv_head * stride_ch
        packed = visible
        if HAS_NATIVE:
            slot = tl.load(Slots + page, visible, -1)
            native = visible & (slot >= 0)
            packed = visible & ~native
        nibbles = dim // 2
        shift = (dim % 2) * 4
        k_codes = tl.load(Cache + base[:, None] + nibbles[None, :], packed[:, None], 0)
        k = tl.load(Centroids + ((k_codes.to(tl.int32) >> shift[None, :]) & 15))
        norm = _load_half(Cache, base + HEAD_DIM // 2, packed)
        norm *= tl.rsqrt(tl.sum(k * k, 1) + 1e-16)
        k = (k * norm[:, None]).to(tl.bfloat16)
        scores = tl.dot(q, tl.trans(k))
        vbase = base + HEAD_DIM // 2 + 2
        v_codes = tl.load(Cache + vbase[:, None] + nibbles[None, :], packed[:, None], 0)
        v_int = ((v_codes.to(tl.int32) >> shift[None, :]) & 15).to(tl.float32)
        v_scale = _load_half(Cache, vbase + HEAD_DIM // 2, packed)
        v_zero = _load_half(Cache, vbase + HEAD_DIM // 2 + 2, packed)
        values = (v_int * v_scale[:, None] + v_zero[:, None]).to(tl.bfloat16)
        if HAS_NATIVE:  # noqa: SIM102 (compile-time guard for optional buffers)
            if tl.sum(native.to(tl.int32), 0) != 0:
                addresses = (
                    (slot.to(tl.int64) * BLOCK_SIZE + offset) * NUM_KV_HEADS + kv_head
                )[:, None] * HEAD_DIM + dim[None, :]
                nk = tl.load(NativeK + addresses, native[:, None], 0).to(tl.bfloat16)
                nv = tl.load(NativeV + addresses, native[:, None], 0).to(tl.bfloat16)
                scores = tl.where(native[None, :], tl.dot(nq, tl.trans(nk)), scores)
                values = tl.where(native[:, None], nv, values)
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
