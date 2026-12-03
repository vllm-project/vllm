# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFly2 context gathering and attentive correction."""

import torch

from vllm.triton_utils import tl, tldevice, triton

# Target KV records (bytes per token) the context gather decodes.
DFLY_KV_RECORDS = (288, 528, 584)


@triton.jit
def _vocab_argmax_partial(
    logits,
    candidates,
    VOCAB: tl.constexpr,
    STRIDE: tl.constexpr,
    START: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(
        logits + row.to(tl.int64) * STRIDE + col, col < VOCAB, float("-inf")
    ).to(tl.float32)
    value = tl.where(value == value, value, float("-inf"))
    index = START + part * BLOCK + tl.argmax(value, axis=0)
    offset = (row * SPLITS + part) * 2
    tl.store(candidates + offset, tl.max(value, axis=0))
    tl.store(candidates + offset + 1, index)


def dfly_vocab_argmax_partial(logits, start, shard_size):
    """Pack shard maxima and token IDs for a small DP all-gather."""
    block = 4096
    splits = triton.cdiv(shard_size, block)
    candidates = torch.empty(
        (logits.shape[0], splits, 2), device=logits.device, dtype=torch.float32
    )
    _vocab_argmax_partial[(logits.shape[0], splits)](
        logits,
        candidates,
        logits.shape[1],
        logits.stride(0),
        start,
        splits,
        block,
        num_warps=4,
    )
    return candidates


@triton.jit
def _vocab_argmax_finish(
    candidates,
    output,
    BATCH: tl.constexpr,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    peer, part = c // SPLITS, c % SPLITS
    offset = ((peer * WORLD + RANK) * BATCH + row) * SPLITS * 2 + part * 2
    value = tl.load(candidates + offset, c < WORLD * SPLITS, float("-inf"))
    index = tl.load(candidates + offset + 1, c < WORLD * SPLITS, 0).to(tl.int32)
    # Resolve ties by token ID, including the all-NaN/-inf case.
    maximum = tl.max(value, axis=0)
    best = tl.min(
        tl.where((c < WORLD * SPLITS) & (value == maximum), index, 2147483647), 0
    )
    tl.store(output + row, best.to(tl.int64))


def dfly_vocab_argmax_finish(candidates, batch, rank, world_size):
    output = torch.empty(batch, device=candidates.device, dtype=torch.int64)
    splits = candidates.shape[1]
    _vocab_argmax_finish[(batch,)](
        candidates,
        output,
        batch,
        rank,
        world_size,
        splits,
        triton.next_power_of_2(world_size * splits),
        num_warps=1,
    )
    return output


@triton.jit
def _block_attention(
    query,
    keys,
    context,
    gate,
    gate_bias,
    rel_bias,
    sink,
    output,
    KEY_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SLOT: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = row // HEADS
    head = row % HEADS
    d = tl.arange(0, DIM)
    k = tl.arange(0, BLOCK)
    q = tl.load(query + row * DIM + d).to(tl.float32)
    kv = tl.load(
        keys + batch.to(tl.int64) * KEY_STRIDE + k[:, None] * DIM + d[None, :],
        k[:, None] <= SLOT,
        other=0,
    ).to(tl.float32)
    bias = tl.load(rel_bias + head * BIAS_STRIDE + SLOT - k, k <= SLOT, other=0)
    logits = tl.sum(kv * q[None, :], 1) * DIM**-0.5 + bias
    logits = tl.where(k <= SLOT, logits, float("-inf"))
    sink_value = tl.load(sink + head)
    maximum = tl.maximum(tl.max(logits, 0), sink_value)
    p = tl.exp(logits - maximum)
    p = p / (tl.sum(p, 0) + tl.exp(sink_value - maximum))
    read = tl.sum(p[:, None] * kv, 0)
    g = tl.load(gate + row).to(tl.float32)
    g += tl.load(gate_bias + head * BIAS_STRIDE + SLOT)
    g = tldevice.tanh(g)
    ctx = tl.load(context + row * DIM + d).to(tl.float32)
    tl.store(output + row * DIM + d, ctx + g * read)


def dfly_block_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    context: torch.Tensor,
    gate: torch.Tensor,
    gate_bias: torch.Tensor,
    rel_bias: torch.Tensor,
    sink: torch.Tensor,
    slot: int,
) -> torch.Tensor:
    """Read the causal block with its own sink, then gate it into the context."""
    batch, heads, dim = query.shape
    assert dim == 512 and 0 <= slot < keys.shape[1] <= gate_bias.shape[1]
    assert query.is_contiguous() and context.is_contiguous() and gate.is_contiguous()
    assert keys.stride(1) == dim and keys.stride(2) == 1
    assert gate_bias.stride() == rel_bias.stride() and gate_bias.stride(1) == 1
    output = torch.empty_like(query)
    _block_attention[(batch * heads,)](
        query,
        keys,
        context,
        gate,
        gate_bias,
        rel_bias,
        sink,
        output,
        KEY_STRIDE=keys.stride(0),
        HEADS=heads,
        DIM=dim,
        SLOT=slot,
        BIAS_STRIDE=gate_bias.stride(0),
        BLOCK=triton.next_power_of_2(slot + 1),
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _context_attention_partial(
    query,
    keys,
    indices,
    partial,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    KEY_ROWS: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    group = tl.program_id(0)
    request = group // triton.cdiv(HEADS, BLOCK_H)
    head = group % triton.cdiv(HEADS, BLOCK_H) * BLOCK_H + tl.arange(0, BLOCK_H)
    part = tl.program_id(1)
    column = part * BLOCK_K + tl.arange(0, BLOCK_K)
    d = tl.arange(0, 512)
    index = tl.load(
        indices + request.to(tl.int64) * INDEX_STRIDE + column,
        column < WIDTH,
        other=-1,
    )
    valid = (column < WIDTH) & (index >= 0) & (index < KEY_ROWS)
    q = tl.load(
        query + (request.to(tl.int64) * HEADS + head[:, None]) * 512 + d[None, :],
        head[:, None] < HEADS,
        other=0,
    )
    kv = tl.load(
        keys + index[None, :].to(tl.int64) * 512 + d[:, None],
        valid[None, :],
        other=0,
    )
    scores = tl.dot(q, kv) * 512**-0.5
    scores = tl.where(valid[None, :], scores, float("-inf"))
    maximum = tl.max(scores, 1)
    safe_maximum = tl.where(maximum == float("-inf"), 0.0, maximum)
    probs = tl.exp(scores - safe_maximum[:, None])
    total = tl.sum(probs, 1)
    read = tl.dot(probs.to(q.dtype), tl.trans(kv))
    row = ((request.to(tl.int64) * HEADS + head) * PARTS + part) * 514
    tl.store(partial + row[:, None] + d[None, :], read, head[:, None] < HEADS)
    tl.store(partial + row + 512, maximum, head < HEADS)
    tl.store(partial + row + 513, total, head < HEADS)


@triton.jit
def _context_attention_reduce(
    partial,
    sink,
    output,
    HEADS: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    p = tl.arange(0, BLOCK_P)
    d = tl.arange(0, 512)
    maximum = tl.load(
        partial + (row * PARTS + p) * 514 + 512,
        p < PARTS,
        other=float("-inf"),
    )
    total = tl.load(partial + (row * PARTS + p) * 514 + 513, p < PARTS, other=0)
    sink_value = tl.load(sink + row % HEADS)
    global_maximum = tl.maximum(tl.max(maximum, 0), sink_value)
    global_maximum = tl.where(global_maximum == float("-inf"), 0.0, global_maximum)
    scale = tl.exp(maximum - global_maximum)
    denominator = tl.sum(scale * total, 0) + tl.exp(sink_value - global_maximum)
    read = tl.load(
        partial + (row * PARTS + p[:, None]) * 514 + d[None, :],
        p[:, None] < PARTS,
        other=0,
    )
    result = tl.sum(scale[:, None] * read, 0) / tl.maximum(denominator, 1e-20)
    tl.store(output + row * 512 + d, result)


def dfly_context_attention(query, keys, indices, sink):
    """Split the fixed sparse context across CTAs for a single query per request."""
    batch, heads, dim = query.shape
    assert dim == 512 and query.is_contiguous() and keys.is_contiguous()
    assert query.dtype == keys.dtype == torch.bfloat16
    assert indices.shape[0] == batch and indices.stride(1) == 1
    assert sink.numel() >= heads
    width = indices.shape[1]
    parts = triton.cdiv(width, 64)
    partial = torch.empty(
        (batch, heads, parts, 514), device=query.device, dtype=torch.float32
    )
    output = torch.empty_like(query)
    _context_attention_partial[(batch * triton.cdiv(heads, 16), parts)](
        query,
        keys,
        indices,
        partial,
        HEADS=heads,
        WIDTH=width,
        KEY_ROWS=keys.numel() // dim,
        INDEX_STRIDE=indices.stride(0),
        PARTS=parts,
        BLOCK_H=16,
        BLOCK_K=64,
        num_warps=4,
    )
    _context_attention_reduce[(batch * heads,)](
        partial,
        sink,
        output,
        HEADS=heads,
        PARTS=parts,
        BLOCK_P=triton.next_power_of_2(parts),
        num_warps=4,
    )
    return output


@triton.jit
def _norm_concat(
    hidden,
    embedding,
    hidden_weight,
    embed_weight,
    output,
    HIDDEN_STRIDE: tl.constexpr,
    EMBED_STRIDE: tl.constexpr,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    side = tl.program_id(1)
    d = tl.arange(0, BLOCK)
    if side == 0:
        value = tl.load(hidden + row * HIDDEN_STRIDE + d, d < DIM, other=0)
        weight = tl.load(hidden_weight + d, d < DIM, other=0)
    else:
        value = tl.load(embedding + row * EMBED_STRIDE + d, d < DIM, other=0)
        weight = tl.load(embed_weight + d, d < DIM, other=0)
    value = value.to(tl.float32)
    variance = tl.sum(value * value, 0) / DIM
    normalized = value * tl.rsqrt(variance + EPS) * weight.to(tl.float32)
    tl.store(output + row * (2 * DIM) + side * DIM + d, normalized, d < DIM)


def dfly_norm_concat(hidden, embedding, hidden_weight, embed_weight, eps):
    """Normalize both correction inputs directly into their concatenated buffer."""
    batch, dim = hidden.shape
    assert hidden.shape == embedding.shape
    assert hidden.stride(1) == embedding.stride(1) == 1
    output = torch.empty((batch, 2 * dim), device=hidden.device, dtype=hidden.dtype)
    _norm_concat[(batch, 2)](
        hidden,
        embedding,
        hidden_weight,
        embed_weight,
        output,
        HIDDEN_STRIDE=hidden.stride(0),
        EMBED_STRIDE=embedding.stride(0),
        DIM=dim,
        EPS=eps,
        BLOCK=triton.next_power_of_2(dim),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit(do_not_specialize=["R"])
def _map_replay_rows(
    source,
    replay,
    output,
    N: tl.constexpr,
    R,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    row = tl.load(source + i, i < N, other=-1)
    left = tl.full((BLOCK,), 0, tl.int32)
    right = tl.full((BLOCK,), R, tl.int32)
    while tl.max(right - left, 0) > 0:
        mid = (left + right) // 2
        value = tl.load(replay + mid, (i < N) & (mid < R), other=-1)
        less = value < row
        left = tl.where((left < right) & less, mid + 1, left)
        right = tl.where((left < right) & ~less, mid, right)
    value = tl.load(replay + left, (i < N) & (left < R), other=-1)
    tl.store(output + i, tl.where((left < R) & (value == row), left, -1), i < N)


def map_dfly_replay_rows(
    source: torch.Tensor, replay: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Map target rows into the sorted decoder-replay snapshot, or -1 if absent."""
    output = torch.empty_like(source) if out is None else out
    if source.numel():
        _map_replay_rows[(1,)](
            source,
            replay,
            output,
            N=source.numel(),
            R=replay.numel(),
            BLOCK=triton.next_power_of_2(source.numel()),
        )
    return output


@triton.jit
def _gather_context(
    cache,
    block_table,
    topk,
    source_rows,
    anchors,
    active,
    output,
    indices,
    CACHE_STRIDE: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    RECORD: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    TABLE_ROWS: tl.constexpr,
    TABLE_COLS: tl.constexpr,
    TOPK_STRIDE: tl.constexpr,
    TOPK_ROWS: tl.constexpr,
    OUTPUT_STRIDE: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    QUERY_WIDTH: tl.constexpr,
    TAIL: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    OFFSET: tl.constexpr,
    WINDOW: tl.constexpr,
):
    request = tl.program_id(0) // WIDTH
    column = tl.program_id(0) % WIDTH
    enabled = tl.load(active + request) & (request < TABLE_ROWS)
    anchor = tl.load(anchors + request)
    if WINDOW:
        position = anchor - WIDTH + column
    else:
        row = tl.load(source_rows + request)
        enabled &= (row >= 0) & (row < TOPK_ROWS)
        position = tl.load(
            topk + row.to(tl.int64) * TOPK_STRIDE + column,
            enabled,
            other=-1,
        )
    logical_block = position // CACHE_BLOCK
    valid = (
        enabled
        & (position >= 0)
        & (position < anchor)
        & (logical_block >= 0)
        & (logical_block < TABLE_COLS)
    )
    block = tl.load(
        block_table + request.to(tl.int64) * TABLE_STRIDE + logical_block,
        valid,
        other=-1,
    )
    valid &= (block >= 0) & (block < NUM_BLOCKS)
    page = cache + block.to(tl.int64) * CACHE_STRIDE
    slot = position % CACHE_BLOCK
    dim = tl.arange(0, 512)
    if RECORD == 528:
        data = page + slot * 528
        scale = tl.load(data + 512 + dim // 32, valid, other=127)
        value = tl.load(data + dim, valid, other=0).to(tl.float8e4nv, bitcast=True)
        result = value.to(tl.float32) * tl.exp2(scale.to(tl.float32) - 127)
    elif RECORD == 288:
        # As in _dequantize_and_gather_k_nvfp4_kernel: an e2m1 nibble placed as
        # fp16 bits reads as its value * 2^-14.
        data = page + slot * 288
        packed = tl.load(data + dim // 2, valid, other=0).to(tl.int32)
        nibble = (packed >> (dim % 2 * 4)) & 0xF
        bits = ((nibble & 7) << 9) | ((nibble & 8) << 12)
        value = bits.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
        scale = tl.load(data + 256 + dim // 16, valid, other=0)
        scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        result = value * scale * 16384.0
    else:
        data = page + slot * 576
        scale = tl.load(
            page + CACHE_BLOCK * 576 + slot * 8 + dim // 64,
            valid & (dim < 448),
            other=127,
        )
        value = tl.load(data + dim, valid & (dim < 448), other=0).to(
            tl.float8e4nv, bitcast=True
        )
        tail = tl.load(
            (data + 448).to(tl.pointer_type(tl.bfloat16)) + dim - 448,
            valid & (dim >= 448),
            other=0,
        )
        result = tl.where(
            dim < 448,
            value.to(tl.float32) * tl.exp2(scale.to(tl.float32) - 127),
            tail.to(tl.float32),
        )
    output_row = request.to(tl.int64) * OUTPUT_STRIDE + OFFSET + column
    tl.store(output + output_row * 512 + dim, result)
    tl.store(
        indices + request.to(tl.int64) * INDEX_STRIDE + OFFSET + column,
        tl.where(valid, output_row, -1),
    )
    if QUERY_WIDTH and column == 0:
        padding = tl.arange(0, TAIL_BLOCK)
        index = OFFSET + WIDTH + padding
        query_index = request.to(tl.int64) * OUTPUT_STRIDE + index
        tl.store(
            indices + request.to(tl.int64) * INDEX_STRIDE + index,
            tl.where(enabled & (padding < QUERY_WIDTH), query_index, -1),
            padding < TAIL,
        )


def gather_dfly_context(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    topk: torch.Tensor,
    source_rows: torch.Tensor,
    anchors: torch.Tensor,
    active: torch.Tensor,
    output: torch.Tensor,
    indices: torch.Tensor,
    *,
    offset: int,
    width: int,
    window: bool,
    replay_rows: torch.Tensor | None = None,
    query_width: int = 0,
) -> None:
    """Gather top-k or the preceding SWA window into a request-local BF16 buffer.

    Rejected tokens, inactive requests, invalid sparse indices and rows without
    a block table produce zero KV and an index of -1, including when the buffers
    held another request previously.
    With `query_width`, also initialize query indices and clear index padding;
    the draft attention writes the query KV before reading it.
    """
    if cache.dtype != torch.uint8 or cache.shape[-1] not in DFLY_KV_RECORDS:
        raise ValueError("DFly2 requires a DeepSeek-V4/V4.1 FP8 or NVFP4 KV record")
    assert output.shape[-1] == 512 and output.stride(-1) == 1
    assert output.stride(1) == 512 and indices.stride(1) == 1
    assert topk.stride(1) == 1 and block_table.stride(1) == 1
    assert offset + width <= output.shape[1]
    assert offset + width <= indices.shape[1]
    batch = output.shape[0]
    assert not query_width or window
    assert offset + width + query_width <= output.shape[1]
    if not window and replay_rows is not None:
        source_rows = map_dfly_replay_rows(source_rows, replay_rows)
    tail = indices.shape[1] - offset - width
    _gather_context[(batch * width,)](
        cache,
        block_table,
        topk,
        source_rows,
        anchors,
        active,
        output,
        indices,
        CACHE_STRIDE=cache.stride(0),
        CACHE_BLOCK=block_size,
        NUM_BLOCKS=cache.shape[0],
        RECORD=cache.shape[-1],
        TABLE_STRIDE=block_table.stride(0),
        TABLE_ROWS=block_table.shape[0],
        TABLE_COLS=block_table.shape[1],
        TOPK_STRIDE=topk.stride(0),
        TOPK_ROWS=topk.shape[0],
        OUTPUT_STRIDE=output.stride(0) // 512,
        INDEX_STRIDE=indices.stride(0),
        WIDTH=width,
        QUERY_WIDTH=query_width,
        TAIL=tail,
        TAIL_BLOCK=triton.next_power_of_2(max(tail, 1)),
        OFFSET=offset,
        WINDOW=window,
        num_warps=4,
    )
